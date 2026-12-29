# pattern: Functional Core

"""Evaluate exact dense REML and fit three variance components by average information."""

from __future__ import annotations

import logging

from dataclasses import dataclass, replace
from itertools import product
from typing import Protocol

import numpy as np
import numpy.typing as npt

from scipy.linalg import cholesky, solve_triangular
from scipy.sparse.linalg import LinearOperator


class MatvecKernel(Protocol):
    """Protocol for square kernels used through matrix-vector products only."""

    shape: tuple[int, int]

    def matvec(self, values: npt.ArrayLike) -> npt.NDArray[np.number]:
        """Apply the kernel to one vector."""


@dataclass(frozen=True)
class VarianceComponents:
    """Variance-component parameterization.

    The covariance model is
    $K = \\sigma_A^2K_A + \\sigma_H^2K_H + \\sigma_e^2I$.
    """

    sigma_a2: float
    sigma_h2: float
    sigma_e2: float

    def as_array(self) -> npt.NDArray[np.float64]:
        """Return variance components in `(sigma_a2, sigma_h2, sigma_e2)` order."""
        return np.array([self.sigma_a2, self.sigma_h2, self.sigma_e2], dtype=np.float64)


@dataclass(frozen=True)
class GaussianLogLikelihood:
    """Exact restricted likelihood for one variance vector.

    Scores and information use additive, interaction, residual order. The
    log-scale fields apply the chain rule to the same three variances.
    The two log determinants refer to V and the GLS normal matrix, respectively.
    """

    log_likelihood: float
    quadratic_form: float
    log_determinant: float
    fixed_effects: npt.NDArray[np.float64]
    residual: npt.NDArray[np.float64]
    score: npt.NDArray[np.float64]
    average_information: npt.NDArray[np.float64]
    log_score: npt.NDArray[np.float64]
    log_average_information: npt.NDArray[np.float64]
    variance_components: VarianceComponents
    logdet_fixed_effects: float
    logdet_method: str = "cholesky"


@dataclass(frozen=True)
class VarianceComponentFit:
    """Final accepted AI-REML iterate and trust-region diagnostics.

    `score` differentiates the restricted log likelihood with respect to the
    variances. `log_gradient` differentiates its negative with respect to log
    variances. The projected norm uses the optimizer's scaled coordinates.
    """

    optimizer: str
    variance_components: VarianceComponents
    log_likelihood: float
    negative_log_likelihood: float
    success: bool
    message: str
    n_iterations: int
    accepted_steps: int
    rejected_steps: int
    trust_radius: float
    fixed_effects: npt.NDArray[np.float64]
    score: np.ndarray
    average_information: np.ndarray
    projected_score_norm: float
    log_gradient: np.ndarray
    log_average_information: np.ndarray
    logdet_method: str = "cholesky"


class VarianceComponentOperator(LinearOperator):
    """Linear operator for $\\sigma_A^2K_A + \\sigma_H^2K_H + \\sigma_e^2I$."""

    def __init__(
        self,
        additive: MatvecKernel,
        interaction: MatvecKernel,
        variance_components: VarianceComponents,
    ) -> None:
        """Combine equally sized square kernels with nonnegative weights."""
        if additive.shape[0] != additive.shape[1]:
            raise ValueError("additive kernel must be square")
        if interaction.shape[0] != interaction.shape[1]:
            raise ValueError("interaction kernel must be square")
        if additive.shape != interaction.shape:
            raise ValueError("additive and interaction kernels must have the same shape")
        _validate_variance_components(variance_components)
        super().__init__(np.dtype(np.float64), additive.shape)
        self.additive = additive
        self.interaction = interaction
        self.variance_components = variance_components

    def _matvec(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]:
        vector = np.asarray(x, dtype=np.float64)
        if vector.shape != (self.shape[1],):
            raise ValueError(f"covariance matvec expected shape {(self.shape[1],)}; got {vector.shape}")
        return (
            self.variance_components.sigma_a2 * np.asarray(self.additive.matvec(vector), dtype=np.float64)
            + self.variance_components.sigma_h2 * np.asarray(self.interaction.matvec(vector), dtype=np.float64)
            + self.variance_components.sigma_e2 * vector
        )

    def _matmat(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        matrix = np.asarray(X, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] != self.shape[1]:
            raise ValueError(f"covariance matmat expected leading dimension {self.shape[1]}; got {matrix.shape}")
        return np.column_stack([self._matvec(matrix[:, column]) for column in range(matrix.shape[1])])


def _validate_variance_components(variance_components: VarianceComponents) -> npt.NDArray[np.float64]:
    values = variance_components.as_array()
    if not np.all(np.isfinite(values)):
        raise ValueError("variance components must be finite")
    if np.any(values < 0.0):
        raise ValueError("variance components must be nonnegative")
    return values


def _validate_response(y: npt.ArrayLike) -> npt.NDArray[np.float64]:
    response = np.asarray(y, dtype=np.float64)
    if response.ndim != 1:
        raise ValueError("y must be a one-dimensional response vector")
    if response.size == 0:
        raise ValueError("y must not be empty")
    if not np.all(np.isfinite(response)):
        raise ValueError("y must contain only finite values")
    return response


def _validate_covariates(covariates: npt.ArrayLike | None, *, n_observations: int) -> npt.NDArray[np.float64]:
    if covariates is None:
        return np.zeros((n_observations, 0), dtype=np.float64)
    design = np.asarray(covariates, dtype=np.float64)
    if design.ndim == 1:
        design = design.reshape(-1, 1)
    if design.ndim != 2:
        raise ValueError("covariates must be a one- or two-dimensional array")
    if design.shape[0] != n_observations:
        raise ValueError("covariates must have one row per response value")
    if not np.all(np.isfinite(design)):
        raise ValueError("covariates must contain only finite values")
    return design


def covariance_operator(
    additive: MatvecKernel,
    interaction: MatvecKernel,
    variance_components: VarianceComponents,
) -> VarianceComponentOperator:
    """Build the variance-component covariance as a matvec-only operator.

    **Arguments:**

    - `additive`: Square additive kernel exposing `matvec`.
    - `interaction`: Square same-haplotype interaction kernel exposing `matvec`.
    - `variance_components`: Nonnegative variance components.

    **Returns:**

    - Linear operator for $\\sigma_A^2K_A + \\sigma_H^2K_H + \\sigma_e^2I$.
    """
    return VarianceComponentOperator(additive, interaction, variance_components)


Kernel = MatvecKernel | np.ndarray


def _dense_kernel(kernel: Kernel, n: int) -> np.ndarray:
    """Materialize each normalized kernel once, before iterating over variances."""
    if kernel.shape != (n, n):
        raise ValueError("each kernel must be square and match y length")
    if isinstance(kernel, np.ndarray):
        matrix = kernel
    elif callable(to_dense := getattr(kernel, "to_dense", None)):
        matrix = to_dense()
    else:
        matrix = np.column_stack([kernel.matvec(column) for column in np.eye(n)])
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (n, n):
        raise ValueError("materialized kernel shape must match its declared shape")
    if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T, rtol=1e-10, atol=1e-12):
        raise ValueError("kernels must be finite and symmetric")
    return matrix


@dataclass(frozen=True)
class _Model:
    """Validated observations, design and dense kernels shared across trial steps."""

    y: np.ndarray
    x: np.ndarray
    additive: np.ndarray
    interaction: np.ndarray

    @classmethod
    def prepare(
        cls, y: npt.ArrayLike, covariates: npt.ArrayLike | None, additive: Kernel, interaction: Kernel
    ) -> _Model:
        """Check the design before allocating the two dense kernels."""
        response = _validate_response(y)
        n = response.size
        x = _validate_covariates(covariates, n_observations=n)
        if x.shape[1] >= n:
            raise ValueError("REML requires positive residual degrees of freedom")
        scales = np.linalg.norm(x, axis=0)
        if x.shape[1] and (np.any(scales == 0) or np.linalg.matrix_rank(x / scales) != x.shape[1]):
            raise ValueError("covariates must have full column rank")
        return cls(response, x, _dense_kernel(additive, n), _dense_kernel(interaction, n))

    def restrict(self) -> tuple[_Model, float]:
        """Eliminate the fixed effects once and return the REML determinant correction."""
        p = self.x.shape[1]
        if not p:
            return self, 0.0
        scales = np.linalg.norm(self.x, axis=0)
        q, r = np.linalg.qr(self.x / scales, mode="complete")
        basis = q[:, p:]
        # log|X.T X| / 2 accounts for the orthonormal contrast convention.
        correction = float(np.log(scales).sum() + np.log(np.abs(r.diagonal())).sum())

        def project(kernel: np.ndarray) -> np.ndarray:
            projected = basis.T @ kernel @ basis
            return 0.5 * (projected + projected.T)

        return _Model(
            basis.T @ self.y, np.empty((basis.shape[1], 0)), project(self.additive), project(self.interaction)
        ), correction

    def _factor(self, components: VarianceComponents) -> np.ndarray:
        """Factor the dense covariance in observation or contrast coordinates."""
        a, h, e = _validate_variance_components(components)
        n = self.y.size
        covariance = a * self.additive + h * self.interaction
        covariance.flat[:: n + 1] += e
        return cholesky(covariance, lower=True)

    def fixed_effects(self, components: VarianceComponents) -> np.ndarray:
        """Recover GLS estimates once without recomputing scores or traces."""
        factor = self._factor(components)
        scales = np.linalg.norm(self.x, axis=0)
        design = solve_triangular(factor, self.x / scales, lower=True)
        response = solve_triangular(factor, self.y, lower=True)
        return np.linalg.lstsq(design, response, rcond=None)[0] / scales

    def evaluate(self, components: VarianceComponents) -> GaussianLogLikelihood:
        """Compute the restricted score and AI from one covariance factor."""
        n, p = self.x.shape
        factor = self._factor(components)
        variances = components.as_array()
        logdet = 2 * np.log(factor.diagonal()).sum()

        # Whiten once. QR avoids squaring the condition number of the design.
        whitener = solve_triangular(factor, np.eye(n), lower=True)
        fixed_logdet = 0.0
        beta = np.empty(0)
        if p:
            q, r = np.linalg.qr(whitener @ self.x, mode="reduced")
            fixed_logdet = 2 * np.log(np.abs(r.diagonal())).sum()
            beta = solve_triangular(r, q.T @ (whitener @ self.y))
            whitener -= q @ (q.T @ whitener)

        # B = (I - QQ.T) L^-1, so P = B.T B and alpha = P y.
        residual = self.y - self.x @ beta
        projected_y = whitener @ residual
        quadratic = projected_y @ projected_y
        alpha = whitener.T @ projected_y
        projection = whitener.T @ whitener
        # Contract entries directly to avoid forming three dense P @ K products.
        traces = np.array(
            [
                np.einsum("ij,ji", projection, self.additive),
                np.einsum("ij,ji", projection, self.interaction),
                projection.trace(),
            ]
        )
        products = np.column_stack([self.additive @ alpha, self.interaction @ alpha, alpha])
        score = 0.5 * (alpha @ products - traces)
        projected = whitener @ products
        information = 0.5 * (projected.T @ projected)
        return GaussianLogLikelihood(
            log_likelihood=float(-0.5 * ((n - p) * np.log(2 * np.pi) + logdet + fixed_logdet + quadratic)),
            quadratic_form=float(quadratic),
            log_determinant=float(logdet),
            logdet_fixed_effects=float(fixed_logdet),
            fixed_effects=beta,
            residual=residual,
            score=score,
            average_information=information,
            log_score=variances * score,
            log_average_information=np.outer(variances, variances) * information,
            variance_components=components,
        )


def gaussian_log_likelihood(
    y: npt.ArrayLike,
    additive: Kernel,
    interaction: Kernel,
    variance_components: VarianceComponents,
    *,
    covariates: npt.ArrayLike | None = None,
) -> GaussianLogLikelihood:
    """Evaluate exact REML with the supplied design (no implicit intercept).

    The determinant terms are log|V| and log|X.T V^-1 X|. With no design
    this reduces to the zero-mean Gaussian likelihood.
    """
    return _Model.prepare(y, covariates, additive, interaction).evaluate(variance_components)


def _ai_step(score: np.ndarray, information: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Maximize the concave AI model inside a box in three dimensions.

    Each coordinate is free, at its lower bound, or at its upper bound.
    Solve on each face and keep the best feasible step, including corners.
    """
    best = np.zeros(3)
    best_gain = 0.0
    for state in product((0, -1, 1), repeat=3):
        free = np.equal(state, 0)
        step = np.where(free, 0.0, np.where(np.equal(state, -1), low, high))
        if free.any():
            rhs = (score - information @ step)[free]
            block = information[np.ix_(free, free)]
            step[free] = np.linalg.lstsq(block, rhs, rcond=None)[0]
            if np.any(step < low) or np.any(step > high):
                continue
        gain = score @ step - 0.5 * step @ information @ step
        if gain > best_gain:
            best_gain, best = gain, step
    return best


def _projected_score_norm(values: np.ndarray, score: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Ignore only those ascent directions blocked by active variance bounds."""
    blocked = ((values <= lower) & (score < 0)) | ((values >= upper) & (score > 0))
    return float(np.max(np.abs(np.where(blocked, 0.0, score))))


def _validate_controls(
    lower_bound: float,
    upper_bound: float | None,
    maxiter: int,
    initial_trust_radius: float,
    max_trust_radius: float,
    gradient_tol: float,
    step_tol: float,
) -> float:
    """Validate the optimization controls and resolve an open upper bound."""
    if not np.isfinite(lower_bound) or lower_bound < 0:
        raise ValueError("lower_bound must be finite and nonnegative")
    if upper_bound is not None and (not np.isfinite(upper_bound) or upper_bound <= lower_bound):
        raise ValueError("upper_bound must be finite and greater than lower_bound")
    upper = np.inf if upper_bound is None else upper_bound
    controls = (initial_trust_radius, max_trust_radius, gradient_tol, step_tol)
    if not all(np.isfinite(v) and v > 0 for v in controls) or max_trust_radius < initial_trust_radius:
        raise ValueError("invalid trust-region radii or tolerances")
    if maxiter <= 0:
        raise ValueError("maxiter must be positive")
    return upper


def optimize_variance_components(
    y: npt.ArrayLike,
    additive: Kernel,
    interaction: Kernel,
    *,
    initial: VarianceComponents | None = None,
    covariates: npt.ArrayLike | None = None,
    lower_bound: float = 1e-10,
    upper_bound: float | None = None,
    maxiter: int = 1000,
    initial_trust_radius: float = 1.0,
    max_trust_radius: float = 4.0,
    gradient_tol: float = 1e-5,
    step_tol: float = 1e-8,
    logger: logging.Logger | None = None,
) -> VarianceComponentFit:
    """Fit exact AI-REML using a box trust region on the variance scale.

    Radii and step tolerances are relative to the initial residual mean square.
    Convergence requires a small projected variance score in those units.
    """
    upper = _validate_controls(
        lower_bound, upper_bound, maxiter, initial_trust_radius, max_trust_radius, gradient_tol, step_tol
    )
    original = _Model.prepare(y, covariates, additive, interaction)
    model, correction = original.restrict()
    fit = _fit_contrasts(
        model,
        initial=initial,
        lower=np.full(3, lower_bound),
        upper=np.full(3, upper),
        maxiter=maxiter,
        initial_trust_radius=initial_trust_radius,
        max_trust_radius=max_trust_radius,
        gradient_tol=gradient_tol,
        step_tol=step_tol,
        logger=logger,
    )
    if not original.x.shape[1]:
        return fit
    # Recover GLS coefficients once, at the final accepted covariance.
    beta = original.fixed_effects(fit.variance_components)
    return replace(
        fit,
        fixed_effects=beta,
        log_likelihood=fit.log_likelihood - correction,
        negative_log_likelihood=fit.negative_log_likelihood + correction,
    )


def _fit_contrasts(
    model: _Model,
    *,
    initial: VarianceComponents | None,
    lower: np.ndarray,
    upper: np.ndarray,
    maxiter: int,
    initial_trust_radius: float = 1.0,
    max_trust_radius: float = 4.0,
    gradient_tol: float = 1e-5,
    step_tol: float = 1e-8,
    logger: logging.Logger | None = None,
) -> VarianceComponentFit:
    """Fit projected observations, allowing equal bounds to fix a null component."""
    scale = max(float(model.y @ model.y / model.y.size), lower[-1], np.finfo(float).eps)
    start = np.full(3, scale / 3) if initial is None else _validate_variance_components(initial)
    values = np.clip(start, lower, upper)
    if logger is not None:
        logger.info("Evaluating initial likelihood on %d error contrasts", model.y.size)
    current = model.evaluate(VarianceComponents(*values))
    radius = initial_trust_radius
    accepted = rejected = 0
    message = "maximum iterations reached"

    # A fixed response scale keeps near-zero components free to move off a bound.
    for iteration in range(1, maxiter + 1):
        score = current.score * scale
        if _projected_score_norm(values, score, lower, upper) <= gradient_tol:
            break
        if logger is not None:
            report = logger.info if iteration == 1 or iteration % 10 == 0 else logger.debug
            report(
                "Iteration %d: contrast log likelihood=%.9g, variances=%s, radius=%.3g",
                iteration,
                current.log_likelihood,
                values,
                radius,
            )
        information = current.average_information * scale**2
        low = (lower - values) / scale
        high = (upper - values) / scale
        step = _ai_step(score, information, np.maximum(low, -radius), np.minimum(high, radius))
        # Snap active constraints exactly for the one-sided optimality test.
        trial = values + scale * step
        trial[step == low] = lower[step == low]
        trial[step == high] = upper[step == high]
        trial = np.clip(trial, lower, upper)
        step = (trial - values) / scale
        length = np.max(np.abs(step))
        predicted = score @ step - 0.5 * step @ information @ step
        if length <= step_tol or predicted <= 0:
            message = "trust-region step stalled before score convergence"
            break
        try:
            candidate = model.evaluate(VarianceComponents(*trial))
        except np.linalg.LinAlgError:
            # Singular covariance at a trial boundary. Retry closer to the current fit.
            rejected += 1
            radius *= 0.25
            continue
        ratio = (candidate.log_likelihood - current.log_likelihood) / predicted
        if ratio > 1e-4:
            current, values = candidate, trial
            accepted += 1
        else:
            rejected += 1
        if ratio < 0.25:
            radius *= 0.25
        elif ratio > 0.75 and length >= 0.8 * radius:
            radius = min(max_trust_radius, radius * 2)

    norm = _projected_score_norm(values, current.score * scale, lower, upper)
    success = norm <= gradient_tol
    return VarianceComponentFit(
        optimizer="ai_trust_region",
        variance_components=current.variance_components,
        log_likelihood=current.log_likelihood,
        negative_log_likelihood=-current.log_likelihood,
        success=success,
        message="projected REML score converged" if success else message,
        n_iterations=accepted + rejected,
        accepted_steps=accepted,
        rejected_steps=rejected,
        trust_radius=radius,
        fixed_effects=current.fixed_effects,
        score=current.score,
        average_information=current.average_information,
        projected_score_norm=norm,
        log_gradient=-current.log_score,
        log_average_information=current.log_average_information,
    )
