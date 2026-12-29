# pattern: Functional Core

import numpy as np
import pytest

from intergalactic import (
    covariance_operator,
    gaussian_log_likelihood,
    optimize_variance_components,
    VarianceComponents,
)


class _MatvecOnlyKernel:
    def __init__(self, matrix: np.ndarray) -> None:
        self.matrix = matrix
        self.matvec_calls = 0

    @property
    def shape(self) -> tuple[int, int]:
        return self.matrix.shape

    def matvec(self, values):
        self.matvec_calls += 1
        return self.matrix @ np.asarray(values)

    def matmat(self, values):
        raise AssertionError("likelihood code must not call matmat")

    def __array__(self):
        raise AssertionError("likelihood code must not convert kernels to dense arrays")


def _optimizer_example():
    y = np.array([1.2, -0.3, 0.7, -1.5, 0.4])
    additive = _MatvecOnlyKernel(np.diag([1.0, 0.8, 1.2, 0.5, 1.5]))
    interaction = _MatvecOnlyKernel(
        np.array(
            [
                [0.7, 0.1, 0.0, 0.0, 0.1],
                [0.1, 0.9, 0.2, 0.0, 0.0],
                [0.0, 0.2, 0.6, 0.1, 0.0],
                [0.0, 0.0, 0.1, 1.1, 0.2],
                [0.1, 0.0, 0.0, 0.2, 0.8],
            ]
        )
    )
    return y, additive, interaction


def test_covariance_operator_uses_component_matvecs_only():
    additive_matrix = np.array([[2.0, 0.5], [0.5, 3.0]])
    interaction_matrix = np.array([[1.5, 0.2], [0.2, 0.8]])
    additive = _MatvecOnlyKernel(additive_matrix)
    interaction = _MatvecOnlyKernel(interaction_matrix)
    variances = VarianceComponents(sigma_a2=0.4, sigma_h2=0.25, sigma_e2=0.8)

    operator = covariance_operator(additive, interaction, variances)
    vector = np.array([1.25, -0.5])
    expected = (
        variances.sigma_a2 * (additive_matrix @ vector)
        + variances.sigma_h2 * (interaction_matrix @ vector)
        + variances.sigma_e2 * vector
    )

    np.testing.assert_allclose(operator.matvec(vector), expected)
    assert additive.matvec_calls == 1
    assert interaction.matvec_calls == 1


def test_gaussian_log_likelihood_matches_cholesky_reference_without_dense_kernel_access():
    y = np.array([0.3, -1.2, 0.7])
    additive_matrix = np.array([[1.0, 0.2, 0.0], [0.2, 1.5, 0.1], [0.0, 0.1, 0.8]])
    interaction_matrix = np.array([[0.5, 0.1, 0.0], [0.1, 0.7, 0.2], [0.0, 0.2, 0.9]])
    additive = _MatvecOnlyKernel(additive_matrix)
    interaction = _MatvecOnlyKernel(interaction_matrix)
    variances = VarianceComponents(sigma_a2=0.4, sigma_h2=0.25, sigma_e2=0.8)

    covariance = (
        variances.sigma_a2 * additive_matrix
        + variances.sigma_h2 * interaction_matrix
        + variances.sigma_e2 * np.eye(y.shape[0])
    )
    cholesky = np.linalg.cholesky(covariance)
    alpha = np.linalg.solve(cholesky.T, np.linalg.solve(cholesky, y))
    expected = -0.5 * (y @ alpha + 2.0 * np.log(np.diag(cholesky)).sum() + y.shape[0] * np.log(2.0 * np.pi))

    result = gaussian_log_likelihood(
        y,
        additive,
        interaction,
        variances,
    )

    np.testing.assert_allclose(result.log_likelihood, expected, rtol=1e-9, atol=1e-9)
    assert result.logdet_method == "cholesky"
    assert additive.matvec_calls > 0
    assert interaction.matvec_calls > 0


def test_gaussian_log_likelihood_profiles_covariate_effects():
    y = np.array([1.3, -0.2, 0.9, 1.8])
    covariates = np.column_stack([np.ones(y.shape[0]), np.array([-1.0, -0.25, 0.5, 1.25])])
    additive_matrix = np.array(
        [
            [1.1, 0.2, 0.0, 0.1],
            [0.2, 1.4, 0.1, 0.0],
            [0.0, 0.1, 0.9, 0.2],
            [0.1, 0.0, 0.2, 1.2],
        ]
    )
    interaction_matrix = np.array(
        [
            [0.8, 0.1, 0.0, 0.0],
            [0.1, 0.7, 0.2, 0.1],
            [0.0, 0.2, 1.0, 0.2],
            [0.0, 0.1, 0.2, 0.9],
        ]
    )
    additive = _MatvecOnlyKernel(additive_matrix)
    interaction = _MatvecOnlyKernel(interaction_matrix)
    variances = VarianceComponents(sigma_a2=0.35, sigma_h2=0.2, sigma_e2=0.7)
    components = [additive_matrix, interaction_matrix, np.eye(y.shape[0])]

    covariance = (
        variances.sigma_a2 * additive_matrix
        + variances.sigma_h2 * interaction_matrix
        + variances.sigma_e2 * np.eye(y.shape[0])
    )
    precision = np.linalg.inv(covariance)
    expected_beta = np.linalg.solve(covariates.T @ precision @ covariates, covariates.T @ precision @ y)
    expected_residual = y - covariates @ expected_beta
    expected_alpha = precision @ expected_residual
    cholesky = np.linalg.cholesky(covariance)
    normal = covariates.T @ precision @ covariates
    px = precision @ covariates
    projection = precision - px @ np.linalg.solve(normal, px.T)
    expected_loglik = -0.5 * (
        expected_residual @ expected_alpha
        + 2.0 * np.log(np.diag(cholesky)).sum()
        + np.linalg.slogdet(normal)[1]
        + (y.size - covariates.shape[1]) * np.log(2.0 * np.pi)
    )
    expected_score = 0.5 * np.array(
        [expected_alpha @ component @ expected_alpha - np.trace(projection @ component) for component in components]
    )

    result = gaussian_log_likelihood(
        y,
        additive,
        interaction,
        variances,
        covariates=covariates,
    )

    np.testing.assert_allclose(result.log_likelihood, expected_loglik, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(result.fixed_effects, expected_beta, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(result.residual, expected_residual, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(result.score, expected_score, rtol=1e-9, atol=1e-9)
    products = np.column_stack([k @ expected_alpha for k in components])
    np.testing.assert_allclose(result.average_information, 0.5 * products.T @ projection @ products)


def test_gaussian_log_likelihood_reports_score_and_average_information():
    y = np.array([0.3, -1.2, 0.7])
    additive_matrix = np.array([[1.0, 0.2, 0.0], [0.2, 1.5, 0.1], [0.0, 0.1, 0.8]])
    interaction_matrix = np.array([[0.5, 0.1, 0.0], [0.1, 0.7, 0.2], [0.0, 0.2, 0.9]])
    additive = _MatvecOnlyKernel(additive_matrix)
    interaction = _MatvecOnlyKernel(interaction_matrix)
    variances = VarianceComponents(sigma_a2=0.4, sigma_h2=0.25, sigma_e2=0.8)
    components = [additive_matrix, interaction_matrix, np.eye(y.shape[0])]

    covariance = (
        variances.sigma_a2 * additive_matrix
        + variances.sigma_h2 * interaction_matrix
        + variances.sigma_e2 * np.eye(y.shape[0])
    )
    precision = np.linalg.inv(covariance)
    alpha = precision @ y
    expected_score = 0.5 * np.array(
        [alpha @ component @ alpha - np.trace(precision @ component) for component in components]
    )
    expected_ai = np.array(
        [
            [0.5 * (component_i @ alpha) @ precision @ (component_j @ alpha) for component_j in components]
            for component_i in components
        ]
    )
    variance_vector = variances.as_array()

    result = gaussian_log_likelihood(
        y,
        additive,
        interaction,
        variances,
    )

    np.testing.assert_allclose(result.score, expected_score, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(result.average_information, expected_ai, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(result.log_score, variance_vector * expected_score, rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        result.log_average_information,
        np.outer(variance_vector, variance_vector) * expected_ai,
        rtol=1e-9,
        atol=1e-9,
    )


def test_optimizer_improves_matvec_only_negative_log_likelihood_from_initial_values():
    y, additive, interaction = _optimizer_example()
    initial = VarianceComponents(sigma_a2=0.05, sigma_h2=0.05, sigma_e2=0.05)

    fit = optimize_variance_components(
        y,
        additive,
        interaction,
        initial=initial,
        maxiter=100,
    )
    initial_nll = -gaussian_log_likelihood(
        y,
        additive,
        interaction,
        initial,
    ).log_likelihood

    assert fit.success
    assert fit.optimizer == "ai_trust_region"
    assert fit.accepted_steps > 0
    assert fit.rejected_steps >= 0
    assert fit.trust_radius > 0.0
    assert fit.negative_log_likelihood < initial_nll
    assert fit.score.shape == (3,)
    assert fit.average_information.shape == (3, 3)
    assert fit.variance_components.sigma_a2 > 0.0
    assert fit.variance_components.sigma_h2 > 0.0
    assert fit.variance_components.sigma_e2 > 0.0


def test_optimizer_reports_maximum_iterations_as_unsuccessful():
    y, additive, interaction = _optimizer_example()

    fit = optimize_variance_components(
        y,
        additive,
        interaction,
        initial=VarianceComponents(sigma_a2=0.05, sigma_h2=0.05, sigma_e2=0.05),
        maxiter=1,
    )

    assert not fit.success
    assert fit.message == "maximum iterations reached"
    assert fit.n_iterations == 1


def test_optimizer_profiles_covariates_in_final_fit():
    y, additive, interaction = _optimizer_example()
    covariates = np.column_stack([np.ones(y.shape[0]), np.linspace(-1.0, 1.0, y.shape[0])])

    fit = optimize_variance_components(
        y,
        additive,
        interaction,
        covariates=covariates,
        initial=VarianceComponents(sigma_a2=0.05, sigma_h2=0.05, sigma_e2=0.05),
        maxiter=100,
    )

    assert fit.success
    assert fit.fixed_effects.shape == (covariates.shape[1],)
    assert np.all(np.isfinite(fit.fixed_effects))


def test_reml_score_matches_finite_differences_with_normalized_kernels():
    from intergalactic import build_regional_kernels

    rng = np.random.default_rng(14)
    a, h = build_regional_kernels(rng.integers(0, 2, size=(40, 18)))
    y = rng.normal(size=20)
    x = np.column_stack([np.ones(20), rng.normal(size=20)])
    start = np.array([0.2, 0.5, 0.8])

    def evaluate(v):
        return gaussian_log_likelihood(y, a, h, VarianceComponents(*v), covariates=x)

    result = evaluate(start)
    eps = 1e-5
    numerical = [
        (evaluate(start + d).log_likelihood - evaluate(start - d).log_likelihood) / (2 * eps) for d in eps * np.eye(3)
    ]
    np.testing.assert_allclose(result.score, numerical, atol=1e-8)
    np.testing.assert_allclose(result.log_likelihood, evaluate(start).log_likelihood, atol=0, rtol=0)
    np.testing.assert_allclose(a.to_dense(), a.matmat(np.eye(20)))
    np.testing.assert_allclose(h.to_dense(), h.matmat(np.eye(20)))


def test_interior_reml_optimum_matches_independent_group_variances():
    # Three groups with separate means. Within-group sample variances are 9, 4 and 1.
    x = np.repeat(np.eye(3), 3, axis=0)
    y = np.array([7, 10, 13, -4, -2, 0, 3, 4, 5])
    a, h = np.diag(x[:, 0]), np.diag(x[:, 1])
    fit = optimize_variance_components(y, a, h, covariates=x, gradient_tol=1e-7)
    assert fit.success
    np.testing.assert_allclose(fit.variance_components.as_array(), [8, 3, 1], atol=1e-5)
    np.testing.assert_allclose(fit.fixed_effects, [10, -2, 4])
    assert fit.projected_score_norm <= 1e-7


def test_bound_solution_can_leave_initial_floor_and_honor_upper_bound():
    y = np.array([3.0, 1.0, 1.0])
    a, h = np.diag([1.0, 0, 0]), np.diag([0.0, 1, 0])
    fit = optimize_variance_components(y, a, h, initial=VarianceComponents(0, 0, 11 / 3), lower_bound=0, upper_bound=4)
    assert fit.success
    assert fit.variance_components.sigma_a2 == 4
    assert fit.variance_components.sigma_h2 == 0
    assert fit.score[0] > 0 and fit.score[1] < 0
    assert abs(fit.score[2]) < 1e-5


def test_stalled_step_is_not_success():
    fit = optimize_variance_components(*_optimizer_example(), initial_trust_radius=1e-10)
    assert not fit.success
    assert fit.projected_score_norm > 1e-5


@pytest.mark.parametrize("x", [np.eye(5), np.ones((5, 2))])
def test_reml_rejects_saturated_or_rank_deficient_design(x):
    with pytest.raises(ValueError, match="degrees of freedom|full column rank"):
        optimize_variance_components(*_optimizer_example(), covariates=x)


def test_optimizer_logging_preserves_fit_and_reports_progress():
    import io
    import logging

    y, additive, interaction = _optimizer_example()

    def fit(logger=None):
        return optimize_variance_components(
            y,
            additive,
            interaction,
            initial=VarianceComponents(0.05, 0.05, 0.05),
            maxiter=12,
            logger=logger,
        )

    silent = fit()
    for level in (logging.INFO, logging.DEBUG):
        stream = io.StringIO()
        logger = logging.Logger("optimizer-test", level)
        handler = logging.StreamHandler(stream)
        logger.addHandler(handler)
        logged = fit(logger)
        logger.removeHandler(handler)
        handler.close()
        np.testing.assert_array_equal(logged.variance_components.as_array(), silent.variance_components.as_array())
        assert logged.log_likelihood == silent.log_likelihood
        assert logged.n_iterations == silent.n_iterations
        assert "Evaluating initial likelihood" in stream.getvalue()
        assert "Iteration 1:" in stream.getvalue()
        for iteration in range(1, logged.n_iterations + 1):
            expected = level == logging.DEBUG or iteration == 1 or iteration % 10 == 0
            assert (f"Iteration {iteration}:" in stream.getvalue()) == expected
