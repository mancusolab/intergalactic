# pattern: Functional Core

"""Construct diploid genetic kernels from adjacent pairs of phased haplotypes."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from scipy.sparse.linalg import aslinearoperator, LinearOperator

from .kernels import (
    adjacent_haplotype_from_individual,
    adjacent_individual_from_haplotype,
    as_column_matrix,
    InteractionMode,
    normalize_interaction_mode,
    validate_haplotype_count,
)


class KernelOperator(Protocol):
    """Protocol for kernels used by [`intergalactic.operators.VarianceComponentKernel`][]."""

    shape: tuple[int, int]

    def matvec(self, values: npt.ArrayLike) -> npt.NDArray[np.number]:
        """Apply the kernel to a vector."""

    def matmat(self, values: npt.ArrayLike) -> npt.NDArray[np.number]:
        """Apply the kernel to one or more vectors."""


@dataclass(frozen=True)
class TraceNormalizer:
    """Normalize a kernel so $\\operatorname{tr}(K) / n = 1$."""


@dataclass(frozen=True)
class DiagonalNormalizer:
    """Normalize a kernel to unit diagonal with $D^{-1/2}KD^{-1/2}$."""


Normalization = TraceNormalizer | DiagonalNormalizer | bool | None


class _CallableLinearOperator(LinearOperator):
    def __init__(
        self,
        *,
        shape: tuple[int, int],
        dtype: npt.DTypeLike = np.float64,
        matvec: Callable[[npt.ArrayLike], npt.NDArray[np.number]],
        matmat: Callable[[npt.ArrayLike], npt.NDArray[np.number]],
        rmatvec: Callable[[npt.ArrayLike], npt.NDArray[np.number]] | None = None,
        rmatmat: Callable[[npt.ArrayLike], npt.NDArray[np.number]] | None = None,
    ) -> None:
        super().__init__(np.dtype(dtype), shape)
        self._matvec_callable = matvec
        self._matmat_callable = matmat
        self._rmatvec_callable = rmatvec
        self._rmatmat_callable = rmatmat

    def _matvec(self, x: npt.ArrayLike) -> npt.NDArray[np.number]:
        return self._matvec_callable(x)

    def _matmat(self, X: npt.ArrayLike) -> npt.NDArray[np.number]:
        return self._matmat_callable(X)

    def _rmatvec(self, x: npt.ArrayLike) -> npt.NDArray[np.number]:
        if self._rmatvec_callable is None:
            return super()._rmatvec(x)
        return self._rmatvec_callable(x)

    def _rmatmat(self, X: npt.ArrayLike) -> npt.NDArray[np.number]:
        if self._rmatmat_callable is None:
            return super()._rmatmat(X)
        return self._rmatmat_callable(X)


class StandardizedHaplotypeOperator(LinearOperator):
    """Implicit (H - p) / sqrt(p(1-p)), excluding monomorphic columns.

    Frequencies are estimated from the supplied haplotype rows. Supply the
    retained cohort's rows to use the analysis cohort as the frequency reference.
    Input must represent phased 0/1 alleles, not previously scaled features.
    """

    def __init__(self, linear_arg: LinearOperator) -> None:
        """Compute frequencies and polymorphic variant indices after sample selection."""
        self.base = aslinearoperator(linear_arg)
        rows, variants = self.base.shape
        if rows == 0 or variants == 0:
            raise ValueError("haplotype standardization requires samples and variants")
        frequencies = np.asarray(self.base.T @ np.ones(rows), dtype=np.float64).ravel() / rows
        if not np.all(np.isfinite(frequencies)) or np.any((frequencies < 0) | (frequencies > 1)):
            raise ValueError("haplotype allele frequencies must be finite and between zero and one")
        self.variant_indices = np.flatnonzero((frequencies > 0) & (frequencies < 1))
        self.n_monomorphic = variants - len(self.variant_indices)
        if not self.variant_indices.size:
            raise ValueError("no polymorphic variants remain in the retained individuals")
        self.allele_frequencies = frequencies[self.variant_indices]
        self._inverse_sd = 1 / np.sqrt(self.allele_frequencies * (1 - self.allele_frequencies))
        super().__init__(np.dtype(np.float64), (rows, len(self.variant_indices)))

    def _matmat(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        scaled = self._inverse_sd[:, None] * np.asarray(X, dtype=np.float64)
        weights = np.zeros((self.base.shape[1], scaled.shape[1]), dtype=np.float64)
        weights[self.variant_indices] = scaled
        return np.asarray(self.base @ weights, dtype=np.float64) - (self.allele_frequencies @ scaled)[None, :]

    def _rmatmat(self, X: npt.ArrayLike) -> npt.NDArray[np.float64]:
        matrix = np.asarray(X, dtype=np.float64)
        values = np.asarray(self.base.T @ matrix, dtype=np.float64)[self.variant_indices]
        values -= self.allele_frequencies[:, None] * matrix.sum(axis=0, keepdims=True)
        return self._inverse_sd[:, None] * values

    def _matvec(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]:
        return self._matmat(np.asarray(x).reshape(-1, 1)).ravel()

    def _rmatvec(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]:
        return self._rmatmat(np.asarray(x).reshape(-1, 1)).ravel()


class ConcatenatedHaplotypeOperator(LinearOperator):
    """Column concatenation of phased blocks with identical haplotype row order.

    Products preserve cross-block interactions when a kernel is constructed from
    the combined operator. The caller must verify sample identities and order.
    """

    def __init__(self, blocks: Iterable[LinearOperator], *, iids: Iterable[str]) -> None:
        """Join adjacent variant ranges in the supplied order."""
        self.blocks = tuple(aslinearoperator(block) for block in blocks)
        if not self.blocks:
            raise ValueError("at least one haplotype block is required")
        n_rows = self.blocks[0].shape[0]
        if any(block.shape[0] != n_rows for block in self.blocks):
            raise ValueError("haplotype blocks must have identical row counts")
        self.iids = list(iids)
        self._offsets = np.cumsum([0, *(block.shape[1] for block in self.blocks)])
        dtype = np.result_type(*(block.dtype or np.float64 for block in self.blocks))
        super().__init__(dtype, (n_rows, int(self._offsets[-1])))

    def _matmat(self, X: npt.ArrayLike) -> npt.NDArray[np.number]:
        matrix = np.asarray(X)
        result = np.zeros((self.shape[0], matrix.shape[1]), dtype=np.result_type(self.dtype, matrix.dtype))
        for index, block in enumerate(self.blocks):
            result += block @ matrix[self._offsets[index] : self._offsets[index + 1]]
        return result

    def _matvec(self, x: npt.ArrayLike) -> npt.NDArray[np.number]:
        return self._matmat(np.asarray(x).reshape(-1, 1)).ravel()

    def _rmatmat(self, X: npt.ArrayLike) -> npt.NDArray[np.number]:
        return np.concatenate([block.T @ X for block in self.blocks], axis=0)

    def _rmatvec(self, x: npt.ArrayLike) -> npt.NDArray[np.number]:
        return self._rmatmat(np.asarray(x).reshape(-1, 1)).ravel()


@dataclass(frozen=True)
class DiploidHaplotypeMap:
    """Map between adjacent haplotype rows and diploid individual rows.

    The ordering is explicit: rows `(0, 1)` are the two haplotypes for
    individual 0, rows `(2, 3)` are the two haplotypes for individual 1, and so
    on. The first row in each pair may be interpreted as maternal and the second
    as paternal when the upstream haplotype source uses that convention.

    !!! Example

        ```python
        diploid_map = DiploidHaplotypeMap(2)
        diploid_map.haploid_from_diploid([3.0, 5.0])
        # array([3., 3., 5., 5.])
        ```
    """

    n_individuals: int
    haplotype_order: str = "adjacent_maternal_paternal"

    def __post_init__(self) -> None:
        """Require positive sample size and adjacent haplotype pairs."""
        if self.n_individuals <= 0:
            raise ValueError("n_individuals must be positive")
        if self.haplotype_order != "adjacent_maternal_paternal":
            raise ValueError("only adjacent_maternal_paternal haplotype ordering is supported")

    @property
    def shape(self) -> tuple[int, int]:
        """Return the combiner shape `(n_individuals, 2 * n_individuals)`."""
        return (self.n_individuals, 2 * self.n_individuals)

    @property
    def T(self) -> TransposedDiploidHaplotypeMap:
        """Return the transpose map for `C.T @ v` lifting."""
        return TransposedDiploidHaplotypeMap(self)

    @classmethod
    def from_haplotypes(cls, two_n: int) -> DiploidHaplotypeMap:
        """Construct a map from a stacked haplotype row count.

        **Arguments:**

        - `two_n`: Number of stacked haplotype rows.

        **Returns:**

        - A diploid combiner for adjacent haplotype pairs.
        """
        return cls(validate_haplotype_count(two_n))

    def haploid_from_diploid(self, values: npt.ArrayLike) -> npt.NDArray[np.number]:
        """Lift individual-level values with $C^T$.

        **Arguments:**

        - `values`: Vector or matrix with one row per diploid individual.

        **Returns:**

        - Haplotype-level vector or matrix with duplicated adjacent rows.
        """
        return adjacent_haplotype_from_individual(values, n_individuals=self.n_individuals)

    def diploid_from_haploid(self, values: npt.ArrayLike) -> npt.NDArray[np.number]:
        """Collapse haplotype-level values with $C$.

        **Arguments:**

        - `values`: Vector or matrix with one row per haplotype.

        **Returns:**

        - Individual-level vector or matrix formed by summing adjacent pairs.
        """
        return adjacent_individual_from_haplotype(values, n_individuals=self.n_individuals)

    def as_linear_operator(self) -> LinearOperator:
        """Return `C` as a SciPy [`scipy.sparse.linalg.LinearOperator`][].

        **Returns:**

        - Linear operator mapping haplotype rows to diploid rows.
        """
        return _CallableLinearOperator(
            shape=self.shape,
            matvec=self.diploid_from_haploid,
            matmat=self.diploid_from_haploid,
            rmatvec=self.haploid_from_diploid,
            rmatmat=self.haploid_from_diploid,
        )

    def __matmul__(self, values: npt.ArrayLike) -> npt.NDArray[np.number]:
        """Sum each adjacent pair of haplotype rows."""
        return self.diploid_from_haploid(values)


@dataclass(frozen=True)
class TransposedDiploidHaplotypeMap:
    """Transpose view of [`intergalactic.operators.DiploidHaplotypeMap`][]."""

    diploid_map: DiploidHaplotypeMap

    @property
    def shape(self) -> tuple[int, int]:
        """Return the transpose-combiner shape `(2 * n_individuals, n_individuals)`."""
        n_individuals, two_n = self.diploid_map.shape
        return (two_n, n_individuals)

    def __matmul__(self, values: npt.ArrayLike) -> npt.NDArray[np.number]:
        """Repeat each diploid row for both haplotypes."""
        return self.diploid_map.haploid_from_diploid(values)


class _BaseKernel:
    shape: tuple[int, int]
    _trace_scale: float
    _diagonal_scale: npt.NDArray[np.float64] | None

    def _raw_matmat(self, values: npt.ArrayLike) -> npt.NDArray[np.number]:
        raise NotImplementedError

    def _raw_diagonal(self) -> npt.NDArray[np.float64]:
        raise NotImplementedError

    def _normalization_vectors(self, normalization: Normalization) -> tuple[float, npt.NDArray[np.float64] | None]:
        if normalization is True:
            normalization = TraceNormalizer()
        if normalization in (None, False):
            return 1.0, None
        diagonal = np.asarray(self._raw_diagonal(), dtype=np.float64)
        if isinstance(normalization, TraceNormalizer):
            trace_scale = float(diagonal.sum() / diagonal.shape[0])
            if trace_scale <= 0.0:
                raise ValueError("cannot trace-normalize a kernel with non-positive trace")
            return trace_scale, None
        if isinstance(normalization, DiagonalNormalizer):
            if np.any(diagonal <= 0.0):
                raise ValueError("cannot diagonal-normalize a kernel with non-positive diagonal entries")
            return 1.0, 1.0 / np.sqrt(diagonal)
        raise TypeError(f"unsupported normalization: {normalization!r}")

    def _apply_normalized(self, values: npt.ArrayLike) -> npt.NDArray[np.number]:
        matrix, was_vector = as_column_matrix(values, expected_rows=self.shape[1], name="kernel input")
        working = matrix if self._diagonal_scale is None else self._diagonal_scale[:, None] * matrix
        result = self._raw_matmat(working) / self._trace_scale
        if self._diagonal_scale is not None:
            result = self._diagonal_scale[:, None] * result
        return result.ravel() if was_vector else result

    def matvec(self, values: npt.ArrayLike) -> npt.NDArray[np.number]:
        """Apply the kernel to a vector.

        **Arguments:**

        - `values`: Individual-level vector.

        **Returns:**

        - Individual-level kernel-vector product.
        """
        result = self._apply_normalized(values)
        if np.asarray(result).ndim != 1:
            return np.asarray(result).reshape(self.shape[0])
        return result

    def matmat(self, values: npt.ArrayLike) -> npt.NDArray[np.number]:
        """Apply the kernel to one or more vectors.

        **Arguments:**

        - `values`: Individual-level vector or matrix.

        **Returns:**

        - Individual-level kernel product with matching matrix shape.
        """
        result = self._apply_normalized(values)
        if np.asarray(values).ndim == 1:
            return np.asarray(result).reshape(self.shape[0], 1)
        return result

    def as_linear_operator(self) -> LinearOperator:
        """Return this kernel as a SciPy [`scipy.sparse.linalg.LinearOperator`][].

        **Returns:**

        - Linear operator over diploid individual space.
        """
        return _CallableLinearOperator(shape=self.shape, matvec=self.matvec, matmat=self.matmat)


class AdditiveHaplotypeKernel(_BaseKernel):
    """Additive same-window haplotype kernel $K_A = C H H^T C^T$.

    This operator composes a `LinearARG`-compatible haplotype operator with an
    adjacent diploid combiner. It does not materialize the dense haplotype
    matrix for unnormalized products. With standardized haplotypes, use
    `divisor=2*m` and `normalization=False` for the conventional `Z Z.T / m` GRM.
    The divisor is applied before any optional trace/diagonal normalization.
    """

    def __init__(
        self,
        linear_arg: LinearOperator,
        diploid_map: DiploidHaplotypeMap,
        *,
        normalization: Normalization = True,
        center: bool = False,
        batch_size: int = 32,
        divisor: float = 1.0,
    ) -> None:
        """Scale the dosage kernel by a positive divisor before optional normalization."""
        self.linear_arg = aslinearoperator(linear_arg)
        self.diploid_map = diploid_map
        self.center = center
        if not np.isfinite(divisor) or divisor <= 0:
            raise ValueError("additive kernel divisor must be finite and positive")
        self.divisor = float(divisor)
        if not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")
        self.batch_size = batch_size
        self.shape = (diploid_map.n_individuals, diploid_map.n_individuals)
        if self.linear_arg.shape[0] != 2 * diploid_map.n_individuals:
            raise ValueError("linear_arg row count must equal 2 * diploid_map.n_individuals")
        self._column_means: npt.NDArray[np.float64] | None = None
        self._trace_scale, self._diagonal_scale = self._normalization_vectors(normalization)

    def _means(self) -> npt.NDArray[np.float64]:
        if self._column_means is None:
            ones = np.ones(self.linear_arg.shape[0], dtype=np.float64)
            self._column_means = np.asarray(self.linear_arg.T @ ones, dtype=np.float64) / self.linear_arg.shape[0]
        return self._column_means

    def _haplotype_matmat(self, values: npt.NDArray[np.number]) -> npt.NDArray[np.number]:
        result = np.asarray(self.linear_arg @ values)
        if not self.center:
            return result
        centered_means = (self._means() @ values).reshape(1, -1)
        return result - np.ones((self.linear_arg.shape[0], 1), dtype=result.dtype) @ centered_means

    def _haplotype_rmatmat(self, values: npt.NDArray[np.number]) -> npt.NDArray[np.number]:
        result = np.asarray(self.linear_arg.T @ values)
        if not self.center:
            return result
        return result - self._means()[:, None] @ values.sum(axis=0, keepdims=True)

    def _raw_matmat(self, values: npt.ArrayLike) -> npt.NDArray[np.number]:
        matrix, _ = as_column_matrix(values, expected_rows=self.shape[1], name="kernel input")
        haplotype_weights = self.diploid_map.haploid_from_diploid(matrix)
        variant_weights = self._haplotype_rmatmat(haplotype_weights)
        haplotype_result = self._haplotype_matmat(variant_weights)
        return self.diploid_map.diploid_from_haploid(haplotype_result) / self.divisor

    def _raw_diagonal(self) -> npt.NDArray[np.float64]:
        # diag(C H H.T C.T) is the squared norm of each column of H.T C.T.
        n = self.shape[0]
        diagonal = np.empty(n, dtype=np.float64)
        dtype = np.dtype(np.result_type(self.linear_arg.dtype or np.float64, np.float32))
        for start in range(0, n, self.batch_size):
            stop = min(start + self.batch_size, n)
            basis = np.zeros((n, stop - start), dtype=dtype)
            basis[np.arange(start, stop), np.arange(stop - start)] = 1
            weights = self._haplotype_rmatmat(self.diploid_map.haploid_from_diploid(basis))
            diagonal[start:stop] = np.einsum("ij,ij->j", weights, weights)
        return diagonal / self.divisor


def _collapse(gram: np.ndarray) -> np.ndarray:
    """Sum each 2-by-2 block to apply C @ gram @ C.T without building C."""
    n = gram.shape[0] // 2
    return gram.reshape(n, 2, n, 2).sum(axis=(1, 3))


class _CachedKernel(_BaseKernel):
    """Keep the raw matrix and apply the same normalization for every access path."""

    def __init__(self, matrix: np.ndarray, normalization: Normalization) -> None:
        self.matrix = matrix
        self.shape = matrix.shape
        self._trace_scale, self._diagonal_scale = self._normalization_vectors(normalization)

    def to_dense(self) -> np.ndarray:
        """Return the normalized kernel without multiplying by an identity matrix."""
        result = self.matrix / self._trace_scale
        if self._diagonal_scale is not None:
            result *= self._diagonal_scale[:, None] * self._diagonal_scale[None, :]
        return result

    def _raw_diagonal(self) -> np.ndarray:
        return self.matrix.diagonal()

    def _raw_matmat(self, values: npt.ArrayLike) -> np.ndarray:
        return self.matrix @ values


@dataclass(frozen=True)
class _GramBuilder:
    """Build regional products in bounded batches, sharing the haplotype Gram matrix."""

    linear_arg: LinearOperator
    center: bool
    batch_size: int

    def __post_init__(self) -> None:
        if not isinstance(self.batch_size, int) or self.batch_size <= 0:
            raise ValueError("batch_size must be a positive integer")

    def _normalize_blocks(
        self,
        *,
        variant_indices: object | None,
        blocks: object | None,
    ) -> list[npt.NDArray[np.int64]]:
        p = self.linear_arg.shape[1]
        if blocks is None:
            if variant_indices is None:
                return [np.arange(p, dtype=np.int64)]
            blocks = [variant_indices]
        if not isinstance(blocks, Iterable):
            raise TypeError("blocks must be an iterable of one-dimensional variant index arrays")
        normalized = []
        for block in blocks:
            block_array = np.asarray(block, dtype=np.int64)
            if block_array.ndim != 1:
                raise ValueError("each block must be one-dimensional")
            if block_array.size == 0:
                raise ValueError("blocks must not be empty")
            if np.any((block_array < 0) | (block_array >= p)):
                raise ValueError("block variant indices are out of bounds")
            if np.unique(block_array).size != block_array.size:
                raise ValueError("repeated variant indices would introduce self-interactions")
            normalized.append(block_array)
        return normalized

    def _block_gram(self, block: np.ndarray, weights: np.ndarray | None = None) -> npt.NDArray[np.floating]:
        """Construct H_block H_block.T using bounded batches of haplotype basis vectors."""
        rows, variants = self.linear_arg.shape
        dtype = np.dtype(np.float64)
        gram = np.empty((rows, rows), dtype=dtype)
        coefficients = np.zeros(variants, dtype=dtype)
        coefficients[block] = 1.0 if weights is None else weights
        for start in range(0, rows, self.batch_size):
            stop = min(start + self.batch_size, rows)
            basis = np.zeros((rows, stop - start), dtype=dtype)
            basis[np.arange(start, stop), np.arange(stop - start)] = 1
            if self.center:
                basis -= basis.mean(axis=0, keepdims=True)
            weighted = np.asarray(self.linear_arg.T @ basis) * coefficients[:, None]
            columns = np.asarray(self.linear_arg @ weighted)
            if self.center:
                columns = columns - columns.mean(axis=0, keepdims=True)
            gram[:, start:stop] = columns
        return (gram + gram.T) * 0.5

    def _squared_feature_gram(self, block: np.ndarray) -> tuple[np.ndarray, int]:
        """Sum squared-column outer products to remove self pairs, including after centering."""
        rows, variants = self.linear_arg.shape
        dtype = np.dtype(np.float64)
        gram = np.zeros((rows, rows), dtype=dtype)
        polymorphic = 0
        for start in range(0, len(block), self.batch_size):
            indices = block[start : start + self.batch_size]
            selector = np.zeros((variants, len(indices)), dtype=dtype)
            selector[indices, np.arange(len(indices))] = 1
            columns = np.asarray(self.linear_arg @ selector)
            polymorphic += int(np.count_nonzero(np.ptp(columns, axis=0)))
            if self.center:
                columns = columns - columns.mean(axis=0, keepdims=True)
            squared = np.square(columns)
            gram += squared @ squared.T
        return gram, polymorphic

    def matrices(self, block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Remove self-pairs before collapsing haplotypes and count each i < j once."""
        if len(block) < 2:
            raise ValueError("interaction kernels require at least two polymorphic variants")
        gram = self._block_gram(block)
        additive = _collapse(gram)
        if isinstance(self.linear_arg, StandardizedHaplotypeOperator):
            # For binary alleles, Z² = 1 + Z*c, c = (1-2p)/sqrt(p(1-p)).
            # Thus S S.T for S = Z² needs just one more weighted graph product.
            p = self.linear_arg.allele_frequencies[block]
            weights = (1 - 2 * p) ** 2 / (p * (1 - p))
            self_pairs = self._block_gram(block, weights)
            diagonal = gram.diagonal()
            self_pairs += diagonal[:, None] + diagonal[None, :] - len(block)
        else:
            self_pairs, polymorphic = self._squared_feature_gram(block)
            if polymorphic < 2:
                raise ValueError("interaction kernels require at least two polymorphic variants")
        np.square(gram, out=gram)
        gram -= self_pairs
        return additive, 0.5 * _collapse(gram)


def _center_features(matrix: np.ndarray) -> np.ndarray:
    """Center diploid feature columns by double-centering their Gram matrix."""
    means = matrix.mean(axis=0)
    return matrix - (means[:, None] + means[None, :]) + means.mean()


def build_regional_kernels(
    linear_arg: LinearOperator | np.ndarray,
    *,
    interaction_mode: InteractionMode | str = InteractionMode.UNORDERED_OFFDIAG,
    normalization: Normalization = True,
    center: bool = False,
    batch_size: int = 64,
) -> tuple[_CachedKernel, _CachedKernel]:
    """Build additive and distinct-pair kernels from shared haplotype Gram columns.

    Pass a StandardizedHaplotypeOperator for the GTEx convention. Its dosage
    kernel uses divisor 2M and interaction features are centered after pairing.
    Raw inputs use the requested normalization for both kernels.
    """
    graph = aslinearoperator(linear_arg)
    validate_haplotype_count(graph.shape[0])
    builder = _GramBuilder(graph, center, batch_size)
    normalize_interaction_mode(interaction_mode)
    additive, interaction = builder.matrices(np.arange(graph.shape[1]))
    if isinstance(linear_arg, StandardizedHaplotypeOperator):
        additive /= 2 * graph.shape[1]
        return _CachedKernel(additive, None), _CachedKernel(_center_features(interaction), normalization)
    return _CachedKernel(additive, normalization), _CachedKernel(interaction, normalization)


class SameHaplotypeInteractionKernel(_CachedKernel):
    """Cache the exact diploid interaction matrix, summing independent blocks if supplied."""

    def __init__(
        self,
        linear_arg: LinearOperator | np.ndarray,
        diploid_map: DiploidHaplotypeMap,
        *,
        variant_indices: object | None = None,
        blocks: object | None = None,
        interaction_mode: InteractionMode | str = InteractionMode.UNORDERED_OFFDIAG,
        normalization: Normalization = True,
        center: bool = False,
        center_features: bool = False,
        batch_size: int = 32,
    ) -> None:
        """Use one variant selection or sum within-block interactions across blocks."""
        graph = aslinearoperator(linear_arg)
        if graph.shape[0] != 2 * diploid_map.n_individuals:
            raise ValueError("linear_arg row count must equal 2 * diploid_map.n_individuals")
        if variant_indices is not None and blocks is not None:
            raise ValueError("variant_indices and blocks are mutually exclusive")
        normalize_interaction_mode(interaction_mode)
        builder = _GramBuilder(graph, center, batch_size)
        matrix = np.zeros((diploid_map.n_individuals, diploid_map.n_individuals))
        selected = builder._normalize_blocks(variant_indices=variant_indices, blocks=blocks)
        if not any(len(block) >= 2 for block in selected):
            raise ValueError("interaction kernels require at least two polymorphic variants in a block")
        for block in selected:
            if len(block) >= 2:
                matrix += builder.matrices(block)[1]
        if center_features:
            matrix = _center_features(matrix)
        if graph.dtype == np.float32 and not normalization:
            matrix = matrix.astype(np.float32)
        super().__init__(matrix, normalization)


@dataclass(frozen=True)
class VarianceComponentKernel:
    """Variance-component covariance operator.

    This combines additive and same-haplotype interaction components as
    $K = \\sigma_A^2K_A + \\sigma_H^2K_H + \\sigma_e^2I$.
    """

    additive_kernel: KernelOperator
    interaction_kernel: KernelOperator

    def __post_init__(self) -> None:
        """Require matching diploid dimensions for both components."""
        if self.additive_kernel.shape != self.interaction_kernel.shape:
            raise ValueError("additive and interaction kernels must have the same shape")

    @property
    def shape(self) -> tuple[int, int]:
        """Return the diploid covariance shape."""
        return self.additive_kernel.shape

    def matvec(
        self,
        values: npt.ArrayLike,
        *,
        sigma_a2: float,
        sigma_h2: float,
        sigma_e2: float,
    ) -> npt.NDArray[np.number]:
        """Apply $\\sigma_A^2K_A + \\sigma_H^2K_H + \\sigma_e^2I$ to a vector.

        **Arguments:**

        - `values`: Individual-level vector.
        - `sigma_a2`: Additive variance component.
        - `sigma_h2`: Same-haplotype interaction variance component.
        - `sigma_e2`: Residual variance component.

        **Returns:**

        - Individual-level covariance product.
        """
        vector = np.asarray(values)
        return (
            sigma_a2 * self.additive_kernel.matvec(vector)
            + sigma_h2 * self.interaction_kernel.matvec(vector)
            + sigma_e2 * vector
        )
