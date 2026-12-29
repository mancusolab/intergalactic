# pattern: Functional Core

"""Same-haplotype interaction kernels and exact dense AI-REML."""

from importlib.metadata import PackageNotFoundError, version

from .inference import restricted_likelihood_ratio_test as restricted_likelihood_ratio_test
from .likelihood import (
    covariance_operator as covariance_operator,
    gaussian_log_likelihood as gaussian_log_likelihood,
    GaussianLogLikelihood as GaussianLogLikelihood,
    optimize_variance_components as optimize_variance_components,
    VarianceComponentFit as VarianceComponentFit,
    VarianceComponentOperator as VarianceComponentOperator,
    VarianceComponents as VarianceComponents,
)
from .operators import (
    AdditiveHaplotypeKernel as AdditiveHaplotypeKernel,
    build_regional_kernels as build_regional_kernels,
    DiagonalNormalizer as DiagonalNormalizer,
    DiploidHaplotypeMap as DiploidHaplotypeMap,
    InteractionMode as InteractionMode,
    SameHaplotypeInteractionKernel as SameHaplotypeInteractionKernel,
    StandardizedHaplotypeOperator as StandardizedHaplotypeOperator,
    TraceNormalizer as TraceNormalizer,
    VarianceComponentKernel as VarianceComponentKernel,
)

try:
    __version__ = version("intergalactic")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "unknown"
finally:
    del PackageNotFoundError, version
