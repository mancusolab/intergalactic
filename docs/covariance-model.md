# Same-Haplotype Cis-Regulatory Interaction Kernel

Let `H` be the stacked haplotype matrix with adjacent rows for the two haplotypes of each diploid individual. Let `C` be the diploid combiner that sums each adjacent pair.

Before standardization or kernel scaling, the additive component is:

```text
K_A = C H H^T C^T
```

The same-haplotype cis-regulatory interaction kernel is:

```text
K_H = C Phi(H) Phi(H)^T C^T
```

Each row of `Phi(H)` contains the products `h_i h_j` for `i < j`. With
`m` retained variants this gives `m(m-1)/2` features per haplotype. The
factor of one half removes the duplicate ordering after subtracting self-pairs.

```text
S = H ⊙ H
0.5 * ((H H^T) ⊙ (H H^T) - S S^T)
```

Here `⊙` denotes elementwise multiplication. For binary, uncentered haplotypes, `S = H`. After centering, the squared-feature correction is required; subtracting `H H^T` would give a different kernel.

The exact backend constructs columns of the haplotype Gram matrix in batches:

```text
G[:, B] = H (H^T E_B)
K_H = 0.5 C (G ⊙ G - S S^T) C^T
```

`E_B` selects a small batch of haplotype basis vectors. For centered haplotypes, centering projections are applied before and after the operator products. Variant masks restrict each regulatory block. Construction batches do not partition the interaction model: all cross-variant pairs within a block are retained. Block-local kernels sum the resulting individual kernels.

The individual kernel is cached once and reused throughout likelihood evaluation. There is no variant-square identity, weighted co-carriage matrix, full haplotype matrix, or pair-feature matrix. With `m = 2n` haplotypes, `p` variants, and batch size `b`, construction arrays scale as `O(m² + pb + mb)` plus the LinearARG operator's own workspace. The cached interaction matrix is `O(n²)`. Raw inputs use batches of variant columns for the squared-feature correction.

The additive GRM remains `C H H^T C^T`. Its normalization diagonal is computed from squared column norms of `H^T C^T`, also in batches. Trace and diagonal normalization therefore retain their definitions without constructing a variant-sized identity.

The regional builder collapses the same haplotype Gram matrix before and after squaring, caching both diploid kernels. The CLI uses `--kernel-batch-size` (default 32) to limit simultaneous graph products.

This differs from genotype-level GxG:

```text
Phi(C H) Phi(C H)^T
```

`Phi(C H)` expands dosage genotypes and includes maternal-by-paternal cross terms. The same-haplotype formulation applies interactions before diploid collapse, so interaction features stay on one physical haplotype.

The variance-component covariance operator is:

```text
K = sigma_A^2 K_A + sigma_H^2 K_H + sigma_e^2 I
```

Trace normalization scales a component so `trace(K) / n = 1`. Diagonal normalization applies `D^-1/2 K D^-1/2`, where `D = diag(K)`.

## Default CLI standardization

After aligning phenotype and covariates, let `p_j` be the allele frequency among
retained haplotypes. Remove columns with `p_j=0` or `p_j=1`. Let `M` denote the
remaining variant count and define:

```text
H*[:, j] = (H[:, j] - p_j) / sqrt(p_j (1-p_j))
Z[:, j] = (G[:, j] - 2 p_j) / sqrt(2 p_j (1-p_j))
K_A = C H* H*.T C.T / (2M) = Z Z.T / M
```

`StandardizedHaplotypeOperator` applies this transformation implicitly in forward
and transpose products. It excludes monomorphic columns from its shape. Storage
is linear in variant count plus the current batch, with no dense genotype matrix.
The factor of two accounts for summing two haplotypes per diploid individual.
HWE supplies the reference genotype variance `2p(1-p)`; the program does not test
HWE or assert that every sample satisfies it. The realized mean diagonal need
not be exactly one, and the default additive kernel is not subsequently rescaled.

The standardized binary allele `z_j` satisfies
`z_j² = 1 + c_j z_j`, with `c_j = (1 - 2p_j) / sqrt(p_j (1-p_j))`.
This gives the self-pair correction using one additional weighted Gram
product in haplotype batches. For M polymorphic variants we compute

```text
G = H* H*.T
D[i,j] = G[i,i] + G[j,j] - M
S S.T = H* diag(c²) H*.T + D
B = 0.5 C (G ⊙ G - S S.T) C.T
J = I - 11.T / n
B_centered = J B J
K_H = B_centered / (trace(B_centered) / n)
```

Centering is performed after forming the products and combining haplotypes,
which centers diploid interaction features across individuals. Standardizing
haplotypes alone would not center those features. Kernel normalization occurs before REML
projection and is not repeated in contrast space. A nonpositive interaction
trace raises an error rather than fitting an undefined normalized component.

This inverse-frequency weighting emphasizes rare alleles and pairs involving
them. LD influences pair-feature variance; constituent standardization does not
make all pair features have unit variance. LD can produce overlap
between additive and interaction components. The H×H variance is therefore not
an orthogonal decomposition of purely nonadditive variation.

`--no-standardize` disables frequency scaling. Both paths require at least
two polymorphic variants and exclude self-interactions. In Python, use
`build_regional_kernels(StandardizedHaplotypeOperator(graph))` for the
default CLI convention.
Output records the allele-frequency reference, cohort size, transformations,
interaction mode, and variant counts. Frequencies and thus weights can differ
between genes if missing phenotypes change the retained cohort.

## Likelihood evaluation

The CLI and Python likelihood API both use exact REML.
No intercept is added implicitly. Include a constant covariate if the model
requires an intercept. REML requires a full-column-rank design `X` with `p < n`.

### Restricted likelihood and error contrasts

Following the error-contrast formulation in Searle, Casella, and McCulloch,
[*Variance Components*, Chapter 6](https://onlinelibrary.wiley.com/doi/10.1002/9780470316856.ch6),
construct an orthonormal basis `Q` with `Q.T X = 0` and `Q.T Q = I`.
After an SVD rank check, a complete QR factorization of the column-scaled design supplies this basis. Define:

```text
z = Q.T y
A = Q.T K_A Q
H = Q.T K_H Q
W = sigma_A^2 A + sigma_H^2 H + sigma_e^2 I
P = Q W^-1 Q.T
```

The optimizer projects both cached diploid matrices once per fit. Normalization and centering are
applied to the original component kernels before projection; projected kernels
are not renormalized. The model retains the full additive and same-haplotype
interaction components. Storage is quadratic in sample count, including the
`n` by `n-p` basis and two `(n-p)` by `(n-p)` projected kernels; no variant-square
matrix is constructed. The additive ARG is no longer traversed during REML
iterations.

The reported restricted log likelihood uses the conventional determinant term:

```text
ell_R = -0.5 [(n-p) log(2 pi) + log|V| + log|X.T V^-1 X| + y.T P y]
      = -0.5 [(n-p) log(2 pi) + log|W| + log|X.T X| + z.T W^-1 z]
```

Thus the reported value differs from the orthonormal-contrast log density by
`-0.5 log|X.T X|`, a variance-parameter-independent constant. The direct likelihood API reports `log_determinant` for V and `logdet_fixed_effects` for X.T V^-1 X separately. Rescaling `X` changes that constant,
not the REML estimates. With no covariates, the correction is zero and REML
reduces to zero-mean ML. Do not compare REML likelihoods across different
fixed-effect designs.

For `alpha = P y`, the score and average-information matrix are:

```text
score_i = 0.5 [alpha.T K_i alpha - tr(P K_i)]
AI_ij = 0.5 (K_i alpha).T P (K_j alpha)
```

The optimizer evaluates the score and information in contrast space by
Cholesky factorization of W. Trace terms use every entry of the contrast
precision matrix. The standalone evaluator works in observation space with
a whitened QR decomposition and returns the same restricted likelihood.
After optimization, a triangular solve and scaled least squares recover GLS
fixed effects at the accepted covariance.

### Optimization

The optimizer maximizes the quadratic model `s.T d - 0.5 d.T AI d` within
the intersection of a box trust region and the variance bounds. The default
lower bound for an ordinary fit is 1e-10. The ratio of observed and predicted
likelihood gains controls the radius. Steps use the residual mean square as
a fixed scale. The projected score ignores only outward directions at active
bounds. A stalled step with a large projected score reports failure.

### Restricted likelihood-ratio inference

`intergalactic.inference.restricted_likelihood_ratio_test` tests either the
interaction variance conditional on the additive component (`target="interaction"`)
or both genetic components against residual noise (`target="joint"`). Both models
use the same individuals, covariates, and kernel normalization. The statistic is
`2 (ell_R_full - ell_R_null)`. Fixed-effect determinant constants cancel.

Inference prepares the error contrasts once and caches both projected kernels.
It fits the null and alternative with exact dense Cholesky likelihoods and
analytic variance-component gradients, using nonnegative genetic-component
bounds that include zero. Nested fits use the same AI trust-region solver as ordinary fits, with the interaction fixed at zero for its null and an analytic residual-only solution for the joint null. Multiple starts include the fitted
null; convergence, projected-gradient, positive-residual, nesting, and kernel
identifiability checks must pass before a p-value is reported.

The default API calibration is a **plug-in parametric bootstrap**. For every
replicate, simulate a Gaussian contrast vector under the fitted null covariance
and refit both null and alternative models. With `B` replicates, report
`(1 + count(T_boot >= T_observed)) / (B + 1)`, its approximate Monte Carlo standard
error, and the minimum attainable p-value `1 / (B + 1)`. For example, 199
replicates resolve p-values only down to 0.005. Failed replicate fits make the
p-value unavailable rather than being discarded. A fixed seed makes simulation
reproducible. The composite-null parameter estimates make this an approximate
bootstrap calibration; it is not an exact finite-sample test. Bootstrap refitting
can cost substantially more than one variance-component fit.

The optional `method="asymptotic"` provides a screening approximation for the
single interaction component using a 50:50 mixture of a point mass at zero and
chi-square with one degree of freedom. A zero statistic is assigned p=1. This
option is unavailable for the joint test or when the fitted additive nuisance
component is on or near zero. Even when these checks pass, a growing-information
asymptotic regime is not established by a single genomic kernel, so the mixture
is not guaranteed to be calibrated for this study design. Use bootstrap
calibration for follow-up inference. Boundary variance tests do not generally
follow ordinary chi-square laws; finite-sample distributions can also differ
from familiar mixtures ([Crainiceanu and Ruppert, 2004](https://doi.org/10.1111/j.1467-9868.2004.00438.x)).

These are per-gene p-values. Chromosome or genome scans require a separate
multiple-testing procedure; no adjustment is implicit in the reported values.
