# intergalactic

`intergalactic` implements exact regional kernels for the same-haplotype cis-regulatory interaction kernel.

The package targets variance-component models over stacked phased haplotypes. If `H` contains adjacent maternal and paternal haplotype rows and `C` sums each pair back to one diploid individual, the interaction component is

```text
K_H = C Phi(H) Phi(H)^T C^T
```

where `Phi(h) = h ⊗ h` is applied to each physical haplotype. This is not genotype-level GxG:

```text
Phi(C H) Phi(C H)^T
```

because genotype-level GxG includes cross-haplotype maternal-by-paternal terms. Those terms are not the target for cis-regulatory grammar.

See [docs/covariance-model.md](docs/covariance-model.md) for the covariance model and operator identities.

For GTEx-sized cohorts, the CLI calls `build_regional_kernels(linear_arg)` once after region and sample selection. The default mode constructs the haplotype GRM using batched LinearARG products, squares it elementwise before diploid pairing, and caches both diploid kernels. Their combined storage is 16 bytes per individual pair (4 MB for 500 individuals). The standalone additive operator remains available for graph-based products.

The likelihood API evaluates and optimizes the marginal Gaussian model:

```text
y ~ N(X beta, sigma_A^2 K_A + sigma_H^2 K_H + sigma_e^2 I)
```

`gaussian_log_likelihood` evaluates the exact restricted Gaussian log likelihood by dense Cholesky factorization. Supply a full-rank fixed-effect design with fewer columns than samples. Include a constant column if the model needs an intercept. Omitting the design fits a zero-mean Gaussian model.

`optimize_variance_components` fits the model by average-information REML with a bounded trust region. It reports convergence only when the projected score is small. The CLI writes `"method": "AI-REML"` and `"logdet_method": "cholesky"` in the JSON result and exits with status 1 on nonconvergence. Use a fresh output directory when rerunning the GTEx batch script because it skips existing files. The former stochastic and CG options have been removed.

The targeted CLI wraps one regional LinearARG fit:

```bash
intergalactic fit path/to/linear_arg.h5 \
  --region chr1:100000-200000 \
  --phenotype phenotypes.tsv \
  --phenotype-id-column IID \
  --phenotype-column trait \
  --covariates covariates.tsv \
  --covariate-id-column IID \
  --covariate-columns age sex pc1 pc2 \
  --output fit.json
```

Phenotype and covariate tables are loaded with Polars, joined to LinearARG individual IDs by sample key, and exported to arrays only after row order and null checks. When `--region` is supplied, the selected LinearARG block or root bundle is filtered to that interval before kernel construction.
