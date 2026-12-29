# Same-Haplotype Cis-Regulatory Interaction Kernel

Let `H` be the stacked haplotype matrix with adjacent rows for the two haplotypes of each diploid individual. Let `C` be the diploid combiner that sums each adjacent pair.

The additive component is:

```text
K_A = C H H^T C^T
```

The same-haplotype cis-regulatory interaction kernel is:

```text
K_H = C Phi(H) Phi(H)^T C^T
```

where `Phi(h) = h ⊗ h` is applied row-wise to haplotypes. For ordered pairs including self-interactions:

```text
Phi(h_i)^T Phi(h_j) = (h_i^T h_j)^2
```

## Regional construction

Let `G = H H^T`. The default regional builder forms columns of G in batches of up to 64 by applying `H (H^T E)` to columns E of the haplotype identity. With centering enabled, it subtracts the row and column means and adds back the grand mean. This is equivalent to centering the variant columns of H.

The builder sums each adjacent 2-by-2 block of G for the additive kernel and of its elementwise square for the interaction kernel. Only the two diploid matrices persist. Building them requires sample-quadratic storage plus graph workspace. A subsequent kernel product costs O(n²) independently of the number of variants.

For unordered off-diagonal interactions, let Z be the optionally centered haplotype matrix, G = Z Z^T, and S = Z ∘ Z. The haplotype kernel before diploid pairing is

```text
0.5 * (G ∘ G - S S^T)
```

Here ∘ denotes elementwise multiplication. For binary uncentered haplotypes S equals Z. The off-diagonal and explicit block paths temporarily materialize the selected haplotypes in sample batches. Independent block kernels are summed before normalization, excluding cross-block interactions.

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

## Exact AI-REML

Let V be the diploid covariance above and X the supplied n × p fixed-effect design. The design must have full column rank and p < n. There is no implicit intercept. With no covariates, p is zero and all design corrections vanish.

```text
M = X^T V^-1 X
beta_hat = M^-1 X^T V^-1 y
P = V^-1 - V^-1 X M^-1 X^T V^-1
alpha = P y
log L_R = -0.5 [(n-p) log(2 pi) + log|V| + log|M| + y^T P y]
```

This convention omits the design-only constant 0.5 log|X^T X|. Compare restricted likelihoods with the same fixed-effect design and samples.

For each candidate variance vector the evaluator factors V = L L^T and computes a thin QR factorization of L^-1 X = Q R. The two log determinants are twice the sums of the logs of the absolute diagonal entries of L and R respectively. With B = (I - Q Q^T) L^-1, the projection is P = B^T B. The trace terms use all entries of P.

For K_i in (K_A, K_H, I), the variance-scale score and average information are

```text
s_i = 0.5 [alpha^T K_i alpha - tr(P K_i)]
AI_ij = 0.5 (B K_i alpha)^T (B K_j alpha)
```

The optimizer maximizes the local model s^T d - 0.5 d^T AI d over the intersection of the variance bounds and a box trust region. It considers the unconstrained solution and every face, edge and corner of this three-dimensional box. The default lower bound is 1e-10. The ratio of actual to predicted restricted likelihood gain determines acceptance and radius changes.

Step sizes are measured in units of the ordinary least squares residual mean square, floored at the lower bound and machine epsilon. The projected score uses the same scaling and ignores only outward directions at active bounds. A small step alone indicates a stall. Only the projected score test can report success.
