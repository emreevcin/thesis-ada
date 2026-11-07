# MIS reference density: whole pool versus acquired batch

> [!NOTE]
> **Primary Empirical Basis for Decision [D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool)**
> - **Core Finding:** In synthetic and CIFAR experiments across 21,600 records, fitting reference density $p_A$ on the acquired batch ($B=25$) suffered massive in-sample optimism, inflating acquired weight share $\alpha$ up to $81 \times \beta$ (assigning ~100% weight to acquired rows even under the null).
> - **Empirical Resolution:** Fitting $p_T$ on the whole unlabelled pool ($N_P=2,500$) completely resolved the collapse: under the null ($\rho=0$), pool-reference $\alpha/\beta$ stayed near $1.00$ ($1.10$ median) and ESS stayed at $97.9\%$ ($8\text{D}$ diagonal). Under drift, $\alpha$ scaled smoothly with shift severity.
> - **Decision ([D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool)):** $w(x) = \frac{p_T(x)}{(1-\beta)p_S(x) + \beta p_T(x)}$ where $p_T$ is fitted on the whole unlabelled target pool.

5 November 2026. Step 4 check supporting [D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool). Weight diagnostic only: no CNN was updated and no accuracy was measured.

## Why the reference changed

The MIS formula comes from the drift-adaptation platform ([Fedeli, 2021](https://www.politesi.polimi.it/retrieve/27d18993-28e9-4776-9310-12d099b60ca5/2021_12_FEDELI_Tesi.pdf), §3.1.3, eq. 3.9, and Algorithm 1). After a drift the platform waits for new data — about 300 samples, per the owner. Algorithm 1 then states that the density model "is refit on the last batch", meaning all post-drift data. The platform has no active learning and no acquisition step.

Our earlier implementation fitted that reference density on the acquired batch (25 images at 1% of the pool). That was a misreading. The analogue of "all post-drift data" here is the whole unlabelled target pool. Its features can be used without buying any label.

The balance heuristic needs each group's sampling density in the mixture. The acquired images are drawn from the pool, so their sampling density is $p_T$, exactly so under Random acquisition. The reference is therefore

$$w(x) = \frac{p_T(x)}{(1-\beta)\,p_S(x) + \beta\,p_T(x)}, \qquad \beta = \frac{n_A}{n_S+n_A},$$

applied to source and acquired rows. When $p_T = p_S$, every weight is 1 and $\alpha = \beta$ (tested in `test_weights.py::test_equal_densities_give_unit_mis_weights`).

## Expected failure of the acquired-batch density

When the two datasets have the same distribution, the estimated densities can still give almost all the weight to the acquired images:
- A reliable density model is hard to build from only 25 images, especially in a 512-dimensional feature space.
- The model can over-describe the features of those 25 images and fail to generalise to new images.
- Fitting the GMM and evaluating the density on the same 25 images produces in-sample optimism.

This is expected, and the platform design never asks for it.

## Check

[check_pool_reference.py](../../scripts/importance_weighting/check_pool_reference.py) computes both references on identical rows:
- **Pool reference:** $p_T$ fitted on the whole pool.
- **Acquired reference (superseded):** density fitted on the acquired rows only.

Both use the same source density and the same Random acquired draws.

**Synthetic, known densities.** 2,000 source and 2,000 pool rows, normal coordinates. In the null case both are drawn from the same distribution. In the shift case the pool's first coordinate is moved by 2. One diagonal Gaussian per density, 20 draws, medians.

| Case | Acquired | Dimension | Exact α | Pool reference α | Acquired reference α | Pool ESS share | Acquired ESS share |
|---|---:|---:|---:|---:|---:|---:|---:|
| Null | 25 | 8 | 1.23% | 1.25% | 2.16% | 98.3% | 54.4% |
| Null | 25 | 32 | 1.23% | 1.35% | 9.92% | 93.8% | 11.1% |
| Null | 25 | 512 | 1.23% | 3.04% | 99.91% | 38.1% | 1.2% |
| Null | 250 | 32 | 11.11% | 11.69% | 13.60% | 95.0% | 81.8% |
| Shift 2 | 25 | 8 | 19.86% | 19.51% | 25.49% | 6.5% | 5.2% |
| Shift 2 | 25 | 32 | 18.45% | 18.87% | 38.58% | 6.8% | 3.4% |
| Shift 2 | 25 | 512 | 17.20% | 24.64% | 99.96% | 5.2% | 1.2% |

The exact null ESS share is 100%. The pool reference stays close to the exact values. The acquired reference inflates α even when nothing has shifted.

**CIFAR, frozen source-CNN features.** Three source checkpoints at LR 0.003 (repeats 1–3; development split IDs 6960–6962), with features on Mac MPS FP32. Conditions:
- the input-drift development pools at rho 0, 0.6 and 1 (2,000 images each), against the 2,000 source training rows;
- a same-distribution control: the source training rows split into two random halves of 1,000, one acting as source and one as pool.

Settings:
- PCA fitted on source rows only, at 8, 16 or 32 dimensions, or the raw 512 features;
- 1, 2 or 4 diagonal components, or 1 full-covariance component up to 32 dimensions;
- covariance regularisation 1e-6 or 0.01;
- 10 Random draws at 25, 125 and 250 acquired images.

This gives 21,600 records. All source, pool and acquired fits converged. No target label column was read.

25 acquired images, one component, regularisation 0.01. Values are the median over the three repeats of each repeat's median over draws.

| Condition | β | Setting | Pool reference α | Acquired reference α | Pool ESS share | Acquired ESS share |
|---|---:|---|---:|---:|---:|---:|
| Same distribution | 2.44% | 8D diagonal | 2.60% | 4.06% | 94.2% | 47.9% |
| Same distribution | 2.44% | 32D full | 5.26% | 100.00% | 34.2% | 2.4% |
| rho 0 | 1.23% | 8D diagonal | 1.26% | 2.37% | 97.9% | 41.0% |
| rho 0 | 1.23% | 32D diagonal | 1.37% | 6.96% | 78.9% | 12.3% |
| rho 0 | 1.23% | 32D full | 1.89% | 100.00% | 37.5% | 1.2% |
| rho 0 | 1.23% | 512 diagonal | 2.00% | 7.91% | 20.3% | 15.1% |
| rho 0.6 | 1.23% | 8D diagonal | 1.76% | 2.32% | 71.2% | 48.9% |
| rho 1 | 1.23% | 8D diagonal | 2.46% | 3.62% | 45.3% | 27.2% |

At rho 0, across all dimensions up to 32 and all mixtures, the median α/β is 1.10 for the pool reference (maximum 3.89). It is 6.65 for the acquired reference (maximum 81.00, which is the 1/β bound, i.e. all the weight).

With the pool reference, α rises with the constructed shift (1.26% → 1.76% → 2.46% at 8D diagonal) and ESS falls. The acquired reference is inflated in the null and does not separate shift from fit error. At 125 and 250 acquired images the two references converge: at rho 0, 8D diagonal, α is 5.95% vs 6.71% at 125 and 11.25% vs 11.74% at 250. The difference is concentrated at the smallest budget, as the in-sample explanation predicts.

![Reference density null and shift check](../../figures/importance_weighting/pool_reference/reference_density.png)

*25 acquired images, one Gaussian component, ridge 0.01. Blue filled: p_T fitted on the whole pool (adopted). Grey open: fitted on the acquired images (superseded). Solid: diagonal; dashed: full covariance. Line: median over the three repeats; band: their range.*

[Summary table](../../results/summary/importance_weighting/pool_reference/cifar_summary.csv) ·
[synthetic records](../../results/summary/importance_weighting/pool_reference/synthetic_records.csv) ·
[metadata and hashes](../../results/summary/importance_weighting/pool_reference/cifar_metadata.json).
Run with `python -m scripts.importance_weighting.check_pool_reference synthetic`, then `... cifar <train_parquet> --device mps`.

## What remains for 4B

The pool reference removes the 25-image fit. It does not make every density setting reliable. In the null controls, higher dimensions still raise α above β and lower ESS. At rho 0 the pool reference gives an ESS share of 97.9% at 8D diagonal, 78.9% at 32D diagonal and 20.3% on the raw 512 features. Both densities are fitted and evaluated on the same rows, so some in-sample optimism remains on the source side. 4B chooses the density setting with held-out checks on these null controls.

## Limits

- Random acquisition only. For selective acquisition the acquired rows' sampling density differs from $p_T$, and the reference is an approximation (see the [two-bin test](../../tests/test_weights.py)).
- Weight diagnostics only. They do not show an accuracy effect.
- The three repeats share the CIFAR inventory, so they are not independent datasets.
- The same-distribution control uses 1,000 source rows, so its β differs from the other conditions.
