# Small acquired-density fit on data with known distributions

> **Superseded MIS variant.** This note measures MIS with the reference density fitted on the acquired
> rows only. That variant misread the platform formula, which fits its reference on all post-drift data;
> the thesis reference now fits it on the whole pool ([D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool)).
> The results remain valid as evidence of the variant's in-sample failure at small acquired counts.
> They do not select the reference density. See the [pool-reference check](pool_reference_check.md).

4 November 2026. Step 4 numerical diagnostic. Synthetic evidence for a
failure mechanism. CIFAR feature behaviour and CNN performance remain
open.

## Design

Use the [synthetic check](../../scripts/importance_weighting/check_density_null.py)
with the [reference weight functions](../../src/weights.py). Draw 2,000
source rows and 25 or 125 acquired rows. Draw disjoint probe rows at
the same counts. The null draws every coordinate from a standard
normal. The planted case moves the first acquired coordinate by two
standard deviations. All other coordinates have the same distribution.
Fit separate one-component diagonal Gaussian models by maximum
likelihood with a variance floor of 0.000001. Score the same fit and
probe rows with both models. Compare fitted MIS weights with weights
from the exact generating densities on those rows. Report medians
across 20 draws per setting. Counts approximate the intended small
budgets. The dimensions and variance floor are diagnostic settings.

With exact null densities, every raw weight is one, the acquired
weight share is 25/2,025 or 125/2,125 and ESS is the full row count.
The check asserts these identities. With the planted shift the exact
share depends on the draw and is shown for comparison. The first
coordinates and pseudo-group IDs are shared across dimensions and
shift cases within a draw. All fits and scoring use synthetic
features and no labels.

## Results

| Acquired | Dimension | Shift | Rows | Fitted acquired share | Fitted ESS share | Exact acquired share |
|---:|---:|---:|---|---:|---:|---:|
| 25 | 8 | 0.0 | fit | 2.10% | 60.14% | 1.23% |
| 25 | 8 | 0.0 | probe | 1.21% | 60.81% | 1.23% |
| 25 | 8 | 2.0 | fit | 20.82% | 6.32% | 17.48% |
| 25 | 8 | 2.0 | probe | 16.54% | 6.35% | 17.89% |
| 25 | 32 | 0.0 | fit | 8.97% | 12.53% | 1.23% |
| 25 | 32 | 0.0 | probe | 1.23% | 16.08% | 1.23% |
| 25 | 32 | 2.0 | fit | 34.64% | 3.50% | 17.48% |
| 25 | 32 | 2.0 | probe | 12.45% | 4.29% | 17.89% |
| 25 | 128 | 0.0 | fit | 60.99% | 2.04% | 1.23% |
| 25 | 128 | 0.0 | probe | 0.75% | 1.99% | 1.23% |
| 25 | 128 | 2.0 | fit | 77.69% | 1.65% | 17.48% |
| 25 | 128 | 2.0 | probe | 11.08% | 1.07% | 17.89% |
| 25 | 512 | 0.0 | fit | 99.92% | 1.24% | 1.23% |
| 25 | 512 | 0.0 | probe | 0.00% | 0.15% | 1.23% |
| 25 | 512 | 2.0 | fit | 99.97% | 1.24% | 17.48% |
| 25 | 512 | 2.0 | probe | 0.60% | 0.16% | 17.89% |
| 125 | 8 | 0.0 | fit | 6.41% | 91.21% | 5.88% |
| 125 | 8 | 0.0 | probe | 5.96% | 91.47% | 5.88% |
| 125 | 8 | 2.0 | fit | 38.79% | 15.10% | 38.03% |
| 125 | 8 | 2.0 | probe | 37.59% | 15.52% | 37.55% |
| 125 | 32 | 0.0 | fit | 8.83% | 67.85% | 5.88% |
| 125 | 32 | 0.0 | probe | 5.95% | 67.29% | 5.88% |
| 125 | 32 | 2.0 | fit | 41.67% | 14.09% | 38.03% |
| 125 | 32 | 2.0 | probe | 37.13% | 14.58% | 37.55% |
| 125 | 128 | 0.0 | fit | 21.54% | 27.67% | 5.88% |
| 125 | 128 | 0.0 | probe | 5.97% | 31.40% | 5.88% |
| 125 | 128 | 2.0 | fit | 53.39% | 11.05% | 38.03% |
| 125 | 128 | 2.0 | probe | 35.97% | 11.66% | 37.55% |
| 125 | 512 | 0.0 | fit | 67.57% | 8.65% | 5.88% |
| 125 | 512 | 0.0 | probe | 6.54% | 8.14% | 5.88% |
| 125 | 512 | 2.0 | fit | 80.98% | 7.35% | 38.03% |
| 125 | 512 | 2.0 | probe | 32.13% | 4.97% | 37.55% |

## Interpretation and decision

- At 25 acquired rows and 32 dimensions under the null, the median
  acquired share rises from an exact 1.23% to 8.97% on the fitted rows.
  On independent rows with the same counts it is 1.23%, but median
  ESS is still 16.08% of the available rows. Group share and
  concentration describe distinct outcomes.
- At 25 acquired rows and 512 dimensions, fitted rows receive a median
  acquired share of 99.92% under the null. The independent-probe share
  rounds to 0.00% and ESS is 0.15% of rows. The generating distributions
  are identical. The large fitted share can therefore occur solely
  through estimating and reusing two densities with very unequal
  sample counts.
- The planted shift shows that a valid, strong shift can also lower
  ESS under accurate ratios. An ESS threshold cannot by itself
  separate shift from fit error. Independent probes diagnose
  fit sensitivity. Their ratios are still estimated and can remain
  highly concentrated.
- The experiment uses independent normal coordinates and a single
  diagonal component. It provides neither a final CIFAR feature
  dimension nor a GMM covariance decision. Next, use disjoint
  development cohorts from the same observed feature distribution
  and a real-shift condition. Keep the pseudo-group sizes matched
  where inventory allows and report any reduced-size case separately.
  Compare fit and probe shares and ESS before choosing a density
  recipe. Evaluate each estimator at the same feature dimension
  when comparing log likelihood.
