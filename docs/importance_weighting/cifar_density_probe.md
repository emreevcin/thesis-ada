# CIFAR fitted-row and probe density comparison

> **Superseded MIS variant.** This note measures MIS with the reference density fitted on the acquired
> rows only. That variant misread the platform formula, which fits its reference on all post-drift data;
> the thesis reference now fits it on the whole pool ([D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool)).
> The results remain valid as evidence of the variant's in-sample failure at small acquired counts.
> They do not select the reference density. See the [pool-reference check](pool_reference_check.md).

4 November 2026. Exploratory Step 4 diagnostic using one audited
five-class source checkpoint. No CNN optimisation takes place in this
check. The [synthetic check](density_null_check.md) supplies the
known-truth comparison.

## Inputs and computation

Use the [CIFAR probe script](../../scripts/importance_weighting/check_cifar_density.py)
with trial 6961. It checks the training parquet hash against the
source run configuration and the source IDs against the checkpoint run.
The verified training parquet SHA256 is
`694865d6b990e234804f01268586c41e88bcbbb75e20858432c05ad4081aca23`.
The loader reads image bytes only and uses source training IDs and
the three input-shift development acquisition pools. It extracts
penultimate-layer features in evaluation mode using the source
run's deterministic preprocessing.

Draw 800 source fit rows and 800 disjoint source probe rows. Draw
25 or 125 acquired fit rows and the same number of disjoint acquired
probe rows. In the same-source control all four sets are randomly
assigned from the source training inventory without overlap. In the
input conditions only the acquired rows come from their corresponding
development pool. Match the fit and probe count ratios. The nominal
acquired count shares are 3.03% and 13.51%. The source count is reduced
to fit disjoint cohorts in the available inventory.

Use one diagonal Gaussian per group with the same variance floor as
the synthetic check. Fit PCA on the 800 source fit rows once per draw.
Use its first 8, 16 or 32 components, or compare the raw 512 features
as a separate representation. Repeat the sampling ten times within
the same checkpoint and report medians. These repeats share an
inventory and describe draw sensitivity. Source probe rows are
independent of the density fit within a draw. They were available
when training the frozen CNN.

## Saved result

- Trial 6961, 6000 unique feature rows, device mps
- Checkpoint SHA256 b996462b283abafecb2f0726f0e0dec389b3af9b3d67ce51c351dd468fae7e36
- Source manifest SHA256 163c96b471589651384a61faad0b22979e10db23928b399fbf60691021bf81d2
- Update development manifest SHA256 b44b823f4ed022b480f4bedb01646060be31ce67685d2c34a62f909850d31875

| Condition | Acquired | Dimension | Rows | Acquired share | ESS share |
|---|---:|---:|---|---:|---:|
| 0 | 25 | 8 | fit | 5.10% | 49.59% |
| 0 | 25 | 8 | probe | 3.22% | 53.11% |
| 0 | 25 | 16 | fit | 6.71% | 33.37% |
| 0 | 25 | 16 | probe | 2.83% | 36.83% |
| 0 | 25 | 32 | fit | 12.03% | 19.88% |
| 0 | 25 | 32 | probe | 2.48% | 23.32% |
| 0 | 25 | 512 | fit | 16.11% | 18.12% |
| 0 | 25 | 512 | probe | 2.94% | 16.18% |
| 0.6 | 25 | 8 | fit | 6.75% | 49.14% |
| 0.6 | 25 | 8 | probe | 4.56% | 49.56% |
| 0.6 | 25 | 16 | fit | 10.55% | 24.35% |
| 0.6 | 25 | 16 | probe | 3.95% | 28.98% |
| 0.6 | 25 | 32 | fit | 17.27% | 14.47% |
| 0.6 | 25 | 32 | probe | 3.73% | 20.18% |
| 0.6 | 25 | 512 | fit | 19.01% | 15.16% |
| 0.6 | 25 | 512 | probe | 2.32% | 14.77% |
| 1 | 25 | 8 | fit | 10.31% | 28.92% |
| 1 | 25 | 8 | probe | 6.58% | 31.27% |
| 1 | 25 | 16 | fit | 15.87% | 17.03% |
| 1 | 25 | 16 | probe | 8.33% | 19.91% |
| 1 | 25 | 32 | fit | 25.22% | 11.74% |
| 1 | 25 | 32 | probe | 8.84% | 15.51% |
| 1 | 25 | 512 | fit | 22.93% | 13.24% |
| 1 | 25 | 512 | probe | 6.39% | 12.34% |
| same_source | 25 | 8 | fit | 5.07% | 54.84% |
| same_source | 25 | 8 | probe | 3.25% | 54.67% |
| same_source | 25 | 16 | fit | 8.52% | 30.15% |
| same_source | 25 | 16 | probe | 3.07% | 33.38% |
| same_source | 25 | 32 | fit | 12.34% | 19.72% |
| same_source | 25 | 32 | probe | 2.36% | 24.19% |
| same_source | 25 | 512 | fit | 18.19% | 16.31% |
| same_source | 25 | 512 | probe | 2.85% | 14.60% |
| 0 | 125 | 8 | fit | 14.72% | 87.43% |
| 0 | 125 | 8 | probe | 13.79% | 88.13% |
| 0 | 125 | 16 | fit | 16.85% | 73.30% |
| 0 | 125 | 16 | probe | 13.56% | 78.44% |
| 0 | 125 | 32 | fit | 20.64% | 53.11% |
| 0 | 125 | 32 | probe | 13.65% | 61.66% |
| 0 | 125 | 512 | fit | 27.38% | 35.10% |
| 0 | 125 | 512 | probe | 14.45% | 35.58% |
| 0.6 | 125 | 8 | fit | 19.59% | 70.66% |
| 0.6 | 125 | 8 | probe | 17.50% | 71.74% |
| 0.6 | 125 | 16 | fit | 23.57% | 54.84% |
| 0.6 | 125 | 16 | probe | 19.15% | 60.62% |
| 0.6 | 125 | 32 | fit | 27.94% | 43.60% |
| 0.6 | 125 | 32 | probe | 18.95% | 51.23% |
| 0.6 | 125 | 512 | fit | 32.94% | 33.06% |
| 0.6 | 125 | 512 | probe | 20.18% | 32.22% |
| 1 | 125 | 8 | fit | 27.74% | 49.09% |
| 1 | 125 | 8 | probe | 24.53% | 51.48% |
| 1 | 125 | 16 | fit | 34.04% | 38.22% |
| 1 | 125 | 16 | probe | 28.43% | 42.85% |
| 1 | 125 | 32 | fit | 38.08% | 33.07% |
| 1 | 125 | 32 | probe | 29.46% | 38.71% |
| 1 | 125 | 512 | fit | 36.44% | 32.27% |
| 1 | 125 | 512 | probe | 28.24% | 31.31% |
| same_source | 125 | 8 | fit | 15.22% | 85.65% |
| same_source | 125 | 8 | probe | 13.37% | 86.62% |
| same_source | 125 | 16 | fit | 17.53% | 68.61% |
| same_source | 125 | 16 | probe | 13.23% | 73.17% |
| same_source | 125 | 32 | fit | 21.06% | 53.65% |
| same_source | 125 | 32 | probe | 13.51% | 61.08% |
| same_source | 125 | 512 | fit | 26.48% | 35.52% |
| same_source | 125 | 512 | probe | 13.15% | 35.05% |

## Interpretation

- With 25 pseudo-acquired rows and 32 components in the same-source
  control, the median share is 12.34% on the fitted rows and 2.36%
  on separate probe rows. The corresponding ESS shares are 19.72%
  and 24.19%. This shows that the phenomenon from the synthetic
  diagnostic can also occur in actual CNN features.
- The same-source comparison at eight components has a smaller gap
  and higher ESS. At 125 acquired rows the fitted versus probe gap
  generally narrows. The results support comparing low-dimensional
  settings with held-out checks before selecting the density recipe.
- In the full input-shift condition, the 25-row, 32-component fit
  assigns 25.22% to the acquired group. The probe assigns 8.84%,
  which remains above the same-source probe result. This is
  descriptive evidence of a shift signal alongside fit sensitivity.
  The probe is not a true density-ratio oracle.
- These are fit diagnostics at one checkpoint, reduced source count
  and random acquisition. Model order, covariance settings, projection,
  train–probe composition and sampling variability can affect the
  results. The output does not select a final setting or show a CNN
  accuracy effect.

## Repeat across the other saved source checkpoints

Use the same diagnostic and the matching 0.003 source checkpoints and
development manifests for 6960 and 6962. The same-source fit-to-probe
gap has the same direction in all three checkpoint/split combinations.
Report the three combinations separately. They draw from the same
CIFAR inventory and are not independent datasets.

| Checkpoint trial | Same-source fit α | Same-source probe α | Full input-shift fit α | Full input-shift probe α |
|---:|---:|---:|---:|---:|
| 6960 | 11.92% | 3.29% | 16.99% | 3.81% |
| 6961 | 12.34% | 2.36% | 25.22% | 8.84% |
| 6962 | 13.13% | 2.09% | 16.36% | 5.05% |

This table fixes the acquired count at 25 and the PCA dimension at 32.
At 6960 the full-shift probe is only 0.52 points above the same-source
probe. This limits any claim that the fitted share provides a stable
measure of drift severity. Report the fit and probe gaps separately.

| Trial | Checkpoint SHA256 | Source manifest SHA256 | Update development manifest SHA256 |
|---:|---|---|---|
| 6960 | `06e00f899be95bd342ad807087c471b91d3434d3c848ea9a00aa93cff3f58375` | `009043d53b67af636929af645cf42b301516779549e506b2300c169d96a390eb` | `30ba3c8afcc598fb6c1f0bbd2e7183c00dcc0407b90bef3adc92a39fa4b79ec7` |
| 6962 | `92ee8a0f9afe0dac66465856b04064fec47ca9c350b4243e1522cc820b23762e` | `ccb549a7fbfb130ab5bb2973c567498062ea80fcab7db750952316df2b49531c` | `c7c94c40f4d5af5292992cc0141018cf3866fce373a50674316e22774e06f9a6` |
