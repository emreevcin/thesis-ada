# Step 4C — Which distribution does each weighting target?

> [!NOTE]
> **Key Findings & Invariance Checks (Governing Reference for Decision [D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool))**
> - **Invariance Law Verified:** Confirmed in code that pool densities $p_S$ and $p_T$ are strictly invariant to the acquisition function and budget (identities verified across all 9 cells).
> - **Distribution Alignment (MMD):** In raw 512 space at $\rho=1$, MIS ($w_i \propto p_T/m$) consistently achieves lower weighted $\text{MMD}^2$ to the pool than Equal weighting across both small and large budgets.
> - **Boundary Behavior:** At 100% pool acquisition ($B = N_P = 2,500$), all acquisition functions converge to the identical pool set, and weights mathematically collapse to identical values across selectors.

> **Terms.** A *budget* of 25 (or 250, 1,000, 2,000) means the number of pool images whose labels are bought
> and added to the update. It sets β = n_A / (n_S + n_A). No density is fitted on these images. p_S is fitted on
> the 2,000 source training rows and p_T on the whole unlabelled pool (2,000 development images), as on the
> platform, where the reference density comes from all post-drift data ([D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool)).
> The acquired images only receive weights from these two densities. The 4C invariance check confirms in code
> that the densities do not change with the budget or with which images are acquired. A density fitted on 25
> images appears only as the superseded variant, whose errors are artefacts of the small sample.

5 November 2026. Ready for owner review. Weight and feature-distribution diagnostics only: no CNN was updated and no accuracy was measured. Platform elements were questioned before use; see the [platform mapping](platform_mapping.md).

## Design

[check_reference_targets.py](../../scripts/importance_weighting/check_reference_targets.py) uses repeats 1–3 (frozen LR-0.003 checkpoints), the rho 0, 0.6 and 1 development pools (2,000 images each) and budgets of 25, 250, 1,000 and 2,000 labels.

**Acquisition functions** (label-free; for 4C diagnosis only — the thesis acquisition set is still open):
- Random: five nested draws.
- Entropy top-k: the source model's predictive entropy.
- k-center greedy core-set (Sener and Savarese, 2018): centres start at the labelled source rows; distances on the raw 512 features.

**Weights** come from the runner's own code: Equal, IW, MIS and MIS split with the PCA-8 diagonal density (D-11), and MIS and MIS split with the raw-512 Ledoit–Wolf cross-fitted density.

Owner requirements:
- Random representativeness is reported but is not a pass/fail condition.
- MMD is the primary closeness measure; weighted domain AUC is secondary.
- Both are measured in the PCA-8 space and in the raw 512 space.
- 2,000 labels is a boundary test.
- p_S and p_T must not change with the acquisition function.

## Evidence

**1. Invariance and boundary (asserted in code).** In all 9 repeat × condition cells:
- every row keeps the same log p_S and log p_T under every acquisition function and budget (for both densities);
- at 2,000 labels all three acquisition functions select the same set and give identical weights for all six arms (relative tolerance 1e-12).

[checks.csv](../../results/summary/importance_weighting/reference_targets/checks.csv)

**2. Representativeness of the acquired rows.** Raw-512 MMD² ×1000 between the acquired rows and the pool, median of repeats. Condition makes little difference.

| Budget | Random | Entropy | k-center |
|---:|---:|---:|---:|
| 25 | 14–16 | 24–28 | 85–113 |
| 250 | 1.3 | 7–8 | 31–32 |
| 1,000 | 0.2 | 3.9–4.3 | 7.6–8.4 |

At rho 0.6 the pool has 60% unseen fine types. Entropy selects 88% unseen at 25 labels and 79% at 250; k-center selects 80% and 79%; Random selects 60–64%. The class total-variation distance from the pool is 0.32–0.40 for entropy and k-center at 25 labels, against 0.12–0.16 for Random. Both selective functions miss one class at 25 labels.

Random's own MMD at 25 labels is not zero (14–16). Small samples are not perfectly representative even without selection bias, which is why this is not a pass/fail condition.

![Acquired representativeness](../../figures/importance_weighting/reference_targets/acquired_representativeness.png)

*Top: MMD² between the acquired rows and the pool (raw 512). Bottom: share of unseen fine types among the acquired rows; dotted lines show the pool share. Panels: acquisition function. Colour: condition. Median over three repeats.*

**3. How close is each weighted training set to the pool?** Weighted MMD² ×1000 between the weighted source + acquired set and the pool. Raw 512 space, rho 1:

| Acquisition | Labels | Equal | IW | MIS (PCA 8) | MIS split (PCA 8) | MIS (raw 512) |
|---|---:|---:|---:|---:|---:|---:|
| Random | 25 | 5.89 | 5.11 | 4.97 | 5.80 | 3.21 |
| Random | 1,000 | 2.65 | 2.80 | 2.03 | 1.78 | 0.66 |
| Entropy | 250 | 4.88 | 4.65 | 3.82 | 3.45 | 1.66 |
| k-center | 250 | 5.49 | 3.76 | 3.11 | 5.56 | 3.86 |
| k-center | 1,000 | 3.97 | 2.33 | 1.22 | 3.79 | 3.42 |
| any (whole pool) | 2,000 | 1.50 | 1.72 | 1.23 | 0.91 | 0.32 |

![Weighted MMD, raw 512](../../figures/importance_weighting/reference_targets/weighted_mmd_raw512.png)

*Weighted MMD² to the pool in the raw 512 space. Rows: condition. Columns: acquisition. Colour: arm. Solid: PCA-8 density. Dashed: raw-512 cross-fitted density. Median over three repeats; band: range.*

![Weighted MMD, PCA 8](../../figures/importance_weighting/reference_targets/weighted_mmd_pca8.png)

*Same layout, measured in the PCA-8 space.*

Findings:
- **Under drift, MIS (PCA 8) moves the training set towards the pool under all three acquisition functions.** At rho 0.6 and 1 it has lower MMD than Equal at every budget below the whole pool, in both spaces.
- **At small budgets, MIS's gain comes from reweighting the source rows, not from the acquired share.** At 25 Random labels, MIS split is no closer to the pool than Equal (5.80 against 5.89), while MIS is (4.97). With β near 1%, moving group share changes little. IW behaves like MIS (5.11) because MIS ≈ IW on source rows when β is small. The share-versus-within-group contrast therefore needs larger budgets to say anything; at 1,000 labels MIS split catches up (1.78).
- **Selective acquisition changes the weight on the acquired rows.** At rho 1 and 25 labels, MIS (PCA 8) gives entropy-selected rows an acquired share α of 4.6% and Random rows 2.3%. It gives k-center rows 1.1%, the count share: k-center picks pool outliers where p_T is low. This is the practical, not unbiased, behaviour that D-10 anticipates for selective acquisition.
- **The raw-512 variant is the closest under Random drift but harms elsewhere.**
  - Under Random drift it is closest to the pool (0.66 at rho 1 and 1,000 labels).
  - At rho 0 it is farther from the pool than Equal at every acquisition and budget (raw-512 space: 0.53 against 0.33 at Random 25; 0.31 against 0.09 at 2,000). This repeats the 4B null-noise finding.
  - Under k-center at rho 0.6 it is worse than Equal at 250 and 1,000 labels (3.34 against 2.30; 2.77 against 2.11).
- **The PCA-8 space flatters the PCA-8 density.** The improvements of MIS (PCA 8) look larger in the PCA-8 space than in the raw 512 space. At rho 0.6, k-center, 1,000 labels, MIS reduces MMD 5.4-fold in PCA 8 and 3.5-fold in raw 512. At entropy, 250 labels, it improves in PCA 8 (4.27 → 3.46) but not in raw 512 (1.87 → 1.87). The owner's request to measure both spaces is borne out: an 8D view alone overstates the correction.
- The weighted domain AUC (secondary, PCA-8 space) agrees in direction: [records](../../results/importance_weighting/reference_targets/records.csv).

**4. Platform-like BIC model choice (information only).** A held-out BIC over GMMs with 1–5 components chooses 4–5 full-covariance components in PCA 8, and 5 diagonal components (the top of the grid) on raw 512. 4B showed that such multi-component models concentrate the weights under exact nulls (ESS 15–20%). BIC rewards fitting each density, not keeping the ratio of two fitted densities stable. Copying the platform's selection rule would therefore pick models that fail the thesis null checks. It is not adopted. [bic_choice.csv](../../results/summary/importance_weighting/reference_targets/bic_choice.csv)

## Estimand statement (evidence-based)

| Acquisition | Equal | IW | MIS (PCA 8, D-10/D-11) | MIS split |
|---|---|---|---|---|
| Random | Source + acquired mixture | Source reweighted towards the pool; acquired rows unweighted | Balance heuristic for the pool. Under drift it brings the training set closer to the pool, mostly through the source rows at small budgets. | Same group shares as MIS, uniform within groups. At small budgets it is close to Equal. |
| Selective (entropy, k-center) | Mixture with selection-biased acquired rows | Same as Random for the source rows; acquired bias kept | Practical pool-informed weighting, **not an unbiased correction**. It still reduces the distance to the pool, but the acquired weights depend on where the selector samples. | As MIS for the shares |
| Whole pool (2,000) | No selection bias; identical for all selectors | Same | Same | Same |

## Self-normalised weights (owner question)

Our final weights are already self-normalised over the full update: mean-one weights equal N × (w / Σw). Normalising to a sum of 1, as the platform's option does, multiplies every weight by the same constant 1/N:
- The full-data objective has the same minimiser and the same value if the sum-to-1 weights are summed over all rows: Σ (w/Σw) ℓ = (1/N) Σ w_mean-one ℓ.
- α and ESS are unchanged; both are scale-invariant (tested in `test_row_order_scaling_and_empty_groups`).

The difference appears only in minibatch SGD:
- **Sum-to-1 weights with the same `batch.mean()`** do not give the same numerical loss.
  - The loss and its gradient are both N times smaller, with N = 2,025–4,000. The measured ratio is exactly 1/N.
  - With momentum SGD and weight decay, the resulting step equals the current step at learning rate / N **and** weight decay × N, not at learning rate / N alone.
  - The scale would differ by budget and weight decay would gain relative weight: a confound.
  - Test: `test_sum_one_weights_with_batch_mean_shrink_loss_and_gradient`.
- **Self-normalising inside each batch** (Σ_batch w ℓ / Σ_batch w) gives every batch the same total influence whatever its weights are. It partly cancels the weighting and makes the gradient scale random from step to step. The 4A worked step shows the difference: 19/7 against 2.85 (negative control in `test_validation_plan_worked_step`).
- **Sum reduction with sum-to-1 weights** reproduces the current update up to a constant learning-rate factor, so it adds nothing.

Conclusion: converting is neither easier nor safer. The current implementation already is the self-normalised estimator at the objective level. No change is proposed.

## Findings carried to Step 6 (owner, 5 November 2026)

Use these two findings when interpreting RQ1 and RQ2 in Step 6:
1. **Active acquisition need not represent the pool.** At rho 0.6 the pool is 60% unseen fine types. Random selects 60–64% unseen, entropy 88% and k-center 80% at 25 labels. The acquisition functions therefore build genuinely different labelled subsets. Whether this changes CNN accuracy is an RQ1 measurement.
2. **The effects of MIS and MIS split can separate.** At 25 labels MIS lowers the MMD to the pool more than Equal does, while MIS split stays close to Equal. At small budgets, row-level reweighting of the source images may therefore matter more than changing the group share. Two cautions apply:
   - this is closeness of feature distributions, not CNN accuracy;
   - improvements seen in the 8D space can shrink or disappear in the raw 512 space (entropy, 250 labels, rho 0.6).

## Pool size: 2,000 development versus 2,500 main images

The development pool holds 80% as many images as the main pool. [check_pool_size.py](../../scripts/importance_weighting/check_pool_size.py) mimics the ratio: p_T is fitted on a random 80% (1,600) or all 2,000 development images, with the same source, acquired rows and budgets. 3 repeats × 3 conditions × 3 subset seeds × 3 budgets.

| Arm | Spearman of weights, median (minimum) | Largest \|Δα\| | Largest \|ΔESS\| |
|---|---|---:|---:|
| MIS, PCA 8 | 0.997 (0.914) | 0.22 pp | 1.7 pp |
| IW, PCA 8 | 0.996 (0.887) | 0.44 pp | 1.8 pp |
| MIS, raw 512 cross-fitted | 0.90 (0.75) | 5.6 pp | 18 pp |

For the PCA-8 density the pool-size difference is negligible. The raw-512 weights depend on it: the ESS is about 9 pp higher with the larger pool, and row-level weights change materially. Development evidence on raw 512 may therefore not transfer to the 2,500-image main pool. This limitation is added to the [density-variant protocol](density_variant_comparison.md). In the main runs both densities are refitted on the 2,500-image pool.
[pool_size_sensitivity.csv](../../results/summary/importance_weighting/pool_size/pool_size_sensitivity.csv)

## Decision required

1. Accept the estimand statement above, including that under selective acquisition MIS is reported as a practical weighting, not an unbiased correction.
2. Note for the frozen [density-variant comparison](density_variant_comparison.md): it uses Random acquisition only. 4C shows the raw-512 variant moving away from the pool under k-center at rho 0.6 and under every selector at rho 0. A Random-only win would therefore not extend automatically to selective acquisition; that question belongs to 6A.
3. Keep mean-one weights with batch-mean loss (no self-normalisation change).
4. Do not adopt the platform's BIC model selection.

Close 4C and open 4D (data access and weight flow).
