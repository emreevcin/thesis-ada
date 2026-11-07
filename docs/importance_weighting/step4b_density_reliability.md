# Step 4B — Reliability of the density estimates

> [!NOTE]
> **Governing Evidence for Decision [D-11](../decisions.md#d-11-reference-density-setting-conditional) (Operational Reference Density)**
> - **Evaluation Scope:** 115,551 weight records evaluated across 17 GMM configurations, 2 exact nulls, $\rho \in \{0.6, 1.0\}$, in-sample vs 5-fold cross-fitting, across budgets 25–2,000.
> - **Operational Choice ([D-11](../decisions.md#d-11-reference-density-setting-conditional)):** PCA-8 with 1 diagonal Gaussian was the ONLY setting reliably calibrated under the null ($\alpha/\beta \approx 1.00$, $\text{ESS} \ge 88.8\%$, domain AUC 0.503). All higher-dimensional, full-covariance, or multi-component models collapsed into false-alarm concentration under the null (ESS dropping to 15–58%).
> - **Drift Sensitivity Trade-Off:** While PCA-8 is well-calibrated, it discards higher-order shift signals (domain AUC at $\rho=1$ is 0.65 on PCA-8 vs 0.80 on raw 512). This tension motivated retaining Raw-512 Ledoit-Wolf and Direct Logistic Ratio as candidate remedies evaluated in [density_audit.md](density_audit.md) and Stage 5 ([Decision D-20](../decisions.md#d-20-final-thesis-experiment-plan-8-confirmation-repeats-7-acquisition-candidates-6-stage-sequence-3-device-execution-and-unified-codebase-architecture)).

> **Terms.** A *budget* of 25 (or 250, 1,000, 2,000) means the number of pool images whose labels are bought
> and added to the update. It sets β = n_A / (n_S + n_A). No density is fitted on these images. p_S is fitted on
> the 2,000 source training rows and p_T on the whole unlabelled pool (2,000 development images), as on the
> platform, where the reference density comes from all post-drift data ([D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool)).
> The acquired images only receive weights from these two densities. The 4C invariance check confirms in code
> that the densities do not change with the budget or with which images are acquired. A density fitted on 25
> images appears only as the superseded variant, whose errors are artefacts of the small sample.

5 November 2026. Ready for owner review. Weight diagnostics only: no CNN was updated, and no accuracy or test data was used.

The question is not which GMM gives the highest CNN accuracy. It is whether the densities behind IW, MIS and MIS split are reliable enough to compare those arms fairly. A useful density model must meet two conditions:
- it creates no drift when $p_S = p_T$;
- it detects a known drift.

High ESS alone is not enough: a model that sees no shift also keeps the weights near 1.

## Design

[check_density_reliability.py](../../scripts/importance_weighting/check_density_reliability.py) uses the three frozen five-class source checkpoints at LR 0.003 (repeats 1–3). Features come from Mac MPS FP32. The densities follow [D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool): $p_S$ on source rows and $p_T$ on the whole pool. No target label enters the weights.

| Owner's check | How it was run |
|---|---|
| Null distribution | Two exact nulls: two random halves of the source training rows (images the CNN was trained on), and two random halves of the rho 0 development pool (images the CNN never saw). 1,000 + 1,000 rows each; two split seeds. |
| Held-out density | Each density fitted on all rows and scored on the same rows ("in-sample", the runner's mode), versus 5-fold cross-fitting, where each row is scored by densities fitted without its fold. Two fold seeds. Optimism = in-sample minus cross-fitted mean log likelihood of the same rows. |
| Real shift | Source training rows versus the rho 0.6 and rho 1 development pools (2,000 + 2,000). |
| Dimension / covariance | Source-only PCA to 8, 16 or 32 dimensions with 1, 2 or 4 diagonal components or 1 or 2 full components. Raw 512 features with 1 or 2 diagonal components. Covariance regularisation 0.01. |
| Budget | 25, 125, 250, 500, 1,000, 1,500 and 2,000 acquired images (2,000 = the whole development pool), 10 Random draws each. The null halves stop at 1,000. |
| Reproducibility | EM seeds 0–2 for multi-component fits, two fold seeds, two split seeds and three checkpoints. |

Added checks:
- **Training images versus fresh images.** The CNN was trained on the source rows. Source training rows versus the rho 0 pool therefore tests whether the network's own training set creates an apparent feature shift although the fine types are the same.
- **Label-free drift detection.** The AUC of the cross-fitted log ratio $\log p_T - \log p_S$ for separating pool rows from source rows. A value of 0.5 means no separation.
- **Fine-type audit.** Fine labels are read only after all weights are computed. Within the rho 0.6 pool, the AUC of the same ratio for unseen versus seen fine types.
- **Weight tail.** The share of total weight held by the top 1% of weights.

Result: 115,551 weight records. No fit failed.

## Evidence

Values are medians over checkpoints, split seeds, fold seeds and fit seeds, with ranges in brackets. All values are at 25 acquired images and cross-fitted unless stated otherwise.

**1. Null controls (true $p_S = p_T$).** α/β should be 1, ESS should be close to 100% and the domain AUC 0.5.

| Setting | α/β, source halves | α/β, pool halves | ESS, pool halves | Domain AUC, pool halves |
|---|---:|---:|---:|---:|
| 8D, 1 diagonal | 1.01 | 1.00 | 92.7% [min 88.8%] | 0.503 |
| 8D, 1 full | 0.98 | 0.96 | 76.6% [min 33.6%] | 0.500 |
| 8D, 2 diagonal | 0.93 | 0.90 | 20.8% | 0.500 |
| 16D, 1 diagonal | 1.07 | 1.04 | 81.5% | 0.529 |
| 32D, 1 diagonal | 1.25 | 1.16 | 57.4% | 0.568 |
| 32D, 1 full | 1.17 | 1.00 | 25.0% | 0.536 |
| 512, 1 diagonal | 0.97 | 0.99 | 35.9% | 0.498 |

Every multi-component and every full-covariance model concentrates the weights under an exact null, with ESS shares of 15–58%. The group share α/β can still stay near 1. α/β alone therefore misses this false alarm; ESS under the null catches it. Only 8D with one diagonal component stays near 100%.

![Density settings: null controls, constructed shift and detection](../../figures/importance_weighting/density_reliability/density_settings.png)

*Cross-fitted, 25 acquired images. Rows: α/β, ESS share, domain AUC. Colour: condition (grey = exact null on pool halves; vermillion ramp = source vs rho 0 pool, rho 0.6, rho 1). Dot: median over the three repeats; bar: their range.*

**2. Held-out density.** The optimism is the in-sample minus the cross-fitted log likelihood per image in nats, for the rho 0 pool halves:

| Setting | Source optimism | Pool optimism |
|---|---:|---:|
| 8D, 1 diagonal | 0.021 | 0.024 |
| 16D, 1 diagonal | 0.045 | 0.046 |
| 32D, 1 diagonal | 0.087 | 0.087 |
| 32D, 1 full | 0.770 | 0.742 |
| 32D, 2 full | 1.650 | 1.679 |
| 512, 1 diagonal | 2.33 | 2.43 |
| 512, 2 diagonal | 4.90 | 6.55 |

For 8D with one diagonal component, in-sample and cross-fitted weights barely differ. Under the source-halves null α/β is 1.04 in-sample and 1.01 cross-fitted, and the ESS share is 95% and 94%. The full-covariance and 512-feature models overfit their own rows by 0.7–6.5 nats per image. That is the optimism the owner's held-out check targets.

**3. Real shift.** Domain AUC at 25 images, median [range]:

| Setting | Source vs rho 0 pool | rho 0.6 | rho 1 |
|---|---:|---:|---:|
| 8D, 1 diagonal | 0.503 | 0.645 [0.637, 0.687] | 0.722 [0.702, 0.790] |
| 8D, 1 full | 0.499 | 0.646 | 0.736 |
| 16D, 1 diagonal | 0.521 | 0.652 | 0.725 |
| 32D, 1 diagonal | 0.540 | 0.662 | 0.751 |
| 32D, 1 full | 0.511 | 0.682 | 0.801 |
| 32D, 4 diagonal | 0.524 | 0.661 | 0.804 |

For 8D with one diagonal component, α/β rises from 0.99 (source vs rho 0 pool) to 1.38 (rho 0.6) and 1.94 (rho 1). The ESS share falls from 96.9% to 70.9% and 45.2%. The model detects the shift and orders the conditions correctly.

The richer models separate rho 1 better (AUC up to 0.80 against 0.72), but they fail the null controls above. The fine-type audit gives the same trade-off. Inside the rho 0.6 pool, the unseen-versus-seen AUC is 0.694 for 8D with one diagonal component, against at most 0.777 (32D, one full component).

Source training rows versus the fresh rho 0 pool show no apparent shift at 8D (AUC 0.503). A small one appears at 32D with one diagonal component (0.540). The CNN's own training set therefore does not create a measurable feature shift in the 8D projection.


**4. Budget.** 8D with one diagonal component, cross-fitted:

| Budget | Null pool halves α/β / ESS | rho 0.6 α/β / ESS | rho 1 α/β / ESS |
|---:|---|---|---|
| 25 | 1.00 / 92.7% | 1.38 / 70.9% | 1.94 / 45.2% |
| 125 | 1.00 / 93.8% | 1.31 / 72.9% | 1.75 / 49.6% |
| 250 | 1.00 / 95.2% | 1.26 / 75.0% | 1.66 / 54.2% |
| 500 | 1.00 / 96.6% | 1.22 / 78.4% | 1.50 / 61.0% |
| 1,000 | 1.00 / 97.9% | 1.15 / 83.2% | 1.34 / 69.6% |
| 2,000 (whole pool) | — | 1.09 / 88.4% | 1.20 / 78.8% |

As the acquired share β grows, α/β falls towards 1 and ESS rises. With more target rows in the update, the reweighting has less to correct. The null stays at α/β = 1.00 at every budget.

The main 2,500-label endpoint exceeds the 2,000-row development pool. The 2,000 point already covers the structurally identical case where the whole pool is acquired.

**5. Reproducibility.** For 8D with one diagonal component, the median range of α/β at 25 images is:
- 0.009 across fold seeds;
- 0.021 across split seeds;
- 0.049 across the three checkpoints. The checkpoint range includes genuine differences between repeats.

Multi-component fits change with the EM seed: the median α/β range is 0.28 for 8D with two diagonal components. One-component fits do not depend on the EM seed.

At rho 1, the top 1% of weights holds 4.9% of the total for 8D with one diagonal component, against 15–20% for multi-component models.

Tables: [weights by condition](../../results/summary/importance_weighting/density_reliability/weights_by_condition.csv) ·
[held-out likelihood](../../results/summary/importance_weighting/density_reliability/held_out_likelihood.csv) ·
[reproducibility](../../results/summary/importance_weighting/density_reliability/reproducibility.csv) ·
[fine-type audit](../../results/summary/importance_weighting/density_reliability/fine_type_audit_summary.csv) ·
[metadata and hashes](../../results/summary/importance_weighting/density_reliability/metadata.json).
Summaries: [summarise_density_reliability.py](../../scripts/importance_weighting/summarise_density_reliability.py).

## Owner follow-up: does PCA discard drift?

The owner raised a concern. PCA keeps the directions of largest variance, which need not be the directions in which source and target differ. Stojanov et al. ([AISTATS 2019](https://proceedings.mlr.press/v89/stojanov19a.html)) motivate low-dimensional density ratio estimation by the variance of high-dimensional ratios. They learn a representation that keeps target-relevant information, rather than relying on standard projections.

Two checks address the concern: a label-free measure of what the projection discards, and three density candidates run through the same battery as above. Code: [check_density_candidates.py](../../scripts/importance_weighting/check_density_candidates.py).

**What PCA discards.** A logistic-regression domain classifier, scored out of fold, separates pool rows from source rows using the first k components of the source-only PCA:

| Features | Null pool halves | Source vs rho 0 pool | rho 0.6 | rho 1 |
|---|---:|---:|---:|---:|
| PCA 8 | 0.504 | 0.482 | 0.589 | 0.647 |
| PCA 16 | 0.502 | 0.493 | 0.611 | 0.682 |
| PCA 32 | 0.496 | 0.483 | 0.634 | 0.721 |
| PCA 128 | 0.490 | 0.482 | 0.653 | 0.776 |
| Raw 512 | 0.500 | 0.495 | 0.655 | 0.799 |

![Domain classifier AUC against retained components](../../figures/importance_weighting/density_candidates/pca_drift_loss.png)

*Domain classifier AUC as a function of retained source-only PCA components. The dotted vertical line marks 8 components. Line: median over the three repeats; band: their range.*

The concern is confirmed. Much of the separable drift lies beyond the first 8 components: at rho 1 the classifier AUC rises from 0.647 at 8 components to 0.799 on all 512 features. Neither null rises above 0.5 at any k, so the extra separation is real drift, not overfitting.

A per-component spectrum of standardised mean shifts agrees: at rho 1, components 1–8 carry about 7% of the mean shift. It is reported only as supporting evidence, because components fitted on the source rows also show an in-sample excess in their tail (components 257–512) under the null.

**Three candidates.** Each fits one Gaussian per density:

| Candidate | Null pool halves α/β / ESS / AUC | rho 0.6 AUC | rho 1 AUC | Unseen vs seen AUC | Optimism (nats) |
|---|---|---:|---:|---:|---:|
| PCA 8, diagonal, ridge 0.01 | 1.00 / 92.7% / 0.503 | 0.645 | 0.722 | 0.694 | 0.02 |
| PCA 16, Ledoit–Wolf | 0.97 / 31.5% / 0.519 | 0.662 | 0.766 | 0.746 | 0.19 |
| Raw 512, Ledoit–Wolf | 1.00 / 46.9% / 0.497 | 0.694 | 0.863 | 0.791 | 146 |
| Raw 512, shrinkage 0.5 | 1.02 / 38.2% / 0.497 | 0.711 | 0.865 | 0.834 | 27 |

Values are cross-fitted at 25 acquired images; the optimism column is in-sample minus cross-fitted log likelihood under the null.

![Candidate densities](../../figures/importance_weighting/density_candidates/candidate_settings.png)

*Same layout as the density-settings figure. Filled markers: cross-fitted. Open markers: fitted and scored on the same rows.*

![Budget effect for three candidates](../../figures/importance_weighting/density_candidates/budget.png)

*α/β and ESS share against the acquired budget (cross-fitted). The null uses 1,000-row halves and stops at 1,000 labels.*

Findings:
- **Raw 512 must be cross-fitted.** Fitted and scored on the same rows, the raw 512 densities separate source from pool almost perfectly even under the exact null: AUC 1.00, α/β 30–40, ESS 2–3%, optimism 80–150 nats per image. A GMM on raw CNN features without held-out scoring, as an earlier supervisor-style setup might use, is therefore not a usable control.
- **Cross-fitted raw 512 is the most drift-sensitive candidate.** The AUC at rho 1 is 0.86 (above the 512 classifier's 0.80), and the unseen-versus-seen AUC is 0.79–0.83. Under the exact nulls, α/β stays at 1.0 and the AUC at 0.50. Its ESS under the null is only 41–47%, however. Estimation noise concentrates weights within the groups even when nothing has shifted, and this concentration shrinks slowly with budget (about 50% at 1,000 labels). IW collapses with it: the IW ESS at rho 1 is about 0.
- **PCA 16 with Ledoit–Wolf is dominated.** Its null ESS (29–32%) is worse than both PCA 8 and the 16D diagonal model (81%), and its drift sensitivity is below raw 512.
- **PCA 8, diagonal** is the only candidate whose null weights stay near 1 (ESS ≥ 88.8%). It detects drift less: AUC 0.72 against 0.86.

## Decision required

Revised after the PCA-loss check. No candidate is both null-calibrated and fully drift-sensitive, so the choice is a stated trade-off.

Proposal:
1. **Primary reference density: PCA 8, one diagonal Gaussian per density, ridge 0.01, fitted on all rows.** It is used for IW, MIS and MIS split in the Step 5 recipe screen and the Step 6 reference comparisons. It is the only candidate that creates no weight concentration under the null.
2. **One drift-sensitive variant: raw 512 with Ledoit–Wolf, 5-fold cross-fitted**, entered only as a MIS / MIS split density variant in a bounded development comparison: rho 0.6 and 1, 25 and 250 labels, three repeats, same checkpoint, acquired IDs and recipe. The question is whether its larger drift signal improves the update despite its noisy null weights. It would be a new arm, so it needs owner approval before any CNN run.
3. Drop PCA 16 with Ledoit–Wolf. A label-informed projection in the spirit of Stojanov et al. stays a possible later proposal. It would use source labels in the weighting stage, which needs an access decision first.

Original 4B proposal kept for the record: source-only PCA to 8 dimensions, one diagonal Gaussian for $p_S$ and one for $p_T$, regularisation 0.01, fitted on all rows.

Reasons:
- It is the only tested setting that passes both exact nulls: α/β 1.00, ESS above 88% in every fit, domain AUC 0.50.
- It still detects and orders the constructed shifts.
- Its held-out optimism is negligible (0.02 nats per image), so cross-fitting is not needed for it.
- It is reproducible.

Cost, to be stated in the thesis: the model is less sensitive than richer ones. The rho 1 domain AUC is 0.72 against up to 0.80, and the unseen-versus-seen audit gives 0.69 against up to 0.78. A real shift that only richer densities resolve will be partly under-weighted.

Not proposed:
- Cross-fitting the weights is a method change. It brings no measurable benefit for this setting. It would matter only if a richer density were chosen.
- No intermediate setting, such as regularised 16D or a 4D projection, was tested. Add one only if the owner wants to probe the sensitivity cost.

## Limits

- Random acquisition only. Under active acquisition the formula is a practical pool-informed weighting, not an unbiased correction (D-10).
- One regularisation value. The earlier TR-0084 screen found the low-dimensional diagonal model insensitive to the ridge.
- The three checkpoints share the CIFAR inventory. Development pools only.
- Domain AUC and the fine-type audit measure separation of the ratio, not CNN benefit. Whether the weights help the update is a Step 5 and Step 6 question.
