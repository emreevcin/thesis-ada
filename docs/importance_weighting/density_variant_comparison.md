# Density candidates: reliability and paired CNN development effects

> [!NOTE]
> **Stage 5 Targeted Density Remedies Protocol (Governing Decisions [D-16](../decisions.md#d-16-remove-the-universal-1-pp-rule-evaluate-reliability-and-cnn-effects), [D-17](../decisions.md#d-17-frozen-selection-criteria-full-drift-coverage-confirmation-repeats-and-colab-compute-protocol), and [D-20](../decisions.md#d-20-final-thesis-experiment-plan-8-confirmation-repeats-7-acquisition-candidates-6-stage-sequence-3-device-execution-and-unified-codebase-architecture))**
> - **Methodological Framework:** Evaluates density estimator sensitivity across PCA-8 diagonal Gaussian, Raw-512 Ledoit-Wolf, and Direct Logistic Ratio estimation.
> - **Metric Standard:** Evaluates paired differences in **R13 target accuracy (primary)** and target CE (secondary) alongside the label-free reliability profiles established in [density_audit.md](density_audit.md).
> - **Execution Schedule:** Formalized in [Decision D-20](../decisions.md#d-20-final-thesis-experiment-plan-8-confirmation-repeats-7-acquisition-candidates-6-stage-sequence-3-device-execution-and-unified-codebase-architecture) as **Stage 5 (Targeted Remedies)** with 1,056 trajectories scheduled following the completion of Stage 1 confirmation.

## A. Reliability of the estimator

Candidates: source-only PCA 8 with a diagonal Gaussian/ridge .01; raw 512 with
Ledoit–Wolf Gaussian densities and held-out scoring; direct logistic density-ratio
estimation with domain-sampling prior correction and inner-fold regularisation
selection. These are candidates for a common comparison, not three interchangeable
implementations already supported by the CNN runner.

Compare exact-null calibration, held-out ratio behaviour and tails, sensitivity
to folds/refits, full/group/step ESS, realised acquired share, and sensitivity
to known drift. Use common allowed features and folds; fit preprocessing only
on permitted fit rows. Class labels do not enter density/ratio fitting. Keep
fit failures and boundaries in the record. Compare diagnostic profiles rather
than choosing whichever has the highest AUC or ESS. No new arbitrary scalar
reliability cutoff is introduced.

The [label-free audit](density_audit.md) supplies initial evidence on three
repeats, including the expanded regularisation grid. Its three-repeat coverage
must be stated; it does not become a five-repeat audit by changing this protocol.
Additional repeat diagnostics can reuse matching cached outputs. Differences
between outer-fold PCA and the operational all-source PCA are explicit.

## B. Actual CNN effects on development data

| Factor | Controlled design |
|---|---|
| Repeats | **Five paired development repeats, 6960–6964.** |
| Conditions | rho 0, .6, 1, including the no-constructed-shift control at every budget. |
| Budgets | 25, 125, 250, 500, 1,000, 1,500, 2,000, 2,500; each trial's own 2,500-image pool. |
| Acquisition | Random for the initial controlled density comparison, nested IDs. Later selective-acquisition findings are reported separately. |
| Primary comparison | MIS with each candidate estimator, holding the MIS formula fixed; paired differences between candidates and versus Equal. |
| Mechanism control | MIS split with each estimator, keeping its realised MIS group totals. It does not create extra independent observations. |
| Held fixed within each cell | Source checkpoint, acquisition IDs, purchased budget, frozen Step 5 source-plus-acquired recipe, batch/augmentation draws, evaluation IDs, machine and FP32 execution. |
| Evaluation | Reserved development rows (200 seen, 1,000 unseen), scored by R13. Paired target CE and accuracy; no official test fitting, ranking or stopping. |
| Diagnostics | A's reliability profile plus weight ledger, actual full/group/step ESS and alpha, exposure, failures and nonfinite updates. |

All density fits use source rows and the whole unlabelled pool; no fit on the
acquired batch alone. A direct estimator supplies a ratio rather than two
separate densities. Applying it through the same MIS formula needs a tested
runner integration before any corresponding CNN run. Classic IW's estimator
is a separate scope decision; a MIS density choice does not automatically
replace IW's current implementation.

Acquired-only weights reduce to Equal, so repeating its identical density arms
would provide no evidence about density choice. RQ1 still compares both regimes
under their separately selected recipes.

If all three candidates enter MIS and MIS split, the development grid is
5 repeats × 24 condition/budget cells × (Equal + 3 MIS + 3 MIS split) = **840
trajectories**. Matching Equal results from Step 5 can be reused after checking
recipe, IDs, code, execution and saved diagnostics. That leaves up to 720
weighted trajectories; this is a design count, not a launch or runtime claim.

## Common selection criteria — frozen before CNN outcomes (5 November 2026, D-17)

The owner froze the selection protocol before the density CNN comparison runs:
two evidence layers, **R13 target CNN accuracy as the primary performance metric**,
target CE and label-free density reliability reported alongside, five development
repeats (`6960–6964`), ten separate confirmation repeats and no arbitrary 1 pp margin.
Do not launch the 720-trajectory weighted CNN screen until the Step 5 recipe is frozen
and compute capacity/timing is evaluated.

1. Undefined/nonfinite weights or updates block treating a run as a valid
   reference. Numerical validity is mandatory; record and investigate any failure,
   and do not silently clip, substitute an estimator or remove bad cells. Preserve
   failed candidates and their coverage. Low ESS or low AUC alone is not a failure gate.
2. **Primary performance metric:** for each candidate's MIS, compute **R13 target accuracy**
   in each of the 24 condition/budget cells. Average cells equally within repeat, then
   average the five repeat summaries. Higher mean target accuracy ranks first. Use paired
   differences and 95% t intervals; ranking is not a significance claim.
3. **Target cross-entropy (CE) and label-free reliability (A)** are reported alongside
   for every contrast, including every rho 0/budget control and seen/unseen/class results.
   For an exact accuracy tie, smaller mean R13 target CE ranks first. An exact tie
   in both remains a tie; do not insert a near-tie threshold.
4. Review A (null calibration, ratio stability, ESS, held-out behaviour and drift sensitivity
   across all five development repeats `6960–6964`) and B (CNN accuracy and CE) together.
   An accuracy/CE trade-off or condition-specific harm must be shown to the owner before
   choosing the primary estimator. An aggregate cannot certify no harm. No automatic switch
   or PCA fallback is inferred from a noisy sign, an interval including zero, AUC, ESS or a
   missing +1 pp gain.
5. Freeze the selected candidate, all settings, primary contrasts and failure
   handling before confirmation. Development ranking has selection bias even
   with a predeclared rule; its five-repeat intervals do not undo that bias.

For RQ1/RQ2, report paired accuracy effects and 95% intervals, with target CE
alongside. There is no thesis-wide equivalence/success margin. A practical
equivalence claim would require its own scientifically justified, predeclared
bound; none is currently approved. The **ten separate confirmation repeats**
are reserved independently of these five development repeats; their IDs and
prior-use checks must be recorded before new training/test evaluation.

## Current execution status

The 720-trajectory Step 5 Equal screen does not use the withdrawn threshold and
continues unchanged. MIS compatibility still uses the existing PCA-8 operational
reference until the candidate comparison is ready; this does not make PCA 8 the
comparison winner. No density-comparison CNN job or official-test run is launched
by this revision.

<details>
<summary>Superseded two-density comparison — historical only; old 1 pp and replacement rules are withdrawn</summary>

# Bounded CNN comparison: PCA-8 versus raw-512 reference density

> **Terms.** A *budget* of 25 (or 250, 1,000, 2,500) means the number of pool images whose labels are bought
> and added to the update. It sets β = n_A / (n_S + n_A). No density is fitted on these images. p_S is fitted on
> the 2,000 source training rows and p_T on the whole unlabelled pool (the trial's 2,500-image main-design pool, R12), as on the
> platform, where the reference density comes from all post-drift data ([D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool)).
> The acquired images only receive weights from these two densities. The 4C invariance check confirms in code
> that the densities do not change with the budget or with which images are acquired. A density fitted on 25
> images appears only as the superseded variant, whose errors are artefacts of the small sample.

5 November 2026. **Frozen protocol**: the owner fixed these decisions and they will not be revisited. Owner approved this comparison together with the conditional approval of [D-11](../decisions.md#d-11-reference-density-setting-conditional). Not run yet. It needs the frozen Step 5 update recipe, otherwise a density difference cannot be separated from recipe choice.

## Question

Does the drift-sensitive density improve the CNN update over the stable PCA-8 density, enough to outweigh its noisy weights under no shift?

The drift-sensitive density is raw 512 features with a Ledoit–Wolf Gaussian, 5-fold cross-fitted. In 4B it detected drift better (rho 1 AUC 0.86 against 0.72) but kept only 41–47% ESS under exact nulls ([4B](step4b_density_reliability.md)).

## Design

| Factor | Setting |
|---|---|
| Repeats | Three development splits (6960–6962) with their frozen LR-0.003 source checkpoints |
| Conditions | rho 0.6 and rho 1. **rho 0 as a safety control**: there the constructed shift is zero, so a density that weights noise should not help and must not harm. |
| Budgets | **Owner instruction, 5 November 2026: the main-experiment budgets** 25, 125, 250, 500, 1,000, 1,500, 2,000 and 2,500 labels in all three conditions. The pools are each trial's 2,500-image main-design pools ([R12](step4f_decision_report.md#frozen-rules), D-13 option B), so 2,500 is available. This replaces the earlier 25, 250, 1,000 and 2,000 selection. |
| Acquisition | Random. One permutation per pool and checkpoint, so smaller budgets are nested in larger ones. |
| Arms | Equal; MIS and MIS split with the PCA-8 density; MIS and MIS split with the raw-512 cross-fitted density. Raw 512 is a candidate for MIS and MIS split only. IW keeps the PCA-8 density and is not changed by this comparison (with raw 512 its ESS at rho 1 is about 0). |
| Held fixed within a cell | Checkpoint, acquired IDs, update recipe, batch order, augmentation draws and evaluation IDs |
| Evaluation | Each trial's reserved target-development rows: 200 seen and 1,000 unseen images ([R12](step4f_decision_report.md#frozen-rules); no official test). Target score = (1−rho) × seen + rho × unseen ([R13](step4f_decision_report.md#frozen-rules)), as in the [update protocol](../cifar_source_validation/weighted_update_protocol.md). Also unseen accuracy and per-class accuracy. The rho 0 score rests on the 200 seen images (single-repeat half-width about 2.7 pp; [D-13](../decisions.md#d-13-development-pool-for-cnn-screens-proposed)). |
| Diagnostics | Weight ledger, α, global and per-step ESS, top-1% weight share, failed or non-finite trajectories |
| Size | 24 condition–budget cells × 3 repeats × 5 arms = 360 update trajectories |

Why rho 0 runs at the large budgets: the first draft limited the control to 25 and 250 labels for cost only. 4B evidence points the other way:
- raw-512's within-group concentration under the null barely improves with budget (ESS about 45% at 25 labels and about 50% at 1,000);
- at 1,000 labels the acquired group carries about a third of the update (β = 1000/3000), so any harm from noisy weights is most likely to show there.

Budget reasoning: 4B showed that the α/β gap between the two densities is largest at 25 labels and narrows by 1,000, while the raw-512 null ESS stays near 50% even at 1,000. The eight budgets cover the small-sample regime (25–250), the transition (500–1,000) and high budgets (1,500–2,500), where any remaining effect should come from within-group noise rather than group share. At 2,500 the whole pool is acquired.

## Pre-specified decision rule

Owner decisions, 5 November 2026:
- **MIS decides; MIS split is secondary.** The decision uses MIS with raw-512 minus MIS with PCA-8, paired within repeat. MIS split with each density is reported as mechanism analysis: does any difference come from the group share or from the within-group weights? It does not enter the rule.
- **rho 0 is checked per budget.** Differences at every budget are reported and judged separately, so that an average over budgets cannot hide harm at one budget.
- **Margin: 1 percentage point**, conditionally approved as a practical development threshold. It is about the single-repeat half-width of a 1,000-image paired accuracy difference ([validation before freeze](../cifar_data_design/validation_before_freeze.md)).

Rule:
1. **Benefit.** At rho 0.6 or rho 1, the MIS target-accuracy difference is positive in all three repeats at **at least half of the budgets**, and its mean over repeats reaches +1 pp at those budgets. (With four budgets this was "two or more". The proportion is kept so that adding budgets does not loosen the rule; owner approved with [D-13](../decisions.md#d-13-development-pool-for-cnn-screens-proposed).)
2. **Safety.** At rho 0, the mean MIS difference over repeats is not worse than −1 pp **at every budget separately**.
3. **Decision.**
   - If 1 and 2 both hold, raw 512 becomes the primary density for MIS and MIS split. IW keeps PCA 8.
   - Otherwise PCA 8 stays primary, and raw 512 is reported as a sensitivity result.
   - A mixed result (sign-consistent but below the margin) can be extended to repeats 4–5. That needs two new source checkpoints and owner approval.

Report every cell, including failed trajectories, with paired differences and 95% t intervals over repeats. Three repeats give wide intervals, so the rule relies on sign consistency and the margin, not on significance.

## Limitation: pool size

The raw-512 weights are sensitive to the number of pool images used to fit p_T. Fitting on 80% of the pool changes ESS by up to 18 pp and gives weight rank correlations as low as 0.75 ([4C pool-size check](step4c_reference_targets.md#pool-size-2000-development-versus-2500-main-images)). The PCA-8 weights are stable. Under R12 the comparison runs on each trial's 2,500-image main-design pools, so p_T is fitted on the same number of images as in the main runs; the 2,500-pool reruns found the raw-512 weights better behaved there than on the 2,000-image pools ([4F](step4f_decision_report.md#2500-pool-confirmation-label-free-reruns-5-november-2026)). The sensitivity remains: raw-512 results do not transfer to a pool of a different size without a re-check.

## Implementation

[validate_weighted_update.py](../../scripts/cifar_source_validation/validate_weighted_update.py) supports arms `mis_raw512` and `mis_split_raw512`. Raw-512 densities are cross-fitted once per pool and checkpoint (`raw512_crossfit_logs`), so nested budgets share density values. Both densities' log values are written to the weight ledger. Tests: `test_raw512_variant_is_cross_fitted_and_follows_the_formula` checks the fold assignment, an out-of-fold score against an independent fit, the MIS formula, and α_split = α_MIS.

</details>
