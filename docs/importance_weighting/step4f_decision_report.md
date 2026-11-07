# Step 4F — Decision report: weighting rules frozen before Step 5

> [!NOTE]
> **Master Governing Reference for Rules R1–R13 (Unconditionally Closed & Frozen)**
> - **Closure & Validation:** Closed unconditionally with owner approval following the 2,500-pool label-free reruns of Stage A, 4C, and 4E.
> - **Frozen Standard Rules (R1–R13):** Establishes the 13 fundamental mathematical and procedural rules of the thesis pipeline (arms, pool reference, mean-one batch loss, `LabelOracle` isolation, R13 true-estimand evaluation, common 8-budget grid).
> - **Aligned Status:** Incorporates [Decision D-16](../decisions.md#d-16-remove-the-universal-1-pp-rule-evaluate-reliability-and-cnn-effects) (withdrawal of universal 1 pp margin), [Decision D-17](../decisions.md#d-17-frozen-selection-criteria-full-drift-coverage-confirmation-repeats-and-colab-compute-protocol) (primary selection criteria and Colab compute protocol), [Decision D-18](../decisions.md#d-18-frozen-step-5-update-recipes-and-transition-to-stage-b) (frozen update recipes), and [Decision D-20](../decisions.md#d-20-final-thesis-experiment-plan-8-confirmation-repeats-7-acquisition-candidates-6-stage-sequence-3-device-execution-and-unified-codebase-architecture) (6-stage confirmation sequence).

5 November 2026. Master weighting record. Step 5 (update settings) and Step 6 use exactly these rules unless a later owner decision changes them.

> **Latest owner revision, D-16 (5 November 2026):** the Step 4 formulas,
> access checks and validation remain closed. Estimator selection is reopened:
> PCA 8, raw 512 and direct density-ratio estimation are candidates for common
> label-free reliability and paired CNN development evaluation. The previous
> 1 pp benefit/safety and automatic replacement rules are withdrawn. Use five
> paired development repeats and ten separate main-confirmation repeats.
> Earlier threshold references below are historical, not operative rules.

## Frozen rules

| # | Rule | Decision / evidence |
|---|---|---|
| R1 | **Arms.** Equal: w = 1. IW: p_T/p_S on source rows, 1 on acquired rows. MIS: p_T / ((1−β) p_S + β p_T) on all rows, with β = n_A/(n_S + n_A). MIS split: the MIS group totals, constant within each group. | Scope; [4A](step4a_correctness.md) |
| R2 | **Reference density = the whole unlabelled pool.** p_S is fitted on the 2,000 source training rows, p_T on all pool rows. No density is ever fitted on the acquired images. The budget only sets β and which rows are labelled. | [D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool); [pool-reference check](pool_reference_check.md); [platform mapping](platform_mapping.md) |
| R3 | **Existing operational reference:** source-only PCA 8, diagonal Gaussian, ridge .01. It is not preselected as the final estimator under D-16; the Equal screen does not depend on it. | [D-11](../decisions.md#d-11-reference-density-setting-conditional) (conditional); [4B](step4b_density_reliability.md) |
| R4 | **Drift-sensitive variant:** raw 512 features, Ledoit–Wolf, 5-fold cross-fitted. For MIS and MIS split in the [revised candidate comparison](density_variant_comparison.md), alongside PCA 8 and direct ratio estimation. No 1 pp gate or automatic replacement remains. IW changes require their own stated scope. | D-11; 4B; [4C pool-size check](step4c_reference_targets.md#pool-size-2000-development-versus-2500-main-images) |
| R5 | **Loss:** mean-one weights over the full update; batch loss Σ wᵢℓᵢ / n_batch. No per-batch self-normalisation and no sum-to-one weights: these would change the loss and gradient scale, equivalent to learning rate / N with weight decay × N. | [4A](step4a_correctness.md); [4C](step4c_reference_targets.md#self-normalised-weights-owner-question) |
| R6 | **No clipping or truncation** of weights. Any transform would be a new method. | Scope |
| R7 | **Zero-total-weight batch:** the trajectory fails before the optimiser step and the failure is recorded. None occurred in 1,674 × 512 simulated steps. | 4A test; [4E](step4e_ess_behaviour.md) |
| R8 | **Label access** only through `LabelOracle`: source labels, purchased labels (pool IDs, within budget, counted) and development-evaluation labels (counted). Selection and weighting receive no labels. The official test is never loaded. | [4D](step4d_implementation_check.md) |
| R9 | **Monitoring, every run:** full-update ESS and α; source- and acquired-group ESS; top-1% weight share; per-step ESS (report the 5th percentile); per-step α (report the maximum); share of steps without acquired rows. **No ESS thresholds yet.** ESS alone neither approves nor rejects a run. | 4E; owner approved deferral |
| R10 | **Wording of claims.** MIS on the feature density p(z) can approximately target the covariate-shift risk correction, given adequate support and a matching p(y \| z). It gives no general unbiasedness guarantee under active-acquisition selection bias, label shift or posterior drift. Under selective acquisition it is a practical pool-informed weighting. IW versus MIS changes both the source-row formula and the acquired-row weights. | D-10; 4C |
| R11 | **Budgets:** every screen and experiment uses the main budgets: 25, 125, 250, 500, 1,000, 1,500, 2,000 and 2,500 labels. | D-09; owner instruction 5 November 2026 |
| R12 | **Development pools for CNN screens:** each development trial's own 2,500-image main-design pools. Evaluation on its reserved target-development rows (200 seen + 1,000 unseen). | [D-13](../decisions.md#d-13-development-pool-for-cnn-screens-proposed) option B (conditional); [manifest builder](../../scripts/cifar_data_design/development_main_pool_manifest.py) |
| R13 | **Overarching rule (owner): every condition is scored with the estimand of its own true target distribution.** Development scores, per drift:<br>• *Input drift (rho):* (1 − rho) × seen accuracy + rho × unseen accuracy, with the same mixture for loss.<br>• *Class-dependent input drift:* per class, its own unseen share (0 / 0.4 / 0.7 / 0.9 / 1, rotated by trial) mixes that class's seen and unseen accuracy; classes are equally weighted.<br>• *Label shift:* per-class recall on the balanced seen evaluation, weighted by the construction's target class priors (the scoring diagnostic only; selector and weights never see the priors).<br>• *Posterior drift:* accuracy against the reassigned labels; affected and unaffected fine types reported separately.<br>Never the pooled accuracy over all evaluation images: under option B unseen images are 83% of it, which matches no condition. Seen and unseen accuracy and macro class recall are always reported alongside. | Owner, 5 November 2026; this report |

## Evaluation under D-13 option B: does the accuracy change meaning?

Not if R13 is followed.
- Each group's accuracy is measured separately and mixed by the condition's own rho. The pool and the official test are built with exactly that mixture.
- Fine types are balanced within each group: 20 images per seen type; 66–67 per unseen type and class.
- The 200/1,000 imbalance therefore changes precision, not the estimand.

Remaining issues:
1. **rho 0 precision.** The rho 0 score rests on 200 seen images. The approximate single-repeat half-width is 2.7 pp; no 1 pp safety margin remains (D-16). Development selection now uses five repeats and main confirmation ten separate repeats; do not adapt the repeat count to clear a margin. The existing ten source checkpoints are development checkpoints. Unresolved precision is reported, not converted into equivalence or a safety guarantee.
2. **Class-level metrics are noisy:** 40 seen images per class.
   - Label shift: rare-class recall comes from 40 images.
   - Posterior drift: affected-type accuracy comes from 20 images per type.

   Report these with intervals and treat them as secondary. The final test (200 seen images per class) remains the place for class-level claims.
3. **Earlier use of these rows.** In Step 3 part of the target-development rows served as a target-transfer check when choosing the source learning rate (selection was by source-validation loss). They remain development rows; this reuse is recorded here.
4. **The runner supports input drift only.** Label-shift and posterior pools exist in the option-B manifest. For posterior swap, the runner must take the reassigned labels through the oracle before those conditions run. Open item for Step 5/6.

## Carried to Step 5 (owner's 4E evaluation)

- At 25 labels about 20% of the 128-row minibatches contain no acquired image, and with 512 steps each acquired image is seen about 32 times. Update length must be judged by exposure and by steps carrying acquired rows, not by total steps alone.
- MIS concentration lies mainly in the source group under drift.
- Global ESS and the behaviour of the acquired group are different things. The acquired group depends strongly on the selector (α/β 3.7 for entropy against 0.7–0.9 for k-center at rho 1 and 25 labels).

## Limitations

- Densities use frozen source-CNN features (PCA 8). Part of the drift lies outside the first 8 components: domain AUC at rho 1 is 0.65 at 8 components against 0.80 on all 512 features. This is the stated cost of R3.
- All density and weight evidence comes from three development repeats sharing one CIFAR inventory. CPU tests cover the code path; the GB10 CUDA path is not compared numerically.
- Random acquisition is the only selector for which p_T is the acquired rows' sampling density.

## Open items resolved or tracked after Step 4 closure

- **D-12 / D-17:** Acquisition Stage B (5 development repeats `6960–6964`, 1,050 trajectories, R13 target accuracy primary, target CE alongside) runs after the Step 5 recipe is frozen.
- **Development source checkpoints:** All ten development source checkpoints (`6960–6969`, Mac MPS FP32, LR 0.003) are trained and verified; ten separate confirmation repeats are reserved and trained independently on Mac MPS FP32 (D-16, D-17).
- **Runner support for all four drift families and direct logistic ratio:** Implemented and tested under D-17 (uniform input drift, class-dependent input drift, label shift, and posterior drift with `LabelOracle` non-leakage verification, plus `mis_direct` and `mis_split_direct`).

## Evidence index

- Tests: 57+ pass (`python -m pytest tests`).
- Documents: 4A–4E, the pool-reference check, the platform mapping, the density-variant protocol, the RQ1 × RQ2 protocol, and the [decisions](../decisions.md) D-10 to D-17.

## 2,500-pool confirmation (label-free reruns, 5 November 2026)

Stage A, 4C and 4E were rerun on each development trial's 2,500-image main-design pools, with every main budget (25 to 2,500; Stage A to 2,000). They use the [main-pool loader](../../scripts/importance_weighting/check_density_candidates.py) and write to `main_pool/` subfolders of the same result folders.
- **Checks:** invariance of p_S and p_T to the acquisition function and the budget, and the whole-pool boundary at 2,500, both passed in all 9 repeat × condition cells. No zero-weight step occurred.
- **PCA-8 density (R3):** every 4C and 4E conclusion holds with nearly identical values.

  | Measure | 2,000 pool | 2,500 pool |
  |---|---:|---:|
  | Weighted MMD² ×1000, rho 1, Random, 25 labels: Equal / MIS / MIS split | 5.89 / 4.97 / 5.80 | 5.69 / 4.92 / 5.64 |
  | MIS ESS, rho 1, 25 / 1,000 labels | 45.4% / 69.1% | 45.4% / 70.1% |
  | Steps without acquired rows at 25 labels | 20% | 20% |

- **Stage A:** same pattern. With the larger pool a given label count is a smaller pool fraction, so family members part ways slightly later (margin–entropy overlap 0.77 at 500 labels, against 0.86 on the 2,000 pool). At 1,500 and 2,000 labels the methods still differ a little (overlap 0.89–1.00), because 2,000 is no longer the whole pool.
- **Raw-512 variant:** behaves better on the larger pool, as the pool-size check predicted.
  - At rho 1 and 25 labels its ESS rises from 24% to 30%.
  - At rho 0 (Random, 25 labels) its weighted MMD excess over Equal shrinks (0.33 against 0.28, compared with 0.53 against 0.33 before) but does not vanish.
  - At rho 0.6 under k-center (1,000 labels) it is still farther from the pool than Equal (3.01 against 2.44).

Conclusion: the 2,500-pool results agree with the 2,000-pool results on which R1–R13 rest. **Owner lifted the conditional status on 5 November 2026; Step 4 is closed.**

## Decision (Current — 5 November 2026, D-16 / D-17)

- **Step 4 is closed and unconditionally validated.** The 2,500-pool label-free reruns of Stage A, 4C and 4E completed and confirmed all 2,000-pool conclusions.
- **R1–R13 are approved and operative**, subject to D-16 and D-17:
  - No universal 1 pp benefit, safety, selection or equivalence margin applies anywhere in the thesis.
  - Estimator selection compares PCA 8 diagonal, raw 512 Ledoit–Wolf cross-fitted and direct logistic density-ratio estimation on common label-free reliability diagnostics across the **5 development repeats (6960–6964)** and on paired CNN development outcomes (**R13 target accuracy primary**, target CE and reliability profile reported alongside).
  - Step 5 recipe selection uses **R13 target CE as primary** (with finite pre-failure milestone checkpoints remaining eligible if numerically valid across all development cells). Stage B, P1, P2 and the density CNN comparison use **R13 target accuracy as primary** and report target CE alongside.
  - Development comparisons use **5 paired repeats (`6960–6964`)**; main confirmation uses **10 separate reserved repeats** with no adaptive repeat-addition rule.

<details>
<summary>Superseded conditional decision text (5 November 2026, prior to 2,500-pool completion and D-16/D-17) — preserved as historical record</summary>

5 November 2026: the owner approved R1–R13 (with corrections, to be added when received) and closed Step 4's main development and validation. **Validation stays conditional** until the 2,500-pool label-free reruns of Stage A, 4C and 4E finish and agree with the 2,000-pool results.

The extra source checkpoints for trials 6963–6969 are deferred to after the first paired Step 5 results. Proposed safeguard, owner to confirm: before those results are seen, fix a precision-based rule for adding repeats. It uses the pooled paired variance across conditions and budgets, and adds repeats where the 95% half-width exceeds the 1 pp margin, regardless of the sign of the effect.

</details>
