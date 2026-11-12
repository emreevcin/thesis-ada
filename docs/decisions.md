# Decisions

One entry per decision: question, options, evidence, choice, date and status.
Evidence links point to tracked tables, figures or notes. "Owner" marks an
owner-approved choice. "Proposed" marks a choice that awaits owner confirmation.

## Steps 0–3

### D-01 Thesis scope
- **Question.** What does the experimental pipeline compare?
- **Options.** See [scope](scope.md).
- **Evidence.** Two independent scope reviews and the archive literature notes listed in `PLAN.md`.
- **Choice.** One-shot active domain adaptation with ResNet-18. RQ1 covers acquisition functions with acquired-only or source-plus-acquired updates. RQ2 compares Equal, IW, MIS and MIS split weighting.
- **Date / status.** 4 November 2026, owner.

### D-02 CIFAR first, PACS separate
- **Question.** Which dataset carries the main controlled study?
- **Options.** CIFAR-100 constructed shifts; PACS natural shift; both in parallel.
- **Evidence.** [Data audit](data_audit.md). CIFAR split integrity is checkable by construction. The PACS duplicate thresholds and image–feature alignment are unverified.
- **Choice.** Complete CIFAR first. PACS's thesis role is decided later from what it adds.
- **Date / status.** 4 November 2026, owner.

### D-03 CIFAR class scope
- **Question.** Which coarse classes make up the task?
- **Options.** All 20, the archived seven, three, or five classes.
- **Evidence.** [Class scope note](cifar_data_design/class_scope_and_test_size.md), with the [DINOv2 development screen](../results/summary/cifar_data_design/class_screen/development_accuracy.csv) and the [compact-scope geometry](../results/summary/cifar_data_design/class_screen/compact_scope_geometry.csv). Two independent reviews. The compute constraint is recorded in the note.
- **Choice.** Fish, Flowers, Furniture, Insects and Reptiles. Two seen and three unseen fine types per class.
- **Date / status.** 4 November 2026, owner.
- **Limit.** This is a frozen-feature geometry screen. It does not show that five is the optimal class count.

### D-04 Drift constructions
- **Question.** Which shifts does the CIFAR study construct?
- **Choice.**
  - Input drift at rho 0, 0.6 and 1. At 0.6 the target is a uniform five-type mixture.
  - A matched uniform vs class-dependent input drift, with shares 0/0.4/0.7/0.9/1 rotated across classes.
  - Label shift at 1:2, 1:5 and 1:10, rare and common, each with a same-size control.
  - Posterior drift as a reciprocal Fish/Reptiles fine-type swap on identical IDs.
- **Evidence.** [Thesis splits](cifar_data_design/thesis_splits.md). The archive domain AUCs are 0.660 at rho 0.6 and 0.797 at rho 1 ([data audit](data_audit.md#shift-levels)).
- **Date / status.** 4 November 2026, owner. Main-run coverage of all six label-shift variants is still open.

### D-05 Split allocation and test use
- **Question.** How is each official image assigned?
- **Choice.**
  - Per seen fine type: 200 source train, 30 source validation, 20 target development and 250 main inventory.
  - Per trial: 2,000 / 300 source images, a 2,500-image pool, and all eligible official test images per condition (1,000 / 2,500 / 1,500 at rho 0 / 0.6 / 1).
  - Development trials are 6960–6969. Confirmation trials are reserved separately.
- **Evidence.** Regenerated all ten development trials from the CIFAR parquet on 5 November 2026. The parquet SHA-256 matches the design metadata and the source run configuration. Every structural check passed:
  - inventory partition of 15,000 IDs;
  - pool and test counts;
  - official train/test boundary;
  - label-shift pool sizes;
  - posterior swap changing exactly 500 pool and 200 test labels;
  - development pools disjoint from evaluation, source, validation and test.

  The saved manifests of 6960–6962 (86 arrays each, plus the update-development manifests) are identical to the regenerated arrays.
- **Date / status.** 4 November 2026, owner. Verified 5 November 2026.
- **Open.** The minimum paired effect of interest that justifies the test sizes is not yet stated. See [validation before freeze](cifar_data_design/validation_before_freeze.md), item 5.

### D-06 Update-development manifests
- **Question.** Where are update settings tuned without the official test?
- **Choice.** For trials 6960–6969 only:
  - 500 seen and 500 unseen evaluation rows;
  - 2,000-row input-drift acquisition pools;
  - label-shift pools of 560–1,800 rows.

  The official test is never loaded.
- **Evidence.** [Development capacity](cifar_data_design/thesis_splits.md#update-development-capacity-and-metrics). The regeneration check is under D-05.
- **Limit.** The 2,000-row pool cannot validate the 2,500-label endpoint.
- **Date / status.** 4 November 2026, owner.

### D-07 Source learning rate
- **Question.** Which source learning rate?
- **Options.** 0.001, 0.003, 0.01.
- **Evidence.** [Recipe selection](cifar_source_validation/recipe_selection.md) and [paired table](../results/summary/cifar_source_validation/learning_rate/paired_rate_comparison.csv). On 5 November 2026 all seven runs were recomputed from saved per-epoch predictions:
  - selected epoch, stop epoch (patience replay) and validation loss match;
  - development IDs are identical across rates.

  Mean validation loss is 0.24733 for 0.003 and 0.25366 for 0.001. The unseen accuracy difference is +0.86 pp [−2.77, +4.48]. The stopping epoch averages 18.7 vs 44.3.
- **Choice.** 0.003.
- **Date / status.** 4 November 2026, owner (Step 3 closed).

### D-08 Other source settings
- **Choice.** ImageNet V1 ResNet-18, 112 px, SGD with momentum 0.9 and weight decay 0.0005, batch 128, crop/flip, and cosine over 480 steps to 0.00003. Early stopping on validation cross-entropy with patience 10 and a 200-epoch cap. Mac MPS, FP32.
- **Evidence.** [Source recipe audit](cifar_source_validation/source_recipe_audit.md). These are historical settings held fixed. Weight decay 0.0005 is not the ResNet paper's value and was not tuned. At 0.003 the cosine is truncated by early stopping: the floor is never reached. Training nonetheless saturates at 2,000 images. The restored checkpoints fit 98.6–99.5% of the source-training images, and the fully annealed 0.001 runs plateau at the same validation loss ([learning curves](../figures/cifar_source_validation/saturation/source_learning_curves.png), [fit table](../results/summary/cifar_source_validation/saturation/restored_checkpoint_fit.csv)).
- **Date / status.** 4 November 2026, owner.

### D-09 Source size, validation size and budget grid
- **Question.** Should source training grow beyond 2,000 images?
- **Options.** Nested 2,000 / 2,240 / 3,000.
- **Evidence.** [Source capacity audit](cifar_source_validation/source_capacity_protocol.md#setup-decision-for-the-main-experiment), on GB10 FP32 across three trials:
  - 3,000 improves unseen accuracy by +2.13 pp [+0.62, +3.65];
  - unseen loss does not change (−0.001 [−0.110, +0.108]);
  - it reduces the balanced pool from 2,500 to 1,500 images.

  Learning curves for 6960 / 6961 / 6962 are in `figures/cifar_source_validation/source_capacity/`.
- **Choice.** Keep 2,000 source and 300 validation images and the 2,500-image pool. Budgets are 25 / 125 / 250 / 500 / 1,000 / 1,500 / 2,000 / 2,500. This is a protocol-capacity choice, not the best standalone source size.
- **Date / status.** 5 November 2026, owner (confirmed after the saturation check).

## Steps 4 onward

### D-10 MIS reference density is the whole pool
- **Question.** Which distribution supplies the density in the MIS numerator and the second mixture term?
- **Options.**
  - (a) $p_A$, a GMM fitted on the acquired batch (the earlier reading);
  - (b) $p_T$, a GMM fitted on the whole unlabelled target pool.
- **Evidence.**
  - Fedeli (2021), §3.1.3 (eq. 3.9) and Algorithm 1: the reference density is "refit on the last batch", i.e. all post-drift data. The platform has no acquisition step. Per the owner it waits for about 300 post-drift samples.
  - In the balance heuristic the denominator must hold the sampling density of each group. The acquired rows are drawn from the pool, so that density is $p_T$, exactly so under Random acquisition.
  - Option (a) fits a density on 25 images and evaluates it on the same images. In-sample optimism then gives the acquired rows almost all the weight even with no shift: the [synthetic null](importance_weighting/density_null_check.md) gives 99.9% at 512 dimensions, and [TR-0084](importance_weighting/gmm_density_stability.md) gives about 100% for 32-dimensional full covariance.
  - The [pool-reference check](importance_weighting/pool_reference_check.md) measures (a) and (b) on the same features.
- **Choice.** (b): $w = p_T/[(1-\beta)p_S + \beta p_T]$, with $\beta = n_A/(n_S+n_A)$. MIS split takes its α from these weights. IW is unchanged ($p_T/p_S$ on source, 1 on acquired). IW and MIS now share the same two density fits, but they still differ in both the source-row formula and the acquired-row weights.
- **Wording (owner, 5 November 2026).** MIS on the feature density p(z) can approximately target the covariate-shift risk correction, given adequate support and a matching p(y | z) between source and pool. It gives no general unbiasedness guarantee under active-acquisition selection bias, label shift or posterior drift. z is the frozen CNN feature (or its PCA-8 projection), not the image x, and it may not carry all class-relevant information.
- **Scope of the claim.** Under Random acquisition, $p_T$ is the acquired rows' sampling density and the formula is the balance heuristic for the pool. Under active (selective) acquisition it is **not** an automatically unbiased correction. Present it there as a practical weighting that uses pool information.
- **Consequence.** The earlier acquired-density results (density null check, CIFAR density probe, TR-0084) describe the superseded variant. Keep them as evidence of its failure mode. They do not select the reference density.
- **Date / status.** 5 November 2026, owner.

### D-11 Reference density setting (conditional)
**Current status:** D-16 supersedes the estimator-selection scope and the old
1 pp replacement rule. This entry preserves earlier decision history; PCA 8 is
an operational reference, not a preselected final winner.

- **Question.** Which density model supplies p_S and p_T for IW, MIS and MIS split?
- **Evidence.** [4B density reliability](importance_weighting/step4b_density_reliability.md): 17 settings and 4 candidates, two exact nulls, rho 0.6 and 1, in-sample versus cross-fitted, budgets 25–2,000.
  - PCA 8 with one diagonal Gaussian is the only setting that is null-calibrated (α/β 1.00, ESS ≥ 88.8%).
  - PCA 8 loses part of the drift: domain classifier AUC at rho 1 is 0.65 at 8 components against 0.80 on all 512 features.
  - Cross-fitted raw 512 with Ledoit–Wolf detects drift best (density AUC 0.86) but concentrates weights under the null (ESS 41–47%).
  - Raw 512 fitted and scored on the same rows is unusable (null AUC 1.00).
- **Proposed choice.** PCA 8 diagonal as the primary density. Raw 512 Ledoit–Wolf, cross-fitted, as one bounded drift-sensitive MIS variant, pending approval.
- **Date / status.** 5 November 2026, owner approved conditionally.
  - PCA 8 diagonal is the primary density for IW, MIS and MIS split.
  - The raw-512 cross-fitted variant enters the [bounded CNN comparison](importance_weighting/density_variant_comparison.md), which runs after the Step 5 recipe is frozen and has a pre-specified rule for replacing the primary density.
  - The owner added a rho 0 control and asked for budgets from the experiment grid: 25, 250, 1,000 and 2,000 in all three conditions (180 trajectories). The protocol is frozen.
  - MIS decides and MIS split is secondary mechanism analysis. The rho 0 safety check is judged per budget. The 1 pp margin is conditionally approved as a development threshold.
  - Raw 512 is a candidate for MIS and MIS split only; IW keeps the PCA 8 density.

### D-12 Acquisition methods and the RQ1 × RQ2 package (proposed)
- **Question.** Which acquisition methods enter the thesis, and how are they chosen within each family?
- **Owner position.** Support the selective-acquisition extension. Test every method against the others in its family before choosing. Prepare the protocol now; run on GPU only after the methods are fixed and Step 5 is complete. Priority: P1 (main RQ1 × RQ2) very high; P2 (512D sensitivity) secondary.
- **Proposed procedure.** [Protocol](acquisition/rq1_rq2_protocol.md):
  - Stage A: label-free screen of 10 methods in uncertainty, coverage and hybrid families, plus Random.
  - Stage B: Equal-weighted CNN screen on development splits with a pre-specified per-family rule.
  - The thesis set is Random plus at most one method per family, confirmed in 6B.
- **Date / status.** 5 November 2026, proposed.

### D-13 Development pool for CNN screens (proposed)
- **Question.** The owner requires every screen to use the main-experiment budgets (25 to 2,500). The current update-development pools (D-06) hold 2,000 images. 2,500 is therefore unavailable in development, and 2,000 means 100% instead of 80% of the pool. Which pool should Step 5 and the CNN screens use?
- **Options.**
  - **A. Keep D-06.** 2,000-image pools; evaluation on 500 seen + 500 unseen images. Budgets 25 to 2,000 only, with fractions shifted.
  - **B. Main-design pools.** Each development trial's own 2,500-image pools (rho 0 / 0.6 / 1 and the label-shift pools). Evaluation on the reserved target-development rows: 200 seen + 1,000 unseen (40 + 200 per class). Checked: disjoint from the pools, source, validation and test in all three repeats. Budgets and pool fractions then match the main experiment exactly.
- **Evidence.** Approximate single-repeat 95% half-width of a paired accuracy difference, scaled from the archived 1.03 pp at 1,400 images (assumes a similar disagreement rate):

  | Option | rho 0 (seen only) | rho 0.6 | rho 1 (unseen only) |
  |---|---:|---:|---:|
  | A | 1.7 pp | 1.2 pp | 1.7 pp |
  | B | 2.7 pp | 1.3 pp | 1.2 pp |

  Option B costs precision only in the rho 0 safety check, where the margin is 1 pp. More repeats would recover it.
- **Label-free diagnostics** need no evaluation labels. They are rerun on the main-design pools at the full budget grid regardless of this choice.
- **Date / status.** 5 November 2026, **option B approved conditionally**. The owner asked whether the 200 seen + 1,000 unseen evaluation changes the meaning of accuracy. Answer ([4F](importance_weighting/step4f_decision_report.md#evaluation-under-d-13-option-b-does-the-accuracy-change-meaning)): not under the rho-mixture score (R13), which is never the pooled accuracy. It does lower the rho 0 precision and the class-level precision. Option-B manifests are written for trials 6960–6962 and tested.
- **Also approved:** the "at least half of the budgets" benefit rule in the density-variant comparison.

Record new entries here as each decision is made.

### D-14 Step 5 scope and regime-specific recipe selection
- **Question.** How should update settings be selected before acquisition/weighting comparisons?
- **Owner direction, 5 November 2026.** Five repeats; all eight budgets; rho 0/.6/1;
  both regimes; three reasonable LR candidates preferred; Equal selects, MIS checks
  compatibility; Random first, then distinct acquisition mechanisms. *(Historical note, superseded by D-16 and D-17: at D-14 time Stage B was temporarily kept at 630 trajectories; D-16 and D-17 supersede that with 5 repeats = 1,050 trajectories. The hashed Step 5 `configuration.json` retains the historical 630 field untouched so the running Step 5 job's provenance is unaltered.)* The owner explicitly chose **a separate recipe per
  regime**, with common-recipe sensitivity from the saved curves.
- **Evidence.** [CUDA check](cifar_source_validation/acquired_only_cuda_check.md)
  passed 7 checks after exposing and fixing same-seed CUDA nondeterminism.
  [Archive review](cifar_source_validation/archive_mode_interaction.md) reconstructs
  66 rows but reveals FP32/BF16 and exposure confounds. The real checkpoint
  rehearsal confirms functioning paths and supplies measured loop timings.
- **Operational screen.** 6960–6964 × three rho × eight budgets × two regimes ×
  LR .0003/.001/.003 = 720 Equal trajectories. Constant LR; checkpoints
  0/1/4/8/16/32/64/128/256/512. [Protocol](cifar_source_validation/weighted_update_protocol.md)
  records the loss rule, fixed settings, limitations and follow-up. No recipe is
  yet selected or frozen. Configuration and input/code hashes are in
  `results/summary/cifar_source_validation/step5_recipe/configuration.json`.
- **Status.** Equal screen launched on GB10; final settings and Step 5 closure
  await the completed evidence and owner review. Acquisition robustness cells
  remain a concrete proposal; no robustness or Stage B job has been launched.

### D-15 Reassess the density choice without delaying the Equal screen
- **Owner direction.** Compare PCA 8, raw 512 and direct ratio estimation first
  on label-free diagnostics; do not assume PCA 8 is the winner.
- **Evidence.** [Common-fold audit](importance_weighting/density_audit.md): three
  frozen-feature repeats, two nulls and three rho conditions, nested logistic
  regularisation selection, complete feasible budget grid. Expanded C range
  resolves the initial shifted-data regularisation boundary. Direct estimation
  preserves about 99.5% ESS under the null and separates rho 1 better than PCA 8,
  but concentrates the 25-label rho 1 weights more strongly.
- **Status.** Diagnostic completed; no density is replaced and no direct-ratio
  CNN arm is added. The Equal screen is independent and runs separately.

### D-16 Remove the universal 1 pp rule; evaluate reliability and CNN effects
- **Owner decision, 5 November 2026.** Remove 1 pp as a mandatory benefit,
  safety, estimator-selection, success or thesis-wide equivalence margin.
  The former half-budget/sign-consistency automatic PCA-8/raw-512 replacement
  rule is withdrawn. Do not add repeats until an effect clears a threshold.
- **Owner's reason.** The practical justification is insufficient; the owner
  reports that a previous simulation showed excessive noise sensitivity. That
  simulation artefact has not been identified or independently rechecked in
  this revision; no new audited simulation result is claimed here.
- **Evidence layer A.** Common label-free checks of null calibration, ratio
  stability, ESS, held-out behaviour and drift sensitivity. No winner from AUC
  or ESS alone. Neither using nor avoiding PCA is a selection advantage itself.
- **Evidence layer B.** Five paired development repeats for Stage B and the
  density-candidate CNN comparison, followed by **ten separate confirmation
  repeats**. Hold checkpoint, acquisition IDs, budget, update recipe and
  evaluation conditions fixed within each paired contrast. Evaluate target CE
  and accuracy. PCA 8, raw 512 and direct ratio estimation are candidates;
  their CNN comparison/integration is prepared before launch.
- **Selection and reporting.** Set common criteria on development data before
  viewing the corresponding CNN comparison outcomes; official test never
  selects methods. Report paired RQ1/RQ2 accuracy differences and 95% intervals,
  with CE alongside. Explain development selection bias. A future practical
  equivalence claim needs a separately scientifically justified, predeclared
  bound; none is currently approved.
- **Operational consequence.** Acquisition Stage B is now 10 × 3 × 7 × 5 =
  **1,050** trajectories, replacing 630. The running Step 5 Equal screen remains
  five repeats/720 trajectories and uses no 1 pp rule, so it continues unchanged.
  The ten existing development checkpoints are not ten separate confirmation
  repeats. Reserve and audit ten confirmation IDs before new training/test use.
- **Still proposed, not owner-attributed.** *(Superseded by D-17 below, which freezes the owner's primary metrics per stage.)* The revised protocols offer
  equal-cell mean target CE as primary ranking and paired accuracy as secondary,
  with exact ties and diagnostic trade-offs reported. Freeze this operational
  detail with the owner before Stage B/density CNN launch. This revision does
  not select a winning estimator or start a confirmation job.
- **Current records.** [Repeat plan](repeat_plan.md),
  [density protocol](importance_weighting/density_variant_comparison.md),
  [acquisition protocol](acquisition/rq1_rq2_protocol.md).

### D-17 Frozen selection criteria, full drift coverage, confirmation repeats and Colab compute protocol
- **Owner decision, 5 November 2026.**
  1. **Stage B size.** Confirmed at **5 development repeats (6960–6964) and 1,050 trajectories**. The historical `630` entry in D-14 is superseded; the running Step 5 `configuration.json` is kept untouched to preserve its hash record, and subsequent Stage B manifests use `1,050`.
  2. **Step 4F closure.** Outdated conditional-validation and 1 pp repeat-extension text in `step4f_decision_report.md` is superseded while preserving historical records.
  3. **Density audit and direct ratio.** Extend the label-free density audit (`check_density_audit.py`) to all **5 development repeats (6960–6964)** (not 10). Integrate direct logistic density-ratio estimation (`mis_direct`, `mis_split_direct`) into `validate_weighted_update.py` with verified odds-to-density-ratio conversion ($\log(p_T/p_S) = \text{logit} + \log(n_S/n_T)$) and calibration tests, without affecting the running Step 5 job. Do not launch the 720-trajectory density CNN screen before capacity/timing evaluation.
  4. **All four drift families in thesis scope.** Uniform input drift ($\rho \in \{0, 0.6, 1\}$), class-dependent input drift (`input_class_dependent` vs `input_matched_uniform`), label shift (`1:2`, `1:5`, `1:10` rare and common with matched-size controls) and posterior drift (`posterior_swap` vs `posterior_control`) are all in scope. Implement runner support, R13 scoring and `LabelOracle` non-leakage checks (specifically verifying zero target-label leakage under posterior swap) on Mac now, with small real-checkpoint CNN smoke tests. Hold off on new large PACS runs.
  5. **Frozen primary metrics and selection rules (before outcomes arrive):**
     - **Step 5 (update recipe selection):** **R13 target Cross-Entropy (CE) is primary**, target accuracy is secondary.
     - **Stage B (within-family acquisition selection), P1 (RQ1 × RQ2) and P2 (512D sensitivity):** **R13 target Accuracy is primary**, with target CE reported alongside.
     - **Density-candidate CNN comparison:** **R13 target CNN Accuracy is the primary performance metric**, with target CE and label-free density reliability reported alongside.
     - **Numerical validity:** Mandatory in every development cell of a candidate `(LR, milestone)` or method. A late-step numerical failure at a given LR (e.g. step 52 nonfinite loss at LR 0.003) disqualifies milestones at or after the failure for that LR, **not** earlier milestones (e.g. step 16 or 32) that completed with finite loss, gradients and predictions across all development cells.
     - **No arbitrary 1 pp selection or equivalence margin.**
  6. **Ten independent confirmation repeats.** Audit the archive for all previously used trial seeds/IDs, reserve **10 unused confirmation trial IDs** (separate from development trials `6960–6969`), generate and verify their split manifests, and train their 10 source checkpoints on Mac MPS FP32 under the frozen Step 3 recipe.
  7. **Google Colab compute protocol.** Synchronise `CLAUDE.md` and `AGENTS.md`. Use Colab (338.29 CCU available; A100 and L4 first) with verified commit/parquet/checkpoint hashes, deterministic FP32, recorded GPU identity, persistent storage with trajectory-level resume, and matched A100/L4 benchmark measurements (seconds/trajectory and CCU/trajectory) before distributing complete 210-trajectory repeat blocks of Stage B between Colab and GB10 after Step 5 freezes.

### D-18 Frozen Step 5 update recipes and transition to Stage B
- **Question.** Which update recipes are frozen for `source_plus_acquired` (SPA) and `acquired_only` (AO) to govern Stage B acquisition screening and subsequent P1/P2 comparisons?
- **Choice (Owner, 6 November 2026).**
  - **`source_plus_acquired` (SPA):** $\text{LR}=0.0003$, 512 optimizer steps, SGD momentum 0.9, weight decay 0.0005, batch 128, constant learning rate, deterministic FP32.
  - **`acquired_only` (AO):** $\text{LR}=0.0003$, 512 optimizer steps (identical SGD hyperparameters).
- **Evidence & Rationale.**
  1. **Primary metric:** R13 target accuracy is primary, evaluated jointly with drift robustness, budget stability, cross-entropy, optimization dynamics, and downstream compute feasibility.
  2. **Audit & Pilot Scale:** Based on 720 trajectories (7,185 evaluation records) from the five-repeat Equal screen (`step5_equal_20261105`) across 120 development cells (5 repeats $\times$ 3 rhos $\times$ 8 budgets), plus 54 trajectories (594 evaluation records) from the targeted 1024-step pilot (`step5_pilot_1024_20261106`) across 27 matched cells (3 repeats $\times$ 3 rhos $\times$ 3 representative budgets: 25, 500, 2500). Total 774 trajectories, 7,779 evaluation records.
  3. **Accuracy Leader Transparency:** In the SPA Equal screen, $\text{LR}=0.001 \times 512$ achieved the highest raw accuracy (%87.07). This is explicitly documented. $\text{LR}=0.0003 \times 512$ (%86.51) is chosen because of significantly lower uncalibrated CE (0.5240 vs 0.5878), calmer gradient dynamics (P95 gradient spike ratio 5.78 vs 10.48; 0% spikes >10 vs 5.8%), and prudent stability for weighted arms in P1. Weighted stability is not claimed as pre-proven.
  4. **Acquired-Only Winner:** $\text{LR}=0.0003 \times 512$ is the global accuracy winner in `acquired_only` at %87.12 (120/120 valid cells; $\text{LR}=0.003$ suffered nonfinite loss crashes in 5/5 cells at $B=25$). Small-budget CE risk is documented; neither regime claims universal optimality or zero-overfitting guarantees.
  5. **1024-Step Pilot Findings:** Mid ($B=500$, +0.90 pp) and large ($B=2500$, +1.04 pp) budgets continue to gain accuracy at 1024 steps, but small budgets ($B=25$) degrade by -0.41 pp with inflated CE (+0.15). Moreover, 1024 steps doubles runtime and CCU cost. 512 steps is the robust, high-accuracy, cost-effective common compromise.
  6. **Scope Distinction:** 1024 pilot tested $B \in \{25, 500, 2500\}$; Stage B uses 7 budgets: $B \in \{25, 125, 250, 500, 1000, 1500, 2000\}$ (no $B=2500$).
  7. **Rule Evolution Record:** Step 5 selection evolved transparently from D-17's CE-primary rule to an accuracy-and-stability-based decision. Independent confirmation seeds (`76960–76969`) were strictly untouched.
  8. **Stage B Transition:** Step 5 is closed and frozen. Stage B executes 1,050 trajectories (10 methods $\times$ 7 budgets $\times$ 3 rhos $\times$ 5 repeats), SPA Equal, $\text{LR}=0.0003$, 512 steps, distributed across Colab A100 (6 packages) and GB10 (9 packages).
- **Date / status.** 6 November 2026, Owner. Step 5 closed/frozen; Stage B launched.

### D-19 Selection of Stage B Family Representatives and Completion of Step 6A
- **Question.** Which acquisition methods are selected as the representative of each family (Baseline, Uncertainty, Coverage, Hybrid) for downstream P1 confirmation, following the completion of the 1,050-trajectory Stage B screen?
- **Choice (Pending Owner Approval, 6 November 2026).**
  - **Baseline:** `random` (Grand mean R13 target development accuracy: **85.99%** across 21 drift $\times$ budget cells over 5 development repeats).
  - **Uncertainty:** `least_confidence` (**87.33%**, global accuracy leader across all 10 methods; runner-ups: `entropy` 87.29%, `margin` 87.23%).
  - **Coverage:** `k_center_source` (**86.74%**; runner-ups: `k_center_pool` 86.71%, `typiclust` 86.46%, `kmeans` 86.42%).
  - **Hybrid:** `badge` (**87.24%**; runner-up: `clue` 87.19%).
- **Evidence & Rationale.**
  1. **Full Execution Integrity:** Completed all 1,050 trajectories (0 failures) distributed across GB10 (9 packages / 630 trajectories, 9.3 hrs) and Google Colab A100 (6 packages / 420 trajectories, 6.67 hrs) using deterministic FP32. Code tree (`bb4ca3cd...`), dataset parquet (`694865d6...`), and source checkpoint hashes matched across both clusters.
  2. **Evaluation Split Rigor:** All metrics evaluated on the R13 target development split (200 seen + 1,000 unseen samples). Official independent test splits were strictly isolated.
  3. **Frozen Primary Metric Rule:** In accordance with D-17/D-18, selection is strictly determined by the grand mean R13 target development accuracy across all 21 (drift $\times$ budget) cells over all 5 development repeats (`6960–6964`).
  4. **Statistical Significance of Gains under Drift:** Under maximum drift ($\rho=1.0$) at small-to-medium budgets ($B \in [125, 500]$), all active methods achieve statistically significant paired accuracy gains over `random` across all 5 repeats (e.g. $B=125$: Least Confidence $+3.20\text{ pp}$ [95% CI: $+1.77\%, +4.63\%$]; BADGE $+2.56\text{ pp}$ [95% CI: $+0.94\%, +4.18\%$]; CLUE $+3.24\text{ pp}$ [95% CI: $+1.36\%, +5.12\%$]).
  5. **Development Hypothesis on Label Efficiency:** At $\rho=1.0$, Least Confidence with $B=125$ labels achieves **78.88%**, rivaling Random with $B=250$ labels (**79.06%**), suggesting a $2\times$ label saving hypothesis to be formally confirmed in P1.
  6. **Thesis Deliverables:** Three publication-ready figures generated following `docs/figure_style.md` and saved as PNG (300 dpi) and PDF alongside consolidated CSVs:
     - `figures/acquisition/stage_b_source_accuracy_vs_drift`
     - `figures/acquisition/stage_b_target_accuracy_vs_budget`
     - `figures/acquisition/stage_b_gain_over_random`
- **Date / status.** 6 November 2026, submitted for Owner review. (Preserved as historical Stage B development record; superseded for confirmation design by D-20 below.)

### D-20 Final Thesis Experiment Plan, 8 Confirmation Repeats, 7 Acquisition Candidates, 6-Stage Sequence, 3-Device Execution, and Unified Codebase Architecture
- **Question.** How do we structure the remaining confirmation experiments, statistical power, acquisition comparison set, multi-drift weighting evaluation, partial unseen exposure ablation, targeted adaptation remedies, and 3-device compute schedule to deliver a scientifically rigorous and statistically defensible thesis by 19 November 2026?
- **Choice (Owner, 6 November 2026).**
  1. **Statistical Design (8 Independent Confirmation Repeats `76960–76967`):**
     - Main confirmation experiments use **8 independent confirmation repeats (`76960–76967`, `confirmation_split_01_76960` through `08_76967`)** with paired contrasts and two-sided 95% Student-$t$ intervals ($df=7, t_{0.975,7}=2.3646$, half-width $0.8360\,s_\Delta$).
     - The remaining two confirmation seeds (`76968`, `76969`) are held **strictly unused in reserve**. No post-hoc repeat additions based on looking at confirmation results.
     - R13 target accuracy (primary), R13 target CE (secondary), ESS, weight shares ($\alpha, \beta$), and strict development (`6960–6964`) / confirmation (`76960–76967`) / official-test isolation are preserved.
  2. **Acquisition Methods (`D-20` Target Set & `uherding_pool_bw` Naming):**
     - Rather than picking only 4 methods from Stage B's tiny `0.03–0.05 pp` uniform-drift differences, the confirmation comparison set is grounded in literature and distinct mechanisms across all four drift families:
       1. `random` (uniform baseline)
       2. `entropy` (classic posterior uncertainty; Shannon 1948, Settles 2009)
       3. `maxherding_conditioned` (source-aware kernel herding coverage; Bae et al., ECCV 2024)
       4. `maxherding_unconditioned` (target-density kernel herding coverage; Bae et al., ECCV 2024)
       5. `badge` (gradient-embedding $k$-means++ hybrid; Ash et al., ICLR 2020)
       6. `clue` (entropy-weighted target $k$-means ADA hybrid; Prabhu et al., ICCV 2021)
       7. `uherding_pool_bw` (Adapted Pool-Bandwidth Uncertainty Herding):
          - **CPU Verification & Degeneration Finding (`scripts/acquisition/verify_uherding_cpu.py`, 15 pools across `6960–6964`, `results/summary/acquisition/uherding_cpu_verification.json`):** Faithful original `uherding` (Bae et al., ICLR 2025; minimum positive distance $h$ among $L_2$-normalised $N_S=2,000$ source features) yields mean $h=0.2087$, off-diagonal pool kernel mean $K(z_i, z_j) = 4.31 \times 10^{-6}$ ($q_{99} = 4.58 \times 10^{-5}$, i.e., $K \approx I$), and source floor $0.00187$. Consequently, selecting any point only covers itself, reducing the criterion to pure `1 / margin(x)` with **mean Jaccard overlap against `margin` of `0.9679` (`24.53/25` shared) at $B=25$, `0.9968` (`124.80/125`) at $B=125$, `0.9974` (`249.67/250`) at $B=250$, and `0.9989` (`499.73/500`) at $B=500$**. This finding is preserved as historical and methodological evidence.
          - The adapted variant using MaxHerding's 15-NN median pool bandwidth ($\sigma = 24.68$, off-diagonal kernel mean `0.3894`, source floor `0.6633`) is implemented and named explicitly as **`uherding_pool_bw`** (`Jaccard = 0.1798` vs `margin` at $B=25$, `0.5166` at $B=125$, `0.7063` at $B=250$). It is never referred to as the original method.
  3. **Common 8-Budget Fractional Grid & `%100` Canonicalization:**
     - All drift families use the common 8-budget fractional grid **`%1, %5, %10, %20, %40, %60, %80, %100`** mapped via $B = \lfloor N_P \cdot f + 0.5 \rfloor$.
     - At `%100` ($B = N_P$), every acquisition method selects the identical full pool (`selected_ids = pool_ids`). `scripts/confirmation/run_unified_update.py` canonicalizes `%100` under `shared_full_pool/` (1 trajectory per `(trial, condition, regime, arm)` instead of 7 redundant runs) and writes `shared_reference.json` for every method ($50$ trajectories per condition $\times$ arm).
  4. **Six-Stage Experimental Sequence:**
     - **Stage 1 — Uniform Input Drift Main Experiments:** $\rho \in \{0, 0.6, 1.0\}$, 7 acquisition methods, 5 arms (`SPA Equal`, `SPA IW`, `SPA MIS`, `SPA MIS Split`, `AO Equal`), 8 budgets (`%1..%100`), 8 repeats (`76960–76967`) = **6,000 trajectories**. `input_matched_uniform` and `posterior_control` are scored at zero extra training cost from $\rho=0.6$ and $\rho=0.0$.
     - **Stage 2 — Other Drift Families:**
       - *Stage 2A (Acquisition & Replay Curves across all 14 independent conditions):* Evaluates both `SPA Equal` and `AO Equal` across all 14 independent non-uniform conditions: `input_class_dependent`, `posterior_swap`, `label_rare_{2,5,10}` (+ 3 controls), and `label_common_{2,5,10}` (+ 3 controls) $\times$ 7 methods $\times$ 8 budgets $\times$ 8 repeats = **11,200 trajectories**.
       - *Stage 2B (Importance Weighting in Other Drifts — Under Review):*
         - Option A (Full Factorial): 14 conditions $\times$ 3 arms (`SPA IW`, `SPA MIS`, `SPA MIS Split`) $\times$ 8 repeats $\times$ 50 = **16,800 trajectories**.
         - Option B (Pre-Specified Representative): `input_class_dependent` (1 cond $\times$ 3 arms $\times 8 \times 50 = 1,200$), `posterior_swap` (`SPA MIS` $\times 8 \times 50 = 400$, or 3 arms = 1,200), and Label Shift extremes `rare_10` + `common_10` + controls (4 conds $\times$ 3 arms $\times 8 \times 50 = 4,800$) = **6,400 trajectories** (or 7,200).
     - **Stage 3 — Partial Unseen Exposure (`limited_k10`):** Fixed total source size ($N_S=2,000$: $10 \times 185$ seen + $15 \times 10$ unseen; $N_{\text{val}}=300$: $10 \times 27$ seen + $15 \times 2$ unseen) drawn from spare `target_inventory` rows (`split_ids_limited_k10.npz`), 5 arms, 8 budgets, 8 repeats = **1,160 trajectories** (4 selectors) or **2,000 trajectories** (7 selectors).
     - **Stage 4 — Drift-Specific Error & Mechanism Analysis:** Diagnostic breakdown (0 GPU hours).
     - **Stage 5 — Targeted Drift-Specific Remedies:** Density estimator sensitivity (`Raw-512`, `Direct Logistic` vs `PCA-8`, 1,056 trajectories), `MLLS` + guard (0 GPU hours), `Contradiction Gate` (0 GPU hours), optional `FixMatch` (192 trajectories).
     - **Stage 6 — Final Statistical Analysis & Thesis Writing** (parallel through 19 November 2026).
  5. **Three-Device Compute Allocation & Seed Assignment (Owner 4/2/2 Decision, 7 November 2026):**
     - **Strict Seed–Device Allocation across all stages:**
       * **GB10 CUDA FP32:** `76960–76963` (4 confirmation repeats = 3,000 traj, ~45.8 hrs).
       * **Mac M3 Pro MPS FP32:** `76965–76966` (2 confirmation repeats = 1,500 traj, ~43.5 hrs). Uninterrupted execution.
       * **Colab A100 CUDA FP32:** `76964, 76967` (2 confirmation repeats = 1,500 traj, ~21.9 hrs = 157.4 CCU).
       Every seed's conditions, acquisition methods, budgets, and update arms remain on the SAME device (`AGENTS.md` §4).
     - Measured speeds: GB10 CUDA FP32 (~55.0 s/traj, ~65.5 traj/hr), Colab A100 (~52.5 s/traj, ~68.5 traj/hr @ 7.19 CCU/hr), Mac M3 Pro MPS FP32 (measured 113.6 s for full 512-step SPA trajectory, ~34.3–36.0 traj/hr blended).
     - Stage 1 wall-clock target: **45–46 hours** across all devices in parallel (GB10 ~45.8h, Mac ~43.5h, Colab ~21.9h).
     - Stages 2A and 2B allocations to be finalized during Stage 1 execution.
  6. **Protocol Deviation Record — Smoke-Test Official Scorer Execution:**
     - During end-to-end smoke testing on 6 November 2026, `scripts/confirmation/score_official_test.py` was executed on pilot test logits to verify output schema, hashing, and structural equivalence scoring.
     - **Formal Protocol Deviation:** This was a technical pipeline verification step. The resulting test scores are quarantined and must NEVER be used for method selection, tuning, or comparison.
     - Official-test scoring is strictly disabled and locked during all training stages until post-training final evaluation.
   7. **Strategic Protocol Clarification — Core Confirmation Standard (5 Independent Repeats 76960–76964) & Expansion Rule (76965–76967):**
      - **Core Confirmation Standard:** Primary statistical claims and paired comparisons are grounded in **5 independent confirmation repeats (`76960–76964`, $N=5, df=4$)** with 95% Student-$t$ intervals ($t_{0.975,4} = 2.776$). This guarantees Stage 1 closes 100% this weekend without compute bottlenecks.
      - **Expansion Rule:** Repeats `76965–76967` serve as a pre-specified expansion block. If time permits before the 19 November thesis submission deadline, results will be pooled into an $N=8$ analysis.
      - **Active 4-Node Parallel Allocation for Stage 1 (Convergence ~23:45 CET Saturday):**
        * **GB10 CUDA:** `76960, 76961` (2 repeats = 1,500 traj, actively training at ~56 traj/hr).
        * **Mac M3 Pro MPS:** `76962` (1 repeat = 750 traj, actively training via PID 10003 at ~39 traj/hr).
        * **Colab A100 CUDA:** `76963` (1 repeat = 750 traj, launched by user with persistent Google Drive checkpoints).
        * **Snake A6000:** `76964` (1 repeat = 750 traj; Slot 1 at 03:30 CET, Slot 2 at 15:00 CET).
        * **Expansion Seeds (`76965–76967`):** Held in reserve for post-pipeline expansion as time permits before 19 November.
- **Date / status.** 7 November 2026, Owner. Stage 1 launch approved; 4-node parallel execution active across GB10, Mac M3 Pro, Colab A100, and Snake A6000. Expected convergence Saturday night ~23:45 CET.

### D-21 Final Experiment Scope: Full Weighting Matrix and Source Exposure Ablation (k=0, 10, 20)
- **Question.** What is the final experiment scope, statistical repeat protocol, weighting matrix in non-uniform drifts, and source exposure design to scientifically investigate acquisition × weighting × drift × source exposure before the 19 November 2026 thesis deadline?
- **Choice (Owner, 7 November 2026).**
  1. **Strict Non-Interference Rule:** Never terminate running jobs, never rerun completed trajectories, and never delete existing results. Complete missing runs via resume mechanism.
  2. **Statistical Protocol (Core 5 Repeats + Expansion to 8):**
     - **Core Confirmation Standard:** Primary statistical claims and paired comparisons are grounded in **5 independent confirmation repeats (`76960–76964`, $N=5, df=4$)** evaluated with paired two-sided 95% Student-$t$ confidence intervals ($t_{0.975,4} = 2.776$).
     - **Expansion Rule:** Pre-specified expansion block `76965–76967` will be pooled into an $N=8$ analysis ($df=7, t_{0.975,7}=2.365$) if time and compute permit before 19 November. Existing results for `76965–76967` are strictly preserved.
     - **Dataset Separation:** Development (`6960–6964`), Confirmation (`76960–76964` core, `76965–76967` expansion), and Reserve (`76968–76969`) remain strictly segregated.
     - **7 Acquisition Methods:** `random`, `entropy`, `maxherding_conditioned`, `maxherding_unconditioned`, `badge`, `clue`, and `uherding_pool_bw` (adapted 15-NN pool bandwidth variant; original author-bandwidth collapse preserved as historical evidence).
     - **8 Target Budgets:** `%1, %5, %10, %20, %40, %60, %80, %100` ($B = \lfloor N_P \cdot f + 0.5 \rfloor$), with `%100` canonicalized under `shared_full_pool/` per `(trial, condition, regime, arm)`.
  3. **Stage 1 — Uniform Input Drift (Scope Preserved):**
     - $\rho \in \{0, 0.6, 1.0\}$, 7 acquisitions, 5 update arms (`SPA Equal`, `SPA IW`, `SPA MIS`, `SPA MIS Split`, `AO Equal`), 8 budgets, 5 confirmation repeats = **3,750 CNN trajectories** (6,000 for 8 repeats).
  4. **Stage 2A — Acquisition & Replay Curves in Other Drifts:**
     - All 14 independent non-uniform drift conditions:
       * Class-dependent input drift: `input_class_dependent`
       * Label shift rare: `label_rare_2`, `label_rare_5`, `label_rare_10` (+ 3 matched-size controls)
       * Label shift common: `label_common_2`, `label_common_5`, `label_common_10` (+ 3 matched-size controls)
       * Posterior drift: `posterior_swap`
     - 2 update arms: `SPA Equal`, `AO Equal`.
     - 7 acquisitions, 8 budgets, 5 repeats = **7,000 CNN trajectories** (11,200 for 8 repeats).
  5. **Stage 2B — Full Weighting Matrix (Supersedes 6-Condition Representative Design):**
     - Runs the remaining 3 weighting arms across **ALL 14 independent non-uniform drift conditions**:
       * `SPA IW`
       * `SPA MIS`
       * `SPA MIS Split`
     - Reuses `SPA Equal` and `AO Equal` trajectories directly from Stage 2A.
     - 7 acquisitions, 8 budgets, 5 repeats = **10,500 CNN trajectories** (16,800 for 8 repeats).
     - Combined Stage 2A + 2B Total: **17,500 CNN trajectories** (28,000 for 8 repeats).
  6. **Source Exposure Ablation ($k=0, 10, 20$):**
     - Promoted from minor side ablation to controlled exposure comparison against uniform $\rho=1.0$ (Zero Exposure, $k=0$, already in Stage 1).
     - **Parameterization by k-shot per unseen fine-type:**
       | Level | Unseen per fine-type ($k$) | Total unseen in source train | Unseen share in source train | Source train composition |
       |---|---:|---:|---:|---|
       | **k=0 (Zero Exposure)** | 0 | 0 | 0.0% | 2,000 seen + 0 unseen |
       | **k=10 (Limited Exposure)** | 10 | 150 | 7.5% | 1,850 seen + 150 unseen |
       | **k=20 (Higher Limited)** | 20 | 300 | 15.0% | 1,700 seen + 300 unseen |
     - **Experimental Equivalence & Strict Isolation:**
       * Total source train fixed at $N_S=2,000$ (seen prefix reduced deterministically).
       * Total source validation fixed at $N_{\text{val}}=300$ ($k=0$: 300 seen; $k=10$: 270 seen + 30 unseen; $k=20$: 240 seen + 60 unseen).
       * Target pool (2,500 images), evaluations (200 seen, 1,000 unseen), test inventory (10,000 images) 100% bit-for-bit identical across $k=0, 10, 20$.
       * Separate source checkpoints trained for each exposure level under the frozen Step 3 recipe.
     - **Full Matched Learning Curves (7 acquisitions, 5 arms, 8 budgets, 5 repeats):**
       * $k=0$: Reused directly from Stage 1 uniform $\rho=1.0$ (**0 additional trajectories**).
       * $k=10$: **1,250 CNN trajectories** (2,000 for 8 repeats).
       * $k=20$: **+1,250 CNN trajectories** (2,000 for 8 repeats).
     - **Prioritization & Governance:**
       * Mandatory primary comparison: $k=0$ vs $k=10$ with full matrix.
       * Pre-specified third exposure: $k=20$ fully prepared (manifests, checkpoint scripts, runner, unit tests) and executed as compute allows; $k=10$ is never sacrificed for $k=20$.
     - **Scientific Interpretation Rule:** Because changing source exposure alters both source composition and starting checkpoint, single contrasts ($k=10 - k=0$ or $k=20 - k=0$) reflect joint representation + weighting shifts. Weighting mechanisms are isolated via **difference of differences**:
       $$\Delta\Delta = [MIS - MIS\ Split]_{k} - [MIS - MIS\ Split]_{k=0}$$
  7. **Total Confirmatory Workload Summary:**
     | Stage | 5 Repeats (Core Mandatory) | 8 Repeats (Expansion) |
     |---|---:|---:|
     | Stage 1 (Uniform, 5 arms) | 3,750 | 6,000 |
     | Stage 2A (Non-uniform SPA/AO Equal) | 7,000 | 11,200 |
     | Stage 2B (Full Weighting Matrix) | 10,500 | 16,800 |
     | Source Exposure $k=10$ | 1,250 | 2,000 |
     | **Mandatory Core Total** | **22,500** | **36,000** |
     | Source Exposure $k=20$ | +1,250 | +2,000 |
     | **Total with $k=20$** | **23,750** | **38,000** |
     *(Stage 5 density sensitivity: 1,056 traj; MLLS + Guard: 0 GPU hrs; Contradiction Gate: 0 GPU hrs; FixMatch optional: 192 traj).*
  8. **Four-Device Optimization & Scheduling:**
     - **GB10 (RTX A6000, ~65 traj/hr):** Core repeats 76960, 76961.
     - **Snake (RTX A6000 GPU 0, ~65 traj/hr):** Core repeat 76964 (scheduled time-slots with watchdog soft-stop).
     - **Mac M3 Pro (MPS FP32, ~36 traj/hr):** Core repeat 76962 (uninterrupted background execution).
     - **Colab A100 (CUDA FP32, ~68.5 traj/hr @ 7.19 CCU/hr):** Core repeat 76963 (and reserve expansion as CCU permits).
     - Seed-device consistency maintained within every paired comparison. Official-test evaluation strictly quarantined and locked.
- **Date / status.** 7 November 2026, Owner approved. Standard operational scope governing all remaining pipeline execution.

### D-22 Mandatory Diagnostic Gate Before Stage 5: No Automated Remedy GPU Runs, Pre-specified Error Analysis Protocol, and Strict Matrix Prioritization
- **Owner decision, 7 November 2026.**
  1. **Core Confirmatory Execution Only:** Stages 1 (Uniform Input Drift), 2A (Non-Uniform Baselines: SPA Equal + AO Equal), 2B (Non-Uniform Weighting: SPA IW, MIS, MIS Split), and Source Exposure ($k=10, 20$) constitute the pre-specified confirmatory workload. Complete these strictly under the approved 5-repeat standard (`76960–76964`).
  2. **Strict Prohibition on Automated Stage 5 Remedy Launches:** No Stage 5 remedy or solution experiments shall be launched automatically on any device. This explicitly bans automatic execution of:
     - Alternative density estimator CNN screens (PCA-8 vs Raw-512 vs Direct Ratio).
     - MLLS + Guard prior correction runs.
     - Contradiction Gate / AO switching runs.
     - Class-aware acquisition or adaptation methods.
     - Semi-supervised / FixMatch comparison baselines.
  3. **Mandatory Error Analysis Protocol (Zero-GPU-Training Analysis First):**
     Before any remedy is proposed, evaluated, or approved, perform rigorous statistical error analysis using the telemetry and evaluations generated by the core experiments:
     - Validation accuracy and cross-entropy (CE).
     - Effective sample size (ESS) and weight concentration.
     - Realized target weight share ($\alpha$ vs count share $\beta$).
     - Class-by-class accuracy, minority class omission, and confusion patterns.
     - Acquisition selection distributions (unseen fine-type preference vs seen bias, class representation).
  4. **Four-Point Diagnostic Standard for Any Candidate Solution:**
     Every identified failure mode must be documented under a 4-point standard before a solution is considered:
     - **Observed Problem & Empirical Evidence:** Exact metrics, figures, or tables demonstrating the deficit.
     - **Plausible Causes & Alternative Explanations:** Competing hypotheses and confounding factors evaluated.
     - **Targeted Mechanism:** Why the proposed solution specifically addresses the identified deficit rather than general regularization.
     - **Formal Verification Plan:** Exact testable hypothesis, baseline comparator, required trajectory count, and verification protocol.
  5. **Explicit Owner Approval Gate:**
     No solution GPU experiment shall be launched without explicit written owner authorization. Decisions will be made collaboratively based on diagnostic evidence. Training-free analytical preparation is permitted.
  6. **GPU Allocation Priority:**
     All computational resources (Snake, GB10, Mac, Colab) must be dedicated exclusively to completing the missing core confirmatory matrix (Stages 1, 2A, 2B, and Exposure $k=10, 20$). Upon completion of the core matrix, the pipeline must NOT automatically roll into exploratory remedy experiments or 8-repeat expansion; the agent must halt, report comprehensive findings, and await owner review.
  7. **Operational Integrity:**
     Active experiments must not be terminated; existing calendar reservations must not be compromised; scientific scope and experimental controls must remain unchanged.
- **Date / status.** 7 November 2026, Owner approved. Binding constraint governing all pipeline execution and transition gates.

### D-23 Deterministic-mode discrepancy in the first confirmation campaign

- **Question.** The frozen update recipe (D-18, D-20) specifies deterministic FP32. Did the first confirmation campaign (7–10 November 2026) run that way, and what follows if it did not?
- **Evidence.** `metadata.json` of every package records `deterministic_algorithms`. Counted over all completed trajectories (10 November 2026):

  | Host | Stage | `deterministic_algorithms` | Trajectories |
  |---|---|---|---:|
  | Snake | 1 and 2 | False | 13,350 |
  | GB10 | 1 | False | 1,629 |
  | Mac | 1 | False | 815 |
  | Mac | 3 (seed 76962) | False | 500 |
  | GB10 | 2 (seed 76960) | True | 3,500 |
  | Colab | 1 and 2 (seed 76963) | True | 2,150 |
  | Mac | 3 | True | 1,042 |
  | Snake | 3 (partial) | True | 107 |

  16,294 of 23,093 trajectories (70.6 %) ran with the flag off; 6,799 ran with it on. Precision (FP32, TF32 off) was as specified everywhere.
- **Confirmed.** The recipe (optimiser, rate, steps, batch, seeds, batch order, augmentation) was the same in both groups; only the cuDNN algorithm choice differed. A same-device replay with the flag on reproduces a flag-on run bit for bit (Snake, Mac). The [incident report](confirmation/incident_and_recovery_report.md) records that a flag-on replay of a flag-off Snake run differs in step-512 accuracy by 0.3–0.8 pp per trajectory (five trajectories). The cost of the flag is small: median seconds per trajectory 44.1 on vs 46.9 off (GB10), 25.2 vs 20.5–21.4 (Snake), 98.8 vs 90.7–91.9 (Mac).
- **Not established.** Whether the flag changes any mean contrast. The per-trajectory differences are of the size of run-to-run noise, but no paired on/off comparison over a full condition exists. Cause, read from the code: at commit `dc13af7` `run_stage1.py` prints "FP32 deterministic" but never calls `torch.use_deterministic_algorithms`; only the command-line entry of `run_unified_update.py` did. The GB10 copy of `run_stage2.py` contained the call, which matches the flag being on for GB10 Stage 2.
- **Consequence.** The 16,294 trajectories are valid samples of the recipe but are not bit-reproducible and deviate from the frozen protocol. They remain development evidence on the held-out diagnostic set. The official-test rerun (D-26) runs every trajectory with the flag on and replaces these cells for the core conditions.
- **Safeguards.** Every runner calls `configure_determinism`; the worker audit and `verify_rerun_artifacts.py` reject a package whose metadata does not record deterministic FP32.
- **Date / status.** 10 November 2026, recorded at the owner's request.

### D-24 Concurrent writes into the same package folders on Snake

- **Question.** Which trajectories were written by two processes at once, and what can still be used from them?
- **Evidence.** On 9 November 2026 two orchestrators on Snake (`snake_chain_session_20261109_0130` and `snake_gpu1_opportunistic_20261109_080254`) processed Stage 2 packages of seed 76962 at the same time. The runner deleted an unfinished trajectory folder before starting it and held no lock. A scan of all 13,458 Snake trajectory folders found 888 with two step-512 rows in `evaluations.jsonl`: 142–149 in each of `label_common_10`, `label_common_10_control`, `label_common_2_control`, `label_common_5`, `label_common_5_control` and `posterior_swap` for seed 76962, and 9 for seed 76961. In 19 of them `steps.jsonl` is broken (392–513 lines or interleaved text). GB10 (5,130 folders), Mac (2,359) and the Colab downloads (2,150) show none.
- **Confirmed.** Both writers ran the same configuration: the folder path encodes seed, condition, method, budget, regime and arm; the two step-512 rows carry identical batch-order and augmentation hashes in all 888 folders; `complete.json` agrees with the folder path. The saved step-512 logits equal the later of the two rows in all 888 folders, and the held-out table uses that row. The two rows differ in accuracy in 830 folders (runs were not deterministic, D-23) and coincide in 58.
- **Not established.** Which process wrote each intermediate file (steps 64, 128, 256) and each `steps.jsonl`. The weights are not part of the batch-order hash; that `complete.json` and `weight_ledger.csv` agree for these folders was not recomputed.
- **Consequence.** For the 888 trajectories only the step-512 held-out values are used. Their rows at steps 64–256 and the 19 broken step logs are excluded from learning curves and per-step weight diagnostics. Nothing was deleted.
- **Safeguards.** One exclusive lock per package folder, holding host and PID (`acquire_package_lock`); a second writer is refused, and a partial folder is removed only by the lock holder. Tests: `tests/test_rerun_safety.py::PackageLockTests`. In the pre-launch trial two workers reached for the same package in the same second and the second was refused.
- **Date / status.** 10 November 2026, recorded at the owner's request.

### D-25 Seen and unseen groups in the official-test scorer under source exposure

- **Question.** How does the scorer decide which test images are of seen fine types when the source set holds a few unseen-type images (k = 10, 20)?
- **Evidence.** `score_official_test.py` took the seen fine types from the fine labels present in `source_train`. With k = 10 or 20 the source set holds every fine type, so all 25 types counted as seen: on the real manifests of seeds 76960, 76962 and 76964 the scorer marked 1,500 of 1,500 ρ = 1 test images as seen (design: 0).
- **Choice.** Seen fine types come from the design of the seed: the fine types of `target_development_seen`, which hold seen types only and are identical for k = 0, 10 and 20 (checked on 5 seeds × 3 exposure levels). The posterior-swap exchange types use the same source. Test: `ScorerSeenTypesTests`.
- **Effect on existing outputs.** Overall accuracy and cross-entropy were never affected. The only prepared file that carries the wrong grouping is `results/summary/confirmation/mac_interim_scores.csv`: its 1,500 rows with k > 0 have `seen_accuracy` equal to `target_accuracy` and an empty `unseen_accuracy`. That file is already unusable because of the test-preprocessing defect (D-26) and is not tracked. The Stage 3 held-out summaries (`all_verified_heldout_evals_22750.csv`, `heldout_exposure_ablation.csv`, the Stage 3 section of the held-out report) do not pass through the scorer; they take the groups from the fixed held-out sets, and in all 1,500 k > 0 rows `unseen_acc` equals the ρ = 1 target accuracy as it should. No prepared Stage 3 summary needs correction.
- **Date / status.** 10 November 2026, recorded at the owner's request.

### D-26 Official-test rerun: scope, order and gates

- **Question.** After the test-inference defect (official-test logits computed without the 112 × 112 resize and normalisation; final weights not saved), what is rerun, where, and under which gates?
- **Evidence.** [Preprocessing bug audit](confirmation/preprocessing_bug_audit.md), [incident report](confirmation/incident_and_recovery_report.md), [launch record](confirmation/rerun_launch_record.md).
- **Choice (Owner, 10 November 2026).**
  1. **Scope.** The approved production scope is the 11,250-trajectory core (Option B): Stage 1 (ρ = 0, 0.6, 1), source exposure k = 10 and 20, and four Stage 2 conditions (`posterior_swap`, `input_class_dependent`, `label_common_10`, `label_common_10_control`), five seeds, deterministic FP32.
  2. **Tier 2 is gated.** The other ten label-shift conditions (12,500 trajectories) are prepared as job definitions (`_state/queue_tier2_gated.json` on each host) and do not start by themselves. Launching them needs an explicit owner decision on schedule, compute and thesis progress.
  3. **Devices.** Snake runs seeds 76963, 76960, 76962, 76964 (the two A6000 GPUs give bit-identical results); GB10 runs seed 76961. A seed never changes host.
  4. **Official-test scoring.** No official-test accuracy is computed or inspected while the core is being produced. Integrity checks on finished trajectories are label-blind. The scoring and analysis protocol is frozen in [official_test_analysis_protocol.md](confirmation/official_test_analysis_protocol.md) and is applied once, when all 45 core packages are complete and verified. Intermediate official-test performance is not used to change settings, select conditions or alter the scope.
  5. **Running jobs** are not stopped or restarted without need.
- **Date / status.** 10 November 2026, Owner. Core running since 13:06 CET.

### D-27 Final checkpoints on GB10: bounded retention and verified offload

- **Question.** GB10 has about 60 GB free; one package of final checkpoints is 11.2 GB. Can checkpoints be kept without filling the disk?
- **Choice (Owner, 10 November 2026).** Omitting checkpoints is not the default.
  1. `checkpoint_retention.py` runs beside the GB10 worker. Before a package starts it keeps checkpoints if at least 35 GB are free and omits them otherwise; below 5 GB it creates the STOP file. A running package is never edited.
  2. `offload_gb10_checkpoints.py` runs on the Mac (GB10 cannot reach Snake). For every finished package it streams the checkpoints to `/experiments/emree00/thesis-ada-rerun/gb10_checkpoint_archive` on Snake, recomputes SHA-256 and size there against `complete.json`, and deletes a GB10 copy only after its archived copy has been verified. A wrong count or hash deletes nothing (tested on a copied trial package).
- **Residual risk, stated exactly.** The two exposure packages of seed 76961 (500 trajectories) started before this decision and have no checkpoints. If the Mac is offline for long, later packages are written without checkpoints once free space falls below 35 GB. For such trajectories the weights can be recovered only by a deterministic replay on GB10 (about 55 s per trajectory), which can be verified against the `final_parameter_sha256` recorded in every `complete.json`. A replay is a recomputation, not a stored artifact: it depends on GB10, its software versions and the inputs staying available. The inference guard and the logit hashes show that saved logits belong to the trained model and the stated preprocessing; they do not allow any new quantity to be computed from that model. They are not a substitute for the weights.
- **Verification in place of weights.** `verify_rerun_artifacts.py` recomputes, independently of the runner, the logit hashes, image IDs, held-out accuracies, weight hashes from the ledger, selection hashes and input hashes of every finished trajectory (first run: 1,236 trajectories on both hosts, 0 problems).
- **Date / status.** 10 November 2026, Owner. Retention and offload running.

### D-28 Rented GPUs and group-level device allocation for the rerun

- **Question.** Snake is shared and yields often; the core would finish on 12 November without paid compute. Can rented GPUs take part of the work without repeating finished trajectories and without splitting a comparison across devices?
- **Evidence.** On 10 November at 21:40 CET every seed had ρ = 1 finished on its home machine, so moving a whole seed would repeat at least 250 valid trajectories per seed. The frozen analysis ([protocol](confirmation/official_test_analysis_protocol.md)) forms paired differences inside one package, plus one cross-package quantity, the exposure contrast (k = 10, 20 against k = 0 at ρ = 1).
- **Choice (Owner, 10 November 2026).** Allocation is by comparison group, not by seed. Within a seed these packages share one device:
  - G1: ρ = 1, k = 10, k = 20 (exposure contrast);
  - G2: ρ = 0 and `posterior_swap` (`posterior_control` is scored on the ρ = 0 models);
  - G3: ρ = 0.6 and `input_class_dependent` (the matched-uniform control is scored on the ρ = 0.6 models);
  - G4: `label_common_10` and its control;
  - Stage 5: each label-shift condition with its control.
  This keeps every compared pair on one device (thesis section 6.6). It relaxes the project rule in `CLAUDE.md` section 4 that a whole repeat stays on one device; comparisons across groups of one seed (for example ρ = 0 against ρ = 0.6) may now span devices and are reported with the device of each package.
- **Ownership.** A group belongs to the device that started any of its packages. No finished trajectory is repeated. `_state/ownership.json` on Snake lists the primary device of every package. If a primary fails integrity or cannot finish, a backup run may replace the whole group; a duplicate is never chosen by accuracy.
- **Budget.** Owner ceiling 25–35 USD on Vast.ai on-demand instances, one validated pilot first, no scaling without authorisation.
- **Safeguards unchanged.** Same commit (`7a2347f`, code tree `a7bdd2d1…`), same package versions as Snake, deterministic FP32, inference guard, package lock, label-blind verification, final checkpoints kept and archived on Snake, official-test scoring locked until the 45-package trigger.
- **Date / status.** 10 November 2026, Owner approved ("İkisini de onaylıyorum"). Snake queue reordered at 21:20 UTC; groups G2–G4 of seeds 76962 and 76964 assigned to the first rented GPU.

### D-29 Snake disk quota: checkpoint archiving plan revised (open owner decision)

- **What happened.** On 11 November 2026 at about 03:00 CET every archive transfer to Snake failed with "Disk quota exceeded". Snake enforces a per-user quota of 100 GB (soft) / 105 GB (hard) on `/experiments` and on `/data`, and 50 / 55 GB on `/home`. The free space reported by `df` (4.3 TB) had been taken as available space in D-27 and in the rental plan; that was wrong. At the time `/experiments` held 105 GB: 80 GB of Snake's own packages, 13 GB of GB10 archive and 4.4 GB of incomplete rental transfers.
- **Risk that was averted.** Snake's own workers write to `/experiments`. With the quota exhausted, the trajectories of the booked slots of 11 November (04:00–09:00) would have failed on write.
- **Measures taken, none of which removes a valid artifact.**
  1. The three archivers were stopped. Incomplete transfer folders (no verification marker) were removed; their sources are intact on the rented hosts and on GB10.
  2. The one fully archived GB10 package was re-hashed on `/data` (250 checkpoints against `complete.json`) and its duplicate on `/experiments` was removed.
  3. Finished Snake packages are relocated from `/experiments` to `/data/emree00/thesis_rerun_snake_packages`: copy, checksum comparison of every file, then a symlink at the original path. Log: `_state/quota_relocation.log`.
  4. Every small output file (everything except checkpoints) of all four hosts is mirrored to the Mac every 15 minutes (`scripts/confirmation/mirror_outputs.sh`), so logits, held-out files, ledgers, selections and metadata survive the loss of any single host.
  5. Two finished packages per rented GPU are archived to Snake with the full verification of D-27 but as a single copy (`/data` for rental 1, `/home` for rental 2); the second copy is not feasible under the quota. Their local copies are deleted only when that instance has less than 30 GB free.
  6. A disk guard on each rented GPU creates the STOP file below 8 GB free, so work stops cooperatively and never fails on a full disk.
- **Capacity, stated exactly.** One checkpoint is 44.8 MB. Core: 11,250 checkpoints = 504 GB. Stage 5: 12,500 = 560 GB. Persistent space under our control: Snake about 250 GB in total across three disks (135 GB of it needed for Snake's own 3,000 trajectories), GB10 about 95 GB free on a shared disk, the Mac 36 GB. Each rented GPU has 150 GB, enough for about 3,300 checkpoints, and it exists only while the instance is kept (running or stopped, storage is billed).
- **Consequences.**
  - Full checkpoint retention for the core cannot be completed on Snake, GB10 and the Mac: about 240 GB of rental checkpoints have no permanent place. Until the owner decides, the rented instances keep them and must not be destroyed.
  - Stage 5 with every checkpoint kept has nowhere to be stored. A third rented GPU for Stage 5 was therefore not rented on the night of 10–11 November although its compute cost alone met the owner's criterion.
- **Options for the owner.** (a) More permanent storage: a quota increase on Snake, or an external drive on the Mac. (b) A rented instance with a large disk as a temporary store (0.20 USD per GB and month, about 4.6 USD per day for 700 GB). (c) A reduced retention rule for Stage 5 (all outputs and logits kept, checkpoints for a stated subset).
- **Date / status.** 11 November 2026, recorded during the night; owner decision pending.

### D-30 Stage 5 production on a third rented GPU with its own large disk

- **Decision (owner delegation, 11 November 2026, night).** The owner asked for a third rented GPU for Stage 5 if it could be handled safely, and delegated the rental and verification while asleep.
- **Why a large-disk instance.** Checkpoint storage is unresolved (D-29): Snake's quota and the measured Google Drive upload rate (1.7 MB/s sustained with rclone's shared client ID) cannot absorb Stage 5's 560 GB in time. A rented instance with a 400 GB disk keeps its own Stage 5 checkpoints locally, so no checkpoint is omitted and none depends on a transfer. The instance must not be destroyed until its checkpoints are archived elsewhere; when its queue ends it is stopped, and only storage (about 0.11 USD/h) is billed.
- **Instance.** Vast m:31700 (Quebec), RTX 4070 Ti SUPER, Ryzen 9 9900X, 400 GB, 0.312 USD/h including disk, upload 4 USD/TB. Chosen over the cheapest 400 GB RTX 4080 (m:137344, 0.345 USD/h) because its DLPerf is within 4 % at lower cost; throughput is measured in the validation, not assumed.
- **Scientific constraints.** All 50 Stage 5 packages (10 label-shift conditions, each with its control, five seeds) run on this one device; every condition and its control are therefore on the same device. Stage 5 does not share packages with the core. Settings, code tree (commit `7a2347f`) and validation are those of D-28.
- **Order.** Condition pairs in the order label_rare_10, label_common_5, label_rare_5, label_common_2, label_rare_2, each over the five seeds, so complete N = 5 conditions accumulate.
- **Gates unchanged.** Official-test scoring of Stage 5 is a separate gate and stays locked.
- **Date / status.** 11 November 2026, 05:15 CET rented; production starts after the validation passes.

### D-31 Checkpoint archive on the owner's Google Drive

- **Decision (owner, 11 November 2026).** Use the owner's existing 5 TB Google Drive instead of new storage. Owner-authorised OAuth with the restricted `drive.file` scope; a dedicated OAuth client (project "My First Project", app "rclone thesis archive", Desktop client) replaced rclone's shared client after the shared one was measured at 1.7 MB/s sustained. Credentials are never printed or committed; the client file was loaded into rclone by a script.
- **Capacity.** 5 TiB total, 4.99 TiB free on 11 November.
- **Measured upload, rental 1 to Drive, own client.** 13.5 MB/s with one transfer, 37.5 with four, 46.1 with eight (16 checkpoints, 717 MB).
- **Full-package test.** Package `s1_76962_input_rho_0` (250 checkpoints, 4,238 files, 11.3 GB) uploaded directly from rental 1 in 501 s (22.5 MB/s including hashing). Verified: all 250 remote checkpoints have the size and SHA-256 that Google reports equal to `complete.json`; `outputs.tar` and the manifest match; after download, 3,988 output files equal the manifest, and 3 sampled checkpoints load and reproduce their recorded parameter hash.
- **Rolling archive.** `scripts/confirmation/drive_archive.py` runs on each rented GPU (tmux window `drive`), archives every finished package, and deletes local checkpoints only for verified packages, only below 30 GB free, after re-verifying the remote listing. Small outputs are never deleted; all of them are also mirrored to the Mac.
- **Daily limit.** Google states 750 GB per user per day for uploads; not confirmed for Google AI Pro, so treated as applying. Three rentals produce about 28 GB/h of checkpoints; the instance disks absorb any short overflow.
- **Not yet covered.** Checkpoints on GB10 (project rules keep credentials off GB10) and Snake's own packages; both are within their local limits and will be relayed later.
- **Date / status.** 11 November 2026, 05:50 CET, owner-delegated; running.

### D-32 Fourth rented GPU and full-matrix allocation

- **Decision (owner delegation, 11 November 2026, 06:00).** Rent a fourth GPU if it saves at least 4 hours on the full matrix for at most 5 USD net; the owner delegated the decision and the rental.
- **Instance.** Vast m:56698 (Ontario), RTX 3090, EPYC 7532 16 vCPU, 150 GB, 0.262 USD/h with disk, upload 2 USD/TB. Validation (same script as D-28): replay difference 0.0, reload parity 10/10, inference guard 0.0, 121.5 trajectories/h with one process, 170.2 with two (bit-identical to solo).
- **Snake gap found.** Snake has no booked slot from 11 November 09:00 until 12 November 02:00. Its unstarted exposure group of seed 76960 (k = 10, 20; ρ = 1 already on Snake) would have held the core gate until 12 November. The group moved to rental 4 with its ρ = 1 package rerun there (250 trajectories repeated; Snake's ρ = 1 copy stays as backup; primary chosen by schedule, never by score), as in D-28.
- **Allocation (whole comparison groups and condition pairs only; started packages never moved; the queue tool refused two that had just started).**
  - Rental 1: its core groups of seeds 76962 and 76964 (G3, exposure 76962) and then Stage 5 pairs common_5 (76963, 76964), rare_5 (all seeds).
  - Rental 2: its core G4 packages, then Stage 5 common_2 (all seeds) and rare_2 (76960).
  - Rental 3: Stage 5 rare_10 (all seeds) and common_5 (76960–76962).
  - Rental 4: exposure groups of 76960 and 76964 (each with its ρ = 1 rerun), then Stage 5 rare_2 (76961–76964).
  Check after the moves: all 45 core and 50 Stage 5 packages assigned exactly once; the only duplicates are the three ρ = 1 backups on Snake; no pending job without checkpoints.
- **Projection at 06:20 CET.** Core gate about 15:00 today (rental 4). Full matrix about 03:00–05:00 on 12 November (three GPUs: about 09:00). Hours saved about 4–6; net extra cost about 0.6–1 USD. Vast credit (19.9 USD) runs out near 22:30 tonight at 1.15 USD/h: a top-up is required.
- **Safeguards unchanged.** Deterministic FP32, commit 7a2347f, inference guard, package locks, checkpoints kept, rolling Drive archive with verification before any deletion (D-31), scoring gates locked.
- **Date / status.** 11 November 2026, 06:15 CET; running.
- **Rebalance, 11 November 06:50 CET.** Measured rates: rental 1 206/h, rental 2 244/h, rental 3 219/h, rental 4 about 180/h. Rental 3 would finish about 5 h before rental 1, so the unstarted Stage 5 pair label_rare_5 (seed 76964, with its control) moved from rental 1 to rental 3. Projected finishes: rental 1 about 02:30, rental 2 about 02:10, rental 3 about 02:05, rental 4 about 01:40 on 12 November.
- **Snake finished, 11 November 06:46 CET.** All 10 Snake packages (2,500 trajectories) done, worker audit clean on each; Snake's queue is empty.
- **Rental 3 archive gap, found 11 November 08:50 CET.** Rental 3 had neither rclone nor the Drive remote, so its archiver failed every pass from 06:52 (nothing uploaded, nothing deleted). Fixed at 09:25: the rclone binary of rental 4 (v1.76.0, SHA-256 62e4d3e5…527e, checked on both hosts) and the owner's remote configuration were copied from the Mac; the running archiver picks them up on its next pass. GPU check at 09:20: all four rentals show the recorded GPU UUIDs, two workers each, 71–99 % utilisation, no thermal throttling. Rental 3's 400 GB disk: its 18 packages need about 205 GB; the unused half costs about 0.05 USD/h (about 1 USD to the end) and cannot be shrunk on a running instance, so it stays. Rental 4 added to rerun_status.sh and mirror_outputs.sh.
- **Idle Snake and GB10 used, 11 November 10:00 CET.** Snake's queue had ended and GB10's ends near 13:30, while every rental runs to about 02:00. Two unstarted Stage 5 pairs moved, each pair whole on one device, checkpoints on: label_rare_5 of seed 76963 from rental 1 to Snake (yielding mode, no slot until 12 November 02:00; started on GPU 0 at 09:57; it fits Snake's quota, a second pair would not), label_rare_5 of seed 76964 from rental 3 to GB10 (after its last core package; 290 GB free, retention keeps checkpoints above 35 GB). Effect: about 4.8 rental-hours (about 1.4 USD) saved; rental 1 now ends about 23:50, rental 3 about 00:00, rental 2 about 02:15 (the full-matrix end), rental 4 about 01:10. The core gate (about 14:25, rental 4's exposure group of seed 76964, which must stay on one device) cannot be moved earlier: no idle GPU is faster than rental 4's two workers.
- **Core gate reached, 11 November 14:47 CET.** All 45 core packages done (worker audit clean each); the only duplicates are the three planned ρ = 1 backups on Snake (seeds 76960, 76962, 76964). The independent verifier runs on every host before any scoring request.
- **Rebalance, 11 November 14:50 CET.** Rental 2 slowed to 234/h and would end about 02:40, 3 h after rental 1 (about 23:35). Its last unstarted pair, label_rare_2 of seed 76960 with its control, moved to rental 1. Projected: rental 1 about 01:55, rental 2 about 00:35, rental 3 about 23:55, rental 4 about 01:25; GB10 pair about 20:25; Snake's remaining control package depends on other users.
- **Core scoring, 11 November 15:20 CET.** Owner go-ahead at about 15:05; the 45 core packages were scored once with the frozen scorer and analysis (hashes unchanged). Primary copies, verifier outcome and outputs: [core scoring record](confirmation/core_scoring_record.md). Stage 5 scoring stays locked behind its own gate.
- **Rebalance, 11 November 20:00 CET.** Rental 1 would end about 02:25, 2.7 h after rental 3 (about 23:45). The tail pair label_rare_2 of seed 76960 with its control (unstarted) moved from rental 1 to rental 3, checkpoints on. Projected: rental 3 about 01:55, rental 1 about 23:55, rental 2 about 00:30, rental 4 about 01:10. Snake (sdc1 quota 94.7/100 GB) cannot hold a pair with checkpoints; GB10 would end it about 03:00.

### D-33 Fixed acquired-share sweep and thesis evidence

- **Date:** 12 November 2026.
- **Question:** How much of density weighting's effect is associated with the total acquired share, and where does this mechanism fall short under label swap?
- **Decision:** Use the owner's revision of Fable's plan. Run the 2,000 trajectories in the [sweep protocol](confirmation/share_sweep_protocol.md), with all eight arms of a cell on one GPU. Use paired intervals without a practical equivalence claim. Test MIS split's weight identity directly. Treat test-selected best-on-grid shares and density share gaps as exploratory hindsight and the explained-share ratio as path-specific description.
- **Evidence:** The existing matched MIS, MIS split and Equal arms identify the two experimental contrasts at the observed MIS share. The fixed-share arms intervene directly on group allocation while holding the acquired rows and training recipe fixed. The existing RQ1 interaction and batch diagnostics provide a second candidate contribution.
- **Cutoff:** Use the existing evidence if the sweep has not been scored and analysed by the evening of 15 November. Finish the thesis and supervisor evidence summary on 16 November. Official scoring and Overleaf submission retain their separate approval gates.
