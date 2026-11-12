
# Plan

Each step ends with the listed output. Status: `open` (being worked on), `review` (output ready for the owner),
`done` (owner approved, with date). Work on one step at a time. A step in `review` waits for the owner’s approval before the next step opens.

**Latest owner revision, 7 November 2026 ([D-21](docs/decisions.md#d-21-final-experiment-scope-full-weighting-matrix-and-source-exposure-ablation-k0-10-20)):**
Main confirmation experiments prioritize **5 independent confirmation repeats (`76960–76964`)** with paired contrasts and two-sided 95% Student-$t$ intervals ($df=4, t_{0.975,4}=2.776$), with pre-specified expansion to **8 repeats (`76960–76967`, $df=7$)** if compute and time permit before 19 November 2026. Seeds `76968–76969` remain unused in reserve. Common fractional budget grid across all drift families: **`%1, %5, %10, %20, %40, %60, %80, %100`** ($B = \lfloor N_P \cdot f + 0.5 \rfloor$) with `%100` ($B=N_P$) canonicalized once per `(trial, condition, regime, arm)` under `shared_full_pool/`. Target acquisition comparison set (`D-20`/`D-21`): `random`, `entropy`, `maxherding_conditioned`, `maxherding_unconditioned`, `badge`, `clue`, and `uherding_pool_bw` (adapted pool bandwidth; original UHerding's author-bandwidth collapse to margin is preserved as historical evidence). Execution proceeds in 6 structured stages across 4 devices (**GB10 CUDA FP32**, **Snake RTX A6000 GPU 0 CUDA FP32**, **Colab A100 CUDA FP32**, and **Mac M3 Pro MPS FP32**): Stage 1 (Uniform input drift $\rho \in \{0, 0.6, 1.0\}$, 5 arms, 3,750 traj), Stage 2A (Full acquisition and replay learning curves across all 14 independent non-uniform drift conditions: Class-dependent, Label shift rare/common 2/5/10 + controls, Posterior swap; `SPA Equal` + `AO Equal`, 7,000 traj), Stage 2B (Full Weighting Matrix across all 14 independent conditions: `SPA IW`, `SPA MIS`, `SPA MIS Split`, 10,500 traj), Stage 3 (Source Exposure Ablation $k=0, 10, 20$, 1,250 traj for $k=10$, +1,250 traj for $k=20$), Stage 4 (Drift-specific error and mechanism analysis), Stage 5 (Targeted remedies: density sensitivity, `MLLS` + guard, `Contradiction Gate`), and Stage 6 (Final statistical analysis & thesis writing). Total mandatory core workload: **22,500 CNN trajectories** (23,750 with $k=20$; 36,000 / 38,000 for 8 repeats). Stage B (`1,050` trajectories) and `D-18`/`D-19` are preserved intact as development evidence.

| # | Step | Output for the owner | Status |
|---|---|---|---|
| 0 | **Scope** — RQs, datasets, learner, methods, budgets, trials, what is in and out | `docs/scope.md` | done (2026-11-04) |
| 1 | **Archive evidence inventory** — check one saved comparison before scheduling training | verification summary and evidence gaps | done (2026-11-04) |
| 2 | **Data** — CIFAR first; freeze class and fine-type shares, split sizes and leakage checks before training; audit PACS separately | class-share and split figures, test output | done for CIFAR (2026-11-04) |
| 3 | **Source training** — [rate comparison, checkpoint stability and settings review](docs/cifar_source_validation/recipe_selection.md) | validation curves by step and rate, checkpoint stability, [recipe audit](docs/cifar_source_validation/source_recipe_audit.md) | done (2026-11-04) |
| 4 | **Weights** — define the training estimand and assumptions for Equal, IW, GMM MIS and MIS split | [Owner validation plan](docs/importance_weighting/validation_plan.md), formula tests, density diagnostics, weight ledger and full and per-step ESS | done (2026-11-05): R1–R13 approved; validation confirmed on the 2,500-image pools ([decision report](docs/importance_weighting/step4f_decision_report.md)) |
| 5 | **Update settings** — optimiser, momentum, weight decay, schedule, learning rate, length, BatchNorm, precision, augmentation and mechanism; check saved evidence before running | evidence and decision table, including failed runs | done (2026-11-06): 720-trajectory five-repeat Equal screen + 54-trajectory 1024-step pilot audited; owner approved frozen recipes (D-18): SPA LR=0.0003 × 512 steps, Acquired-only LR=0.0003 × 512 steps |
| 6A | **CIFAR development baselines and problem analysis** — run the reference comparisons for RQ1 and RQ2 on development splits | paired results, diagnosed problems and proposed contrasts | done for Stage B development screen (2026-11-06, 1,050 trajectories); transitioned to D-20 6-Stage Confirmation Plan |
| 6B | **D-21 Confirmation & Full Weighting Scope** — execute Stages 1–3 (22,500 core traj; 23,750 with $k=20$) across 5 core repeats (`76960–76964`, expandable to 8) on GB10, Snake, Colab A100, and Mac MPS | unified runners, Stage 2A/2B runner, $k=10/k=20$ source exposure manifests & checkpoints, confirmation results, run logs | open (Stage 1 actively training; Stage 2 & Source Exposure infrastructure complete) |
| 7 | **Analysis & Thesis Writing (Stage 6)** — reproducible thesis figures and tables from saved results | `figures/`, `results/summary/` | open (parallel with Stages 1–5 through 19 November 2026) |

**12 November owner revision ([D-33](docs/decisions.md#d-33-fixed-acquired-share-sweep-and-thesis-evidence)).**
The active thesis follow-up is the [fixed acquired-share sweep and evidence protocol](docs/confirmation/share_sweep_protocol.md).
Prepare and verify the 2,000-run sweep, analyse existing RQ1 and RQ2 evidence in parallel with execution, and prepare the
one-page supervisor summary. Use the guaranteed analysis if the sweep has not been fully scored and analysed by the evening
of 15 November. Thesis and supervisor summary due 16 November. Sweep scoring and Overleaf submission each retain their
owner approval gate. See the [verified launch record](docs/confirmation/share_sweep_launch_record.md).

FixMatch-style updating is optional after the core work. Check archived evidence first. Proceed only if time remains and the owner approves the comparison.

## Inputs from the archive (finishing there, then checked here)

- Mac: CIFAR CNN IW comparison (equal, IW, MIS, MIS split; FP32; 10 trials × 4 conditions × 1/5/20 %).
  Complete. Keep as direct-ratio development evidence. See archive record TR-0083.
- GB10: PACS settings audit (precision, BatchNorm, augmentation, mechanism, class-weighted source, 224 px), source
  annealing diagnostic, PACS Stage 0 learning-rate stage.
- Confirmed CIFAR results (RQ1 mode interaction, MIS ≈ MIS split, MIS split − equal): candidates for reuse under
  `CLAUDE.md` §6.
- Reviews to carry into step 0: literature on weighting (`notes/reviews/2026-11-04_literature_weighting.md`),
  validation options (`notes/reviews/2026-11-04_validation_options.md`), CNN settings audit
  (`notes/reviews/2026-11-04_cnn_settings_audit.md`) — all in the archive.

## Step 6 development and confirmation

- **6A.** Use development splits to compare Equal, IW, MIS and MIS split
  under the planned drifts. Within each condition and acquisition method,
  use the same checkpoint, acquired IDs and update recipe across weighting
  arms. Report target accuracy and drift-specific metrics, global and step
  ESS, acquired weight share, failed updates and how the weighting contrast
  varies with acquisition and budget. Record competing explanations. Reserve
  the confirmation repeats and record the baseline comparisons before 6A.
- **6B development.** For a measured problem, or a well-supported literature
  mechanism that could occur here, document the problem and an observable
  prediction. Check for that signature on development data before testing
  a remedy. State the comparison, the success criterion and what would
  rule out the proposal. Obtain owner approval before adding a method or
  running a new experiment.
- **Platform relevance.** Prioritise open problems from [Fedeli's thesis and the
  subsequent IWDA publication](docs/importance_weighting/literature_review.md#what-the-primary-papers-establish)
  when the problem can occur in the current platform and the CIFAR study can
  test it. Start with the interaction of drift type, density estimator,
  reweighting rule and learner, including GMM stability in high-dimensional
  features at small label budgets. Check what later work already resolved.
  For each candidate, record the platform behaviour affected, the existing
  inputs and label access it requires, and the smallest test that would
  justify a change. Separate the author's stated future work from our
  interpretation for one-shot CNN updates.
- **6B confirmation.** Before viewing any official test outcomes, freeze
  the methods, settings, budgets, conditions, paired contrasts, primary
  metrics and failure handling. Record code, configuration and split IDs.
  Verify the reserved repeats and split boundaries. Apply the frozen methods
  to each repeat's allowed unlabelled acquisition pool. Use official-test
  images only for final inference and reveal their labels for scoring
  after predictions are fixed. Confirm the baseline
  comparisons even if no new candidate is justified. Label any result-led
  follow-up exploratory until it has independent confirmation.
- Complete CIFAR first. Then assess whether the PACS natural-shift study
  adds evidence under the approved scope.

## Review as results arrive

Review the results for patterns, counterexamples, failed updates and competing explanations. Use independent
agents or primary-source literature reviews when they can help resolve a question. Propose alternatives to the
reference weighting arms when they address a measured problem or a documented problem that can occur here. Record the evidence and the test that could
rule out each proposal before asking the owner to add a new method or run.

## Step log

- 4 November 2026 — Step 0 ready for review. See [scope](docs/scope.md). The next step is the local skeleton and archive evidence inventory. No training is needed for that step.

Record the date, decision, evidence and owner approval for each completed step.

- 4 November 2026 — Owner approved Step 0 and opened Step 1.

- 4 November 2026 — All ten archived 175-label comparisons passed the saved-output checks. The owner chose to remove the one-off checker and proceed to Step 2. The archive retains the evidence under TR-0083. See the [data audit](docs/data_audit.md) for the first Step 2 checks.

- 4 November 2026 — Started the matched CIFAR source-size development check on the Mac under Step 2. See [source-size protocol](docs/cifar_source_validation/source_size_check.md). The final test is excluded.

- 4 November 2026 — Owner confirmed the current seven-class data scope and prioritised CNN recipe validation. The [full-inventory allocation](docs/cifar_data_design/full_inventory_option.md#implemented-seven-class-allocation) passed the split checks. The first CNN development run uses the new allocation and leaves the official test untouched.

- 4 November 2026 — Five-class CIFAR data design ready for review. The [split decision](docs/cifar_data_design/thesis_splits.md) records counts, controls and label access. All three drift construction checks passed across ten development trials.

- 4 November 2026 — Owner confirmed the five-class CIFAR design. Freeze the class list and use the verified [CIFAR splits](docs/cifar_data_design/thesis_splits.md) for Step 3. PACS remains a separate data audit.

- 4 November 2026 — Added a matched uniform versus class-dependent input-shift comparison to the five-class split generator. The [data protocol](docs/cifar_data_design/thesis_splits.md#class-dependent-input-drift) records the controls. Checks passed in ten development trials. No new training.

- 4 November 2026 — Started the five-class source learning-rate screen on Mac FP32. Trial 6960 compares 0.001, 0.003 and 0.01 sequentially on the same development split. The run records optimiser steps and per-epoch source-validation predictions. The official test is excluded.

- 4 November 2026 — Added the development-only update pools and six label-prior variants. Verified pool capacity, equal-size controls and development evaluation separation on ten trials. See [development checks and metrics](docs/cifar_data_design/thesis_splits.md#update-development-capacity-and-metrics). The source-rate run is separate.

- 4 November 2026 — Owner approved the source-rate follow-up. Started matched development trials 6961 and 6962 on Mac FP32 at 0.001 and 0.003. Selection follows the [source recipe plan](docs/cifar_source_validation/recipe_selection.md).

- 4 November 2026 — Owner closed Step 3. The [source recipe](docs/cifar_source_validation/source_recipe_audit.md#frozen-source-recipe) uses source LR 0.003. Step 4 opens for weight formula and density checks.

- 4 November 2026 — The [importance-weighting literature review](docs/importance_weighting/literature_review.md) records the four reference objectives and evidence that would justify an extra comparison.

- 4 November 2026 — Added the [weighting estimand check](docs/importance_weighting/validation_plan.md#weighting-estimand-and-assumptions) and separated Step 6 into development diagnosis and confirmation, with a conditional method-development branch.

- 4 November 2026 — Implemented the Step 4 weight formulas and loss reduction, with known-answer tests and a CPU optimiser trace. Added a [synthetic density diagnostic](docs/importance_weighting/density_null_check.md), a [CIFAR probe on three source checkpoints](docs/importance_weighting/cifar_density_probe.md) and an [archived matched-share comparison](docs/importance_weighting/archive_matched_share_check.md). Final density settings, the full weight ledger and CNN optimiser integration remain open.

- 5 November 2026 — Owner requested continued setup validation using idle compute. Integrated the reviewed Cloud GMM diagnostic and tests. Twenty-two local checks passed, including development-evaluation rejection. See the [setup validation queue](docs/archive/setup_validation_queue.md). Step 4 stays open. Three frozen checkpoints are reused for the GB10 FP32 density diagnostic.

- 5 November 2026 — Completed the GB10 FP32 GMM diagnostic on three frozen checkpoints, 9,720 records. All fits reported convergence, but some full-covariance small-batch settings produced extreme fit/probe gaps and near-total acquired weight share. Bookkeeping identities and code hashes passed. See [TR-0084 density diagnostic](docs/importance_weighting/gmm_density_stability.md). Density choice, the ID ledger and CNN update trace remain open.

- 5 November 2026 — Owner authorised finding the density and weighted-update recipe, then requested a source/validation capacity check first. Prepared the [update protocol](docs/cifar_source_validation/weighted_update_protocol.md); weighted-update training has not started. Reopened the source-size question without changing frozen splits. The [capacity protocol](docs/cifar_source_validation/source_capacity_protocol.md) compares nested 2,000/2,240/3,000 candidates with fixed validation and target evaluation, plus an independent 200-row validation audit. Twenty-four local tests pass, including nested class/type balance and role separation.

- 5 November 2026 — Re-verified Steps 1–3 from saved files. No saved number changed. TR-0083: all 12 table rows reproduced, 720 of 720 cell checks passed. Data: all ten development trials regenerate with every structural check passing, and the saved 6960–6962 manifests are identical. Source rate: all seven runs' selected and stop epochs and validation losses are reproduced from saved predictions. Fixed gaps: the source-capacity summary now includes 6962, and the unseen-loss and paired-interval results are added. The audit records the cosine truncation at LR 0.003. Added `docs/decisions.md` and `docs/carried_over.md`. The five-class [source-size and budget proposal (D-09)](docs/decisions.md#d-09-source-size-validation-size-and-budget-grid) awaits owner confirmation.

- 5 November 2026 — Owner confirmed [D-09](docs/decisions.md#d-09-source-size-validation-size-and-budget-grid) after the [saturation check](docs/cifar_source_validation/source_recipe_audit.md#does-training-at-2000-source-images-saturate): 2,000 source, 300 validation, a 2,500-image pool and budgets of 25–2,500. Figure titles now name repeats (1–3) instead of split IDs. Owner approved the Step 4 plan: 4A formula and code correctness, 4B density reliability, 4C pool versus acquired reference, 4D data access and weight flow, 4E ESS behaviour, 4F decision report. Proceed in order. Each part records what was tested, the evidence and the decision it requires. Aim: correct, reliable and comparable weighting arms, not the GMM with the highest CNN accuracy. 4A opened.

- 5 November 2026 — 4A ready for review: see [formula and code correctness](docs/importance_weighting/step4a_correctness.md). 30 of 30 tests pass. New tests cover p_A = p_S ⇒ w_MIS = 1, α_MIS = α_split, the runner's weight path, and the actual ResNet-18 update loop against an independent SGD recomputation, including a zero-weight batch. No implementation mismatch was found.

- 5 November 2026 — Owner correction [D-10](docs/decisions.md#d-10-mis-reference-density-is-the-whole-pool): the platform MIS fits its reference density on all post-drift data and has no acquisition step, so the thesis MIS uses p_T fitted on the whole pool instead of a density fitted on the acquired batch. Verified against Fedeli (2021), Algorithm 1. The [pool-reference check](docs/importance_weighting/pool_reference_check.md) covers 3 checkpoints, 21,600 records and synthetic known-truth cases. At 25 images with no constructed shift, α is 1.26% for the pool reference vs 2.37% for the acquired-batch density at 8D diagonal, against β = 1.23%. At 32D full covariance it is 1.89% vs 100%. Code, tests (31 pass), CLAUDE.md, scope and the Step 4 notes are updated. The earlier acquired-density diagnostics are marked as superseded.

- 5 November 2026 — Owner closed 4A (with the D-10 revision) and approved the 4B checks: null distribution, held-out density, real shift, dimension and covariance, budget (25 / 125 / 250 / 500) and reproducibility. The held-out check is the priority. Selection must not rest on high ESS alone. Wording corrected: IW versus MIS changes both the source-row formula and the acquired-row weights, not only the denominator. Under active acquisition, MIS is a practical pool-informed weighting, not an automatically unbiased correction. 4B opened.

- 5 November 2026 — 4B ready for review: see [density reliability](docs/importance_weighting/step4b_density_reliability.md). 115,551 weight records over 3 checkpoints, two exact nulls, a training-versus-fresh control, rho 0.6 and 1, 17 density settings, in-sample versus 5-fold cross-fitting and budgets of 25–2,000. No failed fits. Multi-component and full-covariance models concentrate the weights under the exact null (ESS 15–58%) while α/β stays near 1. Proposed setting: 8D, one diagonal component, fitted on all rows. It gives α/β 1.00 and ESS ≥ 88.8% under both nulls, detects the shift (domain AUC 0.645 at rho 0.6 and 0.722 at rho 1) and has 0.02 nats of held-out optimism. Its sensitivity is lower than richer models (AUC up to 0.80). Awaiting owner decision.

- 5 November 2026 — Owner asked whether 8D PCA discards drift (Stojanov et al., AISTATS 2019) and requested consistent thesis figures. Added a [figure style](docs/figure_style.md) with `src/figures.py`, and redrew every current thesis figure in it (data design, source curves, source capacity, Step 4 densities). Checked PCA loss with a label-free domain classifier: at rho 1 the AUC is 0.647 at 8 components and 0.799 at 512, so the concern holds. Ran three candidates: PCA 8 diagonal, PCA 16 Ledoit–Wolf and raw 512 Ledoit–Wolf, plus a fixed 0.5 shrinkage. Raw 512 is unusable in-sample (null AUC 1.00). Cross-fitted it detects drift best (AUC 0.86) but has null ESS of 41–47%. Proposed [D-11](docs/decisions.md#d-11-reference-density-setting-conditional): PCA 8 diagonal as primary, plus one bounded cross-fitted raw-512 MIS variant pending approval. 33 tests pass.

- 5 November 2026 — Owner approved D-11 conditionally, with PCA 8 diagonal as the primary density. The owner also approved a bounded CNN comparison of the raw-512 Ledoit–Wolf cross-fitted variant, adding a rho 0 control and budgets from the experiment grid. Wrote the [protocol](docs/importance_weighting/density_variant_comparison.md): 3 repeats; rho 0.6 and 1 at 25, 250 and 1,000 labels; rho 0 at 25 and 250; Equal plus MIS and MIS split with each density; 120 trajectories; pre-specified rule with a proposed 1 pp margin (owner to confirm). It runs after the Step 5 recipe is frozen. Runner support and a test were added (34 tests pass). 4B closed; 4C (pool versus acquired distributions) is next.

- 5 November 2026 — Owner conditionally approved the 1 pp margin as a development threshold, made MIS decisive with MIS split as secondary mechanism analysis, required the rho 0 check per budget, and limited raw 512 to MIS and MIS split (IW keeps PCA 8). rho 0 now also runs at 1,000 labels: the 25/250 limit was for cost only, while 4B shows the raw-512 null concentration persists at 1,000, where the acquired group carries about a third of the weight. 135 trajectories. [Protocol](docs/importance_weighting/density_variant_comparison.md) updated.

- 5 November 2026 — Owner added 2,000 labels (the whole development pool; 80% of the main pool) to every condition and froze the density-variant protocol: cost is not a constraint and the decisions will not be revisited. The design is now rho 0, 0.6 and 1 × 25, 250, 1,000 and 2,000 labels × 3 repeats × 5 arms = 180 trajectories. The rule now requires the benefit at two or more of four budgets, and the rho 0 safety check at each of the four budgets.

- 5 November 2026 — 4C ready for review: see [reference targets](docs/importance_weighting/step4c_reference_targets.md) and the [platform mapping](docs/importance_weighting/platform_mapping.md). The platform code confirms D-10 but fits joint densities p(x, y) on fully labelled concepts; thesis MIS uses feature densities p(z) only (wording narrowed in D-10). Invariance of p_S and p_T to the acquisition function and the 2,000-label boundary test passed in all 9 cells. Under drift, MIS (PCA 8) moves the training set towards the pool under Random, entropy and k-center acquisition. At small budgets the gain comes from source reweighting (MIS split ≈ Equal). Raw 512 is closest under Random drift but farther than Equal at rho 0 and under k-center at rho 0.6. A platform-like BIC choice picks multi-component models that fail the 4B nulls; not adopted. Self-normalisation: the current mean-one weights already are the self-normalised estimator up to N; switching would rescale the learning rate by budget. No change.

- 5 November 2026 — Owner relayed the supervisor's point: there is no acquisition in the platform's density step; work with the pool, because a density fitted on 25 images produces artefactual errors. Confirmed in code: the runner fits p_S on the source rows and p_T on the whole pool only, and the 4C invariance check shows the densities do not depend on the budget or on which images are acquired. 'Budget 25' denotes only the number of labelled pool images added to the update (β). A terms note was added to the 4B, 4C and density-variant documents.

- 5 November 2026 — Owner corrections and requests.
  - Sum-to-1 weights with the same batch mean give a loss and gradient N times smaller. Verified, and the exact equivalent is learning rate / N with weight decay × N; a test was added.
  - MIS wording narrowed to feature densities p(z) with support and matching p(y | z), and no guarantee under selection bias, label shift or posterior drift (D-10, platform mapping).
  - Two 4C findings are recorded for the Step 6 interpretation.
  - Pool size: fitting p_T on 80% of the pool leaves the PCA-8 weights stable (Spearman ≥ 0.91, |Δα| ≤ 0.22 pp). The raw-512 weights are sensitive (ESS up to 18 pp, Spearman down to 0.75). The limitation is added to the density-variant protocol.
  - GB10 timing from file timestamps: about 0.08 s per optimiser step at batch 128.
- 5 November 2026 — 4D ready for review: see [implementation check](docs/importance_weighting/step4d_implementation_check.md). Added `LabelOracle` (src/data.py); the runner now gets labels only by role and budget. An end-to-end test of the runner's main path covers all six arms, sentinel labels on unpurchased pool rows, a mutation test, the ledger against an independent recomputation, and rebuilt batches against the logged step weights. 41 tests pass.

- 5 November 2026 — Owner closed 4D and opened 4E. The owner supports the selective-acquisition extension: protocol now, GPU only after the acquisition methods are fixed and Step 5 is complete. P1 (RQ1 × RQ2) has very high priority, P2 (512D) is secondary. The owner asked why entropy and k-center: methods must be tested within their families. Added `src/select.py` with 10 label-free methods (Random; least confidence, margin, entropy; k-center from source or pool, k-means, TypiClust; BADGE, CLUE) and tests. Wrote the [RQ1 × RQ2 protocol](docs/acquisition/rq1_rq2_protocol.md) (Stage A label-free screen running; Stage B CNN screen after Step 5) and D-12 (proposed).

- 5 November 2026 — Stage A acquisition screen done (label-free; [protocol](docs/acquisition/rq1_rq2_protocol.md)).
  - Within-family choice matters at small budgets only: uncertainty overlap is 0.11–0.47 at 25 labels and 0.96–0.98 at 1,000; k-means and TypiClust are near-identical from 250 labels.
  - Flags: entropy and BADGE miss a class at 25 labels; k-center from source collects outliers (MMD 5–7 times Random).
  - Uncertainty and hybrid methods over-select unseen types (72–88% against 60%).
  - No exclusion; Stage B decides after Step 5.

- 5 November 2026 — Owner approved one representative per family. 4E ready for review: see [ESS behaviour](docs/importance_weighting/step4e_ess_behaviour.md).
  - 1,674 records cover 6 arms × 10 selectors × 3 conditions × 4 budgets × 3 repeats, with 512 simulated steps each in the runner's batch order. No zero-weight steps; FP32 and FP64 ESS differ by at most 2.6e-8.
  - Step ESS tracks full ESS. At 25 labels, 20% of steps carry no acquired row in every arm.
  - Under drift, MIS concentration sits in the source group, and MIS's source ESS rises with β while IW's stays flat. Raw 512 shows null concentration of 44–53%.
  - Global ESS is selector-independent; the acquired group is not (α/β 3.7 for entropy against 0.7–0.9 for k-center).
  - The runner now also records group ESS (tested).
  - Proposed: monitoring fields now, thresholds after the Step 5/6A evidence.

- 5 November 2026 — Owner asked whether 25 and 250 labels suffice. For 4E monitoring yes: all four budgets were measured and the patterns are monotonic. For the acquisition choice no: Stage A extended to 125 and 500 labels shows family members part ways between 25 and 500 labels (uncertainty overlap 0.11–0.47 at 25, 0.86–0.94 at 500, ≥ 0.96 at 1,000). Proposed Stage B budgets: 25, 125, 250, 500 and 1,000 (450 trajectories); owner to confirm.
- 5 November 2026 — Owner's learning-curve convention adopted in [figure style](docs/figure_style.md) and `src/figures.py`: log budget axis in % of the target pool (with label counts), fixed acquisition colours from the archive (Random black, Margin vermillion, BADGE pink, CLUE orange) and family shades for new methods, shaded bands, dotted 'source only' and dashed 'all pool labels' levels, and regime panels. Budget-axis figures redrawn.

- 5 November 2026 — Owner closed 4E with three points for Step 5: (A) about 20% of 25-label minibatches carry no acquired image, so update length must not be judged by total steps alone; (B) MIS concentration sits in the source group; (C) global ESS is not the acquired group's behaviour. ESS thresholds deferred. 'Source only' stays a horizontal reference on log budget axes. D-13 option B approved conditionally, and the 'at least half of the budgets' rule accepted. Option-B manifests written and tested. The runner records evaluation counts and the rho-mixture score rule.
- 5 November 2026 — 4F ready: the [decision report](docs/importance_weighting/step4f_decision_report.md) freezes R1–R13. Under option B the evaluation keeps its meaning under the rho-mixture score, with lower rho 0 precision (about 2.7 pp per repeat); more development repeats are proposed. Step 4 is in review.

- 5 November 2026 — Owner approved R1–R13 (corrections announced but not yet received) and closed Step 4's main development and validation. Validation stays conditional until the 2,500-pool label-free reruns finish. Extra source checkpoints for 6963–6969 are deferred: Step 5 proceeds on three repeats, and the need for more repeats will be judged from paired CNN results. Proposed, owner to confirm: fix the repeat-addition rule before seeing Step 5 results. The rule is precision-based (pooled paired variance across conditions and budgets; add repeats where the 95% half-width exceeds the 1 pp margin), independent of the sign of the effect, so that adding repeats cannot become optional stopping.

- 5 November 2026 — Owner added an overarching rule to R13: every condition is scored with the estimand of its own true target distribution. Drift-specific scores are now written out for input drift, class-dependent drift, label shift and posterior drift.
- 5 November 2026 — Owner revised the repeats decision and separated two choices.
  - (1) Train the seven extra source checkpoints now. The Step 3 recipe is frozen and the training selects nothing.
  - (2) Running every CNN experiment with ten repeats is a separate, later decision.
  - Split and option-B manifests were generated for 6963–6969; all checks pass.
  - Training runs on the Mac (MPS, FP32, LR 0.003, the same machine and precision as repeats 1–3). The command is `results/cifar_source_validation/learning_rate/run_scripts/mac_extra_checkpoints.sh`, with a log beside it. It waits for the 2,500-pool diagnostics to finish.

- 5 November 2026 — The 2,500-pool label-free reruns finished: Stage A, 4C and 4E at the full budget grid. Invariance and the boundary pass in all 9 cells; the PCA-8 conclusions are unchanged with near-identical values; raw 512 improves on the larger pool, as the pool-size check predicted. Proposed: lift Step 4's conditional validation (owner to confirm). The extra-checkpoint script's first launch failed at once on a missing log folder, before any training; it was fixed and relaunched (repeat 4 is training).

- 5 November 2026 — Owner lifted the conditional status of Step 4's validation: the 2,500-pool results meet the conditions. Step 4 is closed. The owner approves planning extra repeats on precision alone, but not the rule '%95 half-width above 1 pp → add repeats'; the owner announced a more robust rule (not yet received). Noted weaknesses of the rejected rule: with 3 repeats (t = 4.30) it fires almost everywhere; adding repeats per condition unbalances the design; it fixes neither the number of repeats nor a stopping point.

- 5 November 2026 — Owner: Step 4 done; train the 10 checkpoints but do not move all CNN experiments to 10 repeats; Step 5 and Stage B on 3 repeats; one planned, sign-blind precision assessment for critical comparisons (max 10, no increase afterwards, 1 pp margin, unclear results reported as unclear, the rho 0 caveat stated, no nominal-coverage claim); prioritise Step 5 and open no new method research. Draft [repeat plan](docs/repeat_plan.md) written before any Step 5 result. At the owner's request the decisions were questioned: five open questions (fixed n for rho 0, where the rho 0 reuse bites, Stage B noise, per-contrast variance, narrow versus R11) await the owner. Measured: the seen evaluation sets of the ten splits are nearly disjoint (median 3 shared images of 200).

- 5 November 2026 — Owner decision: the acquired-only regime (RQ1) gets its own implementation check at the start of Step 5. Added `--regimes` to the update runner, `acquired_only_weights` and per-image exposure records. All five checks pass on a CPU fixture of the runner's main path (54 tests; two mutation checks are caught). At batch 128 and 128 steps an acquired image is used 128 times acquired-only and about 8 times with 2,000 source rows, so exposure is reported with every comparison. See the [acquired-only check](docs/cifar_source_validation/acquired_only_check.md). No GPU run.

- 5 November 2026 — Continued after the Claude session limit. Owner requested a
  small acquired-only CUDA verification, archive mode-interaction review,
  five-repeat Equal-first Step 5 screen in both regimes, MIS compatibility,
  independent label-free density reassessment and Stage B kept at 630.
  - CUDA: first attempt 5 passed / 2 failed (same-seed numerical nondeterminism).
    Deterministic execution fixed the mismatch; final runner-owned verification
    7/7 passed. Losses/gradient norms agree exactly across acquired-only arms and
    replay; replay logits differ by at most 1.91e-6. A real-checkpoint rehearsal
    also completed. Local suite: 57 passed. [Evidence](docs/cifar_source_validation/acquired_only_cuda_check.md).
  - Archive: 13,200 finite unique scalar rows reconstruct all 66 interaction
    rows to 7.11e-15 pp; A is FP32 and B BF16, so the old interaction is not a
    clean source-replay effect. [Review](docs/cifar_source_validation/archive_mode_interaction.md), C-08.
  - Density audit: PCA 8, raw 512 and direct logistic ratio on common outer
    folds, three source-feature repeats. Initial regularisation grid hit its
    lower boundary; expanded-grid results preserve direct-ratio null ESS near
    99.5% but show concentrated weights at rho 1. No automatic replacement.
    [Report](docs/importance_weighting/density_audit.md).
  - Owner explicitly chose separate recipes per regime. Equal screen launched
    sequentially on GB10 in `al0073:step5eq`: 720 trajectories, three rates,
    milestones through 512; [configuration](results/summary/cifar_source_validation/step5_recipe/configuration.json).
    Five source checkpoints and all manifests were checked and copied into an
    isolated run workspace. STOP and the existing thermal watcher are respected.
    MIS/robustness/Stage B remain unlaunched; no recipe or step is marked done.

- 5 November 2026 — Owner withdrew the mandatory 1 pp PCA-8/raw-512 benefit
  and safety rule and all thesis-wide equivalence/success uses of that margin
  ([D-16](docs/decisions.md#d-16-remove-the-universal-1-pp-rule-evaluate-reliability-and-cnn-effects)).
  Density candidates (PCA 8, raw 512 and direct ratio estimation) are assessed
  first on null/ratio/ESS/held-out/drift reliability, then on paired development
  CE and accuracy under shared inputs and recipes. AUC/ESS alone select no winner.
  - Stage B and density CNN development comparisons use five paired repeats;
    the acquisition grid becomes 1,050 rather than 630 trajectories.
  - Main confirmation uses ten separate repeats. Their IDs must be reserved and
    audited before training/test use; existing development checkpoints are not
    relabelled as confirmation. No official-test selection is authorised.
  - RQ1/RQ2 report paired accuracy effects and 95% intervals with CE alongside;
    no equivalence claim follows from a nonsignificant or imprecise difference.
    Any future equivalence bound requires its own scientific justification.
  - Prior drafts are retained as explicitly superseded history in the repeat
    and density protocols. Proposed CE-primary/accuracy-secondary ranking is
    distinguished from the owner's approved requirements and is to be frozen
    before the next screens. Development-selection bias remains explicit.
  - The current Equal screen uses no 1 pp gate and continues unchanged; no
    density candidate is selected or new CNN comparison launched by this edit.

- 5 November 2026 — Step 5 running-screen observation: trial 6960, rho 0.6,
  budget 25, acquired-only, Equal, LR 0.003 became unstable. The loss rose
  from 3.06 at step 32 to 16,007.47 at step 51 and the gradient norm reached
  467,414.72 before the next step produced a nonfinite loss. The runner's
  `failure.json` and finite-loss guard behaved correctly. This is not a density
  or importance-weighting failure. The screen continues unchanged: no clipping,
  LR or optimiser policy change; LR 0.003 is not declared globally invalid.
  Candidate eligibility requires numerical validity in every development cell
  for that (LR, milestone), while finite pre-failure checkpoints remain
  available when their metrics are valid. Recipe selection waits for all five
  repeats.

- 6 November 2026 — Step 5 audited and frozen ([D-18](docs/decisions.md#d-18-frozen-step-5-update-recipes-and-transition-to-stage-b)); Step 6A opened.
  - Audit across 720 trajectories (five repeats, 7,185 evaluations) + 54-trajectory
    targeted 1024-step pilot (GB10 CUDA FP32 deterministic, 27 matched cells,
    $B \in \{25, 500, 2500\}$).
  - Pilot findings: 1024 steps yields $+0.90\text{ pp}$ at $B=500$ and $+1.04\text{ pp}$
    at $B=2500$, but degrades small-budget accuracy by $-0.41\text{ pp}$ at $B=25$
    with inflated CE (+0.15) and doubles wall time/CCU cost.
  - Owner decision: freeze 512 optimizer steps, $\text{LR}=0.0003$, SGD momentum 0.9,
    weight decay 0.0005, batch 128 for both `source_plus_acquired` (SPA) and
    `acquired_only`. In SPA, $\text{LR}=0.001 \times 512$ accuracy lead (%87.07)
    is recorded; $\text{LR}=0.0003 \times 512$ (%86.51) is chosen for lower CE
    (0.5240 vs 0.5878) and calmer gradient dynamics (P95 spike 5.78 vs 10.48) to
    safeguard weighted arms in P1.
  - Stage B prepared: 10 methods $\times$ 7 budgets ($B \in [25, 125, 250, 500, 1000, 1500, 2000]$)
    $\times$ 3 rhos ($0, 0.6, 1$) $\times$ 5 development repeats = 1,050 trajectories,
    SPA Equal, $\text{LR}=0.0003$, 512 steps.
  - Allocation: paired repeat blocks per device; Colab A100 gets 6 packages
    (420 trajectories), GB10 gets 9 packages (630 trajectories). Step 6A is active.

- 6 November 2026 — Stage B acquisition screening completed across both clusters (1,050 / 1,050 trajectories, 0 failures). Step 6A family selection ready for owner review.
  - Verification: 9 packages on GB10 (630 trajectories, 9.3 hrs) and 6 packages on Colab A100 (420 trajectories, 6.67 hrs) completed with 0 failures under deterministic FP32. Code tree (`bb4ca3cd...`), dataset parquet (`694865d6...`), and source checkpoint SHA-256 hashes matched byte-for-byte across both machines. Evaluation performed strictly on R13 target development split (200 seen + 1,000 unseen); official test sets remain untouched.
  - All 1,050 trajectory evaluations consolidated in `results/summary/acquisition/stage_b_development_evaluations.csv`.
  - Winning family representatives under frozen D-18 rule (primary metric: grand mean R13 target development accuracy across all 21 drift $\times$ budget cells over all 5 development repeats):
    - Baseline winner: `random` (85.99%)
    - Uncertainty winner: `least_confidence` (87.33%, followed by `entropy` 87.29% and `margin` 87.23%)
    - Coverage winner: `k_center_source` (86.74%, followed by `k_center_pool` 86.71%, `typiclust` 86.46%, `kmeans` 86.42%)
    - Hybrid winner: `badge` (87.24%, followed by `clue` 87.19%)
  - Statistical findings: under $\rho=1.0$ at low-to-medium budgets ($B \in [125, 500]$), all active methods achieve statistically significant paired accuracy gains over Random across all 5 repeats (e.g. $B=125$: Least Confidence $+3.20\text{ pp}$ [95% CI: $+1.77\%, +4.63\%$]; BADGE $+2.56\text{ pp}$ [95% CI: $+0.94\%, +4.18\%$]; CLUE $+3.24\text{ pp}$ [95% CI: $+1.36\%, +5.12\%$]).
  - Development finding: at $\rho=1.0$, $B=125$ Least Confidence (78.88%) matches $B=250$ Random (79.06%), suggesting a $2\times$ label saving hypothesis to be tested in P1 confirmation.
  - Three thesis-style figures generated and saved in PNG (300 dpi) and PDF with source CSVs: `stage_b_source_accuracy_vs_drift`, `stage_b_target_accuracy_vs_budget`, `stage_b_gain_over_random`.
  - Selection summary saved in `results/summary/acquisition/stage_b_family_representatives.json`. Awaiting owner approval before opening P1 confirmation.

- 6 November 2026 — Owner adopted D-20: Final Thesis Experiment Plan, Repo Cleanup, and Preparation for 6-Stage Confirmation.
  - Statistical framework: 8 independent confirmation repeats (`76960–76967`) with paired contrasts and 95% Student-$t$ intervals ($df=7$); reserve seeds `76968–76969` kept unused. Strict development (`6960–6964`) / confirmation (`76960–76967`) / official-test isolation maintained.
  - Acquisition comparison set: `random`, `entropy`, `maxherding_conditioned`, `maxherding_unconditioned`, `badge`, `clue`, and `uherding`/`uherding_pool_bw`.
  - CPU verification of UHerding on 15 pools across `6960–6964` confirmed that author minimum-source-distance bandwidth collapses ($K \approx I$, mean off-diagonal kernel $4.31 \times 10^{-6}$), reducing the selector to pure `1 / margin` (mean Jaccard 0.997 at $B=250$). Adapted pool bandwidth implemented under `uherding_pool_bw` (mean Jaccard 0.706).
  - Common 8-budget fractional grid (`%1, %5, %10, %20, %40, %60, %80, %100`) mapped via $B = \lfloor N_P \cdot f + 0.5 \rfloor$; `%100` canonicalized under `shared_full_pool/`.
  - Partial Unseen Exposure (`limited_k10`) manifests built and verified across all trials (fixed $N_S=2,000, N_{\text{val}}=300$; 100% identical pools and tests).
  - Unified runner (`scripts/confirmation/run_unified_update.py`), official-test scorer (`scripts/confirmation/score_official_test.py`), Stage 5 adaptation remedies (`src/adapt.py`), and test suite verified.
  - Three-device execution (GB10 CUDA FP32 + Colab A100 CUDA FP32 with 257.42 CCU + Mac M3 Pro MPS FP32) planned with complete repeat blocks per device. Ready for owner review before launching Stage 1.

- 7 November 2026 — Owner approved launching Stage 1 (Uniform Input Drift: $\rho \in \{0, 0.6, 1.0\}$, 7 acquisition methods, 5 arms, 8 budgets, 8 confirmation repeats `76960–76967` = 6,000 trajectories).
  - Operational seed allocation updated to 4/2/2 for maximum parallel speed (target: 45–46 hours): GB10 executes `76960–76963` (4 repeats, 3,000 traj, ~45.8h); Mac M3 Pro MPS executes `76965–76966` (2 repeats, 1,500 traj, ~43.5h, active uninterrupted); Colab A100 executes `76964, 76967` (2 repeats, 1,500 traj, ~21.9h = 157.4 CCU).
  - Procedural smoke-test scoring recorded as a formal protocol deviation: test scores quarantined and discarded; official-test scorer strictly locked until final evaluation.
  - Stage 2B scope decision held open during Stage 1 execution. GB10 and Mac actively executing in parallel; Colab bundle and runner verified and ready.

- 7 November 2026 — Strategic Protocol Clarification & 4-Node Parallel Acceleration (Owner Approved):
  - **Core Confirmation Standard:** Primary statistical claims and paired comparisons are grounded in **5 independent confirmation repeats (`76960–76964`, $N=5, df=4$)** with 95% Student-$t$ intervals ($t_{0.975,4} = 2.776$). Stage 1 core confirmation closes 100% this weekend.
  - **Expansion Rule:** Repeats `76965–76967` serve as a pre-specified expansion block. If time permits before the 19 November thesis submission, results will be pooled into an $N=8$ analysis.
  - **4-Node Parallel Topology (Zero Cross-Device Splitting, 1 Repeat/Device Bottleneck):**
    * **GB10 CUDA:** Seeds `76960` and `76961` (2 repeats = 1,500 traj, active at ~56 traj/hr).
    * **Mac M3 Pro MPS:** Seed `76962` (1 repeat = 750 traj, active via PID 10003 at ~39 traj/hr).
    * **Colab A100 CUDA:** Seed `76963` (1 repeat = 750 traj, user launched with persistent GDrive checkpoints).
    * **Snake A6000 (PoliMi DEIB):** Seed `76964` (1 repeat = 750 traj; tmux `stage1_snake`, 03:30 CET start with 09:20 CET watchdog, remainder at 15:00 CET).
  - **Expected Convergence:** **Saturday night ~23:45 CET** across all 5 confirmation repeats (saving ~24 hours). Official test strictly locked.

- 7 November 2026 — Owner adopted D-21: Final Experiment Scope — Full Weighting Matrix and Source Exposure Ablation ($k=0, 10, 20$).
  - Core confirmatory workload established: 5 independent confirmation repeats (`76960–76964`, $df=4, t_{0.975,4}=2.776$) with pre-specified expansion to 8 repeats (`76960–76967`, $df=7$) as time permits before 19 November 2026.
  - Stage 1 preserved: Uniform input drift ($\rho \in \{0, 0.6, 1.0\}$), 7 acquisition functions, 5 update arms, 8 budgets, 5 repeats = 3,750 CNN trajectories. Running jobs strictly preserved.
  - Stage 2A & 2B finalized: Full Weighting Matrix across all 14 independent non-uniform drift conditions (Class-dependent, Label shift rare/common 2/5/10 + controls, Posterior swap). Stage 2A executes SPA Equal + AO Equal (7,000 traj); Stage 2B executes SPA IW, SPA MIS, SPA MIS Split (10,500 traj) reusing Stage 2A selections and Equal baselines. Combined Stage 2: 17,500 trajectories.
  - Source Exposure Ablation ($k=0, 10, 20$): Promoted to central scientific comparison against uniform $\rho=1.0$ (Zero Exposure, $k=0$, Stage 1). Evaluates few-shot unseen fine-type representation in source ($k=0$: 0 unseen / 0%; $k=10$: 150 unseen / 7.5%; $k=20$: 300 unseen / 15.0%) with strictly fixed source sizes ($N_S=2,000, N_{\text{val}}=300$), identical pools (2,500), identical test inventories (10,000), and full 5-arm learning curves (1,250 traj for $k=10$, +1,250 traj for $k=20$).
  - Mandatory core total: 22,500 CNN trajectories (23,750 with $k=20$; 36,000 / 38,000 for 8 repeats).
  - Infrastructure deployed and verified:
    * `results/cifar_data_design/limited_k20/` manifests generated and verified for all trials (100% disjoint, zero test leakage).
    * `scripts/cifar_source_validation/train_exposure_checkpoints.py` deployed for $k=10$ and $k=20$ source checkpoint training.
    * `scripts/confirmation/run_stage2.py` deployed supporting Stage 2A, 2B, and full factorial runs across all 14 conditions.
    * `scripts/confirmation/run_source_exposure.py` deployed supporting $k=10$ and $k=20$ full matched learning curves.
    * `scripts/confirmation/analyze_source_exposure.py` deployed for paired contrasts and difference-of-differences weighting analysis.
    * Unit test suite updated (`tests/test_d20_unified_pipeline.py`) with all 72 repository unit tests passing (100%). Official-test scorer strictly locked.

- 7 November 2026 — Owner adopted D-22: Mandatory Diagnostic Gate Before Stage 5 — Automated Remedy GPU Runs Prohibited, Pre-specified Error Analysis Protocol Frozen, and Strict Core Matrix Focus.
  - Core confirmatory mandate: Stages 1, 2A, 2B, and Source Exposure $k=10, 20$ across the 5 confirmation repeats (`76960–76964`) are executed to completion.
  - Ban on automatic Stage 5 launches: No alternative density estimator screens (PCA-8 vs Raw-512 vs Direct Ratio), MLLS + Guard, Contradiction Gate, class-aware adaptation, or FixMatch baselines may be launched automatically on any GPU without prior error analysis and explicit owner approval.
  - Mandatory Error Analysis Protocol: Diagnostic evaluation (accuracy, CE, ESS, realized weight share $\alpha/\beta$, class balance, and selection composition) must be performed first on completed core results without new GPU training.
  - Four-point candidate proposal standard enforced: observed deficit with empirical evidence, plausible causes and competing confounds, targeted mechanism, and formal verification plan (hypothesis, baseline, trajectory count).
  - All hardware capacity dedicated exclusively to the core confirmatory matrix; upon matrix completion, the pipeline halts for owner review before any exploratory remedy runs or 8-repeat expansion.

- 10 November 2026 — Official-test rerun launched after a full pre-launch audit ([launch record](docs/confirmation/rerun_launch_record.md)). Eight defects were found and fixed with tests (test preprocessing, unsaved weights, double-write on Snake, STOP recorded as failure, `complete.json` written before the test logits, scorer seen-type grouping under source exposure, missing device identity, diverged remote code). Manifests verified against the design on 5 seeds × k = 0, 10, 20 × 19 conditions with 0 failures; inputs byte-identical on Mac, Snake and GB10; Snake GPU 0 and GPU 1 bit-identical; an interrupted and resumed package equals the uninterrupted one bit for bit; 92 tests pass. Running: Snake (seeds 76963, 76960, 76962, 76964; two yielding workers) and GB10 (seed 76961), deterministic FP32, into `results/confirmation_repaired/`. Order: missing exposure repeats, Stage 1, four core Stage 2 conditions, remaining exposure repeats (11,250 trajectories), then the other ten label-shift conditions (12,500). Official-test scoring stays locked. Later the same day, by owner decision: the running code is commit `7a2347f` (its `code_tree_sha256` `a7bdd2d1…` equals the value recorded in every package); the ten remaining label-shift conditions were taken out of the live queues and are gated (D-26); official-test scoring is blind until the trigger of the [frozen protocol](docs/confirmation/official_test_analysis_protocol.md); GB10 checkpoints are kept within a disk bound and offloaded to Snake after hash verification (D-27); decisions D-23 to D-27 record the deterministic-mode discrepancy, the Snake double-write and the scorer correction.
