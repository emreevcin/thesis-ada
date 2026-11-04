
# Plan

Each step ends with the listed output. Status: `open` (being worked on), `review` (output ready for the owner),
`done` (owner approved, with date). Work on one step at a time. A step in `review` waits for the owner’s approval before the next step opens.

| # | Step | Output for the owner | Status |
|---|---|---|---|
| 0 | **Scope** — RQs, datasets, learner, methods, budgets, trials, what is in and out | `docs/scope.md` | done (2026-11-04) |
| 1 | **Archive evidence inventory** — check one saved comparison before scheduling training | verification summary and evidence gaps | done (2026-11-04) |
| 2 | **Data** — CIFAR first; freeze class and fine-type shares, split sizes and leakage checks before training; audit PACS separately | class-share and split figures, test output | done for CIFAR (2026-11-04) |
| 3 | **Source training** — [rate comparison, checkpoint stability and settings review](docs/cifar_source_validation/recipe_selection.md) | validation curves by step and rate, checkpoint stability, [recipe audit](docs/cifar_source_validation/source_recipe_audit.md) | done (2026-11-04) |
| 4 | **Weights** — define the training estimand and assumptions for Equal, IW, GMM MIS and MIS split | [Owner validation plan](docs/importance_weighting/validation_plan.md), formula tests, density diagnostics, weight ledger and full and per-step ESS | open |
| 5 | **Update settings** — optimiser, momentum, weight decay, schedule, learning rate, length, BatchNorm, precision, augmentation and mechanism; check saved evidence before running | evidence and decision table, including failed runs | — |
| 6A | **CIFAR development baselines and problem analysis** — run the reference comparisons for RQ1 and RQ2 on development splits | paired results, diagnosed problems and proposed contrasts | — |
| 6B | **Conditional method development and CIFAR confirmation** — develop a candidate only when justified, then freeze and confirm the protocol | frozen comparison, confirmation results and run log | — |
| 7 | **Analysis** — reproducible thesis figures and tables from saved results | `figures/`, `results/summary/` | — |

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

- 4 November 2026 — Ran the Step 4 implementation checks on CPU in a Claude Cloud session. 21 tests pass, including new known-answer, access, loss and optimiser-trace tests and seven mutation controls. See the [Step 4 evidence table](docs/importance_weighting/step4_evidence.md). The CIFAR GMM stability check is blocked in the cloud session because the checkpoints and data are unavailable. It is ready to run on the Mac. The weight ledger, the zero-weight batch policy and step logging in the CNN loop are missing. Step 4 stays open pending the Mac run and the owner's decision.
