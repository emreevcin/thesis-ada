# Development protocol for the CNN update

> [!NOTE]
> **Step 5 Execution, Outcome & Frozen Update Recipes (Governing Decision [D-18](../decisions.md#d-18-frozen-step-5-update-recipes-and-transition-to-stage-b))**
> - **Screen Completion:** The Step 5 Equal screen (720 trajectories across 5 repeats `6960–6964`, 3 rhos, 8 budgets, 2 regimes, 3 learning rates) and the targeted 1024-step pilot (54 trajectories) were fully executed on GB10 CUDA FP32 (total 774 trajectories; 7,779 evaluation records).
> - **Frozen Update Recipes ([Decision D-18](../decisions.md#d-18-frozen-step-5-update-recipes-and-transition-to-stage-b)):**
>   - **`source_plus_acquired` (SPA):** $\text{LR}=0.0003$, 512 optimizer steps, SGD momentum 0.9, weight decay 0.0005, batch 128, constant learning rate, deterministic FP32.
>   - **`acquired_only` (AO):** $\text{LR}=0.0003$, 512 optimizer steps (identical SGD hyperparameters).
> - **Primary Metric & Rationale:** Step 5 selection prioritized R13 target accuracy evaluated jointly with cross-entropy, gradient stability, and budget robustness. While $\text{LR}=0.001$ achieved 0.56 pp higher accuracy in SPA, $\text{LR}=0.0003$ had significantly calmer gradient dynamics (P95 gradient spike ratio 5.78 vs 10.48; 0% vs 5.8% spikes >10) and lower uncalibrated CE (0.524 vs 0.588), providing safe stability for weighted arms. In AO, $\text{LR}=0.0003 \times 512$ was the global accuracy winner at %87.12 (120/120 valid cells; $\text{LR}=0.003$ crashed at $B=25$).
> - **Downstream Execution:** Step 5 is owner-closed. Stage B completed 1,050 trajectories under this frozen recipe ([Decision D-19](../decisions.md#d-19-selection-of-stage-b-family-representatives-and-completion-of-step-6a)), and Stage 1 confirmation is actively training across 4 parallel nodes ([Decision D-20](../decisions.md#d-20-final-thesis-experiment-plan-8-confirmation-repeats-7-acquisition-candidates-6-stage-sequence-3-device-execution-and-unified-codebase-architecture)).

## Equal screen configuration and proposed follow-up

| Factor | Proposed setting and basis |
|---|---|
| Repeats | 6960–6964 (owner: five). Their frozen Mac MPS FP32 source checkpoints are available; every update comparison runs on GB10 CUDA FP32. |
| Data | Own main-design pool of 2,500; reserved development evaluation 200 seen + 1,000 unseen; R13 rho-mixture score. Source and evaluation labels counted separately. Official test never loaded. |
| Budgets | 25, 125, 250, 500, 1,000, 1,500, 2,000, 2,500 (1/5/10/20/40/60/80/100%). |
| Uniform drift | rho 0, 0.6, 1. |
| Regimes | Acquired-only; source-plus-acquired. Both initialise from the same frozen source checkpoint. |
| Acquisition | One Random permutation per repeat and condition; nested budgets; identical IDs across rates, lengths and weighting arms. |
| Rates | **0.0003, 0.001, 0.003.** 0.001 is the historical update rate; 0.003 is the frozen source rate and an archived alternative in protocol 0077; 0.0003 brackets downward to check slower, less aggressive adaptation. The last is a design candidate, not an archive-proven optimum. |
| Length candidates | **1, 4, 8, 16, 32, 64, 128, 256, 512 optimiser steps**, plus step 0 as the unchanged reference. One trajectory to 512, evaluating every listed point. Early points matter because 25 acquired-only images form one full batch per step. |
| Schedule | Constant LR for this screen, so a shorter candidate is an actual prefix of the longer trajectory. A cosine comparison would need separate complete trajectories; prefix checkpoints of a 512-step cosine cannot stand in for complete 32-step cosines. Constant is a controlled candidate, not an established winner. |
| Other settings | All parameters trainable; SGD, momentum .9, decay .0005, batch 128, source crop/flip and 112 px normalisation; frozen BN buffers, trainable affine parameters; fresh optimiser each trajectory. These are held-fixed source-recipe settings, not newly optimised values. No clipping or resampling. |
| Numerical execution | FP32, TF32 off, deterministic algorithms on, cuDNN benchmark off; CUBLAS workspace configuration recorded. Evidence: the CUDA replay failed without determinism and passed with it. |
| Weighting | Equal for recipe selection. Afterwards MIS (PCA 8 as the current reference) checks compatibility at the chosen source-plus-acquired recipe. Acquired-only MIS is exactly Equal; no duplicated training is needed there after the CUDA equality check. |

### Selection and adequacy

**Owner-approved choice: a recipe per regime**, shared across all budgets, drifts and
later weighting arms within that regime. At each (rate, milestone), first compute
R13 target cross-entropy per cell, then average equally over the 3 conditions ×
8 budgets within each repeat, then over five repeats. Choose the rate and length
with the smallest mean. For an exact tie choose fewer steps, then the lower LR.
Accuracy and individual cell curves remain secondary checks; do not tune for a
weighting winner. Report paired repeat-level differences and all attempted cells.

Why separate regimes: the same 128 steps expose a 25-image acquired batch 128
times acquired-only but about eight times with 2,000 source rows. A common length
would impose very different amounts of repetition. A regime-specific choice
answers how competent implementations compare; it does not isolate the causal
effect of source replay at identical optimisation. Also report the other regime
at the chosen recipe from the already saved grid (common-recipe sensitivity).
The owner explicitly selected this regime-specific choice on 5 November 2026.

Eligibility requires completion and finite loss/gradients/predictions in every
cell of a candidate. Keep failures in the table. If the best point is at 512 and
the mean curve is still falling from 256, report an unresolved length boundary;
propose an extension before freezing, without silently adding steps. If the
smallest or largest LR wins, show that boundary and discuss whether the grid is
adequate. If the unchanged model beats all candidates on the mean target loss,
the screen has not established useful adaptation. Cell-wise degradation is
reported even when the aggregate improves; rho 0 is shown separately.

The first observed unstable-update cell was trial 6960, rho 0.6, budget 25,
acquired-only, Equal weighting, LR 0.003. Target loss rose rapidly between
milestones 32 and 51 while the per-step loss and gradient norm escalated
(loss 3.06 at step 32, 16,007.47 at step 51; gradient norm 467,414.72 at
step 51); the next update produced a nonfinite loss. The runner wrote
`failure.json` and stopped that trajectory at its finite-loss guard. Because
this is Equal weighting, the event is not attributed to density estimation or
importance weighting. This is a confirmed unstable-update observation, not
evidence that LR 0.003 fails in all acquired-only cells. Do not change
clipping, LR or optimiser policy during the screen. A candidate recipe is
eligible only if every development cell at its (LR, milestone) setting is
numerically valid; finite checkpoints before the first nonfinite step remain
eligible when their loss and evaluation records satisfy the protocol. Do not
select a regime recipe until all five repeats are complete.

There is no accuracy/ESS threshold that certifies a recipe as universally safe.
MIS compatibility is a controlled check: same IDs, checkpoint, batch order,
augmentation draws and recipe as Equal. Record its learning curve, failures and
R9 diagnostics. A MIS deficit with finite, learning trajectories is a possible
method result, not grounds to retune only MIS. A failure or unfinished boundary
reopens the common recipe before weighting claims. This does not yet establish
IW compatibility or coverage of label/posterior drift.

If MIS has a numerical failure, stop before freezing. Preserve the first screen;
any remedy is a newly owner-approved **matched Equal/MIS grid**, never a
MIS-only recipe. Equal still selects by the same predeclared loss criterion;
MIS is the numerical compatibility check. A finite accuracy or loss disadvantage
does not trigger this reopening rule. Any training-length boundary is reported
to the owner before an extension is launched.

### Size, timing and subsequent checks

- Equal selection: 5 repeats × 3 rho × 8 budgets × 2 regimes × 3 rates = **720
  trajectories**, 368,640 optimiser steps if all reach 512. Milestones are saved
  evaluations of those trajectories, not extra independent runs.
- MIS compatibility: 5 × 3 × 8 = **120 additional source-plus-acquired trajectories**,
  at the selected recipe. Equal results are reused. No duplicated acquired-only
  arm is required; no density choice is made from these compatibility results.
- Timing: report cold feature extraction separately from trajectory wall time,
  per-step training time, milestone inference and failed runs. The small real
  CUDA rehearsal is an engineering timing observation, not the full-grid runtime.
  Measure the first completed grid cells and update the projection before a long
  unattended run. The old 0.08 s/step estimate is not a new measurement.
- **Latest owner revision D-16:** Stage B uses **five paired repeats**:
  10 selectors × 3 rho × 7 selection-relevant budgets × 5 = **1,050**
  source-plus-acquired Equal trajectories. This replaces 630. Its chosen
  representatives are later compared in both RQ1 regimes. Main confirmation
  uses ten separate repeats after all choices are frozen; no universal 1 pp
  margin applies. See `docs/repeat_plan.md`.
- Proposed acquisition robustness **before the Step 5 freeze**: Margin
  (uncertainty), k-means representatives (coverage) and CLUE (hybrid), chosen
  for their mechanisms from the already implemented set, not for CNN gains.
  They are diagnostic representatives, not the Stage B winners. Use rho 1,
  all eight budgets and the same five repeats. At the selected LR(s), save the
  same milestone grid through 512: Equal in both regimes and MIS in
  source-plus-acquired. This is **360 additional trajectories**. Review curves,
  failures, exposure and the selected milestone against later milestones;
  report any boundary before freezing. Do not select a different recipe per
  acquisition method. A numerical failure follows the matched-grid reopening
  rule above. There is no automatic exclusion based on a finite performance
  deficit. The owner reviews any unresolved optimisation boundary. Stage B
  remains after this freeze; there is no circular dependency on its winners.
- Label/posterior-drift support and development checks remain required before
  claiming the recipe covers every planned drift.

### Density audit runs independently

The owner requested a fresh label-free comparison of PCA 8, raw 512 and direct
density-ratio estimation. It uses the existing frozen-feature caches and common
held-out folds, with exact-null controls and known shifts. See
`scripts/importance_weighting/check_density_audit.py`. No class label or CNN
accuracy enters it. Direct logistic odds correct the domain sampling prior;
inner CV chooses regularisation by domain log loss. The initial grid hitting
its lower boundary triggers the recorded expanded-regularisation check.
PCA 8 is the current compatibility reference, not the predeclared audit winner.
The audit neither blocks the Equal screen nor automatically adds/replaces a
CNN method. Any downstream change requires a separate owner decision.

## Earlier bounded screen (historical preliminary proposal)

> [!NOTE]
> This section preserves the initial 1-repeat exploratory proposal formulated on 5 November 2026 before Step 5 was expanded to the 5-repeat 720-trajectory screen detailed in Section 1 and resolved in [Decision D-18](../decisions.md#d-18-frozen-step-5-update-recipes-and-transition-to-stage-b).

5 November 2026. The owner authorised finding the density and weighted-update
recipe. This opens the bounded Step 5 comparison alongside the remaining Step
4 integration checks. Neither step is closed by this authorisation.

## Question and controlled inputs

Can the same update recipe learn across the main budgets (25, 125, 250, 500,
1,000, 1,500, 2,000 and 2,500 purchased target labels; [R11](../importance_weighting/step4f_decision_report.md#frozen-rules))
without unstable weighted gradients? Reuse the five-class source checkpoints.
Use only official-training images. Pools and evaluation follow
[R12](../importance_weighting/step4f_decision_report.md#frozen-rules)
([D-13](../decisions.md#d-13-development-pool-for-cnn-screens-proposed) option B):
each development trial's own 2,500-image main-design pools
(`update_development_main_pool_ids.npz`), with evaluation on its reserved
target-development rows, 200 seen and 1,000 unseen images. These 1,200 tuning
labels are additional development supervision, not part of the purchased
batch. No official-test file is loaded.

Start with repeat 1 (development split 6960) and rho=1 as a stress screen. Compare Equal
and MIS (pool reference, D-10) at rates 0.0003, 0.001 and 0.003. Which conditions and
arms the full screen keeps is still open ([repeat plan](../repeat_plan.md), question 5);
the budgets are not narrowed. Evaluate the unchanged
model and steps 32, 128 and 512. Each trajectory runs once to its longest step;
shorter points reuse the saved evaluations. Use constant learning rate so the
learning rate at a given step does not depend on the requested end point.
If the endpoint is still improving materially, extend the leading trajectory
before choosing a length. These rates bracket the frozen source rate downward;
this is a bounded search, not a claim of global optimality.

Use SGD, momentum 0.9, weight decay 0.0005, batch 128, FP32 and no TF32. Hold
these source-recipe settings fixed. Update every trainable parameter. Freeze
BatchNorm running statistics while keeping its affine parameters trainable.
This prevents unweighted batch composition from changing running statistics
independently of the weighted loss. Reuse the source crop/flip and normalisation.
Do not clip gradients or weights. Reset optimiser state at every trajectory.
The initial checkpoint, batch order and augmentation draws are paired across
rates and arms within a budget. Save their hashes.

## Density candidate and assumptions

Revised 5 November 2026 after [D-10](../decisions.md#d-10-mis-reference-density-is-the-whole-pool). The update has not been run.

Use source-only PCA to 8 dimensions, one diagonal Gaussian component and
covariance ridge 0.01, fitted on all rows. This is the frozen primary density
([R3](../importance_weighting/step4f_decision_report.md#frozen-rules), [D-11](../decisions.md#d-11-reference-density-setting-conditional)),
chosen in [4B](../importance_weighting/step4b_density_reliability.md) by null
calibration and drift detection. It does not prove an optimal density. Do not
compare likelihood values across dimensions as if they shared a reference measure.

Select one Random permutation per pool and checkpoint before releasing labels.
Smaller budgets are nested in larger ones. Density estimation receives only
frozen source features:
- Fit p_S on the source training rows and p_T on the whole unlabelled 2,500-image pool. No density is fitted on the acquired IDs.
- IW uses p_T / p_S on source rows and 1 on acquired rows.
- MIS uses p_T / ((1-beta) p_S + beta p_T) on all rows, with beta = B/(2000+B).
- MIS split keeps the MIS group totals.

Because both densities are fitted once per pool and checkpoint, updates at
different budgets use the same density values on the shared rows. This screen
uses Random acquisition, for which p_T is the acquired rows' sampling density.
For a selective acquisition function that is an approximation. Record it in later
acquisition experiments.

## Numerical checks and output

Export an image-ID ledger with log densities and all four weight vectors.
Independently reconstruct their sums, acquired shares and ESS. Divide weighted
cross-entropy by the batch row count using globally mean-one weights. Save
actual FP32-weight diagnostics at each optimiser step, loss, gradient norm,
batch/augmentation hashes and BatchNorm buffer checks. A zero-total-weight
batch or nonfinite loss/gradient fails the trajectory explicitly. Do not apply
momentum or weight decay to a zero-weight batch and call it learning.

Save predictions at each milestone. Report seen/unseen and per-class accuracy,
macro accuracy, loss and parameter displacement from the initial checkpoint.
For uniform input rho, score (1-rho) times seen accuracy plus rho times unseen
accuracy; use the same mixture for loss
([R13](../importance_weighting/step4f_decision_report.md#frozen-rules); never the
pooled accuracy). Keep source retention separate. Record the
[R9](../importance_weighting/step4f_decision_report.md#frozen-rules) monitoring
fields in every run.

## Selection and follow-up

Rank recipes on mean target-development cross-entropy across the budgets and
the screening arms. Inspect every cell for divergence, degradation from the
unchanged checkpoint and endpoint improvement. Accuracy is a secondary check.
Do not select a separate recipe to make one weighting arm win.

Check the leading common recipe on all four arms, all three source checkpoints
and rho 0/0.6/1. Examine paired results rather than treating nested milestones
or acquired budgets as independent replications. Extend or revise the bounded
grid only for a documented unresolved boundary or failure. Label/posterior drift
checks remain required before claiming a recipe covers all drifts; the runner
supports input drift only so far (4F open item). The 2,500-image pools cover
the 2,500-label main endpoint. No main experiment or final-test tuning is
authorised by this protocol.
