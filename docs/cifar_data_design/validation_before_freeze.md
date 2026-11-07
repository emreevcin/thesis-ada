# CIFAR validation before design freeze

> [!NOTE]
> **Historical Protocol & Resolution Record (Frozen 4 November 2026; Resolved 5–7 November 2026)**
> This document specifies the pre-freeze validation checks formulated on 4 November 2026 before freezing the CIFAR experimental design.
> Every proposed check below was subsequently evaluated with empirical evidence and resolved across [Decision D-02](../decisions.md#d-02-cifar-first-pacs-separate), [Decision D-03](../decisions.md#d-03-cifar-class-scope), [Decision D-05](../decisions.md#d-05-split-allocation-and-test-use), [Decision D-06](../decisions.md#d-06-update-development-manifests), [Decision D-07](../decisions.md#d-07-source-learning-rate), [Decision D-08](../decisions.md#d-08-other-source-settings), [Decision D-09](../decisions.md#d-09-source-size-validation-size-and-budget-grid), [Decision D-18](../decisions.md#d-18-frozen-step-5-update-recipes-and-transition-to-stage-b), and [Decision D-20](../decisions.md#d-20-final-thesis-experiment-plan-8-confirmation-repeats-7-acquisition-candidates-6-stage-sequence-3-device-execution-and-unified-codebase-architecture).
> The empirical precision calculation below explains the statistical necessity for multi-repeat paired testing across shared test IDs.

## What the saved data establishes

- For the current candidate manifest, $\rho = 0.6$ is the unique uniform five-type target. The
  source has two seen and three unseen types per class. An even target gives $1/5$ to each type
  and $3/5$ to the unseen group. The generated CSV confirms 100 pool and 40 test images per type.
  This argument holds while those counts and allocation rules hold ([Decision D-04](../decisions.md#d-04-drift-constructions), [Decision D-05](../decisions.md#d-05-split-allocation-and-test-use)).
- The archived CNN source pilot has three trials per resolution and rate. Read
  `reports/image/cnn_benchmark_0073/pilot/curves_*_{112,224}_{0.003,0.01}.json`.
  At the lowest validation-loss checkpoint per run, mean validation loss was 0.274, 0.298,
  0.268 and 0.238 for (112, 0.003), (112, 0.01), (224, 0.003) and (224, 0.01).
  The preferred rate changes with resolution on this grid. These runs use the old recipe.
- Recomputed single-trial test precision from the ten Mac Random 175-label trial pairs.
  Median approximate 95% half-width for MIS minus equal weights was 1.03 pp at $\rho = 0.6$
  and 1.36 pp at $\rho = 1$. For MIS minus MIS split it was 1.03 and 1.27 pp. Use paired
  per-image correctness differences, shared test IDs and the standard error $\text{SD}/\sqrt{n}$.
  At observed disagreement, an illustrative 0.5 pp half-width would need about 5,930–10,382
  independent test images per trial. This is a design calculation, not a power analysis
  or a recommended test size. Multiple trials require separate analysis of shared test IDs
  and between-trial variation. Source: archive `plain_iw_mac/{subpop_0.6,subpop_1.0}/696*/random_0_175_*.npz`.
  This empirical calculation established why single-trial evaluations are statistically insufficient,
  directly motivating the 5-to-8 confirmation repeat paired design adopted in [Decision D-20](../decisions.md#d-20-final-thesis-experiment-plan-8-confirmation-repeats-7-acquisition-candidates-6-stage-sequence-3-device-execution-and-unified-codebase-architecture).

## Pre-freeze checks and their empirical resolutions

1. **Source size.** Compare nested training images on matched development
   trials, with the same validation images and the same target evaluation IDs. Verify
   image availability and disjointness. Show source validation loss and accuracy, as well as
   target development performance. Decide the smallest adequate source size using a
   practical margin agreed before examining the new comparison.
   - **Resolution:** Resolved in [Decision D-09](../decisions.md#d-09-source-size-validation-size-and-budget-grid) via [Source Capacity Audit](../cifar_source_validation/source_capacity_protocol.md). Evaluated 2,000 vs 3,000 source images on GB10 FP32 across three development trials. While 3,000 improved unseen accuracy by +2.13 pp, unseen loss was unchanged (-0.001) and it shrank the balanced target pool from 2,500 to 1,500 images. Source size was frozen at $N_S = 2,000$ (400 per coarse class; 200 per seen fine type) to preserve full target pool capacity ($N_P = 2,500$) and the common 8-budget grid.

2. **Validation size.** Reserve a larger source development validation block where feasible.
   Use per-epoch predictions from the same candidate run to compare checkpoint decisions
   across stratified validation subsets. Report the selected epoch, stopping epoch and
   resulting performance on a common independent development evaluation split.
   - **Resolution:** Resolved in [Decision D-05](../decisions.md#d-05-split-allocation-and-test-use) and [Decision D-09](../decisions.md#d-09-source-size-validation-size-and-budget-grid). Source validation size was set to $N_{\text{val}} = 300$ images (60 per coarse class, 30 per seen fine type), balancing stopping stability (patience 10) against pool capacity.

3. **CNN recipe.** Reuse the saved resolution and rate grid as evidence for candidates.
   Validate the chosen source recipe under patience 10 with a declared metric and cap.
   Separately check update rate and length on equal weights and a concentrated weighted
   arm. Hold checkpoint, selected IDs and evaluation split fixed. Report failures.
   Set the update rule from development data. Keep the final test untouched.
   - **Resolution:** Resolved in [Decisions D-07](../decisions.md#d-07-source-learning-rate), [D-08](../decisions.md#d-08-other-source-settings), and [D-18](../decisions.md#d-18-frozen-step-5-update-recipes-and-transition-to-stage-b).
     - *Source recipe:* ResNet-18 (ImageNet V1), 112 px, SGD with momentum 0.9, weight decay 0.0005, batch 128, cosine schedule to $\text{LR}=0.00003$ from initial $\text{LR}=0.003$, early stopping patience 10 (200-epoch cap), Mac MPS FP32.
     - *Update recipe:* Evaluated across 774 trajectories in Step 5 screen and 1024-step pilot. Frozen at $\text{LR}=0.0003$, 512 optimizer steps, SGD momentum 0.9, weight decay 0.0005, batch 128, constant LR for both `source_plus_acquired` and `acquired_only`.

4. **Pool size.** If testing pool scale, compare 3,500 with a larger feasible nested pool
   at the same absolute annotation counts. Hold the source model, training recipe and
   test fixed. Under $\rho = 0$, check the constraint that source and pool together cannot
   exceed the 500 official training images per seen type. Check this after choosing
   source size. Test high fractions in a separate budget comparison.
   - **Resolution:** Resolved in [Decision D-05](../decisions.md#d-05-split-allocation-and-test-use) and [Decision D-06](../decisions.md#d-06-update-development-manifests). Main target pool fixed at $N_P = 2,500$ images (500 per coarse class). At $\rho = 0$, $250 \text{ (pool)} + 200 \text{ (source train)} + 30 \text{ (val)} + 20 \text{ (dev)} = 500$ images per seen type, which exactly exhausts the 500 official train images with zero leakage. Full budget grid reaches $100\%$ ($B = 2,500$), resolving the pool exhaustion endpoint.

5. **Test size and precision.** Set a practical accuracy margin for each main claim before analysing
   final results. Plan paired uncertainty across trials and track reused image IDs.
   If the design cannot resolve the margin, narrow the claim or change the measurement
   design. Keep final test labels outside setting choices.
   - **Resolution:** Resolved in [Decision D-16](../decisions.md#d-16-remove-the-universal-1-pp-rule-evaluate-reliability-and-cnn-effects), [Decision D-17](../decisions.md#d-17-frozen-selection-criteria-full-drift-coverage-confirmation-repeats-and-colab-compute-protocol), and [Decision D-20](../decisions.md#d-20-final-thesis-experiment-plan-8-confirmation-repeats-7-acquisition-candidates-6-stage-sequence-3-device-execution-and-unified-codebase-architecture).
     - Universal 1 pp heuristic margin was formally withdrawn.
     - Evaluation protocol relies on paired contrasts across shared test IDs with Student-$t$ 95% confidence intervals across independent confirmation repeats (5 core repeats `76960–76964`, 8 expansion `76960–76967`).
     - Test split sizes fixed at 1,000 images ($\rho = 0$), 2,500 images ($\rho = 0.6$), and 1,500 images ($\rho = 1$). Final official test splits are strictly isolated and locked until all confirmation training completes.
