# CIFAR validation before design freeze

4 November 2026. Evidence checks and a proposed protocol. No new training ran.

## What the saved data establishes

- For the current candidate manifest, rho = 0.6 is the unique uniform five-type target. The
  source has two seen and three unseen types per class. An even target gives 1/5 to each type
  and 3/5 to the unseen group. The generated CSV confirms 100 pool and 40 test images per type.
  This argument holds while those counts and allocation rules hold.
- The archived CNN source pilot has three trials per resolution and rate. Read
  `reports/image/cnn_benchmark_0073/pilot/curves_*_{112,224}_{0.003,0.01}.json`.
  At the lowest validation-loss checkpoint per run, mean validation loss was 0.274, 0.298,
  0.268 and 0.238 for (112, 0.003), (112, 0.01), (224, 0.003) and (224, 0.01).
  The preferred rate changes with resolution on this grid. These runs use the old recipe.
- Recomputed single-trial test precision from the ten Mac Random 175-label trial pairs.
  Median approximate 95% half-width for MIS minus equal weights was 1.03 pp at rho = 0.6
  and 1.36 pp at rho = 1. For MIS minus MIS split it was 1.03 and 1.27 pp. Use paired
  per-image correctness differences, shared test IDs and the standard error SD/sqrt(n).
  At observed disagreement, an illustrative 0.5 pp half-width would need about 5,930–10,382
  independent test images per trial. This is a design calculation, not a power analysis
  or a recommended test size. Multiple trials require separate analysis of shared test IDs
  and between-trial variation. Source: archive `plain_iw_mac/{subpop_0.6,subpop_1.0}/696*/random_0_175_*.npz`.

## Proposed checks before the main experiments

1. **Source size.** Compare nested 1,120 and 2,240 training images on matched development
   trials, with the same 280 validation images and the same target evaluation IDs. Verify
   image availability and disjointness. Show source validation loss and accuracy, as well as
   target development performance. Decide the smallest adequate source size using a
   practical margin agreed before examining the new comparison.
2. **Validation size.** Reserve a larger source development validation block where feasible.
   Use per-epoch predictions from the same candidate run to compare checkpoint decisions
   across stratified validation subsets. Report the selected epoch, stopping epoch and
   resulting performance on a common independent development evaluation split.
3. **CNN recipe.** Reuse the saved resolution and rate grid as evidence for candidates.
   Validate the chosen source recipe under patience 10 with a declared metric and cap.
   Separately check update rate and length on equal weights and a concentrated weighted
   arm. Hold checkpoint, selected IDs and evaluation split fixed. Report failures.
   Set the update rule from development data. Keep the final test untouched.
4. **Pool size.** If testing pool scale, compare 3,500 with a larger feasible nested pool
   at the same absolute annotation counts. Hold the source model, training recipe and
   test fixed. Under rho = 0, check the constraint that source and pool together cannot
   exceed the 500 official training images per seen type. Check this after choosing
   source size. Test high fractions in a separate budget comparison.
5. **Test size.** Set a practical accuracy margin for each main claim before analysing
   final results. Plan paired uncertainty across trials and track reused image IDs.
   If the design cannot resolve the margin, narrow the claim or change the measurement
   design. Keep final test labels outside setting choices.

Before starting new runs, list the exact cells and estimate runtime from the selected
device and recipe. The main design remains open until these decisions have evidence.
