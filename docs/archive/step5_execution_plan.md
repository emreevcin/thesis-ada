# Step 5 continuation plan

5 November 2026. The owner's latest instruction supersedes the earlier three-repeat
Step 5 proposal: five repeats, all eight budgets, all three uniform drifts, both
update regimes, Equal for recipe selection and MIS for compatibility. The full
screen's configuration is recorded in `weighted_update_protocol.md`. The owner
approved separate recipes per regime; the Equal screen is running on GB10.

## Authorised preparation

- [x] Run the acquired-only integration checks on GB10 CUDA FP32, with a 25-label
  batch, all six implemented arms and a same-seed/checkpoint replay. Preserve the
  fixture, outputs, hardware/software identity and test report. No CPU–CUDA
  accuracy comparison is intended. Verify actual update tensors, frozen BN,
  finite losses/gradients/weights, arm equality and replay tolerance.
- [x] Reconstruct the archive mode-interaction table from the original saved
  scalar rows. Record input hashes, recipe, aggregation, failures and reuse limits.
  Use historical results to motivate LR candidates, not to tune on test outcomes.
- [x] Write the concrete five-repeat Step 5 design and cost calculation in the
  existing weighted-update protocol. Keep acquired exposure visible and distinguish
  recipe selection from MIS compatibility and later acquisition robustness.
- [x] Prepare the label-free density audit separately: PCA 8, raw 512 and a direct
  density-ratio estimator, on common frozen features and common held-out folds.
  No automatic replacement of the primary density or new CNN weighting arm.
- [x] Launch the Equal screen in a separate GB10 tmux window with STOP checks,
  frozen input/code hashes, all five checkpoints and both regimes.
- [ ] Collect all screen results, select with the stated Equal-loss rule, then
  complete MIS compatibility and review the proposed acquisition robustness cells.

## Verification and boundaries

Existing runner: `scripts/cifar_source_validation/validate_weighted_update.py`.
Integration check: `tests/test_acquired_only.py`; default CPU, opt-in CUDA only.
Use the same oracle, loss and trajectory functions. Record a tolerance before
the CUDA replay (rtol 1e-5, atol 1e-6 for numerical arrays), plus whether results
are bitwise identical. Run the local test suite after test-harness changes.

Respect GB10 STOP and thermal watcher; one GPU job at a time. Do not stop other
jobs, alter device settings or access credentials. No commits unless requested.
Step 4 remains owner-closed; this is an additional implementation validation at
the start of Step 5, not retrospective approval of a new experiment.

**Latest owner revision D-16:** Stage B now uses five paired repeats, so its
grid is **1,050 trajectories**. This explicitly supersedes the earlier 630-run
instruction. Main confirmation uses ten separate repeats. There is no universal
1 pp selection/safety/equivalence margin. The current 720-trajectory Equal
recipe screen uses no such threshold and continues unchanged.
