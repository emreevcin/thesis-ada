# Official-test rerun: pre-launch audit and launch record

Date: 10 November 2026. Owner instruction: read and verify everything, plan, and launch when confident.
This record states what was checked, what was changed, what is running and how to stop it.
Earlier same-day reports: [preprocessing bug audit](preprocessing_bug_audit.md),
[incident and recovery report](incident_and_recovery_report.md). Where those give throughput numbers or say
that deterministic mode is three times slower, the measurements below replace them.

## 1. What is running

| Host | Folder | Seeds | Workers | Final checkpoints |
|---|---|---|---|---|
| Snake (2 × RTX A6000) | `/experiments/emree00/thesis-ada-rerun` | 76963, 76960, 76962, 76964 | one per GPU, tmux `thesis_rerun` | kept for stages 1, 3 and the four core Stage 2 conditions |
| GB10 | `/home/emreevcin/thesis-ada-rerun` | 76961 | one, tmux `thesis_rerun` | bounded retention with verified offload to Snake ([D-27](../decisions.md)); the two exposure packages started before that and have none |

Outputs go to `results/confirmation_repaired/` in those folders. Nothing under `results/confirmation/`,
`results/summary/confirmation/` or `~/Downloads/stage_*` was modified. The Mac and Colab run nothing.

Every job is one package: seed × condition (× exposure level), 7 acquisition functions × 8 budgets × 5 arms
= 250 trajectories. Queue order on each host (`scripts/confirmation/build_rerun_queue.py`):

1. Source exposure k = 10, 20 for the seeds that had no complete exposure run (76963 on Snake, 76961 on GB10).
2. Stage 1: ρ = 1, then ρ = 0, then ρ = 0.6.
3. Stage 2 core: `posterior_swap`, `input_class_dependent`, `label_common_10`, `label_common_10_control`.
4. Source exposure k = 10, 20 for the remaining seeds.

These four items are the approved core: 11,250 trajectories (9,000 on Snake, 2,250 on GB10). The other ten
label-shift conditions (12,500 trajectories) were taken out of the live queues on the day of launch, before
any of them started; their job definitions wait in `_state/queue_tier2_gated.json` on each host and need an
explicit owner decision ([D-26](../decisions.md)).
A seed never leaves its host, so each repeat block is on one device type.

**Monitor:** `bash scripts/confirmation/rerun_status.sh` (read-only, from the Mac).
**Stop everything on a host:** `touch ~/al_runs/STOP` there. Workers exit after the current optimiser step;
remove the file and start the same tmux command to resume. No trajectory is lost or marked failed.
**HALT:** if a package fails the structural audit or the inference guard, the worker writes
`results/confirmation_repaired/_state/HALT` and all workers on that host stop until it is read and removed.

## 2. Snake sharing rule

A worker starts a job only while no other user's process is on its GPU. If one appears, the worker sends
SIGTERM to its own child PID; the runner finishes the current optimiser step, deletes the partial
trajectory folder, releases the package lock and exits with code 75. If it is still alive after 45 s that
PID is killed. The job resumes once the GPU has been free for three checks (about 30 s). Our own booked
slots are not known to the worker, so it also yields inside them.

## 3. Defects found before launch and their fixes

| # | Defect | Evidence | Fix | Test |
|---|---|---|---|---|
| 1 | Official-test logits computed without `image_batch()` | 44.90 % vs 92.90 % on the same model (`reproduce_preprocessing_bug.py`) | fixed earlier today | regression test in `test_d20_unified_pipeline.py` |
| 2 | Final weights never saved, so 1 cannot be repaired without retraining | no `torch.save` in commit `dc13af7` runners | checkpoint written per trajectory (optional per host) | `test_checkpoint_reproducibility.py` |
| 3 | Two orchestrators wrote into the same package folders on Snake (9 Nov) | 888 trajectories with two step-512 rows; 19 broken `steps.jsonl` | exclusive package lock (`acquire_package_lock`) | `PackageLockTests`; in the dry run the second worker was refused (exit 76) |
| 4 | Yielding the GPU wrote `failure.json`, and failed trajectories are skipped for good | code path `trajectory` → `except Exception` → resume skip | `StopRequested`: partial folder removed, no failure record | `StopIsNotAFailureTests` |
| 5 | `complete.json` was written before the test logits; an interruption in between skipped the logits for good | order of writes in `_run_and_optionally_score_test` | test logits are produced inside `trajectory` before `complete.json`; `trajectory_is_complete` also requires the logits file | `CompletionOrderTests` |
| 6 | Scorer took seen fine types from the source set; with k = 10, 20 all 25 types became seen | real manifests: 1,500 of 1,500 ρ = 1 test images labelled seen | seen types from `target_development_seen` (identical across exposure levels, checked on 5 seeds × 3 variants) | `ScorerSeenTypesTests` |
| 7 | GPU and host not recorded per trajectory | `device="cuda"` only | `device_identity` and `code_tree_sha256` in `metadata.json` and `complete.json` | `CompletionOrderTests` |
| 8 | Snake and GB10 ran an older, hand-patched copy of the code (Snake has Python 3.10) | file hashes differ from the repository for 30 files | fresh deployment by rsync from the Mac; `sha256` no longer needs Python 3.11 | 61 tests pass on Snake and on GB10 |

Defect 8, checked further: for the seven acquisition functions the old remote `src/select.py` returns the
same indices as the current one in 28 of 28 (method, budget) cases on synthetic features, and the old
`src/data.py` differs only in how sets are built. The old remote runs therefore used equivalent
selection and label code; the difference was formatting and the later fixes.

New guard, active in every trajectory: after training, the test-inference routine is applied to the
held-out seen images and compared with the logits `evaluate()` saved for the same model. On CUDA the
difference must be exactly 0. No test label is used. A mismatch stops the whole run.

Full local suite after all changes: 92 tests, OK (Mac, 10 Nov).

## 4. Data and settings verified before launch

- **Manifests against the design** (5 seeds × k = 0, 10, 20; 19 conditions): role disjointness, source class
  balance, unseen images in source (0 / 150 / 300, k per type), pool sizes and class counts, unseen shares
  per class for ρ and class-dependent conditions (rotation with the seed), label-shift priors in pool and
  test against `target_class_priors`, posterior-swap label rule in pool and test, structural equivalents
  (`input_matched_uniform` = ρ 0.6 pool, `posterior_control` = ρ 0 pool), test sets inside the sorted test
  inventory, checkpoint source IDs equal to the manifest. 0 failures.
- **Inputs identical on all hosts:** 15 source checkpoints, 30 manifests and both parquet files have the
  same SHA-256 on Mac, Snake and GB10 (the old remote manifests had the same arrays but different alias
  keys; they were replaced by the Mac files).
- **Snake GPU 0 = GPU 1:** the same five trajectories give bit-identical held-out and test logits and
  final parameters on both GPUs.
- **Interruption:** a package stopped twice by SIGTERM and resumed equals the uninterrupted run bit for
  bit (55 logit files, max abs diff 0.0); 0 `failure.json`, lock released.
- **All runners after the changes, on real data:** Stage 1 ρ = 1, `posterior_swap`,
  `input_class_dependent`, `label_common_10`, exposure k = 10 and k = 20 (5 trajectories each), audit clean.
- **Deterministic FP32** is on in every new package (`deterministic_algorithms=True`,
  `cudnn.benchmark=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`).

Measured cost of deterministic mode in the old runs (median seconds between completed trajectories):
GB10 44.1 s on vs 46.9 s off; Snake 25.2 s on vs 20.5–21.4 s off; Mac 98.8 s on vs 90.7–91.9 s off.

## 5. Existing results: what is used and what is not

| Use | Artifacts |
|---|---|
| Valid | held-out step-512 evaluations of 22,750 trajectories (`all_verified_heldout_evals_22750.csv`), weight ledgers, selections, ESS diagnostics |
| Valid at step 512 only | 888 Snake Stage 2 trajectories written twice (seed 76962: six conditions, 142–149 each; seed 76961: 9). Both writers ran the same configuration (same batch-order and augmentation hashes); the table uses the last writer, which matches the saved logits. Their rows at steps 64–256 and 19 `steps.jsonl` files are excluded. |
| Not used | every `test_inventory_logits_step_0512.npz` and `*_interim_scores.csv` written before 10 Nov; partial runs (Mac 76965, GB10 76962 ρ 0, exposure 76961 and 76963 k = 10) |

Of the old trajectories, 16,294 ran with `deterministic_algorithms=False`, against the frozen recipe (D-20).
This is a protocol deviation to record in `docs/decisions.md`; the rerun replaces those cells for the
conditions in items 1–4 above.

## 6. Open points for the owner

1. Running code: every package records `code_tree_sha256 = a7bdd2d19453522bf1f6d63d6bfdaa286e2c4f5b8de060f1c37daea5f0d2a039`
   (SHA-256 over all `.py` files under `src/` and `scripts/`). Commit `7a2347f` (branch `recovery/official-test-rerun`) holds exactly this tree;
   the hash was recomputed from the commit.
2. Decisions D-23 to D-27 record the deterministic-mode discrepancy, the Snake double-write, the scorer
   correction, the rerun scope and gates, and GB10 checkpoint handling.
3. Official-test scoring is blind until the trigger of the [frozen protocol](official_test_analysis_protocol.md).
4. The worker yields inside our own booked Snake slots too.
