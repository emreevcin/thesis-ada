# Core official-test scoring record

Official-test scoring of the 45 core packages, run once under the [frozen protocol](official_test_analysis_protocol.md).

## Trigger (protocol section 2)

| Condition | Evidence |
|---|---|
| 1. 45 core packages done | 11,250 trajectories, 250 per package, worker audit clean on each (11 November 2026, 14:47 CET). |
| 2. Verifier | `verify_rerun_artifacts.py` run on all six hosts. Snake, GB10 and rentals 3 and 4: 0 problems. Rentals 1 and 2: only "checkpoint neither kept locally nor recorded as offloaded" for the 7 packages whose local checkpoints were deleted after the Drive archive (750 and 1,000 trajectories). The verifier does not read the Drive marker. All 1,750 of those checkpoints were checked again in Drive's own listing: size and SHA-256 equal `complete.json`. |
| 3. HALT and failures | No HALT file on any host; no package set aside; no `failure.json`. |
| 4. Frozen code | `score_official_test.py` `068dd9f6…29a0` and `analyze_confirmation.py` `0710ce22…7805`, equal to section 3. |
| 5. Owner go-ahead | 11 November 2026, about 15:05 CET ("Yes, start scoring"). |

The protocol was written when the core ran on Snake and GB10 only; packages also ran on rented GPUs
([D-28](../decisions.md) to D-32). Each comparison group stays on one device.

## Inputs

- Packages are read from the Mac mirror of each host (`results/confirmation_repaired_mirror/<host>`), which holds every file except final checkpoints.
- Before any label was read, `scripts/confirmation/assemble_core_scoring.py` checked for each package:
  - 250 `complete.json` files;
  - the SHA-256 of every test-logits file equals its `complete.json`;
  - the recorded parquet and source-manifest hashes equal the local files;
  - the code tree hash is `a7bdd2d1…`.
- Parquet files: `results/rental_bundle/stage/data/` (train `694865d6…`, test `98776c52…`, equal to every package's metadata).
- Primary copy of each package: the only finished copy. Three ρ = 1 packages have two copies. For each, the primary is the device that ran the seed's k = 10 and k = 20 packages, because comparison group G1 never spans devices (D-28): 76960 and 76964 on rental 4, 76962 on rental 1. Snake's copies are backups and are not scored. The choice follows from the schedule; no score was seen before it was made.
- Devices of the primary packages: Snake 7, GB10 7, rental 1 11, rental 2 14, rental 4 6 (`results/summary/confirmation_repaired/core_official_test/scoring_plan.json`).
- Checkpoint status: kept on the host or archived on Drive and verified. The exposure packages k = 10 and 20 of seed 76961 (GB10) have none ([launch record](rerun_launch_record.md)).

## Outputs

- `results/confirmation_repaired_scoring/core_scores/*.csv`: scorer rows, 13,750 in all (11,250 plus the matched-uniform and posterior-control evaluations of the ρ = 0.6 and ρ = 0 models). Not tracked.
- `results/summary/confirmation_repaired/core_official_test/` (tracked):
  - per-budget contrasts for accuracy and loss;
  - `budget_averaged.csv`: section 5 summaries (a) below the full pool, 7 budgets per seed, and (b) at most 20 % of the pool, 4 budgets per seed. Computed by `scripts/confirmation/budget_averaged_summary.py`, which imports the frozen analysis functions unchanged and adds only the averaging. Checked against the per-budget table: the same mean for one contrast.
  - run status, and the hashes of the scripts and score files (`hashes.json`).
- Every completed run is scored: 45 packages × 250 trajectories, 0 failures, 5 pairs in every contrast.

## Date

11 November 2026, scoring and analysis 15:10–15:20 CET.
