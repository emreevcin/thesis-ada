# Rented GPUs: provenance, validation and ownership

Recorded 10 November 2026. Decision: [D-28](../decisions.md). Provider: Vast.ai, on-demand instances.

## Code and inputs on every rented instance

- Commit `7a2347f` (branch `recovery/official-test-rerun`); `code_tree_sha256 = a7bdd2d19453522bf1f6d63d6bfdaa286e2c4f5b8de060f1c37daea5f0d2a039`, checked on the instance before any run.
- Bundle built from that commit plus the 15 source checkpoints, 30 manifests and both parquet files; 163 files, each verified by SHA-256 on the instance (`INPUT_SHA256SUMS`).
- Packages pinned to the Snake environment: torch 2.6.0+cu124, torchvision 0.21.0+cu124, numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2, pyarrow 25.0.1, pillow 12.3.0, pandas 2.3.3; cuDNN 9.1.0. Python is 3.11.11 on the instances and 3.10.22 on Snake.
- File hashes (SHA-256):

```
e50342ddcdd1690febffc75ef48d9aa78d65b299fbaf05fe52aa52b7c639f1b8  scripts/confirmation/rental_pilot.sh
b874474707f8161ad1097f89f950b2cd6be41ce0e5daca63a0f9ce89f69471e7  scripts/confirmation/offload_gb10_checkpoints.py
9add9dbad892ca7f629dcf62c44e62aaca8538110500181401f207bc146b9d35  scripts/confirmation/checkpoint_retention.py
03be02b11b3780d6d5850c30610ab1e13ef40745d139189936dad6ccb8a3a6af  scripts/confirmation/verify_rerun_artifacts.py
ae16063e7998378c0d94402defa56816a63b2a39996766af037e178488a7d82b  scripts/confirmation/rerun_worker.py
30efc3340ef0d38f21dfdd32bca203ffd296c97861a0be42891c3dbc2de47606  scripts/confirmation/run_unified_update.py
f94741a50ca98286198d7fc1f6d685e6dd0c8f89eda2350763b75b0f24c87b73  scripts/cifar_source_validation/validate_weighted_update.py
90834fdc97356ebbe74f0eb6e7cf53cc2cf7a9bfc334dd680cd00bed42619978  results/rental_bundle/thesis_ada_rental_bundle.tar
```

## Instances

| Name | Vast machine / instance | GPU (UUID) | Host CPU | Price with 150 GB | Role |
|---|---|---|---|---|---|
| pilot | m:26031 / 60122088 | RTX 4080 SUPER (GPU-fc88c0bd-d43b-0aca-1529-c4e094116057) | EPYC 7282 | 0.241 USD/h, 16 GB disk | pilot only; destroyed after its evidence was copied and checked |
| rental 1 | m:26031 / 60126647 | RTX 4080 SUPER (GPU-871b5166-19a6-9a4b-24ff-aef2622f7cf6) | EPYC 7282, 16 vCPU | 0.303 USD/h | primary for groups G2–G4 of seeds 76962 and 76964 |
| rental 2 | m:55547 / 60128796 | RTX 4080 (GPU-b7d27cea-99df-9af7-a7cf-0e3289b0eb95) | EPYC 7742, 32 vCPU | 0.273 USD/h | primary for groups G3–G4 of seeds 76963, 76960 and 76961 |

## Validation (label-blind)

Script: `scripts/confirmation/rental_pilot.sh`. Evidence: `results/summary/confirmation_repaired/rental_pilot_m26031/` and `rental1_validation/`.

| Check | Pilot GPU | Rental 1 GPU |
|---|---|---|
| inputs, environment, code tree | pass | pass |
| 61 unit tests | pass with one thread (see note) | pass with one thread |
| 10 production trajectories, failures | 0 | 0 |
| inference guard, max | 0.0 | 0.0 |
| deterministic replay, max abs logit difference (110 files) | 0.0 | 0.0 |
| final parameters equal in replay | yes | yes |
| checkpoint reload parity (atol 0) | 10 / 10 | 10 / 10 |
| one process, trajectories per hour | 124.8 | 127.2 |
| two processes on the GPU, trajectories per hour | 201.8 | not repeated |
| solo run against the same slice run beside another process | bit-identical | not repeated |

The two physical GPUs of m:26031 give identical final parameters for all ten pilot trajectories.

Note on the unit tests: with four CPU threads, `test_logged_steps_and_parameters_match_independent_sgd` fails on this host by 3.8e-5 (tolerance rtol 1e-4, atol 1e-5); with one thread it passes. The test compares two CPU computations; production trains on the GPU, and its determinism on the instance is established by the bit-exact replay, not by this test. The test and its tolerance were not changed.

## Production on rental 1

Two workers share the one GPU (`rerun_worker.py --gpu 0`, no yielding), started 10 November 21:52 UTC. Queue: ρ = 0 and `posterior_swap`, ρ = 0.6 and `input_class_dependent`, `label_common_10` and its control, for seeds 76962 and 76964 (12 packages, 3,000 trajectories). Final checkpoints are written for every trajectory. Finished packages are copied with all outputs to `/experiments/emree00/thesis-ada-rerun/rental1_archive` on Snake and verified there by SHA-256 and size.

## Rental 2 (added 10 November, 22:18 UTC)

m:137344 (France), the preferred machine, had been rented by someone else; m:55547 (Pennsylvania) met the approved conditions (RTX 4080 class, 150 GB, at most 0.30 USD/h).

| Check | Rental 2 GPU |
|---|---|
| inputs (163 files), environment, code tree | pass |
| 61 unit tests (one thread) | pass |
| 10 production trajectories, failures | 0 |
| inference guard, max | 0.0 |
| deterministic replay, max abs logit difference (110 files) | 0.0 |
| checkpoint reload parity (atol 0) | 10 / 10 |
| one process, trajectories per hour | 130.3 |
| two processes on the GPU, trajectories per hour | 211.1 |
| solo run against the same slice run beside another process | bit-identical |

Evidence: `results/summary/confirmation_repaired/rental2_validation/`. Two workers started at 22:18 UTC on ρ = 0.6 and `input_class_dependent`, then `label_common_10` and its control, for seeds 76963 and 76960 (taken from Snake's pending queue, none started) and 76961 (taken from GB10's pending queue, none started): 12 packages, 3,000 trajectories, final checkpoints on.

## Archive, second copy and deletion rule

`offload_gb10_checkpoints.py` runs on the Mac, one process per source (rental 1, rental 2, GB10). For every finished package it:

1. streams the whole package (checkpoints and all outputs) to `/experiments/emree00/thesis-ada-rerun/<source>_archive` on Snake;
2. recomputes SHA-256 and size of every archived checkpoint against `complete.json`;
3. loads every archived checkpoint and checks that its parameters hash to the recorded `final_parameter_sha256`;
4. runs `verify_rerun_artifacts.py` on the archived package (test logits, held-out files, ledgers, selections, inputs, provenance);
5. makes a second copy on Snake's `/data` disk (a different physical disk) and compares it by checksum.

Local checkpoint copies are deleted only on rental 1 (owner approval of 10 November), only after steps 1–5, only while that instance has less than 30 GB free, and only after both Snake copies have been hashed again immediately before deletion. Rental 2 and GB10 are archive-only. Tested on a copied trial package: a wrong count, and a corrupted second copy, each blocked deletion.
