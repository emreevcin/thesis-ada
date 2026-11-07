# Step 5 implementation check of the acquired-only regime

> [!NOTE]
> **Implementation Evidence & Resolution Record (5–6 November 2026)**
> - **CUDA follow-up completed:** see the [GB10 check and real-checkpoint rehearsal](acquired_only_cuda_check.md). The initial nondeterministic attempt failed two checks; the runner now enforces and logs deterministic execution. The final CUDA check passed seven checks, and the full test suite passes.
> - **Recipe Resolution:** The open questions regarding regime-specific update schedules and step length were formally resolved in [Decision D-18](../decisions.md#d-18-frozen-step-5-update-recipes-and-transition-to-stage-b): both `source_plus_acquired` (SPA) and `acquired_only` (AO) use $\text{LR}=0.0003$, 512 optimizer steps, batch 128, constant learning rate, and deterministic FP32.
> - **Confirmation Protocol:** As proven by Check 5 below, all weighting arms mathematically collapse to Equal weighting under `acquired_only` ($n_S=0 \implies \beta=1 \implies w=1$). In accordance with [Decision D-20](../decisions.md#d-20-final-thesis-experiment-plan-8-confirmation-repeats-7-acquisition-candidates-6-stage-sequence-3-device-execution-and-unified-codebase-architecture), downstream confirmation stages run exclusively `AO Equal`, eliminating redundant duplicate runs.

5 November 2026. Owner decision: RQ1 compares an update that uses only the purchased labels with one
that also uses the source labels. The acquired-only regime gets its own implementation check at the
start of Step 5, before any GPU run. No CNN result is reported here.

## What was added

- [validate_weighted_update.py](../../scripts/cifar_source_validation/validate_weighted_update.py):
  `--regimes source_plus_acquired acquired_only` (default: source + acquired, as before). Outputs go
  to `acquired_<budget>/<regime>/<arm>_lr_<rate>/`. Both regimes share the checkpoint, the acquisition
  order, the densities, the evaluation rows, the seed and the recipe.
- [src/weights.py](../../src/weights.py) `acquired_only_weights`: evaluates each arm's formula with
  $n_S = 0$ ($\beta = 1$). IW keeps raw weight 1 on acquired rows; MIS gives $p_T / p_T = 1$; MIS split keeps the
  single group's total. All four reduce to Equal. An acquired-only ledger is written beside the main one.
- Exposure: every trajectory counts, for each update row, the optimiser steps whose loss included it.
  Per-group mean, minimum and maximum are written at every evaluation and in `complete.json`
  (with `passes` = row uses / rows); the counts are saved in `exposure.npz`.

## The five checks

Tests: [test_acquired_only.py](../../tests/test_acquired_only.py), which runs the runner's own `main`
on a CIFAR-format fixture (140 source and 30 pool images, 25 purchased, both regimes, all six arms, CPU).
All tests pass (`python -m pytest tests`).

| # | Owner's check | Evidence | Result |
|---|---|---|---|
| 1 | Only purchased labels; no source image in the acquired-only loss | The training tensors passed to the acquired-only loop equal the 25 purchased images (decoded independently from the parquet) and their labels, in acquisition order. Every step has 25 rows, all acquired. Unpurchased pool rows carry an invalid label (19) and are never released (`purchased` = 25). | Pass |
| 2 | 25 labels, batch 128: no empty step, no dropped batch | Acquired-only: each step is one 25-row batch (one full pass). Source + acquired, 165 rows: steps of 128, 37, 128, so the short final batch is kept. An empty update set raises before training. | Pass |
| 3 | Update length: exposure per image | Owner's example (batch 128, 128 steps): acquired-only gives exactly 128 uses per acquired image; with 2,000 source rows the acquired images get about 8 (16,384 row uses over 2,025 rows). Exposure sums equal the logged step rows. | Recorded |
| 4 | Same start, fresh optimiser, BatchNorm, FP32, evaluation | One initial-parameter hash for every regime and arm; identical step-0 evaluation logits; BatchNorm buffers unchanged at every evaluation; metadata FP32, TF32 off. | Pass |
| 5 | Acquired-only arms reduce to the same loss and gradient | All arm weights are exactly 1. Equal, IW, MIS, MIS split and both raw-512 arms give bitwise identical step losses, gradient norms and final logits. They run one after another, so this also shows that no optimiser state carries over. Negative control: with source rows, Equal and MIS differ. | Pass |

Mutation checks: letting source rows into the acquired-only regime fails checks 1, 2, 3 and 5; giving
acquired-only IW the source + acquired IW weights fails check 5. The runner was restored afterwards.

## Implications for Step 5 and Downstream Confirmation

- Equal step counts do not give equal treatment of the target images: at 25 labels the acquired-only
  regime uses each image about 16 times as often as source + acquired. The comparison at a common
  step budget must report exposure, so that an acquired-only failure is not mistaken for, or hidden
  by, overfitting from repetition. In [Decision D-18](../decisions.md#d-18-frozen-step-5-update-recipes-and-transition-to-stage-b),
  the 512-step schedule was shown to achieve high accuracy (%87.12 in AO) while avoiding small-budget nonfinite losses seen at higher learning rates.
- Only Equal needs to run acquired-only: the other arms are identical by construction (check 5).
  Downstream stages in [Decision D-20](../decisions.md#d-20-final-thesis-experiment-plan-8-confirmation-repeats-7-acquisition-candidates-6-stage-sequence-3-device-execution-and-unified-codebase-architecture)
  run `AO Equal` alongside the 4 SPA arms (`SPA Equal`, `SPA IW`, `SPA MIS`, `SPA MIS Split`), saving 75% of acquired-only compute.

## Limits

- CPU fixture with two classes. The GB10 CUDA FP32 path uses the same code and was fully verified in [acquired_only_cuda_check.md](acquired_only_cuda_check.md).
- Source labels are still released through the oracle in both regimes: the runner derives the class
  index from them (project rules allow source labels at the update). Check 1 shows that none of
  them enters the acquired-only loss.
- The archived "RQ1 mode interaction" result was audited in [archive_mode_interaction.md](archive_mode_interaction.md), revealing precision confounds (BF16 vs FP32) that motivated our strict deterministic FP32 rule.
