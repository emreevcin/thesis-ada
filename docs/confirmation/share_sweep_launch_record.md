# D-33 sweep launch record

12 November 2026. The input verifier reopened the five source checkpoints as
five-class ResNet-18 models, checked source training IDs against their checkpoint
inventories, checked the source and update manifests and both parquet hashes,
and verified the 250 ordered selections against all four historical reference
arm records in the primary confirmation packages. Each input selection belongs
to the recorded pool and contains exactly its budget in unique IDs.

The [prelaunch hash record](../../results/summary/share_sweep/prelaunch_hashes.json)
covers the frozen protocol, scorer, analysis, code tree, device assignment,
inputs and ordered-selection inventory. The deployable snapshot and full
inventory are under `results/share_sweep/` on the Mac, with copies in each of
the following run directories. The code snapshot is identified by its content
hash because the change is uncommitted.

| Device | Run directory | Initial packages (14:09 CET) | Rebalanced packages (14:56 CET) | Rebalanced trajectories |
|---|---|---:|---:|---:|
| GB10 GPU 0 | `~/thesis-ada-share-sweep` | 17 | 10 | 800 |
| Snake A6000 GPU 0 | `/home/emree00/thesis-ada-share-sweep` | 3 | 0 | 0 |
| Snake A6000 GPU 1 | `/data/emree00/thesis-ada-share-sweep` | 5 | 15 | 1,200 |

Snake workers yield to other users and each GPU has a separate output and state
directory. The GB10 thermal watcher remains in `al0073:thermal`. All workers
respect `~/al_runs/STOP`. The production outputs are isolated from the existing
confirmation outputs and use the same frozen official-test scorer for later
evaluation.

## Smoke test and correction

The first launch set the PyTorch CPU thread count to 1. The Equal held-out
score differed from the historical same-GPU run by 0.5 percentage points. The
selected-ID, batch-order, augmentation-state, starting-parameter and weight hashes
agreed. On the same GB10 and source model, a 4–1–4 thread probe compared the
step-zero held-out logits with the historical logits: the 4-thread runs matched
bit for bit and the 1-thread run differed by up to (3.48\times 10^{-5}).
The old worker used four OpenMP threads without an explicit PyTorch override.
The first attempt was stopped by its exact PID and isolated as
`results/smoke_threads1_quarantined` on GB10. It is excluded from the 2,000-run
matrix.

With four CPU threads, all eight arms of the designated production cell
(`76961`, no input shift, Random, 25 labels) completed. The [smoke audit](../../results/summary/share_sweep/smoke_audit.txt)
checked the acquired shares, label counts, logits, checkpoint hashes and all
512 optimiser steps. Equal matched the original GB10 final parameter and blind
test-logit hashes and the held-out accuracy (96.5% in both). MIS and MIS split
both realised α = 0.013383. The four fixed-share arms realised their specified
values. The smoke cell is included once, via trajectory-level resume.

## Launch and scoring gate

The production workers started at 14:09 CET, including both yielding Snake
workers. The GB10 log shows all eight smoke arms skipped as complete before the
next cell started. Snake GPU 0 was occupied by another user at release, so its
worker waited. Snake GPU 1 began its first package.

After training, verify all on-disk checkpoints on their respective hosts with
`analyze_share_response.py --attest-local`. Mirror completed packages and the
checkpoint attestations to the Mac without checkpoint binaries, then run the
label-blind inventory audit. Obtain owner approval before the sweep score call.
The cutoff remains the evening of 15 November. Reviewable thesis and supervisor
materials use the guaranteed evidence while the GPU work runs.

The independent review verified all 250 historical IW selection hashes and the
full GPU queue partition. The supplemental weight auditor reconstructed 4,096
smoke optimiser steps from the ordered weight ledgers and RNG seeds, checking
per-step ESS and realised acquired share as well as the full-update values.
Before scoring, run that auditor on the mirrored sweep. The plotting script
uses the same complete seed set for each connected fixed-share curve and writes
constituent-arm failure counts. Use the paired contrasts for thesis claims.
The optional descriptive ratio is omitted from the thesis draft.

The first Snake GPU 1 cell (76960, no input shift, Random, 25 labels) also
reproduced its historical Equal final-parameter and blind test-logit hashes.
The CPU audit independently reproduced all 4,096 optimiser step diagnostics
for that cell from the saved weight ledgers and seeds.
