# Acquired-only CUDA verification and small real-checkpoint rehearsal

> [!NOTE]
> **Engineering Outcome & Methodological Impact**
> - **PyTorch Determinism Resolution:** This check uncovered subtle CUDA nondeterminism on GB10 under identical seeds. Enabling deterministic algorithms (`torch.use_deterministic_algorithms(True)`), setting `CUBLAS_WORKSPACE_CONFIG=:4096:8`, disabling cuDNN benchmark, and keeping TF32 disabled completely eliminated discrepancies (7/7 checks passed). This established the strict deterministic execution standard mandated across all GB10, Colab A100/L4, and Mac MPS runs in `AGENTS.md` §4, [Decision D-17](../decisions.md#d-17-frozen-selection-criteria-full-drift-coverage-confirmation-repeats-and-colab-compute-protocol), and [Decision D-20](../decisions.md#d-20-final-thesis-experiment-plan-8-confirmation-repeats-7-acquisition-candidates-6-stage-sequence-3-device-execution-and-unified-codebase-architecture).
> - **Execution Validation:** The preliminary 630-trajectory estimate below was historical; in [Decision D-18](../decisions.md#d-18-frozen-step-5-update-recipes-and-transition-to-stage-b) and [Decision D-19](../decisions.md#d-19-selection-of-stage-b-family-representatives-and-completion-of-step-6a), Stage B was executed at 1,050 trajectories across GB10 and Colab A100 with zero failures and verified hash parity.

5 November 2026. Additional implementation evidence at the start of Step 5.
Step 4 remains owner-closed. This is not a recipe-selection result.

## CUDA fixture and the failure it revealed

Hardware: NVIDIA GB10, aarch64 Linux, PyTorch 2.14.0+cu130, CUDA 13.0,
cuDNN 92400. GPU utilisation was 0%, temperature 54 °C and STOP absent before
launch. The thermal watcher in `al0073:thermal` remained running. Jobs ran
sequentially in an isolated folder under `~/al_runs/thesis_ada/`.

The actual runner's `main` path ran on a CIFAR-format fixture: ResNet-18,
two classes, 140 source rows, 30 pool rows, 25 purchased labels, 4 + 4
evaluation rows, three optimiser steps, six arms and both regimes. A fresh
same-seed/checkpoint acquired-only replay was added. Unpurchased rows carry
invalid labels. An observer compares the actual acquired-only training tensors
with independently decoded purchased images and labels, not just a group flag.

**First attempt: five checks passed, two failed.** All trajectories completed,
source exclusion and frozen BN passed, but acquired-only arm equality and
the replay failed. At step three, the Equal/IW gradient norms differed by about
0.0005; the replay difference was 0.000094. The same seeds were insufficient.
The failing log, fixture and JUnit report are retained.

**Controlled deterministic check: seven of seven passed (6.09 s).** Enabling
deterministic algorithms with a CUBLAS workspace configuration removed the
training differences. The runner now applies and records these settings itself:
deterministic algorithms on, cuDNN benchmark off, CUBLAS workspace `:4096:8`
unless already configured; TF32 remains off. This follows the
[PyTorch reproducibility guidance](https://docs.pytorch.org/docs/2.14/notes/randomness.html).
It does not guarantee equality across machines, releases or different kernels.

**Final runner-owned check: seven of seven passed (7.25 s)** with no external
call enabling determinism. Every acquired-only arm has exactly the same step
losses, gradient norms and final saved logits. The fresh replay has identical
losses and gradient norms; the largest saved-logit difference is 1.91e-6,
within the predeclared rtol 1e-5, atol 1e-6. Replay logits are numerically,
not bitwise, identical. BN buffers remain unchanged and every run completes.

- [Checks and numerical differences](../../results/summary/cifar_source_validation/acquired_only_cuda/checks.json)
- [Final JUnit report](../../results/summary/cifar_source_validation/acquired_only_cuda/junit_runner_deterministic.xml)
- Raw fixtures, failed/passing logs, predictions and code snapshots:
  `results/cifar_source_validation/acquired_only_cuda/` (ignored).
- Local suite after the runner change: **57 passed in 115.65 s**.

Reproduce on GB10, with a fresh output folder:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
ACQUIRED_CHECK_DEVICE=cuda ACQUIRED_CHECK_OUTPUT=/absolute/new/fixture \
python -m pytest tests/test_acquired_only.py::AcquiredOnlyRunnerTests -v
```

## Real checkpoint rehearsal and timing

The actual five-class source checkpoint of repeat 6960 also completed a small
CUDA FP32 rehearsal: rho 1, Random, 25 and 1,000 labels, Equal, both regimes,
LR .001, milestones 0/8/32. It uses the real option-B manifests (2,000 source,
2,500 pool; 200 seen + 1,000 unseen evaluation), oracle and full runner. No
official test is loaded. Four trajectories completed, all with finite records
and frozen BN. This is a single-repeat engineering rehearsal, not the five-repeat
recipe screen and not an estimate of a method effect.

| Labels | Regime | 32-step trajectory wall time | Seconds/step over 8→32, including the final evaluation |
|---:|---|---:|---:|
| 25 | Source + acquired | 4.316 | 0.106 |
| 25 | Acquired-only | 2.006 | 0.043 |
| 1,000 | Source + acquired | 4.053 | 0.107 |
| 1,000 | Acquired-only | 4.088 | 0.110 |

Times begin after initial model/tensor setup and exclude feature extraction.
They include saved milestone inference and synchronising diagnostics; they are
not pure CUDA kernel times. At 25 labels acquired-only has a 25-row batch,
whereas most other batches contain 128 rows. Do not apply its faster rate to
the whole grid. With about 0.106–0.110 s/step, 630 trajectories would imply
roughly 2.4 h at 128 steps or 9.5–9.9 h at 512, **conditional projections** before
feature extraction and a changed evaluation schedule. The real Stage B total
must be measured when its frozen recipe runs.

At 25 labels target loss increased in both regimes; at 1,000 labels it fell.
This motivates early checkpoints and exposure reporting, not a recipe choice
from this one-repeat rehearsal.
[Saved timings and outcomes](../../results/summary/cifar_source_validation/acquired_only_cuda/real_checkpoint_rehearsal.csv).
