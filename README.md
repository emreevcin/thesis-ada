# One-Shot Active Domain Adaptation on CIFAR-100

When labels change, does it still help to train on the original examples? This PyTorch study holds the newly labelled batch fixed and compares two updates on a five-class subset of CIFAR-100.

## One result to inspect

Under a simulated change to the labelling rule, updating on the newly labelled examples alone gave **6.51 percentage points higher target accuracy** than combining them with equally weighted source examples. In the matched control, retaining source examples instead gave a 0.62-point advantage.

These are paired differences with random acquisition and zero prior target exposure, averaged over seven budgets below the full pool and five seeds. They apply to these conditions. They do not establish a universal update rule.

To check the numbers, open [the budget-averaged contrasts](results/summary/core/budget_averaged.csv) and select `SPA - AO [equal]`, `target_accuracy`, `below_full_pool`, exposure `0` and method `random`. Compare `posterior_swap` with `posterior_control`. The table subtracts acquired-only accuracy from source-plus-acquired accuracy.

The other experiments compare acquisition strategies, source exposure and loss weighting. A separate analysis uses the newly acquired labels to choose an update.

## Repository Structure

```text
src/
  data.py        CIFAR-100 constants, split/pool resolution, image preprocessing, LabelOracle isolation
  select.py      Seven label-free acquisition methods (random, entropy, badge, clue, maxherding_*, uherding_pool_bw)
  weights.py     PCA-8 diagonal GMM densities, IW/MIS/MIS-split/fixed-share weights, Kish ESS diagnostics
  train.py       ResNet-18 source training, feature/logit extraction, deterministic FP32 weighted SGD updates
  runner.py      Package orchestration, locking, resumable cell execution, SHA-256 provenance tracking
  policies.py    Post-annotation update-choice rules (c80_lcb_tier, excess_t_lcb, d20_contradiction_gate, c80_naive, raw_err_lcb)
  audit.py       Package discovery, run status collection, and SHA-256 weight/batch/logit trajectory auditing
  evaluate.py    R13 official-test scoring, paired Student-t intervals, and contrast tables

scripts/
  build_splits.py        Construct and verify base (k=0) and limited-exposure (k=10, 20) split manifests
  train_source.py        Train source ResNet-18 checkpoints (f_0) and score f_0 on official test
  run_core.py            Experiment 1: core uniform shifts (stage1), non-uniform shifts (stage2), and exposure (k10/k20)
  run_fixed_share.py     Experiment 2: fixed acquired-share sweep, SHA-256 audit, and scoring
  run_update_choice.py   Experiment 3: label-informed update choice run, label-blind audit, and H1a-H1c assessment
  analyze_results.py     Official-test R13 scoring, paired contrasts, budget-averaged tables, and batch diagnostics

tests/
  test_data_isolation.py        LabelOracle role/budget/posterior-swap isolation and condition helpers
  test_select.py                Acquisition cardinality, determinism, and greedy-prefix nesting
  test_weights.py               Mean-1 weights, fixed shares, MIS variance bounding, and diagnostics
  test_policies.py              Budget-gated LCB policies and label-informed batch diagnostics
  test_evaluate_and_training.py R13 scoring, micro ResNet-18 BN-freeze/determinism, and local artifact regression checks

results/
  splits/        Split and target-pool manifests (k0, k10, k20)
  source_models/ Trained f_0 ResNet-18 checkpoints and test logits
  core/          Experiment 1 trajectory packages (stage1, stage2, label_shift, exposure)
  fixed_share/   Experiment 2 fixed acquired-share packages and inventory
  update_choice/ Experiment 3 update-choice packages, diagnostics, and receipts
  mechanisms/    Mechanism probe packages across trials 76960-76969
  diagnostics/   Per-trajectory, subgroup, and density detail tables
  canonical/     Reconciled official-test SQLite bundle (official_test.sqlite)
  summary/       Tracked CSV/JSON/TeX summaries (source_models, core, label_shift, fixed_share, update_choice, diagnostics, chapter7)
```

## Setup and Verification

Manage the Python environment with [`uv`](https://docs.astral.sh/uv/) (Python `>=3.11,<3.15`):

```bash
uv sync --dev --locked
uv run ruff check src scripts tests
uv run pyright src scripts tests
uv run pytest -v
```

`data/` holds the raw CIFAR-100 parquets (`train-00000-of-00001.parquet`, `test-00000-of-00001.parquet`). The GitHub repository tracks source code, tests, and `results/summary/`; raw datasets (`data/`) and large checkpoint/trajectory directories (`results/splits/`, `results/source_models/`, `results/core/`, `results/fixed_share/`, `results/update_choice/`, `results/mechanisms/`, `results/diagnostics/`, `results/canonical/`) are gitignored. GitHub Actions CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs Ruff, Pyright, and synthetic-data unit/determinism tests; tests that require local `data/` or archived `results/` automatically skip on clean checkouts.

## Reproducibility and Environment Provenance

- **Original CUDA experiments:** All archived GPU trajectory packages in `results/` record deterministic FP32 CUDA runs (`tf32=False`, `cudnn_benchmark=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`), spanning `torch 2.6.0+cu124` (86/95 `core`, 17/25 `fixed_share`, 20/20 `update_choice` packages) and `torch 2.14.0+cu130` (9/95 `core` and 8/25 `fixed_share` packages on NVIDIA GB10).
- **Local audit and evaluation:** Trajectory auditing, official-test R13 scoring, contrast summarization, and CPU/MPS verification run directly on modern CPU/macOS toolchains (`torch>=2.6`, `pandas>=2.2`, Python 3.12). Cross-architecture floating-point kernels (CUDA vs. CPU/MPS or across major PyTorch/CUDA minor versions) are not expected to match GPU outputs bit-for-bit on new training runs; saved logits and weights in `results/` are verified offline via exact SHA-256 audits.
- **Experiment 2 (`fixed_share`) non-finite trajectory:** Out of 2,000 trajectories in `results/fixed_share/runs/`, 1,999 completed and 1 terminated at step 64 with a recorded `failure.json` (`"nonfinite update loss"`): `trial_76960_label_common_10 / uherding_pool_bw / acquired_0007 / source_plus_acquired / share_075_lr_0.0003`. At `B=7` (`1%` of `N_P=700`, `n_S=2,000`), assigning fixed share `alpha=0.75` gives each acquired sample weight `w_acq ≈ 215.04` vs. `w_src ≈ 0.251` (`ess_share ≈ 0.018` when two acquired rows land in a 128-sample minibatch), causing gradient explosion. Downstream summaries record `status=failed` (`n_failed=1`) and compute `paired_summary.csv` / `exploratory_hindsight_gaps.csv` over the `n_pairs=4` completed seeds (`76961..76964`); in Experiment 3's retrospective replication (`76960..76964`), `B=7 < 50` is gated to `SPA:mis_split` by all LCB policies while `replication_cell_summary.csv` leaves the incomplete fixed-bank `share_075` cell at `B=7` as `NaN`.
- **Frozen `splits/` note:** Existing frozen `results/splits/k0/` archives retain legacy alias keys (`input_rho_*_target_pool`) alongside canonical keys (`rho_*_target_pool`) referenced in `results/fixed_share/inventory.json`; do not overwrite `results/splits/` when auditing historical packages.

## Running the Methods Pipeline

Run scripts from the repository root with the editable package (`.venv/bin/python` or `uv run`):

1. **Build split manifests (`k=0, 10, 20`):**
   ```bash
   uv run python scripts/build_splits.py --dataset data --exposures 0 10 20
   ```
2. **Train source checkpoints (`f_0`) and score official-test baseline:**
   ```bash
   uv run python scripts/train_source.py --trials 76960 76961 76962 76963 76964 --exposures 0 10 20
   uv run python scripts/train_source.py --trials 76965 76966 76967 76968 76969 --exposures 0
   uv run python scripts/train_source.py --trials 76960 76961 76962 76963 76964 --exposures 0 10 20 --score-f0 results/summary/source_models
   ```
3. **Experiment 1 — Core comparisons & source exposure:**
   ```bash
   uv run python scripts/run_core.py --experiment stage1 --trials 76960 76961 76962 76963 76964
   uv run python scripts/run_core.py --experiment stage2 --trials 76960 76961 76962 76963 76964
   uv run python scripts/run_core.py --experiment exposure --variants k10 k20 --trials 76960 76961 76962 76963 76964
   ```
4. **Experiment 2 — Fixed acquired share (`run`, `audit`, `score`):**
   ```bash
   uv run python scripts/run_fixed_share.py --mode run --trials 76960 76961 76962 76963 76964
   uv run python scripts/run_fixed_share.py --mode audit
   uv run python scripts/run_fixed_share.py --mode score
   ```
5. **Experiment 3 — Label-informed update choice (`run`, `audit`, `score-and-analyze`):**
   ```bash
   uv run python scripts/run_update_choice.py --mode run --device cuda
   uv run python scripts/run_update_choice.py --mode audit
   uv run python scripts/run_update_choice.py --mode score-and-analyze
   ```
6. **Official-test scoring, paired contrasts, and batch diagnostics:**
   ```bash
   uv run python scripts/analyze_results.py --mode all --runs-root results/core/stage1 results/core/stage2 results/core/exposure --output-dir results/summary/core
   uv run python scripts/analyze_results.py --mode all --runs-root results/core/label_shift --output-dir results/summary/label_shift
   ```
