# Incident & Recovery Audit Report: Blind Test Preprocessing Omission & Unsaved Final Checkpoints

**Date:** 10 November 2026  
**Scope:** D-20 / D-21 / D-22 Confirmation CNN Pipeline ([`docs/decisions.md`](../decisions.md))  
**Artifact Preservation Status:** All original artifacts in `results/confirmation/` (`881M` Mac, `5.2G` Snake, `2.0G` GB10), `~/Downloads/stage_1` (`281M`), `~/Downloads/stage_2` (`624M`), and `results/summary/confirmation/` (`8.7M`) are **preserved unmodified**. No large rerun has been launched.

---

## 1. Executive Summary & Root Causes (Confirmed Facts)

Two distinct engineering failures affected the confirmation campaign:

1. **Failure A — Official-Test Inference Preprocessing Bug (`save_blind_test_inventory_logits`):**
   - **Code path:** [`scripts/confirmation/run_unified_update.py`](../../scripts/confirmation/run_unified_update.py) (`save_blind_test_inventory_logits`) previously ran `model(batch)` directly on raw `32x32` `[0, 1]` `test_images` tensors, omitting `image_batch()` from [`scripts/cifar_source_validation/validate_source.py`](../../scripts/cifar_source_validation/validate_source.py#L27-L42) (`112x112` bilinear resize + ImageNet mean `[0.485, 0.456, 0.406]` / std `[0.229, 0.224, 0.225]`).
   - **Impact:** All `test_inventory_logits_step_0512.npz` files and derived `results/summary/confirmation/*_interim_scores.csv` rows produced before this fix evaluated trained ResNet-18 models out-of-distribution at `32x32` unnormalized resolution (`14.29%–46.40%` accuracy on conditions where held-out development accuracy was `70%–98.75%`).
   - **Reproducible proof ([`scripts/confirmation/reproduce_preprocessing_bug.py`](../../scripts/confirmation/reproduce_preprocessing_bug.py)):** Using frozen `Trial 76962` checkpoint `source_2000/best.pt` on CIFAR-100 `rho_0_test` (`1,000` images): raw `32x32` yields **`44.90%`** (`pred_counts = [4, 68, 187, 277, 464]`), whereas `image_batch()` yields **`92.90%`** (`pred_counts = [200, 199, 205, 201, 195]`).

2. **Failure B — Structural Omission of Final Update Checkpoints (`trajectory()`):**
   - **Code path:** [`scripts/cifar_source_validation/validate_weighted_update.py`](../../scripts/cifar_source_validation/validate_weighted_update.py) (`trajectory()`) saved only `steps.jsonl`, `evaluations.jsonl`, `seen_step_*.npz`, `unseen_step_*.npz`, `exposure.npz`, and `complete.json`, returning `model` in memory without ever calling `torch.save()`. Its caller `_run_and_optionally_score_test()` in `run_unified_update.py` passed that in-memory `final_model` to `save_blind_test_inventory_logits()` and discarded it on return. Only initial source training `train()` ([`validate_source.py`](../../scripts/cifar_source_validation/validate_source.py#L105)) saved `best.pt`.
   - **Classification:** **Structural pipeline design omission (Step 4/5 oversight)** — verified across git history (`4d3d188`, `e302425`, `dc13af7`, `77705f4`) and [`docs/thesis/claims_ledger.md`](../thesis/claims_ledger.md) (`C-07`, `C-57`). It was not caused by a crash, artifact-collection failure, or cleanup deletion.
   - **Consequence:** Because final model states were never written to disk, the invalid `32x32` `test_inventory` forward pass cannot be inverted or recomputed without regenerating trajectories.

---

## 2. Why Existing Validation Checks Missed Both Failures

Audit of the pre-existing tests and gate checks explains why both defects reached production runs undetected:

1. **End-to-end runner test bypassed `test_parquet` and checkpoint assertions:** [`tests/test_runner_end_to_end.py`](../../tests/test_runner_end_to_end.py) only exercised `validate_weighted_update.main()` (which has no `--test-parquet`), asserted presence of `complete.json`/`steps.jsonl`/`weight_ledger.csv`, and never checked for persisted `.pt` model files.
2. **D-20 pipeline test never ran `run_unified_package()` with `test_parquet`:** Before this fix, [`tests/test_d20_unified_pipeline.py`](../../tests/test_d20_unified_pipeline.py) tested budget mapping, condition resolution, canonical `100%` linking, manifests, and `adapt.*`, without calling `save_blind_test_inventory_logits()` or asserting final checkpoint persistence.
3. **Analysis test mocked synthetic test logits:** [`tests/test_confirmation_analysis.py`](../../tests/test_confirmation_analysis.py) populated mock `test_inventory_logits_step_0512.npz` files with synthetic `np.ones((4, 5))`, decoupling downstream scoring tests from real forward inference.
4. **CUDA determinism verification tested `evaluate()`, not `save_blind_test_inventory_logits()`:** [`docs/cifar_source_validation/acquired_only_cuda_check.md`](../cifar_source_validation/acquired_only_cuda_check.md#L39-L44) verified parity using `seen_step_*.npz` and `unseen_step_*.npz` logits produced by `validate_source.evaluate()` (which *does* apply `image_batch()`), leaving `save_blind_test_inventory_logits()` unverified against `evaluate()`.
5. **Pre-launch smoke test checked schema, not accuracy sanity or `.pt` retention:** The 6 Nov smoke test ([`docs/decisions.md`](../decisions.md) D-20) verified CSV schema, structural equivalence keys, and logit SHA digests under `score_official_test.py` without flagging collapsed `test_inventory` accuracy (`14%–46%` vs `70%–98%` held-out), verifying `test_preprocessing`, or auditing saved checkpoint artifacts before launch.

---

## 3. Exhaustive Checkpoint Search, Active Processes & Disk Capacity Audit

### 3.1 Recoverable Model Weights Search (Final & Intermediate)

Exhaustive searches across accessible machines, archives, and mounted cloud storage found **`0` final or intermediate confirmation update checkpoints**:

- **Mac local (`results/confirmation/`, `~/Downloads/stage_1` `750` traj, `~/Downloads/stage_2` `1,400` traj, `/tmp`, `/var/tmp`, `active_learning_pipeline`, `results/cifar_source_validation`):** `0` final or intermediate update checkpoints (`~/Downloads` archives/checkpoints = `0`). Confirmation folders contain strictly logs/metadata/ledgers/eval `.npz`/broken test `.npz`. [`results/colab/thesis_ada_colab_bundle.tar.gz`](../../results/colab/thesis_ada_colab_bundle.tar.gz) (`732M` / `767,559,774 B`) contains only `15` initial `source_2000/best.pt` source checkpoints (`6960–6964`, `76960–76969`).
- **Google Drive local mount (`~/Library/CloudStorage/GoogleDrive-emreevcin35@gmail.com/My Drive`):** Contains only `Colab Notebooks` (`.DS_Store` only) and unrelated personal files; the Colab confirmation outputs (`stage_1`, `stage_2`) reside in `~/Downloads/`.
- **Snake (`~`, `/experiments/emree00`, `/data/emree00`, `/tmp`, `/var/tmp`):** `0` pre-fix `.pt`/`.pth`/`.ckpt`/`.safetensors`/`.bin` update checkpoints (only `source_2000/best.pt` source models, 4 conda `distutils-precedence.pth` files, and our new repaired pilots).
- **GB10 (`promax1.kayrhos.com`: `~/thesis-ada`, `~/al_runs`, `~/al_0073`, `/tmp`, `/var/tmp`):** `0` confirmation update checkpoints (only initial `source_2000/best.pt`, historical `al_0073` source checkpoints, and 3 small `acquired_only_cuda_20261105` fixtures).

### 3.2 Still-Running Processes Holding In-Memory Weights

Process and GPU audits across all three machines confirmed **`0` running training processes** hold weights in memory:
- **Mac (`ps -Ao`):** Only IDE/editor language servers (`pet`, `node`); no training scripts.
- **Snake (`ps -u emree00`, `nvidia-smi`):** Only shell/systemd session; GPU 0 has `0` compute apps (GPU 1 belongs to another user).
- **GB10 (`ps -u emreevcin`, `nvidia-smi`):** Only `al0073` thermal monitor and VS Code server; `0` GPU compute processes for `emreevcin`.

### 3.3 Remaining Uncertainties & Determinism Stratification

1. **Google Drive / Colab browser sessions outside `~/Downloads` & mounted `My Drive`:** Any separate Google account not mounted under `GoogleDrive-emreevcin35@gmail.com` was not queried; however, owner confirmed Colab Stage 1 (`750`, `A100-SXM4-40GB`) and Stage 2 (`1,400`, `A100-SXM4-40GB`) are the `~/Downloads/stage_1` and `~/Downloads/stage_2` folders audited above, and [`scripts/colab/run_stage1_colab.py`](../../scripts/colab/run_stage1_colab.py) never called `torch.save()`.
2. **Determinism mode breakdown across the `23,093` existing completed trajectories (`22,750` core + `343` partial dev):** Only **`6,799` (`29.4%`)** ran with `deterministic_algorithms=True` (`750` Colab S1 + `1,400` Colab S2 + `3,500` GB10 S2 `76960` + `1,042` Mac `source_exposure` `76960/63/64` + `107` Snake `source_exposure` `76961`), whereas **`16,294` (`70.6%`)** ran with `deterministic_algorithms=False` (`815` Mac S1 `76962/65` + `500` Mac S3 `76962` + `1,629` GB10 S1 `76960–62` + `750` Snake S1 `76964` + `12,600` Snake S2 `76961–64`).

### 3.4 Disk Capacity Audit (Critical Storage Constraint for Reruns)

Every saved FP32 ResNet-18 checkpoint adds **`~44.80 MB`** (`44,796,890 B` CUDA / `44,797,323–44,797,387 B` MPS; `216 MB` total for a 5-trajectory CUDA pilot including logs).

| Location | Total | Used | Avail (% Used) | Local `results/confirmation` Size | Fits Tier 0 (`~45 GB`)? | Fits Tier 1 (`~504 GB`)? | Fits Full (`~1.06 TB`)? |
|---|---:|---:|---:|---:|---|---|---|
| **Mac (`/System/Volumes/Data`)** | `460Gi` | `387Gi` | **`36Gi`** (`92%`) | `881M` (`+905M` Downloads) | **No** (`<800` ckpts) | **No** | **No** |
| **GB10 (`promax1`, `/`)** | `3.6T` | `3.4T` | **`62G`** (`99%`) | `2.0G` (`emreevcin`: `42G` total) | Marginally (`1` stage) | **No** | **No** |
| **Snake `/home`** | `3.0T` | `422G` | `2.5T` (`15%`) | `5.2G` (`+223M` repaired) | Yes | Yes | Yes |
| **Snake `/experiments`** | `5.0T` | `348G` | **`4.4T` (`8%`)** | `/experiments/emree00` | **Yes** | **Yes** | **Yes (Recommended Archive)** |
| **Snake `/data`** | `5.0T` | `447G` | `4.3T` (`10%`) | `/data/emree00` | Yes | Yes | Yes |

**Operational requirement:** Storing `504 GB–1.06 TB` of checkpoints on **Mac** or **GB10** locally will exhaust disk (`ENOSPC`). Any future rerun executed on GB10/Mac/Colab must stream completed packages to **Snake `/experiments/emree00` (`4.4T` free)** and prune only *newly regenerated* local copies after checksum verification (never modifying original `results/confirmation/`).

---

## 4. `evaluations.jsonl` & Diagnostic Artifact Integrity Across All Runners

Code inspection across every script (`validate_source.py`, `validate_weighted_update.py`, `run_unified_update.py`, `run_stage1.py`, `run_stage2.py`, `run_source_exposure.py`, `run_stage1_colab.py`, `run_stage_b.py`, `check_cifar_density.py`, `train_confirmation_checkpoints.py`, `train_exposure_checkpoints.py`) and direct verification of all saved artifacts established:

- **Mac (`2,357`), Downloads S1 (`750`), Downloads S2 (`1,400`), GB10 (`5,129`):** **`100%` internally clean** — `0` missing/corrupt `complete.json`, `0` missing `weight_ledger.csv` / `density.json` / `selection.json`, `0` `label_access.json` test leaks, `0` non-true `bn_buffers_unchanged`, `0` non-finite evaluations, `0` `steps.jsonl != 512` lines, `0` `evaluations.jsonl != [0,64,128,256,512]`, and **`0` mismatches (`max_diff = 0.00e+00`)** against recomputed `seen_step_0512.npz` / `unseen_step_0512.npz` accuracy. (Note Mac S1/S3 `76962`, Mac S1 `76965`, and GB10 S1 `76960–62` used `det=False`, producing valid runtime evaluations that cannot be bit-replayed.)
- **Snake (`13,457` complete + `1` expected `STOP` failure):**
  - **`12,569` clean trajectories:** `0` corrupt files, `0` missing diagnostics, `0.00e+00` mismatch vs `seen/unseen_step_0512.npz` (`Stage 1/2` ran with `det=False`; `k=10` `76961` ran with `det=True`).
  - **`888` race-collided Stage 2 trajectories (`142–149` each in 6 `trial_76962` Stage 2B conditions + `9` in `trial_76961`):** Logs (`snake_chain_session_20261109_0130.log`) confirm two concurrent GPU workers overlapped in the same directories on Nov 9 (`18:22–19:30 CET`) with `det=False`, appending duplicate milestone rows (`steps = (0,64,64,...,512,512)`, competing step-512 accuracies differing up to `2.50 pp` across `508` trajectories) and corrupting `19` `steps.jsonl` files. Even in these `888` dirs, `complete.json` matches folder paths (`0` mismatches), the final `evaluations.jsonl[-1]` row is always `step=512`, and `seen/unseen_step_0512.npz` matches `evaluations.jsonl[-1]` (`max_diff = 0.00e+00`) — so the last writer's step-512 endpoint is internally consistent, while intermediate milestone curves in those `888` dirs are interleaved.
- **Official-test invalidity summary:** Pre-fix `test_inventory_logits_step_0512.npz` across **all `22,749+`** trajectories (`20,599` interim diag rows + `2,150` Downloads) and `results/summary/confirmation/*_interim_scores.csv` (`6,000` GB10 + `2,750` Mac + `13,848` Snake) are **invalid and non-recoverable** without regeneration. Valid held-out dev analyses (`22,750` unique core trajectories, `0` duplicates) live in [`all_verified_heldout_evals_22750.csv`](../../results/summary/confirmation_heldout_dev/all_verified_heldout_evals_22750.csv), [`heldout_dev_statistical_report.md`](../../results/summary/confirmation_heldout_dev/heldout_dev_statistical_report.md), and [`figures/confirmation_heldout_dev/`](../../figures/confirmation_heldout_dev/).

---

## 5. Implemented Pipeline Fixes & Reproducibility Safeguards

All fixes are implemented across the shared update and confirmation entrypoints (`all future runs` save checkpoints because every runner delegates to `trajectory()` in `validate_weighted_update.py`):

1. **Fixed official-test preprocessing (`run_unified_update.py`):**
   - `save_blind_test_inventory_logits()` now shares `_forward_image_batch_logits()` with `recompute_test_inventory_logits_from_checkpoint()`, applying `image_batch()` (`112x112` bilinear resize + ImageNet normalization) identical to `validate_source.evaluate()`.
   - `metadata.json` and `complete.json` record `test_preprocessing="image_batch_112x112_imagenet_norm"`, `test_inventory_logits`, `test_inventory_logits_sha256`, `preprocessing` (`PREPROCESSING_CONFIG`), `training_config`, `seed`, `selection_seed`, `runner_sha256`, `trainer_sha256`, and verified `git_commit`.
2. **Final model checkpoint persistence & full reproducibility metadata (`validate_weighted_update.py`):**
   - `trajectory()` writes `final_model_step_{step:04}.pt` atomically (`tmp.replace`) **before** `complete.json` for every trajectory (covering `run_stage1.py`, `run_stage2.py`, `run_source_exposure.py`, `run_stage1_colab.py`, `run_unified_update.py`, `validate_weighted_update.py`, `run_stage_b.py`).
   - Saved `weights_only=True`-safe FP32 CPU bundle includes `model_state_dict`, `step`, `seed`, `trial`, `condition`, `rate`, `rho`, `git_commit`, `training_config`, `preprocessing`, `initial_parameter_sha256`, `final_parameter_sha256`, `weights_sha256`, `acquired_sha256`, `batch_order_sha256`, `augmentation_sha256`, `extra_metadata`, and `provenance`. `complete.json` logs `final_checkpoint`, `final_checkpoint_sha256`, `final_checkpoint_bytes`, `seed`, `training_config`, `preprocessing`, and hashes. `shared_reference.json` links `100%` canonical checkpoints without duplication.
   - `load_saved_model_checkpoint()` loads saved bundles cleanly in `eval` mode with `weights_only=True`.
   - `git_commit_sha()` checks `.git` HEAD and, on unpacked sync nodes without `.git`, verifies `code_manifest.json["files"]` SHA-256 hashes before trusting `git_head` (returning `None` instead of stale commit strings when modified files exist, e.g., Snake's `Jan 1 1970` `e302425` `code_manifest.json`).
3. **Standalone verification & regression tests:**
   - Added [`scripts/confirmation/verify_checkpoint_inference.py`](../../scripts/confirmation/verify_checkpoint_inference.py) (`verify_package_checkpoints`) to audit `complete.json`/`.pt` integrity, reload checkpoints via `weights_only=True`, and check bit-exact (`atol=0.0`) reproduction against `test_inventory_logits_step_*.npz`, `seen_step_*.npz`, and `unseen_step_*.npz`.
   - Added [`tests/test_checkpoint_reproducibility.py`](../../tests/test_checkpoint_reproducibility.py) and preprocessing regression test in [`tests/test_d20_unified_pipeline.py`](../../tests/test_d20_unified_pipeline.py).
   - Fixed CLI method header prints in [`run_stage1.py`](../../scripts/confirmation/run_stage1.py), [`run_stage2.py`](../../scripts/confirmation/run_stage2.py), and [`run_source_exposure.py`](../../scripts/confirmation/run_source_exposure.py).

**Code Sync Status:** Patched and tested on **Mac local** and **Snake** (`~/thesis-ada`). **GB10** and [`results/colab/thesis_ada_colab_bundle.tar.gz`](../../results/colab/thesis_ada_colab_bundle.tar.gz) are **not yet updated** and must be synced/rebuilt before launching any future runs there.

---

## 6. Verification Evidence: Deterministic Replay Tests & Checkpoint Reload Pilots

1. **Automated Tests (Post-Final-Edit):**
   - **Mac local full suite:** `python -m unittest discover -s tests -v` -> **`Ran 83 tests in 83.781s — OK`** (`0` failures, `0` skipped).
   - **Snake CUDA node:** `python -m unittest tests/test_checkpoint_reproducibility.py -v` -> **`Ran 3 tests in 50.949s — OK`**.
2. **Held-Out Deterministic Replay Experiments (Questions 3 & 5, 5 trajectories each):**
   - **Snake CUDA same-GPU `det=True -> det=True` (`Trial 76961 limited_k10`, `random B=25`, `127.7s`):** `init_eq=True`, `batch_eq=True`, `aug_eq=True`, `ess_eq=True`, **`seen_step_0512` `max_abs_diff = 0.00e+00` (`sha_eq=True`)**, **`unseen_step_0512` `max_abs_diff = 0.00e+00` (`sha_eq=True`)**, and `evaluations.jsonl` **`max_acc_diff = 0.0000`**, **`max_loss_diff = 0.00e+00`**.
   - **Mac MPS same-device `det=True -> det=True` (`Trial 76960 limited_k10`, `random B=25`, `482.9s`):** `feature_sha_eq=True`, `init_eq=True`, `batch_eq=True`, `aug_eq=True`, `ess_diff = 0.000e+00`, **`seen_diff = 0.00e+00` (`sha=True`)**, **`unseen_diff = 0.00e+00` (`sha=True`)**, and `evaluations.jsonl` **`max_acc_diff = 0.0000`**, **`max_loss_diff = 0.00e+00`**; checkpoint verification via `verify_checkpoint_inference.py --device mps --atol 0.0` passed `5/5` (`test_diff=0.0`, `seen_diff=0.0`, `unseen_diff=0.0`, `all_passed=True`).
   - **Snake CUDA `det=False orig -> det=True repaired` (`Trial 76964 stage_1 input_rho_1.0`, `127.9s`):** Identical `init`/`batch`/`aug`/`ess`, **but** cuDNN nondeterminism shifts final logits by `0.42–1.70` (`max_acc_diff = 0.0030–0.0080`, `sha_eq=False`).
   - **Cross-GPU `det=True` (`Colab A100 orig` `76963 input_rho_0` -> `Snake RTX A6000 repaired`, `127.9s`):** `step=0` ULP delta (`3.00e-5`, `ess: 1963.88505` vs `1963.88512`) grows over 512 SGD steps to `seen_logit_diff = 0.067–0.882`, `unseen_logit_diff = 0.118–0.951`, `max_acc_diff = 0.0050–0.0100` (`sha_eq=False`).
   - **Implication:** Bit-exact replay holds **strictly on the same hardware/device with `det=True`** (`6,799` original trajectories, excluding cross-GPU and excluding all `16,294` `det=False` runs). Any trajectory without exact same-hardware `det=True` provenance must produce matched `(evaluations.jsonl, final_model_step_0512.pt, test_inventory_logits_step_0512.npz)` from the same `f_512` state.
3. **Controlled Snake GPU 0 Checkpoint Reload Pilot (`results/confirmation_repaired/pilot_ckpt_verify`, RTX A6000, CUDA deterministic FP32):**
   - **Scope:** `Trial 76961`, `input_rho_1.0`, `--methods random`, `--budget-fractions 0.01`, default milestones `(64, 128, 256, 512)`, `OMP_NUM_THREADS=4`, `--no-resume`.
   - **Runtime & Storage:** `5` trajectories completed in **`128.4s`** (`216 MB` total directory size; each `final_model_step_0512.pt` is `44,796,890 B`; earlier 5-traj Snake pilots took `224s–295s`; full multi-budget Stage 1/2 GPU throughput measured in full runs is `~62–77 traj/hr` vs `37.3–37.6 traj/hr` Mac MPS).
   - **Bit-exact checkpoint reload parity (`verify_checkpoint_inference.py --device cuda --atol 0.0`):** **`5/5` passed (`all_passed=True`)** with **`test_max_abs_diff = 0.0`**, **`test_sha256_match = True`**, **`seen_max_abs_diff = 0.0`**, **`unseen_max_abs_diff = 0.0`**, bitwise identical to prior pilot `pilot_rho1_full_ms` (`70.20%` AO Equal, `72.60%–73.20%` SPA official test vs `70.30%` / `71.70%–72.40%` held-out).

---

## 7. Recovery Options: Evidence, Compute Cost, Validity & Limitations (Awaiting Approval)

No large rerun has been started.

| Recovery Option | Compute & Storage Cost | Scientific Validity & Limitations |
|---|---|---|
| **0. Analytic Inversion / Surrogate Distillation** | Minimal (`0` training) | **Invalid (Rejected).** `32x32` forward pass through 11.2M-param ResNet-18 is mathematically non-invertible; fitting surrogates on 1,200 dev logits leaks/distorts the locked official test evaluation. |
| **1. "Test Inference Replay Only" on Existing `det=True` Runs (`6,650` complete)** | Still requires full 512 SGD steps (`~100 GPU hrs`), saves `det=False` (`16,294`) only if skipped | **Insufficient & Fragile.** Only `29.4%` (`6,799` total, `0%` of Stage 1, `20%` of Stage 2) used `det=True`; Colab `76963` (`2,150`) only matches bit-for-bit on `A100` (`0.5–1.0 pp` cross-GPU drift on `A6000`); `det=False` (`16,294` = `100%` Stage 1, `72%` Stage 2) cannot reproduce original `evaluations.jsonl` weights (`0.42–1.70` logit drift). Moreover, replay requires 100% of the SGD training cost anyway because no intermediate checkpoints were saved. |
| **2. Tier 0 Only (`1,000` traj: Stage 3 missing `76961, 76963`)** | **`~13–16 GPU hrs`**, **`~45 GB`** | Closes Stage 3 held-out to $N=5$ (`23,750` dev total) with valid Stage 3 official-test on `76961/63`, **but** leaves all Stage 1 (`3,750`) & Stage 2 (`17,500`) official-test scores invalid and leaves `888` Snake Stage 2 collided intermediate curves unreplaced. |
| **3. Tier 0 + Tier 1 Thesis Core (`11,250` traj, Recommended)** | **`~145–185 GPU hrs`** (`~2.5–3.5` days across fixed-repeat devices), **`~504 GB`** archived in Snake `/experiments/emree00` (`4.4T` free) | **Scientifically sound core official-test recovery.** Produces matched `det=True` `(evaluations.jsonl, final_model_step_0512.pt, test_inventory_logits_step_0512.npz)` at $N=5$ across Stage 1 (`3,750`), Stage 3 (`2,500`), and 4 Stage 2 mechanisms (`5,000`: `input_class_dependent`, `posterior_swap`, `label_common_10`, `label_common_10_control`, replacing two heavily collided `76962` Stage 2B conditions). Remaining `10` Stage 2 severity/control conditions stay held-out-only unless Tier 2 runs. |
| **4. Full D-21 Matrix (`23,750` traj)** | **`~310–380 GPU hrs`**, **`~1.06 TB`** in Snake `/experiments/emree00` (`4.4T` free) | **Complete parity across every cell.** Adds the remaining `10` Stage 2 conditions (`12,500` traj) sequentially after Tier 1, replacing all `det=False` runs and all `888` Snake collided trajectories cleanly. |
