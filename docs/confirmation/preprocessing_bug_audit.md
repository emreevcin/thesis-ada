# Preprocessing Bug Audit, Artifact Verification, Controlled Pilot & Rerun Plan

> [!NOTE]
> **Superseded by full post-fix audit:** This initial preprocessing audit has been consolidated and superseded by [`docs/confirmation/incident_and_recovery_report.md`](incident_and_recovery_report.md), which adds the final-checkpoint persistence fix (`trajectory()`), standalone checkpoint inference verification (`verify_checkpoint_inference.py`), the `5`-trajectory Snake GPU 0 pilot (`pilot_ckpt_verify`), failure-detection gap analysis, and storage capacity constraints (`Mac 36Gi`, `GB10 62G`, `Snake /experiments 4.4T`).

**Date:** 10 November 2026  
**Scope:** Confirmation CNN pipeline ([D-20](../../docs/decisions.md) / [D-21](../../docs/decisions.md))  
**Rule compliance:** Original artifacts in `results/confirmation/`, `results/summary/confirmation/`, and Google Drive downloads (`~/Downloads/stage_1`, `~/Downloads/stage_2`) were **never overwritten or modified**. All pilot runs write exclusively to `results/confirmation_repaired/pilot_*`, and held-out development analyses write to `results/summary/confirmation_heldout_dev/` and `figures/confirmation_heldout_dev/`.

---

## 1. Root Cause & Minimal Reproducible Comparison

In [`scripts/confirmation/run_unified_update.py`](../../scripts/confirmation/run_unified_update.py), `save_blind_test_inventory_logits` previously forwarded raw `32x32` `[0, 1]` `test_images` tensors directly into ResNet-18 (`model(batch)`), omitting `image_batch()` from [`scripts/cifar_source_validation/validate_source.py`](../../scripts/cifar_source_validation/validate_source.py#L27-L42) (`112x112` bilinear resize + ImageNet normalization `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`). All confirmation runners (`run_stage1.py`, `run_stage2.py`, `run_source_exposure.py`, `scripts/colab/run_stage1_colab.py`) delegate official test logit inference to `save_blind_test_inventory_logits`.

Executable reproduction ([`scripts/confirmation/reproduce_preprocessing_bug.py`](../../scripts/confirmation/reproduce_preprocessing_bug.py)):

1. **`Trial 76962` frozen checkpoint `source_2000/best.pt` on CIFAR-100 `rho_0_test` (`1,000` rows):**
   - `WITHOUT image_batch() [raw 32x32]: acc = 44.90%, pred_counts = [4, 68, 187, 277, 464]`
   - `WITH    image_batch() [112x112 norm]: acc = 92.90%, pred_counts = [200, 199, 205, 201, 195]`
2. **Preserved original outputs (`~/Downloads` & local `results/confirmation/`):**
   - Mac `Stage 1` (`76962`, `input_rho_0`, `random`, `B=25`, `SPA equal`): held-out `evaluations.jsonl` `target_acc = 93.00%`, `seen_acc = 93.00%` vs broken `test_inventory_logits_step_0512.npz` `test_acc = 46.40%` (`sha=9307c7a40126`).
   - Colab `~/Downloads/stage_1` (`76963`, `input_rho_0`): `94.27%` held-out vs `27.90%` broken `test_inventory`.
   - Colab `~/Downloads/stage_2` (`76963`, `label_common_10`, `random`, `B=7`, `SPA equal`): held-out `target_acc = 94.46%` (`seen_acc = 93.50%`) vs broken `test_inventory` `18.93%`.
   - Snake `Stage 2` (`76961`, `label_common_10`, `random`, `B=7`, `SPA equal`): held-out `target_acc = 98.75%` vs broken `test_inventory` `14.29%` (`15.00%` for `iw`/`mis`/`mis_split`, `33.93%` for `ao equal`).

---

## 2. Pipeline Preprocessing Verification Across All Stages

Exhaustive code audit (`grep -rnE "model\(|extract_features\(|image_batch\(" scripts/ src/`) verified `image_batch()` across every non-`test_inventory` path:

| Stage | Function & Call Site | Status |
|---|---|---|
| Source training & checkpoint selection | `fit()` & `evaluate()` in [`validate_source.py`](../../scripts/cifar_source_validation/validate_source.py#L45-L85) (`image_batch` on train + eval) | **Valid** |
| Feature extraction (`512D`) & pool probs | `extract_features()` in [`check_cifar_density.py`](../../scripts/importance_weighting/check_cifar_density.py#L48) (`image_batch`) and `get_probabilities()` in [`run_stage_b.py`](../../scripts/acquisition/run_stage_b.py#L48-L57) | **Valid** |
| Acquisition selection & PCA-8 weights | [`select.py`](../../src/select.py) and `fit_package_pca8_densities` / `compute_arm_weights_from_cached_densities` in `run_unified_update.py` consume those valid features/probs | **Valid** |
| Update SGD & held-out `evaluations.jsonl` | `trajectory()` in [`validate_weighted_update.py`](../../scripts/cifar_source_validation/validate_weighted_update.py#L281-L325) calls `image_batch(x[ids], generator)` in SGD and `validate_source.evaluate()` at milestones (`0,64,128,256,512`), writing `evaluations.jsonl`, `seen_step_*.npz`, `unseen_step_*.npz` | **Valid** |
| Official test logit inference | `save_blind_test_inventory_logits()` in [`run_unified_update.py`](../../scripts/confirmation/run_unified_update.py#L170-L188) | **Was broken** (omitted `image_batch`); **now fixed** |

---

## 3. Exhaustive Search for Recoverable Final Model Checkpoints

- Recursive search for `*.pt`, `*.pth`, `*.ckpt`, `*.safetensors` under `results/confirmation/` on **Mac**, **Snake**, and **GB10** (and inspection of `Downloads/stage_1`, `Downloads/stage_2`) returned **`0` final update checkpoints**.
- Confirmed in [`validate_weighted_update.py`](../../scripts/cifar_source_validation/validate_weighted_update.py#L344-L356): `trajectory()` never serializes final ResNet-18 weights to disk (`.pt` files under `results/cifar_source_validation/` are initial `f_0` source checkpoints only).
- **Conclusion:** Broken `test_inventory_logits_step_0512.npz` files cannot be recomputed from saved artifacts and require regenerating trajectories to produce step-512 test logits.

---

## 4. Exact Artifact Inventory: Verified vs Invalid vs Unfinished

| Artifact / Stage | Verified & Reusable (DO NOT DELETE) | Invalid (Broken 32x32 Test Inference) | Missing / Pending Completion |
|---|---|---|---|
| **Stage 1 (`k=0`, `76960–64`)** | **3,750 / 3,750** (`evaluations.jsonl`, `complete.json`, `weight_ledger.csv`, selections, `seen/unseen_step_0512.npz`) across GB10 (`60–61`), Mac (`62`), Colab (`Downloads/stage_1` `63`, `det=True`), Snake (`64`, completed post-stop `750/750`) | **All `3,750`** original `test_inventory_logits_step_0512.npz` & `results/summary/confirmation/*_interim_scores.csv` | Requires rerun (`test_inventory` regeneration in separate repaired root) |
| **Stage 2 (`k=0`, `76960–64`)** | **17,500 / 17,500** (`evaluations.jsonl`, `complete.json`, `weight_ledger.csv`, selections, `seen/unseen_step_0512.npz`) across GB10 (`60`), Snake (`61, 62, 64` + `63` 2B), Colab (`Downloads/stage_2` `63` 2A `1,400`, `det=True`) | **All `17,500`** original `test_inventory_logits_step_0512.npz` & `*_interim_scores.csv` | Requires prioritized rerun for official-test scoring (`14` conditions) |
| **Stage 3 Exposure (`k=10, 20`)** | **1,500** (`76960, 76962, 76964` complete on Mac, `3 x 500 = 1,500`); excluded partial `76963 k=10` (`42` Mac) & `76961 k=10` (`107` Snake + `1` `STOP` failure before 11:05 halt) | **All `1,500`+`149`** original `test_inventory_logits_step_0512.npz` | **`76961` & `76963`** (`1,000` clean trajectories under repaired code -> upgrades held-out from $N=3$ to $N=5$) + `76960, 62, 64` repaired test logits (`1,500`) |
| **Partial Dev / Cancelled** | Excluded from $N=5$ analysis: Mac `76965 rho_0` (`65`), GB10 `76962 rho_0` (`129` + `1` `STOP` failure) | `test_inventory_logits_step_0512.npz` invalid | Not required for D-21 $N=5$ core confirmation |

*(Total clean unique rows verified in [`results/summary/confirmation_heldout_dev/all_verified_heldout_evals_22750.csv`](../../results/summary/confirmation_heldout_dev/all_verified_heldout_evals_22750.csv): **`22,750`** with `0` duplicates.)*

---

## 5. Fix, Regression Test & Controlled Pilot on Snake (`RTX A6000 GPU 0`)

- **Fix applied:** `save_blind_test_inventory_logits` now calls `image_batch(test_images[start : start + BATCH]).to(device)` and records `test_preprocessing="image_batch_112x112_imagenet_norm"` in `metadata.json`; added `add_common_execution_args` (`--milestones`, `--budget-fractions`, `--methods`) to `run_stage1.py`, `run_stage2.py`, and `run_source_exposure.py` (with the updated 5 files synced via `scp` to Snake; GB10 and Colab bundle are NOT yet updated).
- **Regression test:** Added `test_save_blind_test_inventory_logits_matches_evaluate_preprocessing` to [`tests/test_d20_unified_pipeline.py`](../../tests/test_d20_unified_pipeline.py); full local suite passes **`80 / 80` tests in `78.767s`** (`unittest discover -s tests -v`). On Snake `6/7` tests in `test_d20_unified_pipeline.py` passed including the regression test (`test_limited_k20_manifests_...` fails on Snake only because `results/summary/cifar_data_design/limited_k20/` CSVs reside on Mac).
- **Controlled Pilot (`Trial 76961`, `random`, `1%` budget, CUDA deterministic FP32, `results/confirmation_repaired/pilot_*`):**

| Pilot | Condition | Milestones | Shell / Package Time | Throughput | Held-Out Acc (`AO Eq` / `SPA Eq..MS`) | Official Test Acc (`AO Eq` / `SPA Eq, IW, MIS, MS`) | Bitwise vs Full-MS (`test_diff`, `seen_diff`, `unseen_diff`, `sha_eq`) |
|---|---|---|---|---|---|---|---|
| A | `label_common_10` | `64,128,256,512` | `224s` / `221.5s` | `81.3 traj/hr` | `92.50%` / `98.57–98.75%` | `89.64%` / `96.43%, 96.07%, 96.07%, 96.43%` | Baseline |
| B | `label_common_10` | `512` | `292s` / `287.7s` | `62.6 traj/hr` | `92.50%` / `98.57–98.75%` | `89.64%` / `96.43%, 96.07%, 96.07%, 96.43%` | **`0.00e+00` everywhere (`sha_eq=True`, `full_upd_eq=True`)** |
| C1 | `input_rho_1.0` | `64,128,256,512` | `295s` / `291.4s` | `61.8 traj/hr` | `70.30%` / `71.70–72.40%` | `70.20%` / `73.20%, 72.80%, 72.60%, 73.20%` | Baseline |
| C2 | `input_rho_1.0` | `512` | `318s` / `314.3s` | `57.3 traj/hr` | `70.30%` / `71.70–72.40%` | `70.20%` / `73.20%, 72.80%, 72.60%, 73.20%` | **`0.00e+00` everywhere (`sha_eq=True`, `full_upd_eq=True`)** |

**Key pilot observations:**
1. Official-test accuracy jumped from `14.29%–33.93%` (`orig`) to `89.64%–96.43%` (`pilot_full_ms`) on `label_common_10`, and matched held-out accuracy cleanly (`70.20%–73.20%` vs `70.30%–72.40%`) on `input_rho_1.0`.
2. `--milestones 512` produces bit-identical final states (`max_abs_diff = 0.00e+00`, identical `logits_sha256` and `complete.json["full_update"]`), **but saves negligible time** (`~1.5s/traj` for 3 extra 1,200-image passes vs `45–63s` dominated by 512 deterministic FP32 ResNet-18 training steps with `32->112` interpolation). Notice `orig` Snake `stage_1` & `stage_2` trajectories only ran in `~20s` because `deterministic_algorithms=False` had been active then (`stage_2` on `GB10`, `Downloads/stage_1 & stage_2` on Colab, and Snake `source_exposure` all used `deterministic_algorithms=True`, matching ~47–58s/traj). Keep default milestones `(64, 128, 256, 512)` to preserve learning-curve curves, and export `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4` on Snake.

---

## 6. Prioritized Official-Test Rerun Plan (Into `results/confirmation_repaired/`, Awaiting Owner Approval)

**Measured Deterministic FP32 Node Capacities:**
- **GB10 (`promax1.kayrhos.com`, currently idle):** `62.6 traj/hr` (~`1,500 traj/24h`)
- **Colab A100-SXM4-40GB (`cuda`, ~`7.19 CCU/hr`):** `67.5–77.0 traj/hr` (~`1,620–1,850 traj/24h`; rebuild bundle via `scripts/colab/build_colab_bundle.py`)
- **Snake (`RTX A6000 GPU 0`):** `~62 traj/hr` (`57.3–81.3 traj/hr` pilot range; today's slot runs until `17:45 CET` soft stop $\approx 6\text{ hrs} \approx 370\text{ traj}$, plus subsequent reserved slots)
- **Mac (`M3 Pro MPS`):** `37.6 traj/hr` (~`900 traj/24h`)

Per `AGENTS.md §4`, every repeat block (`76960–76964`) runs on a **single fixed device** across all arms/budgets of each condition, with patched code synced first (`gb10`, Colab bundle) and **zero writes to `results/confirmation/`**:

1. **Priority Tier 0 — Immediate Missing Stage 3 Repeats (`1,000` traj: `76961` & `76963` `k=10, 20`):**
   - Completes Stage 3 from $N=3$ (`76960, 62, 64`) to full **$N=5$** for both held-out analysis and repaired official-test logits (`250 traj * 2 levels * 2 seeds = 1,000 traj`; `~16 GPU hrs`, can start on Snake GPU 0 today `k=10` for `76961` + GB10/Colab for `76963`).
2. **Priority Tier 1 — Main Thesis Official-Test Conclusions Across All 4 Drift Families (`N=5`, `10,250` additional traj; `11,250` total with Tier 0):**
   - **Stage 1 (`input_rho_0`, `0.6`, `1.0`):** `3,750` traj (`76960–64` $\times 750$) — covers uniform covariate shift, `k=0` baseline, `posterior_control` (`rho=0`), and `input_matched_uniform` (`rho=0.6`).
   - **Stage 3 (`k=10, 20` remaining seeds `76960, 62, 64`):** `1,500` traj (`500 * 3`).
   - **Stage 2 Core Mechanisms (`4` representative conditions $\times 250 \times 5 = 5,000$ traj):**
     1. `input_class_dependent` (`1,250` traj) — vs `input_matched_uniform`.
     2. `posterior_swap` (`1,250` traj) — vs `posterior_control` (source-memory harm).
     3. `label_common_10` + `label_common_10_control` (`2,500` traj) — severe majority shift + exact pool-size control.
     *(Optional Tier 1B extension: `label_rare_10` + `label_rare_10_control` or `label_rare_5` + `control` = `+2,500` traj.)*
   - **Timeline estimate for Tier 0 + Tier 1 (`11,250` traj total):**
     - **GB10:** `76960` & `76961` (`4,500` traj) $\approx 72\text{h}$ (`3.0` days).
     - **Mac M3 Pro:** `76962` (`2,250` traj) $\approx 60\text{h}$ (`2.5` days).
     - **Colab A100 + Snake GPU 0:** `76963` (`2,250` traj on Colab $\approx 31\text{h}$, `~225 CCU`) and `76964` (`2,250` traj on Snake/GB10 after `76960–61` $\approx 36\text{h}$).
     - Converges cleanly in **`~3.0–3.5 days`** (well ahead of the `19 Nov 2026` deadline), establishing locked official-test confirmation across every RQ and drift family.
3. **Priority Tier 2 — Remaining Stage 2 Label-Shift Grid (`10` conditions = `12,500` traj):**
   - Remaining severity levels (`label_common_2/5`, `label_rare_2/5/10` + controls) executed after Tier 1 finishes (~4–5 days headroom before Nov 19 on GB10 + Mac + Colab/Snake); already 100% covered in verified held-out `evaluations.jsonl` (`17,500/17,500`).
