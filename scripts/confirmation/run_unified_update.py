#!/usr/bin/env python3
"""Unified multi-drift, multi-selector, multi-arm CNN update runner (D-20).

Combines:
- All 19 CIFAR-100 drift conditions (`CONDITIONS_ALL`) plus Partial Unseen Exposure (`limited_k10`).
- Label-free acquisition methods from `src/select.py` (`D20_METHODS` or any subset) with:
  * Greedy-prefix caching (compute once at B_max for prefix-invariant selectors, slice `[:B]`).
  * 100% budget (`B == len(pool_ids)`) canonicalisation (`selected_ids = pool_ids.copy()`) and
    single shared execution under `shared_full_pool/` per `(trial, condition, regime, arm)`.
- Once-per-package feature extraction and density estimation (`PCA-8`, `Raw-512`, `Direct Logistic`).
- Both RQ1 update regimes (`source_plus_acquired`, `acquired_only`) and all weighting arms (`equal`,
  `iw`, `mis`, `mis_split`, `mis_raw512`, `mis_split_raw512`, `mis_direct`, `mis_split_direct`).
- Strict `LabelOracle` role enforcement on `train-00000-of-00001.parquet`.
- Optional forward-only inference on `test-00000-of-00001.parquet` (`columns=["img"]` ONLY; test
  labels are never read during training) writing `test_inventory_logits_step_0512.npz` for locked
  Stage 2 scoring by `scripts/confirmation/score_official_test.py`.
"""

import argparse
import hashlib
import io
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from sklearn.decomposition import PCA

from scripts.acquisition.run_stage_b import FROZEN_LR, STAGE_B_MILESTONES, get_probabilities
from scripts.cifar_source_validation.validate_source import BATCH, image_batch
from scripts.cifar_source_validation.validate_weighted_update import (
    ARMS_ALL,
    CONDITIONS_ALL,
    REGIMES,
    StopRequested,
    _load_pool_ids,
    _target_score_description,
    direct_logistic_crossfit_logs,
    extract_features,
    fit,
    load_checkpoint,
    raw512_crossfit_logs,
    sha256,
    stop_requested,
    trajectory,
    write_csv,
    write_json_atomic,
)
from src import select
from src.data import LabelOracle
from src.weights import acquired_only_weights, fixed_share_weights, mis_split_weights, mis_weights, source_iw_weights

DEFAULT_BUDGET_FRACTIONS = (0.01, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00)
DEFAULT_ARMS = ("equal", "iw", "mis", "mis_split")
FIXED_SHARE_ARMS = {"share_010": .10, "share_025": .25, "share_050": .50, "share_075": .75}
# evaluate() and the test-inference routine run the same model on the same preprocessed batches;
# under deterministic FP32 they agree bit for bit. The tolerance only absorbs non-deterministic
# backends (MPS); a missing resize or normalisation gives differences of order 1 or more.
INFERENCE_GUARD_TOLERANCE = 1e-3
STRUCTURAL_TRAINING_EQUIVALENTS = {
    "input_matched_uniform": "input_rho_0.6",
    "posterior_control": "input_rho_0",
}
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PARQUET_SEARCH = (
    Path.home() / "Projects/active_learning_pipeline/image/.cache/hf/datasets--uoft-cs--cifar100/snapshots/aadb3af77e9048adbea6b47c21a81e47dd092ae5/cifar100",
    Path.home() / "al_0073/image/.cache/hf/datasets--uoft-cs--cifar100/snapshots/aadb3af77e9048adbea6b47c21a81e47dd092ae5/cifar100",
    Path("/content/cifar100"),
    Path("/content/cifar100_data"),
    ROOT / "data",
)


def find_parquet(name: str) -> Path:
    """Locate a CIFAR-100 parquet file across standard workspace and cache locations."""
    for base in DEFAULT_PARQUET_SEARCH:
        candidate = base / name
        if candidate.exists():
            return candidate
    matches = [p for p in Path.home().glob(f"**/{name}") if "cifar100" in str(p)]
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not locate {name}")


class InferenceGuardError(RuntimeError):
    """The test-inference routine disagrees with evaluate(); a pipeline bug, fatal for the whole run."""


class PackageLocked(RuntimeError):
    """Another live process owns this package folder."""


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def acquire_package_lock(output: Path) -> Path:
    """Take the exclusive lock of one package folder (one writer per trial x condition).

    The lock file is created with O_EXCL and holds host and PID. A lock left by a dead process on
    this host is replaced; a lock from another host or a live process raises `PackageLocked`.
    Two writers in one folder mixed 888 trajectories on 9 November 2026; this prevents it.
    """
    import socket

    lock = output / ".package.lock"
    me = dict(host=socket.gethostname(), pid=os.getpid())
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                owner = json.loads(lock.read_text())
            except (OSError, json.JSONDecodeError):
                owner = {}
            if owner.get("host") == me["host"] and isinstance(owner.get("pid"), int) and not _pid_alive(owner["pid"]):
                stale = lock.with_name(f".package.lock.stale.{owner['pid']}.{os.getpid()}")
                try:
                    lock.rename(stale)
                    stale.unlink()
                except OSError:
                    pass
                continue
            raise PackageLocked(f"{output} is locked by {owner}")
        with os.fdopen(fd, "w") as stream:
            stream.write(json.dumps(me))
        return lock
    raise PackageLocked(f"could not take the lock of {output}")


def release_package_lock(lock: Path) -> None:
    try:
        owner = json.loads(lock.read_text())
        if owner.get("pid") == os.getpid():
            lock.unlink()
    except (OSError, json.JSONDecodeError):
        pass


def device_identity(device: str) -> dict:
    """Host, accelerator and library identity recorded with every package and trajectory."""
    import platform
    import socket
    import subprocess

    info = dict(host=socket.gethostname(), platform=platform.platform(), torch=str(torch.__version__),
                device=device, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    if device == "cuda":
        info.update(gpu_name=torch.cuda.get_device_name(0), cudnn=torch.backends.cudnn.version(),
                    cuda=torch.version.cuda)
        try:
            query = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
                capture_output=True, text=True, check=False).stdout.strip().splitlines()
            visible = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",")[0].strip()
            rows = [[c.strip() for c in line.split(",")] for line in query]
            match = [r for r in rows if visible in (r[0], r[1])] if visible else rows[:1]
            if match:
                info.update(gpu_index=match[0][0], gpu_uuid=match[0][1])
        except OSError:
            pass
    return info


def code_tree_sha256(root: Path = None) -> str:
    """SHA-256 over every .py file under src/ and scripts/ (path and content), sorted by path."""
    root = root or ROOT
    digest = hashlib.sha256()
    for path in sorted([*root.glob("src/**/*.py"), *root.glob("scripts/**/*.py")]):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def trajectory_is_complete(traj_dir: Path, needs_test_logits: bool, milestones) -> bool:
    """A trajectory counts as finished only if complete.json and every final artifact exist."""
    complete_file = traj_dir / "complete.json"
    if not complete_file.exists():
        return False
    try:
        info = json.loads(complete_file.read_text())
    except json.JSONDecodeError:
        return False
    last = max(milestones)
    needed = [traj_dir / "evaluations.jsonl", traj_dir / f"seen_step_{last:04}.npz", traj_dir / f"unseen_step_{last:04}.npz"]
    if needs_test_logits:
        needed.append(traj_dir / f"test_inventory_logits_step_{last:04}.npz")
        if not info.get("test_inventory_logits_sha256"):
            return False
    return all(f.exists() for f in needed)


def count_completed_trajectories(output_dir: Path) -> int:
    """Count completed CNN update trajectories under `output_dir`."""
    if not output_dir.exists():
        return 0
    return len(list(output_dir.glob("**/complete.json")))


def configure_determinism(device: str) -> None:
    """Enforce deterministic FP32 execution across CUDA, MPS, and CPU."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=(device == "mps"))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def resolve_budgets_for_pool(pool_size: int, budget_fractions=DEFAULT_BUDGET_FRACTIONS, explicit_budgets=None) -> list[int]:
    """Map fractional pool budgets to integer label counts via B = floor(N_P * f + 0.5)."""
    if explicit_budgets is not None:
        budgets = sorted(set(int(b) for b in explicit_budgets))
    else:
        budgets = sorted(set(max(1, int(math.floor(pool_size * float(f) + 0.5))) for f in budget_fractions))
    if min(budgets) <= 0 or max(budgets) > pool_size:
        raise ValueError(f"Resolved budgets {budgets} out of range for pool size {pool_size}")
    return budgets


def fit_package_pca8_densities(features: np.ndarray, source_pos: np.ndarray, pool_pos: np.ndarray) -> dict:
    """Fit source-only PCA-8 diagonal Gaussian densities p_S and p_T once per (trial, condition) package."""
    reduced = PCA(n_components=8, random_state=0).fit(features[source_pos]).transform(features)
    models = {}
    for name, rows in (("source", source_pos), ("pool", pool_pos)):
        model, status = fit(reduced[rows], 1, "diag", 0, 0.01)
        if status != "converged":
            raise RuntimeError(f"{name} PCA-8 density fit status: {status}")
        models[name] = model
    log_s_all = models["source"].score_samples(reduced)
    log_t_all = models["pool"].score_samples(reduced)
    report = dict(
        primary="PCA 8, one diagonal Gaussian, reg_covar 0.01, fitted on all rows",
        source_fit_rows=int(len(source_pos)),
        pool_fit_rows=int(len(pool_pos)),
        pool_fit_ll=float(models["pool"].score(reduced[pool_pos])),
        source_fit_ll=float(models["source"].score(reduced[source_pos])),
    )
    return dict(log_s_all=log_s_all, log_t_all=log_t_all, report=report)


def compute_arm_weights_from_cached_densities(
    pca8_cache: dict,
    source_pos: np.ndarray,
    selected_pos: np.ndarray,
    raw512_scores=None,
    direct_scores=None,
):
    """Assemble Equal, IW, MIS, MIS Split (and optional Raw-512 / Direct Logistic) weights for a selection."""
    rows = np.r_[source_pos, selected_pos]
    log_s = pca8_cache["log_s_all"][rows]
    log_t = pca8_cache["log_t_all"][rows]
    acquired = np.arange(len(rows)) >= len(source_pos)
    n_sel = len(selected_pos)
    mis = mis_weights(log_s, log_t, n_sel).final_weights
    weights = dict(
        equal=np.ones(len(rows), dtype=np.float64),
        iw=source_iw_weights(log_s[: len(source_pos)], log_t[: len(source_pos)], n_sel).final_weights,
        mis=mis,
        mis_split=mis_split_weights(mis, acquired),
    )
    logs = dict(log_source=log_s, log_pool=log_t)
    if raw512_scores is not None:
        log_s_raw, log_t_raw = np.array([raw512_scores[int(r)] for r in rows]).T
        mis_raw = mis_weights(log_s_raw, log_t_raw, n_sel).final_weights
        weights.update(mis_raw512=mis_raw, mis_split_raw512=mis_split_weights(mis_raw, acquired))
        logs.update(log_source_raw512=log_s_raw, log_pool_raw512=log_t_raw)
    if direct_scores is not None:
        log_s_dir, log_t_dir = np.array([direct_scores[int(r)] for r in rows]).T
        mis_dir = mis_weights(log_s_dir, log_t_dir, n_sel).final_weights
        weights.update(mis_direct=mis_dir, mis_split_direct=mis_split_weights(mis_dir, acquired))
        logs.update(log_source_direct=log_s_dir, log_pool_direct=log_t_dir)
    report = dict(
        **pca8_cache["report"],
        variant="raw 512, Ledoit-Wolf, 5-fold cross-fitted" if raw512_scores is not None else None,
        direct_variant="direct logistic ratio, 5-fold cross-fitted, 3-fold inner CV" if direct_scores is not None else None,
    )
    return weights, logs, report


@torch.no_grad()
def _forward_image_batch_logits(model, images: torch.Tensor, device: str) -> tuple[np.ndarray, str]:
    model.eval()
    chunks = []
    for start in range(0, len(images), BATCH):
        batch = image_batch(images[start : start + BATCH]).to(device)
        chunks.append(model(batch).detach().cpu().numpy().astype(np.float32))
    logits = np.concatenate(chunks, axis=0)
    return logits, hashlib.sha256(logits.tobytes()).hexdigest()


@torch.no_grad()
def save_blind_test_inventory_logits(model, test_images: torch.Tensor, test_ids: np.ndarray, device: str, out_path: Path):
    """Forward-only inference on unlabelled official test inventory images (`columns=['img']` only).

    Applies the exact same `image_batch` preprocessing (112x112 bilinear resize + ImageNet normalization)
    used during source training, feature extraction, update training, and `evaluate()`.
    Test labels are NEVER loaded or passed to this function. Writes compressed `.npz` with
    `image_ids`, `logits` (FP32) and returns the SHA-256 digest of the logits array.
    """
    logits, logits_sha = _forward_image_batch_logits(model, test_images, device)
    np.savez_compressed(out_path, image_ids=np.asarray(test_ids, dtype=np.int64), logits=logits)
    return logits_sha


@torch.no_grad()
def recompute_test_inventory_logits_from_checkpoint(
    checkpoint_path: Path,
    test_images: torch.Tensor,
    test_ids: np.ndarray,
    device: str,
    out_path: Path | None = None,
) -> tuple[np.ndarray, str, dict]:
    """Reload a saved final update checkpoint from disk and recompute blind test inventory logits."""
    from scripts.cifar_source_validation.validate_weighted_update import (
        PREPROCESSING_CONFIG,
        load_saved_model_checkpoint,
    )

    model, ckpt_meta = load_saved_model_checkpoint(checkpoint_path, device)
    saved_preproc = ckpt_meta.get("preprocessing")
    if saved_preproc is not None and saved_preproc != PREPROCESSING_CONFIG:
        raise ValueError(
            f"Checkpoint preprocessing {saved_preproc!r} does not match expected {PREPROCESSING_CONFIG!r}"
        )
    logits, logits_sha = _forward_image_batch_logits(model, test_images, device)
    if out_path is not None:
        np.savez_compressed(out_path, image_ids=np.asarray(test_ids, dtype=np.int64), logits=logits)
    return logits, logits_sha, ckpt_meta


def add_common_execution_args(parser: argparse.ArgumentParser) -> None:
    """Attach optional runtime overrides shared across confirmation stage runners."""
    parser.add_argument(
        "--milestones",
        nargs="+",
        type=int,
        default=None,
        help="Optional optimiser step evaluation milestones (defaults to 64 128 256 512)",
    )
    parser.add_argument(
        "--budget-fractions",
        nargs="+",
        type=float,
        default=None,
        help="Optional pool budget fractions (defaults to 0.01 0.05 0.10 0.20 0.40 0.60 0.80 1.00)",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Optional subset of acquisition methods (defaults to all 7 D-20 methods)",
    )


def precompute_selections(
    methods,
    budgets,
    pool_ids: np.ndarray,
    pool_features: np.ndarray,
    pool_probs: np.ndarray,
    source_features: np.ndarray,
    seed: int,
) -> dict[tuple[str, int], np.ndarray]:
    """Compute pool-index selections for all (method, budget) pairs with greedy-prefix caching and 100% canonicalisation."""
    n_pool = len(pool_ids)
    non_full_budgets = [b for b in budgets if b < n_pool]
    max_non_full = max(non_full_budgets) if non_full_budgets else 0
    selections = {}

    for method in methods:
        if max_non_full > 0 and method in select.GREEDY_PREFIX_METHODS:
            full_order = select.select(
                method, pool_features, pool_probs, max_non_full, source_features=source_features, seed=seed
            )
            for b in non_full_budgets:
                selections[(method, b)] = np.asarray(full_order[:b], dtype=np.int64)
        else:
            for b in non_full_budgets:
                selections[(method, b)] = np.asarray(
                    select.select(method, pool_features, pool_probs, b, source_features=source_features, seed=seed),
                    dtype=np.int64,
                )
        if n_pool in budgets:
            # Canonical 100% pool order shared across all selectors
            selections[(method, n_pool)] = np.arange(n_pool, dtype=np.int64)

    return selections


def run_unified_package(
    *,
    train_parquet: Path,
    source_manifest: Path,
    update_manifest: Path,
    checkpoint: Path,
    output: Path,
    trial: int,
    condition: str,
    budget_fractions=DEFAULT_BUDGET_FRACTIONS,
    explicit_budgets=None,
    methods=select.D20_METHODS,
    regimes=REGIMES,
    arms=DEFAULT_ARMS,
    rate: float = FROZEN_LR,
    milestones=STAGE_B_MILESTONES,
    device: str = "cuda",
    resume: bool = True,
    test_parquet: Path | None = None,
    allow_equivalent_rerun: bool = False,
    stop_file: Path = Path.home() / "al_runs/STOP",
    save_final_checkpoint: bool = True,
    saved_selections: dict | None = None,
):
    if stop_requested(stop_file):
        raise StopRequested(f"STOP requested ({stop_file})")

    if condition in STRUCTURAL_TRAINING_EQUIVALENTS and not allow_equivalent_rerun:
        canonical = STRUCTURAL_TRAINING_EQUIVALENTS[condition]
        raise ValueError(
            f"{condition!r} is 100% structurally identical during selection, weighting, and training to "
            f"{canonical!r}. Run {canonical!r} with --test-parquet and score {condition!r} via "
            f"scripts/confirmation/score_official_test.py (or pass --allow-equivalent-rerun to override)."
        )

    rho_value = float(condition.split("_")[-1]) if condition.startswith("input_rho_") else 0.0
    output.mkdir(parents=True, exist_ok=resume)
    package_lock = acquire_package_lock(output)
    try:
        return _run_locked_package(
            train_parquet=train_parquet, source_manifest=source_manifest, update_manifest=update_manifest,
            checkpoint=checkpoint, output=output, trial=trial, condition=condition, rho_value=rho_value,
            budget_fractions=budget_fractions, explicit_budgets=explicit_budgets, methods=methods,
            regimes=regimes, arms=arms, rate=rate, milestones=milestones, device=device, resume=resume,
            test_parquet=test_parquet, stop_file=stop_file, save_final_checkpoint=save_final_checkpoint,
            saved_selections=saved_selections,
        )
    finally:
        release_package_lock(package_lock)


def _run_locked_package(
    *, train_parquet, source_manifest, update_manifest, checkpoint, output, trial, condition, rho_value,
    budget_fractions, explicit_budgets, methods, regimes, arms, rate, milestones, device, resume,
    test_parquet, stop_file, save_final_checkpoint, saved_selections,
):

    # 1. Verify checkpoint and manifests
    config_dir = checkpoint.parents[1]
    config = json.loads((config_dir / "config.json").read_text())
    if sha256(train_parquet) != config["train_parquet_sha256"]:
        raise ValueError("training parquet SHA-256 does not match source checkpoint config")

    with np.load(source_manifest) as manifest:
        source_ids, source_val = manifest["source_train"], manifest["source_validation"]
        test_inventory_ids = manifest["test_inventory"] if "test_inventory" in manifest.files else None
    dev_ids_path = config_dir / "development_ids.npz"
    if dev_ids_path.exists():
        with np.load(dev_ids_path) as manifest:
            if not np.array_equal(source_ids, manifest["source"]):
                raise ValueError("source checkpoint IDs differ from source_manifest")

    pool_ids, evaluation = _load_pool_ids(condition, source_manifest, update_manifest)
    joined = np.concatenate([source_ids, source_val, pool_ids, *evaluation.values()])
    if len(np.unique(joined)) != len(joined) or joined.min() < 0 or joined.max() >= 50000:
        raise ValueError("duplicated, overlapping or non-training IDs (< 50000 required)")

    budgets = resolve_budgets_for_pool(len(pool_ids), budget_fractions, explicit_budgets)

    # 2. Extract features and probabilities ONCE per package
    feature_ids = np.unique(np.r_[source_ids, pool_ids])
    features = extract_features(train_parquet, feature_ids, checkpoint, device)
    source_pos = np.searchsorted(feature_ids, source_ids)
    pool_pos = np.searchsorted(feature_ids, pool_ids)
    source_features = features[source_pos]
    pool_features = features[pool_pos]
    pool_probs = get_probabilities(pool_features, checkpoint)

    # 3. Fit densities ONCE per package (label-free, before LabelOracle)
    pca8_cache = fit_package_pca8_densities(features, source_pos, pool_pos)
    raw512_scores = (
        raw512_crossfit_logs(features, source_pos, pool_pos)
        if {"mis_raw512", "mis_split_raw512"} & set(arms)
        else None
    )
    direct_scores = (
        direct_logistic_crossfit_logs(features, source_pos, pool_pos)
        if {"mis_direct", "mis_split_direct"} & set(arms)
        else None
    )

    # 4. Precompute all (method, budget) selections BEFORE instantiating LabelOracle
    selection_seed = trial + 84000
    if saved_selections is None:
        selections = precompute_selections(
            methods, budgets, pool_ids, pool_features, pool_probs, source_features, seed=selection_seed
        )
    else:
        expected = {(method, budget) for method in methods for budget in budgets}
        if saved_selections.keys() != expected or len(pool_ids) in budgets:
            raise ValueError("saved selections must cover precisely the non-full sweep cells")
        pool_index = {int(image_id): i for i, image_id in enumerate(pool_ids)}
        selections = {}
        for cell, ids in saved_selections.items():
            if len(ids) != cell[1] or len(set(ids)) != cell[1] or not set(ids) <= pool_index.keys():
                raise ValueError(f"invalid saved selection for {cell}")
            selections[cell] = np.array([pool_index[image_id] for image_id in ids], dtype=np.int64)

    # 5. Load training & evaluation images once
    eval_ids_all = np.r_[tuple(evaluation.values())]
    all_needed_ids = np.unique(np.r_[source_ids, pool_ids, eval_ids_all])
    table = pq.read_table(train_parquet, columns=["img"])
    pixels = []
    for cell in table["img"].take(all_needed_ids).to_pylist():
        with Image.open(io.BytesIO(cell["bytes"])) as img:
            pixels.append(np.asarray(img.convert("RGB")))
    image_tensors = torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).contiguous().float() / 255.0
    eval_x = {g: image_tensors[np.searchsorted(all_needed_ids, ids)] for g, ids in evaluation.items()}

    # Optional: load unlabelled test_inventory images (ONLY 'img' column, never labels)
    test_images_tensor = None
    if test_parquet is not None:
        if test_inventory_ids is None:
            raise ValueError("source_manifest does not contain 'test_inventory'")
        if test_inventory_ids.min() < 50000:
            raise ValueError("test_inventory IDs must be >= 50000")
        test_rows = test_inventory_ids - 50000
        test_table = pq.read_table(test_parquet, columns=["img"])
        test_pixels = []
        for cell in test_table["img"].take(test_rows).to_pylist():
            with Image.open(io.BytesIO(cell["bytes"])) as img:
                test_pixels.append(np.asarray(img.convert("RGB")))
        test_images_tensor = torch.from_numpy(np.stack(test_pixels)).permute(0, 3, 1, 2).contiguous().float() / 255.0

    # 6. Write package metadata
    import os
    from scripts.cifar_source_validation.validate_weighted_update import (
        PREPROCESSING_CONFIG,
        git_commit_sha,
    )

    repo_root = Path(__file__).resolve().parents[2]
    metadata = dict(
        stage="D20_Unified_Confirmation",
        trial=trial,
        condition=condition,
        rho=rho_value,
        pool_size=int(len(pool_ids)),
        budgets=budgets,
        methods=list(methods),
        regimes=list(regimes),
        arms=list(arms),
        rate=rate,
        milestones=list(milestones),
        seed=int(trial + 95000),
        selection_seed=int(selection_seed),
        checkpoint_path=str(checkpoint),
        checkpoint_sha256=sha256(checkpoint),
        source_config_sha256=sha256(config_dir / "config.json"),
        parquet_sha256=config["train_parquet_sha256"],
        test_parquet_sha256=sha256(test_parquet) if test_parquet is not None else None,
        test_preprocessing="image_batch_112x112_imagenet_norm" if test_parquet is not None else None,
        preprocessing=dict(PREPROCESSING_CONFIG),
        source_manifest_sha256=sha256(source_manifest),
        update_manifest_sha256=sha256(update_manifest),
        feature_sha256=hashlib.sha256(features.tobytes()).hexdigest(),
        git_commit=git_commit_sha(repo_root),
        code_tree_sha256=code_tree_sha256(repo_root),
        device_identity=device_identity(device),
        save_final_checkpoint=bool(save_final_checkpoint),
        runner_sha256=sha256(Path(__file__)),
        trainer_sha256=sha256(repo_root / "scripts/cifar_source_validation/validate_weighted_update.py"),
        training_config=dict(
            architecture="resnet18",
            precision="FP32",
            tf32=False,
            deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
            cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
            cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            optimizer="SGD",
            rate=float(rate),
            momentum=0.9,
            weight_decay=0.0005,
            batch_size=int(BATCH),
            milestones=[int(m) for m in milestones],
            schedule="constant",
            bn_running_stats_frozen=True,
            bn_affine_trainable=True,
        ),
        device=device,
        precision="FP32",
        tf32=False,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        target_score=_target_score_description(condition),
    )
    if saved_selections is not None:
        metadata["cpu_threads"] = torch.get_num_threads()
    write_json_atomic(output / "metadata.json", metadata)
    with (output / "invocations.jsonl").open("a") as stream:
        stream.write(json.dumps(metadata) + "\n")

    initial_model = load_checkpoint(checkpoint, device)
    package_summary = []
    n_pool = len(pool_ids)

    def execute_cell(method_label: str, budget: int, sel_idx: np.ndarray, base_folder: Path):
        selected_ids = pool_ids[sel_idx]
        selected_pos = np.searchsorted(feature_ids, selected_ids)
        weights, densities, density_report = compute_arm_weights_from_cached_densities(
            pca8_cache, source_pos, selected_pos, raw512_scores, direct_scores
        )
        update_ids = np.r_[source_ids, selected_ids]
        acquired = np.arange(len(update_ids)) >= len(source_ids)
        for arm in arms:
            if arm in FIXED_SHARE_ARMS:
                weights[arm] = fixed_share_weights(acquired, FIXED_SHARE_ARMS[arm])
        base_folder.mkdir(parents=True, exist_ok=True)

        # Save weight ledger & density report once per (method, budget)
        ledger = [
            dict(
                image_id=int(image_id),
                group="acquired" if acquired[i] else "source",
                **{name: float(values[i]) for name, values in densities.items()},
                **{arm: float(values[i]) for arm, values in weights.items()},
            )
            for i, image_id in enumerate(update_ids)
        ]
        write_csv(base_folder / "weight_ledger.csv", ledger)
        (base_folder / "density.json").write_text(json.dumps(density_report, indent=2) + "\n")

        # Controlled label release via LabelOracle scoped strictly to this budget
        oracle = LabelOracle(
            train_parquet,
            "coarse_label",
            pool_ids,
            budget,
            source_ids,
            eval_ids_all,
            posterior_swap=(condition == "posterior_swap"),
        )
        source_labels = oracle.release(source_ids, "source")
        purchased_labels = oracle.release(selected_ids, "purchased")
        eval_labels_dict = {g: oracle.release(ids, "development evaluation") for g, ids in evaluation.items()}
        swapped_seen_mask = (
            oracle.is_posterior_swapped(evaluation["seen"], "development evaluation")
            if condition in ("posterior_swap", "posterior_control")
            else None
        )
        (base_folder / "label_access.json").write_text(json.dumps(oracle.counts(), indent=2) + "\n")

        classes = np.unique(source_labels)
        eval_y = {
            g: torch.tensor(np.searchsorted(classes, eval_labels_dict[g]), dtype=torch.long) for g in evaluation
        }
        purchased_mapped = np.searchsorted(classes, purchased_labels)
        changed_acq = (
            int(oracle.is_posterior_swapped(selected_ids, "purchased").sum())
            if condition in ("posterior_swap", "posterior_control")
            else None
        )
        selection_meta = dict(
            method=method_label,
            family=select.FAMILY_OF.get(method_label, "shared"),
            budget=budget,
            pool_size=n_pool,
            budget_fraction=round(budget / n_pool, 6),
            trial=trial,
            condition=condition,
            selected_ids=[int(x) for x in selected_ids],
            acquired_class_counts=[int((purchased_mapped == c).sum()) for c in range(len(classes))],
            acquired_class_coverage=int(len(np.unique(purchased_mapped))),
            changed_acquired_count=changed_acq,
        )
        (base_folder / "selection.json").write_text(json.dumps(selection_meta, indent=2) + "\n")

        regime_runs = {}
        if "source_plus_acquired" in regimes:
            upd_labels = torch.tensor(
                np.searchsorted(classes, np.r_[source_labels, purchased_labels]), dtype=torch.long
            )
            upd_images = image_tensors[np.searchsorted(all_needed_ids, update_ids)]
            regime_runs["source_plus_acquired"] = (upd_images, upd_labels, acquired, weights)
        if "acquired_only" in regimes:
            only_w = acquired_only_weights(densities["log_source"][acquired], densities["log_pool"][acquired])
            if raw512_scores is not None:
                raw_only = acquired_only_weights(
                    densities["log_source_raw512"][acquired], densities["log_pool_raw512"][acquired]
                )
                only_w.update(mis_raw512=raw_only["mis"], mis_split_raw512=raw_only["mis_split"])
            if direct_scores is not None:
                dir_only = acquired_only_weights(
                    densities["log_source_direct"][acquired], densities["log_pool_direct"][acquired]
                )
                only_w.update(mis_direct=dir_only["mis"], mis_split_direct=dir_only["mis_split"])
            acq_labels = torch.tensor(purchased_mapped, dtype=torch.long)
            acq_images = image_tensors[np.searchsorted(all_needed_ids, selected_ids)]
            regime_runs["acquired_only"] = (acq_images, acq_labels, np.ones(len(selected_ids), dtype=bool), only_w)

        cell_results = {}
        for regime, (x_ten, y_ten, is_acq, reg_weights) in regime_runs.items():
            for arm in arms:
                if regime == "acquired_only" and arm != "equal":
                    continue
                traj_dir = base_folder / regime / f"{arm}_lr_{rate:g}"
                complete_file = traj_dir / "complete.json"
                failure_file = traj_dir / "failure.json"
                test_logits_file = traj_dir / f"test_inventory_logits_step_{max(milestones):04}.npz"

                finished = trajectory_is_complete(traj_dir, test_images_tensor is not None, milestones)
                if resume and (finished or failure_file.exists()):
                    status_str = "complete" if finished else "failed"
                    print(
                        f"SKIP ({status_str}): {method_label} B={budget} {regime}/{arm}",
                        flush=True,
                    )
                    last_eval = {}
                    eval_file = traj_dir / "evaluations.jsonl"
                    if eval_file.exists():
                        with eval_file.open() as f:
                            for line in f:
                                if line.strip():
                                    last_eval = json.loads(line)
                    complete_info = json.loads(complete_file.read_text()) if finished else {}
                    cell_results[(regime, arm)] = dict(
                        status=status_str,
                        traj_dir=str(traj_dir.relative_to(output)),
                        target_accuracy=last_eval.get("target_accuracy"),
                        target_loss=last_eval.get("target_loss"),
                        final_checkpoint=complete_info.get("final_checkpoint"),
                        final_checkpoint_sha256=complete_info.get("final_checkpoint_sha256"),
                        test_inventory_logits_sha256=complete_info.get("test_inventory_logits_sha256"),
                    )
                    continue

                if traj_dir.exists():
                    shutil.rmtree(traj_dir)

                extra_complete = dict(
                    method=method_label,
                    family=select.FAMILY_OF.get(method_label, "shared"),
                    budget=budget,
                    pool_size=n_pool,
                    trial=trial,
                    condition=condition,
                    regime=regime,
                    arm=arm,
                    acquired_class_counts=selection_meta["acquired_class_counts"],
                    acquired_class_coverage=selection_meta["acquired_class_coverage"],
                    changed_acquired_count=changed_acq,
                )
                extra_checkpoint_meta = dict(
                    source_checkpoint_path=str(checkpoint),
                    source_checkpoint_sha256=metadata["checkpoint_sha256"],
                    source_config_sha256=metadata["source_config_sha256"],
                    train_parquet_sha256=metadata["parquet_sha256"],
                    test_parquet_sha256=metadata["test_parquet_sha256"],
                    source_manifest_sha256=metadata["source_manifest_sha256"],
                    update_manifest_sha256=metadata["update_manifest_sha256"],
                    feature_sha256=metadata["feature_sha256"],
                    selection_seed=int(selection_seed),
                    selected_ids_sha256=hashlib.sha256(
                        np.asarray(selected_ids, dtype=np.int64).tobytes()
                    ).hexdigest(),
                    runner_sha256=metadata["runner_sha256"],
                    trainer_sha256=metadata["trainer_sha256"],
                    device=device,
                    device_identity=metadata["device_identity"],
                    code_tree_sha256=metadata["code_tree_sha256"],
                    method=method_label,
                    budget=int(budget),
                    regime=regime,
                    arm=arm,
                )

                def _finalise(final_model, traj_out, _file=test_logits_file):
                    """Runs after training and before complete.json: preprocessing guard, then test logits."""
                    last = max(milestones)
                    extra = {}
                    # Guard: the test-inference routine must reproduce the held-out evaluation logits
                    # of the same model on the same images. No test label is involved.
                    guard_logits, _ = _forward_image_batch_logits(final_model, eval_x["seen"], device)
                    with np.load(traj_out / f"seen_step_{last:04}.npz") as saved:
                        guard_diff = float(np.abs(guard_logits.astype(np.float64) - saved["logits"].astype(np.float64)).max())
                    extra["inference_guard_max_abs_diff"] = guard_diff
                    if not guard_diff <= INFERENCE_GUARD_TOLERANCE:
                        raise InferenceGuardError(
                            f"test-inference routine disagrees with evaluate() on held-out images (max abs diff {guard_diff:.3e})"
                        )
                    if test_images_tensor is not None:
                        logits, logits_sha = _forward_image_batch_logits(final_model, test_images_tensor, device)
                        if not np.isfinite(logits).all():
                            raise RuntimeError("nonfinite test inventory logits")
                        tmp_file = _file.with_name(f".{_file.name}.tmp.npz")
                        np.savez_compressed(tmp_file, image_ids=np.asarray(test_inventory_ids, dtype=np.int64), logits=logits)
                        tmp_file.replace(_file)
                        extra.update(
                            test_inventory_logits=_file.name,
                            test_inventory_logits_sha256=logits_sha,
                            test_preprocessing="image_batch_112x112_imagenet_norm",
                            test_predicted_class_counts=[int(v) for v in np.bincount(logits.argmax(1), minlength=logits.shape[1])],
                        )
                    return extra

                def _run_and_optionally_score_test():
                    trajectory(
                        initial_model,
                        x_ten,
                        y_ten,
                        is_acq,
                        reg_weights[arm],
                        eval_x,
                        eval_y,
                        device,
                        traj_dir,
                        rate=rate,
                        milestones=list(milestones),
                        seed=trial + 95000,
                        rho=rho_value,
                        stop_file=stop_file,
                        condition=condition,
                        trial=trial,
                        swapped_seen_mask=swapped_seen_mask,
                        extra_complete=extra_complete,
                        extra_checkpoint_meta=extra_checkpoint_meta,
                        before_complete=_finalise,
                        save_final_checkpoint=save_final_checkpoint,
                    )

                try:
                    _run_and_optionally_score_test()
                    last_eval = {}
                    with (traj_dir / "evaluations.jsonl").open() as f:
                        for line in f:
                            if line.strip():
                                last_eval = json.loads(line)
                    complete_info = json.loads(complete_file.read_text())
                    cell_results[(regime, arm)] = dict(
                        status="complete",
                        traj_dir=str(traj_dir.relative_to(output)),
                        target_accuracy=last_eval.get("target_accuracy"),
                        target_loss=last_eval.get("target_loss"),
                        final_checkpoint=complete_info.get("final_checkpoint"),
                        final_checkpoint_sha256=complete_info.get("final_checkpoint_sha256"),
                        test_inventory_logits_sha256=complete_info.get("test_inventory_logits_sha256"),
                    )
                except (StopRequested, KeyboardInterrupt):
                    # Yielding the GPU is not a failure: drop the partial folder so it is rerun.
                    shutil.rmtree(traj_dir, ignore_errors=True)
                    raise
                except Exception as e:
                    if stop_requested(stop_file):
                        shutil.rmtree(traj_dir, ignore_errors=True)
                        raise StopRequested(f"stopped during {traj_dir}") from e
                    traj_dir.mkdir(parents=True, exist_ok=True)
                    import traceback
                    write_json_atomic(failure_file, dict(error=str(e), traceback=traceback.format_exc()))
                    cell_results[(regime, arm)] = dict(
                        status="failed",
                        traj_dir=str(traj_dir.relative_to(output)),
                        error=str(e),
                    )
                    print(f"FAILED {traj_dir}: {e}", flush=True)
                    if isinstance(e, InferenceGuardError):
                        raise
        return cell_results

    # 7. Execute all non-100% budgets per method
    for method in methods:
        for budget in budgets:
            if budget == n_pool:
                continue
            base_folder = output / method / f"acquired_{budget:04}"
            res = execute_cell(method, budget, selections[(method, budget)], base_folder)
            for (regime, arm), info in res.items():
                package_summary.append(dict(method=method, budget=budget, regime=regime, arm=arm, **info))

    # 8. Execute 100% budget (B == n_pool) ONCE in canonical pool order and link for all methods
    if n_pool in budgets:
        shared_folder = output / "shared_full_pool" / f"acquired_{n_pool:04}"
        shared_res = execute_cell("shared_full_pool", n_pool, np.arange(n_pool, dtype=np.int64), shared_folder)
        for method in methods:
            method_folder = output / method / f"acquired_{n_pool:04}"
            for (regime, arm), info in shared_res.items():
                ref_dir = method_folder / regime / f"{arm}_lr_{rate:g}"
                ref_dir.mkdir(parents=True, exist_ok=True)
                pointer = dict(
                    canonical_full_pool=True,
                    method=method,
                    budget=n_pool,
                    regime=regime,
                    arm=arm,
                    shared_trajectory_dir=info["traj_dir"],
                    status=info["status"],
                    target_accuracy=info.get("target_accuracy"),
                    target_loss=info.get("target_loss"),
                    final_checkpoint=info.get("final_checkpoint"),
                    final_checkpoint_sha256=info.get("final_checkpoint_sha256"),
                    test_inventory_logits_sha256=info.get("test_inventory_logits_sha256"),
                )
                (ref_dir / "shared_reference.json").write_text(json.dumps(pointer, indent=2) + "\n")
                package_summary.append(dict(method=method, budget=n_pool, regime=regime, arm=arm, **info))

    write_json_atomic(output / "package_summary.json", package_summary)
    print(f"Unified package complete: {output} ({len(package_summary)} records)", flush=True)
    return package_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_parquet", type=Path)
    parser.add_argument("source_manifest", type=Path)
    parser.add_argument("update_manifest", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--condition", choices=CONDITIONS_ALL, required=True)
    parser.add_argument("--budget-fractions", nargs="+", type=float, default=list(DEFAULT_BUDGET_FRACTIONS))
    parser.add_argument("--budgets", nargs="+", type=int, default=None, help="Explicit integer budgets (overrides --budget-fractions)")
    parser.add_argument("--methods", nargs="+", type=str, default=list(select.D20_METHODS))
    parser.add_argument("--regimes", nargs="+", choices=REGIMES, default=list(REGIMES))
    parser.add_argument("--arms", nargs="+", choices=ARMS_ALL, default=list(DEFAULT_ARMS))
    parser.add_argument("--rate", type=float, default=FROZEN_LR)
    parser.add_argument("--steps", nargs="+", type=int, default=list(STAGE_B_MILESTONES))
    parser.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--test-parquet", type=Path, default=None)
    parser.add_argument("--allow-equivalent-rerun", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    configure_determinism(args.device)

    run_unified_package(
        train_parquet=args.train_parquet,
        source_manifest=args.source_manifest,
        update_manifest=args.update_manifest,
        checkpoint=args.checkpoint,
        output=args.output,
        trial=args.trial,
        condition=args.condition,
        budget_fractions=args.budget_fractions,
        explicit_budgets=args.budgets,
        methods=args.methods,
        regimes=args.regimes,
        arms=args.arms,
        rate=args.rate,
        milestones=args.steps,
        device=args.device,
        resume=args.resume,
        test_parquet=args.test_parquet,
        allow_equivalent_rerun=args.allow_equivalent_rerun,
    )


if __name__ == "__main__":
    main()
