"""Unified experiment package orchestration, locking, and resumable trajectory dispatch."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src import select
from src.audit import DEFAULT_BUDGET_FRACTIONS, resolve_budgets_for_pool
from src.data import (
    AO,
    BATCH,
    PREPROCESSING_CONFIG,
    ROOT,
    SPA,
    STRUCTURAL_TRAINING_EQUIVALENTS,
    TRAIN_SPLIT_SIZE,
    LabelOracle,
    git_commit_sha,
    load_images,
    load_pool_ids,
    read_json_dict,
    selected_ids_hash,
    sha256,
    write_csv,
    write_json_atomic,
)
from src.train import (
    FROZEN_LR,
    INFERENCE_GUARD_TOLERANCE,
    MILESTONES,
    InferenceGuardError,
    StopRequested,
    device_identity,
    extract_features,
    forward_logits,
    get_probabilities,
    load_checkpoint,
    stop_requested,
    trajectory,
)
from src.weights import FIXED_SHARE_ARMS, compute_arm_weights, fit_pca8_densities, fixed_share_weights

DEFAULT_ARMS = ("equal", "iw", "mis", "mis_split")
REGIMES = (SPA, AO)


class PackageLocked(RuntimeError):
    """Another live process holds this package directory lock."""


@dataclass(frozen=True)
class PackageInputs:
    """Verified label-free data, source checkpoint metadata, densities, and cached pool selections."""

    config: dict[str, Any]
    config_dir: Path
    source_ids: np.ndarray
    pool_ids: np.ndarray
    evaluation: dict[str, np.ndarray]
    eval_ids_all: np.ndarray
    test_inventory_ids: np.ndarray | None
    test_images_tensor: torch.Tensor | None
    budgets: list[int]
    feature_ids: np.ndarray
    features: np.ndarray
    source_pos: np.ndarray
    pca8_cache: dict[str, Any]
    selection_seed: int
    selections: dict[tuple[str, int], np.ndarray]
    all_needed_ids: np.ndarray
    image_tensors: torch.Tensor
    eval_x: dict[str, torch.Tensor]


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def acquire_package_lock(output: Path) -> Path:
    """Take an exclusive file lock (`O_EXCL`) for one `(trial, condition)` package directory."""
    lock = output / ".package.lock"
    me = {"host": socket.gethostname(), "pid": os.getpid()}
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                owner = read_json_dict(lock)
            except (OSError, json.JSONDecodeError, TypeError):
                owner = {}
            if owner.get("host") == me["host"] and isinstance(owner.get("pid"), int) and not _pid_alive(owner["pid"]):
                stale = lock.with_name(f".package.lock.stale.{owner['pid']}.{os.getpid()}")
                try:
                    lock.rename(stale)
                    stale.unlink()
                except OSError:
                    pass
                continue
            raise PackageLocked(f"{output} is locked by {owner}") from None
        with os.fdopen(fd, "w") as stream:
            stream.write(json.dumps(me))
        return lock
    raise PackageLocked(f"could not acquire lock for {output}")


def release_package_lock(lock: Path) -> None:
    try:
        owner = read_json_dict(lock)
        if owner.get("pid") == os.getpid():
            lock.unlink()
    except (OSError, json.JSONDecodeError, TypeError):
        pass


def code_tree_sha256(root: Path | None = None) -> str:
    """Deterministic SHA-256 across all `.py` files under `src/` and `scripts/`."""
    base = root or ROOT
    digest = hashlib.sha256()
    for path in sorted([*base.glob("src/**/*.py"), *base.glob("scripts/**/*.py")]):
        digest.update(str(path.relative_to(base)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def trajectory_is_complete(traj_dir: Path, needs_test_logits: bool, milestones: Sequence[int]) -> bool:
    complete_file = traj_dir / "complete.json"
    if not complete_file.exists():
        return False
    try:
        info = read_json_dict(complete_file)
    except (json.JSONDecodeError, TypeError):
        return False
    last = max(milestones)
    needed = [traj_dir / "evaluations.jsonl", traj_dir / f"seen_step_{last:04}.npz", traj_dir / f"unseen_step_{last:04}.npz"]
    if needs_test_logits:
        needed.append(traj_dir / f"test_inventory_logits_step_{last:04}.npz")
        if not info.get("test_inventory_logits_sha256"):
            return False
    return all(f.exists() for f in needed)


def precompute_selections(
    methods: Sequence[str],
    budgets: Sequence[int],
    pool_ids: np.ndarray,
    pool_features: np.ndarray,
    pool_probs: np.ndarray,
    source_features: np.ndarray,
    seed: int,
) -> dict[tuple[str, int], np.ndarray]:
    """Compute label-free pool selections with greedy-prefix reuse and shared full-pool order."""
    n_pool = len(pool_ids)
    non_full = [b for b in budgets if b < n_pool]
    max_non_full = max(non_full) if non_full else 0
    selections: dict[tuple[str, int], np.ndarray] = {}
    for method in methods:
        if max_non_full > 0 and method in select.GREEDY_PREFIX_METHODS:
            full_order = select.select(
                method, pool_features, pool_probs, max_non_full, source_features=source_features, seed=seed
            )
            for b in non_full:
                selections[(method, b)] = np.asarray(full_order[:b], dtype=np.int64)
        else:
            for b in non_full:
                selections[(method, b)] = np.asarray(
                    select.select(method, pool_features, pool_probs, b, source_features=source_features, seed=seed),
                    dtype=np.int64,
                )
        if n_pool in budgets:
            selections[(method, n_pool)] = np.arange(n_pool, dtype=np.int64)
    return selections


def load_package_inputs(
    *,
    train_parquet: Path,
    source_manifest: Path,
    update_manifest: Path,
    checkpoint: Path,
    condition: str,
    trial: int,
    budget_fractions: Sequence[float],
    explicit_budgets: Sequence[int] | None,
    methods: Sequence[str],
    device: str,
    test_parquet: Path | None,
    saved_selections: Mapping[tuple[str, int], Sequence[int]] | None,
) -> PackageInputs:
    """Validate manifests/checkpoint and extract label-free features, PCA-8 densities, and selections."""
    config_dir = checkpoint.parent if (checkpoint.parent / "config.json").is_file() else checkpoint.parents[1]
    config = read_json_dict(config_dir / "config.json")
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

    pool_ids, evaluation = load_pool_ids(condition, source_manifest, update_manifest)
    joined = np.concatenate([source_ids, source_val, pool_ids, *evaluation.values()])
    if len(np.unique(joined)) != len(joined) or joined.min() < 0 or joined.max() >= TRAIN_SPLIT_SIZE:
        raise ValueError(f"duplicated, overlapping or non-training IDs (< {TRAIN_SPLIT_SIZE} required)")

    budgets = resolve_budgets_for_pool(len(pool_ids), budget_fractions, explicit_budgets)
    feature_ids = np.unique(np.r_[source_ids, pool_ids])
    features = extract_features(train_parquet, feature_ids, checkpoint, device)
    source_pos = np.searchsorted(feature_ids, source_ids)
    pool_pos = np.searchsorted(feature_ids, pool_ids)
    pca8_cache = fit_pca8_densities(features, source_pos, pool_pos)

    selection_seed = trial + 84000
    if saved_selections is None:
        pool_probs = get_probabilities(features[pool_pos], checkpoint)
        selections = precompute_selections(
            methods, budgets, pool_ids, features[pool_pos], pool_probs, features[source_pos], seed=selection_seed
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
            selections[cell] = np.array([pool_index[int(image_id)] for image_id in ids], dtype=np.int64)

    eval_ids_all = np.r_[tuple(evaluation.values())]
    all_needed_ids = np.unique(np.r_[source_ids, pool_ids, eval_ids_all])
    image_tensors = load_images(train_parquet, all_needed_ids)
    eval_x = {g: image_tensors[np.searchsorted(all_needed_ids, ids)] for g, ids in evaluation.items()}

    test_images_tensor = None
    if test_parquet is not None:
        if test_inventory_ids is None or test_inventory_ids.min() < TRAIN_SPLIT_SIZE:
            raise ValueError(f"source_manifest must provide test_inventory IDs >= {TRAIN_SPLIT_SIZE}")
        test_images_tensor = load_images(test_parquet, test_inventory_ids - TRAIN_SPLIT_SIZE)

    return PackageInputs(
        config=config,
        config_dir=config_dir,
        source_ids=source_ids,
        pool_ids=pool_ids,
        evaluation=evaluation,
        eval_ids_all=eval_ids_all,
        test_inventory_ids=test_inventory_ids,
        test_images_tensor=test_images_tensor,
        budgets=budgets,
        feature_ids=feature_ids,
        features=features,
        source_pos=source_pos,
        pca8_cache=pca8_cache,
        selection_seed=selection_seed,
        selections=selections,
        all_needed_ids=all_needed_ids,
        image_tensors=image_tensors,
        eval_x=eval_x,
    )


def _last_eval_record(eval_file: Path) -> dict[str, Any]:
    if not eval_file.exists():
        return {}
    last: dict[str, Any] = {}
    for line in eval_file.read_text().splitlines():
        if line.strip():
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                last = parsed
    return last


def _run_trajectory_cell(
    *,
    method_label: str,
    budget: int,
    sel_idx: np.ndarray,
    base_folder: Path,
    pkg: PackageInputs,
    initial_model: torch.nn.Module,
    metadata: Mapping[str, Any],
    train_parquet: Path,
    checkpoint: Path,
    output: Path,
    trial: int,
    condition: str,
    rho_value: float,
    regimes: Sequence[str],
    arms: Sequence[str],
    rate: float,
    milestones: Sequence[int],
    device: str,
    resume: bool,
    stop_file: Path | None,
    save_final_checkpoint: bool,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Write cell ledger/oracle/selection metadata and run requested `(regime, arm)` trajectories."""
    source_ids = pkg.source_ids
    pool_ids = pkg.pool_ids
    n_pool = len(pool_ids)
    selected_ids = pool_ids[sel_idx]
    selected_pos = np.searchsorted(pkg.feature_ids, selected_ids)
    weights, densities, density_report = compute_arm_weights(pkg.pca8_cache, pkg.source_pos, selected_pos)
    update_ids = np.r_[source_ids, selected_ids]
    acquired = np.arange(len(update_ids)) >= len(source_ids)
    for arm in arms:
        if arm in FIXED_SHARE_ARMS:
            weights[arm] = fixed_share_weights(acquired, FIXED_SHARE_ARMS[arm])
    base_folder.mkdir(parents=True, exist_ok=True)

    ledger = [
        {
            "image_id": int(image_id),
            "group": "acquired" if acquired[i] else "source",
            **{name: float(values[i]) for name, values in densities.items()},
            **{arm: float(values[i]) for arm, values in weights.items()},
        }
        for i, image_id in enumerate(update_ids)
    ]
    write_csv(base_folder / "weight_ledger.csv", ledger)
    (base_folder / "density.json").write_text(json.dumps(density_report, indent=2) + "\n")

    oracle = LabelOracle(
        train_parquet,
        "coarse_label",
        pool_ids,
        budget,
        source_ids,
        pkg.eval_ids_all,
        posterior_swap=(condition == "posterior_swap"),
    )
    source_labels = oracle.release(source_ids, "source")
    purchased_labels = oracle.release(selected_ids, "purchased")
    eval_labels_dict = {g: oracle.release(ids, "development evaluation") for g, ids in pkg.evaluation.items()}
    swapped_seen_mask = (
        oracle.is_posterior_swapped(pkg.evaluation["seen"], "development evaluation")
        if condition in ("posterior_swap", "posterior_control")
        else None
    )
    (base_folder / "label_access.json").write_text(json.dumps(oracle.counts(), indent=2) + "\n")

    classes = np.unique(source_labels)
    eval_y = {g: torch.tensor(np.searchsorted(classes, eval_labels_dict[g]), dtype=torch.long) for g in pkg.evaluation}
    purchased_mapped = np.searchsorted(classes, purchased_labels)
    changed_acq = (
        int(oracle.is_posterior_swapped(selected_ids, "purchased").sum())
        if condition in ("posterior_swap", "posterior_control")
        else None
    )
    selection_meta = {
        "method": method_label,
        "family": select.FAMILY_OF.get(method_label, "shared"),
        "budget": budget,
        "pool_size": n_pool,
        "budget_fraction": round(budget / n_pool, 6),
        "trial": trial,
        "condition": condition,
        "selected_ids": [int(x) for x in selected_ids],
        "acquired_class_counts": [int((purchased_mapped == c).sum()) for c in range(len(classes))],
        "acquired_class_coverage": len(np.unique(purchased_mapped)),
        "changed_acquired_count": changed_acq,
    }
    (base_folder / "selection.json").write_text(json.dumps(selection_meta, indent=2) + "\n")

    all_needed_ids, image_tensors = pkg.all_needed_ids, pkg.image_tensors
    regime_runs: dict[str, tuple[torch.Tensor, torch.Tensor, np.ndarray, dict[str, np.ndarray]]] = {}
    if SPA in regimes:
        upd_labels = torch.tensor(np.searchsorted(classes, np.r_[source_labels, purchased_labels]), dtype=torch.long)
        regime_runs[SPA] = (image_tensors[np.searchsorted(all_needed_ids, update_ids)], upd_labels, acquired, weights)
    if AO in regimes:
        acq_labels = torch.tensor(purchased_mapped, dtype=torch.long)
        only_w = {"equal": np.ones(len(selected_ids), dtype=np.float64)}
        regime_runs[AO] = (
            image_tensors[np.searchsorted(all_needed_ids, selected_ids)],
            acq_labels,
            np.ones(len(selected_ids), dtype=bool),
            only_w,
        )

    test_images_tensor = pkg.test_images_tensor
    test_inventory_ids = pkg.test_inventory_ids
    cell_results: dict[tuple[str, str], dict[str, Any]] = {}
    for regime, (x_ten, y_ten, is_acq, reg_weights) in regime_runs.items():
        for arm in arms:
            if regime == AO and arm != "equal":
                continue
            traj_dir = base_folder / regime / f"{arm}_lr_{rate:g}"
            complete_file = traj_dir / "complete.json"
            failure_file = traj_dir / "failure.json"
            test_logits_file = traj_dir / f"test_inventory_logits_step_{max(milestones):04}.npz"

            finished = trajectory_is_complete(traj_dir, test_images_tensor is not None, milestones)
            if resume and (finished or failure_file.exists()):
                status_str = "complete" if finished else "failed"
                print(f"SKIP ({status_str}): {method_label} B={budget} {regime}/{arm}", flush=True)
                last_eval = _last_eval_record(traj_dir / "evaluations.jsonl")
                complete_info = read_json_dict(complete_file) if finished else {}
                cell_results[(regime, arm)] = {
                    "status": status_str,
                    "traj_dir": str(traj_dir.relative_to(output)),
                    "target_accuracy": last_eval.get("target_accuracy"),
                    "target_loss": last_eval.get("target_loss"),
                    "final_checkpoint": complete_info.get("final_checkpoint"),
                    "final_checkpoint_sha256": complete_info.get("final_checkpoint_sha256"),
                    "test_inventory_logits_sha256": complete_info.get("test_inventory_logits_sha256"),
                }
                continue

            if traj_dir.exists():
                shutil.rmtree(traj_dir)

            extra_complete = {
                "method": method_label,
                "family": select.FAMILY_OF.get(method_label, "shared"),
                "budget": budget,
                "pool_size": n_pool,
                "trial": trial,
                "condition": condition,
                "regime": regime,
                "arm": arm,
                "acquired_class_counts": selection_meta["acquired_class_counts"],
                "acquired_class_coverage": selection_meta["acquired_class_coverage"],
                "changed_acquired_count": changed_acq,
            }
            extra_ckpt_meta = {
                "source_checkpoint_path": str(checkpoint),
                "source_checkpoint_sha256": metadata["checkpoint_sha256"],
                "source_config_sha256": metadata["source_config_sha256"],
                "train_parquet_sha256": metadata["parquet_sha256"],
                "test_parquet_sha256": metadata["test_parquet_sha256"],
                "source_manifest_sha256": metadata["source_manifest_sha256"],
                "update_manifest_sha256": metadata["update_manifest_sha256"],
                "feature_sha256": metadata["feature_sha256"],
                "selection_seed": pkg.selection_seed,
                "selected_ids_sha256": selected_ids_hash(selected_ids),
                "runner_sha256": metadata["runner_sha256"],
                "device": device,
                "device_identity": metadata["device_identity"],
                "code_tree_sha256": metadata["code_tree_sha256"],
                "method": method_label,
                "budget": budget,
                "regime": regime,
                "arm": arm,
            }

            def _finalise(
                final_model: torch.nn.Module,
                traj_out: Path,
                _file: Path = test_logits_file,
                _seen_x: torch.Tensor = pkg.eval_x["seen"],
                _dev: str = device,
                _test_imgs: torch.Tensor | None = test_images_tensor,
                _test_ids: np.ndarray | None = test_inventory_ids,
                _last: int = max(milestones),
            ) -> dict[str, Any]:
                extra: dict[str, Any] = {}
                guard_logits, _ = forward_logits(final_model, _seen_x, _dev)
                with np.load(traj_out / f"seen_step_{_last:04}.npz") as saved:
                    guard_diff = float(np.abs(guard_logits.astype(np.float64) - saved["logits"].astype(np.float64)).max())
                extra["inference_guard_max_abs_diff"] = guard_diff
                if not guard_diff <= INFERENCE_GUARD_TOLERANCE:
                    raise InferenceGuardError(
                        f"test-inference routine disagrees with evaluate() (max abs diff {guard_diff:.3e})"
                    )
                if _test_imgs is not None and _test_ids is not None:
                    logits, logits_sha = forward_logits(final_model, _test_imgs, _dev)
                    if not np.isfinite(logits).all():
                        raise RuntimeError("nonfinite test inventory logits")
                    tmp_file = _file.with_name(f".{_file.name}.tmp.npz")
                    np.savez_compressed(tmp_file, image_ids=np.asarray(_test_ids, dtype=np.int64), logits=logits)
                    tmp_file.replace(_file)
                    extra.update(
                        test_inventory_logits=_file.name,
                        test_inventory_logits_sha256=logits_sha,
                        test_preprocessing="image_batch_112x112_imagenet_norm",
                        test_predicted_class_counts=[int(v) for v in np.bincount(logits.argmax(1), minlength=logits.shape[1])],
                    )
                return extra

            try:
                trajectory(
                    initial_model,
                    x_ten,
                    y_ten,
                    is_acq,
                    reg_weights[arm],
                    pkg.eval_x,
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
                    extra_checkpoint_meta=extra_ckpt_meta,
                    before_complete=_finalise,
                    save_final_checkpoint=save_final_checkpoint,
                )
                last_eval = _last_eval_record(traj_dir / "evaluations.jsonl")
                complete_info = read_json_dict(complete_file)
                cell_results[(regime, arm)] = {
                    "status": "complete",
                    "traj_dir": str(traj_dir.relative_to(output)),
                    "target_accuracy": last_eval.get("target_accuracy"),
                    "target_loss": last_eval.get("target_loss"),
                    "final_checkpoint": complete_info.get("final_checkpoint"),
                    "final_checkpoint_sha256": complete_info.get("final_checkpoint_sha256"),
                    "test_inventory_logits_sha256": complete_info.get("test_inventory_logits_sha256"),
                }
            except (StopRequested, KeyboardInterrupt):
                shutil.rmtree(traj_dir, ignore_errors=True)
                raise
            except Exception as exc:
                if stop_requested(stop_file):
                    shutil.rmtree(traj_dir, ignore_errors=True)
                    raise StopRequested(f"stopped during {traj_dir}") from exc
                traj_dir.mkdir(parents=True, exist_ok=True)
                write_json_atomic(failure_file, {"error": str(exc), "traceback": traceback.format_exc()})
                cell_results[(regime, arm)] = {
                    "status": "failed",
                    "traj_dir": str(traj_dir.relative_to(output)),
                    "error": str(exc),
                }
                print(f"FAILED {traj_dir}: {exc}", flush=True)
                if isinstance(exc, InferenceGuardError):
                    raise
    return cell_results


def run_unified_package(
    *,
    train_parquet: Path,
    source_manifest: Path,
    update_manifest: Path,
    checkpoint: Path,
    output: Path,
    trial: int,
    condition: str,
    budget_fractions: Sequence[float] = DEFAULT_BUDGET_FRACTIONS,
    explicit_budgets: Sequence[int] | None = None,
    methods: Sequence[str] = select.METHODS,
    regimes: Sequence[str] = REGIMES,
    arms: Sequence[str] = DEFAULT_ARMS,
    rate: float = FROZEN_LR,
    milestones: Sequence[int] = MILESTONES,
    device: str = "cuda",
    resume: bool = True,
    test_parquet: Path | None = None,
    allow_equivalent_rerun: bool = False,
    stop_file: Path | None = None,
    save_final_checkpoint: bool = True,
    saved_selections: Mapping[tuple[str, int], Sequence[int]] | None = None,
) -> list[dict[str, Any]]:
    """Execute one `(trial, condition)` update package across selectors, budgets, regimes, and arms."""
    if stop_requested(stop_file):
        raise StopRequested(f"STOP requested ({stop_file})")
    if condition in STRUCTURAL_TRAINING_EQUIVALENTS and not allow_equivalent_rerun:
        canonical = STRUCTURAL_TRAINING_EQUIVALENTS[condition]
        raise ValueError(
            f"{condition!r} is structurally identical to {canonical!r} during training; "
            f"score {condition!r} directly from {canonical!r} or pass allow_equivalent_rerun=True."
        )

    rho_value = float(condition.rsplit("_", maxsplit=1)[-1]) if condition.startswith("input_rho_") else 0.0
    output.mkdir(parents=True, exist_ok=resume)
    package_lock = acquire_package_lock(output)
    try:
        pkg = load_package_inputs(
            train_parquet=train_parquet,
            source_manifest=source_manifest,
            update_manifest=update_manifest,
            checkpoint=checkpoint,
            condition=condition,
            trial=trial,
            budget_fractions=budget_fractions,
            explicit_budgets=explicit_budgets,
            methods=methods,
            device=device,
            test_parquet=test_parquet,
            saved_selections=saved_selections,
        )
        metadata: dict[str, Any] = {
            "stage": "D20_Unified_Confirmation",
            "trial": trial,
            "condition": condition,
            "rho": rho_value,
            "pool_size": len(pkg.pool_ids),
            "budgets": pkg.budgets,
            "methods": list(methods),
            "regimes": list(regimes),
            "arms": list(arms),
            "rate": rate,
            "milestones": list(milestones),
            "seed": trial + 95000,
            "selection_seed": pkg.selection_seed,
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": sha256(checkpoint),
            "source_config_sha256": sha256(pkg.config_dir / "config.json"),
            "parquet_sha256": pkg.config["train_parquet_sha256"],
            "test_parquet_sha256": sha256(test_parquet) if test_parquet is not None else None,
            "test_preprocessing": "image_batch_112x112_imagenet_norm" if test_parquet is not None else None,
            "preprocessing": dict(PREPROCESSING_CONFIG),
            "source_manifest_sha256": sha256(source_manifest),
            "update_manifest_sha256": sha256(update_manifest),
            "feature_sha256": hashlib.sha256(pkg.features.tobytes()).hexdigest(),
            "git_commit": git_commit_sha(ROOT),
            "code_tree_sha256": code_tree_sha256(ROOT),
            "device_identity": device_identity(device),
            "save_final_checkpoint": bool(save_final_checkpoint),
            "runner_sha256": sha256(Path(__file__)),
            "training_config": {
                "architecture": "resnet18",
                "precision": "FP32",
                "tf32": False,
                "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
                "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
                "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                "optimizer": "SGD",
                "rate": float(rate),
                "momentum": 0.9,
                "weight_decay": 0.0005,
                "batch_size": BATCH,
                "milestones": [int(m) for m in milestones],
                "schedule": "constant",
                "bn_running_stats_frozen": True,
                "bn_affine_trainable": True,
            },
            "device": device,
            "precision": "FP32",
            "tf32": False,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        }
        if saved_selections is not None:
            metadata["cpu_threads"] = torch.get_num_threads()
        write_json_atomic(output / "metadata.json", metadata)
        with (output / "invocations.jsonl").open("a") as stream:
            stream.write(json.dumps(metadata) + "\n")

        initial_model = load_checkpoint(checkpoint, device)
        package_summary: list[dict[str, Any]] = []
        n_pool = len(pkg.pool_ids)
        for method in methods:
            for budget in pkg.budgets:
                if budget == n_pool:
                    continue
                res = _run_trajectory_cell(
                    method_label=method,
                    budget=budget,
                    sel_idx=pkg.selections[(method, budget)],
                    base_folder=output / method / f"acquired_{budget:04}",
                    pkg=pkg,
                    initial_model=initial_model,
                    metadata=metadata,
                    train_parquet=train_parquet,
                    checkpoint=checkpoint,
                    output=output,
                    trial=trial,
                    condition=condition,
                    rho_value=rho_value,
                    regimes=regimes,
                    arms=arms,
                    rate=rate,
                    milestones=milestones,
                    device=device,
                    resume=resume,
                    stop_file=stop_file,
                    save_final_checkpoint=save_final_checkpoint,
                )
                for (regime, arm), info in res.items():
                    package_summary.append({"method": method, "budget": budget, "regime": regime, "arm": arm, **info})

        if n_pool in pkg.budgets:
            shared_res = _run_trajectory_cell(
                method_label="shared_full_pool",
                budget=n_pool,
                sel_idx=np.arange(n_pool, dtype=np.int64),
                base_folder=output / "shared_full_pool" / f"acquired_{n_pool:04}",
                pkg=pkg,
                initial_model=initial_model,
                metadata=metadata,
                train_parquet=train_parquet,
                checkpoint=checkpoint,
                output=output,
                trial=trial,
                condition=condition,
                rho_value=rho_value,
                regimes=regimes,
                arms=arms,
                rate=rate,
                milestones=milestones,
                device=device,
                resume=resume,
                stop_file=stop_file,
                save_final_checkpoint=save_final_checkpoint,
            )
            for method in methods:
                for (regime, arm), info in shared_res.items():
                    ref_dir = output / method / f"acquired_{n_pool:04}" / regime / f"{arm}_lr_{rate:g}"
                    ref_dir.mkdir(parents=True, exist_ok=True)
                    pointer = {
                        "canonical_full_pool": True,
                        "method": method,
                        "budget": n_pool,
                        "regime": regime,
                        "arm": arm,
                        "shared_trajectory_dir": info["traj_dir"],
                        "status": info["status"],
                        "target_accuracy": info.get("target_accuracy"),
                        "target_loss": info.get("target_loss"),
                        "final_checkpoint": info.get("final_checkpoint"),
                        "final_checkpoint_sha256": info.get("final_checkpoint_sha256"),
                        "test_inventory_logits_sha256": info.get("test_inventory_logits_sha256"),
                    }
                    (ref_dir / "shared_reference.json").write_text(json.dumps(pointer, indent=2) + "\n")
                    package_summary.append({"method": method, "budget": n_pool, "regime": regime, "arm": arm, **info})

        write_json_atomic(output / "package_summary.json", package_summary)
        print(f"Unified package complete: {output} ({len(package_summary)} records)", flush=True)
        return package_summary
    finally:
        release_package_lock(package_lock)
