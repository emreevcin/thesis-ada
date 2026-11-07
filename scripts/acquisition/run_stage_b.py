#!/usr/bin/env python3
"""Stage B acquisition screen runner.

Executes a package of 10 methods x 7 budgets (70 trajectories) on a single repeat x rho condition.
Uses the frozen D-18 recipe: source_plus_acquired, Equal weighting, LR=0.0003, 512 steps.
"""

import argparse
import hashlib
import io
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from scripts.cifar_source_validation.validate_source import BATCH
from scripts.cifar_source_validation.validate_weighted_update import (
    _load_pool_ids,
    _target_score_description,
    extract_features,
    load_checkpoint,
    sha256,
    trajectory,
)
from src import select
from src.data import LabelOracle

STAGE_B_BUDGETS = (25, 125, 250, 500, 1000, 1500, 2000)
STAGE_B_METHODS = (
    "random",
    "least_confidence",
    "margin",
    "entropy",
    "k_center_source",
    "k_center_pool",
    "kmeans",
    "typiclust",
    "badge",
    "clue",
)
STAGE_B_MILESTONES = (64, 128, 256, 512)
FROZEN_LR = 0.0003


def get_probabilities(features: np.ndarray, checkpoint_path: Path) -> np.ndarray:
    """Compute pool predictive probabilities under the source model."""
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    fc_w = state["fc.weight"].numpy().astype(np.float64)
    fc_b = state["fc.bias"].numpy().astype(np.float64)
    logits = features.astype(np.float64) @ fc_w.T + fc_b
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def run_package(
    *,
    train_parquet: Path,
    source_manifest: Path,
    update_manifest: Path,
    checkpoint: Path,
    output: Path,
    trial: int,
    rho: float,
    budgets=STAGE_B_BUDGETS,
    methods=STAGE_B_METHODS,
    device: str = "cuda",
    resume: bool = True,
    milestones=STAGE_B_MILESTONES,
    stop_file: Path = Path.home() / "al_runs/STOP",
):
    if stop_file.exists():
        raise RuntimeError(f"STOP file {stop_file} is present")

    condition = f"input_rho_{float(rho):g}"
    output.mkdir(parents=True, exist_ok=resume)

    # 1. Verification of inputs and split IDs
    config_dir = checkpoint.parents[1]
    config = json.loads((config_dir / "config.json").read_text())
    if sha256(train_parquet) != config["train_parquet_sha256"]:
        raise ValueError("training parquet does not match source checkpoint")

    with np.load(source_manifest) as manifest:
        source_ids, source_val = manifest["source_train"], manifest["source_validation"]
    with np.load(config_dir / "development_ids.npz") as manifest:
        if not np.array_equal(source_ids, manifest["source"]):
            raise ValueError("source checkpoint IDs differ from manifest")

    pool_ids, evaluation = _load_pool_ids(condition, source_manifest, update_manifest)
    joined = np.concatenate([source_ids, source_val, pool_ids, *evaluation.values()])
    if len(np.unique(joined)) != len(joined) or joined.min() < 0 or joined.max() >= 50000:
        raise ValueError("duplicated, overlapping or out-of-bounds IDs")

    if max(budgets) > len(pool_ids):
        raise ValueError(f"maximum budget {max(budgets)} exceeds pool size {len(pool_ids)}")

    # 2. Extract features of source and pool ONCE
    feature_ids = np.unique(np.r_[source_ids, pool_ids])
    features = extract_features(train_parquet, feature_ids, checkpoint, device)
    source_pos = np.searchsorted(feature_ids, source_ids)
    pool_pos = np.searchsorted(feature_ids, pool_ids)

    source_features = features[source_pos]
    pool_features = features[pool_pos]

    # 3. Compute pool class probabilities ONCE
    pool_probs = get_probabilities(pool_features, checkpoint)

    # 4. Save package-level metadata
    metadata = dict(
        stage="Stage_B",
        trial=trial,
        rho=rho,
        condition=condition,
        budgets=list(budgets),
        methods=list(methods),
        frozen_recipe=dict(regime="source_plus_acquired", arm="equal", lr=FROZEN_LR, steps=max(milestones)),
        milestones=list(milestones),
        checkpoint_sha256=sha256(checkpoint),
        parquet_sha256=config["train_parquet_sha256"],
        source_manifest_sha256=sha256(source_manifest),
        update_manifest_sha256=sha256(update_manifest),
        feature_sha256=hashlib.sha256(features.tobytes()).hexdigest(),
        device=device,
        deterministic=True,
    )
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    # 5. Pre-load images for source, pool, and evaluation to avoid repetitive parquet I/O
    eval_ids_all = np.r_[tuple(evaluation.values())]
    all_needed_ids = np.unique(np.r_[source_ids, pool_ids, eval_ids_all])

    table = pq.read_table(train_parquet, columns=["img"])
    pixels = []
    for cell in table["img"].take(all_needed_ids).to_pylist():
        with Image.open(io.BytesIO(cell["bytes"])) as img:
            pixels.append(np.asarray(img.convert("RGB")))
    image_tensors = torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).contiguous().float() / 255.0

    eval_x = {g: image_tensors[np.searchsorted(all_needed_ids, ids)] for g, ids in evaluation.items()}

    # 6. Method-to-family mapping
    family_of = {
        "random": "baseline",
        "least_confidence": "uncertainty",
        "margin": "uncertainty",
        "entropy": "uncertainty",
        "k_center_source": "coverage",
        "k_center_pool": "coverage",
        "kmeans": "coverage",
        "typiclust": "coverage",
        "badge": "hybrid",
        "clue": "hybrid",
    }

    initial_model = load_checkpoint(checkpoint, device)

    # 7. Main execution loop across methods and budgets
    package_summary = []
    total_trajs = len(methods) * len(budgets)
    traj_idx = 0

    for method in methods:
        for budget in budgets:
            traj_idx += 1
            traj_dir = output / method / f"acquired_{budget:04}" / "source_plus_acquired" / f"equal_lr_{FROZEN_LR:g}"
            complete_file = traj_dir / "complete.json"
            failure_file = traj_dir / "failure.json"

            if resume and (complete_file.exists() or failure_file.exists()):
                status_str = "complete" if complete_file.exists() else "failed"
                print(f"[{traj_idx}/{total_trajs}] SKIP (already {status_str}): {method} B={budget}", flush=True)
                if complete_file.exists():
                    last_eval = {}
                    eval_file = traj_dir / "evaluations.jsonl"
                    if eval_file.exists():
                        with eval_file.open() as f:
                            for line in f:
                                if line.strip():
                                    last_eval = json.loads(line)
                    package_summary.append(dict(
                        method=method, family=family_of[method], budget=budget,
                        status="complete",
                        target_accuracy=last_eval.get("target_accuracy"),
                        target_loss=last_eval.get("target_loss"),
                    ))
                else:
                    f_data = json.loads(failure_file.read_text())
                    package_summary.append(dict(
                        method=method, family=family_of[method], budget=budget,
                        status="failed", error=f_data.get("error"),
                    ))
                continue

            if traj_dir.exists():
                shutil.rmtree(traj_dir)

            print(f"[{traj_idx}/{total_trajs}] START: {method} B={budget} (trial {trial}, rho {rho})", flush=True)

            # Active selection from pool
            seed = trial + 84000
            try:
                sel_idx = select.select(method, pool_features, pool_probs, budget, source_features, seed=seed)
                selected_ids = pool_ids[sel_idx]
            except Exception as e:
                traj_dir.mkdir(parents=True, exist_ok=True)
                err_dict = dict(error=f"Selection failed: {str(e)}", method=method, budget=budget)
                failure_file.write_text(json.dumps(err_dict, indent=2))
                package_summary.append(dict(
                    method=method, family=family_of[method], budget=budget,
                    status="failed", error=f"Selection failed: {str(e)}",
                ))
                print(f"FAILED {traj_dir}: {e}", flush=True)
                continue

            # Controlled label access via LabelOracle
            try:
                oracle = LabelOracle(
                    train_parquet, "coarse_label", pool_ids, budget, source_ids, eval_ids_all,
                    posterior_swap=False,
                )
                source_labels = oracle.release(source_ids, "source")
                purchased_labels = oracle.release(selected_ids, "purchased")
                eval_labels_dict = {g: oracle.release(ids, "development evaluation") for g, ids in evaluation.items()}
            except Exception as e:
                traj_dir.mkdir(parents=True, exist_ok=True)
                err_dict = dict(error=f"Oracle access failed: {str(e)}", method=method, budget=budget)
                failure_file.write_text(json.dumps(err_dict, indent=2))
                package_summary.append(dict(
                    method=method, family=family_of[method], budget=budget,
                    status="failed", error=f"Oracle access failed: {str(e)}",
                ))
                print(f"FAILED {traj_dir}: {e}", flush=True)
                continue

            # Class mapping
            classes = np.unique(source_labels)
            update_ids = np.r_[source_ids, selected_ids]
            update_labels_raw = np.r_[source_labels, purchased_labels]
            update_labels = torch.tensor(np.searchsorted(classes, update_labels_raw), dtype=torch.long)
            update_images = image_tensors[np.searchsorted(all_needed_ids, update_ids)]
            is_acquired = np.arange(len(update_ids)) >= len(source_ids)
            weights = torch.ones(len(update_ids), dtype=torch.float32)

            eval_y = {g: torch.tensor(np.searchsorted(classes, eval_labels_dict[g]), dtype=torch.long) for g in evaluation}

            extra_complete = dict(
                method=method,
                family=family_of[method],
                budget=budget,
                trial=trial,
                rho=rho,
                acquired_class_counts=[int((purchased_labels == c).sum()) for c in classes],
                acquired_class_coverage=int(len(np.unique(purchased_labels))),
            )

            # Execute trajectory
            try:
                trajectory(
                    initial_model,
                    update_images,
                    update_labels,
                    is_acquired,
                    weights,
                    eval_x,
                    eval_y,
                    device,
                    traj_dir,
                    rate=FROZEN_LR,
                    milestones=list(milestones),
                    seed=trial + 95000,
                    rho=rho,
                    stop_file=stop_file,
                    condition=condition,
                    trial=trial,
                    extra_complete=extra_complete,
                )
                # Parse final evaluation from evaluations.jsonl to add to summary
                last_eval = {}
                with (traj_dir / "evaluations.jsonl").open() as f:
                    for line in f:
                        if line.strip():
                            last_eval = json.loads(line)
                package_summary.append(dict(
                    method=method, family=family_of[method], budget=budget,
                    status="complete", target_accuracy=last_eval.get("target_accuracy"),
                    target_loss=last_eval.get("target_loss"),
                ))
            except Exception as e:
                err_dict = dict(error=f"Training trajectory failed: {str(e)}", method=method, budget=budget)
                failure_file.write_text(json.dumps(err_dict, indent=2))
                package_summary.append(dict(
                    method=method, family=family_of[method], budget=budget,
                    status="failed", error=f"Training failed: {str(e)}",
                ))
                print(f"FAILED {traj_dir}: {e}", flush=True)
                if stop_file.exists():
                    raise

    # 8. Save package completion manifest
    summary_path = output / "package_summary.json"
    summary_path.write_text(json.dumps(package_summary, indent=2) + "\n")
    print(f"\nPackage complete: {output} ({len(package_summary)}/{total_trajs} finished)\n", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Run Stage B acquisition screen package.")
    parser.add_argument("train_parquet", type=Path)
    parser.add_argument("source_manifest", type=Path)
    parser.add_argument("update_manifest", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--rho", type=float, required=True, choices=[0.0, 0.6, 1.0])
    parser.add_argument("--budgets", nargs="+", type=int, default=list(STAGE_B_BUDGETS))
    parser.add_argument("--methods", nargs="+", type=str, default=list(STAGE_B_METHODS))
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "mps", "cpu"])
    parser.add_argument("--resume", action="store_true", default=True)
    args = parser.parse_args()

    # Deterministic FP32 settings
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True, warn_only=(args.device == "mps"))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False

    run_package(
        train_parquet=args.train_parquet,
        source_manifest=args.source_manifest,
        update_manifest=args.update_manifest,
        checkpoint=args.checkpoint,
        output=args.output,
        trial=args.trial,
        rho=args.rho,
        budgets=args.budgets,
        methods=args.methods,
        device=args.device,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
