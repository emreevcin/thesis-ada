"""Train source ResNet-18 models (k=0, 10, 20) and optionally score f_0 on official test."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from src.audit import discover_packages
from src.data import (
    BATCH,
    CONDITIONS_ALL,
    ROOT,
    SIZE,
    TRAIN_SPLIT_SIZE,
    canonical_condition,
    find_parquet,
    load_images,
    load_parquet_labels,
    read_json_dict,
    sha256,
    trial_paths,
    write_csv,
)
from src.evaluate import score_test_logits_for_condition
from src.train import (
    DECAY_EPOCHS,
    EPOCH_CAP,
    INFERENCE_GUARD_TOLERANCE,
    MIN_RATE,
    PATIENCE,
    SOURCE_LR,
    configure_determinism,
    evaluate,
    forward_logits,
    load_checkpoint,
    resolve_device,
    train_source_model,
)

CONFIRMATION_TRIALS = tuple(range(76960, 76970))


def _trial_paths_for_source(checkpoints_root: Path, trial: int, exposure: int) -> tuple[Path, Path]:
    manifest, _, ckpt = trial_paths(trial, f"k{exposure}", root=ROOT, checkpoints_root=checkpoints_root)
    return ckpt.parent, manifest


def train_one_trial(
    train_parquet: Path,
    manifest_path: Path,
    output_dir: Path,
    trial: int,
    lr: float,
    device: str,
) -> dict:
    """Train one source-only ResNet-18 model with validation early stopping."""
    if not math.isfinite(lr) or lr < MIN_RATE:
        raise ValueError("--lr must be finite and at least MIN_RATE")
    configure_determinism(device)

    table = pq.read_table(train_parquet, columns=["coarse_label"])
    coarse = table["coarse_label"].to_numpy()
    with np.load(manifest_path) as manifest:
        train_ids = manifest["source_train"]
        val_ids = manifest["source_validation"]
        target = manifest["development_unseen_evaluation"]
        seen_target = manifest["development_seen_evaluation"]
    used_ids = np.r_[train_ids, val_ids, target, seen_target]
    if len(np.unique(used_ids)) != len(used_ids) or used_ids.min() < 0 or used_ids.max() >= len(coarse):
        raise ValueError("Invalid or overlapping development IDs")

    output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_dir / "development_ids.npz",
        source=train_ids,
        val=val_ids,
        target=target,
        target_seen=seen_target,
    )
    train_hash = sha256(train_parquet)
    config = {
        "trial": trial,
        "train_parquet_sha256": train_hash,
        "device": device,
        "precision": "FP32",
        "torch": torch.__version__,
        "image_size": SIZE,
        "lr": lr,
        "batch": BATCH,
        "momentum": 0.9,
        "weight_decay": 0.0005,
        "schedule": "cosine",
        "epoch_cap": EPOCH_CAP,
        "decay_epochs": DECAY_EPOCHS,
        "min_lr": MIN_RATE,
        "patience": PATIENCE,
        "criterion": "source validation loss",
        "initial_weights": "ResNet18 ImageNet V1",
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    labels = np.searchsorted(np.unique(coarse[train_ids]), coarse)
    used = np.unique(used_ids)
    x = load_images(train_parquet, used)
    y = torch.tensor(labels[used], dtype=torch.long)
    train_pos, val_pos, target_pos = (np.searchsorted(used, ids) for ids in (train_ids, val_ids, target))

    model, best_epoch, stop_epoch = train_source_model(
        x[train_pos], y[train_pos], x[val_pos], y[val_pos], trial, device, output_dir, rate=lr
    )
    val_loss, val_acc = evaluate(model, x[val_pos], y[val_pos], device)
    target_loss, target_acc = evaluate(model, x[target_pos], y[target_pos], device)
    result = {
        "source_train": len(train_ids),
        "source_validation": len(val_ids),
        "target_development": len(target),
        "best_epoch": best_epoch,
        "stop_epoch": stop_epoch,
        "val_loss": val_loss,
        "val_accuracy": val_acc,
        "target_loss": target_loss,
        "target_accuracy": target_acc,
    }
    if len(seen_target):
        seen_pos = np.searchsorted(used, seen_target)
        seen_loss, seen_acc = evaluate(model, x[seen_pos], y[seen_pos], device)
        result.update(
            target_seen_development=len(seen_target),
            target_seen_loss=seen_loss,
            target_seen_accuracy=seen_acc,
        )
    (output_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def score_f0_official_test(
    train_parquet: Path,
    test_parquet: Path,
    checkpoints_root: Path,
    output_dir: Path,
    trials: tuple[int, ...],
    exposures: tuple[int, ...],
    device: str,
    lr: float = SOURCE_LR,
    verify_runs_root: Path | None = None,
) -> None:
    """Compute official-test R13 reference scores of source-trained models f_0."""
    output_dir.mkdir(parents=True, exist_ok=True)
    logits_dir = checkpoints_root / "official_test_logits"
    logits_dir.mkdir(parents=True, exist_ok=True)
    ref_pkgs: dict[tuple[int, int], Path] = {}
    if verify_runs_root is not None:
        for pkg in discover_packages(verify_runs_root):
            key = (pkg["trial"], pkg["exposure"])
            if key not in ref_pkgs or canonical_condition(pkg["condition"]) == "input_rho_1":
                ref_pkgs[key] = Path(pkg["package_dir"])

    runs = []
    for trial in trials:
        for level in exposures:
            out_dir, manifest_path = _trial_paths_for_source(checkpoints_root, trial, level)
            checkpoint = out_dir / "best.pt"
            if not checkpoint.exists():
                raise FileNotFoundError(f"Missing checkpoint: {checkpoint}")
            ckpt_sha = sha256(checkpoint)
            manifest_sha = sha256(manifest_path)
            with np.load(manifest_path) as z:
                manifest = {k: z[k] for k in z.files}
            model = load_checkpoint(checkpoint, device)

            guard_diff = None
            if verify_runs_root is not None:
                pkg_dir = ref_pkgs.get((trial, level))
                if pkg_dir is None:
                    raise FileNotFoundError(f"No reference package found for trial={trial} k={level} under {verify_runs_root}")
                pkg_meta = read_json_dict(pkg_dir / "metadata.json")
                if ckpt_sha != pkg_meta["checkpoint_sha256"]:
                    raise ValueError(f"f0 checkpoint SHA mismatch for trial={trial} k={level}")
                if manifest_sha != pkg_meta["source_manifest_sha256"]:
                    raise ValueError(f"f0 split manifest SHA mismatch for trial={trial} k={level}")
                step0_files = sorted(pkg_dir.rglob("seen_step_0000.npz"))
                if not step0_files:
                    raise FileNotFoundError(f"Missing seen_step_0000.npz under {pkg_dir}")
                with np.load(step0_files[0]) as z:
                    saved_logits = z["logits"]
                guard_logits, _ = forward_logits(model, load_images(train_parquet, manifest["target_development_seen"]), device)
                guard_diff = float(np.abs(guard_logits - saved_logits).max())
                if guard_diff > INFERENCE_GUARD_TOLERANCE:
                    raise ValueError(f"f0 step-0 guard exceeded {INFERENCE_GUARD_TOLERANCE}: {guard_diff:.3e}")

            test_ids = manifest["test_inventory"]
            if test_ids.min() < TRAIN_SPLIT_SIZE:
                raise ValueError(f"test_inventory IDs must be >= {TRAIN_SPLIT_SIZE}")
            logits, logits_sha = forward_logits(model, load_images(test_parquet, test_ids - TRAIN_SPLIT_SIZE), device)
            np.savez_compressed(logits_dir / f"f0_{trial}_k{level}_test_inventory_logits.npz", image_ids=test_ids, logits=logits)
            runs.append(
                {
                    "trial": trial,
                    "level": level,
                    "manifest": manifest,
                    "logits": logits,
                    "test_ids": test_ids,
                    "checkpoint_sha256": ckpt_sha,
                    "logits_sha256": logits_sha,
                    "step0_guard_max_abs_diff": guard_diff,
                }
            )
            guard_msg = f", step0_guard={guard_diff:.2e}" if guard_diff is not None else ""
            print(f"f0 forward seed={trial} k={level}: logits={logits_sha[:12]}{guard_msg}", flush=True)

    coarse, fine = load_parquet_labels(train_parquet, test_parquet)

    rows = []
    for run in runs:
        conditions = list(CONDITIONS_ALL) if run["level"] == 0 else ["input_rho_1"]
        for condition in conditions:
            scored = score_test_logits_for_condition(
                run["test_ids"], run["logits"], run["manifest"], coarse, fine, condition, run["trial"]
            )
            rows.append(
                {
                    "trial": run["trial"],
                    "exposure_k": run["level"],
                    "evaluated_condition": condition,
                    "checkpoint_sha256": run["checkpoint_sha256"],
                    "logits_sha256": run["logits_sha256"],
                    "step0_guard_max_abs_diff": run["step0_guard_max_abs_diff"],
                    "n_test": scored["n_test"],
                    "target_accuracy": scored["target_accuracy"],
                    "target_loss": scored["target_loss"],
                    "macro_class_recall": scored["macro_class_recall"],
                    "seen_accuracy": scored.get("seen_accuracy"),
                    "unseen_accuracy": scored.get("unseen_accuracy"),
                    "changed_class_recall": scored.get("changed_class_recall"),
                    "unchanged_4_recall": scored.get("unchanged_4_recall"),
                    "pred_changed_share": scored.get("pred_changed_share"),
                    "affected_accuracy": scored.get("affected_accuracy"),
                    "unaffected_accuracy": scored.get("unaffected_accuracy"),
                    "affected_loss": scored.get("affected_loss"),
                    "unaffected_loss": scored.get("unaffected_loss"),
                }
            )
    out_csv = output_dir / "official_test_scores.csv"
    write_csv(out_csv, rows)
    print(f"Wrote {len(rows)} f_0 official-test scores to {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", nargs="+", type=int, default=list(CONFIRMATION_TRIALS[:5]))
    parser.add_argument("--exposures", nargs="+", type=int, default=[0], choices=[0, 10, 20])
    parser.add_argument("--lr", type=float, default=SOURCE_LR)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--checkpoints-root", type=Path, default=ROOT / "results/source_models")
    parser.add_argument("--score-f0", type=Path, default=None, help="Score f_0 on official test into this directory")
    parser.add_argument("--verify-runs-root", type=Path, default=None, help="Verify f_0 against package metadata & step-0 logits before scoring")
    args = parser.parse_args()

    device = resolve_device(args.device)
    train_parquet = find_parquet("train-00000-of-00001.parquet", args.data_dir)
    if args.score_f0 is not None:
        test_parquet = find_parquet("test-00000-of-00001.parquet", args.data_dir)
        score_f0_official_test(
            train_parquet, test_parquet, args.checkpoints_root, args.score_f0,
            tuple(args.trials), tuple(args.exposures), device, args.lr, args.verify_runs_root,
        )
        return

    started = time.monotonic()
    records = []
    for level in args.exposures:
        for trial in args.trials:
            out_dir, manifest = _trial_paths_for_source(args.checkpoints_root, trial, level)
            if not manifest.exists():
                raise FileNotFoundError(f"Missing manifest: {manifest}")
            result_file = out_dir / "result.json"
            ckpt_file = out_dir / "best.pt"
            t0 = time.monotonic()
            if not (result_file.exists() and ckpt_file.exists()):
                train_one_trial(train_parquet, manifest, out_dir, trial, args.lr, device)
            elapsed = time.monotonic() - t0
            res = read_json_dict(result_file)
            records.append(
                {
                    "exposure_k": level,
                    "trial": trial,
                    "best_epoch": res["best_epoch"],
                    "stop_epoch": res["stop_epoch"],
                    "val_loss": res["val_loss"],
                    "val_accuracy": res["val_accuracy"],
                    "checkpoint_sha256": sha256(ckpt_file),
                    "manifest_sha256": sha256(manifest),
                    "elapsed_seconds": elapsed,
                }
            )
            print(f"[k={level} trial={trial}] best_epoch={res['best_epoch']} val_acc={res['val_accuracy']:.4f}")

    summary_dir = ROOT / "results/summary/source_models"
    write_csv(summary_dir / "summary.csv", records)
    (summary_dir / "summary.json").write_text(
        json.dumps({"total_seconds": time.monotonic() - started, "checkpoints": records}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
