"""Verify saved final model checkpoints, reproducibility metadata, and bit-identical reloaded inference."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pyarrow.parquet as pq
import torch

from scripts.cifar_source_validation.validate_source import evaluate
from scripts.cifar_source_validation.validate_weighted_update import (
    PREPROCESSING_CONFIG,
    load_saved_model_checkpoint,
)
from scripts.confirmation.run_unified_update import (
    _load_pool_ids,
    configure_determinism,
    recompute_test_inventory_logits_from_checkpoint,
)
from scripts.importance_weighting.check_cifar_density import sha256
from src.data import LabelOracle


def _load_rgb_tensors(parquet_path: Path, row_indices: np.ndarray) -> torch.Tensor:
    from PIL import Image
    import io

    table = pq.read_table(parquet_path, columns=["img"])
    pixels = []
    for cell in table["img"].take(row_indices).to_pylist():
        with Image.open(io.BytesIO(cell["bytes"])) as img:
            pixels.append(np.asarray(img.convert("RGB")))
    return torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).contiguous().float() / 255.0


def verify_package_checkpoints(
    package_dir: Path,
    *,
    train_parquet: Path,
    test_parquet: Path | None = None,
    source_manifest: Path | None = None,
    update_manifest: Path | None = None,
    device: str = "cpu",
    atol: float = 0.0,
) -> dict:
    """Verify every completed trajectory in `package_dir` reloads from disk cleanly and matches saved logits."""
    metadata_path = package_dir / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing package metadata.json: {metadata_path}")
    pkg_meta = json.loads(metadata_path.read_text())
    condition = pkg_meta["condition"]
    trial = int(pkg_meta["trial"])

    complete_files = sorted(package_dir.glob("**/complete.json"))
    if not complete_files:
        raise FileNotFoundError(f"No completed trajectories found under {package_dir}")

    eval_x = None
    eval_y = None
    if source_manifest is not None and update_manifest is not None:
        with np.load(source_manifest) as z:
            source_ids = z["source_train"]
        pool_ids, evaluation = _load_pool_ids(condition, source_manifest, update_manifest)
        eval_ids_all = np.r_[tuple(evaluation.values())]
        needed_ids = np.unique(np.r_[source_ids, eval_ids_all])
        oracle = LabelOracle(
            train_parquet,
            "coarse_label",
            pool_ids,
            0,
            source_ids,
            eval_ids_all,
            posterior_swap=(condition == "posterior_swap"),
        )
        source_labels = oracle.release(source_ids, "source")
        classes = np.unique(source_labels)
        eval_labels_dict = {g: oracle.release(ids, "development evaluation") for g, ids in evaluation.items()}
        needed_imgs = _load_rgb_tensors(train_parquet, needed_ids)
        eval_x = {g: needed_imgs[np.searchsorted(needed_ids, ids)] for g, ids in evaluation.items()}
        eval_y = {
            g: torch.tensor(np.searchsorted(classes, eval_labels_dict[g]), dtype=torch.long) for g in evaluation
        }

    test_cache: dict[bytes, tuple[np.ndarray, torch.Tensor]] = {}
    records = []
    all_passed = True

    for complete_path in complete_files:
        traj_dir = complete_path.parent
        complete = json.loads(complete_path.read_text())
        step = int(complete["steps"])

        ckpt_rel = complete.get("final_checkpoint")
        if not ckpt_rel:
            raise AssertionError(f"Missing final_checkpoint field in {complete_path}")
        ckpt_path = traj_dir / ckpt_rel
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Missing checkpoint file {ckpt_path}")

        actual_ckpt_sha = sha256(ckpt_path)
        actual_ckpt_bytes = int(ckpt_path.stat().st_size)
        if actual_ckpt_sha != complete.get("final_checkpoint_sha256"):
            raise AssertionError(f"Checkpoint SHA mismatch in {traj_dir}")
        if actual_ckpt_bytes != int(complete.get("final_checkpoint_bytes", -1)):
            raise AssertionError(f"Checkpoint byte size mismatch in {traj_dir}")

        required_fields = (
            "seed",
            "training_config",
            "preprocessing",
            "weights_sha256",
            "batch_order_sha256",
            "augmentation_sha256",
            "initial_parameter_sha256",
            "final_parameter_sha256",
        )
        missing = [k for k in required_fields if k not in complete or complete[k] is None]
        if missing:
            raise AssertionError(f"Missing reproducibility fields {missing} in {complete_path}")

        reloaded_model, ckpt_meta = load_saved_model_checkpoint(ckpt_path, device)
        if ckpt_meta.get("preprocessing") != PREPROCESSING_CONFIG:
            raise AssertionError(f"Checkpoint preprocessing mismatch in {ckpt_path}")
        if int(ckpt_meta["seed"]) != int(complete["seed"]):
            raise AssertionError(f"Checkpoint seed mismatch in {ckpt_path}")
        if ckpt_meta.get("training_config") != complete["training_config"]:
            raise AssertionError(f"Checkpoint training_config mismatch in {ckpt_path}")

        row = dict(
            traj_dir=str(traj_dir.relative_to(package_dir)),
            step=step,
            trial=trial,
            condition=condition,
            checkpoint=ckpt_rel,
            checkpoint_bytes=actual_ckpt_bytes,
            checkpoint_sha256=actual_ckpt_sha,
            test_max_abs_diff=None,
            test_sha256_match=None,
            seen_max_abs_diff=None,
            seen_sha256_match=None,
            unseen_max_abs_diff=None,
            unseen_sha256_match=None,
            passed=True,
        )

        test_logits_path = traj_dir / f"test_inventory_logits_step_{step:04}.npz"
        if test_parquet is not None and test_logits_path.exists():
            with np.load(test_logits_path) as saved:
                saved_ids = np.asarray(saved["image_ids"], dtype=np.int64)
                saved_logits = np.asarray(saved["logits"], dtype=np.float32)
            cache_key = saved_ids.tobytes()
            if cache_key not in test_cache:
                test_rows = saved_ids - 50000
                if test_rows.min() < 0:
                    raise ValueError(f"Invalid test inventory image IDs < 50000 in {test_logits_path}")
                test_cache[cache_key] = (saved_ids, _load_rgb_tensors(test_parquet, test_rows))
            test_ids, test_images = test_cache[cache_key]
            recomputed, recomputed_sha, _ = recompute_test_inventory_logits_from_checkpoint(
                ckpt_path, test_images, test_ids, device
            )
            saved_sha = hashlib.sha256(saved_logits.tobytes()).hexdigest()
            max_diff = float(np.max(np.abs(recomputed - saved_logits)))
            sha_eq = (recomputed_sha == saved_sha) and (
                complete.get("test_inventory_logits_sha256") in (None, saved_sha)
            )
            row["test_max_abs_diff"] = max_diff
            row["test_sha256_match"] = bool(sha_eq)
            if max_diff > atol or (atol == 0.0 and not sha_eq):
                row["passed"] = False

        if eval_x is not None and eval_y is not None:
            with tempfile.TemporaryDirectory() as tmpdir:
                for grp in ("seen", "unseen"):
                    saved_grp_path = traj_dir / f"{grp}_step_{step:04}.npz"
                    if not saved_grp_path.exists():
                        continue
                    with np.load(saved_grp_path) as saved:
                        saved_grp_logits = np.asarray(saved["logits"], dtype=np.float32)
                    tmp_npz = Path(tmpdir) / f"{grp}.npz"
                    evaluate(reloaded_model, eval_x[grp], eval_y[grp], device, logits_path=tmp_npz)
                    with np.load(tmp_npz) as recomputed_grp:
                        rec_logits = np.asarray(recomputed_grp["logits"], dtype=np.float32)
                    diff = float(np.max(np.abs(rec_logits - saved_grp_logits)))
                    sha_ok = (
                        hashlib.sha256(rec_logits.tobytes()).hexdigest()
                        == hashlib.sha256(saved_grp_logits.tobytes()).hexdigest()
                    )
                    row[f"{grp}_max_abs_diff"] = diff
                    row[f"{grp}_sha256_match"] = bool(sha_ok)
                    if diff > atol or (atol == 0.0 and not sha_ok):
                        row["passed"] = False

        if not row["passed"]:
            all_passed = False
        records.append(row)

    return dict(
        package_dir=str(package_dir),
        device=device,
        trajectories_checked=len(records),
        all_passed=all_passed,
        records=records,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package_dir", type=Path)
    parser.add_argument("--train-parquet", type=Path, required=True)
    parser.add_argument("--test-parquet", type=Path, default=None)
    parser.add_argument("--source-manifest", type=Path, default=None)
    parser.add_argument("--update-manifest", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", choices=["cuda", "mps", "cpu"])
    parser.add_argument("--atol", type=float, default=0.0)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    configure_determinism(args.device)
    report = verify_package_checkpoints(
        args.package_dir,
        train_parquet=args.train_parquet,
        test_parquet=args.test_parquet,
        source_manifest=args.source_manifest,
        update_manifest=args.update_manifest,
        device=args.device,
        atol=args.atol,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n")

    print(
        f"Verified {report['trajectories_checked']} trajectories in {args.package_dir} "
        f"(all_passed={report['all_passed']})",
        flush=True,
    )
    for rec in report["records"]:
        print(
            f"  {rec['traj_dir']}: ckpt={rec['checkpoint']} ({rec['checkpoint_bytes']} B) "
            f"test_diff={rec['test_max_abs_diff']} test_sha_eq={rec['test_sha256_match']} "
            f"seen_diff={rec['seen_max_abs_diff']} unseen_diff={rec['unseen_max_abs_diff']} "
            f"passed={rec['passed']}",
            flush=True,
        )
    if not report["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
