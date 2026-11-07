#!/usr/bin/env python3
"""Train and verify Partial Unseen Exposure source checkpoints (limited_k10, limited_k20).

Uses the frozen Step 3 source recipe (scripts.cifar_source_validation.validate_source, LR 0.003,
112 px, patience 10, epoch cap 200). Official test images are never loaded.
"""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIRMATION_TRIALS = tuple(range(76960, 76968))


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def find_parquet(name: str) -> Path:
    candidates = [
        Path.home() / "Projects/active_learning_pipeline/image/.cache/hf/datasets--uoft-cs--cifar100/snapshots/aadb3af77e9048adbea6b47c21a81e47dd092ae5/cifar100" / name,
        Path.home() / "al_0073/image/.cache/hf/datasets--uoft-cs--cifar100/snapshots/aadb3af77e9048adbea6b47c21a81e47dd092ae5/cifar100" / name,
        Path("/content/cifar100") / name,
        ROOT / "data" / name,
    ]
    for c in candidates:
        if c.exists():
            return c
    matches = [p for p in Path.home().glob(f"**/{name}") if "cifar100" in str(p)]
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not locate {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=["limited_k10", "limited_k20"], required=True,
                        help="Exposure variant (limited_k10 or limited_k20)")
    parser.add_argument("--trials", nargs="+", type=int, default=list(CONFIRMATION_TRIALS),
                        help="Trials to train (default: 76960..76967)")
    parser.add_argument("--device", default="mps", choices=["mps", "cuda", "cpu"],
                        help="Training device (default: mps)")
    parser.add_argument("--lr", type=float, default=0.003, help="Source learning rate (frozen 0.003)")
    parser.add_argument("--dry-run", action="store_true", help="Verify paths without launching training")
    args = parser.parse_args()

    parquet = find_parquet("train-00000-of-00001.parquet")
    records = []
    started = time.monotonic()

    print(f"==========================================================")
    print(f"Exposure Checkpoint Training: {args.variant}")
    print(f"Trials: {args.trials}")
    print(f"Device: {args.device} | LR: {args.lr}")
    print(f"Parquet: {parquet}")
    print(f"==========================================================")

    for trial in args.trials:
        idx = trial - 76960 + 1 if trial >= 76960 else trial - 6960 + 1
        split_name = f"confirmation_split_{idx:02d}_{trial}" if trial >= 76960 else f"source_split_{idx:02d}_{trial}"
        out_dir = ROOT / "results/cifar_source_validation/learning_rate" / args.variant / split_name / f"lr_{args.lr}"
        manifest = ROOT / f"results/cifar_data_design/{args.variant}/trial_{trial}/split_ids.npz"

        if not manifest.exists():
            raise FileNotFoundError(f"Missing manifest for {args.variant} trial {trial}: {manifest}")

        result_file = out_dir / "source_2000/result.json"
        ckpt_file = out_dir / "source_2000/best.pt"

        if args.dry_run:
            print(f"[DRY RUN] Trial {trial}: Manifest OK ({manifest}), target output: {out_dir}")
            continue

        if not (result_file.exists() and ckpt_file.exists()):
            out_dir.parent.mkdir(parents=True, exist_ok=True)
            log_file = out_dir.with_suffix(f".{args.lr}.log")
            t0 = time.monotonic()
            with log_file.open("w") as log_stream:
                cmd = [
                    sys.executable, "-m", "scripts.cifar_source_validation.validate_source",
                    str(parquet), str(manifest), str(out_dir),
                    "--trial", str(trial), "--lr", str(args.lr),
                ]
                proc = subprocess.run(cmd, cwd=ROOT, stdout=log_stream, stderr=subprocess.STDOUT, text=True, check=False)
            elapsed = time.monotonic() - t0
            if proc.returncode != 0:
                raise RuntimeError(f"Training failed for {args.variant} trial {trial}; see {log_file}")
        else:
            elapsed = 0.0

        res = json.loads(result_file.read_text())
        cfg = json.loads((out_dir / "config.json").read_text())
        records.append({
            "variant": args.variant,
            "trial": trial,
            "split_dir": split_name,
            "device": cfg["device"],
            "precision": cfg["precision"],
            "lr": cfg["lr"],
            "best_epoch": res["best_epoch"],
            "stop_epoch": res["stop_epoch"],
            "val_loss": res["val_loss"],
            "val_accuracy": res["val_accuracy"],
            "checkpoint_sha256": sha256(ckpt_file),
            "manifest_sha256": sha256(manifest),
            "elapsed_seconds": elapsed,
        })
        print(
            f"[{trial}] best_epoch={res['best_epoch']} stop_epoch={res['stop_epoch']} "
            f"val_loss={res['val_loss']:.4f} val_acc={res['val_accuracy']:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

    if not args.dry_run and records:
        summary_dir = ROOT / f"results/summary/cifar_source_validation/{args.variant}_checkpoints"
        summary_dir.mkdir(parents=True, exist_ok=True)
        with (summary_dir / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
        (summary_dir / "summary.json").write_text(
            json.dumps({"total_seconds": time.monotonic() - started, "checkpoints": records}, indent=2) + "\n"
        )
        print(f"Completed {len(records)} checkpoints in {time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
