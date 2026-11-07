"""Train and verify the 10 reserved confirmation source checkpoints (76960-76969) on Mac MPS FP32.

Uses the frozen Step 3 source recipe (scripts.cifar_source_validation.validate_source, LR 0.003,
112 px, patience 10, epoch cap 200). Official test images are never loaded.
"""

import csv
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = Path.home() / "Projects/active_learning_pipeline"
CONFIRMATION_TRIALS = tuple(range(76960, 76970))


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _find_train_parquet() -> Path:
    candidates = [
        *ARCHIVE.glob("image/.cache/hf/datasets--uoft-cs--cifar100/snapshots/*/cifar100/train-00000-of-00001.parquet"),
        *Path.home().glob(".cache/huggingface/hub/datasets--uoft-cs--cifar100/snapshots/*/cifar100/train-00000-of-00001.parquet"),
        *(ROOT / "data").glob("**/train-00000-of-00001.parquet"),
    ]
    if candidates:
        return candidates[0]
    raise FileNotFoundError("cifar100 train-00000-of-00001.parquet not found.")


def main():
    parquet = _find_train_parquet()
    records = []
    started = time.monotonic()
    for idx, trial in enumerate(CONFIRMATION_TRIALS, start=1):
        split_name = f"confirmation_split_{idx:02d}_{trial}"
        out_dir = ROOT / "results/cifar_source_validation/learning_rate" / split_name / "lr_0.003"
        manifest = ROOT / f"results/cifar_data_design/thesis/trial_{trial}/split_ids.npz"
        result_file = out_dir / "source_2000/result.json"
        ckpt_file = out_dir / "source_2000/best.pt"
        if not (result_file.exists() and ckpt_file.exists()):
            out_dir.parent.mkdir(parents=True, exist_ok=True)
            log_file = out_dir.with_suffix(".003.log")
            t0 = time.monotonic()
            with log_file.open("w") as log_stream:
                proc = subprocess.run(
                    [
                        sys.executable, "-m", "scripts.cifar_source_validation.validate_source",
                        str(parquet), str(manifest), str(out_dir),
                        "--trial", str(trial), "--lr", "0.003",
                    ],
                    cwd=ROOT, stdout=log_stream, stderr=subprocess.STDOUT, text=True, check=False,
                )
            elapsed = time.monotonic() - t0
            if proc.returncode != 0:
                raise RuntimeError(f"Confirmation checkpoint training failed for {trial}; see {log_file}")
        else:
            elapsed = 0.0

        res = json.loads(result_file.read_text())
        cfg = json.loads((out_dir / "config.json").read_text())
        records.append({
            "index": idx,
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
            f"[{idx:02d}/10] trial={trial} best_epoch={res['best_epoch']} stop_epoch={res['stop_epoch']} "
            f"val_loss={res['val_loss']:.4f} val_acc={res['val_accuracy']:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

    summary_dir = ROOT / "results/summary/cifar_source_validation/confirmation_checkpoints"
    summary_dir.mkdir(parents=True, exist_ok=True)
    with (summary_dir / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    (summary_dir / "summary.json").write_text(
        json.dumps({"total_seconds": time.monotonic() - started, "checkpoints": records}, indent=2) + "\n"
    )
    print(f"Completed all 10 confirmation checkpoints in {time.monotonic() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
