"""Real-checkpoint CNN smoke test on Mac across class-dependent input drift, label shift, posterior drift, and mis_direct."""

import csv
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = Path.home() / "Projects/active_learning_pipeline"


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
    source_manifest = ROOT / "results/cifar_data_design/thesis/trial_6960/split_ids.npz"
    update_manifest = ROOT / "results/cifar_data_design/thesis/trial_6960/update_development_main_pool_ids.npz"
    checkpoint = ROOT / "results/cifar_source_validation/learning_rate/source_split_01_6960/lr_0.003/source_2000/best.pt"
    out_root = ROOT / "results/cifar_source_validation/drift_smoke_test"
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True)

    conditions = (
        "input_class_dependent",
        "label_rare_10",
        "posterior_control",
        "posterior_swap",
    )
    arms = ("equal", "mis", "mis_direct")
    summaries = {}
    started = time.monotonic()

    for cond in conditions:
        cond_out = out_root / cond
        cmd = [
            sys.executable, "-m", "scripts.cifar_source_validation.validate_weighted_update",
            str(parquet), str(source_manifest), str(update_manifest), str(checkpoint), str(cond_out),
            "--condition", cond,
            "--budgets", "25",
            "--rates", "0.001",
            "--steps", "1", "4",
            "--arms", *arms,
            "--regimes", "source_plus_acquired", "acquired_only",
            "--device", "mps",
        ]
        t0 = time.monotonic()
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
        elapsed = time.monotonic() - t0
        if res.returncode != 0:
            raise RuntimeError(f"Smoke test failed on {cond}:\n{res.stdout}\n{res.stderr}")

        access = json.loads((cond_out / "label_access.json").read_text())
        if access != {"source": 2000, "purchased": 25, "development evaluation": 1200}:
            raise ValueError(f"Unexpected label access counts for {cond}: {access}")

        meta = json.loads((cond_out / "metadata.json").read_text())
        arm_results = {}
        for regime in ("source_plus_acquired", "acquired_only"):
            for arm in arms:
                t_dir = cond_out / "acquired_0025" / regime / f"{arm}_lr_0.001"
                evals = [json.loads(line) for line in (t_dir / "evaluations.jsonl").read_text().splitlines()]
                complete = json.loads((t_dir / "complete.json").read_text())
                arm_results[f"{regime}/{arm}"] = {
                    "step0_target_loss": evals[0]["target_loss"],
                    "step0_target_accuracy": evals[0]["target_accuracy"],
                    "step4_target_loss": evals[-1]["target_loss"],
                    "step4_target_accuracy": evals[-1]["target_accuracy"],
                    "macro_class_recall_step4": evals[-1]["macro_class_recall"],
                    "ess_share": complete["full_update"]["ess_share"],
                    "acquired_share": complete["full_update"]["acquired_share"],
                    "changed_acquired_count": complete.get("changed_acquired_count"),
                    "affected_accuracy_step4": evals[-1].get("affected_accuracy"),
                    "unaffected_accuracy_step4": evals[-1].get("unaffected_accuracy"),
                    "changed_class_recall_step4": evals[-1].get("changed_class_recall"),
                }
        summaries[cond] = {
            "elapsed_seconds": elapsed,
            "feature_sha256": meta["feature_sha256"],
            "ledger_sha256": sha256(cond_out / "acquired_0025/weight_ledger.csv"),
            "label_access": access,
            "trajectories": arm_results,
        }

    # Verify zero target label leakage between posterior_control and posterior_swap on real 2,500-image pool
    ctrl_dir = out_root / "posterior_control"
    swap_dir = out_root / "posterior_swap"
    with np.load(ctrl_dir / "ids.npz") as c_ids, np.load(swap_dir / "ids.npz") as s_ids:
        for k in c_ids.files:
            if not np.array_equal(c_ids[k], s_ids[k]):
                raise AssertionError(f"ids.npz[{k}] differed between posterior_control and posterior_swap")
    with (ctrl_dir / "acquired_0025/weight_ledger.csv").open() as f1, \
         (swap_dir / "acquired_0025/weight_ledger.csv").open() as f2:
        if list(csv.DictReader(f1)) != list(csv.DictReader(f2)):
            raise AssertionError("weight_ledger.csv differed between posterior_control and posterior_swap")

    summary_dir = ROOT / "results/summary/cifar_source_validation/drift_smoke_test"
    summary_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "trial": 6960,
        "budget": 25,
        "steps": [1, 4],
        "rate": 0.001,
        "arms": list(arms),
        "regimes": ["source_plus_acquired", "acquired_only"],
        "posterior_leakage_check": {
            "ids_identical": True,
            "features_identical": summaries["posterior_control"]["feature_sha256"] == summaries["posterior_swap"]["feature_sha256"],
            "weight_ledger_identical": summaries["posterior_control"]["ledger_sha256"] == summaries["posterior_swap"]["ledger_sha256"],
            "changed_acquired_count_in_swap": summaries["posterior_swap"]["trajectories"]["source_plus_acquired/equal"]["changed_acquired_count"],
        },
        "total_seconds": time.monotonic() - started,
        "conditions": summaries,
    }
    (summary_dir / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["posterior_leakage_check"], indent=2))
    print(f"Total smoke test seconds: {report['total_seconds']:.2f}")


if __name__ == "__main__":
    main()
