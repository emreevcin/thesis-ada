#!/usr/bin/env python3
"""Google Colab Stage 1: Uniform Input Drift Confirmation Runner (D-20).

Executes confirmation repeat 76967 allocated to Colab A100:
  - Trial: 76967 (confirmation_split_08_76967)
  - Conditions: input_rho_0, input_rho_0.6, input_rho_1.0
  - Methods (7): random, entropy, maxherding_conditioned, maxherding_unconditioned, badge, clue, uherding_pool_bw
  - Regimes & Arms (5): SPA (equal, iw, mis, mis_split) + AO (equal)
  - Budgets (8): %1, %5, %10, %20, %40, %60, %80, %100 (canonicalized)
Total: 3 packages x 250 trajectories = 750 trajectories (~10.9 hrs, ~78.7 CCU).

Enforces deterministic FP32, verified hashes, trajectory-level resume, and CCU logging.

Usage on Colab:
  python -m scripts.colab.run_stage1_colab \
      --output /content/drive/MyDrive/thesis_ada_colab/stage_1 \
      --data-root /content \
      --ccu-start 257.42
"""

import argparse
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.confirmation.run_unified_update import (
    DEFAULT_BUDGET_FRACTIONS,
    run_unified_package,
)
from src import select

EXPECTED_TRAIN_PARQUET_SHA256 = "694865d6b990e234804f01268586c41e88bcbbb75e20858432c05ad4081aca23"
EXPECTED_TEST_PARQUET_SHA256 = "98776c529bb146a9c791229df74a5cf076be9b43d82dbbd334b6a7788d73dc68"
DEFAULT_COLAB_TRIALS = (76964, 76967)
STAGE_1_CONDITIONS = ("input_rho_0", "input_rho_0.6", "input_rho_1.0")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> dict:
    res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    if res.returncode == 0:
        status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=False)
        return {"source": "git", "commit": res.stdout.strip(), "working_tree_dirty": bool(status.stdout.strip())}
    manifest_path = ROOT / "code_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        return {
            "source": "code_manifest.json",
            "commit": manifest.get("git_head"),
            "working_tree_dirty": manifest.get("working_tree_dirty"),
            "code_tree_sha256": manifest.get("code_tree_sha256"),
            "files_verified": len(manifest.get("files", {})),
        }
    return {"source": "unknown", "commit": None}


def nvidia_smi_info() -> dict:
    res = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,uuid,driver_version,memory.total,power.limit", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    return {
        "returncode": res.returncode,
        "summary": res.stdout.strip() if res.returncode == 0 else res.stderr.strip(),
    }


def configure_deterministic_fp32() -> dict:
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    return {
        "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "torch_num_threads": torch.get_num_threads(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cuda_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
    }


def count_completed(output_dir: Path) -> int:
    if not output_dir.exists():
        return 0
    return len(list(output_dir.glob("**/complete.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Persistent output directory (e.g. on Google Drive)")
    parser.add_argument("--data-root", type=Path, default=Path("/content"), help="Path containing dataset files")
    parser.add_argument("--trials", nargs="+", type=int, default=list(DEFAULT_COLAB_TRIALS), help="Confirmation trials to run")
    parser.add_argument("--ccu-start", type=float, default=None, help="Initial Colab Compute Units available")
    parser.add_argument("--no-resume", action="store_true", help="Disable trajectory resume")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    log_file = args.output / "run_stage1_colab.log"
    tee = subprocess.Popen(["tee", "-a", str(log_file)], stdin=subprocess.PIPE, text=True)

    class TeeStream:
        def __init__(self, orig, pipe):
            self.orig = orig
            self.pipe = pipe
        def write(self, s):
            self.orig.write(s)
            self.orig.flush()
            if self.pipe.stdin:
                self.pipe.stdin.write(s)
                self.pipe.stdin.flush()
        def flush(self):
            self.orig.flush()
            if self.pipe.stdin:
                self.pipe.stdin.flush()

    sys.stdout = TeeStream(sys.stdout, tee)
    sys.stderr = TeeStream(sys.stderr, tee)

    trials = args.trials
    print(f"=== Colab Stage 1 Confirmation Runner (Trials {trials}) ===")
    print(f"Timestamp: {datetime.datetime.now().isoformat()}")
    print(f"PyTorch version: {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for Colab confirmation execution.")
    print(f"Device name: {torch.cuda.get_device_name(0)}")

    env_config = configure_deterministic_fp32()
    print("Deterministic FP32 environment configured:")
    print(json.dumps(env_config, indent=2))

    gpu_info = nvidia_smi_info()
    print("nvidia-smi summary:")
    print(gpu_info.get("summary"))

    # Resolve parquets
    train_candidates = [
        args.data_root / "cifar100/train-00000-of-00001.parquet",
        *args.data_root.glob("**/train-00000-of-00001.parquet"),
    ]
    train_parquet = next((p for p in train_candidates if p.exists()), None)
    if train_parquet is None:
        raise FileNotFoundError(f"train-00000-of-00001.parquet not found under {args.data_root}")

    test_candidates = [
        args.data_root / "cifar100/test-00000-of-00001.parquet",
        *args.data_root.glob("**/test-00000-of-00001.parquet"),
    ]
    test_parquet = next((p for p in test_candidates if p.exists()), None)
    if test_parquet is None:
        raise FileNotFoundError(f"test-00000-of-00001.parquet not found under {args.data_root}")

    print(f"Verifying dataset SHA-256 digests...")
    train_sha = sha256(train_parquet)
    if train_sha != EXPECTED_TRAIN_PARQUET_SHA256:
        raise ValueError(f"Train parquet hash mismatch: {train_sha} != {EXPECTED_TRAIN_PARQUET_SHA256}")
    test_sha = sha256(test_parquet)
    if test_sha != EXPECTED_TEST_PARQUET_SHA256:
        raise ValueError(f"Test parquet hash mismatch: {test_sha} != {EXPECTED_TEST_PARQUET_SHA256}")
    print(f"Parquet hashes verified OK (Train: {train_sha[:10]}..., Test: {test_sha[:10]}...).")

    # Locate and verify assets for all trials
    trial_assets = {}
    for trial in trials:
        idx = trial - 76960 + 1
        split_name = f"confirmation_split_{idx:02d}_{trial}"
        checkpoint = ROOT / f"results/cifar_source_validation/learning_rate/{split_name}/lr_0.003/source_2000/best.pt"
        source_manifest = ROOT / f"results/cifar_data_design/thesis/trial_{trial}/split_ids.npz"
        update_manifest = ROOT / f"results/cifar_data_design/thesis/trial_{trial}/update_development_main_pool_ids.npz"

        if not checkpoint.exists():
            raise FileNotFoundError(f"Missing confirmation checkpoint for {trial}: {checkpoint}")
        if not source_manifest.exists():
            raise FileNotFoundError(f"Missing source manifest for {trial}: {source_manifest}")
        if not update_manifest.exists():
            raise FileNotFoundError(f"Missing update manifest for {trial}: {update_manifest}")

        trial_assets[trial] = {
            "checkpoint": checkpoint,
            "source_manifest": source_manifest,
            "update_manifest": update_manifest,
        }
        print(f"Trial {trial} verified: checkpoint {sha256(checkpoint)[:10]}..., manifest {sha256(source_manifest)[:10]}...")

    colab_meta = {
        "trials": list(trials),
        "conditions": list(STAGE_1_CONDITIONS),
        "methods": list(select.D20_METHODS),
        "regimes": ["source_plus_acquired", "acquired_only"],
        "arms": ["equal", "iw", "mis", "mis_split"],
        "budgets_fractional": list(DEFAULT_BUDGET_FRACTIONS),
        "ccu_start": args.ccu_start,
        "start_iso": datetime.datetime.now().isoformat(),
        "git": git_commit(),
        "gpu": gpu_info,
        "env": env_config,
        "train_parquet_sha256": train_sha,
        "test_parquet_sha256": test_sha,
    }
    (args.output / "colab_run_metadata.json").write_text(json.dumps(colab_meta, indent=2) + "\n")

    total_expected = len(trials) * len(STAGE_1_CONDITIONS) * 250
    completed_before = count_completed(args.output)
    print(f"\nTotal planned trajectories across {len(trials)} trials: {total_expected}")
    print(f"Already completed: {completed_before}/{total_expected}\n")

    start_time = time.time()
    pkg_count = len(trials) * len(STAGE_1_CONDITIONS)
    curr_pkg = 0

    for trial in trials:
        assets = trial_assets[trial]
        for condition in STAGE_1_CONDITIONS:
            curr_pkg += 1
            pkg_out = args.output / f"trial_{trial}_{condition}"
            print(f"\n========================================================")
            print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Package {curr_pkg}/{pkg_count}: Trial {trial} | Condition {condition}")
            print(f"Output folder: {pkg_out}")
            print(f"========================================================", flush=True)

            pkg_start = time.time()
            run_unified_package(
                train_parquet=train_parquet,
                source_manifest=assets["source_manifest"],
                update_manifest=assets["update_manifest"],
                checkpoint=assets["checkpoint"],
                output=pkg_out,
                trial=trial,
                condition=condition,
                budget_fractions=DEFAULT_BUDGET_FRACTIONS,
                methods=select.D20_METHODS,
                regimes=["source_plus_acquired", "acquired_only"],
                arms=["equal", "iw", "mis", "mis_split"],
                device="cuda",
                resume=not args.no_resume,
                test_parquet=test_parquet,
            )
            pkg_elapsed = time.time() - pkg_start
            done = count_completed(args.output)
            elapsed_total = time.time() - start_time
            traj_per_hr = ((done - completed_before) / max(1e-5, elapsed_total)) * 3600.0 if done > completed_before else 0.0
            rem_traj = total_expected - done
            eta_hrs = (rem_traj / max(1e-5, traj_per_hr)) if traj_per_hr > 0 else 0.0

            print(f"Package {curr_pkg}/{pkg_count} (Trial {trial} | {condition}) completed in {pkg_elapsed:.1f}s.")
            print(f"Progress: {done}/{total_expected} ({done/total_expected*100:.1f}%) | Throughput: {traj_per_hr:.1f} traj/hr | ETA: {eta_hrs:.2f} hrs", flush=True)

    total_elapsed = time.time() - start_time
    colab_meta["finish_iso"] = datetime.datetime.now().isoformat()
    colab_meta["total_wall_seconds"] = total_elapsed
    colab_meta["completed_trajectories"] = count_completed(args.output)
    (args.output / "colab_run_metadata.json").write_text(json.dumps(colab_meta, indent=2) + "\n")

    print(f"\n========================================================")
    print(f"Colab Stage 1 finished successfully in {total_elapsed/3600:.2f} hours.")
    print(f"Final completed count: {colab_meta['completed_trajectories']}/{total_expected}.")
    print(f"========================================================", flush=True)


if __name__ == "__main__":
    main()
