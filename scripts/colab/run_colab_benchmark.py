"""Google Colab verification and matched real-workload benchmark (A100 vs L4).

Usage on Colab (from repo root):
  # 1. Verify environment, hashes, CUDA determinism, and LabelOracle / R13 / acquired-only CUDA tests:
  python -m scripts.colab.run_colab_benchmark verify \
      --data-root /content/drive/MyDrive/thesis_ada_colab \
      --output /content/drive/MyDrive/thesis_ada_colab/benchmarks/a100_verify

  # 2. Run small matched real-checkpoint workload benchmark (8 trajectories to 512 steps):
  python -m scripts.colab.run_colab_benchmark benchmark \
      --data-root /content/drive/MyDrive/thesis_ada_colab \
      --output /content/drive/MyDrive/thesis_ada_colab/benchmarks/a100_bench \
      --ccu-start 338.29 --ccu-end 336.85
"""

import argparse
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
EXPECTED_PARQUET_SHA256 = "694865d6b990e234804f01268586c41e88bcbbb75e20858432c05ad4081aca23"
EXPECTED_DEVELOPMENT_CHECKPOINTS = {
    6960: ("source_split_01_6960", "06e00f899be95bd342ad807087c471b91d3434d3c848ea9a00aa93cff3f58375"),
    6961: ("source_split_02_6961", "b996462b283abafecb2f0726f0e0dec389b3af9b3d67ce51c351dd468fae7e36"),
    6962: ("source_split_03_6962", "92ee8a0f9afe0dac66465856b04064fec47ca9c350b4243e1522cc820b23762e"),
    6963: ("source_split_04_6963", "aa47d48153d9b9a8841524e6c2bf86034d2a3b9a7a1c860cab33426bddac7988"),
    6964: ("source_split_05_6964", "f9d2e22a295db2c922c8ce26883fd48836e708d3ef095eaeaa0a7692f2a088de"),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> dict:
    """Code identity. The Colab bundle has no .git folder, so the commit recorded at bundle build
    time is read from code_manifest.json, and every bundled code file is re-hashed against it."""
    res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False)
    if res.returncode == 0:
        return {"source": "git", "commit": res.stdout.strip()}
    manifest_path = ROOT / "code_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError("No .git folder and no code_manifest.json; rebuild the bundle")
    manifest = json.loads(manifest_path.read_text())
    mismatched = [rel for rel, digest in manifest["files"].items()
                  if not (ROOT / rel).exists() or sha256(ROOT / rel) != digest]
    if mismatched:
        raise ValueError(f"bundled code differs from code_manifest.json: {mismatched[:10]}")
    return {"source": "code_manifest.json", "commit": manifest["git_head"],
            "working_tree_dirty": manifest["working_tree_dirty"],
            "code_tree_sha256": manifest["code_tree_sha256"], "files_verified": len(manifest["files"])}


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
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {
        "precision": "FP32",
        "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
        "tf32_cudnn": torch.backends.cudnn.allow_tf32,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }


def resolve_paths(data_root: Path, trial: int = 6960) -> dict:
    """Resolve train parquet, manifests, and checkpoint from data_root or repo root."""
    parquet_candidates = [
        data_root / "train-00000-of-00001.parquet",
        data_root / "cifar100/train-00000-of-00001.parquet",
        *data_root.glob("**/train-00000-of-00001.parquet"),
    ]
    parquet = next((p for p in parquet_candidates if p.exists()), None)
    if parquet is None:
        raise FileNotFoundError(f"Could not find train-00000-of-00001.parquet under {data_root}")

    split_manifest = ROOT / f"results/cifar_data_design/thesis/trial_{trial}/split_ids.npz"
    if not split_manifest.exists():
        split_manifest = data_root / f"results/cifar_data_design/thesis/trial_{trial}/split_ids.npz"
    update_manifest = ROOT / f"results/cifar_data_design/thesis/trial_{trial}/update_development_main_pool_ids.npz"
    if not update_manifest.exists():
        update_manifest = data_root / f"results/cifar_data_design/thesis/trial_{trial}/update_development_main_pool_ids.npz"

    split_dir = EXPECTED_DEVELOPMENT_CHECKPOINTS[trial][0]
    ckpt_rel = Path(f"results/cifar_source_validation/learning_rate/{split_dir}/lr_0.003/source_2000/best.pt")
    checkpoint = ROOT / ckpt_rel if (ROOT / ckpt_rel).exists() else data_root / ckpt_rel
    return {
        "train_parquet": parquet,
        "source_manifest": split_manifest,
        "update_manifest": update_manifest,
        "checkpoint": checkpoint,
    }


def run_verify(args):
    args.output.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required on Google Colab but torch.cuda.is_available() is False")
    det = configure_deterministic_fp32()
    gpu = nvidia_smi_info()
    code_identity = git_commit()  # fail fast, before the slow test suite
    paths = resolve_paths(args.data_root, trial=6960)

    parquet_hash = sha256(paths["train_parquet"])
    if parquet_hash != EXPECTED_PARQUET_SHA256:
        raise ValueError(f"train_parquet SHA-256 mismatch: {parquet_hash} != {EXPECTED_PARQUET_SHA256}")

    verified_checkpoints = {}
    for trial in args.trials:
        t_paths = resolve_paths(args.data_root, trial=trial)
        ckpt_hash = sha256(t_paths["checkpoint"])
        expected_ckpt_hash = EXPECTED_DEVELOPMENT_CHECKPOINTS[trial][1]
        if ckpt_hash != expected_ckpt_hash:
            raise ValueError(f"checkpoint SHA-256 mismatch for trial {trial}: {ckpt_hash} != {expected_ckpt_hash}")
        verified_checkpoints[str(trial)] = {
            "checkpoint": str(t_paths["checkpoint"]),
            "checkpoint_sha256": ckpt_hash,
            "source_manifest_sha256": sha256(t_paths["source_manifest"]),
            "update_manifest_sha256": sha256(t_paths["update_manifest"]),
        }

    env = os.environ.copy()
    env["ACQUIRED_CHECK_DEVICE"] = "cuda"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    t0 = time.monotonic()
    pytest_run = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/test_acquired_only.py", "tests/test_direct_ratio.py",
         "tests/test_drift_modes_and_r13.py", "tests/test_runner_end_to_end.py", "-v"],
        cwd=ROOT, env=env, capture_output=True, text=True, check=False,
    )
    pytest_seconds = time.monotonic() - t0
    (args.output / "pytest_cuda.log").write_text(pytest_run.stdout + "\n" + pytest_run.stderr)
    if pytest_run.returncode != 0:
        raise RuntimeError(f"CUDA verification tests failed:\n{pytest_run.stdout}\n{pytest_run.stderr}")

    report = {
        "git_commit": code_identity,
        "python": sys.version,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "gpu_name": torch.cuda.get_device_name(0),
        "nvidia_smi": gpu,
        "determinism": det,
        "train_parquet_sha256": parquet_hash,
        "verified_checkpoints": verified_checkpoints,
        "pytest_cuda_passed": True,
        "pytest_seconds": pytest_seconds,
    }
    (args.output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def run_benchmark(args):
    """Run a small matched real-checkpoint workload benchmark on trial 6960, rho 1.

    Workload:
      - Cold feature extraction on 2,000 source + 2,500 pool rows (4,500 images at 112 px).
      - Budgets: 25, 1,000, and 2,500 labels.
      - Arms and regimes:
          1. source_plus_acquired Equal
          2. source_plus_acquired MIS
          3. acquired_only Equal (acquired-only MIS skipped: with n_S = 0, beta = 1 and every weight is 1)
      - Total: 3 budgets x 3 arms = 9 trajectories of 512 steps.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the Colab GPU benchmark")
    det = configure_deterministic_fp32()
    code_identity = git_commit()
    paths = resolve_paths(args.data_root, trial=6960)
    parquet_hash = sha256(paths["train_parquet"])
    if parquet_hash != EXPECTED_PARQUET_SHA256:
        raise ValueError(f"train_parquet SHA-256 mismatch: {parquet_hash}")
    checkpoint_hash = sha256(paths["checkpoint"])
    if checkpoint_hash != EXPECTED_DEVELOPMENT_CHECKPOINTS[6960][1]:
        raise ValueError(f"checkpoint SHA-256 mismatch for trial 6960: {checkpoint_hash}")
    run_dir = args.output / "workload_trial_6960_rho_1"

    cmd = [
        sys.executable, "-m", "scripts.cifar_source_validation.validate_weighted_update",
        str(paths["train_parquet"]),
        str(paths["source_manifest"]),
        str(paths["update_manifest"]),
        str(paths["checkpoint"]),
        str(run_dir),
        "--condition", "input_rho_1",
        "--budgets", "25", "1000", "2500",
        "--rates", "0.001",
        "--steps", "1", "4", "8", "16", "32", "64", "128", "256", "512",
        "--arms", "equal", "mis",
        "--regimes", "source_plus_acquired", "acquired_only",
        "--skip-acquired-only-mis",
        "--device", "cuda",
        "--resume",
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output / "benchmark_stdout.log"
    t0 = time.monotonic()
    # Stream the runner's output live into the notebook and into the persistent log.
    with log_path.open("a") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        returncode = proc.wait()
    total_wall_seconds = time.monotonic() - t0
    if returncode != 0:
        raise RuntimeError(f"Benchmark workload failed (exit {returncode}); see {log_path}")
    failures = sorted(str(p.relative_to(run_dir)) for p in run_dir.rglob("failure.json"))
    if failures:
        raise RuntimeError(f"Benchmark trajectories failed: {failures}; see {log_path}")

    budgets = (25, 1000, 2500)
    trajectories = []
    for budget in budgets:
        # source_plus_acquired: equal and mis
        for arm in ("equal", "mis"):
            t_dir = run_dir / f"acquired_{budget:04}" / "source_plus_acquired" / f"{arm}_lr_0.001"
            evals = [json.loads(line) for line in (t_dir / "evaluations.jsonl").read_text().splitlines()]
            complete = json.loads((t_dir / "complete.json").read_text())
            traj_sec = evals[-1]["elapsed_seconds"]
            trajectories.append({
                "budget": budget,
                "regime": "source_plus_acquired",
                "arm": arm,
                "steps": complete["steps"],
                "trajectory_seconds": traj_sec,
                "seconds_per_step": traj_sec / complete["steps"],
                "step512_target_loss": evals[-1]["target_loss"],
                "step512_target_accuracy": evals[-1]["target_accuracy"],
            })
        # acquired_only: equal only (MIS omitted as mathematically identical)
        t_dir = run_dir / f"acquired_{budget:04}" / "acquired_only" / "equal_lr_0.001"
        evals = [json.loads(line) for line in (t_dir / "evaluations.jsonl").read_text().splitlines()]
        complete = json.loads((t_dir / "complete.json").read_text())
        traj_sec = evals[-1]["elapsed_seconds"]
        trajectories.append({
            "budget": budget,
            "regime": "acquired_only",
            "arm": "equal",
            "steps": complete["steps"],
            "trajectory_seconds": traj_sec,
            "seconds_per_step": traj_sec / complete["steps"],
            "step512_target_loss": evals[-1]["target_loss"],
            "step512_target_accuracy": evals[-1]["target_accuracy"],
        })

    spa_sec = [t["trajectory_seconds"] for t in trajectories if t["regime"] == "source_plus_acquired"]
    ao_sec = [t["trajectory_seconds"] for t in trajectories if t["regime"] == "acquired_only"]
    sum_traj_sec = sum(t["trajectory_seconds"] for t in trajectories)
    overhead_sec = max(0.0, total_wall_seconds - sum_traj_sec)

    mean_spa_sec = float(np.mean(spa_sec))
    mean_ao_sec = float(np.mean(ao_sec))
    # Stage B repeat block = 210 source_plus_acquired Equal trajectories across 3 rho conditions
    stage_b_block_trajectories = 210
    stage_b_block_hours = (3 * overhead_sec + stage_b_block_trajectories * mean_spa_sec) / 3600.0

    ccu_summary = {}
    if args.ccu_start is not None and args.ccu_end is not None:
        ccu_used = float(args.ccu_start - args.ccu_end)
        ccu_per_hour = ccu_used / (total_wall_seconds / 3600.0) if total_wall_seconds > 0 else None
        ccu_summary = {
            "ccu_start": args.ccu_start,
            "ccu_end": args.ccu_end,
            "ccu_used": ccu_used,
            "measured_ccu_per_hour": ccu_per_hour,
            "measured_ccu_per_trajectory_avg": ccu_used / len(trajectories),
            "projected_ccu_per_210_trajectory_stage_b_repeat": (
                ccu_per_hour * stage_b_block_hours if ccu_per_hour is not None else None
            ),
        }

    summary = {
        "git_commit": code_identity,
        "train_parquet_sha256": parquet_hash,
        "checkpoint_6960_sha256": checkpoint_hash,
        "gpu_name": torch.cuda.get_device_name(0),
        "nvidia_smi": nvidia_smi_info(),
        "determinism": det,
        "total_wall_seconds": total_wall_seconds,
        "feature_and_setup_overhead_seconds": overhead_sec,
        "num_trajectories": len(trajectories),
        "mean_source_plus_acquired_seconds": mean_spa_sec,
        "mean_source_plus_acquired_seconds_per_step": mean_spa_sec / 512.0,
        "mean_acquired_only_seconds": mean_ao_sec,
        "mean_acquired_only_seconds_per_step": mean_ao_sec / 512.0,
        "projected_stage_b_repeat_block_210_trajectories_hours": stage_b_block_hours,
        "projected_stage_b_full_1050_trajectories_hours": 5.0 * stage_b_block_hours,
        "ccu": ccu_summary,
        "trajectories": trajectories,
    }
    (args.output / "benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ver = sub.add_parser("verify", help="Verify GPU, CUDA determinism, dataset/checkpoint hashes, and tests")
    p_ver.add_argument("--data-root", type=Path, required=True)
    p_ver.add_argument("--output", type=Path, required=True)
    p_ver.add_argument("--trials", type=int, nargs="+", default=[6960, 6961, 6962, 6963, 6964])

    p_bench = sub.add_parser("benchmark", help="Run matched 8-trajectory real-checkpoint benchmark")
    p_bench.add_argument("--data-root", type=Path, required=True)
    p_bench.add_argument("--output", type=Path, required=True)
    p_bench.add_argument("--ccu-start", type=float, default=None, help="Available CCU before benchmark")
    p_bench.add_argument("--ccu-end", type=float, default=None, help="Available CCU after benchmark")

    args = parser.parse_args()
    if args.command == "verify":
        run_verify(args)
    elif args.command == "benchmark":
        run_benchmark(args)


if __name__ == "__main__":
    main()
