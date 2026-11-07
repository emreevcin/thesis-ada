#!/usr/bin/env python3
"""Stage 1: Uniform Input Drift Confirmation Runner (D-20).

Conditions:
  - input_rho_0
  - input_rho_0.6
  - input_rho_1.0

Acquisition methods (7):
  - random
  - entropy
  - maxherding_conditioned
  - maxherding_unconditioned
  - badge
  - clue
  - uherding_pool_bw (explicit adapted 15-NN pool bandwidth variant)

Update regimes & arms (5):
  - source_plus_acquired: equal, iw, mis, mis_split
  - acquired_only: equal

Budgets:
  - %1, %5, %10, %20, %40, %60, %80, %100 of the 2,500-image pool
  - Resolved integer label counts: 25, 125, 250, 500, 1000, 1500, 2000, 2500
  - %100 canonicalized under shared_full_pool/ (5 trajectories shared across all 7 selectors)
  - Total per package = 7 methods * 7 budgets * 5 arms + 5 canonical = 250 trajectories

Allocation (8 confirmation repeats, 6,000 trajectories total):
  - GB10 (CUDA FP32): 76960, 76961, 76962, 76963, 76964 (5 repeats = 15 pkgs = 3,750 traj)
  - Mac M3 Pro (MPS FP32): 76965, 76966 (2 repeats = 6 pkgs = 1,500 traj)
  - Colab A100 (CUDA FP32): 76967 (1 repeat = 3 pkgs = 750 traj)
"""

import argparse
import datetime
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.confirmation.run_unified_update import (
    DEFAULT_BUDGET_FRACTIONS,
    run_unified_package,
)
from src import select

STAGE_1_CONDITIONS = ("input_rho_0", "input_rho_0.6", "input_rho_1.0")
STAGE_1_REGIMES = ("source_plus_acquired", "acquired_only")
STAGE_1_ARMS = ("equal", "iw", "mis", "mis_split")

DEVICE_PRESETS = {
    "mac": {
        "trials": [76965, 76966],
        "device": "mps",
        "description": "Mac M3 Pro MPS FP32 (2 repeats = 1,500 trajectories)",
    },
    "gb10": {
        "trials": [76960, 76961, 76962, 76963],
        "device": "cuda",
        "description": "GB10 CUDA FP32 (4 repeats = 3,000 trajectories)",
    },
    "colab": {
        "trials": [76964, 76967],
        "device": "cuda",
        "description": "Colab A100 CUDA FP32 (2 repeats = 1,500 trajectories)",
    },
}

DEFAULT_PARQUET_SEARCH = [
    Path.home() / "Projects/active_learning_pipeline/image/.cache/hf/datasets--uoft-cs--cifar100/snapshots/aadb3af77e9048adbea6b47c21a81e47dd092ae5/cifar100",
    Path.home() / "al_0073/image/.cache/hf/datasets--uoft-cs--cifar100/snapshots/aadb3af77e9048adbea6b47c21a81e47dd092ae5/cifar100",
    Path("/content/cifar100"),
    ROOT / "data",
]


def find_parquet(name: str) -> Path:
    for base in DEFAULT_PARQUET_SEARCH:
        candidate = base / name
        if candidate.exists():
            return candidate
    matches = [p for p in Path.home().glob(f"**/{name}") if "cifar100" in str(p)]
    if matches:
        return matches[0]
    raise FileNotFoundError(f"Could not locate {name}")


def count_completed_trajectories(output_dir: Path) -> int:
    if not output_dir.exists():
        return 0
    return len(list(output_dir.glob("**/complete.json")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=list(DEVICE_PRESETS.keys()), default=None,
                        help="Device allocation preset (mac, gb10, colab)")
    parser.add_argument("--trials", nargs="+", type=int, default=None,
                        help="Explicit trial numbers (e.g. 76965 76966)")
    parser.add_argument("--device", default=None, choices=["cuda", "mps", "cpu"],
                        help="PyTorch device (defaults to preset device)")
    parser.add_argument("--conditions", nargs="+", default=list(STAGE_1_CONDITIONS),
                        help="Drift conditions to run")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/confirmation/stage_1")
    parser.add_argument("--train-parquet", type=Path, default=None)
    parser.add_argument("--test-parquet", type=Path, default=None)
    parser.add_argument("--stop-file", type=Path, default=Path.home() / "al_runs/STOP")
    parser.add_argument("--no-resume", action="store_true", help="Disable trajectory resume")
    args = parser.parse_args()

    if args.preset:
        preset_info = DEVICE_PRESETS[args.preset]
        trials = args.trials or preset_info["trials"]
        device = args.device or preset_info["device"]
        print(f"=== Stage 1 Runner: Preset [{args.preset}] ===")
        print(f"Preset config: {preset_info['description']}")
    else:
        if not args.trials:
            raise ValueError("Must provide either --preset or --trials")
        trials = args.trials
        device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        print(f"=== Stage 1 Runner: Custom Trials {trials} on {device} ===")

    train_parquet = args.train_parquet or find_parquet("train-00000-of-00001.parquet")
    test_parquet = args.test_parquet or find_parquet("test-00000-of-00001.parquet")
    resume = not args.no_resume

    print(f"Train Parquet: {train_parquet}")
    print(f"Test Parquet:  {test_parquet} (for unlabelled inventory forward pass only)")
    print(f"Device:        {device} (FP32 deterministic)")
    print(f"Methods (7):   {list(select.D20_METHODS)}")
    print(f"Regimes (2):   {STAGE_1_REGIMES}")
    print(f"Arms (4):      {STAGE_1_ARMS} (SPA: 4 arms, AO: equal only)")
    print(f"Conditions:    {args.conditions}")
    print(f"Trials:        {trials}")
    print(f"Output Root:   {args.output_root}")
    print(f"Stop File:     {args.stop_file}")

    args.output_root.mkdir(parents=True, exist_ok=True)

    total_expected = len(trials) * len(args.conditions) * 250
    start_time = time.time()

    packages = []
    for trial in trials:
        idx = trial - 76960 + 1
        split_name = f"confirmation_split_{idx:02d}_{trial}"
        checkpoint = ROOT / f"results/cifar_source_validation/learning_rate/{split_name}/lr_0.003/source_2000/best.pt"
        source_manifest = ROOT / f"results/cifar_data_design/thesis/trial_{trial}/split_ids.npz"
        update_manifest = ROOT / f"results/cifar_data_design/thesis/trial_{trial}/update_development_main_pool_ids.npz"

        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint missing for trial {trial}: {checkpoint}")
        if not source_manifest.exists():
            raise FileNotFoundError(f"Source manifest missing for trial {trial}: {source_manifest}")
        if not update_manifest.exists():
            raise FileNotFoundError(f"Update manifest missing for trial {trial}: {update_manifest}")

        for condition in args.conditions:
            pkg_output = args.output_root / f"trial_{trial}_{condition}"
            packages.append({
                "trial": trial,
                "condition": condition,
                "checkpoint": checkpoint,
                "source_manifest": source_manifest,
                "update_manifest": update_manifest,
                "output": pkg_output,
            })

    print(f"\nTotal planned packages: {len(packages)} ({total_expected} total trajectories)")
    completed_before = count_completed_trajectories(args.output_root)
    print(f"Already completed trajectories before launch: {completed_before}/{total_expected}\n")

    pkg_start_time = time.time()
    for pkg_idx, pkg in enumerate(packages, 1):
        if args.stop_file.exists():
            print(f"STOP file detected at {args.stop_file}. Terminating gracefully.", flush=True)
            sys.exit(0)

        trial = pkg["trial"]
        condition = pkg["condition"]
        pkg_out = pkg["output"]

        print(f"\n========================================================")
        print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Package {pkg_idx}/{len(packages)}: Trial {trial} | Condition {condition}")
        print(f"Output folder: {pkg_out}")
        print(f"========================================================", flush=True)

        package_start = time.time()
        try:
            summary = run_unified_package(
                train_parquet=train_parquet,
                source_manifest=pkg["source_manifest"],
                update_manifest=pkg["update_manifest"],
                checkpoint=pkg["checkpoint"],
                output=pkg_out,
                trial=trial,
                condition=condition,
                budget_fractions=DEFAULT_BUDGET_FRACTIONS,
                methods=select.D20_METHODS,
                regimes=STAGE_1_REGIMES,
                arms=STAGE_1_ARMS,
                device=device,
                resume=resume,
                test_parquet=test_parquet,
                stop_file=args.stop_file,
            )
            elapsed_pkg = time.time() - package_start
            completed_now = count_completed_trajectories(args.output_root)
            total_elapsed = time.time() - start_time
            rate_traj_hr = ((completed_now - completed_before) / max(1e-5, total_elapsed)) * 3600.0 if completed_now > completed_before else 0.0
            remaining_traj = total_expected - completed_now
            eta_hours = (remaining_traj / max(1e-5, rate_traj_hr)) if rate_traj_hr > 0 else 0.0

            print(f"Package {pkg_idx}/{len(packages)} complete in {elapsed_pkg:.1f}s.")
            print(f"Progress: {completed_now}/{total_expected} trajectories completed ({completed_now/total_expected*100:.1f}%).")
            if rate_traj_hr > 0:
                print(f"Effective throughput: {rate_traj_hr:.1f} traj/hr | Estimated time remaining: {eta_hours:.1f} hours ({eta_hours/24:.1f} days).", flush=True)

        except Exception as e:
            print(f"ERROR executing package Trial {trial} | {condition}: {e}", file=sys.stderr, flush=True)
            if args.stop_file.exists():
                print("STOP file detected. Exiting.", flush=True)
                sys.exit(0)
            raise

    total_time = time.time() - start_time
    completed_final = count_completed_trajectories(args.output_root)
    print(f"\n========================================================")
    print(f"All {len(packages)} packages processed in {total_time/3600:.2f} hours.")
    print(f"Total completed trajectories: {completed_final}/{total_expected}.")
    print(f"========================================================", flush=True)


if __name__ == "__main__":
    main()
