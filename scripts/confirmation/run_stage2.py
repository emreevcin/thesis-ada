#!/usr/bin/env python3
"""Stage 2: Non-Uniform Drift Confirmation Runner (D-21).

Supports Stage 2A (SPA Equal + AO Equal) and Stage 2B (Full Weighting: SPA IW, SPA MIS, SPA MIS Split)
across all 14 independent non-uniform drift conditions.

Conditions (14):
  - input_class_dependent
  - label_rare_2, label_rare_2_control
  - label_rare_5, label_rare_5_control
  - label_rare_10, label_rare_10_control
  - label_common_2, label_common_2_control
  - label_common_5, label_common_5_control
  - label_common_10, label_common_10_control
  - posterior_swap

Acquisition methods (7):
  - random, entropy, maxherding_conditioned, maxherding_unconditioned, badge, clue, uherding_pool_bw

Budgets (8):
  - %1, %5, %10, %20, %40, %60, %80, %100 of condition pool (%100 canonicalized under shared_full_pool/)

Update arms:
  - Stage 2A: SPA Equal + AO Equal (2 arms x 50 acq = 100 traj/cond/trial; 14 conds x 100 x 5 = 7,000 traj)
  - Stage 2B: SPA IW, SPA MIS, SPA MIS Split (3 arms x 50 acq = 150 traj/cond/trial; 14 conds x 150 x 5 = 10,500 traj)
  - Full Stage 2 (2A + 2B): all 5 arms (250 traj/cond/trial; 14 conds x 250 x 5 = 17,500 traj)
"""

import argparse
import datetime
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.cifar_source_validation.validate_weighted_update import (
    StopRequested,
    install_stop_signal_handlers,
)
from scripts.confirmation.run_unified_update import (
    DEFAULT_BUDGET_FRACTIONS,
    PackageLocked,
    STAGE_B_MILESTONES,
    add_common_execution_args,
    configure_determinism,
    count_completed_trajectories,
    find_parquet,
    run_unified_package,
)
from src import select

STAGE_2_CONDITIONS = (
    "input_class_dependent",
    "label_rare_2",
    "label_rare_2_control",
    "label_rare_5",
    "label_rare_5_control",
    "label_rare_10",
    "label_rare_10_control",
    "label_common_2",
    "label_common_2_control",
    "label_common_5",
    "label_common_5_control",
    "label_common_10",
    "label_common_10_control",
    "posterior_swap",
)

DEVICE_PRESETS = {
    "mac": {
        "trials": [76962],
        "device": "mps",
        "description": "Mac M3 Pro MPS FP32",
    },
    "gb10": {
        "trials": [76960, 76961],
        "device": "cuda",
        "description": "GB10 CUDA FP32",
    },
    "snake": {
        "trials": [76964],
        "device": "cuda",
        "description": "Snake RTX A6000 GPU 0 CUDA FP32",
    },
    "colab": {
        "trials": [76963],
        "device": "cuda",
        "description": "Colab A100 CUDA FP32",
    },
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--substage", choices=["2a", "2b", "full"], default="full",
                        help="Substage to run: '2a' (Equal only: SPA+AO), '2b' (Weighting: IW, MIS, MIS Split), or 'full' (all 5 arms)")
    parser.add_argument("--preset", choices=list(DEVICE_PRESETS.keys()), default=None,
                        help="Device allocation preset")
    parser.add_argument("--trials", nargs="+", type=int, default=None,
                        help="Explicit trial numbers (e.g. 76960 76961)")
    parser.add_argument("--device", default=None, choices=["cuda", "mps", "cpu"],
                        help="PyTorch device")
    parser.add_argument("--conditions", nargs="+", default=list(STAGE_2_CONDITIONS),
                        help="Drift conditions to run (default: all 14 Stage 2 conditions)")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/confirmation/stage_2")
    parser.add_argument("--train-parquet", type=Path, default=None)
    parser.add_argument("--test-parquet", type=Path, default=None)
    parser.add_argument("--stop-file", type=Path, default=Path.home() / "al_runs/STOP")
    parser.add_argument("--no-resume", action="store_true", help="Disable trajectory resume")
    parser.add_argument("--no-final-checkpoint", action="store_true",
                        help="Do not write final_model_step_*.pt (for hosts without disk space)")
    add_common_execution_args(parser)
    args = parser.parse_args()
    install_stop_signal_handlers()

    if args.preset:
        preset_info = DEVICE_PRESETS[args.preset]
        trials = args.trials or preset_info["trials"]
        device = args.device or preset_info["device"]
        print(f"=== Stage 2 Runner: Preset [{args.preset}] ===")
        print(f"Preset config: {preset_info['description']}")
    else:
        if not args.trials:
            raise ValueError("Must provide either --preset or --trials")
        trials = args.trials
        device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        print(f"=== Stage 2 Runner: Custom Trials {trials} on {device} ===")

    configure_determinism(device)

    # Determine regimes and arms based on substage
    if args.substage == "2a":
        regimes = ("source_plus_acquired", "acquired_only")
        arms = ("equal",)
        traj_per_condition = 100  # 50 SPA Equal + 50 AO Equal
    elif args.substage == "2b":
        regimes = ("source_plus_acquired",)
        arms = ("iw", "mis", "mis_split")
        traj_per_condition = 150  # 50 IW + 50 MIS + 50 MIS Split
    else:  # full
        regimes = ("source_plus_acquired", "acquired_only")
        arms = ("equal", "iw", "mis", "mis_split")
        traj_per_condition = 250  # 4 SPA arms x 50 + 1 AO Equal x 50

    train_parquet = args.train_parquet or find_parquet("train-00000-of-00001.parquet")
    test_parquet = args.test_parquet or find_parquet("test-00000-of-00001.parquet")
    resume = not args.no_resume

    selected_methods = tuple(args.methods) if args.methods else select.D20_METHODS
    print(f"Substage:      Stage {args.substage.upper()} ({traj_per_condition} traj/cond/trial)")
    print(f"Regimes:       {regimes}")
    print(f"Arms:          {arms}")
    print(f"Train Parquet: {train_parquet}")
    print(f"Test Parquet:  {test_parquet}")
    print(f"Device:        {device} (FP32 deterministic)")
    print(f"Methods ({len(selected_methods)}):   {list(selected_methods)}")
    print(f"Conditions:    {len(args.conditions)} conditions: {args.conditions}")
    print(f"Trials:        {trials}")
    print(f"Output Root:   {args.output_root}")
    print(f"Stop File:     {args.stop_file}")

    args.output_root.mkdir(parents=True, exist_ok=True)

    total_expected = len(trials) * len(args.conditions) * traj_per_condition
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

    locked_packages = 0
    for pkg_idx, pkg in enumerate(packages, 1):
        if args.stop_file.exists():
            print(f"STOP file detected at {args.stop_file}. Terminating gracefully.", flush=True)
            sys.exit(75)

        trial = pkg["trial"]
        condition = pkg["condition"]
        pkg_out = pkg["output"]

        print(f"\n========================================================")
        print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Package {pkg_idx}/{len(packages)}: Trial {trial} | Condition {condition}")
        print(f"Output folder: {pkg_out}")
        print(f"========================================================", flush=True)

        package_start = time.time()
        try:
            run_unified_package(
                train_parquet=train_parquet,
                source_manifest=pkg["source_manifest"],
                update_manifest=pkg["update_manifest"],
                checkpoint=pkg["checkpoint"],
                output=pkg_out,
                trial=trial,
                condition=condition,
                budget_fractions=tuple(args.budget_fractions) if args.budget_fractions else DEFAULT_BUDGET_FRACTIONS,
                methods=tuple(args.methods) if args.methods else select.D20_METHODS,
                regimes=regimes,
                arms=arms,
                milestones=tuple(args.milestones) if args.milestones else STAGE_B_MILESTONES,
                device=device,
                resume=resume,
                test_parquet=test_parquet,
                stop_file=args.stop_file,
                save_final_checkpoint=not args.no_final_checkpoint,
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
                print(f"Effective throughput: {rate_traj_hr:.1f} traj/hr | ETA: {eta_hours:.1f} hours ({eta_hours/24:.1f} days).", flush=True)

        except StopRequested as e:
            print(f"STOP requested, yielding: {e}", flush=True)
            sys.exit(75)
        except PackageLocked as e:
            print(f"SKIP locked package: {e}", flush=True)
            locked_packages += 1
            continue
        except Exception as e:
            print(f"ERROR executing package: {e}", file=sys.stderr, flush=True)
            raise

    total_time = time.time() - start_time
    completed_final = count_completed_trajectories(args.output_root)
    print("\n========================================================")
    print(f"All {len(packages)} packages processed in {total_time/3600:.2f} hours.")
    print(f"Total completed trajectories: {completed_final}/{total_expected}.")
    print("========================================================", flush=True)
    if locked_packages:
        print(f"{locked_packages} package(s) skipped because another process holds their lock.", flush=True)
        sys.exit(76)


if __name__ == "__main__":
    main()
