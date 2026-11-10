#!/usr/bin/env python3
"""Source Exposure Ablation Confirmation Runner: k=10 and k=20 (D-21).

Evaluates partial unseen exposure variants (limited_k10 and limited_k20) against the
zero-exposure baseline (k=0, identical to Stage 1 input_rho_1.0).

Experimental equivalence:
- Same 5 coarse classes, same target pool (rho=1.0, 2,500 images)
- Same evaluation sets (seen=200, unseen=1,000) and test inventory
- Same 7 acquisition methods: random, entropy, maxherding_conditioned, maxherding_unconditioned, badge, clue, uherding_pool_bw
- Same 8 budgets: %1, %5, %10, %20, %40, %60, %80, %100 (%100 canonicalized)
- Same 5 update arms: SPA Equal, SPA IW, SPA MIS, SPA MIS Split, AO Equal
- Total per variant = 5 repeats x 5 arms x 50 = 1,250 CNN trajectories.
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

EXPOSURE_VARIANTS = ("limited_k10", "limited_k20")
EXPOSURE_CONDITIONS = ("input_rho_1",)
EXPOSURE_REGIMES = ("source_plus_acquired", "acquired_only")
EXPOSURE_ARMS = ("equal", "iw", "mis", "mis_split")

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
    parser.add_argument("--variants", nargs="+", choices=list(EXPOSURE_VARIANTS), default=list(EXPOSURE_VARIANTS),
                        help="Exposure variants to run (limited_k10, limited_k20, or both)")
    parser.add_argument("--preset", choices=list(DEVICE_PRESETS.keys()), default=None,
                        help="Device allocation preset")
    parser.add_argument("--trials", nargs="+", type=int, default=None,
                        help="Explicit trial numbers (e.g. 76960 76961)")
    parser.add_argument("--device", default=None, choices=["cuda", "mps", "cpu"],
                        help="PyTorch device")
    parser.add_argument("--condition", default="input_rho_1",
                        help="Drift condition (default: input_rho_1, corresponding to rho=1.0 unseen shift)")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/confirmation/source_exposure")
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
        print(f"=== Source Exposure Runner: Preset [{args.preset}] ===")
        print(f"Preset config: {preset_info['description']}")
    else:
        if not args.trials:
            raise ValueError("Must provide either --preset or --trials")
        trials = args.trials
        device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        print(f"=== Source Exposure Runner: Custom Trials {trials} on {device} ===")

    configure_determinism(device)
    train_parquet = args.train_parquet or find_parquet("train-00000-of-00001.parquet")
    test_parquet = args.test_parquet or find_parquet("test-00000-of-00001.parquet")
    resume = not args.no_resume

    selected_methods = tuple(args.methods) if args.methods else select.D20_METHODS
    print(f"Variants (k-shot): {args.variants}")
    print(f"Condition:        {args.condition}")
    print(f"Regimes (2):      {EXPOSURE_REGIMES}")
    print(f"Arms (5 total):   SPA: {EXPOSURE_ARMS}, AO: equal")
    print(f"Train Parquet:    {train_parquet}")
    print(f"Test Parquet:     {test_parquet}")
    print(f"Device:           {device} (FP32 deterministic)")
    print(f"Methods ({len(selected_methods)}):      {list(selected_methods)}")
    print(f"Trials:           {trials}")
    print(f"Output Root:      {args.output_root}")
    print(f"Stop File:        {args.stop_file}")

    args.output_root.mkdir(parents=True, exist_ok=True)

    total_expected = len(trials) * len(args.variants) * 250
    start_time = time.time()

    packages = []
    for variant in args.variants:
        for trial in trials:
            idx = trial - 76960 + 1
            split_name = f"confirmation_split_{idx:02d}_{trial}"
            checkpoint = ROOT / f"results/cifar_source_validation/learning_rate/{variant}/{split_name}/lr_0.003/source_2000/best.pt"
            source_manifest = ROOT / f"results/cifar_data_design/{variant}/trial_{trial}/split_ids.npz"
            update_manifest = ROOT / f"results/cifar_data_design/{variant}/trial_{trial}/update_development_main_pool_ids.npz"

            if not source_manifest.exists():
                raise FileNotFoundError(f"Source manifest missing for {variant} trial {trial}: {source_manifest}")
            if not update_manifest.exists():
                raise FileNotFoundError(f"Update manifest missing for {variant} trial {trial}: {update_manifest}")

            pkg_output = args.output_root / f"trial_{trial}_{variant}_{args.condition}"
            packages.append({
                "trial": trial,
                "variant": variant,
                "condition": args.condition,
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
        variant = pkg["variant"]
        condition = pkg["condition"]
        pkg_out = pkg["output"]
        checkpoint = pkg["checkpoint"]

        print(f"\n========================================================")
        print(f"[{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] Package {pkg_idx}/{len(packages)}: {variant} | Trial {trial} | Condition {condition}")
        print(f"Checkpoint: {checkpoint}")
        print(f"Output folder: {pkg_out}")
        print(f"========================================================", flush=True)

        if not checkpoint.exists():
            print(f"WARNING: Checkpoint {checkpoint} does not exist yet. Please train with train_exposure_checkpoints.py before running.", file=sys.stderr)
            continue

        package_start = time.time()
        try:
            run_unified_package(
                train_parquet=train_parquet,
                source_manifest=pkg["source_manifest"],
                update_manifest=pkg["update_manifest"],
                checkpoint=checkpoint,
                output=pkg_out,
                trial=trial,
                condition=condition,
                budget_fractions=tuple(args.budget_fractions) if args.budget_fractions else DEFAULT_BUDGET_FRACTIONS,
                methods=tuple(args.methods) if args.methods else select.D20_METHODS,
                regimes=EXPOSURE_REGIMES,
                arms=EXPOSURE_ARMS,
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
