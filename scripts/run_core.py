"""Unified execution runner for Experiment 1: Core conditions, Controls, and Source Exposure (k=0,10,20)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src import select
from src.audit import DEFAULT_BUDGET_FRACTIONS
from src.data import ROOT, find_parquet, trial_paths
from src.runner import DEFAULT_ARMS, REGIMES, run_unified_package
from src.train import (
    MILESTONES,
    configure_determinism,
    install_stop_signal_handlers,
    resolve_device,
)
from src.weights import FIXED_SHARE_ARMS

STAGE_1_CONDITIONS = ("input_rho_0", "input_rho_0.6", "input_rho_1.0")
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
EXPOSURE_VARIANTS = ("k10", "k20")
ALL_UPDATE_ARMS = DEFAULT_ARMS + tuple(FIXED_SHARE_ARMS.keys())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=["stage1", "stage2", "exposure", "custom"], required=True)
    parser.add_argument("--trials", nargs="+", type=int, default=[76960, 76961, 76962, 76963, 76964])
    parser.add_argument("--conditions", nargs="+", default=None)
    parser.add_argument("--variants", nargs="+", choices=list(EXPOSURE_VARIANTS), default=list(EXPOSURE_VARIANTS))
    parser.add_argument("--substage", choices=["full", "2a", "2b"], default="full")
    parser.add_argument("--methods", nargs="+", choices=list(select.METHODS), default=list(select.METHODS))
    parser.add_argument("--regimes", nargs="+", choices=list(REGIMES), default=list(REGIMES))
    parser.add_argument("--arms", nargs="+", choices=list(ALL_UPDATE_ARMS), default=None)
    parser.add_argument("--budget-fractions", nargs="+", type=float, default=list(DEFAULT_BUDGET_FRACTIONS))
    parser.add_argument("--budgets", nargs="+", type=int, default=None)
    parser.add_argument("--milestones", nargs="+", type=int, default=list(MILESTONES))
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--no-test-parquet", action="store_true")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-final-checkpoint", action="store_true")
    parser.add_argument("--allow-equivalent-rerun", action="store_true")
    parser.add_argument("--stop-file", type=Path, default=None)
    parser.add_argument("--source-manifest", type=Path, default=None)
    parser.add_argument("--update-manifest", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()

    install_stop_signal_handlers()
    device = resolve_device(args.device)
    torch.set_num_threads(1)
    configure_determinism(device)

    train_parquet = find_parquet("train-00000-of-00001.parquet", args.data_dir)
    test_parquet = None if args.no_test_parquet else find_parquet("test-00000-of-00001.parquet", args.data_dir)

    if args.experiment == "custom":
        if not (args.source_manifest and args.update_manifest and args.checkpoint and args.output_root and args.conditions):
            parser.error("--experiment custom requires --source-manifest, --update-manifest, --checkpoint, --output-root, and --conditions")
        if len(args.trials) != 1 or len(args.conditions) != 1:
            parser.error("--experiment custom writes a single package and expects one --trials value and one --conditions value")
        run_unified_package(
            train_parquet=train_parquet,
            test_parquet=test_parquet,
            source_manifest=args.source_manifest,
            update_manifest=args.update_manifest,
            checkpoint=args.checkpoint,
            output=args.output_root,
            trial=args.trials[0],
            condition=args.conditions[0],
            budget_fractions=tuple(args.budget_fractions),
            explicit_budgets=args.budgets,
            methods=tuple(args.methods),
            regimes=tuple(args.regimes),
            arms=tuple(args.arms or DEFAULT_ARMS),
            milestones=tuple(args.milestones),
            device=device,
            resume=not args.no_resume,
            allow_equivalent_rerun=args.allow_equivalent_rerun,
            stop_file=args.stop_file,
            save_final_checkpoint=not args.no_final_checkpoint,
        )
        return

    jobs = []
    if args.experiment == "stage1":
        out_base = args.output_root or (ROOT / "results/core/stage1")
        conds = tuple(args.conditions or STAGE_1_CONDITIONS)
        for trial in args.trials:
            for cond in conds:
                jobs.append(("k0", trial, cond, out_base / f"trial_{trial}_{cond}"))
    elif args.experiment == "stage2":
        out_base = args.output_root or (ROOT / "results/core/stage2")
        conds = tuple(args.conditions or STAGE_2_CONDITIONS)
        for trial in args.trials:
            for cond in conds:
                jobs.append(("k0", trial, cond, out_base / f"trial_{trial}_{cond}"))
    else:
        out_base = args.output_root or (ROOT / "results/core/exposure")
        conds = tuple(args.conditions or ("input_rho_1",))
        for variant in args.variants:
            for trial in args.trials:
                for cond in conds:
                    jobs.append((variant, trial, cond, out_base / f"trial_{trial}_{variant}_{cond}"))

    if args.arms is not None:
        regimes, arms = tuple(args.regimes), tuple(args.arms)
    elif args.experiment == "stage2" and args.substage == "2a":
        regimes, arms = ("source_plus_acquired", "acquired_only"), ("equal",)
    elif args.experiment == "stage2" and args.substage == "2b":
        regimes, arms = ("source_plus_acquired",), ("iw", "mis", "mis_split")
    else:
        regimes, arms = tuple(args.regimes), DEFAULT_ARMS

    for variant, trial, cond, out_dir in jobs:
        src_manifest, upd_manifest, ckpt = trial_paths(trial, variant, root=ROOT)
        if not ckpt.exists():
            raise FileNotFoundError(f"Missing source checkpoint: {ckpt}")
        run_unified_package(
            train_parquet=train_parquet,
            test_parquet=test_parquet,
            source_manifest=src_manifest,
            update_manifest=upd_manifest,
            checkpoint=ckpt,
            output=out_dir,
            trial=trial,
            condition=cond,
            budget_fractions=tuple(args.budget_fractions),
            explicit_budgets=args.budgets,
            methods=tuple(args.methods),
            regimes=regimes,
            arms=arms,
            milestones=tuple(args.milestones),
            device=device,
            resume=not args.no_resume,
            allow_equivalent_rerun=args.allow_equivalent_rerun,
            stop_file=args.stop_file,
            save_final_checkpoint=not args.no_final_checkpoint,
        )


if __name__ == "__main__":
    main()
