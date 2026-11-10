#!/usr/bin/env python3
"""Write the priority queue of package jobs for the official-test rerun on one host.

Each job is one package: one seed x one condition (x one exposure level), all seven acquisition
functions, eight budgets and five update arms = 250 trajectories. A seed is assigned to exactly one
host, so every compared arm, condition and budget of a repeat runs on the same device type.

Priority (earlier tiers finish first; within a tier the seeds alternate so that N grows evenly):
  1. Source exposure k = 10, 20 for seeds that have no complete exposure run (--exposure-first).
  2. Uniform input drift rho = 1, then rho = 0 and rho = 0.6 (Stage 1).
  3. posterior_swap, input_class_dependent, label_common_10 and its control (Stage 2 core).
  4. Source exposure k = 10, 20 for the remaining seeds.
  5. The other ten label-shift conditions (Stage 2 remainder), without final checkpoints.
"""

import argparse
import json
from pathlib import Path

OUT = "results/confirmation_repaired"
STAGE2_CORE = ("posterior_swap", "input_class_dependent", "label_common_10", "label_common_10_control")
STAGE2_REST = ("label_rare_10", "label_rare_10_control", "label_common_5", "label_common_5_control",
               "label_rare_5", "label_rare_5_control", "label_common_2", "label_common_2_control",
               "label_rare_2", "label_rare_2_control")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", nargs="+", type=int, required=True)
    parser.add_argument("--exposure-first", nargs="*", type=int, default=[])
    parser.add_argument("--train-parquet", required=True)
    parser.add_argument("--test-parquet", required=True)
    parser.add_argument("--no-checkpoints", action="store_true", help="never write final checkpoints on this host")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    common = ["--device", "cuda", "--train-parquet", args.train_parquet, "--test-parquet", args.test_parquet]
    jobs = []

    def add(job_id, runner, extra, output, checkpoint=True):
        checkpoint = checkpoint and not args.no_checkpoints
        jobs.append(dict(id=job_id, runner=runner, output=output, expected=250, checkpoint=checkpoint,
                         args=[*extra, *common, *([] if checkpoint else ["--no-final-checkpoint"])]))

    def exposure(trial):
        for variant in ("limited_k10", "limited_k20"):
            add(f"s3_{trial}_{variant}", "run_source_exposure.py",
                ["--trials", str(trial), "--variants", variant, "--output-root", f"{OUT}/source_exposure"],
                f"{OUT}/source_exposure/trial_{trial}_{variant}_input_rho_1")

    def stage1(trial, condition):
        add(f"s1_{trial}_{condition}", "run_stage1.py",
            ["--trials", str(trial), "--conditions", condition, "--output-root", f"{OUT}/stage_1"],
            f"{OUT}/stage_1/trial_{trial}_{condition}")

    def stage2(trial, condition, checkpoint=True):
        add(f"s2_{trial}_{condition}", "run_stage2.py",
            ["--substage", "full", "--trials", str(trial), "--conditions", condition, "--output-root", f"{OUT}/stage_2"],
            f"{OUT}/stage_2/trial_{trial}_{condition}", checkpoint)

    for trial in args.exposure_first:
        exposure(trial)
    for condition in ("input_rho_1.0", "input_rho_0", "input_rho_0.6"):
        for trial in args.trials:
            stage1(trial, condition)
    for condition in STAGE2_CORE:
        for trial in args.trials:
            stage2(trial, condition)
    for trial in args.trials:
        if trial not in args.exposure_first:
            exposure(trial)
    for condition in STAGE2_REST:
        for trial in args.trials:
            stage2(trial, condition, checkpoint=False)

    if len({j["id"] for j in jobs}) != len(jobs) or len({j["output"] for j in jobs}) != len(jobs):
        raise SystemExit("duplicate job id or output folder")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(jobs, indent=1) + "\n")
    tier1 = sum(j["expected"] for j in jobs if not any(c in j["id"] for c in STAGE2_REST if j["id"].endswith(c)))
    print(f"{len(jobs)} packages, {sum(j['expected'] for j in jobs)} trajectories ({tier1} before the Stage 2 remainder) -> {args.output}")


if __name__ == "__main__":
    main()
