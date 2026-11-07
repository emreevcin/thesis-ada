#!/usr/bin/env python3
"""Analyse Step 5 1024-step targeted pilot (54 trajectories).

Compares:
- LR 0.0003 at 256, 512, 1024 steps
- LR 0.0001 at 1024 steps
across 27 matched cells (3 development repeats x 3 rhos x 3 budgets [25, 500, 2500]).
"""
import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple


def t_interval_95(diffs: List[float]) -> Tuple[float, float, float]:
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0
    mean = sum(diffs) / n
    if n < 2:
        return mean, mean, mean
    var = sum((x - mean) ** 2 for x in diffs) / (n - 1)
    std = math.sqrt(var)
    # Student-t 95% critical values for df = n - 1
    t_crit = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}.get(n - 1, 1.96)
    hw = t_crit * std / math.sqrt(n)
    return mean, mean - hw, mean + hw


def load_evaluations(root: Path) -> List[dict]:
    records = []
    for eval_file in root.glob("**/evaluations.jsonl"):
        # Path structure: trial_XXXX_rho_Y/acquired_ZZZZ/source_plus_acquired/equal_lr_RATE/evaluations.jsonl
        parts = eval_file.parts
        trial_str = None
        rho_str = None
        budget_str = None
        rate_str = None
        for p in parts:
            if p.startswith("trial_") and "_rho_" in p:
                t_part, r_part = p.split("_rho_")
                trial_str = t_part.replace("trial_", "")
                rho_str = r_part
            elif p.startswith("acquired_"):
                budget_str = p.replace("acquired_", "").lstrip("0")
                if budget_str == "":
                    budget_str = "0"
            elif p.startswith("equal_lr_"):
                rate_str = p.replace("equal_lr_", "")

        if not (trial_str and rho_str and budget_str and rate_str):
            continue

        trial = int(trial_str)
        rho = float(rho_str)
        budget = int(budget_str)
        rate = float(rate_str)

        with eval_file.open() as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                step = row["step"]
                acc = row["target_accuracy"]
                ce = row["target_loss"]
                records.append({
                    "trial": trial,
                    "rho": rho,
                    "budget": budget,
                    "rate": rate,
                    "step": step,
                    "accuracy": acc,
                    "ce": ce,
                    "elapsed_seconds": row.get("elapsed_seconds", 0.0),
                })
    return records


def main():
    parser = argparse.ArgumentParser(description="Analyse Step 5 1024-step pilot.")
    parser.add_argument("pilot_dir", type=Path, help="Directory containing pilot outputs")
    parser.add_argument("--output-csv", type=Path, default=None)
    args = parser.parse_args()

    records = load_evaluations(args.pilot_dir)
    print(f"Loaded {len(records)} evaluation records from {args.pilot_dir}")

    # Index by (trial, rho, budget, rate, step)
    lookup = {}
    for r in records:
        key = (r["trial"], r["rho"], r["budget"], r["rate"], r["step"])
        lookup[key] = r

    # Defined candidate configurations
    candidates = [
        ("LR 0.0003 x 256", 0.0003, 256),
        ("LR 0.0003 x 512", 0.0003, 512),
        ("LR 0.0003 x 1024", 0.0003, 1024),
        ("LR 0.0001 x 1024", 0.0001, 1024),
    ]

    trials = sorted(set(r["trial"] for r in records))
    rhos = sorted(set(r["rho"] for r in records))
    budgets = sorted(set(r["budget"] for r in records))

    print(f"Trials: {trials}")
    print(f"Rhos: {rhos}")
    print(f"Budgets: {budgets}")

    # Print summary performance of each candidate
    print("\n### Candidate Summary Performance on Available Matched Cells")
    print(f"{'Candidate':<20} | {'Valid Cells':<12} | {'Acc (%)':<10} | {'Repeat Range':<15} | {'CE (nats)':<10} | {'Repeat Range':<15}")
    print("-" * 90)

    for name, rate, step in candidates:
        cells = []
        repeat_accs = {t: [] for t in trials}
        repeat_ces = {t: [] for t in trials}
        for t in trials:
            for rho in rhos:
                for b in budgets:
                    key = (t, rho, b, rate, step)
                    if key in lookup:
                        r = lookup[key]
                        cells.append(r)
                        repeat_accs[t].append(r["accuracy"])
                        repeat_ces[t].append(r["ce"])

        if not cells:
            print(f"{name:<20} | {'0/27':<12} | {'N/A':<10} | {'N/A':<15} | {'N/A':<10} | {'N/A':<15}")
            continue

        acc_mean = sum(c["accuracy"] for c in cells) / len(cells) * 100
        ce_mean = sum(c["ce"] for c in cells) / len(cells)

        rep_acc_means = [sum(accs) / len(accs) * 100 for accs in repeat_accs.values() if accs]
        rep_ce_means = [sum(ces) / len(ces) for ces in repeat_ces.values() if ces]

        acc_range_str = f"{min(rep_acc_means):.1f}-{max(rep_acc_means):.1f}" if rep_acc_means else "N/A"
        ce_range_str = f"{min(rep_ce_means):.3f}-{max(rep_ce_means):.3f}" if rep_ce_means else "N/A"

        print(f"{name:<20} | {f'{len(cells)}/27':<12} | {acc_mean:<10.2f} | {acc_range_str:<15} | {ce_mean:<10.4f} | {ce_range_str:<15}")

    # Paired comparisons
    comparisons = [
        ("LR 0.0003 x 256", "LR 0.0003 x 512", (0.0003, 256), (0.0003, 512)),
        ("LR 0.0003 x 512", "LR 0.0003 x 1024", (0.0003, 512), (0.0003, 1024)),
        ("LR 0.0003 x 512", "LR 0.0001 x 1024", (0.0003, 512), (0.0001, 1024)),
        ("LR 0.0001 x 1024", "LR 0.0003 x 1024", (0.0001, 1024), (0.0003, 1024)),
    ]

    print("\n### Paired Contrasts (Mean Difference & 95% t-interval over Repeats)")
    print(f"{'Contrast':<38} | {'$\Delta$ Acc (pp)':<18} | {'Reps Up':<8} | {'$\Delta$ CE (nats)':<20} | {'Reps Down':<9}")
    print("-" * 100)

    for name_a, name_b, (rate_a, step_a), (rate_b, step_b) in comparisons:
        rep_acc_diffs = []
        rep_ce_diffs = []
        for t in trials:
            diffs_acc = []
            diffs_ce = []
            for rho in rhos:
                for b in budgets:
                    key_a = (t, rho, b, rate_a, step_a)
                    key_b = (t, rho, b, rate_b, step_b)
                    if key_a in lookup and key_b in lookup:
                        diffs_acc.append((lookup[key_b]["accuracy"] - lookup[key_a]["accuracy"]) * 100)
                        diffs_ce.append(lookup[key_b]["ce"] - lookup[key_a]["ce"])
            if diffs_acc:
                rep_acc_diffs.append(sum(diffs_acc) / len(diffs_acc))
                rep_ce_diffs.append(sum(diffs_ce) / len(diffs_ce))

        if len(rep_acc_diffs) < 2:
            print(f"{f'{name_a} -> {name_b}':<38} | Incomplete data (need >= 2 repeats)")
            continue

        acc_mean, acc_low, acc_high = t_interval_95(rep_acc_diffs)
        ce_mean, ce_low, ce_high = t_interval_95(rep_ce_diffs)
        acc_up = sum(1 for d in rep_acc_diffs if d > 0)
        ce_down = sum(1 for d in rep_ce_diffs if d < 0)

        contrast_name = f"{name_a} -> {name_b}"
        acc_str = f"{acc_mean:+.2f} [{acc_low:+.2f}, {acc_high:+.2f}]"
        ce_str = f"{ce_mean:+.4f} [{ce_low:+.4f}, {ce_high:+.4f}]"

        print(f"{contrast_name:<38} | {acc_str:<18} | {f'{acc_up}/{len(rep_acc_diffs)}':<8} | {ce_str:<20} | {f'{ce_down}/{len(rep_ce_diffs)}':<9}")


if __name__ == "__main__":
    main()
