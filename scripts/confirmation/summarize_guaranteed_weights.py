#!/usr/bin/env python3
"""Summarize existing confirmation contrasts and full-update weights for D-33."""

import json
from pathlib import Path

import pandas as pd

from scripts.confirmation.analyze_confirmation import METHODS, SPA, budgets_for_pool, student_t_interval
from scripts.cifar_source_validation.validate_weighted_update import sha256

ROOT = Path(__file__).resolve().parents[2]
FROZEN_TABLES = ROOT / "results/summary/confirmation_repaired"
FROZEN_SCORING = ROOT / "results/confirmation_repaired_scoring"
OUTPUT = ROOT / "results/summary/share_sweep"
CONTRASTS = ("RQ2 mis-equal [SPA]", "RQ2 mis_split-equal [SPA]", "RQ2 mis-mis_split [SPA]")


def posterior_swap_selection():
    plan = json.loads((FROZEN_TABLES / "core_official_test/scoring_plan.json").read_text())
    rows = []
    for job in plan:
        if not job["job"].endswith("_posterior_swap"):
            continue
        package = ROOT / job["package"]
        for budget in budgets_for_pool(2500)[:-1]:
            records = [json.loads((package / method / f"acquired_{budget:04}" /
                                   "selection.json").read_text()) for method in METHODS]
            random_share = records[0]["changed_acquired_count"] / budget
            for record in records[1:]:
                share = record["changed_acquired_count"] / budget
                rows.append(dict(trial=record["trial"], method=record["method"], budget=budget,
                                 changed_share=share, random_changed_share=random_share,
                                 difference=share-random_share))
    table = pd.DataFrame(rows)
    table.to_csv(OUTPUT / "posterior_swap_changed_selection_by_seed.csv", index=False)
    result = [dict(method=method, **student_t_interval(frame.groupby("trial").difference.mean()))
              for method, frame in table.groupby("method")]
    pd.DataFrame(result).to_csv(OUTPUT / "posterior_swap_changed_selection_summary.csv", index=False)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    posterior_swap_selection()
    for metric in ("target_accuracy", "target_loss"):
        tables = [pd.read_csv(FROZEN_TABLES / f"{stage}_official_test/contrasts_{metric}.csv")
                  for stage in ("core", "label_shift")]
        combined = pd.concat(tables, ignore_index=True)
        combined = combined[combined.contrast.isin(CONTRASTS)]
        if not (combined.n_pairs == 5).all():
            raise ValueError("confirmation decomposition lacks all five pairs")
        combined.to_csv(OUTPUT / f"decomposition_{metric}_by_budget.csv", index=False)
    paths = [FROZEN_SCORING / f"{stage}_analysis/run_status.csv" for stage in ("core", "label_shift")]
    runs = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    keys = ["trial", "condition", "exposure", "method", "budget", "pool_size", "arm"]
    spa = runs[runs.regime == SPA].copy()
    if spa.duplicated(keys).any() or not (spa.status == "completed").all():
        raise ValueError("unexpected duplicate or incomplete confirmation run")
    spa["beta"] = spa.budget / (2000 + spa.budget)
    spa["alpha_over_beta"] = spa.alpha / spa.beta
    if (spa.loc[spa.arm == "equal", "alpha_over_beta"] - 1).abs().max() > 1e-12:
        raise ValueError("Equal share differs from beta")
    summaries = []
    group_keys = ["condition", "exposure", "method", "budget", "pool_size", "arm"]
    for group, frame in spa.groupby(group_keys):
        if len(frame) != 5:
            raise ValueError(f"expected five repeats in {group}")
        for metric in ("beta", "alpha", "alpha_over_beta", "ess_share"):
            summaries.append(dict(zip(group_keys, group), metric=metric,
                                  **student_t_interval(frame[metric])))
    pd.DataFrame(summaries).to_csv(OUTPUT / "existing_weight_shares_by_budget.csv", index=False)
    print(f"Summarized {len(spa)} SPA runs and {len(summaries)} weight summaries.")
    for p in paths:
        print(sha256(p), p.relative_to(ROOT))


if __name__ == "__main__":
    main()
