#!/usr/bin/env python3
"""Budget-averaged contrast summaries of the frozen official-test protocol (section 5).

For each contrast, seed, evaluated condition, exposure level and method, the paired differences are
averaged over (a) all budgets below the full pool and (b) budgets of at most 20 % of the pool; the
seed means are then summarised by the same nominal 95 % Student-t interval as the per-budget table
(thesis eq. 6.1). The paired differences come from the frozen `analyze_confirmation.py` functions,
imported unchanged; this file adds only the averaging step fixed in the protocol.

usage: python -m scripts.confirmation.budget_averaged_summary --runs-root R --scores S... --output-csv F
"""

import argparse
from pathlib import Path

import pandas as pd

from scripts.confirmation import analyze_confirmation as A

SELECTIONS = {"below_full_pool": lambda f: f < 1.0 - 1e-9, "at_most_20pct": lambda f: f <= 0.20 + 1e-9}


def difference_tables(values):
    """{contrast name: paired-difference table with columns trial, evaluated_condition, exposure, method, budget, d}."""
    tables = {}
    gains = A.acquisition_gains(values)
    for regime in (A.SPA, A.AO):
        tables[f"RQ1 gain over random [{regime}]"] = gains[gains["regime"] == regime]
    tables["RQ1 regime interaction (SPA gain - AO gain)"] = A.regime_interaction(gains)
    regimes = A.regime_contrast(values)
    tables["SPA - AO [equal]"] = regimes
    weighting = A.weighting_contrasts(values)
    for name, table in weighting.items():
        tables[f"RQ2 {name} [SPA]"] = table
    for name, table in [("SPA - AO [equal]", regimes)] + [(f"RQ2 {n}", t) for n, t in weighting.items()]:
        for level, diffs in A.exposure_differences(table).items():
            tables[f"exposure k={level} minus k=0 of {name}"] = diffs.assign(exposure=level)
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--scores", nargs="+", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()
    runs = A.collect_runs(A.discover_packages(args.runs_root), with_hash=True)
    scored = A.attach_scores(runs, pd.concat([pd.read_csv(p) for p in args.scores], ignore_index=True))
    # pool size of each (seed, evaluated condition, exposure): budgets are fractions of it
    pools = (scored.dropna(subset=["evaluated_condition"]).groupby(["trial", "evaluated_condition", "exposure"])["pool_size"]
             .agg(["min", "max"]))
    if (pools["min"] != pools["max"]).any():
        raise ValueError("more than one pool size for one seed and condition")
    pools = pools["min"].rename("pool").reset_index()
    rows = []
    for metric in ("target_accuracy", "target_loss"):
        for contrast, table in difference_tables(A._value_table(scored, metric)).items():
            t = table[["trial", "evaluated_condition", "exposure", "method", "budget", "d"]]
            if contrast.startswith("exposure"):   # budgets are those of the k = 0 package (same target pool)
                t = t.merge(pools[pools["exposure"] == 0].drop(columns="exposure"), on=["trial", "evaluated_condition"], how="left")
            else:
                t = t.merge(pools, on=["trial", "evaluated_condition", "exposure"], how="left")
            if t["pool"].isna().any():
                raise ValueError(f"{contrast}: pool size missing")
            t["fraction"] = t["budget"] / t["pool"]
            for selection, keep in SELECTIONS.items():
                part = t[keep(t["fraction"])]
                seed_means = part.groupby(["evaluated_condition", "exposure", "method", "trial"])["d"].agg(["mean", "count"]).reset_index()
                for (cond, exp, method), g in seed_means.groupby(["evaluated_condition", "exposure", "method"]):
                    rows.append(dict(contrast=contrast, metric=metric, budgets=selection, evaluated_condition=cond, exposure=exp,
                                     method=method, budgets_per_seed=int(g["count"].max()),
                                     **A.student_t_interval(g["mean"].tolist())))
    out = pd.DataFrame(rows)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output_csv, index=False)
    print(f"wrote {len(out)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()
