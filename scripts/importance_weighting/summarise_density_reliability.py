"""Summaries and figures for the Step 4B density reliability check.

Draws are first reduced to their median within each fitted density (trial, pair, setting, mode,
fold seed, fit seed). Tables then report the median over those fits and the range (min, max).

python -m scripts.importance_weighting.summarise_density_reliability
"""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/summary/importance_weighting/density_reliability"
FIGURES = ROOT / "figures/importance_weighting/density_reliability"
SETTING = ["dimension", "components", "covariance"]
FIT = ["trial", "pair", "condition", "split_seed", *SETTING, "fit_seed", "mode", "fold_seed"]
MODE_COLOURS = {"in_sample": "#D55E00", "cross_fit": "#0072B2"}
MODE_NAMES = {"in_sample": "fitted and scored on the same rows", "cross_fit": "5-fold cross-fitted"}
CONDITION_NAMES = {"null_source_halves": "Null: source halves", "null_pool_halves": "Null: rho 0 pool halves",
                   "train_vs_fresh": "Source vs rho 0 pool", "shift_0.6": "Shift rho 0.6", "shift_1": "Shift rho 1"}


def label(row):
    return f"{row.dimension}D {row.components}×{row.covariance}"


def main():
    records = pd.read_csv(ROOT / "results/importance_weighting/density_reliability/records.csv")
    failures = records[records.get("error").notna()] if "error" in records else records.iloc[:0]
    records = records[records["mis_alpha"].notna()].copy()
    records["fold_seed"] = records["fold_seed"].fillna(-1)
    records["alpha_ratio"] = records.mis_alpha / records.beta
    per_fit = records.groupby(FIT + ["budget"]).agg(
        beta=("beta", "first"), alpha_ratio=("alpha_ratio", "median"), ess=("mis_ess_share", "median"),
        top1=("mis_top1_share", "median"), iw_ess=("iw_ess_share", "median"),
        domain_auc=("domain_auc", "first"), gap=("mean_log_ratio_gap", "first"),
        s_ll=("s_ll_on_s", "first"), t_ll=("t_ll_on_t", "first")).reset_index()

    def summary(frame, keys, columns):
        grouped = frame.groupby(keys)
        parts = {f"{c}_{s}": grouped[c].agg(s) for c in columns for s in ("median", "min", "max")}
        return pd.DataFrame(parts).reset_index()

    columns = ["alpha_ratio", "ess", "top1", "iw_ess", "domain_auc"]
    table = summary(per_fit, ["condition", *SETTING, "mode", "budget"], columns)
    table.to_csv(OUT / "weights_by_condition.csv", index=False)

    # Held-out check: optimism = in-sample minus cross-fitted mean log likelihood of the same rows.
    fits = per_fit.drop_duplicates(FIT)
    paired = fits[fits["mode"] == "in_sample"].merge(
        fits[fits["mode"] == "cross_fit"], on=["trial", "pair", "condition", "split_seed", *SETTING, "fit_seed"],
        suffixes=("_in", "_cross"))
    paired["s_optimism"] = paired.s_ll_in - paired.s_ll_cross
    paired["t_optimism"] = paired.t_ll_in - paired.t_ll_cross
    held = summary(paired, ["condition", *SETTING], ["s_ll_cross", "t_ll_cross", "s_optimism", "t_optimism"])
    held.to_csv(OUT / "held_out_likelihood.csv", index=False)

    # Reproducibility: spread of the budget-25 alpha ratio and the domain AUC over each seed type.
    spread = []
    small = per_fit[(per_fit.budget == 25) & (per_fit["mode"] == "cross_fit")]
    for source, keys in (("fit seed", ["trial", "pair", *SETTING, "fold_seed"]),
                         ("fold seed", ["trial", "pair", *SETTING, "fit_seed"]),
                         ("split seed", ["trial", "condition", *SETTING, "fit_seed", "fold_seed"]),
                         ("repeat (checkpoint)", ["pair", *SETTING, "fit_seed", "fold_seed"])):
        grouped = small.groupby(keys)
        for column in ("alpha_ratio", "domain_auc"):
            ranges = (grouped[column].max() - grouped[column].min())[grouped.size() > 1]
            ranges = ranges.reset_index(name="range")
            for setting, values in ranges.groupby(SETTING):
                spread.append(dict(zip(SETTING, setting), varied=source, metric=column,
                                   median_range=float(values["range"].median()),
                                   max_range=float(values["range"].max())))
    pd.DataFrame(spread).to_csv(OUT / "reproducibility.csv", index=False)
    audit = pd.read_csv(OUT / "fine_type_audit.csv")
    summary(audit, SETTING, ["unseen_vs_seen_auc"]).to_csv(OUT / "fine_type_audit_summary.csv", index=False)
    pd.DataFrame(dict(failed_fits=[len(failures)])).to_csv(OUT / "failures.csv", index=False)

    # Figures: scripts/importance_weighting/plot_density_figures.py (thesis style).
    print(f"{len(records)} weight records; {len(failures)} failed fits")


if __name__ == "__main__":
    main()
