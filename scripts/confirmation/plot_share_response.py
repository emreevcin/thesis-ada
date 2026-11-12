#!/usr/bin/env python3
"""Draw exploratory D-33 fixed-share curves from the frozen paired summary."""

import argparse
from pathlib import Path

from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from scripts.confirmation.analyze_confirmation import student_t_interval
from scripts.confirmation.analyze_share_response import AO, SPA, RUNS, FIXED_SHARE_ARMS
from src import figures

def plot_response(runs, output):
    records = []
    for group, frame in runs.groupby(["condition", "method", "budget"]):
        grid = frame[(frame.regime == SPA) & frame.arm.isin(["equal", *FIXED_SHARE_ARMS])]
        common = grid.pivot(index="trial", columns="arm", values="target_accuracy").dropna().index
        for regime, arm in RUNS:
            paired = frame[(frame.regime == regime) & (frame.arm == arm) & frame.trial.isin(common)]
            records.append(dict(condition=group[0], method=group[1], budget=group[2],
                                regime=regime, contrast=arm, alpha=paired.alpha.mean(),
                                n_grid_seeds=len(common), **student_t_interval(paired.target_accuracy)))
    scores = pd.DataFrame(records)
    for (condition, method), series in scores.groupby(["condition", "method"]):
        budgets = sorted(series.budget.unique())
        pool_size = 700 if condition == "label_common_10" else 2500
        fractions = (1, 5, 10, 20, 60)
        if len(budgets) != len(fractions):
            raise ValueError(f"five budgets required for {condition}/{method}")
        fig, axes = figures.figure(2, 3, 4.3, sharex=True)
        axes.flat[-1].set_axis_off()
        for axis, budget, fraction in zip(axes.flat, budgets, fractions):
            frame = series[series.budget == budget]
            if abs(budget - pool_size * fraction / 100) > .5:
                raise ValueError("budget count and fraction disagree")
            fixed = frame[(frame.regime == SPA) & (frame.contrast.str.startswith("share_")
                                                 | (frame.contrast == "equal"))].sort_values("alpha")
            if fixed.n_pairs.min() >= 2:
                figures.learning_curve(axis, fixed.alpha, fixed["mean"] * 100, fixed.ci_low * 100,
                                       fixed.ci_high * 100, figures.NEUTRAL, label="Uniform within groups")
            else:
                axis.text(.5, .5, "Fewer than two complete grid repeats",
                          ha="center", va="center", transform=axis.transAxes)
            for arm in ("equal", "mis", "mis_split"):
                row = frame[(frame.regime == SPA) & (frame.contrast == arm)].iloc[0]
                if row.n_pairs >= 2:
                    figures.point_range(axis, [row.alpha], np.array([row["mean"] * 100]), np.array([row.ci_low * 100]),
                                        np.array([row.ci_high * 100]), figures.ARMS[arm],
                                        filled=arm != "mis_split", label=figures.ARM_NAMES[arm])
            ao = frame[frame.regime == AO].iloc[0]
            if ao.n_pairs >= 2:
                axis.axhline(ao["mean"] * 100, color="#454545", linestyle="--", label="AO reference")
                axis.axhspan(ao.ci_low * 100, ao.ci_high * 100, color="#454545", alpha=.10)
            axis.set_title(f"{fraction}% ({budget:,} labels)")
            axis.set_xticks([0, .25, .50, .75])
            axis.xaxis.set_major_formatter(PercentFormatter(1))
            axis.set_ylabel("Mean class recall (%)" if condition == "input_class_dependent" else "Accuracy (%)")
            axis.set_xlabel("Acquired weight share α")
        figures.legend_below(fig, columns=3)
        output.mkdir(parents=True, exist_ok=True)
        fig.savefig(output / f"share_response_{condition}_{method}.pdf")
        figures.save(fig, output / f"share_response_{condition}_{method}.png")


def contrast_coverage(runs):
    """Report status separately for the two arms of each contrast."""
    rows = []
    comparisons = [(arm, "equal") for arm in (*FIXED_SHARE_ARMS, "mis", "mis_split")]
    comparisons.append(("mis", "mis_split"))
    for (condition, method, budget), frame in runs[runs.regime == SPA].groupby(
            ["condition", "method", "budget"]):
        status = frame.pivot(index="trial", columns="arm", values="status")
        acc = frame.pivot(index="trial", columns="arm", values="target_accuracy")
        for arm, ref in comparisons:
            rows.append(dict(condition=condition, method=method, budget=budget,
                             arm=arm, reference=ref,
                             arm_failed=int((status[arm] == "failed").sum()),
                             reference_failed=int((status[ref] == "failed").sum()),
                             arm_incomplete=int((status[arm] == "incomplete").sum()),
                             reference_incomplete=int((status[ref] == "incomplete").sum()),
                             n_pairs=len(acc[[arm, ref]].dropna())))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="runs.csv from the frozen sweep scorer")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    runs = pd.read_csv(args.runs)
    plot_response(runs, args.output)
    contrast_coverage(runs).to_csv(args.output / "contrast_coverage.csv", index=False)


if __name__ == "__main__":
    main()
