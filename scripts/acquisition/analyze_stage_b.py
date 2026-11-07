#!/usr/bin/env python3
"""Stage B analysis and figure generation script.

Reads all completed packages from results/acquisition/stage_b/, aggregates evaluations,
selects the 4 family representatives under the frozen D-18 rule, and generates the
three thesis-style figures following docs/figure_style.md and src/figures.py.
"""

import argparse
import glob
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.figures import (
    ARM_NAMES,
    ARMS,
    DIMENSION,
    LEARNING_RATE,
    NEUTRAL,
    RHO,
    SEEN,
    SOURCE_SIZE,
    UNSEEN,
    UPDATE_RATE,
    UPDATE_STEPS,
    WIDTH,
)

# Color specifications from docs/figure_style.md
METHOD_COLORS = {
    "random": "#000000",           # black
    "margin": "#D55E00",           # vermillion
    "least_confidence": "#E66101", # darker vermillion / orange
    "entropy": "#FDB863",          # lighter vermillion / peach
    "k_center_source": "#009E73",  # green
    "k_center_pool": "#2CA25F",    # emerald green
    "kmeans": "#66C2A4",           # light green
    "typiclust": "#0072B2",        # blue
    "badge": "#CC79A7",            # pink
    "clue": "#E69F00",             # orange
}

METHOD_FAMILIES = {
    "random": "baseline",
    "least_confidence": "uncertainty",
    "margin": "uncertainty",
    "entropy": "uncertainty",
    "k_center_source": "coverage",
    "k_center_pool": "coverage",
    "kmeans": "coverage",
    "typiclust": "coverage",
    "badge": "hybrid",
    "clue": "hybrid",
}

BUDGET_TICKS = [25, 125, 250, 500, 1000, 1500, 2000]
POOL_SIZE = 2500


def collect_evaluations(stage_b_dir: Path) -> pd.DataFrame:
    """Walk through all package directories and extract trajectory evaluations."""
    rows = []
    pkg_dirs = sorted(glob.glob(str(stage_b_dir / "trial_*_rho_*")))
    for p_dir in pkg_dirs:
        p_name = os.path.basename(p_dir)
        parts = p_name.split("_")
        trial = int(parts[1])
        rho = float(parts[3])
        repeat = trial - 6959

        # Try package_summary.json first for fast metadata, but evaluations.jsonl gives step 0 and 512
        for traj_dir in glob.glob(f"{p_dir}/*/*/source_plus_acquired/equal_lr_0.0003"):
            parts_traj = traj_dir.split(os.sep)
            method = parts_traj[-4]
            budget_str = parts_traj[-3]
            budget = int(budget_str.split("_")[-1])

            eval_file = Path(traj_dir) / "evaluations.jsonl"
            if not eval_file.exists():
                continue

            with open(eval_file) as f:
                lines = [json.loads(l) for l in f if l.strip()]

            if not lines:
                continue

            e0 = lines[0]
            e512 = lines[-1]

            rows.append({
                "package": p_name,
                "trial": trial,
                "repeat": repeat,
                "rho": rho,
                "method": method,
                "family": METHOD_FAMILIES.get(method, "unknown"),
                "budget": budget,
                "pool_fraction": budget / POOL_SIZE,
                "step0_target_acc": e0.get("target_accuracy", float("nan")),
                "step0_target_loss": e0.get("target_loss", float("nan")),
                "target_accuracy": e512.get("target_accuracy", float("nan")),
                "target_loss": e512.get("target_loss", float("nan")),
                "seen_accuracy": e512.get("seen_accuracy", float("nan")),
                "unseen_accuracy": e512.get("unseen_accuracy", float("nan")),
                "seen_loss": e512.get("seen_loss", float("nan")),
                "unseen_loss": e512.get("unseen_loss", float("nan")),
            })

    return pd.DataFrame(rows)


def plot_fig1_source_accuracy_vs_drift(df: pd.DataFrame, out_prefix: Path):
    """Figure 1: Source-only R13 target accuracy vs drift severity (rho=0, 0.6, 1)."""
    # Group by trial and rho at step 0
    df_step0 = df.groupby(["rho", "trial", "repeat"])["step0_target_acc"].first().reset_index()

    fig, ax = plt.subplots(figsize=(WIDTH * 0.6, 3.2), dpi=300)

    rhos = [0.0, 0.6, 1.0]
    means = []
    ci_lows = []
    ci_highs = []

    for r in rhos:
        sub = df_step0[df_step0["rho"] == r]["step0_target_acc"]
        vals = sub.values * 100
        m = vals.mean()
        means.append(m)
        if len(vals) > 1:
            ci = stats.t.interval(0.95, df=len(vals)-1, loc=m, scale=stats.sem(vals))
            ci_lows.append(ci[0])
            ci_highs.append(ci[1])
        else:
            ci_lows.append(m)
            ci_highs.append(m)

    ax.plot(rhos, means, marker="o", color=UNSEEN, linewidth=1.5, markersize=6, label="Mean over repeats")
    for r, m, cl, ch in zip(rhos, means, ci_lows, ci_highs):
        ax.vlines(r, cl, ch, color=UNSEEN, linewidth=1.5)
        # Plot individual points
        sub_pts = df_step0[df_step0["rho"] == r]["step0_target_acc"].values * 100
        ax.scatter([r] * len(sub_pts), sub_pts, color=NEUTRAL, s=25, alpha=0.7, zorder=3)

    ax.set_xticks(rhos)
    ax.set_xticklabels(["0.0\n(no drift)", "0.6\n(60% unseen)", "1.0\n(100% unseen)"], fontsize=8)
    ax.set_xlabel("Drift severity ($\\rho$)", fontsize=8)
    ax.set_ylabel("Source-only target accuracy (%)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    caption_note = f"Source-only R13 target development accuracy across drift levels ($N={len(df_step0['trial'].unique())}$ repeats)."
    fig.tight_layout()
    fig.savefig(out_prefix.with_suffix(".png"), dpi=300)
    fig.savefig(out_prefix.with_suffix(".pdf"))
    plt.close(fig)
    print(f"Saved Figure 1 to {out_prefix}.png / .pdf")


def plot_fig2_accuracy_vs_budget(df: pd.DataFrame, out_prefix: Path):
    """Figure 2: R13 target accuracy vs budget; separate panel per rho."""
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.2), dpi=300, sharey=True)

    rhos = [0.0, 0.6, 1.0]
    titles = ["$\\rho = 0.0$ (no drift)", "$\\rho = 0.6$ (medium drift)", "$\\rho = 1.0$ (maximum drift)"]
    methods = [
        "random", "least_confidence", "margin", "entropy",
        "k_center_source", "k_center_pool", "kmeans", "typiclust",
        "badge", "clue",
    ]

    for idx, (r, ax, title) in enumerate(zip(rhos, axes, titles)):
        df_r = df[df["rho"] == r]
        # Horizontal baseline: source-only accuracy
        src_mean = df_r.groupby(["trial"])["step0_target_acc"].first().mean() * 100
        ax.axhline(src_mean, color=NEUTRAL, linestyle=":", linewidth=1.0, label="Source only" if idx == 0 else None)

        for m in methods:
            df_m = df_r[df_r["method"] == m]
            if df_m.empty:
                continue
            grp = df_m.groupby("budget")["target_accuracy"]
            means = grp.mean().values * 100
            sems = grp.sem().values * 100
            budgets = grp.mean().index.values

            c = METHOD_COLORS.get(m, "#333333")
            lw = 1.8 if m in ("random", "least_confidence", "clue", "k_center_source") else 1.0
            ls = "--" if m == "random" else "-"

            ax.plot(budgets, means, marker="o" if m in ("random", "least_confidence", "clue") else None,
                    markersize=3, color=c, linewidth=lw, linestyle=ls, label=m if idx == 0 else None)

        ax.set_xscale("log")
        ax.set_xticks(BUDGET_TICKS)
        ax.set_xticklabels([f"{b}\n({b/POOL_SIZE*100:g}%)" for b in BUDGET_TICKS], fontsize=6)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Acquired budget $B$ (% of pool)", fontsize=7)
        if idx == 0:
            ax.set_ylabel("R13 target accuracy (%)", fontsize=8)
        ax.tick_params(labelsize=6)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Put legend below the panels
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.15),
               ncol=6, fontsize=6, frameon=False)

    fig.tight_layout()
    fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 2 to {out_prefix}.png / .pdf")


def plot_fig3_gain_over_random(df: pd.DataFrame, out_prefix: Path):
    """Figure 3: Acquisition gain over Random (pp) vs budget and rho; paired differences."""
    # Compute paired difference relative to Random within the exact same (trial, rho, budget)
    rnd_df = df[df["method"] == "random"].set_index(["trial", "rho", "budget"])["target_accuracy"]

    paired_rows = []
    for _, row in df.iterrows():
        if row["method"] == "random":
            continue
        key = (row["trial"], row["rho"], row["budget"])
        if key in rnd_df.index:
            rnd_acc = rnd_df.loc[key]
            gain_pp = (row["target_accuracy"] - rnd_acc) * 100.0
            paired_rows.append({
                **row.to_dict(),
                "rnd_target_accuracy": rnd_acc,
                "gain_pp": gain_pp,
            })

    paired_df = pd.DataFrame(paired_rows)

    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.2), dpi=300, sharey=True)
    rhos = [0.0, 0.6, 1.0]
    titles = ["$\\rho = 0.0$ (no drift)", "$\\rho = 0.6$ (medium drift)", "$\\rho = 1.0$ (maximum drift)"]
    non_random_methods = [
        "least_confidence", "margin", "entropy",
        "k_center_source", "k_center_pool", "kmeans", "typiclust",
        "badge", "clue",
    ]

    for idx, (r, ax, title) in enumerate(zip(rhos, axes, titles)):
        df_r = paired_df[paired_df["rho"] == r]
        # Zero reference line
        ax.axhline(0.0, color=NEUTRAL, linestyle="--", linewidth=1.0)

        for m in non_random_methods:
            df_m = df_r[df_r["method"] == m]
            if df_m.empty:
                continue
            grp = df_m.groupby("budget")["gain_pp"]
            means = grp.mean().values
            sems = grp.sem().values
            budgets = grp.mean().index.values

            c = METHOD_COLORS.get(m, "#333333")
            lw = 1.6 if m in ("least_confidence", "clue", "margin", "k_center_source") else 1.0

            ax.plot(budgets, means, marker="o" if m in ("least_confidence", "clue") else None,
                    markersize=3, color=c, linewidth=lw, label=m if idx == 0 else None)

        ax.set_xscale("log")
        ax.set_xticks(BUDGET_TICKS)
        ax.set_xticklabels([f"{b}\n({b/POOL_SIZE*100:g}%)" for b in BUDGET_TICKS], fontsize=6)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("Acquired budget $B$ (% of pool)", fontsize=7)
        if idx == 0:
            ax.set_ylabel("Paired gain over Random (pp)", fontsize=8)
        ax.tick_params(labelsize=6)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.15),
               ncol=5, fontsize=6, frameon=False)

    fig.tight_layout()
    fig.savefig(out_prefix.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(out_prefix.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Figure 3 to {out_prefix}.png / .pdf")


def select_family_representatives(df: pd.DataFrame, out_file: Path):
    """Rank methods by primary metric: mean R13 target accuracy across all 21 (drift x budget) cells."""
    # First compute per-method, per-condition mean across repeats
    cell_means = df.groupby(["method", "family", "rho", "budget"])["target_accuracy"].mean().reset_index()
    # Then grand mean across all 21 cells
    grand = cell_means.groupby(["method", "family"])["target_accuracy"].agg(["mean", "std", "count"]).reset_index()
    grand["mean_pct"] = grand["mean"] * 100.0
    grand = grand.sort_values(by="mean", ascending=False).reset_index(drop=True)

    print("\n" + "="*80)
    print("STAGE B FAMILY REPRESENTATIVE SELECTION (FROZEN D-18 RULE)")
    print("="*80)
    print(grand[["method", "family", "mean_pct", "count"]].to_string(index=False))

    # Pick winner per family
    winners = {}
    for fam in ("baseline", "uncertainty", "coverage", "hybrid"):
        sub = grand[grand["family"] == fam]
        winner = sub.iloc[0]["method"]
        win_acc = sub.iloc[0]["mean_pct"]
        winners[fam] = {"method": winner, "grand_mean_accuracy": win_acc}
        print(f"\nWinning {fam.capitalize()} representative: {winner} ({win_acc:.2f}%)")

    with open(out_file, "w") as f:
        json.dump({
            "primary_metric": "R13 target development accuracy (grand mean across 21 rho x budget cells)",
            "repeats_used": int(df["repeat"].nunique()),
            "total_trajectories": len(df),
            "grand_ranking": grand.to_dict(orient="records"),
            "winning_representatives": winners,
        }, f, indent=2)

    print(f"\nSelection summary saved to {out_file}")
    return winners


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-b-dir", type=Path, default=Path("results/acquisition/stage_b"))
    parser.add_argument("--summary-out", type=Path, default=Path("results/summary/acquisition"))
    parser.add_argument("--figures-out", type=Path, default=Path("figures/acquisition"))
    args = parser.parse_args()

    args.summaryOut = args.summary_out
    args.figures_out.mkdir(parents=True, exist_ok=True)
    args.summary_out.mkdir(parents=True, exist_ok=True)

    df = collect_evaluations(args.stage_b_dir)
    print(f"Total trajectory evaluations collected: {len(df)}")
    if df.empty:
        print("No evaluations found!")
        return

    csv_path = args.summary_out / "stage_b_development_evaluations.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved complete evaluation table to {csv_path}")

    # Check completeness
    n_repeats = df["repeat"].nunique()
    n_rhos = df["rho"].nunique()
    n_pkgs = df["package"].nunique()
    print(f"Dataset completeness: {n_pkgs}/15 packages, {n_repeats}/5 repeats, {n_rhos}/3 rhos.")

    if n_pkgs < 15:
        print(f"WARNING: Only {n_pkgs}/15 packages available! Waiting for all 15 packages before generating final thesis figures.")
        return

    # Once all 15 packages are present:
    select_family_representatives(df, args.summary_out / "stage_b_family_representatives.json")
    plot_fig1_source_accuracy_vs_drift(df, args.figures_out / "stage_b_source_accuracy_vs_drift")
    plot_fig2_accuracy_vs_budget(df, args.figures_out / "stage_b_target_accuracy_vs_budget")
    plot_fig3_gain_over_random(df, args.figures_out / "stage_b_gain_over_random")


if __name__ == "__main__":
    main()
