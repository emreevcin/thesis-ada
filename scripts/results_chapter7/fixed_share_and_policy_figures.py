"""Figures 7.5 and 7.6 of the thesis.

Figure 7.5  Fixed acquired share (exploratory experiment, core block). Fixed share minus SPA
            Equal on the same acquired batch, for alpha in {0.10, 0.25, 0.50, 0.75}, and MIS split
            minus Equal, against the budget; Random and UHerding-PB in rows, five conditions in
            columns. Filled marker: the paired 95% interval excludes zero (pointwise, unadjusted).
Figure 7.6  Label-informed update choice (second block). Each rule minus SPA with MIS split and
            minus the post-hoc label-blind budget-only rule (MIS split below 50 labels, AO
            otherwise), per condition over the budgets at which the guard permits a switch, and over
            all 16 condition-budget cells.

Statistics: the seed is the unit. Differences are formed within seed and, for aggregates, averaged
over the cells of that seed before the nominal 95% Student-t interval is computed across seeds.

Inputs  results/summary/share_sweep/scoring/paired_summary.csv
        results/summary/label_informed_share/primary_policy_decisions.csv
Outputs figures/results_chapter7/fig7_5_fixed_share.{pdf,png}
        figures/results_chapter7/fig7_6_update_choice.{pdf,png}
        results/summary/results_chapter7/fig7_5_values.csv, fig7_6_values.csv
"""

import csv
import importlib.util
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("thesis_figures", ROOT / "src" / "figures.py")
fg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fg)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

TEXT_WIDTH = 6.30
REF = "#7A7A7A"
SHARES = {"share_010": ("#FDD0A2", r"$\alpha=0.10$"), "share_025": ("#FDAE6B", r"$\alpha=0.25$"),
          "share_050": ("#E6550D", r"$\alpha=0.50$"), "share_075": ("#7F2704", r"$\alpha=0.75$")}
CONDITIONS = [("input_rho_0", r"No shift ($\rho=0$)", 2500), ("input_rho_1", r"Unseen subpop. ($\rho=1$)", 2500),
              ("posterior_swap", "Label swap", 2500), ("input_class_dependent", "Class-dependent", 2500),
              ("label_common_10", "Common label\nshift (ratio 10)", 700)]
METHODS = [("random", "Random"), ("uherding_pool_bw", "UHerding-PB")]


def write(rows, name):
    path = ROOT / "results/summary/results_chapter7" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------- Figure 7.5
def load_share_summary():
    table = defaultdict(dict)
    for row in csv.DictReader(open(ROOT / "results/summary/share_sweep/scoring/paired_summary.csv")):
        if row["metric"] == "target_accuracy" and row["reference"] == "equal":
            table[(row["condition"], row["method"], row["contrast"])][int(row["budget"])] = (
                100 * float(row["mean"]), 100 * float(row["ci_low"]), 100 * float(row["ci_high"]),
                int(row["n_pairs"]), int(row["n_failed"]))
    return table


def figure_7_5(out, axis_mode):
    table = load_share_summary()
    fig, axes = plt.subplots(2, 5, figsize=(TEXT_WIDTH, 4.1), layout="constrained", sharey=True)
    for i, (method, method_name) in enumerate(METHODS):
        for j, (condition, title, pool) in enumerate(CONDITIONS):
            axis = axes[i, j]
            axis.axhline(0, color=REF, linewidth=0.8)
            for contrast, colour, style, width in [("mis_split", fg.ARMS["mis_split"], "--", 1.1)] + \
                    [(k, SHARES[k][0], "-", 1.3) for k in SHARES]:
                points = table[(condition, method, contrast)]
                budgets = sorted(points)
                x = np.array([100 * b / pool for b in budgets])
                mean = np.array([points[b][0] for b in budgets])
                axis.plot(x, mean, linestyle=style, color=colour, linewidth=width, zorder=3)
                for xi, b in zip(x, budgets):
                    m, lo, hi, n, failed = points[b]
                    excludes = lo > 0 or hi < 0
                    axis.plot(xi, m, marker="o", markersize=3.0, markerfacecolor=colour if excludes else "white",
                              markeredgecolor=colour, markeredgewidth=0.9, zorder=4)
                    if n < 5:
                        axis.annotate(f"n={n}", (xi, m), xytext=(4, -2), textcoords="offset points", fontsize=6.5,
                                      color=colour)
                    out.append(dict(figure="7.5", condition=condition, method=method, contrast=f"{contrast} minus equal",
                                    budget=b, budget_percent=round(100 * b / pool, 3), n_pairs=n, n_failed=failed,
                                    mean=m, low=lo, high=hi, interval_excludes_zero=excludes))
            axis.set_xscale("log")
            axis.set_xticks([1, 5, 10, 20, 60])
            axis.minorticks_off()
            axis.set_xticklabels(["1%", "", "10%", "", "60%"] if i == 1 else [])
            axis.set_xlim(0.8, 75)
            axis.grid(axis="x", visible=False)
            if i == 0:
                axis.set_title(title, fontsize=7.5)
        axes[i, 0].set_ylabel(f"{method_name}\naccuracy minus Equal (pp)", fontsize=7.5)
    if axis_mode == "symlog":
        axes[0, 0].set_yscale("symlog", linthresh=2, linscale=1.0)
        axes[0, 0].set_ylim(-50, 6)
        axes[0, 0].set_yticks([-40, -10, -2, 0, 2, 5])
        axes[0, 0].set_yticklabels(["−40", "−10", "−2", "0", "2", "5"])
        for axis in axes.flat:
            axis.axhspan(-2, 2, color="#F2F2F2", zorder=0, linewidth=0)
    axes[1, 2].set_xlabel("Labelling budget: % of target pool", fontsize=7.5)
    handles = [Line2D([], [], color=SHARES[k][0], marker="o", markersize=3.5, linewidth=1.3) for k in SHARES]
    handles += [Line2D([], [], color=fg.ARMS["mis_split"], linestyle="--", linewidth=1.1),
                Line2D([], [], linestyle="", marker="o", markerfacecolor="#555555", markeredgecolor="#555555", markersize=3.5),
                Line2D([], [], linestyle="", marker="o", markerfacecolor="white", markeredgecolor="#555555", markersize=3.5)]
    labels = [SHARES[k][1] for k in SHARES] + ["MIS split (own share)", "paired 95% interval excludes 0",
                                                "interval includes 0"]
    if axis_mode == "symlog":
        handles.append(plt.Rectangle((0, 0), 1, 1, color="#F2F2F2"))
        labels.append("linear within ±2 pp, log beyond")
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=7,
               columnspacing=1.0, handletextpad=0.4)
    return fig


# --------------------------------------------------------------------------- Figure 7.6
POLICY_CONDITIONS = [("input_rho_0", r"No shift ($\rho=0$)"), ("label_common_10", "Common label shift (10)"),
                     ("input_rho_1", r"Unseen subpop. ($\rho=1$)"), ("posterior_swap", "Label swap"),
                     ("ALL", "All 16 cells")]
RULES = [("c80_lcb_tier", "confident-error rule (primary)", "#000000", "o", True),
         ("excess_t_lcb", "excess-error rule (secondary)", "#666666", "D", False)]
GUARD = 50


def load_policy():
    cells = {}
    for row in csv.DictReader(open(ROOT / "results/summary/label_informed_share/primary_policy_decisions.csv")):
        key = (row["method"], row["condition"], int(row["budget"]), int(row["trial"]))
        entry = cells.setdefault(key, {"mis_split": 100 * float(row["acc__source_plus_acquired:mis_split"]),
                                       "ao": 100 * float(row["acc__acquired_only:equal"]), "rules": {}})
        entry["rules"][row["strategy"]] = (100 * float(row["target_accuracy"]), row["selected_label"])
    for (method, condition, budget, trial), entry in cells.items():
        entry["gate"] = entry["mis_split"] if budget < GUARD else entry["ao"]
    return cells


def seed_t(values):
    v = np.asarray(values, float)
    sd = v.std(ddof=1)
    half = stats.t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v))
    return v.mean(), v.mean() - half, v.mean() + half, sd == 0


def figure_7_6(out):
    cells = load_policy()
    seeds = sorted({k[3] for k in cells})
    fig = plt.figure(figsize=(TEXT_WIDTH, 4.3), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.5])
    xlims = [(-1.5, 9.5), (-6, 4)]
    titles = ["(a) Rule minus MIS split\n(gain over a fixed update)",
              "(b) Rule minus budget-only\nrule (label-blind, post hoc)"]
    for i, (method, method_name) in enumerate(METHODS):
        rows_y = {}
        for j, comparator in enumerate(("mis_split", "gate")):
            axis = fig.add_subplot(grid[i, j])
            axis.axvline(0, color=REF, linewidth=0.8)
            for k, (condition, label) in enumerate(POLICY_CONDITIONS):
                y = len(POLICY_CONDITIONS) - 1 - k - (0.4 if condition == "ALL" else 0)
                rows_y[condition] = y
                selected = sorted({(c, b) for (m, c, b, t) in cells if m == method and (condition == "ALL" or c == condition)
                                   and (condition == "ALL" or b >= GUARD)})
                for offset, (rule, rule_label, colour, marker, filled) in zip((0.14, -0.14), RULES):
                    per_seed = [np.mean([cells[(method, c, b, s)]["rules"][rule][0] - cells[(method, c, b, s)][comparator]
                                         for c, b in selected]) for s in seeds]
                    mean, low, high, identical = seed_t(per_seed)
                    if identical and abs(mean) < 1e-9:
                        axis.text(0, y + offset, "=", ha="center", va="center", fontsize=9, color=colour, fontweight="bold")
                    else:
                        axis.plot([low, high], [y + offset] * 2, color=colour, linewidth=1.1)
                        axis.plot(mean, y + offset, marker=marker, color=colour, markersize=3.8,
                                  markerfacecolor=colour if filled else "white", markeredgewidth=0.9)
                    out.append(dict(figure="7.6", method=method, condition=condition, rule=rule,
                                    comparator="mis_split" if comparator == "mis_split" else "budget_only_rule_posthoc",
                                    n_cells=len(selected), n_seeds=len(seeds), mean=mean,
                                    low="" if identical else low, high="" if identical else high,
                                    identical_action_in_every_seed=identical and abs(mean) < 1e-9))
            axis.axhline(0.15, color="#BBBBBB", linewidth=0.6)
            axis.set_yticks(list(rows_y.values()))
            axis.set_yticklabels([label for _, label in POLICY_CONDITIONS] if j == 0 else [], fontsize=7)
            axis.set_xlim(*xlims[j])
            axis.set_ylim(-0.9, len(POLICY_CONDITIONS) - 0.4)
            axis.grid(axis="y", visible=False)
            if i == 0:
                axis.set_title(titles[j], fontsize=7.8)
            if i == 1:
                axis.set_xlabel("Paired accuracy difference (pp)", fontsize=7)
            if j == 0:
                axis.set_ylabel(method_name, fontsize=8, fontweight="bold")
        # chosen actions of the primary rule
        axis = fig.add_subplot(grid[i, 2])
        axis.axis("off")
        axis.set_ylim(-0.9, len(POLICY_CONDITIONS) - 0.4)
        if i == 0:
            axis.set_title("Choices of the\nprimary rule", fontsize=7.5, loc="left")
        for condition, label in POLICY_CONDITIONS:
            selected = [(c, b) for (m, c, b, t) in cells if m == method and t == seeds[0]
                        and (condition == "ALL" or c == condition) and (condition == "ALL" or b >= GUARD)]
            chosen = Counter(cells[(method, c, b, s)]["rules"]["c80_lcb_tier"][1] for c, b in selected for s in seeds)
            total = sum(chosen.values())
            text = (f"AO {chosen.get('acquired_only:equal', 0)} · α=.75 {chosen.get('source_plus_acquired:share_075', 0)}"
                    f" · split {chosen.get('source_plus_acquired:mis_split', 0)} (of {total})")
            axis.text(0.0, rows_y[condition], text, fontsize=6.5, va="center", color="#333333")
            out.append(dict(figure="7.6", method=method, condition=condition, rule="c80_lcb_tier",
                            comparator="action counts", n_cells=total, n_seeds=len(seeds), mean="", low="", high="",
                            identical_action_in_every_seed="", actions=dict(chosen)))
    handles = [Line2D([], [], color="#000000", marker="o", markersize=3.8),
               Line2D([], [], color="#666666", marker="D", markerfacecolor="white", markersize=3.6),
               Line2D([], [], linestyle="", marker="$=$", color="#000000", markersize=7)]
    labels = ["confident-error rule (primary)", "excess-error rule (secondary)",
              "same action as the comparator in every seed and cell (zero by construction)"]
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=7)
    return fig


def main():
    fg.apply_style()
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.35, "grid.linewidth": 0.3})
    # The relative fixed-share figure is superseded by revised_figures.fixed_share_absolute; figure_7_5 is kept
    # for reference and can still be drawn with the argument "relative".
    mode = sys.argv[1] if len(sys.argv) > 1 else "update_choice"
    out_dir = ROOT / "figures/results_chapter7"
    if mode == "relative":
        rows = []
        fig = figure_7_5(rows, "symlog")
        fig.savefig(out_dir / "fig7_5_fixed_share.pdf")
        fig.savefig(out_dir / "fig7_5_fixed_share.png", dpi=300)
        plt.close(fig)
        write(rows, "fig7_5_values.csv")
    else:
        rows = []
        fig = figure_7_6(rows)
        fig.savefig(out_dir / "fig7_6_update_choice.pdf")
        fig.savefig(out_dir / "fig7_6_update_choice.png", dpi=300)
        plt.close(fig)
        write(rows, "fig7_6_values.csv")
    print("done", mode)


if __name__ == "__main__":
    main()
