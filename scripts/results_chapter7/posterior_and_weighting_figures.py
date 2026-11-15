"""Figures 7.3 and 7.4 of the thesis (core comparisons, official test).

Figure 7.3  Label swap. (a) Random acquisition, Equal weights: accuracy on the affected and the
            unaffected fine types for SPA and AO, with the original-label control (thin) and f0.
            (b) Four acquisition functions minus Random under AO: affected share of the batch,
            affected-type and unaffected-type accuracy, and coverage of the affected types
            (reduction of the mean cosine 1-NN distance from affected pool examples to acquired
            examples of the same fine type). Coverage is a descriptive diagnostic.
Figure 7.4  Weighting under SPA. Top: IW, MIS and MIS split minus Equal, averaged over the seven
            acquisition functions within each seed. Bottom: acquired weight share divided by the
            count share (alpha / beta) of MIS for each function (thin) and their mean, and of IW.

Statistics: five confirmation seeds of the core block; paired differences within seed; mean and
nominal 95% Student-t interval. Squares mark budgets at which the paired interval of the
difference between the solid and the dashed curve excludes zero (pointwise, unadjusted).
Open triangles mark bands that continue beyond the axis.

Inputs  results/confirmation_repaired_scoring/core_scores/s[12]_*.csv (step 512)
        results/confirmation_supplemental/posterior_swap_conflict_and_confusion_detail.csv (core)
        results/summary/confirmation_repaired/source_model_official_test/source_model_official_test.csv
        results/summary/share_sweep/existing_weight_shares_by_budget.csv
Outputs figures/results_chapter7/fig7_3_label_swap_affected_types.{pdf,png}
        figures/results_chapter7/fig7_4_weighting_and_share.{pdf,png}
        results/summary/results_chapter7/fig7_3_values.csv, fig7_4_values.csv
"""

import csv
import glob
import importlib.util
from collections import defaultdict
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
SPA, AO = "source_plus_acquired", "acquired_only"
BLACK, ORANGE, REF = "#000000", "#D55E00", "#7A7A7A"
CONTROL_SPA, CONTROL_AO = "#9A9A9A", "#C9A28C"
POOL = 2500
BUDGETS = [25, 125, 250, 500, 1000, 1500, 2000]
ALL_FUNCTIONS = ["random", "entropy", "badge", "clue", "maxherding_conditioned",
                 "maxherding_unconditioned", "uherding_pool_bw"]
PROFILE_FUNCTIONS = ["entropy", "uherding_pool_bw", "maxherding_unconditioned", "maxherding_conditioned"]
SHORT = {"random": "Random", "entropy": "Entropy", "badge": "BADGE", "clue": "CLUE",
         "maxherding_conditioned": "MaxHerding-C", "maxherding_unconditioned": "MaxHerding-U",
         "uherding_pool_bw": "UHerding-PB"}
EDGE = []


def load():
    scores = {}
    for path in glob.glob(str(ROOT / "results/confirmation_repaired_scoring/core_scores/s[12]_*.csv")):
        for row in csv.DictReader(open(path)):
            if row["step"] == "512":
                scores[(row["evaluated_condition"], row["method"], int(row["budget"]), row["regime"],
                        row["arm"], int(row["trial"]))] = row
    detail = {}
    for row in csv.DictReader(open(ROOT / "results/confirmation_supplemental/"
                                   "posterior_swap_conflict_and_confusion_detail.csv")):
        if row["campaign"] == "core":
            detail[(row["method"], int(row["budget"]), row["regime"], row["arm"], int(row["trial"]))] = row
    f0 = {}
    for row in csv.DictReader(open(ROOT / "results/summary/confirmation_repaired/"
                                   "source_model_official_test/source_model_official_test.csv")):
        if row["exposure_k"] == "0":
            f0[(row["evaluated_condition"], int(row["trial"]))] = row
    shares = defaultdict(dict)
    for row in csv.DictReader(open(ROOT / "results/summary/share_sweep/existing_weight_shares_by_budget.csv")):
        if row["exposure"] == "0":
            shares[(row["condition"], row["arm"], row["metric"], int(row["budget"]))][row["method"]] = float(row["mean"])
    return scores, detail, f0, shares


SCORES, DETAIL, F0, SHARES = load()
SEEDS = sorted({key[-1] for key in SCORES})


def summary(values):
    v = np.asarray(list(values), float)
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return len(v), v.mean(), v.mean() - half, v.mean() + half


def score(condition, method, budget, regime, arm, field):
    method = "shared_full_pool" if budget == POOL else method
    out = {}
    for s in SEEDS:
        row = SCORES.get((condition, method, budget, regime, arm, s))
        if row is not None and row[field] != "":
            out[s] = 100 * float(row[field])
    return out


def diagnostic(method, budget, field, scale):
    return {s: scale * float(DETAIL[(method, budget, AO, "equal", s)][field])
            for s in SEEDS if (method, budget, AO, "equal", s) in DETAIL}


def paired(a, b, sign=1.0):
    return {s: sign * (a[s] - b[s]) for s in a if s in b}


def x_axis(axis, last, labels):
    ticks = [1, 5, 10, 20, 40, 60, 80, 100] if last == 100 else [1, 5, 10, 20, 40, 60, 80]
    shown = {1, 10, 100} if last == 100 else {1, 10, 80}
    axis.set_xscale("log")
    axis.set_xticks(ticks)
    axis.minorticks_off()
    axis.set_xticklabels([f"{t}%" if (t in shown and labels) else "" for t in ticks])
    axis.set_xlim(0.8, last * 1.18)
    axis.grid(axis="x", visible=False)


def curve(axis, x, per_budget, colour, style="-", band=True, width=1.4, size=2.8, open_marker=False,
          limits=None, alpha=0.12):
    rows = [summary(d.values()) for d in per_budget]
    mean, low, high = (np.array([r[i] for r in rows]) for i in (1, 2, 3))
    if band:
        axis.fill_between(x, low, high, color=colour, alpha=alpha, linewidth=0)
    axis.plot(x, mean, linestyle=style, color=colour, linewidth=width, marker="o", markersize=size,
              markerfacecolor="white" if open_marker else colour, markeredgecolor=colour, markeredgewidth=0.8)
    if limits is not None and band:
        bottom, top = limits
        assert np.all((mean >= bottom) & (mean <= top)), "a mean lies outside the axis"
        for xi, lo, hi in zip(x, low, high):
            if lo < bottom:
                EDGE.append(1)
                axis.plot(xi, bottom, marker="v", markersize=3.4, markerfacecolor="white",
                          markeredgecolor=colour, markeredgewidth=0.8, clip_on=False, zorder=6)
            if hi > top:
                EDGE.append(1)
                axis.plot(xi, top, marker="^", markersize=3.4, markerfacecolor="white",
                          markeredgecolor=colour, markeredgewidth=0.8, clip_on=False, zorder=6)
    return rows


def squares(axis, x, rows, y):
    count = 0
    for xi, (_, _, lo, hi) in zip(x, rows):
        if lo > 0 or hi < 0:
            axis.plot(xi, y, marker="s", markersize=2.6, color=BLACK if lo > 0 else ORANGE, zorder=7)
            count += 1
    return count


def record(out, **fields):
    out.append(fields)


# --------------------------------------------------------------------------- Figure 7.3
PROFILE = [("aff_share", "detail", 100, 1, "Affected share\nof the batch (pp)", "pp", (-12, 30)),
           ("affected_accuracy", "score", 1, 1, "Affected-type\naccuracy (pp)", "pp", (-35, 30)),
           ("unaffected_accuracy", "score", 1, 1, "Unaffected-type\naccuracy (pp)", "pp", (-45, 12)),
           ("cov_1nn_dist_all", "detail", 1, -1, "Coverage gain,\ndescriptive (cos. dist.)",
            "distance reduction", (-0.12, 0.14))]


def figure_7_3(out):
    EDGE.clear()
    fig = plt.figure(figsize=(TEXT_WIDTH, 7.45), layout="constrained")
    top, bottom, legend = fig.subfigures(3, 1, height_ratios=[0.95, 1.8, 0.13])
    # (a) Random, SPA and AO, swap and its original-label control
    budgets_full = BUDGETS + [POOL]
    x_full = np.array([100 * b / POOL for b in budgets_full])
    for axis, field, title, limits in zip(top.subplots(1, 2), ("affected_accuracy", "unaffected_accuracy"),
                                          ("Affected fine types", "Unaffected fine types"), ((0, 100), (80, 100))):
        for condition in ("posterior_control", "posterior_swap"):
            swap = condition == "posterior_swap"
            per = {}
            for regime in (SPA, AO):
                per[regime] = [score(condition, "random", b, regime, "equal", field) for b in budgets_full]
                colour = (BLACK if regime == SPA else ORANGE) if swap else (CONTROL_SPA if regime == SPA else CONTROL_AO)
                rows = curve(axis, x_full, per[regime], colour, "-" if regime == SPA else "--", band=swap,
                             width=1.4 if swap else 0.9, size=2.8 if swap else 2.2, open_marker=regime == AO,
                             limits=limits)
                for b, r in zip(budgets_full, rows):
                    record(out, figure="7.3a", condition=condition, method="random", regime=regime, quantity=field,
                           budget=b, n=r[0], mean=r[1], low=r[2], high=r[3])
            if swap:
                diffs = [summary(paired(s, a).values()) for s, a in zip(per[SPA], per[AO])]
                squares(axis, x_full, diffs, limits[1] - 0.04 * (limits[1] - limits[0]))
                for b, r in zip(budgets_full, diffs):
                    record(out, figure="7.3a", condition=condition, method="random", regime="SPA-AO", quantity=field,
                           budget=b, n=r[0], mean=r[1], low=r[2], high=r[3])
        f0 = np.mean([100 * float(F0[("posterior_swap", s)][field]) for s in SEEDS])
        record(out, figure="7.3a", condition="posterior_swap", method="f0", regime="none", quantity=field, budget=0,
               n=len(SEEDS), mean=f0, low="", high="")
        axis.axhline(f0, color=REF, linestyle=":", linewidth=0.9)
        axis.text(1.0, f0, r" $f_0$", transform=axis.get_yaxis_transform(), va="center", fontsize=7, color="#444444")
        axis.set_ylim(*limits)
        axis.set_title(title, fontsize=8.5)
        axis.set_ylabel("Test accuracy (%)")
        x_axis(axis, 100, True)
    top.suptitle("(a) Random acquisition under the label swap; thin lines: same fine types, original labels",
                 fontsize=8.5, x=0.01, ha="left")
    # (b) profile grid, AO, function minus Random
    x = np.array([100 * b / POOL for b in BUDGETS])
    axes = bottom.subplots(4, 4, sharex=True, sharey="col")
    for i, function in enumerate(PROFILE_FUNCTIONS):
        for j, (field, source, scale, sign, title, unit, limits) in enumerate(PROFILE):
            axis = axes[i, j]
            axis.axhline(0, color=REF, linewidth=0.8)
            per = []
            for b in BUDGETS:
                if source == "detail":
                    a, r = diagnostic(function, b, field, scale), diagnostic("random", b, field, scale)
                else:
                    a = score("posterior_swap", function, b, AO, "equal", field)
                    r = score("posterior_swap", "random", b, AO, "equal", field)
                per.append(paired(a, r, sign))
            rows = curve(axis, x, per, fg.ACQUISITION[function], band=True, width=1.3, size=2.4,
                         limits=limits, alpha=0.16)
            for b, r in zip(BUDGETS, rows):
                record(out, figure="7.3b", condition="posterior_swap", method=function, regime=AO,
                       quantity=f"{field} minus random" + (" (sign flipped)" if sign < 0 else ""),
                       budget=b, n=r[0], mean=r[1], low=r[2], high=r[3])
            axis.set_ylim(*limits)
            x_axis(axis, 80, i == 3)
            if i == 0:
                axis.set_title(title, fontsize=7.5)
        axes[i, 0].set_ylabel(SHORT[function], fontsize=7.5, color=fg.ACQUISITION[function], fontweight="bold")
    bottom.suptitle("(b) Acquisition functions minus Random under AO, label swap; up = more than Random",
                    fontsize=8.5, x=0.01, ha="left")
    bottom.supxlabel("Labelling budget: % of target pool", fontsize=7.5)
    handles = [Line2D([], [], color=BLACK, marker="o", markersize=3),
               Line2D([], [], color=ORANGE, linestyle="--", marker="o", markerfacecolor="white", markersize=3),
               Line2D([], [], color=CONTROL_SPA, linewidth=0.9),
               Line2D([], [], linestyle="", marker="s", markersize=3, color=ORANGE),
               Line2D([], [], linestyle="", marker="s", markersize=3, color=BLACK)]
    labels = ["SPA", "AO", "original labels", "AO above SPA", "SPA above AO (pointwise 95%, unadjusted)"]
    if EDGE:
        handles.append(Line2D([], [], linestyle="", marker="v", markerfacecolor="white", markeredgecolor="#555555",
                              markersize=4))
        labels.append("band continues beyond the axis")
    legend.legend(handles, labels, loc="center", ncol=3, frameon=False, fontsize=7, columnspacing=1.2)
    return fig


# --------------------------------------------------------------------------- Figure 7.4
WEIGHT_CONDITIONS = [("input_rho_0", "input_rho_0", r"No shift ($\rho=0$)"),
                     ("input_rho_1.0", "input_rho_1", r"Unseen subpopulations ($\rho=1$)"),
                     ("posterior_swap", "posterior_swap", "Label swap"),
                     ("input_class_dependent", "input_class_dependent", "Class-dependent")]


def arm_contrast(condition, first, second):
    """Per budget: seed -> mean over the seven functions of (first - second) under SPA."""
    out = []
    for b in BUDGETS:
        per = [paired(score(condition, m, b, SPA, first, "target_accuracy"),
                      score(condition, m, b, SPA, second, "target_accuracy")) for m in ALL_FUNCTIONS]
        out.append({s: np.mean([p[s] for p in per]) for s in SEEDS})
    return out


def figure_7_4(out):
    EDGE.clear()
    fig, axes = plt.subplots(2, 4, figsize=(TEXT_WIDTH, 4.35), layout="constrained", sharex=True,
                             height_ratios=[1.3, 1])
    limits = (-1.5, 2.5)
    x = np.array([100 * b / POOL for b in BUDGETS])
    marks = 0
    for j, (condition, share_key, title) in enumerate(WEIGHT_CONDITIONS):
        axis = axes[0, j]
        axis.axhline(0, color=REF, linewidth=0.8)
        for first, colour, style, band, width, open_marker in (("iw", fg.ARMS["iw"], "-", False, 1.0, False),
                                                               ("mis", fg.ARMS["mis"], "-", True, 1.4, False),
                                                               ("mis_split", fg.ARMS["mis_split"], "--", True, 1.4, True)):
            rows = curve(axis, x, arm_contrast(condition, first, "equal"), colour, style, band, width,
                         2.2 if first == "iw" else 2.8, open_marker, limits)
            for b, r in zip(BUDGETS, rows):
                record(out, figure="7.4", condition=condition, method="mean of seven", regime=SPA,
                       quantity=f"{first} minus equal", budget=b, n=r[0], mean=r[1], low=r[2], high=r[3])
        rows = [summary(d.values()) for d in arm_contrast(condition, "mis", "mis_split")]
        marks += squares(axis, x, rows, limits[1] - 0.06 * (limits[1] - limits[0]))
        for b, r in zip(BUDGETS, rows):
            record(out, figure="7.4", condition=condition, method="mean of seven", regime=SPA,
                   quantity="mis minus mis_split", budget=b, n=r[0], mean=r[1], low=r[2], high=r[3])
        axis.set_ylim(*limits)
        axis.set_title(title, fontsize=8)
        x_axis(axis, 80, False)
        share_axis = axes[1, j]
        share_axis.axhline(1, color=REF, linewidth=0.8)
        functions = sorted(SHARES[(share_key, "mis", "alpha", BUDGETS[0])])
        ratio = {m: [SHARES[(share_key, "mis", "alpha", b)][m] / SHARES[(share_key, "equal", "beta", b)][m]
                     for b in BUDGETS] for m in functions}
        for m in functions:
            share_axis.plot(x, ratio[m], color=fg.ARMS["mis"], linewidth=0.5, alpha=0.6)
        share_axis.plot(x, np.mean([ratio[m] for m in functions], axis=0), color=fg.ARMS["mis"], linewidth=1.5,
                        marker="o", markersize=2.5)
        iw = [np.mean([SHARES[(share_key, "iw", "alpha", b)][m] / SHARES[(share_key, "equal", "beta", b)][m]
                       for m in functions]) for b in BUDGETS]
        share_axis.plot(x, iw, color=fg.ARMS["iw"], linewidth=1.2, marker="o", markersize=2.2)
        for b, k in zip(BUDGETS, range(len(BUDGETS))):
            for m in functions:
                record(out, figure="7.4", condition=condition, method=m, regime=SPA, quantity="mis alpha/beta",
                       budget=b, n="", mean=ratio[m][k], low="", high="")
            record(out, figure="7.4", condition=condition, method="mean", regime=SPA, quantity="iw alpha/beta",
                   budget=b, n="", mean=iw[k], low="", high="")
        share_axis.set_ylim(0.7, 4.6)
        x_axis(share_axis, 80, True)
    axes[0, 0].set_ylabel("Accuracy minus Equal (pp)\nmean of 7 functions", fontsize=7.5)
    axes[1, 0].set_ylabel("Acquired weight share\nover count share " r"($\alpha/\beta$)", fontsize=7.5)
    axes[1, 1].set_xlabel("Labelling budget: % of target pool", fontsize=7.5, loc="left")
    handles = [Line2D([], [], color=fg.ARMS["mis"], marker="o", markersize=3),
               Line2D([], [], color=fg.ARMS["mis_split"], linestyle="--", marker="o", markerfacecolor="white", markersize=3),
               Line2D([], [], color=fg.ARMS["iw"], marker="o", markersize=2.5, linewidth=1),
               Line2D([], [], color=fg.ARMS["mis"], linewidth=0.5, alpha=0.7),
               Line2D([], [], color=REF)]
    labels = ["MIS (top: paired 95% band)", "MIS split: MIS share, uniform within groups", "IW",
              "MIS share of each acquisition function (bottom)", r"Equal ($\alpha=\beta$)"]
    if marks:
        handles.append(Line2D([], [], linestyle="", marker="s", markersize=3, color=BLACK))
        labels.append("MIS above MIS split (pointwise 95%, unadjusted)")
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=7)
    return fig, marks


def write(rows, name):
    path = ROOT / "results/summary/results_chapter7" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    fg.apply_style()
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.35, "grid.linewidth": 0.3})
    out_dir = ROOT / "figures/results_chapter7"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    fig = figure_7_3(rows)
    fig.savefig(out_dir / "fig7_3_label_swap_affected_types.pdf")
    fig.savefig(out_dir / "fig7_3_label_swap_affected_types.png", dpi=300)
    plt.close(fig)
    write(rows, "fig7_3_values.csv")
    print(f"fig7_3: {len(rows)} plotted values")
    rows = []
    fig, marks = figure_7_4(rows)
    fig.savefig(out_dir / "fig7_4_weighting_and_share.pdf")
    fig.savefig(out_dir / "fig7_4_weighting_and_share.png", dpi=300)
    plt.close(fig)
    write(rows, "fig7_4_values.csv")
    print(f"fig7_4: {len(rows)} plotted values; MIS-vs-MIS-split marks: {marks}")


if __name__ == "__main__":
    main()
