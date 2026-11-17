"""Figures 7.7 and 7.8 of the thesis.

Figure 7.7  Rare-class label shift (core block). Rows: recall of the rare class and overall test accuracy for
            Random under SPA and AO, each with the equal-class control of the same total size and the no-update
            model f0; then the mean over the six other acquisition functions minus Random for the rare-class
            recall. No significance markers are drawn; the regime contrast and the change from f0 relative to the
            control are written to the values file.
Figure 7.8  Source exposure n_exp in {0, 10, 20} at rho = 1 (core block). (a) Random, SPA and AO with the f0 of each
            level. (b) Change from n_exp = 0 of SPA minus AO and of MIS split minus Equal, averaged over all seven
            acquisition functions within seed. Each level retrains and reselects the source model, so the contrasts
            measure the joint source-training and validation intervention.

Statistics: the seed is the unit (five seeds). Differences are formed within seed; means over functions are
taken within seed before the nominal 95% Student-t interval across seeds.

Inputs  results/confirmation_repaired_scoring/label_shift_scores/*.csv, core_scores/*.csv (step 512)
        results/summary/confirmation_repaired/source_model_official_test/source_model_official_test.csv
Outputs figures/results_chapter7/fig7_7_rare_class_label_shift.{pdf,png}
        figures/results_chapter7/fig7_8_source_exposure.{pdf,png}
        results/summary/results_chapter7/fig7_7_values.csv, fig7_8_values.csv
"""

import csv
import glob
import importlib.util
import re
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
SPA, AO, REF = "#000000", "#D55E00", "#7A7A7A"
CTL_SPA, CTL_AO = "#9A9A9A", "#E3AE8C"
EXPOSURE = {10: "#41AB5D", 20: "#006D2C"}
SEEDS = [76960, 76961, 76962, 76963, 76964]
OTHERS = ["entropy", "badge", "clue", "maxherding_conditioned", "maxherding_unconditioned", "uherding_pool_bw"]
SCORES = ROOT / "results/confirmation_repaired_scoring"
F0_FILE = ROOT / "results/summary/confirmation_repaired/source_model_official_test/source_model_official_test.csv"


def t_interval(values):
    v = np.asarray(list(values), float)
    if len(v) != len(SEEDS):
        raise ValueError(f"expected {len(SEEDS)} paired seeds, got {len(v)}")
    sd = v.std(ddof=1)
    half = stats.t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v))
    return v.mean(), v.mean() - half, v.mean() + half


def excludes_zero(low, high):
    return low > 0 or high < 0


def write(rows, name):
    path = ROOT / "results/summary/results_chapter7" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_scores(files, key_of):
    table = {}
    for path in files:
        for row in csv.DictReader(open(path)):
            if row["step"] == "512":
                table[key_of(path, row)] = row
    return table


def load_f0():
    table = {}
    for row in csv.DictReader(open(F0_FILE)):
        table[(row["evaluated_condition"], int(row["exposure_k"]), int(row["trial"]))] = row
    return table


def budget_axis(axis, labels=True):
    ticks = [1, 5, 10, 20, 40, 60, 80, 100]
    axis.set_xscale("log")
    axis.set_xticks(ticks)
    axis.minorticks_off()
    axis.set_xticklabels([f"{t}%" if labels and t in (1, 10, 100) else "" for t in ticks])
    axis.set_xlim(0.8, 118)
    axis.grid(axis="x", visible=False)


def draw_curve(axis, x, stats_rows, colour, style, open_marker, band=True, width=1.4, size=2.8):
    s = np.array(stats_rows)
    if band:
        axis.fill_between(x, s[:, 1], s[:, 2], color=colour, alpha=0.12, linewidth=0)
    axis.plot(x, s[:, 0], linestyle=style, color=colour, linewidth=width, marker="o", markersize=size,
              markerfacecolor="white" if open_marker else colour, markeredgecolor=colour, markeredgewidth=0.8)


def f0_line(axis, value):
    axis.axhline(value, color=REF, linestyle=":", linewidth=0.9)
    axis.text(1.0, value, r" $f_0$", transform=axis.get_yaxis_transform(), va="center", fontsize=7, color="#444444")


# --------------------------------------------------------------------------- Figure 7.7 (Appendix A.4)
RARE = [("label_rare_2", 2), ("label_rare_5", 5), ("label_rare_10", 10)]
METRICS = [("changed_class_recall", "Recall of the\nrare class (%)", (40, 101)),
           ("target_accuracy", "Overall test\naccuracy (%)", (80, 100))]
FUNCTION_ORDER = ["random"] + OTHERS
SHORT = {"random": "Random", "entropy": "Entropy", "badge": "BADGE", "clue": "CLUE",
         "maxherding_conditioned": "MaxHerding-C", "maxherding_unconditioned": "MaxHerding-U",
         "uherding_pool_bw": "UHerding-PB"}


def count_axis(axis, pool, last=100, labels=True, budgets=None):
    """Budget axis in % of the pool, with the actual label count of the labelled ticks beneath."""
    ticks = [t for t in (1, 5, 10, 20, 40, 60, 80, 100) if t <= last]

    def count(t):
        if budgets:
            return min(budgets, key=lambda b: abs(100 * b / pool - t))
        return round(pool * t / 100)
    axis.set_xscale("log")
    axis.set_xticks(ticks)
    axis.minorticks_off()
    axis.set_xticklabels([f"{t}%\n{count(t):,}" if labels and t in (1, 10, last) else "" for t in ticks])
    axis.set_xlim(0.8, last * 1.18)
    axis.grid(axis="x", visible=False)


def figure_7_7(out):
    scores = load_scores(glob.glob(str(SCORES / "label_shift_scores/*.csv")),
                         lambda p, r: (r["evaluated_condition"], r["method"], int(r["budget"]), r["regime"],
                                       r["arm"], int(r["trial"])))
    f0 = load_f0()

    def score(condition, method, budget, regime, metric):
        values = {}
        for seed in SEEDS:
            row = scores.get((condition, method, budget, regime, "equal", seed)) or \
                scores.get((condition, "shared_full_pool", budget, regime, "equal", seed))
            values[seed] = 100 * float(row[metric])
        return values

    def f0_score(condition, metric):
        return {s: 100 * float(f0[(condition, 0, s)][metric]) for s in SEEDS}

    fig = plt.figure(figsize=(TEXT_WIDTH, 7.0), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[2.15, 1.25])
    axes = top.subplots(2, 3, sharex="col")
    axes3 = bottom.subplots(1, 3, sharey=True)
    for j, (condition, ratio) in enumerate(RARE):
        control = condition + "_control"
        budgets = sorted({k[2] for k in scores if k[0] == condition})
        pool = budgets[-1]
        x = np.array([100 * b / pool for b in budgets])
        for i, (metric, ylabel, limits) in enumerate(METRICS):
            axis = axes[i, j]
            base, base_ctl = f0_score(condition, metric), f0_score(control, metric)
            curves = {}
            for cond, band, width, size, colours in [(control, False, 0.9, 2.0, (CTL_SPA, CTL_AO)),
                                                     (condition, True, 1.4, 2.8, (SPA, AO))]:
                for regime, colour, style, open_marker in [("source_plus_acquired", colours[0], "-", False),
                                                           ("acquired_only", colours[1], "--", True)]:
                    values = [score(cond, "random", b, regime, metric) for b in budgets]
                    curves[(cond, regime)] = values
                    draw_curve(axis, x, [t_interval(v.values()) for v in values], colour, style, open_marker, band,
                               width, size)
            for k, b in enumerate(budgets):
                spa, ao = curves[(condition, "source_plus_acquired")][k], curves[(condition, "acquired_only")][k]
                m, lo, hi = t_interval(spa[s] - ao[s] for s in SEEDS)
                out.append(dict(figure="A.4", condition=condition, metric=metric, method="random", budget=b,
                                budget_percent=round(x[k], 3), quantity="SPA minus AO", mean=m, low=lo, high=hi))
                for regime in ("source_plus_acquired", "acquired_only"):
                    shifted, ctl = curves[(condition, regime)][k], curves[(control, regime)][k]
                    for name, d in [("minus f0", {s: shifted[s] - base[s] for s in SEEDS}),
                                    ("minus f0, shifted minus control",
                                     {s: (shifted[s] - base[s]) - (ctl[s] - base_ctl[s]) for s in SEEDS})]:
                        m, lo, hi = t_interval(d.values())
                        out.append(dict(figure="A.4", condition=condition, metric=metric, method="random", budget=b,
                                        budget_percent=round(x[k], 3), quantity=f"{regime} {name}", mean=m, low=lo,
                                        high=hi))
            f0_line(axis, np.mean(list(base.values())))
            axis.set_ylim(*limits)
            count_axis(axis, pool, labels=i == 1, budgets=budgets)
            if j == 0:
                axis.set_ylabel(ylabel, fontsize=7.5)
            if i == 0:
                axis.set_title(f"Rare class, ratio {ratio}\n({200 // ratio} rare-class test images)", fontsize=7.8)
        # bottom row: rare-class recall under AO for every acquisition function (absolute)
        axis = axes3[j]
        grid = budgets[:-1]
        for function in FUNCTION_ORDER:
            rows = [t_interval(score(condition, function, b, "acquired_only", "changed_class_recall").values())
                    for b in grid]
            draw_curve(axis, x[:-1], rows, fg.ACQUISITION[function], "-", False, band=function == "random",
                       width=1.6 if function == "random" else 1.1, size=2.6 if function == "random" else 2.0)
            for b, r in zip(grid, rows):
                out.append(dict(figure="A.4", condition=condition, metric="changed_class_recall", method=function,
                                budget=b, budget_percent=round(100 * b / pool, 3), quantity="acquired_only level",
                                mean=r[0], low=r[1], high=r[2]))
            if function != "random":  # paired difference from Random, recorded for the text
                for b in grid:
                    a, r = score(condition, function, b, "acquired_only", "changed_class_recall"), \
                        score(condition, "random", b, "acquired_only", "changed_class_recall")
                    m, lo, hi = t_interval(a[s] - r[s] for s in SEEDS)
                    out.append(dict(figure="A.4", condition=condition, metric="changed_class_recall", method=function,
                                    budget=b, budget_percent=round(100 * b / pool, 3),
                                    quantity="acquired_only minus random", mean=m, low=lo, high=hi))
        f0_line(axis, np.mean(list(f0_score(condition, "changed_class_recall").values())))
        axis.set_ylim(20, 101)
        count_axis(axis, pool, last=80, budgets=budgets)
        axis.set_xlabel("Budget: % of pool and labels", fontsize=7)
    axes3[0].set_ylabel("Rare-class recall\nunder AO (%)", fontsize=7.5)
    top.suptitle("(a) Random acquisition under SPA and AO, with the balanced control of the same size",
                 fontsize=8.2, x=0.01, ha="left")
    bottom.suptitle("(b) All acquisition functions under AO", fontsize=8.2, x=0.01, ha="left")
    handles = [Line2D([], [], color=SPA, marker="o", markersize=3),
               Line2D([], [], color=AO, linestyle="--", marker="o", markerfacecolor="white", markersize=3),
               Line2D([], [], color=CTL_SPA, linewidth=0.9),
               Line2D([], [], color=CTL_AO, linestyle="--", linewidth=0.9),
               Line2D([], [], color=REF, linestyle=":")]
    labels = ["SPA", "AO", "SPA, balanced control", "AO, balanced control", r"no-update model $f_0$"]
    top.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, fontsize=7,
               columnspacing=1.0, handletextpad=0.4)
    handles = [Line2D([], [], color=fg.ACQUISITION[f], marker="o", markersize=3,
                      linewidth=1.6 if f == "random" else 1.1) for f in FUNCTION_ORDER]
    bottom.legend(handles, [SHORT[f] for f in FUNCTION_ORDER], loc="outside lower center", ncol=7, frameon=False,
                  fontsize=6.8, columnspacing=0.8, handletextpad=0.3)
    return fig


# --------------------------------------------------------------------------- Figure 7.2 (source exposure)
FUNCTIONS = ["random"] + OTHERS
LEVEL_COLOUR = {0: "#A1D99B", 10: "#41AB5D", 20: "#006D2C"}


def figure_7_8(out):
    def key(path, row):
        match = re.search(r"limited_k(\d+)", path)
        return (int(match.group(1)) if match else 0, row["method"], int(row["budget"]), row["regime"], row["arm"],
                int(row["trial"]))
    files = [f for f in glob.glob(str(SCORES / "core_scores/*.csv")) if "limited_k" in f or "input_rho_1.0" in f]
    scores = load_scores(files, key)
    f0 = load_f0()
    budgets = sorted({k[2] for k in scores})
    x = np.array([100 * b / 2500 for b in budgets])

    def acc(level, method, budget, regime, arm):
        method = "shared_full_pool" if budget == 2500 else method
        return {s: 100 * float(scores[(level, method, budget, regime, arm, s)]["target_accuracy"]) for s in SEEDS}

    fig = plt.figure(figsize=(TEXT_WIDTH, 5.4), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1, 1])
    top.suptitle(r"(a) Test accuracy, Random acquisition, with $n_{\mathrm{exp}}$ source images per unseen fine type",
                 fontsize=8.2, x=0.01, ha="left")
    axes = top.subplots(1, 3, sharey=True)
    for axis, level in zip(axes, (0, 10, 20)):
        spa = [acc(level, "random", b, "source_plus_acquired", "equal") for b in budgets]
        ao = [acc(level, "random", b, "acquired_only", "equal") for b in budgets]
        draw_curve(axis, x, [t_interval(v.values()) for v in spa], SPA, "-", False)
        draw_curve(axis, x, [t_interval(v.values()) for v in ao], AO, "--", True)
        base = {s: 100 * float(f0[("input_rho_1", level, s)]["target_accuracy"]) for s in SEEDS}
        f0_line(axis, np.mean(list(base.values())))
        out.append(dict(figure="7.2", panel="a", exposure=level, budget=0, quantity="f0 accuracy",
                        **dict(zip(("mean", "low", "high"), t_interval(base.values())))))
        for b, s_, a_ in zip(budgets, spa, ao):
            for name, v in [("SPA accuracy", s_), ("AO accuracy", a_)]:
                out.append(dict(figure="7.2", panel="a", exposure=level, budget=b, quantity=name,
                                **dict(zip(("mean", "low", "high"), t_interval(v.values())))))
        axis.set_ylim(60, 95)
        count_axis(axis, 2500)
        axis.set_title(rf"$n_{{\mathrm{{exp}}}}={level}$", fontsize=7.8)
    axes[0].set_ylabel("Test accuracy (%)", fontsize=7.5)
    top.legend([Line2D([], [], color=SPA, marker="o", markersize=3),
                Line2D([], [], color=AO, linestyle="--", marker="o", markerfacecolor="white", markersize=3),
                Line2D([], [], color=REF, linestyle=":")],
               ["SPA", "AO", r"$f_0$ of that level"], loc="outside lower center", ncol=3, frameon=False, fontsize=7)

    bottom.suptitle("(b) The two gaps at each exposure level, Random acquisition, paired within seed",
                    fontsize=8.2, x=0.01, ha="left")
    panels = bottom.subplots(1, 2)
    contrasts = [("SPA minus AO (pp)", ("source_plus_acquired", "equal"), ("acquired_only", "equal"), (-8, 8)),
                 ("MIS split minus Equal under SPA (pp)", ("source_plus_acquired", "mis_split"),
                  ("source_plus_acquired", "equal"), (-2, 3))]

    def function_mean(level, budget, first, second):
        methods = FUNCTIONS if budget < 2500 else ["shared_full_pool"]
        return {s: np.mean([acc(level, m, budget, *first)[s] - acc(level, m, budget, *second)[s] for m in methods])
                for s in SEEDS}

    for axis, (name, first, second, limits) in zip(panels, contrasts):
        axis.axhline(0, color=REF, linewidth=0.8)
        for level in (0, 10, 20):
            rows = []
            for b in budgets:
                a, c = acc(level, "random", b, *first), acc(level, "random", b, *second)
                m, lo, hi = t_interval(a[s] - c[s] for s in SEEDS)
                rows.append((m, lo, hi))
                out.append(dict(figure="7.2", panel="b", exposure=level, budget=b, quantity=f"{name}, Random",
                                mean=m, low=lo, high=hi))
            draw_curve(axis, x, rows, LEVEL_COLOUR[level], "-", False)
        for level in (10, 20):  # planned exposure contrast: change from n_exp = 0, mean of seven functions
            for b in budgets:
                now, ref = function_mean(level, b, first, second), function_mean(0, b, first, second)
                m, lo, hi = t_interval(now[s] - ref[s] for s in SEEDS)
                out.append(dict(figure="7.2", panel="table", exposure=level, budget=b,
                                quantity=f"{name}, mean of 7 functions, minus n_exp=0", mean=m, low=lo, high=hi))
        axis.set_ylim(*limits)
        count_axis(axis, 2500)
        axis.set_title(name, fontsize=7.8)
        axis.set_xlabel("Budget: % of pool and labels", fontsize=7)
    bottom.legend([Line2D([], [], color=LEVEL_COLOUR[l], marker="o", markersize=3) for l in (0, 10, 20)],
                  [rf"$n_{{\mathrm{{exp}}}}={l}$" for l in (0, 10, 20)], loc="outside lower center", ncol=3,
                  frameon=False, fontsize=7)
    return fig


def exposure_table(rows):
    """Appendix table: planned exposure contrasts (change from n_exp = 0, mean of seven functions within seed)."""
    sel = [r for r in rows if r.get("panel") == "table"]
    budgets = sorted({r["budget"] for r in sel})
    lines = [r"\begin{table}[tbp]", r"\centering\scriptsize", r"\renewcommand{\arraystretch}{1.05}",
             r"\setlength{\tabcolsep}{1.5pt}",
             r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l " + "r " * len(budgets) + "@{}}", r"\toprule",
             "Contrast, $n_{\\mathrm{exp}}$ & " + " & ".join(f"{round(100 * b / 2500)}\\%" for b in budgets)
             + r" \\", r"\midrule"]
    for name, label in [("SPA minus AO (pp)", "SPA $-$ AO"), ("MIS split minus Equal under SPA (pp)",
                                                             "MIS split $-$ Equal")]:
        for level in (10, 20):
            cells = [next(r for r in sel if r["quantity"].startswith(name) and r["exposure"] == level
                          and r["budget"] == b) for b in budgets]
            means = []
            for c in cells:
                t = f"{c['mean']:+.2f}".replace("+", "{+}").replace("-", "$-$")
                means.append(rf"\textbf{{{t}}}" if (c["low"] > 0 or c["high"] < 0) else t)
            lines.append(f"{label}, {level} & " + " & ".join(means) + r" \\")
            lines.append(" & " + " & ".join(rf"{{\tiny$[{c['low']:.2f}, {c['high']:.2f}]$}}" for c in cells)
                         + r" \\[2pt]")
    lines += [r"\bottomrule", r"\end{tabular*}",
              r"\caption[Planned source-exposure contrasts]{Planned source-exposure contrasts at $\rho=1$: change "
              r"from $n_{\mathrm{exp}}=0$ of SPA $-$ AO and of MIS split $-$ Equal under SPA, each averaged within "
              r"seed over the seven acquisition functions (the full pool is one shared batch), in percentage points "
              r"by budget as a percentage of the pool. Each exposure level has its own source training, validation "
              r"and $f_0$. Means with nominal 95\% intervals over five seeds; bold: the interval excludes zero.}",
              r"\label{tab:exposure_change}", r"\end{table}"]
    return "% Generated by scripts/results_chapter7/label_shift_and_exposure_figures.py.\n" + "\n".join(lines) + "\n"


def main():
    fg.apply_style()
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.35, "grid.linewidth": 0.3})
    out_dir = ROOT / "figures/results_chapter7"
    for builder, stem, values in [(figure_7_7, "fig7_7_rare_class_label_shift", "fig7_7_values.csv"),
                                  (figure_7_8, "fig7_8_source_exposure", "fig7_8_values.csv")]:
        rows = []
        fig = builder(rows)
        fig.savefig(out_dir / f"{stem}.pdf")
        fig.savefig(out_dir / f"{stem}.png", dpi=300)
        plt.close(fig)
        write(rows, values)
        if stem == "fig7_8_source_exposure":
            (ROOT / "results/summary/results_chapter7/tableA_exposure_change.tex").write_text(exposure_table(rows))
    print("done")


if __name__ == "__main__":
    main()
