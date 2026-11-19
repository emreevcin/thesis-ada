"""Chapter 7 figures drawn on absolute performance, with every acquisition function shown separately.

Convention shared by all Chapter 7 figures: a line is the mean over the five seeds of a block; a band is the
nominal 95% Student-t interval of that level (absolute panels) or of the paired difference (difference panels);
no significance markers are drawn. Where several acquisition functions share a panel, only Random carries a band.

Figure 7.3    acquisition_absolute       Test accuracy of the seven acquisition functions under SPA and AO,
                                         equal weights, at rho = 0, rho = 1 and under the label swap.
Figure 7.4    weighting_by_function      Weighting under SPA at rho = 1 (accuracy) and under the common label
                                         shift (macro class recall): (a) Random under Equal, IW, MIS and MIS
                                         split; (b) MIS and MIS split minus Equal for each acquisition function
                                         at the 10% budget; (c) acquired weight share over count share (alpha /
                                         beta) and ESS share of MIS for each function at the same budget.
Figure A.x    weighting_by_function_appendix   The same design for the other four core conditions.
Figure 7.5    fixed_share_absolute       Fixed-share experiment, test accuracy of SPA under Equal, MIS split and
                                         fixed shares alpha, with AO as a reference, for Random and UHerding-PB
                                         at rho = 0, rho = 1 and under the label swap.
Figure A.x    fixed_share_absolute_appendix    The same for the class-dependent and the common label shift.

Inputs   results/systematic_analysis_2026_11/05_canonical_all_seeds.sqlite (read-only, through the shared
         loader of the independent reassessment)
Outputs  figures/results_chapter7/<name>.{pdf,png}; results/summary/results_chapter7/<name>_values.csv
Run from the repository root:  python scripts/results_chapter7/revised_figures.py
"""
import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research_notes/independent_reassessment_2026_11_15/analysis"))
from common import load, tci  # noqa: E402

_spec = importlib.util.spec_from_file_location("thesis_figures", ROOT / "src" / "figures.py")
fg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fg)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

TEXT_WIDTH = 6.30
FUNCTIONS = ["random", "entropy", "badge", "clue", "maxherding_conditioned", "maxherding_unconditioned",
             "uherding_pool_bw"]
SHORT = {"random": "Random", "entropy": "Entropy", "badge": "BADGE", "clue": "CLUE",
         "maxherding_conditioned": "MaxHerding-C", "maxherding_unconditioned": "MaxHerding-U",
         "uherding_pool_bw": "UHerding-PB"}
TITLES = {"input_rho_0": r"No shift ($\rho=0$)", "input_rho_0.6": r"$\rho=0.6$",
          "input_rho_1": r"Unseen subpopulations ($\rho=1$)", "input_class_dependent": "Class-dependent",
          "posterior_swap": "Label swap", "label_common_10": "Common label shift (ratio 10)"}
SHORT_TITLE = {"input_rho_0": r"No shift", "input_rho_0.6": r"$\rho=0.6$", "input_rho_1": r"$\rho=1$",
               "input_class_dependent": "Class-dependent", "posterior_swap": "Label swap",
               "label_common_10": "Common label shift"}
ARM_COLOUR = {"SPA_equal": "#E69F00", "SPA_iw": "#009E73", "SPA_mis": "#0072B2", "SPA_mis_split": "#56B4E9"}
ARM_NAME = {"SPA_equal": "Equal", "SPA_iw": "IW", "SPA_mis": "MIS", "SPA_mis_split": "MIS split"}
SHARE_COLOUR = {"SPA_share_010": "#CBC9E2", "SPA_share_025": "#9E9AC8", "SPA_share_050": "#756BB1",
                "SPA_share_075": "#3F007D"}
SHARE_NAME = {"SPA_share_010": r"$\alpha=0.10$", "SPA_share_025": r"$\alpha=0.25$",
              "SPA_share_050": r"$\alpha=0.50$", "SPA_share_075": r"$\alpha=0.75$"}
REF = "#7A7A7A"
AO_REF = "#555555"

_, D, _ = load()
OBS = D[(D.source_exposure_k == 0) & (D.observation_role == "trained_condition")].copy()


def scores(campaign, condition, selector, arm, budget, metric="target_accuracy"):
    q = OBS[(OBS.campaign == campaign) & (OBS.trained_condition == condition) & (OBS.selector == selector)
            & (OBS.arm == arm) & (OBS.label_budget == budget)]
    return (100 * q.set_index("seed")[metric]).to_dict()


def field(campaign, condition, selector, arm, budget, name):
    q = OBS[(OBS.campaign == campaign) & (OBS.trained_condition == condition) & (OBS.selector == selector)
            & (OBS.arm == arm) & (OBS.label_budget == budget)]
    return q.drop_duplicates("seed").set_index("seed")[name].to_dict()


def summary(values):
    m, h, n = tci(list(values))
    return n, m, m - h, m + h


def budgets(campaign, condition):
    q = OBS[(OBS.campaign == campaign) & (OBS.trained_condition == condition)]
    return sorted(b for b, p in q[["label_budget", "pool_size"]].drop_duplicates().itertuples(index=False) if b < p)


def pool(condition):
    return int(OBS[OBS.trained_condition == condition].pool_size.iloc[0])


def x_axis(axis, labels=True, last=80, grid=None, pool_size=None):
    """Budget axis in % of the pool; with grid and pool_size, the label count of each labelled tick beneath."""
    ticks = [t for t in (1, 5, 10, 20, 40, 60, 80) if t <= last]
    axis.set_xscale("log")
    axis.set_xticks(ticks)
    axis.minorticks_off()

    def text(t):
        if grid is None:
            return f"{t}%"
        return f"{t}%\n{min(grid, key=lambda b: abs(100 * b / pool_size - t)):,}"
    axis.set_xticklabels([text(t) if (t in (1, 10, last) and labels) else "" for t in ticks])
    axis.set_xlim(0.8, last * 1.18)
    axis.grid(axis="x", visible=False)


def line(axis, x, rows, colour, style="-", band=False, width=1.3, size=2.6, open_marker=False, alpha=0.15):
    mean, low, high = (np.array([r[i] for r in rows]) for i in (1, 2, 3))
    if band:
        axis.fill_between(x, low, high, color=colour, alpha=alpha, linewidth=0)
    axis.plot(x, mean, linestyle=style, color=colour, linewidth=width, marker="o", markersize=size,
              markerfacecolor="white" if open_marker else colour, markeredgecolor=colour, markeredgewidth=0.7)


def write(rows, name):
    path = ROOT / "results/summary/results_chapter7" / f"{name}_values.csv"
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(fig, name):
    out = ROOT / "figures/results_chapter7"
    fig.savefig(out / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(out / f"{name}.png", dpi=300)
    plt.close(fig)


# ----------------------------------------------------------------------------------------- Figure 7.3
def acquisition_absolute(out):
    conditions = ["input_rho_0", "input_rho_1", "posterior_swap"]
    fig, axes = plt.subplots(3, 2, figsize=(TEXT_WIDTH, 6.9), layout="constrained", sharex=True)
    for i, condition in enumerate(conditions):
        grid = budgets("core", condition)
        x = np.array([100 * b / pool(condition) for b in grid])
        lows, highs = [], []
        for j, (arm, regime) in enumerate((("SPA_equal", "SPA"), ("AO", "AO"))):
            axis = axes[i, j]
            for function in FUNCTIONS:
                rows = [summary(scores("core", condition, function, arm, b).values()) for b in grid]
                line(axis, x, rows, fg.ACQUISITION[function], band=function == "random",
                     width=1.6 if function == "random" else 1.1, size=2.6 if function == "random" else 2.0)
                lows.append(min(r[2] if function == "random" else r[1] for r in rows))
                highs.append(max(r[3] if function == "random" else r[1] for r in rows))
                for b, r in zip(grid, rows):
                    out.append(dict(figure="acquisition_absolute", condition=condition, regime=regime,
                                    method=function, budget=b, n=r[0], mean=r[1], low=r[2], high=r[3]))
            axis.set_title(f"{TITLES[condition]}: {regime}", fontsize=8.5)
            x_axis(axis, labels=i == 2, grid=grid, pool_size=pool(condition))
        span = (np.floor(min(lows)) - 0.5, np.ceil(max(highs)) + 0.5)
        for j in (0, 1):
            axes[i, j].set_ylim(*span)
        axes[i, 0].set_ylabel("Test accuracy (%)")
    for j in (0, 1):
        axes[2, j].set_xlabel("Labelling budget: % of target pool and labels", fontsize=7.5)
    handles = [Line2D([], [], color=fg.ACQUISITION[f], marker="o", markersize=3,
                      linewidth=1.6 if f == "random" else 1.1) for f in FUNCTIONS]
    fig.legend(handles, [SHORT[f] for f in FUNCTIONS], loc="outside lower center", ncol=4, frameon=False,
               fontsize=7)
    return fig


# ----------------------------------------------------------------------------------------- Figure 7.4
def weighting_by_function(out, panels):
    """panels: list of (condition, metric, metric label)."""
    fig = plt.figure(figsize=(TEXT_WIDTH, 7.3), layout="constrained")
    top, middle, bottom = fig.subfigures(3, 1, height_ratios=[1.0, 1.1, 1.0])
    axes_a = top.subplots(1, len(panels))
    axes_b = middle.subplots(1, len(panels), sharey=True)
    axes_c = bottom.subplots(1, len(panels), sharey=True)
    axes_a, axes_b, axes_c = (np.atleast_1d(a) for a in (axes_a, axes_b, axes_c))
    ypos = np.arange(len(FUNCTIONS))[::-1]
    for k, (condition, metric, label) in enumerate(panels):
        grid = budgets("core", condition)
        x = np.array([100 * b / pool(condition) for b in grid])
        lo_all, hi_all = [], []
        for arm in ("SPA_equal", "SPA_iw", "SPA_mis", "SPA_mis_split"):
            rows = [summary(scores("core", condition, "random", arm, b, metric).values()) for b in grid]
            line(axes_a[k], x, rows, ARM_COLOUR[arm], band=arm == "SPA_equal",
                 style="--" if arm == "SPA_mis_split" else "-")
            lo_all += [r[2] for r in rows]
            hi_all += [r[3] for r in rows]
            for b, r in zip(grid, rows):
                out.append(dict(panel="a", condition=condition, metric=metric, method="random", quantity=arm,
                                budget=b, n=r[0], mean=r[1], low=r[2], high=r[3]))
        axes_a[k].set_ylim(np.floor(min(lo_all)) - 0.5, np.ceil(max(hi_all)) + 0.5)
        axes_a[k].set_title(TITLES[condition], fontsize=8.5)
        axes_a[k].set_ylabel(f"{label} (%)", fontsize=7.5)
        x_axis(axes_a[k], grid=grid, pool_size=pool(condition))
        # (b) and (c) at the 10% budget
        b10 = [b for b in grid if round(100 * b / pool(condition)) == 10][0]
        for i, function in enumerate(FUNCTIONS):
            equal = scores("core", condition, function, "SPA_equal", b10, metric)
            for arm, offset in (("SPA_mis", 0.17), ("SPA_mis_split", -0.17)):
                other = scores("core", condition, function, arm, b10, metric)
                n, m, lo, hi = summary(other[s] - equal[s] for s in equal if s in other)
                axes_b[k].plot([lo, hi], [ypos[i] + offset] * 2, color=ARM_COLOUR[arm], linewidth=1.2)
                axes_b[k].plot(m, ypos[i] + offset, marker="o" if arm == "SPA_mis" else "D", markersize=3.4,
                               color=ARM_COLOUR[arm], markerfacecolor=ARM_COLOUR[arm] if arm == "SPA_mis" else "white")
                out.append(dict(panel="b", condition=condition, metric=metric, method=function,
                                quantity=f"{arm} minus SPA_equal", budget=b10, n=n, mean=m, low=lo, high=hi))
            alpha = field("core", condition, function, "SPA_mis", b10, "alpha")
            beta = field("core", condition, function, "SPA_mis", b10, "beta")
            ess = field("core", condition, function, "SPA_mis", b10, "ess_share")
            ratio = [alpha[s] / beta[s] for s in alpha]
            n, m, lo, hi = summary(ratio)
            axes_c[k].plot([lo, hi], [ypos[i]] * 2, color=ARM_COLOUR["SPA_mis"], linewidth=1.2)
            axes_c[k].plot(m, ypos[i], marker="o", markersize=3.4, color=ARM_COLOUR["SPA_mis"])
            e = summary(100 * v for v in ess.values())
            axes_c[k].text(1.02, ypos[i], f"{e[1]:.0f}%", transform=axes_c[k].get_yaxis_transform(),
                           va="center", fontsize=6.8, color="#333333")
            out.append(dict(panel="c", condition=condition, metric="alpha/beta", method=function,
                            quantity="SPA_mis alpha over beta (mean, 95% t interval)", budget=b10, n=n, mean=m,
                            low=lo, high=hi))
            out.append(dict(panel="c", condition=condition, metric="ess_share", method=function,
                            quantity="SPA_mis ESS share of the update set (%)", budget=b10, n=e[0], mean=e[1],
                            low=e[2], high=e[3]))
        axes_b[k].axvline(0, color=REF, linewidth=0.8)
        wide = len(panels) <= 2
        head = f"{SHORT_TITLE[condition]}, {b10} labels"
        axes_b[k].set_title(head, fontsize=7.5 if wide else 6.8)
        axes_c[k].axvline(1, color=REF, linewidth=0.8, linestyle=":")
        axes_c[k].set_title(head, fontsize=7.5 if wide else 6.8)
        axes_c[k].text(1.02, 1.0, "ESS", transform=axes_c[k].transAxes, ha="left", va="bottom",
                       fontsize=6.8, fontweight="bold", color="#333333")
        axes_c[k].set_xlabel(r"$\alpha/\beta$ of MIS (log scale)" if wide else r"$\alpha/\beta$", fontsize=7)
        axes_b[k].set_xlabel(f"{label} minus Equal (pp)" if wide else "minus Equal (pp)", fontsize=7)
        axes_c[k].set_xscale("log")
        axes_c[k].set_xticks([0.5, 1, 2, 4])
        axes_c[k].set_xticklabels(["0.5", "1", "2", "4"])
        axes_c[k].set_xlim(0.4, 5)
        for ax in (axes_b[k], axes_c[k]):
            ax.set_yticks(ypos)
            ax.set_yticklabels([SHORT[f] for f in FUNCTIONS], fontsize=7)
            ax.grid(axis="y", visible=False)
    top.suptitle("(a) Random acquisition under each weighting rule", fontsize=8.2, x=0.01, ha="left")
    middle.suptitle("(b) Each acquisition function at 10% of the pool: weighting rule minus Equal on the same batch",
                    fontsize=8.2, x=0.01, ha="left")
    bottom.suptitle(r"(c) MIS at the same budget: acquired weight share over count share, and ESS share of the update set",
                    fontsize=8.2, x=0.01, ha="left")
    bottom.legend([Line2D([], [], color=ARM_COLOUR["SPA_mis"], marker="o", markersize=3.4),
                   Line2D([], [], color=REF, linestyle=":", linewidth=0.8)],
                  [r"MIS $\alpha/\beta$, mean and 95% interval", r"$\alpha/\beta=1$: share equals count share (Equal)"],
                  loc="outside lower center", ncol=2, frameon=False, fontsize=7)
    for ax in axes_a:
        ax.set_xlabel("Budget: % of pool and labels" if len(panels) <= 2 else "Budget", fontsize=7)
    top.legend([Line2D([], [], color=ARM_COLOUR[a], marker="o", markersize=3,
                       linestyle="--" if a == "SPA_mis_split" else "-")
                for a in ("SPA_equal", "SPA_iw", "SPA_mis", "SPA_mis_split")],
               ["Equal (band: 95% interval)", "IW", "MIS", "MIS split"], loc="outside lower center", ncol=4,
               frameon=False, fontsize=7)
    middle.legend([Line2D([], [], color=ARM_COLOUR["SPA_mis"], marker="o", markersize=3.4),
                   Line2D([], [], color=ARM_COLOUR["SPA_mis_split"], marker="D", markerfacecolor="white",
                          markersize=3.4)],
                  ["MIS minus Equal (paired 95% interval)", "MIS split minus Equal (paired 95% interval)"],
                  loc="outside lower center", ncol=2, frameon=False,
                  fontsize=7)
    return fig


# ----------------------------------------------------------------------------------------- Figure 7.5
def fixed_share_absolute(out, conditions):
    fig = plt.figure(figsize=(TEXT_WIDTH, 6.3), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[2.0, 1.05])
    axes = top.subplots(2, len(conditions), sharex="col")
    axes_e = np.atleast_1d(bottom.subplots(1, len(conditions), sharey=True))
    arms = ["SPA_equal", "SPA_share_010", "SPA_share_025", "SPA_share_050", "SPA_share_075", "SPA_mis_split"]
    for j, condition in enumerate(conditions):
        grid = budgets("d33", condition)
        x = np.array([100 * b / pool(condition) for b in grid])
        for i, selector in enumerate(("random", "uherding_pool_bw")):
            axis = axes[i, j]
            for arm in arms + ["AO"]:
                rows = [summary(scores("d33", condition, selector, arm, b).values()) for b in grid]
                if arm == "AO":
                    line(axis, x, rows, AO_REF, style=":", width=1.1, size=0)
                elif arm in SHARE_COLOUR:
                    line(axis, x, rows, SHARE_COLOUR[arm], width=1.2, size=2.2)
                else:
                    line(axis, x, rows, ARM_COLOUR[arm], style="--" if arm == "SPA_mis_split" else "-",
                         band=arm == "SPA_equal", width=1.4, size=2.4)
                for b, r in zip(grid, rows):
                    out.append(dict(panel="accuracy", condition=condition, method=selector, quantity=arm, budget=b,
                                    n=r[0], mean=r[1], low=r[2], high=r[3]))
            if i == 0:
                axis.set_title(TITLES[condition], fontsize=8.5)
            x_axis(axis, labels=i == 1, last=60, grid=grid, pool_size=pool(condition))
        axes[0, j].set_ylim(*_limits(axes[:, j]))
        axes[1, j].set_ylim(*_limits(axes[:, j]))
        # ESS share of the SPA update set, Random batches
        axis = axes_e[j]
        axis.axhline(100, color=REF, linewidth=0.8, linestyle=":")
        for arm in ["SPA_share_010", "SPA_share_025", "SPA_share_050", "SPA_share_075", "SPA_mis_split", "SPA_mis"]:
            rows = [summary(100 * v for v in field("d33", condition, "random", arm, b, "ess_share").values())
                    for b in grid]
            colour = SHARE_COLOUR.get(arm, ARM_COLOUR.get(arm))
            line(axis, x, rows, colour, style="--" if arm == "SPA_mis_split" else "-", width=1.2, size=2.2)
            for b, r in zip(grid, rows):
                out.append(dict(panel="ess", condition=condition, method="random", quantity=arm, budget=b, n=r[0],
                                mean=r[1], low=r[2], high=r[3]))
        axis.set_ylim(0, 105)
        x_axis(axis, last=60, grid=grid, pool_size=pool(condition))
        axis.set_xlabel("Budget: % of pool and labels", fontsize=7)
    axes[0, 0].set_ylabel("Random\ntest accuracy (%)", fontsize=7.5)
    axes[1, 0].set_ylabel("UHerding-PB\ntest accuracy (%)", fontsize=7.5)
    axes_e[0].set_ylabel("ESS share of the\nupdate set (%)", fontsize=7.5)
    top.suptitle("(a) Test accuracy", fontsize=8.2, x=0.01, ha="left")
    bottom.suptitle("(b) Effective sample size of the SPA update set, Random batches (Equal and AO: 100%)",
                    fontsize=8.2, x=0.01, ha="left")
    handles = [Line2D([], [], color=ARM_COLOUR["SPA_equal"], marker="o", markersize=3)]
    handles += [Line2D([], [], color=SHARE_COLOUR[a], marker="o", markersize=3) for a in SHARE_COLOUR]
    handles += [Line2D([], [], color=ARM_COLOUR["SPA_mis_split"], marker="o", markersize=3, linestyle="--"),
                Line2D([], [], color=AO_REF, linestyle=":")]
    labels = ["Equal"] + [SHARE_NAME[a] for a in SHARE_COLOUR] + ["MIS split (own share)", "AO"]
    top.legend(handles, labels, loc="outside lower center", ncol=7, frameon=False, fontsize=7,
               columnspacing=0.9, handletextpad=0.4)
    bottom.legend([Line2D([], [], color=ARM_COLOUR["SPA_mis"], marker="o", markersize=3)],
                  ["MIS (other lines as in (a))"], loc="outside lower center", ncol=1, frameon=False, fontsize=7)
    return fig


def _limits(column_axes):
    lows, highs = [], []
    for axis in column_axes:
        for ln in axis.get_lines():
            y = np.asarray(ln.get_ydata(), float)
            if y.size:
                lows.append(np.nanmin(y))
                highs.append(np.nanmax(y))
    return np.floor(min(lows)) - 1, np.ceil(max(highs)) + 1


def ess_table():
    """ESS share of the update set (%) at rho = 1, Random acquisition, mean over the five seeds of the core block."""
    arms = [("SPA_equal", "Equal"), ("SPA_mis", "MIS"), ("SPA_mis_split", "MIS split"),
            ("SPA_share_010", r"$\alpha=0.10$"), ("SPA_share_025", r"$\alpha=0.25$"),
            ("SPA_share_050", r"$\alpha=0.50$"), ("SPA_share_075", r"$\alpha=0.75$")]
    grid = budgets("d33", "input_rho_1")
    rows, lines = [], []
    for arm, name in arms:
        cells = []
        for b in grid:
            v = field("d33", "input_rho_1", "random", arm, b, "ess_share")
            m = 100 * float(np.mean(list(v.values())))
            rows.append(dict(arm=arm, budget=b, n=len(v), ess_share_percent=round(m, 2)))
            cells.append(f"{m:.0f}")
        lines.append(f"{name} & " + " & ".join(cells) + r" \\")
    head = " & ".join(f"{round(100 * b / pool('input_rho_1'))}\\% ({b})" for b in grid)
    tex = "\n".join([
        "% Generated by scripts/results_chapter7/revised_figures.py from the canonical test-set records.",
        r"\begin{table}[tbp]", r"\centering\footnotesize", r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l "
        + "r " * len(grid) + "@{}}", r"\toprule", f"Rule & {head} \\\\", r"\midrule", *lines, r"\bottomrule",
        r"\end{tabular*}",
        r"\caption[ESS share of the update set at $\rho=1$]{Effective sample size of the SPA update set as a "
        r"percentage of its number of examples, $(\sum w)^2/(N\sum w^2)$, at $\rho=1$ with Random acquisition, "
        r"by budget (percentage of the pool and label count); mean over the five seeds of the core block. Equal "
        r"weights give 100\%.}",
        r"\label{tab:ess_rho1}", r"\end{table}", ""])
    (ROOT / "results/summary/results_chapter7/tableA_ess_rho1.tex").write_text(tex)
    write(rows, "tableA_ess_rho1")


def main():
    fg.apply_style()
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.35, "grid.linewidth": 0.3})
    jobs = [("fig7_3_acquisition_absolute", acquisition_absolute, ()),
            ("fig7_4_weighting_by_function", weighting_by_function,
             ([("input_rho_1", "target_accuracy", "Test accuracy"),
               ("label_common_10", "macro_class_recall", "Macro class recall")],)),
            ("figA_weighting_by_function", weighting_by_function,
             ([("input_rho_0", "target_accuracy", "Test accuracy"),
               ("input_rho_0.6", "target_accuracy", "Test accuracy"),
               ("input_class_dependent", "target_accuracy", "Test accuracy"),
               ("posterior_swap", "target_accuracy", "Test accuracy")],)),
            ("fig7_5_fixed_share_absolute", fixed_share_absolute,
             (["input_rho_0", "input_rho_1", "posterior_swap"],)),
            ("figA_fixed_share_absolute", fixed_share_absolute,
             (["input_class_dependent", "label_common_10"],))]
    for name, build, args in jobs:
        rows = []
        fig = build(rows, *args)
        save(fig, name)
        write(rows, name)
        print(name, len(rows))


if __name__ == "__main__":
    main()
