"""Figure 7.1 and the appendix figure of acquisition gains (core comparisons, test set).

Figure 7.1   Random acquisition, Equal weights: test accuracy of SPA and AO against the budget for
             no shift, rho = 1 and the label swap, with the no-update model f0.
Figure A     figA_acquisition_gains: gain over Random (function minus Random, paired within seed)
             under SPA and AO for the six other acquisition functions, one block per condition.

Statistics (thesis Section 6.4.3): five seeds of the core block; paired differences within seed;
mean and nominal 95% Student-t interval. Bands of Figure 7.1 are between-seed 95% intervals of each
level; bands of the gains figure are paired 95% intervals, clipped at the axis limits. No
significance markers are drawn; the paired SPA - AO intervals are written to the values file and
reported in Appendix Table A.1.

Inputs  results/confirmation_repaired_scoring/core_scores/s[12]_*.csv (step 512)
        results/summary/confirmation_repaired/source_model_official_test/source_model_official_test.csv
Outputs figures/results_chapter7/fig7_1_source_replay.{pdf,png}, figA_acquisition_gains.{pdf,png}
        results/summary/results_chapter7/fig7_1_values.csv, fig7_2_values.csv
"""

import csv
import glob
import importlib.util
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("thesis_figures", ROOT / "src" / "figures.py")
fg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fg)
import matplotlib.pyplot as plt  # noqa: E402  (backend set by src/figures.py)
from matplotlib.lines import Line2D  # noqa: E402

TEXT_WIDTH = 6.30  # PoliMi3i text width: 16 cm
SPA, AO = "source_plus_acquired", "acquired_only"
SPA_COLOUR, AO_COLOUR, REF = "#000000", "#D55E00", "#7A7A7A"
FUNCTIONS = ["entropy", "badge", "clue", "maxherding_conditioned",
             "maxherding_unconditioned", "uherding_pool_bw"]
SHORT = {"entropy": "Entropy", "badge": "BADGE", "clue": "CLUE",
         "maxherding_conditioned": "MaxHerding-C", "maxherding_unconditioned": "MaxHerding-U",
         "uherding_pool_bw": "UHerding-PB"}
CONDITIONS = [("input_rho_0", "input_rho_0", r"No shift ($\rho=0$)"),
              ("input_rho_1.0", "input_rho_1", r"Unseen subpopulations ($\rho=1$)"),
              ("posterior_swap", "posterior_swap", "Label swap")]
POOL = 2500
EDGE_MARKS = []  # set when a band is cut by the axis


def load_scores():
    index = {}
    for path in glob.glob(str(ROOT / "results/confirmation_repaired_scoring/core_scores/s[12]_*.csv")):
        for row in csv.DictReader(open(path)):
            if row["step"] != "512":
                continue
            key = (row["evaluated_condition"], row["method"], int(row["budget"]),
                   row["regime"], row["arm"], int(row["trial"]))
            index[key] = float(row["target_accuracy"])
    f0 = {}
    for row in csv.DictReader(open(ROOT / "results/summary/confirmation_repaired/"
                                   "source_model_official_test/source_model_official_test.csv")):
        if row["exposure_k"] == "0":
            f0.setdefault(row["evaluated_condition"], {})[int(row["trial"])] = float(row["target_accuracy"])
    return index, f0


SCORES, F0 = load_scores()
SEEDS = sorted({key[-1] for key in SCORES})


def budgets(condition):
    return sorted({key[2] for key in SCORES if key[0] == condition})


def accuracy(condition, method, budget, regime):
    """Seed -> accuracy (%) for Equal weights; the full pool is one shared run per regime."""
    method = "shared_full_pool" if budget == POOL else method
    return {s: 100 * SCORES[(condition, method, budget, regime, "equal", s)]
            for s in SEEDS if (condition, method, budget, regime, "equal", s) in SCORES}


def summary(values):
    """Mean and nominal 95% Student-t interval; returns (n, mean, low, high)."""
    v = np.asarray(list(values), float)
    half = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return len(v), v.mean(), v.mean() - half, v.mean() + half


def paired(a, b):
    common = sorted(set(a) & set(b))
    return [a[s] - b[s] for s in common]


def x_axis(axis, last, counts):
    ticks = [1, 5, 10, 20, 40, 60, 80, 100] if last == 100 else [1, 5, 10, 20, 40, 60, 80]
    shown = {1, 5, 10, 20, 100} if last == 100 else {1, 10, 80}
    axis.set_xscale("log")
    axis.set_xticks(ticks)
    axis.minorticks_off()
    axis.set_xticklabels([(f"{t}%\n{t * POOL // 100:,}" if counts else f"{t}%") if t in shown else ""
                          for t in ticks])
    axis.set_xlim(0.8, last * 1.18)


def draw_curve(axis, x, mean, low, high, regime, limits, size=3.0, width=1.4):
    colour = SPA_COLOUR if regime == SPA else AO_COLOUR
    axis.fill_between(x, low, high, color=colour, alpha=0.11, linewidth=0)
    axis.plot(x, mean, linestyle="-" if regime == SPA else "--", color=colour, linewidth=width,
              marker="o", markersize=size, markerfacecolor=colour if regime == SPA else "white",
              markeredgecolor=colour, markeredgewidth=0.8)
    bottom, top = limits  # bands are clipped at the axis limits (stated in the caption)
    assert all(bottom <= m <= top for m in mean), "a mean lies outside the axis"


def mark_tests(axis, x, low, high, limits, strip="bottom"):
    """Square in a strip at the bottom (Fig. 7.1) or top (Fig. 7.2) of the panel where the
    paired interval of (solid - dashed) excludes 0."""
    bottom, top = limits
    y = bottom + 0.075 * (top - bottom) if strip == "bottom" else top - 0.075 * (top - bottom)
    for xi, lo, hi in zip(x, low, high):
        if lo > 0 or hi < 0:
            axis.plot(xi, y, marker="s", markersize=2.6, color=SPA_COLOUR if lo > 0 else AO_COLOUR,
                      linestyle="", zorder=7)


def legend_items(first, second, test_up, test_down):
    handles = [Line2D([], [], color=SPA_COLOUR, marker="o", markersize=3),
               Line2D([], [], color=AO_COLOUR, linestyle="--", marker="o", markerfacecolor="white",
                      markersize=3),
               Line2D([], [], linestyle="", marker="s", markersize=3, color=SPA_COLOUR),
               Line2D([], [], linestyle="", marker="s", markersize=3, color=AO_COLOUR),
               Line2D([], [], linestyle="", marker="v", markerfacecolor="white",
                      markeredgecolor="#555555", markersize=4)]
    labels = [first, second, test_up, test_down, "band continues beyond the axis"]
    if not EDGE_MARKS:
        handles, labels = handles[:4], labels[:4]
    if test_up is None:  # no significance markers in this figure
        handles, labels = handles[:2] + handles[4:], labels[:2] + labels[4:]
    return handles, labels


def figure_7_1(out_rows):
    EDGE_MARKS.clear()
    limits = {"input_rho_0": (86, 97), "input_rho_1.0": (60, 94), "posterior_swap": (64, 95)}
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH, 2.85), layout="constrained")
    for axis, (condition, f0_key, title) in zip(axes, CONDITIONS):
        grid = budgets(condition)
        x = np.array([100 * b / POOL for b in grid])
        for regime in (SPA, AO):
            stats_ = [summary(accuracy(condition, "random", b, regime).values()) for b in grid]
            mean, low, high = (np.array([s[i] for s in stats_]) for i in (1, 2, 3))
            draw_curve(axis, x, mean, low, high, regime, limits[condition])
            for b, s in zip(grid, stats_):
                out_rows.append(dict(figure="7.1", condition=condition, method="random", regime=regime,
                                     quantity="accuracy", budget=b, n=s[0], mean=s[1], low=s[2], high=s[3]))
        diffs = [summary(paired(accuracy(condition, "random", b, SPA), accuracy(condition, "random", b, AO)))
                 for b in grid]
        # Paired SPA - AO intervals are recorded in the values file and reported in Table A.1, not marked here.
        for b, d in zip(grid, diffs):
            out_rows.append(dict(figure="7.1", condition=condition, method="random", regime="SPA-AO",
                                 quantity="paired difference", budget=b, n=d[0], mean=d[1], low=d[2], high=d[3]))
        f0 = np.mean([100 * v for v in F0[f0_key].values()])
        axis.axhline(f0, color=REF, linewidth=0.9, linestyle=":")
        axis.text(1.0, f0, r" $f_0$", transform=axis.get_yaxis_transform(), va="center", fontsize=7, color="#444444")
        out_rows.append(dict(figure="7.1", condition=condition, method="f0", regime="none", quantity="accuracy",
                             budget=0, n=len(F0[f0_key]), mean=f0, low="", high=""))
        axis.set_ylim(*limits[condition])
        axis.set_title(title, fontsize=8.5)
        x_axis(axis, 100, counts=True)
        axis.grid(axis="x", visible=False)
    axes[0].set_ylabel("Test accuracy (%)")
    axes[1].set_xlabel("Labelling budget: % of target pool (labels)")
    handles, labels = legend_items("SPA: source and acquired examples", "AO: acquired examples only",
                                   None, None)
    handles.append(Line2D([], [], color=REF, linestyle=":"))
    labels.append(r"no-update model $f_0$")
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, columnspacing=1.5)
    return fig


def gains(condition, function, regime):
    return {b: paired(accuracy(condition, function, b, regime), accuracy(condition, "random", b, regime))
            for b in budgets(condition)[:-1]}


def figure_7_2(out_rows):
    EDGE_MARKS.clear()
    limits = {"input_rho_0": (-12, 5), "input_rho_1.0": (-8, 10), "posterior_swap": (-28, 8)}
    yticks = {"input_rho_0": [-10, -5, 0, 5], "input_rho_1.0": [-5, 0, 5, 10],
              "posterior_swap": [-20, -10, 0]}
    fig = plt.figure(figsize=(TEXT_WIDTH, 7.75), layout="constrained")
    blocks = fig.subfigures(4, 1, height_ratios=[1, 1, 1, 0.3])
    for (condition, _, title), block in zip(CONDITIONS, blocks[:3]):
        axes = block.subplots(2, 3, sharex=True, sharey=True)
        grid = budgets(condition)[:-1]
        x = np.array([100 * b / POOL for b in grid])
        for k, function in enumerate(FUNCTIONS):
            axis = axes.flat[k]
            axis.axhline(0, color=REF, linewidth=0.8)
            per_regime = {}
            for regime in (SPA, AO):
                g = gains(condition, function, regime)
                per_regime[regime] = g
                s = [summary(g[b]) for b in grid]
                draw_curve(axis, x, np.array([v[1] for v in s]), np.array([v[2] for v in s]),
                           np.array([v[3] for v in s]), regime, limits[condition], size=2.6, width=1.2)
                for b, v in zip(grid, s):
                    out_rows.append(dict(figure="7.2", condition=condition, method=function, regime=regime,
                                         quantity="gain over random", budget=b, n=v[0], mean=v[1], low=v[2], high=v[3]))
            inter = [summary([a - c for a, c in zip(per_regime[SPA][b], per_regime[AO][b])]) for b in grid]
            for b, v in zip(grid, inter):
                out_rows.append(dict(figure="7.2", condition=condition, method=function, regime="SPA-AO",
                                     quantity="interaction", budget=b, n=v[0], mean=v[1], low=v[2], high=v[3]))
            axis.set_ylim(*limits[condition])
            axis.set_yticks(yticks[condition])
            axis.set_title(SHORT[function], fontsize=8, pad=2)
            x_axis(axis, 80, counts=False)
            axis.grid(axis="x", visible=False)
        block.suptitle(title, fontsize=9, fontweight="bold", x=0.02, ha="left")
        block.supylabel("Gain over Random (pp)", fontsize=7.5)
    handles, labels = legend_items("gain over Random under SPA", "gain over Random under AO", None, None)
    blocks[3].legend(handles, labels, loc="center", ncol=2, frameon=False, fontsize=7,
                     handletextpad=0.4, columnspacing=1.2)
    blocks[3].suptitle("Labelling budget: % of target pool", fontsize=7.5, y=0.98)
    return fig


def write_rows(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    fg.apply_style()
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.35, "grid.linewidth": 0.3})
    figures = ROOT / "figures/results_chapter7"
    figures.mkdir(parents=True, exist_ok=True)
    for name, build, values in (("fig7_1_source_replay", figure_7_1, "fig7_1_values.csv"),
                                ("figA_acquisition_gains", figure_7_2, "fig7_2_values.csv")):
        rows = []
        fig = build(rows)
        fig.savefig(figures / f"{name}.pdf")
        fig.savefig(figures / f"{name}.png", dpi=300)
        plt.close(fig)
        write_rows(rows, ROOT / "results/summary/results_chapter7" / values)
        print(f"{name}: {len(rows)} plotted values")


if __name__ == "__main__":
    main()
