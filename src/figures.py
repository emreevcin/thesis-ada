"""Shared thesis figure style. Every thesis figure uses these rules, colours and helpers.

Rules (also in docs/figure_style.md):
1. Size: full text width 6.5 in; panel titles 9 pt, labels 8 pt, ticks and legends 7 pt; PNG at 300 dpi.
2. No figure-level title. The caption in the text says what the figure shows. Panel titles name
   the panel only ("Repeat 1 of 3", "Null: pool halves").
3. One legend per figure, below the panels, no frame.
4. Repeats are "Repeat 1–3" (independent random data splits); split IDs appear only in captions.
5. Across-repeat summaries: dot or line = median, bar or band = range (minimum–maximum) of the
   repeats. Statistical results that need intervals use mean and 95% t intervals instead and say so.
6. Colour follows the entity in every figure:
   - weighting arms: categorical (Equal, IW, MIS, MIS split);
   - ordered quantities (rho, learning rate, source size, feature dimension): one hue, light to dark;
   - neutral grey is reserved for references: the null, seen fine types, superseded variants.
   Fit mode is shown by marker fill: filled = cross-fitted or the main variant, open = in-sample or
   the superseded variant. Never encode the same thing two different ways in two figures.
7. Dotted grey reference lines mark the value expected without an effect (alpha/beta = 1, AUC = 0.5,
   ESS = 100%). Grids are light; top and right spines are off.
8. Budgets on the x-axis read as "% of pool (labels)".
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WIDTH = 6.5
NEUTRAL = "#8C8C8C"
ARMS = {"equal": "#E69F00", "iw": "#009E73", "mis": "#0072B2", "mis_split": "#56B4E9"}
ARM_NAMES = {"equal": "Equal", "iw": "IW", "mis": "MIS", "mis_split": "MIS split"}
SEEN, UNSEEN = NEUTRAL, "#D55E00"
RHO = {0.0: "#F2A97E", 0.6: "#D55E00", 1.0: "#7A3500"}          # unseen share: light to dark vermillion
LEARNING_RATE = {0.001: "#9ECAE1", 0.003: "#4292C6", 0.01: "#08519C"}
UPDATE_RATE = {0.0003: "#A6DDD2", 0.001: "#35A89A", 0.003: "#00574F"}      # teal ramp: update-stage learning rate
UPDATE_STEPS = {64: "#EAD9B0", 128: "#D8B365", 256: "#A6761D", 512: "#543005"}  # brown ramp: update length
SOURCE_SIZE = {2000: "#A1D99B", 2240: "#41AB5D", 3000: "#006D2C"}
DIMENSION = {8: "#CBC9E2", 16: "#9E9AC8", 32: "#756BB1", 512: "#3F007D"}
# Acquisition methods keep the colours of the archive learning curves (Random black, Margin vermillion,
# BADGE pink, CLUE orange); new methods take a shade of their family's hue so that one representative
# per family is always distinct: uncertainty = vermillion shades, coverage = blue/green, hybrid = pink/orange.
ACQUISITION = {"random": "#000000", "least_confidence": "#F28E5B", "margin": "#D55E00", "entropy": "#8C3B00",
               "k_center_source": "#0072B2", "k_center_pool": "#56B4E9", "kmeans": "#009E73", "typiclust": "#7FC97F",
               "maxherding_conditioned": "#0072B2", "maxherding_unconditioned": "#009E73",
               "badge": "#CC79A7", "clue": "#E69F00", "uherding": "#8C8C8C", "uherding_pool_bw": "#56B4E9",
               "uherding_pool_bw_unconditioned": "#7FC97F"}
ACQUISITION_NAMES = {"random": "Random", "least_confidence": "Least confidence", "margin": "Margin",
                     "entropy": "Entropy", "k_center_source": "k-center (source)", "k_center_pool": "k-center (pool)",
                     "kmeans": "k-means", "typiclust": "TypiClust",
                     "maxherding_conditioned": "MaxHerding (conditioned)",
                     "maxherding_unconditioned": "MaxHerding (unconditioned)",
                     "badge": "BADGE", "clue": "CLUE",
                     "uherding": "UHerding (author bw)", "uherding_pool_bw": "UHerding (pool bw)",
                     "uherding_pool_bw_unconditioned": "UHerding (pool bw, uncond.)"}
CONDITION = {"null_source_halves": NEUTRAL, "null_pool_halves": NEUTRAL, "same_source": NEUTRAL,
             "train_vs_fresh": RHO[0.0], "rho_0": RHO[0.0], "rho_0.6": RHO[0.6], "shift_0.6": RHO[0.6],
             "rho_1": RHO[1.0], "shift_1": RHO[1.0]}
CONDITION_NAMES = {"null_source_halves": "Null: source halves", "null_pool_halves": "Null: pool halves",
                   "same_source": "Null: source halves", "train_vs_fresh": "Source vs rho 0 pool",
                   "rho_0": "Source vs rho 0 pool", "rho_0.6": "rho 0.6", "shift_0.6": "rho 0.6", "rho_1": "rho 1",
                   "shift_1": "rho 1"}


def apply_style():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "legend.fontsize": 7, "legend.title_fontsize": 7, "lines.linewidth": 1.6,
        "lines.markersize": 4.5, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.alpha": .25, "grid.linewidth": .5, "savefig.dpi": 300, "figure.dpi": 100,
    })


def figure(rows, columns, height, **kwargs):
    apply_style()
    return plt.subplots(rows, columns, figsize=(WIDTH, height), layout="constrained", **kwargs)


def reference_line(axis, value, horizontal=True):
    (axis.axhline if horizontal else axis.axvline)(value, color=NEUTRAL, linewidth=.9, linestyle=":", zorder=1)


def point_range(axis, x, median, low, high, colour, filled=True, label=None):
    axis.errorbar(x, median, yerr=[median - low, high - median], fmt="o", color=colour, capsize=1.5,
                  elinewidth=.9, markerfacecolor=colour if filled else "white", markeredgecolor=colour,
                  markeredgewidth=1.1, label=label, zorder=3)


def categorical_axis(axis, names):
    if len(names) > 6:
        axis.set_xticks(range(len(names)), names, rotation=60, ha="right")
    else:
        axis.set_xticks(range(len(names)), names)
    axis.set_xlim(-.6, len(names) - .4)


def budget_axis(axis, *, pool, budgets=(25, 250, 1000, 2000)):
    """Learning-curve x-axis: log scale, ticks read '% of target pool' with the label count below.

    `pool` is required: the 2,000-image update-development pools (D-06) and the 2,500-image
    main-design pools (D-09, R12) give different percentages for the same label count.
    """
    axis.set_xscale("log")
    axis.minorticks_off()
    axis.set_xticks(budgets, [f"{100 * b / pool:g}\n({b:,})" for b in budgets])
    axis.set_xlabel("Budget, % of target pool (labels)")


def learning_curve(axis, budgets, mean, low, high, colour, label=None, line="-"):
    """One method: mean line with markers and a shaded band (95% t interval or range, as captioned)."""
    axis.plot(budgets, mean, line, marker="o", markersize=3, color=colour, label=label, zorder=3)
    axis.fill_between(budgets, low, high, color=colour, alpha=.15, linewidth=0)


def reference_levels(axis, source_only=None, all_pool=None):
    """Dotted 'source only' and dashed 'all pool labels' reference levels, labelled at the left."""
    for value, style_, text in ((source_only, ":", "source only"), (all_pool, "--", "all pool labels")):
        if value is None:
            continue
        axis.axhline(value, color="#4D4D4D", linewidth=.9, linestyle=style_, zorder=1)
        axis.annotate(text, (0.01, value), xycoords=("axes fraction", "data"), xytext=(0, 2),
                      textcoords="offset points", fontsize=6, color="#4D4D4D")


def legend_below(fig, handles=None, labels=None, columns=4):
    if handles is None:
        handles, labels = [], []
        for axis in fig.axes:
            for handle, label in zip(*axis.get_legend_handles_labels()):
                if label not in labels:
                    handles.append(handle)
                    labels.append(label)
    fig.legend(handles, labels, loc="outside lower center", ncol=columns, frameon=False)


def save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
