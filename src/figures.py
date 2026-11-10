"""Shared thesis figure style and plotting helpers.

All thesis figures follow the visual guidelines defined in docs/figure_style.md:
1. Size: 6.5 in full text width; panel titles 9 pt, labels 8 pt, ticks/legends 7 pt; 300 dpi.
2. Panels: No global figure-level title; informative panel titles.
3. Legends: One single unbordered legend placed outside below panels.
4. Colors: Fixed categorical palettes for arms and acquisition methods; monotonic ramps for ordered scales.
5. Reference lines: Dotted neutral grey lines mark null/reference baselines (alpha/beta=1, ESS=100%, etc.).
6. Budgets: X-axis formatted as '% of target pool (labels)'.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

WIDTH = 6.5
NEUTRAL = "#8C8C8C"

# Update arms
ARMS = {
    "equal": "#E69F00",
    "iw": "#009E73",
    "mis": "#0072B2",
    "mis_split": "#56B4E9",
}
ARM_NAMES = {
    "equal": "Equal",
    "iw": "IW",
    "mis": "MIS",
    "mis_split": "MIS split",
}
ARM_MARKERS = {
    "equal": "o",
    "iw": "s",
    "mis": "^",
    "mis_split": "v",
}

SEEN, UNSEEN = NEUTRAL, "#D55E00"

# Drift severity (unseen subtype share)
RHO = {
    0.0: "#F2A97E",
    0.6: "#D55E00",
    1.0: "#7A3500",
}

# Hyperparameter ramps
LEARNING_RATE = {0.001: "#9ECAE1", 0.003: "#4292C6", 0.01: "#08519C"}
UPDATE_RATE = {0.0003: "#A6DDD2", 0.001: "#35A89A", 0.003: "#00574F"}
UPDATE_STEPS = {64: "#EAD9B0", 128: "#D8B365", 256: "#A6761D", 512: "#543005"}
SOURCE_SIZE = {2000: "#A1D99B", 2240: "#41AB5D", 3000: "#006D2C"}
DIMENSION = {8: "#CBC9E2", 16: "#9E9AC8", 32: "#756BB1", 512: "#3F007D"}

# Acquisition methods palette: consistent with literature and archive learning curves
ACQUISITION = {
    "random": "#000000",
    "least_confidence": "#F28E5B",
    "margin": "#D55E00",
    "entropy": "#8C3B00",
    "k_center_source": "#0072B2",
    "k_center_pool": "#56B4E9",
    "kmeans": "#009E73",
    "typiclust": "#7FC97F",
    "maxherding_conditioned": "#0072B2",
    "maxherding_unconditioned": "#009E73",
    "badge": "#CC79A7",
    "clue": "#E69F00",
    "uherding": "#8C8C8C",
    "uherding_pool_bw": "#56B4E9",
    "uherding_pool_bw_unconditioned": "#7FC97F",
}

ACQUISITION_NAMES = {
    "random": "Random",
    "least_confidence": "Least confidence",
    "margin": "Margin",
    "entropy": "Entropy",
    "k_center_source": "k-center (source)",
    "k_center_pool": "k-center (pool)",
    "kmeans": "k-means",
    "typiclust": "TypiClust",
    "maxherding_conditioned": "MaxHerding (cond.)",
    "maxherding_unconditioned": "MaxHerding (uncond.)",
    "badge": "BADGE",
    "clue": "CLUE",
    "uherding": "UHerding (author bw)",
    "uherding_pool_bw": "UHerding (pool bw)",
    "uherding_pool_bw_unconditioned": "UHerding (pool bw, uncond.)",
}

ACQUISITION_MARKERS = {
    "random": "o",
    "least_confidence": "v",
    "margin": "<",
    "entropy": "^",
    "k_center_source": "s",
    "k_center_pool": "p",
    "kmeans": "*",
    "typiclust": "h",
    "maxherding_conditioned": "s",
    "maxherding_unconditioned": "D",
    "badge": "d",
    "clue": "v",
    "uherding": "X",
    "uherding_pool_bw": "P",
    "uherding_pool_bw_unconditioned": "+",
}

CONDITION = {
    "null_source_halves": NEUTRAL,
    "null_pool_halves": NEUTRAL,
    "same_source": NEUTRAL,
    "train_vs_fresh": RHO[0.0],
    "rho_0": RHO[0.0],
    "rho_0.6": RHO[0.6],
    "shift_0.6": RHO[0.6],
    "rho_1": RHO[1.0],
    "shift_1": RHO[1.0],
}

CONDITION_NAMES = {
    "null_source_halves": "Null: source halves",
    "null_pool_halves": "Null: pool halves",
    "same_source": "Null: source halves",
    "train_vs_fresh": "Source vs rho 0 pool",
    "rho_0": "Source vs rho 0 pool",
    "rho_0.6": "rho 0.6",
    "shift_0.6": "rho 0.6",
    "rho_1": "rho 1",
    "shift_1": "rho 1",
}


def apply_style():
    """Apply standard matplotlib rcParams for thesis publication figures."""
    plt.rcParams.update({
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "legend.title_fontsize": 7,
        "lines.linewidth": 1.6,
        "lines.markersize": 4.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.5,
        "savefig.dpi": 300,
        "figure.dpi": 100,
    })


def figure(rows, columns, height, **kwargs):
    """Create a subplots figure adhering to thesis width and layout rules."""
    apply_style()
    return plt.subplots(rows, columns, figsize=(WIDTH, height), layout="constrained", **kwargs)


def reference_line(axis, value, horizontal=True):
    """Draw a dotted neutral reference line across the plot."""
    (axis.axhline if horizontal else axis.axvline)(
        value, color=NEUTRAL, linewidth=0.9, linestyle=":", zorder=1,
    )


def point_range(axis, x, median, low, high, colour, filled=True, label=None):
    """Plot median point with min-max error bar range."""
    axis.errorbar(
        x, median, yerr=[median - low, high - median], fmt="o", color=colour, capsize=1.5,
        elinewidth=0.9, markerfacecolor=colour if filled else "white", markeredgecolor=colour,
        markeredgewidth=1.1, label=label, zorder=3,
    )


def categorical_axis(axis, names):
    """Format x-axis for categorical conditions, rotating tick labels if necessary."""
    if len(names) > 6:
        axis.set_xticks(range(len(names)), names, rotation=60, ha="right")
    else:
        axis.set_xticks(range(len(names)), names)
    axis.set_xlim(-0.6, len(names) - 0.4)


def budget_axis(axis, *, pool, budgets=(25, 250, 1000, 2000)):
    """Learning-curve x-axis: log scale, ticks read '% of target pool (labels)'."""
    axis.set_xscale("log")
    axis.minorticks_off()
    axis.set_xticks(budgets, [f"{100 * b / pool:g}\n({b:,})" for b in budgets])
    axis.set_xlabel("Budget, % of target pool (labels)")


def learning_curve(axis, budgets, mean, low, high, colour, label=None, line="-", marker="o"):
    """Plot learning curve line with markers and shaded statistical band.

    The shaded band (between `low` and `high`) is rendered via `fill_between` using
    the bounds precomputed by the caller. Following `docs/figure_style.md`:
      - Confirmatory results: `mean` is the repeat average, and `low`/`high` are the
        two-sided 95% Student-t confidence intervals over repeats (mean ± t * s / sqrt(N)).
      - Diagnostic / exploratory plots: `mean` is the median, and `low`/`high` represent
        the empirical min–max range across repeats.
    The specific statistical interpretation must be stated in the figure caption.
    Distinct markers (e.g. from `ARM_MARKERS` or `ACQUISITION_MARKERS`) can be passed
    to ensure curves remain distinguishable under grayscale / black-and-white printing.
    """
    axis.plot(budgets, mean, line, marker=marker, markersize=3.5, color=colour, label=label, zorder=3)
    axis.fill_between(budgets, low, high, color=colour, alpha=0.15, linewidth=0)


def reference_levels(axis, source_only=None, all_pool=None):
    """Draw horizontal dotted 'source only' and dashed 'all pool labels' baseline levels."""
    for value, style_, text in ((source_only, ":", "source only"), (all_pool, "--", "all pool labels")):
        if value is None:
            continue
        axis.axhline(value, color="#4D4D4D", linewidth=0.9, linestyle=style_, zorder=1)
        axis.annotate(
            text, (0.01, value), xycoords=("axes fraction", "data"), xytext=(0, 2),
            textcoords="offset points", fontsize=6, color="#4D4D4D",
        )


def legend_below(fig, handles=None, labels=None, columns=4):
    """Attach a single unbordered legend centered horizontally below all panels."""
    if handles is None:
        handles, labels = [], []
        for axis in fig.axes:
            for handle, label in zip(*axis.get_legend_handles_labels()):
                if label not in labels:
                    handles.append(handle)
                    labels.append(label)
    fig.legend(handles, labels, loc="outside lower center", ncol=columns, frameon=False)


def save(fig, path):
    """Save figure with automatic directory creation and resource cleanup."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
