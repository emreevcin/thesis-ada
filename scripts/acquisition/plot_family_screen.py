"""Stage A acquisition screen figures in the thesis style (docs/figure_style.md).

Methods sit on the categorical x-axis grouped by family; colour = condition; dot = median over the
three repeats (Random: over its three draws first), bar = range over repeats.

python -m scripts.acquisition.plot_family_screen
"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from src import figures as style
from src.select import FAMILIES

ROOT = Path(__file__).resolve().parents[2]
NAMES = {"random": "Random", "least_confidence": "Least conf.", "margin": "Margin", "entropy": "Entropy",
         "k_center_source": "k-center (source)", "k_center_pool": "k-center (pool)", "kmeans": "k-means",
         "typiclust": "TypiClust", "badge": "BADGE", "clue": "CLUE"}
CONDITIONS = ("rho_0", "rho_0.6", "rho_1")
POOL = 2000  # selections.csv comes from the 2,000-image update-development pools (D-06)


def main():
    selections = pd.read_csv(ROOT / "results/summary/acquisition/family_screen/selections.csv")
    order = [m for family in FAMILIES.values() for m in family]
    per_trial = selections.groupby(["condition", "budget", "method", "trial"]).median(numeric_only=True).reset_index()
    grouped = per_trial.groupby(["condition", "budget", "method"])
    table = grouped.median().join(grouped.min(), rsuffix="_min").join(grouped.max(), rsuffix="_max").reset_index()
    metrics = (("mmd2_to_pool", "MMD² to pool ×1000", 1000, True), ("class_total_variation", "Class TV from pool", 1, False),
               ("unseen_share", "Unseen share (%)", 100, False), ("mean_entropy", "Mean entropy (nats)", 1, False))
    fig, axes = style.figure(len(metrics), 3, 7.6, sharex=True, sharey="row")
    offsets = dict(zip(CONDITIONS, (-.22, 0, .22)))
    for col, budget in enumerate((25, 250, 1000)):
        for row, (metric, label, scale, log) in enumerate(metrics):
            axis = axes[row, col]
            for condition in CONDITIONS:
                if metric == "unseen_share" and condition != "rho_0.6":
                    continue  # unseen share is fixed at 0% and 100% in the other pools
                rows = table[(table.condition == condition) & (table.budget == budget)].set_index("method").loc[order]
                style.point_range(axis, np.arange(len(order)) + offsets[condition], scale * rows[metric],
                                  scale * rows[f"{metric}_min"], scale * rows[f"{metric}_max"],
                                  style.CONDITION[condition])
            if log:
                axis.set_yscale("log")
            if metric == "unseen_share":
                style.reference_line(axis, 60)
            if col == 0:
                axis.set_ylabel(label)
            for edge in np.cumsum([len(f) for f in FAMILIES.values()])[:-1] - .5:
                axis.axvline(edge, color=style.NEUTRAL, linewidth=.6)
        axes[0, col].set_title(f"{budget:,} labels ({100 * budget / POOL:g}% of pool)")
        style.categorical_axis(axes[-1, col], [NAMES[m] for m in order])
    handles = [Line2D([], [], color=style.CONDITION[c], marker="o", linestyle="none") for c in CONDITIONS]
    style.legend_below(fig, handles, [style.CONDITION_NAMES[c] for c in CONDITIONS], columns=3)
    style.save(fig, ROOT / "figures/acquisition/family_screen/selection_properties.png")

    # Overlap within and across families: median Jaccard at each budget (rho conditions pooled).
    overlap = pd.read_csv(ROOT / "results/summary/acquisition/family_screen/overlap.csv")
    overlap = overlap[(overlap.seed_a == 0) & (overlap.seed_b == 0)]
    fig, axes = style.figure(1, 3, 2.9)
    for axis, budget in zip(axes, (25, 250, 1000)):
        matrix = np.eye(len(order))
        for (a, b), value in overlap[overlap.budget == budget].groupby(["method_a", "method_b"]).jaccard.median().items():
            i, j = order.index(a), order.index(b)
            matrix[i, j] = matrix[j, i] = value
        image = axis.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
        axis.set_xticks(range(len(order)), [NAMES[m] for m in order], rotation=90, fontsize=6)
        axis.set_yticks(range(len(order)), [NAMES[m] for m in order] if budget == 25 else [], fontsize=6)
        axis.grid(False)
        axis.set_title(f"{budget:,} labels")
        for edge in np.cumsum([len(f) for f in FAMILIES.values()])[:-1] - .5:
            axis.axvline(edge, color="white", linewidth=1)
            axis.axhline(edge, color="white", linewidth=1)
    fig.colorbar(image, ax=axes, shrink=.8, label="Jaccard overlap (median)")
    style.save(fig, ROOT / "figures/acquisition/family_screen/overlap.png")


if __name__ == "__main__":
    main()
