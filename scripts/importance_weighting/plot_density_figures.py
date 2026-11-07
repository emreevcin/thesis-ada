"""Step 4 density figures in the thesis style (docs/figure_style.md).

Each value is first the median over draws and seeds within a repeat, then the median over the
three repeats; bars and bands show the range over the repeats. Colour = condition (grey nulls,
vermillion ramp for rho), marker fill = fit mode (filled cross-fitted, open in-sample).

python -m scripts.importance_weighting.plot_density_figures
"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from src import figures as style

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "figures/importance_weighting"
DEVELOPMENT_POOL = 2000  # the records plotted here come from the 2,000-image update-development pools (D-06)
METRICS = (("alpha_ratio", "α / β", 1.0), ("ess", "ESS share (%)", 100.0), ("domain_auc", "Domain AUC", 0.5))
CONDITIONS = ("null_pool_halves", "train_vs_fresh", "shift_0.6", "shift_1")


def over_repeats(frame, keys, columns):
    per_trial = frame.groupby(keys + ["trial"])[columns].median().reset_index()
    grouped = per_trial.groupby(keys)[columns]
    return grouped.median().join(grouped.min(), rsuffix="_min").join(grouped.max(), rsuffix="_max").reset_index()


def condition_handles(conditions, modes=True):
    handles = [Line2D([], [], color=style.CONDITION[c], marker="o", linestyle="none") for c in conditions]
    labels = [style.CONDITION_NAMES[c] for c in conditions]
    if modes:
        handles += [Line2D([], [], color=style.NEUTRAL, marker="o", linestyle="none"),
                    Line2D([], [], color=style.NEUTRAL, marker="o", markerfacecolor="white", linestyle="none")]
        labels += ["cross-fitted", "fitted and scored on the same rows"]
    return handles, labels


def settings_figure(table, settings, names, path, modes=("cross_fit",), log_ratio=True, height=6.2):
    """Rows = alpha/beta, ESS, domain AUC; x = density setting; colour = condition; fill = mode."""
    fig, axes = style.figure(3, 1, height, sharex=True)
    offsets = np.linspace(-.27, .27, len(CONDITIONS) * len(modes))
    for axis, (metric, ylabel, reference) in zip(axes, METRICS):
        scale = 100 if metric == "ess" else 1
        slot = 0
        for condition in CONDITIONS:
            for mode in modes:
                rows = settings.merge(table[(table.condition == condition) & (table["mode"] == mode)], how="left")
                style.point_range(axis, np.arange(len(rows)) + offsets[slot], scale * rows[metric],
                                  scale * rows[f"{metric}_min"], scale * rows[f"{metric}_max"],
                                  style.CONDITION[condition], filled=mode == "cross_fit")
                slot += 1
        style.reference_line(axis, reference)
        axis.set_ylabel(ylabel)
        if metric == "alpha_ratio" and log_ratio:
            axis.set_yscale("log")
    style.categorical_axis(axes[-1], names)
    style.legend_below(fig, *condition_handles(CONDITIONS, modes=len(modes) > 1), columns=3)
    style.save(fig, path)


def reliability():
    records = pd.read_csv(ROOT / "results/importance_weighting/density_reliability/records.csv")
    records = records[(records.budget == 25) & records.mis_alpha.notna()].copy()
    records["alpha_ratio"], records["ess"] = records.mis_alpha / records.beta, records.mis_ess_share
    records = records[records["mode"] == "cross_fit"]
    table = over_repeats(records, ["condition", "dimension", "components", "covariance", "mode"],
                         ["alpha_ratio", "ess", "domain_auc"])
    settings = table[["dimension", "components", "covariance"]].drop_duplicates().sort_values(
        ["dimension", "covariance", "components"]).reset_index(drop=True)
    names = [f"{d}D, {c} {'diag.' if v == 'diag' else 'full'}" for d, c, v in settings.itertuples(index=False)]
    settings_figure(table, settings, names, FIGURES / "density_reliability/density_settings.png")


def candidates():
    frame = pd.read_csv(ROOT / "results/summary/importance_weighting/density_candidates/weights_by_fit.csv")
    frame = frame.rename(columns={"ar": "alpha_ratio", "auc": "domain_auc"})
    small = frame[frame.budget == 25]
    table = over_repeats(small, ["condition", "candidate", "mode"], ["alpha_ratio", "ess", "domain_auc"])
    order = ["pca8_diag", "pca16_lw", "raw512_lw", "raw512_half"]
    names = ["PCA 8, diagonal", "PCA 16, Ledoit–Wolf", "Raw 512, Ledoit–Wolf", "Raw 512, shrinkage 0.5"]
    settings_figure(table, pd.DataFrame(dict(candidate=order)), names,
                    FIGURES / "density_candidates/candidate_settings.png", modes=("cross_fit", "in_sample"),
                    height=5.6)

    # Budget: alpha/beta and ESS against budget, one column per candidate (cross-fitted).
    budget = over_repeats(frame[frame["mode"] == "cross_fit"], ["condition", "candidate", "budget"],
                          ["alpha_ratio", "ess"])
    shown = order[:3]
    fig, axes = style.figure(2, len(shown), 4.0, sharex=True, sharey="row")
    for column, candidate in enumerate(shown):
        for condition in CONDITIONS:
            rows = budget[(budget.candidate == candidate) & (budget.condition == condition)].sort_values("budget")
            x = rows.budget
            for row, metric, scale in ((0, "alpha_ratio", 1), (1, "ess", 100)):
                axis = axes[row, column]
                axis.plot(x, scale * rows[metric], "-o", color=style.CONDITION[condition])
                axis.fill_between(x, scale * rows[f"{metric}_min"], scale * rows[f"{metric}_max"],
                                  color=style.CONDITION[condition], alpha=.15, linewidth=0)
        axes[0, column].set_title(names[column])
        style.budget_axis(axes[1, column], pool=DEVELOPMENT_POOL, budgets=(25, 125, 500, 2000))
        style.reference_line(axes[0, column], 1)
        style.reference_line(axes[1, column], 100)
    axes[0, 0].set_ylabel("α / β")
    axes[1, 0].set_ylabel("ESS share (%)")
    style.legend_below(fig, *condition_handles(CONDITIONS, modes=False), columns=4)
    style.save(fig, FIGURES / "density_candidates/budget.png")

    # PCA loss: domain classifier AUC against the number of retained principal components.
    classifier = pd.read_csv(ROOT / "results/summary/importance_weighting/density_candidates/domain_classifier.csv")
    curve = over_repeats(classifier, ["condition", "k"], ["domain_auc"])
    fig, axis = style.figure(1, 1, 2.8)
    for condition in CONDITIONS:
        rows = curve[curve.condition == condition].sort_values("k")
        axis.plot(rows.k, rows.domain_auc, "-o", color=style.CONDITION[condition],
                  label=style.CONDITION_NAMES[condition])
        axis.fill_between(rows.k, rows.domain_auc_min, rows.domain_auc_max, color=style.CONDITION[condition],
                          alpha=.15, linewidth=0)
    axis.set_xscale("log", base=2)
    axis.set_xticks([2, 4, 8, 16, 32, 64, 128, 256, 512], ["2", "4", "8", "16", "32", "64", "128", "256", "512\n(raw)"])
    axis.minorticks_off()
    axis.set_xlabel("Features given to the domain classifier (source-only PCA components)")
    axis.set_ylabel("Domain AUC")
    style.reference_line(axis, .5)
    style.reference_line(axis, 8, horizontal=False)
    style.legend_below(fig, columns=4)
    style.save(fig, FIGURES / "density_candidates/pca_drift_loss.png")


def pool_reference():
    table = pd.read_csv(ROOT / "results/summary/importance_weighting/pool_reference/cifar_summary.csv")
    table = table[(table.budget == 25) & (table.components == 1) & (table.reg_covar == 1e-2)]
    columns = ("same_source", "rho_0", "rho_0.6", "rho_1")
    fig, axes = style.figure(2, len(columns), 3.9, sharex=True, sharey="row")
    dims = [8, 16, 32, 512]
    for column, condition in enumerate(columns):
        for reference, colour, filled in (("pool", style.ARMS["mis"], True), ("acquired", style.NEUTRAL, False)):
            for covariance, line in (("diag", "-"), ("full", "--")):
                rows = table[(table.condition == condition) & (table.reference == reference)
                             & (table.covariance == covariance)].sort_values("dimension")
                x = [dims.index(d) for d in rows.dimension]
                for row, value, low, high in ((0, rows.alpha / rows.beta, rows.alpha_min / rows.beta,
                                               rows.alpha_max / rows.beta),
                                              (1, 100 * rows.ess_share, 100 * rows.ess_share_min,
                                               100 * rows.ess_share_max)):
                    axis = axes[row, column]
                    axis.plot(x, value, line, color=colour, marker="o",
                              markerfacecolor=colour if filled else "white")
                    axis.fill_between(x, low, high, color=colour, alpha=.12, linewidth=0)
        axes[0, column].set_title(style.CONDITION_NAMES[condition])
        axes[1, column].set_xticks(range(4), ["8", "16", "32", "512\n(raw)"])
        axes[1, column].set_xlabel("Feature dimension")
        style.reference_line(axes[0, column], 1)
        style.reference_line(axes[1, column], 100)
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylabel("α / β")
    axes[1, 0].set_ylabel("ESS share (%)")
    handles = [Line2D([], [], color=style.ARMS["mis"], marker="o"),
               Line2D([], [], color=style.NEUTRAL, marker="o", markerfacecolor="white"),
               Line2D([], [], color=style.NEUTRAL), Line2D([], [], color=style.NEUTRAL, linestyle="--")]
    labels = ["p_T fitted on the whole pool (adopted)", "fitted on the 25 acquired images (superseded)",
              "diagonal covariance", "full covariance"]
    style.legend_below(fig, handles, labels, columns=2)
    style.save(fig, FIGURES / "pool_reference/reference_density.png")


def reference_targets():
    records = pd.read_csv(ROOT / "results/importance_weighting/reference_targets/records.csv")
    composition = pd.read_csv(ROOT / "results/summary/importance_weighting/reference_targets/composition.csv")
    acquisitions = ("random", "entropy", "k-center")
    names = {"random": "Random", "entropy": "Entropy top-k", "k-center": "k-center greedy"}
    conditions = ("rho_0", "rho_0.6", "rho_1")
    arms = (("equal", "equal", "-"), ("iw", "iw", "-"), ("mis", "mis", "-"), ("mis_split", "mis_split", "-"),
            ("mis_raw512", "mis", "--"), ("mis_split_raw512", "mis_split", "--"))
    for space, column in (("pca8", "mmd2_pca8"), ("raw512", "mmd2_raw512")):
        table = over_repeats(records, ["condition", "acquisition", "budget", "arm"], [column])
        fig, axes = style.figure(3, 3, 6.4, sharex=True, sharey="row")
        for row, condition in enumerate(conditions):
            for col, acquisition in enumerate(acquisitions):
                axis = axes[row, col]
                for arm, colour_key, line in arms:
                    rows = table[(table.condition == condition) & (table.acquisition == acquisition)
                                 & (table.arm == arm)].sort_values("budget")
                    axis.plot(rows.budget, 1000 * rows[column], line, marker="o", markersize=3,
                              color=style.ARMS[colour_key])
                    axis.fill_between(rows.budget, 1000 * rows[f"{column}_min"], 1000 * rows[f"{column}_max"],
                                      color=style.ARMS[colour_key], alpha=.08, linewidth=0)
                axis.set_yscale("log")
                if row == 0:
                    axis.set_title(names[acquisition])
                if col == 0:
                    axis.set_ylabel(f"{style.CONDITION_NAMES[condition]}\nMMD² ×1000")
                if row == 2:
                    style.budget_axis(axis, pool=DEVELOPMENT_POOL)
        handles = [Line2D([], [], color=style.ARMS[k], linestyle=l, marker="o", markersize=3) for _, k, l in arms]
        labels = ["Equal", "IW", "MIS (PCA 8)", "MIS split (PCA 8)", "MIS (raw 512, cross-fitted)",
                  "MIS split (raw 512, cross-fitted)"]
        style.legend_below(fig, handles, labels, columns=3)
        style.save(fig, FIGURES / f"reference_targets/weighted_mmd_{space}.png")

    # Representativeness of the acquired rows: MMD to the pool (raw 512) and unseen fine-type share.
    acquired = over_repeats(records[records.arm == "equal"], ["condition", "acquisition", "budget"],
                            ["acquired_mmd2_raw512"])
    unseen = over_repeats(composition, ["condition", "acquisition", "budget"], ["acquired_unseen_share"])
    fig, axes = style.figure(2, 3, 4.0, sharex=True, sharey="row")
    for col, acquisition in enumerate(acquisitions):
        for condition in conditions:
            colour = style.RHO[float(condition.split("_")[1])]
            rows = acquired[(acquired.condition == condition) & (acquired.acquisition == acquisition)]
            rows = rows[rows.budget < 2000].sort_values("budget")
            axes[0, col].plot(rows.budget, 1000 * rows.acquired_mmd2_raw512, "-o", color=colour, markersize=3,
                              label=style.CONDITION_NAMES[condition])
            rows = unseen[(unseen.condition == condition) & (unseen.acquisition == acquisition)].sort_values("budget")
            axes[1, col].plot(rows.budget, 100 * rows.acquired_unseen_share, "-o", color=colour, markersize=3)
            style.reference_line(axes[1, col], 100 * {"rho_0": 0, "rho_0.6": .6, "rho_1": 1}[condition])
        axes[0, col].set_title(names[acquisition])
        axes[0, col].set_yscale("log")
        style.budget_axis(axes[1, col], pool=DEVELOPMENT_POOL)
    axes[0, 0].set_ylabel("Acquired vs pool\nMMD² ×1000 (raw 512)")
    axes[1, 0].set_ylabel("Unseen fine types\nin acquired set (%)")
    style.legend_below(fig, columns=3)
    style.save(fig, FIGURES / "reference_targets/acquired_representativeness.png")


ARM_LINES = (("equal", "equal", "-"), ("iw", "iw", "-"), ("mis", "mis", "-"), ("mis_split", "mis_split", "-"),
             ("mis_raw512", "mis", "--"), ("mis_split_raw512", "mis_split", "--"))
ARM_LABELS = ["Equal", "IW", "MIS (PCA 8)", "MIS split (PCA 8)", "MIS (raw 512, cross-fitted)",
              "MIS split (raw 512, cross-fitted)"]


def arm_legend(fig):
    handles = [Line2D([], [], color=style.ARMS[k], linestyle=l, marker="o", markersize=3) for _, k, l in ARM_LINES]
    style.legend_below(fig, handles, ARM_LABELS, columns=3)


def ess_behaviour():
    records = pd.read_csv(ROOT / "results/summary/importance_weighting/ess_behaviour/records.csv")
    random = records[records.method.isin(["random", "any"])]
    conditions = ("rho_0", "rho_0.6", "rho_1")

    def budget_figure(rows_spec, path, height):
        table = over_repeats(random, ["condition", "budget", "arm"], [c for _, c, _ in rows_spec])
        fig, axes = style.figure(len(rows_spec), 3, height, sharex=True, sharey="row")
        for col, condition in enumerate(conditions):
            for row, (label, column, reference) in enumerate(rows_spec):
                axis = axes[row, col]
                for arm, colour, line in ARM_LINES:
                    rows = table[(table.condition == condition) & (table.arm == arm)].sort_values("budget")
                    axis.plot(rows.budget, 100 * rows[column], line, marker="o", markersize=3, color=style.ARMS[colour])
                    axis.fill_between(rows.budget, 100 * rows[f"{column}_min"], 100 * rows[f"{column}_max"],
                                      color=style.ARMS[colour], alpha=.08, linewidth=0)
                if reference is not None:
                    style.reference_line(axis, reference)
                if col == 0:
                    axis.set_ylabel(label)
            axes[0, col].set_title(style.CONDITION_NAMES[condition])
            style.budget_axis(axes[-1, col], pool=DEVELOPMENT_POOL)
        arm_legend(fig)
        style.save(fig, path)

    budget_figure((("Full-update ESS share (%)", "ess_share", 100), ("Source-group ESS share (%)", "source_ess_share", 100),
                   ("Acquired-group ESS share (%)", "acquired_ess_share", 100)),
                  FIGURES / "ess_behaviour/full_and_group_ess.png", 6.4)
    budget_figure((("Step ESS, p5 (%)", "step_ess_p05", 100),
                   ("Step α, mean (%)", "step_alpha_mean", None),
                   ("Step α, max (%)", "step_alpha_max", None),
                   ("No-acquired steps (%)", "steps_without_acquired", None)),
                  FIGURES / "ess_behaviour/step_behaviour.png", 7.6)

    # Acquisition dependence of the MIS (PCA 8) acquired group at 25 and 250 labels.
    from src.select import FAMILIES
    names = {"random": "Random", "least_confidence": "Least conf.", "margin": "Margin", "entropy": "Entropy",
             "k_center_source": "k-center (source)", "k_center_pool": "k-center (pool)", "kmeans": "k-means",
             "typiclust": "TypiClust", "badge": "BADGE", "clue": "CLUE"}
    order = [m for family in FAMILIES.values() for m in family]
    mis = records[(records.arm == "mis") & (records.budget < 2000)].copy()
    mis["alpha_ratio"] = mis.alpha / mis.beta
    table = over_repeats(mis, ["condition", "budget", "method"], ["alpha_ratio", "acquired_ess_share", "ess_share"])
    fig, axes = style.figure(3, 2, 6.0, sharex=True, sharey="row")
    offsets = dict(zip(conditions, (-.22, 0, .22)))
    for col, budget in enumerate((25, 250)):
        for row, (column, label, scale, reference) in enumerate((("alpha_ratio", "α / β", 1, 1),
                                                                 ("acquired_ess_share", "Acquired-group ESS (%)", 100, 100),
                                                                 ("ess_share", "Full-update ESS (%)", 100, 100))):
            axis = axes[row, col]
            for condition in conditions:
                rows = table[(table.condition == condition) & (table.budget == budget)].set_index("method").loc[order]
                style.point_range(axis, np.arange(len(order)) + offsets[condition], scale * rows[column],
                                  scale * rows[f"{column}_min"], scale * rows[f"{column}_max"], style.CONDITION[condition])
            style.reference_line(axis, reference)
            for edge in np.cumsum([len(f) for f in FAMILIES.values()])[:-1] - .5:
                axis.axvline(edge, color=style.NEUTRAL, linewidth=.6)
            if col == 0:
                axis.set_ylabel(label)
        axes[0, col].set_title(f"MIS (PCA 8), {budget} labels")
        style.categorical_axis(axes[-1, col], [names[m] for m in order])
    style.legend_below(fig, *condition_handles(conditions, modes=False), columns=3)
    style.save(fig, FIGURES / "ess_behaviour/acquisition_dependence.png")


def main():
    ess_behaviour()
    reference_targets()
    pool_reference()
    reliability()
    candidates()


if __name__ == "__main__":
    main()
