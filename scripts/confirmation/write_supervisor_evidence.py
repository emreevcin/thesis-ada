#!/usr/bin/env python3
"""Make the D-33 one-page supervisor brief from frozen, already-scored tables."""

from pathlib import Path
import textwrap

import matplotlib.pyplot as plt
import pandas as pd

from src import figures

ROOT = Path(__file__).resolve().parents[2]
CORE = ROOT / "results/summary/confirmation_repaired/core_official_test/budget_averaged.csv"
LABEL_SHIFT = ROOT / "results/summary/confirmation_repaired/label_shift_official_test/budget_averaged.csv"
SUMMARY = ROOT / "results/summary/share_sweep"
REVIEW = ROOT / "docs/thesis/review"
RQ1 = "RQ1 regime interaction (SPA gain - AO gain)"
RQ2 = {
    "MIS − Equal": "RQ2 mis-equal [SPA]",
    "MIS split − Equal": "RQ2 mis_split-equal [SPA]",
    "MIS − MIS split": "RQ2 mis-mis_split [SPA]",
}
CONDITIONS = {
    "input_rho_0": "No input shift",
    "input_rho_0.6": "Uniform, ρ = 0.6",
    "input_rho_1": "Uniform, ρ = 1",
    "input_class_dependent": "Class-dependent",
    "posterior_swap": "Label swap",
    "label_common_10": "Common-10 label shift",
}


def example(table, condition, method, contrast):
    matches = table[(table.evaluated_condition == condition) & (table.method == method)
                    & (table.contrast == contrast)]
    if len(matches) != 1 or int(matches.iloc[0].n_pairs) != 5:
        raise ValueError(f"missing or unpaired contrast: {(condition, method, contrast)}")
    return matches.iloc[0]


def fmt(row):
    mean, lo, hi = 100 * row[["mean", "ci_low", "ci_high"]].astype(float)
    return f"{mean:+.2f} pp [{lo:.2f}, {hi:.2f}]"


def horizontal_intervals(ax, rows, colour, offset, label, marker="o"):
    y = [i + offset for i in range(len(rows))]
    mean, lo, hi = [100 * pd.Series([row[k] for row in rows]).to_numpy(float)
                    for k in ("mean", "ci_low", "ci_high")]
    ax.errorbar(mean, y, xerr=[mean-lo, hi-mean], fmt=marker, color=colour,
                capsize=2, elinewidth=1, markersize=4, label=label)


def paragraph(page, text, y, *, width=109, fontsize=9.0):
    for line in textwrap.wrap(text, width=width, break_long_words=False, break_on_hyphens=False):
        page.text(.09, y, line, fontsize=fontsize, va="top", color="#263445")
        y -= .016
    return y


def chart_format(ax, names, xlabel):
    figures.reference_line(ax, 0, horizontal=False)
    ax.set_yticks(range(len(names)), [CONDITIONS[n] for n in names])
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1), ncol=3, frameon=False,
              borderaxespad=.2)


def main():
    core = pd.read_csv(CORE)
    shift = pd.read_csv(LABEL_SHIFT)
    data = pd.concat([core, shift], ignore_index=True)
    SUMMARY.mkdir(parents=True, exist_ok=True)
    core[core.contrast.isin(RQ2.values())].to_csv(SUMMARY / "core_rq2_budget_averaged.csv", index=False)
    shift[shift.contrast.isin(RQ2.values())].to_csv(SUMMARY / "label_shift_rq2_budget_averaged.csv", index=False)
    data = data[(data.metric == "target_accuracy") & (data.budgets == "below_full_pool") & (data.exposure == 0)]
    data[data.contrast == RQ1].to_csv(SUMMARY / "rq1_budget_averaged_interaction.csv", index=False)
    table = data[~data.duplicated(["evaluated_condition", "method", "contrast"], keep="first")]
    rq1_conditions = list(CONDITIONS)
    rq2_conditions = ["input_rho_0", "input_rho_1", "input_class_dependent", "posterior_swap"]
    entropy = example(table, "input_class_dependent", "entropy", RQ1)
    herding = example(table, "posterior_swap", "maxherding_conditioned", RQ1)
    spa = example(table, "posterior_swap", "maxherding_conditioned",
                  "RQ1 gain over random [source_plus_acquired]")
    ao = example(table, "posterior_swap", "maxherding_conditioned",
                 "RQ1 gain over random [acquired_only]")
    uniform = {label: example(table, "input_rho_1", "random", contrast) for label, contrast in RQ2.items()}
    class_dep = example(table, "input_class_dependent", "random", RQ2["MIS − MIS split"])
    swap = example(table, "posterior_swap", "random", RQ2["MIS − Equal"])

    figures.apply_style()
    page = plt.figure(figsize=(8.27, 11.69), facecolor="white")
    page.text(.09, .955, "Scientific Contribution / Evidence Summary",
              fontsize=19, weight="bold", color="#12253b", va="top")
    page.text(.09, .922, "One-shot active domain adaptation  |  MSc thesis  |  16 November 2026",
              fontsize=9.5, color="#536476", va="top")
    paragraph(page, "CIFAR-100 controlled shifts, one labelled target batch, and ResNet-18. "
              "Five paired repeats. Points average the seven budgets below the full pool within each "
              "repeat. Bars are nominal 95% Student-t intervals. The class-dependent score is mean class recall.",
              .894)
    page.text(.09, .832, "RQ1  Does the gain over Random depend on source reuse?",
              fontsize=12, weight="bold", color="#12253b")
    ax = page.add_axes([.28, .650, .60, .148])
    for method, offset in (("entropy", -.14), ("maxherding_conditioned", .14)):
        horizontal_intervals(ax, [example(table, c, method, RQ1) for c in rq1_conditions],
                             figures.ACQUISITION[method], offset, figures.ACQUISITION_NAMES[method],
                             figures.ACQUISITION_MARKERS[method])
    chart_format(ax, rq1_conditions, "Gain over Random with source reuse minus gain with acquired labels only (pp)")
    paragraph(page, f"Label swap, source-conditioned MaxHerding: {fmt(spa)} with source reuse and "
              f"{fmt(ao)} with acquired labels only. The paired interaction was {fmt(herding)}. "
              f"With class-dependent shift, Entropy’s interaction was {fmt(entropy)}. Under label swap, "
              "MaxHerding selected 11.52 points more rows with changed labels. This is a batch diagnostic.", .605)
    paragraph(page, "Su et al. (2020) found acquisition-dependent rankings of iterative updates. De Mathelin et al. "
              "(2022) crossed query and training strategies. Here the paired interaction is measured across controlled shifts.", .534)

    page.text(.09, .477, "RQ2  How much does MIS change with uniform weights within groups?",
              fontsize=12, weight="bold", color="#12253b")
    ax = page.add_axes([.28, .309, .60, .131])
    for (label, contrast), arm, offset in zip(RQ2.items(), ("mis", "mis_split", "equal"), (-.22, 0, .22)):
        horizontal_intervals(ax, [example(table, c, "random", contrast) for c in rq2_conditions],
                             figures.ARMS[arm], offset, label, figures.ARM_MARKERS[arm])
    chart_format(ax, rq2_conditions, "Paired difference with Random acquisition (pp)")
    paragraph(page, f"At ρ = 1, MIS − Equal was {fmt(uniform['MIS − Equal'])} and MIS split − Equal was "
              f"{fmt(uniform['MIS split − Equal'])}. MIS − MIS split was {fmt(uniform['MIS − MIS split'])}. "
              f"The within-group contrast was {fmt(class_dep)} under class-dependent shift. Under label "
              f"swap, MIS − Equal was {fmt(swap)}.", .266)
    paragraph(page, "Ben-David et al. (2010) derive and sweep the source–target mixture weight. Here MIS split "
              "preserves the density-implied acquired share while removing within-group variation. The "
               "observed contrasts assess that distinction. The fitted input-density ratios were identical under the "
              "label swap and its no-shift reference.", .194)
    paragraph(page, "Intervals are unadjusted. The MIS versus MIS split interval does not establish equivalence. "
              "The figures use the existing confirmation evidence and contain no fixed-share sweep outcomes.",
              .136, fontsize=8.5)

    links = [
        ("Su et al. (2020)", "https://arxiv.org/abs/1904.07848", .09),
        ("de Mathelin et al. (2022)", "https://arxiv.org/abs/2103.03757", .29),
        ("Ben-David et al. (2010)", "https://escholarship.org/uc/item/2nv1j9sc", .53),
    ]
    for label, url, x in links:
        page.text(x, .063, label, url=url, fontsize=8, color="#0072B2")
    path = REVIEW / "scientific_contribution_evidence_summary.pdf"
    page.savefig(path, metadata={"Title": "Scientific Contribution / Evidence Summary"})
    print(path)


if __name__ == "__main__":
    main()
