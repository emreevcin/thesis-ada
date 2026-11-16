"""Supporting evidence for Chapter 7 that the main figures show only as levels.

1. Random AO minus each active function under SPA Equal, per budget below the full pool, at rho = 1 and under
   the label swap (the per-function version of Table 7.3).
2. IW minus Equal under SPA, averaged within seed over the seven acquisition functions, per budget and condition.
3. Label swap under AO with equal weights: each active function minus Random, paired within seed, at 250 labels:
   relabelled share of the batch, accuracy on the relabelled and on the unchanged fine types, and the mean cosine
   distance from a relabelled pool image to the nearest acquired image of its fine type (descriptive diagnostic).
   Written as an appendix table.

Means with nominal 95% Student-t intervals over the five seeds of the core block (Section 6.4.3).
Inputs   canonical test-set database (shared loader); results/confirmation_supplemental/
         posterior_swap_conflict_and_confusion_detail.csv (batch composition and coverage, core campaign)
Outputs  results/summary/results_chapter7/supporting_{direct_by_function,iw_minus_equal,label_swap_paired}.csv,
         results/summary/results_chapter7/tableA_label_swap_paired.tex
Run from the repository root:  python scripts/results_chapter7/supporting_numbers.py
"""
import csv
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research_notes/independent_reassessment_2026_11_15/analysis"))
from common import load, tci  # noqa: E402

OUT = ROOT / "results/summary/results_chapter7"
ACTIVE = ["entropy", "badge", "clue", "maxherding_conditioned", "maxherding_unconditioned", "uherding_pool_bw"]
SHORT = {"entropy": "Entropy", "badge": "BADGE", "clue": "CLUE", "maxherding_conditioned": "MaxHerding-C",
         "maxherding_unconditioned": "MaxHerding-U", "uherding_pool_bw": "UHerding-PB"}

_, D, _ = load()
C = D[(D.campaign == "core") & (D.source_exposure_k == 0) & (D.observation_role == "trained_condition")]


def acc(cond, sel, arm, b, metric="target_accuracy"):
    q = C[(C.trained_condition == cond) & (C.selector == sel) & (C.arm == arm) & (C.label_budget == b)]
    return 100 * q.set_index("seed")[metric]


def summ(x):
    m, h, n = tci(list(x))
    return dict(n=n, mean=round(m, 4), low=round(m - h, 4), high=round(m + h, 4))


def direct_by_function():
    rows = []
    for cond in ("input_rho_1", "posterior_swap"):
        q = C[C.trained_condition == cond]
        for b in sorted(x for x, p in q[["label_budget", "pool_size"]].drop_duplicates().itertuples(index=False)
                        if x < p):
            r = acc(cond, "random", "AO", b)
            for f in ACTIVE:
                rows.append(dict(condition=cond, budget=b, function=f,
                                 **summ((r - acc(cond, f, "SPA_equal", b)).dropna())))
    return pd.DataFrame(rows)


def iw_minus_equal():
    rows = []
    for cond in ("input_rho_0", "input_rho_0.6", "input_rho_1", "input_class_dependent", "posterior_swap"):
        q = C[(C.trained_condition == cond) & (C.label_budget < C.pool_size) & C.arm.isin(["SPA_iw", "SPA_equal"])]
        p = q.pivot_table(index=["label_budget", "seed", "selector"], columns="arm", values="target_accuracy")
        per_seed = (100 * (p.SPA_iw - p.SPA_equal)).groupby(["label_budget", "seed"]).mean()
        for b, g in per_seed.groupby(level=0):
            rows.append(dict(condition=cond, budget=int(b), **summ(g.values)))
    return pd.DataFrame(rows)


def label_swap_paired(budget=250):
    detail = {}
    for row in csv.DictReader(open(ROOT / "results/confirmation_supplemental/"
                                   "posterior_swap_conflict_and_confusion_detail.csv")):
        if row["campaign"] == "core" and row["regime"] == "acquired_only" and row["arm"] == "equal" \
                and int(row["budget"]) == budget:
            detail[(row["method"], int(row["trial"]))] = row

    def diag(f, field, scale):
        return pd.Series({s: scale * float(r[field]) for (m, s), r in detail.items() if m == f})

    rows = []
    for f in ACTIVE:
        out = dict(function=f, budget=budget)
        for name, series in [
                ("share_pp", diag(f, "aff_share", 100) - diag("random", "aff_share", 100)),
                ("relabelled_accuracy_pp", acc("posterior_swap", f, "AO", budget, "affected_accuracy")
                 - acc("posterior_swap", "random", "AO", budget, "affected_accuracy")),
                ("unchanged_accuracy_pp", acc("posterior_swap", f, "AO", budget, "unaffected_accuracy")
                 - acc("posterior_swap", "random", "AO", budget, "unaffected_accuracy")),
                ("coverage_distance", diag(f, "cov_1nn_dist_all", 1) - diag("random", "cov_1nn_dist_all", 1))]:
            s = summ(series.dropna())
            out.update({f"{name}_{k}": v for k, v in s.items()})
        rows.append(out)
    return pd.DataFrame(rows)


def tex_label_swap(df):
    def cell(r, name, digits):
        m, lo, hi = r[f"{name}_mean"], r[f"{name}_low"], r[f"{name}_high"]
        f = f"{{:+.{digits}f}}"
        txt = f.format(m).replace("+", "{+}").replace("-", "$-$")
        return (rf"\textbf{{{txt}}}" if (lo > 0 or hi < 0) else txt,
                rf"{{\scriptsize$[{lo:.{digits}f}, {hi:.{digits}f}]$}}")
    lines = [r"\begin{table}[tbp]", r"\centering\footnotesize", r"\renewcommand{\arraystretch}{1.05}",
             r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l r r r r@{}}", r"\toprule",
             r" & Relabelled share & Relabelled acc. & Unchanged acc. & Distance \\",
             r"Minus Random & (pp) & (pp) & (pp) & (cosine) \\", r"\midrule"]
    for _, r in df.iterrows():
        cells = [cell(r, "share_pp", 1), cell(r, "relabelled_accuracy_pp", 1), cell(r, "unchanged_accuracy_pp", 2),
                 cell(r, "coverage_distance", 3)]
        lines.append(f"{SHORT[r.function]} & " + " & ".join(c[0] for c in cells) + r" \\")
        lines.append(" & " + " & ".join(c[1] for c in cells) + r" \\[2pt]")
    lines += [r"\bottomrule", r"\end{tabular*}",
              r"\caption[Label swap: each acquisition function against Random under AO]{Label swap, AO with equal "
              r"weights and 250 labels: each acquisition function minus Random, paired within seed. Share of "
              r"relabelled images in the batch, accuracy on the relabelled and on the unchanged fine types, and the "
              r"mean cosine distance from a relabelled pool image to the nearest acquired image of its fine type in "
              r"the representation of $f_0$ (positive: covered less well; descriptive, computed after the updates). "
              r"Means with nominal 95\% intervals over five seeds; bold: the interval excludes zero.}",
              r"\label{tab:label_swap_paired}", r"\end{table}"]
    return "% Generated by scripts/results_chapter7/supporting_numbers.py.\n" + "\n".join(lines) + "\n"


if __name__ == "__main__":
    a, b, c = direct_by_function(), iw_minus_equal(), label_swap_paired()
    a.to_csv(OUT / "supporting_direct_by_function.csv", index=False)
    b.to_csv(OUT / "supporting_iw_minus_equal.csv", index=False)
    c.to_csv(OUT / "supporting_label_swap_paired.csv", index=False)
    (OUT / "tableA_label_swap_paired.tex").write_text(tex_label_swap(c))
    res = a[a.budget >= 125]
    for cond, g in res.groupby("condition"):
        print(cond, "ahead in mean:", (g["mean"] > 0).sum(), "resolved:", (g.low > 0).sum(), "of", len(g),
              "range %.1f to %.1f" % (g["mean"].min(), g["mean"].max()))
    for cond, g in b.groupby("condition"):
        print(cond, "IW-Equal range %.2f to %.2f" % (g["mean"].min(), g["mean"].max()))
    print(c[["function", "share_pp_mean", "relabelled_accuracy_pp_mean", "relabelled_accuracy_pp_low",
             "relabelled_accuracy_pp_high", "coverage_distance_mean", "coverage_distance_low"]].round(3).to_string())
