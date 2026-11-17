"""Appendix tables for Section 7.1: the regime contrast SPA - AO (Random, equal weights) on the test set.

Table A (per budget): for each core condition (zero exposure) and each budget, including the full pool,
    Delta_s = acc(Random, SPA Equal) - acc(Random, AO), paired within seed,
plus the accuracy of the no-update model f0 averaged over seeds and paired update-minus-f0 contrasts at 1%.
Table B (label shift): for each label-shift condition, Delta_s averaged within seed over the budgets below the
full pool, and the same average minus that of its balanced control of equal size.

Means with nominal 95 % Student-t intervals over five seeds (Section 6.4.3). Reads the canonical read-only score
database through the shared loader of the independent reassessment. Writes
results/summary/results_chapter7/tableA_regime_{by_budget,label_shift}.{csv,tex}
and tableA_regime_vs_f0_at_one_percent.csv.
Run from the repository root:  python scripts/results_chapter7/regime_contrast_tables.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research_notes/independent_reassessment_2026_11_15/analysis"))
import pandas as pd  # noqa: E402
from common import load, tci  # noqa: E402

OUT = ROOT / "results/summary/results_chapter7"
CORE = [("input_rho_0", r"$\rho=0$"), ("input_rho_0.6", r"$\rho=0.6$"), ("input_rho_1", r"$\rho=1$"),
        ("input_class_dependent", "Class-dep."), ("posterior_swap", "Label swap"),
        ("label_common_10", "Common, 10")]
LABEL = [(f"label_{kind}_{r}", f"{kind.capitalize()}, ratio {r}") for kind in ("common", "rare") for r in (2, 5, 10)]


def regime_pairs(d):
    c = d[d.campaign.isin(["core", "label_shift"]) & (d.source_exposure_k == 0)
          & (d.observation_role == "trained_condition") & d.selector.isin(["random", "shared_full_pool"])
          & d.arm.isin(["AO", "SPA_equal"])]
    p = c.pivot_table(index=["trained_condition", "label_budget", "pool_size", "seed"], columns="arm",
                      values="target_accuracy").reset_index()
    p["delta"] = 100 * (p.SPA_equal - p.AO)
    return p


def summary(x):
    m, h, n = tci(x)
    return dict(mean=m, lo=m - h, hi=m + h, n_pairs=n)


def by_budget(p, f0):
    rows = []
    for cond, _ in CORE:
        q = p[p.trained_condition == cond]
        for (b, n_pool), g in q.groupby(["label_budget", "pool_size"]):
            rows.append(dict(condition=cond, budget=int(b), pct=round(100 * b / n_pool), **summary(g.delta)))
        f = f0[(f0.source_exposure_k == 0) & (f0.evaluated_condition == cond)].target_accuracy
        rows.append(dict(condition=cond, budget=-1, pct=-1, mean=100 * f.mean(), lo=float("nan"),
                         hi=float("nan"), n_pairs=len(f)))
    return pd.DataFrame(rows)


def smallest_budget_vs_f0(p, f0):
    rows = []
    for cond, _ in CORE:
        g = p[p.trained_condition == cond]
        updates = g[g.label_budget == g.label_budget.min()].set_index("seed")
        baseline = f0[(f0.source_exposure_k == 0) & (f0.evaluated_condition == cond)].set_index("seed")
        paired = updates.join(baseline[["target_accuracy"]], how="inner", validate="one_to_one")
        assert len(paired) == len(updates) == len(baseline) == 5, cond
        for arm in ("AO", "SPA_equal"):
            rows.append(dict(condition=cond, budget=int(updates.label_budget.iloc[0]), arm=arm,
                             **summary(100 * (paired[arm] - paired.target_accuracy))))
    return pd.DataFrame(rows)


def label_shift(p):
    below = p[p.label_budget < p.pool_size]
    avg = below.groupby(["trained_condition", "seed"]).delta.mean()
    rows = []
    for cond, _ in LABEL:
        own = avg.loc[cond]
        ctrl = avg.loc[cond + "_control"]
        rows.append(dict(condition=cond, **{f"avg_{k}": v for k, v in summary(own).items()},
                         **{f"minus_control_{k}": v for k, v in summary((own - ctrl).dropna()).items()}))
    return pd.DataFrame(rows)


def num(x):
    return f"{x:+.2f}".replace("+", "{+}").replace("-", "$-$")


def cell(m, lo, hi):
    bold = lo > 0 or hi < 0
    return (f"\\textbf{{{num(m)}}}" if bold else num(m)), f"{{\\scriptsize$[{lo:.2f}, {hi:.2f}]$}}"


def tex_by_budget(df, vs_f0):
    pcts = sorted(x for x in df.pct.unique() if x > 0)
    lines = [r"\begin{table}[tbp]", r"\centering\scriptsize", r"\renewcommand{\arraystretch}{1.05}",
             r"\setlength{\tabcolsep}{1.5pt}",
             r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l " + "r " * len(pcts) + "@{}}",
             r"\toprule", "Condition & " + " & ".join(f"{x}\\%" for x in pcts) + r" \\", r"\midrule"]
    for key, name in CORE:
        g = df[df.condition == key].set_index("pct")
        means, cis = [], []
        for x in pcts:
            m, c = cell(g.loc[x, "mean"], g.loc[x, "lo"], g.loc[x, "hi"])
            means.append(m)
            cis.append(c.replace(r"\scriptsize", r"\tiny"))  # eight interval columns must fit the text width
        lines.append(f"{name} & " + " & ".join(means) + r" \\")
        lines.append(f"{{\\scriptsize $f_0$: {g.loc[-1, 'mean']:.1f}\\%}} & " + " & ".join(cis) + r" \\[2pt]")
    lines += [
        r"\bottomrule", r"\end{tabular*}", r"\par\medskip",
        r"\begin{tabular*}{0.77\textwidth}{@{\extracolsep{\fill}}l r r@{}}",
        r"\toprule",
        r"At the 1\% budget & AO $- f_0$ & SPA $- f_0$ \\", r"\midrule",
    ]
    for key, name in CORE:
        g = vs_f0[vs_f0.condition == key].set_index("arm")
        values = [" ".join(cell(g.loc[arm, "mean"], g.loc[arm, "lo"], g.loc[arm, "hi"]))
                  for arm in ("AO", "SPA_equal")]
        lines.append(f"{name} & " + " & ".join(values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular*}",
              r"\caption[Regime and no-update contrasts by budget]{Random acquisition and equal weights. "
              r"Top: SPA $-$ AO by budget as a percentage of the pool, with mean test accuracy of the no-update "
              r"model $f_0$ below each condition. All functions acquire the same batch at 100\%. "
              r"Bottom: AO and SPA against $f_0$ at 1\% (25 labels, or 7 under the common label shift). "
              r"Contrasts are in percentage points. Class-dep. denotes class-dependent shift and Common, 10 "
              r"the common label shift with ratio 10. Bold means the pointwise paired 95\% interval over "
              r"five seeds excludes zero.}",
              r"\label{tab:regime_by_budget}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def tex_label_shift(df):
    lines = [r"\begin{table}[tbp]", r"\centering\footnotesize", r"\renewcommand{\arraystretch}{1.05}",
             r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l r r@{}}", r"\toprule",
             r"Label shift & SPA $-$ AO & Shifted minus balanced control \\", r"\midrule"]
    for key, name in LABEL:
        r = df[df.condition == key].iloc[0]
        a = cell(r.avg_mean, r.avg_lo, r.avg_hi)
        b = cell(r.minus_control_mean, r.minus_control_lo, r.minus_control_hi)
        lines.append(f"{name} & {a[0]} & {b[0]} \\\\")
        lines.append(f" & {a[1]} & {b[1]} \\\\[2pt]")
    lines += [r"\bottomrule", r"\end{tabular*}",
              r"\caption[Regime contrast under label shift]{SPA $-$ AO for Random acquisition and equal weights "
              r"under label shift, averaged within each seed over the budgets below the full pool, and the same "
              r"average minus that of the balanced control of equal size. Test accuracy in percentage points; "
              r"bold: the paired nominal 95\% interval over five seeds excludes zero.}",
              r"\label{tab:regime_label_shift}", r"\end{table}"]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    _, d, f0 = load()
    p = regime_pairs(d)
    a, b = by_budget(p, f0), label_shift(p)
    vs_f0 = smallest_budget_vs_f0(p, f0)
    OUT.mkdir(parents=True, exist_ok=True)
    head = "% Generated by scripts/results_chapter7/regime_contrast_tables.py from the canonical test-set scores.\n"
    a.round(4).to_csv(OUT / "tableA_regime_by_budget.csv", index=False)
    b.round(4).to_csv(OUT / "tableA_regime_label_shift.csv", index=False)
    vs_f0.round(4).to_csv(OUT / "tableA_regime_vs_f0_at_one_percent.csv", index=False)
    (OUT / "tableA_regime_by_budget.tex").write_text(head + tex_by_budget(a, vs_f0))
    (OUT / "tableA_regime_label_shift.tex").write_text(head + tex_label_shift(b))
    print(a.round(2).to_string(index=False))
    print(b.round(2).to_string(index=False))
