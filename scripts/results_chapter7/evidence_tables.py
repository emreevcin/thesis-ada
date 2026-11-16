"""Evidence tables of Chapter 7.

Table A1 (RQ1)  Per core condition: Random SPA minus AO at the smallest budget and averaged over the budgets below
                the full pool; the acquisition-by-regime interaction (SPA gain over Random minus AO gain over Random)
                averaged over the six other functions, at the smallest budget and over the budgets below the full
                pool, with the number of functions whose own interval excludes zero.
Table A2 (RQ2)  Per core condition, averaged over the seven acquisition functions and the budgets below the full pool:
                MIS minus Equal, MIS split minus Equal and MIS minus MIS split for test accuracy and macro class
                recall, and the acquired weight share of MIS over the count share (alpha/beta) at the 10% budget.
Table B         Update-choice experiment: H1a-H1c for both rules and both acquisition functions on the second block,
                the input-identical pair (no shift and label swap) at B >= B_min, the post-hoc budget-only rule, and
                the retrospective replication on the core block.

Statistics: the seed is the unit (five seeds). Differences are formed within seed, averaged within seed over functions
and budgets where stated, and summarised by the mean and the nominal 95% Student-t interval across seeds
(pointwise, unadjusted). Every cell is recomputed from scored runs or decision records and checked against the tracked
summaries (see `verify`).

Inputs  results/confirmation_repaired_scoring/core_scores/s[12]_*.csv (step 512, exposure 0)
        results/summary/share_sweep/existing_weight_shares_by_budget.csv
        results/summary/label_informed_share/{primary,replication}_policy_decisions.csv
Checks  results/confirmation_repaired_scoring/core_analysis/budget_averaged.csv
        results/summary/label_informed_share/{primary,replication}_hypothesis_tests.csv, assessment_*.json
Outputs results/summary/results_chapter7/table7_condition_contrasts_rq1.{csv,tex}
        results/summary/results_chapter7/table7_condition_contrasts_rq2.{csv,tex}
        results/summary/results_chapter7/table7_update_choice.csv,
        table7_update_choice_tests.tex, table7_update_choice_exploratory.tex
"""

import csv
import glob
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/summary/results_chapter7"
SEEDS = [76960, 76961, 76962, 76963, 76964]
FUNCTIONS = ["random", "entropy", "badge", "clue", "maxherding_conditioned", "maxherding_unconditioned",
             "uherding_pool_bw"]
OTHERS = FUNCTIONS[1:]
SPA, AO = "source_plus_acquired", "acquired_only"
CONDITIONS = [("input_rho_0", "input_rho_0", r"$\rho=0$ (no shift)"),
              ("input_rho_0.6", "input_rho_0.6", r"$\rho=0.6$"),
              ("input_rho_1.0", "input_rho_1", r"$\rho=1$"),
              ("input_class_dependent", "input_class_dependent", "Class-dependent"),
              ("posterior_swap", "posterior_swap", "Label swap"),
              ("label_common_10", "label_common_10", "Common, ratio 10")]


def t_interval(values):
    v = np.asarray(list(values), float)
    if len(v) != 5:
        raise ValueError(f"expected five seeds, got {len(v)}")
    sd = v.std(ddof=1)
    half = stats.t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v)) if sd > 0 else 0.0
    return v.mean(), v.mean() - half, v.mean() + half


def excludes(low, high):
    return low > 0 or high < 0


# ------------------------------------------------------------------------------------------- core block (Table A)
def load_core():
    table = {}
    for path in glob.glob(str(ROOT / "results/confirmation_repaired_scoring/core_scores/s[12]_*.csv")):
        for row in csv.DictReader(open(path)):
            if row["step"] == "512":
                key = (row["evaluated_condition"], row["method"], int(row["budget"]), row["regime"], row["arm"],
                       int(row["trial"]))
                table[key] = row
    return table


def table_a(core):
    def value(condition, method, budget, regime, arm, metric, seed):
        return 100 * float(core[(condition, method, budget, regime, arm, seed)][metric])

    shares = defaultdict(list)
    for row in csv.DictReader(open(ROOT / "results/summary/share_sweep/existing_weight_shares_by_budget.csv")):
        if row["arm"] == "mis" and row["metric"] == "alpha_over_beta" and float(row["exposure"]) == 0:
            shares[(row["condition"], int(row["budget"]))].append(float(row["mean"]))

    rq1, rq2 = [], []
    for condition, summary_name, label in CONDITIONS:
        budgets = sorted({k[2] for k in core if k[0] == condition})[:-1]  # below the full pool
        smallest = budgets[0]

        def regime_gap(b, s):
            return value(condition, "random", b, SPA, "equal", "target_accuracy", s) - \
                value(condition, "random", b, AO, "equal", "target_accuracy", s)

        def interaction(m, b, s):
            gain = {r: value(condition, m, b, r, "equal", "target_accuracy", s) -
                    value(condition, "random", b, r, "equal", "target_accuracy", s) for r in (SPA, AO)}
            return gain[SPA] - gain[AO]

        gap_small = t_interval(regime_gap(smallest, s) for s in SEEDS)
        gap_avg = t_interval(np.mean([regime_gap(b, s) for b in budgets]) for s in SEEDS)
        int_small = t_interval(np.mean([interaction(m, smallest, s) for m in OTHERS]) for s in SEEDS)
        int_avg = t_interval(np.mean([interaction(m, b, s) for m in OTHERS for b in budgets]) for s in SEEDS)
        count = {}
        for window, bs in (("smallest", [smallest]), ("average", budgets)):
            per_function = [t_interval(np.mean([interaction(m, b, s) for b in bs]) for s in SEEDS) for m in OTHERS]
            count[window] = (sum(lo > 0 for _, lo, _ in per_function), sum(hi < 0 for _, _, hi in per_function))
        rq1.append(dict(condition=summary_name, label=label, smallest_budget=smallest, n_budgets=len(budgets),
                        spa_minus_ao_smallest=gap_small, spa_minus_ao_average=gap_avg,
                        interaction_smallest=int_small, interaction_average=int_avg,
                        interaction_functions_pos_neg_smallest=count["smallest"],
                        interaction_functions_pos_neg_average=count["average"]))

        def weighting(first, second, metric):
            return t_interval(np.mean([value(condition, m, b, SPA, first, metric, s) -
                                       value(condition, m, b, SPA, second, metric, s)
                                       for m in FUNCTIONS for b in budgets]) for s in SEEDS)
        ten_percent = budgets[2]
        share = shares[(summary_name, ten_percent)]
        if len(share) != len(FUNCTIONS):
            raise ValueError(f"alpha/beta missing for {summary_name} at {ten_percent}: {len(share)} functions")
        rq2.append(dict(condition=summary_name, label=label, n_budgets=len(budgets),
                        acc_mis_minus_equal=weighting("mis", "equal", "target_accuracy"),
                        acc_split_minus_equal=weighting("mis_split", "equal", "target_accuracy"),
                        acc_mis_minus_split=weighting("mis", "mis_split", "target_accuracy"),
                        macro_mis_minus_equal=weighting("mis", "equal", "macro_class_recall"),
                        macro_split_minus_equal=weighting("mis_split", "equal", "macro_class_recall"),
                        macro_mis_minus_split=weighting("mis", "mis_split", "macro_class_recall"),
                        alpha_over_beta_10pct=float(np.mean(share)), alpha_over_beta_10pct_min=float(min(share)),
                        alpha_over_beta_10pct_max=float(max(share)), ten_percent_budget=ten_percent))
    return rq1, rq2


# ---------------------------------------------------------------------------------- update choice (Table B)
ARMS = [f"{SPA}:equal", f"{SPA}:mis_split", f"{SPA}:share_050", f"{SPA}:share_075", f"{AO}:equal"]
ARM_NAMES = {f"{SPA}:equal": "Equal", f"{SPA}:mis_split": "MIS split", f"{SPA}:share_050": r"$\alpha=0.50$",
             f"{SPA}:share_075": r"$\alpha=0.75$", f"{AO}:equal": "AO"}
GUARD = 50
COLUMNS = [("primary", "random", "c80_lcb_tier"), ("primary", "random", "excess_t_lcb"),
           ("primary", "uherding_pool_bw", "c80_lcb_tier"), ("primary", "uherding_pool_bw", "excess_t_lcb"),
           ("replication", "random", "c80_lcb_tier")]


def load_decisions(split):
    cells = {}
    for row in csv.DictReader(open(ROOT / f"results/summary/label_informed_share/{split}_policy_decisions.csv")):
        key = (row["method"], row["condition"], int(row["budget"]), int(row["trial"]))
        entry = cells.setdefault(key, {"arms": {a: 100 * float(row["acc__" + a]) if row["acc__" + a] else None
                                                for a in ARMS}, "rules": {}})
        # the failed core-block run (UHerding-PB, common label shift, 7 labels, alpha=0.75) leaves blanks;
        # it is outside the tabulated columns, and any use of it would raise a TypeError
        entry["rules"][row["strategy"]] = 100 * float(row["target_accuracy"]) if row["target_accuracy"] else None
    return cells


def table_b():
    rows = []
    for split, method, rule in COLUMNS:
        cells = {k[1:]: v for k, v in load_decisions(split).items() if k[0] == method}
        conditions = sorted({k[0] for k in cells})
        seeds = sorted({k[2] for k in cells})
        budgets = {c: sorted({k[1] for k in cells if k[0] == c}) for c in conditions}

        def mean_diff(select, reference):
            per_seed = []
            for s in seeds:
                keys = [(c, b, s) for c in conditions for b in budgets[c] if select(c, b)]
                per_seed.append(np.mean([cells[k]["rules"][rule] - reference(cells[k]) for k in keys]))
            return t_interval(per_seed)

        def arm(name):
            return lambda e: e["arms"][name]

        h1a = lambda c, b: c in ("posterior_swap", "input_rho_1") and b != budgets[c][0]
        h1b = lambda c, b: c in ("input_rho_0", "label_common_10") or b == budgets[c][0]
        all16 = lambda c, b: True
        out = {"H1a: rule minus MIS split": mean_diff(h1a, arm(f"{SPA}:mis_split")),
               "H1a: rule minus AO": mean_diff(h1a, arm(f"{AO}:equal")),
               "H1b: rule minus MIS split": mean_diff(h1b, arm(f"{SPA}:mis_split"))}
        for a in ARMS:
            out[f"H1c mean: rule minus {ARM_NAMES[a]}"] = mean_diff(all16, arm(a))
        # worst-condition regret against the best fixed arm of the same seed and condition (Ch6, H1c)
        regret = {}
        for s in seeds:
            cond_mean = {c: {a: np.mean([cells[(c, b, s)]["arms"][a] for b in budgets[c]]) for a in ARMS}
                         for c in conditions}
            for c in conditions:
                cond_mean[c]["rule"] = np.mean([cells[(c, b, s)]["rules"][rule] for b in budgets[c]])
            best = {c: max(cond_mean[c][a] for a in ARMS) for c in conditions}
            regret[s] = {a: max(best[c] - cond_mean[c][a] for c in conditions) for a in ARMS + ["rule"]}
        out["H1c regret: rule"] = t_interval(regret[s]["rule"] for s in seeds)
        for a in ARMS:
            out[f"H1c regret: rule minus {ARM_NAMES[a]}"] = t_interval(regret[s]["rule"] - regret[s][a] for s in seeds)
        # input-identical pair at B >= guard
        pair = {}
        for s in seeds:
            gain = {c: np.mean([cells[(c, b, s)]["rules"][rule] - cells[(c, b, s)]["arms"][f"{SPA}:mis_split"]
                                for b in budgets[c] if b >= GUARD]) for c in ("input_rho_0", "posterior_swap")}
            over_ao = np.mean([cells[(c, b, s)]["rules"][rule] - cells[(c, b, s)]["arms"][f"{AO}:equal"]
                               for c in ("input_rho_0", "posterior_swap") for b in budgets[c] if b >= GUARD])
            pair[s] = (gain["posterior_swap"] - gain["input_rho_0"], over_ao)
        out["Pair: swap minus no shift, rule minus MIS split"] = t_interval(pair[s][0] for s in seeds)
        out["Pair: rule minus AO"] = t_interval(pair[s][1] for s in seeds)
        per_seed = [np.mean([cells[(c, b, s)]["rules"][rule] -
                             (cells[(c, b, s)]["arms"][f"{SPA}:mis_split"] if b < GUARD else
                              cells[(c, b, s)]["arms"][f"{AO}:equal"])
                             for c in conditions for b in budgets[c]]) for s in seeds]
        out["Budget-only rule: rule minus it, all 16 cells"] = t_interval(per_seed)
        for quantity, (m, lo, hi) in out.items():
            rows.append(dict(split=split, method=method, rule=rule, quantity=quantity, mean=m, low=lo, high=hi))
    return rows


# ----------------------------------------------------------------------------------------------- checks
def verify(rq1, rq2, b_rows):
    worst = 0.0
    tracked = defaultdict(dict)
    for row in csv.DictReader(open(ROOT / "results/confirmation_repaired_scoring/core_analysis/budget_averaged.csv")):
        if row["metric"] == "target_accuracy" and row["budgets"] == "below_full_pool" and \
                float(row["exposure"] or 0) == 0:
            tracked[(row["evaluated_condition"], row["contrast"])][row["method"]] = 100 * float(row["mean"])
    for r in rq1:
        t = tracked[(r["condition"], "SPA - AO [equal]")]["random"]
        worst = max(worst, abs(t - r["spa_minus_ao_average"][0]))
        t = np.mean(list(tracked[(r["condition"], "RQ1 regime interaction (SPA gain - AO gain)")].values()))
        worst = max(worst, abs(t - r["interaction_average"][0]))
    for r in rq2:
        for key, contrast in (("acc_mis_minus_equal", "RQ2 mis-equal [SPA]"),
                              ("acc_split_minus_equal", "RQ2 mis_split-equal [SPA]"),
                              ("acc_mis_minus_split", "RQ2 mis-mis_split [SPA]")):
            t = tracked[(r["condition"], contrast)]
            if len(t) != 7:
                raise ValueError(f"tracked {contrast} for {r['condition']} has {len(t)} functions")
            worst = max(worst, abs(np.mean(list(t.values())) - r[key][0]))
    print(f"Table A: {len(rq1)} + {len(rq2)} rows; max |difference| from tracked budget averages {worst:.1e} pp")

    worst, n = 0.0, 0
    mapping = {"H1a: rule minus MIS split": ("H1a_drift_5_20", f"{SPA}:mis_split"),
               "H1a: rule minus AO": ("H1a_drift_5_20", f"{AO}:equal"),
               "H1b: rule minus MIS split": ("H1b_benign_or_1pct", f"{SPA}:mis_split")}
    for a in ARMS[1:]:
        mapping[f"H1c mean: rule minus {ARM_NAMES[a]}"] = ("H1c_all_16_cells", a)
    for split in ("primary", "replication"):
        stored = {}
        for row in csv.DictReader(open(ROOT / f"results/summary/label_informed_share/{split}_hypothesis_tests.csv")):
            stored[(row["method"], row["estimand"], row["metric"], row["strategy"], row["reference"])] = row
        for r in (x for x in b_rows if x["split"] == split):
            if r["quantity"] in mapping:
                est, ref = mapping[r["quantity"]]
                s = stored[(r["method"], est, "mean_accuracy_diff", r["rule"], ref)]
            elif r["quantity"].startswith("H1c regret: rule minus") and "Equal" not in r["quantity"]:
                ref = next(a for a in ARMS if r["quantity"].endswith(ARM_NAMES[a]))
                s = stored[(r["method"], "minimax_worst_condition", "worst_condition_regret_diff", r["rule"], ref)]
            elif r["quantity"] == "H1c regret: rule":
                s = stored[(r["method"], "minimax_worst_condition", "worst_condition_regret_vs_oracle", r["rule"],
                            "oracle_best_per_condition")]
            else:
                continue
            for mine, theirs in ((r["mean"], s["mean"]), (r["low"], s["ci_low"]), (r["high"], s["ci_high"])):
                worst = max(worst, abs(mine - 100 * float(theirs)))
            n += 1
        assessment = json.load(open(ROOT / "results/summary/label_informed_share/"
                                    f"assessment_{'primary' if split == 'primary' else 'replication_consistency'}.json"))
        for entry in assessment["matched_no_shift_vs_swap"]:
            if entry["slice"] != "non_gated_B_ge_50":
                continue
            for r in b_rows:
                if (r["split"], r["method"], r["rule"]) != (split, entry["method"], entry["strategy"]):
                    continue
                key = {"Pair: swap minus no shift, rule minus MIS split": "did_swap_minus_rho0_vs_mis",
                       "Pair: rule minus AO": "matched_mean_delta_vs_ao"}.get(r["quantity"])
                if key:
                    worst = max(worst, abs(r["mean"] - 100 * entry[key]["mean"]),
                                abs(r["low"] - 100 * entry[key]["ci_low"]))
                    n += 1
    print(f"Table B: {n} cells checked against stored tests and assessments; max |difference| {worst:.1e} pp")


# --------------------------------------------------------------------------------------------- output
def fmt(x, digits=2):
    return f"{x:+.{digits}f}".replace("-", "−") if isinstance(x, float) else str(x)


def tex_number(x):
    return f"${x:+.2f}$".replace("+", "{+}")


def tex_interval(lo, hi):
    return rf"{{\scriptsize$[{lo:.2f}, {hi:.2f}]$}}"


def write_csv(rows, name, interval_keys):
    flat = []
    for r in rows:
        f = {}
        for k, v in r.items():
            if k in interval_keys:
                f[k], f[k + "_low"], f[k + "_high"] = v
            elif isinstance(v, tuple):
                f[k] = "/".join(map(str, v))
            else:
                f[k] = v
        flat.append(f)
    with open(OUT / name, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)


def tex_table(head, body_rows, columns, caption, label, short, size=r"\small"):
    lines = [r"\begin{table}[tbp]", rf"\centering{size}", r"\renewcommand{\arraystretch}{1.05}",
             r"\setlength{\tabcolsep}{4pt}",
             rf"\begin{{tabularx}}{{\textwidth}}{{@{{}}Y {columns}@{{}}}}", r"\toprule", *head, r"\midrule",
             *body_rows, r"\bottomrule", r"\end{tabularx}", rf"\caption[{short}]{{{caption}}}", rf"\label{{{label}}}",
             r"\end{table}", ""]
    return "\n".join(lines)


def pair_lines(label, cells):
    """Two table lines: means, then intervals in a smaller font."""
    # a cell is a (mean, low, high) tuple, a plain string, or a [main, second-line] list of strings
    means = " & ".join(tex_number(c[0]) if isinstance(c, tuple) else c[0] if isinstance(c, list) else c
                       for c in cells)
    intervals = " & ".join(tex_interval(c[1], c[2]) if isinstance(c, tuple) and c[1] != c[2] else
                           rf"{{\scriptsize {c[1]}}}" if isinstance(c, list) else "" for c in cells)
    return [rf"{label} & {means} \\", rf" & {intervals} \\[2pt]"]


def inline_line(label, cells):
    """One table line: each mean followed by its interval in a smaller font."""
    parts = [tex_number(m) + (rf"\,{tex_interval(lo, hi)}" if lo != hi else "") for m, lo, hi in cells]
    return [rf"{label} & {' & '.join(parts)} \\"]


def write_tables(rq1, rq2, b_rows):
    write_csv(rq1, "table7_condition_contrasts_rq1.csv",
              {"spa_minus_ao_smallest", "spa_minus_ao_average", "interaction_smallest", "interaction_average"})
    write_csv(rq2, "table7_condition_contrasts_rq2.csv",
              {k for k in rq2[0] if k.startswith(("acc_", "macro_"))})
    with open(OUT / "table7_update_choice.csv", "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(b_rows[0]))
        writer.writeheader()
        writer.writerows(b_rows)

    body = []
    for r in rq1:
        pos_s, neg_s = r["interaction_functions_pos_neg_smallest"]
        pos_a, neg_a = r["interaction_functions_pos_neg_average"]
        body += pair_lines(r["label"], [r["spa_minus_ao_smallest"], r["spa_minus_ao_average"],
                                        r["interaction_smallest"], r["interaction_average"],
                                        f"{pos_s}\\,/\\,{neg_s}", f"{pos_a}\\,/\\,{neg_a}"])
    head = [r" & \multicolumn{2}{c}{SPA $-$ AO, Random} & \multicolumn{2}{c}{Interaction, mean of 6}"
            r" & \multicolumn{2}{c}{Functions $+$\,/\,$-$} \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
            r"Condition & 1\% & below full & 1\% & below full & 1\% & below full \\"]
    caption = (r"Update regime and acquisition by condition (core block, zero exposure). $\rho$ is the share of "
               r"unseen fine types in the uniform conditions; ``Common, ratio 10'' is the common label shift. "
               r"SPA $-$ AO compares the "
               r"two regimes for Random on the same batch. The interaction is the gain of a function over Random "
               r"under SPA minus its gain under AO, averaged over the six other functions. ``1\%'' is the smallest "
               r"budget (7 labels under the common label shift, 25 otherwise); ``below full'' averages the seven "
               r"budgets below the full pool within each seed. The last two columns count the functions whose own "
               r"interaction interval lies above\,/\,below zero. Means in percentage points with nominal 95\% "
               r"intervals over five seeds, pointwise and unadjusted.")
    tex1 = tex_table(head, body, "r r r r c c", caption, "tab:condition_contrasts_rq1",
                     "Update regime and acquisition by condition")

    body = []
    for r in rq2:
        body += pair_lines(r["label"], [r["acc_mis_minus_equal"], r["acc_split_minus_equal"],
                                        r["acc_mis_minus_split"],
                                        [f"{r['alpha_over_beta_10pct']:.2f}",
                                         f"{r['alpha_over_beta_10pct_min']:.2f}--{r['alpha_over_beta_10pct_max']:.2f}"]])
    common = [r for r in rq2 if r["condition"].startswith("label_common")][0]
    body += pair_lines(common["label"] + ", macro class recall",
                       [common["macro_mis_minus_equal"], common["macro_split_minus_equal"],
                        common["macro_mis_minus_split"], ["", ""]])
    head = [r"Condition & MIS $-$ Equal & split $-$ Equal & MIS $-$ split & $\alpha/\beta$ \\"]
    caption = (r"Weighting contrasts by condition (SPA, core block, zero exposure; conditions as in "
               r"\cref{tab:condition_contrasts_rq1}), averaged within each seed over "
               r"the seven acquisition functions and the seven budgets below the full pool. ``split'' is MIS split, "
               r"which has the full-set acquired share of MIS and uniform weights within each group, so MIS $-$ split "
               r"compares the two at the same full-set share. Test accuracy, except the last row: macro class recall, which "
               r"equals accuracy on a class-balanced test set and therefore differs from it only under the common label "
               r"shift. $\alpha/\beta$ is the acquired weight "
               r"share of MIS over the count share at the 10\% budget: the mean over the seven functions, with their "
               r"range below; Equal has $\alpha/\beta=1$. Means in percentage points with nominal "
               r"95\% intervals over five seeds, pointwise and unadjusted.")
    tex2 = tex_table(head, body, "r r r c", caption, "tab:condition_contrasts_rq2",
                     "Weighting contrasts by condition", size=r"\footnotesize")

    index = {(r["split"], r["method"], r["rule"], r["quantity"]): (r["mean"], r["low"], r["high"]) for r in b_rows}
    tables = [
        ("table7_update_choice_tests.tex", "tab:update_choice_tests", "Prespecified tests of the update-choice rules",
         [("Mean accuracy (prespecified)", [
             ("H1a: rule $-$ MIS split", "H1a: rule minus MIS split"),
             ("H1a: rule $-$ AO", "H1a: rule minus AO"),
             ("H1b: rule $-$ MIS split", "H1b: rule minus MIS split")] +
             [(f"H1c: rule $-$ {ARM_NAMES[a]}", f"H1c mean: rule minus {ARM_NAMES[a]}") for a in ARMS]),
          ("Worst-condition regret (prespecified, H1c)", [
             ("Regret of the rule", "H1c regret: rule")] +
             [(f"Rule $-$ {ARM_NAMES[a]}", f"H1c regret: rule minus {ARM_NAMES[a]}") for a in ARMS])],
         r"Prespecified tests of the update-choice rules: mean accuracy differences and worst-condition regret. "
         r"``Primary'' and ``secondary'' "
         r"are the confident-error and excess-error rules. H1a averages the label swap and $\rho=1$ at 5--20\%; "
         r"H1b averages $\rho=0$, the common label shift and every 1\% budget, where the guard keeps MIS split; "
         r"H1c averages all 16 condition--budget cells; the regret of an action is, for each seed, its largest "
         r"shortfall over the four conditions from the best fixed arm of that seed and condition, with budgets "
         r"averaged, and negative differences favour the rule. Only the primary rule with Random tests the prespecified "
         r"hypotheses; the other second-block columns are secondary. The core-block column applies the rules "
         r"retrospectively to runs whose outcomes were known when the rules were designed and is a consistency "
         r"check only. Means in percentage points with nominal 95\% intervals over five seeds; a difference that "
         r"is zero in every seed is shown without an interval."),
        ("table7_update_choice_exploratory.tex", "tab:update_choice_exploratory",
         "Exploratory comparisons of the update-choice rules",
         [("Input-identical pair, $B\\ge B_{\\min}$ (exploratory)", [
              ("Rule $-$ AO over the pair", "Pair: rule minus AO")]),
          ("Budget-only rule (post hoc)", [
              ("Rule $-$ budget-only rule", "Budget-only rule: rule minus it, all 16 cells")])],
         r"Exploratory comparisons of the update-choice rules, with the columns of "
         r"\cref{tab:update_choice_tests}. The input-identical pair (no shift and label swap) uses the budgets at "
         r"which the guard permits a switch; a rule that ignores the labels must act identically in both "
                  r"conditions. The budget-only rule is compared over all 16 cells; it selects MIS split below $B_{\min}$ and AO otherwise; it was defined "
         r"after the second block was scored. Means in percentage points with nominal 95\% intervals over five "
         r"seeds."),
    ]
    head = [r" & \multicolumn{4}{c}{Second block} & Core block \\",
            r"\cmidrule(lr){2-5}\cmidrule(l){6-6}",
            r" & \multicolumn{2}{c}{Random} & \multicolumn{2}{c}{UHerding-PB} & Random \\",
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-6}",
            r"Comparison & primary & secondary & primary & secondary & primary \\"]
    update_choice = []
    for name, label, short, groups, caption in tables:
        body = []
        for title, items in groups:
            body.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\emph{{{title}}}}} \\")
            for row_label, quantity in items:
                cells = [index[(split, method, rule, quantity)] for split, method, rule in COLUMNS]
                body += pair_lines(row_label, [tuple(float(x) for x in c) for c in cells])
        update_choice.append((name, tex_table(head, body, "r r r r r", caption, label, short, size=r"\footnotesize")))
    # Compact main-text table: the four comparisons that carry the findings of Section 7.5.
    main_rows = [("Rule $-$ MIS split, label swap and $\\rho=1$ at 5--20\\%", "H1a: rule minus MIS split"),
                 ("Rule $-$ AO, the same cells", "H1a: rule minus AO"),
                 ("Rule $-$ AO, all 16 cells", f"H1c mean: rule minus {ARM_NAMES[f'{AO}:equal']}"),
                 ("Rule $-$ budget-only rule, all 16 cells", "Budget-only rule: rule minus it, all 16 cells")]
    body = []
    for row_label, quantity in main_rows:
        cells = [index[(split, method, rule, quantity)] for split, method, rule in (COLUMNS[0], COLUMNS[2])]
        body += pair_lines(row_label, [tuple(float(x) for x in c) for c in cells])
    caption = (r"The confident-error rule against its comparators on the second block, test accuracy in percentage "
               r"points averaged within each seed over the stated cells. The first three comparisons were specified "
               r"before the second block was scored (\cref{sec:update_choice_design}); the budget-only rule, which "
               r"selects MIS split below $B_{\min}$ and AO otherwise without using labels, was defined afterwards. Only the "
               r"Random column tests the prespecified comparisons; the UHerding-PB column is secondary. "
               r"Means with nominal 95\% intervals over five seeds. All comparisons, including the secondary rule, the "
               r"worst-condition regret and the core block, are in \cref{app:update_choice}.")
    main_table = tex_table([r"Comparison & Random & UHerding-PB \\"], body, "r r", caption,
                           "tab:update_choice_main", "The update-choice rule against its comparators",
                           size=r"\footnotesize")
    update_choice.append(("table7_update_choice_main.tex", main_table))
    for name, text in [("table7_condition_contrasts_rq1.tex", tex1),
                       ("table7_condition_contrasts_rq2.tex", tex2)] + update_choice:
        (OUT / name).write_text(text)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rq1, rq2 = table_a(load_core())
    b_rows = table_b()
    verify(rq1, rq2, b_rows)
    write_tables(rq1, rq2, b_rows)
    for r in rq1:
        print(f"{r['condition']:22s} SPA-AO 1% {fmt(r['spa_minus_ao_smallest'][0])} avg {fmt(r['spa_minus_ao_average'][0])}"
              f" | interaction 1% {fmt(r['interaction_smallest'][0])} avg {fmt(r['interaction_average'][0])}"
              f" | functions +/- {r['interaction_functions_pos_neg_smallest']} {r['interaction_functions_pos_neg_average']}")
    for r in rq2:
        print(f"{r['condition']:22s} acc MIS-Eq {fmt(r['acc_mis_minus_equal'][0])} split-Eq {fmt(r['acc_split_minus_equal'][0])}"
              f" MIS-split {fmt(r['acc_mis_minus_split'][0])} | macro MIS-Eq {fmt(r['macro_mis_minus_equal'][0])}"
              f" MIS-split {fmt(r['macro_mis_minus_split'][0])} | a/b {r['alpha_over_beta_10pct']:.2f}")


if __name__ == "__main__":
    main()
