#!/usr/bin/env python3
"""Render held-out development confirmation figures (NOT official test split).

Reads `results/summary/confirmation_heldout_dev/all_verified_heldout_evals_22750.csv`
and renders publication-style figures using `src/figures.py` into
`figures/confirmation_heldout_dev/` for thesis drafting while repaired
official-test runs complete.
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src import figures

BUDGET_GRID = np.array([1, 5, 10, 20, 40, 60, 80, 100])
ARMS_ORDER = ("equal", "iw", "mis", "mis_split")
METHODS_ORDER = (
    "random",
    "entropy",
    "maxherding_conditioned",
    "maxherding_unconditioned",
    "badge",
    "clue",
    "uherding_pool_bw",
)


def _student_t_curve(
    sub: pd.DataFrame, x_col: str, series_col: str, series_keys: tuple, y_col: str, scale: float = 100.0
) -> dict:
    """Aggregate within seed first, then compute mean and 95% Student-t CI per x value."""
    out = {}
    for key in series_keys:
        g = sub[sub[series_col] == key]
        if g.empty:
            continue
        xs, means, lows, highs = [], [], [], []
        for x_val, gx in g.groupby(x_col):
            per_seed = gx.groupby("trial")[y_col].mean().dropna().values * scale
            n = len(per_seed)
            if n == 0:
                continue
            m = float(per_seed.mean())
            if n >= 2:
                half = float(stats.t.ppf(0.975, df=n - 1)) * float(per_seed.std(ddof=1)) / math.sqrt(n)
            else:
                half = 0.0
            xs.append(x_val)
            means.append(m)
            lows.append(m - half)
            highs.append(m + half)
        if xs:
            order = np.argsort(xs)
            out[key] = (
                np.array(xs)[order],
                np.array(means)[order],
                np.array(lows)[order],
                np.array(highs)[order],
            )
    return out


def _median_range_curve(
    sub: pd.DataFrame, x_col: str, series_col: str, series_keys: tuple, y_col: str, scale: float = 1.0
) -> dict:
    """Compute cross-trajectory median and min-max range for bounded diagnostics like ESS."""
    out = {}
    for key in series_keys:
        g = sub[sub[series_col] == key]
        if g.empty:
            continue
        xs, meds, lows, highs = [], [], [], []
        for x_val, gx in g.groupby(x_col):
            vals = gx[y_col].dropna().values * scale
            if len(vals) == 0:
                continue
            xs.append(x_val)
            meds.append(float(np.median(vals)))
            lows.append(float(np.min(vals)))
            highs.append(float(np.max(vals)))
        if xs:
            order = np.argsort(xs)
            out[key] = (
                np.array(xs)[order],
                np.array(meds)[order],
                np.array(lows)[order],
                np.array(highs)[order],
            )
    return out


def _pct_axis(axis, show_counts: bool = False, max_pct: int = 100) -> None:
    """Format log budget axis with non-overlapping spaced ticks as '% (labels)'."""
    axis.set_xscale("log")
    axis.minorticks_off()
    if max_pct < 100:
        ticks = np.array([1, 5, 20, 80])
    else:
        ticks = np.array([1, 5, 20, 100])
    if show_counts:
        labels = [f"{int(p)}\n({int(round(2500 * p / 100.0)):,})" for p in ticks]
        axis.set_xlabel("Budget, % of pool (labels)")
    else:
        labels = [f"{int(p)}" for p in ticks]
        axis.set_xlabel("Budget (% of target pool)")
    axis.set_xticks(ticks, labels)


def _save_both(fig, out_dir: Path, stem: str) -> None:
    """Write both 300-dpi PNG and vector PDF via src.figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf")
    figures.save(fig, out_dir / f"{stem}.png")


def plot_stage1_weighting(df: pd.DataFrame, out_dir: Path) -> None:
    """Stage 1 held-out accuracy across SPA weighting arms (N=5, mean +/- 95% t CI)."""
    fig, axes = figures.figure(1, 3, 2.7, sharey=False)
    conds = [("input_rho_0", "rho = 0 (seen types)"), ("input_rho_0.6", "rho = 0.6 (mixed)"), ("input_rho_1", "rho = 1.0 (unseen types)")]
    core = df[(df["exposure"] == 0) & (df["stage"] == "stage_1") & (df["regime"] == "source_plus_acquired")]
    for ax, (cond, title) in zip(axes, conds):
        sub = core[core["condition"] == cond]
        curves = _student_t_curve(sub, "pct", "arm", ARMS_ORDER, "acc_step512")
        for arm in ARMS_ORDER:
            x, m, lo, hi = curves[arm]
            figures.learning_curve(
                ax, x, m, lo, hi,
                figures.ARMS[arm], label=figures.ARM_NAMES[arm], marker=figures.ARM_MARKERS[arm],
            )
        src_zero = float(sub[sub["arm"] == "equal"].groupby("trial")["acc_step0"].mean().mean() * 100.0)
        all_pool = float(sub[(sub["arm"] == "equal") & (sub["pct"] == 100)].groupby("trial")["acc_step512"].mean().mean() * 100.0)
        figures.reference_levels(ax, source_only=src_zero, all_pool=all_pool)
        _pct_axis(ax, show_counts=True, max_pct=100)
        ax.set_title(title)
    axes[0].set_ylabel("Held-out target accuracy (%)")
    figures.legend_below(fig, columns=4)
    _save_both(fig, out_dir, "fig1_stage1_weighting_heldout_n5")


def plot_stage2_regime_and_swap(df: pd.DataFrame, out_dir: Path) -> None:
    """Stage 2 held-out SPA vs AO Equal learning curves and posterior_swap failure decomposition."""
    fig, axes = figures.figure(1, 2, 2.8)
    s2_eq = df[(df["exposure"] == 0) & (df["stage"] == "stage_2") & (df["arm"] == "equal")]

    # Panel A: Pooled across all 14 Stage 2 conditions
    ax = axes[0]
    curves_reg = _student_t_curve(
        s2_eq, "pct", "regime", ("source_plus_acquired", "acquired_only"), "acc_step512"
    )
    reg_cols = {"source_plus_acquired": "#0072B2", "acquired_only": "#D55E00"}
    reg_names = {"source_plus_acquired": "Source + Acquired (Equal)", "acquired_only": "Acquired Only (Equal)"}
    reg_marks = {"source_plus_acquired": "o", "acquired_only": "s"}
    for reg in ("source_plus_acquired", "acquired_only"):
        x, m, lo, hi = curves_reg[reg]
        figures.learning_curve(ax, x, m, lo, hi, reg_cols[reg], label=reg_names[reg], marker=reg_marks[reg])
    src_zero = float(s2_eq[s2_eq["regime"] == "source_plus_acquired"].groupby("trial")["acc_step0"].mean().mean() * 100.0)
    figures.reference_levels(ax, source_only=src_zero)
    _pct_axis(ax, show_counts=False, max_pct=100)
    ax.set_ylabel("Held-out target accuracy (%)")
    ax.set_title("Stage 2 pooled (14 conds, N=5)")

    # Panel B: Posterior swap affected vs unaffected decomposition using shared regime colors
    ax = axes[1]
    ps = s2_eq[s2_eq["condition"] == "posterior_swap"]
    for reg in ("source_plus_acquired", "acquired_only"):
        g = ps[ps["regime"] == reg]
        c_aff = _student_t_curve(g, "pct", "arm", ("equal",), "affected_acc")["equal"]
        c_un = _student_t_curve(g, "pct", "arm", ("equal",), "unaffected_acc")["equal"]
        figures.learning_curve(ax, *c_aff, reg_cols[reg], label=f"{reg_names[reg]} — swapped", line="-", marker=reg_marks[reg])
        figures.learning_curve(ax, *c_un, reg_cols[reg], label=f"{reg_names[reg]} — unaffected", line="--", marker="^")
    _pct_axis(ax, show_counts=True, max_pct=100)
    ax.set_ylabel("Held-out slice accuracy (%)")
    ax.set_title("Posterior swap slices (N=5)")

    figures.legend_below(fig, columns=2)
    _save_both(fig, out_dir, "fig2_stage2_regime_and_swap_heldout_n5")


def plot_rq1_acquisition(df: pd.DataFrame, out_dir: Path) -> None:
    """RQ1 acquisition learning curves: Stage 1 rho=1.0 SPA vs Stage 2 pooled AO Equal."""
    fig, axes = figures.figure(1, 2, 2.9)
    eq = df[(df["exposure"] == 0) & (df["arm"] == "equal") & (df["pct"] < 100) & (df["method"] != "shared_full_pool")]

    ax = axes[0]
    s1 = eq[(eq["stage"] == "stage_1") & (eq["condition"] == "input_rho_1") & (eq["regime"] == "source_plus_acquired")]
    c1 = _student_t_curve(s1, "pct", "method", METHODS_ORDER, "acc_step512")
    for m in METHODS_ORDER:
        x, y, lo, hi = c1[m]
        figures.learning_curve(ax, x, y, lo, hi, figures.ACQUISITION[m], label=figures.ACQUISITION_NAMES[m], marker=figures.ACQUISITION_MARKERS[m])
    _pct_axis(ax, show_counts=True, max_pct=80)
    ax.set_ylabel("Held-out target accuracy (%)")
    ax.set_title("Stage 1 rho = 1.0, SPA Equal (N=5)")

    ax = axes[1]
    s2 = eq[(eq["stage"] == "stage_2") & (eq["regime"] == "acquired_only")]
    c2 = _student_t_curve(s2, "pct", "method", METHODS_ORDER, "acc_step512")
    for m in METHODS_ORDER:
        x, y, lo, hi = c2[m]
        figures.learning_curve(ax, x, y, lo, hi, figures.ACQUISITION[m], label=figures.ACQUISITION_NAMES[m], marker=figures.ACQUISITION_MARKERS[m])
    _pct_axis(ax, show_counts=False, max_pct=80)
    ax.set_ylabel("Held-out target accuracy (%)")
    ax.set_title("Stage 2 pooled (14 conds), AO Equal (N=5)")

    figures.legend_below(fig, columns=4)
    _save_both(fig, out_dir, "fig3_rq1_acquisition_heldout_n5")


def plot_exposure_ablation(df: pd.DataFrame, out_dir: Path) -> None:
    """Stage 3 matched exposure ablation k=0, 10, 20 on input_rho_1 (N=3)."""
    fig, axes = figures.figure(1, 2, 2.8)
    s3 = df[(df["condition"] == "input_rho_1") & (df["trial"].isin([76960, 76962, 76964]))]
    k_cols = {0: "#E69F00", 10: "#0072B2", 20: "#009E73"}
    k_marks = {0: "o", 10: "s", 20: "D"}

    for ax, reg, title in (
        (axes[0], "source_plus_acquired", "Source + Acquired, Equal (N=3)"),
        (axes[1], "acquired_only", "Acquired Only, Equal (N=3)"),
    ):
        g_reg = s3[(s3["regime"] == reg) & (s3["arm"] == "equal")]
        for k_val in (0, 10, 20):
            c = _student_t_curve(g_reg, "pct", "exposure", (k_val,), "acc_step512")[k_val]
            figures.learning_curve(ax, *c, k_cols[k_val], label=f"k = {k_val} unseen/subtype", marker=k_marks[k_val])
            zero = float(g_reg[g_reg["exposure"] == k_val].groupby("trial")["acc_step0"].mean().mean() * 100.0)
            ax.axhline(zero, color=k_cols[k_val], linestyle=":", linewidth=0.9, alpha=0.8)
        _pct_axis(ax, show_counts=True, max_pct=100)
        ax.set_title(title)
    axes[0].set_ylabel("Held-out target accuracy (%)")
    figures.legend_below(fig, columns=3)
    _save_both(fig, out_dir, "fig4_stage3_exposure_heldout_n3")


def plot_ess_diagnostics(df: pd.DataFrame, out_dir: Path) -> None:
    """Weighting ESS concentration and top-1 share diagnostics (k=0 SPA, N=5)."""
    fig, axes = figures.figure(1, 2, 2.8)
    spa_k0 = df[(df["exposure"] == 0) & (df["regime"] == "source_plus_acquired")]

    ax = axes[0]
    ess_c = _median_range_curve(spa_k0, "pct", "arm", ARMS_ORDER, "ess_share", scale=100.0)
    for arm in ARMS_ORDER:
        x, med, lo, hi = ess_c[arm]
        figures.learning_curve(ax, x, med, lo, hi, figures.ARMS[arm], label=figures.ARM_NAMES[arm], marker=figures.ARM_MARKERS[arm])
    figures.reference_line(ax, 100.0, horizontal=True)
    _pct_axis(ax, show_counts=False, max_pct=100)
    ax.set_ylim(-2, 105)
    ax.set_ylabel("Kish ESS share (%): median & range")
    ax.set_title("Global ESS share (Stage 1+2)")

    ax = axes[1]
    top_c = _median_range_curve(spa_k0, "pct", "arm", ARMS_ORDER, "top1_share", scale=100.0)
    for arm in ARMS_ORDER:
        x, med, lo, hi = top_c[arm]
        figures.learning_curve(ax, x, med, lo, hi, figures.ARMS[arm], label=figures.ARM_NAMES[arm], marker=figures.ARM_MARKERS[arm])
    _pct_axis(ax, show_counts=False, max_pct=100)
    ax.set_ylim(-2, 105)
    ax.set_ylabel("Top-1 weight share (%): median & range")
    ax.set_title("Max single-row weight share")

    figures.legend_below(fig, columns=4)
    _save_both(fig, out_dir, "fig5_weighting_ess_heldout_n5")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=ROOT / "results/summary/confirmation_heldout_dev/all_verified_heldout_evals_22750.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "figures/confirmation_heldout_dev",
    )
    args = parser.parse_args()
    df = pd.read_csv(args.input_csv, low_memory=False)
    df["pct"] = [BUDGET_GRID[np.argmin(np.abs(BUDGET_GRID - (100.0 * b / ps)))] for b, ps in zip(df["budget"], df["pool_size"])]
    plot_stage1_weighting(df, args.output_dir)
    plot_stage2_regime_and_swap(df, args.output_dir)
    plot_rq1_acquisition(df, args.output_dir)
    plot_exposure_ablation(df, args.output_dir)
    plot_ess_diagnostics(df, args.output_dir)
    print(f"Rendered 5 held-out dev confirmation figure pairs (PNG+PDF) into {args.output_dir}")


if __name__ == "__main__":
    main()
