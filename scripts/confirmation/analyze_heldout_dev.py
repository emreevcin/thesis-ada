#!/usr/bin/env python3
"""Held-out development evaluation analysis across all verified confirmation trajectories.

Explicitly analyzes `evaluations.jsonl` + `complete.json` (1,200 held-out images/seed from the
training parquet: 200 seen + 1,000 unseen), strictly separated from locked CIFAR-100 test-split
scoring (`test_inventory_logits_step_0512.npz`), which suffered the pre-fix `save_blind_test_inventory_logits`
preprocessing omission documented in `docs/confirmation/preprocessing_bug_audit.md`.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
BUDGET_GRID = np.array([1, 5, 10, 20, 40, 60, 80, 100])


def student_t_summary(values: np.ndarray) -> dict:
    """Compute paired count, mean, sample SD, and two-sided 95% Student-t CI."""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return dict(n_pairs=0, mean=np.nan, sd=np.nan, ci_low=np.nan, ci_high=np.nan)
    mean = float(arr.mean())
    if n < 2:
        return dict(n_pairs=1, mean=mean, sd=np.nan, ci_low=np.nan, ci_high=np.nan)
    sd = float(arr.std(ddof=1))
    half = float(stats.t.ppf(0.975, df=n - 1)) * sd / math.sqrt(n)
    return dict(n_pairs=n, mean=mean, sd=sd, ci_low=mean - half, ci_high=mean + half)


def summarise_paired_table(df_diff: pd.DataFrame, group_cols: list[str], contrast: str, metric: str) -> list[dict]:
    """Aggregate trajectory-level paired differences within seed first, then Student-t across seeds."""
    rows = []
    for key, grp in df_diff.groupby(group_cols, dropna=False):
        key_tuple = key if isinstance(key, tuple) else (key,)
        per_seed = grp.groupby("trial")["d"].mean().values
        stats_dict = student_t_summary(per_seed)
        rows.append(dict(contrast=contrast, metric=metric, **dict(zip(group_cols, key_tuple)), **stats_dict))
    return rows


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
        default=ROOT / "results/summary/confirmation_heldout_dev",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    df["pct"] = [BUDGET_GRID[np.argmin(np.abs(BUDGET_GRID - (100.0 * b / ps)))] for b, ps in zip(df["budget"], df["pool_size"])]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Inventory status
    inv = df.groupby(["stage", "condition", "exposure", "trial"]).size().unstack(fill_value=0)
    inv.to_csv(args.output_dir / "heldout_inventory_status.csv")

    # 2. Core k=0 weighting and regime contrasts (Stage 1 + Stage 2, N=5)
    core = df[df["exposure"] == 0].copy()
    spa = core[core["regime"] == "source_plus_acquired"]
    piv_acc = spa.pivot_table(index=["stage", "trial", "condition", "method", "pct"], columns="arm", values="acc_step512").reset_index()
    piv_loss = spa.pivot_table(index=["stage", "trial", "condition", "method", "pct"], columns="arm", values="loss_step512").reset_index()

    contrast_rows = []
    for metric_name, piv, scale in (("target_accuracy_pp", piv_acc, 100.0), ("target_loss", piv_loss, 1.0)):
        for arm_a, arm_b in (("iw", "equal"), ("mis", "equal"), ("mis_split", "equal"), ("mis", "mis_split")):
            sub = piv[(piv["pct"] < 100) & piv[arm_a].notna() & piv[arm_b].notna()].copy()
            sub["d"] = (sub[arm_a] - sub[arm_b]) * scale
            contrast_rows.extend(summarise_paired_table(sub, ["stage", "condition"], f"{arm_a}_minus_{arm_b}_nonfull", metric_name))

            sub_all = piv[piv[arm_a].notna() & piv[arm_b].notna()].copy()
            sub_all["d"] = (sub_all[arm_a] - sub_all[arm_b]) * scale
            contrast_rows.extend(
                summarise_paired_table(sub_all, ["stage", "condition", "pct"], f"{arm_a}_minus_{arm_b}_by_pct", metric_name)
            )

    eq = core[core["arm"] == "equal"]
    for metric_name, col, scale in (("target_accuracy_pp", "acc_step512", 100.0), ("target_loss", "loss_step512", 1.0)):
        peq = eq.pivot_table(index=["stage", "trial", "condition", "method", "pct"], columns="regime", values=col).reset_index()
        sub = peq[(peq["pct"] < 100) & peq["source_plus_acquired"].notna() & peq["acquired_only"].notna()].copy()
        sub["d"] = (sub["source_plus_acquired"] - sub["acquired_only"]) * scale
        contrast_rows.extend(summarise_paired_table(sub, ["stage", "condition"], "spa_minus_ao_equal_nonfull", metric_name))

        sub_all = peq[peq["source_plus_acquired"].notna() & peq["acquired_only"].notna()].copy()
        sub_all["d"] = (sub_all["source_plus_acquired"] - sub_all["acquired_only"]) * scale
        contrast_rows.extend(summarise_paired_table(sub_all, ["stage", "condition", "pct"], "spa_minus_ao_equal_by_pct", metric_name))

    pd.DataFrame(contrast_rows).to_csv(args.output_dir / "heldout_weighting_and_regime_contrasts_n5.csv", index=False)

    # 3. RQ1 acquisition gains over random (Stage 1 & Stage 2, N=5)
    eq_nf = eq[(eq["pct"] < 100) & (eq["method"] != "shared_full_pool")].copy()
    base = eq_nf[eq_nf["method"] == "random"][["stage", "trial", "condition", "pct", "regime", "acc_step512", "loss_step512"]]
    acq = eq_nf[eq_nf["method"] != "random"].merge(base, on=["stage", "trial", "condition", "pct", "regime"], suffixes=("", "_rand"))
    acq_rows = []
    for metric_name, col, scale in (("target_accuracy_pp", "acc_step512", 100.0), ("target_loss", "loss_step512", 1.0)):
        acq["d"] = (acq[col] - acq[f"{col}_rand"]) * scale
        acq_rows.extend(summarise_paired_table(acq, ["stage", "condition", "regime", "method"], "rq1_gain_nonfull", metric_name))
        acq_low = acq[acq["pct"] <= 20]
        acq_rows.extend(summarise_paired_table(acq_low, ["stage", "condition", "regime", "method"], "rq1_gain_low20", metric_name))
    pd.DataFrame(acq_rows).to_csv(args.output_dir / "heldout_acquisition_gains_n5.csv", index=False)

    # 4. Stage 3 source exposure ablation (matched trials across k=0, 10, 20)
    s3_all = df[df["condition"] == "input_rho_1"].copy()
    tri_counts = s3_all.groupby("trial")["exposure"].nunique()
    matched = tri_counts[tri_counts == 3].index.tolist()
    s3 = s3_all[s3_all["trial"].isin(matched)].copy()
    exp_rows = []
    if not s3.empty:
        pt = s3.pivot_table(index=["trial", "method", "pct", "regime", "arm"], columns="exposure", values="acc_step512").reset_index()
        pl = s3.pivot_table(index=["trial", "method", "pct", "regime", "arm"], columns="exposure", values="loss_step512").reset_index()
        for metric_name, ptab, scale in (("target_accuracy_pp", pt, 100.0), ("target_loss", pl, 1.0)):
            for hi_k, lo_k in ((10, 0), (20, 0), (20, 10)):
                sub = ptab[(ptab["pct"] < 100) & ptab[hi_k].notna() & ptab[lo_k].notna()].copy()
                sub["d"] = (sub[hi_k] - sub[lo_k]) * scale
                exp_rows.extend(summarise_paired_table(sub, ["regime", "arm"], f"k{hi_k}_minus_k{lo_k}_nonfull", metric_name))
                sub_all = ptab[ptab[hi_k].notna() & ptab[lo_k].notna()].copy()
                sub_all["d"] = (sub_all[hi_k] - sub_all[lo_k]) * scale
                exp_rows.extend(summarise_paired_table(sub_all, ["regime", "arm", "pct"], f"k{hi_k}_minus_k{lo_k}_by_pct", metric_name))
    pd.DataFrame(exp_rows).to_csv(args.output_dir / "heldout_exposure_ablation.csv", index=False)

    # 5. ESS and realized alpha/beta diagnostics
    d_spa = spa.copy()
    d_spa["beta"] = d_spa["budget"] / (2000.0 + d_spa["budget"])
    d_spa["alpha_over_beta"] = d_spa["alpha"] / d_spa["beta"]
    ess_summary = (
        d_spa.groupby(["stage", "arm", "pct"])[["ess_share", "source_ess_share", "acquired_ess_share", "alpha", "beta", "alpha_over_beta", "top1_share"]]
        .agg(["median", "min", "max"])
    )
    ess_summary.columns = ["_".join(col) for col in ess_summary.columns]
    ess_summary.to_csv(args.output_dir / "heldout_ess_diagnostics_n5.csv")
    print(f"Wrote held-out confirmation summaries (Stage 3 matched trials={matched}) to {args.output_dir}")


if __name__ == "__main__":
    main()
