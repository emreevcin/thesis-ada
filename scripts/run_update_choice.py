"""Experiment 3: Label-informed choice of the update (Methods Section 5.4 & Setup Section 6.3.2)."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.audit import STEP, audit_trajectory, budgets_for_pool
from src.data import (
    CLASSES,
    ROOT,
    LabelOracle,
    find_parquet,
    load_parquet_labels,
    load_pool_ids,
    read_json_dict,
    selected_ids_hash,
    sha256,
    trial_paths,
    write_json_atomic,
)
from src.evaluate import paired_t_ci, score_package_directory
from src.policies import AO, POLICIES, SPA, compute_batch_diagnostics
from src.runner import code_tree_sha256, run_unified_package
from src.train import (
    FROZEN_LR,
    configure_determinism,
    extract_features,
    get_probabilities,
    paired_batches,
    resolve_device,
)

PRIMARY_TRIALS = (76965, 76966, 76967, 76968, 76969)
REPLICATION_TRIALS = (76960, 76961, 76962, 76963, 76964)

CONDITIONS = ("input_rho_0", "label_common_10", "input_rho_1", "posterior_swap")
METHODS = ("random", "uherding_pool_bw")
FRACTIONS = (0.01, 0.05, 0.10, 0.20)
ARMS = ("equal", "share_050", "share_075", "mis_split")
BANK_RUNS = (*((SPA, arm) for arm in ARMS), (AO, "equal"))
FIXED_LABELS = [f"{r}:{a}" for r, a in BANK_RUNS]
ALL_STRATEGIES = (
    *POLICIES.keys(),
    f"{SPA}:equal",
    f"{SPA}:mis_split",
    f"{SPA}:share_050",
    f"{SPA}:share_075",
    f"{AO}:equal",
)
CPU_THREADS = 4


def compute_package_batch_diagnostics(
    package_dir: Path,
    *,
    train_parquet: Path,
    source_manifest: Path,
    update_manifest: Path,
    checkpoint: Path,
    trial: int,
    condition: str,
    device: str = "cpu",
    save_json: bool = True,
) -> list[dict]:
    """Extract `f_0(S)` probabilities and purchased labels via `LabelOracle` for all cells."""
    with np.load(source_manifest) as manifest:
        source_ids = manifest["source_train"]
    pool_ids, _ = load_pool_ids(condition, source_manifest, update_manifest)

    cells = []
    for sel_path in sorted(package_dir.glob("*/*/selection.json")):
        sel = read_json_dict(sel_path)
        cells.append((sel_path.parent, sel, np.asarray(sel["selected_ids"], dtype=np.int64)))
    if not cells:
        raise ValueError(f"No selection.json files found in {package_dir}")

    all_selected = np.unique(np.concatenate([ids for _, _, ids in cells]))
    probs_all = get_probabilities(extract_features(train_parquet, all_selected, checkpoint, device), checkpoint)

    oracle = LabelOracle(
        train_parquet, "coarse_label", pool_ids, len(all_selected), source_ids, [],
        posterior_swap=(condition == "posterior_swap"),
    )
    coarse_all = oracle.release(all_selected, "purchased")
    if oracle.counts()["purchased"] != len(all_selected) or not np.isin(coarse_all, CLASSES).all():
        raise ValueError(f"Invalid oracle label count or values in {package_dir}")

    rows = []
    checkpoint_sha = sha256(checkpoint)
    for cell_dir, sel, ids in cells:
        pos = np.searchsorted(all_selected, ids)
        if not np.array_equal(all_selected[pos], ids):
            raise ValueError(f"ID lookup mismatch in {cell_dir}")
        coarse = coarse_all[pos]
        if [int((coarse == cls).sum()) for cls in CLASSES] != sel["acquired_class_counts"]:
            raise ValueError(f"Purchased labels disagree with selection counts in {cell_dir}")
        diag = compute_batch_diagnostics(probs_all[pos], coarse)
        record = {
            "trial": int(trial),
            "condition": condition,
            "method": str(sel["method"]),
            "budget": int(sel["budget"]),
            "pool_size": int(sel["pool_size"]),
            "budget_fraction": float(sel["budget"]) / float(sel["pool_size"]),
            "selected_ids_sha256": selected_ids_hash(ids),
            "checkpoint_sha256": checkpoint_sha,
            "label_oracle_verified": True,
            **diag,
        }
        if save_json:
            write_json_atomic(cell_dir / "batch_diagnostics.json", record)
        rows.append(record)
    return rows


def run_experiment(args: argparse.Namespace) -> None:
    """Execute trajectory bank on device and write label-informed batch diagnostics."""
    device = resolve_device(args.device)
    torch.set_num_threads(CPU_THREADS)
    configure_determinism(device)
    train_parquet = find_parquet("train-00000-of-00001.parquet", args.data_dir)
    test_parquet = find_parquet("test-00000-of-00001.parquet", args.data_dir)
    packages_dir = args.output_dir / "runs"
    packages_dir.mkdir(parents=True, exist_ok=True)

    provenance_runs = []
    for trial in args.trials:
        source_manifest, update_manifest, checkpoint = trial_paths(trial, "k0", root=ROOT)
        for condition in args.conditions:
            pkg_dir = packages_dir / f"trial_{trial}_{condition}"
            t0 = time.perf_counter()
            run_unified_package(
                train_parquet=train_parquet,
                source_manifest=source_manifest,
                update_manifest=update_manifest,
                checkpoint=checkpoint,
                output=pkg_dir,
                trial=trial,
                condition=condition,
                budget_fractions=tuple(args.fractions),
                methods=tuple(args.methods),
                regimes=(SPA, AO),
                arms=ARMS,
                rate=FROZEN_LR,
                device=device,
                resume=True,
                test_parquet=test_parquet,
                save_final_checkpoint=True,
                stop_file=args.stop_file,
            )
            diag_rows = compute_package_batch_diagnostics(
                pkg_dir,
                train_parquet=train_parquet,
                source_manifest=source_manifest,
                update_manifest=update_manifest,
                checkpoint=checkpoint,
                trial=trial,
                condition=condition,
                device=device,
                save_json=True,
            )
            provenance_runs.append(
                {
                    "trial": int(trial),
                    "condition": condition,
                    "package": str(pkg_dir),
                    "elapsed_seconds": float(time.perf_counter() - t0),
                    "diagnostic_cells": len(diag_rows),
                    "checkpoint_sha256": sha256(checkpoint),
                }
            )
    write_json_atomic(
        args.output_dir / f"run_provenance_{'_'.join(str(t) for t in args.trials)}.json",
        {
            "torch": torch.__version__,
            "cpu_threads": CPU_THREADS,
            "code_tree_sha256": code_tree_sha256(ROOT),
            "train_parquet_sha256": sha256(train_parquet),
            "test_parquet_sha256": sha256(test_parquet),
            "packages": provenance_runs,
        },
    )


def audit_packages(
    packages_dir: Path,
    *,
    trials: tuple[int, ...] = PRIMARY_TRIALS,
    conditions: tuple[str, ...] = CONDITIONS,
    methods: tuple[str, ...] = METHODS,
    fractions: tuple[float, ...] = FRACTIONS,
    verify_checkpoints: bool = False,
) -> dict:
    """Strictly label-blind verification of weights, draws, guard diffs, and label access."""
    checked_trajs, total_steps, max_guard = 0, 0, 0.0
    expected_complete, rows = set(), []

    for trial in trials:
        source_manifest, update_manifest, _ = trial_paths(trial, "k0", root=ROOT)
        with np.load(source_manifest) as manifest:
            source_ids = manifest["source_train"]
        for condition in conditions:
            pkg_dir = packages_dir / f"trial_{trial}_{condition}"
            pool_ids, _ = load_pool_ids(condition, source_manifest, update_manifest)
            draw_cache = {}
            for method in methods:
                for budget in budgets_for_pool(len(pool_ids), fractions):
                    cell_dir = pkg_dir / method / f"acquired_{budget:04}"
                    sel = read_json_dict(cell_dir / "selection.json")
                    sel_ids = np.asarray(sel["selected_ids"], dtype=np.int64)
                    diag = read_json_dict(cell_dir / "batch_diagnostics.json")
                    if int(diag["B"]) != budget or not diag.get("label_oracle_verified"):
                        raise ValueError(f"Invalid batch_diagnostics.json in {cell_dir}")
                    if any("target_accuracy" in k or "test" in k or "eval" in k for k in diag):
                        raise ValueError(f"Forbidden test/eval key in batch_diagnostics.json: {cell_dir}")
                    access = read_json_dict(cell_dir / "label_access.json")
                    if access != {"source": len(source_ids), "purchased": budget, "development evaluation": 1200}:
                        raise ValueError(f"Label access count violation in {cell_dir}: {access}")
                    ledger = pd.read_csv(cell_dir / "weight_ledger.csv")
                    acquired = ledger.group.to_numpy() == "acquired"
                    if not np.array_equal(ledger.image_id[~acquired], source_ids) or not np.array_equal(ledger.image_id[acquired], sel_ids):
                        raise ValueError(f"Ledger disagrees with source manifest or selection in {cell_dir}")

                    draw_seed = trial + 95000
                    if (len(acquired), draw_seed) not in draw_cache:
                        draw_cache[(len(acquired), draw_seed)] = paired_batches(len(acquired), draw_seed)
                    if (budget, draw_seed) not in draw_cache:
                        draw_cache[(budget, draw_seed)] = paired_batches(budget, draw_seed)

                    for regime, arm in BANK_RUNS:
                        run_dir = cell_dir / regime / f"{arm}_lr_{FROZEN_LR:g}"
                        complete_path = run_dir / "complete.json"
                        if not complete_path.is_file():
                            raise ValueError(f"Missing or incomplete trajectory: {run_dir}")
                        expected_complete.add(complete_path.resolve())
                        if regime == AO:
                            w_arr, m_arr, draws = np.ones(budget, dtype=np.float32), np.ones(budget, dtype=bool), draw_cache[(budget, draw_seed)]
                        else:
                            w_arr, m_arr, draws = ledger[arm].to_numpy(dtype=np.float32), acquired, draw_cache[(len(acquired), draw_seed)]
                        n_steps, guard = audit_trajectory(run_dir, w_arr, m_arr, draws, steps_expected=STEP, rate_expected=FROZEN_LR, verify_config=True)
                        info = read_json_dict(complete_path)
                        if verify_checkpoints:
                            ckpt_name = info.get("final_checkpoint") or "final_model_step_0512.pt"
                            ckpt_path = run_dir / ckpt_name
                            if not ckpt_path.is_file():
                                raise FileNotFoundError(f"Missing checkpoint for --verify-checkpoints: {ckpt_path}")
                            if sha256(ckpt_path) != info["final_checkpoint_sha256"]:
                                raise ValueError(f"Checkpoint SHA mismatch in {run_dir}")
                        checked_trajs += 1
                        total_steps += n_steps
                        max_guard = max(max_guard, guard)
                        rows.append(
                            {
                                "trial": trial,
                                "condition": condition,
                                "method": method,
                                "budget": budget,
                                "pool_size": len(pool_ids),
                                "regime": regime,
                                "arm": arm,
                                "beta": float(budget / (len(source_ids) + budget)),
                                "alpha": float(info["full_update"]["acquired_share"]),
                                "ess_share": float(info["full_update"]["ess_share"]),
                                "logits_sha256": info["test_inventory_logits_sha256"],
                                "inference_guard_max_abs_diff": guard,
                            }
                        )

    allowed_pkgs = {f"trial_{t}_{c}" for t in trials for c in conditions}
    allowed_methods = set(methods)
    allowed_budgets = {
        f"acquired_{b:04}"
        for t in trials
        for c in conditions
        for b in budgets_for_pool(len(load_pool_ids(c, *trial_paths(t, "k0", root=ROOT)[:2])[0]), fractions)
    }
    found_complete = {
        p.resolve()
        for p in packages_dir.rglob("complete.json")
        if allowed_pkgs.intersection(p.parts) and allowed_methods.intersection(p.parts) and allowed_budgets.intersection(p.parts)
    }
    if found_complete != expected_complete:
        raise ValueError(f"Trajectory set mismatch (missing={len(expected_complete - found_complete)}, extra={len(found_complete - expected_complete)})")

    return {
        "status": "PASSED",
        "trials": list(trials),
        "conditions": list(conditions),
        "methods": list(methods),
        "trajectories_verified": checked_trajs,
        "optimizer_steps_verified": total_steps,
        "max_inference_guard_abs_diff": max_guard,
        "checkpoints_hashed": bool(verify_checkpoints),
        "runs": rows,
    }


def compute_replication_diagnostics(fixed_share_runs: Path, train_parquet: Path, device: str = "cpu") -> pd.DataFrame:
    """Compute label-informed batch diagnostics on existing 76960-76964 fixed-share packages."""
    all_rows = []
    for trial in REPLICATION_TRIALS:
        source_manifest, update_manifest, checkpoint = trial_paths(trial, "k0", root=ROOT)
        for condition in CONDITIONS:
            pkg_dir = fixed_share_runs / f"trial_{trial}_{condition}"
            rows = compute_package_batch_diagnostics(
                pkg_dir,
                train_parquet=train_parquet,
                source_manifest=source_manifest,
                update_manifest=update_manifest,
                checkpoint=checkpoint,
                trial=trial,
                condition=condition,
                device=device,
                save_json=False,
            )
            allowed_budgets = set(budgets_for_pool(rows[0]["pool_size"], FRACTIONS))
            all_rows.extend(r for r in rows if r["method"] in METHODS and r["budget"] in allowed_budgets)
    return pd.DataFrame(all_rows)


def summarize_policies(runs_df: pd.DataFrame, diag_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate all update-choice policies and fixed bank arms against H1a/H1b/H1c estimands."""
    bank_map = {
        (int(r["trial"]), str(r["condition"]), str(r["method"]), int(r["budget"]), str(r["regime"]), str(r["arm"])): r
        for r in runs_df.to_dict(orient="records")
    }
    decision_rows = []
    for raw_d in diag_df.to_dict(orient="records"):
        d: dict[str, Any] = {str(k): v for k, v in raw_d.items()}
        key_prefix = (int(d["trial"]), str(d["condition"]), str(d["method"]), int(d["budget"]))
        arm_accs, arm_alphas = {}, {}
        for r, a in BANK_RUNS:
            rec = bank_map.get((*key_prefix, r, a))
            if rec is None:
                raise ValueError(f"Missing trajectory in runs_df for {key_prefix} ({r}, {a})")
            lbl = f"{r}:{a}"
            arm_accs[lbl] = float(rec["target_accuracy"])
            arm_alphas[lbl] = float(rec["alpha"])

        oracle_label = max(FIXED_LABELS, key=lambda lbl: arm_accs[lbl])
        oracle_acc = arm_accs[oracle_label]
        mis_acc = arm_accs[f"{SPA}:mis_split"]
        base = {
            **d,
            "oracle_best_arm": oracle_label,
            "oracle_best_accuracy": oracle_acc,
            **{f"acc__{lbl}": arm_accs[lbl] for lbl in FIXED_LABELS},
            **{f"alpha__{lbl}": arm_alphas[lbl] for lbl in FIXED_LABELS},
        }
        for policy_name, policy_fn in POLICIES.items():
            sel_reg, sel_arm = policy_fn(d)
            sel_label = f"{sel_reg}:{sel_arm}"
            acc = arm_accs[sel_label]
            decision_rows.append(
                {
                    **base,
                    "strategy": policy_name,
                    "strategy_kind": "policy",
                    "selected_regime": sel_reg,
                    "selected_arm": sel_arm,
                    "selected_label": sel_label,
                    "selected_alpha": arm_alphas[sel_label],
                    "target_accuracy": acc,
                    "regret_vs_oracle": float(oracle_acc - acc),
                    "delta_vs_mis_split": float(acc - mis_acc),
                }
            )
        for lbl in FIXED_LABELS:
            reg, arm = lbl.split(":", 1)
            acc = arm_accs[lbl]
            decision_rows.append(
                {
                    **base,
                    "strategy": lbl,
                    "strategy_kind": "fixed_bank",
                    "selected_regime": reg,
                    "selected_arm": arm,
                    "selected_label": lbl,
                    "selected_alpha": arm_alphas[lbl],
                    "target_accuracy": acc,
                    "regret_vs_oracle": float(oracle_acc - acc),
                    "delta_vs_mis_split": float(acc - mis_acc),
                }
            )

    decisions = pd.DataFrame(decision_rows)
    cell_rows = [
        {
            "method": method,
            "condition": condition,
            "budget": int(grp["budget"].iloc[0]),
            "budget_fraction": float(grp["budget_fraction"].iloc[0]),
            "strategy": strat,
            "strategy_kind": kind,
            "mean_alpha": float(grp["selected_alpha"].mean()),
            "frac_mis_split": float((grp["selected_label"] == f"{SPA}:mis_split").mean()),
            "frac_share_075": float((grp["selected_label"] == f"{SPA}:share_075").mean()),
            "frac_ao_equal": float((grp["selected_label"] == f"{AO}:equal").mean()),
            "mean_accuracy": acc_ci["mean"],
            "acc_ci_low": acc_ci["ci_low"],
            "acc_ci_high": acc_ci["ci_high"],
            "mean_delta_vs_mis_split": dm_ci["mean"],
            "d_mis_ci_low": dm_ci["ci_low"],
            "d_mis_ci_high": dm_ci["ci_high"],
            "d_mis_p": dm_ci["p_two_sided"],
            "mean_regret_vs_oracle": reg_ci["mean"],
            "n_pairs": acc_ci["n_pairs"],
        }
        for (method, condition, _budget, _frac, strat, kind), grp in decisions.groupby(
            ["method", "condition", "budget", "budget_fraction", "strategy", "strategy_kind"]
        )
        for acc_ci, dm_ci, reg_ci in [
            (
                paired_t_ci(grp["target_accuracy"].to_numpy()),
                paired_t_ci(grp["delta_vs_mis_split"].to_numpy()),
                paired_t_ci(grp["regret_vs_oracle"].to_numpy()),
            )
        ]
    ]

    seed_cond = decisions.groupby(["trial", "method", "condition", "strategy", "strategy_kind"], as_index=False).agg(
        target_accuracy=("target_accuracy", "mean"),
        delta_vs_mis_split=("delta_vs_mis_split", "mean"),
        selected_alpha=("selected_alpha", "mean"),
    )
    cond_rows = [
        {
            "method": method,
            "condition": condition,
            "strategy": strat,
            "strategy_kind": kind,
            "mean_alpha": float(grp["selected_alpha"].mean()),
            "mean_accuracy": acc_ci["mean"],
            "acc_ci_low": acc_ci["ci_low"],
            "acc_ci_high": acc_ci["ci_high"],
            "mean_delta_vs_mis_split": dm_ci["mean"],
            "d_mis_ci_low": dm_ci["ci_low"],
            "d_mis_ci_high": dm_ci["ci_high"],
            "d_mis_p": dm_ci["p_two_sided"],
            "n_pairs": acc_ci["n_pairs"],
        }
        for (method, condition, strat, kind), grp in seed_cond.groupby(["method", "condition", "strategy", "strategy_kind"])
        for acc_ci, dm_ci in [(paired_t_ci(grp["target_accuracy"].to_numpy()), paired_t_ci(grp["delta_vs_mis_split"].to_numpy()))]
    ]

    hyp_rows = []
    subsets = [
        ("H1a_drift_5_20", lambda f: f["condition"].isin(["posterior_swap", "input_rho_1"]) & (f["budget_fraction"] >= 0.05)),
        ("H1b_benign_or_1pct", lambda f: f["condition"].isin(["input_rho_0", "label_common_10"]) | (f["budget_fraction"] < 0.05)),
        ("H1b_benign_5_20", lambda f: f["condition"].isin(["input_rho_0", "label_common_10"]) & (f["budget_fraction"] >= 0.05)),
        ("H1b_budget_1pct", lambda f: f["budget_fraction"] < 0.05),
        ("H1c_all_16_cells", lambda f: pd.Series(True, index=f.index)),
    ]
    all_strategies = list(POLICIES.keys()) + FIXED_LABELS
    for method in sorted(decisions["method"].unique()):
        m_df = decisions[decisions["method"] == method]
        present_strats = [s for s in all_strategies if s in set(m_df["strategy"])]
        for sub_name, pred in subsets:
            sub = m_df[pred(m_df)]
            if sub.empty:
                continue
            piv = sub.groupby(["trial", "strategy"])["target_accuracy"].mean().unstack("strategy")
            for strat in present_strats:
                for ref in (f"{SPA}:mis_split", f"{SPA}:share_050", f"{SPA}:share_075", f"{AO}:equal"):
                    if strat != ref and ref in piv.columns:
                        hyp_rows.append({"method": method, "estimand": sub_name, "metric": "mean_accuracy_diff", "strategy": strat, "reference": ref, **paired_t_ci((piv[strat] - piv[ref]).to_numpy())})

        cond_piv = m_df.groupby(["trial", "condition", "strategy"])["target_accuracy"].mean().unstack("strategy")
        oracle_cond = cond_piv[FIXED_LABELS].max(axis=1)
        worst_cond_acc = cond_piv.groupby(level="trial").min()
        worst_cond_reg = pd.DataFrame(oracle_cond.to_numpy()[:, None] - cond_piv, index=cond_piv.index, columns=cond_piv.columns).groupby(level="trial").max()
        cell_piv = m_df.pivot(index=["trial", "condition", "budget"], columns="strategy", values="target_accuracy")
        oracle_cell = cell_piv[FIXED_LABELS].max(axis=1)
        worst_cell_reg = pd.DataFrame(oracle_cell.to_numpy()[:, None] - cell_piv, index=cell_piv.index, columns=cell_piv.columns).groupby(level="trial").max()
        mis_drop_5pp = (cell_piv.sub(cell_piv[f"{SPA}:mis_split"], axis=0) <= -0.05).groupby(level="trial").sum()

        for strat in present_strats:
            hyp_rows.append({"method": method, "estimand": "minimax_worst_condition", "metric": "worst_condition_accuracy", "strategy": strat, "reference": "absolute", **paired_t_ci(worst_cond_acc[strat].to_numpy())})
            hyp_rows.append({"method": method, "estimand": "minimax_worst_condition", "metric": "worst_condition_regret_vs_oracle", "strategy": strat, "reference": "oracle_best_per_condition", **paired_t_ci(worst_cond_reg[strat].to_numpy())})
            hyp_rows.append({"method": method, "estimand": "minimax_worst_cell", "metric": "worst_cell_regret_vs_oracle", "strategy": strat, "reference": "oracle_best_per_cell", **paired_t_ci(worst_cell_reg[strat].to_numpy())})
            hyp_rows.append({"method": method, "estimand": "catastrophic_drops_ge_5pp_vs_mis", "metric": "count_of_16_cells", "strategy": strat, "reference": f"{SPA}:mis_split", **paired_t_ci(mis_drop_5pp[strat].to_numpy())})
            for ref in (f"{SPA}:mis_split", f"{SPA}:share_050", f"{SPA}:share_075", f"{AO}:equal"):
                if strat != ref:
                    hyp_rows.append({"method": method, "estimand": "minimax_worst_condition", "metric": "worst_condition_regret_diff", "strategy": strat, "reference": ref, **paired_t_ci((worst_cond_reg[strat] - worst_cond_reg[ref]).to_numpy())})
                    hyp_rows.append({"method": method, "estimand": "minimax_worst_condition", "metric": "worst_condition_accuracy_diff", "strategy": strat, "reference": ref, **paired_t_ci((worst_cond_acc[strat] - worst_cond_acc[ref]).to_numpy())})

    return decisions, pd.DataFrame(cell_rows), pd.DataFrame(cond_rows), pd.DataFrame(hyp_rows)


def _budget_gate_slice_summary(sub: pd.DataFrame, *, condition_balanced: bool) -> dict[str, Any]:
    tracked = [c for c in ("budget_gate_ao", "c80_lcb_tier", "excess_t_lcb", "raw_err_lcb", f"{SPA}:mis_split", f"{AO}:equal") if c in sub.columns]
    trial_df = sub.groupby(["trial", "condition"])[tracked].mean().groupby("trial")[tracked].mean() if condition_balanced else sub.groupby("trial")[tracked].mean()
    out: dict[str, Any] = {
        "n_cells": int(sub[["condition", "budget"]].drop_duplicates().shape[0]),
        "n_decisions": len(sub),
        "condition_balanced": bool(condition_balanced),
        "budget_gate_ao_minus_mis_split": paired_t_ci((trial_df["budget_gate_ao"] - trial_df[f"{SPA}:mis_split"]).to_numpy()),
        "budget_gate_ao_minus_ao_equal": paired_t_ci((trial_df["budget_gate_ao"] - trial_df[f"{AO}:equal"]).to_numpy()),
        "budget_gate_ao_accuracy": paired_t_ci(trial_df["budget_gate_ao"].to_numpy()),
        "mis_split_accuracy": paired_t_ci(trial_df[f"{SPA}:mis_split"].to_numpy()),
        "ao_equal_accuracy": paired_t_ci(trial_df[f"{AO}:equal"].to_numpy()),
    }
    for strat in ("c80_lcb_tier", "excess_t_lcb", "raw_err_lcb"):
        if strat in trial_df.columns:
            out[f"{strat}_accuracy"] = paired_t_ci(trial_df[strat].to_numpy())
            out[f"{strat}_minus_budget_gate_ao"] = paired_t_ci((trial_df[strat] - trial_df["budget_gate_ao"]).to_numpy())
            out[f"{strat}_minus_mis_split"] = paired_t_ci((trial_df[strat] - trial_df[f"{SPA}:mis_split"]).to_numpy())
    return out


def _matched_rho0_vs_swap(decisions: pd.DataFrame, present_methods: tuple[str, ...]) -> list[dict[str, Any]]:
    matched_rows: list[dict[str, Any]] = []
    sub_swap = decisions[decisions["condition"].isin(["input_rho_0", "posterior_swap"])].copy()
    sub_swap["is_gated"] = sub_swap["budget"].astype(int) < 50
    slice_frames = (
        ("non_gated_B_ge_50", sub_swap[~sub_swap["is_gated"]]),
        ("gated_B_lt_50", sub_swap[sub_swap["is_gated"]]),
        ("all_budgets_1_20", sub_swap),
    )
    for method in present_methods:
        for slice_name, df_s in slice_frames:
            df_m = df_s[df_s["method"] == method]
            if df_m.empty:
                continue
            mis_map = df_m[df_m["strategy"] == f"{SPA}:mis_split"].groupby(["trial", "condition"])["target_accuracy"].mean().unstack("condition")
            ao_map = df_m[df_m["strategy"] == f"{AO}:equal"].groupby(["trial", "condition"])["target_accuracy"].mean().unstack("condition")
            if not {"input_rho_0", "posterior_swap"} <= set(mis_map.columns):
                continue
            for strat in ALL_STRATEGIES:
                cur_map = df_m[df_m["strategy"] == strat].groupby(["trial", "condition"])["target_accuracy"].mean().unstack("condition")
                common = cur_map.index.intersection(mis_map.index).intersection(ao_map.index)
                d_rho0 = cur_map.loc[common, "input_rho_0"] - mis_map.loc[common, "input_rho_0"]
                d_swap = cur_map.loc[common, "posterior_swap"] - mis_map.loc[common, "posterior_swap"]
                ao_avg = 0.5 * (
                    (cur_map.loc[common, "input_rho_0"] - ao_map.loc[common, "input_rho_0"])
                    + (cur_map.loc[common, "posterior_swap"] - ao_map.loc[common, "posterior_swap"])
                )
                matched_rows.append(
                    {
                        "method": method,
                        "slice": slice_name,
                        "strategy": strat,
                        "rho0_acc_mean": float(cur_map.loc[common, "input_rho_0"].mean()),
                        "swap_acc_mean": float(cur_map.loc[common, "posterior_swap"].mean()),
                        "rho0_delta_vs_mis": paired_t_ci(d_rho0.to_numpy()),
                        "swap_delta_vs_mis": paired_t_ci(d_swap.to_numpy()),
                        "did_swap_minus_rho0_vs_mis": paired_t_ci((d_swap - d_rho0).to_numpy()),
                        "matched_mean_delta_vs_mis": paired_t_ci((0.5 * (d_rho0 + d_swap)).to_numpy()),
                        "matched_mean_delta_vs_ao": paired_t_ci(ao_avg.to_numpy()),
                    }
                )
    return matched_rows


def _switch_action_summary(
    pol: pd.DataFrame,
    present_methods: tuple[str, ...],
    present_conds: tuple[str, ...],
) -> list[dict[str, Any]]:
    switch_actions: list[dict[str, Any]] = []
    for method in present_methods:
        for gate_label, gate_flag in (("gated_B_lt_50", True), ("non_gated_B_ge_50", False)):
            for cond in present_conds:
                sub = pol[(pol["method"] == method) & (pol["is_gated"] == gate_flag) & (pol["condition"] == cond)]
                if sub.empty:
                    continue
                for strat in POLICIES:
                    s_df = sub[sub["strategy"] == strat]
                    if s_df.empty:
                        continue
                    switch_actions.append(
                        {
                            "method": method,
                            "gate_group": gate_label,
                            "condition": cond,
                            "strategy": strat,
                            "n_decisions": len(s_df),
                            "n_switched": int(s_df["switched"].sum()),
                            "switch_rate": float(s_df["switched"].mean()),
                            "frac_mis_split": float((~s_df["switched"]).mean()),
                            "frac_share_075": float(s_df["is_share075"].mean()),
                            "frac_ao_equal": float(s_df["is_ao"].mean()),
                            "delta_vs_mis_split": paired_t_ci(s_df.groupby("trial")["delta_vs_mis_split"].mean().to_numpy()),
                            "delta_vs_ao_equal": paired_t_ci(s_df.groupby("trial")["delta_vs_ao"].mean().to_numpy()),
                            "regret_vs_oracle": paired_t_ci(s_df.groupby("trial")["regret_vs_oracle"].mean().to_numpy()),
                        }
                    )
    return switch_actions


def _within_spa_decomposition(
    decisions: pd.DataFrame,
    present_methods: tuple[str, ...],
    present_conds: tuple[str, ...],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sub_reg = decisions[decisions["strategy"].isin([*FIXED_LABELS, "c80_lcb_tier", "excess_t_lcb"])].copy()
    sub_reg["is_gated"] = sub_reg["budget"].astype(int) < 50
    for method in present_methods:
        for slice_name, gate_flag in (("non_gated_B_ge_50", False), ("gated_B_lt_50", True), ("all_budgets", None)):
            for cond in present_conds:
                mask = (sub_reg["method"] == method) & (sub_reg["condition"] == cond)
                if gate_flag is not None:
                    mask &= sub_reg["is_gated"] == gate_flag
                df_c = sub_reg[mask]
                if df_c.empty:
                    continue
                piv = df_c.groupby(["trial", "strategy"])["target_accuracy"].mean().unstack("strategy")
                mis = piv[f"{SPA}:mis_split"]
                s50, s75, ao = piv[f"{SPA}:share_050"], piv[f"{SPA}:share_075"], piv[f"{AO}:equal"]
                rows.append(
                    {
                        "method": method,
                        "slice": slice_name,
                        "condition": cond,
                        "mis_split_acc": float(mis.mean()),
                        "within_spa_share050_vs_mis": paired_t_ci((s50 - mis).to_numpy()),
                        "within_spa_share075_vs_mis": paired_t_ci((s75 - mis).to_numpy()),
                        "ao_minus_share075_regime_jump": paired_t_ci((ao - s75).to_numpy()),
                        "ao_minus_mis_split_total": paired_t_ci((ao - mis).to_numpy()),
                        "c80_lcb_tier_vs_mis": paired_t_ci((piv["c80_lcb_tier"] - mis).to_numpy()),
                        "c80_lcb_tier_vs_ao": paired_t_ci((piv["c80_lcb_tier"] - ao).to_numpy()),
                        "excess_t_lcb_vs_mis": paired_t_ci((piv["excess_t_lcb"] - mis).to_numpy()),
                        "excess_t_lcb_vs_ao": paired_t_ci((piv["excess_t_lcb"] - ao).to_numpy()),
                    }
                )
    return rows


def _condition_balanced_summary(decisions: pd.DataFrame, present_methods: tuple[str, ...]) -> list[dict[str, Any]]:
    cond_balanced: list[dict[str, Any]] = []
    dec_g = decisions.assign(is_gated=decisions["budget"].astype(int) < 50)
    slice_masks = (
        ("non_gated_B_ge_50", ~dec_g["is_gated"]),
        ("gated_B_lt_50", dec_g["is_gated"]),
        ("all_16_cells", pd.Series(True, index=dec_g.index)),
    )
    for method in present_methods:
        for slice_name, gmask in slice_masks:
            cur = dec_g[(dec_g["method"] == method) & gmask]
            if cur.empty:
                continue
            per_trial = (
                cur.groupby(["trial", "condition", "strategy"])["target_accuracy"]
                .mean()
                .groupby(["trial", "strategy"])
                .mean()
                .unstack("strategy")
            )
            for strat in ALL_STRATEGIES:
                vals = per_trial[strat]
                cond_balanced.append(
                    {
                        "method": method,
                        "slice": slice_name,
                        "strategy": strat,
                        "mean_accuracy": float(vals.mean()),
                        "delta_vs_mis_split": paired_t_ci((vals - per_trial[f"{SPA}:mis_split"]).to_numpy()),
                        "delta_vs_ao_equal": paired_t_ci((vals - per_trial[f"{AO}:equal"]).to_numpy()),
                    }
                )
    return cond_balanced


def _diagnostic_calibration_summary(diag: pd.DataFrame, present_conds: tuple[str, ...]) -> list[dict[str, Any]]:
    diag_cal: list[dict[str, Any]] = []
    if diag.empty:
        return diag_cal
    d_g = diag.assign(is_gated=diag["budget"].astype(int) < 50)
    for method in sorted(d_g["method"].unique()):
        for cond in present_conds:
            for gate_label, gate_flag in (("gated_B_lt_50", True), ("non_gated_B_ge_50", False)):
                sub = d_g[(d_g["method"] == method) & (d_g["condition"] == cond) & (d_g["is_gated"] == gate_flag)]
                if sub.empty:
                    continue
                diag_cal.append(
                    {
                        "method": method,
                        "condition": cond,
                        "gate_group": gate_label,
                        "n_cells": len(sub),
                        "budgets": sorted(int(b) for b in sub["B"].unique()),
                        "mean_err_B": float(sub["err_B"].mean()),
                        "mean_exp_err_B": float(sub["exp_err_B"].mean()),
                        "mean_excess_err_B": float(sub["excess_err_B"].mean()),
                        "mean_frac_ge_80": float(sub["frac_ge_80"].mean()) if "frac_ge_80" in sub else None,
                        "mean_c_80": float(sub["c_80"].mean()),
                        "mean_c80_lcb95": float(sub["c80_lcb95"].mean()) if "c80_lcb95" in sub else None,
                        "mean_excess_tlcb95": float(sub["excess_tlcb95"].mean()) if "excess_tlcb95" in sub else None,
                    }
                )
    return diag_cal


def _budget_gate_comparison(
    decisions: pd.DataFrame,
    pol: pd.DataFrame,
    present_methods: tuple[str, ...],
    present_conds: tuple[str, ...],
) -> dict[str, Any]:
    wide = decisions.pivot_table(index=["trial", "condition", "method", "budget"], columns="strategy", values="target_accuracy").reset_index()
    wide.columns.name = None
    wide["is_gated"] = wide["budget"].astype(int) < 50
    wide["budget_gate_ao"] = wide[f"{SPA}:mis_split"].where(wide["is_gated"], wide[f"{AO}:equal"])
    fixed_cols = [c for c in FIXED_LABELS if c in wide.columns]
    eval_cols = fixed_cols + [c for c in ("budget_gate_ao", "c80_lcb_tier", "excess_t_lcb", "raw_err_lcb") if c in wide.columns]

    bg_cond, bg_agg, bg_minimax, bg_denom = [], [], [], []
    for method in present_methods:
        mw = wide[wide["method"] == method]
        if mw.empty:
            continue
        for cond in present_conds:
            cw = mw[mw["condition"] == cond]
            for sname, cur in (("all_4_budgets", cw), ("non_gated_B_ge_50", cw[~cw["is_gated"]])):
                if not cur.empty:
                    bg_cond.append({"method": method, "condition": cond, "slice": sname, **_budget_gate_slice_summary(cur, condition_balanced=False)})
        slice_specs = (
            ("all_16_cells_equal", mw, False),
            ("condition_balanced_all_4", mw, True),
            ("non_gated_11_cells_equal", mw[~mw["is_gated"]], False),
            ("non_gated_condition_balanced", mw[~mw["is_gated"]], True),
            ("benign_or_1pct_10_cells", mw[mw["condition"].isin(["input_rho_0", "label_common_10"]) | mw["is_gated"]], False),
            ("drift_5_20_6_cells", mw[mw["condition"].isin(["input_rho_1", "posterior_swap"]) & (~mw["is_gated"])], False),
        )
        for sname, cur, cond_bal in slice_specs:
            if not cur.empty:
                bg_agg.append({"method": method, "slice": sname, **_budget_gate_slice_summary(cur, condition_balanced=cond_bal)})

        cond_piv = mw.groupby(["trial", "condition"])[eval_cols].mean()
        oracle_cond = cond_piv[fixed_cols].max(axis=1)
        worst_cond_acc = cond_piv.groupby(level="trial").min()
        worst_cond_reg = pd.DataFrame(oracle_cond.to_numpy()[:, None] - cond_piv, index=cond_piv.index, columns=cond_piv.columns).groupby(level="trial").max()
        oracle_cell = mw[fixed_cols].max(axis=1)
        worst_cell_reg = pd.DataFrame(oracle_cell.to_numpy()[:, None] - mw[eval_cols].to_numpy(), index=mw.index, columns=eval_cols).groupby(mw["trial"]).max()
        mis_drop_5pp = (mw[eval_cols].sub(mw[f"{SPA}:mis_split"], axis=0) <= -0.05).groupby(mw["trial"]).sum()

        mm: dict[str, Any] = {
            "method": method,
            "worst_condition_regret_vs_oracle": {},
            "worst_cell_regret_vs_oracle": {},
            "worst_condition_accuracy": {},
            "catastrophic_drops_ge_5pp_vs_mis": {},
            "paired_vs_budget_gate_ao": {},
        }
        for strat in [c for c in ("budget_gate_ao", "c80_lcb_tier", "excess_t_lcb", f"{SPA}:mis_split", f"{AO}:equal") if c in eval_cols]:
            mm["worst_condition_regret_vs_oracle"][strat] = paired_t_ci(worst_cond_reg[strat].to_numpy())
            mm["worst_cell_regret_vs_oracle"][strat] = paired_t_ci(worst_cell_reg[strat].to_numpy())
            mm["worst_condition_accuracy"][strat] = paired_t_ci(worst_cond_acc[strat].to_numpy())
            mm["catastrophic_drops_ge_5pp_vs_mis"][strat] = paired_t_ci(mis_drop_5pp[strat].to_numpy())
            if strat != "budget_gate_ao":
                mm["paired_vs_budget_gate_ao"][f"{strat}_regret_diff"] = paired_t_ci((worst_cond_reg[strat] - worst_cond_reg["budget_gate_ao"]).to_numpy())
                mm["paired_vs_budget_gate_ao"][f"{strat}_worst_acc_diff"] = paired_t_ci((worst_cond_acc[strat] - worst_cond_acc["budget_gate_ao"]).to_numpy())
        bg_minimax.append(mm)

        m_pol = pol[pol["method"] == method]
        one_pol = m_pol[m_pol["strategy"] == "c80_lcb_tier"]
        per_cond_counts = {}
        for cond in present_conds:
            c_one = one_pol[one_pol["condition"] == cond]
            per_cond_counts[cond] = {
                "n_total": len(c_one),
                "n_gated_B_lt_50": int(c_one["is_gated"].sum()),
                "n_non_gated_B_ge_50": int((~c_one["is_gated"]).sum()),
                "budgets_gated": sorted(int(b) for b in c_one[c_one["is_gated"]]["budget"].unique()),
                "budgets_non_gated": sorted(int(b) for b in c_one[~c_one["is_gated"]]["budget"].unique()),
            }
        sw_summary = {}
        for pol_name in POLICIES:
            p_sub = m_pol[m_pol["strategy"] == pol_name]
            ng_sub = p_sub[~p_sub["is_gated"]]
            sw_summary[pol_name] = {
                "n_switched_total": int(p_sub["switched"].sum()),
                "n_total": len(p_sub),
                "n_switched_non_gated": int(ng_sub["switched"].sum()),
                "n_non_gated": len(ng_sub),
                "non_gated_switch_rate_pooled": float(ng_sub["switched"].mean()) if len(ng_sub) else None,
                "non_gated_switch_rate_cond_balanced": float(ng_sub.groupby("condition")["switched"].mean().mean()) if len(ng_sub) else None,
            }
        bg_denom.append(
            {
                "method": method,
                "n_total": len(one_pol),
                "n_gated_B_lt_50": int(one_pol["is_gated"].sum()),
                "n_non_gated_B_ge_50": int((~one_pol["is_gated"]).sum()),
                "per_condition_counts": per_cond_counts,
                "policy_switches": sw_summary,
            }
        )

    return {
        "status": "exploratory_posthoc_control_not_preregistered",
        "rule": f"{SPA}:mis_split if B < 50 else {AO}:equal",
        "per_condition": bg_cond,
        "aggregates": bg_agg,
        "minimax": bg_minimax,
        "denominator_audit": bg_denom,
    }


def assess_decisions(decisions: pd.DataFrame, diag: pd.DataFrame, label: str) -> dict[str, Any]:
    """Complete post-scoring mechanism decomposition matching experimental setup §6.3.2."""
    present_methods = tuple(m for m in METHODS if m in set(decisions["method"]))
    present_conds = tuple(c for c in CONDITIONS if c in set(decisions["condition"]))

    pol = decisions[decisions["strategy_kind"] == "policy"].copy()
    pol["is_gated"] = pol["budget"].astype(int) < 50
    pol["switched"] = pol["selected_label"] != f"{SPA}:mis_split"
    pol["is_share075"] = pol["selected_label"] == f"{SPA}:share_075"
    pol["is_ao"] = pol["selected_label"] == f"{AO}:equal"
    ao_ref = (
        decisions[decisions["strategy"] == f"{AO}:equal"][["trial", "condition", "method", "budget", "target_accuracy"]]
        .rename(columns={"target_accuracy": "ao_accuracy"})
    )
    pol = pol.merge(ao_ref, on=["trial", "condition", "method", "budget"], how="left")
    pol["delta_vs_ao"] = pol["target_accuracy"] - pol["ao_accuracy"]

    return {
        "split": label,
        "trials": sorted(int(t) for t in decisions["trial"].unique()),
        "n_decision_rows": len(decisions),
        "matched_no_shift_vs_swap": _matched_rho0_vs_swap(decisions, present_methods),
        "switch_actions": _switch_action_summary(pol, present_methods, present_conds),
        "regime_vs_within_spa": _within_spa_decomposition(decisions, present_methods, present_conds),
        "condition_balanced_overall": _condition_balanced_summary(decisions, present_methods),
        "diagnostic_calibration": _diagnostic_calibration_summary(diag, present_conds),
        "exploratory_posthoc_budget_gate_ao": _budget_gate_comparison(decisions, pol, present_methods, present_conds),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("run", "audit", "replication-diagnostics", "score-and-analyze"))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/update_choice")
    parser.add_argument("--summary-dir", type=Path, default=ROOT / "results/summary/update_choice")
    parser.add_argument("--fixed-share-runs", type=Path, default=ROOT / "results/fixed_share/runs")
    parser.add_argument("--fixed-share-runs-csv", type=Path, default=ROOT / "results/summary/fixed_share/scoring/runs.csv")
    parser.add_argument("--trials", nargs="+", type=int, default=list(PRIMARY_TRIALS))
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--fractions", nargs="+", type=float, default=list(FRACTIONS))
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--stop-file", type=Path, default=None)
    parser.add_argument("--verify-checkpoints", action="store_true")
    parser.add_argument("--rescore", action="store_true")
    parser.add_argument("--recompute-replication-diagnostics", action="store_true")
    args = parser.parse_args()

    if args.mode == "run":
        run_experiment(args)
        return

    device = resolve_device(args.device)
    args.summary_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "audit":
        audit = audit_packages(
            args.output_dir / "runs",
            trials=tuple(args.trials),
            conditions=tuple(args.conditions),
            methods=tuple(args.methods),
            fractions=tuple(args.fractions),
            verify_checkpoints=args.verify_checkpoints,
        )
        print(f"AUDIT {audit['status']}: {audit['trajectories_verified']} trajectories, {audit['optimizer_steps_verified']} steps, max guard diff={audit['max_inference_guard_abs_diff']:.2e}")
        write_json_atomic(args.summary_dir / "label_blind_audit.json", {k: v for k, v in audit.items() if k != "runs"})
        return

    if args.mode == "replication-diagnostics":
        train_parquet = find_parquet("train-00000-of-00001.parquet", args.data_dir)
        df = compute_replication_diagnostics(args.fixed_share_runs, train_parquet, device=device)
        out = args.summary_dir / "replication_batch_diagnostics.csv"
        df.to_csv(out, index=False)
        print(f"Wrote {len(df)} replication diagnostic rows to {out}")
        return

    packages_dir = args.output_dir / "runs"
    audit = audit_packages(
        packages_dir,
        trials=tuple(args.trials),
        conditions=tuple(args.conditions),
        methods=tuple(args.methods),
        fractions=tuple(args.fractions),
        verify_checkpoints=args.verify_checkpoints,
    )
    write_json_atomic(args.summary_dir / "label_blind_audit.json", {k: v for k, v in audit.items() if k != "runs"})

    train_parquet = find_parquet("train-00000-of-00001.parquet", args.data_dir)
    test_parquet = find_parquet("test-00000-of-00001.parquet", args.data_dir)
    runs_path, scores_path = args.summary_dir / "primary_runs.csv", args.summary_dir / "primary_scores.csv"
    if runs_path.exists() and not args.rescore:
        runs_df = pd.read_csv(runs_path)
    else:
        labels = load_parquet_labels(train_parquet, test_parquet)
        all_scores = []
        for trial in args.trials:
            source_manifest, _, _ = trial_paths(trial, "k0", root=ROOT)
            for condition in args.conditions:
                all_scores.extend(
                    score_package_directory(
                        packages_dir / f"trial_{trial}_{condition}",
                        train_parquet,
                        test_parquet,
                        source_manifest,
                        target_conditions=[condition],
                        labels=labels,
                    )
                )
        scores_df = pd.DataFrame(all_scores).rename(columns={"evaluated_condition": "condition"})
        merge_keys = ["trial", "condition", "method", "budget", "regime", "arm", "logits_sha256"]
        runs_df = pd.DataFrame(audit["runs"]).merge(scores_df[[*merge_keys, "target_accuracy", "target_loss"]], on=merge_keys, how="left", validate="one_to_one")
        if runs_df["target_accuracy"].isna().any():
            raise ValueError("Missing scored rows after merging scorer output")
        scores_df.to_csv(scores_path, index=False)
        runs_df.to_csv(runs_path, index=False)

    primary_diag_df = pd.DataFrame(
        [read_json_dict(p) for t in args.trials for c in args.conditions for p in sorted((packages_dir / f"trial_{t}_{c}").glob("*/*/batch_diagnostics.json"))]
    )
    primary_diag_df = primary_diag_df[primary_diag_df["method"].isin(args.methods)].reset_index(drop=True)
    primary_diag_df.to_csv(args.summary_dir / "primary_batch_diagnostics.csv", index=False)
    p_dec, p_cell, p_cond, p_hyp = summarize_policies(runs_df, primary_diag_df)
    p_dec.to_csv(args.summary_dir / "primary_policy_decisions.csv", index=False)
    p_cell.to_csv(args.summary_dir / "primary_cell_summary.csv", index=False)
    p_cond.to_csv(args.summary_dir / "primary_condition_summary.csv", index=False)
    p_hyp.to_csv(args.summary_dir / "primary_hypothesis_tests.csv", index=False)
    write_json_atomic(args.summary_dir / "assessment_primary.json", assess_decisions(p_dec, primary_diag_df, "primary_confirmatory_76965_76969"))

    if args.fixed_share_runs_csv.exists():
        rep_diag_path = args.summary_dir / "replication_batch_diagnostics.csv"
        if rep_diag_path.exists() and not args.recompute_replication_diagnostics:
            rep_diag_df = pd.read_csv(rep_diag_path)
        else:
            rep_diag_df = compute_replication_diagnostics(args.fixed_share_runs, train_parquet, device=device)
            rep_diag_df.to_csv(rep_diag_path, index=False)
        rep_raw = pd.read_csv(args.fixed_share_runs_csv)
        allowed = {(r, a) for r, a in BANK_RUNS}
        valid_b = set(zip(rep_diag_df["condition"], rep_diag_df["budget"], strict=True))
        rep_runs = rep_raw[
            rep_raw["trial"].isin(REPLICATION_TRIALS)
            & rep_raw["condition"].isin(CONDITIONS)
            & rep_raw["method"].isin(METHODS)
            & pd.Series([(r, a) in allowed for r, a in zip(rep_raw["regime"], rep_raw["arm"], strict=True)], index=rep_raw.index)
            & pd.Series([(c, int(b)) in valid_b for c, b in zip(rep_raw["condition"], rep_raw["budget"], strict=True)], index=rep_raw.index)
        ].copy()
        r_dec, r_cell, r_cond, r_hyp = summarize_policies(rep_runs, rep_diag_df)
        r_dec.to_csv(args.summary_dir / "replication_policy_decisions.csv", index=False)
        r_cell.to_csv(args.summary_dir / "replication_cell_summary.csv", index=False)
        r_cond.to_csv(args.summary_dir / "replication_condition_summary.csv", index=False)
        r_hyp.to_csv(args.summary_dir / "replication_hypothesis_tests.csv", index=False)
        write_json_atomic(args.summary_dir / "assessment_replication_consistency.json", assess_decisions(r_dec, rep_diag_df, "replication_retrospective_76960_76964"))

    print(f"Saved update-choice analysis to {args.summary_dir}")


if __name__ == "__main__":
    main()
