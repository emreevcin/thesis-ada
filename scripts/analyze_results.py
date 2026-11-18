"""Official-test R13 scoring, paired statistical contrasts, exposure contrasts, and batch/subgroup diagnostics."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from src.audit import FULL_POOL, budgets_for_pool, collect_runs, discover_packages
from src.data import (
    CLASSES,
    ROOT,
    LabelOracle,
    canonical_condition,
    find_parquet,
    load_parquet_labels,
    load_pool_ids,
    read_json_dict,
    resolve_repo_path,
    selected_ids_hash,
    write_csv,
)
from src.evaluate import (
    analyse_contrasts,
    attach_scores,
    budget_averaged_contrasts,
    budget_window_masks,
    score_package_directory,
    shifted_minus_control_contrasts,
    student_t_interval,
    weight_diagnostics_summary,
)
from src.select import METHODS
from src.train import configure_determinism, extract_features, get_probabilities, resolve_device


def _has_metric_values(frame: pd.DataFrame, column: str) -> bool:
    if column not in frame.columns:
        return False
    series = frame[column]
    return isinstance(series, pd.Series) and bool(series.notna().any())


def _mean_1nn_cosine_distance(pool_norm: np.ndarray, pool_mask: np.ndarray, acq_pool_pos: np.ndarray) -> float:
    if len(acq_pool_pos) == 0:
        return 1.0
    sim = pool_norm[pool_mask] @ pool_norm[acq_pool_pos].T
    return float((1.0 - sim.max(axis=1)).mean())


def score_all_packages(runs_roots: list[Path], data_dir: Path | None, output_csv: Path, step: int = 512) -> pd.DataFrame:
    """Score every deduplicated confirmation package discovered under `runs_roots`."""
    train_parquet = find_parquet("train-00000-of-00001.parquet", data_dir)
    test_parquet = find_parquet("test-00000-of-00001.parquet", data_dir)
    labels = load_parquet_labels(train_parquet, test_parquet)
    packages = discover_packages(runs_roots)
    all_rows = []
    for pkg in packages:
        variant = f"k{pkg['exposure']}"
        split_manifest = ROOT / "results/splits" / variant / f"trial_{pkg['trial']}" / "split_ids.npz"
        pkg_rows = score_package_directory(
            Path(pkg["package_dir"]), train_parquet, test_parquet, split_manifest, step=step, labels=labels
        )
        for r in pkg_rows:
            r["exposure"] = pkg["exposure"]
        all_rows.extend(pkg_rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output_csv, all_rows)
    print(f"Scored {len(all_rows)} rows across {len(packages)} packages -> {output_csv}")
    return pd.DataFrame(all_rows)


def analyze_contrasts_and_exposure(
    runs_roots: list[Path],
    scores_csvs: list[Path],
    output_dir: Path,
    *,
    trials: set[int] | None = None,
    f0_csv: Path | None = None,
) -> None:
    """Compute run status, weight diagnostics, paired contrasts, matched-control DiDs, and optional vs-f0 diffs."""
    packages = discover_packages(runs_roots)
    if trials:
        packages = [p for p in packages if p["trial"] in trials]
    runs = collect_runs(packages, with_hash=bool(scores_csvs))
    output_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(output_dir / "run_status.csv", index=False)
    runs.groupby(["trial", "condition", "exposure", "status"]).size().unstack(fill_value=0).to_csv(output_dir / "status_by_package.csv")
    runs[runs["status"] == "failed"].groupby(["condition", "method"]).size().to_frame("failures").to_csv(output_dir / "failures_by_method.csv")
    wdiag = weight_diagnostics_summary(runs)
    if not wdiag.empty:
        wdiag.to_csv(output_dir / "weight_diagnostics_summary.csv", index=False)

    if not scores_csvs:
        print("Status only: omitted --scores; skipped contrast computation.")
        return

    scores = pd.concat([pd.read_csv(p) for p in scores_csvs], ignore_index=True)
    scored = attach_scores(runs, scores)
    for metric in ("target_accuracy", "target_loss", "macro_class_recall"):
        if _has_metric_values(scored, metric):
            pd.DataFrame(analyse_contrasts(scored, metric)).to_csv(output_dir / f"contrasts_{metric}.csv", index=False)

    avail_avg = tuple(m for m in ("target_accuracy", "target_loss", "macro_class_recall") if _has_metric_values(scored, m))
    if avail_avg:
        budget_averaged_contrasts(scored, avail_avg).to_csv(output_dir / "budget_averaged.csv", index=False)

    sec_metrics = (
        "macro_class_recall",
        "seen_accuracy",
        "unseen_accuracy",
        "changed_class_recall",
        "unchanged_4_recall",
        "pred_changed_share",
        "affected_accuracy",
        "unaffected_accuracy",
        "affected_loss",
        "unaffected_loss",
        "affected_pred_new_true",
        "affected_pred_old_source",
        "affected_pred_other3",
    )
    sec_rows = []
    for metric in sec_metrics:
        if _has_metric_values(scored, metric):
            sec_rows.extend(analyse_contrasts(scored, metric))
    if sec_rows:
        pd.DataFrame(sec_rows).to_csv(output_dir / "secondary_metric_contrasts_by_budget.csv", index=False)

    ctrl_df = shifted_minus_control_contrasts(scored)
    if not ctrl_df.empty:
        ctrl_df.to_csv(output_dir / "shifted_minus_control_summary.csv", index=False)

    if f0_csv is not None and f0_csv.exists():
        f0 = pd.read_csv(f0_csv).rename(columns={"exposure_k": "exposure"})
        f0["evaluated_condition"] = f0["evaluated_condition"].map(canonical_condition)
        f0_cols = [c for c in ("target_accuracy", "target_loss", "macro_class_recall") if c in f0.columns]
        merged = scored[scored["method"] != FULL_POOL].merge(
            f0[["trial", "exposure", "evaluated_condition", *f0_cols]],
            on=["trial", "exposure", "evaluated_condition"],
            suffixes=("", "_f0"),
            how="left",
        )
        for col in f0_cols:
            merged[f"{col}_vs_f0"] = merged[col] - merged[f"{col}_f0"]
        merged["fraction"] = merged["budget"] / merged["pool_size"]
        windows = budget_window_masks(merged["fraction"])
        vs_rows = []
        for scope_name, smask in (("all_selectors_mean", pd.Series(True, index=merged.index)), ("random_only", merged["method"] == "random")):
            part_s = merged[smask]
            for wname in ("below_full_pool", "at_most_20pct"):
                part = part_s[windows[wname].loc[part_s.index]]
                for (cond, _exp, reg, arm), grp in part.groupby(["evaluated_condition", "exposure", "regime", "arm"]):
                    seed_m = grp.groupby("trial")[[f"{c}" for c in f0_cols] + [f"{c}_vs_f0" for c in f0_cols]].mean()
                    for col in f0_cols:
                        if seed_m[col].notna().any():
                            vs_rows.append(
                                {
                                    "scope": scope_name,
                                    "window": wname,
                                    "evaluated_condition": cond,
                                    "exposure": int(grp["exposure"].iloc[0]),
                                    "regime": reg,
                                    "arm": arm,
                                    "metric": col,
                                    **{f"level_{k}": v for k, v in student_t_interval(seed_m[col]).items()},
                                    **{f"vs_f0_{k}": v for k, v in student_t_interval(seed_m[f"{col}_vs_f0"]).items()},
                                }
                            )
        pd.DataFrame(vs_rows).to_csv(output_dir / "vs_f0_summary.csv", index=False)

    print(f"Wrote official-test status and contrast tables to {output_dir}")


def compute_batch_composition_and_swap_coverage(
    runs_roots: list[Path],
    data_dir: Path | None,
    output_dir: Path,
    *,
    device: str = "cpu",
) -> None:
    """Compute batch composition, f_0 batch errors, and `posterior_swap` conflict/coverage diagnostics."""
    train_parquet = find_parquet("train-00000-of-00001.parquet", data_dir)
    configure_determinism(device)
    if device == "cpu":
        torch.set_num_threads(4)
    packages = discover_packages(runs_roots)
    fine_tbl = pq.read_table(train_parquet, columns=["coarse_label", "fine_label"])
    coarse_all = fine_tbl["coarse_label"].to_numpy()
    fine_all = fine_tbl["fine_label"].to_numpy()

    acquired_by_ckpt: dict[Path, list[np.ndarray]] = defaultdict(list)
    pkg_records = []
    for pkg in packages:
        pkg_dir = Path(pkg["package_dir"])
        meta = read_json_dict(pkg_dir / "metadata.json")
        ckpt = resolve_repo_path(meta["checkpoint_path"], ROOT)
        variant = f"k{pkg['exposure']}"
        src_manifest = ROOT / "results/splits" / variant / f"trial_{pkg['trial']}" / "split_ids.npz"
        upd_manifest = src_manifest.with_name("update_development_main_pool_ids.npz")
        pool_ids, _ = load_pool_ids(meta["condition"], src_manifest, upd_manifest)
        with np.load(src_manifest) as sp:
            source_ids = sp["source_train"]
            baseline_src = sp["zero_exposure_source_train"] if pkg["exposure"] else source_ids
            dev_seen = sp["target_development_seen"]

        cells = []
        for method in (*METHODS, FULL_POOL):
            for budget in budgets_for_pool(len(pool_ids)):
                sel_path = pkg_dir / method / f"acquired_{budget:04}" / "selection.json"
                if sel_path.exists():
                    sel = read_json_dict(sel_path)
                    ids = np.asarray(sel["selected_ids"], dtype=np.int64)
                    cells.append((method, budget, sel, ids))
                    acquired_by_ckpt[ckpt].append(ids)
        if canonical_condition(meta["condition"]) == "posterior_swap":
            acquired_by_ckpt[ckpt].append(pool_ids)
        pkg_records.append((pkg, meta, ckpt, source_ids, baseline_src, dev_seen, pool_ids, cells))

    feat_cache = {}
    for ckpt, id_lists in acquired_by_ckpt.items():
        ids = np.unique(np.concatenate(id_lists))
        feats = extract_features(train_parquet, ids, ckpt, device)
        preds = CLASSES[get_probabilities(feats, ckpt).argmax(axis=1)]
        feat_cache[ckpt] = (ids, feats, preds)

    comp_rows, cov_rows = [], []
    for pkg, meta, ckpt, source_ids, baseline_src, dev_seen, pool_ids, cells in pkg_records:
        condition = canonical_condition(meta["condition"])
        trial = int(meta["trial"])
        bought = np.unique(np.concatenate([c[3] for c in cells]))
        oracle = LabelOracle(train_parquet, "coarse_label", pool_ids, len(bought), source_ids, [], posterior_swap=(condition == "posterior_swap"))
        coarse = oracle.release(bought, "purchased")
        seen_types = np.unique(fine_all[baseline_src])
        unseen = ~np.isin(fine_all[bought], seen_types)
        f_ids, feats, f0_preds = feat_cache[ckpt]
        wrong = f0_preds[np.searchsorted(f_ids, bought)] != coarse

        for method, budget, _, ids in cells:
            pos = np.searchsorted(bought, ids)
            counts = [int((coarse[pos] == c).sum()) for c in CLASSES]
            new, err = unseen[pos], wrong[pos]
            comp_rows.append(
                {
                    "trial": trial,
                    "condition": condition,
                    "exposure": pkg["exposure"],
                    "method": method,
                    "budget": budget,
                    "pool_size": len(pool_ids),
                    "budget_fraction": budget / len(pool_ids),
                    "selected_ids_sha256": selected_ids_hash(ids),
                    "seen_share": float((~new).mean()),
                    "unseen_share": float(new.mean()),
                    "f0_error": float(err.mean()),
                    "f0_seen_error": float(err[~new].mean()) if (~new).any() else np.nan,
                    "f0_unseen_error": float(err[new].mean()) if new.any() else np.nan,
                    "class_coverage": int(np.count_nonzero(counts)),
                    **{f"class_{c}_share": n / budget for c, n in zip(CLASSES, counts, strict=True)},
                }
            )

        if condition == "posterior_swap":
            pool_ids_sorted = np.sort(pool_ids)
            pool_feats = feats[np.searchsorted(f_ids, pool_ids_sorted)]
            pool_norm = pool_feats / np.maximum(np.linalg.norm(pool_feats, axis=1, keepdims=True), 1e-12)
            pool_preds = f0_preds[np.searchsorted(f_ids, pool_ids_sorted)]
            seen_fine = np.unique(fine_all[dev_seen])
            ex = {c: int(seen_fine[np.isin(seen_fine, np.unique(fine_all[dev_seen[coarse_all[dev_seen] == c]]))].min()) for c in (1, 15)}
            pool_is_ex1, pool_is_ex15 = fine_all[pool_ids_sorted] == ex[1], fine_all[pool_ids_sorted] == ex[15]
            pool_is_aff = pool_is_ex1 | pool_is_ex15
            pool_orig = coarse_all[pool_ids_sorted]
            pool_swap = np.where(pool_is_ex1, 15, np.where(pool_is_ex15, 1, pool_orig))
            pool_corr_orig = pool_preds == pool_orig
            pool_pred_swap = pool_preds == pool_swap

            for method, budget, _, ids in cells:
                if method == FULL_POOL:
                    continue
                pos = np.searchsorted(pool_ids_sorted, ids)
                s_ex1, s_ex15, s_aff, s_corr, s_opp = (
                    pool_is_ex1[pos],
                    pool_is_ex15[pos],
                    pool_is_aff[pos],
                    pool_corr_orig[pos],
                    pool_pred_swap[pos],
                )
                aff_clean = float((s_aff & s_corr).sum() / budget)
                aff_opp = float((s_aff & s_opp).sum() / budget)
                cov_rows.append(
                    {
                        "trial": trial,
                        "method": method,
                        "budget": budget,
                        "aff_share": float(s_aff.mean()),
                        "aff_clean_share": aff_clean,
                        "aff_ambig_opp_share": aff_opp,
                        "swap_induced_err": aff_clean - aff_opp,
                        "cov_1nn_dist_all": 0.5
                        * (
                            _mean_1nn_cosine_distance(pool_norm, pool_is_ex1, pos[s_ex1])
                            + _mean_1nn_cosine_distance(pool_norm, pool_is_ex15, pos[s_ex15])
                        ),
                        "cov_1nn_dist_clean": 0.5
                        * (
                            _mean_1nn_cosine_distance(pool_norm, pool_is_ex1, pos[s_ex1 & s_corr])
                            + _mean_1nn_cosine_distance(pool_norm, pool_is_ex15, pos[s_ex15 & s_corr])
                        ),
                    }
                )

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(comp_rows).to_csv(output_dir / "selection_composition_by_batch.csv", index=False)
    if cov_rows:
        pd.DataFrame(cov_rows).to_csv(output_dir / "posterior_swap_coverage_diagnostics.csv", index=False)
    print(f"Wrote {len(comp_rows)} batch composition rows and {len(cov_rows)} swap coverage rows to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["score", "contrasts", "composition", "all"], required=True)
    parser.add_argument("--runs-root", nargs="+", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--scores", nargs="*", type=Path, default=[])
    parser.add_argument("--f0-csv", type=Path, default=None)
    parser.add_argument("--trials", nargs="+", type=int, default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    scores_paths = list(args.scores)
    if args.mode in ("score", "all"):
        scores_out = args.output_dir / "official_test_scores.csv"
        score_all_packages(args.runs_root, args.data_dir, scores_out)
        if not scores_paths:
            scores_paths = [scores_out]
    if args.mode in ("contrasts", "all"):
        analyze_contrasts_and_exposure(
            args.runs_root,
            scores_paths,
            args.output_dir,
            trials=set(args.trials) if args.trials else None,
            f0_csv=args.f0_csv,
        )
    if args.mode in ("composition", "all"):
        compute_batch_composition_and_swap_coverage(
            args.runs_root,
            args.data_dir,
            args.output_dir,
            device=resolve_device(args.device),
        )


if __name__ == "__main__":
    main()
