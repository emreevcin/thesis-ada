"""Experiment 2 (D-33): Fixed acquired-share sweep, weight/step audit, and scoring."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.audit import (
    audit_trajectory,
    budgets_for_pool,
    logits_sha256,
    run_directory,
    run_status,
)
from src.data import (
    AO,
    ROOT,
    SPA,
    canonical_condition,
    find_parquet,
    load_parquet_labels,
    load_pool_ids,
    read_json_dict,
    read_json_list,
    resolve_repo_path,
    selected_ids_hash,
    sha256,
    trial_paths,
    write_json_atomic,
)
from src.evaluate import (
    score_package_directory,
    student_t_interval,
)
from src.runner import (
    PackageLocked,
    code_tree_sha256,
    run_unified_package,
)
from src.train import (
    FROZEN_LR,
    StopRequested,
    configure_determinism,
    install_stop_signal_handlers,
    load_checkpoint,
    paired_batches,
    resolve_device,
)
from src.weights import FIXED_SHARE_ARMS

SEEDS = tuple(range(76960, 76965))
CONDITIONS = ("input_rho_0", "input_rho_1", "posterior_swap", "input_class_dependent", "label_common_10")
METHODS = ("random", "uherding_pool_bw")
FRACTIONS = (0.01, 0.05, 0.10, 0.20, 0.60)
ARMS = ("equal", *FIXED_SHARE_ARMS, "mis", "mis_split")
RUNS = [(SPA, arm) for arm in ARMS] + [(AO, "equal")]
KEY = ["trial", "method", "budget", "regime", "arm"]
INPUT_KEYS = (
    "parquet_sha256",
    "test_parquet_sha256",
    "source_manifest_sha256",
    "update_manifest_sha256",
    "checkpoint_sha256",
    "source_config_sha256",
)


def _input_paths(job: dict, data_dir: Path) -> dict[str, Path]:
    return dict(
        zip(
            INPUT_KEYS,
            (
                data_dir / "train-00000-of-00001.parquet",
                data_dir / "test-00000-of-00001.parquet",
                resolve_repo_path(job["source_manifest"], ROOT),
                resolve_repo_path(job["update_manifest"], ROOT),
                resolve_repo_path(job["checkpoint"], ROOT),
                resolve_repo_path(job["checkpoint"], ROOT).parent / "config.json",
            ),
            strict=True,
        )
    )


def verify_inputs(job: dict, data_dir: Path, cache: dict) -> None:
    """Verify input data, manifests, and checkpoint SHA-256 hashes against recorded job hashes."""
    for key, path in _input_paths(job, data_dir).items():
        if path not in cache:
            cache[path] = sha256(path)
        if job.get("hashes", {}).get(key) and cache[path] != job["hashes"][key]:
            raise ValueError(f"{key} mismatch: {path}")
    checkpoint = resolve_repo_path(job["checkpoint"], ROOT)
    dev_ids = checkpoint.parent / "development_ids.npz"
    if dev_ids.exists():
        with np.load(dev_ids) as cfg, np.load(resolve_repo_path(job["source_manifest"], ROOT)) as manifest:
            if not np.array_equal(cfg["source"], manifest["source_train"]):
                raise ValueError(f"checkpoint source IDs differ: {checkpoint}")


def _read_saved_cell(package: Path, meta: dict, method: str, budget: int, pool_ids: np.ndarray, *, check_origin_arms: bool) -> dict:
    folder = Path(package) / method / f"acquired_{budget:04}"
    record = read_json_dict(folder / "selection.json")
    ids = record["selected_ids"]
    digest = selected_ids_hash(ids)
    keys = {"trial": meta["trial"], "condition": meta["condition"], "method": method, "budget": budget, "pool_size": len(pool_ids)}
    if any(record[k] != v for k, v in keys.items()):
        raise ValueError(f"selection metadata does not match its cell: {folder}")
    if any(type(i) is not int for i in ids) or len(ids) != budget or len(set(ids)) != budget or not set(ids) <= set(pool_ids):
        raise ValueError(f"invalid IDs in {folder}")
    if check_origin_arms:
        for regime, arm in ((SPA, "equal"), (SPA, "mis"), (SPA, "mis_split"), (AO, "equal")):
            complete = read_json_dict(folder / regime / f"{arm}_lr_0.0003" / "complete.json")
            if complete["provenance"]["selected_ids_sha256"] != digest:
                raise ValueError(f"selected IDs disagree with original {regime}/{arm}: {folder}")
    return {"method": method, "budget": budget, "ids": ids, "sha256": digest}


def prepare(data_dir: Path, scoring_plan: Path) -> list[dict]:
    """Verify primary confirmation packages and build frozen D-33 sweep job definitions."""
    packages, cache, checkpoints = {}, {}, set()
    for record in read_json_list(scoring_plan):
        if not record["job"].startswith(("s1_", "s2_")):
            continue
        package = resolve_repo_path(record["package"], ROOT)
        meta = read_json_dict(package / "metadata.json")
        trial, condition = meta["trial"], canonical_condition(meta["condition"])
        if condition not in CONDITIONS or trial not in SEEDS:
            continue
        if (trial, condition) in packages:
            raise ValueError(f"duplicate package for {(trial, condition)}")
        source_manifest = resolve_repo_path(record["split_manifest"], ROOT)
        ckpt = resolve_repo_path(meta["checkpoint_path"], ROOT)
        job = {
            "id": record["job"],
            "trial": trial,
            "condition": condition,
            "origin_device": record["device"],
            "origin_package": record["package"],
            "source_manifest": str(source_manifest.relative_to(ROOT)) if source_manifest.is_relative_to(ROOT) else str(source_manifest),
            "update_manifest": str(source_manifest.with_name("update_development_main_pool_ids.npz").relative_to(ROOT))
            if source_manifest.is_relative_to(ROOT)
            else str(source_manifest.with_name("update_development_main_pool_ids.npz")),
            "checkpoint": str(ckpt.relative_to(ROOT)) if ckpt.is_relative_to(ROOT) else str(ckpt),
            "hashes": {key: meta[key] for key in INPUT_KEYS},
        }
        verify_inputs(job, data_dir, cache)
        if ckpt not in checkpoints:
            head = load_checkpoint(ckpt, "cpu").fc
            if not isinstance(head, torch.nn.Linear) or head.out_features != 5:
                raise ValueError(f"expected five output classes: {ckpt}")
            checkpoints.add(ckpt)
        pool_ids, _ = load_pool_ids(condition, source_manifest, source_manifest.with_name("update_development_main_pool_ids.npz"))
        job["pool_size"] = len(pool_ids)
        job["cells"] = [
            _read_saved_cell(package, meta, method, budget, pool_ids, check_origin_arms=True)
            for method in METHODS
            for budget in budgets_for_pool(len(pool_ids), FRACTIONS)
        ]
        packages[(trial, condition)] = job
    if packages.keys() != {(trial, condition) for trial in SEEDS for condition in CONDITIONS}:
        raise ValueError("primary confirmation packages do not cover the fixed-share sweep")
    return list(packages.values())


def _discover_local_jobs(packages_dir: Path, trials: list[int], conditions: list[str], origin_root: Path | None) -> list[dict]:
    """Build job definitions from fresh `trial_{trial}_{condition}` folders without an `inventory.json`."""
    jobs = []
    for trial in trials:
        src_m, upd_m, ckpt = trial_paths(trial, "k0", root=ROOT)
        for cond in conditions:
            pkg = packages_dir / f"trial_{trial}_{cond}"
            if not (pkg / "metadata.json").is_file():
                continue
            meta = read_json_dict(pkg / "metadata.json")
            pool_ids, _ = load_pool_ids(cond, src_m, upd_m)
            origin_pkg = origin_root / f"trial_{trial}_{cond}" if origin_root is not None else None
            jobs.append(
                {
                    "id": pkg.name,
                    "trial": int(meta["trial"]),
                    "condition": canonical_condition(meta["condition"]),
                    "origin_package": str(origin_pkg) if origin_pkg is not None and origin_pkg.is_dir() else None,
                    "source_manifest": str(src_m),
                    "update_manifest": str(upd_m),
                    "checkpoint": str(ckpt),
                    "hashes": {key: meta[key] for key in INPUT_KEYS if key in meta},
                    "pool_size": len(pool_ids),
                    "cells": [
                        _read_saved_cell(pkg, meta, method, budget, pool_ids, check_origin_arms=False)
                        for method in METHODS
                        for budget in budgets_for_pool(len(pool_ids), FRACTIONS)
                    ],
                }
            )
    if not jobs:
        raise FileNotFoundError(f"No trial_* packages found under {packages_dir}")
    return jobs


def audit_job(job: dict, package: Path) -> pd.DataFrame:
    """Audit provenance, weights, paired RNG draws, checkpoints/receipts, and committed logits."""
    meta = read_json_dict(package / "metadata.json")
    checks = [
        meta["trial"] == job["trial"],
        canonical_condition(meta["condition"]) == job["condition"],
        meta["precision"] == "FP32",
        meta["deterministic_algorithms"] is True,
        meta["tf32"] is False,
        meta["training_config"]["cudnn_benchmark"] is False,
        meta["training_config"]["cublas_workspace_config"] == ":4096:8",
        np.isclose(meta["rate"], FROZEN_LR),
        meta["milestones"] == [64, 128, 256, 512],
    ]
    if not all(checks) or any(meta[k] != job["hashes"][k] for k in INPUT_KEYS if k in job.get("hashes", {})):
        raise ValueError(f"package provenance mismatch: {package}")

    with np.load(resolve_repo_path(job["source_manifest"], ROOT)) as manifest:
        source_ids = manifest["source_train"]

    receipt_path = package / "checkpoint_audit.json"
    attested = read_json_dict(receipt_path) if receipt_path.is_file() else None
    rows, expected_complete, draw_cache = [], set(), {}
    for cell in job["cells"]:
        method, budget = cell["method"], cell["budget"]
        folder = package / method / f"acquired_{budget:04}"
        selection = read_json_dict(folder / "selection.json")
        if selected_ids_hash(selection["selected_ids"]) != cell["sha256"]:
            raise ValueError(f"selection differs: {folder}")
        access = read_json_dict(folder / "label_access.json")
        if access["source"] != len(source_ids) or access["purchased"] != budget:
            raise ValueError(f"label access differs: {folder}")
        ledger = pd.read_csv(folder / "weight_ledger.csv")
        acquired = ledger.group.to_numpy() == "acquired"
        if not np.array_equal(ledger.image_id[~acquired], source_ids) or selected_ids_hash(ledger.image_id[acquired]) != cell["sha256"]:
            raise ValueError(f"ledger rows disagree with source manifest or selection: {folder}")

        draw_seed = job["trial"] + 95000
        if (len(acquired), draw_seed) not in draw_cache:
            draw_cache[(len(acquired), draw_seed)] = paired_batches(len(acquired), draw_seed)
        if (budget, draw_seed) not in draw_cache:
            draw_cache[(budget, draw_seed)] = paired_batches(budget, draw_seed)

        beta = budget / (len(source_ids) + budget)
        for regime, arm in RUNS:
            directory = run_directory(package, method, budget, regime, arm)
            status = run_status(directory)
            row = {
                "trial": job["trial"],
                "condition": job["condition"],
                "method": method,
                "budget": budget,
                "pool_size": job["pool_size"],
                "regime": regime,
                "arm": arm,
                "beta": beta,
                "status": status,
            }
            if status == "completed":
                expected_complete.add(directory / "complete.json")
                info = read_json_dict(directory / "complete.json")
                provenance = info["provenance"]
                logit_hash = logits_sha256(directory)
                source_names = {"parquet_sha256": "train_parquet_sha256", "checkpoint_sha256": "source_checkpoint_sha256"}
                if (
                    provenance["selected_ids_sha256"] != cell["sha256"]
                    or any(provenance[source_names.get(k, k)] != job["hashes"][k] for k in INPUT_KEYS if k in job.get("hashes", {}))
                    or info["inference_guard_max_abs_diff"] != 0
                    or logit_hash is None
                    or logit_hash != info["test_inventory_logits_sha256"]
                ):
                    raise ValueError(f"trajectory provenance mismatch: {directory}")
                if regime == AO:
                    w_arr, m_arr, d_arr = np.ones(budget, np.float32), np.ones(budget, bool), draw_cache[(budget, draw_seed)]
                else:
                    w_arr, m_arr, d_arr = ledger[arm].to_numpy(np.float32), acquired, draw_cache[(len(acquired), draw_seed)]
                audit_trajectory(directory, w_arr, m_arr, d_arr, verify_config=True)

                ckpt_file = directory / (info.get("final_checkpoint") or "final_model_step_0512.pt")
                if ckpt_file.exists():
                    if info.get("final_checkpoint_sha256") and sha256(ckpt_file) != info["final_checkpoint_sha256"]:
                        raise ValueError(f"final checkpoint SHA mismatch: {ckpt_file}")
                elif attested is not None:
                    rel_key = str(directory.relative_to(package))
                    expected_rec = {"complete": sha256(directory / "complete.json"), "checkpoint": info["final_checkpoint_sha256"]}
                    if attested.get("trajectories", {}).get(rel_key) != expected_rec:
                        raise ValueError(f"missing/mismatched checkpoint receipt entry: {directory}")

                alpha = info["full_update"]["acquired_share"]
                expected = 1.0 if regime == AO else FIXED_SHARE_ARMS.get(arm, beta if arm == "equal" else None)
                if expected is not None and not np.isclose(alpha, expected, rtol=0, atol=1e-7):
                    raise ValueError(f"incorrect acquired share: {directory}")
                row.update(alpha=alpha, logits_sha256=logit_hash, ess_share=info["full_update"]["ess_share"])
            rows.append(row)

        mis, split = rows[-3], rows[-2]
        if mis["status"] == split["status"] == "completed" and abs(mis["alpha"] - split["alpha"]) > 1e-7:
            raise ValueError(f"MIS and MIS split have different acquired shares: {folder}")

    if set(package.rglob("complete.json")) != expected_complete:
        raise ValueError(f"unexpected completed trajectories in {package}")
    return pd.DataFrame(rows)


def summarize(scored: pd.DataFrame, origin: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize fixed-share grid points, paired contrasts vs Equal / MIS split, and exploratory gaps."""
    summary, gaps = [], []
    grid = ["equal", *FIXED_SHARE_ARMS]
    for (condition, method, budget), frame in scored.groupby(["condition", "method", "budget"]):
        group = {"condition": condition, "method": method, "budget": budget}
        n_failed = int((frame.status == "failed").sum())
        n_incomplete = int((frame.status == "incomplete").sum())
        for metric in ("target_accuracy", "target_loss"):
            values = frame.pivot(index="trial", columns=["regime", "arm"], values=metric)
            alpha = frame.pivot(index="trial", columns=["regime", "arm"], values="alpha")
            base = {**group, "metric": metric, "n_failed": n_failed, "n_incomplete": n_incomplete}
            for regime, arm in RUNS:
                s = values[regime, arm]
                summary.append({**base, "regime": regime, "contrast": arm, "reference": "", "alpha": alpha[regime, arm].mean(), **student_t_interval(s)})
                if regime == SPA and arm != "equal":
                    summary.append({**base, "regime": regime, "contrast": arm, "reference": "equal", **student_t_interval(s - values[SPA, "equal"])})
            summary.append({**base, "regime": SPA, "contrast": "mis", "reference": "mis_split", **student_t_interval(values[SPA, "mis"] - values[SPA, "mis_split"])})
            common = values[SPA][["equal", "mis", "mis_split"]].dropna()
            total = student_t_interval(common.mis - common.equal)
            ratio = (
                float((common.mis_split - common.equal).mean() / total["mean"])
                if total["ci_low"] is not None and total["ci_low"] * total["ci_high"] > 0
                else None
            )
            summary.append({**base, "regime": SPA, "contrast": "path_specific_ratio", "reference": "mis_minus_equal", "mean": ratio, "n_pairs": len(common)})

        accuracy = frame.pivot(index="trial", columns=["regime", "arm"], values="target_accuracy")
        spa_accuracy = accuracy[SPA]
        if not isinstance(spa_accuracy, pd.DataFrame):
            continue
        complete_grid = spa_accuracy[grid].dropna()
        if complete_grid.empty:
            continue
        means = complete_grid.mean(axis=0)
        if not isinstance(means, pd.Series):
            continue
        best_mask = np.isclose(means.to_numpy(dtype=np.float64), float(means.max()), atol=1e-12, rtol=0)
        for best in means.index[best_mask]:
            best_name = str(best)
            best_alpha = float(np.asarray(alpha.loc[complete_grid.index, (SPA, best_name)], dtype=np.float64).mean())
            for trial_key in complete_grid.index:
                trial = int(trial_key)
                historical = float(origin.get((trial, condition, method, budget), np.nan))
                alpha_mis = float(alpha.loc[trial, (SPA, "mis")])  # type: ignore[arg-type]
                gaps.append(
                    {
                        **group,
                        "trial": trial,
                        "best_grid_arm": best_name,
                        "best_grid_alpha": best_alpha,
                        "best_grid_mean_accuracy": float(means[best]),
                        "n_grid_pairs": len(complete_grid),
                        "alpha_mis": alpha_mis,
                        "alpha_iw": historical,
                        "best_minus_mis": best_alpha - alpha_mis,
                        "best_minus_iw": best_alpha - historical if np.isfinite(historical) else np.nan,
                    }
                )
    return pd.DataFrame(summary), pd.DataFrame(gaps)


def run_job(inventory: Path, job_id: str, data_dir: Path, output_root: Path, stop_file: Path | None, device: str, smoke: bool) -> None:
    """Execute one prepared fixed-share sweep job from `inventory.json`."""
    frozen = read_json_dict(inventory)
    job = next(j for j in frozen["jobs"] if j["id"] == job_id)
    verify_inputs(job, data_dir, {})
    install_stop_signal_handlers()
    torch.set_num_threads(4)
    configure_determinism(device)
    cells = job["cells"][:1] if smoke else job["cells"]
    selections = {(c["method"], c["budget"]): c["ids"] for c in cells}
    if any(selected_ids_hash(c["ids"]) != c["sha256"] for c in cells):
        raise ValueError("invalid frozen selection hash")
    paths = _input_paths(job, data_dir)
    run_unified_package(
        train_parquet=paths["parquet_sha256"],
        test_parquet=paths["test_parquet_sha256"],
        source_manifest=paths["source_manifest_sha256"],
        update_manifest=paths["update_manifest_sha256"],
        checkpoint=paths["checkpoint_sha256"],
        output=output_root / job_id,
        trial=job["trial"],
        condition=job["condition"],
        methods=tuple(dict.fromkeys(c["method"] for c in cells)),
        explicit_budgets=sorted({c["budget"] for c in cells}),
        arms=ARMS,
        milestones=(64, 128, 256, 512),
        device=device,
        stop_file=stop_file,
        saved_selections=selections,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["prepare", "run", "audit", "score"], required=True)
    parser.add_argument("--inventory", type=Path, default=None)
    parser.add_argument("--packages", type=Path, default=ROOT / "results/fixed_share/runs")
    parser.add_argument("--origin-root", type=Path, default=None, help="Optional core package root for baseline alpha_iw lookup")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--trials", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    parser.add_argument("--scoring-plan", type=Path, default=None)
    parser.add_argument("--job", default=None)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--stop-file", type=Path, default=None)
    parser.add_argument("--score-out", type=Path, default=ROOT / "results/summary/fixed_share/scoring")
    args = parser.parse_args()

    device = resolve_device(args.device)
    train_parquet = find_parquet("train-00000-of-00001.parquet", args.data_dir)
    test_parquet = find_parquet("test-00000-of-00001.parquet", args.data_dir)
    data_dir = train_parquet.parent

    if args.mode == "prepare":
        if not args.scoring_plan or not args.inventory:
            parser.error("--mode prepare requires --scoring-plan and --inventory")
        jobs = prepare(data_dir, args.scoring_plan)
        payload = {"code_tree_sha256": code_tree_sha256(), "jobs": jobs}
        write_json_atomic(args.inventory, payload)
        print(f"Prepared {len(jobs)} fixed-share packages at {args.inventory}")
        return

    if args.mode == "run" and args.inventory is None:
        install_stop_signal_handlers()
        torch.set_num_threads(4)
        configure_determinism(device)
        for trial in args.trials:
            src_m, upd_m, ckpt = trial_paths(trial, "k0", root=ROOT)
            for cond in args.conditions:
                run_unified_package(
                    train_parquet=train_parquet,
                    test_parquet=test_parquet,
                    source_manifest=src_m,
                    update_manifest=upd_m,
                    checkpoint=ckpt,
                    output=args.packages / f"trial_{trial}_{cond}",
                    trial=trial,
                    condition=cond,
                    budget_fractions=FRACTIONS,
                    methods=METHODS,
                    arms=ARMS,
                    device=device,
                    stop_file=args.stop_file,
                )
        return

    default_inv = ROOT / "results/fixed_share/inventory.json"
    inv_path = args.inventory if args.inventory is not None else (default_inv if args.packages == ROOT / "results/fixed_share/runs" and default_inv.exists() else None)

    if args.mode == "run":
        if inv_path is None:
            parser.error("--mode run with --job requires --inventory")
        frozen = read_json_dict(inv_path)
        job_ids = [args.job] if args.job else [j["id"] for j in frozen["jobs"]]
        for jid in job_ids:
            try:
                run_job(inv_path, jid, data_dir, args.packages, args.stop_file, device, args.smoke)
            except StopRequested as exc:
                raise SystemExit(75) from exc
            except PackageLocked as exc:
                raise SystemExit(76) from exc
        return

    if inv_path is not None:
        frozen = read_json_dict(inv_path)
        jobs = [j for j in frozen["jobs"] if not args.job or j["id"] == args.job]
    else:
        jobs = _discover_local_jobs(args.packages, args.trials, args.conditions, args.origin_root)

    torch.set_num_threads(1)
    rows, cache = [], {}
    for job in jobs:
        verify_inputs(job, data_dir, cache)
        rows.append(audit_job(job, args.packages / job["id"]))
    runs = pd.concat(rows, ignore_index=True)
    print(runs.status.value_counts().to_dict())

    if args.mode == "score":
        if (runs.status == "incomplete").any():
            raise ValueError("incomplete sweep trajectories remain")
        labels = load_parquet_labels(train_parquet, test_parquet)
        all_scores, origin = [], {}
        for job in jobs:
            scores = score_package_directory(
                args.packages / job["id"],
                train_parquet,
                test_parquet,
                resolve_repo_path(job["source_manifest"], ROOT),
                target_conditions=[job["condition"]],
                labels=labels,
            )
            all_scores.extend(scores)
            orig_pkg = resolve_repo_path(job["origin_package"], ROOT) if job.get("origin_package") else None
            if orig_pkg is not None and orig_pkg.is_dir():
                for cell in job["cells"]:
                    iw_path = run_directory(orig_pkg, cell["method"], cell["budget"], SPA, "iw")
                    if (iw_path / "complete.json").is_file():
                        origin[(job["trial"], job["condition"], cell["method"], cell["budget"])] = (
                            read_json_dict(iw_path / "complete.json")["full_update"]["acquired_share"]
                        )
        scores_df = pd.DataFrame(all_scores).rename(columns={"evaluated_condition": "condition"})
        score_keys = [*KEY, "condition", "logits_sha256"]
        runs = runs.merge(scores_df[[*score_keys, "target_accuracy", "target_loss"]], on=score_keys, how="left", validate="one_to_one")
        if runs.target_accuracy.notna().sum() != (runs.status == "completed").sum():
            raise ValueError("scorer rows do not match completed runs")
        summary, gaps = summarize(runs, origin)
        args.score_out.mkdir(parents=True, exist_ok=True)
        scores_df.to_csv(args.score_out / "scores.csv", index=False)
        runs.to_csv(args.score_out / "runs.csv", index=False)
        summary.to_csv(args.score_out / "paired_summary.csv", index=False)
        gaps.to_csv(args.score_out / "exploratory_hindsight_gaps.csv", index=False)
        print(f"Wrote fixed-share summaries to {args.score_out}")


if __name__ == "__main__":
    main()
