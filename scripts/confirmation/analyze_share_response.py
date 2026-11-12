#!/usr/bin/env python3
"""Audit D-33 packages label-blind, then analyse scores after the owner releases scoring."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.confirmation.analyze_confirmation import (
    AO, SPA, logits_sha256, run_directory, run_status, student_t_interval,
)
from scripts.confirmation.run_share_sweep import (
    ARMS, FIXED_SHARE_ARMS, INPUT_KEYS, PROTOCOL, SCORER, FROZEN_SCORER, read_json,
    selected_ids_hash, sha256, verify_inputs,
)

RUNS = [(SPA, arm) for arm in ARMS] + [(AO, "equal")]
KEY = ["trial", "method", "budget", "regime", "arm"]


def audit_job(job, package, frozen, smoke=False, attest=False):
    """Check GPU, recipe, expected cells, weight identities and committed logits."""
    meta = read_json(package / "metadata.json")
    checks = [meta["trial"] == job["trial"], meta["condition"] == job["condition"],
              meta["device_identity"]["gpu_uuid"] == job["gpu_uuid"],
              meta["code_tree_sha256"] == frozen["code_tree_sha256"],
              meta["precision"] == "FP32", meta["deterministic_algorithms"] is True,
              meta["cpu_threads"] == 4, meta["tf32"] is False, meta["training_config"]["cudnn_benchmark"] is False,
              meta["training_config"]["cublas_workspace_config"] == ":4096:8",
              meta["rate"] == .0003, meta["milestones"] == [64, 128, 256, 512]]
    if not all(checks) or any(meta[k] != job["hashes"][k] for k in INPUT_KEYS):
        raise ValueError(f"package provenance mismatch: {package}")
    rows, expected_complete, checkpoint_records = [], set(), {}
    receipt = package / "checkpoint_audit.json"
    attested = read_json(receipt) if receipt.exists() and not attest else None
    for cell in job["cells"][:1] if smoke else job["cells"]:
        method, budget = cell["method"], cell["budget"]
        folder = package / method / f"acquired_{budget:04}"
        if (folder / "selection.json").exists():
            selection = read_json(folder / "selection.json")
            if selected_ids_hash(selection["selected_ids"]) != cell["sha256"]:
                raise ValueError(f"selection differs: {folder}")
            access = read_json(folder / "label_access.json")
            if access["source"] != 2000 or access["purchased"] != budget:
                raise ValueError(f"label access differs: {folder}")
        beta = budget / (2000 + budget)
        for regime, arm in RUNS:
            directory = run_directory(package, method, budget, regime, arm)
            status = run_status(directory)
            row = dict(trial=job["trial"], condition=job["condition"], method=method, budget=budget,
                       pool_size=job["pool_size"], regime=regime, arm=arm, beta=beta, status=status)
            if status == "completed":
                expected_complete.add(directory / "complete.json")
                info = read_json(directory / "complete.json")
                provenance = info["provenance"]
                logit_hash = logits_sha256(directory)
                source_names = {"parquet_sha256": "train_parquet_sha256",
                                "checkpoint_sha256": "source_checkpoint_sha256"}
                if (provenance["selected_ids_sha256"] != cell["sha256"]
                        or provenance["code_tree_sha256"] != frozen["code_tree_sha256"]
                        or provenance["device_identity"] != meta["device_identity"]
                        or any(provenance[source_names.get(k, k)] != job["hashes"][k] for k in INPUT_KEYS)
                        or any(info[k] != row[k] for k in KEY)
                        or not (folder / "selection.json").is_file()
                        or info["inference_guard_max_abs_diff"] != 0
                        or logit_hash is None or logit_hash != info["test_inventory_logits_sha256"]):
                    raise ValueError(f"trajectory provenance mismatch: {directory}")
                with np.load(directory / "test_inventory_logits_step_0512.npz") as saved:
                    with np.load(ROOT / job["source_manifest"]) as manifest:
                        if (not np.array_equal(saved["image_ids"], manifest["test_inventory"])
                                or saved["logits"].shape != (len(saved["image_ids"]), 5)
                                or not np.isfinite(saved["logits"]).all()):
                            raise ValueError(f"test inventory or logits differ: {directory}")
                evaluations = [json.loads(line) for line in (directory / "evaluations.jsonl").read_text().splitlines()]
                if [item["step"] for item in evaluations] != [0, 64, 128, 256, 512]:
                    raise ValueError(f"incorrect evaluation steps: {directory}")
                if sum(1 for _ in (directory / "steps.jsonl").open()) != 512:
                    raise ValueError(f"incorrect optimizer step count: {directory}")
                checkpoint = directory / "final_model_step_0512.pt"
                checkpoint_hash = info["final_checkpoint_sha256"]
                receipt_key = str(directory.relative_to(package))
                checkpoint_records[receipt_key] = dict(complete=sha256(directory / "complete.json"),
                                                       checkpoint=checkpoint_hash)
                if checkpoint.exists():
                    if sha256(checkpoint) != checkpoint_hash:
                        raise ValueError(f"checkpoint differs: {directory}")
                elif (attest or attested is None
                      or attested["trajectories"].get(receipt_key) != checkpoint_records[receipt_key]):
                    raise ValueError(f"missing checkpoint verification: {directory}")
                alpha = info["full_update"]["acquired_share"]
                expected = 1.0 if regime == AO else FIXED_SHARE_ARMS.get(arm, beta if arm == "equal" else None)
                if expected is not None and not np.isclose(alpha, expected, rtol=0, atol=1e-7):
                    raise ValueError(f"incorrect acquired share: {directory}")
                row.update(alpha=alpha, logits_sha256=logit_hash,
                           ess_share=info["full_update"]["ess_share"],
                           heldout_accuracy=evaluations[-1]["target_accuracy"])
            rows.append(row)
        mis, split = rows[-3], rows[-2]
        if mis["status"] == split["status"] == "completed" and abs(mis["alpha"] - split["alpha"]) > 1e-7:
            raise ValueError(f"MIS and MIS split have different acquired shares: {folder}")
    if set(package.rglob("complete.json")) != expected_complete:
        raise ValueError(f"unexpected completed trajectories in {package}")
    if attest:
        if any(row["status"] == "incomplete" for row in rows):
            raise ValueError(f"cannot attest incomplete package {package}")
        from scripts.confirmation.run_share_sweep import write_json_atomic
        write_json_atomic(receipt, dict(code_tree_sha256=frozen["code_tree_sha256"],
                                       trajectories=checkpoint_records))
    elif attested is not None and (attested["code_tree_sha256"] != frozen["code_tree_sha256"]
                                  or attested["trajectories"] != checkpoint_records):
        raise ValueError(f"checkpoint audit differs from package: {package}")
    return pd.DataFrame(rows)


def summarize(scored, origin):
    """Summarize all grid points and paired contrasts, plus exploratory hindsight."""
    summary, gaps = [], []
    grid = ["equal", *FIXED_SHARE_ARMS]
    for keys, frame in scored.groupby(["condition", "method", "budget"]):
        condition, method, budget = keys
        group = dict(condition=condition, method=method, budget=budget)
        n_failed = int((frame.status == "failed").sum())
        n_incomplete = int((frame.status == "incomplete").sum())
        for metric in ("target_accuracy", "target_loss"):
            values = frame.pivot(index="trial", columns=["regime", "arm"], values=metric)
            alpha = frame.pivot(index="trial", columns=["regime", "arm"], values="alpha")
            base = dict(**group, metric=metric, n_failed=n_failed, n_incomplete=n_incomplete)
            for regime, arm in RUNS:
                s = values[regime, arm]
                summary.append(dict(**base, regime=regime, contrast=arm, reference="",
                                    alpha=alpha[regime, arm].mean(), **student_t_interval(s)))
                if regime == SPA and arm != "equal":
                    summary.append(dict(**base, regime=regime, contrast=arm, reference="equal",
                                        **student_t_interval(s - values[SPA, "equal"])))
            summary.append(dict(**base, regime=SPA, contrast="mis", reference="mis_split",
                                **student_t_interval(values[SPA, "mis"] - values[SPA, "mis_split"])))
            common = values[SPA][["equal", "mis", "mis_split"]].dropna()
            total = student_t_interval(common.mis - common.equal)
            ratio = (float((common.mis_split-common.equal).mean() / total["mean"])
                     if total["ci_low"] is not None and total["ci_low"] * total["ci_high"] > 0 else None)
            summary.append(dict(**base, regime=SPA, contrast="path_specific_ratio", reference="mis_minus_equal",
                                mean=ratio, n_pairs=len(common)))
        accuracy = frame.pivot(index="trial", columns=["regime", "arm"], values="target_accuracy")
        complete_grid = accuracy[SPA][grid].dropna()
        if complete_grid.empty:
            continue
        means = complete_grid.mean()
        for best in means.index[np.isclose(means, means.max(), atol=1e-12, rtol=0)]:
            best_alpha = float(alpha.loc[complete_grid.index, (SPA, best)].mean())
            for trial in complete_grid.index:
                historical = origin[(trial, condition, method, budget)]
                gaps.append(dict(**group, trial=trial, best_grid_arm=best, best_grid_alpha=best_alpha,
                                 best_grid_mean_accuracy=means[best], n_grid_pairs=len(complete_grid),
                                 alpha_mis=alpha.loc[trial, (SPA, "mis")], alpha_iw=historical,
                                 best_minus_mis=best_alpha-alpha.loc[trial, (SPA, "mis")],
                                 best_minus_iw=best_alpha-historical))
    return pd.DataFrame(summary), pd.DataFrame(gaps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("packages", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--attest-local", action="store_true",
                        help="hash all on-disk checkpoints in packages on this host")
    parser.add_argument("--job", action="append", help="restrict label-blind audit to a package")
    parser.add_argument("--score", type=Path, metavar="OUTPUT_DIR",
                        help="official sweep scoring after separate owner approval")
    args = parser.parse_args()
    if (args.smoke or args.job or args.attest_local) and args.score:
        parser.error("smoke validation is label-blind")
    frozen = read_json(args.inventory)
    for path, digest in ((SCORER, FROZEN_SCORER), (PROTOCOL, frozen["protocol_sha256"]),
                         (Path(__file__), frozen["analysis_sha256"])):
        if sha256(ROOT / path) != digest:
            raise ValueError(f"frozen file differs: {path}")
    jobs = [j for j in frozen["jobs"]
            if (not args.smoke or j["id"] == frozen["smoke_job"])
            and (not args.job or j["id"] in args.job)]
    if args.attest_local and not args.job:
        jobs = [j for j in jobs if (args.packages / j["id"]).is_dir()]
    if not jobs or (args.job and set(args.job) != {j["id"] for j in jobs}):
        raise ValueError("no matching packages for audit")
    rows, cache = [], {}
    for job in jobs:
        verify_inputs(job, args.data, cache)
        rows.append(audit_job(job, args.packages / job["id"], frozen, args.smoke, args.attest_local))
    runs = pd.concat(rows, ignore_index=True)
    print(runs.status.value_counts().to_dict())
    if args.smoke:
        if len(runs) != 8 or not (runs.status == "completed").all():
            raise ValueError("smoke must contain all eight completed arms")
        equal = runs[(runs.regime == SPA) & (runs.arm == "equal")].iloc[0]
        job = jobs[0]
        origin_dir = run_directory(ROOT / job["origin_package"], equal.method, int(equal.budget), SPA, "equal")
        original = read_json(origin_dir / "complete.json")
        original_accuracy = json.loads((origin_dir / "evaluations.jsonl").read_text().splitlines()[-1])["target_accuracy"]
        hash_equal = equal.logits_sha256 == original["test_inventory_logits_sha256"]
        print(f"Equal held-out accuracy: sweep {equal.heldout_accuracy:.8f}, "
              f"original {original_accuracy:.8f} ({job['origin_device']}); blind logit hash equal: {hash_equal}")
        if original["provenance"]["device_identity"] == read_json(
                args.packages / job["id"] / "metadata.json")["device_identity"] and not hash_equal:
            raise ValueError("same-GPU Equal replay differs from original logits")
        print(runs[["regime", "arm", "alpha"]].to_string(index=False))
    if args.score:
        if (runs.status == "incomplete").any():
            raise ValueError("incomplete sweep; retain the guaranteed thesis analysis")
        from scripts.confirmation.score_official_test import score_package_directory
        args.score.mkdir(parents=True, exist_ok=False)
        all_scores, origin = [], {}
        for job in jobs:
            scores = score_package_directory(args.packages / job["id"], args.data / "train-00000-of-00001.parquet",
                                   args.data / "test-00000-of-00001.parquet", ROOT / job["source_manifest"],
                                   target_conditions=[job["condition"]])
            all_scores.extend(scores)
            for cell in job["cells"]:
                path = run_directory(ROOT / job["origin_package"], cell["method"], cell["budget"], SPA, "iw")
                origin[job["trial"], job["condition"], cell["method"], cell["budget"]] = (
                    read_json(path / "complete.json")["full_update"]["acquired_share"])
        scores = pd.DataFrame(all_scores).rename(columns={"evaluated_condition": "condition"})
        score_keys = KEY + ["condition", "logits_sha256"]
        runs = runs.merge(scores[score_keys + ["target_accuracy", "target_loss"]], on=score_keys,
                          how="left", validate="one_to_one")
        if runs.target_accuracy.notna().sum() != (runs.status == "completed").sum():
            raise ValueError("scorer rows do not match completed runs")
        summary, gaps = summarize(runs, origin)
        scores.to_csv(args.score / "scores.csv", index=False)
        runs.to_csv(args.score / "runs.csv", index=False)
        summary.to_csv(args.score / "paired_summary.csv", index=False)
        gaps.to_csv(args.score / "exploratory_hindsight_gaps.csv", index=False)
        (args.score / "hashes.json").write_text(json.dumps(
            {"inventory": sha256(args.inventory), "analysis": sha256(Path(__file__)),
             **{p.name: sha256(p) for p in args.score.glob("*.csv")}}, indent=2) + "\n")


if __name__ == "__main__":
    main()
