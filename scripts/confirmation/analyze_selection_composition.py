"""Describe verified purchased batches and link them to already-scored RQ1 contrasts.

Run from the project root with python -m scripts.confirmation.analyze_selection_composition.
CPU inference uses the union of verified purchased rows for each source checkpoint.
Fine types are defined against the original zero-exposure source for every exposure level.
"""

from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

from scripts.acquisition.run_stage_b import get_probabilities
from scripts.cifar_data_design.generate import THESIS_CLASSES
from scripts.cifar_source_validation.validate_weighted_update import (
    _load_pool_ids, extract_features, sha256, write_json_atomic,
)
from scripts.confirmation.analyze_confirmation import (
    AO, FULL_POOL, METHODS, SPA, budgets_for_pool, canonical_condition,
    evaluated_conditions, run_directory, student_t_interval,
)
from scripts.confirmation.run_share_sweep import read_json, selected_ids_hash
from scripts.confirmation.run_unified_update import configure_determinism, find_parquet
from src.data import LabelOracle

SUMMARY = Path("results/summary/confirmation_repaired")
SCORING = Path("results/confirmation_repaired_scoring")
OUTPUT = Path("results/summary/share_sweep")
SEEDS = tuple(range(76960, 76965))
BLOCKS = ("core", "label_shift")
CLASSES = np.asarray(sorted(THESIS_CLASSES))
KEYS = ["trial", "condition", "exposure", "method", "budget", "pool_size"]
METRICS = ["unseen_share", "seen_share", "f0_error", "f0_seen_error", "f0_unseen_error",
           "class_coverage", *[f"class_{c}_share" for c in CLASSES]]
digest = cache(sha256)


def scoring_plan(block):
    return SUMMARY / f"{block}_official_test" / "scoring_plan.json"


def verify_package(record, parquet):
    """Check checkpoint, config, manifests and training parquet against historical metadata."""
    package = Path(record["package"])
    meta = read_json(package / "metadata.json")
    source_manifest = Path(record["split_manifest"])
    update_manifest = source_manifest.with_name("update_development_main_pool_ids.npz")
    exposure = int(record["job"].split("_k")[-1]) if record["job"].startswith("s3_") else 0
    remote_checkpoint = Path(meta["checkpoint_path"])
    checkpoint = Path(*remote_checkpoint.parts[remote_checkpoint.parts.index("results"):])
    config = checkpoint.parents[1] / "config.json"
    paths = dict(parquet_sha256=parquet, checkpoint_sha256=checkpoint,
                 source_manifest_sha256=source_manifest, update_manifest_sha256=update_manifest,
                 source_config_sha256=config)
    for key, path in paths.items():
        if digest(path) != meta[key]:
            raise ValueError(f"{key} mismatch for {package}: {path}")
    with np.load(source_manifest) as source:
        source_ids = source["source_train"]
        baseline_source_ids = source["zero_exposure_source_train"] if exposure else source_ids
    with np.load(config.with_name("development_ids.npz")) as dev:
        if not np.array_equal(dev["source"], source_ids):
            raise ValueError(f"source rows disagree with checkpoint: {package}")
    pool_ids, _ = _load_pool_ids(meta["condition"], source_manifest, update_manifest)
    rows = np.r_[source_ids, pool_ids]
    if (len(pool_ids) != meta["pool_size"] or len(np.unique(rows)) != len(rows)
            or rows.min() < 0 or rows.max() >= 50000):
        raise ValueError(f"invalid training-parquet IDs: {package}")
    return dict(package=package, meta=meta, checkpoint=checkpoint, source_ids=source_ids,
                baseline_source_ids=baseline_source_ids, pool_ids=pool_ids, exposure=exposure)


def verified_selection(job, method, budget):
    """Verify the selection and its ordered ID hash against any completed Equal update."""
    meta = job["meta"]
    folder = job["package"] / method / f"acquired_{budget:04}"
    selection = read_json(folder / "selection.json")
    ids = selection["selected_ids"]
    keys = dict(trial=meta["trial"], condition=meta["condition"], method=method,
                budget=budget, pool_size=len(job["pool_ids"]))
    if (any(selection[k] != v for k, v in keys.items())
            or any(type(i) is not int for i in ids) or len(ids) != budget
            or len(set(ids)) != budget or not set(ids) <= set(job["pool_ids"])):
        raise ValueError(f"invalid selection: {folder}")
    selected_sha = selected_ids_hash(ids)
    status, logits_sha = {}, {}
    for regime in (SPA, AO):
        path = run_directory(job["package"], method, budget, regime, "equal")
        if (path / "complete.json").exists():
            complete = read_json(path / "complete.json")
            provenance = complete["provenance"]
            checks = dict(selected_ids_sha256=selected_sha,
                          source_checkpoint_sha256=meta["checkpoint_sha256"],
                          train_parquet_sha256=meta["parquet_sha256"],
                          source_manifest_sha256=meta["source_manifest_sha256"],
                          update_manifest_sha256=meta["update_manifest_sha256"],
                          feature_sha256=meta["feature_sha256"])
            if (any(complete[k] != v for k, v in keys.items())
                    or any(provenance[k] != v for k, v in checks.items())
                    or complete["acquired_class_counts"] != selection["acquired_class_counts"]):
                raise ValueError(f"selection and run provenance differ: {path}")
            logits_sha[regime] = complete["test_inventory_logits_sha256"]
            status[regime] = "completed"
        else:
            status[regime] = "failed" if (path / "failure.json").exists() else "incomplete"
    return dict(method=method, budget=budget, ids=np.asarray(ids), selected_sha=selected_sha,
                selection=selection, status=status, logits_sha=logits_sha)


def read_packages(parquet):
    jobs = []
    for block in BLOCKS:
        score_hashes = read_json(SUMMARY / f"{block}_official_test" / "hashes.json")["score_csvs"]
        for record in read_json(scoring_plan(block)):
            job = verify_package(record, parquet)
            scores = SCORING / f"{block}_scores" / f"{record['job']}.csv"
            if digest(scores) != score_hashes[scores.name]:
                raise ValueError(f"saved score hash mismatch: {scores}")
            pool_size = len(job["pool_ids"])
            cells = []
            for budget in budgets_for_pool(pool_size):
                for method in ((FULL_POOL,) if budget == pool_size else METHODS):
                    cell = verified_selection(job, method, budget)
                    if not cell["logits_sha"]:
                        raise ValueError(f"no completed Equal provenance for {job['package']} {method} {budget}")
                    cells.append(cell)
            jobs.append(dict(**job, scores=scores, cells=cells))
    keys = {(job["meta"]["trial"], canonical_condition(job["meta"]["condition"]), job["exposure"])
            for job in jobs}
    if len(keys) != len(jobs) or {trial for trial, _, _ in keys} != set(SEEDS):
        raise ValueError("duplicate package or missing confirmation repeat")
    return jobs


def checkpoint_predictions(parquet, jobs):
    acquired = defaultdict(list)
    for job in jobs:
        acquired[job["checkpoint"]].extend(cell["ids"] for cell in job["cells"])
    predictions = {}
    for checkpoint, batches in acquired.items():
        ids = np.unique(np.concatenate(batches))
        features = extract_features(parquet, ids, checkpoint, "cpu")
        predictions[checkpoint] = (ids, CLASSES[get_probabilities(features, checkpoint).argmax(axis=1)])
        print(f"{checkpoint.parents[2].name} | {len(ids)} purchased rows", flush=True)
    return predictions


def mean_or_nan(values):
    return float(values.mean()) if len(values) else np.nan


def describe_package(job, parquet, fine, predictions):
    meta = job["meta"]
    condition = canonical_condition(meta["condition"])
    bought = np.unique(np.concatenate([cell["ids"] for cell in job["cells"]]))
    oracle = LabelOracle(parquet, "coarse_label", job["pool_ids"], len(bought),
                         job["source_ids"], [], posterior_swap=condition == "posterior_swap")
    coarse = oracle.release(bought, "purchased")
    if not np.isin(coarse, CLASSES).all() or oracle.counts()["purchased"] != len(bought):
        raise ValueError(f"unexpected purchased labels: {job['package']}")
    seen_types = np.unique(fine.take(job["baseline_source_ids"]).to_numpy())
    unseen = ~np.isin(fine.take(bought).to_numpy(), seen_types)
    pred_ids, pred_labels = predictions[job["checkpoint"]]
    wrong = pred_labels[np.searchsorted(pred_ids, bought)] != coarse

    rows, run_rows = [], []
    for cell in job["cells"]:
        method, budget = cell["method"], cell["budget"]
        pos = np.searchsorted(bought, cell["ids"])
        counts = [(coarse[pos] == cls).sum() for cls in CLASSES]
        if counts != cell["selection"]["acquired_class_counts"]:
            raise ValueError(f"purchased labels disagree with saved counts: {job['package']} {method} {budget}")
        key = dict(trial=meta["trial"], condition=condition, exposure=job["exposure"],
                   method=method, budget=budget, pool_size=len(job["pool_ids"]))
        new, errors = unseen[pos], wrong[pos]
        rows.append(dict(**key, budget_fraction=budget / len(job["pool_ids"]),
                         package=str(job["package"]), checkpoint_sha256=meta["checkpoint_sha256"],
                         selected_ids_sha256=cell["selected_sha"], seen_count=int((~new).sum()),
                         unseen_count=int(new.sum()), seen_share=float((~new).mean()),
                         unseen_share=float(new.mean()), f0_error_count=int(errors.sum()),
                         f0_error=float(errors.mean()), f0_seen_error=mean_or_nan(errors[~new]),
                         f0_unseen_error=mean_or_nan(errors[new]),
                         class_coverage=int(np.count_nonzero(counts)),
                         spa_equal_status=cell["status"][SPA], ao_equal_status=cell["status"][AO],
                         **{f"class_{c}_count": n for c, n in zip(CLASSES, counts)},
                         **{f"class_{c}_share": n / budget for c, n in zip(CLASSES, counts)}))
        run_rows.extend(dict(**key, regime=regime, logits_sha256=sha)
                        for regime, sha in cell["logits_sha"].items())
    scores = pd.read_csv(job["scores"])
    scores = scores[(scores["arm"] == "equal") & (scores["step"] == 512)].copy()
    for name in ("trained_condition", "evaluated_condition"):
        scores[name] = scores[name].map(canonical_condition)
    if (set(scores["trained_condition"]) != {condition}
            or not set(scores["evaluated_condition"]) <= evaluated_conditions(condition)):
        raise ValueError(f"unexpected evaluated condition in {job['scores']}")
    score_keys = ["trial", "method", "budget", "regime", "logits_sha256"]
    scores = scores.merge(pd.DataFrame(run_rows), on=score_keys, how="left", validate="many_to_one")
    if scores["condition"].isna().any():
        raise ValueError(f"saved Equal score has no provenance match: {job['scores']}")
    return pd.DataFrame(rows), scores


def composition_differences(batches):
    match = [key for key in KEYS if key != "method"]
    random = batches[batches["method"] == "random"][match + METRICS]
    active = batches[batches["method"].isin(METHODS[1:])][KEYS + METRICS]
    joined = active.merge(random, on=match, suffixes=("", "_random"), validate="many_to_one")
    for metric in METRICS:
        joined[f"{metric}_minus_random"] = joined[metric] - joined[f"{metric}_random"]
    return joined[KEYS + [f"{metric}_minus_random" for metric in METRICS]]


def rq1_differences(scores):
    match = ["trial", "condition", "evaluated_condition", "exposure", "budget", "pool_size", "regime"]
    metrics = ["target_accuracy", "target_loss"]
    random = scores[scores["method"] == "random"][match + metrics]
    active = scores[scores["method"].isin(METHODS[1:])][match + ["method"] + metrics]
    gains = active.merge(random, on=match, suffixes=("", "_random"), validate="many_to_one")
    for name in metrics:
        gains[name] -= gains[f"{name}_random"]
    on = KEYS + ["evaluated_condition"]
    spa = gains[gains["regime"] == SPA][on + metrics]
    ao = gains[gains["regime"] == AO][on + metrics]
    paired = spa.merge(ao, on=on, how="outer", suffixes=("_spa_gain", "_ao_gain"), validate="one_to_one")
    for name in metrics:
        paired[f"{name}_rq1_interaction"] = paired[f"{name}_spa_gain"] - paired[f"{name}_ao_gain"]
    return paired


def intervals(rows, group, metrics):
    columns = [dict(zip(group, keys), metric=metric, **student_t_interval(values[metric]))
               for keys, values in rows.groupby(group, sort=True)
               for metric in metrics]
    return pd.DataFrame(columns)


def main():
    torch.set_num_threads(4)
    configure_determinism("cpu")
    parquet = find_parquet("train-00000-of-00001.parquet")
    jobs = read_packages(parquet)
    predictions = checkpoint_predictions(parquet, jobs)
    fine = pq.read_table(parquet, columns=["fine_label"])["fine_label"]
    pairs = [describe_package(job, parquet, fine, predictions) for job in jobs]
    batches, scores = (pd.concat(frames, ignore_index=True) for frames in zip(*pairs))
    composition = composition_differences(batches)
    outcomes = rq1_differences(scores)
    linked = outcomes.merge(composition, on=KEYS, how="outer", validate="many_to_one", indicator=True)
    if (linked["_merge"] != "both").any():
        raise ValueError("composition and RQ1 cells disagree")
    linked = linked.drop(columns="_merge")
    group = [key for key in KEYS if key != "trial"] + ["evaluated_condition"]
    metrics = [name for name in linked.columns if name not in KEYS + ["evaluated_condition"]]
    paired = intervals(linked, group, metrics)
    averaged = linked.groupby([key for key in group if key not in ("budget", "pool_size")] + ["trial"])[metrics].mean().reset_index()
    averaged_group = [key for key in group if key not in ("budget", "pool_size")]
    averaged_summary = intervals(averaged, averaged_group, metrics)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    batches.to_csv(OUTPUT / "selection_composition_by_batch.csv", index=False)
    linked.to_csv(OUTPUT / "selection_composition_rq1_by_seed.csv", index=False)
    paired.to_csv(OUTPUT / "selection_composition_rq1_by_budget.csv", index=False)
    averaged_summary.to_csv(OUTPUT / "selection_composition_rq1_budget_averaged.csv", index=False)
    write_json_atomic(OUTPUT / "selection_composition_provenance.json", dict(
        train_parquet_sha256=digest(parquet),
        scoring_plan_sha256={block: digest(scoring_plan(block)) for block in BLOCKS},
        source_checkpoints={str(checkpoint): digest(checkpoint) for checkpoint in predictions},
        analysis_sha256=digest(Path(__file__)),
        torch_version=str(torch.__version__), device="cpu", threads=torch.get_num_threads(),
        packages=len(jobs), batch_rows=len(batches), linked_seed_rows=len(linked),
        unique_checkpoint_row_pairs=sum(len(ids) for ids, _ in predictions.values()),
        class_order={int(c): THESIS_CLASSES[c] for c in CLASSES},
        interpretation=("Purchased-label diagnostics are observational. f0 errors use the condition's "
                        "label rule, including the posterior swap. Seen/unseen refers to the original "
                        "k=0 fine-type partition. RQ1 links use the frozen Equal-weight SPA minus AO "
                        "interaction from existing score CSVs. Confidence intervals are nominal.")
    ))
    print(f"{len(jobs)} packages | {len(batches)} verified batches | {len(linked)} linked seed rows")


if __name__ == "__main__":
    main()
