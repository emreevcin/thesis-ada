#!/usr/bin/env python3
"""Prepare and run D-33 packages using verified, ordered confirmation selections."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.cifar_source_validation.validate_weighted_update import (
    StopRequested, _load_pool_ids, install_stop_signal_handlers, load_checkpoint, sha256,
    write_json_atomic,
)
from scripts.confirmation.analyze_confirmation import budgets_for_pool, canonical_condition
from scripts.confirmation.run_unified_update import (
    FIXED_SHARE_ARMS, PackageLocked, code_tree_sha256, configure_determinism, device_identity,
    run_unified_package,
)

SEEDS = tuple(range(76960, 76965))
CONDITIONS = ("input_rho_0", "input_rho_1", "posterior_swap",
              "input_class_dependent", "label_common_10")
METHODS = ("random", "uherding_pool_bw")
FRACTIONS = (.01, .05, .10, .20, .60)
ARMS = ("equal", *FIXED_SHARE_ARMS, "mis", "mis_split")
PROTOCOL = "docs/confirmation/share_sweep_protocol.md"
SCORER = "scripts/confirmation/score_official_test.py"
ANALYSIS = "scripts/confirmation/analyze_share_response.py"
FROZEN_SCORER = "068dd9f6b3e4d811728cade4833e83b90ad67954fdad527557fecb5349ef29a0"
INPUT_KEYS = ("parquet_sha256", "test_parquet_sha256", "source_manifest_sha256",
              "update_manifest_sha256", "checkpoint_sha256", "source_config_sha256")


def read_json(path):
    return json.loads(Path(path).read_text())


def selected_ids_hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()


def read_saved_cell(package, meta, method, budget, pool_ids):
    folder = Path(package) / method / f"acquired_{budget:04}"
    record = read_json(folder / "selection.json")
    ids = record["selected_ids"]
    digest = selected_ids_hash(ids)
    keys = dict(trial=meta["trial"], condition=meta["condition"], method=method,
                budget=budget, pool_size=len(pool_ids))
    if any(record[k] != v for k, v in keys.items()):
        raise ValueError(f"selection metadata does not match its cell: {folder}")
    if (any(type(i) is not int for i in ids) or len(ids) != budget
            or len(set(ids)) != budget or not set(ids) <= set(pool_ids)):
        raise ValueError(f"invalid IDs in {folder}")
    for regime, arm in (("source_plus_acquired", "equal"), ("source_plus_acquired", "mis"),
                        ("source_plus_acquired", "mis_split"), ("acquired_only", "equal")):
        complete = read_json(folder / regime / f"{arm}_lr_0.0003" / "complete.json")
        if complete["provenance"]["selected_ids_sha256"] != digest:
            raise ValueError(f"selected IDs disagree with original {regime}/{arm}: {folder}")
    return dict(method=method, budget=budget, ids=ids, sha256=digest)


def input_paths(job, data):
    return dict(zip(INPUT_KEYS, (
        data / "train-00000-of-00001.parquet", data / "test-00000-of-00001.parquet",
        ROOT / job["source_manifest"], ROOT / job["update_manifest"],
        ROOT / job["checkpoint"], (ROOT / job["checkpoint"]).parents[1] / "config.json",
    )))


def verify_inputs(job, data, cache):
    for key, path in input_paths(job, data).items():
        if path not in cache:
            cache[path] = sha256(path)
        if cache[path] != job["hashes"][key]:
            raise ValueError(f"{key} mismatch: {path}")
    checkpoint = ROOT / job["checkpoint"]
    with np.load(checkpoint.parents[1] / "development_ids.npz") as config:
        with np.load(ROOT / job["source_manifest"]) as manifest:
            if not np.array_equal(config["source"], manifest["source_train"]):
                raise ValueError(f"checkpoint source IDs differ: {checkpoint}")


def prepare(data, scoring_plan):
    """Verify all historical inputs and return the 25 seed–condition packages."""
    packages, cache, checkpoints = {}, {}, set()
    for record in read_json(scoring_plan):
        if not record["job"].startswith(("s1_", "s2_")):
            continue
        package = ROOT / record["package"]
        meta = read_json(package / "metadata.json")
        trial, condition = meta["trial"], canonical_condition(meta["condition"])
        if condition not in CONDITIONS or trial not in SEEDS:
            continue
        if (trial, condition) in packages:
            raise ValueError(f"duplicate package for {(trial, condition)}")
        source_manifest = Path(record["split_manifest"])
        checkpoint_path = Path(meta["checkpoint_path"])
        checkpoint = Path("results/cifar_source_validation") / checkpoint_path.relative_to(
            checkpoint_path.parents[4])
        job = dict(id=record["job"], trial=trial, condition=condition, origin_device=record["device"],
                   origin_package=record["package"], source_manifest=str(source_manifest),
                   update_manifest=str(source_manifest.with_name("update_development_main_pool_ids.npz")),
                   checkpoint=str(checkpoint), hashes={key: meta[key] for key in INPUT_KEYS})
        verify_inputs(job, data, cache)
        if checkpoint not in checkpoints:
            if load_checkpoint(ROOT / checkpoint, "cpu").fc.out_features != 5:
                raise ValueError(f"expected five output classes: {checkpoint}")
            checkpoints.add(checkpoint)
        pool_ids, _ = _load_pool_ids(condition, ROOT / job["source_manifest"],
                                    ROOT / job["update_manifest"])
        job["pool_size"] = len(pool_ids)
        job["cells"] = [
            read_saved_cell(package, meta, method, budget, pool_ids)
            for method in METHODS for budget in budgets_for_pool(len(pool_ids), FRACTIONS)
        ]
        packages[(trial, condition)] = job
    if packages.keys() != {(trial, condition) for trial in SEEDS for condition in CONDITIONS}:
        raise ValueError("primary confirmation packages do not cover the sweep")
    return list(packages.values())


def run_job(inventory, job_id, data, output_root, stop_file, smoke):
    frozen = read_json(inventory)
    for key, path in (("protocol_sha256", PROTOCOL), ("scorer_sha256", SCORER),
                      ("analysis_sha256", ANALYSIS)):
        if sha256(ROOT / path) != frozen[key]:
            raise ValueError(f"frozen file differs: {path}")
    if frozen["scorer_sha256"] != FROZEN_SCORER or code_tree_sha256() != frozen["code_tree_sha256"]:
        raise ValueError("scorer or code tree differs from the frozen inventory")
    job = next(j for j in frozen["jobs"] if j["id"] == job_id)
    verify_inputs(job, data, {})
    install_stop_signal_handlers()
    torch.set_num_threads(4)
    configure_determinism("cuda")
    identity = device_identity("cuda")
    if identity.get("gpu_uuid") != job["gpu_uuid"]:
        raise ValueError(f"wrong GPU for {job_id}: {identity}")
    output = output_root / job_id
    if smoke and job_id != frozen["smoke_job"]:
        raise ValueError("smoke must use the designated production cell")
    meta_path = output / "metadata.json"
    if meta_path.exists():
        meta = read_json(meta_path)
        if meta["device_identity"] != identity or meta["code_tree_sha256"] != frozen["code_tree_sha256"]:
            raise ValueError("resume device or code differs")
    cells = job["cells"][:1] if smoke else job["cells"]
    selections = {(c["method"], c["budget"]): c["ids"] for c in cells}
    if any(selected_ids_hash(c["ids"]) != c["sha256"] for c in cells):
        raise ValueError("invalid frozen selection hash")
    paths = input_paths(job, data)
    run_unified_package(
        train_parquet=paths["parquet_sha256"], test_parquet=paths["test_parquet_sha256"],
        source_manifest=paths["source_manifest_sha256"],
        update_manifest=paths["update_manifest_sha256"], checkpoint=paths["checkpoint_sha256"],
        output=output, trial=job["trial"], condition=job["condition"],
        methods=tuple(dict.fromkeys(c["method"] for c in cells)),
        explicit_budgets=sorted({c["budget"] for c in cells}), arms=ARMS,
        milestones=(64, 128, 256, 512), device="cuda", stop_file=stop_file,
        saved_selections=selections,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/share_sweep")
    parser.add_argument("--stop-file", type=Path, default=Path.home() / "al_runs/STOP")
    parser.add_argument("--job")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--scoring-plan", type=Path)
    parser.add_argument("--allocation", type=Path)
    args = parser.parse_args()
    if args.job:
        try:
            run_job(args.inventory, args.job, args.data, args.output_root, args.stop_file, args.smoke)
        except StopRequested:
            raise SystemExit(75)
        except PackageLocked:
            raise SystemExit(76)
    elif args.scoring_plan and args.allocation:
        jobs = prepare(args.data, args.scoring_plan)
        allocation = read_json(args.allocation)
        if allocation["devices"].keys() != {job["id"] for job in jobs}:
            raise ValueError("allocation must cover each of the 25 packages exactly once")
        for job in jobs:
            job["gpu_uuid"] = allocation["devices"][job["id"]]
        if allocation["smoke_job"] not in allocation["devices"]:
            raise ValueError("invalid smoke package")
        inventory = dict(protocol_sha256=sha256(ROOT / PROTOCOL), scorer_sha256=sha256(ROOT / SCORER),
                         analysis_sha256=sha256(ROOT / ANALYSIS), code_tree_sha256=code_tree_sha256(),
                         scoring_plan_sha256=sha256(args.scoring_plan), allocation_sha256=sha256(args.allocation),
                         smoke_job=allocation["smoke_job"], jobs=jobs)
        args.inventory.parent.mkdir(parents=True, exist_ok=True)
        if args.inventory.exists() and read_json(args.inventory) != inventory:
            raise ValueError("refusing to replace a different frozen inventory")
        write_json_atomic(args.inventory, inventory)
        cells = sum(len(j["cells"]) for j in jobs)
        print(f"Verified {len(jobs)} packages, {cells} ordered selections and {8*cells} planned runs.")
    else:
        parser.error("supply --job, or both --scoring-plan and --allocation")


if __name__ == "__main__":
    main()
