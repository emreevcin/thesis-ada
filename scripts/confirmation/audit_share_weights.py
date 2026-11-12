#!/usr/bin/env python3
"""Verify full-update and step diagnostics against the weight ledger and paired draws."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.confirmation.analyze_confirmation import AO, run_directory
from scripts.confirmation.analyze_share_response import RUNS
from scripts.confirmation.run_share_sweep import read_json, selected_ids_hash
from src.weights import weight_diagnostics

ROOT = Path(__file__).resolve().parents[2]
STEPS = 512
BATCH = 128


def paired_batches(rows, seed):
    """Replay the CPU batch shuffle and the draws for crop offsets and flips."""
    generator = torch.Generator().manual_seed(seed)
    order, augment = hashlib.sha256(), hashlib.sha256()
    batches = []
    while len(batches) < STEPS:
        for ids in torch.randperm(rows, generator=generator).split(BATCH):
            order.update(ids.numpy().tobytes())
            augment.update(generator.get_state().numpy().tobytes())
            torch.randint(0, 9, (len(ids), 2), generator=generator)
            torch.rand(len(ids), generator=generator)
            batches.append(ids.numpy())
            if len(batches) == STEPS:
                break
    return batches, order.hexdigest(), augment.hexdigest()


def audit_trajectory(directory, weights, acquired, draws):
    info = read_json(directory / "complete.json")
    batches, batch_hash, aug_hash = draws
    if (hashlib.sha256(weights.tobytes()).hexdigest() != info["weights_sha256"]
            or hashlib.sha256(acquired.tobytes()).hexdigest() != info["acquired_sha256"]
            or batch_hash != info["batch_order_sha256"] or aug_hash != info["augmentation_sha256"]):
        raise ValueError(f"ledger, group or paired draw hash differs: {directory}")
    full = weight_diagnostics(weights, acquired)
    if any(not np.isclose(value, info["full_update"][key], rtol=1e-12, atol=1e-12)
           for key, value in full.items()):
        raise ValueError(f"full-update diagnostic differs: {directory}")
    with (directory / "steps.jsonl").open() as stream:
        steps = [json.loads(line) for line in stream]
    if len(steps) != STEPS:
        raise ValueError(f"incorrect step count: {directory}")
    for i, (indices, step) in enumerate(zip(batches, steps), 1):
        stats = weight_diagnostics(weights[indices], acquired[indices])
        if (step["step"] != i or step["rows"] != len(indices)
                or step["acquired"] != int(acquired[indices].sum())
                or any(not np.isclose(value, step[key], rtol=1e-12, atol=1e-12)
                       for key, value in stats.items())):
            raise ValueError(f"step {i} diagnostics differ: {directory}")
    return len(steps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path)
    parser.add_argument("packages", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    frozen = read_json(args.inventory)
    checked, optimizer_steps, failed = 0, 0, 0
    for job in frozen["jobs"]:
        if args.smoke and job["id"] != frozen["smoke_job"]:
            continue
        package = args.packages / job["id"]
        with np.load(ROOT / job["source_manifest"]) as manifest:
            source_ids = manifest["source_train"]
        for cell in job["cells"][:1] if args.smoke else job["cells"]:
            method, budget = cell["method"], cell["budget"]
            folder = package / method / f"acquired_{budget:04}"
            ledger = pd.read_csv(folder / "weight_ledger.csv", float_precision="round_trip")
            acquired = ledger.group.to_numpy() == "acquired"
            if (not np.array_equal(ledger.image_id[~acquired], source_ids)
                    or selected_ids_hash(ledger.image_id[acquired]) != cell["sha256"]
                    or not np.array_equal(acquired, np.arange(len(source_ids) + budget) >= len(source_ids))):
                raise ValueError(f"ledger rows disagree with source manifest or selection: {folder}")
            seed = job["trial"] + 95000
            draws_spa = paired_batches(len(acquired), seed)
            draws_ao = paired_batches(budget, seed)
            for regime, arm in RUNS:
                directory = run_directory(package, method, budget, regime, arm)
                if (directory / "failure.json").is_file() and not (directory / "complete.json").is_file():
                    failed += 1
                    continue
                if regime == AO:
                    weights, mask, draws = np.ones(budget, np.float32), np.ones(budget, bool), draws_ao
                else:
                    weights, mask, draws = ledger[arm].to_numpy(np.float32), acquired, draws_spa
                optimizer_steps += audit_trajectory(directory, weights, mask, draws)
                checked += 1
    print(f"Verified {checked} weight ledgers and {optimizer_steps} optimiser steps. "
          f"Recorded failures excluded from step audit: {failed}.")


if __name__ == "__main__":
    main()
