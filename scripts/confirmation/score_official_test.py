#!/usr/bin/env python3
"""Locked Stage 2 official-test R13 scorer for confirmation trials (D-20).

Reads the blind `test_inventory_logits_step_0512.npz` files written at the end of Stage 1
training (`run_unified_update.py --test-parquet ...`) together with `split_ids.npz` and
`test-00000-of-00001.parquet`.

Key guarantees:
1. Official test labels are read ONLY in this scoring script after training and predictions are
   frozen and hashed (`logits_sha256`).
2. Structural training equivalents are scored automatically at zero extra GPU cost:
   - `input_matched_uniform` is scored from `input_rho_0.6` trajectories on `input_matched_uniform_test` (1,000 rows).
   - `posterior_control` is scored from `input_rho_0` trajectories on `posterior_control_test` (1,000 rows)
     with the `affected_accuracy` / `unaffected_accuracy` subtype breakdown.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from scripts.cifar_data_design.generate import HETEROGENEOUS_SHARES, THESIS_CLASSES
from scripts.cifar_source_validation.validate_weighted_update import (
    CONDITIONS_ALL,
    _per_sample_ce_and_hits,
    target_class_priors,
)
from scripts.importance_weighting.check_gmm_stability import write_csv


def score_test_logits_for_condition(
    test_inventory_ids: np.ndarray,
    test_inventory_logits: np.ndarray,
    split_manifest: dict[str, np.ndarray],
    coarse_all: np.ndarray,
    fine_all: np.ndarray,
    condition: str,
    trial: int,
) -> dict:
    """Compute the R13 official-test estimand for `condition` from `test_inventory` logits."""
    classes = np.array(sorted(THESIS_CLASSES.keys()), dtype=np.int64)
    # Seen fine types are fixed by the design of the seed, not by the content of the source set:
    # under source exposure (k = 10, 20) the source set also holds a few unseen-type images.
    # `target_development_seen` holds seen types only and is identical across exposure levels.
    design_seen_ids = split_manifest["target_development_seen"]
    seen_fine = np.unique(fine_all[design_seen_ids])
    if len(seen_fine) != 2 * len(classes):
        raise ValueError(f"expected two seen fine types per class, found {len(seen_fine)}")

    if condition.startswith("input_rho_"):
        rho = float(condition.split("_")[-1])
        cond_test_ids = split_manifest[f"rho_{rho:g}_test"]
    else:
        cond_test_ids = split_manifest[f"{condition}_test"]

    pos = np.searchsorted(test_inventory_ids, cond_test_ids)
    if not np.array_equal(test_inventory_ids[pos], cond_test_ids):
        raise ValueError(f"Condition test IDs for {condition!r} are not aligned with test_inventory")

    logits = test_inventory_logits[pos]
    if f"{condition}_test_labels" in split_manifest:
        raw_labels = split_manifest[f"{condition}_test_labels"]
    else:
        raw_labels = coarse_all[cond_test_ids]
    y = np.searchsorted(classes, raw_labels)
    losses, hits = _per_sample_ce_and_hits(logits, y)
    is_seen = np.isin(fine_all[cond_test_ids], seen_fine)

    class_recalls = np.array([hits[y == c].mean() for c in range(len(classes))], dtype=np.float64)
    class_losses = np.array([losses[y == c].mean() for c in range(len(classes))], dtype=np.float64)
    out = dict(
        condition=condition,
        trial=int(trial),
        n_test=int(len(cond_test_ids)),
        macro_class_recall=float(class_recalls.mean()),
    )

    if condition.startswith("input_rho_"):
        # R13 mixture matches the exact rho mixture constructed in rho_<rho>_test
        out["target_accuracy"] = float(hits.mean())
        out["target_loss"] = float(losses.mean())
        out["seen_accuracy"] = float(hits[is_seen].mean()) if is_seen.any() else None
        out["unseen_accuracy"] = float(hits[~is_seen].mean()) if (~is_seen).any() else None
    elif condition in ("input_class_dependent", "input_matched_uniform"):
        shares = (
            np.roll(HETEROGENEOUS_SHARES, trial % len(classes))
            if condition == "input_class_dependent"
            else np.full(len(classes), 0.6)
        )
        out["target_accuracy"] = float(class_recalls.mean())
        out["target_loss"] = float(class_losses.mean())
        out["per_class_target_accuracy"] = [float(v) for v in class_recalls]
        out["per_class_target_loss"] = [float(v) for v in class_losses]
        out["class_unseen_shares"] = [float(v) for v in shares]
    elif condition.startswith("label_"):
        priors = target_class_priors(condition, trial, n_classes=len(classes))
        out["target_accuracy"] = float(hits.mean())
        out["target_loss"] = float(losses.mean())
        out["changed_class_recall"] = float(class_recalls[trial % len(classes)])
        out["per_class_seen_recall"] = [float(v) for v in class_recalls]
        out["target_class_priors"] = [float(v) for v in priors]
    elif condition in ("posterior_swap", "posterior_control"):
        exchange = {}
        for coarse_id in (1, 15):
            subtypes = seen_fine[np.isin(seen_fine, np.unique(fine_all[design_seen_ids[coarse_all[design_seen_ids] == coarse_id]]))]
            exchange[coarse_id] = int(subtypes.min())
        affected = (fine_all[cond_test_ids] == exchange[1]) | (fine_all[cond_test_ids] == exchange[15])
        out["target_accuracy"] = float(hits.mean())
        out["target_loss"] = float(losses.mean())
        out["affected_accuracy"] = float(hits[affected].mean())
        out["unaffected_accuracy"] = float(hits[~affected].mean())
        out["affected_loss"] = float(losses[affected].mean())
        out["unaffected_loss"] = float(losses[~affected].mean())
    else:
        raise ValueError(f"Unknown condition {condition!r}")

    return out


def score_package_directory(
    package_dir: Path,
    train_parquet: Path,
    test_parquet: Path,
    split_manifest_path: Path,
    target_conditions: list[str] | None = None,
    step: int = 512,
) -> list[dict]:
    t_train = pq.read_table(train_parquet, columns=["coarse_label", "fine_label"])
    t_test = pq.read_table(test_parquet, columns=["coarse_label", "fine_label"])
    coarse_all = np.concatenate([t_train["coarse_label"].to_numpy(), t_test["coarse_label"].to_numpy()])
    fine_all = np.concatenate([t_train["fine_label"].to_numpy(), t_test["fine_label"].to_numpy()])

    with np.load(split_manifest_path) as z:
        split_manifest = {k: z[k] for k in z.files}

    meta = json.loads((package_dir / "metadata.json").read_text())
    trial = int(meta["trial"])
    trained_condition = meta["condition"]
    if target_conditions is None:
        target_conditions = [trained_condition]
        if trained_condition == "input_rho_0.6":
            target_conditions.append("input_matched_uniform")
        elif trained_condition == "input_rho_0":
            target_conditions.append("posterior_control")

    rows = []
    for logits_path in sorted(package_dir.rglob(f"test_inventory_logits_step_{step:04}.npz")):
        traj_dir = logits_path.parent
        complete_path = traj_dir / "complete.json"
        if not complete_path.exists():
            continue
        complete = json.loads(complete_path.read_text())
        with np.load(logits_path) as saved:
            inv_ids = saved["image_ids"]
            inv_logits = saved["logits"]
        logits_sha = hashlib.sha256(inv_logits.tobytes()).hexdigest()

        for cond in target_conditions:
            scored = score_test_logits_for_condition(
                inv_ids, inv_logits, split_manifest, coarse_all, fine_all, cond, trial
            )
            rows.append(
                dict(
                    trial=trial,
                    trained_condition=trained_condition,
                    evaluated_condition=cond,
                    method=complete.get("method"),
                    budget=complete.get("budget"),
                    regime=complete.get("regime"),
                    arm=complete.get("arm"),
                    step=step,
                    target_accuracy=scored["target_accuracy"],
                    target_loss=scored["target_loss"],
                    macro_class_recall=scored["macro_class_recall"],
                    seen_accuracy=scored.get("seen_accuracy"),
                    unseen_accuracy=scored.get("unseen_accuracy"),
                    changed_class_recall=scored.get("changed_class_recall"),
                    affected_accuracy=scored.get("affected_accuracy"),
                    unaffected_accuracy=scored.get("unaffected_accuracy"),
                    logits_sha256=logits_sha,
                )
            )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package_dir", type=Path)
    parser.add_argument("train_parquet", type=Path)
    parser.add_argument("test_parquet", type=Path)
    parser.add_argument("split_manifest", type=Path)
    parser.add_argument("output_csv", type=Path)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS_ALL, default=None)
    parser.add_argument("--step", type=int, default=512)
    args = parser.parse_args()

    rows = score_package_directory(
        args.package_dir,
        args.train_parquet,
        args.test_parquet,
        args.split_manifest,
        target_conditions=args.conditions,
        step=args.step,
    )
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_csv, rows)
    print(f"Wrote {len(rows)} official-test R13 records to {args.output_csv}")


if __name__ == "__main__":
    main()
