"""Build and verify the five-class CIFAR-100 split manifests and source-exposure variants."""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import numpy as np
import pyarrow.parquet as pq

from src.data import (
    HETEROGENEOUS_SHARES,
    ROOT,
    SHIFT_LEVELS,
    TEST_SPLIT_SIZE,
    THESIS_CLASSES,
    THESIS_TEST_PER_CLASS,
    TRAIN_SPLIT_SIZE,
    label_shift_class_counts,
    sha256,
)

PARTS = ("Source train", "Source validation", "Target pool", "Test")
DEFAULT_TRIALS = (*range(6960, 6970), *range(76960, 76970))
EXPOSURE_SETTINGS = {10: 2, 20: 4}  # k_train -> k_val per unseen fine type


def load_labels(dataset: Path) -> tuple[np.ndarray, np.ndarray, int, dict[str, str]]:
    """Load `fine_label` and `coarse_label` arrays across train and test parquets and verify CIFAR-100 counts."""
    tables, hashes = [], {}
    for split, size in (("train", 500), ("test", 100)):
        path = dataset / f"{split}-00000-of-00001.parquet"
        hashes[split] = sha256(path)
        table = pq.read_table(path, columns=["fine_label", "coarse_label"])
        fine, coarse = (table[name].to_numpy() for name in ("fine_label", "coarse_label"))
        if not np.array_equal(np.bincount(fine), np.full(100, size)):
            raise ValueError(f"Unexpected fine-class counts in {path}")
        if not np.array_equal(np.bincount(coarse), np.full(20, 5 * size)):
            raise ValueError(f"Unexpected coarse-class counts in {path}")
        tables.append((fine, coarse))
    fine, coarse = (np.concatenate(column) for column in zip(*tables, strict=True))
    return fine, coarse, len(tables[0][0]), hashes


def _save_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    np.savez_compressed(path, **cast(dict[str, Any], dict(arrays)))


def _draw_group(orders: dict[int, np.ndarray], types, total: int, offset: int = 0) -> np.ndarray:
    base, extra = divmod(total, len(types))
    slices = []
    for position, subtype in enumerate(types):
        count = base + int(position < extra)
        rows = orders[int(subtype)][offset : offset + count]
        if len(rows) != count:
            raise ValueError(f"Too few images for fine type {subtype}")
        slices.append(rows)
    return np.concatenate(slices)


def build_design(fine: np.ndarray, coarse: np.ndarray, train_size: int, trial: int):
    """Partition the 5 thesis classes into source, validation, dev diagnostic, pool, and test splits."""
    rng = np.random.default_rng(trial)
    designs = {rho: [[] for _ in PARTS] for rho in SHIFT_LEVELS}
    seen_types: dict[int, set[int]] = {}
    development_seen, development_unseen = [], []
    train_per_type, val_per_type, dev_per_seen_type = 200, 30, 20
    seen_pool_offset = train_per_type + val_per_type + dev_per_seen_type

    for label in THESIS_CLASSES:
        types = np.unique(fine[coarse == label])
        if len(types) != 5 or any(np.any(coarse[fine == subtype] != label) for subtype in types):
            raise ValueError(f"Invalid fine-to-coarse mapping for class {label}")
        seen, unseen = np.split(rng.permutation(types), [2])
        seen_types[label] = set(seen.tolist())
        orders = {int(k): rng.permutation(np.flatnonzero(fine[:train_size] == k)) for k in types}
        test_orders = {int(k): rng.permutation(np.flatnonzero(fine[train_size:] == k) + train_size) for k in types}
        source_train = _draw_group(orders, seen, 2 * train_per_type)
        source_val = _draw_group(orders, seen, 2 * val_per_type, offset=train_per_type)
        development_seen.append(_draw_group(orders, seen, 2 * dev_per_seen_type, offset=train_per_type + val_per_type))
        development_unseen.append(_draw_group(orders, unseen, 200, offset=200))
        for rho, parts in designs.items():
            test_size = THESIS_TEST_PER_CLASS[rho]
            pool_new, test_new = round(500 * rho), round(test_size * rho)
            pool = np.r_[
                _draw_group(orders, seen, 500 - pool_new, offset=seen_pool_offset),
                _draw_group(orders, unseen, pool_new),
            ]
            test = np.r_[
                _draw_group(test_orders, seen, test_size - test_new),
                _draw_group(test_orders, unseen, test_new),
            ]
            for chunks, ids in zip(parts, (source_train, source_val, pool, test), strict=True):
                chunks.append(ids)

    designs = {rho: tuple(map(np.concatenate, parts)) for rho, parts in designs.items()}
    eligible = np.flatnonzero(np.isin(coarse, list(THESIS_CLASSES)))
    train, val = designs[0.0][:2]
    dev_seen, dev_unseen = map(np.concatenate, (development_seen, development_unseen))
    used = np.r_[train, val, dev_seen, dev_unseen]
    if len(np.unique(used)) != len(used):
        raise ValueError("Development inventory overlaps source")
    target = np.setdiff1d(eligible[eligible < train_size], used)
    test = eligible[eligible >= train_size]
    inventory = {
        "source_train": train,
        "source_validation": val,
        "target_development_seen": dev_seen,
        "target_development_unseen": dev_unseen,
        "target_inventory": target,
        "test_inventory": test,
    }
    assigned = np.concatenate(list(inventory.values()))
    if not np.array_equal(np.sort(assigned), eligible):
        raise ValueError("Inventory does not partition all eligible images")
    for _, _, pool_ids, test_ids in designs.values():
        if not np.isin(pool_ids, target).all() or not np.isin(test_ids, test).all():
            raise ValueError("Condition draw lies outside its inventory")
    return designs, seen_types, inventory


def verify_and_summarise(designs, fine: np.ndarray, coarse: np.ndarray, train_size: int, seen_types) -> list[tuple]:
    """Verify partition invariants across shift levels and return subtype count records."""
    rows = []
    reference_source = designs[0.0][:2]
    for rho, parts in designs.items():
        if not all(np.array_equal(ids, ref) for ids, ref in zip(parts[:2], reference_source, strict=True)):
            raise ValueError(f"Source split changed at rho={rho}")
        all_ids = np.concatenate(parts)
        if len(np.unique(all_ids)) != len(all_ids):
            raise ValueError(f"Duplicate or overlapping image IDs at rho={rho}")
        if np.any(np.concatenate(parts[:3]) >= train_size) or np.any(parts[3] < train_size):
            raise ValueError(f"Official train/test boundary crossed at rho={rho}")
        sizes = (400, 60, 500, THESIS_TEST_PER_CLASS[rho])
        for part_index, (name, ids, per_class) in enumerate(zip(PARTS, parts, sizes, strict=True)):
            expected_unseen = 0 if part_index < 2 else round(per_class * rho)
            for label, class_name in THESIS_CLASSES.items():
                types = np.unique(fine[coarse == label])
                counts = np.bincount(fine[ids[coarse[ids] == label]], minlength=100)
                unseen = sum(counts[k] for k in types if k not in seen_types[label])
                if counts.sum() != per_class or unseen != expected_unseen:
                    raise ValueError(f"Unexpected counts for {name}, {class_name}, rho={rho}")
                for subtype in types:
                    rows.append((rho, name, class_name, int(subtype), bool(subtype in seen_types[label]), int(counts[subtype])))
    return rows


def matched_input_conditions(designs, fine: np.ndarray, coarse: np.ndarray, trial: int):
    """Build `input_matched_uniform` and `input_class_dependent` pools and tests."""
    classes = list(THESIS_CLASSES)
    levels = np.roll(HETEROGENEOUS_SHARES, trial % len(classes))
    outputs, rows = {}, []
    for part, index, per_class in (("target_pool", 2, 500), ("test", 3, 200)):
        familiar, novel = (designs[rho][index] for rho in (0.0, 1.0))
        for condition, shares in (("input_matched_uniform", np.full(len(classes), 0.6)), ("input_class_dependent", levels)):
            chunks = []
            for label, share in zip(classes, shares, strict=True):
                seen_ids = familiar[coarse[familiar] == label]
                unseen_ids = novel[coarse[novel] == label]
                seen = list(dict.fromkeys(fine[seen_ids]))
                unseen = list(dict.fromkeys(fine[unseen_ids]))
                orders = {
                    kind: ids[fine[ids] == kind]
                    for kinds, ids in ((seen, seen_ids), (unseen, unseen_ids))
                    for kind in kinds
                }
                n_unseen = round(per_class * share)
                ids = np.r_[_draw_group(orders, seen, per_class - n_unseen), _draw_group(orders, unseen, n_unseen)]
                measured = int(np.isin(ids, unseen_ids).sum())
                if len(ids) != per_class or measured != n_unseen:
                    raise ValueError(f"Incorrect class mixture for {condition}/{part}/{label}")
                chunks.append(ids)
                rows.append((condition, part, THESIS_CLASSES[label], len(ids), measured))
            ids = np.concatenate(chunks)
            if len(np.unique(ids)) != len(ids) or np.isin(ids, novel).sum() != round(0.6 * len(ids)):
                raise ValueError(f"Invalid matched shift for {condition}/{part}")
            if condition == "input_matched_uniform" and part == "target_pool" and not np.array_equal(ids, designs[0.6][index]):
                raise ValueError("Matched uniform pool differs from uniform rho=0.6 pool")
            if condition == "input_matched_uniform" and part == "test" and not np.isin(ids, designs[0.6][index]).all():
                raise ValueError("Matched uniform test must subset uniform rho=0.6 test")
            outputs[f"{condition}_{part}"] = ids
    return outputs, rows


def thesis_conditions(designs, inventory, fine: np.ndarray, coarse: np.ndarray, seen_types, trial: int):
    """Derive target-only label-shift conditions/controls, posterior swap/control, and dev eval splits."""
    _, _, pool, test = designs[0.0]
    classes = np.array(list(THESIS_CLASSES))
    exchange = {1: min(seen_types[1]), 15: min(seen_types[15])}
    extra, rows = {}, []

    for part, base, majority in (("target_pool", pool, 500), ("test", test, 200)):
        label_counts = {}
        for ratio in (2, 5, 10):
            for direction in ("rare", "common"):
                name = f"label_{direction}_{ratio}"
                label_counts[name] = label_shift_class_counts(name, trial, n_classes=len(classes), majority=majority)
                label_counts[f"{name}_control"] = label_shift_class_counts(
                    f"{name}_control", trial, n_classes=len(classes), majority=majority
                )

        condition_counts = {
            **label_counts,
            "posterior_control": np.full(len(classes), majority),
            "posterior_swap": np.full(len(classes), majority),
        }
        for condition, counts in condition_counts.items():
            if condition.startswith("label"):
                ids = np.concatenate(
                    [
                        _draw_group(
                            {kind: base[fine[base] == kind] for kind in seen_types[label]},
                            sorted(seen_types[label]),
                            int(count),
                        )
                        for label, count in zip(classes, counts, strict=True)
                    ]
                )
            else:
                ids = base
            original = coarse[ids]
            assigned = original.copy()
            if condition == "posterior_swap":
                assigned[fine[ids] == exchange[1]] = 15
                assigned[fine[ids] == exchange[15]] = 1
                if np.sum(assigned != original) != majority:
                    raise ValueError("Posterior swap changed an unexpected number of labels")
            if not np.array_equal(np.bincount(assigned, minlength=20)[classes], counts):
                raise ValueError(f"Unexpected class counts in {condition}/{part}")
            if len(np.unique(ids)) != len(ids) or not np.isin(ids, base).all():
                raise ValueError(f"Invalid image IDs in {condition}/{part}")
            extra[f"{condition}_{part}"] = ids
            extra[f"{condition}_{part}_labels"] = assigned
            if condition == "label_rare_10_control":
                extra[f"label_control_{part}"] = ids
                extra[f"label_control_{part}_labels"] = assigned
            for label, name in THESIS_CLASSES.items():
                rows.append(
                    (
                        condition,
                        part,
                        name,
                        int(np.sum(original == label)),
                        int(np.sum(assigned == label)),
                        int(np.sum((original == label) & (assigned != original))),
                    )
                )

    for kind in ("seen", "unseen"):
        ids = inventory[f"target_development_{kind}"]
        for part, fraction in (("pool", 0), ("evaluation", 1)):
            extra[f"development_{kind}_{part}"] = np.concatenate(
                [
                    np.split(ids[fine[ids] == subtype], [len(ids[fine[ids] == subtype]) // 2])[fraction]
                    for subtype in np.unique(fine[ids])
                ]
            )
    return extra, rows


def build_main_pool_manifest(split: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Build pool/eval manifest (`update_development_main_pool_ids.npz`) with strict disjointness checks."""
    manifest = {f"input_rho_{rho}_pool": split[f"rho_{rho}_target_pool"] for rho in ("0", "0.6", "1")}
    for key, ids in split.items():
        if key.startswith(("label_", "posterior_", "input_")) and key.endswith("_target_pool"):
            manifest[key.replace("_target_pool", "_pool")] = ids
    manifest["seen_evaluation"] = split["target_development_seen"]
    manifest["unseen_evaluation"] = split["target_development_unseen"]
    evaluation = np.r_[manifest["seen_evaluation"], manifest["unseen_evaluation"]]
    held = np.r_[evaluation, split["source_train"], split["source_validation"], split["test_inventory"]]
    if len(np.unique(evaluation)) != len(evaluation):
        raise ValueError("duplicate evaluation IDs")
    for key, ids in manifest.items():
        if key.endswith("_pool") and (np.isin(ids, held).any() or len(np.unique(ids)) != len(ids)):
            raise ValueError(f"{key} overlaps evaluation, source, validation or test, or repeats an ID")
    return manifest


def build_limited_exposure_split(
    base_split: dict[str, np.ndarray],
    coarse: np.ndarray,
    fine: np.ndarray,
    trial: int,
    k_train: int = 10,
    k_val: int = 2,
) -> tuple[dict[str, np.ndarray], dict]:
    """Construct a fixed-total `limited_k{k_train}` source-exposure manifest from a base `split_ids.npz`."""
    base_src, base_val = base_split["source_train"], base_split["source_validation"]
    dev_seen, dev_unseen = base_split["target_development_seen"], base_split["target_development_unseen"]
    all_pool_ids = np.unique(np.concatenate([base_split[k] for k in base_split if k.endswith("_target_pool")]))
    forbidden = np.unique(np.r_[base_src, base_val, dev_seen, dev_unseen, all_pool_ids, base_split["test_inventory"]])

    seen_per_class, unseen_per_class = 2, 3
    keep_seen_train = (400 - unseen_per_class * k_train) // seen_per_class
    keep_seen_val = (60 - unseen_per_class * k_val) // seen_per_class
    if keep_seen_train * seen_per_class + unseen_per_class * k_train != 400:
        raise ValueError(f"k_train={k_train} does not divide evenly into 400 per class")
    if keep_seen_val * seen_per_class + unseen_per_class * k_val != 60:
        raise ValueError(f"k_val={k_val} does not divide evenly into 60 per class")

    new_src_chunks, new_val_chunks, subtype_summary = [], [], []
    for coarse_id, class_name in THESIS_CLASSES.items():
        all_subtypes = np.unique(fine[coarse == coarse_id])
        seen_subtypes = np.unique(fine[base_src[coarse[base_src] == coarse_id]])
        unseen_subtypes = np.setdiff1d(all_subtypes, seen_subtypes)
        if len(seen_subtypes) != seen_per_class or len(unseen_subtypes) != unseen_per_class:
            raise ValueError(f"Unexpected seen/unseen subtype counts for class {class_name}")
        for st in sorted(seen_subtypes.tolist()):
            st_src = base_src[fine[base_src] == st][:keep_seen_train]
            st_val = base_val[fine[base_val] == st][:keep_seen_val]
            if len(st_src) != keep_seen_train or len(st_val) != keep_seen_val:
                raise ValueError(f"Insufficient seen rows for subtype {st}")
            new_src_chunks.append(st_src)
            new_val_chunks.append(st_val)
            subtype_summary.append({"coarse_class": class_name, "fine_id": int(st), "originally_seen": True,
                                    "source_train_count": len(st_src), "source_val_count": len(st_val)})
        for st in sorted(unseen_subtypes.tolist()):
            eligible_train_rows = np.flatnonzero(
                (fine[:TRAIN_SPLIT_SIZE] == st) & (coarse[:TRAIN_SPLIT_SIZE] == coarse_id)
            )
            spare = np.setdiff1d(eligible_train_rows, forbidden, assume_unique=False)
            if len(spare) < k_train + k_val:
                raise ValueError(f"Subtype {st} has only {len(spare)} spare rows (< {k_train + k_val} required)")
            rng = np.random.default_rng(np.random.SeedSequence([7310, int(trial), int(st)]))
            drawn = rng.permutation(spare)[: k_train + k_val]
            st_src, st_val = drawn[:k_train], drawn[k_train : k_train + k_val]
            new_src_chunks.append(st_src)
            new_val_chunks.append(st_val)
            subtype_summary.append({"coarse_class": class_name, "fine_id": int(st), "originally_seen": False,
                                    "source_train_count": len(st_src), "source_val_count": len(st_val),
                                    "spare_available": len(spare)})

    new_src = np.concatenate(new_src_chunks).astype(np.int64)
    new_val = np.concatenate(new_val_chunks).astype(np.int64)
    combined = np.r_[new_src, new_val, dev_seen, dev_unseen, all_pool_ids, base_split["test_inventory"]]
    if len(new_src) != 2000 or len(new_val) != 300 or len(np.unique(combined)) != len(combined):
        raise ValueError("Exposure split size or disjointness invariant failed")
    if new_src.max() >= TRAIN_SPLIT_SIZE or new_val.max() >= TRAIN_SPLIT_SIZE:
        raise ValueError("Official train/test boundary crossed")

    out_split = dict(base_split)
    out_split["source_train"] = new_src
    out_split["source_validation"] = new_val
    out_split["zero_exposure_source_train"] = base_src
    out_split["zero_exposure_source_validation"] = base_val
    meta = {
        "trial": int(trial),
        "variant": f"k{k_train}",
        "k_train_per_unseen_type": int(k_train),
        "k_val_per_unseen_type": int(k_val),
        "seen_train_per_type": int(keep_seen_train),
        "seen_val_per_type": int(keep_seen_val),
        "source_train_total": len(new_src),
        "source_val_total": len(new_val),
        "unseen_share_in_source_train": round((15 * k_train) / len(new_src), 4),
        "pools_identical_to_zero_exposure": True,
        "tests_identical_to_zero_exposure": True,
        "subtypes": subtype_summary,
    }
    return out_split, meta


def write_base_trial(dataset: Path, trial: int, output_root: Path, summary_root: Path) -> None:
    """Build and write `k0/trial_<trial>` manifests and verification tables."""
    fine, coarse, train_size, hashes = load_labels(dataset)
    designs, seen_types, inventory = build_design(fine, coarse, train_size, trial)
    rows = verify_and_summarise(designs, fine, coarse, train_size, seen_types)
    extra, drift_rows = thesis_conditions(designs, inventory, fine, coarse, seen_types, trial)
    input_ids, input_rows = matched_input_conditions(designs, fine, coarse, trial)

    trial_folder = Path("k0") / f"trial_{trial}"
    summary = summary_root / trial_folder
    manifests = output_root / trial_folder
    summary.mkdir(parents=True, exist_ok=True)
    manifests.mkdir(parents=True, exist_ok=True)

    with (summary / "class_and_subtype_counts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("rho", "split", "coarse_class", "fine_id", "seen_in_source", "count"))
        writer.writerows(rows)
    with (summary / "drift_class_counts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("condition", "split", "class", "original_count", "assigned_count", "changed_from_class"))
        writer.writerows(drift_rows)
    with (summary / "matched_input_counts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("condition", "split", "class", "images", "unseen_images"))
        writer.writerows(input_rows)
    (summary / "design_metadata.json").write_text(
        json.dumps(
            {
                "trial": trial,
                "parquet_sha256": hashes,
                "shift_levels": SHIFT_LEVELS,
                "inventory_counts": {k: len(v) for k, v in inventory.items()},
            },
            indent=2,
        )
        + "\n"
    )

    split_dict = {
        **{f"rho_{rho:g}_{part.lower().replace(' ', '_')}": ids for rho, parts in designs.items() for part, ids in zip(PARTS, parts, strict=True)},
        **inventory,
        **extra,
        **input_ids,
    }
    _save_npz(manifests / "split_ids.npz", split_dict)
    _save_npz(manifests / "update_development_main_pool_ids.npz", build_main_pool_manifest(split_dict))
    print(f"Trial {trial}: split_ids & update_development_main_pool_ids verified.", flush=True)


def write_exposure_trial(dataset: Path, trial: int, k_train: int, k_val: int, output_root: Path, summary_root: Path) -> None:
    """Build and write `k{k_train}/trial_<trial>` manifests from base `split_ids.npz`."""
    base_path = output_root / "k0" / f"trial_{trial}" / "split_ids.npz"
    if not base_path.exists():
        raise FileNotFoundError(f"Missing base split manifest: {base_path}")
    table = pq.read_table(dataset / "train-00000-of-00001.parquet", columns=["coarse_label", "fine_label"])
    coarse = np.pad(table["coarse_label"].to_numpy(), (0, TEST_SPLIT_SIZE), constant_values=-1)
    fine = np.pad(table["fine_label"].to_numpy(), (0, TEST_SPLIT_SIZE), constant_values=-1)
    with np.load(base_path) as z:
        base_split = {k: z[k] for k in z.files}
    lim_split, meta = build_limited_exposure_split(base_split, coarse, fine, trial, k_train=k_train, k_val=k_val)

    variant = f"k{k_train}"
    out_dir = output_root / variant / f"trial_{trial}"
    out_dir.mkdir(parents=True, exist_ok=True)
    _save_npz(out_dir / "split_ids.npz", lim_split)
    _save_npz(out_dir / "update_development_main_pool_ids.npz", build_main_pool_manifest(lim_split))
    sum_dir = summary_root / variant / f"trial_{trial}"
    sum_dir.mkdir(parents=True, exist_ok=True)
    (sum_dir / "design_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Trial {trial} ({variant}): source_train={meta['source_train_total']} verified.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data", help="Directory with train/test CIFAR-100 parquets")
    parser.add_argument("--trials", nargs="+", type=int, default=list(DEFAULT_TRIALS))
    parser.add_argument("--exposures", nargs="+", type=int, default=[0], choices=[0, 10, 20],
                        help="Exposure levels k_train per unseen type (0=base design, 10, 20)")
    parser.add_argument("--output-root", type=Path, default=ROOT / "results/splits")
    parser.add_argument("--summary-root", type=Path, default=ROOT / "results/summary/splits")
    args = parser.parse_args()

    for trial in args.trials:
        if 0 in args.exposures:
            write_base_trial(args.dataset, trial, args.output_root, args.summary_root)
        for k_train in args.exposures:
            if k_train > 0:
                write_exposure_trial(args.dataset, trial, k_train, EXPOSURE_SETTINGS[k_train], args.output_root, args.summary_root)


if __name__ == "__main__":
    main()
