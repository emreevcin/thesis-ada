#!/usr/bin/env python3
"""Generate and verify Stage 3 Partial Unseen Exposure (`limited_k10`) manifests (D-20).

Protocol (`fixed_total` composition, matching archive `shift_constructions.py:_composition`):
- Holds total source training size fixed at N_S = 2,000 (400 per coarse class) and source
  validation size fixed at N_val = 300 (60 per coarse class).
- For each of the 5 coarse classes (2 seen fine types + 3 unseen fine types):
  * Each of the 3 initially unseen fine types contributes k_train = 10 training images and
    k_val = 2 validation images, drawn deterministically from that fine type's unused
    `target_inventory` rows (outside every target pool, development evaluation, and test split).
  * Each of the 2 seen fine types retains its first 185 source-training images (2 * 185 + 3 * 10 = 400)
    and its first 27 source-validation images (2 * 27 + 3 * 2 = 60).
- All target pools (`rho_0`, `rho_0.6`, `rho_1`, etc.), development evaluations (`200 seen + 1,000 unseen`),
  and official test sets (`test_inventory`, `rho_*_test`) remain 100% bit-for-bit identical to the
  zero-exposure trial.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from scripts.cifar_data_design.development_main_pool_manifest import build as build_option_b
from scripts.cifar_data_design.generate import THESIS_CLASSES

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRIALS = (*range(6960, 6965), *range(76960, 76968))


def build_limited_exposure_split(
    base_split: dict[str, np.ndarray],
    coarse: np.ndarray,
    fine: np.ndarray,
    trial: int,
    k_train: int = 10,
    k_val: int = 2,
) -> tuple[dict[str, np.ndarray], dict]:
    """Construct a fixed-total `limited_k10` split manifest from a verified zero-exposure `split_ids.npz`."""
    base_src = base_split["source_train"]
    base_val = base_split["source_validation"]
    dev_seen = base_split["target_development_seen"]
    dev_unseen = base_split["target_development_unseen"]

    # Collect all pool IDs across all conditions to guarantee zero overlap with any pool
    pool_keys = [k for k in base_split if k.endswith("_target_pool")]
    all_pool_ids = np.unique(np.concatenate([base_split[k] for k in pool_keys]))
    forbidden = np.unique(np.r_[base_src, base_val, dev_seen, dev_unseen, all_pool_ids, base_split["test_inventory"]])

    seen_per_class = 2
    unseen_per_class = 3
    keep_seen_train = (400 - unseen_per_class * k_train) // seen_per_class
    keep_seen_val = (60 - unseen_per_class * k_val) // seen_per_class
    if keep_seen_train * seen_per_class + unseen_per_class * k_train != 400:
        raise ValueError(f"k_train={k_train} does not divide evenly into 400 per class")
    if keep_seen_val * seen_per_class + unseen_per_class * k_val != 60:
        raise ValueError(f"k_val={k_val} does not divide evenly into 60 per class")

    new_src_chunks = []
    new_val_chunks = []
    subtype_summary = []

    for coarse_id, class_name in THESIS_CLASSES.items():
        all_subtypes = np.unique(fine[coarse == coarse_id])
        seen_subtypes = np.unique(fine[base_src[coarse[base_src] == coarse_id]])
        unseen_subtypes = np.setdiff1d(all_subtypes, seen_subtypes)
        if len(seen_subtypes) != seen_per_class or len(unseen_subtypes) != unseen_per_class:
            raise ValueError(f"Unexpected seen/unseen subtype counts for class {class_name}")

        # 1. Retain prefix of seen subtypes
        for st in sorted(seen_subtypes.tolist()):
            st_src = base_src[fine[base_src] == st][:keep_seen_train]
            st_val = base_val[fine[base_val] == st][:keep_seen_val]
            if len(st_src) != keep_seen_train or len(st_val) != keep_seen_val:
                raise ValueError(f"Insufficient seen rows for subtype {st}")
            new_src_chunks.append(st_src)
            new_val_chunks.append(st_val)
            subtype_summary.append(
                dict(
                    coarse_class=class_name,
                    fine_id=int(st),
                    originally_seen=True,
                    source_train_count=int(len(st_src)),
                    source_val_count=int(len(st_val)),
                )
            )

        # 2. Draw k_train + k_val from unused training-parquet rows of each unseen subtype
        for st in sorted(unseen_subtypes.tolist()):
            eligible_train_rows = np.flatnonzero((fine[:50000] == st) & (coarse[:50000] == coarse_id))
            spare = np.setdiff1d(eligible_train_rows, forbidden, assume_unique=False)
            if len(spare) < k_train + k_val:
                raise ValueError(
                    f"Subtype {st} has only {len(spare)} spare rows (< {k_train + k_val} required)"
                )
            rng = np.random.default_rng(np.random.SeedSequence([7310, int(trial), int(st)]))
            drawn = rng.permutation(spare)[: k_train + k_val]
            st_src, st_val = drawn[:k_train], drawn[k_train : k_train + k_val]
            new_src_chunks.append(st_src)
            new_val_chunks.append(st_val)
            subtype_summary.append(
                dict(
                    coarse_class=class_name,
                    fine_id=int(st),
                    originally_seen=False,
                    source_train_count=int(len(st_src)),
                    source_val_count=int(len(st_val)),
                    spare_available=int(len(spare)),
                )
            )

    new_src = np.concatenate(new_src_chunks).astype(np.int64)
    new_val = np.concatenate(new_val_chunks).astype(np.int64)

    # Structural verification
    if len(new_src) != 2000 or len(new_val) != 300:
        raise ValueError(f"Invalid totals: len(new_src)={len(new_src)}, len(new_val)={len(new_val)}")
    combined_check = np.r_[new_src, new_val, dev_seen, dev_unseen, all_pool_ids, base_split["test_inventory"]]
    if len(np.unique(combined_check)) != len(combined_check):
        raise ValueError("Overlap detected between limited_k10 source/val and pools/evaluation/test")
    if new_src.max() >= 50000 or new_val.max() >= 50000:
        raise ValueError("Official train/test boundary crossed in limited_k10")

    out_split = dict(base_split)
    out_split["source_train"] = new_src
    out_split["source_validation"] = new_val
    out_split["zero_exposure_source_train"] = base_src
    out_split["zero_exposure_source_validation"] = base_val

    meta = dict(
        trial=int(trial),
        variant=f"limited_k{k_train}",
        k_train_per_unseen_type=int(k_train),
        k_val_per_unseen_type=int(k_val),
        seen_train_per_type=int(keep_seen_train),
        seen_val_per_type=int(keep_seen_val),
        source_train_total=int(len(new_src)),
        source_val_total=int(len(new_val)),
        unseen_share_in_source_train=round((15 * k_train) / len(new_src), 4),
        pools_identical_to_zero_exposure=True,
        tests_identical_to_zero_exposure=True,
        subtypes=subtype_summary,
    )
    return out_split, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_parquet", type=Path)
    parser.add_argument("--trials", nargs="+", type=int, default=list(DEFAULT_TRIALS))
    parser.add_argument("--k-train", type=int, default=10)
    parser.add_argument("--k-val", type=int, default=2)
    args = parser.parse_args()

    table = pq.read_table(args.train_parquet, columns=["coarse_label", "fine_label"])
    coarse = table["coarse_label"].to_numpy()
    fine = table["fine_label"].to_numpy()
    # Pad to 60,000 so indexing by test_inventory (>=50000) is safe if needed, though only <50000 is indexed
    coarse_pad = np.pad(coarse, (0, 10000), constant_values=-1)
    fine_pad = np.pad(fine, (0, 10000), constant_values=-1)

    variant_name = f"limited_k{args.k_train}"
    for trial in args.trials:
        base_path = ROOT / f"results/cifar_data_design/thesis/trial_{trial}/split_ids.npz"
        if not base_path.exists():
            raise FileNotFoundError(f"Missing base split manifest: {base_path}")
        with np.load(base_path) as z:
            base_split = {k: z[k] for k in z.files}

        lim_split, meta = build_limited_exposure_split(
            base_split, coarse_pad, fine_pad, trial, k_train=args.k_train, k_val=args.k_val
        )
        out_dir = ROOT / f"results/cifar_data_design/{variant_name}/trial_{trial}"
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / "split_ids.npz", **lim_split)

        option_b = build_option_b(lim_split)
        np.savez_compressed(out_dir / "update_development_main_pool_ids.npz", **option_b)

        sum_dir = ROOT / f"results/summary/cifar_data_design/{variant_name}/trial_{trial}"
        sum_dir.mkdir(parents=True, exist_ok=True)
        (sum_dir / "design_metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(
            f"Trial {trial} ({variant_name}): source_train={meta['source_train_total']} "
            f"(seen={meta['seen_train_per_type']}x10, unseen={meta['k_train_per_unseen_type']}x15), "
            f"source_val={meta['source_val_total']} — all disjointness checks passed."
        )


if __name__ == "__main__":
    main()
