"""Audit archive trial IDs, reserve 10 unused confirmation repeats (7000-7009), and verify their splits.

Owner decision D-17 (item 7):
  - Audit ~/Projects/active_learning_pipeline and thesis-ada for all previously used trial IDs / seeds.
  - Reserve 10 unused confirmation repeat IDs distinct from development repeats 6960-6969.
  - Generate their CIFAR-100 5-class split manifests, run all structural / boundary / rotation checks,
    and measure finite-inventory overlap between development and confirmation repeats.
"""

import csv
import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

from scripts.cifar_data_design.generate import (
    HETEROGENEOUS_SHARES,
    PARTS,
    SHIFT_LEVELS,
    THESIS_CLASSES,
    build_design,
    load_labels,
    matched_input_conditions,
    thesis_conditions,
    verify_and_summarise,
)

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = Path.home() / "Projects/active_learning_pipeline"
DEVELOPMENT_TRIALS = tuple(range(6960, 6970))
CONFIRMATION_TRIALS = tuple(range(76960, 76970))


def scan_archive_trial_ids(archive_root: Path) -> dict:
    """Scan archive and repo code/config/notes/docs and all directory/file names for trial/seed IDs."""
    trial_pattern = re.compile(
        r"(?:trial|trials|seed|seeds|repeat|repeats|split_\d+)[_\-\s:=]+(\d{2,6})\b",
        re.IGNORECASE,
    )
    candidate_pattern = re.compile(
        r"(?<![.\w])(" + "|".join(str(t) for t in CONFIRMATION_TRIALS) + r")(?![.\w])"
    )
    sixty_nine_pattern = re.compile(r"(?<![.\w])(69\d\d)(?![.\w])")
    found_named = set()
    found_69xx = set()
    found_candidates_in_code_or_docs = set()
    scanned_files = 0
    exts = {".py", ".sh", ".md", ".json", ".yaml", ".yml", ".toml"}
    skip_dirs = {".venv", ".git", "__pycache__", ".pytest_cache", ".cache", "wandb", "node_modules", "image"}
    for base in (archive_root, ROOT):
        if not base.exists():
            continue
        for root_str, dirs, files in os.walk(base):
            dirs[:] = [d for d in dirs if d not in skip_dirs]
            root_path = Path(root_str)
            for d in dirs:
                for m in trial_pattern.finditer(d):
                    found_named.add(int(m.group(1)))
                for m in candidate_pattern.finditer(d):
                    found_candidates_in_code_or_docs.add(int(m.group(1)))
                for m in sixty_nine_pattern.finditer(d):
                    found_69xx.add(int(m.group(1)))
            for fname in files:
                for m in trial_pattern.finditer(fname):
                    found_named.add(int(m.group(1)))
                for m in candidate_pattern.finditer(fname):
                    found_candidates_in_code_or_docs.add(int(m.group(1)))
                for m in sixty_nine_pattern.finditer(fname):
                    found_69xx.add(int(m.group(1)))
                fpath = root_path / fname
                if fpath.suffix in exts and fpath.resolve() != Path(__file__).resolve():
                    try:
                        if fpath.stat().st_size < 500_000:
                            scanned_files += 1
                            text = fpath.read_text(errors="ignore")
                            for m in trial_pattern.finditer(text):
                                found_named.add(int(m.group(1)))
                            for m in candidate_pattern.finditer(text):
                                found_candidates_in_code_or_docs.add(int(m.group(1)))
                            for m in sixty_nine_pattern.finditer(text):
                                found_69xx.add(int(m.group(1)))
                    except OSError:
                        pass
    overlap_with_confirmation = sorted((found_named | found_candidates_in_code_or_docs) & set(CONFIRMATION_TRIALS))
    return {
        "scanned_files": scanned_files,
        "archive_named_trials_and_seeds": sorted(found_named),
        "archive_69xx_found_in_code_and_docs": sorted(found_69xx),
        "confirmation_trials_reserved": list(CONFIRMATION_TRIALS),
        "confirmation_overlap_with_archive": overlap_with_confirmation,
    }


def generate_and_verify_confirmation_splits(dataset: Path) -> dict:
    fine, coarse, train_size, hashes = load_labels(dataset)
    classes = list(THESIS_CLASSES)
    per_trial = []
    for trial in CONFIRMATION_TRIALS:
        designs, seen_types, inventory = build_design(fine, coarse, train_size, trial)
        rows = verify_and_summarise(designs, fine, coarse, train_size, seen_types)
        matched_ids, matched_rows = matched_input_conditions(designs, fine, coarse, trial)
        extra_ids, extra_rows = thesis_conditions(designs, inventory, fine, coarse, seen_types, trial)

        out_dir = ROOT / f"results/cifar_data_design/thesis/trial_{trial}"
        summary_dir = ROOT / f"results/summary/cifar_data_design/thesis/trial_{trial}"
        out_dir.mkdir(parents=True, exist_ok=True)
        summary_dir.mkdir(parents=True, exist_ok=True)

        arrays = {
            **{
                f"rho_{rho:g}_{part.lower().replace(' ', '_')}": ids
                for rho, parts in designs.items()
                for part, ids in zip(PARTS, parts)
            },
            **inventory,
            **extra_ids,
            **matched_ids,
        }
        split_path = out_dir / "split_ids.npz"
        np.savez_compressed(split_path, **arrays)
        for filename, header, table_rows in (
            ("class_and_subtype_counts.csv", ("rho", "split", "coarse_class", "fine_id", "seen_in_source", "count"), rows),
            ("drift_class_counts.csv", ("condition", "split", "class", "original_count", "assigned_count", "changed_from_class"), extra_rows),
            ("matched_input_counts.csv", ("condition", "split", "class", "images", "unseen_images"), matched_rows),
        ):
            with (summary_dir / filename).open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(header)
                writer.writerows(table_rows)
        metadata = {
            "trial": trial,
            "role": "confirmation",
            "parquet_sha256": hashes,
            "shift_levels": SHIFT_LEVELS,
            "inventory_counts": {key: len(ids) for key, ids in inventory.items()},
            "classes": THESIS_CLASSES,
            "seen_fine_types": {THESIS_CLASSES[k]: sorted(v) for k, v in seen_types.items()},
            "class_dependent_unseen_shares": {
                THESIS_CLASSES[c]: float(s)
                for c, s in zip(classes, np.roll(HETEROGENEOUS_SHARES, trial % len(classes)))
            },
            "label_shift_changed_class": THESIS_CLASSES[classes[trial % len(classes)]],
            "split_ids_sha256": hashlib.sha256(split_path.read_bytes()).hexdigest(),
        }
        (summary_dir / "design_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        per_trial.append(metadata)

    # Check rotation balance across the 10 confirmation trials
    changed_classes = [t["label_shift_changed_class"] for t in per_trial]
    for name in THESIS_CLASSES.values():
        if changed_classes.count(name) != 2:
            raise ValueError(f"Confirmation class rotation unbalanced for {name}: {changed_classes}")

    # Measure seen-subtype set overlap and source/pool image overlap against development trials 6960-6969
    dev_sources = {}
    for d_trial in DEVELOPMENT_TRIALS:
        with np.load(ROOT / f"results/cifar_data_design/thesis/trial_{d_trial}/split_ids.npz") as m:
            dev_sources[d_trial] = set(m["source_train"].tolist())
    conf_sources = {}
    for c_trial in CONFIRMATION_TRIALS:
        with np.load(ROOT / f"results/cifar_data_design/thesis/trial_{c_trial}/split_ids.npz") as m:
            conf_sources[c_trial] = set(m["source_train"].tolist())
            for d_trial, d_set in dev_sources.items():
                if d_set == conf_sources[c_trial]:
                    raise ValueError(f"Confirmation trial {c_trial} duplicates development trial {d_trial}")

    cross_overlaps = [
        len(conf_sources[c] & dev_sources[d])
        for c in CONFIRMATION_TRIALS
        for d in DEVELOPMENT_TRIALS
    ]
    within_conf_overlaps = [
        len(conf_sources[c1] & conf_sources[c2])
        for i, c1 in enumerate(CONFIRMATION_TRIALS)
        for c2 in CONFIRMATION_TRIALS[i + 1:]
    ]
    return {
        "confirmation_trials": per_trial,
        "rotation_counts_per_class": {name: changed_classes.count(name) for name in THESIS_CLASSES.values()},
        "source_train_size": 2000,
        "cross_dev_conf_source_overlap_median": float(np.median(cross_overlaps)),
        "cross_dev_conf_source_overlap_min": int(np.min(cross_overlaps)),
        "cross_dev_conf_source_overlap_max": int(np.max(cross_overlaps)),
        "within_conf_source_overlap_median": float(np.median(within_conf_overlaps)),
        "within_conf_source_overlap_min": int(np.min(within_conf_overlaps)),
        "within_conf_source_overlap_max": int(np.max(within_conf_overlaps)),
    }


def _find_cifar100_dir() -> Path:
    candidates = [
        *ARCHIVE.glob("image/.cache/hf/datasets--uoft-cs--cifar100/snapshots/*/cifar100"),
        *Path.home().glob(".cache/huggingface/hub/datasets--uoft-cs--cifar100/snapshots/*/cifar100"),
        *(ROOT / "data").glob("**/cifar100"),
    ]
    if candidates:
        return candidates[0]
    raise FileNotFoundError("cifar100 dataset directory not found.")


def main():
    dataset = _find_cifar100_dir()
    audit = scan_archive_trial_ids(ARCHIVE)
    if audit["confirmation_overlap_with_archive"]:
        raise RuntimeError(f"Confirmation trials collided with archive: {audit['confirmation_overlap_with_archive']}")
    splits = generate_and_verify_confirmation_splits(dataset)
    out_dir = ROOT / "results/summary/cifar_data_design/confirmation_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {**audit, **splits}
    (out_dir / "confirmation_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "scanned_files": report["scanned_files"],
        "archive_69xx_found_in_code_and_docs": report["archive_69xx_found_in_code_and_docs"],
        "confirmation_trials_reserved": report["confirmation_trials_reserved"],
        "confirmation_overlap_with_archive": report["confirmation_overlap_with_archive"],
        "rotation_counts_per_class": report["rotation_counts_per_class"],
        "cross_dev_conf_source_overlap_median": report["cross_dev_conf_source_overlap_median"],
        "within_conf_source_overlap_median": report["within_conf_source_overlap_median"],
    }, indent=2))


if __name__ == "__main__":
    main()
