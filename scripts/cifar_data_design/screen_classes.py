"""Compare all CIFAR coarse classes on frozen features using official training rows only."""

import argparse
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from scripts.cifar_data_design.generate import THESIS_CLASSES

HISTORICAL_CLASSES = (1, 2, 6, 7, 14, 15, 17)

COARSE_NAMES = (
    "Aquatic mammals", "Fish", "Flowers", "Food containers", "Fruit and vegetables",
    "Household electrical devices", "Furniture", "Insects", "Large carnivores",
    "Large outdoor man-made things", "Large outdoor natural scenes", "Large omnivores and herbivores",
    "Medium mammals", "Non-insect invertebrates", "People", "Reptiles", "Small mammals",
    "Trees", "Vehicles 1", "Vehicles 2",
)


def screen(cache):
    metadata = json.loads(cache.with_suffix(".json").read_text())
    with cache.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != metadata["cache_sha256"]:
        raise ValueError("Feature-cache hash does not match its metadata")
    with np.load(cache) as saved:
        train = saved["is_train"]
        fine, coarse = saved["fine"][train], saved["coarse"][train]
        features = saved["cls"][train].astype(np.float32)
    features /= np.linalg.norm(features, axis=1, keepdims=True)
    if not np.isfinite(features).all() or not np.array_equal(np.bincount(fine), np.full(100, 500)):
        raise ValueError("Invalid features or official training counts")

    subtype_centres = np.stack([features[fine == kind].mean(axis=0) for kind in range(100)])
    subtype_centres /= np.linalg.norm(subtype_centres, axis=1, keepdims=True)
    similarities = subtype_centres @ subtype_centres.T
    geometry = []
    compact_scopes = {
        "compact_3": (1, 6, 15),
        "compact_4": (1, 2, 6, 15),
        "compact_5": (1, 2, 6, 7, 15),
        "compact_6": (1, 2, 6, 7, 14, 15),
        "current_7": HISTORICAL_CLASSES,
        "all_20": tuple(range(20)),
    }
    for scope, labels in compact_scopes.items():
        for label in labels:
            types = np.unique(fine[coarse == label])
            other_labels = [candidate for candidate in labels if candidate != label]
            outside = np.unique(fine[np.isin(coarse, other_labels)])
            for pair in combinations(types, 2):
                for held in np.setdiff1d(types, pair):
                    own = float(similarities[held, list(pair)].max())
                    other = float(similarities[held, outside].max())
                    geometry.append((scope, COARSE_NAMES[label], *map(int, pair), int(held),
                                     own, other, own - other))

    rows = []
    for trial in range(6960, 6970):
        rng = np.random.default_rng(trial)
        centres, evaluations = [], []
        for label in range(20):
            types = rng.permutation(np.unique(fine[coarse == label]))
            if len(types) != 5:
                raise ValueError(f"Unexpected number of fine types for class {label}")
            orders = [rng.permutation(np.flatnonzero(fine == kind)) for kind in types]
            centres.append(features[np.concatenate([ids[:80] for ids in orders[:2]])].mean(axis=0))
            seen = np.concatenate([ids[80:110] for ids in orders[:2]])
            unseen = np.concatenate([ids[:40] for ids in orders[2:]])
            evaluations.append((seen, unseen))
        centres = np.stack(centres)
        centres /= np.linalg.norm(centres, axis=1, keepdims=True)
        subset = np.array(HISTORICAL_CLASSES)
        for label, (seen, unseen) in enumerate(evaluations):
            for scope, classes in (("all_20", np.arange(20)), ("current_7", subset)):
                if label not in classes:
                    continue
                for split, ids in (("seen", seen), ("unseen", unseen)):
                    predictions = classes[(features[ids] @ centres[classes].T).argmax(axis=1)]
                    rows.append((trial, scope, COARSE_NAMES[label], split, len(ids),
                                 float(np.mean(predictions == label))))
    return rows, geometry


def plot_class_geometry(geometry, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    all_classes = {
        name: sum(row[-1] < 0 for row in geometry if row[0] == "all_20" and row[1] == name)
        for name in COARSE_NAMES
    }
    selected = set(THESIS_CLASSES.values())
    names = sorted(all_classes, key=all_classes.get)
    fig, ax = plt.subplots(figsize=(9, 7))
    bars = ax.barh(names, [all_classes[name] for name in names],
                   color=["#356e94" if name in selected else "#aeb8bf" for name in names])
    ax.bar_label(bars, padding=3, fontsize=8)
    ax.set(xlim=(0, 31), xlabel="Held-type comparisons with a closer competing class (out of 30)",
           title="CIFAR-100 class screening in frozen DINOv2 features")
    ax.text(.99, .02, "Blue: selected thesis classes", ha="right", transform=ax.transAxes, fontsize=9)
    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("feature_cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows, geometry = screen(args.feature_cache)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("trial", "scope", "class", "split", "images", "accuracy"))
        writer.writerows(rows)
    columns = ("class", "seen_fine_id_1", "seen_fine_id_2", "held_fine_id",
               "nearest_seen_cosine", "nearest_other_class_cosine", "cosine_margin")
    with args.output.with_name("subtype_pair_geometry.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(row[1:] for row in geometry if row[0] == "all_20")
    with args.output.with_name("compact_scope_geometry.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("scope", *columns))
        writer.writerows(row for row in geometry if row[0] != "all_20")
    root = Path(__file__).resolve().parents[2]
    plot_class_geometry(geometry, root / "figures/cifar_data_design/class_screen/subtype_overlap.png")


if __name__ == "__main__":
    main()
