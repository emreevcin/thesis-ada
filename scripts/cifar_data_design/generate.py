"""Build and verify the five-class CIFAR-100 thesis dataset."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


THESIS_CLASSES = {1: "Fish", 2: "Flowers", 6: "Furniture", 7: "Insects", 15: "Reptiles"}
THESIS_TEST_PER_CLASS = {0.0: 200, 0.6: 500, 1.0: 300}
SHIFT_LEVELS = (0.0, 0.6, 1.0)
HETEROGENEOUS_SHARES = (0.0, 0.4, 0.7, 0.9, 1.0)
PARTS = ("Source train", "Source validation", "Target pool", "Test")


def load_labels(dataset):
    tables, hashes = [], {}
    for split, size in (("train", 500), ("test", 100)):
        path = dataset / f"{split}-00000-of-00001.parquet"
        with path.open("rb") as stream:
            hashes[split] = hashlib.file_digest(stream, "sha256").hexdigest()
        table = pq.read_table(path, columns=["fine_label", "coarse_label"])
        fine, coarse = (table[name].to_numpy() for name in ("fine_label", "coarse_label"))
        if not np.array_equal(np.bincount(fine), np.full(100, size)):
            raise ValueError(f"Unexpected fine-class counts in {path}")
        if not np.array_equal(np.bincount(coarse), np.full(20, 5 * size)):
            raise ValueError(f"Unexpected coarse-class counts in {path}")
        tables.append((fine, coarse))
    fine, coarse = (np.concatenate(column) for column in zip(*tables))
    return fine, coarse, len(tables[0][0]), hashes


def draw_group(orders, types, total, offset=0):
    """Split a count across types as evenly as integer counts allow."""
    base, extra = divmod(total, len(types))
    slices = []
    for position, subtype in enumerate(types):
        count = base + int(position < extra)
        rows = orders[int(subtype)][offset:offset + count]
        if len(rows) != count:
            raise ValueError(f"Too few images for fine type {subtype}")
        slices.append(rows)
    return np.concatenate(slices)


def build_design(fine, coarse, train_size, trial):
    rng = np.random.default_rng(trial)
    designs = {rho: [[] for _ in PARTS] for rho in SHIFT_LEVELS}
    seen_types = {}
    development_seen, development_unseen = [], []
    train_per_type, val_per_type, development_per_seen_type = 200, 30, 20
    seen_pool_offset = train_per_type + val_per_type + development_per_seen_type
    for label in THESIS_CLASSES:
        types = np.unique(fine[coarse == label])
        if len(types) != 5 or any(np.any(coarse[fine == subtype] != label) for subtype in types):
            raise ValueError(f"Invalid fine-to-coarse mapping for class {label}")
        seen, unseen = np.split(rng.permutation(types), [2])
        seen_types[label] = set(seen.tolist())
        orders = {int(k): rng.permutation(np.flatnonzero(fine[:train_size] == k)) for k in types}
        test_orders = {int(k): rng.permutation(np.flatnonzero(fine[train_size:] == k) + train_size)
                       for k in types}
        source_train = draw_group(orders, seen, 2 * train_per_type)
        source_val = draw_group(orders, seen, 2 * val_per_type, offset=train_per_type)
        development_seen.append(draw_group(orders, seen, 2 * development_per_seen_type, offset=train_per_type + val_per_type))
        development_unseen.append(draw_group(orders, unseen, 200, offset=200))
        for rho, parts in designs.items():
            test_size = THESIS_TEST_PER_CLASS[rho]
            pool_new, test_new = round(500 * rho), round(test_size * rho)
            pool = np.r_[draw_group(orders, seen, 500 - pool_new, offset=seen_pool_offset),
                         draw_group(orders, unseen, pool_new)]
            test = np.r_[draw_group(test_orders, seen, test_size - test_new),
                         draw_group(test_orders, unseen, test_new)]
            for chunks, ids in zip(parts, (source_train, source_val, pool, test)):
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
    inventory = dict(source_train=train, source_validation=val, target_development_seen=dev_seen,
                     target_development_unseen=dev_unseen, target_inventory=target, test_inventory=test)
    assigned = np.concatenate(list(inventory.values()))
    if not np.array_equal(np.sort(assigned), eligible):
        raise ValueError("Inventory does not partition all eligible images")
    for _, _, pool_ids, test_ids in designs.values():
        if not np.isin(pool_ids, target).all() or not np.isin(test_ids, test).all():
            raise ValueError("Condition draw lies outside its inventory")
    return designs, seen_types, inventory


def verify_and_summarise(designs, fine, coarse, train_size, seen_types):
    rows = []
    reference_source = designs[0.0][:2]
    for rho, parts in designs.items():
        if not all(np.array_equal(ids, ref) for ids, ref in zip(parts[:2], reference_source)):
            raise ValueError(f"Source split changed at rho={rho}")
        all_ids = np.concatenate(parts)
        if len(np.unique(all_ids)) != len(all_ids):
            raise ValueError(f"Duplicate or overlapping image IDs at rho={rho}")
        if np.any(np.concatenate(parts[:3]) >= train_size) or np.any(parts[3] < train_size):
            raise ValueError(f"Official train/test boundary crossed at rho={rho}")
        sizes = (400, 60, 500, THESIS_TEST_PER_CLASS[rho])
        for part_index, (name, ids, per_class) in enumerate(zip(PARTS, parts, sizes)):
            expected_unseen = 0 if part_index < 2 else round(per_class * rho)
            for label, class_name in THESIS_CLASSES.items():
                types = np.unique(fine[coarse == label])
                counts = np.bincount(fine[ids[coarse[ids] == label]], minlength=100)
                unseen = sum(counts[k] for k in types if k not in seen_types[label])
                if counts.sum() != per_class or unseen != expected_unseen:
                    raise ValueError(f"Unexpected counts for {name}, {class_name}, rho={rho}")
                for subtype in types:
                    rows.append((rho, name, class_name, int(subtype),
                                 bool(subtype in seen_types[label]), int(counts[subtype])))
    return rows


def matched_input_conditions(designs, fine, coarse, trial):
    """Compare uniform and class-dependent shift at the same global exposure."""
    classes = list(THESIS_CLASSES)
    # Rotate the severity slots so each class sees the same mix every five trials.
    levels = np.roll(HETEROGENEOUS_SHARES, trial % len(classes))
    outputs, rows = {}, []
    for part, index, per_class in (("target_pool", 2, 500), ("test", 3, 200)):
        familiar, novel = (designs[rho][index] for rho in (0.0, 1.0))
        for condition, shares in (
            ("input_matched_uniform", np.full(len(classes), .6)),
            ("input_class_dependent", levels),
        ):
            chunks = []
            for label, share in zip(classes, shares):
                seen_ids = familiar[coarse[familiar] == label]
                unseen_ids = novel[coarse[novel] == label]
                # Keep the fine-type order and image order of the original draws.
                seen = list(dict.fromkeys(fine[seen_ids]))
                unseen = list(dict.fromkeys(fine[unseen_ids]))
                orders = {kind: ids[fine[ids] == kind]
                          for kinds, ids in ((seen, seen_ids), (unseen, unseen_ids))
                          for kind in kinds}
                n_unseen = round(per_class * share)
                ids = np.r_[draw_group(orders, seen, per_class - n_unseen),
                            draw_group(orders, unseen, n_unseen)]
                measured = int(np.isin(ids, unseen_ids).sum())
                if len(ids) != per_class or measured != n_unseen:
                    raise ValueError(f"Incorrect class mixture for {condition}/{part}/{label}")
                chunks.append(ids)
                rows.append((condition, part, THESIS_CLASSES[label], len(ids), measured))
            ids = np.concatenate(chunks)
            if len(np.unique(ids)) != len(ids) or np.isin(ids, novel).sum() != round(.6 * len(ids)):
                raise ValueError(f"Invalid matched shift for {condition}/{part}")
            if condition == "input_matched_uniform" and part == "target_pool":
                if not np.array_equal(ids, designs[.6][index]):
                    raise ValueError("Matched uniform pool differs from the existing uniform pool")
            if condition == "input_matched_uniform" and part == "test":
                if not np.isin(ids, designs[.6][index]).all():
                    raise ValueError("Matched uniform test must be a subset of the existing uniform test")
            outputs[f"{condition}_{part}"] = ids
    return outputs, rows


def thesis_conditions(designs, inventory, fine, coarse, seen_types, trial):
    """Derive target-only prior shift and a prior-preserving label-rule change."""
    _, _, pool, test = designs[0.0]
    classes = np.array(list(THESIS_CLASSES))
    rare = classes[trial % len(classes)]
    exchange = {1: min(seen_types[1]), 15: min(seen_types[15])}
    extra, rows = {}, []
    for part, base, majority in (("target_pool", pool, 500), ("test", test, 200)):
        label_counts = {}
        for ratio in (2, 5, 10):
            for direction in ("rare", "common"):
                counts = (np.where(classes == rare, majority // ratio, majority) if direction == "rare"
                          else np.where(classes == rare, majority, majority // ratio))
                if counts.sum() % len(classes) == 0 and counts.sum() // len(classes) % 2 == 0:
                    control = np.full(len(classes), counts.sum() // len(classes))
                else:
                    # Spread the remainder in pairs to preserve the 50/50 fine-type split.
                    control = np.full(len(classes), 2 * (counts.sum() // (2 * len(classes))))
                    order = np.roll(np.arange(len(classes)), trial % len(classes))
                    control[order[:(counts.sum() - control.sum()) // 2]] += 2
                label_counts[f"label_{direction}_{ratio}"] = counts
                label_counts[f"label_{direction}_{ratio}_control"] = control
        condition_counts = {**label_counts, "posterior_control": np.full(len(classes), majority),
                            "posterior_swap": np.full(len(classes), majority)}
        for condition, counts in condition_counts.items():
            if condition.startswith("label"):
                ids = np.concatenate([
                    draw_group({kind: base[fine[base] == kind] for kind in seen_types[label]},
                               sorted(seen_types[label]), int(count))
                    for label, count in zip(classes, counts)
                ])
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
                rows.append((condition, part, name, int(np.sum(original == label)),
                             int(np.sum(assigned == label)),
                             int(np.sum((original == label) & (assigned != original)))))
    for kind in ("seen", "unseen"):
        ids = inventory[f"target_development_{kind}"]
        for part, fraction in (("pool", 0), ("evaluation", 1)):
            extra[f"development_{kind}_{part}"] = np.concatenate([
                np.split(ids[fine[ids] == subtype], [len(ids[fine[ids] == subtype]) // 2])[fraction]
                for subtype in np.unique(fine[ids])
            ])
    return extra, rows


def update_development_manifest(designs, fine, coarse, trial):
    """Reserve labelled evaluation rows in a development-only trial."""
    classes = np.array(list(THESIS_CLASSES))
    chosen = classes[trial % len(classes)]
    outputs = {}
    seen_pool, unseen_pool = designs[0.0][2], designs[1.0][2]
    endpoints = {}
    for name, ids in (("seen", seen_pool), ("unseen", unseen_pool)):
        per_type = {int(kind): ids[fine[ids] == kind] for kind in dict.fromkeys(fine[ids])}
        train_orders = {}
        evaluation = []
        for label in classes:
            kinds = [kind for kind, rows in per_type.items() if coarse[rows[0]] == label]
            held = draw_group(per_type, kinds, 100)
            evaluation.append(held)
            for kind in kinds:
                rows = per_type[kind]
                train_orders[kind] = rows[~np.isin(rows, held)]
        endpoints[name] = train_orders
        outputs[f"{name}_evaluation"] = np.concatenate(evaluation)
    for rho in SHIFT_LEVELS:
        chunks = []
        for label in classes:
            groups = [sorted((kind for kind, ids in orders.items() if coarse[ids[0]] == label),
                             key=lambda kind: -len(orders[kind]))
                      for orders in endpoints.values()]
            n_unseen = round(400 * rho)
            chunks.append(np.r_[draw_group(endpoints["seen"], groups[0], 400 - n_unseen),
                                draw_group(endpoints["unseen"], groups[1], n_unseen)])
        outputs[f"input_rho_{rho:g}_pool"] = np.concatenate(chunks)
    for ratio in (2, 5, 10):
        for direction in ("rare", "common"):
            counts = (np.where(classes == chosen, 400 // ratio, 400) if direction == "rare"
                      else np.where(classes == chosen, 400, 400 // ratio))
            outputs[f"label_{direction}_{ratio}_pool"] = np.concatenate([
                draw_group(endpoints["seen"],
                           [kind for kind, ids in endpoints["seen"].items() if coarse[ids[0]] == label],
                           int(count))
                for label, count in zip(classes, counts)
            ])
    evaluation = np.r_[outputs["seen_evaluation"], outputs["unseen_evaluation"]]
    for name, ids in outputs.items():
        if len(np.unique(ids)) != len(ids):
            raise ValueError(f"Duplicate development IDs in {name}")
        if name.endswith("_pool") and np.isin(ids, evaluation).any():
            raise ValueError(f"Development pool overlaps evaluation in {name}")
    return outputs


def plot(rows, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4))
    names = list(dict.fromkeys(row[2] for row in rows))
    x = np.arange(len(names))
    for index, part in enumerate(PARTS):
        counts = [sum(n for rho, split, label, _, _, n in rows
                      if rho == 0 and split == part and label == name) for name in names]
        bars = ax.bar(x + (index - 1.5) * .19, counts, .18, label=part)
        ax.bar_label(bars, fontsize=7, padding=2)
    ax.set(xticks=x, xticklabels=names, ylabel="Images", ylim=(0, 580),
           title="Five-class CIFAR-100 task: split sizes at ρ = 0")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, fontsize=8)
    fig.tight_layout(rect=(0, .09, 1, 1))
    fig.savefig(output / "cifar_split_sizes.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for rho, ax in zip(SHIFT_LEVELS, axes):
        shares = [100 * sum(n for r, split, _, _, seen, n in rows if r == rho and split == part and not seen)
                  / sum(n for r, split, _, _, _, n in rows if r == rho and split == part) for part in PARTS]
        positions = np.arange(len(PARTS))
        ax.bar(positions, [100 - share for share in shares], color="#356e94", label="Seen in source")
        ax.bar(positions, shares, bottom=[100 - share for share in shares],
               color="#d88b36", label="Unseen in source")
        ax.set(xticks=positions, xticklabels=["Train", "Validation", "Pool", "Test"],
               title=f"ρ = {rho:g} · {THESIS_TEST_PER_CLASS[rho] * len(THESIS_CLASSES):,} test images",
               ylim=(0, 108))
        for x_pos, share in zip(positions, shares):
            ax.text(x_pos, 102, f"{share:g}%", ha="center", fontsize=9)
    axes[0].set_ylabel("Share of images (%)")
    fig.suptitle("Subpopulation shift: measured share of unseen fine types")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2)
    fig.tight_layout(rect=(0, .10, 1, .94))
    fig.savefig(output / "cifar_subpopulation_shift.png", dpi=200)
    plt.close(fig)


def plot_label_changes(rows, output):
    import matplotlib.pyplot as plt

    names = list(THESIS_CLASSES.values())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    positions = np.arange(len(names))
    for ax, conditions, title in zip(
        axes, (("label_rare_10_control", "label_rare_10"), ("posterior_control", "posterior_swap")),
        ("Label shift", "Posterior drift"),
    ):
        for index, condition in enumerate(conditions):
            counts = [assigned for c, part, _, _, assigned, _ in rows
                      if c == condition and part == "target_pool"]
            ax.bar(positions + (index - .5) * .35, counts, width=.35,
                   label="Control" if index == 0 else "Changed")
        if conditions[1] == "posterior_swap":
            changed = [number for c, part, _, _, _, number in rows
                       if c == "posterior_swap" and part == "target_pool"]
            ax.bar(positions + .175, changed, width=.35, color="#744b8f",
                   label="Original labels swapped out")
        ax.set(xticks=positions, xticklabels=names, title=title, ylim=(0, 650))
        ax.tick_params(axis="x", labelrotation=25)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Target pool images")
    fig.tight_layout()
    fig.savefig(output / "cifar_label_and_posterior_shift.png", dpi=200)
    plt.close(fig)


def plot_matched_input(rows, output):
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    names = list(THESIS_CLASSES.values())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, (condition, title) in zip(axes, (
        ("input_matched_uniform", "Same change in every class"),
        ("input_class_dependent", "Different change by class"),
    )):
        unseen = [count for c, split, _, _, count in rows
                  if c == condition and split == "target_pool"]
        tiles = np.arange(10)[None, :] >= (10 - np.array(unseen)[:, None] // 50)
        ax.imshow(tiles, cmap=ListedColormap(["#356e94", "#d88b36"]), aspect="auto", vmin=0, vmax=1)
        ax.set(xticks=[], yticks=np.arange(len(names)), yticklabels=names,
               xlim=(-.5, 14.5), title=title)
        for i, count in enumerate(unseen):
            ax.text(9.8, i, f"{count} / 500 unseen", va="center", fontsize=9)
        ax.set_xticks(np.arange(-.5, 10, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 5, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1)
        ax.tick_params(which="both", length=0)
    fig.suptitle("Same total change: 1,500 of 2,500 images in each pool")
    fig.text(.5, .04, "Each block = 50 images  ·  Blue: type seen in source  ·  Orange: type unseen in source",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .10, 1, .93))
    fig.savefig(output / "cifar_class_dependent_input_shift.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Directory containing train and test Parquet files")
    parser.add_argument("--trial", type=int, default=6960)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    fine, coarse, train_size, hashes = load_labels(args.dataset)
    designs, seen_types, inventory = build_design(fine, coarse, train_size, args.trial)
    rows = verify_and_summarise(designs, fine, coarse, train_size, seen_types)
    extra, drift_rows = thesis_conditions(designs, inventory, fine, coarse, seen_types, args.trial)
    input_ids, input_rows = matched_input_conditions(designs, fine, coarse, args.trial)
    trial_folder = f"thesis/trial_{args.trial}"
    summary = root / "results/summary/cifar_data_design" / trial_folder
    figures = root / "figures/cifar_data_design" / trial_folder
    summary.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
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
    with (summary / "matched_input_subtype_counts.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("condition", "split", "class", "fine_id", "seen_in_source", "images"))
        for condition in ("input_matched_uniform", "input_class_dependent"):
            for part in ("target_pool", "test"):
                ids = input_ids[f"{condition}_{part}"]
                for label, name in THESIS_CLASSES.items():
                    for kind in np.unique(fine[coarse == label]):
                        writer.writerow((condition, part, name, kind, kind in seen_types[label],
                                         int(np.sum(fine[ids] == kind))))
    metadata = {"trial": args.trial, "parquet_sha256": hashes, "shift_levels": SHIFT_LEVELS,
                "inventory_counts": {key: len(ids) for key, ids in inventory.items()}}
    (summary / "design_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    manifests = root / "results/cifar_data_design" / trial_folder
    manifests.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(manifests / "split_ids.npz",
                        **{f"rho_{rho:g}_{part.lower().replace(' ', '_')}": ids
                           for rho, parts in designs.items() for part, ids in zip(PARTS, parts)},
                        **inventory, **extra, **input_ids)
    if args.trial in range(6960, 6970):
        development = update_development_manifest(designs, fine, coarse, args.trial)
        np.savez_compressed(manifests / "update_development_ids.npz", **development)
        with (summary / "update_development_counts.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("split", "class", "images"))
            for split, ids in development.items():
                for label, name in THESIS_CLASSES.items():
                    writer.writerow((split, name, int(np.sum(coarse[ids] == label))))
    plot(rows, figures)
    plot_label_changes(drift_rows, figures)
    plot_matched_input(input_rows, figures)
    print(f"Trial {args.trial}: all split, class count and unseen-share checks passed.")
    for split, digest in hashes.items():
        print(f"{split} SHA-256: {digest}")


if __name__ == "__main__":
    main()
