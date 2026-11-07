"""Recompute source-size metrics and validation sensitivity from saved logits."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pyarrow.parquet as pq
from scipy.special import logsumexp

from scripts.importance_weighting.check_gmm_stability import write_csv
from src import figures as style


def prediction(path):
    with np.load(path) as data:
        logits, labels = data["logits"].astype(float), data["labels"]
    return logsumexp(logits, axis=1)-logits[np.arange(len(labels)), labels], logits.argmax(1)==labels


def bootstrap_counts(strata, repeats, rng):
    counts = np.zeros((repeats, len(strata)), dtype=int)
    for group in np.unique(strata):
        ids = np.flatnonzero(strata == group)
        counts[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), repeats)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_parquet", type=Path)
    parser.add_argument("--root", type=Path, default=Path("results/cifar_source_validation/source_capacity"))
    args = parser.parse_args()
    table = pq.read_table(args.train_parquet, columns=["fine_label", "coarse_label"])
    fine, coarse = (table[name].to_numpy() for name in ("fine_label", "coarse_label"))
    summary, sensitivity, contrasts, counts = [], [], [], []
    out = Path("results/summary/cifar_source_validation/source_capacity")
    allocation = []
    for size in (2000,2240,3000):
        for validation_size in (300,500):
            per_type = 500-size//10-validation_size//10-20
            development_per_type = per_type-50
            for role, available in (("main",per_type), ("development",development_per_type)):
                allocation.append(dict(source_train=size, source_validation=validation_size,
                    role=role, condition="input_uniform", pool=10*available,
                    supports_250=10*available>=250))
                for ratio in (2,5,10):
                    base = available//ratio
                    for direction, count in (("rare",2*base*(4*ratio+1)),
                                             ("common",2*base*(ratio+4))):
                        allocation.append(dict(source_train=size, source_validation=validation_size,
                            role=role, condition=f"label_{direction}_{ratio}", pool=count,
                            supports_250=count>=250))
    write_csv(out / "allocation_capacity.csv", allocation)
    folders = sorted(args.root.glob("source_split_*"))
    fig, grid = style.figure(2, len(folders), 4.2, sharex="col", sharey="row")
    for column, folder in enumerate(folders):
        axes = grid[:, column]
        with np.load(folder / "capacity_ids.npz") as manifest:
            ids = {name:manifest[name] for name in manifest.files}
        metadata = json.loads((folder / "metadata.json").read_text())
        trial = metadata["trial"]
        for role, rows in ids.items():
            for subtype in np.unique(fine[rows]):
                counts.append(dict(trial=trial, role=role, fine_label=int(subtype),
                                   coarse_label=int(coarse[rows[fine[rows]==subtype][0]]),
                                   count=int((fine[rows]==subtype).sum())))
        predictions = {}
        for size, colour in style.SOURCE_SIZE.items():
            source = folder / f"source_{size}"
            if not (source / "result.json").exists():
                continue
            result = json.loads((source / "result.json").read_text())
            row = dict(trial=trial, source_train=size, selected_epoch=result["selected_epoch"],
                       stop_epoch=result["stop_epoch"])
            for group in ("validation", "validation_audit", "seen_evaluation", "unseen_evaluation"):
                losses, correct = prediction(source / f"{group}.npz")
                np.testing.assert_allclose([losses.mean(), correct.mean()],
                    [result[f"{group}_loss"], result[f"{group}_accuracy"]], rtol=1e-6, atol=1e-7)
                row.update({f"{group}_loss":losses.mean(), f"{group}_accuracy":correct.mean()})
                predictions[size, group] = losses, correct
            summary.append(row)
            curves = [json.loads(line) for line in (source / "curves.jsonl").read_text().splitlines()]
            steps = [r["step"] for r in curves]
            axes[0].plot(steps, [r["train_loss"] for r in curves], color=colour,
                         label=f"{size:,} source training images")
            axes[1].plot(steps, [r["val_loss"] for r in curves], color=colour)
            files = sorted((source / "source_validation_predictions").glob("epoch_*.npz"))
            val_losses = np.stack([prediction(path)[0] for path in files])
            audit_losses = np.stack([prediction(source / "validation_audit_predictions" / path.name)[0]
                                     for path in files])
            axes[1].plot(steps, audit_losses.mean(1), color=colour, linestyle="--", linewidth=1)
            selected = result["selected_epoch"] - 1
            axes[1].plot(steps[selected], val_losses[selected].mean(), "o", color=colour, zorder=4)
            combined = np.c_[val_losses, audit_losses]
            record = dict(trial=trial, source_train=size, original_selected_epoch=selected+1,
                          combined_500_selected_epoch=int(combined.mean(1).argmin()+1))
            for name, losses, rows in (("original_300", val_losses, ids["validation"]),
                                      ("combined_500", combined, np.r_[ids["validation"], ids["validation_audit"]])):
                weights = bootstrap_counts(fine[rows], 1000, np.random.default_rng(trial+size))
                epochs = (weights @ losses.T).argmin(1)+1
                reference_loss = losses.mean(1)
                regret = reference_loss[epochs-1]-reference_loss.min()
                record.update({f"{name}_same_epoch_fraction":float((epochs==selected+1).mean()),
                               f"{name}_selected_epoch_p025":float(np.quantile(epochs,.025)),
                               f"{name}_selected_epoch_p975":float(np.quantile(epochs,.975)),
                               f"{name}_resampled_choice_loss_excess_median":float(np.median(regret)),
                               f"{name}_resampled_choice_loss_excess_p975":float(np.quantile(regret,.975))})
            sensitivity.append(record)
        for size in (2240,3000):
            for group in ("seen_evaluation", "unseen_evaluation"):
                if (size,group) not in predictions or (2000,group) not in predictions:
                    continue
                loss, correct = predictions[size,group]
                base_loss, base_correct = predictions[2000,group]
                weights = bootstrap_counts(fine[ids[group]], 2000, np.random.default_rng(trial))
                difference = correct.astype(float)-base_correct.astype(float)
                interval = np.quantile(weights @ difference / len(correct), [.025,.975])
                contrasts.append(dict(trial=trial, source_train=size, reference=2000, evaluation=group,
                    accuracy_difference_pp=100*difference.mean(), image_bootstrap_lower_pp=100*interval[0],
                    image_bootstrap_upper_pp=100*interval[1], loss_difference=float((loss-base_loss).mean())))
        axes[0].set_title(f"Repeat {column + 1} of {len(folders)}")
        axes[1].set_xlabel("Optimiser steps")
    grid[0, 0].set_ylabel("Training loss")
    grid[0, 0].set_yscale("log")
    grid[1, 0].set_ylabel("Validation loss")
    from matplotlib.lines import Line2D
    handles, labels = grid[0, 0].get_legend_handles_labels()
    handles += [Line2D([], [], color=style.NEUTRAL), Line2D([], [], color=style.NEUTRAL, linestyle="--", linewidth=1)]
    labels += ["300-image validation set (stopping)", "200-image check set (not used)"]
    style.legend_below(fig, handles, labels, columns=3)
    style.save(fig, "figures/cifar_source_validation/source_capacity/training_and_validation.png")
    for name, rows in (("checkpoint_metrics",summary), ("validation_sensitivity",sensitivity),
                       ("paired_source_size_differences",contrasts), ("class_and_subtype_counts",counts)):
        if rows:
            write_csv(out / f"{name}.csv", rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
