"""Source learning curves and restored-checkpoint fit for the 2,000-image source runs.

Reads the saved curves of the source-rate runs (Mac MPS, FP32). Plots, per development
trial and against optimiser steps: augmented source-training loss, source-validation
cross-entropy and the learning rate. A dot marks the restored checkpoint (lowest
validation loss); each line ends at the patience stop. The restored checkpoints are
evaluated on the 2,000 source-training images without augmentation.

Run from the repository root:
python -m scripts.cifar_source_validation.plot_source_saturation <train_parquet> --device mps
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torchvision.models import resnet18

from scripts.cifar_source_validation.validate_source import DECAY_EPOCHS, MIN_RATE, evaluate
from scripts.importance_weighting.check_gmm_stability import write_csv
from src import figures as style

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "results/cifar_source_validation/learning_rate"


def restored_fit(table, run, device):
    """Cross-entropy and accuracy of best.pt on the source-training IDs, no augmentation."""
    coarse = table["coarse_label"].to_numpy()
    with np.load(run / "development_ids.npz") as ids:
        source = ids["source"]
    classes = np.unique(coarse[source])
    pixels = [np.asarray(Image.open(io.BytesIO(cell["bytes"])).convert("RGB"))
              for cell in table["img"].take(source).to_pylist()]
    x = torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).contiguous().float() / 255
    y = torch.tensor(np.searchsorted(classes, coarse[source]), dtype=torch.long)
    model = resnet18(num_classes=len(classes))
    model.load_state_dict(torch.load(run / "source_2000/best.pt", map_location="cpu", weights_only=True))
    return evaluate(model.to(device), x, y, device), len(source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_parquet", type=Path)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    args = parser.parse_args()
    table = pq.read_table(args.train_parquet, columns=["img", "coarse_label"])
    splits = sorted(p for p in RUNS.glob("source_split_*") if p.is_dir())
    figure, axes = style.figure(3, len(splits), 5.6, sharex="col", sharey="row")
    rows = []
    for column, split in enumerate(splits):
        for run in sorted((p for p in split.glob("lr_*") if p.is_dir()), key=lambda p: float(p.name[3:])):
            config = json.loads((run / "config.json").read_text())
            rate = config["lr"]
            curves = [json.loads(line) for line in (run / "source_2000/curves.jsonl").read_text().splitlines()]
            steps = [row["step"] for row in curves]
            best = min(range(len(curves)), key=lambda i: curves[i]["val_loss"])
            colour = style.LEARNING_RATE[rate]
            # The learning rate in force during epoch e is the one recorded after epoch e-1.
            rates = [rate] + [row["next_learning_rate"] for row in curves[:-1]]
            for axis, values in zip(axes[:, column], ([r["train_loss"] for r in curves],
                                                      [r["val_loss"] for r in curves], rates)):
                axis.plot(steps, values, color=colour, label=f"Source learning rate {rate:g}")
                axis.plot(steps[best], values[best], "o", color=colour, zorder=4)
            (fit_loss, fit_accuracy), count = restored_fit(table, run, args.device)
            later = [r["val_loss"] for r in curves[best + 1:]]
            rows.append(dict(trial=config["trial"], rate=rate, restored_epoch=best + 1, stop_epoch=len(curves),
                             restored_step=steps[best], stop_step=steps[-1],
                             learning_rate_at_restore=rates[best], last_learning_rate=rates[-1],
                             source_train_rows=count, source_train_loss_no_augmentation=fit_loss,
                             source_train_accuracy_no_augmentation=fit_accuracy,
                             validation_loss_at_restore=curves[best]["val_loss"],
                             validation_loss_after_restore_min=min(later),
                             validation_loss_after_restore_max=max(later)))
        steps_per_epoch = curves[0]["step"]
        axes[0, column].set_title(f"Repeat {column + 1} of {len(splits)}")
        style.reference_line(axes[2, column], DECAY_EPOCHS * steps_per_epoch, horizontal=False)
        style.reference_line(axes[2, column], MIN_RATE)
        axes[2, column].set_xlabel("Optimiser steps")
    axes[0, 0].set_ylabel("Training loss")
    axes[1, 0].set_ylabel("Validation loss")
    axes[1, 0].set_ylim(0.1, 0.8)
    axes[2, 0].set_ylabel("Learning rate")
    axes[0, 0].set_yscale("log")
    axes[2, 0].set_yscale("log")
    axes[2, 0].annotate("floor", (0, MIN_RATE), xytext=(2, 3), textcoords="offset points", color=style.NEUTRAL)
    axes[2, 0].annotate("end of cosine", (DECAY_EPOCHS * 16, 1e-2), xytext=(-3, -8),
                        textcoords="offset points", color=style.NEUTRAL, ha="right")
    style.legend_below(figure, columns=3)
    style.save(figure, ROOT / "figures/cifar_source_validation/saturation/source_learning_curves.png")
    write_csv(ROOT / "results/summary/cifar_source_validation/saturation/restored_checkpoint_fit.csv", rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
