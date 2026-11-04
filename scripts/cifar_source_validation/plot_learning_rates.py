"""Plot source-validation curves and export the selected checkpoints."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("figure", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7))
    rows = []
    for folder in sorted((p for p in args.runs.glob("lr_*") if p.is_dir()),
                         key=lambda p: float(p.name[3:])):
        rate = json.loads((folder / "config.json").read_text())["lr"]
        source = folder / "source_2000"
        result = json.loads((source / "result.json").read_text())
        curves = [json.loads(line) for line in (source / "curves.jsonl").read_text().splitlines()]
        best = min(curves, key=lambda row: row["val_loss"])
        if best["epoch"] != result["best_epoch"] or curves[-1]["epoch"] != result["stop_epoch"]:
            raise ValueError(f"Checkpoint and curve disagree in {folder}")
        rows.append(dict(rate=rate, selected_step=best["step"], stop_step=curves[-1]["step"], **result))
        for ax, key, label in zip(axes, ("val_loss", "val_accuracy"), ("Source validation loss", "Source validation accuracy (%)")):
            scale = 100 if key == "val_accuracy" else 1
            line, = ax.plot([row["step"] for row in curves], [scale * row[key] for row in curves],
                            label=f"LR {rate:g}")
            ax.scatter(best["step"], scale * best[key], color=line.get_color(), zorder=3)
            ax.set(xlabel="Optimiser steps", ylabel=label)
    if not rows:
        raise ValueError("No completed runs")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(rows))
    fig.suptitle("Source learning rate · dots mark the checkpoint selected by lowest loss")
    fig.tight_layout(rect=(0, .12, 1, .91))
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.figure, dpi=200)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with args.summary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
