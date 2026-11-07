"""Plot matched covariance sensitivity from saved GMM diagnostic rows."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SETTINGS = ((8, "diag", "8D diagonal"), (32, "diag", "32D diagonal"), (32, "full", "32D full"))


def plot_metric(table, column, ylabel, filename, logarithmic=False):
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for axis, count in zip(axes, (25, 125)):
        for dimension, covariance, label in SETTINGS:
            selected = table[
                (table.acquired == count)
                & (table.dimension == dimension)
                & (table.covariance == covariance)
            ]
            grouped = selected.groupby("reg_covar")[column]
            center, lower, upper = grouped.median(), grouped.min(), grouped.max()
            axis.plot(center.index, center.values, marker="o", label=label)
            axis.fill_between(center.index, lower.values, upper.values, alpha=0.12)
        axis.set_xscale("log")
        if logarithmic:
            axis.set_yscale("symlog", linthresh=1)
            axis.axhline(0, color="black", linewidth=0.7)
        else:
            beta = table.loc[table.acquired == count, "beta"].iloc[0] * 100
            axis.axhline(beta, color="black", linestyle=":", label=f"Count share {beta:.2f}%")
            axis.set_ylim(0, 105)
        axis.set_title(f"Acquired cardinality {count}")
        axis.set_xlabel("Covariance regularisation (absolute PCA units)")
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    figure.suptitle("No constructed input shift, 2,000 source rows, one GMM component")
    figure.text(0.5, 0.015, "Lines: median across three checkpoints. Bands: checkpoint range, not confidence intervals.",
                ha="center", fontsize=9)
    figure.tight_layout(rect=(0, 0.045, 1, 0.94))
    output = ROOT / "figures/importance_weighting/density_stability"
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / filename, dpi=170)
    plt.close(figure)


def main():
    frames = []
    raw_root = ROOT / "results/importance_weighting/density_stability"
    summary_root = ROOT / "results/summary/importance_weighting/density_stability"
    for path in sorted(raw_root.glob("**/fits.csv")):
        prefix = path.parent.relative_to(raw_root)
        metadata = json.loads((summary_root / prefix / "metadata.json").read_text())
        frame = pd.read_csv(path)
        frame["trial"] = metadata["trial"]
        frame["reg_covar"] = metadata["reg_covar"]
        frames.append(frame)
    rows = pd.concat(frames, ignore_index=True)
    selected = rows[(rows.condition == 0) & (rows.components == 1)].copy()
    selected["fit_probe_gap"] = selected.acquired_fit_ll - selected.acquired_held_out_ll
    selected["alpha_percent"] = selected.mis_alpha * 100
    table = selected.groupby(
        ["trial", "acquired", "dimension", "covariance", "reg_covar"]
    )[["beta", "alpha_percent", "fit_probe_gap"]].median().reset_index()
    table.to_csv(summary_root / "regularization_plot_data.csv", index=False)
    plot_metric(table, "alpha_percent", "Acquired loss-weight share (%)", "acquired_share.png")
    plot_metric(table, "fit_probe_gap", "Fit minus held-out log likelihood (nats/image)",
                "fit_probe_gap.png", logarithmic=True)


if __name__ == "__main__":
    main()
