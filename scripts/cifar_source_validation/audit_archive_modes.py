"""Reconstruct archived RQ1 mode interactions from saved scalar rows; no training/test loading."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    files = sorted(p for p in (args.archive / "reports/image/cnn_benchmark_0073/ladder").glob("*/*/*.csv")
                   if p.stem.endswith(("_A", "_B")) and not p.stem.startswith("all_pool"))
    rows, provenance = [], []
    for path in files:
        frame = pd.read_csv(path)
        if len(frame) != 1:
            raise ValueError(f"expected one saved result: {path}")
        rows.append(frame)
        provenance.append(dict(path=str(path.relative_to(args.archive)),
                               sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    frame = pd.concat(rows, ignore_index=True)
    keys = ["trial", "condition", "variant", "function", "share", "draw"]
    if frame.duplicated(keys).any() or not np.isfinite(frame.accuracy).all():
        raise ValueError("duplicate or nonfinite archived A/B rows")
    if not frame.finite.astype(str).str.lower().eq("true").all():
        raise ValueError("failed archived trajectory")
    cell = frame.groupby(keys[:-1]).accuracy.mean().unstack("function") * 100
    gain = cell.sub(cell["random"], axis=0).drop(columns="random")
    per_repeat = gain.groupby(["trial", "condition", "variant"]).mean()
    interaction = per_repeat.xs("A", level="variant") - per_repeat.xs("B", level="variant")
    results = []
    for condition, part in interaction.groupby("condition"):
        for method in part.columns:
            values = part[method].to_numpy()
            half = t.ppf(.975, len(values)-1) * values.std(ddof=1) / np.sqrt(len(values))
            results.append(dict(condition=condition, function=method, mean=values.mean(),
                                low=values.mean()-half, high=values.mean()+half, trials=len(values)))
    summary = pd.DataFrame(results)
    old = pd.read_csv(args.archive / "reports/image/analysis_0073/cnn/rq1_mode_interaction_accuracy.csv")
    joined = summary.merge(old, on=["condition", "function"], suffixes=("", "_saved"), validate="one_to_one")
    if len(joined) != len(summary) or len(joined) != len(old):
        raise ValueError("reconstructed and saved table coverage differs")
    error = max(float(np.max(np.abs(joined[c]-joined[c+"_saved"]))) for c in ("mean", "low", "high"))
    if error > 1e-10:
        raise ValueError(f"saved summary mismatch {error}")
    summary.to_csv(args.output / "interaction.csv", index=False)
    per_repeat.to_csv(args.output / "gain_per_repeat.csv")
    columns = [c for c in ("variant", "device", "update_lr", "bf16", "bf16_autocast", "tf32",
                          "cudnn_tf32", "cudnn_benchmark", "channels_last", "device_preprocessing") if c in frame]
    configurations = frame[columns].fillna("not recorded").value_counts(dropna=False).reset_index(name="rows")
    configurations.to_csv(args.output / "execution_configs.csv", index=False)
    frame.groupby(["variant", "budget"])[["steps", "passes_true"]].agg(["min", "max"]).to_csv(
        args.output / "steps_and_passes.csv")
    (args.output / "inputs.json").write_text(json.dumps(provenance, indent=2))
    report = dict(rows=len(frame), summary_rows=len(summary), max_table_error=error,
                  all_finite=True, test_predictions_loaded=False,
                  estimand="mean_over_budgets[(method-Random)_A-(method-Random)_B], paired by repeat",
                  limits=["historical seven-class task and test-informed update length",
                          "A and B execution configurations differ; see execution_configs.csv",
                          "different steps and acquired exposure between regimes; not a pure source-replay effect"])
    (args.output / "checks.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
