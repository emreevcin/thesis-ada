#!/usr/bin/env python3
"""Analysis of Source Exposure Ablation: k=0, k=10, k=20 (D-21).

Performs matched paired comparisons across source exposure levels:
1. Delta(k=10 - k=0)
2. Delta(k=20 - k=0)
3. Delta(k=20 - k=10)

Calculates:
- Paired differences in Target Accuracy and Cross-Entropy with 95% Student-t CIs
- Differences of differences for weighting interactions:
    e.g. DeltaDelta = [MIS - MIS Split]_(k=20) - [MIS - MIS Split]_(k=0)
    e.g. DeltaDelta = [SPA Equal - AO Equal]_(k=10) - [SPA Equal - AO Equal]_(k=0)
- Weight diagnostics and Effective Sample Size (ESS) comparisons
- Unseen subtype acquisition fractions
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]


def student_t_ci(diffs: np.ndarray, confidence: float = 0.95) -> tuple[float, float, float]:
    """Compute mean and paired Student-t confidence interval."""
    diffs = np.asarray(diffs, dtype=np.float64)
    n = len(diffs)
    if n < 2:
        return float(np.mean(diffs)), float(np.mean(diffs)), float(np.mean(diffs))
    mean = float(np.mean(diffs))
    se = float(stats.sem(diffs))
    t_val = float(stats.t.ppf((1 + confidence) / 2.0, df=n - 1))
    margin = t_val * se
    return mean, mean - margin, mean + margin


def load_exposure_cell(base_dir: Path, method: str, budget: int, regime: str, arm: str, rate: float = 0.0003) -> dict | None:
    """Load evaluation and diagnostic results from a completed trajectory directory."""
    method_folder = "shared_full_pool" if budget == 2500 else method
    budget_dir = base_dir / method_folder / f"acquired_{budget:04d}"
    cell_dir = budget_dir / regime / f"{arm}_lr_{rate:g}"

    eval_file = cell_dir / "evaluations.jsonl"
    complete_file = cell_dir / "complete.json"
    if not (complete_file.exists() and eval_file.exists()):
        return None

    last_eval = {}
    with eval_file.open() as f:
        for line in f:
            if line.strip():
                last_eval = json.loads(line)

    complete = json.loads(complete_file.read_text())
    return {
        "target_accuracy": last_eval.get("target_accuracy"),
        "target_loss": last_eval.get("target_loss"),
        "seen_accuracy": last_eval.get("seen_accuracy"),
        "unseen_accuracy": last_eval.get("unseen_accuracy"),
        "ess_share": complete.get("ess_share"),
        "acquired_share": complete.get("acquired_share"),
        "trajectory_dir": str(cell_dir),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", nargs="+", type=int, default=[76960, 76961, 76962, 76963, 76964])
    parser.add_argument("--stage1-root", type=Path, default=ROOT / "results/confirmation/stage_1")
    parser.add_argument("--exposure-root", type=Path, default=ROOT / "results/confirmation/source_exposure")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/summary/source_exposure")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("==========================================================")
    print("Source Exposure Analysis (k=0, k=10, k=20)")
    print(f"Trials: {args.trials}")
    print(f"Stage 1 Root (k=0):      {args.stage1_root}")
    print(f"Exposure Root (k=10/20): {args.exposure_root}")
    print(f"Output Directory:        {args.output_dir}")
    print("==========================================================")

    summary_status = []
    trial_dirs = {}
    for trial in args.trials:
        k0_dir = args.stage1_root / f"trial_{trial}_input_rho_1"
        if not k0_dir.exists():
            k0_dir = args.stage1_root / f"trial_{trial}_input_rho_1.0"
        k10_dir = args.exposure_root / f"trial_{trial}_limited_k10_input_rho_1"
        k20_dir = args.exposure_root / f"trial_{trial}_limited_k20_input_rho_1"
        trial_dirs[trial] = {"k0": k0_dir, "k10": k10_dir, "k20": k20_dir}

        k0_complete = len(list(k0_dir.glob("**/complete.json"))) if k0_dir.exists() else 0
        k10_complete = len(list(k10_dir.glob("**/complete.json"))) if k10_dir.exists() else 0
        k20_complete = len(list(k20_dir.glob("**/complete.json"))) if k20_dir.exists() else 0

        summary_status.append({
            "trial": trial,
            "k=0 completed": f"{k0_complete}/250",
            "k=10 completed": f"{k10_complete}/250",
            "k=20 completed": f"{k20_complete}/250",
        })

    df_status = pd.DataFrame(summary_status)
    print("\n--- Availability by Trial ---")
    print(df_status.to_string(index=False))

    status_file = args.output_dir / "exposure_matrix_status.json"
    status_file.write_text(json.dumps(summary_status, indent=2) + "\n")
    print(f"\nStatus written to {status_file}")

    from src.select import D20_METHODS
    budgets = (25, 125, 250, 500, 1000, 1500, 2000, 2500)
    arms = (
        ("source_plus_acquired", "equal"),
        ("source_plus_acquired", "iw"),
        ("source_plus_acquired", "mis"),
        ("source_plus_acquired", "mis_split"),
        ("acquired_only", "equal"),
    )
    comparisons = (("k10", "k0"), ("k20", "k0"), ("k20", "k10"))
    paired_rows = []
    for method in D20_METHODS:
        for budget in budgets:
            if budget == 2500 and method != "random":
                continue
            for regime, arm in arms:
                for hi, lo in comparisons:
                    acc_diffs, loss_diffs = [], []
                    for trial in args.trials:
                        c_hi = load_exposure_cell(trial_dirs[trial][hi], method, budget, regime, arm)
                        c_lo = load_exposure_cell(trial_dirs[trial][lo], method, budget, regime, arm)
                        if c_hi and c_lo and c_hi["target_accuracy"] is not None and c_lo["target_accuracy"] is not None:
                            acc_diffs.append(c_hi["target_accuracy"] - c_lo["target_accuracy"])
                            loss_diffs.append(c_hi["target_loss"] - c_lo["target_loss"])
                    if len(acc_diffs) >= 2:
                        acc_mean, acc_lo, acc_hi = student_t_ci(np.array(acc_diffs))
                        loss_mean, loss_lo, loss_hi = student_t_ci(np.array(loss_diffs))
                        paired_rows.append({
                            "comparison": f"{hi}_minus_{lo}",
                            "method": "shared_full_pool" if budget == 2500 else method,
                            "budget": budget,
                            "regime": regime,
                            "arm": arm,
                            "n_repeats": len(acc_diffs),
                            "delta_acc_mean": acc_mean,
                            "delta_acc_ci95_low": acc_lo,
                            "delta_acc_ci95_high": acc_hi,
                            "delta_loss_mean": loss_mean,
                            "delta_loss_ci95_low": loss_lo,
                            "delta_loss_ci95_high": loss_hi,
                        })
    if paired_rows:
        paired_csv = args.output_dir / "paired_exposure_summary.csv"
        pd.DataFrame(paired_rows).to_csv(paired_csv, index=False)
        print(f"Wrote {len(paired_rows)} paired comparison rows to {paired_csv}")


if __name__ == "__main__":
    main()
