"""Step 4E: ESS and weight behaviour of the full update, each group and each optimiser step.

ESS = (sum w)^2 / sum w^2 (Kish 1965), computed separately from the density ratio, on
  full update   the final mean-one weights of all update rows
  group         the source rows alone and the acquired rows alone
  step          the weights that enter each optimiser step, in the runner's batch order
                (torch.randperm with seed trial + 95000, batch 128, 512 steps, FP32 weights)
together with the realised acquired weight share alpha per step.

Repeats 1-3, development pools rho 0 / 0.6 / 1, all ten Stage A acquisition methods (Random: draw 0),
budgets 25, 250, 1,000 and 2,000 (2,000 = whole pool, identical for every method), six arms:
Equal, IW, MIS, MIS split (PCA 8) and MIS, MIS split (raw 512 cross-fitted).

python -m scripts.importance_weighting.check_ess_behaviour
"""

import os
from pathlib import Path

import numpy as np
import torch

from scripts.acquisition.screen_families import probabilities
from scripts.cifar_source_validation.validate_source import BATCH
from scripts.cifar_source_validation.validate_weighted_update import make_weights, raw512_crossfit_logs
from scripts.importance_weighting.check_density_candidates import MAIN_BUDGETS, load_for_diagnostics as load
from scripts.importance_weighting.check_gmm_stability import write_csv
from src import select
from src.weights import weight_diagnostics

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("equal", "iw", "mis", "mis_split", "mis_raw512", "mis_split_raw512")
STEPS = 512


def kish(weights):
    return float(weights.sum() ** 2 / (weights ** 2).sum())


def step_batches(rows, seed):
    generator = torch.Generator().manual_seed(seed)
    batches = []
    while len(batches) < STEPS:
        batches.extend(ids.numpy() for ids in torch.randperm(rows, generator=generator).split(BATCH))
    return batches[:STEPS]


def _find_run(trial: int) -> Path:
    lr_root = ROOT / "results/cifar_source_validation/learning_rate"
    matches = list(lr_root.glob(f"source_split_*_{trial}")) or list(lr_root.glob(f"*_{trial}"))
    if not matches:
        raise FileNotFoundError(f"No source split run found for trial {trial}")
    return matches[0] / "lr_0.003"


def main():
    records = []
    methods = [m for family in select.FAMILIES.values() for m in family]
    for trial in (6960, 6961, 6962):
        ids, features, source, pools = load(trial)
        run = _find_run(trial)
        for rho, pool in pools.items():
            p = probabilities(features[pool], run / "source_2000/best.pt")
            raw512 = raw512_crossfit_logs(features, source, pool)
            for budget in (MAIN_BUDGETS if os.environ.get("POOLS") == "main" else (25, 250, 1000, 2000)):
                for method in (methods if budget < len(pool) else ["random"]):
                    picked = pool[select.select(method, features[pool], p, budget, features[source], seed=0)]
                    weights, _, _ = make_weights(features, source, pool, picked, raw512)
                    n = len(source) + budget
                    acquired = np.arange(n) >= len(source)
                    batches = step_batches(n, trial + 95000)
                    for arm in ARMS:
                        w64 = weights[arm]
                        w32 = w64.astype(np.float32)
                        full = weight_diagnostics(w64, acquired)
                        steps = np.array([[kish(w32[b].astype(np.float64)) / len(b),
                                           float(w32[b][acquired[b]].sum() / w32[b].sum()),
                                           int(acquired[b].sum())] for b in batches])
                        top = np.sort(w64)[-max(1, n // 100):]
                        records.append(dict(
                            trial=trial, condition=f"rho_{rho}", method=method if budget < len(pool) else "any",
                            budget=budget, beta=budget / n, arm=arm,
                            alpha=full["acquired_share"], ess_share=full["ess_share"],
                            ess_share_fp32=kish(w32.astype(np.float64)) / n,
                            source_ess_share=kish(w64[~acquired]) / (~acquired).sum(),
                            acquired_ess_share=kish(w64[acquired]) / acquired.sum(),
                            top1_share=float(top.sum() / w64.sum()), max_weight=float(w64.max()),
                            step_ess_min=float(steps[:, 0].min()), step_ess_p05=float(np.quantile(steps[:, 0], .05)),
                            step_ess_median=float(np.median(steps[:, 0])),
                            step_alpha_mean=float(steps[:, 1].mean()), step_alpha_sd=float(steps[:, 1].std()),
                            step_alpha_p95=float(np.quantile(steps[:, 1], .95)), step_alpha_max=float(steps[:, 1].max()),
                            steps_without_acquired=float((steps[:, 2] == 0).mean()),
                            zero_weight_steps=int(sum(w32[b].sum() <= 0 for b in batches))))
            print(f"trial {trial} rho {rho}: {len(records)} records", flush=True)
    subfolder = "main_pool" if os.environ.get("POOLS") == "main" else ""
    out_dir = ROOT / "results/summary/importance_weighting/ess_behaviour" / subfolder
    write_csv(out_dir / "records.csv", records)


if __name__ == "__main__":
    main()
