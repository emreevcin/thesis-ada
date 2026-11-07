"""Stage A acquisition screen: label-free comparison of methods within each family.

For repeats 1-3, development pools rho 0 / 0.6 / 1 and budgets 25, 250 and 1,000, every method in
src.select.FAMILIES selects from the pool (Random: three draws). Recorded per selection:
  jaccard with every other method's selection (same repeat, pool and budget)
  mmd2_to_pool        Gaussian-kernel MMD^2 between selected and pool rows, raw 512 features
  mean_entropy        mean predictive entropy of the selected rows under the source model
  nn_distance         mean distance from each selected row to its nearest other selected row
After selection, an audit reads fine and coarse labels: unseen fine-type share, class total
variation from the pool, number of missing classes and smallest class count.

python -m scripts.acquisition.screen_families
"""

from itertools import combinations
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.spatial.distance import cdist

from scripts.importance_weighting.check_density_candidates import MAIN_BUDGETS, load_for_diagnostics as load
from scripts.importance_weighting.check_gmm_stability import write_csv
from scripts.importance_weighting.check_reference_targets import Kernel
from src import select

ROOT = Path(__file__).resolve().parents[2]
BUDGETS = (MAIN_BUDGETS[:-1] if os.environ.get("POOLS") == "main"
           else tuple(int(b) for b in os.environ.get("SCREEN_BUDGETS", "25,250,1000").split(",")))


def probabilities(features, checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    logits = features @ state["fc.weight"].numpy().astype(float).T + state["fc.bias"].numpy()
    logits -= logits.max(1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(1, keepdims=True)


def _find_train_parquet() -> Path:
    candidates = [
        *Path.home().glob("Projects/active_learning_pipeline/image/.cache/hf/datasets--uoft-cs--cifar100/snapshots/*/cifar100/train-00000-of-00001.parquet"),
        *Path.home().glob(".cache/huggingface/hub/datasets--uoft-cs--cifar100/snapshots/*/cifar100/train-00000-of-00001.parquet"),
        *(ROOT / "data").glob("**/train-00000-of-00001.parquet"),
    ]
    if candidates:
        return candidates[0]
    raise FileNotFoundError("cifar100 train-00000-of-00001.parquet not found.")


def main():
    parquet = _find_train_parquet()
    table = pq.read_table(parquet, columns=["coarse_label", "fine_label"])
    coarse, fine = (table[c].to_numpy() for c in ("coarse_label", "fine_label"))
    methods = [(m, s) for family in select.FAMILIES.values() for m in family
               for s in ((0, 1, 2) if m == "random" else (0,))]
    records, overlaps = [], []
    for trial in (6960, 6961, 6962):
        ids, features, source, pools = load(trial)
        run = next((ROOT / "results/cifar_source_validation/learning_rate").glob(f"source_split_*_{trial}")) / "lr_0.003"
        seen_types = np.unique(fine[ids[source]])
        for rho, pool in pools.items():
            p = probabilities(features[pool], run / "source_2000/best.pt")
            kernel = Kernel(features, source, pool, np.random.default_rng(trial))
            entropy = -(p * np.log(np.clip(p, 1e-300, None))).sum(1)
            pool_class = np.bincount(coarse[ids[pool]], minlength=20)
            classes = np.flatnonzero(pool_class)
            for budget in BUDGETS:
                chosen = {}
                for method, seed in methods:
                    picked = select.select(method, features[pool], p, budget, features[source], seed=seed)
                    chosen[(method, seed)] = picked
                    rows = pool[picked]
                    distance = cdist(features[rows], features[rows])
                    np.fill_diagonal(distance, np.inf)
                    counts = np.bincount(coarse[ids[rows]], minlength=20)[classes]
                    records.append(dict(trial=trial, condition=f"rho_{rho}", budget=budget, method=method,
                                        family=select.FAMILY_OF[method], seed=seed,
                                        mmd2_to_pool=kernel.mmd2(rows, np.ones(budget)),
                                        mean_entropy=float(entropy[picked].mean()),
                                        pool_mean_entropy=float(entropy.mean()),
                                        nn_distance=float(distance.min(1).mean()),
                                        unseen_share=float((~np.isin(fine[ids[rows]], seen_types)).mean()),
                                        pool_unseen_share=float((~np.isin(fine[ids[pool]], seen_types)).mean()),
                                        class_total_variation=float(0.5 * np.abs(counts / budget - pool_class[classes]
                                                                                 / len(pool)).sum()),
                                        classes_missing=int((counts == 0).sum()), smallest_class=int(counts.min())))
                for (a, sa), (b, sb) in combinations(chosen, 2):
                    x, y = set(chosen[(a, sa)].tolist()), set(chosen[(b, sb)].tolist())
                    overlaps.append(dict(trial=trial, condition=f"rho_{rho}", budget=budget, method_a=a, seed_a=sa,
                                         method_b=b, seed_b=sb, jaccard=len(x & y) / len(x | y)))
            print(f"trial {trial} rho {rho} done", flush=True)
    out = ROOT / "results/summary/acquisition/family_screen" / ("main_pool" if os.environ.get("POOLS") == "main" else
                                                                 "" if BUDGETS == (25, 250, 1000) else "extra_budgets")
    write_csv(out / "selections.csv", records)
    write_csv(out / "overlap.csv", overlaps)


if __name__ == "__main__":
    main()
