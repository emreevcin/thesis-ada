"""Does fitting p_T on 2,000 (development) rather than 2,500 (main) pool images change the weights?

The development pool holds 80% as many images as the main pool. Mimic that ratio inside the
development pool: fit p_T on a random 80% (1,600 images) and on the whole pool (2,000), keep p_S
and the acquired rows fixed, and compare the MIS weights of the same update rows.
Acquired rows are drawn from the 1,600-image subset, so they belong to both fitted pools.

python -m scripts.importance_weighting.check_pool_size
"""

from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from scripts.cifar_source_validation.validate_weighted_update import make_weights, raw512_crossfit_logs
from scripts.importance_weighting.check_density_candidates import load
from scripts.importance_weighting.check_gmm_stability import write_csv
from src.weights import weight_diagnostics

ROOT = Path(__file__).resolve().parents[2]


def main():
    rows = []
    for trial in (6960, 6961, 6962):
        _, features, source, pools = load(trial)
        for rho, pool in pools.items():
            for seed in range(3):
                rng = np.random.default_rng(trial * 100 + seed)
                subset = rng.permutation(pool)[:1600]
                for budget in (25, 250, 1000):
                    selected = subset[:budget]
                    acquired = np.arange(len(source) + budget) >= len(source)
                    small, _, _ = make_weights(features, source, subset, selected,
                                               raw512_crossfit_logs(features, source, subset))
                    large, _, _ = make_weights(features, source, pool, selected,
                                               raw512_crossfit_logs(features, source, pool))
                    for arm in ("mis", "mis_raw512", "iw"):
                        a, b = weight_diagnostics(small[arm], acquired), weight_diagnostics(large[arm], acquired)
                        rows.append(dict(trial=trial, condition=f"rho_{rho}", seed=seed, budget=budget, arm=arm,
                                         spearman=float(spearmanr(small[arm], large[arm]).statistic),
                                         median_abs_log_ratio=float(np.median(np.abs(np.log(small[arm] / large[arm])))),
                                         alpha_1600=a["acquired_share"], alpha_2000=b["acquired_share"],
                                         ess_1600=a["ess_share"], ess_2000=b["ess_share"]))
        print(f"trial {trial} done", flush=True)
    write_csv(ROOT / "results/summary/importance_weighting/pool_size/pool_size_sensitivity.csv", rows)


if __name__ == "__main__":
    main()
