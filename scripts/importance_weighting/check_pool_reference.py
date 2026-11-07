"""Compare the MIS target density fitted on the whole pool with one fitted on the acquired batch.

MIS weight w = p_ref / ((1 - beta) p_S + beta p_ref), beta = acquired / all update rows.
  pool reference (thesis reference, D-10): p_ref = p_T fitted on the whole unlabelled pool.
  acquired reference (superseded): p_ref fitted on the acquired rows only.
Acquired rows are a Random draw from the pool, so the pool is their sampling distribution.
Under a null (source and pool identically distributed) the exact weights are all 1 and the
acquired weight share alpha equals beta.

synthetic: known Gaussian densities, exact weights for comparison.
cifar:     frozen source-CNN features of the development pools; no label column is read.

python -m scripts.importance_weighting.check_pool_reference synthetic
python -m scripts.importance_weighting.check_pool_reference cifar <train_parquet> --device mps
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA

from scripts.importance_weighting.check_density_null import fitted_log_density, log_diagonal_normal
from scripts.importance_weighting.check_gmm_stability import fit, write_csv
from src.weights import mis_weights, weight_diagnostics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/summary/importance_weighting/pool_reference"
BUDGETS = (25, 125, 250)
DRAWS = 10


def shares(log_source, log_reference, acquired):
    result = mis_weights(log_source, log_reference, int(acquired.sum()))
    stats = weight_diagnostics(result.final_weights, acquired)
    return dict(alpha=stats["acquired_share"], ess_share=stats["ess_share"],
                raw_max=float(np.exp(result.raw_log_weights.max())))


def synthetic():
    rng = np.random.default_rng(8462)
    rows = []
    for dimension in (8, 32, 128, 512):
        for shift in (0.0, 2.0):
            for draw in range(20):
                source = rng.normal(size=(2000, dimension))
                pool = rng.normal(size=(2000, dimension))
                pool[:, 0] += shift
                for budget in BUDGETS:
                    picked = rng.permutation(2000)[:budget]
                    update = np.r_[source, pool[picked]]
                    acquired = np.arange(len(update)) >= 2000
                    log_s = fitted_log_density(update, source)
                    mean = np.zeros(dimension)
                    mean[0] = shift
                    for reference, log_ref in (
                            ("pool", fitted_log_density(update, pool)),
                            ("acquired", fitted_log_density(update, pool[picked])),
                            ("exact", None)):
                        if reference == "exact":
                            result = shares(log_diagonal_normal(update, 0, 1),
                                            log_diagonal_normal(update, mean, 1), acquired)
                        else:
                            result = shares(log_s, log_ref, acquired)
                        rows.append(dict(dimension=dimension, shift=shift, draw=draw, budget=budget,
                                         beta=budget / len(update), reference=reference, **result))
    write_csv(OUT / "synthetic_records.csv", rows)
    return rows


def cifar(train_parquet, device):
    from scripts.importance_weighting.check_cifar_density import extract_features, sha256

    rows, metadata = [], []
    for split in sorted((ROOT / "results/cifar_source_validation/learning_rate").glob("source_split_*")):
        run = split / "lr_0.003"
        config = json.loads((run / "config.json").read_text())
        trial = config["trial"]
        if sha256(train_parquet) != config["train_parquet_sha256"]:
            raise ValueError("training parquet does not match the source checkpoint")
        manifests = ROOT / f"results/cifar_data_design/thesis/trial_{trial}"
        with np.load(manifests / "split_ids.npz") as manifest:
            source_ids = manifest["source_train"]
        with np.load(run / "development_ids.npz") as manifest:
            if not np.array_equal(source_ids, manifest["source"]):
                raise ValueError("source manifest does not match the checkpoint")
        with np.load(manifests / "update_development_ids.npz") as manifest:
            pools = {f"rho_{name}": manifest[f"input_rho_{name}_pool"] for name in ("0", "0.6", "1")}
            evaluation = np.r_[manifest["seen_evaluation"], manifest["unseen_evaluation"]]
        for pool in pools.values():
            if np.intersect1d(pool, np.r_[source_ids, evaluation]).size or len(np.unique(pool)) != len(pool):
                raise ValueError("pool overlaps source or development evaluation")
        ids = np.unique(np.concatenate([source_ids, *pools.values()]))
        features = extract_features(train_parquet, ids, run / "source_2000/best.pt", device)
        position = {name: np.searchsorted(ids, pool) for name, pool in pools.items()}
        source = np.searchsorted(ids, source_ids)
        rng = np.random.default_rng(trial + 31000)
        # Same-source null: half of the source training rows play the source, the other half the pool.
        halves = rng.permutation(source)
        settings = {"rho_0": (source, position["rho_0"]), "rho_0.6": (source, position["rho_0.6"]),
                    "rho_1": (source, position["rho_1"]), "same_source": (halves[:1000], halves[1000:])}
        metadata.append(dict(trial=trial, checkpoint_sha256=sha256(run / "source_2000/best.pt"),
                             features_sha256=hashlib.sha256(features.tobytes()).hexdigest(), feature_rows=len(ids)))
        for condition, (fit_source, pool) in settings.items():
            pca = PCA(n_components=32, random_state=0).fit(features[fit_source])
            reduced = pca.transform(features)
            draws = [rng.permutation(pool) for _ in range(DRAWS)]
            for dimension in (8, 16, 32, 512):
                x = features if dimension == 512 else reduced[:, :dimension]
                models = [(1, "diag"), (2, "diag"), (4, "diag")] + ([(1, "full")] if dimension <= 32 else [])
                for components, covariance in models:
                    for reg_covar in (1e-6, 1e-2):
                        setting = dict(trial=trial, condition=condition, dimension=dimension, components=components,
                                       covariance=covariance, reg_covar=reg_covar)
                        source_model, source_status = fit(x[fit_source], components, covariance, 0, reg_covar)
                        pool_model, pool_status = fit(x[pool], components, covariance, 0, reg_covar)
                        for budget in BUDGETS:
                            for draw, order in enumerate(draws):
                                picked = order[:budget]
                                update = np.r_[fit_source, picked]
                                acquired = np.arange(len(update)) >= len(fit_source)
                                record = dict(setting, budget=budget, draw=draw, beta=budget / len(update),
                                              source_status=source_status, pool_status=pool_status)
                                if source_model is None:
                                    rows.append(dict(record, reference="pool", error="source fit"))
                                    continue
                                log_s = source_model.score_samples(x[update])
                                if pool_model is not None:
                                    rows.append(dict(record, reference="pool",
                                                     **shares(log_s, pool_model.score_samples(x[update]), acquired)))
                                acquired_model, acquired_status = fit(x[picked], components, covariance, 0, reg_covar)
                                if acquired_model is None:
                                    rows.append(dict(record, reference="acquired", acquired_status=acquired_status))
                                    continue
                                rows.append(dict(record, reference="acquired", acquired_status=acquired_status,
                                                 **shares(log_s, acquired_model.score_samples(x[update]), acquired)))
        print(f"trial {trial}: {len(rows)} records so far", flush=True)
    folder = ROOT / "results/importance_weighting/pool_reference"
    write_csv(folder / "cifar_records.csv", rows)
    (OUT / "cifar_metadata.json").parent.mkdir(parents=True, exist_ok=True)
    (OUT / "cifar_metadata.json").write_text(json.dumps(dict(
        checkpoints=metadata, device=device, draws=DRAWS, budgets=BUDGETS, pca_fit="source rows of each condition",
        runner_sha256=sha256(Path(__file__)), weights_sha256=sha256(ROOT / "src/weights.py")), indent=2) + "\n")
    return rows


def summarise():
    """Median over draws within a checkpoint, then median and range over the three checkpoints."""
    import pandas as pd

    records = pd.read_csv(ROOT / "results/importance_weighting/pool_reference/cifar_records.csv")
    records = records.dropna(subset=["alpha"])
    keys = ["condition", "budget", "dimension", "components", "covariance", "reg_covar", "reference"]
    per_trial = records.groupby(keys + ["trial"]).agg(beta=("beta", "first"), alpha=("alpha", "median"),
                                                      ess_share=("ess_share", "median")).reset_index()
    summary = per_trial.groupby(keys).agg(
        beta=("beta", "first"), alpha=("alpha", "median"), alpha_min=("alpha", "min"),
        alpha_max=("alpha", "max"), ess_share=("ess_share", "median"),
        ess_share_min=("ess_share", "min"), ess_share_max=("ess_share", "max")).reset_index()
    summary.to_csv(OUT / "cifar_summary.csv", index=False)

    # Figure: scripts/importance_weighting/plot_density_figures.py (thesis style).


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=("synthetic", "cifar", "summary"))
    parser.add_argument("train_parquet", type=Path, nargs="?")
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    args = parser.parse_args()
    if args.part == "synthetic":
        synthetic()
    elif args.part == "cifar":
        cifar(args.train_parquet, args.device)
        summarise()
    else:
        summarise()


if __name__ == "__main__":
    main()
