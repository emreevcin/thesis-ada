"""Repeat GMM fits at small CIFAR development budgets (Step 4, validation check 3).

Historical diagnostic of the superseded acquired-batch MIS variant: the MIS target density
is fitted on the acquired rows only. The thesis reference now fits it on the whole pool
(docs/decisions.md, D-10). Kept unchanged so the recorded results stay reproducible.

For each input-drift development pool, draw Random acquired batches of 25 and
125 images. Fit source, acquired and pool GaussianMixture densities on PCA
features of the frozen source CNN. For every fit setting and seed, record the
fit status, smallest component occupancy, in-sample and held-out acquired log
likelihood, the acquired weight share alpha and ESS shares for the full update,
each group and the optimiser steps of one shuffled pass. Only image bytes are
read. Official-test rows lie outside the training parquet.

Run on the Mac from the repository root, once per development trial:
python -m scripts.importance_weighting.check_gmm_stability \
    <train_parquet> <split_ids.npz> <update_development_ids.npz> <best.pt> --device mps
"""

import argparse
import csv
import hashlib
import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

from scripts.importance_weighting.check_cifar_density import extract_features, sha256
from src.weights import mis_weights, mis_split_weights, source_iw_weights, weight_diagnostics


ACQUIRED_COUNTS = (25, 125)
DIMENSIONS = (8, 16, 32)
MODELS = ((1, "diag"), (2, "diag"), (4, "diag"), (1, "full"), (2, "full"), (4, "full"))
SEEDS = (0, 1, 2)
REPEATS = 10
HELD_OUT = 200
BATCH = 128  # Source-recipe batch. The update batch is a Step 5 decision.
REG_COVAR = 1e-6  # scikit-learn default, recorded with the results.
MAX_ITER = 500


def fit(rows, components, covariance, seed, reg_covar=REG_COVAR):
    """Fit one mixture by EM. Return the model, or None, and a status."""
    model = GaussianMixture(components, covariance_type=covariance, reg_covar=reg_covar,
                            max_iter=MAX_ITER, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        try:
            model.fit(rows)
        except ValueError as error:
            return None, "error: " + str(error).split(".")[0]
    return model, "converged" if model.converged_ else "not converged"


def ess_summary(arm, weights, acquired, steps):
    """Alpha and ESS share for the full update, each group and each optimiser step."""
    full = weight_diagnostics(weights, acquired)
    row = {f"{arm}_alpha": full["acquired_share"], f"{arm}_ess_share": full["ess_share"]}
    for group, mask in (("source", ~acquired), ("acquired", acquired)):
        if weights[mask].sum() > 0:
            row[f"{arm}_{group}_ess_share"] = weight_diagnostics(weights[mask], acquired[mask])["ess_share"]
    used = [weight_diagnostics(weights[ids], acquired[ids]) for ids in steps if weights[ids].sum() > 0]
    row.update({
        f"{arm}_step_ess_share_min": min(step["ess_share"] for step in used),
        f"{arm}_step_ess_share_median": float(np.median([step["ess_share"] for step in used])),
        f"{arm}_step_alpha_max": max(step["acquired_share"] for step in used),
        f"{arm}_zero_weight_steps": len(steps) - len(used),
    })
    return row


def run(features, source, pools, rng, repeats=REPEATS, reg_covar=REG_COVAR):
    """Return one record per pool, budget, repeat, dimension, mixture and seed."""
    # One shared projection, fitted on source training features only.
    reduced = PCA(n_components=max(DIMENSIONS), random_state=0).fit(features[source]).transform(features)
    fits, records = {}, []

    def cached_fit(name, rows, dimension, components, covariance, seed):
        key = (name, dimension, components, covariance, seed)
        if key not in fits:
            fits[key] = fit(reduced[rows, :dimension], components, covariance, seed, reg_covar)
        return fits[key]

    for condition, pool in pools.items():
        for count in ACQUIRED_COUNTS:
            for repeat in range(repeats):
                drawn = rng.permutation(pool)
                acquired_rows, held_out = drawn[:count], drawn[count:count + HELD_OUT]
                update = np.concatenate([source, acquired_rows])
                acquired = np.arange(len(update)) >= len(source)
                order = rng.permutation(len(update))
                steps = [order[start:start + BATCH] for start in range(0, len(order), BATCH)]
                for dimension in DIMENSIONS:
                    x = reduced[:, :dimension]
                    for components, covariance in MODELS:
                        seed_zero = None
                        for seed in SEEDS:
                            setting = (dimension, components, covariance, seed)
                            source_model, source_status = cached_fit("source", source, *setting)
                            pool_model, pool_status = cached_fit(condition, pool, *setting)
                            acquired_model, acquired_status = fit(x[acquired_rows], components, covariance, seed, reg_covar)
                            row = dict(condition=condition, acquired=count, beta=count / len(update),
                                       repeat=repeat, dimension=dimension, components=components,
                                       covariance=covariance, seed=seed, source_status=source_status,
                                       pool_status=pool_status, acquired_status=acquired_status,
                                       steps=len(steps),
                                       steps_without_acquired=sum(not acquired[ids].any() for ids in steps))
                            records.append(row)
                            if source_model is None or acquired_model is None:
                                continue
                            occupancy = np.bincount(acquired_model.predict(x[acquired_rows]), minlength=components)
                            row.update(acquired_min_occupancy=int(occupancy.min()),
                                       acquired_fit_ll=acquired_model.score(x[acquired_rows]),
                                       acquired_held_out_ll=acquired_model.score(x[held_out]))
                            log_source = source_model.score_samples(x[update])
                            try:
                                mis = mis_weights(log_source, acquired_model.score_samples(x[update]), count)
                            except ValueError as error:
                                row["weight_error"] = str(error)
                                continue
                            row["mis_raw_max"] = float(np.exp(mis.raw_log_weights.max()))
                            row.update(ess_summary("mis", mis.final_weights, acquired, steps))
                            split = mis_split_weights(mis.final_weights, acquired)
                            row.update(ess_summary("split", split, acquired, steps))
                            if seed == SEEDS[0]:
                                seed_zero = mis.final_weights
                            elif seed_zero is not None:
                                row["mis_rank_corr_seed0"] = spearmanr(seed_zero, mis.final_weights).statistic
                            if pool_model is not None:
                                iw = source_iw_weights(log_source[~acquired],
                                                       pool_model.score_samples(x[source]), count)
                                row["iw_raw_max"] = float(np.exp(iw.raw_log_weights.max()))
                                row["iw_source_raw_mean"] = float(np.exp(iw.raw_log_weights[~acquired]).mean())
                                row.update(ess_summary("iw", iw.final_weights, acquired, steps))
    return records


def summarise(records):
    """Failures, medians and the range over repeats for each pool, budget and fit setting."""
    groups = defaultdict(list)
    for row in records:
        groups[row["condition"], row["acquired"], row["dimension"], row["components"], row["covariance"]].append(row)
    summary = []
    for (condition, count, dimension, components, covariance), rows in groups.items():
        statuses = [[row[key] for key in ("source_status", "pool_status", "acquired_status")] for row in rows]
        scored = [row for row in rows if "mis_alpha" in row]

        def median(key):
            values = [row[key] for row in scored if key in row]
            return float(np.median(values)) if values else float("nan")

        alphas = [row["mis_alpha"] for row in scored]
        summary.append(dict(
            condition=condition, acquired=count, beta=rows[0]["beta"], dimension=dimension,
            components=components, covariance=covariance, rows=len(rows),
            rows_with_failed_fit=sum(any(s.startswith("error") for s in row) for row in statuses),
            rows_not_converged=sum("not converged" in row for row in statuses),
            weight_errors=sum("weight_error" in row for row in rows),
            mis_alpha_median=median("mis_alpha"),
            mis_alpha_min=min(alphas, default=float("nan")), mis_alpha_max=max(alphas, default=float("nan")),
            mis_rank_corr_seed0_median=median("mis_rank_corr_seed0"),
            mis_ess_share=median("mis_ess_share"), split_ess_share=median("split_ess_share"),
            mis_source_ess_share=median("mis_source_ess_share"),
            mis_acquired_ess_share=median("mis_acquired_ess_share"),
            mis_step_ess_share_min=median("mis_step_ess_share_min"),
            mis_step_alpha_max=median("mis_step_alpha_max"),
            iw_alpha=median("iw_alpha"), iw_ess_share=median("iw_ess_share"), iw_raw_max=median("iw_raw_max"),
            iw_source_raw_mean=median("iw_source_raw_mean"),
            steps_without_acquired=median("steps_without_acquired"), steps=rows[0]["steps"],
            acquired_min_occupancy=median("acquired_min_occupancy"),
            acquired_fit_ll=median("acquired_fit_ll"), acquired_held_out_ll=median("acquired_held_out_ll"),
        ))
    return summary


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_parquet", type=Path)
    parser.add_argument("split_manifest", type=Path)
    parser.add_argument("update_development_manifest", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--reg-covars", type=float, nargs="+", default=[REG_COVAR])
    args = parser.parse_args()
    if any(not np.isfinite(value) or value <= 0 for value in args.reg_covars):
        parser.error("covariance regularisation must be finite and positive")
    config_dir = args.checkpoint.parents[1]
    config = json.loads((config_dir / "config.json").read_text())
    if sha256(args.train_parquet) != config["train_parquet_sha256"]:
        raise ValueError("training parquet does not match the source checkpoint")
    with np.load(args.split_manifest) as manifest:
        source_ids = manifest["source_train"]
    with np.load(config_dir / "development_ids.npz") as manifest:
        if not np.array_equal(source_ids, manifest["source"]):
            raise ValueError("source manifest does not match the source checkpoint")
    with np.load(args.update_development_manifest) as manifest:
        pools = {name: manifest[f"input_rho_{name}_pool"] for name in ("0", "0.6", "1")}
        evaluation = np.r_[manifest["seen_evaluation"], manifest["unseen_evaluation"]]
    for pool in pools.values():
        if len(np.unique(pool)) != len(pool) or np.intersect1d(pool, np.r_[source_ids, evaluation]).size:
            raise ValueError("pool IDs are duplicated or overlap the source or development evaluation")
    ids = np.unique(np.concatenate((source_ids, *pools.values())))
    features = extract_features(args.train_parquet, ids, args.checkpoint, args.device)
    rows = {name: np.searchsorted(ids, pool) for name, pool in pools.items()}
    for reg_covar in args.reg_covars:
        records = run(features, np.searchsorted(ids, source_ids), rows,
                      np.random.default_rng(config["trial"]), reg_covar=reg_covar)
        summary = summarise(records)
    
        root = Path(__file__).resolve().parents[2]
        topic = "density_stability" if reg_covar == REG_COVAR else f"density_stability/reg_covar_{reg_covar:.0e}"
        folder = f"{topic}/trial_{config['trial']}"
        write_csv(root / "results/importance_weighting" / folder / "fits.csv", records)
        write_csv(root / "results/summary/importance_weighting" / folder / "gmm_summary.csv", summary)
        metadata = dict(
            trial=config["trial"], device=args.device, feature_rows=len(ids),
            features_sha256=hashlib.sha256(features.tobytes()).hexdigest(),
            checkpoint_sha256=sha256(args.checkpoint), split_manifest_sha256=sha256(args.split_manifest),
            update_development_manifest_sha256=sha256(args.update_development_manifest),
            pca_fit="source_train", acquired_counts=ACQUIRED_COUNTS, dimensions=DIMENSIONS, models=MODELS,
            seeds=SEEDS, repeats=REPEATS, held_out=HELD_OUT, batch=BATCH, reg_covar=reg_covar, max_iter=MAX_ITER,
            precision="FP32", torch=torch.__version__,
            runner_sha256=sha256(Path(__file__)), weights_sha256=sha256(root / "src/weights.py"),
        )
        (root / "results/summary/importance_weighting" / folder / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n")
        print(f"Trial {config['trial']}, reg_covar {reg_covar:g}: {len(records)} rows, "
              f"{sum(row['rows_with_failed_fit'] for row in summary)} with a failed fit, "
              f"{sum(row['rows_not_converged'] for row in summary)} with a fit that did not converge")
        print("| Pool | Acquired | Dim | Mixture | Failed | Alpha (MIS) | Range over draws and seeds | MIS ESS | Split ESS |")
        print("|---|---:|---:|---|---:|---:|---|---:|---:|")
        for row in summary:
            print(f"| {row['condition']} | {row['acquired']} | {row['dimension']} | "
                  f"{row['components']} {row['covariance']} | {row['rows_with_failed_fit']} | "
                  f"{row['mis_alpha_median']:.2%} | "
                  f"{row['mis_alpha_min']:.2%}–{row['mis_alpha_max']:.2%} | {row['mis_ess_share']:.2%} | "
                  f"{row['split_ess_share']:.2%} |")


if __name__ == "__main__":
    main()
