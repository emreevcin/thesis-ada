"""Step 4B: reliability of the MIS / IW density estimates (p_S on source, p_T on the pool).

For each frozen source checkpoint and each pair (S rows, T rows):
  null_source_halves  two random halves of the source training rows (exact null, CNN-training images)
  null_pool_halves    two random halves of the rho 0 development pool (exact null, unseen-by-CNN images)
  train_vs_fresh      source training rows vs the rho 0 pool (same fine types; CNN saw only the source)
  shift_0.6, shift_1  source training rows vs the rho 0.6 / rho 1 pool
fit p_S on S and p_T on T in two modes:
  in_sample  both densities fitted on all rows and evaluated on the same rows (the runner's current mode)
  cross_fit  5 folds; each row is scored by densities fitted without its fold
Settings: source-only PCA to 8/16/32 dimensions with 1/2/4 diagonal or 1/2 full components, and raw
512 features with 1/2 diagonal components; reg_covar 0.01; EM seeds 0-2 for multi-component fits.
Per budget and Random draw: beta, MIS alpha, alpha/beta, ESS share, top-1% weight share, IW alpha and
ESS. Budget-free: mean in-sample and cross-fitted log likelihood, and the AUC of log p_T - log p_S for
separating T rows from S rows. After all weights are computed, an audit reads fine labels to score
how well the ratio separates unseen from seen fine types inside the rho 0.6 pool.

python -m scripts.importance_weighting.check_density_reliability <train_parquet> --device mps
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import rankdata
from sklearn.decomposition import PCA

from scripts.importance_weighting.check_gmm_stability import fit, write_csv
from src.weights import mis_weights, source_iw_weights, weight_diagnostics

ROOT = Path(__file__).resolve().parents[2]
MODELS = {8: ((1, "diag"), (2, "diag"), (4, "diag"), (1, "full"), (2, "full")),
          16: ((1, "diag"), (2, "diag"), (4, "diag"), (1, "full"), (2, "full")),
          32: ((1, "diag"), (2, "diag"), (4, "diag"), (1, "full"), (2, "full")),
          512: ((1, "diag"), (2, "diag"))}
BUDGETS = (25, 125, 250, 500, 1000, 1500, 2000)
DRAWS, FOLDS, FOLD_SEEDS, FIT_SEEDS, REG = 10, 5, (0, 1), (0, 1, 2), 0.01


def auc(positive, negative):
    """Mann-Whitney AUC: probability that a positive scores above a negative."""
    ranks = rankdata(np.r_[positive, negative])
    return float((ranks[:len(positive)].sum() - len(positive) * (len(positive) + 1) / 2)
                 / (len(positive) * len(negative)))


def top_share(weights, fraction=0.01):
    count = max(1, int(round(fraction * len(weights))))
    return float(np.sort(weights)[-count:].sum() / weights.sum())


def densities(x, s_rows, t_rows, components, covariance, seed, mode, fold_seed):
    """Log p_S and log p_T on s_rows followed by t_rows; None if a fit fails."""
    rows = np.r_[s_rows, t_rows]
    if mode == "in_sample":
        models = [fit(x[r], components, covariance, seed, REG) for r in (s_rows, t_rows)]
        if any(model is None for model, _ in models):
            return None
        return tuple(model.score_samples(x[rows]) for model, _ in models)
    rng = np.random.default_rng(fold_seed)
    folds = [rng.permutation(len(r)) % FOLDS for r in (s_rows, t_rows)]
    log_s, log_t = np.empty(len(rows)), np.empty(len(rows))
    for k in range(FOLDS):
        held = np.r_[folds[0] == k, folds[1] == k]
        models = [fit(x[r[f != k]], components, covariance, seed, REG) for r, f in zip((s_rows, t_rows), folds)]
        if any(model is None for model, _ in models):
            return None
        log_s[held] = models[0][0].score_samples(x[rows[held]])
        log_t[held] = models[1][0].score_samples(x[rows[held]])
    return log_s, log_t


def run_checkpoint(features, source, pools, trial):
    rng = np.random.default_rng(trial + 47000)
    pairs = {"train_vs_fresh": (source, pools["0"]), "shift_0.6": (source, pools["0.6"]),
             "shift_1": (source, pools["1"])}
    for split_seed in (0, 1):
        halves = np.random.default_rng(trial * 10 + split_seed)
        order = halves.permutation(source)
        pairs[f"null_source_halves_{split_seed}"] = (order[:1000], order[1000:])
        order = halves.permutation(pools["0"])
        pairs[f"null_pool_halves_{split_seed}"] = (order[:1000], order[1000:])
    records, ratios = [], []
    for name, (s_rows, t_rows) in pairs.items():
        pca = PCA(n_components=32, random_state=0).fit(features[s_rows])
        reduced = pca.transform(features)
        draws = {b: [rng.permutation(len(t_rows))[:b] for _ in range(DRAWS if b < len(t_rows) else 1)]
                 for b in BUDGETS if b <= len(t_rows)}
        n_s = len(s_rows)
        for dimension, models in MODELS.items():
            x = features if dimension == 512 else reduced[:, :dimension]
            for components, covariance in models:
                for seed in (FIT_SEEDS if components > 1 else FIT_SEEDS[:1]):
                    for mode, fold_seed in [("in_sample", None)] + [("cross_fit", f) for f in FOLD_SEEDS]:
                        setting = dict(trial=trial, pair=name, condition=name.rsplit("_", 1)[0] if "halves" in name
                                       else name, split_seed=int(name[-1]) if "halves" in name else 0,
                                       dimension=dimension, components=components, covariance=covariance,
                                       fit_seed=seed, mode=mode, fold_seed=fold_seed)
                        logs = densities(x, s_rows, t_rows, components, covariance, seed, mode, fold_seed)
                        if logs is None:
                            records.append(dict(setting, error="fit failed"))
                            continue
                        log_s, log_t = logs
                        ratio = log_t - log_s
                        base = dict(setting, s_ll_on_s=float(log_s[:n_s].mean()), t_ll_on_t=float(log_t[n_s:].mean()),
                                    domain_auc=auc(ratio[n_s:], ratio[:n_s]),
                                    mean_log_ratio_gap=float(ratio[n_s:].mean() - ratio[:n_s].mean()))
                        if name == "shift_0.6" and mode == "cross_fit" and fold_seed == 0:
                            ratios.append((setting, t_rows, ratio[n_s:]))
                        for budget, picks in draws.items():
                            for draw, picked in enumerate(picks):
                                update = np.r_[np.arange(n_s), n_s + picked]
                                acquired = np.arange(len(update)) >= n_s
                                mis = mis_weights(log_s[update], log_t[update], budget).final_weights
                                stats = weight_diagnostics(mis, acquired)
                                iw = source_iw_weights(log_s[:n_s], log_t[:n_s], budget).final_weights
                                iw_stats = weight_diagnostics(iw, acquired)
                                records.append(dict(base, budget=budget, draw=draw, beta=budget / len(update),
                                                    mis_alpha=stats["acquired_share"], mis_ess_share=stats["ess_share"],
                                                    mis_top1_share=top_share(mis), iw_alpha=iw_stats["acquired_share"],
                                                    iw_ess_share=iw_stats["ess_share"], iw_top1_share=top_share(iw)))
        print(f"trial {trial} {name}: {len(records)} records", flush=True)
    return records, ratios


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("train_parquet", type=Path)
    parser.add_argument("--device", default="mps", choices=("mps", "cpu", "cuda"))
    args = parser.parse_args()
    from scripts.importance_weighting.check_cifar_density import extract_features, sha256

    records, audit, metadata = [], [], []
    cache = ROOT / "results/importance_weighting/features"
    cache.mkdir(parents=True, exist_ok=True)
    for split in sorted((ROOT / "results/cifar_source_validation/learning_rate").glob("source_split_*")):
        run = split / "lr_0.003"
        config = json.loads((run / "config.json").read_text())
        trial = config["trial"]
        if sha256(args.train_parquet) != config["train_parquet_sha256"]:
            raise ValueError("training parquet does not match the source checkpoint")
        manifests = ROOT / f"results/cifar_data_design/thesis/trial_{trial}"
        with np.load(manifests / "split_ids.npz") as manifest:
            source_ids = manifest["source_train"]
        with np.load(run / "development_ids.npz") as manifest:
            if not np.array_equal(source_ids, manifest["source"]):
                raise ValueError("source manifest does not match the checkpoint")
        with np.load(manifests / "update_development_ids.npz") as manifest:
            pool_ids = {name: manifest[f"input_rho_{name}_pool"] for name in ("0", "0.6", "1")}
            evaluation = np.r_[manifest["seen_evaluation"], manifest["unseen_evaluation"]]
        for pool in pool_ids.values():
            if np.intersect1d(pool, np.r_[source_ids, evaluation]).size:
                raise ValueError("pool overlaps source or development evaluation")
        ids = np.unique(np.concatenate([source_ids, *pool_ids.values()]))
        checkpoint = run / "source_2000/best.pt"
        stored = cache / f"trial_{trial}.npz"
        if stored.exists():
            with np.load(stored) as saved:
                if saved["checkpoint_sha256"].item() != sha256(checkpoint) or not np.array_equal(saved["ids"], ids):
                    raise ValueError("cached features do not match the checkpoint or IDs")
                features = saved["features"]
        else:
            features = extract_features(args.train_parquet, ids, checkpoint, args.device)
            np.savez(stored, ids=ids, features=features, checkpoint_sha256=sha256(checkpoint))
        position = lambda rows: np.searchsorted(ids, rows)
        trial_records, ratios = run_checkpoint(features, position(source_ids),
                                               {k: position(v) for k, v in pool_ids.items()}, trial)
        records += trial_records
        # Audit after all weights exist: fine labels identify seen and unseen fine types.
        fine = pq.read_table(args.train_parquet, columns=["fine_label"])["fine_label"].to_numpy()
        seen_types = np.unique(fine[source_ids])
        for setting, t_rows, ratio in ratios:
            unseen = ~np.isin(fine[ids[t_rows]], seen_types)
            audit.append(dict(setting, unseen_rows=int(unseen.sum()), seen_rows=int((~unseen).sum()),
                              unseen_vs_seen_auc=auc(ratio[unseen], ratio[~unseen])))
        metadata.append(dict(trial=trial, checkpoint_sha256=sha256(checkpoint), feature_rows=len(ids),
                             features_sha256=hashlib.sha256(features.tobytes()).hexdigest()))
    write_csv(ROOT / "results/importance_weighting/density_reliability/records.csv", records)
    out = ROOT / "results/summary/importance_weighting/density_reliability"
    write_csv(out / "fine_type_audit.csv", audit)
    (out / "metadata.json").write_text(json.dumps(dict(
        checkpoints=metadata, device=args.device, models={str(k): v for k, v in MODELS.items()}, budgets=BUDGETS,
        draws=DRAWS, folds=FOLDS, fold_seeds=FOLD_SEEDS, fit_seeds=FIT_SEEDS, reg_covar=REG,
        runner_sha256=sha256(Path(__file__)), weights_sha256=sha256(ROOT / "src/weights.py")), indent=2) + "\n")


if __name__ == "__main__":
    main()
