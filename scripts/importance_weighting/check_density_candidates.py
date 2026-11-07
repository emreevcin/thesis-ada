"""Step 4B follow-up: three density candidates, and how much drift a PCA projection discards.

Candidates for p_S (source rows) and p_T (whole pool), one Gaussian each:
  pca8_diag    source-only PCA to 8 dimensions, diagonal covariance, ridge 0.01 (4B proposal)
  pca16_lw     source-only PCA to 16 dimensions, full covariance with Ledoit-Wolf shrinkage
  raw512_lw    raw 512 features, full covariance with Ledoit-Wolf shrinkage
  raw512_half  raw 512 features, covariance shrunk halfway to a scaled identity (fixed strong shrinkage)
Each candidate runs through the 4B battery: exact nulls, source vs fresh rho 0 pool, rho 0.6 and 1,
in-sample and 5-fold cross-fitted densities, budgets 25-2,000, a fine-type audit after weighting.

PCA-loss diagnostics, label-free (only domain membership: source row or pool row):
  domain classifier  out-of-fold AUC of a logistic regression separating pool from source rows on
                     PCA-k features (k = 2 ... 256) and on the raw 512 features.
  shift spectrum     per principal component j of the source-only PCA, the standardised mean shift
                     d_j = (mean_T - mean_S) / sd_S and the log variance ratio, minus their null expectation.

python -m scripts.importance_weighting.check_density_candidates
(Reads the feature cache written by check_density_reliability.) The run ends by writing the per-fit
summary read by plot_density_figures.py; `... check_density_candidates summary` rewrites only that.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.linalg import cho_factor, cho_solve
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from scripts.importance_weighting.check_density_reliability import BUDGETS, DRAWS, FOLD_SEEDS, FOLDS, auc, top_share
from scripts.importance_weighting.check_gmm_stability import write_csv
from src.weights import mis_weights, source_iw_weights, weight_diagnostics

ROOT = Path(__file__).resolve().parents[2]
CANDIDATES = ("pca8_diag", "pca16_lw", "raw512_lw", "raw512_half")
PCA_LEVELS = (2, 4, 8, 16, 32, 64, 128, 256)


class Gaussian:
    """One Gaussian; covariance by the named rule. score_samples returns log densities."""

    def __init__(self, rule):
        self.rule = rule

    def fit(self, x):
        self.mean = x.mean(0)
        if self.rule == "diag":
            covariance = np.diag(x.var(0) + 0.01)
            self.shrinkage = None
        elif self.rule == "lw":
            estimator = LedoitWolf().fit(x)
            covariance, self.shrinkage = estimator.covariance_, float(estimator.shrinkage_)
        else:
            sample = np.cov(x, rowvar=False, bias=True)
            target = np.trace(sample) / len(sample) * np.eye(len(sample))
            covariance, self.shrinkage = 0.5 * sample + 0.5 * target, 0.5
        self.factor = cho_factor(covariance, lower=True)
        self.log_det = 2 * np.log(np.diag(self.factor[0])).sum()
        return self

    def score_samples(self, x):
        centred = x - self.mean
        mahalanobis = np.einsum("ij,ji->i", centred, cho_solve(self.factor, centred.T))
        return -0.5 * (mahalanobis + self.log_det + x.shape[1] * np.log(2 * np.pi))


def representation(candidate, features, s_rows):
    if candidate.startswith("pca"):
        k = int(candidate[3:].split("_")[0])
        return PCA(n_components=k, random_state=0).fit(features[s_rows]).transform(features)
    return features


def rule(candidate):
    return candidate.split("_")[1]


def densities(x, s_rows, t_rows, candidate, mode, fold_seed):
    rows = np.r_[s_rows, t_rows]
    if mode == "in_sample":
        s_model, t_model = (Gaussian(rule(candidate)).fit(x[r]) for r in (s_rows, t_rows))
        return s_model.score_samples(x[rows]), t_model.score_samples(x[rows]), s_model.shrinkage
    rng = np.random.default_rng(fold_seed)
    folds = [rng.permutation(len(r)) % FOLDS for r in (s_rows, t_rows)]
    log_s, log_t = np.empty(len(rows)), np.empty(len(rows))
    for k in range(FOLDS):
        held = np.r_[folds[0] == k, folds[1] == k]
        s_model, t_model = (Gaussian(rule(candidate)).fit(x[r[f != k]]) for r, f in zip((s_rows, t_rows), folds))
        log_s[held], log_t[held] = s_model.score_samples(x[rows[held]]), t_model.score_samples(x[rows[held]])
    return log_s, log_t, s_model.shrinkage


def domain_auc(x, s_rows, t_rows, seed):
    """Out-of-fold AUC of a standardised logistic regression separating T rows from S rows."""
    data, membership = x[np.r_[s_rows, t_rows]], np.r_[np.zeros(len(s_rows)), np.ones(len(t_rows))]
    scores = np.empty(len(data))
    for train, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(data, membership):
        scaler = StandardScaler().fit(data[train])
        model = LogisticRegression(C=1.0, max_iter=2000).fit(scaler.transform(data[train]), membership[train])
        scores[test] = model.decision_function(scaler.transform(data[test]))
    return auc(scores[membership == 1], scores[membership == 0]), scores


MAIN_BUDGETS = (25, 125, 250, 500, 1000, 1500, 2000, 2500)  # D-09 grid on the 2,500-image pool


def _find_train_parquet() -> Path:
    candidates = [
        *Path.home().glob("Projects/active_learning_pipeline/image/.cache/hf/datasets--uoft-cs--cifar100/snapshots/*/cifar100/train-00000-of-00001.parquet"),
        *Path.home().glob(".cache/huggingface/hub/datasets--uoft-cs--cifar100/snapshots/*/cifar100/train-00000-of-00001.parquet"),
        *(ROOT / "data").glob("**/train-00000-of-00001.parquet"),
    ]
    if candidates:
        return candidates[0]
    raise FileNotFoundError("cifar100 train-00000-of-00001.parquet not found.")


def _find_run(trial: int) -> Path:
    lr_root = ROOT / "results/cifar_source_validation/learning_rate"
    matches = list(lr_root.glob(f"source_split_*_{trial}")) or list(lr_root.glob(f"*_{trial}"))
    if not matches:
        raise FileNotFoundError(f"No source split run found for trial {trial}")
    return matches[0] / "lr_0.003"


def load_main(trial, device="mps"):
    """Like load(), but with the main-design 2,500-image pools of a development trial (no labels read).

    Used for label-free diagnostics at the exact main-experiment budgets. Features are cached.
    """
    from scripts.importance_weighting.check_cifar_density import extract_features, sha256

    run = _find_run(trial)
    with np.load(ROOT / f"results/cifar_data_design/thesis/trial_{trial}/split_ids.npz") as manifest:
        source_ids = manifest["source_train"]
        pool_ids = {name: manifest[f"rho_{name}_target_pool"] for name in ("0", "0.6", "1")}
        held = np.r_[manifest["source_validation"], manifest["target_development_seen"],
                     manifest["target_development_unseen"], manifest["test_inventory"]]
    for pool in pool_ids.values():
        if len(pool) != 2500 or np.isin(pool, np.r_[held, source_ids]).any():
            raise ValueError("main pool overlaps held-out rows")
    ids = np.unique(np.concatenate([source_ids, *pool_ids.values()]))
    cache = ROOT / f"results/importance_weighting/features/main_trial_{trial}.npz"
    checkpoint = run / "source_2000/best.pt"
    if cache.exists():
        with np.load(cache) as saved:
            if not np.array_equal(saved["ids"], ids) or saved["checkpoint_sha256"].item() != sha256(checkpoint):
                raise ValueError("cached main-pool features do not match")
            features = saved["features"]
    else:
        parquet = _find_train_parquet()
        features = extract_features(parquet, ids, checkpoint, device)
        np.savez(cache, ids=ids, features=features, checkpoint_sha256=sha256(checkpoint))
    position = lambda rows: np.searchsorted(ids, rows)
    return ids, features, position(source_ids), {k: position(v) for k, v in pool_ids.items()}


def load_for_diagnostics(trial):
    """POOLS=main selects the 2,500-image main-design pools; default the 2,000-image development pools."""
    import os
    return load_main(trial) if os.environ.get("POOLS") == "main" else load(trial)


def load(trial):
    run = _find_run(trial)
    manifests = ROOT / f"results/cifar_data_design/thesis/trial_{trial}"
    with np.load(manifests / "split_ids.npz") as manifest:
        source_ids = manifest["source_train"]
    with np.load(manifests / "update_development_ids.npz") as manifest:
        pool_ids = {name: manifest[f"input_rho_{name}_pool"] for name in ("0", "0.6", "1")}
    with np.load(ROOT / f"results/importance_weighting/features/trial_{trial}.npz") as saved:
        ids, features = saved["ids"], saved["features"]
    if not np.array_equal(ids, np.unique(np.concatenate([source_ids, *pool_ids.values()]))):
        raise ValueError("feature cache does not match the manifests")
    position = lambda rows: np.searchsorted(ids, rows)
    return ids, features, position(source_ids), {k: position(v) for k, v in pool_ids.items()}


def main():
    config = json.loads((ROOT / "results/summary/importance_weighting/density_reliability/metadata.json").read_text())
    parquet = _find_train_parquet()
    weights_rows, classifier_rows, spectrum_rows, audit_rows = [], [], [], []
    for checkpoint in config["checkpoints"]:
        trial = checkpoint["trial"]
        ids, features, source, pools = load(trial)
        rng = np.random.default_rng(trial + 52000)
        pairs = {"train_vs_fresh": (source, pools["0"]), "shift_0.6": (source, pools["0.6"]),
                 "shift_1": (source, pools["1"])}
        for split_seed in (0, 1):
            halves = np.random.default_rng(trial * 10 + split_seed)
            order = halves.permutation(source)
            pairs[f"null_source_halves_{split_seed}"] = (order[:1000], order[1000:])
            order = halves.permutation(pools["0"])
            pairs[f"null_pool_halves_{split_seed}"] = (order[:1000], order[1000:])
        fine = pq.read_table(parquet, columns=["fine_label"])["fine_label"].to_numpy()
        seen_types = np.unique(fine[ids[source]])
        for name, (s_rows, t_rows) in pairs.items():
            condition = name.rsplit("_", 1)[0] if "halves" in name else name
            split_seed = int(name[-1]) if "halves" in name else 0
            n_s = len(s_rows)
            # PCA-loss diagnostics (no density fit, no target labels).
            pca = PCA(random_state=0).fit(features[s_rows])
            projected = pca.transform(features)
            for k in (*PCA_LEVELS, 512):
                x = features if k == 512 else projected[:, :k]
                value, scores = domain_auc(x, s_rows, t_rows, trial)
                classifier_rows.append(dict(trial=trial, pair=name, condition=condition, split_seed=split_seed,
                                            features="raw 512" if k == 512 else f"PCA {k}", k=k, domain_auc=value))
                if name == "shift_0.6":
                    pool_scores = scores[n_s:]
                    unseen = ~np.isin(fine[ids[t_rows]], seen_types)
                    audit_rows.append(dict(trial=trial, model=f"domain classifier, {'raw 512' if k == 512 else f'PCA {k}'}",
                                           unseen_vs_seen_auc=auc(pool_scores[unseen], pool_scores[~unseen])))
            sd = projected[s_rows].std(0)
            mean_shift = (projected[t_rows].mean(0) - projected[s_rows].mean(0)) / sd
            variance_ratio = np.log(projected[t_rows].var(0) / projected[s_rows].var(0))
            noise = 1 / n_s + 1 / len(t_rows)
            for j in range(projected.shape[1]):
                spectrum_rows.append(dict(trial=trial, pair=name, condition=condition, component=j + 1,
                                          variance_share=float(pca.explained_variance_ratio_[j]),
                                          mean_shift_sq_excess=float(mean_shift[j] ** 2 - noise),
                                          log_variance_ratio_sq_excess=float(variance_ratio[j] ** 2
                                                                             - 2 / n_s - 2 / len(t_rows))))
            # Candidate weights.
            draws = {b: [rng.permutation(len(t_rows))[:b] for _ in range(DRAWS if b < len(t_rows) else 1)]
                     for b in BUDGETS if b <= len(t_rows)}
            for candidate in CANDIDATES:
                x = representation(candidate, features, s_rows)
                for mode, fold_seed in [("in_sample", None)] + [("cross_fit", f) for f in FOLD_SEEDS]:
                    log_s, log_t, shrinkage = densities(x, s_rows, t_rows, candidate, mode, fold_seed)
                    ratio = log_t - log_s
                    base = dict(trial=trial, pair=name, condition=condition, split_seed=split_seed,
                                candidate=candidate, mode=mode, fold_seed=fold_seed, shrinkage=shrinkage,
                                s_ll_on_s=float(log_s[:n_s].mean()), t_ll_on_t=float(log_t[n_s:].mean()),
                                domain_auc=auc(ratio[n_s:], ratio[:n_s]))
                    if name == "shift_0.6" and mode == "cross_fit" and fold_seed == 0:
                        unseen = ~np.isin(fine[ids[t_rows]], seen_types)
                        audit_rows.append(dict(trial=trial, model=candidate,
                                               unseen_vs_seen_auc=auc(ratio[n_s:][unseen], ratio[n_s:][~unseen])))
                    for budget, picks in draws.items():
                        for draw, picked in enumerate(picks):
                            update = np.r_[np.arange(n_s), n_s + picked]
                            acquired = np.arange(len(update)) >= n_s
                            mis = mis_weights(log_s[update], log_t[update], budget).final_weights
                            stats = weight_diagnostics(mis, acquired)
                            iw = source_iw_weights(log_s[:n_s], log_t[:n_s], budget).final_weights
                            weights_rows.append(dict(base, budget=budget, draw=draw, beta=budget / len(update),
                                                     mis_alpha=stats["acquired_share"], mis_ess_share=stats["ess_share"],
                                                     mis_top1_share=top_share(mis),
                                                     iw_ess_share=weight_diagnostics(iw, acquired)["ess_share"]))
            print(f"trial {trial} {name} done", flush=True)
    write_csv(ROOT / "results/importance_weighting/density_candidates/weights.csv", weights_rows)
    out = ROOT / "results/summary/importance_weighting/density_candidates"
    write_csv(out / "domain_classifier.csv", classifier_rows)
    write_csv(out / "fine_type_audit.csv", audit_rows)
    write_csv(ROOT / "results/importance_weighting/density_candidates/shift_spectrum.csv", spectrum_rows)
    summarise_weights()


def summarise_weights():
    """Reduce the Random draws to their median within each fitted density (trial, pair, candidate, mode,
    fold seed) and budget. ar = alpha / beta; auc, sll, tll and shr are per-fit values.
    Output: results/summary/importance_weighting/density_candidates/weights_by_fit.csv."""
    import pandas as pd

    records = pd.read_csv(ROOT / "results/importance_weighting/density_candidates/weights.csv")
    records["fold_seed"] = records["fold_seed"].fillna(-1)  # in-sample fits have no fold seed
    records["ar"] = records.mis_alpha / records.beta
    keys = ["trial", "pair", "condition", "candidate", "mode", "fold_seed", "budget"]
    table = records.groupby(keys).agg(
        ar=("ar", "median"), ess=("mis_ess_share", "median"), top1=("mis_top1_share", "median"),
        iw_ess=("iw_ess_share", "median"), auc=("domain_auc", "first"), sll=("s_ll_on_s", "first"),
        tll=("t_ll_on_t", "first"), shr=("shrinkage", "first")).reset_index()
    table["fold_seed"] = table["fold_seed"].replace(-1, np.nan)
    table.to_csv(ROOT / "results/summary/importance_weighting/density_candidates/weights_by_fit.csv", index=False)


if __name__ == "__main__":
    summarise_weights() if sys.argv[1:] == ["summary"] else main()
