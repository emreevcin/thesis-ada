"""Label-free, common-fold audit: PCA-8 Gaussian, raw-512 Gaussian and direct logistic ratio.

Domain odds identity: p_T/p_S = (n_S/n_T) P(domain=T|z)/P(domain=S|z).
Bickel et al. (2009), JMLR 10:2137–2155. Domain labels are data provenance,
never class labels. This audit cannot select a CNN method from accuracy.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from scripts.importance_weighting.check_density_candidates import Gaussian, MAIN_BUDGETS, load_main
from src.weights import mis_weights, weight_diagnostics

ROOT = Path(__file__).resolve().parents[2]
C_GRID = [.0001, .001, .01, .1, 1., 10.]


def log_ratio_from_domain_logits(logits, n_source, n_pool):
    """Correct unbalanced domain sampling odds, p_T/p_S = odds(T|z) n_S/n_T."""
    if n_source <= 0 or n_pool <= 0:
        raise ValueError("both domain counts must be positive")
    return np.asarray(logits) + np.log(n_source / n_pool)


def ratio_scores(x, membership, method, seed):
    """Outer-fold scoring; all transforms and inner-CV choices exclude outer held-out rows."""
    scores = np.empty(len(x))
    settings = []
    for train, held in StratifiedKFold(5, shuffle=True, random_state=seed).split(x, membership):
        s, p = train[membership[train] == 0], train[membership[train] == 1]
        if method == "direct_logistic":
            pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
            search = GridSearchCV(pipeline, {"logisticregression__C": C_GRID},
                                  scoring="neg_log_loss", cv=StratifiedKFold(3, shuffle=True, random_state=seed),
                                  n_jobs=1, error_score="raise").fit(x[train], membership[train])
            scores[held] = log_ratio_from_domain_logits(search.decision_function(x[held]), len(s), len(p))
            settings.append(search.best_params_["logisticregression__C"])
        else:
            transform = PCA(8, svd_solver="full").fit(x[s]) if method == "pca8_diag" else None
            z = transform.transform(x) if transform is not None else x
            rule = "diag" if transform is not None else "lw"
            source, pool = Gaussian(rule).fit(z[s]), Gaussian(rule).fit(z[p])
            scores[held] = pool.score_samples(z[held]) - source.score_samples(z[held])
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite held-out log ratio")
    return scores, settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trials", type=int, nargs="+", default=[6960, 6961, 6962, 6963, 6964])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "code_snapshot.py").write_text(Path(__file__).read_text())
    score_output = ROOT / "results/importance_weighting/density_audit" / args.output.name
    score_output.mkdir(parents=True, exist_ok=False)
    records, failures, provenance = [], [], []
    started = time.monotonic()
    for trial in args.trials:
        ids, features, source, pools = load_main(trial)
        provenance.append(dict(trial=trial, feature_sha256=hashlib.sha256(features.tobytes()).hexdigest(),
                               ids_sha256=hashlib.sha256(ids.tobytes()).hexdigest()))
        rng = np.random.default_rng(trial)
        shuffled_s, shuffled_p = rng.permutation(source), rng.permutation(pools["0"])
        cases = {"null_source_halves": tuple(np.array_split(shuffled_s, 2)),
                 "null_pool_halves": tuple(np.array_split(shuffled_p, 2)),
                 **{f"rho_{rho}": (source, pool) for rho, pool in pools.items()}}
        for condition, (s_rows, p_rows) in cases.items():
            x = features[np.r_[s_rows, p_rows]]
            membership = np.r_[np.zeros(len(s_rows), dtype=int), np.ones(len(p_rows), dtype=int)]
            for seed in (0, 1):
                for method in ("pca8_diag", "raw512_lw", "direct_logistic"):
                    try:
                        scores, settings = ratio_scores(x, membership, method, seed)
                        name = f"{trial}_{condition}_{method}_seed{seed}"
                        np.savez_compressed(score_output / f"{name}.npz", log_ratio=scores,
                                            source_ids=ids[s_rows], pool_ids=ids[p_rows])
                        auc = roc_auc_score(membership, scores)
                        domain_logits = scores + np.log(len(p_rows) / len(s_rows))
                        # Stable log loss from logits; no probability clipping for the extreme Gaussian ratios.
                        loss = np.logaddexp(0., np.where(membership, -domain_logits, domain_logits)).mean()
                        source_mean = np.exp(logsumexp(scores[:len(s_rows)]) - np.log(len(s_rows)))
                        for draw in range(3):
                            order = np.random.default_rng(trial + draw + 84000).permutation(len(p_rows))
                            for budget in MAIN_BUDGETS:
                                if budget > len(p_rows):
                                    continue
                                rows = np.r_[np.arange(len(s_rows)), len(s_rows) + order[:budget]]
                                acquired = np.arange(len(rows)) >= len(s_rows)
                                weights = mis_weights(np.zeros(len(rows)), scores[rows], budget).final_weights
                                stats = weight_diagnostics(weights, acquired)
                                records.append(dict(trial=trial, condition=condition, method=method, seed=seed,
                                    draw=draw, budget=budget, source_rows=len(s_rows), pool_rows=len(p_rows),
                                    domain_auc=auc, domain_log_loss=loss, source_raw_ratio_mean=source_mean,
                                    alpha_over_beta=stats["acquired_share"] / (budget / len(rows)), **stats,
                                    top1_share=np.sort(weights)[-max(1, len(weights)//100):].sum()/weights.sum(),
                                    inner_C=json.dumps(settings)))
                    except Exception as error:
                        failures.append(dict(trial=trial, condition=condition, method=method, seed=seed,
                                             error=repr(error)))
                    pd.DataFrame(records).to_csv(args.output / "records.csv", index=False)
                    (args.output / "failures.json").write_text(json.dumps(failures, indent=2))
            print(f"{trial} {condition}: {len(records)} records, {len(failures)} failures", flush=True)
    frame = pd.DataFrame(records)
    metrics = ["domain_auc", "domain_log_loss", "source_raw_ratio_mean", "alpha_over_beta", "ess_share", "top1_share"]
    # Draws and fold seeds stay nested within a repeat; they are not independent repeats.
    repeat = frame.groupby(["trial", "condition", "method", "budget"])[metrics].median()
    repeat.to_csv(args.output / "per_repeat.csv")
    repeat.groupby(["condition", "method", "budget"])[metrics].agg(["median", "min", "max"]).to_csv(
        args.output / "summary.csv")
    metadata = dict(trials=list(args.trials), outer_folds=5, fold_seeds=[0, 1], random_draws=3,
                    logistic_C=C_GRID, inner_folds=3,
                    seconds=time.monotonic()-started, provenance=provenance,
                    class_labels_read=False, cnn_updates=0, automatic_density_replacement=False,
                    score_output=str(score_output.relative_to(ROOT)),
                    limitation="common-fold diagnostic; PCA transform fitted inside fold differs from frozen all-source PCA",
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(dict(seconds=metadata["seconds"], rows=len(frame), failures=len(failures))))


if __name__ == "__main__":
    main()
