"""Step 4C: which distribution does each weighted training set approximate, under which acquisition?

For each repeat (frozen source checkpoint), input-drift development pool (rho 0, 0.6, 1) and budget
(25, 250, 1,000, 2,000), three label-free acquisition functions select from the pool:
  random    uniform without replacement, 5 nested draws
  entropy   top-k predictive entropy of the source model (fc layer applied to the frozen features)
  k-center  greedy core-set (Sener and Savarese, ICLR 2018), centres start at the labelled source rows,
            Euclidean distance on the raw 512 features
The weights come from the runner's own code path (make_weights, raw512_crossfit_logs):
Equal, IW, MIS, MIS split (PCA-8 diagonal, D-11) and MIS, MIS split (raw-512 Ledoit-Wolf cross-fitted).

Checks
  invariance    p_S and p_T do not change with the acquisition function or the budget (asserted)
  boundary      at 2,000 labels the whole pool is acquired: every acquisition selects the same set and
                yields identical weights (asserted)
  closeness     weighted MMD^2 between the weighted source+acquired set and the pool, Gaussian kernel,
                median-distance bandwidth, in the PCA-8 space and in the raw 512 space (primary)
  domain AUC    out-of-fold AUC of a weighted logistic regression, training set vs pool, PCA-8 space,
                first draw only (secondary)
  composition   acquired class and unseen-fine-type shares vs the pool; labels read only after weighting
  BIC           platform-like model choice: GMM components 1-5, diagonal/full, chosen by BIC on a 30%
                held-out split, for p_S and p_T (standard BIC; the platform's modified penalty is unknown)

python -m scripts.importance_weighting.check_reference_targets
"""

import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from scripts.cifar_source_validation.validate_weighted_update import make_weights, raw512_crossfit_logs
from scripts.importance_weighting.check_density_candidates import MAIN_BUDGETS, load_for_diagnostics as load
from scripts.importance_weighting.check_gmm_stability import write_csv
from src.weights import weight_diagnostics

ROOT = Path(__file__).resolve().parents[2]
BUDGETS = MAIN_BUDGETS if os.environ.get("POOLS") == "main" else (25, 250, 1000, 2000)
RANDOM_DRAWS = 5
ARMS = ("equal", "iw", "mis", "mis_split", "mis_raw512", "mis_split_raw512")


def entropy_order(features, pool, checkpoint):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    logits = features[pool] @ state["fc.weight"].numpy().astype(float).T + state["fc.bias"].numpy()
    logits -= logits.max(1, keepdims=True)
    probability = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    entropy = -(probability * np.log(np.clip(probability, 1e-300, None))).sum(1)
    return pool[np.argsort(-entropy, kind="stable")]


def kcenter_order(features, source, pool):
    """Greedy k-center: repeatedly take the pool row farthest from all centres (source rows first)."""
    distance = cdist(features[pool], features[source]).min(1)
    order = []
    for _ in range(len(pool)):
        pick = int(np.argmax(distance))
        order.append(pool[pick])
        distance = np.minimum(distance, np.linalg.norm(features[pool] - features[pool[pick]], axis=1))
        distance[pick] = -np.inf
    return np.array(order)


class Kernel:
    """Gaussian kernel on source + pool rows; weighted MMD^2 against the uniform pool."""

    def __init__(self, x, source, pool, rng):
        self.rows = np.r_[source, pool]
        sample = rng.choice(len(self.rows), 1000, replace=False)
        bandwidth = np.median(cdist(x[self.rows[sample]], x[self.rows[sample]]))
        self.k = np.exp(-cdist(x[self.rows], x[self.rows]) ** 2 / (2 * bandwidth ** 2))
        self.index = {int(r): i for i, r in enumerate(self.rows)}
        pool_index = np.array([self.index[int(r)] for r in pool])
        self.to_pool = self.k[:, pool_index].mean(1)
        self.pool_term = self.k[np.ix_(pool_index, pool_index)].mean()

    def mmd2(self, rows, weights):
        index = np.array([self.index[int(r)] for r in rows])
        w = np.asarray(weights, float) / np.sum(weights)
        return float(w @ self.k[np.ix_(index, index)] @ w - 2 * w @ self.to_pool[index] + self.pool_term)


def weighted_domain_auc(x, rows, weights, pool, seed):
    data = np.r_[x[rows], x[pool]]
    member = np.r_[np.zeros(len(rows)), np.ones(len(pool))]
    sample_weight = np.r_[np.asarray(weights) * len(pool) / np.sum(weights), np.ones(len(pool))]
    scores = np.empty(len(data))
    for train, test in StratifiedKFold(5, shuffle=True, random_state=seed).split(data, member):
        scaler = StandardScaler().fit(data[train])
        model = LogisticRegression(max_iter=2000).fit(scaler.transform(data[train]), member[train],
                                                      sample_weight=sample_weight[train])
        scores[test] = model.decision_function(scaler.transform(data[test]))
    # Weighted AUC: probability that a pool row scores above a training row drawn with its weight.
    positive = np.sort(scores[member == 1])
    negative = scores[member == 0]
    w = sample_weight[member == 0] / sample_weight[member == 0].sum()
    below = np.searchsorted(positive, negative, side="left")
    tied = np.searchsorted(positive, negative, side="right") - below
    above = len(positive) - below - tied
    return float(w @ ((above + 0.5 * tied) / len(positive)))


def bic_choice(x, rows, rng):
    order = rng.permutation(rows)
    split = int(0.7 * len(order))
    fit_rows, held = order[:split], order[split:]
    results = []
    for covariance in ("diag", "full"):
        if covariance == "full" and x.shape[1] > 32:
            continue
        for components in range(1, 6):
            model = GaussianMixture(components, covariance_type=covariance, reg_covar=0.01, max_iter=500,
                                    random_state=0).fit(x[fit_rows])
            results.append((model.bic(x[held]), components, covariance))
    return min(results)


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


def main():
    parquet = _find_train_parquet()
    records, composition, bic_rows, checks = [], [], [], []
    for trial in (6960, 6961, 6962):
        ids, features, source, pools = load(trial)
        run = _find_run(trial)
        checkpoint = run / "source_2000/best.pt"
        rng = np.random.default_rng(trial + 61000)
        pca8 = PCA(n_components=8, random_state=0).fit(features[source]).transform(features)
        for rho, pool in pools.items():
            orders = {f"random_{d}": rng.permutation(pool) for d in range(RANDOM_DRAWS)}
            orders["entropy"] = entropy_order(features, pool, checkpoint)
            orders["k-center"] = kcenter_order(features, source, pool)
            raw512 = raw512_crossfit_logs(features, source, pool)
            kernels = {"PCA 8": Kernel(pca8, source, pool, rng), "raw 512": Kernel(features, source, pool, rng)}
            row_logs, reference_weights = {}, {}
            for name, order in orders.items():
                acquisition = name.split("_")[0]
                for budget in BUDGETS:
                    selected = order[:budget]
                    weights, logs, _ = make_weights(features, source, pool, selected, raw512)
                    # Invariance: every row keeps the same log p_S and log p_T whatever is acquired.
                    for position, row in enumerate(np.r_[source, selected]):
                        values = tuple(v[position] for v in logs.values())
                        if row_logs.setdefault(int(row), values) != values:
                            raise AssertionError(f"densities of row {row} changed under {name}, budget {budget}")
                    if budget == len(pool):
                        key = np.argsort(selected)
                        current = {arm: weights[arm][len(source):][key] for arm in ARMS}
                        if reference_weights:
                            for arm in ARMS:
                                if not np.allclose(current[arm], reference_weights[arm], rtol=1e-12, atol=0):
                                    raise AssertionError(f"full-pool weights differ for {arm} under {name}")
                        reference_weights = current
                    rows = np.r_[source, selected]
                    acquired = np.arange(len(rows)) >= len(source)
                    base = dict(trial=trial, condition=f"rho_{rho}", acquisition=acquisition, draw=name,
                                budget=budget, beta=budget / len(rows),
                                acquired_mmd2_pca8=kernels["PCA 8"].mmd2(selected, np.ones(budget)),
                                acquired_mmd2_raw512=kernels["raw 512"].mmd2(selected, np.ones(budget)))
                    for arm in ARMS:
                        stats = weight_diagnostics(weights[arm], acquired)
                        record = dict(base, arm=arm, alpha=stats["acquired_share"], ess_share=stats["ess_share"],
                                      mmd2_pca8=kernels["PCA 8"].mmd2(rows, weights[arm]),
                                      mmd2_raw512=kernels["raw 512"].mmd2(rows, weights[arm]))
                        if name in ("random_0", "entropy", "k-center"):
                            record["weighted_domain_auc_pca8"] = weighted_domain_auc(pca8, rows, weights[arm],
                                                                                    pool, trial)
                        records.append(record)
            checks.append(dict(trial=trial, condition=f"rho_{rho}", invariance="passed", full_pool_boundary="passed"))
            for (component_space, x) in (("PCA 8", pca8), ("raw 512", features)):
                for role, rows in (("source", source), ("pool", pool)):
                    value, components, covariance = bic_choice(x, rows, rng)
                    bic_rows.append(dict(trial=trial, condition=f"rho_{rho}", space=component_space, role=role,
                                         components=components, covariance=covariance, held_out_bic=value))
            print(f"trial {trial} rho {rho}: {len(records)} records", flush=True)
            # Audit after all weights: class and unseen-type composition of each acquisition.
            table = pq.read_table(parquet, columns=["coarse_label", "fine_label"])
            coarse, fine = (table[c].to_numpy() for c in ("coarse_label", "fine_label"))
            seen = np.unique(fine[ids[source]])
            pool_unseen = float((~np.isin(fine[ids[pool]], seen)).mean())
            pool_class = np.bincount(coarse[ids[pool]], minlength=20) / len(pool)
            for name, order in orders.items():
                for budget in BUDGETS:
                    picked = ids[order[:budget]]
                    share = np.bincount(coarse[picked], minlength=20) / budget
                    composition.append(dict(trial=trial, condition=f"rho_{rho}", acquisition=name.split("_")[0],
                                            draw=name, budget=budget, pool_unseen_share=pool_unseen,
                                            acquired_unseen_share=float((~np.isin(fine[picked], seen)).mean()),
                                            class_total_variation=float(0.5 * np.abs(share - pool_class).sum()),
                                            classes_missing=int(((share == 0) & (pool_class > 0)).sum())))
    subfolder = "main_pool" if os.environ.get("POOLS") == "main" else ""
    summary_out = ROOT / "results/summary/importance_weighting/reference_targets" / subfolder
    raw_out = ROOT / "results/importance_weighting/reference_targets" / subfolder
    write_csv(raw_out / "records.csv", records)
    write_csv(summary_out / "composition.csv", composition)
    write_csv(summary_out / "bic_choice.csv", bic_rows)
    write_csv(summary_out / "checks.csv", checks)


if __name__ == "__main__":
    main()
