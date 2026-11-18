"""Label-free acquisition functions compared in the study (Methods Section 5.2).

Inputs are frozen source-model penultimate features (z) and unscaled softmax
probabilities (q_S), plus source training features for source-conditioned methods.
No target label enters any function. Each returns `budget` distinct pool indices.

Retained Methods functions:
  - random                    Uniform permutation without replacement
  - entropy                   Highest Shannon predictive entropy (Settles, 2009)
  - badge                     k-means++ seeding on gradient embeddings (Ash et al., 2020)
  - clue                      Entropy-weighted k-means centroids -> nearest pool points (Prabhu et al., 2021)
  - maxherding_conditioned    Lazy greedy RBF kernel coverage conditioned on source (Bae et al., 2024)
  - maxherding_unconditioned  Lazy greedy RBF kernel coverage over pool only
  - uherding_pool_bw          Margin-uncertainty-weighted source-conditioned coverage with 15-NN pool bandwidth
"""

from __future__ import annotations

import heapq

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

METHODS = (
    "random",
    "entropy",
    "maxherding_conditioned",
    "maxherding_unconditioned",
    "badge",
    "clue",
    "uherding_pool_bw",
)

GREEDY_PREFIX_METHODS = (
    "random",
    "entropy",
    "maxherding_conditioned",
    "maxherding_unconditioned",
    "badge",
    "uherding_pool_bw",
)

FAMILY_OF = {
    "random": "baseline",
    "entropy": "uncertainty",
    "maxherding_conditioned": "coverage",
    "maxherding_unconditioned": "coverage",
    "badge": "hybrid",
    "clue": "hybrid",
    "uherding_pool_bw": "hybrid",
}


def _entropy_scores(probabilities: np.ndarray) -> np.ndarray:
    """Shannon entropy H(p) = -sum_c p_c log(p_c)."""
    return -(probabilities * np.log(np.clip(probabilities, 1e-300, None))).sum(axis=1)


def _margin_uncertainty(probabilities: np.ndarray) -> np.ndarray:
    """Margin uncertainty u_mar(x) = 1 - (p_(1)(x) - p_(2)(x)) (Bae et al., ICLR 2025)."""
    ordered = np.sort(probabilities, axis=1)
    return 1.0 - (ordered[:, -1] - ordered[:, -2])


def entropy(probabilities: np.ndarray, budget: int) -> np.ndarray:
    """Select the `budget` pool rows with largest predictive entropy (stable tie-break)."""
    return np.argsort(-_entropy_scores(probabilities), kind="stable")[:budget]


def badge(pool_features: np.ndarray, probabilities: np.ndarray, budget: int, seed: int = 0) -> np.ndarray:
    """BADGE (Ash et al., 2020): k-means++ seeding via factored Kronecker gradient distances."""
    onehot = np.eye(probabilities.shape[1])[probabilities.argmax(axis=1)]
    grad = np.asarray(probabilities - onehot, dtype=np.float64)
    feat = np.asarray(pool_features, dtype=np.float64)
    norm_sq = np.sum(grad**2, axis=1) * np.sum(feat**2, axis=1)

    rng = np.random.default_rng(seed)
    chosen = [int(np.argmax(norm_sq))]
    init_dist = norm_sq + norm_sq[chosen[0]] - 2.0 * (grad @ grad[chosen[0]]) * (feat @ feat[chosen[0]])
    distance = np.maximum(init_dist, 0.0)

    n_pool = len(pool_features)
    while len(chosen) < budget:
        distance[chosen] = 0.0
        total = distance.sum()
        if total <= 0 or not np.isfinite(total):
            remaining = np.setdiff1d(np.arange(n_pool), chosen, assume_unique=False)
            pick = int(rng.choice(remaining))
        else:
            pick = int(rng.choice(n_pool, p=distance / total))
        chosen.append(pick)
        new_dist = norm_sq + norm_sq[pick] - 2.0 * (grad @ grad[pick]) * (feat @ feat[pick])
        distance = np.minimum(distance, np.maximum(new_dist, 0.0))
    return np.array(chosen, dtype=np.int64)


def clue(pool_features: np.ndarray, probabilities: np.ndarray, budget: int, seed: int = 0) -> np.ndarray:
    """CLUE (Prabhu et al., 2021): entropy-weighted k-means centroids mapped to distinct nearest pool points."""
    weights = _entropy_scores(probabilities) + 1e-12
    # scikit-learn leaves KMeans.n_init unannotated (`"auto"` default), though ints are valid per its API.
    model = KMeans(budget, n_init=1, max_iter=300, random_state=seed).fit(pool_features, sample_weight=weights)  # pyright: ignore[reportArgumentType]
    chosen, distance = [], cdist(model.cluster_centers_, pool_features)
    for row in distance:
        row = row.copy()
        row[chosen] = np.inf
        chosen.append(int(np.argmin(row)))
    return np.array(chosen, dtype=np.int64)


def maxherding_kernel_and_floor(
    pool_features: np.ndarray,
    source_features: np.ndarray | None = None,
    k_nn: int = 15,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Gaussian RBF kernel with 15-NN median pool bandwidth and optional source conditioning floor."""
    pool_features = np.asarray(pool_features, dtype=np.float64)
    d_pool = cdist(pool_features, pool_features, metric="euclidean")
    np.fill_diagonal(d_pool, np.inf)
    k_idx = min(max(1, int(k_nn)), len(pool_features) - 1)
    sigma = float(np.median(np.partition(d_pool, k_idx - 1, axis=1)[:, k_idx - 1]))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"invalid MaxHerding bandwidth sigma={sigma}")
    np.fill_diagonal(d_pool, 0.0)
    denom = 2.0 * (sigma**2)
    kernel = np.exp(-(d_pool**2) / denom)
    if source_features is None or len(source_features) == 0:
        floor = np.zeros(len(pool_features), dtype=np.float64)
    else:
        source_features = np.asarray(source_features, dtype=np.float64)
        d_src = cdist(pool_features, source_features, metric="euclidean")
        floor = np.exp(-(d_src.min(axis=1) ** 2) / denom)
    return kernel, floor, sigma


def lazy_greedy_coverage(
    kernel: np.ndarray,
    budget: int,
    initial_cover: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Lazy submodular greedy maximization of sum_i w_i max(cover_i, max_{j in S} K_{i,j}) (Minoux, 1978)."""
    kernel = np.asarray(kernel, dtype=np.float64)
    n_pool = len(kernel)
    if kernel.ndim != 2 or kernel.shape != (n_pool, n_pool):
        raise ValueError("kernel must be a square 2D array")
    if isinstance(budget, (bool, np.bool_)) or not 1 <= int(budget) <= n_pool:
        raise ValueError(f"budget must be an integer in [1, {n_pool}]")
    budget = int(budget)
    cover = np.zeros(n_pool, dtype=np.float64) if initial_cover is None else np.array(initial_cover, dtype=np.float64, copy=True)
    w = np.ones(n_pool, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    initial = w @ kernel if not cover.any() else w @ np.maximum(kernel - cover[:, None], 0.0)
    heap = [(-float(gain), int(j)) for j, gain in enumerate(initial)]
    heapq.heapify(heap)
    chosen = []
    while len(chosen) < budget:
        _, j = heapq.heappop(heap)
        gain = float(w @ np.maximum(kernel[:, j] - cover, 0.0))
        if not heap or (-gain, j) <= heap[0]:
            chosen.append(j)
            cover = np.maximum(cover, kernel[:, j])
        else:
            heapq.heappush(heap, (-gain, j))
    return np.asarray(chosen, dtype=np.int64)


def maxherding(pool_features: np.ndarray, budget: int, source_features: np.ndarray | None = None) -> np.ndarray:
    """MaxHerding (Bae et al., 2024): source-conditioned when source_features is given, else unconditioned."""
    kernel, floor, _ = maxherding_kernel_and_floor(pool_features, source_features=source_features)
    return lazy_greedy_coverage(kernel, budget, initial_cover=floor, weights=None)


def uherding_pool_bw(
    pool_features: np.ndarray,
    probabilities: np.ndarray,
    budget: int,
    source_features: np.ndarray,
) -> np.ndarray:
    """UHerding-PB: margin-uncertainty-weighted source-conditioned coverage with 15-NN pool bandwidth."""
    kernel, floor, _ = maxherding_kernel_and_floor(pool_features, source_features=source_features)
    uncertainty = _margin_uncertainty(probabilities)
    return lazy_greedy_coverage(kernel, budget, initial_cover=floor, weights=uncertainty)


def select(
    method: str,
    pool_features: np.ndarray,
    probabilities: np.ndarray,
    budget: int,
    source_features: np.ndarray | None = None,
    seed: int = 0,
) -> np.ndarray:
    """Dispatch acquisition function by name and return `budget` distinct indices into `pool_features`."""
    if isinstance(budget, (bool, np.bool_)) or not 1 <= int(budget) <= len(pool_features):
        raise ValueError(f"budget must be an integer in [1, {len(pool_features)}]")
    budget = int(budget)
    if method == "random":
        return np.random.default_rng(seed).permutation(len(pool_features))[:budget]
    if method == "entropy":
        return entropy(probabilities, budget)
    if method == "maxherding_conditioned":
        if source_features is None or len(source_features) == 0:
            raise ValueError("maxherding_conditioned requires nonempty source_features")
        return maxherding(pool_features, budget, source_features=source_features)
    if method == "maxherding_unconditioned":
        return maxherding(pool_features, budget, source_features=None)
    if method == "badge":
        return badge(pool_features, probabilities, budget, seed)
    if method == "clue":
        return clue(pool_features, probabilities, budget, seed)
    if method == "uherding_pool_bw":
        if source_features is None or len(source_features) == 0:
            raise ValueError("uherding_pool_bw requires nonempty source_features")
        return uherding_pool_bw(pool_features, probabilities, budget, source_features=source_features)
    raise ValueError(f"unknown acquisition method {method!r}")
