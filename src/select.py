"""Label-free acquisition functions for one-shot selection from the target pool.

Inputs: frozen source-CNN features of source and pool rows, and the source model's class
probabilities on the pool. No target label enters any function. Each returns `budget` distinct
pool row indices.

Families
  uncertainty      least confidence 1 - max p; margin p(1) - p(2) (smallest first); entropy
                   -sum p log p.  Settles (2009), Active Learning Literature Survey, sec. 3.1.
  coverage         k-center greedy core-set, centres starting at the labelled source rows
                   (Sener and Savarese, ICLR 2018); the same from an empty set (pool-only
                   coverage); k-means centre representatives; TypiClust (Hacohen et al., ICML
                   2022): in each of `budget` k-means clusters, the row with the highest
                   typicality 1 / mean distance to its 20 nearest neighbours in the cluster;
                   MaxHerding (Bae et al., ECCV 2024): lazy greedy coverage under a Gaussian
                   RBF kernel with 15-NN median pool bandwidth, either conditioned on source
                   features (`maxherding_conditioned`) or unconditioned (`maxherding_unconditioned`).
  hybrid           BADGE (Ash et al., ICLR 2020): k-means++ seeding on gradient embeddings
                   (p - onehot(argmax p)) (x) z; CLUE (Prabhu et al., ICCV 2021): entropy-weighted
                   k-means, the row nearest each centre; UHerding (Bae et al., ICLR 2025):
                   uncertainty-weighted kernel herding with author minimum-labelled-distance
                   bandwidth (`uherding`) and adapted pool-bandwidth variant (`uherding_pool_bw`).
Deviations from the papers: features come from the frozen source CNN (TypiClust uses a
self-supervised representation); selection is one-shot (no retraining between rounds).
"""

import heapq
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans


def _top(scores, budget):
    return np.argsort(-scores, kind="stable")[:budget]


def least_confidence(probabilities, budget):
    return _top(1 - probabilities.max(1), budget)


def margin(probabilities, budget):
    ordered = np.sort(probabilities, axis=1)
    return _top(-(ordered[:, -1] - ordered[:, -2]), budget)


def entropy(probabilities, budget):
    return _top(-(probabilities * np.log(np.clip(probabilities, 1e-300, None))).sum(1), budget)


def k_center(pool_features, budget, centres=None, seed=0):
    """Greedy k-center: repeatedly take the pool row farthest from all current centres."""
    if centres is None or len(centres) == 0:
        first = int(np.random.default_rng(seed).integers(len(pool_features)))
        distance = np.linalg.norm(pool_features - pool_features[first], axis=1)
        chosen = [first]
    else:
        distance = cdist(pool_features, centres).min(1)
        chosen = []
    distance[chosen] = -np.inf
    while len(chosen) < budget:
        pick = int(np.argmax(distance))
        chosen.append(pick)
        distance = np.minimum(distance, np.linalg.norm(pool_features - pool_features[pick], axis=1))
        distance[chosen] = -np.inf
    return np.array(chosen)


def _nearest_to_centres(features, centres):
    chosen, distance = [], cdist(centres, features)
    for row in distance:
        row = row.copy()
        row[chosen] = np.inf
        chosen.append(int(np.argmin(row)))
    return np.array(chosen)


def kmeans_representatives(pool_features, budget, seed=0, sample_weight=None):
    model = KMeans(budget, n_init=1, random_state=seed).fit(pool_features, sample_weight=sample_weight)
    return _nearest_to_centres(pool_features, model.cluster_centers_)


def typiclust(pool_features, budget, seed=0, neighbours=20):
    clusters = KMeans(budget, n_init=1, random_state=seed).fit_predict(pool_features)
    chosen = []
    for cluster in range(budget):
        members = np.flatnonzero(clusters == cluster)
        if len(members) == 1:
            chosen.append(int(members[0]))
            continue
        distance = cdist(pool_features[members], pool_features[members])
        k = min(neighbours, len(members) - 1)
        typicality = 1 / (np.sort(distance, axis=1)[:, 1:k + 1].mean(1) + 1e-12)
        chosen.append(int(members[np.argmax(typicality)]))
    return np.array(chosen)


def badge(pool_features, probabilities, budget, seed=0):
    r"""k-means++ seeding on hallucinated last-layer gradient embeddings (Ash et al., ICLR 2020).

    Factored Kronecker dot-product formulation:
      g_i = p_i - e_{\hat{y}_i} in R^C (gradient of cross-entropy wrt logits)
      f_i in R^D (penultimate features)
      E_i = g_i (x) f_i in R^{CD}
      ||E_i - E_j||^2 = ||g_i||^2 ||f_i||^2 + ||g_j||^2 ||f_j||^2 - 2 (g_i . g_j) (f_i . f_j)
    Computes exact Euclidean distances with zero CD-dimensional memory allocations.
    """
    onehot = np.eye(probabilities.shape[1])[probabilities.argmax(1)]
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


def clue(pool_features, probabilities, budget, seed=0):
    weights = -(probabilities * np.log(np.clip(probabilities, 1e-300, None))).sum(1)
    return kmeans_representatives(pool_features, budget, seed, sample_weight=weights + 1e-12)


def maxherding_kernel_and_floor(pool_features, source_features=None, k_nn=15):
    """Gaussian RBF kernel on pool features with 15-NN median pool bandwidth (Bae et al., ECCV 2024).

    k(u, v) = exp(-||u - v||_2^2 / (2 sigma^2)), where sigma is the median Euclidean distance
    from each pool row to its k_nn-th nearest pool neighbour. When `source_features` is supplied,
    floor_u = max_{s in S} k(u, s); otherwise floor_u = 0.
    """
    pool_features = np.asarray(pool_features, dtype=np.float64)
    d_pool = cdist(pool_features, pool_features, metric="euclidean")
    np.fill_diagonal(d_pool, np.inf)
    k_idx = min(max(1, int(k_nn)), len(pool_features) - 1)
    sigma = float(np.median(np.partition(d_pool, k_idx - 1, axis=1)[:, k_idx - 1]))
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f"invalid MaxHerding bandwidth sigma={sigma}")
    np.fill_diagonal(d_pool, 0.0)
    denom = 2.0 * (sigma ** 2)
    kernel = np.exp(-(d_pool ** 2) / denom)
    if source_features is None or len(source_features) == 0:
        floor = np.zeros(len(pool_features), dtype=np.float64)
    else:
        source_features = np.asarray(source_features, dtype=np.float64)
        d_src = cdist(pool_features, source_features, metric="euclidean")
        floor = np.exp(-(d_src.min(axis=1) ** 2) / denom)
    return kernel, floor, sigma


def uherding_author_kernel_and_floor(pool_features, source_features):
    """Original UHerding kernel (Bae et al., ICLR 2025, Sec. 3.2 & Alg. 1).

    Features are L2-normalised to the unit hypersphere. When the labelled set L = source_features
    is nonempty, the bandwidth h is the minimum positive pairwise Euclidean distance among L:
    h = min_{s_i != s_j in L, d > 0} ||s_i - s_j||_2, and k(u, v) = exp(-||u - v||_2^2 / h^2).
    """
    if source_features is None or len(source_features) < 2:
        raise ValueError("Original uherding requires at least two labelled source_features rows")
    s_raw = np.asarray(source_features, dtype=np.float64)
    p_raw = np.asarray(pool_features, dtype=np.float64)
    s_norm = s_raw / np.clip(np.linalg.norm(s_raw, axis=1, keepdims=True), 1e-12, None)
    p_norm = p_raw / np.clip(np.linalg.norm(p_raw, axis=1, keepdims=True), 1e-12, None)
    d_ss = cdist(s_norm, s_norm, metric="euclidean")
    tril = d_ss[np.tril_indices_from(d_ss, k=-1)]
    pos = tril[tril > 0]
    if pos.size == 0:
        raise ValueError("All labelled source features are identical")
    h = float(pos.min())
    d_pp = cdist(p_norm, p_norm, metric="euclidean")
    d_ps = cdist(p_norm, s_norm, metric="euclidean")
    kernel = np.exp(-((d_pp / h) ** 2))
    floor = np.exp(-((d_ps.min(axis=1) / h) ** 2))
    return kernel, floor, h


def lazy_greedy_coverage(kernel, budget, initial_cover=None, weights=None):
    """Lazy submodular greedy maximisation of sum_u w_u max(cover_u, max_{q in Q} kernel_{u,q}).

    Because the marginal gain is monotone submodular, a stale gain in the priority queue is a
    valid upper bound on the current gain (Minoux, 1978). Ties are broken deterministically by
    lowest pool index `(-gain, j)`. Matches archive `dimension_controls.query_lazy_coverage`.
    """
    kernel = np.asarray(kernel, dtype=np.float64)
    n_pool = len(kernel)
    if kernel.ndim != 2 or kernel.shape != (n_pool, n_pool):
        raise ValueError("kernel must be a square 2D array")
    if isinstance(budget, (bool, np.bool_)) or not 1 <= int(budget) <= n_pool:
        raise ValueError(f"budget must be an integer in [1, {n_pool}]")
    budget = int(budget)
    if initial_cover is None:
        cover = np.zeros(n_pool, dtype=np.float64)
    else:
        cover = np.array(initial_cover, dtype=np.float64, copy=True)
    if weights is None:
        w = np.ones(n_pool, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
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


def maxherding(pool_features, budget, source_features=None):
    """MaxHerding (Bae et al., ECCV 2024): conditioned when source_features is given, else unconditioned."""
    kernel, floor, _ = maxherding_kernel_and_floor(pool_features, source_features=source_features)
    return lazy_greedy_coverage(kernel, budget, initial_cover=floor, weights=None)


def _margin_uncertainty(probabilities):
    """U(x) = 1 - (p_(1)(x) - p_(2)(x)) in [0, 1] (Bae et al., ICLR 2025, Sec. 3.2)."""
    ordered = np.sort(probabilities, axis=1)
    return 1.0 - (ordered[:, -1] - ordered[:, -2])


def uherding(pool_features, probabilities, budget, source_features=None):
    """Faithful original UHerding (Bae et al., ICLR 2025, Alg. 1) with minimum-labelled-distance bandwidth."""
    kernel, floor, _ = uherding_author_kernel_and_floor(pool_features, source_features)
    uncertainty = _margin_uncertainty(probabilities)
    return lazy_greedy_coverage(kernel, budget, initial_cover=floor, weights=uncertainty)


def uherding_pool_bw(pool_features, probabilities, budget, source_features=None):
    """Adapted UHerding using MaxHerding's 15-NN median pool bandwidth instead of min source distance."""
    kernel, floor, _ = maxherding_kernel_and_floor(pool_features, source_features=source_features)
    uncertainty = _margin_uncertainty(probabilities)
    return lazy_greedy_coverage(kernel, budget, initial_cover=floor, weights=uncertainty)


def select(method, pool_features, probabilities, budget, source_features=None, seed=0):
    """Dispatch by method name; returns indices into the pool rows."""
    if method == "random":
        return np.random.default_rng(seed).permutation(len(pool_features))[:budget]
    if method in ("least_confidence", "margin", "entropy"):
        return globals()[method](probabilities, budget)
    if method == "k_center_source":
        return k_center(pool_features, budget, centres=source_features)
    if method == "k_center_pool":
        return k_center(pool_features, budget, seed=seed)
    if method == "kmeans":
        return kmeans_representatives(pool_features, budget, seed)
    if method == "typiclust":
        return typiclust(pool_features, budget, seed)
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
    if method == "uherding":
        return uherding(pool_features, probabilities, budget, source_features=source_features)
    if method == "uherding_pool_bw":
        if source_features is None or len(source_features) == 0:
            raise ValueError("uherding_pool_bw requires nonempty source_features")
        return uherding_pool_bw(pool_features, probabilities, budget, source_features=source_features)
    if method == "uherding_pool_bw_unconditioned":
        return uherding_pool_bw(pool_features, probabilities, budget, source_features=None)
    raise ValueError(f"unknown acquisition method {method!r}")


FAMILIES = {
    "baseline": ("random",),
    "uncertainty": ("least_confidence", "margin", "entropy"),
    "coverage": ("k_center_source", "k_center_pool", "kmeans", "typiclust"),
    "hybrid": ("badge", "clue"),
}

ALL_FAMILIES = {
    "baseline": ("random",),
    "uncertainty": ("least_confidence", "margin", "entropy"),
    "coverage": (
        "k_center_source",
        "k_center_pool",
        "kmeans",
        "typiclust",
        "maxherding_conditioned",
        "maxherding_unconditioned",
    ),
    "hybrid": ("badge", "clue", "uherding", "uherding_pool_bw", "uherding_pool_bw_unconditioned"),
}

FAMILY_OF = {m: fam for fam, members in ALL_FAMILIES.items() for m in members}

GREEDY_PREFIX_METHODS = (
    "random",
    "least_confidence",
    "margin",
    "entropy",
    "k_center_source",
    "k_center_pool",
    "maxherding_conditioned",
    "maxherding_unconditioned",
    "badge",
    "uherding",
    "uherding_pool_bw",
    "uherding_pool_bw_unconditioned",
)

D20_METHODS = (
    "random",
    "entropy",
    "maxherding_conditioned",
    "maxherding_unconditioned",
    "badge",
    "clue",
    "uherding_pool_bw",
)
