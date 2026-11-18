"""Feature density estimation and SPA training weights (Methods Section 5.3).

All weights are normalized to mean 1 across the full SPA update set (n_S + B)
and depend solely on unlabeled source and pool features (never target labels).
"""

from __future__ import annotations

import warnings
from operator import index
from typing import NamedTuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

PCA_COMPONENTS = 8
GMM_REG_COVAR = 0.01

FIXED_SHARE_ARMS = {
    "share_010": 0.10,
    "share_025": 0.25,
    "share_050": 0.50,
    "share_075": 0.75,
}


class WeightVector(NamedTuple):
    raw_log_weights: np.ndarray
    final_weights: np.ndarray


def _row_count(value) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("acquired_count must be an integer row count")
    return index(value)


def _log_density(values: np.ndarray) -> np.ndarray:
    density = np.asarray(values, dtype=np.float64)
    if density.ndim != 1 or not density.size:
        raise ValueError("log densities must be a nonempty vector")
    if np.any(np.isnan(density) | np.isposinf(density)):
        raise ValueError("log densities may contain finite values or -inf")
    return density


def _mean_one_from_log(log_weights: np.ndarray) -> np.ndarray:
    maximum = np.max(log_weights)
    if not np.isfinite(maximum):
        raise ValueError("at least one finite log weight is required")
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp(log_weights - maximum)
    return weights / weights.mean()


def _scaled_weights(weights: np.ndarray, is_acquired: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    weights = np.asarray(weights, dtype=np.float64)
    acquired = np.asarray(is_acquired)
    if (
        weights.ndim != 1
        or not weights.size
        or acquired.dtype != np.bool_
        or weights.shape != acquired.shape
        or not np.all(np.isfinite(weights))
        or np.any(weights < 0)
    ):
        raise ValueError("finite nonnegative weights and a matching boolean mask are required")
    maximum = weights.max()
    if maximum == 0:
        raise ValueError("weights must have a positive total weight")
    return weights / maximum, acquired


def fit_diagonal_gmm(rows: np.ndarray, reg_covar: float = 0.01, seed: int = 0, max_iter: int = 500) -> GaussianMixture:
    """Fit a single-component diagonal Gaussian density by EM."""
    model = GaussianMixture(1, covariance_type="diag", reg_covar=reg_covar, max_iter=max_iter, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(rows)
    if not model.converged_:
        raise RuntimeError("diagonal Gaussian density fit did not converge")
    return model


def fit_pca8_densities(features: np.ndarray, source_pos: np.ndarray, pool_pos: np.ndarray) -> dict:
    """Fit source-only PCA-8 projection and domain diagonal Gaussians p_S, p_T once per package.

    Fitting p_T on the entire pool (not the actively selected batch) keeps density ratios
    independent of acquisition strategy and budget.
    """
    reduced = PCA(n_components=PCA_COMPONENTS, random_state=0).fit(features[source_pos]).transform(features)
    source_model = fit_diagonal_gmm(reduced[source_pos], reg_covar=GMM_REG_COVAR, seed=0)
    pool_model = fit_diagonal_gmm(reduced[pool_pos], reg_covar=GMM_REG_COVAR, seed=0)
    report = {
        "primary": "PCA 8, one diagonal Gaussian, reg_covar 0.01, fitted on all rows",
        "source_fit_rows": len(source_pos),
        "pool_fit_rows": len(pool_pos),
        "pool_fit_ll": float(pool_model.score(reduced[pool_pos])),
        "source_fit_ll": float(source_model.score(reduced[source_pos])),
    }
    return {
        "log_s_all": source_model.score_samples(reduced),
        "log_t_all": pool_model.score_samples(reduced),
        "report": report,
    }


def source_iw_weights(
    source_log_density: np.ndarray,
    pool_log_density: np.ndarray,
    acquired_count: int,
) -> WeightVector:
    """Classic importance weighting: p_T / p_S on source rows and raw weight 1 on acquired rows."""
    acquired_count = _row_count(acquired_count)
    log_source = _log_density(source_log_density)
    log_pool = _log_density(pool_log_density)
    if log_source.shape != log_pool.shape or acquired_count <= 0:
        raise ValueError("matching source scores and acquired rows are required")
    if not np.all(np.isfinite(log_source)):
        raise ValueError("source IW requires positive source density on source rows")
    with np.errstate(over="ignore"):
        log_ratio = log_pool - log_source
    if np.any(np.isinf(log_ratio) & np.isfinite(log_pool)):
        raise ValueError("source IW log ratio exceeds the finite range")
    raw_log_weights = np.concatenate((log_ratio, np.zeros(acquired_count)))
    return WeightVector(raw_log_weights, _mean_one_from_log(raw_log_weights))


def mis_weights(
    source_log_density: np.ndarray,
    target_log_density: np.ndarray,
    acquired_count: int,
) -> WeightVector:
    """Balance-heuristic MIS: w = p_T / ((1 - beta) p_S + beta p_T), beta = B / (n_S + B)."""
    acquired_count = _row_count(acquired_count)
    log_source = _log_density(source_log_density)
    log_acquired = _log_density(target_log_density)
    if log_source.shape != log_acquired.shape or not 0 < acquired_count < log_source.size:
        raise ValueError("matching density scores and two nonempty groups are required")
    if np.any(np.isneginf(log_source) & np.isneginf(log_acquired)):
        raise ValueError("MIS is undefined where both densities are zero")
    beta = acquired_count / log_source.size
    offset = np.maximum(log_source, log_acquired)
    with np.errstate(over="ignore"):
        log_source = log_source - offset
        log_acquired = log_acquired - offset
    log_mixture = np.logaddexp(log_source + np.log1p(-beta), log_acquired + np.log(beta))
    raw_log_weights = log_acquired - log_mixture
    return WeightVector(raw_log_weights, _mean_one_from_log(raw_log_weights))


def mis_split_weights(weights: np.ndarray, is_acquired: np.ndarray) -> np.ndarray:
    """Preserve MIS group shares (alpha, 1 - alpha) with constant weights inside each group."""
    scaled, acquired = _scaled_weights(weights, is_acquired)
    if np.all(acquired) or not np.any(acquired):
        raise ValueError("MIS split requires two nonempty groups")
    scaled[acquired] = scaled[acquired].mean()
    scaled[~acquired] = scaled[~acquired].mean()
    return scaled / scaled.mean()


def fixed_share_weights(is_acquired: np.ndarray, alpha: float) -> np.ndarray:
    """Mean-one weights yielding (1 - alpha) R_source + alpha R_acquired (Ben-David et al., 2010)."""
    acquired = np.asarray(is_acquired)
    if acquired.ndim != 1 or acquired.dtype != np.bool_ or not acquired.any() or acquired.all():
        raise ValueError("fixed-share weights require two nonempty groups in a boolean mask")
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0, 1]")
    beta = acquired.mean()
    return np.where(acquired, alpha / beta, (1 - alpha) / (1 - beta))


def compute_arm_weights(
    pca8_cache: dict,
    source_pos: np.ndarray,
    selected_pos: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    """Assemble Equal, IW, MIS, MIS split weights from cached PCA-8 density fits."""
    rows = np.r_[source_pos, selected_pos]
    log_s = pca8_cache["log_s_all"][rows]
    log_t = pca8_cache["log_t_all"][rows]
    acquired = np.arange(len(rows)) >= len(source_pos)
    n_sel = len(selected_pos)
    mis = mis_weights(log_s, log_t, n_sel).final_weights
    weights = {
        "equal": np.ones(len(rows), dtype=np.float64),
        "iw": source_iw_weights(log_s[: len(source_pos)], log_t[: len(source_pos)], n_sel).final_weights,
        "mis": mis,
        "mis_split": mis_split_weights(mis, acquired),
    }
    logs = {"log_source": log_s, "log_pool": log_t}
    return weights, logs, dict(pca8_cache["report"])


def weight_diagnostics(weights: np.ndarray, is_acquired: np.ndarray) -> dict[str, float]:
    """Return Kish (1965) ESS, ESS share, and realized acquired weight share."""
    scaled, acquired = _scaled_weights(weights, is_acquired)
    total = scaled.sum()
    ess = total**2 / np.dot(scaled, scaled)
    return {
        "ess": float(ess),
        "ess_share": float(ess / scaled.size),
        "acquired_share": float(scaled[acquired].sum() / total),
    }


def full_weight_diagnostics(weights: np.ndarray, is_acquired: np.ndarray) -> dict[str, float]:
    """Extended weight diagnostics including within-group ESS shares and top-1% concentration."""
    arr = np.asarray(weights, dtype=np.float64)
    acq = np.asarray(is_acquired, dtype=bool)
    out = weight_diagnostics(arr, acq)
    for name, mask in (("source", ~acq), ("acquired", acq)):
        if mask.any():
            sub = arr[mask]
            denom = float(np.dot(sub, sub))
            if denom > 0.0:
                out[f"{name}_ess_share"] = float(sub.sum() ** 2 / denom / mask.sum())
    top_k = max(1, len(arr) // 100)
    out["top1_share"] = float(np.sort(arr)[-top_k:].sum() / arr.sum())
    return out
