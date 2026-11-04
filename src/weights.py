"""Reference loss weights for source-plus-acquired updates.

Inputs are feature log densities. The weighting rules never receive class
labels. Final weights have mean one across the full update.
"""

from operator import index
from typing import NamedTuple

import numpy as np


class WeightVector(NamedTuple):
    raw_log_weights: np.ndarray
    final_weights: np.ndarray


def _row_count(value):
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("acquired_count must be an integer row count")
    return index(value)


def _log_density(values):
    density = np.asarray(values, dtype=np.float64)
    if density.ndim != 1 or not density.size:
        raise ValueError("log densities must be a nonempty vector")
    if np.any(np.isnan(density) | np.isposinf(density)):
        raise ValueError("log densities may contain finite values or -inf")
    return density


def _mean_one_from_log(log_weights):
    # Shift before summing to preserve precision for extreme log ratios.
    maximum = np.max(log_weights)
    if not np.isfinite(maximum):
        raise ValueError("at least one finite log weight is required")
    with np.errstate(over="ignore", under="ignore"):
        weights = np.exp(log_weights - maximum)
    return weights / weights.mean()


def source_iw_weights(source_log_density, pool_log_density, acquired_count):
    """Use p_T / p_S on source rows and raw weight one on acquired rows.

    The two input vectors score the same source rows in the same order.
    Both output vectors put source weights before acquired weights.
    """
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


def acquired_mis_weights(source_log_density, acquired_log_density, acquired_count):
    """Use p_A / ((1 - beta) p_S + beta p_A) on both update groups.

    Both vectors score the same combined update rows. The count share beta
    uses the number of acquired rows divided by the total number of rows.
    """
    acquired_count = _row_count(acquired_count)
    log_source = _log_density(source_log_density)
    log_acquired = _log_density(acquired_log_density)
    if (
        log_source.shape != log_acquired.shape
        or not 0 < acquired_count < log_source.size
    ):
        raise ValueError("matching density scores and two nonempty groups are required")
    if np.any(np.isneginf(log_source) & np.isneginf(log_acquired)):
        raise ValueError("MIS is undefined where both densities are zero")
    beta = acquired_count / log_source.size
    # Shift both densities per row before the subtraction so their common
    # offset cannot erase the count coefficients in the log mixture.
    offset = np.maximum(log_source, log_acquired)
    with np.errstate(over="ignore"):
        log_source = log_source - offset
        log_acquired = log_acquired - offset
    log_mixture = np.logaddexp(log_source + np.log1p(-beta), log_acquired + np.log(beta))
    raw_log_weights = log_acquired - log_mixture
    return WeightVector(raw_log_weights, _mean_one_from_log(raw_log_weights))


def _scaled_weights(weights, is_acquired):
    weights = np.asarray(weights, dtype=np.float64)
    acquired = np.asarray(is_acquired)
    if (
        weights.ndim != 1 or not weights.size
        or acquired.dtype != np.bool_ or weights.shape != acquired.shape
        or not np.all(np.isfinite(weights)) or np.any(weights < 0)
    ):
        raise ValueError("finite nonnegative weights and a matching boolean mask are required")
    maximum = weights.max()
    if maximum == 0:
        raise ValueError("weights must have a positive total weight")
    return weights / maximum, acquired


def mis_split_weights(mis_weights, is_acquired):
    """Keep both MIS group shares and use constant weights inside each group."""
    weights, acquired = _scaled_weights(mis_weights, is_acquired)
    if np.all(acquired) or not np.any(acquired):
        raise ValueError("MIS split requires two nonempty groups")
    weights[acquired] = weights[acquired].mean()
    weights[~acquired] = weights[~acquired].mean()
    return weights / weights.mean()


def weight_diagnostics(weights, is_acquired):
    """Return ESS, ESS share and acquired share for the supplied rows.

    Pass the full update weights for global diagnostics or the effective
    loss coefficients of one optimizer step for step diagnostics.
    """
    weights, acquired = _scaled_weights(weights, is_acquired)
    total = weights.sum()
    ess = total**2 / np.dot(weights, weights)
    return {
        "ess": float(ess),
        "ess_share": float(ess / weights.size),
        "acquired_share": float(weights[acquired].sum() / total),
    }
