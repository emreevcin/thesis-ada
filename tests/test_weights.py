"""Unit tests for PCA-8 density estimation, SPA weight rules, and diagnostics."""

from __future__ import annotations

import numpy as np
import pytest

from src.weights import (
    FIXED_SHARE_ARMS,
    compute_arm_weights,
    fit_pca8_densities,
    fixed_share_weights,
    full_weight_diagnostics,
    mis_weights,
    source_iw_weights,
    weight_diagnostics,
)


def test_weights_normalize_to_mean_one_and_match_fixed_shares() -> None:
    rng = np.random.default_rng(123)
    source = rng.normal(loc=0.0, scale=1.0, size=(80, 16))
    pool = rng.normal(loc=0.6, scale=1.1, size=(100, 16))
    all_features = np.vstack([source, pool])

    source_pos = np.arange(0, 80)
    pool_pos = np.arange(80, 180)
    selected_pos = np.arange(80, 100)

    cache = fit_pca8_densities(all_features, source_pos, pool_pos)
    weights, logs, report = compute_arm_weights(cache, source_pos, selected_pos)

    assert set(weights.keys()) == {"equal", "iw", "mis", "mis_split"}
    assert len(logs["log_source"]) == len(logs["log_pool"]) == 100
    assert np.isfinite(report["source_fit_ll"])
    assert np.isfinite(report["pool_fit_ll"])

    acquired = np.arange(100) >= 80
    for name, w in weights.items():
        assert np.all(np.isfinite(w)) and np.all(w > 0), name
        assert np.isclose(w.mean(), 1.0, atol=1e-12), name

    # mis_split must preserve exact realized acquired weight share of mis while leveling within each group.
    mis_diag = weight_diagnostics(weights["mis"], acquired)
    split_diag = weight_diagnostics(weights["mis_split"], acquired)
    assert np.isclose(split_diag["acquired_share"], mis_diag["acquired_share"], atol=1e-10)
    assert np.ptp(weights["mis_split"][acquired]) < 1e-12
    assert np.ptp(weights["mis_split"][~acquired]) < 1e-12

    for alpha in FIXED_SHARE_ARMS.values():
        fw = fixed_share_weights(acquired, alpha)
        assert np.isclose(fw.mean(), 1.0, atol=1e-12)
        diag = full_weight_diagnostics(fw, acquired)
        assert np.isclose(diag["acquired_share"], alpha, atol=1e-12)
        assert diag["top1_share"] > 0.0


def test_mis_bounds_variance_relative_to_iw_under_extreme_ratios() -> None:
    log_s = np.array([-20.0, -1.0, -1.0, -1.0, -2.0, -2.0])
    log_t = np.array([-0.1, -1.0, -1.0, -1.0, -2.0, -2.0])

    iw = source_iw_weights(log_s[:4], log_t[:4], acquired_count=2).final_weights
    mis = mis_weights(log_s, log_t, acquired_count=2).final_weights
    acquired = np.array([False, False, False, False, True, True])

    iw_ess = weight_diagnostics(iw, acquired)["ess_share"]
    mis_ess = weight_diagnostics(mis, acquired)["ess_share"]
    assert mis_ess > iw_ess
    assert np.isclose(mis.mean(), 1.0, atol=1e-12)

    with pytest.raises(ValueError):
        fixed_share_weights(np.ones(4, dtype=bool), 0.5)
    with pytest.raises(ValueError):
        fixed_share_weights(acquired[:4], 1.2)
