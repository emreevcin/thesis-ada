"""Known answers and calibration checks for direct logistic density-ratio estimation."""

import numpy as np

from scripts.cifar_source_validation.validate_weighted_update import (
    direct_logistic_crossfit_logs,
    make_weights,
)
from scripts.importance_weighting.check_density_audit import log_ratio_from_domain_logits
from src.weights import acquired_only_weights, weight_diagnostics


def test_domain_odds_corrects_the_sampling_prior_in_the_right_direction():
    actual = log_ratio_from_domain_logits(np.log([1., 4.]), 2, 4)
    np.testing.assert_allclose(np.exp(actual), [.5, 2.])


def test_identical_densities_give_unit_ratio_with_unequal_domain_counts():
    logits = np.full(9, np.log(2500 / 2000))
    np.testing.assert_allclose(log_ratio_from_domain_logits(logits, 2000, 2500), 0., atol=1e-15)


def test_direct_logistic_crossfit_null_calibration_with_unequal_domain_counts():
    """Under p_T = p_S with n_S = 160 != n_T = 200, cross-fitted direct ratio stays near unit weights."""
    rng = np.random.default_rng(42)
    features = rng.normal(size=(360, 16))
    source = np.arange(160)
    pool = np.arange(160, 360)
    direct = direct_logistic_crossfit_logs(features, source, pool, folds=5, seed=0)
    selected = pool[:25]
    weights, logs, report = make_weights(features, source, pool, selected, direct_scores=direct)
    assert "mis_direct" in weights and "mis_split_direct" in weights
    assert report["direct_variant"] is not None
    np.testing.assert_allclose(logs["log_source_direct"], 0.0, atol=1e-15)
    # Mean-one identity and acquired-share match between mis_direct and mis_split_direct
    acquired = np.arange(len(source) + len(selected)) >= len(source)
    for arm in ("mis_direct", "mis_split_direct"):
        np.testing.assert_allclose(weights[arm].mean(), 1.0, atol=1e-12)
    np.testing.assert_allclose(
        weights["mis_direct"][acquired].sum(),
        weights["mis_split_direct"][acquired].sum(),
        atol=1e-12,
    )
    stats = weight_diagnostics(weights["mis_direct"], acquired)
    beta = len(selected) / (len(source) + len(selected))
    assert stats["ess_share"] > 0.98
    np.testing.assert_allclose(stats["acquired_share"] / beta, 1.0, atol=0.05)
    # In acquired-only regime (beta = 1), direct ratio reduces to unit weights
    only = acquired_only_weights(logs["log_source_direct"][acquired], logs["log_pool_direct"][acquired])
    np.testing.assert_allclose(only["mis"], 1.0, atol=1e-12)
    np.testing.assert_allclose(only["mis_split"], 1.0, atol=1e-12)


def test_direct_logistic_crossfit_shifted_distribution_calibration():
    """Under a true Gaussian mean shift, direct logistic log ratios correlate with the analytical log ratio."""
    rng = np.random.default_rng(7)
    n_s, n_p = 200, 250
    mu = np.zeros(8)
    mu[0] = 1.5
    x_s = rng.normal(loc=0.0, scale=1.0, size=(n_s, 8))
    x_p = rng.normal(loc=mu, scale=1.0, size=(n_p, 8))
    features = np.vstack([x_s, x_p])
    source = np.arange(n_s)
    pool = np.arange(n_s, n_s + n_p)
    direct = direct_logistic_crossfit_logs(features, source, pool, folds=5, seed=0)
    est_log_r = np.array([direct[i][1] for i in range(n_s + n_p)])
    # Analytical log(p_T / p_S) for N(mu, I) vs N(0, I) is x @ mu - 0.5 * ||mu||^2
    true_log_r = features @ mu - 0.5 * np.dot(mu, mu)
    corr = np.corrcoef(est_log_r, true_log_r)[0, 1]
    assert corr > 0.90
    # Target rows should have higher estimated log ratio on average than source rows
    assert est_log_r[pool].mean() > est_log_r[source].mean() + 1.0
    selected = pool[:25]
    weights, _, _ = make_weights(features, source, pool, selected, direct_scores=direct)
    acquired = np.arange(n_s + 25) >= n_s
    stats = weight_diagnostics(weights["mis_direct"], acquired)
    beta = 25 / (n_s + 25)
    assert stats["acquired_share"] > beta * 1.3
