"""Unit tests for all seven label-free acquisition methods."""

from __future__ import annotations

import numpy as np
import pytest

from src.select import GREEDY_PREFIX_METHODS, METHODS, select


def _synthetic_pool_and_source(n_pool: int = 40, n_source: int = 24, dim: int = 8, n_classes: int = 5):
    rng = np.random.default_rng(42)
    pool_features = rng.normal(size=(n_pool, dim))
    source_features = rng.normal(loc=0.5, size=(n_source, dim))
    logits = rng.normal(size=(n_pool, n_classes))
    shifted = logits - logits.max(axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=1, keepdims=True)
    return pool_features, probs, source_features


@pytest.mark.parametrize("method", METHODS)
def test_select_cardinality_uniqueness_and_determinism(method: str) -> None:
    pool_features, probs, source_features = _synthetic_pool_and_source()
    budget = 10
    idx1 = select(method, pool_features, probs, budget, source_features=source_features, seed=7)
    idx2 = select(method, pool_features, probs, budget, source_features=source_features, seed=7)

    assert idx1.shape == (budget,)
    assert idx1.dtype == np.int64
    assert len(np.unique(idx1)) == budget
    assert int(idx1.min()) >= 0
    assert int(idx1.max()) < len(pool_features)
    assert np.array_equal(idx1, idx2)


@pytest.mark.parametrize("method", GREEDY_PREFIX_METHODS)
def test_greedy_methods_preserve_prefix_nesting(method: str) -> None:
    pool_features, probs, source_features = _synthetic_pool_and_source()
    small = select(method, pool_features, probs, 5, source_features=source_features, seed=11)
    large = select(method, pool_features, probs, 12, source_features=source_features, seed=11)
    assert np.array_equal(small, large[:5])


def test_select_edge_cases_and_validation() -> None:
    pool_features, probs, source_features = _synthetic_pool_and_source(n_pool=12)

    full = select("uherding_pool_bw", pool_features, probs, 12, source_features=source_features, seed=0)
    assert np.array_equal(np.sort(full), np.arange(12))

    uncond = select("maxherding_unconditioned", pool_features, probs, 6, source_features=None, seed=0)
    assert len(uncond) == 6

    with pytest.raises(ValueError):
        select("random", pool_features, probs, 0, seed=0)
    with pytest.raises(ValueError):
        select("random", pool_features, probs, 13, seed=0)
    with pytest.raises(ValueError):
        select("uherding_pool_bw", pool_features, probs, 4, source_features=None, seed=0)
    with pytest.raises(ValueError):
        select("unknown_method", pool_features, probs, 4, seed=0)
