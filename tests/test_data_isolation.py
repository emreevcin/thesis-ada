"""Unit tests for label isolation (`LabelOracle`), shift conditions, and preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from src.data import (
    CLASSES,
    STRUCTURAL_TRAINING_EQUIVALENTS,
    LabelOracle,
    canonical_condition,
    evaluated_conditions,
    image_batch,
    label_shift_class_counts,
    target_class_priors,
)


def _write_synthetic_label_parquet(path: Path, n_rows: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Create a minimal label-only CIFAR-100-compatible parquet table."""
    coarse_choices = np.asarray(CLASSES, dtype=np.int64)
    coarse = coarse_choices[np.arange(n_rows) % len(coarse_choices)]
    # Two fine subtypes per coarse class: 0..1 on classes (1, 15) and class_idx * 10 + {0, 1}.
    fine = coarse * 10 + ((np.arange(n_rows) // len(coarse_choices)) % 2)
    table = pa.table({"coarse_label": pa.array(coarse), "fine_label": pa.array(fine)})
    pq.write_table(table, path)
    return coarse, fine


def test_canonical_and_evaluated_conditions() -> None:
    assert canonical_condition("input_rho_1.0") == "input_rho_1"
    assert canonical_condition("input_rho_0.0") == "input_rho_0"
    assert canonical_condition("input_rho_0.6") == "input_rho_0.6"
    assert evaluated_conditions("input_rho_0") == {"input_rho_0", "posterior_control"}
    assert evaluated_conditions("input_rho_0.6") == {"input_rho_0.6", "input_matched_uniform"}
    assert {"input_rho_0", "posterior_control"} <= evaluated_conditions("input_rho_0.0")
    assert STRUCTURAL_TRAINING_EQUIVALENTS["posterior_control"] == "input_rho_0"


@pytest.mark.parametrize("trial", [76960, 76961, 76964])
@pytest.mark.parametrize("direction", ["rare", "common"])
@pytest.mark.parametrize("ratio", [2, 5, 10])
def test_label_shift_and_control_parity(trial: int, direction: str, ratio: int) -> None:
    shifted = label_shift_class_counts(f"label_{direction}_{ratio}", trial)
    control = label_shift_class_counts(f"label_{direction}_{ratio}_control", trial)
    assert shifted.sum() == control.sum()
    assert np.all(control % 2 == 0)
    priors = target_class_priors(f"label_{direction}_{ratio}", trial)
    assert np.isclose(priors.sum(), 1.0)
    assert np.all(priors > 0)


def test_label_oracle_role_isolation_budget_and_posterior_swap(tmp_path: Path) -> None:
    parquet_path = tmp_path / "train.parquet"
    coarse, fine = _write_synthetic_label_parquet(parquet_path, n_rows=40)

    source_ids = np.arange(0, 10, dtype=np.int64)
    eval_ids = np.arange(10, 20, dtype=np.int64)
    pool_ids = np.arange(20, 40, dtype=np.int64)

    oracle = LabelOracle(
        parquet=parquet_path,
        column="coarse_label",
        pool=pool_ids,
        budget=5,
        allowed_source=source_ids,
        allowed_evaluation=eval_ids,
        posterior_swap=True,
    )

    assert np.array_equal(oracle.release(source_ids, "source"), coarse[source_ids])

    ex1 = int(np.unique(fine[source_ids][coarse[source_ids] == 1]).min())
    ex15 = int(np.unique(fine[source_ids][coarse[source_ids] == 15]).min())
    expected_eval = coarse[eval_ids[:4]].copy()
    expected_eval[fine[eval_ids[:4]] == ex1] = 15
    expected_eval[fine[eval_ids[:4]] == ex15] = 1
    assert np.array_equal(oracle.release(eval_ids[:4], "development evaluation"), expected_eval)
    assert np.array_equal(
        oracle.is_posterior_swapped(eval_ids[:4], "development evaluation"),
        (fine[eval_ids[:4]] == ex1) | (fine[eval_ids[:4]] == ex15),
    )

    # Purchased labels must stay within pool and within budget.
    with pytest.raises(PermissionError):
        oracle.release(source_ids[:2], "purchased")
    with pytest.raises(PermissionError):
        oracle.release(pool_ids[:6], "purchased")

    # Source / evaluation roles are strictly separated.
    with pytest.raises(PermissionError):
        oracle.release(pool_ids[:2], "source")
    with pytest.raises(PermissionError):
        oracle.release(source_ids[:2], "development evaluation")
    with pytest.raises(ValueError):
        oracle.release(pool_ids[:2], "test")
    with pytest.raises(ValueError):
        oracle.release(np.array([20, 20]), "purchased")

    # Posterior swap exchanges the minimum seen fine subtype between coarse classes 1 and 15 on target roles only.
    released = oracle.release(pool_ids[:5], "purchased")
    for row_id, label in zip(pool_ids[:5], released, strict=True):
        if fine[row_id] == ex1:
            assert label == 15
        elif fine[row_id] == ex15:
            assert label == 1
        else:
            assert label == coarse[row_id]
    assert oracle.counts() == {"source": 10, "purchased": 5, "development evaluation": 4}


def test_image_batch_determinism_and_shape() -> None:
    raw = torch.rand(4, 3, 32, 32, generator=torch.Generator().manual_seed(0))
    eval_a = image_batch(raw)
    eval_b = image_batch(raw)
    assert eval_a.shape == (4, 3, 112, 112)
    assert torch.equal(eval_a, eval_b)

    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    train_a = image_batch(raw, generator=g1)
    train_b = image_batch(raw, generator=g2)
    assert train_a.shape == (4, 3, 112, 112)
    assert torch.equal(train_a, train_b)
