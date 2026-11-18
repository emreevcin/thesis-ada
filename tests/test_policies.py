"""Unit tests for label-informed update-choice policies and batch diagnostics."""

from __future__ import annotations

import numpy as np

from src.data import AO, CLASSES, SPA
from src.policies import (
    POLICIES,
    compute_batch_diagnostics,
    select_policy_c80_lcb_tier,
    select_policy_excess_t_lcb,
    select_policy_raw_err_lcb,
    student_t_lower_bound,
    wilson_lower_bound,
)


def test_budget_gate_and_tier_transitions() -> None:
    # Even with extreme high-confidence error, B < 50 enforces SPA:mis_split for LCB policies.
    small_budget_high_shift = {"B": 25, "c80_lcb95": 0.40, "excess_tlcb95": 0.30, "err_lcb95": 0.45}
    assert select_policy_c80_lcb_tier(small_budget_high_shift) == (SPA, "mis_split")
    assert select_policy_excess_t_lcb(small_budget_high_shift) == (SPA, "mis_split")
    assert select_policy_raw_err_lcb(small_budget_high_shift) == (SPA, "mis_split")

    # Verify all three regimes for primary c80_lcb_tier at non-gated budgets.
    assert select_policy_c80_lcb_tier({"B": 125, "c80_lcb95": 0.03}) == (SPA, "mis_split")
    assert select_policy_c80_lcb_tier({"B": 125, "c80_lcb95": 0.08}) == (SPA, "share_075")
    assert select_policy_c80_lcb_tier({"B": 125, "c80_lcb95": 0.20}) == (AO, "equal")


def test_batch_diagnostics_on_clean_vs_swapped_batches() -> None:
    clean_probs = np.full((60, len(CLASSES)), 0.01)
    clean_probs[:, 0] = 0.96
    clean_labels = np.full(60, CLASSES[0], dtype=np.int64)
    clean_diag = compute_batch_diagnostics(clean_probs, clean_labels)

    assert clean_diag["B"] == 60
    assert clean_diag["err_B"] == 0.0
    assert clean_diag["c_80"] == 0.0
    assert clean_diag["c80_lcb95"] == 0.0
    assert POLICIES["c80_lcb_tier"](clean_diag) == (SPA, "mis_split")

    # Force high-confidence contradictions on 30 / 60 examples.
    corrupt_labels = clean_labels.copy()
    corrupt_labels[:30] = CLASSES[1]
    shift_diag = compute_batch_diagnostics(clean_probs, corrupt_labels)

    assert np.isclose(shift_diag["c_80"], 0.5)
    assert float(shift_diag["c80_lcb95"]) > 0.35
    assert POLICIES["c80_lcb_tier"](shift_diag) == (AO, "equal")
    assert POLICIES["excess_t_lcb"](shift_diag) == (AO, "equal")
    assert not any("target" in k or "test" in k for k in shift_diag)


def test_lower_confidence_bounds() -> None:
    assert wilson_lower_bound(0, 100) == 0.0
    assert 0.0 < wilson_lower_bound(15, 100) < 0.15
    assert student_t_lower_bound(np.array([0.2])) == float("-inf")
    assert np.isclose(student_t_lower_bound(np.array([0.2, 0.2, 0.2])), 0.2)
    assert student_t_lower_bound(np.array([0.1, 0.2, 0.3, 0.4])) < 0.25
