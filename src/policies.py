"""Label-informed update-choice rules and batch diagnostics (Methods Section 5.4)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
from scipy import stats

from src.data import AO, CLASSES, SPA

Z_95 = float(stats.norm.ppf(0.95))


def contradiction_gate(
    source_probs_on_purchased: np.ndarray,
    purchased_labels: np.ndarray,
    conf_threshold: float = 0.90,
    rate_threshold: float = 0.05,
) -> dict[str, Any]:
    """Purchased-label contradiction gate: switch SPA -> AO when c_tau > rate_threshold."""
    probs = np.asarray(source_probs_on_purchased, dtype=np.float64)
    y_a = np.asarray(purchased_labels, dtype=np.int64)
    if len(probs) != len(y_a) or len(y_a) == 0:
        raise ValueError("source_probs_on_purchased and purchased_labels must have matching nonzero length")
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    contradictions = (conf >= conf_threshold) & (pred != y_a)
    c_rate = float(contradictions.mean())
    select_ao = bool(c_rate > rate_threshold)
    return {
        "contradiction_count": int(contradictions.sum()),
        "high_confidence_count": int((conf >= conf_threshold).sum()),
        "budget": len(y_a),
        "contradiction_rate": c_rate,
        "conf_threshold": float(conf_threshold),
        "rate_threshold": float(rate_threshold),
        "selected_regime": AO if select_ao else SPA,
    }


def wilson_lower_bound(k: float, n: int, z: float = Z_95) -> float:
    """One-sided Wilson score lower confidence bound for binomial rate k / n."""
    if n <= 0 or k <= 0:
        return 0.0
    p_hat = min(max(float(k) / float(n), 0.0), 1.0)
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p_hat + z2 / (2.0 * n)
    margin = z * np.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)
    return float(max(0.0, (center - margin) / denom))


def student_t_lower_bound(values: np.ndarray, confidence: float = 0.95) -> float:
    """One-sided Student-t lower confidence bound (mean - t_{conf, df=n-1} * SE)."""
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n <= 1:
        return float("-inf")
    mean = float(arr.mean())
    std = float(arr.std(ddof=1))
    if std == 0.0:
        return mean
    t_crit = float(stats.t.ppf(confidence, df=n - 1))
    return float(mean - t_crit * std / np.sqrt(n))


def compute_batch_diagnostics(
    probs: np.ndarray,
    coarse_labels: np.ndarray,
    classes: np.ndarray = CLASSES,
) -> dict[str, float | int | str]:
    """Compute label-informed diagnostics purely from f_0(S) and B purchased labels."""
    probs = np.asarray(probs, dtype=np.float64)
    coarse_labels = np.asarray(coarse_labels, dtype=np.int64)
    if probs.ndim != 2 or probs.shape[0] == 0:
        raise ValueError(f"probs must be non-empty 2D array, got shape {probs.shape}")
    if probs.shape[1] != len(classes):
        raise ValueError(f"probs width {probs.shape[1]} != len(classes) {len(classes)}")
    if not np.all(classes[:-1] <= classes[1:]):
        raise ValueError("classes must be sorted ascending")
    if len(coarse_labels) != probs.shape[0]:
        raise ValueError("probs and coarse_labels length mismatch")
    if not np.isin(coarse_labels, classes).all():
        raise ValueError("coarse_labels contain values outside classes")

    budget = int(probs.shape[0])
    y_idx = np.searchsorted(classes, coarse_labels)
    y_hat_idx = probs.argmax(axis=1)
    max_conf = probs.max(axis=1)
    wrong = y_hat_idx != y_idx

    d = wrong.astype(np.float64) - (1.0 - max_conf)
    p_true = np.clip(probs[np.arange(budget), y_idx], 1e-12, 1.0)
    k_err = int(wrong.sum())
    k_tau = {tau: int((wrong & (max_conf >= tau)).sum()) for tau in (0.70, 0.80, 0.85, 0.90)}
    d20_gate = contradiction_gate(probs, y_idx, conf_threshold=0.90, rate_threshold=0.05)

    return {
        "B": budget,
        "k_err": k_err,
        "k_70": k_tau[0.70],
        "k_80": k_tau[0.80],
        "k_85": k_tau[0.85],
        "k_90": k_tau[0.90],
        "err_B": float(k_err / budget),
        "exp_err_B": float((1.0 - max_conf).mean()),
        "excess_err_B": float(d.mean()),
        "ce_B": float((-np.log(p_true)).mean()),
        "mean_conf_B": float(max_conf.mean()),
        "frac_ge_80": float((max_conf >= 0.80).mean()),
        "c_70": float(k_tau[0.70] / budget),
        "c_80": float(k_tau[0.80] / budget),
        "c_85": float(k_tau[0.85] / budget),
        "c_90": float(k_tau[0.90] / budget),
        "c80_lcb95": wilson_lower_bound(k_tau[0.80], budget, z=Z_95),
        "err_lcb95": wilson_lower_bound(k_err, budget, z=Z_95),
        "excess_tlcb95": student_t_lower_bound(d, confidence=0.95),
        "d20_gate_regime": str(d20_gate["selected_regime"]),
        "d20_gate_rate": float(d20_gate["contradiction_rate"]),
    }


def select_policy_c80_lcb_tier(diag: Mapping[str, Any]) -> tuple[str, str]:
    """Primary frozen policy: B >= 50 guard + 95% Wilson LCB tiers on c_80."""
    lcb = float(diag["c80_lcb95"])
    if int(diag["B"]) < 50 or lcb < 0.055:
        return SPA, "mis_split"
    if lcb < 0.110:
        return SPA, "share_075"
    return AO, "equal"


def select_policy_excess_t_lcb(diag: Mapping[str, Any]) -> tuple[str, str]:
    """Secondary policy: B >= 50 guard + 95% Student-t LCB tiers on excess error."""
    lcb = float(diag["excess_tlcb95"])
    if int(diag["B"]) < 50 or lcb < 0.035:
        return SPA, "mis_split"
    if lcb < 0.100:
        return SPA, "share_075"
    return AO, "equal"


def select_policy_d20_contradiction_gate(diag: Mapping[str, Any]) -> tuple[str, str]:
    """Unguarded binary contradiction gate comparator: c_90 > 0.05 -> AO."""
    regime = str(diag["d20_gate_regime"]) if "d20_gate_regime" in diag else (AO if float(diag["c_90"]) > 0.05 else SPA)
    return (AO, "equal") if regime == AO else (SPA, "mis_split")


def select_policy_c80_naive(diag: Mapping[str, Any]) -> tuple[str, str]:
    """Ablation without Wilson LCB or B >= 50 guard: point thresholds on c_80."""
    c80 = float(diag["c_80"])
    if c80 >= 0.14:
        return AO, "equal"
    if c80 >= 0.08:
        return SPA, "share_075"
    return SPA, "mis_split"


def select_policy_raw_err_lcb(diag: Mapping[str, Any]) -> tuple[str, str]:
    """Ablation using total batch error err_B instead of confident errors."""
    lcb = float(diag["err_lcb95"])
    if int(diag["B"]) < 50 or lcb < 0.13:
        return SPA, "mis_split"
    if lcb < 0.21:
        return SPA, "share_075"
    return AO, "equal"


POLICIES: dict[str, Callable[[Mapping[str, Any]], tuple[str, str]]] = {
    "c80_lcb_tier": select_policy_c80_lcb_tier,
    "excess_t_lcb": select_policy_excess_t_lcb,
    "d20_contradiction_gate": select_policy_d20_contradiction_gate,
    "c80_naive": select_policy_c80_naive,
    "raw_err_lcb": select_policy_raw_err_lcb,
}
