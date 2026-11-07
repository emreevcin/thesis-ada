"""Stage 5 drift-specific adaptation mechanisms (D-20).

Provides:
1. Label Shift (`MLLS` + Purchased-Label Permutation `Guard` + Post-Hoc Prior Correction):
   - Saerens et al. (2002) EM Maximum Likelihood Label Shift (`estimate_target_priors_em`) on
     temperature-scaled pool probabilities (Alexandari et al., ICML 2020).
   - Nonparametric permutation guard (`label_shift_permutation_guard`) comparing the coarse-class
     histogram of the purchased target batch against the source prior before applying the correction.
   - Post-hoc logit prior adjustment (`apply_prior_correction_to_logits`):
     log p_T(y | x) = log p_S(y | x) + log(pi_T(y) / pi_S(y)) - const.
2. Posterior Drift (`Contradiction Gate` for `SPA` vs `AO` selection):
   - Uses ONLY the source model's predictions on the purchased batch and the purchased target labels
     `y_purchased` (strictly adhering to `LabelOracle` rules).
   - Computes `c_tau`: fraction of purchased examples where the source model predicts with confidence
     >= `conf_threshold` (default 0.90) a class that contradicts the purchased target label.
   - Switches from `source_plus_acquired` (`SPA`) to `acquired_only` (`AO`) when `c_tau > rate_threshold`.
"""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray) -> float:
    """BCTS temperature scaling by cross-entropy on source validation logits (Guo et al., ICML 2017)."""
    val_logits = np.asarray(val_logits, dtype=np.float64)
    val_labels = np.asarray(val_labels, dtype=np.int64)

    def nll(t):
        lp = log_softmax(val_logits / t, axis=1)
        return -float(lp[np.arange(len(val_labels)), val_labels].mean())

    res = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded")
    return float(res.x)


def estimate_target_priors_em(
    pool_probabilities: np.ndarray,
    source_priors: np.ndarray | None = None,
    max_iter: int = 1000,
    tol: float = 1e-8,
    floor: float = 1e-3,
) -> np.ndarray:
    """Maximum Likelihood Label Shift (MLLS) EM algorithm (Saerens et al., 2002; Alexandari et al., 2020)."""
    p = np.asarray(pool_probabilities, dtype=np.float64)
    n_classes = p.shape[1]
    q_s = np.full(n_classes, 1.0 / n_classes) if source_priors is None else np.asarray(source_priors, dtype=np.float64)
    q_s = q_s / q_s.sum()
    q_t = q_s.copy()
    for _ in range(max_iter):
        ratio = q_t / np.clip(q_s, 1e-12, None)
        weighted = p * ratio[None, :]
        denom = np.clip(weighted.sum(axis=1, keepdims=True), 1e-15, None)
        q_next = (weighted / denom).mean(axis=0)
        q_next = np.maximum(q_next, floor)
        q_next /= q_next.sum()
        if np.max(np.abs(q_next - q_t)) < tol:
            q_t = q_next
            break
        q_t = q_next
    return q_t


def label_shift_permutation_guard(
    source_labels: np.ndarray,
    purchased_labels: np.ndarray,
    n_classes: int = 5,
    n_permutations: int = 10000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict:
    """Two-sample total-variation permutation test between source labels and purchased target labels."""
    y_s = np.asarray(source_labels, dtype=np.int64)
    y_a = np.asarray(purchased_labels, dtype=np.int64)
    hist_s = np.bincount(y_s, minlength=n_classes) / len(y_s)
    hist_a = np.bincount(y_a, minlength=n_classes) / len(y_a)
    tv_obs = float(0.5 * np.abs(hist_a - hist_s).sum())

    pooled = np.r_[y_s, y_a]
    n_s = len(y_s)
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_permutations):
        perm = rng.permutation(pooled)
        p_s = np.bincount(perm[:n_s], minlength=n_classes) / n_s
        p_a = np.bincount(perm[n_s:], minlength=n_classes) / len(y_a)
        if 0.5 * np.abs(p_a - p_s).sum() >= tv_obs - 1e-12:
            exceed += 1
    p_value = float((exceed + 1) / (n_permutations + 1))
    return dict(
        tv_distance=tv_obs,
        p_value=p_value,
        alpha=float(alpha),
        trigger_prior_correction=bool(p_value < alpha),
    )


def apply_prior_correction_to_logits(
    logits: np.ndarray,
    target_priors: np.ndarray,
    source_priors: np.ndarray | None = None,
    temperature: float = 1.0,
) -> np.ndarray:
    """Adjust logits by log(pi_T / pi_S) after temperature scaling."""
    scaled = log_softmax(np.asarray(logits, dtype=np.float64) / float(temperature), axis=1)
    n_classes = scaled.shape[1]
    if source_priors is None:
        q_s = np.full(n_classes, 1.0 / n_classes)
    else:
        q_s = np.clip(np.asarray(source_priors, dtype=np.float64), 1e-12, None)
        q_s /= q_s.sum()
    q_t = np.clip(np.asarray(target_priors, dtype=np.float64), 1e-12, None)
    q_t /= q_t.sum()
    adjusted = scaled + np.log(q_t)[None, :] - np.log(q_s)[None, :]
    return log_softmax(adjusted, axis=1)


def contradiction_gate(
    source_probs_on_purchased: np.ndarray,
    purchased_labels: np.ndarray,
    conf_threshold: float = 0.90,
    rate_threshold: float = 0.05,
) -> dict:
    """Purchased-label contradiction gate for Posterior Drift (Archive Protocol 0072 Addendum 10/11).

    Uses ONLY the source model's predictive probabilities on the purchased batch and the purchased
    labels `purchased_labels`. Computes `c_90`: the fraction of purchased examples where the source
    model has confidence >= `conf_threshold` AND its argmax prediction disagrees with `purchased_labels`.
    Selects `acquired_only` (`AO`) when `c_90 > rate_threshold`, otherwise `source_plus_acquired` (`SPA`).
    """
    probs = np.asarray(source_probs_on_purchased, dtype=np.float64)
    y_a = np.asarray(purchased_labels, dtype=np.int64)
    if len(probs) != len(y_a) or len(y_a) == 0:
        raise ValueError("source_probs_on_purchased and purchased_labels must have matching nonzero length")
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    contradictions = (conf >= conf_threshold) & (pred != y_a)
    c_rate = float(contradictions.mean())
    select_ao = bool(c_rate > rate_threshold)
    return dict(
        contradiction_count=int(contradictions.sum()),
        high_confidence_count=int((conf >= conf_threshold).sum()),
        budget=int(len(y_a)),
        contradiction_rate=c_rate,
        conf_threshold=float(conf_threshold),
        rate_threshold=float(rate_threshold),
        selected_regime="acquired_only" if select_ao else "source_plus_acquired",
    )
