"""R13 official-test scoring and paired statistical analysis (Experimental Design Section 6.4)."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from src.audit import FULL_POOL, STEP
from src.data import (
    AO,
    CLASSES,
    HETEROGENEOUS_SHARES,
    SPA,
    canonical_condition,
    evaluated_conditions,
    load_parquet_labels,
    read_json_dict,
    target_class_priors,
)
from src.select import METHODS

RQ2_CONTRASTS = (("iw", "equal"), ("mis", "equal"), ("mis_split", "equal"), ("mis", "mis_split"))


def per_sample_ce_and_hits(logits: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Numerically stable per-example cross-entropy and 0-1 accuracy indicators."""
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    losses = -log_probs[np.arange(len(labels)), labels]
    hits = (logits.argmax(axis=1) == labels).astype(np.float64)
    return losses, hits


def r13_metrics_from_logits(
    seen_logits: np.ndarray,
    seen_y: np.ndarray,
    unseen_logits: np.ndarray,
    unseen_y: np.ndarray,
    *,
    condition: str,
    trial: int,
    swapped_seen_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute R13 condition-specific target estimands and secondary diagnostics from dev logits."""
    seen_losses, seen_hits = per_sample_ce_and_hits(seen_logits, seen_y)
    unseen_losses, unseen_hits = per_sample_ce_and_hits(unseen_logits, unseen_y)
    seen_classes = np.unique(seen_y)
    seen_class_recalls = np.array([seen_hits[seen_y == c].mean() for c in seen_classes], dtype=np.float64)
    seen_class_losses = np.array([seen_losses[seen_y == c].mean() for c in seen_classes], dtype=np.float64)
    out: dict[str, Any] = {"macro_class_recall": float(seen_class_recalls.mean())}

    if condition.startswith("input_rho_"):
        rho = float(condition.rsplit("_", maxsplit=1)[-1])
        out["target_loss"] = float((1.0 - rho) * seen_losses.mean() + rho * unseen_losses.mean())
        out["target_accuracy"] = float((1.0 - rho) * seen_hits.mean() + rho * unseen_hits.mean())
    elif condition in ("input_class_dependent", "input_matched_uniform"):
        shares = (
            np.roll(HETEROGENEOUS_SHARES, trial % len(seen_classes))
            if condition == "input_class_dependent"
            else np.full(len(seen_classes), 0.6)
        )
        unseen_class_recalls = np.array([unseen_hits[unseen_y == c].mean() for c in seen_classes], dtype=np.float64)
        unseen_class_losses = np.array([unseen_losses[unseen_y == c].mean() for c in seen_classes], dtype=np.float64)
        class_acc = (1.0 - shares) * seen_class_recalls + shares * unseen_class_recalls
        class_loss = (1.0 - shares) * seen_class_losses + shares * unseen_class_losses
        out["target_accuracy"] = float(class_acc.mean())
        out["target_loss"] = float(class_loss.mean())
        out["per_class_target_accuracy"] = [float(v) for v in class_acc]
        out["per_class_target_loss"] = [float(v) for v in class_loss]
        out["class_unseen_shares"] = [float(v) for v in shares]
    elif condition.startswith("label_"):
        priors = target_class_priors(condition, trial, n_classes=len(seen_classes))
        out["target_accuracy"] = float(np.dot(priors, seen_class_recalls))
        out["target_loss"] = float(np.dot(priors, seen_class_losses))
        out["changed_class_recall"] = float(seen_class_recalls[trial % len(seen_classes)])
        out["per_class_seen_recall"] = [float(v) for v in seen_class_recalls]
        out["target_class_priors"] = [float(v) for v in priors]
    elif condition in ("posterior_swap", "posterior_control"):
        out["target_accuracy"] = float(seen_hits.mean())
        out["target_loss"] = float(seen_losses.mean())
        if swapped_seen_mask is not None:
            mask = np.asarray(swapped_seen_mask, dtype=bool)
            out["affected_accuracy"] = float(seen_hits[mask].mean()) if mask.any() else None
            out["unaffected_accuracy"] = float(seen_hits[~mask].mean()) if (~mask).any() else None
            out["affected_loss"] = float(seen_losses[mask].mean()) if mask.any() else None
            out["unaffected_loss"] = float(seen_losses[~mask].mean()) if (~mask).any() else None
    else:
        raise ValueError(f"unknown condition {condition!r}")
    return out


def score_test_logits_for_condition(
    test_inventory_ids: np.ndarray,
    test_inventory_logits: np.ndarray,
    split_manifest: Mapping[str, np.ndarray],
    coarse_all: np.ndarray,
    fine_all: np.ndarray,
    condition: str,
    trial: int,
) -> dict[str, Any]:
    """Compute R13 official-test estimands and subtype metrics for `condition` from saved logits."""
    design_seen_ids = split_manifest["target_development_seen"]
    seen_fine = np.unique(fine_all[design_seen_ids])
    if len(seen_fine) != 2 * len(CLASSES):
        raise ValueError(f"expected two seen fine types per class, found {len(seen_fine)}")

    if condition.startswith("input_rho_"):
        rho = float(condition.rsplit("_", maxsplit=1)[-1])
        cond_test_ids = split_manifest[f"rho_{rho:g}_test"]
    else:
        cond_test_ids = split_manifest[f"{condition}_test"]

    pos = np.searchsorted(test_inventory_ids, cond_test_ids)
    if not np.array_equal(test_inventory_ids[pos], cond_test_ids):
        raise ValueError(f"Condition test IDs for {condition!r} are not aligned with test_inventory")

    logits = test_inventory_logits[pos]
    raw_labels = (
        split_manifest[f"{condition}_test_labels"] if f"{condition}_test_labels" in split_manifest else coarse_all[cond_test_ids]
    )
    y = np.searchsorted(CLASSES, raw_labels)
    losses, hits = per_sample_ce_and_hits(logits, y)
    is_seen = np.isin(fine_all[cond_test_ids], seen_fine)

    class_recalls = np.array([hits[y == c].mean() for c in range(len(CLASSES))], dtype=np.float64)
    class_losses = np.array([losses[y == c].mean() for c in range(len(CLASSES))], dtype=np.float64)
    out: dict[str, Any] = {
        "condition": condition,
        "trial": int(trial),
        "n_test": len(cond_test_ids),
        "macro_class_recall": float(class_recalls.mean()),
    }

    if condition.startswith("input_rho_"):
        out["target_accuracy"] = float(hits.mean())
        out["target_loss"] = float(losses.mean())
        out["seen_accuracy"] = float(hits[is_seen].mean()) if is_seen.any() else None
        out["unseen_accuracy"] = float(hits[~is_seen].mean()) if (~is_seen).any() else None
    elif condition in ("input_class_dependent", "input_matched_uniform"):
        shares = (
            np.roll(HETEROGENEOUS_SHARES, trial % len(CLASSES))
            if condition == "input_class_dependent"
            else np.full(len(CLASSES), 0.6)
        )
        out["target_accuracy"] = float(class_recalls.mean())
        out["target_loss"] = float(class_losses.mean())
        out["per_class_target_accuracy"] = [float(v) for v in class_recalls]
        out["per_class_target_loss"] = [float(v) for v in class_losses]
        out["class_unseen_shares"] = [float(v) for v in shares]
    elif condition.startswith("label_"):
        priors = target_class_priors(condition, trial, n_classes=len(CLASSES))
        changed_idx = trial % len(CLASSES)
        unchanged = [float(class_recalls[c]) for c in range(len(CLASSES)) if c != changed_idx]
        out["target_accuracy"] = float(hits.mean())
        out["target_loss"] = float(losses.mean())
        out["changed_class_recall"] = float(class_recalls[changed_idx])
        out["unchanged_4_recall"] = float(np.mean(unchanged))
        out["pred_changed_share"] = float((logits.argmax(axis=1) == changed_idx).mean())
        out["per_class_seen_recall"] = [float(v) for v in class_recalls]
        out["target_class_priors"] = [float(v) for v in priors]
    elif condition in ("posterior_swap", "posterior_control"):
        exchange = {}
        for coarse_id in (1, 15):
            subtypes = seen_fine[
                np.isin(seen_fine, np.unique(fine_all[design_seen_ids[coarse_all[design_seen_ids] == coarse_id]]))
            ]
            exchange[coarse_id] = int(subtypes.min())
        affected = (fine_all[cond_test_ids] == exchange[1]) | (fine_all[cond_test_ids] == exchange[15])
        preds = logits.argmax(axis=1)
        y_orig = np.searchsorted(CLASSES, coarse_all[cond_test_ids])
        aff_preds, aff_true, aff_orig = preds[affected], y[affected], y_orig[affected]
        pred_new = float((aff_preds == aff_true).mean())
        pred_old = float((aff_preds == aff_orig).mean())
        out["target_accuracy"] = float(hits.mean())
        out["target_loss"] = float(losses.mean())
        out["affected_accuracy"] = float(hits[affected].mean())
        out["unaffected_accuracy"] = float(hits[~affected].mean())
        out["affected_loss"] = float(losses[affected].mean())
        out["unaffected_loss"] = float(losses[~affected].mean())
        out["affected_pred_new_true"] = pred_new
        out["affected_pred_old_source"] = pred_old
        out["affected_pred_other3"] = float(1.0 - pred_new - pred_old) if condition == "posterior_swap" else float(1.0 - pred_new)
    else:
        raise ValueError(f"Unknown condition {condition!r}")
    return out


def score_package_directory(
    package_dir: Path,
    train_parquet: Path,
    test_parquet: Path,
    split_manifest_path: Path,
    target_conditions: list[str] | None = None,
    step: int = STEP,
    labels: tuple[np.ndarray, np.ndarray] | None = None,
) -> list[dict[str, Any]]:
    """Score all completed test-inventory logit files inside one package directory."""
    coarse_all, fine_all = labels if labels is not None else load_parquet_labels(train_parquet, test_parquet)

    with np.load(split_manifest_path) as z:
        split_manifest = {k: z[k] for k in z.files}

    meta = read_json_dict(package_dir / "metadata.json")
    trial = int(meta["trial"])
    trained_condition = str(meta["condition"])
    if target_conditions is None:
        target_conditions = [trained_condition]
        if canonical_condition(trained_condition) == "input_rho_0.6":
            target_conditions.append("input_matched_uniform")
        elif canonical_condition(trained_condition) == "input_rho_0":
            target_conditions.append("posterior_control")

    rows: list[dict[str, Any]] = []
    for logits_path in sorted(package_dir.rglob(f"test_inventory_logits_step_{step:04}.npz")):
        traj_dir = logits_path.parent
        complete_path = traj_dir / "complete.json"
        if not complete_path.exists():
            continue
        complete = read_json_dict(complete_path)
        with np.load(logits_path) as saved:
            inv_ids = saved["image_ids"]
            inv_logits = saved["logits"]
        logits_sha = hashlib.sha256(inv_logits.tobytes()).hexdigest()

        for cond in target_conditions:
            scored = score_test_logits_for_condition(
                inv_ids, inv_logits, split_manifest, coarse_all, fine_all, cond, trial
            )
            rows.append(
                {
                    "trial": trial,
                    "trained_condition": trained_condition,
                    "evaluated_condition": cond,
                    "method": complete.get("method"),
                    "budget": complete.get("budget"),
                    "regime": complete.get("regime"),
                    "arm": complete.get("arm"),
                    "step": step,
                    "target_accuracy": scored["target_accuracy"],
                    "target_loss": scored["target_loss"],
                    "macro_class_recall": scored["macro_class_recall"],
                    "seen_accuracy": scored.get("seen_accuracy"),
                    "unseen_accuracy": scored.get("unseen_accuracy"),
                    "changed_class_recall": scored.get("changed_class_recall"),
                    "unchanged_4_recall": scored.get("unchanged_4_recall"),
                    "pred_changed_share": scored.get("pred_changed_share"),
                    "affected_accuracy": scored.get("affected_accuracy"),
                    "unaffected_accuracy": scored.get("unaffected_accuracy"),
                    "affected_loss": scored.get("affected_loss"),
                    "unaffected_loss": scored.get("unaffected_loss"),
                    "affected_pred_new_true": scored.get("affected_pred_new_true"),
                    "affected_pred_old_source": scored.get("affected_pred_old_source"),
                    "affected_pred_other3": scored.get("affected_pred_other3"),
                    "logits_sha256": logits_sha,
                }
            )
    return rows


def _t_interval_stats(
    differences: Iterable[float | None] | np.ndarray,
    confidence: float = 0.95,
    *,
    include_p: bool = False,
    drop_na: bool = True,
) -> dict[str, Any]:
    if drop_na:
        arr = np.asarray(
            [float(x) for x in differences if x is not None and math.isfinite(float(x))],
            dtype=np.float64,
        )
    else:
        arr = np.asarray([np.nan if x is None else float(x) for x in differences], dtype=np.float64)
    n = len(arr)
    if n == 0:
        out: dict[str, Any] = {"n_pairs": 0, "mean": None, "sd": None, "ci_low": None, "ci_high": None}
        if include_p:
            out.update(se=None, p_two_sided=None)
        return out
    mean = float(arr.mean())
    if n < 2:
        out = {"n_pairs": 1, "mean": mean, "sd": None, "ci_low": None, "ci_high": None}
        if include_p:
            out.update(se=None, p_two_sided=None)
        return out
    sd = float(arr.std(ddof=1))
    se = float(sd / math.sqrt(n))
    half = float(stats.t.ppf(0.5 + confidence / 2, df=n - 1)) * se
    out = {"n_pairs": n, "mean": mean, "sd": sd, "ci_low": mean - half, "ci_high": mean + half}
    if include_p:
        if sd <= 1e-12:
            p_val = 1.0 if abs(mean) <= 1e-12 else 0.0
        else:
            _, p_val_raw = stats.ttest_1samp(arr, popmean=0.0)
            p_val = float(p_val_raw)  # type: ignore[arg-type]
        out.update(se=se, p_two_sided=p_val)
    return out


def student_t_interval(differences: Iterable[float | None] | np.ndarray, confidence: float = 0.95) -> dict[str, Any]:
    """Return `n_pairs`, `mean`, `sd` (ddof=1), and two-sided Student-t CI; omits CI when `n < 2`."""
    return _t_interval_stats(differences, confidence=confidence, include_p=False, drop_na=True)


def paired_t_ci(diff: Iterable[float | None] | np.ndarray, confidence: float = 0.95) -> dict[str, Any]:
    """Paired two-sided Student-t CI, SE, and one-sample p-value across N repeats."""
    return _t_interval_stats(diff, confidence=confidence, include_p=True, drop_na=False)


def attach_scores(runs: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    """Attach R13 scores to completed runs by unique `logits_sha256`."""
    scores = scores.copy()
    scores["evaluated_condition"] = scores["evaluated_condition"].map(canonical_condition)
    keep = [
        c
        for c in (
            "logits_sha256",
            "evaluated_condition",
            "target_accuracy",
            "target_loss",
            "macro_class_recall",
            "seen_accuracy",
            "unseen_accuracy",
            "changed_class_recall",
            "unchanged_4_recall",
            "pred_changed_share",
            "affected_accuracy",
            "unaffected_accuracy",
            "affected_loss",
            "unaffected_loss",
            "affected_pred_new_true",
            "affected_pred_old_source",
            "affected_pred_other3",
        )
        if c in scores.columns
    ]
    if scores.duplicated(["logits_sha256", "evaluated_condition"]).any():
        raise ValueError("duplicate scorer rows for one run and evaluated condition")
    completed = runs[runs["status"] == "completed"]
    if completed["logits_sha256"].isna().any():
        raise ValueError("completed run without saved test logits")
    if completed["logits_sha256"].duplicated().any():
        raise ValueError("two runs share one logits hash; the join would be ambiguous")
    merged = completed.merge(scores[keep], on="logits_sha256", how="left")
    allowed = merged.apply(lambda r: r["evaluated_condition"] in evaluated_conditions(str(r["condition"])), axis=1)
    if merged["evaluated_condition"].notna().any() and not allowed[merged["evaluated_condition"].notna()].all():
        raise ValueError("a scored row is attached to a run of a different trained condition")
    return merged


def value_table(scored: pd.DataFrame, metric: str) -> pd.DataFrame:
    keys = ["trial", "evaluated_condition", "exposure", "method", "budget", "regime", "arm"]
    table = scored.dropna(subset=["evaluated_condition", metric])[[*keys, "pool_size", metric]]
    if table.duplicated(keys).any():
        raise ValueError("more than one value for one run cell")
    return table.rename(columns={metric: "value"})


def _pair(left: pd.DataFrame, right: pd.DataFrame, on: list[str]) -> pd.DataFrame:
    merged = left.merge(right, on=on, suffixes=("_a", "_b"))
    merged["d"] = merged["value_a"] - merged["value_b"]
    return merged


def _summarise(differences: pd.DataFrame, group_keys: list[str], contrast: str, metric: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for key, group in differences.groupby(group_keys, dropna=False):
        key_tuple = key if isinstance(key, tuple) else (key,)
        rows.append(
            {
                "contrast": contrast,
                "metric": metric,
                **dict(zip(group_keys, key_tuple, strict=True)),
                **student_t_interval(group["d"].tolist()),
            }
        )
    return rows


def acquisition_gains(values: pd.DataFrame) -> pd.DataFrame:
    """RQ1: method minus random under equal weights per regime (excludes B = N_P)."""
    base = values[(values["arm"] == "equal") & (values["method"] == "random")]
    others = values[(values["arm"] == "equal") & values["method"].isin(METHODS[1:])]
    on = ["trial", "evaluated_condition", "exposure", "budget", "regime"]
    return _pair(others, base.drop(columns=["method", "arm", "pool_size"]), on)


def regime_interaction(gains: pd.DataFrame) -> pd.DataFrame:
    """RQ1 interaction: (gain under SPA) - (gain under AO) within seed."""
    on = ["trial", "evaluated_condition", "exposure", "budget", "method"]
    spa = gains[gains["regime"] == SPA][[*on, "d"]].rename(columns={"d": "value"})
    ao = gains[gains["regime"] == AO][[*on, "d"]].rename(columns={"d": "value"})
    return _pair(spa, ao, on)


def weighting_contrasts(values: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """RQ2: SPA weighting rule comparisons on the same acquired batch."""
    spa = values[values["regime"] == SPA]
    on = ["trial", "evaluated_condition", "exposure", "method", "budget"]
    out: dict[str, pd.DataFrame] = {}
    for a, b in RQ2_CONTRASTS:
        left = spa[spa["arm"] == a].drop(columns=["arm", "regime", "pool_size"])
        right = spa[spa["arm"] == b].drop(columns=["arm", "regime", "pool_size"])
        out[f"{a}-{b}"] = _pair(left, right, on)
    return out


def regime_contrast(values: pd.DataFrame) -> pd.DataFrame:
    """SPA minus AO under equal weights on the same acquired batch."""
    equal = values[values["arm"] == "equal"]
    on = ["trial", "evaluated_condition", "exposure", "method", "budget"]
    spa = equal[equal["regime"] == SPA].drop(columns=["arm", "regime", "pool_size"])
    ao = equal[equal["regime"] == AO].drop(columns=["arm", "regime", "pool_size"])
    return _pair(spa, ao, on)


def exposure_differences(
    contrast_table: pd.DataFrame,
    levels: tuple[int, ...] = (10, 20),
    baseline: int = 0,
) -> dict[int, pd.DataFrame]:
    """Change of a paired contrast across source exposure levels within seed."""
    on = ["trial", "evaluated_condition", "method", "budget"]
    base = contrast_table[contrast_table["exposure"] == baseline][[*on, "d"]].rename(columns={"d": "value"})
    return {
        level: _pair(
            contrast_table[contrast_table["exposure"] == level][[*on, "d"]].rename(columns={"d": "value"}),
            base,
            on,
        )
        for level in levels
    }


def _contrast_tables(values: pd.DataFrame) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Build primary within-exposure contrasts and cross-exposure difference tables."""
    primary: dict[str, pd.DataFrame] = {}
    gains = acquisition_gains(values)
    for regime in (SPA, AO):
        primary[f"RQ1 gain over random [{regime}]"] = gains[gains["regime"] == regime]
    primary["RQ1 regime interaction (SPA gain - AO gain)"] = regime_interaction(gains)
    regimes = regime_contrast(values)
    primary["SPA - AO [equal]"] = regimes
    weighting = weighting_contrasts(values)
    for name, table in weighting.items():
        primary[f"RQ2 {name} [SPA]"] = table

    exposure: dict[str, pd.DataFrame] = {}
    for name, table in [("SPA - AO [equal]", regimes)] + [(f"RQ2 {n}", t) for n, t in weighting.items()]:
        for level, diffs in exposure_differences(table).items():
            exposure[f"exposure k={level} minus k=0 of {name}"] = diffs.assign(exposure=level)
    return primary, exposure


def analyse_contrasts(scored: pd.DataFrame, metric: str = "target_accuracy") -> list[dict[str, Any]]:
    """Compute per-budget paired contrasts and 95% Student-t CIs for `metric`."""
    values = value_table(scored, metric)
    primary, exposure = _contrast_tables(values)
    rows: list[dict[str, Any]] = []
    for name, table in primary.items():
        rows += _summarise(table, ["evaluated_condition", "exposure", "method", "budget"], name, metric)
    for name, table in exposure.items():
        rows += _summarise(table, ["evaluated_condition", "method", "budget"], name, metric)
    return rows


def budget_averaged_contrasts(
    scored: pd.DataFrame,
    metrics: tuple[str, ...] = ("target_accuracy", "target_loss"),
) -> pd.DataFrame:
    """Average paired contrasts within seed over `<100%` and `<=20%` pool budgets."""
    windows = {"below_full_pool": lambda f: f < 1.0 - 1e-9, "at_most_20pct": lambda f: f <= 0.20 + 1e-9}
    pools_agg = (
        scored.dropna(subset=["evaluated_condition"])
        .groupby(["trial", "evaluated_condition", "exposure"])["pool_size"]
        .agg(["min", "max"])
    )
    if (pools_agg["min"] != pools_agg["max"]).any():
        raise ValueError("more than one pool size for one seed and condition")
    pools = pools_agg["min"].rename("pool").reset_index()

    rows: list[dict[str, Any]] = []
    for metric in metrics:
        values = value_table(scored, metric)
        if values.empty:
            continue
        primary, exposure = _contrast_tables(values)
        for contrast, table in {**primary, **exposure}.items():
            t = table[["trial", "evaluated_condition", "exposure", "method", "budget", "d"]]
            if contrast.startswith("exposure"):
                t = t.merge(
                    pools[pools["exposure"] == 0].drop(columns="exposure"),
                    on=["trial", "evaluated_condition"],
                    how="left",
                )
            else:
                t = t.merge(pools, on=["trial", "evaluated_condition", "exposure"], how="left")
            if t["pool"].isna().any():
                raise ValueError(f"{contrast}: pool size missing")
            t["fraction"] = t["budget"] / t["pool"]
            for window_name, keep in windows.items():
                part = t[keep(t["fraction"])]
                seed_means = part.groupby(["evaluated_condition", "exposure", "method", "trial"])["d"].agg(["mean", "count"]).reset_index()
                for key, g in seed_means.groupby(["evaluated_condition", "exposure", "method"]):
                    cond, exp, method = key  # type: ignore[misc]
                    rows.append(
                        {
                            "contrast": contrast,
                            "metric": metric,
                            "budgets": window_name,
                            "evaluated_condition": cond,
                            "exposure": exp,
                            "method": method,
                            "budgets_per_seed": int(g["count"].max()),
                            **student_t_interval(g["mean"].tolist()),
                        }
                    )
    return pd.DataFrame(rows)


def budget_window_masks(fraction: pd.Series) -> dict[str, pd.Series]:
    """Disjoint and nested pool-budget windows aligned with confirmation analysis."""
    return {
        "below_full_pool": fraction < 1.0 - 1e-9,
        "at_most_20pct": fraction <= 0.205,
        "1pct_boundary": fraction <= 0.015,
        "5_to_60pct": (fraction >= 0.04) & (fraction <= 0.65),
        "80pct_high": (fraction >= 0.75) & (fraction < 1.0 - 1e-9),
    }


def shifted_minus_control_contrasts(
    scored: pd.DataFrame,
    metrics: tuple[str, ...] = ("target_accuracy", "target_loss", "macro_class_recall"),
) -> pd.DataFrame:
    """Paired shifted-minus-matched-control contrasts across label-shift pairs and posterior swap."""
    pairs = [
        (f"label_{d}_{r}", f"label_{d}_{r}_control")
        for d in ("rare", "common")
        for r in (2, 5, 10)
    ] + [("posterior_swap", "posterior_control")]
    non_full = scored[scored["evaluated_condition"].notna() & (scored["exposure"] == 0) & (scored["method"] != FULL_POOL)].copy()
    if non_full.empty:
        return pd.DataFrame()
    non_full["fraction"] = non_full["budget"] / non_full["pool_size"]
    masks = budget_window_masks(pd.Series(non_full["fraction"], index=non_full.index))
    rows: list[dict[str, Any]] = []
    for scope_name, smask in (
        ("all_selectors_mean", pd.Series(True, index=non_full.index)),
        ("random_only", non_full["method"] == "random"),
    ):
        scope_df = non_full[smask]
        for wname, wmask in masks.items():
            part = scope_df[wmask.loc[scope_df.index]]
            for shifted, ctrl in pairs:
                sh_rows = part[part["evaluated_condition"] == shifted]
                ct_rows = part[part["evaluated_condition"] == ctrl]
                if sh_rows.empty or ct_rows.empty:
                    continue
                for (reg, arm), sg in sh_rows.groupby(["regime", "arm"]):  # type: ignore[misc]
                    cg = ct_rows[(ct_rows["regime"] == reg) & (ct_rows["arm"] == arm)]
                    paired = sg.merge(cg, on=["trial", "method", "budget"], suffixes=("_sh", "_ct"))
                    if paired.empty:
                        continue
                    for metric in metrics:
                        if f"{metric}_sh" not in paired.columns:
                            continue
                        valid = paired.dropna(subset=[f"{metric}_sh", f"{metric}_ct"]).copy()
                        if valid.empty:
                            continue
                        valid["_d"] = valid[f"{metric}_sh"] - valid[f"{metric}_ct"]
                        seed_d = valid.groupby("trial")["_d"].mean()
                        if len(seed_d) < 2:
                            continue
                        rows.append(
                            {
                                "scope": scope_name,
                                "shifted_condition": shifted,
                                "control_condition": ctrl,
                                "window": wname,
                                "regime": reg,
                                "arm": arm,
                                "metric": metric,
                                **student_t_interval(seed_d.tolist()),
                            }
                        )
    return pd.DataFrame(rows)


def weight_diagnostics_summary(runs: pd.DataFrame) -> pd.DataFrame:
    """Summarize full-update weight diagnostics (`alpha`, `ess_share`, group ESS, `top1_share`) by cell."""
    completed = runs[(runs["status"] == "completed") & (runs["method"] != FULL_POOL)].copy()
    if completed.empty:
        return pd.DataFrame()
    diag_cols = [c for c in ("alpha", "ess_share", "source_ess_share", "acquired_ess_share", "top1_share") if c in completed.columns]
    rows: list[dict[str, Any]] = []
    for key, grp in completed.groupby(["condition", "exposure", "regime", "arm", "budget", "pool_size"]):
        cond, _exp, reg, arm, _budget, _pool_size = key  # type: ignore[misc]
        seed_m = grp.groupby("trial")[diag_cols].mean()
        for col in diag_cols:
            if seed_m[col].notna().any():
                rows.append(
                    {
                        "condition": cond,
                        "exposure": int(grp["exposure"].iloc[0]),
                        "regime": reg,
                        "arm": arm,
                        "budget": int(grp["budget"].iloc[0]),
                        "pool_size": int(grp["pool_size"].iloc[0]),
                        "metric": col,
                        **student_t_interval(seed_m[col].tolist()),
                    }
                )
    return pd.DataFrame(rows)
