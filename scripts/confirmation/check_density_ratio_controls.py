"""Check the frozen density ratio on saved CIFAR rows and held-out Gaussian probes.

Run from the project root with python -m scripts.confirmation.check_density_ratio_controls.
CIFAR diagnostics reuse saved full-pool ledgers (in-fit rows). Synthetic densities
use independent fit/probe draws and the same source-only PCA-8 Gaussian fitter.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from scripts.cifar_source_validation.validate_weighted_update import write_json_atomic
from scripts.confirmation.analyze_confirmation import canonical_condition, student_t_interval
from scripts.confirmation.analyze_selection_composition import (
    OUTPUT, SEEDS, digest, scoring_plan, verified_selection, verify_package,
)
from scripts.confirmation.run_share_sweep import read_json
from scripts.confirmation.run_unified_update import find_parquet, fit_package_pca8_densities
from scripts.importance_weighting.check_density_null import log_diagonal_normal

REAL_CONDITIONS = {"input_rho_0", "input_rho_0.6", "input_rho_1", "posterior_swap"}
SYNTHETIC_SEEDS = tuple(range(33101, 33106))
SOURCE_FIT, POOL_FIT = 2000, 2500
PROBE_PER_DOMAIN = 4000
DIMENSION = 8


def full_pool_ledger(job):
    """Join saved log densities to the verified source IDs and purchased full pool."""
    n_pool = len(job["pool_ids"])
    cell = verified_selection(job, "shared_full_pool", n_pool)
    if not cell["logits_sha"] or not np.array_equal(cell["ids"], job["pool_ids"]):
        raise ValueError(f"missing verified full pool: {job['package']}")
    folder = job["package"] / "shared_full_pool" / f"acquired_{n_pool:04}"
    ledger_path = folder / "weight_ledger.csv"
    report = read_json(folder / "density.json")
    if (report["primary"] != "PCA 8, one diagonal Gaussian, reg_covar 0.01, fitted on all rows"
            or report["source_fit_rows"] != len(job["source_ids"])
            or report["pool_fit_rows"] != n_pool):
        raise ValueError(f"unexpected density fit in {folder}")
    ledger = pd.read_csv(ledger_path, usecols=["image_id", "group", "log_source", "log_pool"])
    ids = np.r_[job["source_ids"], cell["ids"]]
    is_pool = ledger["group"].eq("acquired").to_numpy()
    if (not np.array_equal(ledger["image_id"], ids)
            or not np.array_equal(ledger["group"], np.where(np.arange(len(ids)) >= len(job["source_ids"]),
                                                            "acquired", "source"))):
        raise ValueError(f"ledger IDs or groups disagree with verified rows: {ledger_path}")
    ratio = ledger["log_pool"].to_numpy() - ledger["log_source"].to_numpy()
    if not np.isfinite(ratio).all():
        raise ValueError(f"non-finite log ratios: {ledger_path}")
    return (pd.Series(ratio[~is_pool], index=ids[~is_pool]),
            pd.Series(ratio[is_pool], index=ids[is_pool]), ledger_path)


def ratio_summary(source, pool):
    """Summarise log(p_T/p_S) and its source-versus-pool discrimination."""
    ratio = np.r_[source, pool]
    domain = np.arange(len(ratio)) >= len(source)
    return dict(source_rows=len(source), pool_rows=len(pool),
                source_median_log_ratio=float(np.median(source)),
                pool_median_log_ratio=float(np.median(pool)),
                median_abs_log_ratio=float(np.median(np.abs(ratio))),
                p95_abs_log_ratio=float(np.quantile(np.abs(ratio), .95)),
                source_vs_pool_auc=float(roc_auc_score(domain, ratio)))


def fine_type_summary(log_ratio, is_unseen):
    """ROC AUC for a greater ratio on an unseen row than on a seen row, ties worth half."""
    return dict(seen_rows=int((~is_unseen).sum()), unseen_rows=int(is_unseen.sum()),
                seen_median_log_ratio=float(np.median(log_ratio[~is_unseen])),
                unseen_median_log_ratio=float(np.median(log_ratio[is_unseen])),
                unseen_vs_seen_auc=float(roc_auc_score(is_unseen, log_ratio)))


def real_controls(parquet):
    jobs = {}
    for record in read_json(scoring_plan("core")):
        trial = int(record["job"].split("_")[1])
        condition = canonical_condition(record["job"].split("_", 2)[2])
        if condition in REAL_CONDITIONS or condition in ("limited_k10", "limited_k20"):
            job = verify_package(record, parquet)
            key = (trial, canonical_condition(job["meta"]["condition"]), job["exposure"])
            if key in jobs:
                raise ValueError(f"duplicate real density package: {key}")
            jobs[key] = job

    expected = {(trial, condition, 0) for trial in SEEDS for condition in REAL_CONDITIONS}
    expected |= {(trial, "input_rho_1", k) for trial in SEEDS for k in (10, 20)}
    if jobs.keys() != expected:
        raise ValueError("missing or extra real density packages")
    ledgers = {key: full_pool_ledger(job) for key, job in jobs.items()}

    rows, null_matches = [], []
    for trial in SEEDS:
        source0, pool0, _ = ledgers[(trial, "input_rho_0", 0)]
        source1, pool1, _ = ledgers[(trial, "input_rho_1", 0)]
        swap_source, swap_pool, _ = ledgers[(trial, "posterior_swap", 0)]
        if set(source0.index) != set(swap_source.index) or set(pool0.index) != set(swap_pool.index):
            raise ValueError(f"posterior swap and rho=0 use different input rows in {trial}")
        source_delta = swap_source.loc[source0.index].to_numpy() - source0.to_numpy()
        pool_delta = swap_pool.loc[pool0.index].to_numpy() - pool0.to_numpy()
        aligned = np.r_[source_delta, pool_delta]
        null_matches.append(dict(trial=trial, rows=len(aligned),
                                 identical_log_ratio_rows=int((aligned == 0).sum()),
                                 median_abs_log_ratio_difference=float(np.median(np.abs(aligned))),
                                 max_abs_log_ratio_difference=float(np.max(np.abs(aligned)))))

        for key in sorted(k for k in jobs if k[0] == trial):
            _, condition, exposure = key
            source, pool, ledger_path = ledgers[key]
            control, extra = "input_marginal_null", {}
            if condition == "input_rho_0.6":
                # Frozen design nests the seen and unseen draws in rho=0 and rho=1.
                seen, unseen = pool.index.isin(pool0.index), pool.index.isin(pool1.index)
                if not np.all(seen ^ unseen) or (seen.sum(), unseen.sum()) != (1000, 1500):
                    raise ValueError(f"rho=.6 fine-type partition does not match frozen design: {key}")
                control, extra = "mixed_pool_positive", fine_type_summary(pool, unseen)
            elif exposure:
                # Fixed-size k source manifests replace seen rows with k rows per unseen subtype.
                original = jobs[key]["baseline_source_ids"]
                new = ~source.index.isin(original)
                if (set(original) != set(source1.index) or set(pool.index) != set(pool1.index)
                        or new.sum() != 15 * exposure):
                    raise ValueError(f"source exposure partition does not match frozen design: {key}")
                control, extra = "source_rows_positive", fine_type_summary(source, new)
            elif condition == "input_rho_1":
                control = "all_unseen_pool_reference"
            rows.append(dict(trial=trial, condition=condition, exposure=exposure, control=control,
                             package=str(jobs[key]["package"]), ledger_sha256=digest(ledger_path),
                             **ratio_summary(source, pool), **extra))
    return pd.DataFrame(rows), pd.DataFrame(null_matches)


def synthetic_controls():
    """Apply the frozen PCA-8 fitter to independent fit and probe rows with exact Gaussian ratios."""
    rows = []
    source_pos = np.arange(SOURCE_FIT)
    pool_pos = np.arange(SOURCE_FIT, SOURCE_FIT + POOL_FIT)
    probe_at = SOURCE_FIT + POOL_FIT
    probe_pool = np.arange(2 * PROBE_PER_DOMAIN) >= PROBE_PER_DOMAIN
    for seed in SYNTHETIC_SEEDS:
        rng = np.random.default_rng(seed)
        base = rng.standard_normal((probe_at + len(probe_pool), DIMENSION))
        is_target = np.r_[np.zeros(SOURCE_FIT, dtype=bool), np.ones(POOL_FIT, dtype=bool), probe_pool]
        for condition, mean_shift, variance in (("null", 0.0, 1.0),
                                                ("mean_shift", 1.0, 1.0),
                                                ("variance_shift", 0.0, 2.0)):
            mean = np.zeros(DIMENSION)
            mean[0] = mean_shift
            features = base.copy()
            features[is_target] = features[is_target] * np.sqrt(variance) + mean
            fit = fit_package_pca8_densities(features, source_pos, pool_pos)
            estimated = (fit["log_t_all"] - fit["log_s_all"])[probe_at:]
            probe = features[probe_at:]
            exact = log_diagonal_normal(probe, mean, variance) - log_diagonal_normal(probe, 0.0, 1.0)
            error = estimated - exact
            rows.append(dict(seed=seed, condition=condition, mean_shift=mean_shift,
                             target_variance=variance, source_fit=SOURCE_FIT, target_fit=POOL_FIT,
                             source_probe=PROBE_PER_DOMAIN, target_probe=PROBE_PER_DOMAIN,
                             exact_auc=float(roc_auc_score(probe_pool, exact)),
                             estimated_auc=float(roc_auc_score(probe_pool, estimated)),
                             log_ratio_bias=float(error.mean()),
                             log_ratio_rmse=float(np.sqrt(np.mean(error ** 2))),
                             log_ratio_spearman=(float(spearmanr(exact, estimated).statistic)
                                                 if mean_shift or variance != 1.0 else np.nan)))
    return pd.DataFrame(rows)


def summarise(table, group_keys, metrics):
    return pd.DataFrame(
        dict(zip(group_keys, keys), metric=metric, **student_t_interval(group[metric]))
        for keys, group in table.groupby(group_keys)
        for metric in metrics if group[metric].notna().any()
    )


def main():
    parquet = find_parquet("train-00000-of-00001.parquet")
    real, nulls = real_controls(parquet)
    with threadpool_limits(limits=1):
        synthetic = synthetic_controls()
    real_metrics = [name for name in real.columns if name.endswith(("log_ratio", "_auc"))]
    synthetic_metrics = ["exact_auc", "estimated_auc", "log_ratio_bias", "log_ratio_rmse", "log_ratio_spearman"]
    real_summary = summarise(real, ["condition", "exposure", "control"], real_metrics)
    synthetic_summary = summarise(synthetic, ["condition"], synthetic_metrics)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    tables = dict(real_by_seed=real, real_summary=real_summary, matched_null_by_seed=nulls,
                  synthetic_by_seed=synthetic, synthetic_summary=synthetic_summary)
    for name, table in tables.items():
        table.to_csv(OUTPUT / f"density_ratio_controls_{name}.csv", index=False)
    write_json_atomic(OUTPUT / "density_ratio_controls_provenance.json", dict(
        core_scoring_plan_sha256=digest(scoring_plan("core")),
        train_parquet_sha256=digest(parquet),
        analysis_sha256=digest(Path(__file__)),
        fitter_script_sha256=digest(Path("scripts/confirmation/run_unified_update.py")),
        real=("PCA-8 log densities from verified full-pool ledgers on the original fit rows. "
              "Seen/unseen groups use the frozen design's original k=0 partition. "
              "CIFAR scores show in-sample separation and do not validate ratio calibration."),
        synthetic=("Five fixed independent RNG seeds. Source N(0, I_8); target N(mu, sigma^2 I_8). "
                   "Shifts and null share base draws within a seed. Probe rows are independent "
                   "of fit rows. Eight dimensions and isotropic covariance isolate estimator "
                   "recovery from PCA truncation and diagonal model misspecification.")
    ))
    print(f"{len(real)} saved CIFAR ledgers | {len(nulls)} matched null pairs | {len(synthetic)} held-out synthetic controls")


if __name__ == "__main__":
    main()
