#!/usr/bin/env python3
"""Official-test confirmation analysis: run status, paired contrasts and 95% Student-t intervals.

Thesis sections 4.4 and 6.6. This layer only reads saved records; it never trains, selects or reads
test labels itself. Test accuracy and cross-entropy come from the CSV files written by
`scripts/confirmation/score_official_test.py` (unchanged). Each scored row is joined to its run by the
SHA-256 of the saved test logits, which the scorer records and this script recomputes from the same
`test_inventory_logits_step_0512.npz` array (logits only, no labels).

Design-derived expectations
  A package is one (seed, trained condition, exposure level). Its expected runs are
  7 methods x non-full budgets x {SPA: equal, iw, mis, mis_split; AO: equal}
  plus one shared full-pool run per (regime, arm) at B = N_P, stored under `shared_full_pool/`.
  Budgets follow B = max(1, floor(phi * N_P + 1/2)) (thesis eq. 4.1) with N_P from the design table.

Run status
  completed  `complete.json` exists
  failed     `failure.json` exists and `complete.json` does not
  incomplete neither file exists (not counted as a failure)

Paired contrasts (thesis eq. 6.1)
  For a contrast, condition, exposure level and budget, d_s is formed for every seed s in which both
  runs are completed and scored. Summary: n pairs, mean, sample sd (ddof = 1) and
  mean +/- t_{0.975, n-1} * sd / sqrt(n); no interval when n < 2.
  The shared full-pool run is one observation per seed: acquisition contrasts are not formed at
  B = N_P (both sides are the same run), and within-method contrasts use it once (method key
  `shared_full_pool`), never once per acquisition function.

Weight diagnostics come from `complete.json -> full_update` (alpha = `acquired_share`, ESS share = `ess_share`).
"""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]

METHODS = ("random", "entropy", "maxherding_conditioned", "maxherding_unconditioned",
           "badge", "clue", "uherding_pool_bw")
FULL_POOL = "shared_full_pool"
BUDGET_FRACTIONS = (0.01, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00)
SPA, AO = "source_plus_acquired", "acquired_only"
RUN_CELLS = ((SPA, "equal"), (SPA, "iw"), (SPA, "mis"), (SPA, "mis_split"), (AO, "equal"))
RATE = 0.0003
STEP = 512

# Pool sizes N_P of the trained conditions (thesis Table 6.2; generate.py).
POOL_SIZE = {
    "input_rho_0": 2500, "input_rho_0.6": 2500, "input_rho_1": 2500,
    "input_class_dependent": 2500,
    "label_rare_2": 2250, "label_rare_5": 2100, "label_rare_10": 2050,
    "label_common_2": 1500, "label_common_5": 900, "label_common_10": 700,
    "posterior_swap": 2500,
}
for _name in ("label_rare_2", "label_rare_5", "label_rare_10",
              "label_common_2", "label_common_5", "label_common_10"):
    POOL_SIZE[f"{_name}_control"] = POOL_SIZE[_name]
# Controls evaluated from the runs of another trained condition (thesis Section 6.2).
EVALUATED_FROM = {"input_matched_uniform": "input_rho_0.6", "posterior_control": "input_rho_0"}


def canonical_condition(name):
    """Map runner spellings (`input_rho_1.0`, `input_rho_0.0`) to one name per condition."""
    if name.startswith("input_rho_"):
        value = float(name.rsplit("_", 1)[1])
        return f"input_rho_{value:g}"
    return name


def budgets_for_pool(pool_size, fractions=BUDGET_FRACTIONS):
    """B = max(1, floor(phi * N_P + 1/2)) for every fraction (thesis eq. 4.1)."""
    return sorted({max(1, math.floor(pool_size * f + 0.5)) for f in fractions})


def expected_runs(trial, condition, exposure, pool_size, methods=METHODS):
    """Rows of the design for one package: one row per expected run directory."""
    rows = []
    budgets = budgets_for_pool(pool_size)
    for budget in budgets:
        owners = (FULL_POOL,) if budget == pool_size else methods
        for method in owners:
            for regime, arm in RUN_CELLS:
                rows.append(dict(trial=trial, condition=condition, exposure=exposure, method=method,
                                 budget=budget, pool_size=pool_size, regime=regime, arm=arm))
    return rows


def run_directory(package_dir, method, budget, regime, arm, rate=RATE):
    return Path(package_dir) / method / f"acquired_{budget:04d}" / regime / f"{arm}_lr_{rate:g}"


def run_status(run_dir):
    run_dir = Path(run_dir)
    if (run_dir / "complete.json").exists():
        return "completed"
    if (run_dir / "failure.json").exists():
        return "failed"
    return "incomplete"


def read_diagnostics(run_dir):
    """Weight diagnostics of the final update weights from `complete.json -> full_update`."""
    complete = json.loads((Path(run_dir) / "complete.json").read_text())
    full = complete.get("full_update") or {}
    return dict(alpha=full.get("acquired_share"), ess_share=full.get("ess_share"),
                source_ess_share=full.get("source_ess_share"),
                acquired_ess_share=full.get("acquired_ess_share"),
                top1_share=full.get("top1_share"))


def logits_sha256(run_dir, step=STEP):
    """SHA-256 of the saved test logits, computed exactly as the scorer does (labels are not read)."""
    path = Path(run_dir) / f"test_inventory_logits_step_{step:04d}.npz"
    if not path.exists():
        return None
    with np.load(path) as saved:
        return hashlib.sha256(saved["logits"].tobytes()).hexdigest()


def collect_runs(packages, with_hash=False):
    """Status and diagnostics of every expected run.

    `packages` is a list of dicts with keys trial, condition, exposure and package_dir; the
    condition is the trained condition. Expected runs come from the design, not from the files found.
    """
    rows = []
    for package in packages:
        condition = canonical_condition(package["condition"])
        pool_size = POOL_SIZE[condition]
        for row in expected_runs(package["trial"], condition, package["exposure"], pool_size):
            run_dir = run_directory(package["package_dir"], row["method"], row["budget"],
                                    row["regime"], row["arm"])
            row["run_dir"] = str(run_dir)
            row["exposure_verified"] = package.get("exposure_verified")
            row["status"] = run_status(run_dir)
            if row["status"] == "completed":
                row.update(read_diagnostics(run_dir))
                if with_hash:
                    row["logits_sha256"] = logits_sha256(run_dir)
            rows.append(row)
    return pd.DataFrame(rows)


def attach_scores(runs, scores):
    """Join scorer rows to runs by logits hash; one output row per run and evaluated condition."""
    scores = scores.copy()
    scores["evaluated_condition"] = scores["evaluated_condition"].map(canonical_condition)
    keep = ["logits_sha256", "evaluated_condition", "target_accuracy", "target_loss"]
    if scores.duplicated(["logits_sha256", "evaluated_condition"]).any():
        raise ValueError("duplicate scorer rows for one run and evaluated condition")
    completed = runs[runs["status"] == "completed"]
    if completed["logits_sha256"].isna().any():
        raise ValueError("completed run without saved test logits")
    if completed["logits_sha256"].duplicated().any():
        raise ValueError("two runs share one logits hash; the join would be ambiguous")
    merged = completed.merge(scores[keep], on="logits_sha256", how="left")
    allowed = merged.apply(lambda r: r["evaluated_condition"] in evaluated_conditions(r["condition"]), axis=1)
    if merged["evaluated_condition"].notna().any() and not allowed[merged["evaluated_condition"].notna()].all():
        raise ValueError("a scored row is attached to a run of a different trained condition")
    return merged


def evaluated_conditions(trained_condition):
    names = {trained_condition}
    names.update(c for c, source in EVALUATED_FROM.items() if source == trained_condition)
    return names


def student_t_interval(differences, confidence=0.95):
    """n, mean, sd (ddof 1) and the paired Student-t interval; no interval when n < 2."""
    d = np.asarray([x for x in differences if x is not None and np.isfinite(x)], dtype=np.float64)
    n = len(d)
    if n == 0:
        return dict(n_pairs=0, mean=None, sd=None, ci_low=None, ci_high=None)
    mean = float(d.mean())
    if n < 2:
        return dict(n_pairs=1, mean=mean, sd=None, ci_low=None, ci_high=None)
    sd = float(d.std(ddof=1))
    half = float(stats.t.ppf(0.5 + confidence / 2, df=n - 1)) * sd / math.sqrt(n)
    return dict(n_pairs=n, mean=mean, sd=sd, ci_low=mean - half, ci_high=mean + half)


def _value_table(scored, metric):
    """One value per (seed, evaluated condition, exposure, method, budget, regime, arm)."""
    keys = ["trial", "evaluated_condition", "exposure", "method", "budget", "regime", "arm"]
    table = scored.dropna(subset=["evaluated_condition", metric])[keys + ["pool_size", metric]]
    if table.duplicated(keys).any():
        raise ValueError("more than one value for one run cell")
    return table.rename(columns={metric: "value"})


def _pair(left, right, on):
    merged = left.merge(right, on=on, suffixes=("_a", "_b"))
    merged["d"] = merged["value_a"] - merged["value_b"]
    return merged


def _summarise(differences, group_keys, contrast, metric):
    rows = []
    for key, group in differences.groupby(group_keys, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        rows.append(dict(contrast=contrast, metric=metric, **dict(zip(group_keys, key)),
                         **student_t_interval(group["d"].tolist())))
    return rows


def acquisition_gains(values):
    """RQ1: method minus random under equal weights, per regime; not formed at B = N_P."""
    base = values[(values["arm"] == "equal") & (values["method"] == "random")]
    others = values[(values["arm"] == "equal") & values["method"].isin(METHODS[1:])]
    on = ["trial", "evaluated_condition", "exposure", "budget", "regime"]
    return _pair(others, base.drop(columns=["method", "arm", "pool_size"]), on)


def regime_interaction(gains):
    """RQ1 interaction: (gain under SPA) - (gain under AO), within each seed."""
    on = ["trial", "evaluated_condition", "exposure", "budget", "method"]
    spa = gains[gains["regime"] == SPA][on + ["d"]].rename(columns={"d": "value"})
    ao = gains[gains["regime"] == AO][on + ["d"]].rename(columns={"d": "value"})
    return _pair(spa, ao, on)


RQ2_CONTRASTS = (("iw", "equal"), ("mis", "equal"), ("mis_split", "equal"), ("mis", "mis_split"))


def weighting_contrasts(values):
    """RQ2: weighting rules under SPA on the same acquired batch (full pool counted once)."""
    spa = values[values["regime"] == SPA]
    on = ["trial", "evaluated_condition", "exposure", "method", "budget"]
    out = {}
    for a, b in RQ2_CONTRASTS:
        left = spa[spa["arm"] == a].drop(columns=["arm", "regime", "pool_size"])
        right = spa[spa["arm"] == b].drop(columns=["arm", "regime", "pool_size"])
        out[f"{a}-{b}"] = _pair(left, right, on)
    return out


def regime_contrast(values):
    """SPA minus AO fine-tuning under equal weights on the same acquired batch (full pool counted once)."""
    equal = values[values["arm"] == "equal"]
    on = ["trial", "evaluated_condition", "exposure", "method", "budget"]
    spa = equal[equal["regime"] == SPA].drop(columns=["arm", "regime", "pool_size"])
    ao = equal[equal["regime"] == AO].drop(columns=["arm", "regime", "pool_size"])
    return _pair(spa, ao, on)


def exposure_differences(contrast_table, levels=(10, 20), baseline=0):
    """Change of a paired contrast across exposure levels within the same seed (rho = 1 only)."""
    on = ["trial", "evaluated_condition", "method", "budget"]
    base = contrast_table[contrast_table["exposure"] == baseline][on + ["d"]].rename(columns={"d": "value"})
    out = {}
    for level in levels:
        other = contrast_table[contrast_table["exposure"] == level][on + ["d"]].rename(columns={"d": "value"})
        out[level] = _pair(other, base, on)
    return out


def analyse(scored, metric="target_accuracy"):
    """All summaries for one metric, as a list of dict rows."""
    values = _value_table(scored, metric)
    group = ["evaluated_condition", "exposure", "method", "budget"]
    rows = []
    gains = acquisition_gains(values)
    for regime in (SPA, AO):
        rows += _summarise(gains[gains["regime"] == regime], group, f"RQ1 gain over random [{regime}]", metric)
    rows += _summarise(regime_interaction(gains), group, "RQ1 regime interaction (SPA gain - AO gain)", metric)
    regimes = regime_contrast(values)
    rows += _summarise(regimes, group, "SPA - AO [equal]", metric)
    weighting = weighting_contrasts(values)
    for name, table in weighting.items():
        rows += _summarise(table, group, f"RQ2 {name} [SPA]", metric)
    exposure_group = ["evaluated_condition", "method", "budget"]
    for name, table in [("SPA - AO [equal]", regimes)] + [(f"RQ2 {n}", t) for n, t in weighting.items()]:
        for level, diffs in exposure_differences(table).items():
            rows += _summarise(diffs, exposure_group, f"exposure k={level} minus k=0 of {name}", metric)
    return rows


def status_summary(runs):
    """Counts of completed, failed and incomplete runs per package and per method."""
    by_package = runs.groupby(["trial", "condition", "exposure", "status"]).size().unstack(fill_value=0)
    failures = runs[runs["status"] == "failed"].groupby(["condition", "method"]).size()
    return by_package, failures


EXPOSURE_MANIFEST_DIRS = {0: "thesis", 10: "limited_k10", 20: "limited_k20"}


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def exposure_from_manifest(trial, source_manifest_sha256, manifests_root):
    """Exposure level whose split manifest has the recorded hash, or None if no manifest matches."""
    for level, folder in EXPOSURE_MANIFEST_DIRS.items():
        path = Path(manifests_root) / folder / f"trial_{trial}" / "split_ids.npz"
        if path.exists() and file_sha256(path) == source_manifest_sha256:
            return level
    return None


def discover_packages(runs_root, manifests_root=ROOT / "results/cifar_data_design"):
    """Packages under the runs root: (seed, trained condition, exposure level, folder).

    The exposure level is read from the folder name and checked against the source-manifest hash
    recorded in `metadata.json`; a disagreement stops the analysis.
    """
    packages = []
    for metadata in sorted(Path(runs_root).glob("*/trial_*/metadata.json")):
        meta = json.loads(metadata.read_text())
        name = metadata.parent.name
        exposure = 20 if "_limited_k20_" in name else 10 if "_limited_k10_" in name else 0
        verified = exposure_from_manifest(int(meta["trial"]), meta.get("source_manifest_sha256"), manifests_root)
        if verified is not None and verified != exposure:
            raise ValueError(f"{name}: folder says k={exposure}, source manifest says k={verified}")
        packages.append(dict(trial=int(meta["trial"]), condition=meta["condition"], exposure=exposure,
                             exposure_verified=verified is not None, package_dir=str(metadata.parent)))
    return packages


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs-root", type=Path, default=ROOT / "results/confirmation")
    parser.add_argument("--trials", nargs="+", type=int, default=None,
                        help="Confirmation seeds to include (default: all packages found)")
    parser.add_argument("--scores", nargs="*", type=Path, default=[],
                        help="CSV files written by score_official_test.py; omit for a status-only run")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    packages = discover_packages(args.runs_root)
    if args.trials:
        packages = [p for p in packages if p["trial"] in set(args.trials)]
    runs = collect_runs(packages, with_hash=bool(args.scores))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs.to_csv(args.output_dir / "run_status.csv", index=False)
    by_package, failures = status_summary(runs)
    by_package.to_csv(args.output_dir / "status_by_package.csv")
    failures.rename("failures").to_csv(args.output_dir / "failures_by_method.csv")
    print(by_package.to_string())
    if not args.scores:
        print("Status only: no scorer CSV given, no test scores read.")
        return
    scores = pd.concat([pd.read_csv(path) for path in args.scores], ignore_index=True)
    scored = attach_scores(runs, scores)
    for metric in ("target_accuracy", "target_loss"):
        pd.DataFrame(analyse(scored, metric)).to_csv(args.output_dir / f"contrasts_{metric}.csv", index=False)
    print(f"Wrote contrasts to {args.output_dir}")


if __name__ == "__main__":
    main()
