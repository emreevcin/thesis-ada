"""Read-only audit of the Step 5 Equal screen (720 trajectories, 7,185 evaluation records).

Question (supervisor): does the model learn enough, is the update recipe stable, is there over- or
under-fitting - not only which setting has the highest accuracy.

Inputs : results/cifar_source_validation/step5_equal_screen/  (verbatim copy of the GB10 output)
Outputs: results/summary/cifar_source_validation/step5_recipe/audit/*.csv|json|md  (tracked summaries)
         figures/cifar_source_validation/step5_recipe/*.png                         (src/figures.py)
         results/cifar_source_validation/step5_audit/cell_metrics.csv               (ignored, per cell)

Definitions
  cell      = (repeat, rho, budget); 5 x 3 x 8 = 120 per (regime, rate, step)
  R13 score = (1-rho) * seen + rho * unseen, accuracy and cross-entropy (logged by the runner)
  summaries = mean over the 24 cells of a repeat first, then mean and 95% t interval over 5 repeats
  paired    = the same cell at two milestones of one trajectory (milestones are prefixes of one run)
  diagnostics on saved logits (calibration, temperature) use the development evaluation labels; they
  explain the CE/accuracy behaviour and are NEVER used to select a recipe.
No official-test or confirmation file is read.
"""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import figures as fg  # noqa: E402

SCREEN = ROOT / "results/cifar_source_validation/step5_equal_screen"
OUT = ROOT / "results/summary/cifar_source_validation/step5_recipe/audit"
FIG = ROOT / "figures/cifar_source_validation/step5_recipe"
CELL_CSV = ROOT / "results/cifar_source_validation/step5_audit/cell_metrics.csv"
TRIALS = (6960, 6961, 6962, 6963, 6964)
RHOS = (0.0, 0.6, 1.0)
BUDGETS = (25, 125, 250, 500, 1000, 1500, 2000, 2500)
RATES = (0.0003, 0.001, 0.003)
REGIMES = ("source_plus_acquired", "acquired_only")
REGIME_TITLE = {"source_plus_acquired": "source + acquired", "acquired_only": "acquired only"}
MILESTONES = (1, 4, 8, 16, 32, 64, 128, 256, 512)
CELLS = [(t, r, b) for t in TRIALS for r in RHOS for b in BUDGETS]
BAND = {"small (25-125)": (25, 125), "mid (250-1000)": (250, 500, 1000), "large (1500-2500)": (1500, 2000, 2500)}
PAIRS = {"source_plus_acquired": ((128, 256), (256, 512), (128, 512)),
         "acquired_only": ((64, 128), (128, 256), (256, 512), (64, 512))}
PAIR_RATES = (0.0003, 0.001)


# ----------------------------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------------------------
def load_screen():
    evals, state, folders = {}, {}, {}
    for traj in sorted(SCREEN.glob("trial_*/acquired_*/*/equal_lr_*")):
        regime, budget = traj.parent.name, int(traj.parent.parent.name.split("_")[1])
        trial_s, rho_s = traj.parent.parent.parent.name.split("_rho_")
        key = (regime, float(traj.name.split("_lr_")[1]), int(trial_s.split("_")[1]), float(rho_s), budget)
        rows = {}
        path = traj / "evaluations.jsonl"
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    row = json.loads(line)
                    rows[row["step"]] = row
        evals[key] = rows
        state[key] = ("complete" if (traj / "complete.json").exists()
                      else "failure" if (traj / "failure.json").exists() else "missing")
        folders[key] = traj
    return evals, state, folders


EV, STATE, FOLDER = load_screen()


def metric(key, step):
    row = EV.get(key, {}).get(step)
    if row is None:
        return None
    accuracy, loss = row["target_accuracy"], row["target_loss"]
    return (accuracy, loss) if np.isfinite(accuracy) and np.isfinite(loss) else None


def repeat_means(values, select=lambda r, b: True):
    """Mean over the cells of each repeat (nan if none)."""
    out = []
    for t in TRIALS:
        v = [values[(t, r, b)] for r in RHOS for b in BUDGETS if select(r, b) and (t, r, b) in values]
        out.append(np.mean(v) if v else np.nan)
    return np.array(out)


def mean_ci(per_repeat):
    x = np.asarray(per_repeat, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    mean = x.mean()
    if len(x) < 2:
        return mean, np.nan, np.nan
    half = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return mean, mean - half, mean + half


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(dict.fromkeys(name for row in rows for name in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames, restval="")
        writer.writeheader()
        writer.writerows(rows)


def md_table(rows, columns, headers=None):
    headers = headers or columns
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---:" if i else "---" for i in range(len(columns))) + "|"]
    for row in rows:
        lines.append("| " + " | ".join(str(row[c]) for c in columns) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------
# 1. complete ranking of every (rate, milestone) per regime
# ----------------------------------------------------------------------------------------------
def ranking(regime):
    rows = []
    for rate in RATES:
        for step in MILESTONES:
            acc, ce, seconds = {}, {}, []
            for cell in CELLS:
                key = (regime, rate, *cell)
                m = metric(key, step)
                if m:
                    acc[cell], ce[cell] = m
                    seconds.append(EV[key][step]["elapsed_seconds"])
            ra, rc = repeat_means(acc), repeat_means(ce)
            rows.append(dict(regime=regime, rate=rate, step=step, valid_cells=len(acc), eligible=len(acc) == len(CELLS),
                             acc_pct=100 * np.nanmean(ra), acc_repeat_min=100 * np.nanmin(ra),
                             acc_repeat_max=100 * np.nanmax(ra), ce=np.nanmean(rc), ce_repeat_min=np.nanmin(rc),
                             ce_repeat_max=np.nanmax(rc), seconds_to_milestone=float(np.mean(seconds))))
    source_only = {c: metric((regime, RATES[0], *c), 0) for c in CELLS}
    ra = repeat_means({c: v[0] for c, v in source_only.items()})
    rc = repeat_means({c: v[1] for c, v in source_only.items()})
    reference = dict(acc_pct=100 * ra.mean(), ce=rc.mean())
    eligible = [r for r in rows if r["eligible"]]
    for name, keyfun in (("rank_acc", lambda r: (-r["acc_pct"], r["step"], r["rate"])),
                         ("rank_ce", lambda r: (r["ce"], r["step"], r["rate"]))):
        for rank, row in enumerate(sorted(eligible, key=keyfun), 1):
            row[name] = rank
    for row in rows:
        row.setdefault("rank_acc", ""), row.setdefault("rank_ce", "")
        row["acc_gain_vs_source_only_pp"] = row["acc_pct"] - reference["acc_pct"]
        row["ce_change_vs_source_only"] = row["ce"] - reference["ce"]
    return rows, reference


# ----------------------------------------------------------------------------------------------
# 2. paired comparison of milestones on identical cells
# ----------------------------------------------------------------------------------------------
def paired_rows(regime, rate, a, b):
    d_acc, d_ce = {}, {}
    for cell in CELLS:
        key = (regime, rate, *cell)
        ma, mb = metric(key, a), metric(key, b)
        if ma and mb:
            d_acc[cell], d_ce[cell] = 100 * (mb[0] - ma[0]), mb[1] - ma[1]
    out = []

    def add(group_type, group, select):
        pa, pc = repeat_means(d_acc, select), repeat_means(d_ce, select)
        cells = [c for c in d_acc if select(c[1], c[2])]
        ma_, la, ha = mean_ci(pa)
        mc_, lc, hc = mean_ci(pc)
        out.append(dict(regime=regime, rate=rate, comparison=f"{a}->{b}", group_type=group_type, group=group,
                        n_cells=len(cells), acc_diff_pp=ma_, acc_ci_low=la, acc_ci_high=ha,
                        acc_repeats_up=int(np.sum(pa > 0)), ce_diff=mc_, ce_ci_low=lc, ce_ci_high=hc,
                        ce_repeats_down=int(np.sum(pc < 0)),
                        cells_acc_up=int(sum(d_acc[c] > 0 for c in cells)),
                        cells_ce_up=int(sum(d_ce[c] > 0 for c in cells))))

    add("overall", "all", lambda r, bud: True)
    for rho in RHOS:
        add("rho", f"rho={rho:g}", lambda r, bud, rho=rho: r == rho)
    for budget in BUDGETS:
        add("budget", f"B={budget}", lambda r, bud, budget=budget: bud == budget)
    for name, members in BAND.items():
        add("budget_band", name, lambda r, bud, members=members: bud in members)
    for rho in RHOS:
        for budget in BUDGETS:
            add("rho x budget", f"rho={rho:g}, B={budget}", lambda r, bud, rho=rho, budget=budget: r == rho and bud == budget)
    return out


def candidate_pairs(regime, a, b):
    """Paired difference b - a between two (rate, step) candidates on identical cells."""
    (rate_a, step_a), (rate_b, step_b) = a, b
    d_acc, d_ce = {}, {}
    for cell in CELLS:
        ma, mb = metric((regime, rate_a, *cell), step_a), metric((regime, rate_b, *cell), step_b)
        if ma and mb:
            d_acc[cell], d_ce[cell] = 100 * (mb[0] - ma[0]), mb[1] - ma[1]
    out = []
    groups = [("overall", "all", lambda r, bud: True)]
    groups += [("rho", f"rho={rho:g}", lambda r, bud, rho=rho: r == rho) for rho in RHOS]
    groups += [("budget_band", name, lambda r, bud, members=members: bud in members) for name, members in BAND.items()]
    for gtype, gname, select in groups:
        pa, pc = repeat_means(d_acc, select), repeat_means(d_ce, select)
        ma_, la, ha = mean_ci(pa)
        mc_, lc, hc = mean_ci(pc)
        out.append(dict(regime=regime, candidate_a=f"LR {rate_a:g} x {step_a}", candidate_b=f"LR {rate_b:g} x {step_b}",
                        group_type=gtype, group=gname, acc_diff_pp=ma_, acc_ci_low=la, acc_ci_high=ha,
                        acc_repeats_up=int(np.sum(pa > 0)), ce_diff=mc_, ce_ci_low=lc, ce_ci_high=hc, ce_repeats_down=int(np.sum(pc < 0))))
    return out


# ----------------------------------------------------------------------------------------------
# 3. training logs (steps.jsonl): loss, gradient norm, stability
# ----------------------------------------------------------------------------------------------
_STEPS = {}


def step_log(key):
    if key not in _STEPS:
        rows = [json.loads(line) for line in (FOLDER[key] / "steps.jsonl").read_text().splitlines() if line.strip()]
        _STEPS[key] = (np.array([r["loss"] for r in rows]), np.array([r["gradient_norm"] for r in rows]),
                       np.array([r["acquired"] for r in rows]))
    return _STEPS[key]


def log_windows():
    edges = [(1, 1), (2, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 256), (257, 512)]
    rows = []
    for regime in REGIMES:
        for rate in RATES:
            per = defaultdict(list)
            maxima, ratios, loss_jumps, nonfinite = [], [], [], 0
            for cell in CELLS:
                key = (regime, rate, *cell)
                loss, gn, _ = step_log(key)
                nonfinite += int((~np.isfinite(loss)).sum() + (~np.isfinite(gn)).sum())
                maxima.append(gn.max())
                # spike = a step whose gradient norm (or loss) exceeds the median of the preceding 16 steps; this
                # separates a sudden jump from the slow, expected decay of the gradient as the loss falls
                trailing = [np.median(gn[max(0, i - 16):i]) for i in range(16, len(gn))]
                ratios.append(float(np.max(gn[16:] / np.array(trailing))))
                trailing_loss = [np.median(loss[max(0, i - 16):i]) for i in range(16, len(loss))]
                loss_jumps.append(float(np.max(loss[16:] / np.maximum(np.array(trailing_loss), 1e-12))))
                for lo, hi in edges:
                    if len(loss) >= hi:
                        per[(lo, hi)].append((loss[lo - 1:hi].mean(), np.median(gn[lo - 1:hi]), gn[lo - 1:hi].max()))
            for (lo, hi), vals in per.items():
                v = np.array(vals)
                rows.append(dict(regime=regime, rate=rate, window=f"{lo}-{hi}", trajectories=len(v),
                                 train_loss_mean=v[:, 0].mean(), train_loss_p90=np.percentile(v[:, 0], 90),
                                 grad_norm_median=np.median(v[:, 1]), grad_norm_p95_of_window_max=np.percentile(v[:, 2], 95),
                                 grad_norm_max=v[:, 2].max()))
            rows.append(dict(regime=regime, rate=rate, window="spike ratio: step gradient norm / median of previous 16 steps",
                             trajectories=len(maxima), train_loss_mean="", train_loss_p90="", grad_norm_median=np.median(ratios),
                             grad_norm_p95_of_window_max=np.percentile(ratios, 95), grad_norm_max=np.max(ratios),
                             nonfinite_logged_values=nonfinite, share_traj_grad_spike_gt5=float(np.mean(np.array(ratios) > 5)),
                             share_traj_grad_spike_gt10=float(np.mean(np.array(ratios) > 10)),
                             share_traj_loss_jump_gt3=float(np.mean(np.array(loss_jumps) > 3)), loss_jump_max=float(np.max(loss_jumps))))
    return rows


def failure_records():
    out = []
    for key, state in sorted(STATE.items()):
        if state != "failure":
            continue
        loss, gn, _ = step_log(key)
        valid_steps = [s for s in MILESTONES if metric(key, s)]
        out.append(dict(regime=key[0], rate=key[1], repeat=key[2], rho=key[3], budget=key[4],
                        last_finite_step=len(loss), last_logged_loss=float(loss[-1]), last_logged_grad_norm=float(gn[-1]),
                        peak_logged_grad_norm=float(gn.max()), valid_milestones=" ".join(map(str, valid_steps)),
                        error=json.loads((FOLDER[key] / "failure.json").read_text())["error"]))
    return out


# ----------------------------------------------------------------------------------------------
# 4. logits: calibration / temperature decomposition of CE vs accuracy
# ----------------------------------------------------------------------------------------------
def _log_softmax(z, temperature=1.0):
    z = np.asarray(z, dtype=np.float64) / temperature
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def logit_metrics(key, step, rho):
    folder = FOLDER[key]
    zs, ys, ws = [], [], []
    for group, share in (("seen", 1 - rho), ("unseen", rho)):
        with np.load(folder / f"{group}_step_{step:04}.npz") as saved:
            z, y = saved["logits"], saved["labels"]
        zs.append(z), ys.append(y), ws.append(np.full(len(y), share / len(y)))
    z, y, w = np.concatenate(zs), np.concatenate(ys), np.concatenate(ws)
    logp = _log_softmax(z)
    ce_i = -logp[np.arange(len(y)), y]
    conf = np.exp(logp.max(1))
    right = logp.argmax(1) == y
    accuracy, ce = float(w @ right), float(w @ ce_i)
    bins = np.minimum((conf * 15).astype(int), 14)
    ece = sum(abs(float(w[bins == k] @ conf[bins == k]) - float(w[bins == k] @ right[bins == k])) for k in range(15))
    wrong_weight = float(w @ ~right)

    def scaled(log_t):
        lp = _log_softmax(z, np.exp(log_t))
        return float(w @ -lp[np.arange(len(y)), y])

    best = minimize_scalar(scaled, bounds=(-3, 3), method="bounded")
    return dict(accuracy=accuracy, ce=ce, confidence=float(w @ conf), confidence_gap=float(w @ conf) - accuracy, ece=float(ece),
                ce_share_wrong=float(w @ (ce_i * ~right)) / ce, confidence_on_errors=float(w @ (conf * ~right)) / wrong_weight if wrong_weight else np.nan,
                temperature=float(np.exp(best.x)), ce_after_temperature=float(best.fun), logged_ce_error=abs(ce - EV[key][step]["target_loss"]),
                logged_acc_error=abs(accuracy - EV[key][step]["target_accuracy"]))


def calibration_cells():
    rows = []
    CELL_CSV.parent.mkdir(parents=True, exist_ok=True)
    for regime in REGIMES:
        for rate in RATES:
            for step in (0, *MILESTONES):  # step 0 = unchanged source model, the zero-step reference
                for cell in CELLS:
                    key = (regime, rate, *cell)
                    if not metric(key, step):
                        continue
                    rows.append(dict(regime=regime, rate=rate, step=step, repeat=cell[0], rho=cell[1], budget=cell[2],
                                     **logit_metrics(key, step, cell[1]),
                                     seen_loss=EV[key][step]["seen_loss"], unseen_loss=EV[key][step]["unseen_loss"],
                                     seen_accuracy=EV[key][step]["seen_accuracy"], unseen_accuracy=EV[key][step]["unseen_accuracy"],
                                     displacement=EV[key][step]["parameter_displacement"],
                                     seconds=EV[key][step]["elapsed_seconds"]))
    write_csv(CELL_CSV, rows)
    return rows


def aggregate_cells(cells, fields, groupings):
    """Per-repeat mean over the group's cells, then mean over repeats."""
    out = []
    index = defaultdict(list)
    for row in cells:
        for gtype, gname in groupings(row):
            index[(row["regime"], row["rate"], row["step"], gtype, gname)].append(row)
    for (regime, rate, step, gtype, gname), rows in sorted(index.items()):
        entry = dict(regime=regime, rate=rate, step=step, group_type=gtype, group=gname, n_cells=len(rows))
        for field in fields:
            per_repeat = [np.mean([r[field] for r in rows if r["repeat"] == t]) for t in TRIALS if any(r["repeat"] == t for r in rows)]
            entry[field] = float(np.mean(per_repeat))
        out.append(entry)
    return out


def band_of(budget):
    return next(name for name, members in BAND.items() if budget in members)


def groupings(row):
    return (("all", "all"), ("rho", f"rho={row['rho']:g}"), ("band", band_of(row["budget"])), ("budget", f"B={row['budget']}"))


# ----------------------------------------------------------------------------------------------
# 5. independence of the development evaluation sets (item 6)
# ----------------------------------------------------------------------------------------------
def leakage_audit():
    data = ROOT / "results/cifar_data_design/thesis"
    report = dict(checks=[], per_repeat={})
    eval_ids, other_ids = {}, {}
    for trial in TRIALS:
        with np.load(data / f"trial_{trial}/split_ids.npz") as split, np.load(data / f"trial_{trial}/update_development_main_pool_ids.npz") as upd:
            seen, unseen = upd["seen_evaluation"], upd["unseen_evaluation"]
            same_as_split = bool(np.array_equal(seen, split["target_development_seen"]) and np.array_equal(unseen, split["target_development_unseen"]))
            test_keys = [k for k in split.files if k.endswith("_test") or k == "test_inventory"]
            tests = np.unique(np.concatenate([split[k] for k in test_keys]))
            pools = {r: upd[f"input_rho_{r:g}_pool"] for r in RHOS}
            source, validation = split["source_train"], split["source_validation"]
            roles = {"seen_evaluation": seen, "unseen_evaluation": unseen, "source_train": source, "source_validation": validation,
                     **{f"pool_rho_{r:g}": p for r, p in pools.items()}}
            overlaps = {}
            names = list(roles)
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    n = len(np.intersect1d(roles[a], roles[b]))
                    # the three rho pools are alternatives (never used together)
                    if not (a.startswith("pool") and b.startswith("pool")):
                        overlaps[f"{a} & {b}"] = n
            test_overlap = {name: int(len(np.intersect1d(ids, tests))) for name, ids in roles.items()}
            max_id = int(max(ids.max() for ids in roles.values()))
            report["per_repeat"][trial] = dict(
                eval_ids_equal_split_manifest=same_as_split, n_seen_eval=len(seen), n_unseen_eval=len(unseen),
                n_design_test_keys=len(test_keys), n_design_test_ids=int(len(tests)),
                role_overlaps=overlaps, overlaps_with_design_test_ids=test_overlap, max_id=max_id,
                all_disjoint=all(v == 0 for v in overlaps.values()) and all(v == 0 for v in test_overlap.values()))
            eval_ids[trial] = np.concatenate([seen, unseen])
            other_ids[trial] = np.unique(np.concatenate([source, validation, *pools.values()]))
    report["cross_repeat_evaluation_overlap"] = {f"{a}-{b}": int(len(np.intersect1d(eval_ids[a], eval_ids[b])))
                                                  for i, a in enumerate(TRIALS) for b in TRIALS[i + 1:]}
    report["evaluation_of_repeat_in_source_or_pool_of_other_repeat"] = {
        f"eval {a} in source/pool {b}": int(len(np.intersect1d(eval_ids[a], other_ids[b]))) for a in TRIALS for b in TRIALS if a != b}
    # runtime evidence from the 15 runs
    meta, access = {}, {}
    for folder in sorted(SCREEN.glob("trial_*_rho_*")):
        if folder.is_dir():
            meta[folder.name] = json.loads((folder / "metadata.json").read_text())
            access[folder.name] = json.loads((folder / "label_access.json").read_text())
    unique = lambda field: sorted({str(m[field]) for m in meta.values()})  # noqa: E731
    report["runs"] = len(meta)
    report["metadata_unique"] = {f: unique(f) for f in ("runner_sha256", "weights_sha256", "loss_sha256", "preprocessing_sha256", "parquet_sha256",
                                                        "precision", "tf32", "device", "torch", "deterministic_algorithms", "cudnn_benchmark",
                                                        "cublas_workspace_config", "schedule", "batchnorm", "batch")}
    report["checkpoint_sha256_per_run"] = {name: m["checkpoint_sha256"] for name, m in meta.items()}
    report["development_evaluation_labels"] = sorted({json.dumps(m["development_evaluation_labels"]) for m in meta.values()})
    report["label_access_counts_unique"] = sorted({json.dumps(a, sort_keys=True) for a in access.values()})
    report["local_runner_sha256_now"] = hashlib.sha256((ROOT / "scripts/cifar_source_validation/validate_weighted_update.py").read_bytes()).hexdigest()
    return report


# ----------------------------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------------------------
def cell_curve(regime, rate, rho, step, field):
    values = {}
    for t in TRIALS:
        for b in BUDGETS:
            m = metric((regime, rate, t, rho, b), step)
            if m is None:
                return None
            values[(t, rho, b)] = m[field]
    return repeat_means(values, lambda r, b: r == rho)


def plot_curves(regime):
    fig, axes = fg.figure(2, 3, 4.4, sharex=True)
    for j, rho in enumerate(RHOS):
        for i, (field, label, scale) in enumerate(((0, "R13 target accuracy (%)", 100), (1, "R13 target cross-entropy", 1))):
            axis = axes[i, j]
            for rate in RATES:
                xs, means, lows, highs = [], [], [], []
                for step in MILESTONES:
                    per = cell_curve(regime, rate, rho, step, field)
                    if per is not None:
                        m, lo, hi = mean_ci(scale * per)
                        xs.append(step), means.append(m), lows.append(lo), highs.append(hi)
                fg.learning_curve(axis, xs, means, lows, highs, fg.UPDATE_RATE[rate], label=f"LR {rate:g}")
            source_only = np.mean([cell_curve(regime, 0.0003, rho, 0, field)]) * scale
            fg.reference_levels(axis, source_only=source_only)
            axis.set_xscale("log")
            axis.set_xticks(MILESTONES, [str(s) for s in MILESTONES])
            axis.minorticks_off()
            if i == 0:
                axis.set_title(f"rho {rho:g}")
            if j == 0:
                axis.set_ylabel(label)
            if i == 1:
                axis.set_xlabel("Optimiser steps")
    fg.legend_below(fig, columns=3)
    fg.save(fig, FIG / f"step5_{regime}_curves.png")


def plot_deltas(regime, rate):
    fig, axes = fg.figure(2, 3, 4.4, sharex=True)
    for j, rho in enumerate(RHOS):
        for i, (field, label, scale) in enumerate(((0, "Change in accuracy (pp)", 100), (1, "Change in cross-entropy", 1))):
            axis = axes[i, j]
            for a, b in PAIRS[regime][:-1] if regime == "acquired_only" else PAIRS[regime][:2]:
                means, lows, highs = [], [], []
                for budget in BUDGETS:
                    diffs = [scale * (metric((regime, rate, t, rho, budget), b)[field] - metric((regime, rate, t, rho, budget), a)[field])
                             for t in TRIALS]
                    m, lo, hi = mean_ci(diffs)
                    means.append(m), lows.append(lo), highs.append(hi)
                fg.learning_curve(axis, BUDGETS, means, lows, highs, fg.UPDATE_STEPS[b], label=f"{a} to {b} steps")
            fg.reference_line(axis, 0)
            fg.budget_axis(axis, pool=2500, budgets=(25, 250, 1000, 2500))
            if i == 0:
                axis.set_title(f"rho {rho:g}")
            if j == 0:
                axis.set_ylabel(label)
            if i == 0:
                axis.set_xlabel("")
    fg.legend_below(fig, columns=4)
    fg.save(fig, FIG / f"step5_{regime}_lr{rate:g}_paired_changes.png")


def plot_dynamics():
    edges = [(1, 1), (2, 3), (4, 7), (8, 15), (16, 31), (32, 63), (64, 127), (128, 255), (256, 512)]
    fig, axes = fg.figure(2, 2, 4.4, sharex=True)
    for j, regime in enumerate(REGIMES):
        for rate in RATES:
            per = defaultdict(lambda: ([], []))
            for cell in CELLS:
                loss, gn, _ = step_log((regime, rate, *cell))
                for lo, hi in edges:
                    if len(loss) >= hi:
                        per[(lo, hi)][0].append(loss[lo - 1:hi].mean())
                        per[(lo, hi)][1].append(gn[lo - 1:hi].mean())
            xs = [np.sqrt(lo * hi) for lo, hi in per]
            for i, name in enumerate(("Training loss (update rows)", "Gradient norm")):
                series = [np.array(per[w][i]) for w in per]
                axis = axes[i, j]
                axis.plot(xs, [np.median(s) for s in series], marker="o", markersize=3, color=fg.UPDATE_RATE[rate],
                          label=f"LR {rate:g}", zorder=3)
                axis.fill_between(xs, [np.percentile(s, 10) for s in series], [np.percentile(s, 90) for s in series],
                                  color=fg.UPDATE_RATE[rate], alpha=.15, linewidth=0)
                axis.set_yscale("log")
                axis.set_xscale("log")
                axis.set_ylabel(name if j == 0 else "")
                if i == 0:
                    axis.set_title(REGIME_TITLE[regime])
                if i == 1:
                    axis.set_xlabel("Optimiser step (geometric window centre)")
    fg.legend_below(fig, columns=3)
    fg.save(fig, FIG / "step5_training_dynamics.png")


def plot_calibration(regime, cell_rows):
    fig, axes = fg.figure(2, 3, 4.4, sharex=True)
    for j, rho in enumerate(RHOS):
        for rate in (0.0003, 0.001):
            xs, raw, scaled, gap = [], [], [], []
            for step in MILESTONES:
                sel = [r for r in cell_rows if r["regime"] == regime and r["rate"] == rate and r["step"] == step and r["rho"] == rho]
                if len(sel) != len(TRIALS) * len(BUDGETS):
                    continue
                xs.append(step)
                raw.append(np.mean([r["ce"] for r in sel]))
                scaled.append(np.mean([r["ce_after_temperature"] for r in sel]))
                gap.append(100 * np.mean([r["confidence_gap"] for r in sel]))
            axes[0, j].plot(xs, raw, "-", marker="o", markersize=3, color=fg.UPDATE_RATE[rate], label=f"LR {rate:g}, CE as trained", zorder=3)
            axes[0, j].plot(xs, scaled, "--", marker="s", markersize=3, color=fg.UPDATE_RATE[rate], label=f"LR {rate:g}, CE after temperature scaling", zorder=3)
            axes[1, j].plot(xs, gap, "-", marker="o", markersize=3, color=fg.UPDATE_RATE[rate], label=f"LR {rate:g}", zorder=3)
        fg.reference_line(axes[1, j], 0)
        axes[0, j].set_title(f"rho {rho:g}")
        for axis in axes[:, j]:
            axis.set_xscale("log")
            axis.set_xticks(MILESTONES, [str(s) for s in MILESTONES])
            axis.minorticks_off()
        axes[1, j].set_xlabel("Optimiser steps")
    axes[0, 0].set_ylabel("R13 target cross-entropy")
    axes[1, 0].set_ylabel("Mean confidence minus accuracy (pp)")
    fg.legend_below(fig, columns=2)
    fg.save(fig, FIG / f"step5_{regime}_calibration.png")


# ----------------------------------------------------------------------------------------------
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    states = defaultdict(int)
    for s in STATE.values():
        states[s] += 1
    summary = dict(trajectories=len(STATE), states=dict(states),
                   evaluation_records=sum(len(v) for v in EV.values()))
    md = []
    reference = {}
    for regime in REGIMES:
        rows, reference[regime] = ranking(regime)
        write_csv(OUT / f"ranking_{regime}.csv", rows)
        by_acc = sorted(rows, key=lambda r: (-r["acc_pct"], r["step"], r["rate"]))
        fmt = [dict(rank=i + 1, lr=f"{r['rate']:g}", steps=r["step"], cells=f"{r['valid_cells']}/120", acc=f"{r['acc_pct']:.2f}",
                    acc_range=f"{r['acc_repeat_min']:.1f}-{r['acc_repeat_max']:.1f}", ce=f"{r['ce']:.4f}",
                    ce_range=f"{r['ce_repeat_min']:.3f}-{r['ce_repeat_max']:.3f}", rank_ce=r["rank_ce"],
                    seconds=f"{r['seconds_to_milestone']:.1f}", gain=f"{r['acc_gain_vs_source_only_pp']:+.2f}") for i, r in enumerate(by_acc)]
        md.append(f"### Ranking, {regime} (sorted by R13 accuracy; source only: acc {reference[regime]['acc_pct']:.2f}%, CE {reference[regime]['ce']:.4f})\n")
        md.append(md_table(fmt, ["rank", "lr", "steps", "cells", "acc", "acc_range", "ce", "ce_range", "rank_ce", "seconds", "gain"],
                           ["Rank by acc", "LR", "Steps", "Valid cells", "Acc %", "Repeat range", "CE", "Repeat range", "Rank by CE (eligible)", "GB10 s to milestone", "Acc gain vs source only (pp)"]))
        md.append("")
    paired = []
    for regime in REGIMES:
        for rate in PAIR_RATES:
            for a, b in PAIRS[regime]:
                paired += paired_rows(regime, rate, a, b)
    write_csv(OUT / "paired_milestone_changes.csv", paired)
    cross = []
    for regime, a, b in (("source_plus_acquired", (0.0003, 256), (0.001, 512)), ("source_plus_acquired", (0.0003, 512), (0.001, 512)),
                         ("source_plus_acquired", (0.0003, 256), (0.0003, 512)), ("source_plus_acquired", (0.0003, 128), (0.0003, 256)),
                         ("source_plus_acquired", (0.001, 256), (0.001, 512)), ("source_plus_acquired", (0.0003, 256), (0.001, 256)),
                         ("source_plus_acquired", (0.0003, 512), (0.003, 512)),
                         ("acquired_only", (0.0003, 128), (0.0003, 512)), ("acquired_only", (0.0003, 256), (0.0003, 512)),
                         ("acquired_only", (0.0003, 512), (0.001, 512)), ("acquired_only", (0.0003, 64), (0.0003, 128))):
        cross += candidate_pairs(regime, a, b)
    write_csv(OUT / "paired_candidate_comparisons.csv", cross)
    windows = log_windows()
    write_csv(OUT / "training_log_windows.csv", windows)
    failures = failure_records()
    write_csv(OUT / "failed_trajectories.csv", failures)
    cell_rows = calibration_cells()
    summary["max_logged_ce_error"] = max(r["logged_ce_error"] for r in cell_rows)
    summary["max_logged_acc_error"] = max(r["logged_acc_error"] for r in cell_rows)
    fields = ["accuracy", "ce", "ce_after_temperature", "temperature", "confidence", "confidence_gap", "ece", "ce_share_wrong",
              "confidence_on_errors", "seen_loss", "unseen_loss", "seen_accuracy", "unseen_accuracy", "displacement", "seconds"]
    write_csv(OUT / "calibration_and_gap.csv", aggregate_cells(cell_rows, fields, groupings))
    leakage = leakage_audit()
    (OUT / "leakage_audit.json").write_text(json.dumps(leakage, indent=2, default=str) + "\n")
    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (OUT / "ranking_tables.md").write_text("\n".join(md) + "\n")
    for regime in REGIMES:
        plot_curves(regime)
        plot_calibration(regime, cell_rows)
        for rate in PAIR_RATES:
            plot_deltas(regime, rate)
    plot_dynamics()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
