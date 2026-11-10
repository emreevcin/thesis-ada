"""Matched development-only CNN updates; see weighted_update_protocol.md."""

import argparse
import copy
import hashlib
import io
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from sklearn.decomposition import PCA
from torchvision.models import resnet18

from scripts.cifar_data_design.generate import HETEROGENEOUS_SHARES, THESIS_CLASSES
from scripts.cifar_source_validation.validate_source import BATCH, SIZE, evaluate, image_batch
from scripts.importance_weighting.check_cifar_density import extract_features, sha256
from scripts.importance_weighting.check_density_audit import C_GRID, log_ratio_from_domain_logits
from scripts.importance_weighting.check_gmm_stability import fit, write_csv
from src.data import LabelOracle
from src.train import weighted_cross_entropy
from src.weights import (acquired_only_weights, mis_weights, mis_split_weights, source_iw_weights,
                         weight_diagnostics)

REGIMES = ("source_plus_acquired", "acquired_only")
ARMS_ALL = ("equal", "iw", "mis", "mis_split", "mis_raw512", "mis_split_raw512", "mis_direct", "mis_split_direct")
CONDITIONS_ALL = (
    "input_rho_0", "input_rho_0.6", "input_rho_1",
    "input_matched_uniform", "input_class_dependent",
    "label_rare_2", "label_rare_2_control", "label_rare_5", "label_rare_5_control",
    "label_rare_10", "label_rare_10_control",
    "label_common_2", "label_common_2_control", "label_common_5", "label_common_5_control",
    "label_common_10", "label_common_10_control",
    "posterior_control", "posterior_swap",
)


PREPROCESSING_CONFIG = {
    "resize_size": [SIZE, SIZE],
    "interpolation": "bilinear",
    "align_corners": False,
    "input_range": [0.0, 1.0],
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225],
    "train_augmentation": "reflect_pad_4_random_crop_32_random_hflip",
    "eval_augmentation": "none",
}


class StopRequested(RuntimeError):
    """The owner STOP file or a termination signal asked the run to yield; not a trajectory failure."""


STOP_SIGNAL = {"requested": False}


def install_stop_signal_handlers():
    """Turn SIGTERM / SIGINT into a cooperative stop that is checked before every optimiser step."""
    import signal

    def _request_stop(signum, frame):
        STOP_SIGNAL["requested"] = True

    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)


def stop_requested(stop_file) -> bool:
    return STOP_SIGNAL["requested"] or (stop_file is not None and Path(stop_file).exists())


def write_json_atomic(path: Path, payload) -> None:
    """Write JSON through a temporary file and rename, so readers never see a partial file."""
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def git_commit_sha(repo_root: Path | None = None) -> str | None:
    """Return verified git HEAD SHA if available, or from `code_manifest.json` when all file hashes match."""
    root = repo_root or Path(__file__).resolve().parents[2]
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        sha = proc.stdout.strip()
        if proc.returncode == 0 and sha:
            return sha
    except OSError:
        pass
    manifest = root / "code_manifest.json"
    if manifest.exists():
        try:
            payload = json.loads(manifest.read_text())
            listed_files = payload.get("files")
            if isinstance(listed_files, dict) and listed_files:
                for rel_path, expected_sha in listed_files.items():
                    candidate = root / rel_path
                    if not candidate.exists() or sha256(candidate) != expected_sha:
                        return None
            return payload.get("git_head") or payload.get("git_commit")
        except (OSError, json.JSONDecodeError):
            return None
    return None


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def load_checkpoint(path, device):
    state = torch.load(path, weights_only=True, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model = resnet18(weights=None, num_classes=state["fc.weight"].shape[0])
    model.load_state_dict(state)
    return model.to(device)


def load_saved_model_checkpoint(path: Path | str, device="cpu"):
    """Load a saved ResNet-18 checkpoint (structured final bundle or raw state_dict) in eval mode."""
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if isinstance(payload, dict) and "model_state_dict" in payload:
        state = payload["model_state_dict"]
        meta = {k: v for k, v in payload.items() if k != "model_state_dict"}
    else:
        state = payload
        meta = {}
    model = resnet18(weights=None, num_classes=state["fc.weight"].shape[0])
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()
    return model, meta


def raw512_crossfit_logs(features, source, pool, folds=5, seed=0):
    """D-11 drift-sensitive variant: raw 512 features, one Ledoit-Wolf Gaussian each, 5-fold cross-fitted.

    Every source and pool row is scored by p_S and p_T fitted without its fold, so no row is scored
    by a density fitted on itself. The fold assignment depends only on the source and pool rows, so
    nested acquired budgets share the same density values. Returns {row: (log p_S, log p_T)}.
    """
    from scripts.importance_weighting.check_density_candidates import Gaussian

    rng = np.random.default_rng(seed)
    fold = {name: rng.permutation(len(rows)) % folds for name, rows in (("source", source), ("pool", pool))}
    scores = {}
    for k in range(folds):
        s_model = Gaussian("lw").fit(features[source[fold["source"] != k]])
        t_model = Gaussian("lw").fit(features[pool[fold["pool"] != k]])
        held = np.r_[source[fold["source"] == k], pool[fold["pool"] == k]]
        for row, log_s, log_t in zip(held, s_model.score_samples(features[held]),
                                     t_model.score_samples(features[held])):
            scores[int(row)] = (float(log_s), float(log_t))
    return scores


def direct_logistic_crossfit_logs(features, source, pool, folds=5, seed=0):
    """D-16 / D-17 direct density-ratio estimator: 5-fold cross-fitted standardised logistic classifier.

    Domain odds identity (Bickel et al., 2009): log(p_T / p_S) = domain_logit + log(n_S / n_T),
    using actual fold training counts. Inner 3-fold stratified CV selects C from C_GRID by domain
    log loss. No class or target labels enter fitting or tuning. Returns {row: (0.0, log_ratio)}.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rows = np.r_[source, pool]
    x = features[rows]
    membership = np.r_[np.zeros(len(source), dtype=int), np.ones(len(pool), dtype=int)]
    scores = {}
    for train, held in StratifiedKFold(folds, shuffle=True, random_state=seed).split(x, membership):
        n_s = int((membership[train] == 0).sum())
        n_p = int((membership[train] == 1).sum())
        pipeline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
        search = GridSearchCV(
            pipeline, {"logisticregression__C": C_GRID},
            scoring="neg_log_loss", cv=StratifiedKFold(3, shuffle=True, random_state=seed),
            n_jobs=1, error_score="raise"
        ).fit(x[train], membership[train])
        log_ratios = log_ratio_from_domain_logits(search.decision_function(x[held]), n_s, n_p)
        if not np.isfinite(log_ratios).all():
            raise ValueError("nonfinite direct logistic log ratio")
        for row, log_r in zip(rows[held], log_ratios):
            scores[int(row)] = (0.0, float(log_r))
    return scores


def make_weights(features, source, pool, selected, raw512_scores=None, direct_scores=None):
    """No labels. Primary density (D-11): source-only PCA to 8 dimensions, one diagonal Gaussian each
    for p_S (source training rows) and p_T (whole unlabelled pool), fitted on all rows.

    IW: p_T / p_S on source rows, 1 on acquired rows.
    MIS: p_T / ((1 - beta) p_S + beta p_T) on all rows, beta = acquired / all update rows.
    MIS split: MIS group totals, constant within each group.
    If raw512_scores (from raw512_crossfit_logs) is given, also return mis_raw512 and
    mis_split_raw512 from the cross-fitted raw-512 Ledoit-Wolf densities.
    If direct_scores (from direct_logistic_crossfit_logs) is given, also return mis_direct and
    mis_split_direct from the 5-fold cross-fitted direct logistic density ratio.
    """
    reduced = PCA(n_components=8, random_state=0).fit(features[source]).transform(features)
    models = {}
    for name, rows in (("source", source), ("pool", pool)):
        model, status = fit(reduced[rows], 1, "diag", 0, 0.01)
        if status != "converged":
            raise RuntimeError(f"{name} density {status}")
        models[name] = model
    rows = np.r_[source, selected]
    log_s = models["source"].score_samples(reduced[rows])
    log_t = models["pool"].score_samples(reduced[rows])
    acquired = np.arange(len(rows)) >= len(source)
    mis = mis_weights(log_s, log_t, len(selected)).final_weights
    weights = dict(equal=np.ones(len(rows)), iw=source_iw_weights(
        log_s[:len(source)], log_t[:len(source)], len(selected)).final_weights,
        mis=mis, mis_split=mis_split_weights(mis, acquired))
    logs = dict(log_source=log_s, log_pool=log_t)
    if raw512_scores is not None:
        log_s_raw, log_t_raw = np.array([raw512_scores[int(row)] for row in rows]).T
        mis_raw = mis_weights(log_s_raw, log_t_raw, len(selected)).final_weights
        weights.update(mis_raw512=mis_raw, mis_split_raw512=mis_split_weights(mis_raw, acquired))
        logs.update(log_source_raw512=log_s_raw, log_pool_raw512=log_t_raw)
    if direct_scores is not None:
        log_s_dir, log_t_dir = np.array([direct_scores[int(row)] for row in rows]).T
        mis_dir = mis_weights(log_s_dir, log_t_dir, len(selected)).final_weights
        weights.update(mis_direct=mis_dir, mis_split_direct=mis_split_weights(mis_dir, acquired))
        logs.update(log_source_direct=log_s_dir, log_pool_direct=log_t_dir)
    density = dict(primary="PCA 8, one diagonal Gaussian, reg_covar 0.01, fitted on all rows",
                   variant="raw 512, Ledoit-Wolf, 5-fold cross-fitted" if raw512_scores is not None else None,
                   direct_variant="direct logistic ratio, 5-fold cross-fitted, 3-fold inner CV" if direct_scores is not None else None,
                   source_fit_rows=len(source), pool_fit_rows=len(pool),
                   pool_fit_ll=float(models["pool"].score(reduced[pool])),
                   source_fit_ll=float(models["source"].score(reduced[source])))
    return weights, logs, density


def target_class_priors(condition, trial, n_classes=len(THESIS_CLASSES)):
    """R13 scoring diagnostic only: true target class priors for a label-shift condition.

    Never passed to selection or weight estimation. Matches scripts/cifar_data_design/generate.py.
    """
    parts = condition.split("_")
    direction, ratio = parts[1], int(parts[2])
    is_control = condition.endswith("_control")
    majority = 500
    changed_index = trial % n_classes
    idx = np.arange(n_classes)
    counts = (np.where(idx == changed_index, majority // ratio, majority) if direction == "rare"
              else np.where(idx == changed_index, majority, majority // ratio))
    if is_control:
        if counts.sum() % n_classes == 0 and (counts.sum() // n_classes) % 2 == 0:
            counts = np.full(n_classes, counts.sum() // n_classes)
        else:
            control = np.full(n_classes, 2 * (counts.sum() // (2 * n_classes)))
            order = np.roll(np.arange(n_classes), trial % n_classes)
            control[order[:(counts.sum() - control.sum()) // 2]] += 2
            counts = control
    return counts / counts.sum()


def _per_sample_ce_and_hits(logits, labels):
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    losses = -log_probs[np.arange(len(labels)), labels]
    hits = (logits.argmax(axis=1) == labels).astype(np.float64)
    return losses, hits


def r13_metrics_from_logits(seen_logits, seen_y, unseen_logits, unseen_y, *, condition, trial, swapped_seen_mask=None):
    """Compute the R13 condition-specific target estimand and secondary diagnostics from saved logits."""
    seen_losses, seen_hits = _per_sample_ce_and_hits(seen_logits, seen_y)
    unseen_losses, unseen_hits = _per_sample_ce_and_hits(unseen_logits, unseen_y)
    seen_classes = np.unique(seen_y)
    seen_class_recalls = np.array([seen_hits[seen_y == c].mean() for c in seen_classes], dtype=np.float64)
    seen_class_losses = np.array([seen_losses[seen_y == c].mean() for c in seen_classes], dtype=np.float64)
    out = dict(macro_class_recall=float(seen_class_recalls.mean()))
    if condition.startswith("input_rho_"):
        rho = float(condition.split("_")[-1])
        out["target_loss"] = float((1.0 - rho) * seen_losses.mean() + rho * unseen_losses.mean())
        out["target_accuracy"] = float((1.0 - rho) * seen_hits.mean() + rho * unseen_hits.mean())
    elif condition in ("input_class_dependent", "input_matched_uniform"):
        shares = (np.roll(HETEROGENEOUS_SHARES, trial % len(seen_classes))
                  if condition == "input_class_dependent" else np.full(len(seen_classes), 0.6))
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


def training_mode(model):
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def trajectory(initial, x, y, acquired, weights, eval_x, eval_y, device, output,
               *, rate, milestones, seed, rho, stop_file, condition=None, trial=0,
               swapped_seen_mask=None, extra_complete=None, extra_checkpoint_meta=None,
               before_complete=None, save_final_checkpoint=True):
    """Paired draws; fail before stepping on zero weights or nonfinite gradients.

    Every batch of the shuffled update rows is used, including a final batch shorter than BATCH;
    with fewer rows than BATCH each optimiser step is one full pass. exposure[i] counts the optimiser
    steps whose loss included row i; it is reported per group at each evaluation and saved.

    `before_complete(model, output)` runs after training and before `complete.json` is written; the
    dict it returns is merged into `complete.json`. `complete.json` is therefore the last file written,
    and its presence means every artifact of the trajectory (including test logits) exists.
    A STOP request raises `StopRequested`, which callers must not record as a failure.
    """
    if len(x) == 0 or len(x) != len(y) or len(x) != len(acquired) or len(x) != len(weights):
        raise ValueError("update rows, labels, group mask and weights must be nonempty and aligned")
    condition = f"input_rho_{rho:g}" if condition is None else condition
    output.mkdir(parents=True, exist_ok=False)
    exposure = np.zeros(len(x), dtype=np.int64)

    def exposure_summary():
        summary = {}
        for name, mask in (("source", ~acquired), ("acquired", acquired)):
            for statistic in ("mean", "min", "max"):
                summary[f"{name}_exposure_{statistic}"] = (float(getattr(exposure[mask], statistic)())
                                                          if mask.any() else None)
        return summary

    model = copy.deepcopy(initial)
    initial_parameters = [p.detach().clone() for p in model.parameters()]
    bn_initial = {name: value.detach().clone() for name, value in model.named_buffers()}
    optimiser = torch.optim.SGD(model.parameters(), lr=rate, momentum=.9, weight_decay=.0005)
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    weights = torch.as_tensor(weights, dtype=torch.float32)
    if not torch.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("invalid full-update FP32 weights")
    batch_hash, augmentation_hash = hashlib.sha256(), hashlib.sha256()
    started = time.monotonic()

    def score(step):
        metrics = {}
        saved_logits = {}
        for group in ("seen", "unseen"):
            logits_file = output / f"{group}_step_{step:04}.npz"
            loss, accuracy = evaluate(model, eval_x[group], eval_y[group], device,
                                      logits_path=logits_file)
            metrics[f"{group}_loss"], metrics[f"{group}_accuracy"] = loss, accuracy
            with np.load(logits_file) as saved:
                saved_logits[group] = (saved["logits"], saved["labels"])
        r13 = r13_metrics_from_logits(
            saved_logits["seen"][0], saved_logits["seen"][1],
            saved_logits["unseen"][0], saved_logits["unseen"][1],
            condition=condition, trial=trial, swapped_seen_mask=swapped_seen_mask,
        )
        metrics.update(r13)
        if condition.startswith("input_rho_"):
            metrics["target_loss"] = (1-rho)*metrics["seen_loss"] + rho*metrics["unseen_loss"]
            metrics["target_accuracy"] = (1-rho)*metrics["seen_accuracy"] + rho*metrics["unseen_accuracy"]
        displacement = torch.stack([(p.detach()-old).square().sum()
                                    for p, old in zip(model.parameters(), initial_parameters)]).sum().sqrt()
        for name, value in model.named_buffers():
            if not torch.equal(value, bn_initial[name]):
                raise RuntimeError(f"BatchNorm buffer changed: {name}")
        row = dict(step=step, condition=condition, **metrics, **exposure_summary(),
                   parameter_displacement=float(displacement),
                   elapsed_seconds=time.monotonic()-started, batch_order_sha256=batch_hash.hexdigest(),
                   augmentation_sha256=augmentation_hash.hexdigest(), bn_buffers_unchanged=True)
        with (output / "evaluations.jsonl").open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        print(f"{output.name} step={step} loss={metrics['target_loss']:.5f} "
              f"accuracy={metrics['target_accuracy']:.3%}", flush=True)

    score(0)
    step = 0
    with (output / "steps.jsonl").open("w") as stream:
        while step < max(milestones):
            for ids in torch.randperm(len(x), generator=generator).split(BATCH):
                if stop_requested(stop_file):
                    raise StopRequested("Owner compute STOP requested")
                training_mode(model)
                batch_weights = weights[ids]
                if batch_weights.sum() <= 0:
                    raise RuntimeError("zero-total-weight batch; optimiser was not stepped")
                stats = weight_diagnostics(batch_weights.numpy(), acquired[ids.numpy()])
                batch_hash.update(ids.numpy().tobytes())
                augmentation_hash.update(generator.get_state().numpy().tobytes())
                inputs = image_batch(x[ids], generator).to(device)
                optimiser.zero_grad(set_to_none=True)
                loss = weighted_cross_entropy(model(inputs), y[ids].to(device), batch_weights.to(device))
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite update loss")
                loss.backward()
                gradient_norm = torch.stack([p.grad.detach().square().sum() for p in model.parameters()
                                             if p.grad is not None]).sum().sqrt()
                if not torch.isfinite(gradient_norm):
                    raise RuntimeError("nonfinite update gradient")
                optimiser.step()
                exposure[ids.numpy()] += 1
                step += 1
                stream.write(json.dumps(dict(step=step, rows=len(ids), acquired=int(acquired[ids.numpy()].sum()),
                    weight_sum=float(batch_weights.sum()), loss=float(loss.detach()),
                    gradient_norm=float(gradient_norm), **stats), allow_nan=False) + "\n")
                stream.flush()
                if step in milestones:
                    score(step)
                if step >= max(milestones):
                    break
    model.eval()
    final = weights.numpy().astype(np.float64)
    top = np.sort(final)[-max(1, len(final) // 100):]
    groups = {f"{name}_ess_share": float(final[mask].sum() ** 2 / (final[mask] ** 2).sum() / mask.sum())
              for name, mask in (("source", ~acquired), ("acquired", acquired)) if mask.any()}
    np.savez_compressed(output / "exposure.npz", exposure=exposure, acquired=acquired)

    training_config = dict(
        architecture="resnet18",
        num_classes=int(model.fc.out_features),
        precision="FP32",
        tf32=False,
        deterministic_algorithms=bool(torch.are_deterministic_algorithms_enabled()),
        cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        optimizer="SGD",
        rate=float(rate),
        momentum=0.9,
        weight_decay=0.0005,
        batch_size=int(BATCH),
        steps=int(step),
        milestones=[int(m) for m in milestones],
        schedule="constant",
        bn_running_stats_frozen=True,
        bn_affine_trainable=True,
        bn_buffers_unchanged=True,
        update_rows=int(len(x)),
        source_rows=int((~np.asarray(acquired, dtype=bool)).sum()),
        acquired_rows=int(np.asarray(acquired, dtype=bool).sum()),
        rho=float(rho),
        seed=int(seed),
        trial=int(trial),
        condition=condition,
    )
    init_param_sha256 = tensor_hash(torch.cat([p.flatten() for p in initial_parameters]))
    final_param_sha256 = tensor_hash(torch.cat([p.detach().flatten() for p in model.parameters()]))
    weights_sha256 = hashlib.sha256(
        weights.detach().cpu().contiguous().numpy().astype(np.float32).tobytes()
    ).hexdigest()
    acquired_sha256 = hashlib.sha256(np.asarray(acquired, dtype=np.bool_).tobytes()).hexdigest()
    batch_order_sha256 = batch_hash.hexdigest()
    augmentation_sha256 = augmentation_hash.hexdigest()
    commit_sha = git_commit_sha()

    ckpt_name = f"final_model_step_{step:04}.pt"
    ckpt_path = output / ckpt_name
    tmp_ckpt_path = output / f".{ckpt_name}.tmp"
    final_cpu_state = ({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
                       if save_final_checkpoint else None)
    ckpt_payload = dict(
        format_version=1,
        model_state_dict=final_cpu_state,
        step=int(step),
        seed=int(seed),
        trial=int(trial),
        condition=condition,
        rate=float(rate),
        rho=float(rho),
        git_commit=commit_sha,
        training_config=training_config,
        preprocessing=dict(PREPROCESSING_CONFIG),
        initial_parameter_sha256=init_param_sha256,
        final_parameter_sha256=final_param_sha256,
        weights_sha256=weights_sha256,
        acquired_sha256=acquired_sha256,
        batch_order_sha256=batch_order_sha256,
        augmentation_sha256=augmentation_sha256,
        extra_metadata=dict(extra_complete or {}),
    )
    if extra_checkpoint_meta:
        ckpt_payload["provenance"] = dict(extra_checkpoint_meta)
    if save_final_checkpoint:
        torch.save(ckpt_payload, tmp_ckpt_path)
        tmp_ckpt_path.replace(ckpt_path)
        ckpt_sha256 = sha256(ckpt_path)
        ckpt_bytes = int(ckpt_path.stat().st_size)
    else:
        ckpt_name, ckpt_sha256, ckpt_bytes = None, None, None

    complete_payload = dict(
        steps=step,
        rate=rate,
        condition=condition,
        update_rows=len(x),
        passes=float(exposure.sum() / len(x)),
        exposure=exposure_summary(),
        full_update=dict(weight_diagnostics(final, acquired), **groups, top1_share=float(top.sum() / final.sum())),
        initial_parameter_sha256=init_param_sha256,
        final_parameter_sha256=final_param_sha256,
        final_checkpoint=ckpt_name,
        final_checkpoint_sha256=ckpt_sha256,
        final_checkpoint_bytes=ckpt_bytes,
        seed=int(seed),
        git_commit=commit_sha,
        training_config=training_config,
        preprocessing=dict(PREPROCESSING_CONFIG),
        weights_sha256=weights_sha256,
        acquired_sha256=acquired_sha256,
        batch_order_sha256=batch_order_sha256,
        augmentation_sha256=augmentation_sha256,
    )
    if extra_checkpoint_meta:
        complete_payload["provenance"] = dict(extra_checkpoint_meta)
    if extra_complete:
        complete_payload.update(extra_complete)
    if before_complete is not None:
        complete_payload.update(before_complete(model, output) or {})
    write_json_atomic(output / "complete.json", complete_payload)
    return model


def _load_pool_ids(condition, source_manifest_path, update_manifest_path):
    key = f"{condition}_pool"
    with np.load(update_manifest_path) as manifest:
        if key in manifest.files:
            pool_ids = manifest[key]
        elif condition == "input_rho_1.0" and "input_rho_1_pool" in manifest.files:
            pool_ids = manifest["input_rho_1_pool"]
        elif condition == "input_rho_0.0" and "input_rho_0_pool" in manifest.files:
            pool_ids = manifest["input_rho_0_pool"]
        elif condition == "input_rho_1" and "input_rho_1.0_pool" in manifest.files:
            pool_ids = manifest["input_rho_1.0_pool"]
        else:
            pool_ids = None
        if "seen_evaluation" in manifest.files and "unseen_evaluation" in manifest.files:
            evaluation = {group: manifest[f"{group}_evaluation"] for group in ("seen", "unseen")}
        else:
            evaluation = {group: manifest[f"target_development_{group}"] for group in ("seen", "unseen")}
    if pool_ids is None:
        with np.load(source_manifest_path) as manifest:
            alt_key = f"{condition}_target_pool"
            if alt_key in manifest.files:
                pool_ids = manifest[alt_key]
            elif condition.startswith("input_rho_"):
                suffix = condition.split('_')[-1]
                if suffix == "1.0":
                    suffix = "1"
                elif suffix == "0.0":
                    suffix = "0"
                rho_key = f"rho_{suffix}_target_pool"
                if rho_key in manifest.files:
                    pool_ids = manifest[rho_key]
                elif f"rho_{condition.split('_')[-1]}_target_pool" in manifest.files:
                    pool_ids = manifest[f"rho_{condition.split('_')[-1]}_target_pool"]
            if pool_ids is None:
                raise KeyError(f"pool for {condition!r} not found in update or source manifest")
    return pool_ids, evaluation


def _target_score_description(condition):
    if condition.startswith("input_rho_"):
        return "(1 - rho) * seen accuracy + rho * unseen accuracy; never the pooled accuracy"
    if condition in ("input_class_dependent", "input_matched_uniform"):
        return "equal mean over classes of (1 - share_c) * seen_c + share_c * unseen_c (R13)"
    if condition.startswith("label_"):
        return "sum_c prior_c * seen_recall_c on balanced seen evaluation (R13)"
    if condition in ("posterior_swap", "posterior_control"):
        return "seen evaluation accuracy against condition's target label rule, with affected/unaffected split (R13)"
    raise ValueError(f"unknown condition {condition!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_parquet", type=Path)
    parser.add_argument("source_manifest", type=Path)
    parser.add_argument("update_manifest", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rho", choices=["0", "0.6", "1"], default="1")
    parser.add_argument("--condition", choices=CONDITIONS_ALL, default=None,
                        help="Drift condition (defaults to input_rho_<rho> when omitted)")
    parser.add_argument("--budgets", nargs="+", type=int, default=[25, 250])
    parser.add_argument("--rates", nargs="+", type=float, default=[.0003, .001, .003])
    parser.add_argument("--steps", nargs="+", type=int, default=[32, 128, 512])
    parser.add_argument("--arms", nargs="+", choices=ARMS_ALL, default=["equal", "mis"])
    parser.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    parser.add_argument("--regimes", nargs="+", choices=REGIMES, default=["source_plus_acquired"],
                        help="RQ1 update regimes: source + acquired labels, or acquired labels only")
    parser.add_argument("--resume", action="store_true",
                        help="Skip trajectories that already have complete.json or failure.json")
    parser.add_argument("--skip-acquired-only-mis", action="store_true",
                        help="Skip duplicate MIS/IW arms in acquired-only regime since all weights equal 1.0")
    args = parser.parse_args()
    condition = f"input_rho_{args.rho}" if args.condition is None else args.condition
    rho_value = float(condition.split("_")[-1]) if condition.startswith("input_rho_") else 0.0
    if min(args.budgets) <= 0 or min(args.steps) <= 0 or not all(np.isfinite(args.rates)) or min(args.rates) <= 0:
        parser.error("positive finite rates, budgets and steps required")
    torch.set_num_threads(1)
    # The CUDA replay check found nondeterminism with the same seed.
    # Fail on unsupported nondeterministic operations instead of silently unpairing arms.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=(args.device == "mps"))
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    stop_file = Path.home() / "al_runs/STOP"
    if stop_file.exists():
        raise RuntimeError("Owner compute STOP file is present")
    config_dir = args.checkpoint.parents[1]
    config = json.loads((config_dir / "config.json").read_text())
    if sha256(args.train_parquet) != config["train_parquet_sha256"]:
        raise ValueError("training parquet does not match checkpoint")
    with np.load(args.source_manifest) as manifest:
        source_ids, source_val = manifest["source_train"], manifest["source_validation"]
    with np.load(config_dir / "development_ids.npz") as manifest:
        if not np.array_equal(source_ids, manifest["source"]):
            raise ValueError("source checkpoint IDs differ")
    pool_ids, evaluation = _load_pool_ids(condition, args.source_manifest, args.update_manifest)
    roles = [source_ids, source_val, pool_ids, *evaluation.values()]
    joined = np.concatenate(roles)
    if len(np.unique(joined)) != len(joined) or joined.min() < 0 or joined.max() >= 50000:
        raise ValueError("duplicated, overlapping or non-training IDs")
    if max(args.budgets) > len(pool_ids):
        raise ValueError("budget exceeds the development pool")
    args.output.mkdir(parents=True, exist_ok=args.resume)
    trial = int(config["trial"])
    order = np.random.default_rng(trial + 84000).permutation(pool_ids)
    # Freeze IDs before loading the label column.
    np.savez_compressed(args.output / "ids.npz", source=source_ids, pool=pool_ids,
                        acquired_order=order, **evaluation)
    feature_ids = np.unique(np.r_[source_ids, pool_ids])
    features = extract_features(args.train_parquet, feature_ids, args.checkpoint, args.device)
    source, pool = (np.searchsorted(feature_ids, rows) for rows in (source_ids, pool_ids))
    metadata = dict(trial=trial, rho=args.rho, condition=condition, budgets=args.budgets, rates=args.rates,
        steps=args.steps, arms=args.arms, regimes=args.regimes, checkpoint_sha256=sha256(args.checkpoint),
        parquet_sha256=config["train_parquet_sha256"], source_manifest_sha256=sha256(args.source_manifest),
        update_manifest_sha256=sha256(args.update_manifest), runner_sha256=sha256(Path(__file__)),
        weights_sha256=sha256(Path("src/weights.py")), loss_sha256=sha256(Path("src/train.py")),
        preprocessing_sha256=sha256(Path("scripts/cifar_source_validation/validate_source.py")),
        precision="FP32", tf32=False, device=args.device, torch=torch.__version__,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"],
        batch=BATCH, momentum=.9, weight_decay=.0005, schedule="constant", batchnorm="frozen buffers; trainable affine",
        feature_sha256=hashlib.sha256(features.tobytes()).hexdigest(),
        development_evaluation_labels={group: len(ids) for group, ids in evaluation.items()},
        target_score=_target_score_description(condition))
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # Compute cross-fitted densities/ratios BEFORE instantiating LabelOracle.
    raw512 = (raw512_crossfit_logs(features, source, pool)
              if {"mis_raw512", "mis_split_raw512"} & set(args.arms) else None)
    direct = (direct_logistic_crossfit_logs(features, source, pool)
              if {"mis_direct", "mis_split_direct"} & set(args.arms) else None)
    # Labels only through the oracle, after the acquisition order and weights inputs are fixed.
    purchased_ids = order[:max(args.budgets)]
    oracle = LabelOracle(args.train_parquet, "coarse_label", pool_ids, max(args.budgets),
                         source_ids, np.r_[tuple(evaluation.values())],
                         posterior_swap=(condition == "posterior_swap"))
    released = {"source": (source_ids, oracle.release(source_ids, "source")),
                "purchased": (purchased_ids, oracle.release(purchased_ids, "purchased"))}
    for group, ids in evaluation.items():
        released[group] = (ids, oracle.release(ids, "development evaluation"))
    swapped_seen_mask = (oracle.is_posterior_swapped(evaluation["seen"], "development evaluation")
                         if condition in ("posterior_swap", "posterior_control") else None)
    (args.output / "label_access.json").write_text(json.dumps(oracle.counts(), indent=2) + "\n")
    classes = np.unique(released["source"][1])
    needed = np.unique(np.r_[tuple(ids for ids, _ in released.values())])
    labels = np.empty(len(needed), dtype=classes.dtype)
    for ids, values in released.values():
        labels[np.searchsorted(needed, ids)] = values
    if not np.isin(labels, classes).all():
        raise ValueError("development labels outside source task")
    table = pq.read_table(args.train_parquet, columns=["img"])
    pixels = []
    for cell in table["img"].take(needed).to_pylist():
        with Image.open(io.BytesIO(cell["bytes"])) as image:
            pixels.append(np.asarray(image.convert("RGB")))
    images = torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).contiguous().float()/255
    labels = torch.tensor(np.searchsorted(classes, labels), dtype=torch.long)
    eval_x = {group: images[np.searchsorted(needed, ids)] for group, ids in evaluation.items()}
    eval_y = {group: labels[np.searchsorted(needed, ids)] for group, ids in evaluation.items()}
    initial = load_checkpoint(args.checkpoint, args.device)
    for budget in args.budgets:
        selected_ids = order[:budget]
        selected = np.searchsorted(feature_ids, selected_ids)
        weights, densities, density_report = make_weights(features, source, pool, selected, raw512, direct)
        update_ids = np.r_[source_ids, selected_ids]
        acquired = np.arange(len(update_ids)) >= len(source_ids)
        folder = args.output / f"acquired_{budget:04}"
        folder.mkdir(exist_ok=args.resume)
        ledger = [dict(image_id=int(image_id), group="acquired" if acquired[i] else "source",
            **{name: float(values[i]) for name, values in densities.items()},
            **{arm:float(values[i]) for arm, values in weights.items()}) for i, image_id in enumerate(update_ids)]
        write_csv(folder / "weight_ledger.csv", ledger)
        (folder / "density.json").write_text(json.dumps(density_report, indent=2))
        runs = {}
        if "source_plus_acquired" in args.regimes:
            runs["source_plus_acquired"] = (update_ids, acquired, weights)
        if "acquired_only" in args.regimes:
            # No source rows enter the loss. Each arm's formula is evaluated with n_S = 0 (beta = 1).
            only = acquired_only_weights(densities["log_source"][acquired], densities["log_pool"][acquired])
            if raw512 is not None:
                raw = acquired_only_weights(densities["log_source_raw512"][acquired],
                                            densities["log_pool_raw512"][acquired])
                only.update(mis_raw512=raw["mis"], mis_split_raw512=raw["mis_split"])
            if direct is not None:
                dir_only = acquired_only_weights(densities["log_source_direct"][acquired],
                                                 densities["log_pool_direct"][acquired])
                only.update(mis_direct=dir_only["mis"], mis_split_direct=dir_only["mis_split"])
            write_csv(folder / "weight_ledger_acquired_only.csv",
                      [dict(image_id=int(image_id), group="acquired", **{arm: float(values[i]) for arm, values
                                                                        in only.items()})
                       for i, image_id in enumerate(selected_ids)])
            runs["acquired_only"] = (selected_ids, np.ones(len(selected_ids), dtype=bool), only)
        selected_labels = labels[np.searchsorted(needed, selected_ids)].numpy()
        extra_complete = dict(
            acquired_class_counts=[int((selected_labels == c).sum()) for c in range(len(classes))],
            acquired_class_coverage=int(len(np.unique(selected_labels))),
        )
        if condition in ("posterior_swap", "posterior_control"):
            extra_complete["changed_acquired_count"] = int(
                oracle.is_posterior_swapped(selected_ids, "purchased").sum()
            )
        for regime, (row_ids, is_acquired, regime_weights) in runs.items():
            positions = np.searchsorted(needed, row_ids)
            for arm in args.arms:
                if regime == "acquired_only" and arm != "equal" and args.skip_acquired_only_mis:
                    continue
                for rate in args.rates:
                    output = folder / regime / f"{arm}_lr_{rate:g}"
                    if args.resume and ((output / "complete.json").exists() or (output / "failure.json").exists()):
                        print(f"SKIP (already finished) {output}", flush=True)
                        continue
                    try:
                        ckpt_provenance = dict(
                            source_checkpoint_path=str(args.checkpoint),
                            source_checkpoint_sha256=metadata["checkpoint_sha256"],
                            train_parquet_sha256=metadata["parquet_sha256"],
                            source_manifest_sha256=metadata["source_manifest_sha256"],
                            update_manifest_sha256=metadata["update_manifest_sha256"],
                            feature_sha256=metadata["feature_sha256"],
                            runner_sha256=metadata["runner_sha256"],
                            device=args.device,
                            budget=int(budget),
                            regime=regime,
                            arm=arm,
                            selected_ids_sha256=hashlib.sha256(
                                np.asarray(selected_ids, dtype=np.int64).tobytes()
                            ).hexdigest(),
                        )
                        trajectory(initial, images[positions], labels[positions], is_acquired,
                                   regime_weights[arm], eval_x, eval_y, args.device, output, rate=rate,
                                   milestones=args.steps, seed=trial + 95000, rho=rho_value,
                                   stop_file=stop_file, condition=condition, trial=trial,
                                   swapped_seen_mask=swapped_seen_mask, extra_complete=extra_complete,
                                   extra_checkpoint_meta=ckpt_provenance)
                    except StopRequested:
                        import shutil
                        shutil.rmtree(output, ignore_errors=True)
                        raise
                    except Exception as error:
                        output.mkdir(parents=True, exist_ok=True)
                        (output / "failure.json").write_text(json.dumps(dict(error=str(error)), indent=2))
                        print(f"FAILED {output}: {error}", flush=True)


if __name__ == "__main__":
    main()
