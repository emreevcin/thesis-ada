"""Matched development-only CNN updates; see weighted_update_protocol.md."""

import argparse
import copy
import hashlib
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from sklearn.decomposition import PCA
from torchvision.models import resnet18

from scripts.cifar_source_validation.validate_source import BATCH, evaluate, image_batch
from scripts.importance_weighting.check_cifar_density import extract_features, sha256
from scripts.importance_weighting.check_gmm_stability import fit, write_csv
from src.data import LabelOracle
from src.train import weighted_cross_entropy
from src.weights import (acquired_only_weights, mis_weights, mis_split_weights, source_iw_weights,
                         weight_diagnostics)

REGIMES = ("source_plus_acquired", "acquired_only")


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def load_checkpoint(path, device):
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = resnet18(weights=None, num_classes=state["fc.weight"].shape[0])
    model.load_state_dict(state)
    return model.to(device)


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


def make_weights(features, source, pool, selected, raw512_scores=None):
    """No labels. Primary density (D-11): source-only PCA to 8 dimensions, one diagonal Gaussian each
    for p_S (source training rows) and p_T (whole unlabelled pool), fitted on all rows.

    IW: p_T / p_S on source rows, 1 on acquired rows.
    MIS: p_T / ((1 - beta) p_S + beta p_T) on all rows, beta = acquired / all update rows.
    MIS split: MIS group totals, constant within each group.
    If raw512_scores (from raw512_crossfit_logs) is given, also return mis_raw512 and
    mis_split_raw512 from the cross-fitted raw-512 Ledoit-Wolf densities.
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
    density = dict(primary="PCA 8, one diagonal Gaussian, reg_covar 0.01, fitted on all rows",
                   variant="raw 512, Ledoit-Wolf, 5-fold cross-fitted" if raw512_scores is not None else None,
                   source_fit_rows=len(source), pool_fit_rows=len(pool),
                   pool_fit_ll=float(models["pool"].score(reduced[pool])),
                   source_fit_ll=float(models["source"].score(reduced[source])))
    return weights, logs, density


def training_mode(model):
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def trajectory(initial, x, y, acquired, weights, eval_x, eval_y, device, output,
               *, rate, milestones, seed, rho, stop_file):
    """Paired draws; fail before stepping on zero weights or nonfinite gradients.

    Every batch of the shuffled update rows is used, including a final batch shorter than BATCH;
    with fewer rows than BATCH each optimiser step is one full pass. exposure[i] counts the optimiser
    steps whose loss included row i; it is reported per group at each evaluation and saved.
    """
    if len(x) == 0 or len(x) != len(y) or len(x) != len(acquired) or len(x) != len(weights):
        raise ValueError("update rows, labels, group mask and weights must be nonempty and aligned")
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
        for group in ("seen", "unseen"):
            loss, accuracy = evaluate(model, eval_x[group], eval_y[group], device,
                                      logits_path=output / f"{group}_step_{step:04}.npz")
            metrics[f"{group}_loss"], metrics[f"{group}_accuracy"] = loss, accuracy
        metrics["target_loss"] = (1-rho)*metrics["seen_loss"] + rho*metrics["unseen_loss"]
        metrics["target_accuracy"] = (1-rho)*metrics["seen_accuracy"] + rho*metrics["unseen_accuracy"]
        displacement = torch.stack([(p.detach()-old).square().sum()
                                    for p, old in zip(model.parameters(), initial_parameters)]).sum().sqrt()
        for name, value in model.named_buffers():
            if not torch.equal(value, bn_initial[name]):
                raise RuntimeError(f"BatchNorm buffer changed: {name}")
        row = dict(step=step, **metrics, **exposure_summary(), parameter_displacement=float(displacement),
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
                if stop_file.exists():
                    raise RuntimeError("Owner compute STOP file is present")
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
    final = weights.numpy().astype(np.float64)
    top = np.sort(final)[-max(1, len(final) // 100):]
    groups = {f"{name}_ess_share": float(final[mask].sum() ** 2 / (final[mask] ** 2).sum() / mask.sum())
              for name, mask in (("source", ~acquired), ("acquired", acquired)) if mask.any()}
    np.savez_compressed(output / "exposure.npz", exposure=exposure, acquired=acquired)
    (output / "complete.json").write_text(json.dumps(dict(steps=step, rate=rate, update_rows=len(x),
        passes=float(exposure.sum() / len(x)), exposure=exposure_summary(),
        full_update=dict(weight_diagnostics(final, acquired), **groups, top1_share=float(top.sum() / final.sum())),
        initial_parameter_sha256=tensor_hash(torch.cat([p.flatten() for p in initial_parameters]))), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_parquet", type=Path)
    parser.add_argument("source_manifest", type=Path)
    parser.add_argument("update_manifest", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rho", choices=["0", "0.6", "1"], default="1")
    parser.add_argument("--budgets", nargs="+", type=int, default=[25, 250])
    parser.add_argument("--rates", nargs="+", type=float, default=[.0003, .001, .003])
    parser.add_argument("--steps", nargs="+", type=int, default=[32, 128, 512])
    parser.add_argument("--arms", nargs="+", choices=["equal", "iw", "mis", "mis_split", "mis_raw512", "mis_split_raw512"],
                        default=["equal", "mis"])
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--regimes", nargs="+", choices=REGIMES, default=["source_plus_acquired"],
                        help="RQ1 update regimes: source + acquired labels, or acquired labels only")
    args = parser.parse_args()
    if min(args.budgets) <= 0 or min(args.steps) <= 0 or not all(np.isfinite(args.rates)) or min(args.rates) <= 0:
        parser.error("positive finite rates, budgets and steps required")
    torch.set_num_threads(1)
    # The CUDA replay check found nondeterminism with the same seed.
    # Fail on unsupported nondeterministic operations instead of silently unpairing arms.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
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
    with np.load(args.update_manifest) as manifest:
        pool_ids = manifest[f"input_rho_{args.rho}_pool"]
        evaluation = {group: manifest[f"{group}_evaluation"] for group in ("seen", "unseen")}
    roles = [source_ids, source_val, pool_ids, *evaluation.values()]
    joined = np.concatenate(roles)
    if len(np.unique(joined)) != len(joined) or joined.min() < 0 or joined.max() >= 50000:
        raise ValueError("duplicated, overlapping or non-training IDs")
    if max(args.budgets) > len(pool_ids):
        raise ValueError("budget exceeds the development pool")
    args.output.mkdir(parents=True, exist_ok=False)
    trial = int(config["trial"])
    order = np.random.default_rng(trial + 84000).permutation(pool_ids)
    # Freeze IDs before loading the label column.
    np.savez_compressed(args.output / "ids.npz", source=source_ids, pool=pool_ids,
                        acquired_order=order, **evaluation)
    feature_ids = np.unique(np.r_[source_ids, pool_ids])
    features = extract_features(args.train_parquet, feature_ids, args.checkpoint, args.device)
    source, pool = (np.searchsorted(feature_ids, rows) for rows in (source_ids, pool_ids))
    metadata = dict(trial=trial, rho=args.rho, budgets=args.budgets, rates=args.rates, steps=args.steps,
        arms=args.arms, regimes=args.regimes, checkpoint_sha256=sha256(args.checkpoint), parquet_sha256=config["train_parquet_sha256"],
        source_manifest_sha256=sha256(args.source_manifest), update_manifest_sha256=sha256(args.update_manifest),
        runner_sha256=sha256(Path(__file__)), weights_sha256=sha256(Path("src/weights.py")),
        loss_sha256=sha256(Path("src/train.py")), preprocessing_sha256=sha256(Path("scripts/cifar_source_validation/validate_source.py")),
        precision="FP32", tf32=False, device=args.device, torch=torch.__version__,
        deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
        cudnn_benchmark=torch.backends.cudnn.benchmark,
        cublas_workspace_config=os.environ["CUBLAS_WORKSPACE_CONFIG"],
        batch=BATCH, momentum=.9, weight_decay=.0005, schedule="constant", batchnorm="frozen buffers; trainable affine",
        feature_sha256=hashlib.sha256(features.tobytes()).hexdigest(),
        development_evaluation_labels={group: len(ids) for group, ids in evaluation.items()},
        target_score="(1 - rho) * seen accuracy + rho * unseen accuracy; never the pooled accuracy")
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # Labels only through the oracle, after the acquisition order and weights inputs are fixed.
    purchased_ids = order[:max(args.budgets)]
    oracle = LabelOracle(args.train_parquet, "coarse_label", pool_ids, max(args.budgets),
                         source_ids, np.r_[tuple(evaluation.values())])
    released = {"source": (source_ids, oracle.release(source_ids, "source")),
                "purchased": (purchased_ids, oracle.release(purchased_ids, "purchased"))}
    for group, ids in evaluation.items():
        released[group] = (ids, oracle.release(ids, "development evaluation"))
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
    raw512 = (raw512_crossfit_logs(features, source, pool)
              if {"mis_raw512", "mis_split_raw512"} & set(args.arms) else None)
    for budget in args.budgets:
        selected_ids = order[:budget]
        selected = np.searchsorted(feature_ids, selected_ids)
        weights, densities, density_report = make_weights(features, source, pool, selected, raw512)
        update_ids = np.r_[source_ids, selected_ids]
        acquired = np.arange(len(update_ids)) >= len(source_ids)
        folder = args.output / f"acquired_{budget:04}"
        folder.mkdir()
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
            write_csv(folder / "weight_ledger_acquired_only.csv",
                      [dict(image_id=int(image_id), group="acquired", **{arm: float(values[i]) for arm, values
                                                                        in only.items()})
                       for i, image_id in enumerate(selected_ids)])
            runs["acquired_only"] = (selected_ids, np.ones(len(selected_ids), dtype=bool), only)
        for regime, (row_ids, is_acquired, regime_weights) in runs.items():
            positions = np.searchsorted(needed, row_ids)
            for arm in args.arms:
                for rate in args.rates:
                    output = folder / regime / f"{arm}_lr_{rate:g}"
                    try:
                        trajectory(initial, images[positions], labels[positions], is_acquired,
                                   regime_weights[arm], eval_x, eval_y, args.device, output, rate=rate,
                                   milestones=args.steps, seed=trial + 95000, rho=float(args.rho),
                                   stop_file=stop_file)
                    except Exception as error:
                        output.mkdir(parents=True, exist_ok=True)
                        (output / "failure.json").write_text(json.dumps(dict(error=str(error)), indent=2))
                        if stop_file.exists():
                            raise
                        print(f"FAILED {output}: {error}", flush=True)


if __name__ == "__main__":
    main()
