"""ResNet-18 source training, feature/logit extraction, and deterministic weighted SGD updates."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import platform
import signal
import socket
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from src.data import (
    BATCH,
    PREPROCESSING_CONFIG,
    git_commit_sha,
    image_batch,
    load_images,
    sha256,
    write_json_atomic,
)
from src.evaluate import r13_metrics_from_logits
from src.weights import full_weight_diagnostics, weight_diagnostics

EPOCH_CAP = 200
DECAY_EPOCHS = 30
PATIENCE = 10
SOURCE_LR = 0.003
MIN_RATE = 0.00003

FROZEN_LR = 0.0003
MILESTONES = (64, 128, 256, 512)
INFERENCE_GUARD_TOLERANCE = 1e-3


class StopRequested(RuntimeError):
    """Raised when cooperative STOP signal or stop file triggers before an optimizer step."""


class InferenceGuardError(RuntimeError):
    """Test-inventory inference disagreed with `evaluate()` on held-out dev images."""


class _StopFlag:
    requested: bool = False


_STOP_FLAG = _StopFlag()


def install_stop_signal_handlers() -> None:
    """Convert SIGTERM/SIGINT into cooperative `StopRequested` checks before optimizer steps."""

    def _request_stop(_signum: int, _frame: object) -> None:
        _STOP_FLAG.requested = True

    signal.signal(signal.SIGTERM, _request_stop)
    signal.signal(signal.SIGINT, _request_stop)


def stop_requested(stop_file: Path | None) -> bool:
    return _STOP_FLAG.requested or (stop_file is not None and Path(stop_file).exists())


def resolve_device(requested: str = "auto") -> str:
    """Resolve `auto` to `cuda`, `mps`, or `cpu`."""
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def configure_determinism(device: str) -> None:
    """Enforce deterministic FP32 execution across CUDA, MPS, and CPU."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=(device == "mps"))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def device_identity(device: str) -> dict[str, Any]:
    """Capture host, PyTorch, and accelerator metadata recorded with each experiment package."""
    info: dict[str, Any] = {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "device": device,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if device == "cuda":
        info.update(
            gpu_name=torch.cuda.get_device_name(0),
            cudnn=torch.backends.cudnn.version(),
            cuda=torch.version.cuda,
        )
        try:
            query = (
                subprocess.run(
                    ["nvidia-smi", "--query-gpu=index,uuid,name", "--format=csv,noheader"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                .stdout.strip()
                .splitlines()
            )
            visible = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",")[0].strip()
            rows = [[c.strip() for c in line.split(",")] for line in query]
            match = [r for r in rows if visible in (r[0], r[1])] if visible else rows[:1]
            if match:
                info.update(gpu_index=match[0][0], gpu_uuid=match[0][1])
        except OSError:
            pass
    return info


def _tensor_hash(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def load_checkpoint(path: Path | str, device: str | torch.device) -> torch.nn.Module:
    """Load a ResNet-18 checkpoint (raw `state_dict` or structured bundle) onto `device`."""
    state = torch.load(path, weights_only=True, map_location="cpu")
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model = resnet18(weights=None, num_classes=state["fc.weight"].shape[0])
    model.load_state_dict(state)
    return model.to(device)


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    device: str | torch.device,
    *,
    logits_path: Path | None = None,
) -> tuple[float, float]:
    """Evaluate `model` in eval mode using unaugmented 112x112 ImageNet preprocessing."""
    model.eval()
    loss, hits = 0.0, 0
    logits = []
    for images, labels in zip(x.split(BATCH), y.split(BATCH), strict=True):
        scores = model(image_batch(images).to(device))
        labels_dev = labels.to(device)
        loss += F.cross_entropy(scores, labels_dev, reduction="sum").item()
        hits += int((scores.argmax(1) == labels_dev).sum().item())
        if logits_path is not None:
            logits.append(scores.cpu().numpy())
    if logits_path is not None:
        np.savez_compressed(logits_path, logits=np.concatenate(logits), labels=y.numpy())
    return loss / len(y), hits / len(y)


@torch.no_grad()
def forward_logits(model: torch.nn.Module, images: torch.Tensor, device: str | torch.device) -> tuple[np.ndarray, str]:
    """Run forward-only inference returning `(float32 logits, sha256)` without reading labels."""
    model.eval()
    chunks = []
    for start in range(0, len(images), BATCH):
        batch = image_batch(images[start : start + BATCH]).to(device)
        chunks.append(model(batch).detach().cpu().numpy().astype(np.float32))
    logits = np.concatenate(chunks, axis=0)
    return logits, hashlib.sha256(logits.tobytes()).hexdigest()


@torch.inference_mode()
def extract_features(
    parquet_path: Path | str,
    ids: np.ndarray,
    checkpoint: Path | str,
    device: str | torch.device,
) -> np.ndarray:
    """Extract 512-D penultimate ResNet-18 features in eval mode for `ids`."""
    if torch.device(device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model = load_checkpoint(checkpoint, "cpu")
    model.fc = torch.nn.Identity()  # type: ignore[assignment]
    model.to(device).eval()
    features = []
    for start in range(0, len(ids), BATCH):
        inputs = load_images(parquet_path, ids[start : start + BATCH])
        features.append(model(image_batch(inputs).to(device)).cpu().numpy())
    result = np.concatenate(features).astype(np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError("nonfinite source features")
    return result


def get_probabilities(features: np.ndarray, checkpoint_path: Path | str) -> np.ndarray:
    """Compute unscaled softmax probabilities from frozen 512-D features and checkpoint head."""
    state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    fc_w = state["fc.weight"].numpy().astype(np.float64)
    fc_b = state["fc.bias"].numpy().astype(np.float64)
    logits = features.astype(np.float64) @ fc_w.T + fc_b
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def train_source_model(
    x: torch.Tensor,
    y: torch.Tensor,
    val_x: torch.Tensor,
    val_y: torch.Tensor,
    trial: int,
    device: str | torch.device,
    output: Path,
    rate: float = SOURCE_LR,
    *,
    decay_steps: int | None = None,
    stop_file: Path | None = None,
) -> tuple[torch.nn.Module, int, int]:
    """Train ImageNet-pretrained ResNet-18 on source data with cosine decay and validation early stopping."""
    torch.manual_seed(trial)
    generator = torch.Generator().manual_seed(trial)
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Linear(model.fc.in_features, int(y.unique().numel()))
    model.to(device)
    optimiser = torch.optim.SGD(model.parameters(), lr=rate, momentum=0.9, weight_decay=0.0005)
    steps_per_epoch = math.ceil(len(x) / BATCH)
    decay_steps = DECAY_EPOCHS * steps_per_epoch if decay_steps is None else decay_steps
    predictions = output / "source_validation_predictions"
    predictions.mkdir(parents=True, exist_ok=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=decay_steps, eta_min=MIN_RATE)

    best_loss, best_epoch = float("inf"), 0
    last_epoch = 0
    for epoch in range(1, EPOCH_CAP + 1):
        last_epoch = epoch
        model.train()
        total_loss = 0.0
        for ids in torch.randperm(len(x), generator=generator).split(BATCH):
            if stop_file is not None and stop_file.exists():
                raise RuntimeError("Owner compute STOP file is present")
            optimiser.zero_grad()
            scores = model(image_batch(x[ids], generator).to(device))
            loss = F.cross_entropy(scores, y[ids].to(device))
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
            loss.backward()
            optimiser.step()
            if scheduler.last_epoch < decay_steps:
                scheduler.step()
            total_loss += loss.item() * len(ids)

        val_loss, val_accuracy = evaluate(
            model, val_x, val_y, device, logits_path=predictions / f"epoch_{epoch:03}.npz"
        )
        if not math.isfinite(val_loss):
            raise RuntimeError(f"Non-finite validation loss at epoch {epoch}")
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            torch.save(model.state_dict(), output / "best.pt")
        row = {
            "epoch": epoch,
            "step": epoch * steps_per_epoch,
            "train_loss": total_loss / len(x),
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "best_epoch": best_epoch,
            "next_learning_rate": optimiser.param_groups[0]["lr"],
        }
        with (output / "curves.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(f"n={len(x)} epoch={epoch} val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4f}", flush=True)
        if epoch - best_epoch >= PATIENCE:
            break

    model.load_state_dict(torch.load(output / "best.pt", map_location=device, weights_only=True))
    return model, best_epoch, last_epoch


def weighted_cross_entropy(logits: torch.Tensor, labels: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Mean weighted cross-entropy over a minibatch (weights are mean-1 across the update set)."""
    if weights.ndim != 1 or weights.shape != labels.shape or not weights.numel():
        raise ValueError("one weight per labelled row is required")
    return (F.cross_entropy(logits, labels, reduction="none") * weights).mean()


def training_mode(model: torch.nn.Module) -> None:
    """Keep BN running statistics fixed at f_0 so trajectories remain comparable across batch compositions."""
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def paired_batches(rows: int, seed: int, steps: int = max(MILESTONES)) -> tuple[list[np.ndarray], str, str]:
    """Replay the CPU batch shuffle and augmentation RNG state hashes consumed by `trajectory`."""
    generator = torch.Generator().manual_seed(seed)
    order, augment = hashlib.sha256(), hashlib.sha256()
    batches: list[np.ndarray] = []
    while len(batches) < steps:
        for ids in torch.randperm(rows, generator=generator).split(BATCH):
            order.update(ids.numpy().tobytes())
            augment.update(generator.get_state().numpy().tobytes())
            torch.randint(0, 9, (len(ids), 2), generator=generator)
            torch.rand(len(ids), generator=generator)
            batches.append(ids.numpy())
            if len(batches) == steps:
                break
    return batches, order.hexdigest(), augment.hexdigest()


def _exposure_summary(exposure: np.ndarray, acquired: np.ndarray) -> dict[str, float | None]:
    summary: dict[str, float | None] = {}
    for name, mask in (("source", ~acquired), ("acquired", acquired)):
        for statistic in ("mean", "min", "max"):
            summary[f"{name}_exposure_{statistic}"] = (
                float(getattr(exposure[mask], statistic)()) if mask.any() else None
            )
    return summary


def _record_milestone_eval(
    *,
    model: torch.nn.Module,
    eval_x: Mapping[str, torch.Tensor],
    eval_y: Mapping[str, torch.Tensor],
    device: str | torch.device,
    output: Path,
    step: int,
    condition: str,
    trial: int,
    swapped_seen_mask: np.ndarray | None,
    initial_parameters: Sequence[torch.Tensor],
    bn_initial: Mapping[str, torch.Tensor],
    exposure: np.ndarray,
    acquired: np.ndarray,
    started: float,
    batch_order_sha256: str,
    augmentation_sha256: str,
) -> None:
    metrics: dict[str, Any] = {}
    saved_logits: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for group in ("seen", "unseen"):
        logits_file = output / f"{group}_step_{step:04}.npz"
        loss, accuracy = evaluate(model, eval_x[group], eval_y[group], device, logits_path=logits_file)
        metrics[f"{group}_loss"], metrics[f"{group}_accuracy"] = loss, accuracy
        with np.load(logits_file) as saved:
            saved_logits[group] = (saved["logits"], saved["labels"])
    metrics.update(
        r13_metrics_from_logits(
            saved_logits["seen"][0],
            saved_logits["seen"][1],
            saved_logits["unseen"][0],
            saved_logits["unseen"][1],
            condition=condition,
            trial=trial,
            swapped_seen_mask=swapped_seen_mask,
        )
    )
    displacement = (
        torch.stack([(p.detach() - old).square().sum() for p, old in zip(model.parameters(), initial_parameters, strict=True)])
        .sum()
        .sqrt()
    )
    for name, value in model.named_buffers():
        if not torch.equal(value, bn_initial[name]):
            raise RuntimeError(f"BatchNorm buffer changed: {name}")
    row = {
        "step": step,
        "condition": condition,
        **metrics,
        **_exposure_summary(exposure, acquired),
        "parameter_displacement": float(displacement),
        "elapsed_seconds": time.monotonic() - started,
        "batch_order_sha256": batch_order_sha256,
        "augmentation_sha256": augmentation_sha256,
        "bn_buffers_unchanged": True,
    }
    with (output / "evaluations.jsonl").open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
    print(
        f"{output.name} step={step} loss={metrics['target_loss']:.5f} accuracy={metrics['target_accuracy']:.3%}",
        flush=True,
    )


def trajectory(
    initial: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    acquired: np.ndarray,
    weights: np.ndarray | torch.Tensor,
    eval_x: Mapping[str, torch.Tensor],
    eval_y: Mapping[str, torch.Tensor],
    device: str | torch.device,
    output: Path,
    *,
    rate: float = FROZEN_LR,
    milestones: Sequence[int] = MILESTONES,
    seed: int,
    rho: float,
    stop_file: Path | None = None,
    condition: str | None = None,
    trial: int = 0,
    swapped_seen_mask: np.ndarray | None = None,
    extra_complete: Mapping[str, Any] | None = None,
    extra_checkpoint_meta: Mapping[str, Any] | None = None,
    before_complete: Callable[[torch.nn.Module, Path], Mapping[str, Any] | None] | None = None,
    save_final_checkpoint: bool = True,
) -> torch.nn.Module:
    """Deterministic FP32 weighted SGD update with frozen BN running statistics and milestone scoring."""
    if len(x) == 0 or len(x) != len(y) or len(x) != len(acquired) or len(x) != len(weights):
        raise ValueError("update rows, labels, group mask and weights must be nonempty and aligned")
    condition = f"input_rho_{rho:g}" if condition is None else condition
    output.mkdir(parents=True, exist_ok=False)
    exposure = np.zeros(len(x), dtype=np.int64)

    model = copy.deepcopy(initial)
    initial_parameters = [p.detach().clone() for p in model.parameters()]
    bn_initial = {name: value.detach().clone() for name, value in model.named_buffers()}
    optimiser = torch.optim.SGD(model.parameters(), lr=rate, momentum=0.9, weight_decay=0.0005)
    # Shuffle and augmentation RNG stays on CPU so minibatch composition matches across hardware arms.
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    weights_t = torch.as_tensor(weights, dtype=torch.float32)
    if not torch.isfinite(weights_t).all() or (weights_t < 0).any() or weights_t.sum() <= 0:
        raise ValueError("invalid full-update FP32 weights")
    batch_hash, augmentation_hash = hashlib.sha256(), hashlib.sha256()
    started = time.monotonic()

    _record_milestone_eval(
        model=model,
        eval_x=eval_x,
        eval_y=eval_y,
        device=device,
        output=output,
        step=0,
        condition=condition,
        trial=trial,
        swapped_seen_mask=swapped_seen_mask,
        initial_parameters=initial_parameters,
        bn_initial=bn_initial,
        exposure=exposure,
        acquired=acquired,
        started=started,
        batch_order_sha256=batch_hash.hexdigest(),
        augmentation_sha256=augmentation_hash.hexdigest(),
    )

    step = 0
    max_step = max(milestones)
    milestone_set = set(milestones)
    with (output / "steps.jsonl").open("w") as stream:
        while step < max_step:
            for ids in torch.randperm(len(x), generator=generator).split(BATCH):
                if stop_requested(stop_file):
                    raise StopRequested("Owner compute STOP requested")
                training_mode(model)
                batch_weights = weights_t[ids]
                if batch_weights.sum() <= 0:
                    raise RuntimeError("zero-total-weight batch; optimiser was not stepped")
                stats_step = weight_diagnostics(batch_weights.numpy(), acquired[ids.numpy()])
                batch_hash.update(ids.numpy().tobytes())
                augmentation_hash.update(generator.get_state().numpy().tobytes())
                inputs = image_batch(x[ids], generator).to(device)
                optimiser.zero_grad(set_to_none=True)
                loss = weighted_cross_entropy(model(inputs), y[ids].to(device), batch_weights.to(device))
                if not torch.isfinite(loss):
                    raise RuntimeError("nonfinite update loss")
                loss.backward()
                gradient_norm = (
                    torch.stack([p.grad.detach().square().sum() for p in model.parameters() if p.grad is not None])
                    .sum()
                    .sqrt()
                )
                if not torch.isfinite(gradient_norm):
                    raise RuntimeError("nonfinite update gradient")
                optimiser.step()
                exposure[ids.numpy()] += 1
                step += 1
                step_row = {
                    "step": step,
                    "rows": len(ids),
                    "acquired": int(acquired[ids.numpy()].sum()),
                    "weight_sum": float(batch_weights.sum()),
                    "loss": float(loss.detach()),
                    "gradient_norm": float(gradient_norm),
                    "ess": stats_step["ess"],
                    "ess_share": stats_step["ess_share"],
                    "acquired_share": stats_step["acquired_share"],
                }
                stream.write(json.dumps(step_row, allow_nan=False) + "\n")
                stream.flush()
                if step in milestone_set:
                    _record_milestone_eval(
                        model=model,
                        eval_x=eval_x,
                        eval_y=eval_y,
                        device=device,
                        output=output,
                        step=step,
                        condition=condition,
                        trial=trial,
                        swapped_seen_mask=swapped_seen_mask,
                        initial_parameters=initial_parameters,
                        bn_initial=bn_initial,
                        exposure=exposure,
                        acquired=acquired,
                        started=started,
                        batch_order_sha256=batch_hash.hexdigest(),
                        augmentation_sha256=augmentation_hash.hexdigest(),
                    )
                if step >= max_step:
                    break

    model.eval()
    final = weights_t.numpy().astype(np.float64)
    np.savez_compressed(output / "exposure.npz", exposure=exposure, acquired=acquired)

    acq_bool = np.asarray(acquired, dtype=bool)
    head = model.fc
    num_classes = head.out_features if isinstance(head, torch.nn.Linear) else int(y.max().item()) + 1
    training_config = {
        "architecture": "resnet18",
        "num_classes": num_classes,
        "precision": "FP32",
        "tf32": False,
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "optimizer": "SGD",
        "rate": float(rate),
        "momentum": 0.9,
        "weight_decay": 0.0005,
        "batch_size": BATCH,
        "steps": step,
        "milestones": [int(m) for m in milestones],
        "schedule": "constant",
        "bn_running_stats_frozen": True,
        "bn_affine_trainable": True,
        "bn_buffers_unchanged": True,
        "update_rows": len(x),
        "source_rows": int((~acq_bool).sum()),
        "acquired_rows": int(acq_bool.sum()),
        "rho": float(rho),
        "seed": int(seed),
        "trial": int(trial),
        "condition": condition,
    }
    init_param_sha256 = _tensor_hash(torch.cat([p.flatten() for p in initial_parameters]))
    final_param_sha256 = _tensor_hash(torch.cat([p.detach().flatten() for p in model.parameters()]))
    weights_sha256 = hashlib.sha256(
        weights_t.detach().cpu().contiguous().numpy().astype(np.float32).tobytes()
    ).hexdigest()
    acquired_sha256 = hashlib.sha256(np.asarray(acquired, dtype=np.bool_).tobytes()).hexdigest()
    batch_order_sha256 = batch_hash.hexdigest()
    augmentation_sha256 = augmentation_hash.hexdigest()
    commit_sha = git_commit_sha()

    ckpt_name: str | None = f"final_model_step_{step:04}.pt"
    ckpt_path = output / ckpt_name
    tmp_ckpt_path = output / f".{ckpt_name}.tmp"
    final_cpu_state = (
        {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()} if save_final_checkpoint else None
    )
    ckpt_payload: dict[str, Any] = {
        "format_version": 1,
        "model_state_dict": final_cpu_state,
        "step": step,
        "seed": int(seed),
        "trial": int(trial),
        "condition": condition,
        "rate": float(rate),
        "rho": float(rho),
        "git_commit": commit_sha,
        "training_config": training_config,
        "preprocessing": dict(PREPROCESSING_CONFIG),
        "initial_parameter_sha256": init_param_sha256,
        "final_parameter_sha256": final_param_sha256,
        "weights_sha256": weights_sha256,
        "acquired_sha256": acquired_sha256,
        "batch_order_sha256": batch_order_sha256,
        "augmentation_sha256": augmentation_sha256,
        "extra_metadata": dict(extra_complete or {}),
    }
    if extra_checkpoint_meta:
        ckpt_payload["provenance"] = dict(extra_checkpoint_meta)
    if save_final_checkpoint:
        torch.save(ckpt_payload, tmp_ckpt_path)
        tmp_ckpt_path.replace(ckpt_path)
        ckpt_sha256: str | None = sha256(ckpt_path)
        ckpt_bytes: int | None = int(ckpt_path.stat().st_size)
    else:
        ckpt_name, ckpt_sha256, ckpt_bytes = None, None, None

    complete_payload: dict[str, Any] = {
        "steps": step,
        "rate": rate,
        "condition": condition,
        "update_rows": len(x),
        "passes": float(exposure.sum() / len(x)),
        "exposure": _exposure_summary(exposure, acquired),
        "full_update": full_weight_diagnostics(final, acquired),
        "initial_parameter_sha256": init_param_sha256,
        "final_parameter_sha256": final_param_sha256,
        "final_checkpoint": ckpt_name,
        "final_checkpoint_sha256": ckpt_sha256,
        "final_checkpoint_bytes": ckpt_bytes,
        "seed": int(seed),
        "git_commit": commit_sha,
        "training_config": training_config,
        "preprocessing": dict(PREPROCESSING_CONFIG),
        "weights_sha256": weights_sha256,
        "acquired_sha256": acquired_sha256,
        "batch_order_sha256": batch_order_sha256,
        "augmentation_sha256": augmentation_sha256,
    }
    if extra_checkpoint_meta:
        complete_payload["provenance"] = dict(extra_checkpoint_meta)
    if extra_complete:
        complete_payload.update(extra_complete)
    if before_complete is not None:
        complete_payload.update(before_complete(model, output) or {})
    write_json_atomic(output / "complete.json", complete_payload)
    return model
