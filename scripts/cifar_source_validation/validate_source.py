"""Validate a CIFAR source CNN on official training images only."""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


EPOCH_CAP = 200
DECAY_EPOCHS = 30
PATIENCE = 10
BATCH = 128
RATE = .003
MIN_RATE = .00003
SIZE = 112


def image_batch(x, generator=None):
    if generator is not None:
        padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(0, 9, (len(x), 2), generator=generator)
        axis = torch.arange(32)
        rows = offsets[:, 0, None, None] + axis[None, :, None]
        cols = offsets[:, 1, None, None] + axis[None, None, :]
        x = padded.permute(0, 2, 3, 1)[torch.arange(len(x))[:, None, None], rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous()
        flip = torch.rand(len(x), generator=generator) < .5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
    x = F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
    return (x - x.new_tensor([.485, .456, .406])[None, :, None, None]) / (
        x.new_tensor([.229, .224, .225])[None, :, None, None]
    )


@torch.inference_mode()
def evaluate(model, x, y, device, *, logits_path=None):
    model.eval()
    loss, hits = 0., 0
    logits = []
    for images, labels in zip(x.split(BATCH), y.split(BATCH)):
        scores = model(image_batch(images).to(device))
        labels = labels.to(device)
        loss += F.cross_entropy(scores, labels, reduction="sum").item()
        hits += int((scores.argmax(1) == labels).sum().item())
        if logits_path is not None:
            logits.append(scores.cpu().numpy())
    if logits_path is not None:
        np.savez_compressed(logits_path, logits=np.concatenate(logits), labels=y.numpy())
    return loss / len(y), hits / len(y)


def train(x, y, val_x, val_y, trial, device, output, rate, *, decay_steps=None, audit=None, stop_file=None):
    torch.manual_seed(trial)
    generator = torch.Generator().manual_seed(trial)
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Linear(model.fc.in_features, int(y.unique().numel()))
    model.to(device)
    optimiser = torch.optim.SGD(model.parameters(), lr=rate, momentum=.9, weight_decay=.0005)
    steps_per_epoch = math.ceil(len(x) / BATCH)
    decay_steps = DECAY_EPOCHS * steps_per_epoch if decay_steps is None else decay_steps
    predictions = output / "source_validation_predictions"
    predictions.mkdir()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=decay_steps, eta_min=MIN_RATE
    )
    best_loss, best_epoch = float("inf"), 0
    for epoch in range(1, EPOCH_CAP + 1):
        model.train()
        total_loss = 0.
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
        if audit is not None:
            audit_x, audit_y = audit
            audit_predictions = output / "validation_audit_predictions"
            audit_predictions.mkdir(exist_ok=True)
            evaluate(model, audit_x, audit_y, device,
                     logits_path=audit_predictions / f"epoch_{epoch:03}.npz")
        if not math.isfinite(val_loss):
            raise RuntimeError(f"Non-finite validation loss at epoch {epoch}")
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            torch.save(model.state_dict(), output / "best.pt")
        row = dict(epoch=epoch, step=epoch * steps_per_epoch, train_loss=total_loss / len(x), val_loss=val_loss,
                   val_accuracy=val_accuracy, best_epoch=best_epoch,
                   next_learning_rate=optimiser.param_groups[0]["lr"])
        with (output / "curves.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(f"n={len(x)} epoch={epoch} val_loss={val_loss:.4f} val_accuracy={val_accuracy:.4f}", flush=True)
        if epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(torch.load(output / "best.pt", map_location=device, weights_only=True))
    return model, best_epoch, epoch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_parquet", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--trial", type=int, required=True)
    parser.add_argument("--lr", type=float, default=RATE)
    args = parser.parse_args()
    if not math.isfinite(args.lr) or args.lr < MIN_RATE:
        parser.error("--lr must be finite and at least the schedule floor")
    if not torch.backends.mps.is_available():
        raise RuntimeError("This comparison requires Mac MPS")
    device = torch.device("mps")
    table = pq.read_table(args.train_parquet, columns=["coarse_label", "img"])
    coarse = table["coarse_label"].to_numpy()
    with np.load(args.manifest) as manifest:
        train_ids = manifest["source_train"]
        val = manifest["source_validation"]
        target = manifest["development_unseen_evaluation"]
        seen_target = manifest["development_seen_evaluation"]
    used_ids = np.r_[train_ids, val, target, seen_target]
    if (len(np.unique(used_ids)) != len(used_ids)
            or used_ids.min() < 0 or used_ids.max() >= len(coarse)):
        raise ValueError("Invalid or overlapping development IDs")
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "development_ids.npz", source=train_ids, val=val,
                        target=target, target_seen=seen_target)
    with args.train_parquet.open("rb") as stream:
        train_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    config = dict(trial=args.trial, train_parquet_sha256=train_hash, device=str(device),
                  precision="FP32", torch=torch.__version__, image_size=SIZE, lr=args.lr,
                  batch=BATCH, momentum=.9, weight_decay=.0005, schedule="cosine",
                  epoch_cap=EPOCH_CAP, decay_epochs=DECAY_EPOCHS, min_lr=MIN_RATE,
                  patience=PATIENCE, criterion="source validation loss",
                  initial_weights="ResNet18 ImageNet V1")
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    labels = np.searchsorted(np.unique(coarse[train_ids]), coarse)
    used = np.unique(np.r_[train_ids, val, target, seen_target])
    images = []
    for cell in table["img"].take(used).to_pylist():
        with Image.open(io.BytesIO(cell["bytes"])) as image:
            images.append(np.asarray(image.convert("RGB")))
    x = torch.tensor(np.stack(images)).permute(0, 3, 1, 2).contiguous().float() / 255
    y = torch.tensor(labels[used], dtype=torch.long)
    val_pos, target_pos = (np.searchsorted(used, ids) for ids in (val, target))
    pos = np.searchsorted(used, train_ids)
    output = args.output / f"source_{len(train_ids)}"
    output.mkdir()
    model, best_epoch, stop_epoch = train(x[pos], y[pos], x[val_pos], y[val_pos], args.trial, device, output, args.lr)
    val_loss, val_accuracy = evaluate(model, x[val_pos], y[val_pos], device)
    target_loss, target_accuracy = evaluate(model, x[target_pos], y[target_pos], device)
    result = dict(source_train=len(train_ids), source_validation=len(val), target_development=len(target),
                  best_epoch=best_epoch, stop_epoch=stop_epoch, val_loss=val_loss,
                  val_accuracy=val_accuracy, target_loss=target_loss, target_accuracy=target_accuracy)
    if len(seen_target):
        seen_pos = np.searchsorted(used, seen_target)
        seen_loss, seen_accuracy = evaluate(model, x[seen_pos], y[seen_pos], device)
        result.update(target_seen_development=len(seen_target), target_seen_loss=seen_loss,
                      target_seen_accuracy=seen_accuracy)
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
