#!/usr/bin/env python3
"""Minimal reproducible comparison of the `save_blind_test_inventory_logits` bug.

Demonstrates without modifying any saved artifacts:
1. Passing raw 32x32 [0, 1] tensors directly to ResNet-18 (pre-fix bug) collapses
   accuracy on `Trial 76962` `rho_0_test` vs `validate_source.image_batch()`
   (112x112 bilinear resize + ImageNet normalization).
2. Existing preserved original confirmation trajectories (`results/confirmation/`)
   agree with `image_batch()` on `evaluations.jsonl` / `seen_step_0512.npz` while
   their `test_inventory_logits_step_0512.npz` suffers the raw-32x32 collapse.
"""

import io
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.cifar_data_design.generate import THESIS_CLASSES
from scripts.cifar_source_validation.validate_source import BATCH, image_batch
from scripts.cifar_source_validation.validate_weighted_update import load_checkpoint
from scripts.confirmation.run_unified_update import find_parquet
from scripts.confirmation.score_official_test import score_package_directory


def main() -> None:
    ckpt = ROOT / "results/cifar_source_validation/learning_rate/confirmation_split_03_76962/lr_0.003/source_2000/best.pt"
    split_manifest = ROOT / "results/cifar_data_design/thesis/trial_76962/split_ids.npz"
    train_parquet = find_parquet("train-00000-of-00001.parquet")
    test_parquet = find_parquet("test-00000-of-00001.parquet")

    manifest = np.load(split_manifest)
    rho0_ids = manifest["rho_0_test"]
    test_rows = rho0_ids - 50000
    tbl = pq.read_table(test_parquet, columns=["img", "coarse_label"])
    pixels = []
    for cell in tbl["img"].take(test_rows).to_pylist():
        with Image.open(io.BytesIO(cell["bytes"])) as img:
            pixels.append(np.asarray(img.convert("RGB")))
    x_raw = torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).contiguous().float() / 255.0
    classes = np.array(sorted(THESIS_CLASSES.keys()), dtype=np.int64)
    raw_labels = np.array(tbl["coarse_label"].take(test_rows).to_pylist(), dtype=np.int64)
    y_true = np.searchsorted(classes, raw_labels)

    device = torch.device("cpu")
    model = load_checkpoint(ckpt, device)
    model.eval()

    @torch.no_grad()
    def _predict(use_image_batch: bool) -> np.ndarray:
        preds = []
        for s in range(0, len(x_raw), BATCH):
            b = x_raw[s : s + BATCH]
            xb = image_batch(b).to(device) if use_image_batch else b.to(device)
            preds.append(model(xb).argmax(dim=1).cpu().numpy())
        return np.concatenate(preds)

    pred_bug = _predict(False)
    pred_fix = _predict(True)
    print("=== Minimal Check 1: Trial 76962 source_2000/best.pt on CIFAR-100 test rho_0_test (1,000 rows) ===")
    print(f"WITHOUT image_batch() [raw 32x32]: acc = {(pred_bug == y_true).mean() * 100:.2f}%, pred_counts = {np.bincount(pred_bug, minlength=5).tolist()}")
    print(f"WITH    image_batch() [112x112 norm]: acc = {(pred_fix == y_true).mean() * 100:.2f}%, pred_counts = {np.bincount(pred_fix, minlength=5).tolist()}")

    pkg_s1 = ROOT / "results/confirmation/stage_1/trial_76962_input_rho_0"
    if pkg_s1.exists():
        rows = score_package_directory(pkg_s1, train_parquet, test_parquet, split_manifest, target_conditions=["input_rho_0"])
        r0 = next(r for r in rows if r["method"] == "random" and r["budget"] == 25 and r["regime"] == "source_plus_acquired" and r["arm"] == "equal")
        ev_file = pkg_s1 / "random/acquired_0025/source_plus_acquired/equal_lr_0.0003/evaluations.jsonl"
        ev = [json.loads(l) for l in ev_file.read_text().splitlines() if l.strip()][-1]
        print("\n=== Minimal Check 2: Preserved Mac Stage 1 (76962, rho=0, random, B=25, SPA equal) ===")
        print(f"Valid held-out evaluations.jsonl: target_acc = {ev['target_accuracy']*100:.2f}%, seen_acc = {ev['seen_accuracy']*100:.2f}%")
        print(f"Invalid saved test_inventory_logits_step_0512.npz: test_acc = {r0['target_accuracy']*100:.2f}%, sha = {r0['logits_sha256'][:12]}")


if __name__ == "__main__":
    main()
