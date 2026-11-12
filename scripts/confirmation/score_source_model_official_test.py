#!/usr/bin/env python3
"""No-update reference: score the source-trained model f0 on the official test set.

For each confirmation seed and source-exposure level, f0 predicts the test inventory with the same
`image_batch` preprocessing as the updated models (inputs only), and the frozen scorer function
`score_test_logits_for_condition` turns the logits into the score of every condition evaluated for that
level: all conditions at k = 0, `input_rho_1` at k = 10 and 20.

Checks before any label is read:
- the checkpoint SHA-256 equals the one recorded in the package metadata of that seed and level;
- f0's logits on the held-out seen diagnostic images reproduce the step-0 logits saved by the update
  run (`seen_step_0000.npz`) within `--guard-tolerance`.

Usage:
  python scripts/confirmation/score_source_model_official_test.py --output-dir results/confirmation_repaired_scoring/source_model
"""
import argparse, hashlib, io, json, sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.cifar_source_validation.validate_weighted_update import CONDITIONS_ALL, load_checkpoint  # noqa: E402
from scripts.confirmation.run_unified_update import _forward_image_batch_logits  # noqa: E402
from scripts.confirmation.score_official_test import score_test_logits_for_condition  # noqa: E402
from scripts.importance_weighting.check_gmm_stability import write_csv  # noqa: E402

SEEDS = [76960, 76961, 76962, 76963, 76964]
LEVELS = {0: "thesis", 10: "limited_k10", 20: "limited_k20"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def images(parquet, rows):
    table = pq.read_table(parquet, columns=["img"])
    pixels = []
    for cell in table["img"].take(rows).to_pylist():
        with Image.open(io.BytesIO(cell["bytes"])) as img:
            pixels.append(np.asarray(img.convert("RGB")))
    return torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).contiguous().float() / 255.0


def package(mirror, seed, level):
    """One finished package of this seed and level (for its recorded checkpoint hash and step-0 logits)."""
    pattern = (f"*/stage_1/trial_{seed}_input_rho_1.0" if level == 0
               else f"*/source_exposure/trial_{seed}_limited_k{level}_input_rho_1")
    found = sorted(mirror.glob(pattern))
    assert found, pattern
    return found[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--guard-tolerance", type=float, default=1e-3)
    args = parser.parse_args()
    data = ROOT / "results/rental_bundle/stage/data"
    train_parquet, test_parquet = data / "train-00000-of-00001.parquet", data / "test-00000-of-00001.parquet"
    mirror = ROOT / "results/confirmation_repaired_mirror"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1 (label-blind): logits of f0 on the test inventory, with the two checks.
    runs = []
    for seed in SEEDS:
        index = SEEDS.index(seed) + 1
        for level, variant in LEVELS.items():
            sub = "" if level == 0 else f"limited_k{level}/"
            checkpoint = (ROOT / "results/cifar_source_validation/learning_rate" / sub
                          / f"confirmation_split_{index:02}_{seed}/lr_0.003/source_2000/best.pt")
            manifest_path = ROOT / f"results/cifar_data_design/{variant}/trial_{seed}/split_ids.npz"
            pkg = package(mirror, seed, level)
            meta = json.loads((pkg / "metadata.json").read_text())
            digest = sha256(checkpoint)
            assert digest == meta["checkpoint_sha256"], (seed, level, "checkpoint differs from the update runs")
            assert sha256(manifest_path) == meta["source_manifest_sha256"], (seed, level, "manifest")
            with np.load(manifest_path) as z:
                manifest = {k: z[k] for k in z.files}
            model = load_checkpoint(checkpoint, args.device)

            step0 = sorted(pkg.rglob("seen_step_0000.npz"))[0]
            with np.load(step0) as z:
                saved_logits = z["logits"]
            guard_ids = manifest["target_development_seen"]
            guard_logits, _ = _forward_image_batch_logits(model, images(train_parquet, guard_ids), args.device)
            assert guard_logits.shape == saved_logits.shape, (seed, level, guard_logits.shape, saved_logits.shape)
            guard = float(np.abs(guard_logits - saved_logits).max())
            assert guard <= args.guard_tolerance, (seed, level, guard)

            test_ids = manifest["test_inventory"]
            assert test_ids.min() >= 50000
            logits, logits_sha = _forward_image_batch_logits(model, images(test_parquet, test_ids - 50000), args.device)
            out = args.output_dir / f"f0_{seed}_k{level}_test_inventory_logits.npz"
            np.savez_compressed(out, image_ids=np.asarray(test_ids, dtype=np.int64), logits=logits)
            runs.append(dict(seed=seed, level=level, manifest=manifest, logits=logits, test_ids=test_ids,
                             record=dict(trial=seed, exposure_k=level, checkpoint_sha256=digest,
                                         logits_sha256=logits_sha, step0_guard_max_abs_diff=guard,
                                         device=args.device, torch=torch.__version__)))
            print(f"seed {seed} k={level}: guard {guard:.2e}, logits {logits_sha[:12]}", flush=True)

    # Phase 2: labels are read only here, by the frozen scorer function.
    t_train = pq.read_table(train_parquet, columns=["coarse_label", "fine_label"])
    t_test = pq.read_table(test_parquet, columns=["coarse_label", "fine_label"])
    coarse = np.concatenate([t_train["coarse_label"].to_numpy(), t_test["coarse_label"].to_numpy()])
    fine = np.concatenate([t_train["fine_label"].to_numpy(), t_test["fine_label"].to_numpy()])
    rows = []
    for run in runs:
        conditions = list(CONDITIONS_ALL) if run["level"] == 0 else ["input_rho_1"]
        for condition in conditions:
            scored = score_test_logits_for_condition(run["test_ids"], run["logits"], run["manifest"], coarse, fine,
                                                     condition, run["seed"])
            rows.append(dict(run["record"], evaluated_condition=condition, n_test=scored["n_test"],
                             target_accuracy=scored["target_accuracy"], target_loss=scored["target_loss"],
                             macro_class_recall=scored["macro_class_recall"],
                             seen_accuracy=scored.get("seen_accuracy"), unseen_accuracy=scored.get("unseen_accuracy"),
                             changed_class_recall=scored.get("changed_class_recall"),
                             affected_accuracy=scored.get("affected_accuracy"),
                             unaffected_accuracy=scored.get("unaffected_accuracy")))
    write_csv(args.output_dir / "source_model_official_test.csv", rows)
    print(f"wrote {len(rows)} rows")


if __name__ == "__main__":
    main()
