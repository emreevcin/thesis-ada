"""Nested source-size comparison with fixed validation and target evaluation.

This writes a separate development audit. It never replaces the frozen splits.
Additional source labels come from seen-type development-pool rows. The
validation audit and reduced common pool are excluded from every source size.
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image

from scripts.cifar_source_validation.validate_source import train, evaluate
from scripts.importance_weighting.check_cifar_density import sha256


def capacity_roles(fine, source, validation, pool, evaluation, seed):
    """Keep base source, validation and evaluation IDs; add 24/100 per seen type."""
    rng = np.random.default_rng(seed + 170000)
    added, audit, remainder = [], [], []
    for subtype in np.unique(fine[source]):
        candidates = rng.permutation(pool[fine[pool] == subtype])
        if len(candidates) < 200:
            raise ValueError("expected 200 available pool rows per seen fine type")
        added.append(candidates[:100])
        audit.extend(candidates[100:120])
        remainder.extend(candidates[120:])
    added = np.stack(added)
    roles = dict(source_2000=source, source_2240=np.r_[source, added[:, :24].ravel()],
                 source_3000=np.r_[source, added.ravel()], validation=validation,
                 validation_audit=np.array(audit), common_seen_pool=np.array(remainder), **evaluation)
    exclusive = np.concatenate([roles["source_3000"], validation, roles["validation_audit"],
                                roles["common_seen_pool"], *evaluation.values()])
    if len(exclusive) != len(np.unique(exclusive)) or exclusive.min() < 0 or exclusive.max() >= 50000:
        raise ValueError("source capacity roles overlap or include official-test IDs")
    return roles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_parquet", type=Path)
    parser.add_argument("source_manifest", type=Path)
    parser.add_argument("update_manifest", type=Path)
    parser.add_argument("checkpoint_config", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sizes", type=int, nargs="+", default=[2000, 2240, 3000])
    args = parser.parse_args()
    if not set(args.sizes) <= {2000, 2240, 3000}:
        parser.error("this matched capacity check supports 2000, 2240, 3000")
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    stop = Path.home() / "al_runs/STOP"
    if stop.exists():
        raise RuntimeError("Owner STOP file present")
    config = json.loads(args.checkpoint_config.read_text())
    if sha256(args.train_parquet) != config["train_parquet_sha256"]:
        raise ValueError("parquet does not match frozen source configuration")
    table = pq.read_table(args.train_parquet, columns=["fine_label", "coarse_label", "img"])
    fine, coarse = (table[k].to_numpy() for k in ("fine_label", "coarse_label"))
    with np.load(args.source_manifest) as manifest:
        source, validation = manifest["source_train"], manifest["source_validation"]
    with np.load(args.update_manifest) as manifest:
        pool = manifest["input_rho_0_pool"]
        evaluation = {k:manifest[k] for k in ("seen_evaluation", "unseen_evaluation")}
    roles = capacity_roles(fine, source, validation, pool, evaluation, config["trial"])
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "capacity_ids.npz", **roles)
    metadata = dict(trial=config["trial"], sizes=args.sizes, source_validation=300, validation_audit=200,
        target_seen_evaluation=500, target_unseen_evaluation=500, common_seen_development_pool=800,
        checkpoint_config_sha256=sha256(args.checkpoint_config), train_parquet_sha256=config["train_parquet_sha256"],
        source_manifest_sha256=sha256(args.source_manifest), update_manifest_sha256=sha256(args.update_manifest),
        runner_sha256=sha256(Path(__file__)), training_sha256=sha256(Path("scripts/cifar_source_validation/validate_source.py")),
        device="cuda", precision="FP32", tf32=False, torch=torch.__version__, lr=.003,
        batch=128, momentum=.9, weight_decay=.0005, decay_steps=480, min_lr=.00003,
        patience_epochs=10, epoch_cap=200, criterion="original 300-row validation loss",
        validation_audit_used_for_stopping=False, initialisation="ImageNet V1; matched torch seed")
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    needed = np.unique(np.r_[roles["source_3000"], validation, roles["validation_audit"], *evaluation.values()])
    pixels = []
    for cell in table["img"].take(needed).to_pylist():
        with Image.open(io.BytesIO(cell["bytes"])) as image:
            pixels.append(np.asarray(image.convert("RGB")))
    images = torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).contiguous().float()/255
    labels = torch.tensor(np.searchsorted(np.unique(coarse[source]), coarse[needed]), dtype=torch.long)

    def group(name):
        ids = np.searchsorted(needed, roles[name])
        return images[ids], labels[ids]

    for size in args.sizes:
        if stop.exists():
            raise RuntimeError("Owner STOP file present")
        output = args.output / f"source_{size}"
        output.mkdir()
        model, best, final = train(*group(f"source_{size}"), *group("validation"), config["trial"],
                                   torch.device("cuda"), output, .003, decay_steps=480,
                                   audit=group("validation_audit"), stop_file=stop)
        result = dict(source_train=size, selected_epoch=best, stop_epoch=final)
        for name in ("validation", "validation_audit", "seen_evaluation", "unseen_evaluation"):
            loss, accuracy = evaluate(model, *group(name), "cuda", logits_path=output / f"{name}.npz")
            result.update({f"{name}_loss":loss, f"{name}_accuracy":accuracy})
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
