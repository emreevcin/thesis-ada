"""Compare fitted-row and independent-probe MIS on CIFAR development features."""

import argparse
import hashlib
import io
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from sklearn.decomposition import PCA
from torchvision.models import resnet18

from scripts.cifar_source_validation.validate_source import BATCH, image_batch
from scripts.importance_weighting.check_density_null import diagnostics, fitted_log_density


def sha256(path):
    p = Path(path)
    with p.open("rb") as stream:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(stream, "sha256").hexdigest()
        h = hashlib.sha256()
        while True:
            chunk = stream.read(65536)
            if not chunk:
                break
            h.update(chunk)
        return h.hexdigest()


@torch.inference_mode()
def extract_features(data, ids, checkpoint, device):
    if torch.device(device).type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    table = pq.read_table(data, columns=["img"])
    if ids.min() < 0 or ids.max() >= len(table):
        raise ValueError("image ID outside the verified training parquet")
    model = resnet18(weights=None)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model.fc = torch.nn.Linear(model.fc.in_features, state["fc.weight"].shape[0])
    model.load_state_dict(state)
    model.fc = torch.nn.Identity()
    model.to(device).eval()
    features = []
    for start in range(0, len(ids), BATCH):
        images = []
        for row in table["img"].take(ids[start : start + BATCH]).to_pylist():
            with Image.open(io.BytesIO(row["bytes"])) as image:
                images.append(np.asarray(image.convert("RGB")))
        inputs = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float() / 255
        features.append(model(image_batch(inputs).to(device)).cpu().numpy())
    result = np.concatenate(features).astype(np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError("nonfinite source features")
    return result


def compare(features, source, pools, acquired_count, repeat_count):
    rng = np.random.default_rng(8462)
    source_count = 800
    acquired_mask = np.arange(source_count + acquired_count) >= source_count
    fit_count = 2 * source_count
    scores = defaultdict(list)
    for repeat in range(repeat_count):
        source_order = rng.permutation(source)
        source_fit = source_order[:source_count]
        source_probe = source_order[source_count:fit_count]
        null_acquired = source_order[fit_count : fit_count + 2 * acquired_count]
        if len(null_acquired) != 2 * acquired_count:
            raise ValueError("source inventory cannot supply the disjoint null cohorts")
        cohorts = {"same_source": null_acquired}
        cohorts.update({
            name: rng.permutation(pool)[: 2 * acquired_count] for name, pool in pools.items()
        })
        pca = PCA(n_components=32, svd_solver="randomized", random_state=repeat)
        pca.fit(features[source_fit])
        reduced = pca.transform(features)
        for dimension in (8, 16, 32, features.shape[1]):
            matrix = features if dimension == features.shape[1] else reduced[:, :dimension]
            for name, cohort in cohorts.items():
                acquired_fit, acquired_probe = np.split(cohort, 2)
                for evaluation, source_ids, acquired_ids in (
                    ("fit", source_fit, acquired_fit),
                    ("probe", source_probe, acquired_probe),
                ):
                    rows = matrix[np.concatenate((source_ids, acquired_ids))]
                    stat = diagnostics(
                        fitted_log_density(rows, matrix[source_fit]),
                        fitted_log_density(rows, matrix[acquired_fit]),
                        acquired_mask,
                    )
                    scores[name, dimension, evaluation].append(
                        (stat["acquired_share"], stat["ess_share"])
                    )
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_parquet", type=Path)
    parser.add_argument("source_manifest", type=Path)
    parser.add_argument("update_development_manifest", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = parser.parse_args()
    config_dir = args.checkpoint.parents[1]
    config = json.loads((config_dir / "config.json").read_text())
    if sha256(args.train_parquet) != config["train_parquet_sha256"]:
        raise ValueError("training parquet does not match the source checkpoint")
    with np.load(args.source_manifest) as manifest:
        source_ids = manifest["source_train"]
    with np.load(config_dir / "development_ids.npz") as manifest:
        if not np.array_equal(source_ids, manifest["source"]):
            raise ValueError("source manifest does not match the source checkpoint")
    with np.load(args.update_development_manifest) as manifest:
        pools = {
            name: manifest[f"input_rho_{name}_pool"] for name in ("0", "0.6", "1")
        }
        evaluation = np.r_[manifest["seen_evaluation"], manifest["unseen_evaluation"]]
    for pool in pools.values():
        if len(np.unique(pool)) != len(pool) or np.intersect1d(pool, np.r_[source_ids, evaluation]).size:
            raise ValueError("pool IDs are duplicated or overlap the source or development evaluation")
    ids = np.unique(np.concatenate((source_ids, *pools.values())))
    features = extract_features(args.train_parquet, ids, args.checkpoint, args.device)
    source = np.searchsorted(ids, source_ids)
    pool_rows = {name: np.searchsorted(ids, pool) for name, pool in pools.items()}
    print(f"Trial {config['trial']}, {len(ids)} unique feature rows, device {args.device}")
    print(f"Checkpoint SHA256 {sha256(args.checkpoint)}")
    print(f"Source manifest SHA256 {sha256(args.source_manifest)}")
    print(f"Update development manifest SHA256 {sha256(args.update_development_manifest)}")
    print("| Condition | Acquired | Dimension | Rows | Acquired share | ESS share |")
    print("|---|---:|---:|---|---:|---:|")
    for acquired_count in (25, 125):
        results = compare(features, source, pool_rows, acquired_count, repeat_count=10)
        for (name, dimension, evaluation), values in sorted(results.items()):
            share, ess = (100 * median(column) for column in zip(*values))
            print(f"| {name} | {acquired_count} | {dimension} | {evaluation} | {share:.2f}% | {ess:.2f}% |")


if __name__ == "__main__":
    main()
