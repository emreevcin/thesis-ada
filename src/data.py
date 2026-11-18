"""Dataset constants, manifest resolution, image preprocessing, and label-isolation oracle."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]

# CIFAR-100 parquets stack 50,000 official training rows before 10,000 official test rows.
TRAIN_SPLIT_SIZE = 50_000
TEST_SPLIT_SIZE = 10_000

THESIS_CLASSES = {1: "Fish", 2: "Flowers", 6: "Furniture", 7: "Insects", 15: "Reptiles"}
CLASSES = np.asarray(sorted(THESIS_CLASSES.keys()), dtype=np.int64)
THESIS_TEST_PER_CLASS = {0.0: 200, 0.6: 500, 1.0: 300}
SHIFT_LEVELS = (0.0, 0.6, 1.0)
HETEROGENEOUS_SHARES = (0.0, 0.4, 0.7, 0.9, 1.0)

SPA = "source_plus_acquired"
AO = "acquired_only"
REGIMES = (SPA, AO)

CONDITIONS_ALL = (
    "input_rho_0",
    "input_rho_0.6",
    "input_rho_1",
    "input_matched_uniform",
    "input_class_dependent",
    "label_rare_2",
    "label_rare_2_control",
    "label_rare_5",
    "label_rare_5_control",
    "label_rare_10",
    "label_rare_10_control",
    "label_common_2",
    "label_common_2_control",
    "label_common_5",
    "label_common_5_control",
    "label_common_10",
    "label_common_10_control",
    "posterior_control",
    "posterior_swap",
)

# These controls share identical inputs and training trajectories with another condition and differ only at test scoring.
STRUCTURAL_TRAINING_EQUIVALENTS = {
    "input_matched_uniform": "input_rho_0.6",
    "posterior_control": "input_rho_0",
}
EVALUATED_FROM = STRUCTURAL_TRAINING_EQUIVALENTS

POOL_SIZE = {
    "input_rho_0": 2500,
    "input_rho_0.6": 2500,
    "input_rho_1": 2500,
    "input_class_dependent": 2500,
    "label_rare_2": 2250,
    "label_rare_5": 2100,
    "label_rare_10": 2050,
    "label_common_2": 1500,
    "label_common_5": 900,
    "label_common_10": 700,
    "posterior_swap": 2500,
}
for _base_name in (
    "label_rare_2",
    "label_rare_5",
    "label_rare_10",
    "label_common_2",
    "label_common_5",
    "label_common_10",
):
    POOL_SIZE[f"{_base_name}_control"] = POOL_SIZE[_base_name]

SIZE = 112
BATCH = 128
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

ROLES = ("source", "purchased", "development evaluation")

DEFAULT_PARQUET_SEARCH = (
    ROOT / "data",
    Path.home() / ".cache/huggingface/datasets",
)


def canonical_condition(name: str) -> str:
    """Normalize runner condition spelling (`input_rho_1.0` -> `input_rho_1`)."""
    if name.startswith("input_rho_"):
        value = float(name.rsplit("_", 1)[1])
        return f"input_rho_{value:g}"
    return name


def evaluated_conditions(trained_condition: str) -> set[str]:
    """Return the trained condition (plus canonical form) and any structurally equivalent evaluations."""
    canonical = canonical_condition(trained_condition)
    names = {trained_condition, canonical}
    names.update(cond for cond, source in EVALUATED_FROM.items() if source == canonical)
    return names


def find_parquet(name: str, data_dir: Path | None = None) -> Path:
    """Locate a CIFAR-100 parquet file under `data_dir`, `data/`, or the HuggingFace cache."""
    if data_dir is not None:
        direct = Path(data_dir) / name
        if direct.is_file():
            return direct
    for base in DEFAULT_PARQUET_SEARCH:
        candidate = base / name
        if candidate.is_file():
            return candidate
        if base.is_dir():
            matches = [p for p in base.rglob(name) if "cifar100" in str(p).lower()]
            if matches:
                return matches[0]
    raise FileNotFoundError(f"Could not locate {name} under {data_dir or ROOT / 'data'}")


def sha256(path: Path | str) -> str:
    """Return the hex SHA-256 digest of a file."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def selected_ids_hash(ids: Sequence[int] | np.ndarray) -> str:
    """Return the deterministic int64 byte-order SHA-256 of an ordered ID sequence."""
    return hashlib.sha256(np.asarray(ids, dtype=np.int64).tobytes()).hexdigest()


def resolve_repo_path(path: Path | str, root: Path = ROOT) -> Path:
    """Resolve a recorded path (including remote or pre-reorg historical paths) within `root`."""
    candidate = Path(path)
    if candidate.exists():
        return candidate
    if not candidate.is_absolute() and (root / candidate).exists():
        return root / candidate
    if "results" in candidate.parts:
        rel = candidate.parts[candidate.parts.index("results") :]
        mapped = root.joinpath(*rel)
        if mapped.exists():
            return mapped
        # Immutable metadata inside saved run packages records pre-reorganization checkpoint/split paths.
        rel_str = Path(*rel).as_posix()
        match_ckpt = re.search(
            r"^results/cifar_source_validation/learning_rate/(?:(limited_k\d+)/)?confirmation_split_\d+_(\d+)/lr_[^/]+/source_\d+/(.+)$",
            rel_str,
        )
        if match_ckpt:
            variant = match_ckpt.group(1).replace("limited_", "") if match_ckpt.group(1) else "k0"
            legacy = root / "results/source_models" / variant / f"trial_{match_ckpt.group(2)}" / match_ckpt.group(3)
            if legacy.exists():
                return legacy
        if rel_str.startswith("results/confirmation_repaired_scoring/core/source_exposure/"):
            tail = rel_str.removeprefix("results/confirmation_repaired_scoring/core/source_exposure/")
            tail = re.sub(r"^trial_(\d+)_limited_(k\d+)_", r"trial_\1_\2_", tail)
            legacy = root / "results/core/exposure" / tail
            if legacy.exists():
                return legacy
        for old_prefix, new_prefix in (
            ("results/cifar_data_design/thesis/", "results/splits/k0/"),
            ("results/cifar_data_design/limited_k10/", "results/splits/k10/"),
            ("results/cifar_data_design/limited_k20/", "results/splits/k20/"),
            ("results/confirmation_repaired_scoring/core/stage_1/", "results/core/stage1/"),
            ("results/confirmation_repaired_scoring/core/stage_2/", "results/core/stage2/"),
            ("results/confirmation_repaired_scoring/label_shift/stage_2/", "results/core/label_shift/"),
        ):
            if rel_str.startswith(old_prefix):
                legacy = root / (new_prefix + rel_str[len(old_prefix) :])
                if legacy.exists():
                    return legacy
    return candidate if candidate.is_absolute() else root / candidate


def trial_paths(
    trial: int,
    variant: str = "k0",
    *,
    root: Path = ROOT,
    checkpoints_root: Path | None = None,
) -> tuple[Path, Path, Path]:
    """Return `(source_manifest, update_manifest, checkpoint_path)` for a seed and exposure variant."""
    norm_variant = {"thesis": "k0", "limited_k10": "k10", "limited_k20": "k20"}.get(variant, variant)
    split_dir = root / "results/splits" / norm_variant / f"trial_{trial}"
    ckpt_base = checkpoints_root or (root / "results/source_models")
    checkpoint = ckpt_base / norm_variant / f"trial_{trial}" / "best.pt"
    return split_dir / "split_ids.npz", split_dir / "update_development_main_pool_ids.npz", checkpoint


def read_json_dict(path: Path | str) -> dict[str, Any]:
    """Load a JSON object from `path`, raising TypeError if the root is not a mapping."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        raise TypeError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def read_json_list(path: Path | str) -> list[dict[str, Any]]:
    """Load a JSON array of objects from `path`."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data, list):
        raise TypeError(f"Expected JSON list in {path}, got {type(data).__name__}")
    return data


def write_json_atomic(path: Path, payload: object) -> None:
    """Write JSON via a sibling temp file so concurrent readers never observe truncated files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Write uniform or partial mappings to CSV, preserving first-seen column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def git_commit_sha(repo_root: Path | None = None) -> str | None:
    """Return HEAD commit SHA inside a git checkout, or None outside one."""
    root = repo_root or ROOT
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        sha = proc.stdout.strip()
        return sha if proc.returncode == 0 and sha else None
    except OSError:
        return None


def load_parquet_labels(train_parquet: Path | str, test_parquet: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Load concatenated `(coarse_label, fine_label)` arrays aligned with `[0, 60000)` image IDs."""
    t_train = pq.read_table(train_parquet, columns=["coarse_label", "fine_label"])
    t_test = pq.read_table(test_parquet, columns=["coarse_label", "fine_label"])
    coarse = np.concatenate([t_train["coarse_label"].to_numpy(), t_test["coarse_label"].to_numpy()])
    fine = np.concatenate([t_train["fine_label"].to_numpy(), t_test["fine_label"].to_numpy()])
    return coarse, fine


def load_images(parquet_path: Path | str, row_ids: np.ndarray) -> torch.Tensor:
    """Decode `row_ids` from a CIFAR-100 parquet into float32 NCHW tensors scaled to `[0, 1]`."""
    table = pq.read_table(parquet_path, columns=["img"])
    ids = np.asarray(row_ids, dtype=np.int64)
    if len(ids) == 0:
        return torch.empty((0, 3, 32, 32), dtype=torch.float32)
    if ids.min() < 0 or ids.max() >= len(table):
        raise ValueError(f"row_ids out of bounds for {parquet_path} (len={len(table)})")
    pixels = []
    for cell in table["img"].take(ids).to_pylist():
        with Image.open(io.BytesIO(cell["bytes"])) as img:
            pixels.append(np.asarray(img.convert("RGB")))
    return torch.from_numpy(np.stack(pixels)).permute(0, 3, 1, 2).contiguous().float() / 255.0


def image_batch(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Resize `[N, 3, 32, 32]` images to 112x112 with ImageNet normalization (and train crop/flip if seeded)."""
    if generator is not None:
        padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
        offsets = torch.randint(0, 9, (len(x), 2), generator=generator)
        axis = torch.arange(32)
        rows = offsets[:, 0, None, None] + axis[None, :, None]
        cols = offsets[:, 1, None, None] + axis[None, None, :]
        x = padded.permute(0, 2, 3, 1)[torch.arange(len(x))[:, None, None], rows, cols]
        x = x.permute(0, 3, 1, 2).contiguous()
        flip = torch.rand(len(x), generator=generator) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(3), x)
    x = F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=False)
    mean = x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (x - mean) / std


def load_pool_ids(
    condition: str,
    source_manifest_path: Path | str,
    update_manifest_path: Path | str,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Load `(pool_ids, evaluation_dict)` for `condition` from split and update manifests."""
    norm = canonical_condition(condition)
    candidates = tuple(dict.fromkeys((f"{condition}_pool", f"{norm}_pool")))
    pool_ids: np.ndarray | None = None

    with np.load(update_manifest_path) as manifest:
        for key in candidates:
            if key in manifest.files:
                pool_ids = manifest[key]
                break
        if "seen_evaluation" in manifest.files and "unseen_evaluation" in manifest.files:
            evaluation = {group: manifest[f"{group}_evaluation"] for group in ("seen", "unseen")}
        else:
            evaluation = {group: manifest[f"target_development_{group}"] for group in ("seen", "unseen")}

    if pool_ids is None:
        with np.load(source_manifest_path) as manifest:
            src_candidates: list[str] = [f"{condition}_target_pool", f"{norm}_target_pool"]
            if norm.startswith("input_rho_"):
                src_candidates.append(f"{norm.removeprefix('input_')}_target_pool")
            for key in src_candidates:
                if key in manifest.files:
                    pool_ids = manifest[key]
                    break
            if pool_ids is None:
                raise KeyError(f"pool for {condition!r} not found in update or source manifest")
    return pool_ids, evaluation


def label_shift_class_counts(
    condition: str,
    trial: int,
    *,
    n_classes: int = len(THESIS_CLASSES),
    majority: int = 500,
) -> np.ndarray:
    """Compute per-class integer counts for a label-shift condition or its size-matched balanced control."""
    parts = condition.split("_")
    direction, ratio = parts[1], int(parts[2])
    changed_index = trial % n_classes
    idx = np.arange(n_classes)
    counts = (
        np.where(idx == changed_index, majority // ratio, majority)
        if direction == "rare"
        else np.where(idx == changed_index, majority, majority // ratio)
    )
    if not condition.endswith("_control"):
        return counts
    total = int(counts.sum())
    if total % n_classes == 0 and (total // n_classes) % 2 == 0:
        return np.full(n_classes, total // n_classes)
    # Match seen-subtype parity by allocating in pairs across classes before distributing any remainder.
    control = np.full(n_classes, 2 * (total // (2 * n_classes)))
    order = np.roll(np.arange(n_classes), trial % n_classes)
    control[order[: (total - int(control.sum())) // 2]] += 2
    return control


def target_class_priors(condition: str, trial: int, n_classes: int = len(THESIS_CLASSES)) -> np.ndarray:
    """True target class priors for a label-shift condition (evaluation only; never passed to adaptation)."""
    counts = label_shift_class_counts(condition, trial, n_classes=n_classes, majority=500)
    return counts / counts.sum()


class LabelOracle:
    """Enforces one-shot label isolation, role scoping, and budget limits.

    Selection and weighting never read target labels. Updates obtain labels solely through
    `release(ids, role)` for:
      - `"source"`: labelled source training rows
      - `"purchased"`: selected target pool rows up to `budget`
      - `"development evaluation"`: held-out dev monitoring rows outside every pool/test split
    """

    def __init__(
        self,
        parquet: Path | str,
        column: str,
        pool: Iterable[int],
        budget: int,
        allowed_source: Iterable[int],
        allowed_evaluation: Iterable[int],
        *,
        posterior_swap: bool = False,
    ):
        columns = [column, "fine_label"] if posterior_swap and column != "fine_label" else [column]
        table = pq.read_table(parquet, columns=columns)
        self._labels = table[column]
        self._posterior_swap = bool(posterior_swap)
        self._pool = {int(i) for i in pool}
        self._budget = int(budget)
        self._allowed = {
            "source": {int(i) for i in allowed_source},
            "development evaluation": {int(i) for i in allowed_evaluation},
        }
        self.released: dict[str, list[int]] = {role: [] for role in ROLES}
        self._exchange: dict[int, int] = {}
        self._fine: np.ndarray | None = None

        if self._posterior_swap:
            fine_array = table["fine_label"].to_numpy()
            self._fine = fine_array
            source_ids = np.asarray(sorted(self._allowed["source"]), dtype=int)
            source_coarse = self._labels.take(source_ids).to_numpy()
            source_fine = fine_array[source_ids]
            for coarse_id in (1, 15):
                seen_subtypes = np.unique(source_fine[source_coarse == coarse_id])
                if len(seen_subtypes) == 0:
                    raise ValueError(f"missing coarse class {coarse_id} in allowed_source for posterior_swap")
                self._exchange[coarse_id] = int(seen_subtypes.min())

    def release(self, ids: Sequence[int] | np.ndarray, role: str) -> np.ndarray:
        """Release labels for `role` after verifying row membership and budget."""
        arr = np.asarray(ids)
        if role not in ROLES:
            raise ValueError(f"unknown label role {role!r}")
        if len(np.unique(arr)) != len(arr):
            raise ValueError("duplicate IDs in a label request")

        id_set = {int(i) for i in arr}
        if role == "purchased":
            if not id_set <= self._pool:
                raise PermissionError("purchased IDs must come from the target pool")
            if len(set(self.released["purchased"]) | id_set) > self._budget:
                raise PermissionError("purchased labels exceed the budget")
        elif not id_set <= self._allowed[role]:
            raise PermissionError(f"IDs outside the allowed {role} rows")

        self.released[role].extend(int(i) for i in arr)
        values = self._labels.take(arr).to_numpy().copy()

        if self._posterior_swap and role in ("purchased", "development evaluation"):
            assert self._fine is not None
            fine = self._fine[arr]
            values[fine == self._exchange[1]] = 15
            values[fine == self._exchange[15]] = 1

        return values

    def is_posterior_swapped(self, ids: Sequence[int] | np.ndarray, role: str) -> np.ndarray:
        """Return boolean mask of target IDs whose labels are swapped under `posterior_swap`."""
        arr = np.asarray(ids)
        if role not in ("purchased", "development evaluation"):
            raise ValueError("posterior swap mask is defined only for target roles")
        if not {int(i) for i in arr} <= set(self.released[role]):
            raise PermissionError(f"cannot query posterior swap mask before releasing {role} labels")
        if not self._posterior_swap:
            return np.zeros(len(arr), dtype=bool)
        assert self._fine is not None
        fine = self._fine[arr]
        return (fine == self._exchange[1]) | (fine == self._exchange[15])

    def counts(self) -> dict[str, int]:
        """Return unique count of released labels per role."""
        return {role: len(set(rows)) for role, rows in self.released.items()}
