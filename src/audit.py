"""Package discovery, run status collection, and SHA-256 trajectory auditing."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data import (
    AO,
    POOL_SIZE,
    ROOT,
    SPA,
    canonical_condition,
    read_json_dict,
    sha256,
)
from src.select import METHODS
from src.weights import weight_diagnostics

FULL_POOL = "shared_full_pool"
DEFAULT_BUDGET_FRACTIONS = (0.01, 0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00)
RUN_CELLS = ((SPA, "equal"), (SPA, "iw"), (SPA, "mis"), (SPA, "mis_split"), (AO, "equal"))
RATE = 0.0003
STEP = 512
EXPOSURE_MANIFEST_DIRS = {0: "k0", 10: "k10", 20: "k20"}


def budgets_for_pool(pool_size: int, fractions: Sequence[float] = DEFAULT_BUDGET_FRACTIONS) -> list[int]:
    """Compute B = max(1, floor(gamma * N_P + 0.5)) for every requested pool fraction."""
    return sorted({max(1, math.floor(pool_size * float(f) + 0.5)) for f in fractions})


def resolve_budgets_for_pool(
    pool_size: int,
    budget_fractions: Sequence[float] = DEFAULT_BUDGET_FRACTIONS,
    explicit_budgets: Sequence[int] | None = None,
) -> list[int]:
    """Resolve explicit integer budgets or map fractional budgets onto pool size."""
    if explicit_budgets is not None:
        budgets = sorted({int(b) for b in explicit_budgets})
    else:
        budgets = budgets_for_pool(pool_size, budget_fractions)
    if min(budgets) <= 0 or max(budgets) > pool_size:
        raise ValueError(f"Resolved budgets {budgets} out of range for pool size {pool_size}")
    return budgets


def expected_runs(
    trial: int,
    condition: str,
    exposure: int,
    pool_size: int,
    methods: Sequence[str] = METHODS,
) -> list[dict[str, Any]]:
    """Enumerate expected run cells for one `(trial, condition, exposure)` package."""
    rows: list[dict[str, Any]] = []
    for budget in budgets_for_pool(pool_size):
        owners = (FULL_POOL,) if budget == pool_size else methods
        for method in owners:
            for regime, arm in RUN_CELLS:
                rows.append(
                    {
                        "trial": trial,
                        "condition": condition,
                        "exposure": exposure,
                        "method": method,
                        "budget": budget,
                        "pool_size": pool_size,
                        "regime": regime,
                        "arm": arm,
                    }
                )
    return rows


def run_directory(
    package_dir: Path | str,
    method: str,
    budget: int,
    regime: str,
    arm: str,
    rate: float = RATE,
) -> Path:
    return Path(package_dir) / method / f"acquired_{budget:04d}" / regime / f"{arm}_lr_{rate:g}"


def run_status(run_dir: Path | str) -> str:
    path = Path(run_dir)
    if (path / "complete.json").exists():
        return "completed"
    if (path / "failure.json").exists():
        return "failed"
    return "incomplete"


def read_diagnostics(run_dir: Path | str) -> dict[str, Any]:
    """Read final full-update weight diagnostics from `complete.json`."""
    complete = read_json_dict(Path(run_dir) / "complete.json")
    full = complete.get("full_update") or {}
    return {
        "alpha": full.get("acquired_share"),
        "ess_share": full.get("ess_share"),
        "source_ess_share": full.get("source_ess_share"),
        "acquired_ess_share": full.get("acquired_ess_share"),
        "top1_share": full.get("top1_share"),
    }


def logits_sha256(run_dir: Path | str, step: int = STEP) -> str | None:
    """SHA-256 digest of `test_inventory_logits_step_<step>.npz` logits array."""
    path = Path(run_dir) / f"test_inventory_logits_step_{step:04d}.npz"
    if not path.exists():
        return None
    with np.load(path) as saved:
        return hashlib.sha256(saved["logits"].tobytes()).hexdigest()


def collect_runs(packages: Sequence[dict[str, Any]], with_hash: bool = False) -> pd.DataFrame:
    """Collect run status and weight diagnostics across expected package cells."""
    rows: list[dict[str, Any]] = []
    for package in packages:
        condition = canonical_condition(str(package["condition"]))
        pool_size = POOL_SIZE[condition]
        for row in expected_runs(int(package["trial"]), condition, int(package["exposure"]), pool_size):
            rdir = run_directory(package["package_dir"], row["method"], row["budget"], row["regime"], row["arm"])
            row["run_dir"] = str(rdir)
            row["exposure_verified"] = package.get("exposure_verified")
            row["status"] = run_status(rdir)
            if row["status"] == "completed":
                row.update(read_diagnostics(rdir))
                if with_hash:
                    row["logits_sha256"] = logits_sha256(rdir)
            rows.append(row)
    return pd.DataFrame(rows)


def _exposure_from_manifest(trial: int, source_manifest_sha256: str | None, manifests_root: Path) -> int | None:
    for level, folder in EXPOSURE_MANIFEST_DIRS.items():
        path = Path(manifests_root) / folder / f"trial_{trial}" / "split_ids.npz"
        if path.exists() and sha256(path) == source_manifest_sha256:
            return level
    return None


def _package_hashes(package_dir: Path) -> dict[str, str | None]:
    return {
        str(c.parent.relative_to(package_dir)): read_json_dict(c).get("test_inventory_logits_sha256")
        for c in sorted(package_dir.rglob("complete.json"))
    }


def discover_packages(
    runs_roots: Path | str | Sequence[Path | str],
    manifests_root: Path = ROOT / "results/splits",
) -> list[dict[str, Any]]:
    """Discover confirmation packages under `runs_roots`, resolving backup copies cleanly."""
    roots = [Path(runs_roots)] if isinstance(runs_roots, (str, Path)) else [Path(r) for r in runs_roots]
    raw_by_key: dict[tuple[int, str, int], list[dict[str, Any]]] = {}
    exposure_hosts: dict[tuple[int, str], set[int]] = {}
    seen_dirs: set[Path] = set()

    for root in roots:
        metas = sorted(root.glob("**/trial_*/metadata.json"))
        if (root / "metadata.json").is_file() and (root / "metadata.json") not in metas:
            metas.append(root / "metadata.json")
        for metadata in metas:
            pkg_dir = metadata.parent.resolve()
            if pkg_dir in seen_dirs:
                continue
            seen_dirs.add(pkg_dir)
            meta = read_json_dict(metadata)
            name = metadata.parent.name
            trial = int(meta["trial"])
            exposure = 20 if ("_k20_" in name or "_limited_k20_" in name) else 10 if ("_k10_" in name or "_limited_k10_" in name) else 0
            verified = _exposure_from_manifest(trial, meta.get("source_manifest_sha256"), manifests_root)
            if verified is not None and verified != exposure:
                raise ValueError(f"{name}: folder says k={exposure}, source manifest says k={verified}")
            rel = metadata.parent.relative_to(root) if metadata.parent != root else Path(name)
            host = rel.parts[0] if len(rel.parts) > 1 else ""
            if exposure in (10, 20) and host:
                exposure_hosts.setdefault((trial, host), set()).add(exposure)
            key = (trial, canonical_condition(str(meta["condition"])), exposure)
            raw_by_key.setdefault(key, []).append(
                {
                    "trial": trial,
                    "condition": meta["condition"],
                    "exposure": exposure,
                    "exposure_verified": verified is not None,
                    "package_dir": str(metadata.parent),
                    "_host": host,
                }
            )

    packages: list[dict[str, Any]] = []
    for (trial, cond, exp), candidates in sorted(raw_by_key.items()):
        chosen = candidates[0]
        if len(candidates) > 1:
            colocated = [
                c
                for c in candidates
                if exp == 0 and cond == "input_rho_1" and {10, 20} <= exposure_hosts.get((trial, str(c["_host"])), set())
            ]
            if len(colocated) == 1:
                chosen = colocated[0]
            else:
                first_hashes = _package_hashes(Path(str(chosen["package_dir"])))
                if any(_package_hashes(Path(str(c["package_dir"]))) != first_hashes for c in candidates[1:]):
                    dirs = [c["package_dir"] for c in candidates]
                    raise ValueError(f"Conflicting duplicate packages for {(trial, cond, exp)}: {dirs}")
        chosen.pop("_host", None)
        packages.append(chosen)
    return packages


def audit_trajectory(
    directory: Path,
    weights: np.ndarray,
    acquired: np.ndarray,
    draws: tuple[list[np.ndarray], str, str],
    *,
    steps_expected: int = STEP,
    rate_expected: float = RATE,
    verify_config: bool = False,
) -> tuple[int, float]:
    """Verify saved trajectory weights, group mask, paired draws, step diagnostics, and guard."""
    info = read_json_dict(directory / "complete.json")
    if verify_config:
        cfg = info["training_config"]
        if (
            info["steps"] != steps_expected
            or not np.isclose(info["rate"], rate_expected)
            or cfg["precision"] != "FP32"
            or cfg["tf32"] is not False
            or cfg["deterministic_algorithms"] is not True
            or cfg["cudnn_benchmark"] is not False
            or cfg["cublas_workspace_config"] != ":4096:8"
            or cfg["bn_running_stats_frozen"] is not True
        ):
            raise ValueError(f"Training config mismatch in {directory}")
    guard = float(info["inference_guard_max_abs_diff"]) if (verify_config or "inference_guard_max_abs_diff" in info) else 0.0
    if verify_config and guard > 1e-5:
        raise ValueError(f"Inference guard exceeded 1e-5 ({guard}) in {directory}")
    if "test_inventory_logits" in info:
        logits_path = directory / str(info["test_inventory_logits"])
        with np.load(logits_path) as data:
            if hashlib.sha256(data["logits"].tobytes()).hexdigest() != info["test_inventory_logits_sha256"]:
                raise ValueError(f"Blind test logits SHA mismatch: {logits_path}")

    batches, batch_hash, aug_hash = draws
    if (
        hashlib.sha256(weights.tobytes()).hexdigest() != info["weights_sha256"]
        or hashlib.sha256(acquired.tobytes()).hexdigest() != info["acquired_sha256"]
        or batch_hash != info["batch_order_sha256"]
        or aug_hash != info["augmentation_sha256"]
    ):
        raise ValueError(f"Ledger, group or paired draw hash differs: {directory}")
    full = weight_diagnostics(weights, acquired)
    if any(not np.isclose(value, info["full_update"][key], rtol=1e-12, atol=1e-12) for key, value in full.items()):
        raise ValueError(f"Full-update diagnostic differs: {directory}")
    steps = [json.loads(line) for line in (directory / "steps.jsonl").read_text().splitlines() if line.strip()]
    if len(steps) != steps_expected:
        raise ValueError(f"Incorrect step count {len(steps)} != {steps_expected}: {directory}")
    for i, (indices, step) in enumerate(zip(batches, steps, strict=True), 1):
        stats_i = weight_diagnostics(weights[indices], acquired[indices])
        if (
            step["step"] != i
            or step["rows"] != len(indices)
            or step["acquired"] != int(acquired[indices].sum())
            or any(not np.isclose(value, step[key], rtol=1e-12, atol=1e-12) for key, value in stats_i.items())
        ):
            raise ValueError(f"Step {i} diagnostics differ: {directory}")
    return len(steps), guard
