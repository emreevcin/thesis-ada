"""Tests for R13 metrics, ResNet-18 training determinism/BN-freeze, and local artifact regression."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from torchvision.models import resnet18

from scripts.build_splits import PARTS, build_design, load_labels, matched_input_conditions, thesis_conditions
from src.audit import audit_trajectory, budgets_for_pool
from src.data import ROOT
from src.evaluate import (
    paired_t_ci,
    per_sample_ce_and_hits,
    r13_metrics_from_logits,
    score_package_directory,
    student_t_interval,
)
from src.train import configure_determinism, paired_batches, trajectory

HAS_LOCAL_DATA = (ROOT / "data/train-00000-of-00001.parquet").is_file() and (
    ROOT / "data/test-00000-of-00001.parquet"
).is_file()
HAS_LOCAL_CORE_ARTIFACT = (
    HAS_LOCAL_DATA
    and (ROOT / "results/core/stage1/trial_76960_input_rho_0/metadata.json").is_file()
    and (ROOT / "results/summary/core/scores/s1_76960_input_rho_0.csv").is_file()
    and (ROOT / "results/splits/k0/trial_76960/split_ids.npz").is_file()
)


def test_r13_metrics_and_intervals() -> None:
    seen_logits = np.array([[5.0, 0.0, 0.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0, 0.0]])
    seen_y = np.array([0, 1])
    unseen_logits = np.array([[0.0, 5.0, 0.0, 0.0, 0.0], [0.0, 5.0, 0.0, 0.0, 0.0]])
    unseen_y = np.array([0, 1])  # 50% unseen accuracy

    m_rho0 = r13_metrics_from_logits(seen_logits, seen_y, unseen_logits, unseen_y, condition="input_rho_0", trial=0)
    m_rho06 = r13_metrics_from_logits(seen_logits, seen_y, unseen_logits, unseen_y, condition="input_rho_0.6", trial=0)
    assert np.isclose(m_rho0["target_accuracy"], 1.0)
    assert np.isclose(m_rho06["target_accuracy"], 0.4 * 1.0 + 0.6 * 0.5)

    losses, hits = per_sample_ce_and_hits(seen_logits, seen_y)
    assert np.array_equal(hits, np.ones(2))
    assert np.all(losses < 0.05)

    assert student_t_interval([])["n_pairs"] == 0
    assert student_t_interval([0.5])["ci_low"] is None
    assert student_t_interval([0.1, np.nan, 0.3])["n_pairs"] == 2
    ci_nan = paired_t_ci([0.1, np.nan, 0.3])
    assert ci_nan["n_pairs"] == 3 and np.isnan(ci_nan["mean"])
    ci = paired_t_ci([0.1, 0.2, 0.3, 0.2])
    assert ci["n_pairs"] == 4 and ci["ci_low"] < ci["mean"] < ci["ci_high"]


def test_budgets_for_pool_rounding() -> None:
    assert budgets_for_pool(2500, (0.01, 0.05, 0.20, 1.0)) == [25, 125, 500, 2500]
    assert budgets_for_pool(700, (0.01, 0.05)) == [7, 35]


def test_trajectory_determinism_and_bn_freeze(tmp_path: Path) -> None:
    configure_determinism("cpu")
    torch.set_num_threads(1)

    initial = resnet18(weights=None, num_classes=5)
    gen = torch.Generator().manual_seed(99)
    x = torch.rand(12, 3, 32, 32, generator=gen)
    y = torch.arange(12, dtype=torch.long) % 5
    acquired = np.array([False] * 8 + [True] * 4)
    weights = np.ones(12, dtype=np.float32)
    eval_x = {"seen": x[:4], "unseen": x[4:8]}
    eval_y = {"seen": y[:4], "unseen": y[4:8]}

    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    model_a = trajectory(
        initial,
        x,
        y,
        acquired,
        weights,
        eval_x,
        eval_y,
        "cpu",
        out_a,
        milestones=(2, 4),
        seed=76960,
        rho=0.0,
        save_final_checkpoint=False,
    )
    model_b = trajectory(
        initial,
        x,
        y,
        acquired,
        weights,
        eval_x,
        eval_y,
        "cpu",
        out_b,
        milestones=(2, 4),
        seed=76960,
        rho=0.0,
        save_final_checkpoint=False,
    )

    # Bitwise repeatability of parameters & BN buffer invariance.
    for (name, p_a), (_, p_b) in zip(model_a.named_parameters(), model_b.named_parameters(), strict=True):
        assert torch.equal(p_a, p_b), f"Parameter mismatch on {name}"
    for (name, b_init), (_, b_after) in zip(initial.named_buffers(), model_a.named_buffers(), strict=True):
        assert torch.equal(b_init, b_after), f"BatchNorm/buffer mutated: {name}"

    draws = paired_batches(len(x), 76960, steps=4)
    steps, guard = audit_trajectory(out_a, weights, acquired, draws, steps_expected=4, verify_config=False)
    assert steps == 4
    assert guard == 0.0


@pytest.mark.skipif(not HAS_LOCAL_CORE_ARTIFACT, reason="Local CIFAR-100 parquets or saved results not present")
def test_saved_stage1_score_regression() -> None:
    rows = score_package_directory(
        ROOT / "results/core/stage1/trial_76960_input_rho_0",
        ROOT / "data/train-00000-of-00001.parquet",
        ROOT / "data/test-00000-of-00001.parquet",
        ROOT / "results/splits/k0/trial_76960/split_ids.npz",
    )
    computed = pd.DataFrame(rows)
    saved = pd.read_csv(ROOT / "results/summary/core/scores/s1_76960_input_rho_0.csv")
    key_cols = ["trial", "evaluated_condition", "method", "budget", "regime", "arm", "step"]
    merged = computed.merge(saved, on=key_cols, suffixes=("_new", "_saved"))
    assert len(merged) == len(saved) == len(computed)
    assert np.allclose(merged["target_accuracy_new"], merged["target_accuracy_saved"], atol=1e-12, rtol=0)
    assert np.allclose(merged["target_loss_new"], merged["target_loss_saved"], atol=1e-12, rtol=0)


@pytest.mark.skipif(not HAS_LOCAL_CORE_ARTIFACT, reason="Local CIFAR-100 parquets or saved results not present")
def test_saved_split_manifest_canonical_parity() -> None:
    fine, coarse, train_size, _ = load_labels(ROOT / "data")
    designs, seen_types, inventory = build_design(fine, coarse, train_size, 76960)
    extra, _ = thesis_conditions(designs, inventory, fine, coarse, seen_types, 76960)
    input_ids, _ = matched_input_conditions(designs, fine, coarse, 76960)
    rebuilt = {
        **{f"rho_{rho:g}_{p.lower().replace(' ', '_')}": ids for rho, parts in designs.items() for p, ids in zip(PARTS, parts, strict=True)},
        **inventory,
        **extra,
        **input_ids,
    }
    with np.load(ROOT / "results/splits/k0/trial_76960/split_ids.npz") as saved:
        for key, arr in rebuilt.items():
            assert key in saved.files
            assert np.array_equal(arr, saved[key]), f"Mismatch on split key {key}"
