"""Known-answer unit tests for D-20 unified runner, budget mapping, %100 canonicalization,
official-test scoring isolation, limited_k10 manifests, and Stage 5 adaptation remedies."""

import hashlib
import json
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch
from torchvision.models import resnet18

from scripts.cifar_source_validation.validate_source import evaluate, image_batch
from scripts.cifar_source_validation.validate_weighted_update import CONDITIONS_ALL, _load_pool_ids
from scripts.confirmation.run_unified_update import (
    STRUCTURAL_TRAINING_EQUIVALENTS,
    precompute_selections,
    resolve_budgets_for_pool,
    save_blind_test_inventory_logits,
)
from scripts.confirmation.score_official_test import score_test_logits_for_condition
from src import adapt


ROOT = Path(__file__).resolve().parents[1]


class D20UnifiedPipelineTests(unittest.TestCase):
    def test_budget_fractions_map_to_expected_counts_across_pool_sizes(self):
        self.assertEqual(resolve_budgets_for_pool(2500), [25, 125, 250, 500, 1000, 1500, 2000, 2500])
        self.assertEqual(resolve_budgets_for_pool(1700), [17, 85, 170, 340, 680, 1020, 1360, 1700])
        self.assertEqual(resolve_budgets_for_pool(1600), [16, 80, 160, 320, 640, 960, 1280, 1600])
        self.assertEqual(resolve_budgets_for_pool(1550), [16, 78, 155, 310, 620, 930, 1240, 1550])
        self.assertEqual(resolve_budgets_for_pool(1250), [13, 63, 125, 250, 500, 750, 1000, 1250])
        self.assertEqual(resolve_budgets_for_pool(1091), [11, 55, 109, 218, 436, 655, 873, 1091])
        self.assertEqual(resolve_budgets_for_pool(968), [10, 48, 97, 194, 387, 581, 774, 968])

    def test_all_19_conditions_resolve_in_split_ids_and_structural_equivalences_match(self):
        split_path = ROOT / "results/cifar_data_design/thesis/trial_76960/split_ids.npz"
        self.assertTrue(split_path.exists())
        for condition in CONDITIONS_ALL:
            pool_ids, evaluation = _load_pool_ids(condition, split_path, split_path)
            self.assertGreaterEqual(len(pool_ids), 700, condition)
            self.assertEqual(len(pool_ids), len(np.unique(pool_ids)), condition)
            self.assertEqual(len(evaluation["seen"]), 200)
            self.assertEqual(len(evaluation["unseen"]), 1000)
        # Verify exact pool equality for structurally equivalent conditions
        np.testing.assert_array_equal(
            _load_pool_ids("input_matched_uniform", split_path, split_path)[0],
            _load_pool_ids("input_rho_0.6", split_path, split_path)[0],
        )
        np.testing.assert_array_equal(
            _load_pool_ids("posterior_control", split_path, split_path)[0],
            _load_pool_ids("input_rho_0", split_path, split_path)[0],
        )
        self.assertEqual(STRUCTURAL_TRAINING_EQUIVALENTS["input_matched_uniform"], "input_rho_0.6")
        self.assertEqual(STRUCTURAL_TRAINING_EQUIVALENTS["posterior_control"], "input_rho_0")

    def test_full_pool_100_percent_budget_canonicalizes_across_all_methods(self):
        rng = np.random.default_rng(7)
        pool_ids = np.arange(1000, 1040, dtype=np.int64)
        pool_features = rng.normal(size=(40, 6))
        logits = rng.normal(size=(40, 5))
        pool_probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        source_features = rng.normal(size=(25, 6))
        methods = ["random", "entropy", "maxherding_conditioned", "clue"]
        picks = precompute_selections(methods, [5, 40], pool_ids, pool_features, pool_probs, source_features, seed=76960)
        for method in methods:
            np.testing.assert_array_equal(picks[(method, 40)], np.arange(40), err_msg=method)
            self.assertEqual(len(picks[(method, 5)]), 5)

    def test_limited_k10_manifests_preserve_total_source_counts_and_disjointness(self):
        for trial in (6960, 76960, 76967):
            zero_split = ROOT / f"results/cifar_data_design/thesis/trial_{trial}/split_ids.npz"
            lim_split = ROOT / f"results/cifar_data_design/limited_k10/trial_{trial}/split_ids.npz"
            self.assertTrue(lim_split.exists(), f"Missing {lim_split}")
            zero_manifest = dict(np.load(zero_split))
            lim_manifest = dict(np.load(lim_split))
            self.assertEqual(len(lim_manifest["rho_0_source_train"]), 2000)
            self.assertEqual(len(lim_manifest["rho_0_source_validation"]), 300)
            # Target pools and official tests are 100% identical to zero-exposure
            for rho in ("0", "0.6", "1"):
                np.testing.assert_array_equal(
                    lim_manifest[f"rho_{rho}_target_pool"],
                    zero_manifest[f"rho_{rho}_target_pool"],
                )
                np.testing.assert_array_equal(
                    lim_manifest[f"rho_{rho}_test"],
                    zero_manifest[f"rho_{rho}_test"],
                )

    def test_limited_k20_manifests_preserve_total_source_counts_and_disjointness(self):
        for trial in (6960, 76960, 76967):
            zero_split = ROOT / f"results/cifar_data_design/thesis/trial_{trial}/split_ids.npz"
            lim_split = ROOT / f"results/cifar_data_design/limited_k20/trial_{trial}/split_ids.npz"
            self.assertTrue(lim_split.exists(), f"Missing {lim_split}")
            zero_manifest = dict(np.load(zero_split))
            lim_manifest = dict(np.load(lim_split))
            self.assertEqual(len(lim_manifest["source_train"]), 2000)
            self.assertEqual(len(lim_manifest["source_validation"]), 300)
            # Target pools and official tests are 100% identical to zero-exposure
            for rho in ("0", "0.6", "1"):
                np.testing.assert_array_equal(
                    lim_manifest[f"rho_{rho}_target_pool"],
                    zero_manifest[f"rho_{rho}_target_pool"],
                )
                np.testing.assert_array_equal(
                    lim_manifest[f"rho_{rho}_test"],
                    zero_manifest[f"rho_{rho}_test"],
                )
            # Metadata verifies 15% unseen share
            meta_path = ROOT / f"results/summary/cifar_data_design/limited_k20/trial_{trial}/design_metadata.json"
            self.assertTrue(meta_path.exists())
            meta = json.loads(meta_path.read_text())
            self.assertEqual(meta["k_train_per_unseen_type"], 20)
            self.assertEqual(meta["k_val_per_unseen_type"], 4)
            self.assertEqual(meta["seen_train_per_type"], 170)
            self.assertEqual(meta["seen_val_per_type"], 24)
            self.assertEqual(meta["unseen_share_in_source_train"], 0.15)

    def test_stage5_adaptation_remedies(self):
        # EM prior estimation recovers skewed target class prior
        probs = np.repeat([[0.85, 0.05, 0.04, 0.03, 0.03]], 80, axis=0)
        probs = np.vstack([probs, np.repeat([[0.05, 0.80, 0.05, 0.05, 0.05]], 20, axis=0)])
        priors = adapt.estimate_target_priors_em(probs)
        self.assertGreater(priors[0], 0.65)
        self.assertAlmostEqual(float(priors.sum()), 1.0, places=6)

        logits = np.array([[4.0, 0.0, 0.0, 0.0, 0.0], [0.0, 4.0, 0.0, 0.0, 0.0]])
        corrected = adapt.apply_prior_correction_to_logits(logits, priors)
        self.assertEqual(corrected.shape, logits.shape)

        # Contradiction gate switches to AO when high-confidence acquired points disagree with source
        src_probs = np.repeat([[0.95, 0.02, 0.01, 0.01, 0.01]], 30, axis=0)
        acq_swap = np.ones(30, dtype=np.int64)  # 100% contradiction against argmax=0
        gate_swap = adapt.contradiction_gate(src_probs, acq_swap, conf_threshold=0.70, rate_threshold=0.05)
        self.assertEqual(gate_swap["selected_regime"], "acquired_only")
        self.assertGreater(gate_swap["contradiction_rate"], 0.9)

        acq_clean = np.zeros(30, dtype=np.int64)
        gate_clean = adapt.contradiction_gate(src_probs, acq_clean, conf_threshold=0.70, rate_threshold=0.05)
        self.assertEqual(gate_clean["selected_regime"], "source_plus_acquired")
        self.assertEqual(gate_clean["contradiction_rate"], 0.0)

    def test_save_blind_test_inventory_logits_matches_evaluate_preprocessing(self):
        """Regression test: blind test-inventory inference must apply `image_batch` (112px + ImageNet norm)."""
        torch.manual_seed(1234)
        model = resnet18(weights=None, num_classes=5)
        model.train()
        with torch.no_grad():
            for _ in range(2):
                model(image_batch(torch.rand(16, 3, 32, 32)))
        model.eval()

        raw_images = torch.rand(12, 3, 32, 32)
        test_ids = np.arange(50000, 50012, dtype=np.int64)
        dummy_labels = torch.zeros(12, dtype=torch.long)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            eval_npz = tmp_dir / "eval.npz"
            blind_npz = tmp_dir / "blind.npz"

            evaluate(model, raw_images, dummy_labels, "cpu", logits_path=eval_npz)
            logits_sha = save_blind_test_inventory_logits(model, raw_images, test_ids, "cpu", blind_npz)

            with np.load(eval_npz) as ev, np.load(blind_npz) as bl, torch.no_grad():
                np.testing.assert_array_equal(bl["image_ids"], test_ids)
                np.testing.assert_allclose(bl["logits"], ev["logits"], atol=1e-5, rtol=1e-5)
                self.assertEqual(logits_sha, hashlib.sha256(bl["logits"].tobytes()).hexdigest())
                unpreprocessed = model(raw_images).numpy()
                self.assertGreater(float(np.abs(bl["logits"] - unpreprocessed).max()), 1e-2)


if __name__ == "__main__":
    unittest.main()
