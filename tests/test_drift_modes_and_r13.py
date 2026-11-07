"""Step 5 / D-17 tests for all four drift families, R13 scoring rules, and LabelOracle posterior non-leakage."""

import csv
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from torchvision.models import resnet18

from scripts.cifar_data_design.generate import HETEROGENEOUS_SHARES, THESIS_CLASSES
from scripts.cifar_source_validation import validate_weighted_update as runner
from src.data import LabelOracle


def _png(rng):
    stream = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(stream, format="PNG")
    return stream.getvalue()


class R13FormulaTests(unittest.TestCase):
    def setUp(self):
        # 5 classes (0..4), 4 seen rows per class (20 total), 4 unseen rows per class (20 total)
        self.seen_y = np.repeat(np.arange(5), 4)
        self.unseen_y = np.repeat(np.arange(5), 4)
        # Construct deterministic logits where class c has known accuracy on seen and unseen
        # Seen class accuracies: [1.0, 0.75, 0.50, 0.25, 0.0]
        # Unseen class accuracies: [0.50, 0.50, 0.25, 0.75, 1.0]
        self.seen_logits = np.full((20, 5), -2.0)
        self.unseen_logits = np.full((20, 5), -2.0)
        seen_correct_counts = [4, 3, 2, 1, 0]
        unseen_correct_counts = [2, 2, 1, 3, 4]
        for c in range(5):
            for i in range(4):
                row = 4 * c + i
                pred_seen = c if i < seen_correct_counts[c] else (c + 1) % 5
                self.seen_logits[row, pred_seen] = 3.0
                pred_unseen = c if i < unseen_correct_counts[c] else (c + 1) % 5
                self.unseen_logits[row, pred_unseen] = 3.0
        self.seen_recalls = np.array([1.0, 0.75, 0.50, 0.25, 0.0])
        self.unseen_recalls = np.array([0.50, 0.50, 0.25, 0.75, 1.0])

    def test_uniform_input_drift_r13(self):
        for rho in (0.0, 0.6, 1.0):
            res = runner.r13_metrics_from_logits(
                self.seen_logits, self.seen_y, self.unseen_logits, self.unseen_y,
                condition=f"input_rho_{rho:g}", trial=6960,
            )
            expected_acc = (1.0 - rho) * self.seen_recalls.mean() + rho * self.unseen_recalls.mean()
            self.assertAlmostEqual(res["target_accuracy"], expected_acc, places=12)
            self.assertAlmostEqual(res["macro_class_recall"], self.seen_recalls.mean(), places=12)

    def test_class_dependent_and_matched_uniform_r13(self):
        for trial in range(6960, 6965):
            res_cd = runner.r13_metrics_from_logits(
                self.seen_logits, self.seen_y, self.unseen_logits, self.unseen_y,
                condition="input_class_dependent", trial=trial,
            )
            shares = np.roll(HETEROGENEOUS_SHARES, trial % 5)
            expected_per_class = (1.0 - shares) * self.seen_recalls + shares * self.unseen_recalls
            np.testing.assert_allclose(res_cd["per_class_target_accuracy"], expected_per_class, atol=1e-12)
            self.assertAlmostEqual(res_cd["target_accuracy"], expected_per_class.mean(), places=12)

            res_mu = runner.r13_metrics_from_logits(
                self.seen_logits, self.seen_y, self.unseen_logits, self.unseen_y,
                condition="input_matched_uniform", trial=trial,
            )
            expected_mu = (0.4 * self.seen_recalls + 0.6 * self.unseen_recalls).mean()
            self.assertAlmostEqual(res_mu["target_accuracy"], expected_mu, places=12)

    def test_label_shift_r13_and_target_priors(self):
        # Verify target_class_priors matches generate.py counts on trial 6960 (changed class index 0)
        priors_rare_10 = runner.target_class_priors("label_rare_10", 6960)
        np.testing.assert_allclose(priors_rare_10, np.array([50, 500, 500, 500, 500]) / 2050.0, atol=1e-15)
        res = runner.r13_metrics_from_logits(
            self.seen_logits, self.seen_y, self.unseen_logits, self.unseen_y,
            condition="label_rare_10", trial=6960,
        )
        self.assertAlmostEqual(res["target_accuracy"], float(np.dot(priors_rare_10, self.seen_recalls)), places=12)
        self.assertAlmostEqual(res["changed_class_recall"], self.seen_recalls[0], places=12)

    def test_posterior_drift_r13_affected_and_unaffected(self):
        swapped_mask = np.zeros(20, dtype=bool)
        swapped_mask[[0, 1, 16, 17]] = True  # 2 rows of class 0 and 2 rows of class 4
        res = runner.r13_metrics_from_logits(
            self.seen_logits, self.seen_y, self.unseen_logits, self.unseen_y,
            condition="posterior_swap", trial=6960, swapped_seen_mask=swapped_mask,
        )
        self.assertAlmostEqual(res["target_accuracy"], self.seen_recalls.mean(), places=12)
        # Rows 0, 1 are correct (1.0); rows 16, 17 are wrong (0.0) -> affected accuracy = 0.5
        self.assertAlmostEqual(res["affected_accuracy"], 0.5, places=12)
        # Remaining 16 rows have 10 - 2 = 8 correct -> unaffected accuracy = 8 / 16 = 0.5
        self.assertAlmostEqual(res["unaffected_accuracy"], 0.5, places=12)


class PosteriorLeakageAndRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Build a 5-class CIFAR-format fixture with 2 seen subtypes per class and sentinel unpurchased pool labels."""
        cls.folder = tempfile.TemporaryDirectory()
        root = Path(cls.folder.name)
        rng = np.random.default_rng(123)
        classes = list(THESIS_CLASSES)  # [1, 2, 6, 7, 15]
        # 150 source (30 per class, 15 per seen subtype), 25 pool (5 per class), 10 seen eval, 10 unseen eval = 195 rows
        cls.source = np.arange(150)
        cls.pool = np.arange(150, 175)
        cls.eval_seen = np.arange(175, 185)
        cls.eval_unseen = np.arange(185, 195)
        coarse = np.zeros(195, dtype=np.int64)
        fine = np.zeros(195, dtype=np.int64)
        for idx, c in enumerate(classes):
            sub0, sub1, sub_unseen = 10 * c + 1, 10 * c + 2, 10 * c + 3
            s_rows = cls.source[idx * 30:(idx + 1) * 30]
            coarse[s_rows] = c
            fine[s_rows[:15]] = sub0
            fine[s_rows[15:]] = sub1
            p_rows = cls.pool[idx * 5:(idx + 1) * 5]
            coarse[p_rows] = c
            fine[p_rows[:3]] = sub0
            fine[p_rows[3:]] = sub1
            es_rows = cls.eval_seen[idx * 2:(idx + 1) * 2]
            coarse[es_rows] = c
            fine[es_rows[0]] = sub0
            fine[es_rows[1]] = sub1
            eu_rows = cls.eval_unseen[idx * 2:(idx + 1) * 2]
            coarse[eu_rows] = c
            fine[eu_rows] = sub_unseen
        cls.trial = 6960
        cls.budget = 18
        cls.order = np.random.default_rng(cls.trial + 84000).permutation(cls.pool)
        cls.purchased = cls.order[:cls.budget]
        cls.unpurchased = np.setdiff1d(cls.pool, cls.purchased)
        # Put invalid coarse label 99 on unpurchased pool rows to catch any leak
        coarse_with_sentinel = coarse.copy()
        coarse_with_sentinel[cls.unpurchased] = 99
        cls.coarse = coarse
        cls.fine = fine
        cls.parquet = root / "train.parquet"
        pq.write_table(
            pa.table({
                "img": [{"bytes": _png(rng), "path": None} for _ in range(195)],
                "coarse_label": coarse_with_sentinel,
                "fine_label": fine,
            }),
            cls.parquet,
        )
        run = root / "run"
        (run / "source_2000").mkdir(parents=True)
        torch.manual_seed(0)
        torch.save(resnet18(num_classes=5).state_dict(), run / "source_2000/best.pt")
        digest = hashlib.sha256(cls.parquet.read_bytes()).hexdigest()
        (run / "config.json").write_text(json.dumps({"trial": cls.trial, "train_parquet_sha256": digest}))
        np.savez(run / "development_ids.npz", source=cls.source)
        np.savez(
            root / "split_ids.npz",
            source_train=cls.source,
            source_validation=np.array([250, 251]),
            input_class_dependent_target_pool=cls.pool,
            input_matched_uniform_target_pool=cls.pool,
        )
        np.savez(
            root / "update.npz",
            input_rho_0_pool=cls.pool,
            posterior_control_pool=cls.pool,
            posterior_swap_pool=cls.pool,
            label_rare_10_pool=cls.pool,
            seen_evaluation=cls.eval_seen,
            unseen_evaluation=cls.eval_unseen,
        )
        cls.root = root
        cls.checkpoint = run / "source_2000/best.pt"

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_oracle_posterior_swap_never_leaks_unpurchased_or_swaps_source(self):
        oracle = LabelOracle(
            self.parquet, "coarse_label", self.pool, self.budget,
            self.source, np.r_[self.eval_seen, self.eval_unseen],
            posterior_swap=True,
        )
        # Cannot query posterior swap mask before releasing labels
        with self.assertRaises(PermissionError):
            oracle.is_posterior_swapped(self.purchased, "purchased")
        # Source labels are never swapped even on subtype 11 (10*1+1) and 151 (10*15+1)
        source_labels = oracle.release(self.source, "source")
        np.testing.assert_array_equal(source_labels, self.coarse[self.source])
        # Purchased labels swap 1 <-> 15 on lower seen subtypes (11 and 151)
        purchased_labels = oracle.release(self.purchased, "purchased")
        expected = self.coarse[self.purchased].copy()
        expected[self.fine[self.purchased] == 11] = 15
        expected[self.fine[self.purchased] == 151] = 1
        np.testing.assert_array_equal(purchased_labels, expected)
        # Unpurchased pool rows cannot be released or queried
        with self.assertRaises(PermissionError):
            oracle.release(self.unpurchased[:1], "purchased")
        with self.assertRaises(PermissionError):
            oracle.is_posterior_swapped(self.unpurchased[:1], "purchased")

    def test_posterior_swap_and_control_have_identical_selection_and_weights_before_label_release(self):
        arms = ("equal", "iw", "mis", "mis_split", "mis_raw512", "mis_direct")
        for cond in ("posterior_control", "posterior_swap"):
            out = self.root / f"out_{cond}"
            argv = [
                "runner", str(self.parquet), str(self.root / "split_ids.npz"),
                str(self.root / "update.npz"), str(self.checkpoint), str(out),
                "--condition", cond, "--budgets", str(self.budget),
                "--rates", "0.001", "--steps", "2", "--arms", *arms, "--device", "cpu",
            ]
            with patch("sys.argv", argv):
                runner.main()
        # Compare ids.npz and weight_ledger.csv between posterior_control and posterior_swap
        with np.load(self.root / "out_posterior_control/ids.npz") as ctrl_ids, \
             np.load(self.root / "out_posterior_swap/ids.npz") as swap_ids:
            for k in ctrl_ids.files:
                np.testing.assert_array_equal(ctrl_ids[k], swap_ids[k])
        with (self.root / f"out_posterior_control/acquired_{self.budget:04}/weight_ledger.csv").open() as f1, \
             (self.root / f"out_posterior_swap/acquired_{self.budget:04}/weight_ledger.csv").open() as f2:
            rows_ctrl, rows_swap = list(csv.DictReader(f1)), list(csv.DictReader(f2))
        self.assertEqual(rows_ctrl, rows_swap)
        # Step 0 predictions on seen evaluation are identical, while step 0 target_accuracy differs because of swapped target rule
        eval_ctrl = [json.loads(line) for line in (
            self.root / f"out_posterior_control/acquired_{self.budget:04}/source_plus_acquired/mis_direct_lr_0.001/evaluations.jsonl"
        ).read_text().splitlines()]
        eval_swap = [json.loads(line) for line in (
            self.root / f"out_posterior_swap/acquired_{self.budget:04}/source_plus_acquired/mis_direct_lr_0.001/evaluations.jsonl"
        ).read_text().splitlines()]
        self.assertIn("affected_accuracy", eval_swap[0])
        self.assertIn("unaffected_accuracy", eval_swap[0])
        # Step 0 logits on seen evaluation are identical, while step 0 target_loss differs because of swapped target rule
        self.assertNotAlmostEqual(eval_ctrl[0]["target_loss"], eval_swap[0]["target_loss"], places=4)
        with np.load(self.root / f"out_posterior_control/acquired_{self.budget:04}/source_plus_acquired/mis_direct_lr_0.001/seen_step_0000.npz") as s0_ctrl, \
             np.load(self.root / f"out_posterior_swap/acquired_{self.budget:04}/source_plus_acquired/mis_direct_lr_0.001/seen_step_0000.npz") as s0_swap:
            np.testing.assert_array_equal(s0_ctrl["logits"], s0_swap["logits"])
        # Training step losses and step-2 logits differ because purchased labels differed during SGD update
        complete_swap = json.loads((
            self.root / f"out_posterior_swap/acquired_{self.budget:04}/source_plus_acquired/mis_direct_lr_0.001/complete.json"
        ).read_text())
        self.assertGreater(complete_swap["changed_acquired_count"], 0)
        steps_ctrl = [json.loads(line) for line in (
            self.root / f"out_posterior_control/acquired_{self.budget:04}/source_plus_acquired/mis_direct_lr_0.001/steps.jsonl"
        ).read_text().splitlines()]
        steps_swap = [json.loads(line) for line in (
            self.root / f"out_posterior_swap/acquired_{self.budget:04}/source_plus_acquired/mis_direct_lr_0.001/steps.jsonl"
        ).read_text().splitlines()]
        self.assertNotEqual([s["loss"] for s in steps_ctrl], [s["loss"] for s in steps_swap])
        with np.load(self.root / f"out_posterior_control/acquired_{self.budget:04}/source_plus_acquired/mis_direct_lr_0.001/seen_step_0002.npz") as s2_ctrl, \
             np.load(self.root / f"out_posterior_swap/acquired_{self.budget:04}/source_plus_acquired/mis_direct_lr_0.001/seen_step_0002.npz") as s2_swap:
            self.assertFalse(np.array_equal(s2_ctrl["logits"], s2_swap["logits"]))


if __name__ == "__main__":
    unittest.main()
