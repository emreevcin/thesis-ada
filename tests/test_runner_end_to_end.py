"""End-to-end integration tests for the update runner and data oracle.

Verifies:
1. Label isolation: Oracle strictly prohibits unpurchased pool rows or over-budget releases.
2. Weight ledger: Computes Equal, IW, MIS, and MIS split weights from source and pool features.
3. Batch tracking: SGD updates match ledger weights and record ESS and exposure accurately.
"""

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

from scripts.cifar_source_validation import validate_weighted_update as runner
from scripts.cifar_source_validation.validate_source import BATCH
from src.data import LabelOracle
from src.weights import weight_diagnostics

TRIAL, BUDGET = 6960, 4
ARMS = ("equal", "iw", "mis", "mis_split")


def _mock_png(rng):
    stream = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(stream, format="PNG")
    return stream.getvalue()


class RunnerEndToEndTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        root = Path(cls.folder.name)
        rng = np.random.default_rng(0)
        cls.source = np.arange(140)
        cls.pool = np.arange(140, 156)
        cls.evaluation = {"seen": np.arange(156, 160), "unseen": np.arange(160, 164)}
        cls.order = np.random.default_rng(TRIAL + 84000).permutation(cls.pool)
        labels = np.where(np.arange(164) % 2 == 0, 3, 7)
        labels[np.setdiff1d(cls.pool, cls.order[:BUDGET])] = 19  # Sentinel: never purchased
        cls.parquet = root / "train.parquet"
        pq.write_table(
            pa.table({
                "img": [{"bytes": _mock_png(rng), "path": None} for _ in range(164)],
                "coarse_label": labels,
                "fine_label": labels,
            }),
            cls.parquet,
        )
        run = root / "run"
        (run / "source_2000").mkdir(parents=True)
        torch.manual_seed(0)
        torch.save(resnet18(num_classes=2).state_dict(), run / "source_2000/best.pt")
        digest = hashlib.sha256(cls.parquet.read_bytes()).hexdigest()
        (run / "config.json").write_text(json.dumps({"trial": TRIAL, "train_parquet_sha256": digest}))
        np.savez(run / "development_ids.npz", source=cls.source)
        np.savez(root / "split_ids.npz", source_train=cls.source, source_validation=np.array([200, 201]))
        np.savez(
            root / "update.npz",
            input_rho_1_pool=cls.pool,
            seen_evaluation=cls.evaluation["seen"],
            unseen_evaluation=cls.evaluation["unseen"],
        )
        cls.output = root / "out"
        argv = [
            "runner", str(cls.parquet), str(root / "split_ids.npz"), str(root / "update.npz"),
            str(run / "source_2000/best.pt"), str(cls.output), "--rho", "1", "--budgets", str(BUDGET),
            "--rates", "0.001", "--steps", "2", "--arms", *ARMS, "--device", "cpu",
        ]
        cls.extracted = {}

        def recording_extract(data, ids, checkpoint, device):
            features = original(data, ids, checkpoint, device)
            cls.extracted.update(ids=np.array(ids), features=features)
            return features

        original = runner.extract_features
        with patch("sys.argv", argv), patch.object(runner, "extract_features", side_effect=recording_extract):
            runner.main()
        cls.budget_folder = cls.output / f"acquired_{BUDGET:04}"
        with (cls.budget_folder / "weight_ledger.csv").open() as stream:
            cls.ledger = list(csv.DictReader(stream))

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_labels_only_for_source_purchased_and_evaluation_rows(self):
        counts = json.loads((self.output / "label_access.json").read_text())
        self.assertEqual(counts, {"source": 140, "purchased": BUDGET, "development evaluation": 8})
        for arm in ARMS:
            self.assertTrue((self.budget_folder / "source_plus_acquired" / f"{arm}_lr_0.001" / "complete.json").exists())

    def test_densities_use_only_source_and_pool_features(self):
        np.testing.assert_array_equal(self.extracted["ids"], np.r_[self.source, self.pool])
        expected, logs, _ = runner.make_weights(
            self.extracted["features"], np.arange(140), np.arange(140, 156),
            np.searchsorted(self.extracted["ids"], self.order[:BUDGET]),
        )
        for arm in ARMS:
            values = np.array([float(row[arm]) for row in self.ledger])
            np.testing.assert_allclose(values, expected[arm], rtol=1e-9, atol=1e-12)
            self.assertAlmostEqual(values.mean(), 1.0, places=9, msg=arm)

    def test_ledger_ids_follow_source_then_acquisition_order(self):
        ids = np.array([int(row["image_id"]) for row in self.ledger])
        np.testing.assert_array_equal(ids, np.r_[self.source, self.order[:BUDGET]])
        self.assertEqual([row["group"] for row in self.ledger], ["source"] * 140 + ["acquired"] * BUDGET)

    def test_each_step_uses_the_ledger_weights_of_its_batch(self):
        acquired = np.arange(144) >= 140
        batches = torch.randperm(144, generator=torch.Generator().manual_seed(TRIAL + 95000)).split(BATCH)
        for arm in ARMS:
            weights = np.array([float(row[arm]) for row in self.ledger], dtype=np.float32)
            folder = self.budget_folder / "source_plus_acquired" / f"{arm}_lr_0.001"
            steps = [json.loads(line) for line in (folder / "steps.jsonl").read_text().splitlines()]
            self.assertEqual([s["rows"] for s in steps], [128, 16])
            for step, ids in zip(steps, batches):
                ids = ids.numpy()
                expected = weight_diagnostics(weights[ids], acquired[ids])
                self.assertEqual(step["acquired"], int(acquired[ids].sum()))
                self.assertAlmostEqual(step["weight_sum"], float(weights[ids].sum()), places=4)
                self.assertAlmostEqual(step["ess"], expected["ess"], places=4)
                self.assertTrue(np.isfinite(step["loss"]) and step["gradient_norm"] > 0)

    def test_full_update_records_global_and_group_ess(self):
        acquired = np.arange(144) >= 140
        for arm in ARMS:
            weights = np.array([float(row[arm]) for row in self.ledger])
            record = json.loads((self.budget_folder / "source_plus_acquired" / f"{arm}_lr_0.001" / "complete.json").read_text())["full_update"]
            for name, mask in (("source", ~acquired), ("acquired", acquired)):
                expected = weights[mask].sum() ** 2 / (weights[mask] ** 2).sum() / mask.sum()
                self.assertAlmostEqual(record[f"{name}_ess_share"], expected, places=5, msg=arm)
            self.assertAlmostEqual(record["ess_share"], weights.sum() ** 2 / (weights ** 2).sum() / 144, places=5)


class LabelOracleTests(unittest.TestCase):
    def test_refuses_unpurchased_pool_rows_and_over_budget_requests(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "labels.parquet"
            pq.write_table(pa.table({"coarse_label": np.arange(20)}), path)
            oracle = LabelOracle(
                path, "coarse_label", pool=np.arange(10, 20), budget=3,
                allowed_source=np.arange(5), allowed_evaluation=np.arange(5, 10),
            )
            np.testing.assert_array_equal(oracle.release([11, 12], "purchased"), [11, 12])
            with self.assertRaises(PermissionError):
                oracle.release([3], "purchased")  # not in pool
            with self.assertRaises(PermissionError):
                oracle.release([13, 14], "purchased")  # exceeds budget of 3
            with self.assertRaises(PermissionError):
                oracle.release([12], "source")  # pool row is not source
            self.assertEqual(oracle.counts(), {"source": 0, "purchased": 2, "development evaluation": 0})


if __name__ == "__main__":
    unittest.main()
