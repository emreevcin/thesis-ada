"""Unit tests for the acquired-only (AO) update regime.

Verifies:
1. Weight formula reduction: With no source rows, all arms reduce to unit weights.
2. Label access isolation: Acquired-only loss uses only purchased target rows, zero source images.
3. Batch preservation: Small budgets keep short batches without dropping rows.
4. Model state: Fresh optimizer, frozen BatchNorm statistics, deterministic replay.
5. Arm equivalence: All weighting arms produce identical loss and gradients under AO.
"""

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
from src.weights import acquired_only_weights

TRIAL, BUDGET, STEPS = 6960, 25, (1, 2)
ARMS = ("equal", "iw", "mis")


def _mock_png(rng):
    stream = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(stream, format="PNG")
    return stream.getvalue()


class AcquiredOnlyWeightTests(unittest.TestCase):
    def test_every_arm_reduces_to_equal_with_no_source_rows(self):
        rng = np.random.default_rng(0)
        for scale, shift in ((1.0, 0.0), (50.0, -1e6), (1e-3, 700.0)):
            log_s, log_t = shift + scale * rng.normal(size=(2, 25))
            for arm, values in acquired_only_weights(log_s, log_t).items():
                np.testing.assert_array_equal(values, np.ones(25), err_msg=arm)

        np.testing.assert_array_equal(acquired_only_weights([-np.inf, 0.0], [0.0, 0.0])["mis"], [1, 1])
        with self.assertRaisesRegex(ValueError, "pool density is zero"):
            acquired_only_weights([0.0, 0.0], [0.0, -np.inf])


class AcquiredOnlyRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        root = Path(cls.folder.name)
        rng = np.random.default_rng(1)
        cls.source, cls.pool = np.arange(140), np.arange(140, 170)
        evaluation = {"seen": np.arange(170, 174), "unseen": np.arange(174, 178)}
        cls.order = np.random.default_rng(TRIAL + 84000).permutation(cls.pool)
        cls.purchased = cls.order[:BUDGET]
        cls.labels = np.where(np.arange(178) % 2 == 0, 3, 7)
        cls.labels[np.setdiff1d(cls.pool, cls.purchased)] = 19  # Sentinel: never purchased
        cls.images = [_mock_png(rng) for _ in range(178)]
        cls.parquet = root / "train.parquet"
        pq.write_table(
            pa.table({
                "img": [{"bytes": b, "path": None} for b in cls.images],
                "coarse_label": cls.labels,
                "fine_label": cls.labels,
            }),
            cls.parquet,
        )
        run = root / "run"
        (run / "source_2000").mkdir(parents=True)
        torch.manual_seed(0)
        model = resnet18(num_classes=2)
        model.train()
        with torch.no_grad():
            model(torch.rand(8, 3, 32, 32))
        torch.save(model.state_dict(), run / "source_2000/best.pt")

        import hashlib
        digest = hashlib.sha256(cls.parquet.read_bytes()).hexdigest()
        (run / "config.json").write_text(json.dumps({"trial": TRIAL, "train_parquet_sha256": digest}))
        np.savez(run / "development_ids.npz", source=cls.source)
        np.savez(root / "split_ids.npz", source_train=cls.source, source_validation=np.array([300, 301]))
        np.savez(
            root / "update.npz",
            input_rho_1_pool=cls.pool,
            seen_evaluation=evaluation["seen"],
            unseen_evaluation=evaluation["unseen"],
        )
        cls.output = root / "out"
        argv = [
            "runner", str(cls.parquet), str(root / "split_ids.npz"), str(root / "update.npz"),
            str(run / "source_2000/best.pt"), str(cls.output), "--rho", "1", "--budgets", str(BUDGET),
            "--rates", "0.001", "--steps", *map(str, STEPS), "--arms", *ARMS, "--device", "cpu",
            "--regimes", "source_plus_acquired", "acquired_only",
        ]
        cls.calls = []
        original = runner.trajectory

        def recording(initial, x, y, acquired, weights, *args, **kwargs):
            cls.calls.append(dict(
                output=args[3], x=x.clone(), y=y.clone(),
                acquired=np.array(acquired), weights=np.array(weights),
            ))
            return original(initial, x, y, acquired, weights, *args, **kwargs)

        with patch("sys.argv", argv), patch.object(runner, "trajectory", side_effect=recording):
            runner.main()
        cls.budget = cls.output / f"acquired_{BUDGET:04}"

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def run_folder(self, regime, arm):
        return self.budget / regime / f"{arm}_lr_0.001"

    def steps(self, regime, arm):
        return [json.loads(line) for line in (self.run_folder(regime, arm) / "steps.jsonl").read_text().splitlines()]

    def test_all_runs_completed(self):
        for regime in runner.REGIMES:
            for arm in ARMS:
                self.assertTrue((self.run_folder(regime, arm) / "complete.json").exists())
                self.assertFalse((self.run_folder(regime, arm) / "failure.json").exists())

    def test_purchased_labels_and_images_isolation(self):
        counts = json.loads((self.output / "label_access.json").read_text())
        self.assertEqual(counts["purchased"], BUDGET)
        only = [c for c in self.calls if c["output"].parent.name == "acquired_only"]
        self.assertEqual(len(only), len(ARMS))
        for call in only:
            self.assertEqual(len(call["x"]), BUDGET)
            self.assertTrue(call["acquired"].all())
        for arm in ARMS:
            self.assertTrue(all(s["rows"] == s["acquired"] == BUDGET for s in self.steps("acquired_only", arm)))

    def test_batching_preserves_short_batches(self):
        for arm in ARMS:
            self.assertEqual([s["rows"] for s in self.steps("acquired_only", arm)], [BUDGET] * max(STEPS))
            # 140 source + 25 acquired = 165: batch 128, then 37-row batch
            self.assertEqual([s["rows"] for s in self.steps("source_plus_acquired", arm)], [128, 37])

    def test_exposure_recorded_per_group(self):
        for arm in ARMS:
            only = json.loads((self.run_folder("acquired_only", arm) / "complete.json").read_text())
            self.assertEqual(only["exposure"]["acquired_exposure_min"], max(STEPS))
            self.assertIsNone(only["exposure"]["source_exposure_mean"])

    def test_initialization_and_frozen_batchnorm(self):
        hashes = set()
        for regime in runner.REGIMES:
            for arm in ARMS:
                folder = self.run_folder(regime, arm)
                hashes.add(json.loads((folder / "complete.json").read_text())["initial_parameter_sha256"])
                evaluations = [json.loads(line) for line in (folder / "evaluations.jsonl").read_text().splitlines()]
                self.assertTrue(all(e["bn_buffers_unchanged"] for e in evaluations))
        self.assertEqual(len(hashes), 1)

    def test_deterministic_replay(self):
        call = next(c for c in self.calls if c["output"] == self.run_folder("acquired_only", "equal"))
        model = runner.load_checkpoint(Path(self.folder.name) / "run/source_2000/best.pt", "cpu")
        eval_x = {"seen": torch.rand(4, 3, 32, 32), "unseen": torch.rand(4, 3, 32, 32)}
        eval_y = {g: torch.zeros(4, dtype=torch.long) for g in eval_x}
        output = self.budget / "replay_equal"
        runner.trajectory(
            model, call["x"], call["y"], call["acquired"], call["weights"],
            eval_x, eval_y, "cpu", output, rate=0.001, milestones=STEPS,
            seed=TRIAL + 95000, rho=1.0, stop_file=Path(self.folder.name) / "STOP",
        )
        replay = [json.loads(s) for s in (output / "steps.jsonl").read_text().splitlines()]
        original = self.steps("acquired_only", "equal")
        for field in ("loss", "gradient_norm", "weight_sum", "ess", "acquired_share"):
            np.testing.assert_allclose(
                [s[field] for s in replay], [s[field] for s in original],
                rtol=1e-5, atol=1e-6, err_msg=field,
            )

    def test_acquired_only_arms_equivalence(self):
        ref_steps = self.steps("acquired_only", "equal")
        ref_logits = np.load(self.run_folder("acquired_only", "equal") / f"unseen_step_{max(STEPS):04}.npz")
        for arm in ARMS[1:]:
            steps = self.steps("acquired_only", arm)
            self.assertEqual(
                [(s["loss"], s["gradient_norm"]) for s in steps],
                [(s["loss"], s["gradient_norm"]) for s in ref_steps],
                arm,
            )
            logits = np.load(self.run_folder("acquired_only", arm) / f"unseen_step_{max(STEPS):04}.npz")
            np.testing.assert_array_equal(logits["logits"], ref_logits["logits"], err_msg=arm)


if __name__ == "__main__":
    unittest.main()
