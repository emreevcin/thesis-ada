"""Step 5 start: implementation checks for the acquired-only update regime (RQ1), owner's five checks.

1. Label access: only purchased labels enter the acquired-only loss; no source image enters it.
2. Small batch: 25 rows with batch 128 give one 25-row batch per step; no empty step, no dropped batch.
3. Update length: the exposure of each image (optimiser steps whose loss included it) is recorded;
   128 steps mean 128 exposures per acquired image acquired-only, about 8 with 2,000 source rows.
4. Optimiser and BatchNorm: both regimes start from the same checkpoint and evaluation, with a fresh
   optimiser, frozen BatchNorm statistics and FP32.
5. Expected equality: acquired-only, Equal, IW, MIS and MIS split give the same loss and gradient.
"""

import io
import json
import os
import shutil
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

TRIAL, BUDGET, STEPS = 6960, 25, (1, 3)
ARMS = ("equal", "iw", "mis", "mis_split", "mis_raw512", "mis_split_raw512")
DEVICE = os.environ.get("ACQUIRED_CHECK_DEVICE", "cpu")


def png(rng):
    stream = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)).save(stream, format="PNG")
    return stream.getvalue()


class AcquiredOnlyWeightTests(unittest.TestCase):
    def test_every_arm_reduces_to_equal_with_no_source_rows(self):
        """Check 5 (formulas): with n_S = 0, beta = 1 and every arm is exactly one."""
        rng = np.random.default_rng(0)
        for scale, shift in ((1.0, 0.0), (50.0, -1e6), (1e-3, 700.0)):
            log_s, log_t = shift + scale * rng.normal(size=(2, 25))
            for arm, values in acquired_only_weights(log_s, log_t).items():
                np.testing.assert_array_equal(values, np.ones(25), err_msg=arm)
        # A row with p_S = 0 is fine (no source term); p_T = 0 leaves MIS undefined.
        np.testing.assert_array_equal(acquired_only_weights([-np.inf, 0.0], [0.0, 0.0])["mis"], [1, 1])
        with self.assertRaisesRegex(ValueError, "pool density is zero"):
            acquired_only_weights([0.0, 0.0], [0.0, -np.inf])


class AcquiredOnlyRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if DEVICE not in ("cpu", "cuda"):
            raise ValueError("ACQUIRED_CHECK_DEVICE must be cpu or cuda")
        if DEVICE == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA verification requested but CUDA is unavailable")
        cls.folder = tempfile.TemporaryDirectory()
        root = Path(cls.folder.name)
        rng = np.random.default_rng(1)
        cls.source, cls.pool = np.arange(140), np.arange(140, 170)
        evaluation = {"seen": np.arange(170, 174), "unseen": np.arange(174, 178)}
        cls.order = np.random.default_rng(TRIAL + 84000).permutation(cls.pool)
        cls.purchased = cls.order[:BUDGET]
        cls.labels = np.where(np.arange(178) % 2 == 0, 3, 7)
        cls.labels[np.setdiff1d(cls.pool, cls.purchased)] = 19  # never purchased: must never be released
        cls.images = [png(rng) for _ in range(178)]
        cls.parquet = root / "train.parquet"
        pq.write_table(pa.table({"img": [{"bytes": b, "path": None} for b in cls.images],
                                 "coarse_label": cls.labels, "fine_label": cls.labels}), cls.parquet)
        run = root / "run"
        (run / "source_2000").mkdir(parents=True)
        torch.manual_seed(0)
        model = resnet18(num_classes=2)
        model.train()
        with torch.no_grad():  # non-trivial BatchNorm running statistics before they are frozen
            model(torch.rand(16, 3, 112, 112))
        torch.save(model.state_dict(), run / "source_2000/best.pt")
        import hashlib
        digest = hashlib.sha256(cls.parquet.read_bytes()).hexdigest()
        (run / "config.json").write_text(json.dumps({"trial": TRIAL, "train_parquet_sha256": digest}))
        np.savez(run / "development_ids.npz", source=cls.source)
        np.savez(root / "split_ids.npz", source_train=cls.source, source_validation=np.array([300, 301]))
        np.savez(root / "update.npz", input_rho_1_pool=cls.pool, seen_evaluation=evaluation["seen"],
                 unseen_evaluation=evaluation["unseen"])
        cls.output = root / "out"
        argv = ["runner", str(cls.parquet), str(root / "split_ids.npz"), str(root / "update.npz"),
                str(run / "source_2000/best.pt"), str(cls.output), "--rho", "1", "--budgets", str(BUDGET),
                "--rates", "0.001", "--steps", *map(str, STEPS), "--arms", *ARMS, "--device", DEVICE,
                "--regimes", "source_plus_acquired", "acquired_only"]
        cls.calls = []
        original = runner.trajectory

        def recording(initial, x, y, acquired, weights, *args, **kwargs):
            cls.calls.append(dict(output=args[3], x=x.clone(), y=y.clone(), acquired=np.array(acquired),
                                  weights=np.array(weights)))
            return original(initial, x, y, acquired, weights, *args, **kwargs)

        with patch("sys.argv", argv), patch.object(runner, "trajectory", side_effect=recording):
            runner.main()
        cls.budget = cls.output / f"acquired_{BUDGET:04}"

    @classmethod
    def tearDownClass(cls):
        if os.environ.get("ACQUIRED_CHECK_OUTPUT"):
            destination = Path(os.environ["ACQUIRED_CHECK_OUTPUT"])
            shutil.copytree(cls.folder.name, destination)
            (destination / "hardware.json").write_text(json.dumps(dict(
                device=DEVICE, torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(),
                gpu=torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
                deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                replay_rtol=1e-5, replay_atol=1e-6), indent=2))
        cls.folder.cleanup()

    def run_folder(self, regime, arm):
        return self.budget / regime / f"{arm}_lr_0.001"

    def steps(self, regime, arm):
        return [json.loads(line) for line in (self.run_folder(regime, arm) / "steps.jsonl").read_text().splitlines()]

    def test_all_runs_completed(self):
        for regime in runner.REGIMES:
            for arm in ARMS:
                self.assertTrue((self.run_folder(regime, arm) / "complete.json").exists(), (regime, arm))
                self.assertFalse((self.run_folder(regime, arm) / "failure.json").exists(), (regime, arm))

    def test_1_only_purchased_labels_and_images_enter_the_acquired_only_loss(self):
        counts = json.loads((self.output / "label_access.json").read_text())
        self.assertEqual(counts["purchased"], BUDGET)  # the 5 unpurchased pool labels (19) were never released
        pixels = torch.from_numpy(np.stack([np.asarray(Image.open(io.BytesIO(self.images[i])).convert("RGB"))
                                            for i in self.purchased])).permute(0, 3, 1, 2).float() / 255
        expected_y = torch.as_tensor(np.searchsorted([3, 7], self.labels[self.purchased]))
        only = [c for c in self.calls if c["output"].parent.name == "acquired_only"]
        self.assertEqual(len(only), len(ARMS))
        for call in only:
            self.assertTrue(torch.equal(call["x"], pixels))  # exactly the purchased images, in acquisition order
            self.assertTrue(torch.equal(call["y"], expected_y))
            self.assertTrue(call["acquired"].all() and len(call["acquired"]) == BUDGET)
        for arm in ARMS:
            self.assertTrue(all(s["rows"] == s["acquired"] == BUDGET for s in self.steps("acquired_only", arm)))
            saved = np.load(self.run_folder("acquired_only", arm) / "exposure.npz")
            self.assertEqual(len(saved["exposure"]), BUDGET)
            self.assertTrue(saved["acquired"].all())

    def test_2_small_budget_uses_every_row_and_keeps_the_short_batch(self):
        for arm in ARMS:
            self.assertEqual([s["rows"] for s in self.steps("acquired_only", arm)], [BUDGET] * max(STEPS))
            # 140 + 25 = 165 rows: a 128-row batch, then the short 37-row batch is kept, then a new pass.
            self.assertEqual([s["rows"] for s in self.steps("source_plus_acquired", arm)], [128, 37, 128])

    def test_3_exposure_is_recorded_per_group(self):
        for arm in ARMS:
            only = json.loads((self.run_folder("acquired_only", arm) / "complete.json").read_text())
            self.assertEqual((only["exposure"]["acquired_exposure_min"], only["exposure"]["acquired_exposure_max"]),
                             (max(STEPS), max(STEPS)))
            self.assertIsNone(only["exposure"]["source_exposure_mean"])
            both = json.loads((self.run_folder("source_plus_acquired", arm) / "complete.json").read_text())
            saved = np.load(self.run_folder("source_plus_acquired", arm) / "exposure.npz")
            self.assertEqual(saved["exposure"].sum(), sum(s["rows"] for s in self.steps("source_plus_acquired", arm)))
            self.assertAlmostEqual(both["exposure"]["acquired_exposure_mean"],
                                   saved["exposure"][saved["acquired"]].mean())
            evaluations = [json.loads(line) for line in
                           (self.run_folder("acquired_only", arm) / "evaluations.jsonl").read_text().splitlines()]
            self.assertEqual([e["acquired_exposure_mean"] for e in evaluations], [0, 1, 3])

    def test_4_same_start_fresh_optimiser_frozen_batchnorm_fp32(self):
        hashes, start = set(), {}
        for regime in runner.REGIMES:
            for arm in ARMS:
                folder = self.run_folder(regime, arm)
                hashes.add(json.loads((folder / "complete.json").read_text())["initial_parameter_sha256"])
                evaluations = [json.loads(line) for line in (folder / "evaluations.jsonl").read_text().splitlines()]
                self.assertTrue(all(e["bn_buffers_unchanged"] for e in evaluations))
                for group in ("seen", "unseen"):
                    start.setdefault(group, np.load(folder / f"{group}_step_0000.npz")["logits"])
                    np.testing.assert_array_equal(np.load(folder / f"{group}_step_0000.npz")["logits"], start[group])
        self.assertEqual(len(hashes), 1)  # one checkpoint for every regime and arm
        metadata = json.loads((self.output / "metadata.json").read_text())
        self.assertEqual((metadata["precision"], metadata["tf32"], metadata["regimes"]),
                         ("FP32", False, ["source_plus_acquired", "acquired_only"]))
        self.assertEqual(metadata["device"], DEVICE)
        self.assertTrue(metadata["deterministic_algorithms"])
        self.assertFalse(metadata["cudnn_benchmark"])

    def test_same_seed_and_checkpoint_replay(self):
        """Fresh optimiser/model, identical input tensors: compare all step logs and saved logits."""
        call = next(c for c in self.calls if c["output"] == self.run_folder("acquired_only", "equal"))
        model = runner.load_checkpoint(Path(self.folder.name) / "run/source_2000/best.pt", DEVICE)
        evaluation = {g: np.arange(170, 174) if g == "seen" else np.arange(174, 178)
                      for g in ("seen", "unseen")}
        eval_x = {g: torch.from_numpy(np.stack([
            np.asarray(Image.open(io.BytesIO(self.images[i])).convert("RGB")) for i in ids
        ])).permute(0, 3, 1, 2).float() / 255 for g, ids in evaluation.items()}
        eval_y = {g: torch.tensor(np.searchsorted([3, 7], self.labels[ids])) for g, ids in evaluation.items()}
        output = self.budget / "replay_equal"
        runner.trajectory(model, call["x"], call["y"], call["acquired"], call["weights"],
                          eval_x, eval_y, DEVICE, output, rate=.001, milestones=STEPS,
                          seed=TRIAL + 95000, rho=1., stop_file=Path(self.folder.name) / "STOP")
        reference = self.run_folder("acquired_only", "equal")
        replay = [json.loads(s) for s in (output / "steps.jsonl").read_text().splitlines()]
        original = self.steps("acquired_only", "equal")
        for field in ("loss", "gradient_norm", "weight_sum", "ess", "acquired_share"):
            np.testing.assert_allclose([s[field] for s in replay], [s[field] for s in original],
                                       rtol=1e-5, atol=1e-6, err_msg=field)
        for group in evaluation:
            for step in (0, *STEPS):
                name = f"{group}_step_{step:04}.npz"
                np.testing.assert_allclose(np.load(output / name)["logits"],
                                           np.load(reference / name)["logits"], rtol=1e-5, atol=1e-6)
        first = json.loads((reference / "complete.json").read_text())
        second = json.loads((output / "complete.json").read_text())
        self.assertEqual(first["initial_parameter_sha256"], second["initial_parameter_sha256"])

    def test_5_acquired_only_arms_give_identical_losses_gradients_and_models(self):
        """Arms run one after another; bitwise equality also shows no optimiser state carries over."""
        reference_steps = self.steps("acquired_only", "equal")
        reference_logits = np.load(self.run_folder("acquired_only", "equal") / f"unseen_step_{max(STEPS):04}.npz")
        for call in self.calls:
            if call["output"].parent.name == "acquired_only":
                np.testing.assert_array_equal(call["weights"], np.ones(BUDGET))
        for arm in ARMS[1:]:
            steps = self.steps("acquired_only", arm)
            self.assertEqual([(s["loss"], s["gradient_norm"]) for s in steps],
                             [(s["loss"], s["gradient_norm"]) for s in reference_steps], arm)
            logits = np.load(self.run_folder("acquired_only", arm) / f"unseen_step_{max(STEPS):04}.npz")
            np.testing.assert_array_equal(logits["logits"], reference_logits["logits"], err_msg=arm)
        # Negative control: with source rows the arms do differ.
        self.assertNotEqual(self.steps("source_plus_acquired", "equal")[0]["loss"],
                            self.steps("source_plus_acquired", "mis")[0]["loss"])


class ExposureAtTheOwnersExampleTests(unittest.TestCase):
    """Check 3 at the stated scale: 128 steps, batch 128, 25 acquired images, with and without 2,000 source."""

    def test_exposure_per_acquired_image(self):
        torch.manual_seed(0)
        model = torch.nn.Sequential(torch.nn.BatchNorm2d(3), torch.nn.AdaptiveAvgPool2d(4), torch.nn.Flatten(),
                                    torch.nn.Linear(48, 5)).eval()
        eval_x = {g: torch.rand(4, 3, 32, 32) for g in ("seen", "unseen")}
        eval_y = {g: torch.zeros(4, dtype=torch.long) for g in eval_x}
        results = {}
        with tempfile.TemporaryDirectory() as folder:
            for name, n_source in (("acquired_only", 0), ("source_plus_acquired", 2000)):
                n = n_source + 25
                acquired = np.arange(n) >= n_source
                runner.trajectory(model, torch.rand(n, 3, 32, 32), torch.randint(0, 5, (n,)), acquired,
                                  np.ones(n), eval_x, eval_y, "cpu", Path(folder) / name, rate=1e-3,
                                  milestones=[128], seed=TRIAL + 95000, rho=1.0, stop_file=Path(folder) / "STOP")
                saved = np.load(Path(folder) / name / "exposure.npz")
                results[name] = saved["exposure"][saved["acquired"]]
                rows = [json.loads(line)["rows"] for line in (Path(folder) / name / "steps.jsonl").read_text().splitlines()]
                self.assertEqual(len(rows), 128)
                self.assertEqual(sum(rows), saved["exposure"].sum())
        np.testing.assert_array_equal(results["acquired_only"], 128)
        # 128 x 128 = 16,384 row uses over 2,025 rows: about 8.1 passes, so about 8 uses per acquired image.
        self.assertTrue(7 <= results["source_plus_acquired"].mean() <= 9, results["source_plus_acquired"].mean())


if __name__ == "__main__":
    unittest.main()
