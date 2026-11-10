"""Known-answer tests for the rerun safeguards added on 10 November 2026.

Each test reproduces one failure that occurred or was found in the confirmation campaign:
  - yielding the GPU (STOP) used to mark the interrupted trajectory as failed for good;
  - complete.json used to be written before the test logits, so an interruption could skip them;
  - two processes wrote into one package folder and mixed 888 trajectories;
  - the test-inference routine used different preprocessing from evaluate();
  - the official-test scorer derived seen fine types from the source set (wrong for k = 10, 20).
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from scripts.cifar_source_validation import validate_weighted_update as vwu
from scripts.cifar_source_validation.validate_source import evaluate
from scripts.confirmation import run_unified_update as ruu
from scripts.confirmation.score_official_test import score_test_logits_for_condition
from scripts.importance_weighting.check_cifar_density import sha256
from tests.test_checkpoint_reproducibility import _nonzero_bn_resnet, _write_synthetic_parquet


def _package_inputs(root: Path):
    rng = np.random.default_rng(7)
    train_pq, test_pq = root / "train.parquet", root / "test.parquet"
    _write_synthetic_parquet(train_pq, 45, rng, n_classes=5)
    _write_synthetic_parquet(test_pq, 8, rng, n_classes=5)
    ckpt_run = root / "source_run"
    (ckpt_run / "source_2000").mkdir(parents=True)
    ckpt_path = ckpt_run / "source_2000" / "best.pt"
    torch.save(_nonzero_bn_resnet(seed=19, num_classes=5).state_dict(), ckpt_path)
    (ckpt_run / "config.json").write_text(json.dumps({"train_parquet_sha256": sha256(train_pq)}))
    split_manifest, update_manifest = root / "split_ids.npz", root / "update_ids.npz"
    np.savez(split_manifest, source_train=np.arange(0, 15), source_validation=np.arange(15, 20),
             test_inventory=np.arange(50000, 50008))
    np.savez(update_manifest, input_rho_0_pool=np.arange(20, 35), seen_evaluation=np.arange(35, 40),
             unseen_evaluation=np.arange(40, 45))
    return dict(train_parquet=train_pq, source_manifest=split_manifest, update_manifest=update_manifest,
                checkpoint=ckpt_path, trial=76960, condition="input_rho_0", explicit_budgets=[4],
                methods=("random",), regimes=("source_plus_acquired", "acquired_only"), arms=("equal", "mis"),
                rate=0.001, milestones=(2,), device="cpu", test_parquet=test_pq)


class StopIsNotAFailureTests(unittest.TestCase):
    def tearDown(self):
        vwu.STOP_SIGNAL["requested"] = False

    def test_stop_leaves_no_failure_and_resume_finishes_every_trajectory(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            kwargs = _package_inputs(root)
            out, stop = root / "pkg", root / "STOP"
            real_trajectory = ruu.trajectory
            calls = {"n": 0}

            def stop_during_second(*args, **kw):
                calls["n"] += 1
                if calls["n"] == 2:
                    stop.touch()  # the owner asks for the GPU while trajectory 2 is training
                return real_trajectory(*args, **kw)

            ruu.trajectory = stop_during_second
            try:
                with self.assertRaises(vwu.StopRequested):
                    ruu.run_unified_package(output=out, resume=True, stop_file=stop, **kwargs)
            finally:
                ruu.trajectory = real_trajectory
            self.assertEqual(list(out.rglob("failure.json")), [])
            self.assertEqual(len(list(out.rglob("complete.json"))), 1)
            # no partial trajectory folder survives, and the package lock was released
            for traj in out.rglob("*_lr_0.001"):
                self.assertTrue((traj / "complete.json").exists(), traj)
            self.assertFalse((out / ".package.lock").exists())

            stop.unlink()
            summary = ruu.run_unified_package(output=out, resume=True, stop_file=stop, **kwargs)
            self.assertEqual([r["status"] for r in summary], ["complete"] * 3)
            self.assertEqual(len(list(out.rglob("complete.json"))), 3)
            self.assertEqual(list(out.rglob("failure.json")), [])

    def test_sigterm_flag_stops_like_the_stop_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            kwargs = _package_inputs(root)
            vwu.STOP_SIGNAL["requested"] = True
            with self.assertRaises(vwu.StopRequested):
                ruu.run_unified_package(output=root / "pkg", resume=True, stop_file=root / "STOP", **kwargs)
            self.assertEqual(list((root / "pkg").rglob("failure.json")), [])


class CompletionOrderTests(unittest.TestCase):
    def test_complete_json_is_last_and_names_the_test_logits(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            kwargs = _package_inputs(root)
            out = root / "pkg"
            ruu.run_unified_package(output=out, resume=True, stop_file=root / "STOP", **kwargs)
            for complete in out.rglob("complete.json"):
                info = json.loads(complete.read_text())
                logits_file = complete.parent / info["test_inventory_logits"]
                self.assertTrue(logits_file.exists())
                with np.load(logits_file) as saved:
                    self.assertEqual(saved["logits"].shape, (8, 5))
                    self.assertEqual(sum(info["test_predicted_class_counts"]), 8)
                self.assertEqual(info["inference_guard_max_abs_diff"], 0.0)
                self.assertGreaterEqual(complete.stat().st_mtime_ns, logits_file.stat().st_mtime_ns)
                self.assertIn("host", info["provenance"]["device_identity"])
                self.assertEqual(len(info["provenance"]["code_tree_sha256"]), 64)

    def test_missing_test_logits_are_regenerated_on_resume(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            kwargs = _package_inputs(root)
            out = root / "pkg"
            ruu.run_unified_package(output=out, resume=True, stop_file=root / "STOP", **kwargs)
            victim = sorted(out.rglob("test_inventory_logits_step_0002.npz"))[0]
            before = np.load(victim)["logits"].copy()
            victim.unlink()
            self.assertFalse(ruu.trajectory_is_complete(victim.parent, True, (2,)))
            self.assertTrue(ruu.trajectory_is_complete(victim.parent, False, (2,)))
            ruu.run_unified_package(output=out, resume=True, stop_file=root / "STOP", **kwargs)
            self.assertTrue(victim.exists())
            np.testing.assert_array_equal(np.load(victim)["logits"], before)

    def test_failure_in_finalise_leaves_no_complete_json(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            kwargs = _package_inputs(root)
            out = root / "pkg"
            real = ruu._forward_image_batch_logits

            def broken(model, images, device):  # the 10 November bug: no resize, no normalisation
                model.eval()
                with torch.no_grad():
                    logits = model(images.to(device)).cpu().numpy().astype(np.float32)
                return logits, "0" * 64

            ruu._forward_image_batch_logits = broken
            try:
                with self.assertRaises(ruu.InferenceGuardError):  # fatal: the run stops at the first trajectory
                    ruu.run_unified_package(output=out, resume=True, stop_file=root / "STOP", **kwargs)
            finally:
                ruu._forward_image_batch_logits = real
            self.assertEqual(list(out.rglob("complete.json")), [])
            self.assertEqual(list(out.rglob("test_inventory_logits_step_*.npz")), [])
            self.assertEqual(len(list(out.rglob("failure.json"))), 1)


class InferenceRoutineTests(unittest.TestCase):
    def test_test_inference_routine_equals_evaluate_bit_for_bit(self):
        rng = np.random.default_rng(3)
        model = _nonzero_bn_resnet(seed=5, num_classes=5)
        x = torch.from_numpy(rng.uniform(0, 1, size=(9, 3, 32, 32)).astype(np.float32))
        y = torch.zeros(9, dtype=torch.long)
        with tempfile.TemporaryDirectory() as td:
            evaluate(model, x, y, "cpu", logits_path=Path(td) / "e.npz")
            reference = np.load(Path(td) / "e.npz")["logits"]
        logits, _ = ruu._forward_image_batch_logits(model, x, "cpu")
        self.assertEqual(float(np.abs(logits - reference).max()), 0.0)
        with torch.no_grad():
            raw = model(x).numpy()
        self.assertGreater(float(np.abs(raw - reference).max()), ruu.INFERENCE_GUARD_TOLERANCE)


class PackageLockTests(unittest.TestCase):
    def test_second_writer_is_refused_and_dead_owner_is_replaced(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            lock = ruu.acquire_package_lock(out)
            with self.assertRaises(ruu.PackageLocked):
                ruu.acquire_package_lock(out)
            ruu.release_package_lock(lock)
            self.assertFalse(lock.exists())

            import socket
            import subprocess
            import sys
            dead = subprocess.Popen([sys.executable, "-c", "pass"])
            dead.wait()
            lock.write_text(json.dumps(dict(host=socket.gethostname(), pid=dead.pid)))
            lock = ruu.acquire_package_lock(out)
            self.assertEqual(json.loads(lock.read_text())["pid"], os.getpid())
            ruu.release_package_lock(lock)

            lock.write_text(json.dumps(dict(host="another-host", pid=1)))
            with self.assertRaises(ruu.PackageLocked):
                ruu.acquire_package_lock(out)

    def test_locked_package_is_not_touched(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            kwargs = _package_inputs(root)
            out = root / "pkg"
            out.mkdir()
            (out / ".package.lock").write_text(json.dumps(dict(host="another-host", pid=1)))
            with self.assertRaises(ruu.PackageLocked):
                ruu.run_unified_package(output=out, resume=True, stop_file=root / "STOP", **kwargs)
            self.assertEqual(sorted(p.name for p in out.iterdir()), [".package.lock"])


class ScorerSeenTypesTests(unittest.TestCase):
    def _design(self, unseen_in_source):
        # 5 classes x 4 fine types (2 seen, 2 unseen); fine id = 4 * class + j, seen j in {0, 1}
        classes = np.array([1, 2, 6, 7, 15])
        fine_of = lambda c_idx, j: 4 * c_idx + j
        coarse, fine = [], []

        def add(c_idx, j, n):
            start = len(coarse)
            coarse.extend([classes[c_idx]] * n)
            fine.extend([fine_of(c_idx, j)] * n)
            return list(range(start, start + n))

        source, dev_seen, test = [], [], []
        for c_idx in range(5):
            for j in (0, 1):
                source += add(c_idx, j, 3)
                dev_seen += add(c_idx, j, 2)
            if unseen_in_source:
                for j in (2, 3):
                    source += add(c_idx, j, 1)
        while len(coarse) < 50000:
            coarse.append(0)
            fine.append(99)
        for c_idx in range(5):
            for j in (2, 3):  # rho = 1 test: unseen fine types only
                test += add(c_idx, j, 2)
        coarse, fine = np.array(coarse), np.array(fine)
        test = np.array(test)
        manifest = dict(source_train=np.array(source), target_development_seen=np.array(dev_seen), rho_1_test=test)
        logits = np.full((len(test), 5), -5.0)
        y = np.searchsorted(classes, coarse[test])
        logits[np.arange(len(test)), y] = 5.0
        logits[0] = [5.0, -5.0, -5.0, -5.0, -5.0]
        logits[-1] = [5.0, -5.0, -5.0, -5.0, -5.0]  # one wrong prediction
        return test, logits, manifest, coarse, fine

    def test_exposure_does_not_turn_unseen_test_images_into_seen(self):
        for unseen_in_source in (False, True):
            test, logits, manifest, coarse, fine = self._design(unseen_in_source)
            out = score_test_logits_for_condition(test, logits, manifest, coarse, fine, "input_rho_1", 76960)
            self.assertIsNone(out["seen_accuracy"])
            self.assertAlmostEqual(out["unseen_accuracy"], 19 / 20)
            self.assertAlmostEqual(out["target_accuracy"], 19 / 20)


if __name__ == "__main__":
    unittest.main()
