"""End-to-end tests for final model checkpoint persistence, metadata completeness, and bit-identical inference."""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from torchvision.models import resnet18

from scripts.cifar_source_validation.validate_source import evaluate
from scripts.cifar_source_validation.validate_weighted_update import (
    PREPROCESSING_CONFIG,
    load_saved_model_checkpoint,
    trajectory,
)
from scripts.confirmation.run_unified_update import (
    recompute_test_inventory_logits_from_checkpoint,
    run_unified_package,
)
from scripts.confirmation.verify_checkpoint_inference import verify_package_checkpoints
from scripts.importance_weighting.check_cifar_density import sha256


def _png_bytes(seed_arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(seed_arr.astype(np.uint8), mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def _write_synthetic_parquet(path: Path, n_rows: int, rng: np.random.Generator, n_classes: int = 5) -> None:
    imgs = [dict(bytes=_png_bytes(rng.integers(0, 256, size=(32, 32, 3)))) for _ in range(n_rows)]
    coarse = [int(i % n_classes) for i in range(n_rows)]
    fine = [int(i % (n_classes * 2)) for i in range(n_rows)]
    table = pa.table({"img": imgs, "coarse_label": coarse, "fine_label": fine})
    pq.write_table(table, path)


def _nonzero_bn_resnet(seed: int = 7, num_classes: int = 5):
    torch.manual_seed(seed)
    model = resnet18(weights=None, num_classes=num_classes)
    for mod in model.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.running_mean.normal_(mean=0.1, std=0.2)
            mod.running_var.uniform_(0.5, 1.5)
    model.eval()
    return model


class CheckpointReproducibilityTests(unittest.TestCase):
    def test_trajectory_persists_checkpoint_and_reproduces_eval_logits(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "traj"
            rng = np.random.default_rng(123)
            model = _nonzero_bn_resnet(seed=11, num_classes=5)
            x = torch.from_numpy(rng.uniform(0.0, 1.0, size=(12, 3, 32, 32)).astype(np.float32))
            y = torch.tensor([i % 5 for i in range(12)], dtype=torch.long)
            acq = np.array([i >= 8 for i in range(12)], dtype=bool)
            weights = np.linspace(0.5, 1.5, 12, dtype=np.float32)
            eval_x = {
                "seen": torch.from_numpy(rng.uniform(0.0, 1.0, size=(6, 3, 32, 32)).astype(np.float32)),
                "unseen": torch.from_numpy(rng.uniform(0.0, 1.0, size=(6, 3, 32, 32)).astype(np.float32)),
            }
            eval_y = {
                "seen": torch.tensor([0, 1, 2, 3, 4, 0], dtype=torch.long),
                "unseen": torch.tensor([1, 2, 3, 4, 0, 1], dtype=torch.long),
            }

            trajectory(
                model,
                x,
                y,
                acq,
                weights,
                eval_x,
                eval_y,
                "cpu",
                out_dir,
                rate=0.001,
                milestones=[2],
                seed=4242,
                rho=0.0,
                stop_file=root / "STOP_NONE",
                condition="input_rho_0",
                trial=76960,
                extra_complete={"method": "random", "arm": "equal"},
                extra_checkpoint_meta={"source_checkpoint_sha256": "abc123"},
            )

            ckpt_path = out_dir / "final_model_step_0002.pt"
            self.assertTrue(ckpt_path.exists())
            complete = json.loads((out_dir / "complete.json").read_text())
            self.assertEqual(complete["final_checkpoint"], "final_model_step_0002.pt")
            self.assertEqual(complete["final_checkpoint_sha256"], sha256(ckpt_path))
            self.assertEqual(complete["final_checkpoint_bytes"], ckpt_path.stat().st_size)
            self.assertEqual(complete["seed"], 4242)
            self.assertEqual(complete["preprocessing"], PREPROCESSING_CONFIG)
            self.assertEqual(complete["training_config"]["optimizer"], "SGD")
            self.assertEqual(complete["training_config"]["rate"], 0.001)
            self.assertEqual(complete["provenance"]["source_checkpoint_sha256"], "abc123")
            for k in (
                "weights_sha256",
                "acquired_sha256",
                "batch_order_sha256",
                "augmentation_sha256",
                "initial_parameter_sha256",
                "final_parameter_sha256",
            ):
                self.assertIn(k, complete)

            reloaded, meta = load_saved_model_checkpoint(ckpt_path, "cpu")
            self.assertEqual(meta["seed"], 4242)
            self.assertEqual(meta["preprocessing"], PREPROCESSING_CONFIG)

            for grp in ("seen", "unseen"):
                with np.load(out_dir / f"{grp}_step_0002.npz") as z:
                    saved_logits = z["logits"]
                tmp_npz = root / f"re_{grp}.npz"
                evaluate(reloaded, eval_x[grp], eval_y[grp], "cpu", logits_path=tmp_npz)
                with np.load(tmp_npz) as z:
                    recomputed = z["logits"]
                self.assertEqual(float(np.max(np.abs(recomputed - saved_logits))), 0.0)
                self.assertEqual(
                    hashlib.sha256(recomputed.tobytes()).hexdigest(),
                    hashlib.sha256(saved_logits.tobytes()).hexdigest(),
                )

    def test_run_unified_package_checkpoint_verify_and_preprocessing_guard(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rng = np.random.default_rng(7)
            train_pq = root / "train.parquet"
            test_pq = root / "test.parquet"
            _write_synthetic_parquet(train_pq, 45, rng, n_classes=5)
            _write_synthetic_parquet(test_pq, 8, rng, n_classes=5)

            ckpt_run = root / "source_run"
            ckpt_dir = ckpt_run / "source_2000"
            ckpt_dir.mkdir(parents=True)
            ckpt_path = ckpt_dir / "best.pt"
            model = _nonzero_bn_resnet(seed=19, num_classes=5)
            torch.save(model.state_dict(), ckpt_path)
            (ckpt_run / "config.json").write_text(json.dumps({"train_parquet_sha256": sha256(train_pq)}))

            source_ids = np.arange(0, 15, dtype=np.int64)
            source_val = np.arange(15, 20, dtype=np.int64)
            pool_ids = np.arange(20, 35, dtype=np.int64)
            seen_eval = np.arange(35, 40, dtype=np.int64)
            unseen_eval = np.arange(40, 45, dtype=np.int64)
            test_inv = np.arange(50000, 50008, dtype=np.int64)

            split_manifest = root / "split_ids.npz"
            np.savez(
                split_manifest,
                source_train=source_ids,
                source_validation=source_val,
                test_inventory=test_inv,
            )
            update_manifest = root / "update_ids.npz"
            np.savez(
                update_manifest,
                input_rho_0_pool=pool_ids,
                seen_evaluation=seen_eval,
                unseen_evaluation=unseen_eval,
            )

            pkg_out = root / "pkg_out"
            summary = run_unified_package(
                train_parquet=train_pq,
                source_manifest=split_manifest,
                update_manifest=update_manifest,
                checkpoint=ckpt_path,
                output=pkg_out,
                trial=76960,
                condition="input_rho_0",
                explicit_budgets=[4],
                methods=("random",),
                regimes=("source_plus_acquired", "acquired_only"),
                arms=("equal", "mis"),
                rate=0.001,
                milestones=(2,),
                device="cpu",
                resume=False,
                test_parquet=test_pq,
                stop_file=root / "STOP_NONE",
            )
            self.assertEqual(len(summary), 3)

            pkg_meta = json.loads((pkg_out / "metadata.json").read_text())
            self.assertEqual(pkg_meta["test_preprocessing"], "image_batch_112x112_imagenet_norm")
            self.assertEqual(pkg_meta["preprocessing"], PREPROCESSING_CONFIG)
            self.assertEqual(pkg_meta["seed"], 76960 + 95000)
            self.assertEqual(pkg_meta["selection_seed"], 76960 + 84000)
            self.assertIn("training_config", pkg_meta)
            self.assertIn("runner_sha256", pkg_meta)
            self.assertIn("trainer_sha256", pkg_meta)

            report = verify_package_checkpoints(
                pkg_out,
                train_parquet=train_pq,
                test_parquet=test_pq,
                source_manifest=split_manifest,
                update_manifest=update_manifest,
                device="cpu",
                atol=0.0,
            )
            self.assertTrue(report["all_passed"])
            self.assertEqual(report["trajectories_checked"], 3)
            for rec in report["records"]:
                self.assertEqual(rec["test_max_abs_diff"], 0.0)
                self.assertTrue(rec["test_sha256_match"])
                self.assertEqual(rec["seen_max_abs_diff"], 0.0)
                self.assertTrue(rec["seen_sha256_match"])
                self.assertEqual(rec["unseen_max_abs_diff"], 0.0)
                self.assertTrue(rec["unseen_sha256_match"])

            # Verify preprocessing mismatch guard fires cleanly if checkpoint metadata is tampered
            ckpt_sample = pkg_out / summary[0]["traj_dir"] / "final_model_step_0002.pt"
            tampered_path = root / "tampered.pt"
            payload = torch.load(ckpt_sample, weights_only=True, map_location="cpu")
            payload["preprocessing"]["resize_size"] = [32, 32]
            torch.save(payload, tampered_path)
            dummy_imgs = torch.zeros((4, 3, 32, 32), dtype=torch.float32)
            with self.assertRaises(ValueError):
                recompute_test_inventory_logits_from_checkpoint(
                    tampered_path, dummy_imgs, np.arange(50000, 50004), "cpu"
                )

    def test_git_commit_sha_rejects_stale_code_manifest(self):
        from scripts.cifar_source_validation.validate_weighted_update import git_commit_sha

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tracked = root / "sample.py"
            tracked.write_text("x = 1\n")
            manifest = root / "code_manifest.json"
            manifest.write_text(json.dumps({"git_head": "deadbeef", "files": {"sample.py": sha256(tracked)}}))
            self.assertEqual(git_commit_sha(root), "deadbeef")
            tracked.write_text("x = 2\n")
            self.assertIsNone(git_commit_sha(root))


if __name__ == "__main__":
    unittest.main()
