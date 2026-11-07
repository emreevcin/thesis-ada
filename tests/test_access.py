import inspect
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

from scripts.cifar_data_design.generate import build_design, update_development_manifest, verify_and_summarise
from scripts.importance_weighting.check_cifar_density import extract_features
from scripts.importance_weighting import check_cifar_density
from src import weights


def png(pixels):
    stream = io.BytesIO()
    Image.fromarray(pixels).save(stream, format="PNG")
    return stream.getvalue()


class WeightingAccessTests(unittest.TestCase):
    def test_probe_rejects_evaluation_ids_before_extraction(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            checkpoint = root / "recipe" / "source_2000" / "best.pt"
            checkpoint.parent.mkdir(parents=True)
            config_dir = checkpoint.parents[1]
            (config_dir / "config.json").write_text(json.dumps({"train_parquet_sha256": "fixture"}))
            np.savez(config_dir / "development_ids.npz", source=[0, 1])
            source_manifest = root / "source.npz"
            np.savez(source_manifest, source_train=[0, 1])
            update_manifest = root / "update.npz"
            np.savez(update_manifest, input_rho_0_pool=[2, 3], **{
                "input_rho_0.6_pool": [2, 3], "input_rho_1_pool": [2, 3],
                "seen_evaluation": [3], "unseen_evaluation": [4],
            })
            argv = ["check_cifar_density", str(root / "train.parquet"),
                    str(source_manifest), str(update_manifest), str(checkpoint)]
            with patch("sys.argv", argv), patch.object(check_cifar_density, "sha256", return_value="fixture"), \
                    patch.object(check_cifar_density, "extract_features") as extract:
                with self.assertRaisesRegex(ValueError, "development evaluation"):
                    check_cifar_density.main()
                extract.assert_not_called()

    def test_weight_functions_take_no_labels(self):
        for function in (weights.source_iw_weights, weights.mis_weights,
                         weights.mis_split_weights, weights.weight_diagnostics):
            names = set(inspect.signature(function).parameters)
            self.assertFalse({name for name in names if "label" in name or "class" in name})

    def test_features_ignore_label_fields_and_reject_test_ids(self):
        """Features match with changed or absent labels; a row past the training parquet fails.

        Image IDs put official training rows first, so the first official-test ID equals
        the training parquet length (4 in this fixture, 50,000 for CIFAR-100).
        """
        rng = np.random.default_rng(0)
        images = [png(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)) for _ in range(4)]
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "best.pt"
            torch.save(resnet18(num_classes=5).state_dict(), checkpoint)
            features = []
            for index, labels in enumerate(([0, 1, 2, 3], [4, 4, 0, 1], None)):
                columns = {"img": [{"bytes": image, "path": None} for image in images]}
                if labels is not None:
                    columns.update(coarse_label=labels, fine_label=labels)
                parquet = Path(folder) / f"train_{index}.parquet"
                pq.write_table(pa.table(columns), parquet)
                features.append(extract_features(parquet, np.array([3, 0, 2]), checkpoint, "cpu"))
            sorted_rows = extract_features(parquet, np.array([0, 2, 3]), checkpoint, "cpu")
            with self.assertRaisesRegex(ValueError, "outside the verified training parquet"):
                extract_features(parquet, np.array([0, 4]), checkpoint, "cpu")
        np.testing.assert_array_equal(features[0], features[1])
        np.testing.assert_array_equal(features[0], features[2])
        np.testing.assert_allclose(features[0], sorted_rows[[2, 0, 1]], rtol=0, atol=1e-5)

    def test_weighting_inputs_exclude_test_and_evaluation_ids(self):
        """Run the split generator on a label table with the CIFAR-100 structure.

        100 fine types with 500 training and 100 test rows each, five per coarse class.
        """
        fine = np.r_[np.repeat(np.arange(100), 500), np.repeat(np.arange(100), 100)]
        coarse, train_size = fine // 5, 50_000
        for trial in (6960, 6961, 6962):
            designs, seen_types, inventory = build_design(fine, coarse, train_size, trial)
            verify_and_summarise(designs, fine, coarse, train_size, seen_types)
            development = update_development_manifest(designs, fine, coarse, trial)
            source = inventory["source_train"]
            held_out = np.concatenate([development["seen_evaluation"], development["unseen_evaluation"],
                                       inventory["source_validation"], inventory["target_development_seen"],
                                       inventory["target_development_unseen"], inventory["test_inventory"]])
            self.assertTrue(np.all(inventory["test_inventory"] >= train_size))
            self.assertFalse(np.isin(source, held_out).any())
            for name, pool in development.items():
                if name.endswith("_pool"):
                    self.assertTrue(np.all(pool < train_size), name)
                    self.assertFalse(np.isin(pool, held_out).any(), name)
                    self.assertFalse(np.isin(pool, source).any(), name)

    def test_main_pool_development_manifest_keeps_roles_apart(self):
        """D-13 option B on the CIFAR-100 label structure: 2,500-image pools, evaluation outside them."""
        from scripts.cifar_data_design.development_main_pool_manifest import build
        from scripts.cifar_data_design.generate import thesis_conditions

        fine = np.r_[np.repeat(np.arange(100), 500), np.repeat(np.arange(100), 100)]
        coarse, train_size = fine // 5, 50_000
        for trial in (6960, 6963):
            designs, seen_types, inventory = build_design(fine, coarse, train_size, trial)
            extra, _ = thesis_conditions(designs, inventory, fine, coarse, seen_types, trial)
            split = {**{f"rho_{rho:g}_target_pool": parts[2] for rho, parts in designs.items()}, **inventory, **extra}
            manifest = build(split)
            self.assertEqual([len(manifest[f"input_rho_{r}_pool"]) for r in ("0", "0.6", "1")], [2500] * 3)
            self.assertEqual((len(manifest["seen_evaluation"]), len(manifest["unseen_evaluation"])), (200, 1000))
            np.testing.assert_array_equal(np.bincount(coarse[manifest["seen_evaluation"]])[[1, 2, 6, 7, 15]], [40] * 5)
            self.assertTrue(all(np.all(ids < train_size) for key, ids in manifest.items() if key.endswith("_pool")))
            split["target_development_seen"] = np.r_[split["target_development_seen"][:-1], manifest["input_rho_0_pool"][:1]]
            with self.assertRaisesRegex(ValueError, "overlaps"):
                build(split)


if __name__ == "__main__":
    unittest.main()
