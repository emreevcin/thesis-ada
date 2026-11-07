import math
import unittest

import numpy as np

from scripts.importance_weighting import check_gmm_stability as check


class GmmStabilityBookkeepingTests(unittest.TestCase):
    """Bookkeeping identities of the GMM check on synthetic features (not CIFAR evidence)."""

    def test_requested_covariance_floor_is_used(self):
        for covariance in ("diag", "full"):
            for regularisation in (1e-4, 1e-2):
                model, status = check.fit(np.zeros((5, 2)), 1, covariance, 0, regularisation)
                self.assertEqual(status, "converged")
                expected = np.full((1, 2), regularisation) if covariance == "diag" else np.eye(2)[None] * regularisation
                np.testing.assert_allclose(model.covariances_, expected, rtol=0, atol=1e-12)

    def test_records_and_identities(self):
        rng = np.random.default_rng(0)
        features = rng.normal(size=(6000, 64))
        features[4000:, 0] += 2.0  # second pool shifted along one coordinate
        source, pools = np.arange(2000), {"null": np.arange(2000, 4000), "shifted": np.arange(4000, 6000)}
        records = check.run(features, source, pools, np.random.default_rng(1), repeats=1)
        per_pool = len(check.ACQUIRED_COUNTS) * len(check.DIMENSIONS) * len(check.MODELS) * len(check.SEEDS)
        self.assertEqual(len(records), len(pools) * per_pool)
        for row in records:
            self.assertEqual(row["steps"], math.ceil((2000 + row["acquired"]) / check.BATCH))
            if "mis_alpha" not in row:
                self.assertTrue(any(row[key] != "converged" for key in
                                    ("source_status", "acquired_status")) or "weight_error" in row)
                continue
            self.assertAlmostEqual(row["mis_alpha"], row["split_alpha"], places=12)
            self.assertGreaterEqual(row["split_ess_share"], row["mis_ess_share"] - 1e-9)
            self.assertLessEqual(row["mis_raw_max"], 1 / row["beta"] * (1 + 1e-9))
            if row["components"] == 1 and row["seed"] != check.SEEDS[0]:
                self.assertAlmostEqual(row["mis_rank_corr_seed0"], 1.0, places=12)
        summary = check.summarise(records)
        self.assertEqual(len(summary), len(records) // len(check.SEEDS))


if __name__ == "__main__":
    unittest.main()
