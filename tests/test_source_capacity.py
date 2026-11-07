import unittest

import numpy as np

from scripts.cifar_source_validation.validate_source_capacity import capacity_roles


class SourceCapacityTests(unittest.TestCase):
    def test_nested_balanced_sources_and_disjoint_roles(self):
        fine = np.repeat(np.arange(10), 500)
        source = np.concatenate([np.arange(k*500, k*500+200) for k in range(10)])
        validation = np.concatenate([np.arange(k*500+200, k*500+230) for k in range(10)])
        pool = np.concatenate([np.arange(k*500+230, k*500+430) for k in range(10)])
        evaluation = {"seen_evaluation":np.concatenate([
            np.arange(k*500+430, k*500+480) for k in range(10)]),
            "unseen_evaluation":np.arange(5000, 5500)}
        # Fine labels outside the seen inventory are irrelevant to the addition.
        roles = capacity_roles(fine, source, validation, pool, evaluation, 6960)
        for size in (2000, 2240, 3000):
            self.assertEqual(len(roles[f"source_{size}"]), size)
            np.testing.assert_array_equal(np.bincount(fine[roles[f"source_{size}"]]), [size//10]*10)
        self.assertTrue(np.isin(roles["source_2000"], roles["source_2240"]).all())
        self.assertTrue(np.isin(roles["source_2240"], roles["source_3000"]).all())
        self.assertEqual(len(roles["validation_audit"]), 200)
        self.assertEqual(len(roles["common_seen_pool"]), 800)
        with self.assertRaisesRegex(ValueError, "overlap"):
            capacity_roles(fine, source, validation, pool,
                           dict(seen_evaluation=source[:10], unseen_evaluation=np.arange(5000,5500)), 6960)


if __name__ == "__main__":
    unittest.main()
