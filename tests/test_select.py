import inspect
import unittest

import numpy as np

from src import select


class SelectionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.features = rng.normal(size=(120, 6))
        logits = rng.normal(size=(120, 5)) * 2
        self.probabilities = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
        self.source = rng.normal(size=(40, 6))

    def test_every_method_returns_distinct_pool_rows_and_takes_no_labels(self):
        for family in select.ALL_FAMILIES.values():
            for method in family:
                chosen = select.select(method, self.features, self.probabilities, 15, self.source)
                self.assertEqual(len(chosen), 15, method)
                self.assertEqual(len(np.unique(chosen)), 15, method)
                self.assertTrue(((chosen >= 0) & (chosen < 120)).all(), method)
        for name, function in inspect.getmembers(select, inspect.isfunction):
            self.assertFalse({p for p in inspect.signature(function).parameters if "label" in p}, name)

    def test_lazy_greedy_matches_bruteforce_and_greedy_methods_are_prefix_invariant(self):
        kernel, floor, _ = select.maxherding_kernel_and_floor(self.features, self.source)
        weights = select._margin_uncertainty(self.probabilities)
        lazy_picks = select.lazy_greedy_coverage(kernel, 12, initial_cover=floor, weights=weights)
        # Brute-force reference
        current = floor.astype(np.float64).copy()
        chosen = np.zeros(len(self.features), dtype=bool)
        brute_picks = []
        for _ in range(12):
            gains = weights @ np.maximum(kernel - current[:, None], 0.0)
            gains[chosen] = -np.inf
            best = int(np.argmax(gains))
            brute_picks.append(best)
            chosen[best] = True
            current = np.maximum(current, kernel[:, best])
        np.testing.assert_array_equal(lazy_picks, brute_picks)
        # Prefix invariance across GREEDY_PREFIX_METHODS
        for method in select.GREEDY_PREFIX_METHODS:
            full = select.select(method, self.features, self.probabilities, 20, self.source, seed=42)
            sub = select.select(method, self.features, self.probabilities, 8, self.source, seed=42)
            np.testing.assert_array_equal(full[:8], sub, err_msg=method)

    def test_uncertainty_scores_match_their_definitions(self):
        p = np.array([[0.9, 0.05, 0.05, 0, 0], [0.4, 0.35, 0.25, 0, 0], [0.5, 0.1, 0.1, 0.1, 0.2]])
        np.testing.assert_array_equal(select.least_confidence(p, 3), [1, 2, 0])   # 0.6, 0.5, 0.1
        np.testing.assert_array_equal(select.margin(p, 3), [1, 2, 0])             # 0.05, 0.3, 0.85
        self.assertEqual(select.entropy(p, 1)[0], 2)                              # most spread
        # Least confidence and margin can disagree with five classes.
        q = np.array([[0.45, 0.44, 0.11, 0, 0],   # least confidence 0.55, margin 0.01
                      [0.36, 0.32, 0.32, 0, 0]])  # least confidence 0.64, margin 0.04
        self.assertEqual(select.least_confidence(q, 1)[0], 1)
        self.assertEqual(select.margin(q, 1)[0], 0)

    def test_k_center_is_greedy_farthest_point(self):
        points = np.array([[0.0], [1.0], [10.0], [11.0], [5.0]])
        np.testing.assert_array_equal(select.k_center(points, 2, centres=np.array([[0.0]])), [3, 4])


if __name__ == "__main__":
    unittest.main()
