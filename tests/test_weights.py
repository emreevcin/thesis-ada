import unittest

import numpy as np

from src.weights import (
    acquired_mis_weights,
    mis_split_weights,
    source_iw_weights,
    weight_diagnostics,
)


class WeightFormulaTests(unittest.TestCase):
    def test_three_row_fixture(self):
        acquired = [False, False, True]
        iw_raw, iw = source_iw_weights(np.log([0.4, 0.2]), np.log([0.2, 0.4]), 1)
        mis_raw, mis = acquired_mis_weights(np.log([0.4, 0.2, 0.1]), np.log([0.1, 0.2, 0.4]), 1)
        split = mis_split_weights(mis, acquired)

        np.testing.assert_allclose(np.exp(iw_raw), [0.5, 2, 1])
        np.testing.assert_allclose(np.exp(mis_raw), [1 / 3, 1, 2])
        np.testing.assert_allclose(iw, np.array([3, 12, 6]) / 7, rtol=0, atol=1e-12)
        np.testing.assert_allclose(mis, [0.3, 0.9, 1.8], rtol=0, atol=1e-12)
        np.testing.assert_allclose(split, [0.6, 0.6, 1.8], rtol=0, atol=1e-12)
        self.assertAlmostEqual(weight_diagnostics(mis, acquired)["acquired_share"], 0.6)
        self.assertAlmostEqual(weight_diagnostics(split, acquired)["acquired_share"], 0.6)
        self.assertAlmostEqual(weight_diagnostics(mis, acquired)["ess"], 50 / 23)
        self.assertAlmostEqual(weight_diagnostics(split, acquired)["ess"], 25 / 11)

    def test_mis_log_offset_and_row_order(self):
        source = np.log([0.4, 0.2, 0.1])
        target = np.log([0.1, 0.2, 0.4])
        permutation = [2, 0, 1]
        expected = acquired_mis_weights(source, target, 1).final_weights[permutation]
        actual = acquired_mis_weights(source[permutation] - 1000, target[permutation] - 1000, 1)
        np.testing.assert_allclose(actual.final_weights, expected, rtol=0, atol=1e-12)
        offset = -1e16
        offsets = np.array([2.0, 0.0, -2.0])
        extreme, _ = acquired_mis_weights([offset] * 3, offset + offsets, 1)
        expected_raw = np.exp(offsets) / (2 / 3 + np.exp(offsets) / 3)
        np.testing.assert_allclose(np.exp(extreme), expected_raw, rtol=0, atol=1e-12)

    def test_mis_zero_density_cases(self):
        raw, final = acquired_mis_weights([0, -np.inf], [-np.inf, 0], 1)
        np.testing.assert_allclose(np.exp(raw), [0, 2])
        np.testing.assert_allclose(final, [0, 2])
        with self.assertRaisesRegex(ValueError, "both densities"):
            acquired_mis_weights([0, -np.inf], [0, -np.inf], 1)

    def test_iw_zero_pool_density_and_missing_source_support(self):
        np.testing.assert_allclose(source_iw_weights([0], [-np.inf], 1).final_weights, [0, 2])
        with self.assertRaisesRegex(ValueError, "positive source density"):
            source_iw_weights([-np.inf], [0], 1)

    def test_iw_gaussian_ratio(self):
        x = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
        raw, final = source_iw_weights(-x**2 / 2, -(x - 0.5)**2 / 2, 1)
        np.testing.assert_allclose(raw[:-1], 0.5 * x - 0.125)
        self.assertEqual(raw[-1], 0)
        self.assertAlmostEqual(final.mean(), 1)

    def test_fractional_and_boolean_counts_are_invalid(self):
        for count in (1.5, True):
            with self.assertRaises(TypeError):
                source_iw_weights([0], [0], count)
            with self.assertRaises(TypeError):
                acquired_mis_weights([0, 0], [0, 0], count)

    def test_mis_two_bin_acquired_estimand_and_pool_swap(self):
        source = np.array([0.5, 0.5])
        acquired = np.array([0.9, 0.1])
        pool = np.array([0.2, 0.8])
        mixture = 0.5 * source + 0.5 * acquired
        raw, _ = acquired_mis_weights(np.log(source), np.log(acquired), 1)
        swapped, _ = acquired_mis_weights(np.log(source), np.log(pool), 1)
        np.testing.assert_allclose(mixture * np.exp(raw), acquired)
        self.assertAlmostEqual(mixture[1] * np.exp(raw[1]), 0.1)
        self.assertAlmostEqual(pool[1], 0.8)
        self.assertFalse(np.allclose(raw, swapped))

    def test_two_bin_population_risks(self):
        """Validation plan: Equal 0.30, source IW 0.45, MIS 0.10, target risk 0.80."""
        p_s, p_t, p_a = np.array([0.5, 0.5]), np.array([0.2, 0.8]), np.array([0.9, 0.1])
        loss, beta = np.array([0.0, 1.0]), 0.5
        iw = np.exp(source_iw_weights(np.log(p_s), np.log(p_t), 1).raw_log_weights)
        iw_swapped = np.exp(source_iw_weights(np.log(p_s), np.log(p_a), 1).raw_log_weights)
        mis = np.exp(acquired_mis_weights(np.log(p_s), np.log(p_a), 1).raw_log_weights)
        mixture = (1 - beta) * p_s + beta * p_a

        def source_plus_acquired(source_weights, acquired_weight):
            return (1 - beta) * p_s @ (source_weights * loss) + beta * acquired_weight * p_a @ loss

        self.assertAlmostEqual(source_plus_acquired(np.ones(2), 1), 0.30)
        self.assertAlmostEqual(source_plus_acquired(iw[:2], iw[2]), 0.45)
        self.assertAlmostEqual(mixture @ (mis * loss), 0.10)
        self.assertAlmostEqual(p_t @ loss, 0.80)
        self.assertAlmostEqual(source_plus_acquired(iw_swapped[:2], iw_swapped[2]), 0.10)

    def test_three_row_full_update_losses(self):
        """Validation plan: Equal 2, IW 15/7, MIS 2.5 and MIS split 2.4 with sum(w * loss) / N."""
        loss = np.array([1.0, 2.0, 3.0])
        iw = source_iw_weights(np.log([0.4, 0.2]), np.log([0.2, 0.4]), 1).final_weights
        mis = acquired_mis_weights(np.log([0.4, 0.2, 0.1]), np.log([0.1, 0.2, 0.4]), 1).final_weights
        split = mis_split_weights(mis, np.array([False, False, True]))
        for weights, expected in ((np.ones(3), 2), (iw, 15 / 7), (mis, 2.5), (split, 2.4)):
            self.assertAlmostEqual(weights @ loss / 3, expected, places=12)

    def test_random_mis_bound_split_formula_and_ess(self):
        """Raw MIS <= 1/beta, split = ((1-a)/(1-b), a/b) and split ESS >= MIS ESS."""
        rng = np.random.default_rng(0)
        for _ in range(200):
            n_source, n_acquired = rng.integers(2, 60), rng.integers(1, 20)
            acquired = np.arange(n_source + n_acquired) >= n_source
            raw, mis = acquired_mis_weights(*rng.normal(scale=4, size=(2, acquired.size)), n_acquired)
            split = mis_split_weights(mis, acquired)
            beta, alpha = acquired.mean(), mis[acquired].sum() / mis.sum()
            self.assertLessEqual(raw.max(), -np.log(beta) + 1e-12)
            np.testing.assert_allclose(split[~acquired], (1 - alpha) / (1 - beta), rtol=0, atol=1e-12)
            np.testing.assert_allclose(split[acquired], alpha / beta, rtol=0, atol=1e-12)
            mis_stats, split_stats = weight_diagnostics(mis, acquired), weight_diagnostics(split, acquired)
            self.assertAlmostEqual(split_stats["acquired_share"], mis_stats["acquired_share"], places=12)
            self.assertGreaterEqual(split_stats["ess"], mis_stats["ess"] - 1e-9)
            closed_form = 1 / ((1 - alpha) ** 2 / (1 - beta) + alpha**2 / beta)
            self.assertAlmostEqual(split_stats["ess_share"], closed_form, places=12)

    def test_row_order_scaling_and_empty_groups(self):
        """Weights follow their rows; ESS ignores positive scale; empty groups are rejected."""
        permutation = [2, 0, 1]
        log_source, log_pool = np.log([0.4, 0.2, 0.1]), np.log([0.2, 0.4, 0.3])
        iw = source_iw_weights(log_source, log_pool, 2).final_weights
        moved = source_iw_weights(log_source[permutation] + 7, log_pool[permutation] + 7, 2)
        np.testing.assert_allclose(moved.final_weights, iw[permutation + [3, 4]], rtol=0, atol=1e-12)
        weights, acquired = np.array([0.2, 3.0, 0.5, 1.3]), np.array([False, True, False, True])
        order = [3, 1, 0, 2]
        np.testing.assert_allclose(mis_split_weights(weights[order], acquired[order]),
                                   mis_split_weights(weights, acquired)[order], rtol=0, atol=1e-12)
        for key, value in weight_diagnostics(weights, acquired).items():
            self.assertAlmostEqual(weight_diagnostics(1e-7 * weights, acquired)[key], value, places=12)
        with self.assertRaises(ValueError):
            source_iw_weights([0], [0], 0)
        for count in (0, 2):
            with self.assertRaises(ValueError):
                acquired_mis_weights([0, 0], [0, 0], count)
        with self.assertRaises(ValueError):
            mis_split_weights([1, 1], np.array([True, True]))

    def test_step_diagnostics(self):
        step = weight_diagnostics([0.3, 1.8], [False, True])
        self.assertAlmostEqual(step["ess"], 49 / 37)
        self.assertAlmostEqual(step["ess_share"], 49 / 74)
        self.assertAlmostEqual(step["acquired_share"], 6 / 7)
        self.assertEqual(weight_diagnostics([1, 1], [False, False])["ess"], 2)
        self.assertEqual(weight_diagnostics([0, 1e300], [False, True])["ess"], 1)
        with self.assertRaisesRegex(ValueError, "positive total weight"):
            weight_diagnostics([0, 0], [False, True])


if __name__ == "__main__":
    unittest.main()
