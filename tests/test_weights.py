import unittest

import numpy as np

from src.weights import (
    fixed_share_weights,
    mis_weights,
    mis_split_weights,
    source_iw_weights,
    weight_diagnostics,
)


class WeightFormulaTests(unittest.TestCase):
    def test_fixed_share_weights(self):
        acquired = np.array([False, True, False, False])
        for alpha, expected in ((0.5, [2/3, 2, 2/3, 2/3]), (0.25, [1, 1, 1, 1])):
            weights = fixed_share_weights(acquired, alpha)
            np.testing.assert_allclose(weights, expected, rtol=0, atol=1e-12)
            self.assertAlmostEqual(weights.mean(), 1)
            self.assertAlmostEqual(weight_diagnostics(weights, acquired)["acquired_share"], alpha)
        for mask, alpha in (([True], .5), ([False], .5), ([True, False], -1),
                            ([True, False], 1.1), ([True, False], np.nan)):
            with self.assertRaises(ValueError):
                fixed_share_weights(mask, alpha)

    def test_three_row_fixture(self):
        acquired = [False, False, True]
        iw_raw, iw = source_iw_weights(np.log([0.4, 0.2]), np.log([0.1, 0.2]), 1)
        mis_raw, mis = mis_weights(np.log([0.4, 0.2, 0.1]), np.log([0.1, 0.2, 0.4]), 1)
        split = mis_split_weights(mis, acquired)

        np.testing.assert_allclose(np.exp(iw_raw), [0.25, 1, 1])
        np.testing.assert_allclose(np.exp(mis_raw), [1 / 3, 1, 2])
        np.testing.assert_allclose(iw, np.array([1, 4, 4]) / 3, rtol=0, atol=1e-12)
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
        expected = mis_weights(source, target, 1).final_weights[permutation]
        actual = mis_weights(source[permutation] - 1000, target[permutation] - 1000, 1)
        np.testing.assert_allclose(actual.final_weights, expected, rtol=0, atol=1e-12)
        offset = -1e16
        offsets = np.array([2.0, 0.0, -2.0])
        extreme, _ = mis_weights([offset] * 3, offset + offsets, 1)
        expected_raw = np.exp(offsets) / (2 / 3 + np.exp(offsets) / 3)
        np.testing.assert_allclose(np.exp(extreme), expected_raw, rtol=0, atol=1e-12)

    def test_mis_zero_density_cases(self):
        raw, final = mis_weights([0, -np.inf], [-np.inf, 0], 1)
        np.testing.assert_allclose(np.exp(raw), [0, 2])
        np.testing.assert_allclose(final, [0, 2])
        with self.assertRaisesRegex(ValueError, "both densities"):
            mis_weights([0, -np.inf], [0, -np.inf], 1)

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
                mis_weights([0, 0], [0, 0], count)

    def test_two_bin_population_risks_random_acquisition(self):
        """Pool-reference MIS targets the pool: with Random acquisition (p_A = p_T) its risk is R_T.

        Bins with loss 0 and 1; p_S = (0.5, 0.5), p_T = (0.2, 0.8), beta = 0.5.
        Equal 0.65, IW 0.80, MIS 0.80, target risk 0.80.
        """
        p_s, p_t = np.array([0.5, 0.5]), np.array([0.2, 0.8])
        loss, beta = np.array([0.0, 1.0]), 0.5
        iw = np.exp(source_iw_weights(np.log(p_s), np.log(p_t), 1).raw_log_weights)
        mis = np.exp(mis_weights(np.log(p_s), np.log(p_t), 1).raw_log_weights)

        def risk(source_weights, acquired_weights, p_a):
            return (1 - beta) * p_s @ (source_weights * loss) + beta * p_a @ (acquired_weights * loss)

        self.assertAlmostEqual(risk(np.ones(2), np.ones(2), p_t), 0.65)
        self.assertAlmostEqual(risk(iw[:2], np.ones(2), p_t), 0.80)
        self.assertAlmostEqual(risk(mis, mis, p_t), 0.80)
        self.assertAlmostEqual(p_t @ loss, 0.80)

    def test_two_bin_population_risks_selective_acquisition(self):
        """With selective acquisition p_A = (0.9, 0.1) != p_T no arm recovers R_T = 0.80.

        Pool-reference MIS gives 0.3 x 16/13 = 0.3692; the superseded acquired-density
        variant (p_A in place of p_T) gives R_A = 0.10; IW 0.45; Equal 0.30.
        """
        p_s, p_t, p_a = np.array([0.5, 0.5]), np.array([0.2, 0.8]), np.array([0.9, 0.1])
        loss, beta = np.array([0.0, 1.0]), 0.5
        iw = np.exp(source_iw_weights(np.log(p_s), np.log(p_t), 1).raw_log_weights)
        mis = np.exp(mis_weights(np.log(p_s), np.log(p_t), 1).raw_log_weights)
        old = np.exp(mis_weights(np.log(p_s), np.log(p_a), 1).raw_log_weights)

        def risk(source_weights, acquired_weights):
            return (1 - beta) * p_s @ (source_weights * loss) + beta * p_a @ (acquired_weights * loss)

        self.assertAlmostEqual(risk(np.ones(2), np.ones(2)), 0.30)
        self.assertAlmostEqual(risk(iw[:2], np.ones(2)), 0.45)
        self.assertAlmostEqual(risk(mis, mis), 0.3 * 16 / 13)
        self.assertAlmostEqual(risk(old, old), 0.10)
        self.assertFalse(np.allclose(mis, old))

    def test_three_row_full_update_losses(self):
        """Validation plan: Equal 2, IW 7/3, MIS 2.5 and MIS split 2.4 with sum(w * loss) / N."""
        loss = np.array([1.0, 2.0, 3.0])
        iw = source_iw_weights(np.log([0.4, 0.2]), np.log([0.1, 0.2]), 1).final_weights
        mis = mis_weights(np.log([0.4, 0.2, 0.1]), np.log([0.1, 0.2, 0.4]), 1).final_weights
        split = mis_split_weights(mis, np.array([False, False, True]))
        for weights, expected in ((np.ones(3), 2), (iw, 7 / 3), (mis, 2.5), (split, 2.4)):
            self.assertAlmostEqual(weights @ loss / 3, expected, places=12)

    def test_random_mis_bound_split_formula_and_ess(self):
        """Raw MIS <= 1/beta, split = ((1-a)/(1-b), a/b) and split ESS >= MIS ESS."""
        rng = np.random.default_rng(0)
        for _ in range(20):
            n_source, n_acquired = rng.integers(2, 60), rng.integers(1, 20)
            acquired = np.arange(n_source + n_acquired) >= n_source
            raw, mis = mis_weights(*rng.normal(scale=4, size=(2, acquired.size)), n_acquired)
            split = mis_split_weights(mis, acquired)
            beta, alpha = acquired.mean(), mis[acquired].sum() / mis.sum()
            np.testing.assert_allclose(split, fixed_share_weights(acquired, alpha), rtol=0, atol=1e-12)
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
                mis_weights([0, 0], [0, 0], count)
        with self.assertRaises(ValueError):
            mis_split_weights([1, 1], np.array([True, True]))

    def test_equal_densities_give_unit_mis_weights(self):
        """p_T = p_S implies w_MIS = p_T / ((1-beta) p_S + beta p_T) = 1 on every row, so alpha = beta."""
        rng = np.random.default_rng(3)
        for n_source, n_acquired in ((2000, 25), (2000, 250), (5, 1), (3, 7)):
            acquired = np.arange(n_source + n_acquired) >= n_source
            for scale, shift in ((1.0, 0.0), (40.0, -1e6), (1e-3, 700.0)):
                log_density = shift + scale * rng.normal(size=acquired.size)
                raw, final = mis_weights(log_density, log_density.copy(), n_acquired)
                np.testing.assert_allclose(raw, 0, rtol=0, atol=1e-12)
                np.testing.assert_allclose(final, 1, rtol=0, atol=1e-12)
                stats = weight_diagnostics(final, acquired)
                self.assertAlmostEqual(stats["acquired_share"], n_acquired / acquired.size, places=12)
                self.assertAlmostEqual(stats["ess_share"], 1, places=12)
                np.testing.assert_allclose(mis_split_weights(final, acquired), 1, rtol=0, atol=1e-12)

    def test_split_keeps_the_mis_acquired_share(self):
        """alpha_split = alpha_MIS: the split moves no weight between groups, only within them."""
        rng = np.random.default_rng(4)
        for n_source, n_acquired in ((2000, 25), (2000, 250), (40, 3)):
            acquired = np.arange(n_source + n_acquired) >= n_source
            _, mis = mis_weights(*rng.normal(scale=3, size=(2, acquired.size)), n_acquired)
            split = mis_split_weights(mis, acquired)
            alpha_mis = mis[acquired].sum() / mis.sum()
            alpha_split = split[acquired].sum() / split.sum()
            self.assertAlmostEqual(alpha_split, alpha_mis, places=12)
            self.assertAlmostEqual(split.mean(), 1, places=12)
            self.assertEqual(len(np.unique(np.round(split[acquired], 12))), 1)
            self.assertEqual(len(np.unique(np.round(split[~acquired], 12))), 1)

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
