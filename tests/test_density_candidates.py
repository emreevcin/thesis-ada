import unittest

import numpy as np
from scipy.stats import multivariate_normal
from sklearn.covariance import LedoitWolf

from scripts.importance_weighting.check_density_candidates import Gaussian, domain_auc


class DensityCandidateTests(unittest.TestCase):
    def test_gaussian_log_density_matches_scipy(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(300, 6)) @ rng.normal(size=(6, 6))
        probe = rng.normal(size=(20, 6))
        sample = np.cov(x, rowvar=False, bias=True)
        expected = {
            "diag": np.diag(x.var(0) + 0.01),
            "lw": LedoitWolf().fit(x).covariance_,
            "half": 0.5 * sample + 0.5 * np.trace(sample) / 6 * np.eye(6),
        }
        for rule, covariance in expected.items():
            model = Gaussian(rule).fit(x)
            np.testing.assert_allclose(model.score_samples(probe),
                                       multivariate_normal(x.mean(0), covariance).logpdf(probe), rtol=1e-10)

    def test_domain_classifier_is_chance_without_shift(self):
        rng = np.random.default_rng(1)
        x = rng.normal(size=(2000, 5))
        x[1000:, 0] += 1.5
        null, _ = domain_auc(x[:1000], np.arange(500), np.arange(500, 1000), 0)
        shifted, _ = domain_auc(x, np.arange(1000), np.arange(1000, 2000), 0)
        self.assertLess(abs(null - 0.5), 0.06)
        self.assertGreater(shifted, 0.8)


if __name__ == "__main__":
    unittest.main()
