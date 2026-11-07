"""Step 4A: the actual update runner reproduces the documented weights and SGD steps.

`make_weights` is the runner's weight path and `trajectory` its training loop
(scripts/cifar_source_validation/validate_weighted_update.py). Each is compared with an
independent recomputation that does not call the code under test.
"""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from torchvision.models import resnet18

from scripts.cifar_source_validation.validate_source import BATCH, image_batch
from scripts.cifar_source_validation.validate_weighted_update import make_weights, trajectory
from src.weights import mis_weights

RATE, MOMENTUM, DECAY, SEED = 0.01, 0.9, 0.0005, 95123


def frozen_batchnorm_training_mode(model):
    model.train()
    for module in model.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def independent_updates(initial, x, y, weights, steps):
    """Same shuffles and augmentation draws; loss sum(w_i * CE_i) / n_batch; SGD written out by hand."""
    model = copy.deepcopy(initial)
    frozen_batchnorm_training_mode(model)
    parameters = list(model.parameters())
    velocity = [None] * len(parameters)
    generator = torch.Generator().manual_seed(SEED)
    weights = torch.as_tensor(weights, dtype=torch.float32)
    log, step = [], 0
    while step < steps:
        for ids in torch.randperm(len(x), generator=generator).split(BATCH):
            inputs = image_batch(x[ids], generator)
            log_probability = model(inputs).log_softmax(1)
            per_image = -log_probability[torch.arange(len(ids)), y[ids]]
            loss = (weights[ids] * per_image).sum() / len(ids)
            gradients = torch.autograd.grad(loss, parameters)
            with torch.no_grad():
                for index, (parameter, gradient) in enumerate(zip(parameters, gradients)):
                    direction = gradient + DECAY * parameter
                    velocity[index] = (direction.clone() if velocity[index] is None
                                       else MOMENTUM * velocity[index] + direction)
                    parameter -= RATE * velocity[index]
            batch = weights[ids].double().numpy()
            log.append(dict(rows=len(ids), weight_sum=batch.sum(), loss=loss.item(),
                            ess=batch.sum() ** 2 / (batch ** 2).sum()))
            step += 1
            if step >= steps:
                break
    return model, log


class UpdateLoopTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        cls.n_source, cls.n_acquired = 120, 10  # 130 rows: one batch of 128 and a short batch of 2
        cls.x = torch.rand(cls.n_source + cls.n_acquired, 3, 32, 32)
        cls.y = torch.as_tensor(rng.integers(0, 3, size=len(cls.x)))
        cls.acquired = np.arange(len(cls.x)) >= cls.n_source
        weights = rng.gamma(0.7, size=len(cls.x)) * np.where(cls.acquired, 6.0, 1.0)
        cls.weights = weights / weights.mean()
        model = resnet18(weights=None, num_classes=3)
        model.train()
        with torch.no_grad():  # give BatchNorm realistic running statistics before freezing them
            for _ in range(3):
                model(image_batch(torch.rand(32, 3, 32, 32)))
        cls.initial = model.eval()
        cls.eval_x = {"seen": torch.rand(6, 3, 32, 32), "unseen": torch.rand(6, 3, 32, 32)}
        cls.eval_y = {group: torch.as_tensor(rng.integers(0, 3, size=6)) for group in cls.eval_x}

    def run_loop(self, folder, weights, steps):
        output = Path(folder) / "run"
        trajectory(self.initial, self.x, self.y, self.acquired, weights, self.eval_x, self.eval_y, "cpu",
                   output, rate=RATE, milestones=list(range(1, steps + 1)), seed=SEED, rho=1.0,
                   stop_file=Path(folder) / "STOP")
        return output

    def test_logged_steps_and_parameters_match_independent_sgd(self):
        with tempfile.TemporaryDirectory() as folder:
            output = self.run_loop(folder, self.weights, steps=2)
            logged = [json.loads(line) for line in (output / "steps.jsonl").read_text().splitlines()]
            expected_model, expected = independent_updates(self.initial, self.x, self.y, self.weights, steps=2)
            self.assertEqual([row["rows"] for row in logged], [128, 2])
            for row, reference in zip(logged, expected):
                self.assertEqual(row["rows"], reference["rows"])
                self.assertAlmostEqual(row["weight_sum"], reference["weight_sum"], places=4)
                self.assertAlmostEqual(row["ess"], reference["ess"], places=4)
                np.testing.assert_allclose(row["loss"], reference["loss"], rtol=1e-5, atol=1e-6)
                # Negative control: dividing by the batch weight sum would give a different loss.
                self.assertGreater(abs(reference["loss"] * row["rows"] / row["weight_sum"] - row["loss"]), 1e-3)
            expected_model.eval()
            with torch.no_grad():
                for group, images in self.eval_x.items():
                    saved = np.load(output / f"{group}_step_0002.npz")["logits"]
                    np.testing.assert_allclose(saved, expected_model(image_batch(images)).numpy(),
                                               rtol=1e-4, atol=1e-5)
            evaluations = [json.loads(line) for line in (output / "evaluations.jsonl").read_text().splitlines()]
            self.assertEqual([row["step"] for row in evaluations], [0, 1, 2])
            self.assertTrue(all(row["bn_buffers_unchanged"] for row in evaluations))
            self.assertGreater(evaluations[-1]["parameter_displacement"], 0)

    def test_changing_weights_changes_the_update(self):
        """The loop must use the supplied weights: uniform weights give a different first update.

        At initialisation every per-image loss is close to log 3, so the step losses barely differ.
        The gradient does differ, so compare the model outputs after the first update.
        """
        with tempfile.TemporaryDirectory() as folder:
            weighted = self.run_loop(Path(folder) / "a", self.weights, steps=1)
            uniform = self.run_loop(Path(folder) / "b", np.ones(len(self.x)), steps=1)
            after = [np.load(run / "unseen_step_0001.npz")["logits"] for run in (weighted, uniform)]
            before = np.load(weighted / "unseen_step_0000.npz")["logits"]
            change = [np.abs(logits - before).max() for logits in after]
            self.assertGreater(np.abs(after[0] - after[1]).max(), 0.1 * min(change))

    def test_zero_weight_batch_stops_before_the_optimiser_step(self):
        generator = torch.Generator().manual_seed(SEED)
        short_batch = torch.randperm(len(self.x), generator=generator)[BATCH:].numpy()
        weights = self.weights.copy()
        weights[short_batch] = 0
        weights /= weights.mean()
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, "zero-total-weight"):
                self.run_loop(folder, weights, steps=2)
            logged = (Path(folder) / "run/steps.jsonl").read_text().splitlines()
            self.assertEqual(len(logged), 1)
            self.assertFalse((Path(folder) / "run/seen_step_0002.npz").exists())


class RunnerWeightPathTests(unittest.TestCase):
    def test_make_weights_matches_the_documented_formulas(self):
        """p_S is fitted on source rows and p_T on the whole pool; the arms follow from them."""
        rng = np.random.default_rng(5)
        features = rng.normal(size=(560, 16))
        features[300:, :3] += 0.8  # pool differs from source
        source, pool = np.arange(300), np.arange(300, 560)
        selected = pool[rng.permutation(len(pool))[:25]]
        weights, logs, _ = make_weights(features, source, pool, selected)
        log_s, log_t = logs["log_source"], logs["log_pool"]
        rows = np.r_[source, selected]
        acquired = np.arange(len(rows)) >= len(source)

        reduced = PCA(n_components=8, random_state=0).fit(features[source]).transform(features)
        for log_density, fitted_on in ((log_s, source), (log_t, pool)):
            model = GaussianMixture(1, covariance_type="diag", reg_covar=0.01, max_iter=500, random_state=0)
            np.testing.assert_allclose(log_density, model.fit(reduced[fitted_on]).score_samples(reduced[rows]),
                                       rtol=0, atol=1e-8)

        beta = 25 / 325
        np.testing.assert_array_equal(weights["equal"], 1)
        iw = np.r_[np.exp(log_t[:300] - log_s[:300]), np.ones(25)]
        np.testing.assert_allclose(weights["iw"], iw / iw.mean(), rtol=1e-10)
        shift = np.maximum(log_s, log_t)
        mis = np.exp(log_t - shift) / ((1 - beta) * np.exp(log_s - shift) + beta * np.exp(log_t - shift))
        np.testing.assert_allclose(weights["mis"], mis / mis.mean(), rtol=1e-10)
        split = weights["mis_split"]
        self.assertAlmostEqual(split[acquired].sum() / split.sum(),
                               weights["mis"][acquired].sum() / weights["mis"].sum(), places=12)
        for arm, values in weights.items():
            self.assertAlmostEqual(values.mean(), 1, places=12, msg=arm)

    def test_mis_does_not_depend_on_which_pool_rows_were_acquired(self):
        """The reference density is fitted on the pool, not on the acquired batch."""
        rng = np.random.default_rng(6)
        features = rng.normal(size=(560, 16))
        source, pool = np.arange(300), np.arange(300, 560)
        first, second = (pool[rng.permutation(len(pool))[:25]] for _ in range(2))
        _, logs_a, _ = make_weights(features, source, pool, first)
        _, logs_b, _ = make_weights(features, source, pool, second)
        log_s_a, log_t_a, log_s_b, log_t_b = (logs_a["log_source"], logs_a["log_pool"],
                                              logs_b["log_source"], logs_b["log_pool"])
        np.testing.assert_array_equal(log_s_a[:300], log_s_b[:300])
        np.testing.assert_array_equal(log_t_a[:300], log_t_b[:300])

    def test_raw512_variant_is_cross_fitted_and_follows_the_formula(self):
        """Each row is scored by Ledoit-Wolf densities fitted without its fold; MIS follows from them."""
        from scripts.cifar_source_validation.validate_weighted_update import raw512_crossfit_logs
        from scripts.importance_weighting.check_density_candidates import Gaussian

        rng = np.random.default_rng(7)
        features = rng.normal(size=(500, 12))
        features[250:, :2] += 0.6
        source, pool = np.arange(250), np.arange(250, 500)
        scores = raw512_crossfit_logs(features, source, pool)
        self.assertEqual(set(scores), set(range(500)))
        generator = np.random.default_rng(0)  # same sequence as the runner: source folds, then pool folds
        fold = {name: generator.permutation(len(rows)) % 5 for name, rows in (("source", source), ("pool", pool))}
        for row, rows, name in ((3, source, "source"), (260, pool, "pool")):
            k = fold[name][np.flatnonzero(rows == row)[0]]
            s_model = Gaussian("lw").fit(features[source[fold["source"] != k]])
            t_model = Gaussian("lw").fit(features[pool[fold["pool"] != k]])
            np.testing.assert_allclose(scores[row], (s_model.score_samples(features[[row]])[0],
                                                     t_model.score_samples(features[[row]])[0]), rtol=1e-10)
        selected = pool[:20]
        weights, logs, _ = make_weights(features, source, pool, selected, scores)
        expected = mis_weights(logs["log_source_raw512"], logs["log_pool_raw512"], 20).final_weights
        np.testing.assert_allclose(weights["mis_raw512"], expected, rtol=1e-12)
        acquired = np.arange(270) >= 250
        split = weights["mis_split_raw512"]
        self.assertAlmostEqual(split[acquired].sum() / split.sum(),
                               expected[acquired].sum() / expected.sum(), places=12)


if __name__ == "__main__":
    unittest.main()
