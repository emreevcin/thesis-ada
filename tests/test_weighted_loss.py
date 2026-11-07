import math
import unittest

import numpy as np
import torch

from src.train import weighted_cross_entropy
from src.weights import weight_diagnostics


# Tolerances fixed before running: float64 against the exact calculation, FP32 separately.
FLOAT64 = dict(rtol=0, atol=1e-12)
FP32 = dict(rtol=1e-5, atol=1e-6)


def reference_loss_and_logit_gradient(logits, labels, weights):
    """Independent float64 sum(w * cross-entropy) / n and its gradient (w * (softmax - onehot) / n)."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probabilities = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    rows = np.arange(len(labels))
    loss = -(weights * log_probabilities[rows, labels]).sum() / len(labels)
    gradient = np.exp(log_probabilities)
    gradient[rows, labels] -= 1
    return loss, gradient * weights[:, None] / len(labels)


class WeightedLossTests(unittest.TestCase):
    def test_cpu_loss_gradient_and_sgd_step(self):
        parameter = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        features = torch.tensor([1.0, 2.0], dtype=torch.float32)
        labels = torch.tensor([0, 1])
        weights = torch.tensor([0.3, 1.8], dtype=torch.float32)
        logits = torch.stack((parameter * features, torch.zeros_like(features)), dim=1)
        optimizer = torch.optim.SGD([parameter], lr=0.1)

        loss = weighted_cross_entropy(logits, labels, weights)
        self.assertAlmostEqual(loss.item(), 1.05 * math.log(2), places=6)
        self.assertNotAlmostEqual(loss.item(), math.log(2), places=6)
        loss.backward()
        self.assertAlmostEqual(parameter.grad.item(), 0.825, places=6)
        optimizer.step()
        self.assertAlmostEqual(parameter.item(), -0.0825, places=6)

    def test_validation_plan_worked_step(self):
        """Source 1 and Acquired 1 with losses theta^2 and 3 theta^2 (validation plan).

        Logits [log(exp(L) - 1), 0] with label 1 give cross-entropy exactly L, so the
        worked example runs through the real loss function.
        """
        theta = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
        weights = torch.tensor([0.3, 1.8], dtype=torch.float64)
        per_image = torch.tensor([1.0, 3.0], dtype=torch.float64) * theta**2
        logits = torch.stack((torch.log(torch.expm1(per_image)), torch.zeros(2, dtype=torch.float64)), 1)
        labels = torch.tensor([1, 1])

        loss = weighted_cross_entropy(logits, labels, weights)
        self.assertAlmostEqual(loss.item(), 2.85, places=12)
        weight_sum_rule = (weights * per_image).sum() / weights.sum()
        self.assertAlmostEqual(weight_sum_rule.item(), 19 / 7, places=12)
        loss.backward()
        self.assertAlmostEqual(theta.grad.item(), 5.7, places=12)
        torch.optim.SGD([theta], lr=0.1).step()
        self.assertAlmostEqual(theta.item(), 0.43, places=12)

    def test_matches_independent_calculation_in_float64_and_fp32(self):
        """Same-class rows carry different weights, so class weighting would be detected."""
        rng = np.random.default_rng(1)
        logits = rng.normal(scale=3, size=(7, 5))
        labels = np.array([0, 0, 2, 2, 4, 1, 0])
        weights = np.array([0.2, 1.7, 0.0, 6.0, 0.4, 1.1, 0.9])
        expected_loss, expected_gradient = reference_loss_and_logit_gradient(logits, labels, weights)
        for dtype, tolerance in ((torch.float64, FLOAT64), (torch.float32, FP32)):
            scores = torch.tensor(logits, dtype=dtype, requires_grad=True)
            loss = weighted_cross_entropy(scores, torch.tensor(labels), torch.tensor(weights, dtype=dtype))
            loss.backward()
            np.testing.assert_allclose(loss.item(), expected_loss, **tolerance)
            np.testing.assert_allclose(scores.grad.numpy(), expected_gradient, **tolerance)

    def test_shuffled_batch_keeps_weights_with_their_images(self):
        rng = np.random.default_rng(2)
        logits = torch.tensor(rng.normal(size=(6, 3)))
        labels = torch.tensor([0, 1, 2, 0, 1, 2])
        weights = torch.tensor([0.1, 0.5, 4.0, 1.0, 0.3, 0.1], dtype=torch.float64)
        order = torch.tensor([4, 2, 0, 5, 1, 3])
        aligned = weighted_cross_entropy(logits[order], labels[order], weights[order])
        np.testing.assert_allclose(aligned.item(), weighted_cross_entropy(logits, labels, weights).item(),
                                   **FLOAT64)
        misaligned = weighted_cross_entropy(logits[order], labels[order], weights)
        self.assertGreater(abs(misaligned.item() - aligned.item()), 1e-3)

    def test_three_step_update_trace(self):
        """Candidate recipe (SGD, momentum 0.9, weight decay 0.0005) on shuffled update IDs.

        Steps: two source rows, a dominant acquired row with a source row, and a
        short final batch with one acquired row. Global weights have mean one.
        """
        x = np.array([[1.0, 0.5], [-0.3, 2.0], [0.8, -1.2], [1.5, 1.0], [-1.0, -0.4]])
        labels = np.array([0, 1, 2, 1, 0])
        weights = np.array([0.5, 0.5, 1.0, 2.5, 0.5])
        acquired = np.array([False, False, False, True, True])
        batches = [[0, 1], [3, 2], [4]]
        expected_steps = [(2, 0, 1.0, 0.0, 2.0), (2, 1, 3.5, 5 / 7, 49 / 29), (1, 1, 0.5, 1.0, 1.0)]
        rate, momentum, decay = 0.05, 0.9, 0.0005

        start = np.array([[0.2, -0.1], [0.0, 0.3], [-0.2, 0.1]])
        layer = torch.nn.Linear(2, 3, bias=False, dtype=torch.float64)
        with torch.no_grad():
            layer.weight.copy_(torch.tensor(start))
        optimizer = torch.optim.SGD(layer.parameters(), lr=rate, momentum=momentum, weight_decay=decay)
        manual, velocity = start.copy(), None
        for ids, (n, n_acquired, weight_sum, step_share, step_ess) in zip(batches, expected_steps):
            stats = weight_diagnostics(weights[ids], acquired[ids])
            self.assertEqual((len(ids), int(acquired[ids].sum())), (n, n_acquired))
            self.assertAlmostEqual(weights[ids].sum(), weight_sum)
            self.assertAlmostEqual(stats["acquired_share"], step_share)
            self.assertAlmostEqual(stats["ess"], step_ess)

            optimizer.zero_grad()
            loss = weighted_cross_entropy(layer(torch.tensor(x[ids])), torch.tensor(labels[ids]),
                                          torch.tensor(weights[ids]))
            loss.backward()
            expected_loss, logit_gradient = reference_loss_and_logit_gradient(
                x[ids] @ manual.T, labels[ids], weights[ids])
            gradient = logit_gradient.T @ x[ids]
            np.testing.assert_allclose(loss.item(), expected_loss, **FLOAT64)
            np.testing.assert_allclose(layer.weight.grad.numpy(), gradient, **FLOAT64)
            optimizer.step()
            step = gradient + decay * manual
            velocity = step if velocity is None else momentum * velocity + step
            manual = manual - rate * velocity
            np.testing.assert_allclose(layer.weight.detach().numpy(), manual, **FLOAT64)

    def test_sum_one_weights_with_batch_mean_shrink_loss_and_gradient(self):
        """Sum-to-1 weights with the same batch mean: loss and gradient are N times smaller.

        With momentum SGD and weight decay the resulting step equals the mean-one step at
        learning rate / N **and** weight decay x N, not at learning rate / N alone.
        """
        torch.manual_seed(0)
        n = 2025
        mean_one = torch.rand(n, dtype=torch.float64) * 2
        mean_one /= mean_one.mean()
        x, y, ids = torch.randn(n, 4, dtype=torch.float64), torch.randint(0, 3, (n,)), torch.arange(128)
        start = torch.nn.Linear(4, 3, dtype=torch.float64)

        def step(weights, rate, decay):
            layer = torch.nn.Linear(4, 3, dtype=torch.float64)
            layer.load_state_dict(start.state_dict())
            optimiser = torch.optim.SGD(layer.parameters(), lr=rate, momentum=0.9, weight_decay=decay)
            loss = weighted_cross_entropy(layer(x[ids]), y[ids], weights[ids])
            loss.backward()
            gradient = layer.weight.grad.clone()
            optimiser.step()
            return loss.item(), gradient, layer.weight.detach() - start.weight.detach()  # displacement

        loss_one, gradient_one, after_one = step(mean_one, 0.01, 5e-4)
        loss_sum, gradient_sum, after_sum = step(mean_one / n, 0.01, 5e-4)
        self.assertAlmostEqual(loss_sum / loss_one, 1 / n, places=12)
        np.testing.assert_allclose(gradient_sum, gradient_one / n, rtol=1e-10, atol=0)
        self.assertFalse(torch.allclose(after_sum, step(mean_one, 0.01 / n, 5e-4)[2], rtol=1e-6, atol=0))
        torch.testing.assert_close(after_sum, step(mean_one, 0.01 / n, 5e-4 * n)[2], rtol=1e-12, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
