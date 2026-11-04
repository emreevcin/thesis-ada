import math
import unittest

import torch

from src.train import weighted_cross_entropy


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


if __name__ == "__main__":
    unittest.main()
