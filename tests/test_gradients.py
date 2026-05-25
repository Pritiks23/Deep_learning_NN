import unittest

import torch
from torch import nn

from src.ml_fundamentals.gradients import analytical_vs_numerical


class GradientCheckTests(unittest.TestCase):
    def test_analytical_and_numerical_gradients_are_close(self):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(2, 3), nn.Tanh(), nn.Linear(3, 1)).double()
        x = torch.randn(16, 2, dtype=torch.double)
        y = torch.randn(16, 1, dtype=torch.double)

        result = analytical_vs_numerical(model, x, y, nn.MSELoss(), eps=1e-5)
        self.assertLess(result.max_abs_diff, 1e-4)


if __name__ == "__main__":
    unittest.main()
