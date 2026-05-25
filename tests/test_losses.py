import unittest

import torch

from src.ml_fundamentals.losses import mae_loss, mse_loss


class LossTests(unittest.TestCase):
    def test_mse_penalizes_outlier_more_than_mae(self):
        y_true = torch.tensor([[0.0], [0.0], [10.0]])
        y_pred = torch.tensor([[0.0], [0.0], [0.0]])
        self.assertGreater(mse_loss(y_pred, y_true).item(), mae_loss(y_pred, y_true).item())


if __name__ == "__main__":
    unittest.main()
