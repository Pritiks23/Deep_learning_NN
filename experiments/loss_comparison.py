from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.ml_fundamentals.losses import mae_loss, mse_loss


def run(output_dir: str = "outputs/loss_comparison"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    pred = torch.linspace(-3, 3, 300).reshape(-1, 1)
    target = torch.zeros_like(pred)
    mse = ((pred - target) ** 2).numpy().ravel()
    mae = torch.abs(pred - target).numpy().ravel()

    plt.figure(figsize=(8, 4))
    plt.plot(pred.numpy().ravel(), mse, label="MSE")
    plt.plot(pred.numpy().ravel(), mae, label="MAE")
    plt.title("Loss sensitivity vs error")
    plt.xlabel("Prediction error")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "mse_vs_mae_curve.png")
    plt.close()

    # loss surfaces around optimum for a simple scalar model y_hat = wx
    w = np.linspace(-4, 4, 200)
    y_true_scalar = np.array([2.0])
    x_scalar = np.array([1.0])
    mse_surface = (w * x_scalar - y_true_scalar) ** 2
    mae_surface = np.abs(w * x_scalar - y_true_scalar)
    plt.figure(figsize=(8, 4))
    plt.plot(w, mse_surface, label="MSE surface")
    plt.plot(w, mae_surface, label="MAE surface")
    plt.title("Loss surfaces around optimum parameter")
    plt.xlabel("Weight w")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "loss_surfaces.png")
    plt.close()

    # convergence behavior under MSE vs MAE
    x_train = torch.linspace(-2, 2, 120).reshape(-1, 1)
    y_train = 1.8 * x_train + 0.2 + 0.5 * torch.randn_like(x_train)
    y_train[0] = 12.0  # outlier

    def fit(loss_name: str):
        w = torch.tensor([0.0], requires_grad=True)
        b = torch.tensor([0.0], requires_grad=True)
        curve = []
        for _ in range(60):
            pred = x_train * w + b
            loss = mse_loss(pred, y_train) if loss_name == "mse" else mae_loss(pred, y_train)
            loss.backward()
            with torch.no_grad():
                w -= 0.05 * w.grad
                b -= 0.05 * b.grad
                w.grad.zero_()
                b.grad.zero_()
            curve.append(loss.item())
        return curve

    mse_curve = fit("mse")
    mae_curve = fit("mae")
    plt.figure(figsize=(8, 4))
    plt.plot(mse_curve, label="MSE training")
    plt.plot(mae_curve, label="MAE training")
    plt.title("Convergence behavior: MSE vs MAE")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "convergence_comparison.png")
    plt.close()

    # outlier sensitivity demonstration
    y_true = torch.tensor([[0.0], [0.2], [0.1], [15.0]])
    y_pred = torch.tensor([[0.1], [0.1], [0.2], [0.0]])
    with open(Path(output_dir) / "summary.txt", "w", encoding="utf-8") as f:
        f.write(f"MSE with outlier: {mse_loss(y_pred, y_true).item():.4f}\\n")
        f.write(f"MAE with outlier: {mae_loss(y_pred, y_true).item():.4f}\\n")


if __name__ == "__main__":
    run()
