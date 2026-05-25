from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch


def make_data(n=120, seed=42):
    torch.manual_seed(seed)
    x = torch.linspace(-2, 2, n).reshape(-1, 1)
    y = 3 * x + 1 + 0.4 * torch.randn_like(x)
    return x, y


def train(mode: str, epochs=25, lr=0.03):
    x, y = make_data()
    w = torch.zeros(1, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    losses = []

    if mode == "batch":
        batch_size = len(x)
    elif mode == "stochastic":
        batch_size = 1
    elif mode == "mini_batch":
        batch_size = 16
    else:
        raise ValueError(mode)

    for _ in range(epochs):
        idx = torch.randperm(len(x))
        for start in range(0, len(x), batch_size):
            batch_idx = idx[start : start + batch_size]
            xb, yb = x[batch_idx], y[batch_idx]
            y_pred = xb * w + b
            loss = torch.mean((y_pred - yb) ** 2)
            loss.backward()
            with torch.no_grad():
                w -= lr * w.grad
                b -= lr * b.grad
                w.grad.zero_()
                b.grad.zero_()
        full_loss = torch.mean((x * w + b - y) ** 2).item()
        losses.append(full_loss)
    return losses


def run(output_dir: str = "outputs/gradient_descent_modes"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    curves = {
        "Batch GD": train("batch"),
        "SGD": train("stochastic"),
        "Mini-batch SGD": train("mini_batch"),
    }
    plt.figure(figsize=(8, 4))
    for name, curve in curves.items():
        plt.plot(curve, label=name)
    plt.title("Gradient Descent Modes: convergence behavior")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "gd_modes_loss_curves.png")
    plt.close()


if __name__ == "__main__":
    run()
