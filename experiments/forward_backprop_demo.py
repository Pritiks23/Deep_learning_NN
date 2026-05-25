from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch


def run(output_dir: str = "outputs/forward_backprop"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    x = torch.randn(20, 2)
    y = torch.randn(20, 1)

    w1 = torch.randn(2, 3, requires_grad=True)
    b1 = torch.zeros(3, requires_grad=True)
    w2 = torch.randn(3, 1, requires_grad=True)
    b2 = torch.zeros(1, requires_grad=True)

    # Forward pass with explicit weighted sums and activations
    z1 = x @ w1 + b1
    a1 = torch.sigmoid(z1)
    z2 = a1 @ w2 + b2
    loss = torch.mean((z2 - y) ** 2)

    # Backpropagation
    loss.backward()

    gradients = {
        "dL/dW1": w1.grad.norm().item(),
        "dL/db1": b1.grad.norm().item(),
        "dL/dW2": w2.grad.norm().item(),
        "dL/db2": b2.grad.norm().item(),
    }

    plt.figure(figsize=(6, 4))
    plt.bar(list(gradients.keys()), list(gradients.values()))
    plt.title("Gradient flow through layers (chain rule)")
    plt.ylabel("Gradient norm")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "gradient_flow_bar.png")
    plt.close()

    with open(Path(output_dir) / "summary.txt", "w", encoding="utf-8") as f:
        f.write("Forward pass: z1=XW1+b1, a1=sigmoid(z1), z2=a1W2+b2\\n")
        f.write(f"Loss (MSE): {loss.item():.6f}\\n")
        for k, v in gradients.items():
            f.write(f"{k} norm: {v:.6f}\\n")


if __name__ == "__main__":
    run()
