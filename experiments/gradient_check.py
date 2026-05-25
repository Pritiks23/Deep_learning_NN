from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

from src.ml_fundamentals.gradients import analytical_vs_numerical


def run(output_dir: str = "outputs/gradient_check"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    model = nn.Sequential(nn.Linear(2, 4), nn.Sigmoid(), nn.Linear(4, 1))
    x = torch.randn(32, 2)
    y = torch.randn(32, 1)
    loss_fn = nn.MSELoss()

    result = analytical_vs_numerical(model, x, y, loss_fn)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist((result.analytical - result.numerical).detach().cpu().numpy().ravel(), bins=20)
    ax.set_title(f"Analytical - Numerical gradient diff\nmax abs diff={result.max_abs_diff:.2e}")
    ax.set_xlabel("Gradient difference")
    fig.tight_layout()
    fig.savefig(Path(output_dir) / "gradient_difference_hist.png")
    plt.close(fig)

    with open(Path(output_dir) / "summary.txt", "w", encoding="utf-8") as f:
        f.write("Analytical gradients are from backprop chain rule.\\n")
        f.write("Numerical gradients use finite differences and are expensive.\\n")
        f.write(f"Max absolute diff: {result.max_abs_diff:.6e}\\n")


if __name__ == "__main__":
    run()
