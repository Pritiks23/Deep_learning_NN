from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from src.ml_fundamentals.optimizers import Adam, MomentumSGD, SGD


def quadratic_loss(w: torch.Tensor) -> torch.Tensor:
    return 0.5 * (5 * w[0] ** 2 + w[1] ** 2)


def optimize(optimizer_name: str, steps: int = 80):
    w = torch.tensor([3.5, -3.5], requires_grad=True)
    trajectory = [w.detach().clone().numpy()]

    if optimizer_name == "sgd":
        opt = SGD(lr=0.08)
    elif optimizer_name == "momentum":
        opt = MomentumSGD(lr=0.08, momentum=0.9)
    elif optimizer_name == "adam":
        opt = Adam(lr=0.08)
    else:
        raise ValueError(optimizer_name)

    for _ in range(steps):
        if w.grad is not None:
            w.grad.zero_()
        loss = quadratic_loss(w)
        loss.backward()
        opt.step([w])
        trajectory.append(w.detach().clone().numpy())
    return trajectory


def run(output_dir: str = "outputs/optimizer_comparison"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    trajectories = {
        "SGD": optimize("sgd"),
        "Momentum": optimize("momentum"),
        "Adam": optimize("adam"),
    }

    plt.figure(figsize=(6, 6))
    for name, path in trajectories.items():
        path = np.asarray(path)
        plt.plot(path[:, 0], path[:, 1], marker="o", markersize=2, linewidth=1.5, label=name)
    plt.xlabel("w1")
    plt.ylabel("w2")
    plt.title("Optimizer trajectories on quadratic loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "optimizer_trajectories.png")
    plt.close()


if __name__ == "__main__":
    run()
