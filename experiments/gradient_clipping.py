from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.ml_fundamentals.train import train_classification_model


def run(output_dir: str = "outputs/gradient_clipping"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    x = torch.randn(1200, 30) * 20.0
    y = torch.randint(0, 3, (1200,))
    dataset = TensorDataset(x, y)
    train_loader = DataLoader(dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(dataset, batch_size=64, shuffle=False)

    def build_model():
        return nn.Sequential(
            nn.Linear(30, 128),
            nn.Sigmoid(),
            nn.Linear(128, 128),
            nn.Sigmoid(),
            nn.Linear(128, 3),
        )

    no_clip_model = build_model()
    clip_model = build_model()

    no_clip_history = train_classification_model(
        no_clip_model,
        train_loader,
        val_loader,
        epochs=12,
        optimizer=torch.optim.SGD(no_clip_model.parameters(), lr=0.8),
        criterion=nn.CrossEntropyLoss(),
    )
    clip_history = train_classification_model(
        clip_model,
        train_loader,
        val_loader,
        epochs=12,
        optimizer=torch.optim.SGD(clip_model.parameters(), lr=0.8),
        criterion=nn.CrossEntropyLoss(),
        clip_grad_norm=1.0,
    )

    plt.figure(figsize=(8, 4))
    plt.plot(no_clip_history.gradient_norms, label="No clipping")
    plt.plot(clip_history.gradient_norms, label="Clip norm=1.0")
    plt.title("Gradient norm stabilization with clipping")
    plt.xlabel("Training step")
    plt.ylabel("Gradient norm")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "gradient_norms_clipping.png")
    plt.close()


if __name__ == "__main__":
    run()
