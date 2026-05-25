from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

from src.ml_fundamentals.data import make_classification_data, make_dataloaders
from src.ml_fundamentals.models import MLP
from src.ml_fundamentals.train import train_classification_model


def run(output_dir: str = "outputs/regularization"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    x, y = make_classification_data(samples=140, seed=11)
    train_loader, val_loader = make_dataloaders(x, y, batch_size=16, validation_split=0.5, seed=11)

    settings = {
        "no_reg": {"l1": 0.0, "l2": 0.0, "dropout": 0.0},
        "l1": {"l1": 1e-4, "l2": 0.0, "dropout": 0.0},
        "l2": {"l1": 0.0, "l2": 1e-4, "dropout": 0.0},
        "dropout": {"l1": 0.0, "l2": 0.0, "dropout": 0.3},
    }

    train_curves, val_curves = {}, {}
    weight_values = {}
    for name, cfg in settings.items():
        model = MLP(2, 128, 2, activation="relu", dropout=cfg["dropout"])
        history = train_classification_model(
            model,
            train_loader,
            val_loader,
            epochs=40,
            optimizer=torch.optim.Adam(model.parameters(), lr=0.02),
            criterion=nn.CrossEntropyLoss(),
            l1_strength=cfg["l1"],
            l2_strength=cfg["l2"],
        )
        train_curves[name] = history.train_loss
        val_curves[name] = history.val_loss
        weight_values[name] = torch.cat([p.detach().flatten() for p in model.parameters()]).numpy()

    plt.figure(figsize=(8, 4))
    for name, curve in train_curves.items():
        plt.plot(curve, label=f"train_{name}")
    for name, curve in val_curves.items():
        plt.plot(curve, linestyle="--", label=f"val_{name}")
    plt.title("Overfitting and regularization")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend(ncol=2, fontsize=8)
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "train_val_loss_regularization.png")
    plt.close()

    plt.figure(figsize=(8, 4))
    for name, weights in weight_values.items():
        plt.hist(weights, bins=40, alpha=0.35, label=name)
    plt.title("Weight distributions by regularization")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "weight_distributions.png")
    plt.close()


if __name__ == "__main__":
    run()
