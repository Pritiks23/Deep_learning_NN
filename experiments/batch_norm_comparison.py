from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from src.ml_fundamentals.data import make_classification_data, make_dataloaders
from src.ml_fundamentals.models import MLP
from src.ml_fundamentals.train import train_classification_model
from src.ml_fundamentals.visualization import plot_training_curves


def run(output_dir: str = "outputs/batch_norm_comparison"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    x, y = make_classification_data(samples=700, seed=42)
    train_loader, val_loader = make_dataloaders(x, y, batch_size=32, validation_split=0.2, seed=42)

    variants = {
        "no_batch_norm": MLP(2, 64, 2, activation="relu", batch_norm=False),
        "with_batch_norm": MLP(2, 64, 2, activation="relu", batch_norm=True),
    }

    histories = {}
    grad_histories = {}
    for name, model in variants.items():
        history = train_classification_model(
            model,
            train_loader,
            val_loader,
            epochs=25,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.05),
            criterion=nn.CrossEntropyLoss(),
        )
        histories[f"{name}_val_acc"] = history.val_acc
        grad_histories[name] = history.gradient_norms

    plot_training_curves(histories, "Validation accuracy", str(Path(output_dir) / "batch_norm_accuracy.png"))
    plot_training_curves(grad_histories, "Gradient norm", str(Path(output_dir) / "batch_norm_gradient_norms.png"))


if __name__ == "__main__":
    run()
