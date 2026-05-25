from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

from src.ml_fundamentals.data import make_iris_data, make_dataloaders
from src.ml_fundamentals.models import MLP
from src.ml_fundamentals.train import train_classification_model


def run(output_dir: str = "outputs/bias_variance"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    x, y = make_iris_data(seed=42)
    train_loader, val_loader = make_dataloaders(x, y, batch_size=16, validation_split=0.3, seed=42)

    models = {
        "underfit_small": MLP(4, 4, 3, activation="sigmoid"),
        "balanced": MLP(4, 16, 3, activation="relu"),
        "overfit_large": MLP(4, 128, 3, activation="relu"),
    }

    train_acc, val_acc, complexity = {}, {}, {}
    for name, model in models.items():
        history = train_classification_model(
            model,
            train_loader,
            val_loader,
            epochs=60,
            optimizer=torch.optim.Adam(model.parameters(), lr=0.02),
            criterion=nn.CrossEntropyLoss(),
        )
        train_acc[name] = history.train_acc
        val_acc[name] = history.val_acc
        complexity[name] = sum(p.numel() for p in model.parameters())

    plt.figure(figsize=(8, 4))
    x_labels = list(models.keys())
    plt.bar([f"train_{n}" for n in x_labels], [train_acc[n][-1] for n in x_labels], alpha=0.7)
    plt.bar([f"val_{n}" for n in x_labels], [val_acc[n][-1] for n in x_labels], alpha=0.7)
    plt.xticks(rotation=25)
    plt.ylabel("Accuracy")
    plt.title("Bias-variance tradeoff (final accuracy)")
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "bias_variance_accuracy.png")
    plt.close()

    with open(Path(output_dir) / "summary.txt", "w", encoding="utf-8") as f:
        for name in x_labels:
            f.write(f"{name}: params={complexity[name]}, train_acc={train_acc[name][-1]:.3f}, val_acc={val_acc[name][-1]:.3f}\\n")


if __name__ == "__main__":
    run()
