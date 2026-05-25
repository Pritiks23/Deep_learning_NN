from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch import nn

from src.ml_fundamentals.data import make_classification_data, make_dataloaders
from src.ml_fundamentals.models import MLP
from src.ml_fundamentals.train import train_classification_model
from src.ml_fundamentals.visualization import plot_confusion_matrix


def run(output_dir: str = "outputs/explainability"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    x, y = make_classification_data(samples=500, seed=21)
    train_loader, val_loader = make_dataloaders(x, y, batch_size=32, validation_split=0.2, seed=21)

    model = MLP(2, 32, 2, activation="relu")
    history = train_classification_model(
        model,
        train_loader,
        val_loader,
        epochs=25,
        optimizer=torch.optim.Adam(model.parameters(), lr=0.02),
        criterion=nn.CrossEntropyLoss(),
    )

    # decision boundary
    xx, yy = np.meshgrid(np.linspace(x[:, 0].min() - 1, x[:, 0].max() + 1, 200), np.linspace(x[:, 1].min() - 1, x[:, 1].max() + 1, 200))
    grid = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32)
    with torch.no_grad():
        preds = torch.argmax(model(grid), dim=1).numpy().reshape(xx.shape)

    plt.figure(figsize=(6, 5))
    plt.contourf(xx, yy, preds, alpha=0.3, levels=2)
    plt.scatter(x[:, 0], x[:, 1], c=y, s=12, cmap="coolwarm", edgecolors="k", linewidths=0.1)
    plt.title("Decision boundary visualization")
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "decision_boundary.png")
    plt.close()

    # confusion matrix on validation set
    y_true, y_pred = [], []
    model.eval()
    with torch.no_grad():
        for xb, yb in val_loader:
            logits = model(xb)
            pred = torch.argmax(logits, dim=1)
            y_true.extend(yb.numpy().tolist())
            y_pred.extend(pred.numpy().tolist())
    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_names=["class0", "class1"], save_path=str(Path(output_dir) / "confusion_matrix.png"))

    # hidden activation distribution
    first_linear = model.net[0]
    with torch.no_grad():
        hidden = torch.relu(first_linear(torch.tensor(x, dtype=torch.float32))).numpy().ravel()
    plt.figure(figsize=(6, 4))
    plt.hist(hidden, bins=40)
    plt.title("Hidden layer activation distribution")
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "hidden_activation_distribution.png")
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.plot(history.train_loss, label="train_loss")
    plt.plot(history.val_loss, label="val_loss")
    plt.title("Loss curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "loss_curves.png")
    plt.close()


if __name__ == "__main__":
    run()
