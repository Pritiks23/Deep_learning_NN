from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

from src.ml_fundamentals.activations import derivative_relu, derivative_sigmoid, relu, sigmoid, softmax
from src.ml_fundamentals.data import make_classification_data, make_dataloaders
from src.ml_fundamentals.models import MLP
from src.ml_fundamentals.train import train_classification_model
from src.ml_fundamentals.visualization import plot_activation_curves, plot_training_curves


def run(output_dir: str = "outputs/activation_comparison"):
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    x = torch.linspace(-8, 8, 300)
    activations = {
        "Sigmoid": sigmoid(x).numpy(),
        "ReLU": relu(x).numpy(),
    }
    derivatives = {
        "Sigmoid'": derivative_sigmoid(x).numpy(),
        "ReLU'": derivative_relu(x).numpy(),
    }
    plot_activation_curves(x.numpy(), activations, derivatives, str(Path(output_dir) / "activation_derivative_curves.png"))

    z = torch.tensor([[1.0, 2.0, 3.0]])
    probs = softmax(z).numpy().ravel()
    plt.figure(figsize=(4, 3))
    plt.bar(["c1", "c2", "c3"], probs)
    plt.title("Softmax probability output")
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "softmax_probabilities.png")
    plt.close()

    x_data, y_data = make_classification_data(samples=500, seed=7)
    train_loader, val_loader = make_dataloaders(x_data, y_data, batch_size=32, validation_split=0.2, seed=7)

    histories = {}
    for activation in ("sigmoid", "relu"):
        model = MLP(2, 32, 2, activation=activation)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
        history = train_classification_model(model, train_loader, val_loader, 25, optimizer, nn.CrossEntropyLoss())
        histories[f"{activation}_val_acc"] = history.val_acc

    plot_training_curves(histories, "Validation accuracy", str(Path(output_dir) / "activation_accuracy_comparison.png"))


if __name__ == "__main__":
    run()
