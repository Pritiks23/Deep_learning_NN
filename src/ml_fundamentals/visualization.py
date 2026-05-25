from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


sns.set_theme(style="whitegrid")


def ensure_dir(path: str | Path):
    Path(path).mkdir(parents=True, exist_ok=True)


def plot_training_curves(history_dict, metric: str, save_path: str):
    plt.figure(figsize=(8, 5))
    for label, values in history_dict.items():
        plt.plot(values, label=label)
    plt.xlabel("Epoch")
    plt.ylabel(metric)
    plt.title(f"{metric} comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_activation_curves(x, activations, derivatives, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, y in activations.items():
        axes[0].plot(x, y, label=name)
    axes[0].set_title("Activation functions")
    axes[0].legend()

    for name, y in derivatives.items():
        axes[1].plot(x, y, label=name)
    axes[1].set_title("Derivatives")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, class_names, save_path: str):
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion matrix")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()
