from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from sklearn.datasets import load_iris, make_classification, make_regression
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


def _split(
    x: np.ndarray,
    y: np.ndarray,
    validation_split: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return train_test_split(
        x,
        y,
        test_size=validation_split,
        random_state=seed,
        stratify=y if y.ndim == 1 and len(np.unique(y)) > 1 else None,
    )


def make_classification_data(samples: int = 500, seed: int = 42):
    x, y = make_classification(
        n_samples=samples,
        n_features=2,
        n_informative=2,
        n_redundant=0,
        n_clusters_per_class=1,
        class_sep=1.0,
        random_state=seed,
    )
    return x.astype(np.float32), y.astype(np.int64)


def make_regression_data(samples: int = 500, seed: int = 42):
    x, y = make_regression(
        n_samples=samples,
        n_features=1,
        noise=15,
        random_state=seed,
    )
    return x.astype(np.float32), y.astype(np.float32).reshape(-1, 1)


def make_iris_data(seed: int = 42):
    iris = load_iris()
    return iris.data.astype(np.float32), iris.target.astype(np.int64)


def make_dataloaders(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    validation_split: float = 0.2,
    seed: int = 42,
):
    x_train, x_val, y_train, y_val = _split(x, y, validation_split, seed)
    train_ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train))
    val_ds = TensorDataset(torch.from_numpy(x_val), torch.from_numpy(y_val))
    return (
        DataLoader(train_ds, batch_size=batch_size, shuffle=True),
        DataLoader(val_ds, batch_size=batch_size, shuffle=False),
    )
