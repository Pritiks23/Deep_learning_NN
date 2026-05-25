from __future__ import annotations

import torch


def mse_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    return torch.mean((y_pred - y_true) ** 2)


def mae_loss(y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(y_pred - y_true))


def l1_penalty(parameters, strength: float) -> torch.Tensor:
    return strength * sum(torch.sum(torch.abs(p)) for p in parameters)


def l2_penalty(parameters, strength: float) -> torch.Tensor:
    return strength * sum(torch.sum(p**2) for p in parameters)
