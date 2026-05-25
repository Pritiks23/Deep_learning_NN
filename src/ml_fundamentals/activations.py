from __future__ import annotations

import torch


def sigmoid(x: torch.Tensor) -> torch.Tensor:
    return 1 / (1 + torch.exp(-x))


def relu(x: torch.Tensor) -> torch.Tensor:
    return torch.maximum(x, torch.zeros_like(x))


def softmax(x: torch.Tensor) -> torch.Tensor:
    x_shifted = x - x.max(dim=-1, keepdim=True).values
    exp_x = torch.exp(x_shifted)
    return exp_x / exp_x.sum(dim=-1, keepdim=True)


def derivative_sigmoid(x: torch.Tensor) -> torch.Tensor:
    s = sigmoid(x)
    return s * (1 - s)


def derivative_relu(x: torch.Tensor) -> torch.Tensor:
    return (x > 0).float()
