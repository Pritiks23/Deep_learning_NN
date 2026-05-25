from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class GradientCheckResult:
    analytical: torch.Tensor
    numerical: torch.Tensor
    max_abs_diff: float


def numerical_gradient(
    func,
    tensor: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    grad = torch.zeros_like(tensor)
    flat = tensor.view(-1)
    grad_flat = grad.view(-1)

    for i in range(flat.numel()):
        original = flat[i].item()
        flat[i] = original + eps
        plus = func().item()
        flat[i] = original - eps
        minus = func().item()
        flat[i] = original
        grad_flat[i] = (plus - minus) / (2 * eps)
    return grad


def analytical_vs_numerical(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    loss_fn,
    eps: float = 1e-5,
) -> GradientCheckResult:
    model.zero_grad()
    loss = loss_fn(model(x), y)
    loss.backward()

    first_param = next(model.parameters())
    analytical = first_param.grad.detach().clone()

    def wrapped_loss():
        return loss_fn(model(x), y)

    numerical = numerical_gradient(wrapped_loss, first_param.data, eps=eps)
    max_diff = torch.max(torch.abs(analytical - numerical)).item()
    return GradientCheckResult(analytical, numerical, max_diff)
