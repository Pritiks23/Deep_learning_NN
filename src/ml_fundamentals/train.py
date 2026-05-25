from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
from torch import nn

from .losses import l1_penalty, l2_penalty


@dataclass
class TrainingHistory:
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    train_acc: List[float] = field(default_factory=list)
    val_acc: List[float] = field(default_factory=list)
    gradient_norms: List[float] = field(default_factory=list)


def _accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    return (preds == y).float().mean().item()


def _grad_norm(model: nn.Module) -> float:
    sq_sum = 0.0
    for p in model.parameters():
        if p.grad is not None:
            sq_sum += float(torch.sum(p.grad**2))
    return sq_sum ** 0.5


def evaluate(model: nn.Module, dataloader, criterion: nn.Module):
    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    batches = 0
    with torch.no_grad():
        for xb, yb in dataloader:
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item())
            total_acc += _accuracy(logits, yb)
            batches += 1
    return total_loss / max(batches, 1), total_acc / max(batches, 1)


def train_classification_model(
    model: nn.Module,
    train_loader,
    val_loader,
    epochs: int,
    optimizer,
    criterion: nn.Module,
    l1_strength: float = 0.0,
    l2_strength: float = 0.0,
    clip_grad_norm: Optional[float] = None,
):
    history = TrainingHistory()

    for _ in range(epochs):
        model.train()
        epoch_loss = 0.0
        epoch_acc = 0.0
        batches = 0

        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            if l1_strength > 0:
                loss = loss + l1_penalty(model.parameters(), l1_strength)
            if l2_strength > 0:
                loss = loss + l2_penalty(model.parameters(), l2_strength)
            loss.backward()
            if clip_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
            history.gradient_norms.append(_grad_norm(model))
            optimizer.step()

            epoch_loss += float(loss.item())
            epoch_acc += _accuracy(logits, yb)
            batches += 1

        train_loss = epoch_loss / max(batches, 1)
        train_acc = epoch_acc / max(batches, 1)
        val_loss, val_acc = evaluate(model, val_loader, criterion)

        history.train_loss.append(train_loss)
        history.train_acc.append(train_acc)
        history.val_loss.append(val_loss)
        history.val_acc.append(val_acc)

    return history
