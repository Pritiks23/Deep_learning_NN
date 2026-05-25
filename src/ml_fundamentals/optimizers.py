from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable

import torch


@dataclass
class SGD:
    lr: float = 1e-2

    def step(self, params: Iterable[torch.Tensor]):
        for p in params:
            if p.grad is None:
                continue
            p.data -= self.lr * p.grad


@dataclass
class MomentumSGD:
    lr: float = 1e-2
    momentum: float = 0.9

    def __post_init__(self):
        self.velocity: Dict[int, torch.Tensor] = {}

    def step(self, params: Iterable[torch.Tensor]):
        for p in params:
            if p.grad is None:
                continue
            key = id(p)
            if key not in self.velocity:
                self.velocity[key] = torch.zeros_like(p)
            self.velocity[key] = self.momentum * self.velocity[key] + p.grad
            p.data -= self.lr * self.velocity[key]


@dataclass
class Adam:
    lr: float = 1e-3
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8

    def __post_init__(self):
        self.m: Dict[int, torch.Tensor] = {}
        self.v: Dict[int, torch.Tensor] = {}
        self.t = 0

    def step(self, params: Iterable[torch.Tensor]):
        self.t += 1
        for p in params:
            if p.grad is None:
                continue
            key = id(p)
            if key not in self.m:
                self.m[key] = torch.zeros_like(p)
                self.v[key] = torch.zeros_like(p)
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * p.grad
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * (p.grad**2)
            m_hat = self.m[key] / (1 - self.beta1**self.t)
            v_hat = self.v[key] / (1 - self.beta2**self.t)
            p.data -= self.lr * m_hat / (torch.sqrt(v_hat) + self.eps)
