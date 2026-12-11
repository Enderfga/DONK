"""Exponential moving averages used during training."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor


class ModelEMA:
    """Exponential moving average over model parameters."""

    def __init__(
        self, model: nn.Module, decay: float = 0.9998, unbias: bool = True, offload: bool = False,
        every: int = 1,
    ):
        """Args:"""
        self.decay = decay
        self.unbias = unbias
        self.model = model
        self.state: dict[str, torch.Tensor] = {}
        self.count: float = 0.0
        self.offload = offload
        if every < 1:
            raise ValueError(f"every must be >= 1, got {every}")
        self.every = every
        self._calls = 0


        for name, param in model.named_parameters():
            if param.requires_grad and param.is_floating_point():
                if offload:
                    shadow = param.data.detach().to("cpu", copy=True)

                    shadow = shadow.pin_memory() if torch.cuda.is_available() else shadow
                else:
                    shadow = param.data.detach().clone()
                self.state[name] = shadow

    @torch.no_grad()
    def step(self) -> None:
        if self.decay == 0.0:
            return
        self._calls += 1
        if self._calls % self.every:
            return
        decay = self.decay**self.every

        if self.unbias:
            self.count = self.count * decay + 1
            w = 1.0 / self.count
        else:
            w = 1.0 - decay

        for name, param in self.model.named_parameters():
            if name not in self.state:
                continue
            source = param.data.detach()
            if source.device != self.state[name].device:


                source = source.to(self.state[name].device)
            self.state[name].mul_(1 - w).add_(source, alpha=w)

    @contextmanager
    def average_parameters(self) -> Iterator[None]:
        """Temporarily swap model parameters with EMA values."""
        if self.decay == 0.0:
            yield
            return

        original: dict[str, torch.Tensor] = {}
        try:
            for name, param in self.model.named_parameters():
                if name in self.state:


                    original[name] = param.data.detach().to(self.state[name].device, copy=True)
                    param.data.copy_(self.state[name])
            yield
        finally:
            for name, param in self.model.named_parameters():
                if name in original:
                    param.data.copy_(original[name])

    def state_dict(self) -> dict[str, Any]:
        return {"state": self.state, "count": self.count}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self.count = state_dict["count"]
        for name, val in state_dict["state"].items():
            if name in self.state:
                self.state[name].copy_(val)


class DistributedEMA(nn.Module):
    """Exponential moving average of a scalar, averaged across distributed ranks on ``compute``."""

    _ema: Tensor

    def __init__(self, decay: float, initial_value: float = 0.0, device: str | int | torch.device = "cpu"):
        super().__init__()
        self.decay = decay


        self.register_buffer("_ema", torch.tensor(initial_value, dtype=torch.double, device=device))

    def update(self, values: Tensor) -> None:
        """Update EMA with the mean of ``values`` (local to this rank)."""
        batch_mean = values.detach().to(dtype=torch.double).mean()
        self._ema = self.decay * self._ema + (1 - self.decay) * batch_mean

    def all_reduce(self) -> None:
        """Average the EMA in-place across ranks."""
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(self._ema, op=dist.ReduceOp.AVG)

    def compute(self) -> float:
        """Average the EMA across ranks and return the value."""
        self.all_reduce()
        return self._ema.item()

    @property
    def value(self) -> float:
        return self._ema.item()
