"""Rotary position embeddings for the world model's temporal and spatial attention."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch import Tensor


class RoPE(nn.Module):
    """Inspired from https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_ltx.py#L179"""

    w: Tensor

    def __init__(
        self,
        dim: int,
        fps: int = 10,
        max_period_sec: float = 64.0,
    ) -> None:
        super().__init__()

        self.dim = dim
        self.fps = fps
        self.max_period_sec = max_period_sec

        n_rope = 1
        self.dim_group = 2 * n_rope

        ds = torch.arange(self.dim // self.dim_group, dtype=torch.float32)
        self.register_buffer(
            "w", torch.exp(ds * (-math.log(self.max_period_sec) * 2 / self.dim)), persistent=False
        )

    def _prepare_video_coords(
        self,
        num_frames: int,
        device: torch.device,
        offset: Tensor | None = None,
    ) -> torch.Tensor:

        grid_t = torch.arange(num_frames, dtype=torch.float32, device=device)
        if offset is not None:
            grid_t = grid_t + offset.float()
        grid = torch.meshgrid(grid_t, indexing="ij")
        grid = torch.stack(grid, dim=0)

        grid[0:1] = grid[0:1] / self.fps

        grid = grid.transpose(0, 1)
        return grid

    def forward(
        self, n_frames: int, device: torch.device, offset: Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        grid = self._prepare_video_coords(n_frames, device=device, offset=offset)

        freqs = self.w * grid.unsqueeze(-1)  # type: ignore
        freqs = freqs.flatten(1)

        cos_freqs = freqs.cos().repeat_interleave(2, dim=-1)
        sin_freqs = freqs.sin().repeat_interleave(2, dim=-1)

        if self.dim % self.dim_group != 0:
            cos_padding = torch.ones_like(cos_freqs[:, : self.dim % self.dim_group])
            sin_padding = torch.zeros_like(cos_freqs[:, : self.dim % self.dim_group])
            cos_freqs = torch.cat([cos_padding, cos_freqs], dim=-1)
            sin_freqs = torch.cat([sin_padding, sin_freqs], dim=-1)

        return cos_freqs, sin_freqs


class SpatialRoPE2D(nn.Module):
    """Axial 2D rotary position embedding for the spatial (height x width) attention."""

    inv_freq: Tensor

    def __init__(self, dim: int, max_period: float = 100.0) -> None:
        super().__init__()
        assert dim % 4 == 0, f"2D RoPE needs head_dim divisible by 4, got {dim}"
        assert max_period >= 2, f"max_period is in tokens and must be >= 2 (Nyquist), got {max_period}"
        self.dim = dim
        self.max_period = max_period
        self.n_freqs = (dim // 2) // 2


        inv_freq_min = 2 * math.pi / max_period
        inv_freq_max = math.pi
        k = torch.arange(self.n_freqs, dtype=torch.float32)
        inv_freq = inv_freq_min * (inv_freq_max / inv_freq_min) ** (k / max(self.n_freqs - 1, 1))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _axis_cos_sin(self, size: int, device: torch.device) -> tuple[Tensor, Tensor]:
        coords = torch.arange(size, dtype=torch.float32, device=device)
        freqs = coords[:, None] * self.inv_freq[None, :]
        cos = freqs.cos().repeat_interleave(2, dim=-1)
        sin = freqs.sin().repeat_interleave(2, dim=-1)
        return cos, sin

    def forward(self, height: int, width: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        cos_y, sin_y = self._axis_cos_sin(height, device)
        cos_x, sin_x = self._axis_cos_sin(width, device)


        cos_y, sin_y = (t[:, None, :].expand(height, width, -1) for t in (cos_y, sin_y))
        cos_x, sin_x = (t[None, :, :].expand(height, width, -1) for t in (cos_x, sin_x))
        cos = torch.cat([cos_y, cos_x], dim=-1).reshape(height * width, self.dim)
        sin = torch.cat([sin_y, sin_x], dim=-1).reshape(height * width, self.dim)
        return cos, sin
