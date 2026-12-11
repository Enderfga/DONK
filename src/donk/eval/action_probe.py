"""Detect which controls are pressed from pixels -- the instrument behind the action-recoverability ratio."""

from __future__ import annotations

import numpy as np
import torch
from einops import rearrange
from torch import Tensor, nn

WINDOW = 8


class ActionProbe(nn.Module):
    """``(b, WINDOW, feat_dim, h, w)`` DINO features -> one logit per control."""

    def __init__(self, feat_dim: int, n_keys: int, width: int = 384, n_heads: int = 6, window: int = WINDOW):
        super().__init__()
        self.n_keys = n_keys


        self.window = window
        self.proj = nn.Linear(feat_dim, width)


        self.time_emb = nn.Parameter(0.02 * torch.randn(1, window, 1, width))
        self.queries = nn.Parameter(0.02 * torch.randn(1, n_keys, width))
        self.attn = nn.MultiheadAttention(width, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, 1)

    def forward(self, feats: Tensor) -> Tensor:
        """feats ``(b, t, c, h, w)`` with ``t == self.window`` -> ``(b, n_keys)`` logits."""
        b, t = feats.shape[:2]
        x = rearrange(feats, "b t c h w -> b t (h w) c")
        x = self.proj(x) + self.time_emb[:, :t]
        x = rearrange(x, "b t s d -> b (t s) d")
        q = self.queries.expand(b, -1, -1)
        pooled, _ = self.attn(q, x, x, need_weights=False)
        return self.head(self.norm(pooled)).squeeze(-1)


def probe_input(frames: Tensor, hw: tuple[int, int] | None) -> Tensor:
    """Resize ``(n, t, C, H, W)`` frames in [0, 1] to the probe's input size; ``None`` keeps them."""
    if hw is None or tuple(frames.shape[-2:]) == tuple(hw):
        return frames
    n, t = frames.shape[:2]
    x = torch.nn.functional.interpolate(
        frames.reshape(n * t, *frames.shape[2:]).float(), size=tuple(hw), mode="bilinear",
        antialias=True, align_corners=False,
    )
    return x.reshape(n, t, *x.shape[1:])


def window_targets(key_presses: Tensor, start: int, window: int = WINDOW) -> Tensor:
    """Which controls are held anywhere in the window -- the paper's "pressed within an 8-frame window"."""
    return (key_presses[:, start : start + window] > 0).any(dim=1).float()


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the precision-recall curve for one control, computed directly from the ranking."""
    pos = labels.sum()
    if pos == 0 or len(labels) == 0:
        return float("nan")
    order = np.argsort(-scores)
    hits = labels[order]
    cum = np.cumsum(hits)
    precision = cum / np.arange(1, len(hits) + 1)
    return float((precision * hits).sum() / pos)


def mean_ap(scores: np.ndarray, labels: np.ndarray) -> tuple[float, list[float]]:
    """(mAP, per-control AP) over ``(n, n_keys)`` score/label matrices; absent controls are skipped."""
    per = [average_precision(scores[:, k], labels[:, k]) for k in range(scores.shape[1])]
    valid = [a for a in per if not np.isnan(a)]
    return (float(np.mean(valid)) if valid else float("nan")), per
