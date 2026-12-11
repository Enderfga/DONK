"""The batch container the models read: video frames plus their aligned actions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from donk.world_model.actions_config import ActionTensors


@dataclass
class VideoActionBatch:
    """A batch of video frames and the aligned actions that produced them."""


    _TENSOR_ATTRIBUTES = ["video"]

    video: torch.Tensor | None
    actions: ActionTensors


    domain: torch.Tensor | None = None


    latents: torch.Tensor | None = None


    physics: torch.Tensor | None = None

    def to(self, *args: Any, **kwargs: Any) -> VideoActionBatch:
        """Propagate ``torch.Tensor.to`` to the video/latents and the actions."""
        return VideoActionBatch(
            video=self.video.to(*args, **kwargs) if self.video is not None else None,
            actions=self.actions.to(*args, **kwargs),
            domain=self.domain.to(*args, **kwargs) if self.domain is not None else None,
            latents=self.latents.to(*args, **kwargs) if self.latents is not None else None,
            physics=self.physics.to(*args, **kwargs) if self.physics is not None else None,
        )

    def pin_memory(self) -> VideoActionBatch:
        """Propagate ``torch.Tensor.pin_memory`` to the video/latents and the actions (loader hook)."""
        return VideoActionBatch(
            video=self.video.pin_memory() if self.video is not None else None,
            actions=self.actions.pin_memory(),
            domain=self.domain.pin_memory() if self.domain is not None else None,
            latents=self.latents.pin_memory() if self.latents is not None else None,
            physics=self.physics.pin_memory() if self.physics is not None else None,
        )

    def clone(self) -> VideoActionBatch:
        """Deep-copy the batch, propagating ``torch.Tensor.clone`` to the video/latents and actions."""
        return VideoActionBatch(
            video=self.video.clone() if self.video is not None else None,
            actions=self.actions.clone(),
            domain=self.domain.clone() if self.domain is not None else None,
            latents=self.latents.clone() if self.latents is not None else None,
            physics=self.physics.clone() if self.physics is not None else None,
        )

    def __len__(self) -> int:
        lead = self.video if self.video is not None else self.latents
        assert lead is not None, "a batch must carry video or latents"
        assert lead.shape[0] == self.actions.batch_size
        return lead.shape[0]

    def slice_time(self, start: int | None, end: int | None, *, fps: int) -> VideoActionBatch:
        """Slice the batch in time to ``[start, end)``. Views the tensors, does not copy."""
        assert self.latents is None, "slice_time is frame-indexed; latent batches are latent-indexed"
        return VideoActionBatch(
            video=self.video[:, start:end],
            actions=self.actions.slice_time(start, end),
            domain=self.domain,
            physics=self.physics[:, start:end] if self.physics is not None else None,
        )

    def cat_time(self, other: VideoActionBatch) -> VideoActionBatch:
        """Concatenate with another batch along the time dimension."""
        assert len(self) == len(other), f"Batch sizes must match: {len(self)} != {len(other)}"
        assert self.latents is None and other.latents is None, "cat_time expects pixel batches"
        return VideoActionBatch(
            video=torch.cat([self.video, other.video.to(self.video.device)], dim=1),
            actions=self.actions.cat_time(other.actions.to(self.actions.key_presses.device)),
            domain=self.domain,
            physics=(
                torch.cat([self.physics, other.physics.to(self.physics.device)], dim=1)
                if self.physics is not None and other.physics is not None
                else None
            ),
        )
