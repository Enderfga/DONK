"""Video decoding via torchcodec, from raw in-tar bytes."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def decode_frames(
    video_bytes: bytes,
    frame_indices: list[int],
    frame_size: tuple[int, int] | None = None,
) -> torch.Tensor:
    """Decode the given frame indices into a uint8 tensor of shape (T, C, H, W)."""
    from torchcodec.decoders import VideoDecoder

    decoder = VideoDecoder(video_bytes, device="cpu")
    frames = decoder.get_frames_at(frame_indices).data
    if frame_size is not None:
        frames = _resize(frames, frame_size)
    return frames


def _resize(frames: torch.Tensor, frame_size: tuple[int, int]) -> torch.Tensor:
    """Resample (T, C, H, W) uint8 frames to `frame_size=(H, W)`, returning uint8."""
    import torch
    import torch.nn.functional as F

    if tuple(frames.shape[-2:]) == tuple(frame_size):
        return frames
    resized = F.interpolate(
        frames.float(), size=frame_size, mode="bilinear", align_corners=False, antialias=True
    )
    return resized.round().clamp_(0, 255).to(torch.uint8)
