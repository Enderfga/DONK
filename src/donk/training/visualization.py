"""Video helpers for logging codec/world-model reconstructions to Weights & Biases."""

from __future__ import annotations

import os

import logging
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, ConfigDict
from torch import Tensor

if TYPE_CHECKING:
    from donk.world_model.actions_config import ActionTensors


def video_to_uint8(video: Tensor) -> Tensor:
    """Convert a floating-point video in [0, 1] to uint8 in [0, 255] (no-op if already uint8)."""
    if video.dtype != torch.uint8:
        if not torch.is_floating_point(video):
            raise ValueError(f"Expected uint8 or floating point video tensor, got dtype {video.dtype}")


        video = video.float()
        video = torch.clamp(video * 255.0, 0, 255).to(torch.uint8)
    return video


def draw_text_on_first_frame(video: Tensor, texts: list[str]) -> Tensor:
    """Draw text labels on the first frame of each batch item."""
    video = video.clone()
    for i, text in enumerate(texts):
        frame = video[i, 0]
        img = Image.fromarray(rearrange(frame.cpu().numpy(), "c h w -> h w c"))
        draw = ImageDraw.Draw(img, "RGBA")
        try:
            font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
        except OSError:
            font = ImageFont.load_default()
        bbox = draw.textbbox((0, 0), text, font=font)
        text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        padding = 4
        draw.rectangle([4, 4, 4 + text_w + 2 * padding, 4 + text_h + 2 * padding], fill=(0, 0, 0, 180))
        draw.text((4 + padding, 4 + padding), text, fill="white", font=font)
        video[i, 0] = torch.from_numpy(rearrange(np.array(img)[..., :3], "h w c -> c h w"))
    return video


def write_video_ffmpeg(
    filename: str | Path,
    video_tensor: Tensor,
    fps: float = 10,
    video_codec: str = "libx264",
    crf: int = 23,
    preset: str = "medium",
) -> None:
    """Write a ``(T, C, H, W)`` video to ``filename`` using ffmpeg (video-only, no audio)."""
    video_np = video_to_uint8(video_tensor).permute(0, 2, 3, 1).detach().cpu().numpy()
    _, H, W, _ = video_np.shape

    v_args = [
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{W}x{H}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
    ]
    out_args = [
        "-vcodec",
        video_codec,
        "-preset",
        preset,
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
    ]

    cmd = ["ffmpeg", "-y", *v_args, *out_args, str(filename)]
    res = subprocess.run(cmd, input=video_np.tobytes(), capture_output=True, timeout=120)

    if res.returncode:
        raise RuntimeError(f"ffmpeg failed ({res.returncode}):\n{res.stderr.decode()}")


class VideoForWandb(BaseModel):
    """A video (with optional caption) to be logged to Weights & Biases."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    video: Tensor
    caption: str | None = None


@contextmanager
def videos_for_wandb(videos: dict[str, VideoForWandb], fps: float = 10) -> Iterator[dict]:
    """Encode video tensors to temp mp4 files and yield ``wandb.Video`` objects."""
    import wandb

    tmp_files: list[tempfile._TemporaryFileWrapper] = []
    try:
        wandb_videos: dict[str, wandb.Video] = {}
        for key, value in videos.items():
            video_tensor = videos_to_grid(value.video)

            f = tempfile.NamedTemporaryFile(suffix=".mp4", delete=True)
            tmp_files.append(f)
            write_video_ffmpeg(f.name, video_tensor.cpu(), fps=fps)
            wandb_videos[key] = wandb.Video(f.name, format="mp4", caption=value.caption)

        yield wandb_videos
    finally:
        for f in tmp_files:
            f.close()


def videos_to_grid(video: Tensor) -> Tensor:
    """Arrange a batch of videos into a square-ish grid (wandb-style layout)."""
    if video.ndim < 4:
        raise ValueError("Video must be at least 4 dimensions: time, channels, height, width")
    if video.ndim == 4:
        video = video.unsqueeze(0)
    b, t, c, h, w = video.shape

    if video.dtype != torch.uint8:
        logging.warning("Converting video data to uint8")
        video = video_to_uint8(video)

    def is_power2(num: int) -> bool:
        return num != 0 and ((num & (num - 1)) == 0)


    if not is_power2(video.shape[0]):
        len_addition = int(2 ** video.shape[0].bit_length() - video.shape[0])
        video = torch.cat(
            (video, torch.zeros(len_addition, t, c, h, w, dtype=video.dtype, device=video.device)),
            dim=0,
        )

    n_rows = 2 ** ((b.bit_length() - 1) // 2)
    video = rearrange(video, "(n_rows n_cols) t c h w -> t c (n_rows h) (n_cols w)", n_rows=n_rows)

    return video


def visualize_batch(videos: Tensor, actions: ActionTensors, action_temporal_downsampling: int = 1) -> Tensor:
    """Overlay a per-item keyboard HUD onto a batch of videos."""
    if action_temporal_downsampling > 1:
        d = action_temporal_downsampling
        n = actions.key_presses.shape[1] // d * d
        actions = actions.slice_time(0, n)

        actions.key_presses = actions.key_presses.unflatten(1, (-1, d)).any(dim=2).int()


        if actions.mouse_movements.numel() > 0:
            actions.mouse_movements = actions.mouse_movements.unflatten(1, (-1, d)).sum(dim=2)
    assert videos.shape[:2] == actions.key_presses.shape[:2], (
        f"Mismatch: {videos.shape[:2]=}, {actions.key_presses.shape[:2]=}"
    )
    visualized_videos = [
        visualize_sample(videos[i], actions.slice_batch(i, i + 1)) for i in range(videos.shape[0])
    ]
    return torch.stack(visualized_videos, dim=0)


def visualize_sample(video: Tensor, actions: ActionTensors) -> Tensor:
    """Overlay the action HUD (mouse pad + keyboard) onto a single ``(T, C, H, W)`` video."""
    video = video.clone().to("cpu")

    if video.dtype != torch.uint8:
        video = torch.clamp(video, 0, 1)
        video = (video * 255).to(torch.uint8)


    if os.environ.get("DONK_VIZ_NO_HUD") == "1":
        return video

    overlay_height = video.shape[2] // 4
    keyboard_overlay = draw_keyboard_video(
        actions.key_presses[0].to("cpu"),
        valid_keys=actions.config.valid_keys,
        width=int(overlay_height * 2.5),
        height=overlay_height,
        fade_frames=1,
    )


    mouse = actions.mouse_movements
    gap_w = max(2, overlay_height // 40)
    combined_w = keyboard_overlay.shape[-1] + gap_w + overlay_height


    has_mouse = mouse.numel() > 0 and bool((mouse != 0).any())
    if has_mouse and mouse.shape[1] == video.shape[0] and combined_w + 20 <= video.shape[3]:
        mouse_overlay = draw_mouse_video(mouse[0].to("cpu"), size=overlay_height)
        gap = torch.zeros((video.shape[0], 3, overlay_height, gap_w), dtype=torch.uint8)
        keyboard_overlay = torch.cat([mouse_overlay, gap, keyboard_overlay], dim=-1)
    return overlay_video(video, keyboard_overlay, corner="top-right", xpad=10, ypad=10, opacity=0.5)


def draw_mouse_video(
    mouse_movements: Tensor,
    size: int = 300,
    max_mouse_movement: int = 2048,
    trail_frames: int = 8,
    background_color: tuple[int, int, int] = (0, 0, 0),
    grid_color: tuple[int, int, int] = (50, 50, 50),
    current_color: tuple[int, int, int] = (100, 200, 255),
) -> Tensor:
    """Render per-frame mouse deltas (dyaw, dpitch) as a vector on a square pad with a fading trail."""
    from donk.world_model.schedule import symlog_normalize

    deltas = symlog_normalize(
        mouse_movements.float(), scale=1.0, max_value=max_mouse_movement
    ).clamp(-1.0, 1.0)
    center = size / 2
    radius = size / 2 - 2

    xy = (deltas * radius + center).numpy()

    frames = []
    for t in range(deltas.shape[0]):
        img = Image.new("RGB", (size, size), background_color)
        draw = ImageDraw.Draw(img)
        c = int(center)
        draw.line([(c, 0), (c, size)], fill=grid_color, width=1)
        draw.line([(0, c), (size, c)], fill=grid_color, width=1)
        for back in range(min(trail_frames, t), 0, -1):
            alpha = 1.0 - back / (trail_frames + 1)
            color = tuple(int(g + (cur - g) * alpha * 0.5) for g, cur in zip(grid_color, current_color))
            px, py = xy[t - back]
            draw.line([(c, c), (px, py)], fill=color, width=1)
        px, py = xy[t]
        draw.line([(c, c), (px, py)], fill=current_color, width=2)
        r = max(2, size // 60)
        draw.ellipse([px - r, py - r, px + r, py + r], fill=current_color)
        frames.append(torch.from_numpy(np.array(img, dtype=np.uint8)).permute(2, 0, 1))

    return torch.stack(frames, dim=0)


def draw_keyboard_video(
    key_presses: Tensor,
    valid_keys: list[str],
    width: int = 800,
    height: int = 300,
    background_color: tuple[int, int, int] = (0, 0, 0),
    key_color: tuple[int, int, int] = (50, 50, 50),
    pressed_color: tuple[int, int, int] = (100, 200, 255),
    outline_width: int = 1,
    fade_frames: int = 5,
) -> Tensor:
    """Render keyboard key presses over time with a fade-out highlight."""


    cs2_aliases = {
        "attack": "LButton", "attack2": "RButton", "forward": "W", "back": "S",
        "move_left": "A", "move_right": "D", "jump": "Space", "duck": "LControlKey",
        "speed": "LShiftKey", "reload": "R", "use": "E", "look_at_weapon": "F",
    }
    valid_keys = [cs2_aliases.get(key, key) for key in valid_keys]

    n_steps = key_presses.shape[0]
    key_presses_np = key_presses.cpu().numpy()
    num_keys = len(valid_keys)


    last_pressed_frame = np.full(num_keys, -fade_frames - 1, dtype=np.int32)

    max_row_width_units = max(sum(width_mult for _, width_mult in row) for row in LAYOUT)
    num_rows = len(LAYOUT)

    padding = 0.05
    gap_ratio = 0.02
    available_width = width * (1 - 2 * padding)
    available_height = height * (1 - 2 * padding)
    key_height = available_height / (num_rows + gap_ratio * (num_rows - 1))
    gap_height = key_height * gap_ratio
    key_width_unit = available_width / (max_row_width_units + gap_ratio * (max_row_width_units - 1))
    gap_width = key_width_unit * gap_ratio


    key_positions: dict[str, dict[str, float]] = {}
    y_pos = height * padding
    for row in LAYOUT:
        x_pos = width * padding
        for key_name, width_mult in row:
            key_width = key_width_unit * width_mult
            key_positions[key_name] = {"x": x_pos, "y": y_pos, "width": key_width, "height": key_height}
            x_pos += key_width + gap_width
        y_pos += key_height + gap_height

    key_to_idx = {key: idx for idx, key in enumerate(valid_keys)}

    frames = []
    for t in range(n_steps):
        for key_idx in range(num_keys):
            if key_presses_np[t, key_idx] > 0:
                last_pressed_frame[key_idx] = t

        img = Image.new("RGB", (width, height), background_color)
        draw = ImageDraw.Draw(img)

        for key_name, pos in key_positions.items():
            if key_name not in key_to_idx:
                continue
            x, y = int(pos["x"]), int(pos["y"])
            w, h = int(pos["width"]), int(pos["height"])

            frames_since_press = t - last_pressed_frame[key_to_idx[key_name]]
            alpha = 1.0 - max(0, min(1, frames_since_press / fade_frames))
            faded_color = tuple(
                int(bg * (1 - alpha) + pressed * alpha) for bg, pressed in zip(key_color, pressed_color)
            )
            draw.rectangle([x, y, x + w, y + h], fill=faded_color, width=outline_width)

            text = DISPLAY_NAMES.get(key_name, key_name)
            text_bbox = draw.textbbox((0, 0), text)
            text_w, text_h = text_bbox[2] - text_bbox[0], text_bbox[3] - text_bbox[1]
            draw.text((x + (w - text_w) // 2, y + (h - text_h) // 2), text, fill=(255, 255, 255))

        frames.append(torch.from_numpy(np.array(img, dtype=np.uint8)).permute(2, 0, 1))

    return torch.stack(frames, dim=0)


def overlay_video(
    main_video: Tensor,
    overlay: Tensor,
    xpad: int = 0,
    ypad: int = 0,
    corner: Literal["top-left", "top-right", "bottom-left", "bottom-right"] = "top-left",
    opacity: float = 0.5,
) -> Tensor:
    """Alpha-blend a smaller ``(T, C, h, w)`` overlay onto ``(T, C, H, W)`` at a chosen corner."""
    res = main_video.clone()
    _, _, H, W = main_video.shape
    _, _, h, w = overlay.shape

    if corner == "top-left":
        start_x, start_y = xpad, ypad
    elif corner == "top-right":
        start_x, start_y = W - w - xpad, ypad
    elif corner == "bottom-left":
        start_x, start_y = xpad, H - h - ypad
    else:
        start_x, start_y = W - w - xpad, H - h - ypad

    if opacity >= 1.0:
        res[:, :, start_y : start_y + h, start_x : start_x + w] = overlay
    else:
        region = res[:, :, start_y : start_y + h, start_x : start_x + w]
        blended = (1.0 - opacity) * region.float() + opacity * overlay.float()
        res[:, :, start_y : start_y + h, start_x : start_x + w] = blended.to(res.dtype)

    return res


SPACING_FACTOR = 0.2


LAYOUT = [
    [
        ["D1", 1],
        ["D2", 1],
        ["D3", 1],
        ["D4", 1],
        ["D5", 1],
        ["LButton", 1.5],
        ["RButton", 1.5],
    ],
    [
        ["Q", 1 - SPACING_FACTOR],
        ["W", 1],
        ["E", 1],
        ["R", 1],
        ["T", 1],
    ],
    [
        ["A", 1 + SPACING_FACTOR],
        ["S", 1],
        ["D", 1],
        ["F", 1],
        ["G", 1],
        ["H", 1],
    ],
    [
        ["LShiftKey", 2 + SPACING_FACTOR],
        ["Z", 1],
        ["X", 1],
        ["C", 1],
        ["V", 1],
        ["B", 1],
    ],
    [
        ["LControlKey", 1.25],
        ["LWin", 1.25 + SPACING_FACTOR],
        ["Space", 3],
    ],
]


DISPLAY_NAMES = {
    "LShiftKey": "Shift",
    "RShiftKey": "Shift",
    "LControlKey": "Ctrl",
    "RControlKey": "Ctrl",
    "LWin": "Win",
    "D0": "0",
    "D1": "1",
    "D2": "2",
    "D3": "3",
    "D4": "4",
    "D5": "5",
    "D6": "6",
    "D7": "7",
    "D8": "8",
    "D9": "9",
    "LButton": "LMB",
    "RButton": "RMB",
}


def add_prediction_border(
    video: Tensor,
    context: int,
    color: tuple = (128, 0, 32),
    border: int = 4,
    clone: bool = True,
) -> Tensor:
    """Draw a coloured border around frames at index ``context`` onward (marks predicted frames)."""
    video = video_to_uint8(video)

    video_output = video.clone() if clone else video

    c = rearrange(torch.tensor(color, device=video_output.device), "c -> c 1 1")
    video_output[:, context:, :, :border, :] = c
    video_output[:, context:, :, -border:, :] = c
    video_output[:, context:, :, :, :border] = c
    video_output[:, context:, :, :, -border:] = c

    return video_output
