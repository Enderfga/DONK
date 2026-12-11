"""Offline autoregressive rollout of the world model, without the final decode."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, cast

import torch
from einops import rearrange
from torch import Tensor
from tqdm import tqdm

from donk.data.batch import VideoActionBatch
from donk.world_model.config import WorldModelInferenceConfig

if TYPE_CHECKING:
    from collections.abc import Callable

    from donk.world_model.latent_world_model import LatentWorldModel
    from donk.world_model.multi_wrapper_world_model import MultiWrapperWorldModel


    WorldModelLike = LatentWorldModel | MultiWrapperWorldModel


def _is_multiplayer(model: WorldModelLike) -> bool:
    """Whether ``model`` is the multiplayer wrapper (it alone owns an inner ``single_world_model``)."""
    return hasattr(model, "single_world_model")


def _inner_model(model: WorldModelLike) -> LatentWorldModel:
    """The single-player model that owns the codec / transformer (the wrapper's inner model, or itself)."""
    if _is_multiplayer(model):
        return cast("MultiWrapperWorldModel", model).single_world_model
    return cast("LatentWorldModel", model)


def _encode_window_actions(
    model: WorldModelLike,
    inner: LatentWorldModel,
    batch: VideoActionBatch,
    start: int,
    window_size: int,
) -> Tensor:
    """Encode the action conditioning for the denoise window starting at latent index ``start``."""
    atd = inner.action_temporal_downsampling
    off = inner.action_window_offset
    if _is_multiplayer(model):
        action_start = start * atd + off
        action_end = (start + window_size - 1) * atd + off
        a_flat = inner.action_encoder(batch.actions.slice_time(action_start, action_end)).clone()
        return cast("MultiWrapperWorldModel", model)._combine_player_actions(a_flat)

    action_start = start * atd + off
    action_end = (start + window_size - 1) * atd + off

    return inner.action_encoder(batch.actions.slice_time(action_start, action_end)).clone()


@torch.no_grad()
def rollout(
    model: WorldModelLike,
    batch: VideoActionBatch,
    config: WorldModelInferenceConfig | None = None,
    *,
    n_frames: int | None = None,
    progress_bar: bool = False,
    return_state: bool = False,
    state_hook: "Callable[[Tensor, int], Tensor] | None" = None,
) -> Tensor | tuple[Tensor, Tensor]:
    """Autoregressively denoise a clip into latents, skipping the decode step."""
    if config is None:
        config = WorldModelInferenceConfig()

    multi = _is_multiplayer(model)
    inner = _inner_model(model)

    inner.codec.preprocess_batch(batch)
    batch = batch.to(model.device)


    n_players = cast("MultiWrapperWorldModel", model).n_players if multi else 1
    t_lat = inner.frames_to_latents(batch.video.shape[1])
    z_t = torch.randn(
        (batch.video.shape[0] // n_players, t_lat, inner.world_model.latent_height,
         inner.world_model.latent_width, inner.latent_dim),
        device=model.device,
    )
    use_state = inner.state_dim is not None
    if return_state and not use_state:
        raise ValueError("return_state=True but the model has no state stream")
    if state_hook is not None and not use_state:
        raise ValueError("state_hook was given but the model has no state stream to edit")

    s_t = torch.randn((z_t.shape[0], t_lat, inner.state_dim), device=model.device) if use_state else None
    ctx_frames = inner.latents_to_frames(inner.n_context_latents)
    z = inner.encode_video(
        batch.slice_time(0, ctx_frames, fps=inner.config.video.fps)
    ).clone()
    if multi:
        z = rearrange(z, "(b p) t h w c -> b t (p h) w c", p=n_players)

    z_t = z_t.to(dtype=z.dtype)
    z_t[:, : inner.n_context_latents] = z[:, : inner.n_context_latents]
    if use_state:
        physics = cast("MultiWrapperWorldModel", model).canonical_physics(batch) if multi else None
        s_gt = inner.state_targets(batch, n_latents=t_lat, physics=physics)
        s_t[:, : inner.n_context_latents] = s_gt[:, : inner.n_context_latents]

    window_size = inner.n_context_latents + 1
    n_iters = z_t.shape[1] - window_size + 1
    if n_frames is not None:
        n_iters = min(n_iters, n_frames)

    streaming_kv_caches = None
    for start in tqdm(range(n_iters), desc="Diffusion rollout", disable=not progress_bar):
        current_a = _encode_window_actions(model, inner, batch, start, window_size)
        result = inner.denoise_streaming(
            z_t[:, start : start + window_size],
            current_a,
            n_diffusion_steps=config.n_diffusion_steps,
            noise_level=config.noise_level,
            streaming_kv_caches=streaming_kv_caches,
            schedule_type=config.schedule_type,
            use_flow_map_step=config.use_flow_map_step,
            n_sink_latents=config.n_sink_latents,
            s_t=s_t[:, start : start + window_size] if use_state else None,
            edit_state=(
                (lambda s_new, k=start + window_size - 1: state_hook(s_new, k))
                if (use_state and state_hook is not None) else None
            ),
        )
        z_t[:, start : start + window_size], streaming_kv_caches = result[0], result[1]
        if use_state:
            s_t[:, start : start + window_size] = result[2]

    if return_state:
        return z_t, inner.state_frames(s_t)
    return z_t


def measure_rollout_speed(
    model: WorldModelLike,
    batch: VideoActionBatch,
    config: WorldModelInferenceConfig,
    n_frames: int,
) -> dict[str, float]:
    """Time :func:`rollout` over ``n_frames`` latent frames (batch size 1, no decode / metrics)."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    rollout(model, batch, config, n_frames=n_frames)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    s_per_frame = (time.perf_counter() - t0) / n_frames
    return {
        "denoise_ms_per_latent_frame": s_per_frame * 1000,
        "denoise_latent_fps": 1 / s_per_frame,
    }
