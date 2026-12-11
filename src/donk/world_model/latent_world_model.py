"""The latent world model: a frozen codec plus an action-conditioned diffusion transformer."""

from __future__ import annotations

import logging
from pathlib import Path
from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
from einops import rearrange
from pydantic import BaseModel, ConfigDict
from torch import Tensor
from tqdm import tqdm

from donk.codec.codec_model import VideoCodec
from donk.data.batch import VideoActionBatch
from donk.world_model import state_stream
from donk.ml.config_loading import drop_removed_fields, strip_hydra_targets
from donk.training.checkpoints import resolve_checkpoint
from donk.world_model.actions_config import ActionTensors
from donk.world_model.config import LatentWorldModelConfig, WorldModelInferenceConfig
from donk.world_model.diffusion_transformer import DiffusionTransformer
from donk.world_model.layers.action_encoder import ActionEncoder
from donk.world_model.schedule import build_inference_schedule

logger = logging.getLogger(__name__)


REMOVED_CONFIG_FIELDS: dict[str, object] = {
    "attention_context": None,

    "positional_encoding": "rope",
    "spatial_positional_encoding": "rope",
}


def _config_dict_from_yaml(config_node: object) -> dict:
    """Resolve a saved architecture config to a plain dict, stripping hydra/removed-field cruft."""
    from omegaconf import OmegaConf

    raw = OmegaConf.to_container(config_node, resolve=True)  # type: ignore[arg-type]
    assert isinstance(raw, dict), "expected a mapping at model.architecture.config"


    codec_config = raw.get("codec")
    wm_node = raw.get("wm_config")
    inner_codec = wm_node.get("codec") if isinstance(wm_node, dict) else None
    stripped = drop_removed_fields(strip_hydra_targets(raw), REMOVED_CONFIG_FIELDS)
    if codec_config is not None:
        stripped["codec"] = codec_config
    if inner_codec is not None:
        stripped["wm_config"]["codec"] = inner_codec
    return stripped  # type: ignore[return-value]


def _stat_tensor(value: Any) -> Tensor:
    return torch.as_tensor(value, dtype=torch.float32)


def _advance_stream_cache(cache: Tensor, new_frame: Tensor, keep: int) -> None:
    """Slide a streaming kv cache by one frame, IN PLACE."""
    n_frames = cache.shape[1]
    for j in range(keep, n_frames - 1):
        cache[:, j].copy_(cache[:, j + 1])
    cache[:, n_frames - 1].copy_(new_frame[:, 0])


class InferenceOutputs(BaseModel):
    """Outputs of an autoregressive rollout (video-only; the codec carries no audio)."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    output_video: Tensor
    preprocessed_batch: VideoActionBatch
    z_t: Tensor


    state: Tensor | None = None


class LatentWorldModel(nn.Module):
    """Frozen codec + diffusion transformer world model over codec latents."""

    def __init__(self, config: LatentWorldModelConfig) -> None:
        super().__init__()
        self.config = config

        self.codec = self._load_codec(config)
        self.codec.requires_grad_(False)

        if hasattr(self.codec, "set_video_config"):
            self.codec.set_video_config(
                height=self.config.video.height,
                width=self.config.video.width,
                timesteps=self.config.video.timesteps,
            )
        else:
            self.codec.config.encoder.video.height = self.config.video.height
            self.codec.config.encoder.video.width = self.config.video.width
            self.codec.config.encoder.video.timesteps = self.config.video.timesteps
        self.codec.eval()

        if config.latent_mean_std is not None:
            latent_mean, latent_std = config.latent_mean_std
        elif (
            getattr(self.codec, "info_from_checkpoint", None)
            and "latent_mean_std" in self.codec.info_from_checkpoint
        ):
            latent_mean, latent_std = self.codec.info_from_checkpoint["latent_mean_std"]
        else:
            raise ValueError(
                "Codec latent mean and std not found in config or checkpoint. "
                "Please provide latent_mean_std in the config."
            )
        self.register_buffer("latent_mean", _stat_tensor(latent_mean), persistent=False)
        self.register_buffer("latent_std", _stat_tensor(latent_std), persistent=False)

        self.latent_dim = self.codec.latent_dim
        self.temporal_downsampling = self.codec.temporal_downsampling
        self.spatial_downsampling = self.codec.spatial_downsampling
        self.n_context_latents = self.frames_to_latents(config.n_context_frames)
        self.n_training_latents = self.frames_to_latents(config.video.timesteps)
        self.n_context_frames = config.n_context_frames
        assert self.n_context_latents < self.n_training_latents, (
            f"Number of context frames ({config.n_context_frames}) must be smaller "
            f"than the total window size ({config.video.timesteps}) after codec temporal mapping."
        )

        world_model_cls = DiffusionTransformer


        self.state_dim = None
        self.state_fpl = None
        self.state_entity_dims = None
        self.state_schema = None
        if config.state_stream_enabled:
            self.state_fpl = state_stream.frames_per_latent(
                self.temporal_downsampling, config.state_frames_per_latent
            )
            self.state_schema = state_stream.get_schema(config.state_schema)
            self.state_dim = self.state_schema.frame_dim * self.state_fpl
            self.state_entity_dims = state_stream.entity_dims(self.state_fpl, self.state_schema)
            if config.state_norm is None:
                raise ValueError(
                    "state_stream_enabled requires state_norm (training-set statistics, see "
                    "scripts/compute_state_stats.py); an unstandardised state would diffuse at a far "
                    "lower signal-to-noise ratio than the video"
                )
            state_mean, state_std = state_stream.state_norm_tensors(config.state_norm, self.state_schema)

            self.register_buffer("state_mean", state_mean)
            self.register_buffer("state_std", state_std)

        self.world_model = world_model_cls(
            config,
            latent_dim=self.latent_dim,
            temporal_downsampling=self.temporal_downsampling,
            spatial_downsampling=self.spatial_downsampling,
            n_latent_frames=self.n_training_latents,
            **({"state_entity_dims": self.state_entity_dims} if self.state_dim is not None else {}),
        )

        self.action_encoder = ActionEncoder(
            num_key_presses=len(config.actions.valid_keys),
            dim=config.hidden_dim,
            temporal_downsampling=self.action_temporal_downsampling,
            dropout_prob=config.dropout_action_prob,
            learned_temporal_pool=config.learned_temporal_pool,
            dropout_action_per_player=config.dropout_action_per_player,
            key_field_names=config.actions.valid_keys,
            subset_drop_prob=config.action_subset_drop_prob,
        )

        self.bos = None
        if config.use_clean_past:
            self.bos = nn.Parameter(
                0.02
                * torch.randn(self.world_model.latent_height, self.world_model.latent_width, self.latent_dim)
            )

        self.state_bos = None
        if config.state_stream_enabled and config.use_clean_past:
            self.state_bos = nn.Parameter(0.02 * torch.randn(self.state_dim))

    def _cache_writer(self) -> nn.Module:
        """The backbone that writes frames into the streaming cache."""
        return self.world_model

    @staticmethod
    def _load_codec(config: LatentWorldModelConfig) -> nn.Module:
        if config.codec is not None and config.codec_checkpoint is not None:
            raise ValueError("Set at most one of codec and codec_checkpoint")
        if config.codec is not None:
            from hydra.utils import instantiate
            from omegaconf import OmegaConf

            return instantiate(OmegaConf.create(config.codec))
        if config.codec_checkpoint is not None:
            resolved_checkpoint = resolve_checkpoint(config.codec_checkpoint)


            return VideoCodec.load_from_checkpoint(resolved_checkpoint, device="cpu")
        raise NotImplementedError(
            "Must provide either config.codec or config.codec_checkpoint for LatentWorldModel. "
            "Joint training not supported yet."
        )

    def frames_to_latents(self, n_frames: int) -> int:
        if hasattr(self.codec, "frames_to_latents"):
            return int(self.codec.frames_to_latents(n_frames))
        if n_frames % self.temporal_downsampling != 0:
            raise ValueError(
                f"n_frames ({n_frames}) must be a multiple of temporal_downsampling "
                f"({self.temporal_downsampling})."
            )
        return n_frames // self.temporal_downsampling

    def latents_to_frames(self, n_latents: int) -> int:
        if hasattr(self.codec, "latents_to_frames"):
            return int(self.codec.latents_to_frames(n_latents))
        return n_latents * self.temporal_downsampling

    @property
    def action_window_offset(self) -> int:
        return int(getattr(self.codec, "action_window_offset", self.action_temporal_downsampling - 1))

    def encode_batch(self, batch: VideoActionBatch) -> tuple[Tensor, "ActionTensors"]:
        """``batch`` -> ``(z, action_slice)``: normalised latents and the matching action window."""
        if batch.latents is not None:


            z = rearrange(self.normalize_tokens(batch.latents.float()), "b t c h w -> b t h w c")
        else:
            self.codec.preprocess_batch(batch)
            with torch.no_grad():
                z = self.encode_video(batch.slice_time(0, self.config.video.timesteps, fps=self.config.video.fps))

        off = self.action_window_offset
        n_action_steps = (z.shape[1] - 1) * self.action_temporal_downsampling
        return z, batch.actions.slice_time(off, n_action_steps + off)

    def state_frames(self, state: Tensor) -> Tensor:
        """Model-space state ``(b, t, state_dim)`` -> frame rate ``(b, t * fpl, schema.frame_dim)``, de-standardised."""
        assert self.state_fpl is not None
        per_frame = state_stream.from_entity_layout(state, self.state_fpl, self.state_schema)
        frames = per_frame.reshape(state.shape[0], state.shape[1] * self.state_fpl, self.state_schema.frame_dim)
        return frames * self.state_std.to(frames.dtype) + self.state_mean.to(frames.dtype)

    def forward(self, batch: VideoActionBatch, *args, train_step: int | None = None, **kwargs) -> dict[str, Tensor]:
        z, action_slice = self.encode_batch(batch)
        a = self.action_encoder(action_slice)
        state = self.state_targets(batch, n_latents=z.shape[1])
        return self.diffusion_loss(z, a, train_step=train_step, state=state)

    def state_targets(
        self, batch: VideoActionBatch, n_latents: int, physics: Tensor | None = None
    ) -> Tensor | None:
        """The clean per-latent-step state the dual stream is trained to produce, or None."""
        if not self.config.state_stream_enabled:
            return None
        physics = physics if physics is not None else getattr(batch, "physics", None)
        if physics is None:
            raise ValueError(
                "state_stream_enabled but the batch carries no physics track. The shared-state model "
                "needs a corpus with game state; check that the loader is passing it."
            )
        if self.latents_to_frames(n_latents) != n_latents * self.temporal_downsampling:


            raise NotImplementedError(
                "the state stream assumes a uniform frame-to-latent mapping (RAE-style); this "
                f"codec maps {n_latents} latents to {self.latents_to_frames(n_latents)} frames"
            )
        physics = physics.to(self.device, torch.float32)

        physics = (physics - self.state_mean) / self.state_std
        per_frame = state_stream.latent_state_targets(
            physics,
            n_latents=n_latents,
            temporal_downsampling=self.temporal_downsampling,
            configured_fpl=self.config.state_frames_per_latent,
        )

        return state_stream.to_entity_layout(per_frame, self.state_fpl, self.state_schema)

    def training_state(self, batch: VideoActionBatch, n_latents: int) -> Tensor | None:
        """Single-player counterpart of ``MultiWrapperWorldModel.training_state``."""
        return self.state_targets(batch, n_latents=n_latents)

    def diffusion_loss(
        self, z: Tensor, a: Tensor, train_step: int | None = None, state: Tensor | None = None,
        clean_prefix: int = 0,
    ) -> dict[str, Tensor]:
        """Diagonal flow-matching loss given encoded latents ``z`` (b, t, h, w, c) and actions."""
        shifted_z = None
        if self.config.use_clean_past:
            assert self.bos is not None
            shifted_z = torch.cat([self.bos[None, None].repeat(z.shape[0], 1, 1, 1, 1), z[:, :-1]], dim=1)

        if clean_prefix and self.config.anyflow_enabled:
            raise ValueError("clean_prefix is implemented for the plain flow-matching loss only")
        if not 0 <= clean_prefix < z.shape[1]:
            raise ValueError(f"clean_prefix {clean_prefix} leaves no frame to learn in a {z.shape[1]}-frame window")
        if self.config.anyflow_enabled:
            return self._compute_anyflow_loss(z, a, shifted_z, train_step=train_step, state=state)

        z_t, v, tau = self.prepare_training_inputs(z)
        k = clean_prefix
        if k:
            tau = tau.clone()
            tau[:, :k] = 1.0
            z_t = torch.cat([z[:, :k], z_t[:, k:]], dim=1)

        state_t = state_v = shifted_state = None
        if state is not None:
            state_t, state_v = state_stream.noise_state(state, tau)
            if self.config.use_clean_past:
                assert self.state_bos is not None
                shifted_state = state_stream.shifted_clean_state(state, self.state_bos)

        out = self.world_model(
            z_t, a, tau, tau_delta=self.second_time(tau, 0.0), clean_past=shifted_z,
            state_t=state_t, clean_past_state=shifted_state, return_state=state is not None,
        )
        pred_state = None
        if state is not None:
            pred_v, pred_state = out
        else:
            pred_v = out

        loss_diffusion = torch.nn.functional.mse_loss(pred_v[:, k:].float(), v[:, k:].float())
        outputs: dict[str, Tensor] = {
            "loss_total": loss_diffusion,
            "loss_diffusion": loss_diffusion,
        }

        if pred_state is not None:
            loss_state = state_stream.state_flow_loss(pred_state[:, k:], state_v[:, k:])
            outputs["loss_total"] = outputs["loss_total"] + self.config.state_loss_weight * loss_state
            outputs["loss_state"] = loss_state.detach()

        return outputs

    def encode_video(self, batch: VideoActionBatch) -> Tensor:
        _, encoder_output = self.codec.encode(batch.video, trim_video=False)
        z = encoder_output.z
        z = self.normalize_tokens(z)
        z = rearrange(z, "b t c h w -> b t h w c")
        return z

    def prepare_training_inputs(self, z_1: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        z_0 = torch.randn_like(z_1)
        v = z_1 - z_0
        tau = self.sample_training_tau(z_1)
        z_t = tau * z_1 + (1 - tau) * z_0
        return z_t, v, tau

    def sample_training_tau(self, z_1: Tensor) -> Tensor:
        batch_size, n_latents = z_1.shape[:2]
        device = z_1.device
        tau = torch.rand(batch_size, n_latents, device=device)
        return rearrange(tau, "b t -> b t 1 1 1")

    def _anyflow_delta(self, tau_s: Tensor, tau_t: Tensor) -> Tensor:
        """The second time input fed to the transformer: the interval (t-r) or the endpoint (r)."""
        if self.config.anyflow_deltatime_type == "t-r":
            return tau_t - tau_s
        elif self.config.anyflow_deltatime_type == "r":
            return tau_t
        raise ValueError(f"Unknown anyflow_deltatime_type: {self.config.anyflow_deltatime_type!r}")

    def second_time(self, tau: Tensor, step: Tensor | float) -> Tensor | None:
        """The second time input for a jump of ``step`` from ``tau``."""
        if not self.config.two_time_conditioning:
            return None
        step_t = step * torch.ones_like(tau) if not torch.is_tensor(step) else step.to(tau.dtype) * torch.ones_like(tau)
        return self._anyflow_delta(tau, tau + step_t)

    def anyflow_delta_max(self, train_step: int | None) -> float:
        """Jump-size curriculum cap on tau_t - tau_s; 1.0 when disabled, at eval, or fully open."""
        warmup = self.config.anyflow_delta_warmup_steps
        if train_step is None or warmup <= 0:
            return 1.0
        return min(1.0, max(0.0, train_step) / warmup)

    def sample_anyflow_tau(self, z_1: Tensor, train_step: int | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """Sample the per-frame (tau_s, tau_t) for the AnyFlow regimes."""
        batch_size, n_latents = z_1.shape[:2]
        device = z_1.device
        p_diff = self.config.anyflow_diffusion_ratio
        p_cons = self.config.anyflow_consistency_ratio
        delta_max = self.anyflow_delta_max(train_step)

        u = torch.rand(batch_size, device=device)
        sample_is_diffusion = u < p_diff
        sample_is_consistency = (u >= p_diff) & (u < p_diff + p_cons)

        tau_s = torch.rand(batch_size, n_latents, device=device)
        tau_t = tau_s.clone()

        last = n_latents - 1
        s_last = tau_s[:, last]
        headroom = (1.0 - s_last).clamp(max=delta_max)
        t_flowmap = s_last + torch.rand(batch_size, device=device) * headroom
        t_consistency = (s_last + delta_max).clamp(max=1.0)
        jump_t = torch.where(sample_is_consistency, t_consistency, t_flowmap)
        tau_t[:, last] = torch.where(sample_is_diffusion, s_last, jump_t)

        is_diffusion = torch.ones(batch_size, n_latents, dtype=torch.bool, device=device)
        is_diffusion[:, last] = sample_is_diffusion

        r = lambda x: rearrange(x, "b t -> b t 1 1 1")
        return r(tau_s), r(tau_t), is_diffusion

    @torch.no_grad()
    def _anyflow_semigroup_target(
        self,
        z_s: Tensor,
        v: Tensor,
        a: Tensor,
        tau_s: Tensor,
        tau_t: Tensor,
        shifted_z: Tensor | None,
        state: tuple[Tensor, Tensor, Tensor | None] | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Semigroup flow-map target: compose two half-step jumps through the midpoint."""
        m = (tau_s + tau_t) / 2
        h1, h2 = m - tau_s, tau_t - m
        with torch.autocast(device_type=z_s.device.type, enabled=False):
            z_s, a = z_s.float(), a.float()
            clean_past = shifted_z.float() if shifted_z is not None else None
            kw1: dict = {}
            kw2: dict = {}
            if state is not None:
                s_s, _, past_s = state
                s_s = s_s.float()
                past_s = past_s.float() if past_s is not None else None
                kw1 = dict(state_t=s_s, clean_past_state=past_s, return_state=True)
            u1 = self.world_model(z_s, a, tau_s.float(), tau_delta=self.second_time(tau_s.float(), h1.float()),
                                  clean_past=clean_past, **kw1)
            (u1, us1) = u1 if state is not None else (u1, None)
            z_m = z_s + h1.float() * u1.float()
            if state is not None:
                b_, t_ = s_s.shape[:2]
                kw2 = dict(state_t=s_s + h1.reshape(b_, t_, 1).float() * us1.float(), clean_past_state=past_s,
                           return_state=True)
            u2 = self.world_model(z_m, a, m.float(), tau_delta=self.second_time(m.float(), h2.float()),
                                  clean_past=clean_past, **kw2)
            (u2, us2) = u2 if state is not None else (u2, None)
        interval = (tau_t - tau_s).float()
        jump = interval > 1e-6
        target = torch.where(jump, (h1 * u1.float() + h2 * u2.float()) / interval.clamp_min(1e-6), v.float())
        target_s = None
        if state is not None:
            _, v_s, _ = state
            b_, t_ = v_s.shape[:2]
            h1s, h2s, ints = (x.reshape(b_, t_, 1).float() for x in (h1, h2, interval))
            target_s = torch.where(ints > 1e-6, (h1s * us1.float() + h2s * us2.float()) / ints.clamp_min(1e-6),
                                   v_s.float())
        return target, target_s

    def _compute_anyflow_loss(
        self, z: Tensor, a: Tensor, shifted_z: Tensor | None, train_step: int | None = None,
        state: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """Stage-1 AnyFlow semigroup flow-map loss over video latents and shared state."""
        z_1 = z
        batch_size, n_latents = z_1.shape[:2]
        z_0 = torch.randn_like(z_1)
        s_0 = torch.randn_like(state) if state is not None else None

        v = z_1 - z_0
        tau_s, tau_t, is_diffusion = self.sample_anyflow_tau(z_1, train_step)

        z_s = tau_s * z_1 + (1.0 - tau_s) * z_0
        tau_delta = self._anyflow_delta(tau_s, tau_t)
        s_s = v_s = shifted_state = None
        if state is not None:
            tau_state = tau_s.reshape(batch_size, n_latents, 1)
            state_stream.assert_shared_tau(tau_s, tau_state)
            s_s = tau_state * state + (1.0 - tau_state) * s_0
            v_s = state - s_0
            if self.config.use_clean_past:
                assert self.state_bos is not None
                shifted_state = state_stream.shifted_clean_state(state, self.state_bos)

        target_s = v_s
        if bool(is_diffusion.all()):
            target = v
        else:
            target, sg_s = self._anyflow_semigroup_target(
                z_s, v, a, tau_s, tau_t, shifted_z,
                state=None if state is None else (s_s, v_s, shifted_state),
            )
            if sg_s is not None:
                target_s = sg_s

        out = self.world_model(
            z_s, a, tau_s, tau_delta=tau_delta, clean_past=shifted_z,
            activation_checkpointing=self.config.activation_checkpointing,
            state_t=s_s, clean_past_state=shifted_state, return_state=state is not None,
        )
        pred_u, pred_us = out if state is not None else (out, None)
        loss_per_frame = ((pred_u.float() - target.float()) ** 2).mean(dim=(-1, -2, -3))
        loss_total = loss_per_frame.mean()
        state_per_frame = None
        if pred_us is not None:
            state_per_frame = ((pred_us.float() - target_s.float()) ** 2).mean(dim=-1)
            loss_total = loss_total + self.config.state_loss_weight * state_per_frame.mean()

        with torch.no_grad():
            nd = ~is_diffusion
            loss_diffusion = loss_per_frame[is_diffusion].mean() if is_diffusion.any() else loss_total.detach()
            loss_flowmap = loss_per_frame[nd].mean() if nd.any() else torch.zeros((), device=z.device)
        outputs = {
            "loss_total": loss_total,
            "loss_diffusion": loss_diffusion,
            "loss_flowmap": loss_flowmap,
            "anyflow_delta_max": torch.as_tensor(self.anyflow_delta_max(train_step), device=z.device),
        }
        if state_per_frame is not None:
            with torch.no_grad():
                zero = torch.zeros((), device=z.device)
                outputs["loss_state"] = state_per_frame[is_diffusion].mean() if is_diffusion.any() else zero
                outputs["loss_state_flowmap"] = state_per_frame[nd].mean() if nd.any() else zero
        return outputs

    def _state_kwargs(self, s_ctx: Tensor | None, batch_size: int, full_history: bool) -> dict:
        """Backbone keyword arguments for a clean state context, or ``{}`` without the state stream."""
        if self.state_dim is None:
            if s_ctx is not None:
                raise ValueError("state was passed but the state stream is disabled (config.state_stream_enabled)")
            return {}
        if s_ctx is None:
            raise ValueError("the state stream is enabled: building the context cache needs the context state")
        past = None
        if self.config.use_clean_past and full_history:
            assert self.state_bos is not None
            past = state_stream.shifted_clean_state(s_ctx, self.state_bos)
        return {"state_t": s_ctx, "clean_past_state": past}

    def encode_kv_cache(self, z_ctx: Tensor, a_ctx: Tensor, s_ctx: Tensor | None = None) -> list:
        """Build a streaming kv-cache from a clean context window."""
        batch_size, n_ctx = z_ctx.shape[:2]
        clean_past = None
        if self.config.use_clean_past:
            assert self.bos is not None
            clean_past = torch.cat([self.bos.repeat(batch_size, 1, 1, 1, 1), z_ctx[:, :-1]], dim=1)
        tau = torch.ones((batch_size, n_ctx, 1, 1, 1), device=z_ctx.device, dtype=z_ctx.dtype)
        state_kw = self._state_kwargs(s_ctx, batch_size, full_history=True)
        _, kv = self._cache_writer()(
            z_ctx,
            a_ctx,
            tau,
            tau_delta=self.second_time(tau, 0.0),
            return_kv=True,
            clean_past=clean_past,
            **state_kw,
            activation_checkpointing=False,
        )
        return kv

    def encode_cache_frame(
        self,
        frame: Tensor,
        a_last: Tensor,
        streaming_kv_caches: list,
        clean_past: Tensor | None,
        noise_level: float,
        state_frame: Tensor | None = None,
        clean_past_state: Tensor | None = None,
        activation_checkpointing: bool = False,
    ) -> list:
        """Run the finished frame through the model once to get the k/v it will be cached as."""
        batch_size = frame.shape[0]
        tau = (1 - noise_level) * torch.ones((batch_size, 1, 1, 1, 1), device=frame.device, dtype=frame.dtype)
        z_cache = tau * frame + (1 - tau) * torch.randn_like(frame)
        state_kw = {}
        if self.state_dim is not None:
            if state_frame is None:
                raise ValueError("the state stream is enabled: caching a frame needs its state_frame too")
            s_cache, _ = state_stream.noise_state(state_frame, tau)
            state_kw = {"state_t": s_cache, "clean_past_state": clean_past_state}
        _, kv = self._cache_writer()(
            z_cache.to(dtype=frame.dtype),
            a_last,
            tau,
            tau_delta=self.second_time(tau, 0.0),
            kv_caches=streaming_kv_caches,
            return_kv=True,
            clean_past=clean_past,
            **state_kw,
            activation_checkpointing=activation_checkpointing,
        )
        return kv

    def slide_kv_cache(self, streaming_kv_caches: list, new_kv: list, n_sink_latents: int = 0) -> None:
        """Slide one frame into the cache in place: drop the oldest evictable frame, append the new one."""
        keep = self.config.n_register_tokens + n_sink_latents
        for i in range(len(streaming_kv_caches)):
            if streaming_kv_caches[i] is not None:
                k_ctx, v_ctx = streaming_kv_caches[i]
                new_k, new_v = new_kv[i]
                _advance_stream_cache(k_ctx, new_k, keep)
                _advance_stream_cache(v_ctx, new_v, keep)

    def advance_kv_cache(
        self,
        streaming_kv_caches: list,
        frame: Tensor,
        a_last: Tensor,
        clean_past: Tensor | None = None,
        noise_level: float = 0.0,
        n_sink_latents: int = 0,
        state_frame: Tensor | None = None,
        clean_past_state: Tensor | None = None,
    ) -> None:
        """``encode_cache_frame`` + ``slide_kv_cache``: commit one finished frame to the cache."""
        new_kv = self.encode_cache_frame(
            frame, a_last, streaming_kv_caches, clean_past, noise_level, state_frame, clean_past_state
        )
        self.slide_kv_cache(streaming_kv_caches, new_kv, n_sink_latents)

    def denoise_streaming(
        self,
        z_t: Tensor,
        a: Tensor,
        streaming_kv_caches=None,
        n_diffusion_steps=10,
        noise_level: float | None = 0.2,
        schedule_type: str = "linear_quadratic",
        use_flow_map_step: bool = True,
        cache_frame: Tensor | None = None,
        n_sink_latents: int = 0,
        s_t: Tensor | None = None,
        cache_state_frame: Tensor | None = None,
        edit_state: Callable[[Tensor], Tensor] | None = None,
    ):
        """Denoise the last latent frame, streaming the context through a kv-cache."""
        batch_size, n_latents = z_t.shape[:2]
        n_context_latents = n_latents - 1
        device = z_t.device
        timesteps = build_inference_schedule(n_diffusion_steps, device, schedule_type)
        delta_ts = timesteps[1:] - timesteps[:-1]

        use_state = self.state_dim is not None
        if use_state and s_t is None:
            raise ValueError("the state stream is enabled: denoise_streaming needs the state window s_t")
        if not use_state and s_t is not None:
            raise ValueError("s_t was passed but the state stream is disabled (config.state_stream_enabled)")

        if (n_context_latents > 0) and streaming_kv_caches is None:
            streaming_kv_caches = self.encode_kv_cache(
                z_t[:, :-1], a[:, :-1], s_t[:, :-1] if use_state else None
            )

        clean_past = z_t[:, -2:-1] if self.config.use_clean_past else None
        clean_past_state = s_t[:, -2:-1] if (use_state and self.config.use_clean_past) else None

        last_kv_cache = None
        for step_idx, (timestep, delta_t) in enumerate(zip(timesteps[:-1], delta_ts)):
            tau = timestep * torch.ones((batch_size, 1, 1, 1, 1), device=device, dtype=z_t.dtype)
            tau_delta = self.second_time(tau, delta_t if use_flow_map_step else 0.0)
            return_kv = noise_level is None and step_idx == len(delta_ts) - 1

            out = self.world_model(
                z_t[:, -1:],
                a[:, -1:],
                tau,
                tau_delta=tau_delta,
                kv_caches=streaming_kv_caches,
                return_kv=return_kv,
                clean_past=clean_past,
                state_t=s_t[:, -1:] if use_state else None,
                clean_past_state=clean_past_state,
                return_state=use_state,
            )
            if return_kv and use_state:
                pred_v, last_kv_cache, pred_s = out
            elif return_kv:
                pred_v, last_kv_cache = out
            elif use_state:
                pred_v, pred_s = out
            else:
                pred_v = out

            z_t[:, -1:] += delta_t * pred_v
            if use_state:
                s_t[:, -1:] += delta_t * pred_s

        if edit_state is not None:
            if not use_state:
                raise ValueError("edit_state needs the state stream")
            if cache_state_frame is not None:
                raise ValueError("edit_state and cache_state_frame both decide what is cached; pass one")
            if noise_level is None:
                raise ValueError("edit_state needs noise_level set: the cache must be re-encoded from the edited state")
            s_t[:, -1:] = edit_state(s_t[:, -1:])

        if noise_level is not None:
            frame_for_cache = cache_frame if cache_frame is not None else z_t[:, -1:]
            state_for_cache = None
            if use_state:
                state_for_cache = cache_state_frame if cache_state_frame is not None else s_t[:, -1:]
            last_kv_cache = self.encode_cache_frame(
                frame_for_cache, a[:, -1:], streaming_kv_caches, clean_past, noise_level,
                state_frame=state_for_cache, clean_past_state=clean_past_state,
            )

        assert streaming_kv_caches is not None and last_kv_cache is not None
        self.slide_kv_cache(streaming_kv_caches, last_kv_cache, n_sink_latents)

        if use_state:
            return z_t, streaming_kv_caches, s_t
        return z_t, streaming_kv_caches

    def set_inference_context(self, n_context_frames: int) -> None:
        """Override how many frames the autoregressive rollout conditions on (inference-only)."""
        n_context_latents = self.frames_to_latents(n_context_frames)
        if n_context_frames < 1 or n_context_frames >= self.config.video.timesteps:
            raise ValueError(
                f"n_context_frames ({n_context_frames}) must be in [1, video.timesteps="
                f"{self.config.video.timesteps})."
            )
        if n_context_latents >= self.n_training_latents:
            raise ValueError(
                f"n_context_frames ({n_context_frames}) maps to {n_context_latents} latent frames, "
                f"but the trained window only has {self.n_training_latents} latent frames."
            )
        self.config.n_context_frames = n_context_frames
        self.n_context_frames = n_context_frames
        self.n_context_latents = n_context_latents

    def inference(
        self,
        batch: VideoActionBatch,
        config: WorldModelInferenceConfig | None = None,
        progress_bar: bool = True,
    ) -> InferenceOutputs:
        if config is None:
            config = WorldModelInferenceConfig()
        self.codec.preprocess_batch(batch)

        batch = batch.to(self.device)
        teacher_forced = config.teacher_forced


        if batch.video is not None:
            t_lat = self.frames_to_latents(batch.video.shape[1])
            n_rows = batch.video.shape[0]
        else:
            t_lat = batch.latents.shape[1]
            n_rows = batch.latents.shape[0]
        z_t = torch.randn(
            (n_rows, t_lat, self.world_model.latent_height, self.world_model.latent_width,
             self.latent_dim),
            device=self.device,
        )


        s_t = torch.randn((n_rows, t_lat, self.state_dim), device=self.device) if self.state_dim is not None else None
        if teacher_forced or batch.video is None:


            z = self.encode_video(batch).clone()
        else:


            ctx_frames = self.latents_to_frames(self.n_context_latents)
            z = self.encode_video(
                batch.slice_time(0, ctx_frames, fps=self.config.video.fps)
            ).clone()
        z_t = z_t.to(dtype=z.dtype)
        z_t[:, : self.n_context_latents] = z[:, : self.n_context_latents]
        z_gen = z_t
        s_gt = s_gen = None
        if s_t is not None:
            s_gt = self.state_targets(batch, n_latents=t_lat)
            s_t[:, : self.n_context_latents] = s_gt[:, : self.n_context_latents]
            s_gen = s_t.clone() if teacher_forced else s_t
        if teacher_forced:
            assert config.noise_level is not None, (
                "teacher_forced needs the explicit kv-cache update pass (noise_level != None) so "
                "the cache can carry the GT frame instead of the generation."
            )


            z_gen = z_t.clone()

        window_size = self.n_context_latents + 1
        start = 0
        streaming_kv_caches = None


        for start in tqdm(
            range(0, z_t.shape[1] - window_size + 1),
            desc="Diffusion inference",
            disable=not progress_bar,
        ):
            off = self.action_window_offset
            action_start = start * self.action_temporal_downsampling + off
            action_end = (start + window_size - 1) * self.action_temporal_downsampling + off
            current_a = self.action_encoder(
                batch.actions.slice_time(action_start, action_end),
            ).clone()
            last = start + window_size - 1
            result = self.denoise_streaming(
                z_t[:, start : start + window_size],
                current_a,
                n_diffusion_steps=config.n_diffusion_steps,
                noise_level=config.noise_level,
                streaming_kv_caches=streaming_kv_caches,
                schedule_type=config.schedule_type,
                use_flow_map_step=config.use_flow_map_step,
                cache_frame=z[:, last : last + 1] if teacher_forced else None,
                n_sink_latents=config.n_sink_latents,
                s_t=s_t[:, start : start + window_size] if s_t is not None else None,
                cache_state_frame=s_gt[:, last : last + 1] if (teacher_forced and s_gt is not None) else None,
            )
            denoised, streaming_kv_caches = result[0], result[1]
            denoised_s = result[2] if s_t is not None else None
            if teacher_forced:


                z_gen[:, last] = denoised[:, -1]
                z_t[:, last] = z[:, last]
                if s_t is not None:

                    s_gen[:, last] = denoised_s[:, -1]
                    s_t[:, last] = s_gt[:, last]
            else:
                z_t[:, start : start + window_size] = denoised
                if s_t is not None:
                    s_t[:, start : start + window_size] = denoised_s

        n_generated_latents = start + window_size
        output_video = self.decode_to_video(z_gen[:, :n_generated_latents])
        return InferenceOutputs(
            output_video=output_video,
            preprocessed_batch=batch,


            z_t=z_gen,
            state=self.state_frames(s_gen[:, :n_generated_latents]) if s_gen is not None else None,
        )

    def init_streaming_inference(self, batch: VideoActionBatch):
        """Encode the bootstrap batch into latents for streaming inference."""
        batch = batch.to(self.device)
        self.codec.preprocess_batch(batch)
        return self.encode_video(batch).clone()

    def streaming_inference_step(
        self,
        z: Tensor,
        actions_history: ActionTensors,
        streaming_kv_cache=None,
        config: WorldModelInferenceConfig | None = None,
        s: Tensor | None = None,
    ):
        """One interactive step. With the state stream, ``s`` is the entity-grouped state history"""
        if config is None:
            config = WorldModelInferenceConfig()


        z_t = torch.cat([z[:, 1:], torch.randn_like(z[:, :1])], dim=1)
        s_t = None
        if self.state_dim is not None:
            if s is None:
                raise ValueError("the state stream is enabled: streaming_inference_step needs the state history s")
            s_t = torch.cat([s[:, 1:], torch.randn_like(s[:, :1])], dim=1)

        n_action_steps = (z.shape[1] - 1) * self.action_temporal_downsampling


        off = self.action_window_offset
        current_a = self.action_encoder(
            actions_history.slice_time(-n_action_steps - off, -off if off else None).to(self.device)
        )

        return self.denoise_streaming(
            z_t,
            current_a,
            streaming_kv_caches=streaming_kv_cache,
            n_diffusion_steps=config.n_diffusion_steps,
            noise_level=config.noise_level,
            schedule_type=config.schedule_type,
            use_flow_map_step=config.use_flow_map_step,
            n_sink_latents=config.n_sink_latents,
            s_t=s_t,
        )

    @torch.no_grad()
    def visualize(self, outputs: InferenceOutputs) -> dict[str, Tensor]:
        """Render a rollout with the keyboard action HUD for W&B logging (video-only)."""

        from donk.training.visualization import (
            add_prediction_border,
            video_to_uint8,
            visualize_batch,
        )

        pred_video = outputs.output_video
        preprocessed_batch = outputs.preprocessed_batch

        pred_video = visualize_batch(pred_video, preprocessed_batch.actions, self.actions_per_video_frame)
        output_video_viz = add_prediction_border(pred_video, self.n_context_frames)

        viz_video = torch.cat(
            [
                output_video_viz,
                video_to_uint8(preprocessed_batch.video[:, : output_video_viz.shape[1]].to("cpu")),
            ],
            dim=-2,
        )
        return {"viz_video": viz_video, "pred_video": pred_video}

    def normalize_tokens(self, z: Tensor) -> Tensor:
        return (z - self._stat_for(z, self.latent_mean)) / self._stat_for(z, self.latent_std)

    def unnormalize_tokens(self, z: Tensor) -> Tensor:
        return self._stat_for(z, self.latent_std) * z + self._stat_for(z, self.latent_mean)

    def _stat_for(self, z: Tensor, stat: Tensor) -> Tensor:
        stat = stat.to(device=z.device, dtype=z.dtype)
        if stat.ndim == 0 or stat.numel() == 1:
            return stat.reshape(())
        if stat.numel() == self.latent_dim:
            flat = stat.reshape(self.latent_dim)
            if z.shape[-1] == self.latent_dim:
                return flat.reshape(*([1] * (z.ndim - 1)), self.latent_dim)
            if z.ndim >= 3 and z.shape[2] == self.latent_dim:
                return flat.reshape(1, 1, self.latent_dim, *([1] * (z.ndim - 3)))
        if stat.ndim == z.ndim:
            return stat
        raise ValueError(
            f"Cannot broadcast latent stat with shape {tuple(stat.shape)} over latent tensor "
            f"shape {tuple(z.shape)} and latent_dim={self.latent_dim}."
        )

    def decode_to_video(self, z: Tensor) -> Tensor:
        z = rearrange(z, "b t h w c -> b t c h w")
        z = self.unnormalize_tokens(z)


        output_video = torch.cat([self.codec.decode(z[i : i + 1]) for i in range(z.shape[0])])

        output_video = output_video * 0.5 + 0.5
        return output_video

    def train(self, mode: bool = True):
        super().train(mode)
        self.codec.eval()

        return self

    CONFIG_FILENAME = "world_model_config.yaml"

    @staticmethod
    def _find_config(checkpoint_path: str | Path) -> Path | None:
        p = Path(checkpoint_path)
        if p.is_dir():
            for name in ("config.yaml", LatentWorldModel.CONFIG_FILENAME):
                candidate = p / name
                if candidate.exists():
                    return candidate
        for parent in p.parents:
            for name in ("config.yaml", LatentWorldModel.CONFIG_FILENAME):
                candidate = parent / name
                if candidate.exists():
                    return candidate

        return None

    @staticmethod
    def _resolve_weights_file(checkpoint_path: str | Path) -> tuple[Path, bool]:
        p = Path(checkpoint_path)
        if p.is_dir():
            sf = p / "model.safetensors"
            if sf.exists():
                return sf, True
            pth = p / "checkpoint.pth"
            if pth.exists():
                return pth, False
            raise FileNotFoundError(
                f"No 'model.safetensors' or 'checkpoint.pth' found inside {p}."
            )
        return p, p.suffix == ".safetensors"

    @staticmethod
    def _resolve_codec_override(
        cfg_dict: dict, config_path: Path, codec_path: str | Path | None = None
    ) -> dict:
        target = cfg_dict["wm_config"] if "wm_config" in cfg_dict else cfg_dict
        if codec_path is not None:
            target["codec_checkpoint"] = str(Path(codec_path).resolve())
        elif target.get("codec_checkpoint"):
            cp = Path(str(target["codec_checkpoint"]))
            if not cp.is_absolute():
                resolved = (config_path.parent / cp).resolve()
                if resolved.exists():
                    target["codec_checkpoint"] = str(resolved)
        return cfg_dict

    def save_checkpoint(self, checkpoint_path: str | Path, extra_data: dict | None = None) -> None:
        if self._find_config(checkpoint_path) is None:
            raise FileNotFoundError(
                f"Could not find '{LatentWorldModel.CONFIG_FILENAME}' in parent directories "
                f"of {checkpoint_path}. Make sure to save the config file alongside the checkpoint."
            )

        checkpoint = {"state_dict": self.state_dict()}

        if extra_data is not None:
            for key in extra_data.keys():
                if key in checkpoint:
                    raise ValueError(f"Key {key} already exists in checkpoint, cannot overwrite")

            checkpoint.update(extra_data)

        torch.save(checkpoint, checkpoint_path)

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        device: str | torch.device | None = None,
        *,
        codec_path: str | Path | None = None,
        **kwargs,
    ) -> LatentWorldModel:
        from omegaconf import OmegaConf

        config_path = LatentWorldModel._find_config(checkpoint_path)

        if config_path is None:
            raise FileNotFoundError(
                f"Could not find 'config.yaml' or '{LatentWorldModel.CONFIG_FILENAME}' for {checkpoint_path}."
            )

        weights_file, is_safetensors = LatentWorldModel._resolve_weights_file(checkpoint_path)


        config_raw = OmegaConf.load(config_path)
        raw_dict = LatentWorldModel._resolve_codec_override(
            _config_dict_from_yaml(config_raw.model.architecture.config),
            config_path,
            codec_path=codec_path,
        )
        config = LatentWorldModelConfig.model_validate(raw_dict)
        model = cls(config)
        model.to(device)

        if is_safetensors:
            from safetensors.torch import load_file as load_safetensors

            state_dict = dict(load_safetensors(str(weights_file), device=str(device or "cpu")))
            if not any(k.startswith("codec.") for k in state_dict):

                for k, v in model.state_dict().items():
                    if k.startswith("codec."):
                        state_dict[k] = v
            model.load_state_dict(state_dict, strict=True)
            return model

        checkpoint = torch.load(weights_file, map_location=device)
        model.load_state_dict(checkpoint["state_dict"])
        return model

    @property
    def device(self):
        return next(self.parameters()).device

    @property
    def action_temporal_downsampling(self):
        """Actions per LATENT frame. Used by action_encoder and n_action_steps."""
        return self.config.actions.target_fps * self.temporal_downsampling // self.config.video.fps

    @property
    def n_action_steps(self) -> int:
        """Raw action steps feeding the action encoder for a full training sequence: one window"""
        return (self.n_training_latents - 1) * self.action_temporal_downsampling

    @property
    def actions_per_video_frame(self):
        """Actions per VIDEO frame. Used by visualize_batch (one-to-one with video frames)."""
        return self.config.actions.target_fps // self.config.video.fps
