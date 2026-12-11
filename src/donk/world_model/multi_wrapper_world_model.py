"""Multiplayer wrapper around :class:`LatentWorldModel`."""

from __future__ import annotations

import logging
from pathlib import Path

import torch
import torch.nn as nn
from einops import rearrange
from typing import Literal

from pydantic import BaseModel, ConfigDict, model_validator
from torch import Tensor
from tqdm import tqdm

from donk.data.batch import VideoActionBatch
from donk.world_model.actions_config import ActionTensors
from donk.world_model.config import LatentWorldModelConfig, WorldModelInferenceConfig
from donk.world_model.latent_world_model import (
    InferenceOutputs,
    LatentWorldModel,
    _config_dict_from_yaml,
)

logger = logging.getLogger(__name__)


class MultiWrapperWorldModelConfig(BaseModel):
    """Configuration of the multiplayer wrapper: the player count and the inner world-model config."""

    model_config = ConfigDict(extra="forbid")

    n_players: int
    wm_config: LatentWorldModelConfig


    player_order_binding: bool = False


    player_action_mode: Literal["mean", "concat", "local"] = "mean"

    @model_validator(mode="after")
    def _check_action_mode(self) -> "MultiWrapperWorldModelConfig":


        if self.player_action_mode == "concat" and self.player_order_binding:
            raise ValueError(
                "player_order_binding is a side path of the 'mean' mode (and of the shared rows in 'local'); "
                "'concat' already binds players to their views. Enable only one."
            )
        return self


class MultiWrapperWorldModel(nn.Module):
    """Wraps a :class:`LatentWorldModel` so that ``n_players`` clips are tiled into a single frame."""

    def __init__(self, config: MultiWrapperWorldModelConfig) -> None:
        super().__init__()
        self.n_players = config.n_players


        original_height = config.wm_config.video.height
        wm_config = config.wm_config.model_copy(deep=True)
        wm_config.video.height *= config.n_players

        wm_config.cross_view_n_views = config.n_players


        self.single_world_model = LatentWorldModel(wm_config)
        self.single_world_model.codec.config.encoder.video.height = original_height

        action_dim = self.single_world_model.action_encoder.dim
        self.player_action_mode = config.player_action_mode
        self.player_embedding = nn.Parameter(torch.randn(config.n_players, action_dim) * 0.02)
        if config.player_action_mode == "concat":


            self.player_action_projection = nn.Sequential(
                nn.SiLU(), nn.Linear(config.n_players * action_dim, action_dim)
            )
            self.player_mix = None
        else:
            self.player_action_projection = nn.Sequential(nn.SiLU(), nn.Linear(action_dim, action_dim))


            self.player_mix = (
                nn.Linear(config.n_players * action_dim, action_dim)
                if config.player_order_binding
                else None
            )
            if self.player_mix is not None:
                nn.init.zeros_(self.player_mix.weight)
                nn.init.zeros_(self.player_mix.bias)

    @property
    def config(self) -> LatentWorldModelConfig:
        return self.single_world_model.config

    @property
    def codec(self):
        return self.single_world_model.codec

    @property
    def world_model(self):
        return self.single_world_model.world_model

    @property
    def device(self):
        return next(self.parameters()).device


    @property
    def temporal_downsampling(self) -> int:
        return self.single_world_model.temporal_downsampling

    @property
    def spatial_downsampling(self) -> int:
        return self.single_world_model.spatial_downsampling

    @property
    def n_context_latents(self) -> int:
        return self.single_world_model.n_context_latents

    @property
    def action_window_offset(self) -> int:
        return self.single_world_model.action_window_offset

    def frames_to_latents(self, n_frames: int) -> int:
        return self.single_world_model.frames_to_latents(n_frames)

    def latents_to_frames(self, n_latents: int) -> int:
        return self.single_world_model.latents_to_frames(n_latents)

    def set_inference_context(self, n_context_frames: int) -> None:
        """Proxy the inference-context override to the inner world model (see LatentWorldModel)."""
        self.single_world_model.set_inference_context(n_context_frames)

    def unnormalize_tokens(self, z: Tensor) -> Tensor:
        return self.single_world_model.unnormalize_tokens(z)

    def decode_to_video(self, z: Tensor) -> Tensor:
        """Decode per-player latents ``(b*p, t, h, w, c)`` to per-player video; pass straight through."""
        return self.single_world_model.decode_to_video(z)

    def _combine_player_actions(self, a_flat: Tensor) -> Tensor:
        """Combine per-player encoded actions into one conditioning stream."""
        a = rearrange(a_flat, "(b p) t d -> b p t d", p=self.n_players)
        a = a + self.player_embedding[None, :, None, :]
        if self.player_action_mode == "concat":
            return self.player_action_projection(rearrange(a, "b p t d -> b t (p d)"))
        if self.player_action_mode == "local":

            u = self.player_action_projection(a)
            if self.player_mix is None:
                return rearrange(u, "b p t d -> b t p d")

            shared = u.mean(dim=1) + self.player_mix(rearrange(u, "b p t d -> b t (p d)"))
            return torch.cat([rearrange(u, "b p t d -> b t p d"), shared[:, :, None]], dim=2)
        a = self.player_action_projection(a)
        combined = a.mean(dim=1)
        if self.player_mix is not None:


            combined = combined + self.player_mix(rearrange(a, "b p t d -> b t (p d)"))
        return combined

    def canonical_physics(self, batch: VideoActionBatch) -> Tensor | None:
        """The one world the tiled views share: each group's player_id-ordered FIRST perspective."""
        physics = getattr(batch, "physics", None)
        return None if physics is None else physics[:: self.n_players]

    def training_state(self, batch: VideoActionBatch, n_latents: int) -> Tensor | None:
        """The clean state window the tiled latents are trained against: the ONE world the four views"""
        swm = self.single_world_model
        return swm.state_targets(batch, n_latents=n_latents, physics=self.canonical_physics(batch))

    def encode_batch(self, batch: VideoActionBatch):
        """``batch`` -> ``(tiled z, action_slice)``, the multiplayer counterpart of the single-player"""
        swm = self.single_world_model
        z_flat, action_slice = swm.encode_batch(batch)
        return rearrange(z_flat, "(b p) t h w c -> b t (p h) w c", p=self.n_players), action_slice

    def forward(self, batch: VideoActionBatch, *args, train_step: int | None = None, **kwargs) -> dict[str, Tensor]:
        swm = self.single_world_model
        if batch.latents is not None:


            z_flat = rearrange(
                swm.normalize_tokens(batch.latents.float()), "b t c h w -> b t h w c"
            )
        else:
            swm.codec.preprocess_batch(batch)
            with torch.no_grad():
                z_flat = swm.encode_video(
                    batch.slice_time(0, swm.config.video.timesteps, fps=swm.config.video.fps)
                )


        z = rearrange(z_flat, "(b p) t h w c -> b t (p h) w c", p=self.n_players)


        off = swm.action_window_offset
        n_action_steps = (z.shape[1] - 1) * swm.action_temporal_downsampling
        a_flat = swm.action_encoder(batch.actions.slice_time(off, n_action_steps + off))
        a = self._combine_player_actions(a_flat)


        state = swm.state_targets(batch, n_latents=z.shape[1], physics=self.canonical_physics(batch))


        return swm.diffusion_loss(z, a, train_step=train_step, state=state)

    @torch.no_grad()
    def inference(
        self,
        batch: VideoActionBatch,
        config: WorldModelInferenceConfig | None = None,
        progress_bar: bool = True,
    ) -> InferenceOutputs:
        if config is None:
            config = WorldModelInferenceConfig()
        swm = self.single_world_model
        swm.codec.preprocess_batch(batch)
        batch = batch.to(self.device)


        fps = swm.config.video.fps
        linear_map = swm.latents_to_frames(2) == 2 * swm.latents_to_frames(1)
        teacher_forced = config.teacher_forced
        if teacher_forced:
            assert config.noise_level is not None, (
                "teacher_forced needs the explicit kv-cache update pass (noise_level != None) so "
                "the cache can carry the GT frame instead of the generation."
            )


        if batch.video is not None:
            t_lat = swm.frames_to_latents(batch.video.shape[1])
            n_groups = batch.video.shape[0] // self.n_players
        else:
            t_lat = batch.latents.shape[1]
            n_groups = batch.latents.shape[0] // self.n_players
        noise = torch.randn(
            (n_groups, t_lat, swm.world_model.latent_height, swm.world_model.latent_width,
             swm.latent_dim),
            device=self.device,
        )


        s_t = (
            torch.randn((n_groups, t_lat, swm.state_dim), device=self.device)
            if swm.state_dim is not None
            else None
        )

        if batch.latents is not None:

            z_flat = rearrange(
                swm.normalize_tokens(batch.latents.float()), "b t c h w -> b t h w c"
            )
            z = rearrange(z_flat, "(b p) t h w c -> b t (p h) w c", p=self.n_players)
        elif teacher_forced:
            n_frames_total = batch.video.shape[1]
            if linear_map:
                step_f = swm.latents_to_frames(swm.n_training_latents)
                z_flat = torch.cat(
                    [
                        swm.encode_video(
                            batch.slice_time(s, min(s + step_f, n_frames_total), fps=fps)
                        ).clone()
                        for s in range(0, n_frames_total, step_f)
                    ],
                    dim=1,
                )
            else:
                z_flat = swm.encode_video(batch).clone()
            z = rearrange(z_flat, "(b p) t h w c -> b t (p h) w c", p=self.n_players)
        else:


            ctx_frames = swm.latents_to_frames(swm.n_context_latents)
            z_ctx_flat = swm.encode_video(
                batch.slice_time(0, ctx_frames, fps=fps)
            ).clone()
            z = rearrange(z_ctx_flat, "(b p) t h w c -> b t (p h) w c", p=self.n_players)

        z_t = noise.to(dtype=z.dtype)
        z_t[:, : swm.n_context_latents] = z[:, : swm.n_context_latents]


        z_gen = z_t.clone() if teacher_forced else z_t

        s_gt = s_gen = None
        if s_t is not None:
            s_gt = swm.state_targets(batch, n_latents=t_lat, physics=self.canonical_physics(batch))
            s_t[:, : swm.n_context_latents] = s_gt[:, : swm.n_context_latents]
            s_gen = s_t.clone() if teacher_forced else s_t

        window_size = swm.n_context_latents + 1
        start = 0
        streaming_kv_caches = None

        for start in tqdm(
            range(0, z_t.shape[1] - window_size + 1),
            desc="Diffusion inference",
            disable=not progress_bar,
        ):


            off = swm.action_window_offset
            action_start = start * swm.action_temporal_downsampling + off
            action_end = (start + window_size - 1) * swm.action_temporal_downsampling + off
            a_flat_step = swm.action_encoder(
                batch.actions.slice_time(action_start, action_end),
            ).clone()
            current_a = self._combine_player_actions(a_flat_step)
            last = start + window_size - 1


            out = swm.denoise_streaming(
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
                cache_state_frame=(
                    s_gt[:, last : last + 1] if (teacher_forced and s_gt is not None) else None
                ),
            )
            denoised_state = None
            if s_t is not None:
                denoised, streaming_kv_caches, denoised_state = out
            else:
                denoised, streaming_kv_caches = out
            if denoised_state is not None:
                if teacher_forced:

                    s_gen[:, last] = denoised_state[:, -1]
                    s_t[:, last] = s_gt[:, last]
                else:
                    s_t[:, start : start + window_size] = denoised_state
            if teacher_forced:


                z_gen[:, last] = denoised[:, -1]
                z_t[:, last] = z[:, last]
            else:
                z_t[:, start : start + window_size] = denoised

        n_generated_latents = start + window_size


        z_t_split = rearrange(z_gen, "b t (p h) w c -> (b p) t h w c", p=self.n_players)
        if linear_map:
            chunk = swm.n_training_latents
            output_video_per_player = torch.cat(
                [
                    self.decode_to_video(z_t_split[:, s : min(s + chunk, n_generated_latents)])
                    for s in range(0, n_generated_latents, chunk)
                ],
                dim=1,
            )
        else:
            output_video_per_player = self.decode_to_video(z_t_split[:, :n_generated_latents])
        output_video = rearrange(output_video_per_player, "(b p) t c h w -> b t c (p h) w", p=self.n_players)

        return InferenceOutputs(
            output_video=output_video,
            preprocessed_batch=batch,
            z_t=z_t_split,
            state=(
                swm.state_frames(s_gen[:, :n_generated_latents]) if s_gen is not None else None
            ),
        )

    def init_streaming_inference(self, batch: VideoActionBatch) -> Tensor:
        """Encode the bootstrap batch into split-screen latents for streaming inference."""
        swm = self.single_world_model
        batch = batch.to(self.device)
        swm.codec.preprocess_batch(batch)
        z_flat = swm.encode_video(batch).clone()
        return rearrange(z_flat, "(b p) t h w c -> b t (p h) w c", p=self.n_players)

    def streaming_inference_step(
        self,
        z: Tensor,
        actions_history: ActionTensors,
        streaming_kv_cache=None,
        config: WorldModelInferenceConfig | None = None,
    ):
        """Multi-player counterpart of :meth:`LatentWorldModel.streaming_inference_step`."""
        if config is None:
            config = WorldModelInferenceConfig()

        swm = self.single_world_model


        z_t = torch.cat([z[:, 1:], torch.randn_like(z[:, :1])], dim=1)


        off = swm.action_window_offset
        n_action_steps = (z.shape[1] - 1) * swm.action_temporal_downsampling
        a_flat = swm.action_encoder(
            actions_history.slice_time(-n_action_steps - off, -off if off else None).to(self.device)
        )
        current_a = self._combine_player_actions(a_flat)

        return swm.denoise_streaming(
            z_t,
            current_a,
            streaming_kv_caches=streaming_kv_cache,
            n_diffusion_steps=config.n_diffusion_steps,
            noise_level=config.noise_level,
            schedule_type=config.schedule_type,
        )

    @torch.no_grad()
    def visualize(self, outputs: InferenceOutputs) -> dict[str, Tensor]:
        """Render a tiled rollout with the per-player action HUD for W&B logging (video-only)."""

        from donk.training.visualization import (
            add_prediction_border,
            video_to_uint8,
            visualize_batch,
        )

        swm = self.single_world_model
        preprocessed_batch = outputs.preprocessed_batch

        output_video_per_player = rearrange(
            outputs.output_video, "b t c (p h) w -> (b p) t c h w", p=self.n_players
        )
        pred_video_per_player = visualize_batch(
            output_video_per_player, preprocessed_batch.actions, swm.actions_per_video_frame
        )


        if self.n_players >= 4 and self.n_players % 2 == 0:
            rows, cols = self.n_players // 2, 2
        else:
            rows, cols = self.n_players, 1
        pred_video = rearrange(
            pred_video_per_player, "(b r q) t c h w -> b t c (r h) (q w)", r=rows, q=cols
        )
        output_video_viz = add_prediction_border(pred_video, swm.n_context_frames)

        gt_video_split = rearrange(
            preprocessed_batch.video, "(b r q) t c h w -> b t c (r h) (q w)", r=rows, q=cols
        )
        viz_video = torch.cat(
            [
                output_video_viz,
                video_to_uint8(gt_video_split[:, : output_video_viz.shape[1]].to("cpu")),
            ],
            dim=-2,
        )
        return {"viz_video": viz_video, "pred_video": pred_video}


    _WARMSTART_EXEMPT: tuple[str, ...] = (
        "player_embedding",
        "player_action_projection.",
        "player_mix.",
        "single_world_model.bos",
        "single_world_model.action_encoder.mouse_temporal_pool.",
        "single_world_model.action_encoder.keyboard_temporal_pool.",
        "single_world_model.action_encoder.key_dropout_embed",
        "single_world_model.world_model.diffusion_time_embedding_delta.",
        "single_world_model.world_model.spatial_register_token",
    )

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        """Load weights, warm-starting from a single-player checkpoint when needed."""
        if not any(k.startswith("single_world_model.") for k in state_dict):
            state_dict = {f"single_world_model.{k}": v for k, v in state_dict.items()}

        state_dict = dict(state_dict)
        reinitialised = []
        for k, v in self.state_dict().items():
            if k.startswith(self._WARMSTART_EXEMPT) and (
                k not in state_dict or state_dict[k].shape != v.shape
            ):
                state_dict[k] = v
                reinitialised.append(k)
        if reinitialised:
            logger.info(
                "Warm-start: keeping random init for %d expected param(s): %s",
                len(reinitialised),
                sorted(reinitialised),
            )


        if strict:
            model_keys = set(self.state_dict().keys())
            extra = [k for k in state_dict if k not in model_keys]
            if extra:
                logger.info(
                    "Warm-start: dropping %d checkpoint param(s) absent from this model: %s",
                    len(extra),
                    sorted(extra),
                )
                for k in extra:
                    del state_dict[k]

        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    CONFIG_FILENAME = LatentWorldModel.CONFIG_FILENAME

    def save_checkpoint(self, checkpoint_path: str | Path, extra_data: dict | None = None) -> None:
        if LatentWorldModel._find_config(checkpoint_path) is None:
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
    ) -> MultiWrapperWorldModel:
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
        config = MultiWrapperWorldModelConfig.model_validate(raw_dict)
        model = cls(config)
        model.to(device)

        if is_safetensors:
            from safetensors.torch import load_file as load_safetensors

            state_dict = dict(load_safetensors(str(weights_file), device=str(device or "cpu")))
            if not any(k.startswith("single_world_model.codec.") for k in state_dict):

                for k, v in model.state_dict().items():
                    if k.startswith("single_world_model.codec."):
                        state_dict[k] = v
            model.load_state_dict(state_dict, strict=True)
            return model

        checkpoint = torch.load(weights_file, map_location=device)
        model.load_state_dict(checkpoint["state_dict"])
        return model
