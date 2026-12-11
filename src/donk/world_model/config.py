"""Configuration schemas for the latent world model and its inference."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, model_validator

from donk.ml.image_config import ImageConfig
from donk.world_model.actions_config import ActionConfig


class LatentWorldModelConfig(BaseModel):
    """Architecture and training configuration of the :class:`LatentWorldModel`."""

    model_config = ConfigDict(extra="ignore")

    actions: ActionConfig
    video: ImageConfig

    codec: dict[str, Any] | None = None
    codec_checkpoint: str | None = None

    latent_mean_std: list[Any] | None = None

    causal: bool = True
    activation_checkpointing: bool = False

    anyflow_enabled: bool = False
    anyflow_diffusion_ratio: float = 0.5
    anyflow_consistency_ratio: float = 0.25
    anyflow_deltatime_type: str = "t-r"
    anyflow_delta_warmup_steps: int = 24000

    use_clean_past: bool = False

    state_stream_enabled: bool = False
    state_frames_per_latent: int | None = None
    state_norm: dict[str, list[float]] | None = None
    state_schema: str = "rocket_league"
    state_loss_weight: float = 1.0

    dropout_action_prob: float = 0.1
    dropout_action_per_player: bool = False
    action_subset_drop_prob: float = 0.5
    learned_temporal_pool: bool = False
    use_codec_posterior_mean: bool = False

    n_register_tokens: int = 0
    spatial_register: bool = False

    cross_view_n_views: int = 1
    state_entity_views: list[int] | None = None

    patch_size: int = 1
    attention_gating: bool = False
    ada_attn_ln: bool = False

    n_context_frames: int = 39

    hidden_dim: int = 2048
    n_head: int = 16
    n_kv_head: int | None = None
    n_layers: int = 16
    time_attention_every: int = 1

    @property
    def two_time_conditioning(self) -> bool:
        """Whether the model uses the second-time (flow-map) embedding."""
        return self.anyflow_enabled

    @model_validator(mode="after")
    def _validate(self) -> LatentWorldModelConfig:
        if self.state_entity_views is not None and not self.state_stream_enabled:
            raise ValueError("state_entity_views routes per-view actions to state entity tokens: needs the state stream")
        return self


class WorldModelInferenceConfig(BaseModel):
    """Sampling knobs for the autoregressive denoising rollout."""

    n_diffusion_steps: int = 10
    noise_level: float | None = 0.2
    schedule_type: str = "linear_quadratic"
    teacher_forced: bool = False
    use_flow_map_step: bool = True
    n_sink_latents: int = 0
