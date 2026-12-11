"""Pydantic configs for the RAEv2 temporal-downsampling video codec."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from donk.ml import ImageConfig


class StridedConvBottleneckConfig(BaseModel):
    """kxk strided convolution bottleneck (RAEv2)."""

    model_config = ConfigDict(extra="forbid")

    stride: int = 2
    temporal_stride: int = 1
    noise_tau: float = 0.0


class RAEEncoderConfig(BaseModel):
    """Frozen DINOv3 backbone + a strided-conv bottleneck (RAEv2)."""

    model_config = ConfigDict(extra="forbid")

    latent_dim: int

    rae_model: str
    video: ImageConfig


    aggregation_layers: list[int] | None = None

    bottleneck: StridedConvBottleneckConfig = Field(default_factory=StridedConvBottleneckConfig)

    compile_dino: bool = True


class ViTDecoderConfig(BaseModel):
    """ViT video decoder lifting the RAEv2 latent back to pixels."""

    model_config = ConfigDict(extra="forbid")

    video: ImageConfig
    out_channels: int = 3
    latent_dim: int = 32
    patch_size: int = 32
    patch_size_t: int = 1
    is_causal: bool = True
    activation_checkpointing: bool = False
    eps: float = 1e-6

    bottleneck: StridedConvBottleneckConfig = Field(default_factory=StridedConvBottleneckConfig)

    vit_width: int = 1024
    vit_depth: int = 24
    vit_num_heads: int = 16
    vit_num_kv_heads: int | None = None
    mlp_dim_multiplier: int = 4
    layerscale_init: float = 1e-4
    rope_theta_spatial: float = 100.0
    rope_theta_temporal: float = 64.0
    qk_norm: Literal["rmsnorm", "layernorm"] = "rmsnorm"


class VideoCodecConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    encoder: RAEEncoderConfig
    decoder: ViTDecoderConfig
