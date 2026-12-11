"""donk.world_model: the action-conditioned latent diffusion world model."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .actions_config import ActionConfig, ActionTensors, stack_action_tensors
from .config import LatentWorldModelConfig, WorldModelInferenceConfig
from .diffusion_transformer import DiffusionTransformer
from .layers.action_encoder import ActionEncoder
from .schedule import build_inference_schedule

if TYPE_CHECKING:
    from .latent_world_model import InferenceOutputs, LatentWorldModel
    from .multi_wrapper_world_model import MultiWrapperWorldModel, MultiWrapperWorldModelConfig

__all__ = [
    "ActionConfig",
    "ActionEncoder",
    "ActionTensors",
    "DiffusionTransformer",
    "InferenceOutputs",
    "LatentWorldModel",
    "LatentWorldModelConfig",
    "MultiWrapperWorldModel",
    "MultiWrapperWorldModelConfig",
    "WorldModelInferenceConfig",
    "build_inference_schedule",
    "stack_action_tensors",
]

_LAZY = {"LatentWorldModel", "InferenceOutputs"}
_LAZY_MULTI = {"MultiWrapperWorldModel", "MultiWrapperWorldModelConfig"}


def __getattr__(name: str):
    if name in _LAZY:
        from . import latent_world_model

        return getattr(latent_world_model, name)
    if name in _LAZY_MULTI:
        from . import multi_wrapper_world_model

        return getattr(multi_wrapper_world_model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
