"""Load the right world-model class from a checkpoint directory (used by the offline tools)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    import torch

    from donk.world_model.latent_world_model import LatentWorldModel


def load_world_model(
    checkpoint_path: str | Path,
    device: str | torch.device,
    *,
    codec_path: str | Path | None = None,
) -> tuple[LatentWorldModel, Any]:
    """Load the right world-model class from a checkpoint file or release directory."""
    from omegaconf import OmegaConf

    from donk.world_model.latent_world_model import LatentWorldModel
    from donk.world_model.multi_wrapper_world_model import MultiWrapperWorldModel

    ckpt = Path(checkpoint_path)
    config_path = LatentWorldModel._find_config(ckpt)
    if config_path is None:
        raise FileNotFoundError(
            f"Could not find 'config.yaml' or '{LatentWorldModel.CONFIG_FILENAME}' for {ckpt}."
        )

    cfg = OmegaConf.load(config_path)
    arch_target = OmegaConf.select(cfg, "model.architecture._target_")
    model_cls = (
        MultiWrapperWorldModel
        if arch_target is not None and str(arch_target).endswith("MultiWrapperWorldModel")
        else LatentWorldModel
    )

    return (
        cast("LatentWorldModel", model_cls.load_from_checkpoint(ckpt, device=device, codec_path=codec_path)),
        cfg,
    )
