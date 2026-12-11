"""DINOv3 backbone loading for the frozen RAE encoder."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, List

import torch
import torch.nn as nn
from einops import rearrange
from torch import Tensor

logger = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
PATCH_SIZE = 16
DINO_DIM = {
    "dinov3_vitl16": 1024,
    "dinov3_vitb16": 768,
}


DINO_WEIGHT_FILENAMES = {
    "dinov3_vitl16": "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth",
    "dinov3_vitb16": "dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth",
}


def resolve_dino_weights(dino_model: str) -> Path | None:
    """Return a local DINOv3 weights file for ``dino_model``, or ``None`` if none is configured."""
    weights_dir = os.environ.get("RS_DINO_WEIGHTS_DIR")
    if not weights_dir:
        return None
    candidate = Path(weights_dir) / DINO_WEIGHT_FILENAMES[dino_model]
    return candidate if candidate.exists() else None


DEFAULT_DINO_LAYERS = {
    "dinov3_vitl16": (2, 6, 10, 14, 18, 22),
    "dinov3_vitb16": (2, 5, 8, 11),
}


class DinoModel(nn.Module):

    dino_model: Any
    mean: Tensor
    std: Tensor

    def __init__(
        self,
        dino_model: str = "dinov3_vitb16",
        preloaded_dino_module: torch.nn.Module | None = None,
        last_layer_only: bool = True,
        layer_indices: tuple[int, ...] | None = None,
        compile: bool = True,
        require_pretrained: bool = True,
    ):
        assert dino_model in DINO_DIM, f"Dino model {dino_model} not supported"
        if last_layer_only and layer_indices is not None:
            raise ValueError("DinoModel: pass either last_layer_only=True OR layer_indices=(...), not both.")
        super().__init__()
        self.dino_model_name = dino_model
        if layer_indices is not None:
            self.layers = layer_indices
        elif last_layer_only:
            self.layers = 1
        else:
            self.layers = DEFAULT_DINO_LAYERS[dino_model]

        self.dino_dim = DINO_DIM[dino_model]
        if preloaded_dino_module:
            self.dino_model = preloaded_dino_module
        else:
            logging.getLogger("dinov3").setLevel(logging.WARNING)
            logger.info(f"Loading DINOv3 model, variant {dino_model}, {compile=}")
            hub_kwargs: dict[str, Any] = dict(
                repo_or_dir="facebookresearch/dinov3",
                model=dino_model,
                source="github",
                verbose=False,
            )


            _local_hub = os.environ.get("RS_DINO_HUB_DIR")
            if _local_hub and os.path.isdir(_local_hub):
                hub_kwargs["repo_or_dir"] = _local_hub
                hub_kwargs["source"] = "local"


            weights_path = resolve_dino_weights(dino_model)
            if weights_path is not None:
                self.dino_model = torch.hub.load(**hub_kwargs, weights=str(weights_path))
            elif require_pretrained:
                raise FileNotFoundError(
                    f"DINOv3 pretrained weights for {dino_model} not found. Set RS_DINO_WEIGHTS_DIR "
                    f"to a directory containing {DINO_WEIGHT_FILENAMES[dino_model]}. These are "
                    f"required unless the backbone will be restored from a checkpoint. "
                    f"If this is inference, build the codec via VideoCodec.load_from_checkpoint, "
                    f"which sets require_pretrained=False; if this is training, the file must exist."
                )
            else:
                logger.info(
                    "DINOv3 pretrained weights for %s not on disk; building with "
                    "pretrained=False (the frozen backbone weights are restored from the "
                    "model checkpoint).",
                    dino_model,
                )
                self.dino_model = torch.hub.load(**hub_kwargs, pretrained=False)
            if compile:
                self.dino_model.get_intermediate_layers = torch.compile(
                    self.dino_model.get_intermediate_layers
                )

        self.register_buffer(
            "mean",
            torch.tensor(IMAGENET_MEAN, dtype=torch.float)[None, :, None, None],
            persistent=False,
        )
        self.register_buffer(
            "std",
            torch.tensor(IMAGENET_STD, dtype=torch.float)[None, :, None, None],
            persistent=False,
        )
        self.patch_size = PATCH_SIZE

        self.requires_grad_(False)
        self.eval()

    def image_normalization(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def dino_forward(self, x: Tensor) -> List[Tensor]:
        b, t, _, h, w = x.shape
        x = rearrange(x, "b t c h w -> (b t) c h w")
        x = self.image_normalization(x)
        new_height = self.patch_size * (h // self.patch_size)
        new_width = self.patch_size * (w // self.patch_size)
        x = torch.nn.functional.interpolate(x, (new_height, new_width), mode="bilinear", antialias=True)

        dino_features = self.dino_model.get_intermediate_layers(x, n=self.layers, norm=True, reshape=True)  # type: ignore
        dino_features = [
            rearrange(feature, "(b t) c h w -> b t c h w", b=b, t=t) for feature in dino_features
        ]
        return dino_features


class DinoPerceptualLoss(DinoModel):
    """Perceptual loss in DINOv3 feature space, used for the codec's latent-consistency term."""

    def __init__(
        self,
        dino_model: str = "dinov3_vitb16",
        preloaded_dino_module: torch.nn.Module | None = None,
        last_layer_only: bool = False,
        layer_indices: tuple[int, ...] | None = None,
        compile: bool = True,
        normalize: bool = False,
    ) -> None:
        super().__init__(
            dino_model=dino_model,
            preloaded_dino_module=preloaded_dino_module,
            last_layer_only=last_layer_only,
            layer_indices=layer_indices,
            compile=compile,
        )
        self.normalize = normalize

    def forward(
        self,
        pred_image: Tensor,
        target_image: Tensor | None = None,
        *,
        target_features: tuple[Tensor, ...] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return ``(loss, last_target_feature)``."""
        pred_features = self.dino_forward(pred_image)
        if target_features is None:
            assert target_image is not None
            with torch.no_grad():
                target_features = tuple(self.dino_forward(target_image))

        layer_terms: list[Tensor] = []
        for p, t in zip(pred_features, target_features):
            if self.normalize:
                p = nn.functional.normalize(p, dim=2, eps=1e-6)
                t = nn.functional.normalize(t, dim=2, eps=1e-6)
            layer_terms.append(nn.functional.mse_loss(p, t))
        return torch.stack(layer_terms).mean(), target_features[-1]
