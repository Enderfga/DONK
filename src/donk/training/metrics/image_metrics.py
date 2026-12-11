"""Image- and video-quality metrics: PSNR, LPIPS, SSIM, and DINO Frechet distance."""

from __future__ import annotations

import logging
import os
from typing import Any, Literal

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from einops import rearrange
from torch import Tensor
from torchmetrics.functional.image import structural_similarity_index_measure

from donk.codec.dino import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    PATCH_SIZE,
    resolve_dino_weights,
)

from .distributed_metric import DistributedMetric

logger = logging.getLogger(__name__)


class PSNRMetric(nn.Module):
    """Peak signal-to-noise ratio, accumulated per frame across steps and ranks."""

    def __init__(self, device: str | int | torch.device = "cpu"):
        super().__init__()
        self._metric = DistributedMetric(device=device)

    def reset(self) -> None:
        self._metric.reset()

    def update(self, pred: Tensor, target: Tensor) -> None:

        mse = torch.nn.functional.mse_loss(pred, target, reduction="none").mean(dim=(2, 3, 4))
        psnr = -10 * torch.log10(mse)
        self._metric.update(psnr)

    def compute_and_reset(self) -> Tensor:
        return self._metric.compute_and_reset()


class DistributedLPIPS(DistributedMetric):
    """Per-frame LPIPS accumulated and averaged across distributed ranks."""

    def __init__(self, device: str | int | torch.device = "cpu"):
        super().__init__(device=device)
        import lpips as lpips_lib

        self.lpips_fn = lpips_lib.LPIPS(net="alex").to(device)
        self.lpips_fn.requires_grad_(False)

    @torch.no_grad()
    def update(self, gen: Tensor, real: Tensor) -> None:  # type: ignore[override]
        """gen, real: [B, T, C, H, W] in [0, 1]."""
        batch = gen.shape[0]

        for b in range(batch):
            scores = self.lpips_fn(gen[b] * 2 - 1, real[b] * 2 - 1)
            super().update(scores)


class DistributedSSIM(DistributedMetric):
    """Per-frame SSIM accumulated and averaged across distributed ranks."""

    @torch.no_grad()
    def update(self, gen: Tensor, real: Tensor) -> None:  # type: ignore[override]
        """gen, real: [B, T, C, H, W] in [0, 1]."""
        B, T = gen.shape[:2]
        for b in range(B):

            ssim_mean = structural_similarity_index_measure(gen[b], real[b], data_range=1.0)
            assert isinstance(ssim_mean, Tensor)
            self._sum += ssim_mean.detach().double() * T
            self._n += T


class DinoForMetrics(nn.Module):
    """A frozen DINOv3 backbone exposing last-layer features for the Frechet-distance metric."""

    dino_model: Any
    mean: Tensor
    std: Tensor

    def __init__(self, model_size: Literal["large", "base"] = "base"):
        super().__init__()

        if model_size == "base":
            model_name = "dinov3_vitb16"
            self.dino_dim = 768
        elif model_size == "large":
            model_name = "dinov3_vitl16"
            self.dino_dim = 1024
        else:
            raise ValueError(f"Model size {model_size} not supported.")

        logging.getLogger("dinov3").setLevel(logging.WARNING)
        logger.info(f"Loading DINOv3 model, variant {model_name}")
        weights = resolve_dino_weights(model_name)


        repo, source = "facebookresearch/dinov3", "github"
        local_hub = os.environ.get("RS_DINO_HUB_DIR")
        if local_hub and os.path.isdir(local_hub):
            repo, source = local_hub, "local"
        self.dino_model = torch.hub.load(
            repo_or_dir=repo,
            model=model_name,
            weights=str(weights) if weights is not None else None,
            source=source,
            verbose=False,
        )

        self.register_buffer(
            "mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float)[None, :, None, None], persistent=False
        )
        self.register_buffer(
            "std", torch.tensor(IMAGENET_STD, dtype=torch.float)[None, :, None, None], persistent=False
        )
        self.patch_size = PATCH_SIZE

        self.requires_grad_(False)
        self.eval()

    def image_normalization(self, x: Tensor) -> Tensor:
        return (x - self.mean) / self.std

    @torch.no_grad()
    def dino_forward(self, x: Tensor, max_chunk_size: int | None = None) -> Tensor:
        """Compute DINO features. If max_chunk_size is set, processes frames in chunks to avoid OOM."""
        b, t, _, h, w = x.shape
        x = rearrange(x, "b t c h w -> (b t) c h w")
        x = self.image_normalization(x)
        new_height = self.patch_size * (h // self.patch_size)
        new_width = self.patch_size * (w // self.patch_size)
        x = torch.nn.functional.interpolate(x, (new_height, new_width), mode="bilinear", antialias=True)

        n = x.shape[0]
        if max_chunk_size is not None and n > max_chunk_size:
            features = []
            for i in range(0, n, max_chunk_size):
                feat = self.dino_model.get_intermediate_layers(
                    x[i : i + max_chunk_size], n=1, norm=True, reshape=True
                )[0]
                features.append(feat)
            last_dino_feature = torch.cat(features, dim=0)
        else:
            last_dino_feature = self.dino_model.get_intermediate_layers(x, n=1, norm=True, reshape=True)[0]

        last_dino_feature = rearrange(last_dino_feature, "(b t) c h w -> b t c h w", b=b, t=t)
        return last_dino_feature


def frechet_distance(mean1: Tensor, cov1: Tensor, mean2: Tensor, cov2: Tensor) -> np.floating:
    """Frechet distance between two Gaussians given their means and covariances (returns a scalar)."""
    from scipy.linalg import sqrtm


    mean1_np, mean2_np = mean1.cpu().numpy(), mean2.cpu().numpy()
    cov1_np, cov2_np = cov1.cpu().numpy(), cov2.cpu().numpy()

    diff = mean1_np - mean2_np
    cov_prod = sqrtm(cov1_np.dot(cov2_np))
    cov_prod = np.asarray(cov_prod)
    if np.iscomplexobj(cov_prod):
        cov_prod = np.real(cov_prod)

    distance = diff.dot(diff) + np.trace(cov1_np + cov2_np - 2 * cov_prod)
    return distance


class OnlineGaussian(nn.Module):
    """Online estimator of a Gaussian's mean and covariance from sufficient statistics."""

    sum_x: Tensor
    sum_xxT: Tensor
    n: Tensor

    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("sum_x", torch.zeros((dim,), dtype=torch.double))
        self.register_buffer("sum_xxT", torch.zeros((dim, dim), dtype=torch.double))
        self.register_buffer("n", torch.zeros((), dtype=torch.long))

    def reset(self) -> None:
        self.sum_x.zero_()
        self.sum_xxT.zero_()
        self.n.zero_()

    def update(self, x: Tensor) -> None:

        x = x.to(dtype=torch.double)
        b = x.shape[0]
        self.n += b
        self.sum_x += x.sum(dim=0)
        self.sum_xxT += x.T @ x

    def all_reduce(self) -> None:
        if not (dist.is_available() and dist.is_initialized()):
            return
        dist.all_reduce(self.sum_x, op=dist.ReduceOp.SUM)
        dist.all_reduce(self.sum_xxT, op=dist.ReduceOp.SUM)
        dist.all_reduce(self.n, op=dist.ReduceOp.SUM)

    def compute(self, unbiased: bool = True, eps: float = 1e-6) -> tuple[Tensor, Tensor]:
        self.all_reduce()
        assert self.n > 1, "Need at least 2 samples to compute statistics."
        n = self.n.to(dtype=torch.double)
        mean = self.sum_x / n

        cov_num = self.sum_xxT - n * torch.outer(mean, mean)
        denom = (n - 1.0) if unbiased else n
        cov = cov_num / denom
        if eps > 0:
            cov = cov + eps * torch.eye(cov.shape[0], dtype=cov.dtype, device=cov.device)
        return mean, cov
