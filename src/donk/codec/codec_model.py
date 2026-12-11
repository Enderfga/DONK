"""The RAEv2 temporal-downsampling video codec: encode/decode plus checkpoint loading."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import torch
from einops import rearrange
from torch import Tensor, nn

from donk.codec.config import VideoCodecConfig
from donk.codec.rae_encoder import RAEEncoder, RAEEncoderOutputs
from donk.codec.vit_decoder import ViTVideoDecoder
from donk.data.batch import VideoActionBatch
from donk.ml.config_loading import drop_removed_fields, strip_hydra_targets

logger = logging.getLogger(__name__)


REMOVED_CONFIG_FIELDS = {"is_audio_model": False}


@dataclass
class VideoCodecOutputs:
    input_video: Tensor
    output_video: Tensor
    z: Tensor
    dino_features: tuple[Tensor, ...] | None = None


class VideoCodec(nn.Module):
    def __init__(self, config: VideoCodecConfig, require_dino_weights: bool = True) -> None:
        super().__init__()

        self.config = config

        self.encoder = RAEEncoder(config.encoder, require_dino_weights=require_dino_weights)
        self.decoder = ViTVideoDecoder(config.decoder)

        self.temporal_downsampling, self.spatial_downsampling = self.encoder.get_downsampling_factors()
        decoder_patch_size_t = config.decoder.patch_size_t
        if decoder_patch_size_t != self.temporal_downsampling:
            raise ValueError(
                f"Codec encoder/decoder temporal mismatch: encoder downsamples by "
                f"{self.temporal_downsampling}x in time, decoder expands by "
                f"{decoder_patch_size_t}x (decoder.patch_size_t). Set them equal."
            )
        if config.decoder.latent_dim != config.encoder.latent_dim:
            raise ValueError(
                f"Codec encoder/decoder latent_dim mismatch: encoder={config.encoder.latent_dim}, "
                f"decoder={config.decoder.latent_dim}. Set them equal."
            )
        decoder_spatial = config.decoder.bottleneck.stride * config.decoder.patch_size
        if decoder_spatial != self.spatial_downsampling:
            raise ValueError(
                f"Codec encoder/decoder spatial mismatch: encoder downsamples by "
                f"{self.spatial_downsampling}x in space, decoder expands by {decoder_spatial}x "
                f"(decoder.bottleneck.stride * decoder.patch_size). Set them equal."
            )
        self.latent_dim = config.encoder.latent_dim


        self.info_from_checkpoint: dict | None = None

    def preprocess_batch(self, batch: VideoActionBatch) -> None:
        """Preprocess a batch in-place."""
        video = batch.video / 255.0

        batch_size, n_frames, _, image_h, image_w = video.shape
        target_h, target_w = self.config.encoder.video.height, self.config.encoder.video.width


        if image_w * target_h < target_w * image_h:
            right_pad = round(target_w / target_h * image_h) - image_w
            video = torch.nn.functional.pad(video, (0, right_pad))
        elif image_w * target_h > target_w * image_h:
            bottom_pad = round(target_h / target_w * image_w) - image_h
            video = torch.nn.functional.pad(video, (0, 0, 0, bottom_pad))

        if video.shape[-2:] != (target_h, target_w):
            video = torch.nn.functional.interpolate(
                rearrange(video, "b t c h w -> (b t) c h w"),
                size=(target_h, target_w),
                mode="bilinear",
                antialias=True,
            )
            video = rearrange(video, "(b t) c h w -> b t c h w", b=batch_size, t=n_frames)

        batch.video = video

    def normalize_video(self, x: Tensor, trim_video: bool = True) -> Tensor:
        if trim_video:
            x = x[:, : self.config.encoder.video.timesteps]

        x = (x - 0.5) / 0.5

        return x

    def forward(self, batch: VideoActionBatch, trim_video: bool = True) -> VideoCodecOutputs:
        self.preprocess_batch(batch)

        input_video, encoder_output = self.encode(batch.video, trim_video=trim_video)
        output_video = self.decode(encoder_output.z)

        return VideoCodecOutputs(
            input_video=input_video,
            output_video=output_video,
            z=encoder_output.z,
            dino_features=encoder_output.dino_features,
        )

    def encode(self, video: Tensor, trim_video: bool = True) -> tuple[Tensor, RAEEncoderOutputs]:
        input_video = self.normalize_video(video, trim_video=trim_video)
        return input_video, self.encoder(input_video)

    def decode(self, z: Tensor) -> Tensor:
        return self.decoder(z)

    CONFIG_FILENAME = "codec_config.yaml"

    def save_checkpoint(self, checkpoint_path: str | Path, extra_data: dict | None = None) -> None:
        """Save the model checkpoint to a file."""
        if _find_codec_config(checkpoint_path) is None:
            raise FileNotFoundError(
                f"Could not find '{VideoCodec.CONFIG_FILENAME}' in parent directories "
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
        device: str | torch.device = "cpu",
    ) -> VideoCodec:


        from omegaconf import OmegaConf

        ckpt = Path(checkpoint_path)
        is_safetensors = ckpt.is_dir() or ckpt.suffix == ".safetensors"
        if ckpt.is_dir():
            weights_file = ckpt / "model.safetensors"
            if not weights_file.exists():
                weights_file = ckpt / "checkpoint.pth"
                is_safetensors = False
            config_path = ckpt / "config.yaml"
            if not config_path.exists():
                config_path = ckpt / VideoCodec.CONFIG_FILENAME
            if not config_path.exists():
                config_path = _find_codec_config(weights_file)
        else:
            weights_file = ckpt
            config_path = ckpt.parent / "config.yaml" if is_safetensors else None
            if config_path is None or not config_path.exists():
                config_path = _find_codec_config(ckpt)

        if config_path is None:
            raise FileNotFoundError(
                f"Could not find 'config.yaml' or '{VideoCodec.CONFIG_FILENAME}' for {checkpoint_path}."
            )


        config_raw = OmegaConf.load(config_path)


        raw_dict = strip_hydra_targets(
            OmegaConf.to_container(config_raw.model.architecture.config, resolve=True)
        )
        raw_dict = drop_removed_fields(raw_dict, REMOVED_CONFIG_FIELDS)
        assert isinstance(raw_dict, dict), "expected dict at architecture.config"
        config = VideoCodecConfig.model_validate(raw_dict)

        if is_safetensors:
            from safetensors.torch import load_file as load_safetensors

            state_dict = load_safetensors(str(weights_file), device=str(device))
            has_dino = any(k.startswith("encoder.dino.") for k in state_dict)


            model = VideoCodec(config, require_dino_weights=not has_dino)
            model.to(device)
            if has_dino:
                model.load_state_dict(state_dict, strict=True)
            else:
                missing, unexpected = model.load_state_dict(state_dict, strict=False)
                non_dino_missing = [k for k in missing if not k.startswith("encoder.dino.")]
                if non_dino_missing or unexpected:
                    raise RuntimeError(
                        f"Codec safetensors mismatch for {weights_file}: "
                        f"unexpected={unexpected}, non_dino_missing={non_dino_missing}"
                    )
            info: dict = {}
            lms = OmegaConf.select(config_raw, "latent_mean_std")
            if lms is not None:
                info["latent_mean_std"] = OmegaConf.to_container(lms, resolve=True)
            model.info_from_checkpoint = info
            return model


        model = VideoCodec(config, require_dino_weights=False)
        model.to(device)

        checkpoint = torch.load(weights_file, map_location=device)
        model.load_state_dict(checkpoint["state_dict"])

        checkpoint.pop("state_dict")
        model.info_from_checkpoint = checkpoint

        return model


def _find_codec_config(checkpoint_path: str | Path) -> Path | None:
    for parent in Path(checkpoint_path).parents:
        candidate = parent / VideoCodec.CONFIG_FILENAME
        if candidate.exists():
            return candidate
    return None
