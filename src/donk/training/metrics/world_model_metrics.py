"""World-model rollout metrics: DINO / latent drift and Frechet (DINO / Inception) curves."""

from __future__ import annotations

import contextlib
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import torch
from einops import rearrange
from pydantic import BaseModel, ConfigDict

from donk.data.batch import VideoActionBatch
from donk.world_model.config import WorldModelInferenceConfig
from donk.world_model.latent_world_model import InferenceOutputs, LatentWorldModel

from .distributed_metric import DistributedMetric
from .frechet import SlicedFrechetMetric
from .image_metrics import DinoForMetrics, DistributedLPIPS, DistributedSSIM, PSNRMetric

logger = logging.getLogger(__name__)


INCEPTION_FID_DIM = 2048

I3D_FVD_DIM = 400


def _autocast(device: torch.device | int | str):
    """bfloat16 autocast on CUDA, a no-op elsewhere (so the metrics run on CPU too)."""
    if torch.cuda.is_available():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


class WorldModelMetricsConfig(BaseModel):
    """Configuration for :class:`WorldModelMetrics` and the offline eval entry point."""


    checkpoint: str | None = None
    output_dir: str | None = None

    per_device_batch_size: int = 1
    num_samples: int = 0


    n_context_frames: int | None = None
    num_unrolled_frames: int = 120
    drift_metric_frames: int = 20
    fdd_slice_frames: int = 20


    eval_temporal_downsampling: int | None = None


    dino_model_size: Literal["base", "large"] = "base"
    compile: bool = True

    dino_max_chunk_size: int | None = None

    num_viz_samples: int = 8

    inference: WorldModelInferenceConfig = WorldModelInferenceConfig()


    fvd_i3d_path: str | None = None


    arr_probe_path: str | None = None
    arr_dump_dir: str | None = None
    arr_window_stride: int | None = None


    frame_dump_dir: str | None = None
    frame_dump_stride: int = 6


    state_probe_path: str | None = None
    state_dump_dir: str | None = None


class _MetricTrackers(BaseModel):
    dino_cos_drift: DistributedMetric
    dino_l2_drift: DistributedMetric
    latent_drift: DistributedMetric
    dino_frechet: SlicedFrechetMetric
    inception_frechet: SlicedFrechetMetric


    dino_frechet_vs_recon: SlicedFrechetMetric
    dino_frechet_codec_floor: SlicedFrechetMetric
    psnr: PSNRMetric
    lpips: DistributedLPIPS
    ssim: DistributedSSIM

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def reset(self) -> None:
        for field_name in self.__class__.model_fields:
            getattr(self, field_name).reset()


class WorldModelMetrics:
    """Stateful evaluator for world-model metrics (DINO drift, latent drift, Frechet distances)."""

    def __init__(
        self,
        config: WorldModelMetricsConfig,
        iter_dataloader: Iterator[tuple[VideoActionBatch, list]],
        device: torch.device | int | str,
    ):


        from pytorch_fid.inception import (  # type: ignore[import-not-found]
            InceptionV3 as InceptionV3ForFID,
        )

        self.config = config
        self.iter_dataloader = iter_dataloader
        assert config.num_unrolled_frames % config.fdd_slice_frames == 0, (
            f"num_unrolled_frames ({config.num_unrolled_frames}) must be a multiple of "
            f"fdd_slice_frames ({config.fdd_slice_frames})"
        )
        self.num_slices = config.num_unrolled_frames // config.fdd_slice_frames
        self.dino = DinoForMetrics(model_size=config.dino_model_size).to(device)
        inception_block_idx = InceptionV3ForFID.BLOCK_INDEX_BY_DIM[INCEPTION_FID_DIM]
        self._inception = InceptionV3ForFID([inception_block_idx]).to(device).eval()
        self._inception.requires_grad_(False)
        self._i3d = None
        self._fvd: SlicedFrechetMetric | None = None
        if config.fvd_i3d_path:
            self._i3d = torch.jit.load(config.fvd_i3d_path, map_location="cpu").eval().to(device)
            self._fvd = SlicedFrechetMetric(I3D_FVD_DIM, self.num_slices).to(device)


        self._fid_floor: SlicedFrechetMetric | None = None
        self._fvd_floor: SlicedFrechetMetric | None = None
        if config.fvd_i3d_path:
            self._fid_floor = SlicedFrechetMetric(INCEPTION_FID_DIM, self.num_slices).to(device)
            self._fvd_floor = SlicedFrechetMetric(I3D_FVD_DIM, self.num_slices).to(device)
        self._probe = None
        self._arr: dict[str, list] = {"gen": [], "rec": [], "labels": [], "clip": [], "view": [], "start": []}
        if config.arr_probe_path:
            from donk.codec.dino import DinoModel
            from donk.eval.action_probe import ActionProbe

            payload = torch.load(config.arr_probe_path, map_location="cpu", weights_only=False)
            sd, pargs = payload["model"], payload.get("args", {})
            self._probe = ActionProbe(
                sd["proj.weight"].shape[1], sd["queries"].shape[1], width=int(pargs.get("width", 384)),
                window=sd["time_emb"].shape[1],
            )
            self._probe.load_state_dict(sd)
            ihw = pargs.get("input_hw")
            self._probe_hw = tuple(int(x) for x in ihw.split(",")) if ihw else None
            self._probe = self._probe.to(device).eval()


            self._probe_dino = DinoModel(
                dino_model="dinov3_vitb16", last_layer_only=True, compile=False
            ).eval().to(device)
            self._probe_dino.requires_grad_(False)

        self._state_probe: tuple | None = None
        self._state: dict[str, list] = {"gen": [], "rec": [], "gt": [], "clip": [], "view": []}
        self._trackers = _MetricTrackers(
            dino_cos_drift=DistributedMetric(device=device),
            dino_l2_drift=DistributedMetric(device=device),
            latent_drift=DistributedMetric(device=device),
            dino_frechet=SlicedFrechetMetric(self.dino.dino_dim, self.num_slices).to(device),
            inception_frechet=SlicedFrechetMetric(INCEPTION_FID_DIM, self.num_slices).to(device),
            dino_frechet_vs_recon=SlicedFrechetMetric(self.dino.dino_dim, self.num_slices).to(device),
            dino_frechet_codec_floor=SlicedFrechetMetric(self.dino.dino_dim, self.num_slices).to(device),
            psnr=PSNRMetric(device=device),
            lpips=DistributedLPIPS(device=device),
            ssim=DistributedSSIM(device=device),
        )

        if self.config.compile:
            self.dino.dino_forward = torch.compile(self.dino.dino_forward)

    def process_batch(self, model: LatentWorldModel) -> tuple[InferenceOutputs, list]:
        """Get the next batch, unroll the world model, and accumulate metrics."""
        batch, metadata = next(self.iter_dataloader)
        batch_size = batch.video.shape[0]
        device = model.device

        with torch.no_grad(), _autocast(device):
            world_model_outputs = model.inference(batch, config=self.config.inference, progress_bar=False)

            batch = batch.to(device)


            td = int(model.temporal_downsampling)
            step = 64 * td
            chunks = [
                model.codec.encode(batch.video[:, i : i + step], trim_video=False)[1].z
                for i in range(0, batch.video.shape[1], step)
            ]

            z_for_target = torch.cat(chunks, dim=1)
            z_mean_target = rearrange(z_for_target, "b t c h w -> b t h w c")

            video = model.decode_to_video(world_model_outputs.z_t)


        stride = self.config.eval_temporal_downsampling or model.temporal_downsampling
        video_full = video
        video = video[:, ::stride]
        batch_video_eval = batch.video[:, ::stride]

        n = (
            model.n_context_latents
            if stride == model.temporal_downsampling
            else model.config.n_context_frames // stride
        )
        df = self.config.drift_metric_frames
        w = self.config.fdd_slice_frames
        pred_frames = video[:, n : n + df].float()
        real_frames = batch_video_eval[:, n : n + df].float()

        self._trackers.psnr.update(pred_frames, real_frames)
        self._trackers.lpips.update(pred_frames, real_frames)
        self._trackers.ssim.update(pred_frames, real_frames)

        pred_video_full = video[:, n : n + self.num_slices * w].float()
        real_video_full = batch_video_eval[:, n : n + self.num_slices * w].float()
        real_inceptions = []
        for s in range(self.num_slices):
            fs = slice(s * w, (s + 1) * w)
            pred_slice = pred_video_full[:, fs]
            real_slice = real_video_full[:, fs]
            bs, ts = pred_slice.shape[:2]
            pred_flat = pred_slice.reshape(bs * ts, *pred_slice.shape[2:])
            real_flat = real_slice.reshape(bs * ts, *real_slice.shape[2:])
            with torch.no_grad():
                both_inception = self._inception(torch.cat([pred_flat, real_flat], dim=0))[0]
                both_inception = both_inception.squeeze(-1).squeeze(-1)
            pred_inception, real_inception = both_inception.chunk(2, dim=0)
            self._trackers.inception_frechet.update(s, real_inception, pred_inception)
            real_inceptions.append(real_inception)

        all_dino_features = self.dino.dino_forward(
            torch.cat([video[:, n:], batch_video_eval[:, n:]], dim=0),
            max_chunk_size=self.config.dino_max_chunk_size,
        )
        pred_dino_features = all_dino_features[:batch_size]
        dino_target_features = all_dino_features[batch_size:]

        dino_similarities = torch.nn.functional.cosine_similarity(
            pred_dino_features, dino_target_features, dim=-1
        )

        dino_cos_drifts = 1 - dino_similarities
        dino_cos_drift = dino_cos_drifts.mean(dim=(2, 3)).cpu()[:, : self.config.drift_metric_frames]


        dino_l2_drifts = torch.nn.functional.mse_loss(
            pred_dino_features, dino_target_features, reduction="none"
        ).mean(dim=-1)
        dino_l2_drift = dino_l2_drifts.mean(dim=(2, 3)).cpu()[:, : self.config.drift_metric_frames]

        latent_similarities = torch.nn.functional.cosine_similarity(
            z_mean_target.float(),
            model.unnormalize_tokens(world_model_outputs.z_t.float()),
            dim=-1,
        )
        latent_drifts = 1 - latent_similarities

        latent_drifts = latent_drifts[:, model.n_context_latents :][:, : self.config.drift_metric_frames]
        latent_drift = latent_drifts.mean(dim=(2, 3)).cpu()

        self._trackers.dino_cos_drift.update(dino_cos_drift)
        self._trackers.dino_l2_drift.update(dino_l2_drift)
        self._trackers.latent_drift.update(latent_drift)
        for s in range(self.num_slices):
            fs = slice(s * w, (s + 1) * w)
            self._trackers.dino_frechet.update(
                s,
                dino_target_features[:, fs].mean(dim=(-1, -2)).flatten(0, 1),
                pred_dino_features[:, fs].mean(dim=(-1, -2)).flatten(0, 1),
            )


        with torch.no_grad(), _autocast(device):

            recon_full = torch.cat(
                [model.codec.decode(z_for_target[i : i + 1]) for i in range(z_for_target.shape[0])]
            )
            recon_full = (recon_full * 0.5 + 0.5).float()
            recon_video = recon_full[:, ::stride]
        recon_dino_features = self.dino.dino_forward(
            recon_video[:, n:],
            max_chunk_size=self.config.dino_max_chunk_size,
        )
        for s in range(self.num_slices):
            fs = slice(s * w, (s + 1) * w)
            recon_feats = recon_dino_features[:, fs].mean(dim=(-1, -2)).flatten(0, 1)
            pred_feats = pred_dino_features[:, fs].mean(dim=(-1, -2)).flatten(0, 1)
            target_feats = dino_target_features[:, fs].mean(dim=(-1, -2)).flatten(0, 1)

            self._trackers.dino_frechet_vs_recon.update(s, recon_feats, pred_feats)

            self._trackers.dino_frechet_codec_floor.update(s, target_feats, recon_feats)
        if self._fid_floor is not None:
            recon_eval = recon_video[:, n : n + self.num_slices * w].float()
            for s in range(self.num_slices):
                rs = recon_eval[:, s * w : (s + 1) * w]
                with torch.no_grad():
                    rec_inc = self._inception(rs.reshape(-1, *rs.shape[2:]))[0].squeeze(-1).squeeze(-1)
                if rec_inc.shape != real_inceptions[s].shape:
                    raise RuntimeError(f"codec floor slice {s}: {tuple(rec_inc.shape)} vs {tuple(real_inceptions[s].shape)}")
                self._fid_floor.update(s, real_inceptions[s], rec_inc)

        if self._fvd is not None or self._probe is not None:
            self._paper_extras(video_full, batch, recon_full, metadata, ctx_frames=n * stride, stride=stride)
        if self.config.state_probe_path:
            self._read_state(model, world_model_outputs.z_t, z_for_target, batch, metadata)
        if self.config.frame_dump_dir:
            self._dump_frames(video_full, batch, metadata, ctx_frames=n * stride,
                              gen_state=getattr(world_model_outputs, "state", None))

        return world_model_outputs, metadata

    def _dump_frames(
        self, video_full: torch.Tensor, batch: VideoActionBatch, metadata: list, *, ctx_frames: int,
        gen_state: torch.Tensor | None = None,
    ) -> None:
        """One npz per view: ``pred`` / ``real`` JPEG bytes of frames ``ctx_frames, +stride, ...``, their"""
        import io

        import numpy as np
        from PIL import Image

        out = Path(self.config.frame_dump_dir)
        out.mkdir(parents=True, exist_ok=True)
        idx = list(range(ctx_frames, min(video_full.shape[1], batch.video.shape[1]), self.config.frame_dump_stride))

        def jpegs(x: torch.Tensor) -> np.ndarray:
            frames = (x[idx].clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
            enc = []
            for f in frames:
                buf = io.BytesIO()
                Image.fromarray(f).save(buf, format="JPEG", quality=92)
                enc.append(np.frombuffer(buf.getvalue(), dtype=np.uint8))
            arr = np.empty(len(enc), dtype=object)
            arr[:] = enc
            return arr

        physics = getattr(batch, "physics", None)
        for r in range(video_full.shape[0]):
            m = metadata[r]

            ph, view, gs = None, 0, None
            if physics is not None:
                per = max(1, video_full.shape[0] // physics.shape[0])
                ph, view = physics[r // per].float().cpu().numpy(), r % per
            if gen_state is not None:
                per = max(1, video_full.shape[0] // gen_state.shape[0])
                gs = gen_state[r // per].float().cpu().numpy()


            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            self._dump_count = getattr(self, "_dump_count", 0) + 1
            name = f"r{rank}_{self._dump_count:05d}_v{view}"
            np.savez(
                out / f"{name}.npz", pred=jpegs(video_full[r]), real=jpegs(batch.video[r].float()),
                frames=np.array(idx), physics=ph if ph is not None else np.zeros(0),
                gen_physics=gs if gs is not None else np.zeros(0),
                meta=np.array(json.dumps({k: (v if isinstance(v, (int, float, str)) else str(v))
                                          for k, v in vars(m).items()})),
                row=np.array(r), view_in_group=np.array(view),
            )

    @torch.no_grad()
    def _read_state(
        self, model: LatentWorldModel, z_gen: torch.Tensor, z_raw_rec: torch.Tensor,
        batch: VideoActionBatch, metadata: list,
    ) -> None:
        """Probe-read ball location + velocity (uu, uu/s) from every row's generated and reconstructed"""
        from donk.data.physics_tensor import BALL_LOCATION, BALL_VELOCITY, unnormalize

        inner = getattr(model, "single_world_model", model)
        if self._state_probe is None:
            from donk.eval.state_probe import load_state_probe

            self._state_probe = load_state_probe(
                self.config.state_probe_path, inner.latent_dim, inner.world_model.latent_width, z_gen.device
            )
        probe, s_mean, s_std, fpl = self._state_probe
        z_rec = rearrange(inner.normalize_tokens(z_raw_rec), "b t c h w -> b t h w c")
        if z_gen.shape != z_rec.shape:
            raise RuntimeError(f"generated latents {tuple(z_gen.shape)} vs reconstruction {tuple(z_rec.shape)}")
        rows = z_gen.shape[0]
        if len(metadata) != rows:
            raise RuntimeError(f"{len(metadata)} metadata rows for {rows} latent rows")
        physics = model.canonical_physics(batch) if hasattr(model, "canonical_physics") else batch.physics
        if physics is None:
            raise RuntimeError("state readout needs the recorded physics track; the loader yielded none")
        if rows % physics.shape[0]:
            raise RuntimeError(f"{rows} rows do not split into {physics.shape[0]} recorded worlds")
        per = rows // physics.shape[0]
        gt = unnormalize(physics.float().cpu())

        def read(z: torch.Tensor) -> torch.Tensor:
            out = probe(z.float())
            frames = out.reshape(out.shape[0], out.shape[1] * fpl, -1) * s_std + s_mean
            u = unnormalize(frames.float().cpu())
            return torch.cat([u[..., BALL_LOCATION], u[..., BALL_VELOCITY]], dim=-1)

        gen, rec = read(z_gen), read(z_rec)
        if gen.shape[1] != gt.shape[1]:
            raise RuntimeError(f"probe reads {gen.shape[1]} frames, the recorded state has {gt.shape[1]}: "
                               "the tracks would be compared out of step")
        for r in range(rows):
            m = metadata[r]
            self._state["gen"].append(gen[r].numpy())
            self._state["rec"].append(rec[r].numpy())
            self._state["gt"].append(gt[r // per].numpy())
            self._state["clip"].append(f"{m.match_id}:{m.clip_id}")
            self._state["view"].append(int(m.perspective))

    def _paper_extras(
        self, video_full: torch.Tensor, batch: VideoActionBatch, recon_full: torch.Tensor,
        metadata: list, *, ctx_frames: int, stride: int,
    ) -> None:
        """gFVD per slice and ARR probe scores, both at the full frame rate."""
        real_full = batch.video


        if float(real_full.max()) > 1.5:
            raise RuntimeError(f"real frames are not in [0, 1] (max {float(real_full.max()):.1f})")
        wf = self.config.fdd_slice_frames * stride
        if self._fvd is not None:
            for s in range(self.num_slices):
                a = ctx_frames + s * wf
                pv, rv = video_full[:, a : a + wf].float(), real_full[:, a : a + wf].float()
                if pv.shape[1] != wf or rv.shape[1] != wf:
                    raise RuntimeError(f"slice {s} has {pv.shape[1]}/{rv.shape[1]} frames, want {wf}")
                parts = [pv, rv]
                if self._fvd_floor is not None:
                    cv = recon_full[:, a : a + wf].float()
                    if cv.shape[1] != wf:
                        raise RuntimeError(f"codec floor slice {s} has {cv.shape[1]} frames, want {wf}")
                    parts.append(cv)

                x = rearrange(torch.cat(parts, dim=0) * 2 - 1, "n t c h w -> n c t h w").contiguous()
                with torch.no_grad():
                    feats = self._i3d(x, rescale=False, resize=True, return_features=True).float()
                fs_ = feats.chunk(len(parts), dim=0)
                pf, rf = fs_[0], fs_[1]
                self._fvd.update(s, rf, pf)
                if self._fvd_floor is not None:
                    self._fvd_floor.update(s, rf, fs_[2])
        if self._probe is not None:
            from donk.eval.action_probe import WINDOW, probe_input, window_targets

            win = getattr(self._probe, "window", WINDOW)

            stride = self.config.arr_window_stride or max(1, win // 2)
            keys = batch.actions.key_presses.cpu()
            t = min(video_full.shape[1], recon_full.shape[1], keys.shape[1])
            starts = list(range(ctx_frames, t - win + 1, stride))
            if len(metadata) != video_full.shape[0]:
                raise RuntimeError(f"{len(metadata)} metadata rows for {video_full.shape[0]} views")
            for r in range(video_full.shape[0]):
                scores = []
                for src in (video_full, recon_full):
                    w = probe_input(torch.stack([src[r, s : s + win] for s in starts]).float(),
                                    getattr(self, "_probe_hw", None))
                    with torch.no_grad():
                        f = self._probe_dino.dino_forward(w)[-1]
                        scores.append(torch.sigmoid(self._probe(f)).float().cpu().numpy())
                lab = torch.cat([window_targets(keys[r : r + 1], s, win) for s in starts]).numpy()
                m = metadata[r]
                self._arr["gen"].append(scores[0])
                self._arr["rec"].append(scores[1])
                self._arr["labels"].append(lab)
                self._arr["clip"] += [f"{m.match_id}:{m.clip_id}"] * len(starts)
                self._arr["view"] += [int(m.perspective)] * len(starts)
                self._arr["start"] += starts

    def compute(self) -> tuple[dict[str, torch.Tensor | float], dict[str, list[float]]]:
        """Return ``(scalar metrics, per-slice Frechet curves)``, then reset."""
        df = self.config.drift_metric_frames
        scalar_result: dict[str, torch.Tensor | float] = {
            f"dino_cos_drift_{df}": self._trackers.dino_cos_drift.compute(),
            f"dino_l2_drift_{df}": self._trackers.dino_l2_drift.compute(),
            f"latent_drift_{df}": self._trackers.latent_drift.compute(),
            "psnr": self._trackers.psnr.compute_and_reset(),
            "lpips": self._trackers.lpips.compute_and_reset(),
            "ssim": self._trackers.ssim.compute_and_reset(),
        }

        scalar_result["frechet_dino_distance"], fdd_curve = self._trackers.dino_frechet.compute()
        scalar_result["frechet_inception_distance"], fid_curve = self._trackers.inception_frechet.compute()
        frechet_curves: dict[str, list[float]] = {"fdd_at": fdd_curve, "fid_at": fid_curve}

        scalar_result["frechet_dino_distance_vs_recon"], vr_curve = (
            self._trackers.dino_frechet_vs_recon.compute()
        )
        scalar_result["frechet_dino_distance_codec_floor"], cf_curve = (
            self._trackers.dino_frechet_codec_floor.compute()
        )
        frechet_curves["fdd_at_vs_recon"] = vr_curve
        frechet_curves["fdd_at_codec_floor"] = cf_curve
        if self._fvd is not None:
            scalar_result["frechet_video_distance"], frechet_curves["fvd_at"] = self._fvd.compute()
            self._fvd.reset()
        if self._fid_floor is not None:
            scalar_result["frechet_inception_distance_codec_floor"], frechet_curves["fid_at_codec_floor"] = (
                self._fid_floor.compute()
            )
            self._fid_floor.reset()
        if self._fvd_floor is not None:
            scalar_result["frechet_video_distance_codec_floor"], frechet_curves["fvd_at_codec_floor"] = (
                self._fvd_floor.compute()
            )
            self._fvd_floor.reset()
        if self._probe is not None:
            self._dump_arr()
        if self.config.state_probe_path:
            self._dump_state()


        w = self.config.fdd_slice_frames
        for name, values in frechet_curves.items():
            for i, v in enumerate(values):
                scalar_result[f"{name}_{(i + 1) * w}"] = v

        self._trackers.reset()
        return scalar_result, frechet_curves


    def _dump_arr(self) -> None:
        """Write this rank's ARR windows; merged and scored by scripts/attribution_from_arr.py."""
        import numpy as np
        from pathlib import Path

        if not self.config.arr_dump_dir:
            raise RuntimeError("arr_probe_path is set but arr_dump_dir is not")
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        out = Path(self.config.arr_dump_dir)
        out.mkdir(parents=True, exist_ok=True)
        a = self._arr
        np.savez(
            out / f"arr_rank{rank}.npz",
            gen=np.concatenate(a["gen"]) if a["gen"] else np.zeros((0, 0)),
            rec=np.concatenate(a["rec"]) if a["rec"] else np.zeros((0, 0)),
            labels=np.concatenate(a["labels"]) if a["labels"] else np.zeros((0, 0)),
            clip=np.asarray(a["clip"]),
            view=np.asarray(a["view"], dtype=np.int64),
            start=np.asarray(a["start"], dtype=np.int64),
        )
        self._arr = {k: [] for k in a}


    def _dump_state(self) -> None:
        """Write this rank's ball tracks; scored afterwards by scripts/state_metrics_from_dump.py."""
        import numpy as np

        if not self.config.state_dump_dir:
            raise RuntimeError("state_probe_path is set but state_dump_dir is not")
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        out = Path(self.config.state_dump_dir)
        out.mkdir(parents=True, exist_ok=True)
        a = self._state
        np.savez(
            out / f"state_rank{rank}.npz",
            gen=np.stack(a["gen"]) if a["gen"] else np.zeros((0, 0, 6)),
            rec=np.stack(a["rec"]) if a["rec"] else np.zeros((0, 0, 6)),
            gt=np.stack(a["gt"]) if a["gt"] else np.zeros((0, 0, 0)),
            clip=np.asarray(a["clip"]),
            view=np.asarray(a["view"], dtype=np.int64),
        )
        self._state = {k: [] for k in a}


def build_frechet_curve_plots(frechet_curves: dict[str, list[float]], slice_frames: int) -> dict[str, Any]:
    """Per-slice Frechet line plots (x = frames unrolled, y = Frechet distance), one per eval step."""
    import plotly.graph_objects as go
    import wandb

    metric_labels = {
        "fdd_at": "Frechet DINO Distance",
        "fid_at": "Frechet Inception Distance",
    }
    plots: dict[str, Any] = {}
    for name, values in frechet_curves.items():

        xs = [(i + 1) * slice_frames for i in range(len(values))]
        frame_ranges = [f"[{i * slice_frames}, {(i + 1) * slice_frames})" for i in range(len(values))]
        label = metric_labels.get(name, name)
        fig = go.Figure(
            data=[
                go.Scatter(
                    x=xs,
                    y=[float(v) for v in values],
                    mode="lines+markers",
                    customdata=frame_ranges,
                    hovertemplate=(
                        "%{x} frames unrolled (slice frames %{customdata})<br>"
                        f"{label}=%{{y:.4f}}<extra></extra>"
                    ),
                )
            ]
        )
        fig.update_layout(
            title=f"{label} vs frames unrolled",
            xaxis_title="frames unrolled",
            yaxis_title=label,
            xaxis=dict(tickmode="linear", dtick=slice_frames),
        )
        plots[f"viz/{name}"] = wandb.Plotly(fig)
    return plots
