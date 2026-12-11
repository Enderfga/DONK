"""Run the world-model training-time evals offline from a saved checkpoint."""

from __future__ import annotations

import argparse
import datetime
import json
import logging
import math
import os
import time
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from donk.data.batch import VideoActionBatch
from donk.inference.rollout import measure_rollout_speed
from donk.training.metrics.distributed_metric import DistributedMetric
from donk.training.metrics.world_model_metrics import WorldModelMetricsConfig
from donk.world_model.config import WorldModelInferenceConfig

if TYPE_CHECKING:


    from donk.world_model.latent_world_model import LatentWorldModel

logger = logging.getLogger(__name__)

CONFIG_FILENAME = "world_model_config.yaml"
EVAL_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "eval_world_model.yaml"
SPEED_BENCH_FRAMES = 32


def _autocast(device: torch.device | int | str):
    """bfloat16 autocast on CUDA, a no-op elsewhere (so the eval pieces run on CPU too)."""
    from contextlib import nullcontext

    if torch.cuda.is_available():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


def load_run_config(checkpoint_path: Path):
    """Load the config saved alongside a checkpoint (.pth or release safetensors directory)."""
    from omegaconf import OmegaConf

    from donk.world_model.latent_world_model import LatentWorldModel

    config_path = LatentWorldModel._find_config(checkpoint_path)
    if config_path is None:
        raise FileNotFoundError(
            f"Could not find 'config.yaml' or '{CONFIG_FILENAME}' for {checkpoint_path}."
        )
    return OmegaConf.load(config_path)


def load_eval_metrics_config(
    *,
    num_samples: int | None = None,
    no_compile: bool = False,
    inference: WorldModelInferenceConfig | None = None,
) -> WorldModelMetricsConfig:
    """Build the eval :class:`WorldModelMetricsConfig` from ``configs/eval_world_model.yaml``."""
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    raw = OmegaConf.load(EVAL_CONFIG)
    config: WorldModelMetricsConfig = instantiate(raw.world_model_metrics)
    if num_samples is not None:
        config.num_samples = num_samples
    if no_compile:
        config.compile = False
    if inference is not None:
        config.inference = inference
    return config


def run_validation_loss(
    model: "LatentWorldModel",
    val_iter: Iterator[tuple[VideoActionBatch, Any]],
    device: torch.device | int | str,
    n_batches: int,
) -> dict[str, float]:
    """Mirror ``train_world_model.run_validation``: average the forward diffusion loss on the test set."""
    import tqdm

    model.eval()
    metric_trackers: dict[str, DistributedMetric] = defaultdict(lambda: DistributedMetric(device=device))
    t1 = time.time()
    for _ in tqdm.trange(max(1, n_batches), desc="Validation loss"):
        batch, _ = next(val_iter)
        batch = batch.to(device)
        with torch.no_grad(), _autocast(device):
            for k, v in model(batch).items():
                metric_trackers[k].update(v)

    metrics = {k: tracker.compute_and_reset().item() for k, tracker in metric_trackers.items()}
    logger.info("Validation loss took %.1fs over %d batches", time.time() - t1, max(1, n_batches))
    return metrics


def save_viz_videos(
    model: "LatentWorldModel",
    inference_outputs,
    metadata: list,
    output_dir: Path,
    sample_idx: int,
) -> None:
    """Render one rollout to disk as a predicted-over-ground-truth grid (video-only, no audio)."""
    from donk.training.visualization import (
        draw_text_on_first_frame,
        videos_to_grid,
        write_video_ffmpeg,
    )

    n_players = getattr(model, "n_players", 1)
    captions = [f"{m.match_id}:{m.perspective}" for m in metadata]
    grouped = [" + ".join(captions[i : i + n_players]) for i in range(0, len(captions), n_players)]

    viz_video = model.visualize(inference_outputs)["viz_video"]
    viz_video = draw_text_on_first_frame(viz_video, grouped)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_video_ffmpeg(
        output_dir / f"viz_{sample_idx:03d}.mp4",
        videos_to_grid(viz_video.cpu()),
        fps=model.config.video.fps,
    )


def run_world_model_metrics(
    model: "LatentWorldModel",
    metrics_iter: Iterator[tuple[VideoActionBatch, list]],
    device: torch.device | int | str,
    *,
    wm_metrics_config: WorldModelMetricsConfig,
    num_eval_batches: int,
    num_viz: int = 0,
    output_dir: Path | None = None,
    compile_models: bool = False,
) -> dict[str, float]:
    """Mirror the training metrics loop: unroll, score, optionally save viz, then aggregate."""
    import tqdm

    from donk.training.metrics.world_model_metrics import WorldModelMetrics

    if compile_models and not getattr(model, "_offline_eval_compiled", False):
        model.world_model.compile()
        model.decode_to_video = torch.compile(model.decode_to_video)


        setattr(model, "_offline_eval_compiled", True)

    wm_metrics = WorldModelMetrics(config=wm_metrics_config, iter_dataloader=metrics_iter, device=device)
    model.eval()
    t_start = time.time()
    inference_outputs = None
    for batch_idx in tqdm.trange(num_eval_batches, desc="World model metrics"):
        inference_outputs, metadata = wm_metrics.process_batch(model)
        if batch_idx < num_viz and output_dir is not None:
            save_viz_videos(model, inference_outputs, metadata, output_dir, batch_idx)


    del inference_outputs
    torch.cuda.empty_cache()
    scalar_result, _frechet_curves = wm_metrics.compute()
    elapsed = time.time() - t_start
    logger.info("World model metrics took %.1fs over %d batches", elapsed, num_eval_batches)
    if num_viz > 0 and output_dir is not None:
        logger.info("Saved %d viz clip(s) to %s", min(num_viz, num_eval_batches), output_dir)
    return {k: float(v) for k, v in scalar_result.items()}


def run_world_model_viz_only(
    model: "LatentWorldModel",
    metrics_iter: Iterator[tuple[VideoActionBatch, list]],
    device: torch.device | int | str,
    *,
    inference: WorldModelInferenceConfig,
    num_viz: int,
    output_dir: Path,
) -> None:
    """Render rollout viz clips without constructing DINO/FID metrics."""
    import tqdm

    model.eval()
    for sample_idx in tqdm.trange(max(0, num_viz), desc="World model viz"):
        batch, metadata = next(metrics_iter)
        with torch.no_grad(), _autocast(device):
            inference_outputs = model.inference(batch, config=inference, progress_bar=False)
        save_viz_videos(model, inference_outputs, metadata, output_dir, sample_idx)
    logger.info("Saved %d viz clip(s) to %s", max(0, num_viz), output_dir)


def measure_denoise_speed(
    model: "LatentWorldModel",
    batch: VideoActionBatch,
    config: WorldModelInferenceConfig | None = None,
    n_frames: int = SPEED_BENCH_FRAMES,
) -> dict[str, float]:
    """Time the pure denoising rollout (no decode / metrics) at batch size 1, after a short warmup."""
    config = config or WorldModelInferenceConfig()
    with torch.no_grad(), _autocast(model.device):
        measure_rollout_speed(model, batch, config, n_frames=min(4, n_frames))
        return measure_rollout_speed(model, batch, config, n_frames=n_frames)


def _frame_size(cfg) -> tuple[int, int] | None:
    fs = cfg.dataset.get("frame_size")
    return tuple(fs) if fs is not None else None  # type: ignore[return-value]


def _metrics_clip_len(model: "LatentWorldModel", config: WorldModelMetricsConfig, n_latent_frames: int) -> int:
    """Clip length for rollout/speed metrics, using the codec's own frame-to-latent contract."""
    stride = config.eval_temporal_downsampling
    if stride is None or stride == model.temporal_downsampling:
        clip_len = model.latents_to_frames(model.n_context_latents + n_latent_frames)
    else:
        clip_len = model.config.n_context_frames + n_latent_frames * stride
    model.frames_to_latents(clip_len)
    return clip_len


def _eval_num_workers(cfg) -> int:
    """DataLoader workers for evaluation: the run's setting, or DONK_EVAL_NUM_WORKERS."""
    override = os.environ.get("DONK_EVAL_NUM_WORKERS")
    return int(override) if override is not None else cfg.dataloader.num_workers


def load_manifest(path: Path, default_bucket: str) -> dict:
    """Read an evaluation clip manifest JSON: ``{"entries": [...]}`` (with optional ``bucket``)."""
    data = json.loads(Path(path).read_text())
    if isinstance(data, list):
        data = {"entries": data}
    if not data.get("entries"):
        raise ValueError(f"manifest {path} lists no clips")
    data.setdefault("bucket", default_bucket)
    return data


def _manifest_eval_batches(
    entries: list[dict], *, n_players: int, world_size: int, num_workers: int, batch_size: int,
    kind: str | None = None,
) -> int:
    """Batches the manifest loader yields on its thinnest rank."""

    clips_per_entry = 2 if n_players == 1 and kind != "rl_long" else 1
    n_workers = max(1, num_workers)
    per_rank = []
    for rank in range(world_size):
        mine = entries[rank::world_size]
        per_rank.append(sum(
            math.ceil(len(mine[w::n_workers]) * clips_per_entry / batch_size) for w in range(n_workers)
        ))
    return min(per_rank)


def _build_loader(
    cfg, model: "LatentWorldModel", *, clip_len: int, batch_size: int, seed: int,
    long_eval: bool = False, max_windows_per_match: int | None = None, no_repeat: bool = False,
    match_shard: tuple[int, int] | None = None, manifest: dict | None = None,
):
    """Build a held-out eval loader from the checkpoint's dataset config (fixed seed, no replays)."""
    n_players = getattr(model, "n_players", 1)
    if match_shard is not None and not long_eval:
        raise ValueError("match_shard is only wired into the long eval loader (--long)")
    rl_manifest = manifest is not None and manifest.get("kind") == "rl_long"
    if rl_manifest and not long_eval:
        raise ValueError("A Rocket League --manifest requires --long-eval.")
    if manifest is not None and not rl_manifest and (
            long_eval or cfg.dataset.get("kind") not in ("opencs2", "opencs2_latents")):
        raise ValueError(
            f"a CS2 --manifest is only wired into the CS2 loader (dataset.kind opencs2), not "
            f"kind={cfg.dataset.get('kind')!r}{' with --long-eval' if long_eval else ''}")
    if long_eval:


        from donk.data.long_eval_loader import create_long_eval_loader

        return create_long_eval_loader(
            index_path=cfg.dataset.test_index,
            shard_root=cfg.dataset.get("shard_root"),
            clip_len=clip_len,
            n_players=n_players,
            batch_size=batch_size,
            valid_keys=list(model.config.actions.valid_keys),
            action_config=model.config.actions,
            frame_size=_frame_size(cfg),
            num_workers=_eval_num_workers(cfg),
            seed=seed,


            **({} if max_windows_per_match is None else {"max_windows_per_match": max_windows_per_match}),


            infinite=not no_repeat,
            match_shard=match_shard,
            manifest=manifest["entries"] if rl_manifest else None,
        )


    if cfg.dataset.get("kind") in ("opencs2", "opencs2_latents"):


        from donk.data.opencs2_loader import create_opencs2_loader

        return create_opencs2_loader(


            bucket=manifest["bucket"] if manifest is not None else cfg.dataset.bucket,
            prefix=(
                cfg.dataset.get("val_prefix")
                or cfg.dataset.get("train_prefix")
                or (manifest.get("prefix") if manifest is not None else None)
            ),
            action_config=model.config.actions,
            clip_len=clip_len,
            frame_size=_frame_size(cfg),
            batch_size=batch_size,
            num_workers=_eval_num_workers(cfg),
            seed=seed,


            world_state_prefix=(
                cfg.dataset.get("world_state_prefix")
                or (manifest.get("world_state_prefix") if manifest is not None else None)
            ),
            clip_fps=int(cfg.dataset.get("target_fps", 30)),
            n_players=n_players,
            manifest=None if manifest is None else manifest["entries"],
        )

    from donk.data.training_loader import create_loader

    return create_loader(
        index_path=cfg.dataset.test_index,
        clip_len=clip_len,
        target_fps=model.config.video.fps,
        action_fps=model.config.actions.target_fps,
        n_players=n_players,
        batch_size=batch_size,
        num_workers=_eval_num_workers(cfg),
        shuffle_buffer_size=cfg.dataloader.shuffle_buffer_size,
        frame_size=_frame_size(cfg),
        valid_keys=list(model.config.actions.valid_keys),
        seed=seed,
        exclude_replays=True,
        infinite=True,

        shard_root=cfg.dataset.get("shard_root", None),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("checkpoint", type=str, help="Checkpoint path or W&B run URL.")
    parser.add_argument("--num-samples", type=int, default=None, help="World-model-metrics samples.")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override world_model_metrics.per_device_batch_size (clips per step; the loader groups "
        "n_players views per clip itself). Defaults to run.batch_size from the checkpoint config, "
        "which is 1 for the big training runs -- far too small for a 2048-clip offline sweep.",
    )
    parser.add_argument("--val-n-samples", type=int, default=None, help="Validation-loss samples.")
    parser.add_argument("--skip-validation", action="store_true", help="Skip the validation-loss eval.")
    parser.add_argument("--skip-metrics", action="store_true", help="Skip the world-model-metrics eval.")
    parser.add_argument(
        "--skip-speed",
        action="store_true",
        help="Skip the denoise-speed benchmark. It builds its own loader asking for "
        "n_context + SPEED_BENCH_FRAMES * temporal_downsampling frames, which exceeds the clip "
        "length of every shipped sample on a high-temporal-downsampling codec (LTX-2: 81 + 32*8 = "
        "337 > 121), leaving the loader waiting forever for a sample that cannot exist.",
    )
    parser.add_argument(
        "--viz-only",
        action="store_true",
        help="Render rollout viz clips without DINO/FID metrics or validation loss.",
    )
    parser.add_argument("--viz", type=int, default=0, metavar="N", help="Render N rollout viz clips.")
    parser.add_argument(
        "--eval-seed",
        type=int,
        default=38,
        help="Seed for deterministic eval/viz clip selection.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Where to write viz clips (default: <checkpoint dir>/offline_eval).",
    )
    parser.add_argument("--no-compile", action="store_true", help="Disable torch.compile.")
    parser.add_argument(
        "--n-diffusion-steps", type=int, default=None, help="Override rollout diffusion steps."
    )
    parser.add_argument("--schedule-type", type=str, default=None, choices=["linear", "linear_quadratic"])
    parser.add_argument(
        "--noise-level",
        type=lambda s: None if s.lower() == "none" else float(s),
        default=argparse.SUPPRESS,
        help="kv-cache noise level; 'none' merges the cache update into the last diffusion step.",
    )
    parser.add_argument(
        "--n-sink-latents", type=int, default=None,
        help="Attention sink: keep the first N latent frames of the rollout in the kv-cache for good.",
    )
    parser.add_argument(
        "--teacher-forced",
        action="store_true",
        help="Cheat rollout: record each generated frame but put the GT latent back into the "
        "context and kv-cache before the next step (isolates single-step quality from "
        "autoregressive error accumulation).",
    )
    parser.add_argument(
        "--zero-delta",
        action="store_true",
        help="Feed tau_delta = 0 at every integration step (plain flow-matching Euler on the "
        "instantaneous velocity) instead of the flow-map step size. Judges the diffusion pathway "
        "of a two-time model while its flow-map pathway is still immature.",
    )
    parser.add_argument(
        "--n-context-frames",
        type=int,
        default=None,
        help="Override world_model_metrics.n_context_frames for rollout/viz.",
    )
    parser.add_argument(
        "--num-unrolled-frames",
        type=int,
        default=None,
        help="Override world_model_metrics.num_unrolled_frames for rollout/viz.",
    )
    parser.add_argument(
        "--fdd-slice-frames",
        type=int,
        default=None,
        help="Override world_model_metrics.fdd_slice_frames. Must divide num_unrolled_frames; the "
        "Frechet metrics are computed per slice, so a smaller width gives a finer curve over the "
        "rollout (1 = one slice per latent frame).",
    )
    parser.add_argument(
        "--drift-metric-frames",
        type=int,
        default=None,
        help="Override world_model_metrics.drift_metric_frames (must be <= num_unrolled_frames).",
    )
    parser.add_argument(
        "--long-eval",
        action="store_true",
        help="Draw clips that span consecutive chunks instead of one clip per (match, chunk). "
             "Lifts the 80-frame chunk cap so the generated span can reach the paper's 4 s "
             "horizon; windows are placed away from goal replays.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Clip manifest JSON: score the listed evaluation clips.",
    )
    parser.add_argument(
        "--max-windows-per-match",
        type=int,
        default=None,
        help="Long-eval only: windows drawn per match (0 = all windows).",
    )
    parser.add_argument(
        "--no-repeat",
        action="store_true",
        help="Long-eval only: never cycle through the window list a second time.",
    )
    parser.add_argument(
        "--fvd-i3d",
        type=str,
        default=None,
        help="TorchScript I3D checkpoint path for gFVD evaluation.",
    )
    parser.add_argument(
        "--arr-probe",
        type=str,
        default=None,
        help="Action probe checkpoint for Action Recoverability Ratio (ARR) evaluation.",
    )
    parser.add_argument(
        "--state-probe",
        type=str,
        default=None,
        help="State probe checkpoint (probe_best.pth) -> read the ball out of every view of the generation "
             "and of the codec reconstruction and dump the tracks with the recorded state to "
             "<output-dir>/state_rank<r>.npz (cross-view and contact errors, scored afterwards by "
             "scripts/state_metrics_from_dump.py on the same clips as ARR).",
    )
    parser.add_argument(
        "--dump-frames",
        type=str,
        default=None,
        help="Directory: dump every --dump-stride-th generated frame and its real counterpart (JPEG) with "
             "the state track, one npz per view, for detector-based scores computed afterwards.",
    )
    parser.add_argument("--dump-stride", type=int, default=6)
    parser.add_argument(
        "--codec",
        type=Path,
        default=None,
        help="Optional override path to the codec checkpoint or release directory.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Local Rocket League dataset root (containing test/index.json and test/*.tar); overrides "
             "dataset.test_index and dataset.shard_root from the checkpoint config.",
    )
    parser.add_argument(
        "--shard-root",
        type=str,
        default=None,
        help="Optional override for dataset.shard_root (e.g. an s3:// prefix when shards are hosted remotely).",
    )
    parser.add_argument(
        "--dino-model-size",
        type=str,
        default=None,
        choices=["base", "large"],
        help="DINOv3 backbone for the drift / Frechet metrics. Must match the weights present in "
        "RS_DINO_WEIGHTS_DIR, and be held fixed across the checkpoints being compared.",
    )
    return parser.parse_args()


def _inference_overrides(
    args_dict: dict[str, Any], base: WorldModelInferenceConfig
) -> WorldModelInferenceConfig:
    """Apply the CLI rollout knobs onto the eval config's inference defaults (only those provided)."""
    updates: dict[str, Any] = {}
    if args_dict.get("n_diffusion_steps") is not None:
        updates["n_diffusion_steps"] = args_dict["n_diffusion_steps"]
    if args_dict.get("schedule_type") is not None:
        updates["schedule_type"] = args_dict["schedule_type"]
    if "noise_level" in args_dict:
        updates["noise_level"] = args_dict["noise_level"]
    if args_dict.get("n_sink_latents") is not None:
        updates["n_sink_latents"] = args_dict["n_sink_latents"]
    if args_dict.get("zero_delta"):
        updates["use_flow_map_step"] = False
    if args_dict.get("teacher_forced"):
        updates["teacher_forced"] = True
    return base.model_copy(update=updates) if updates else base


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args()
    args_dict = vars(args)

    from donk.inference.loading import load_world_model
    from donk.training.checkpoints import resolve_checkpoint


    local_rank = int(os.environ.get("LOCAL_RANK", -1))
    is_distributed = local_rank >= 0 and int(os.environ.get("WORLD_SIZE", "1")) > 1
    if is_distributed:
        torch.cuda.set_device(local_rank)


        torch.distributed.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=1))
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rank = torch.distributed.get_rank() if is_distributed else 0
    world_size = torch.distributed.get_world_size() if is_distributed else 1
    checkpoint = resolve_checkpoint(args.checkpoint).resolve()
    cfg = load_run_config(checkpoint)
    if args.data_dir is not None:
        from omegaconf import open_dict

        data_root = args.data_dir.resolve()
        test_idx = data_root / "test" if (data_root / "test").is_dir() else data_root
        with open_dict(cfg):
            cfg.dataset.test_index = str(test_idx)
            cfg.dataset.shard_root = args.shard_root if args.shard_root is not None else str(data_root)
    elif args.shard_root is not None:
        from omegaconf import open_dict

        with open_dict(cfg):
            cfg.dataset.shard_root = args.shard_root
    output_dir = args.output_dir or (
        (checkpoint if checkpoint.is_dir() else checkpoint.parent) / "offline_eval"
    )

    manifest = load_manifest(args.manifest, cfg.dataset.get("bucket")) if args.manifest is not None else None

    model, _ = load_world_model(checkpoint, device=device, codec_path=args.codec)
    model = model.eval()
    logger.info("Loaded world model from %s on %s", checkpoint, device)

    eval_config = load_eval_metrics_config(
        num_samples=args.num_samples,
        no_compile=args.no_compile,
    )
    if args.batch_size is not None:
        eval_config.per_device_batch_size = args.batch_size
    if args.n_context_frames is not None:
        eval_config.n_context_frames = args.n_context_frames
    if args.num_unrolled_frames is not None:
        eval_config.num_unrolled_frames = args.num_unrolled_frames
    if args.fdd_slice_frames is not None:
        eval_config.fdd_slice_frames = args.fdd_slice_frames
    if args.drift_metric_frames is not None:
        eval_config.drift_metric_frames = args.drift_metric_frames
    if args.dino_model_size is not None:
        eval_config.dino_model_size = args.dino_model_size
    eval_config.fvd_i3d_path = args.fvd_i3d
    eval_config.arr_probe_path = args.arr_probe
    eval_config.frame_dump_dir = args.dump_frames
    eval_config.frame_dump_stride = args.dump_stride
    if args.arr_probe:
        eval_config.arr_dump_dir = str(output_dir)
    eval_config.state_probe_path = args.state_probe
    if args.state_probe:
        eval_config.state_dump_dir = str(output_dir)
    eval_config.inference = _inference_overrides(args_dict, eval_config.inference)


    compile_models = (not args.no_compile) and bool(cfg.run.get("compile"))
    skip_validation = args.skip_validation
    skip_speed = args.skip_speed

    results: dict[str, float] = {}

    if args.viz_only:
        if args.viz <= 0:
            raise ValueError("--viz-only requires --viz N with N > 0")
        if eval_config.n_context_frames is not None:
            model.set_inference_context(eval_config.n_context_frames)
        metrics_loader = _build_loader(
            cfg,
            model,
            clip_len=_metrics_clip_len(model, eval_config, eval_config.num_unrolled_frames),
            batch_size=eval_config.per_device_batch_size,
            seed=args.eval_seed,
            long_eval=args.long_eval,
            manifest=manifest,
        )
        run_world_model_viz_only(
            model,
            iter(metrics_loader),
            device,
            inference=eval_config.inference,
            num_viz=args.viz if rank == 0 else 0,
            output_dir=output_dir,
        )
        return

    if not skip_validation:
        batch_size = (cfg.validation.batch_size or cfg.run.batch_size) * getattr(model, "n_players", 1)
        n_samples = args.val_n_samples if args.val_n_samples is not None else cfg.validation.val_n_samples
        val_loader = _build_loader(
            cfg, model, clip_len=model.config.video.timesteps, batch_size=batch_size, seed=37
        )
        results |= {
            f"test/{k}": v
            for k, v in run_validation_loss(
                model, iter(val_loader), device, n_batches=max(1, n_samples // batch_size)
            ).items()
        }

    if not args.skip_metrics:


        if eval_config.n_context_frames is not None:
            model.set_inference_context(eval_config.n_context_frames)


        num_eval_batches = max(
            1, eval_config.num_samples // world_size // eval_config.per_device_batch_size
        )
        if manifest is not None:


            have = _manifest_eval_batches(
                manifest["entries"], n_players=getattr(model, "n_players", 1), world_size=world_size,
                num_workers=_eval_num_workers(cfg), batch_size=eval_config.per_device_batch_size,
                kind=manifest.get("kind"),
            )
            usable = have * world_size * eval_config.per_device_batch_size
            if num_eval_batches > have:
                raise ValueError(
                    f"--num-samples {eval_config.num_samples} exceeds the manifest: "
                    f"{len(manifest['entries'])} entries give at most {usable} clips over "
                    f"{world_size} rank(s) for a {getattr(model, 'n_players', 1)}-player model")
            if num_eval_batches < have:
                logger.warning("--num-samples %d scores only part of the manifest (%d clips available)",
                               eval_config.num_samples, usable)
        metrics_loader = _build_loader(
            cfg,
            model,
            clip_len=_metrics_clip_len(model, eval_config, eval_config.num_unrolled_frames),
            batch_size=eval_config.per_device_batch_size,
            seed=args.eval_seed,
            long_eval=args.long_eval,
            max_windows_per_match=args.max_windows_per_match,
            no_repeat=args.no_repeat,
            manifest=manifest,
        )
        results |= {
            f"metrics/{k}": v
            for k, v in run_world_model_metrics(
                model,
                iter(metrics_loader),
                device,
                wm_metrics_config=eval_config,
                num_eval_batches=num_eval_batches,
                num_viz=args.viz if rank == 0 else 0,
                output_dir=output_dir,
                compile_models=compile_models,
            ).items()
        }

        if skip_speed:
            logger.info("Skipping the denoise-speed benchmark (--skip-speed).")
        else:
            try:
                speed_batch = _build_loader(
                    cfg,
                    model,
                    clip_len=_metrics_clip_len(model, eval_config, SPEED_BENCH_FRAMES),
                    batch_size=1,
                    seed=39,
                )
                batch, _ = next(iter(speed_batch))
                batch = batch.to(device)
                model.codec.preprocess_batch(batch)
                results |= {
                    f"metrics/{k}": v
                    for k, v in measure_denoise_speed(model, batch, eval_config.inference).items()
                }
            except Exception:
                logger.exception("Denoise-speed measurement failed; skipping it.")

    logger.info("%s", "=" * 60)
    logger.info("Offline eval results:")
    for k, v in results.items():
        logger.info("  %s: %.4f", k, v)


    if output_dir is not None and rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "metrics.json").write_text(json.dumps(results, indent=2, sort_keys=True))
        logger.info("Wrote %s", output_dir / "metrics.json")

    if is_distributed:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
