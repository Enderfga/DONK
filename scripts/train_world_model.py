"""Train the latent world model (frozen codec + action-conditioned diffusion transformer)."""

from __future__ import annotations

import contextlib
import logging
import os
import random
import time
from collections import defaultdict
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import hydra
import torch
import torch.distributed as dist
import tqdm
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf
from rich.logging import RichHandler
from torch.nn.parallel import DistributedDataParallel

from donk.data.training_loader import ClipMeta, create_loader
from donk.training.checkpoint_manager import CheckpointManager
from donk.training.checkpoints import resolve_checkpoint
from donk.training.distributed import average_gradients_, get_distributed_settings, set_up_distributed
from donk.training.lr_schedule import WarmupConstantCosineDecayLR
from donk.training.metrics.distributed_metric import DistributedMetric
from donk.training.metrics.world_model_metrics import (
    WorldModelMetrics,
    WorldModelMetricsConfig,
    build_frechet_curve_plots,
)
from donk.training.tracker import TrainingTracker, display_execution_time, periodic_event
from donk.training.visualization import (
    VideoForWandb,
    draw_text_on_first_frame,
    videos_for_wandb,
)
from donk.world_model.latent_world_model import InferenceOutputs, LatentWorldModel

logging.basicConfig(format="%(message)s", datefmt="[%X]", handlers=[RichHandler()])

logger = logging.getLogger(__name__)


def _autocast(device: int | str | torch.device):
    """bfloat16 autocast on CUDA, a no-op elsewhere (so the trainer runs on CPU too)."""
    if torch.cuda.is_available():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _accumulate_micro_batches(model, batch, next_batch, n_micro: int, train_step: int, device, on_micro_done):
    """Forward and backward ``n_micro`` micro-batches into ONE gradient."""
    sync_free = model.no_sync if isinstance(model, DistributedDataParallel) else contextlib.nullcontext
    for _ in range(n_micro - 1):
        with sync_free():
            with _autocast(device):
                losses = model(batch, train_step=train_step)
            (losses["loss_total"] / n_micro).backward()
        on_micro_done(batch, losses)
        del losses
        batch = next_batch()
    with _autocast(device):
        losses = model(batch, train_step=train_step)
    (losses["loss_total"] / n_micro).backward()
    return batch, losses


def _frame_size(cfg: DictConfig) -> tuple[int, int] | None:
    fs = cfg.dataset.get("frame_size")
    return tuple(fs) if fs is not None else None  # type: ignore[return-value]



def _metrics_clip_len(model: LatentWorldModel, config: WorldModelMetricsConfig) -> int:
    """Clip length for rollout metrics, using the codec's own frame-to-latent contract."""
    stride = config.eval_temporal_downsampling
    if stride is None or stride == model.temporal_downsampling:
        clip_len = model.latents_to_frames(model.n_context_latents + config.num_unrolled_frames)
    else:
        clip_len = model.config.n_context_frames + config.num_unrolled_frames * stride
    model.frames_to_latents(clip_len)
    return clip_len


def _compile_blocks(m: LatentWorldModel) -> None:
    """Per-transformer-block compile. Stage-2 applies it to all THREE resident models."""
    for blk in m.world_model.transformer_blocks:
        blk.compile()


def _park_codec(model) -> None:
    """Move a model's codec to the CPU (see the opd set-up for why)."""
    inner = getattr(model, "single_world_model", model)
    if getattr(inner, "codec", None) is not None:
        inner.codec.to("cpu")
        torch.cuda.empty_cache()


def _plain_diffusion_architecture(arch):
    """A copy of a model architecture config with every few-step objective switched off."""
    import copy

    from omegaconf import DictConfig, open_dict

    out = copy.deepcopy(arch)

    def walk(node):
        if isinstance(node, DictConfig):
            with open_dict(node):
                for k in list(node.keys()):
                    if k == "anyflow_enabled":
                        node[k] = False
                    else:
                        walk(node[k])

    walk(out)
    return out


@hydra.main(version_base=None, config_path="../configs", config_name="train_world_model")
def train(cfg: DictConfig) -> None:
    distributed_settings = set_up_distributed()
    is_main_process = distributed_settings.is_main_process
    device = distributed_settings.device

    torch.manual_seed(cfg.run.seed + distributed_settings.rank)
    logging.getLogger().setLevel(logging.INFO if is_main_process else logging.ERROR)

    logger.info("[magenta]" + "=" * 60 + "[/magenta]")
    logger.info("[magenta]Training configuration:[/magenta]")
    logger.info(OmegaConf.to_yaml(cfg))

    if is_main_process:
        _init_wandb(cfg)

    raw_model: LatentWorldModel = instantiate(cfg.model.architecture)
    raw_model.train().to(device)
    is_distributed = dist.is_available() and dist.is_initialized()


    ddp_wrap = not (cfg.get("opd") and cfg.opd.get("enabled") and cfg.opd.get("ddp_wrap", True) is False)


    model = (
        DistributedDataParallel(raw_model, device_ids=[device], gradient_as_bucket_view=True)
        if is_distributed and ddp_wrap
        else raw_model
    )

    if cfg.run.get("compile") == "blocks":


        _compile_blocks(raw_model)
    elif cfg.run.get("compile"):


        raw_model.codec.encode = torch.compile(raw_model.codec.encode)
        raw_model.world_model.compile()
        raw_model.decode_to_video = torch.compile(raw_model.decode_to_video)

    if is_main_process:
        n_codec_params = sum(p.numel() for p in raw_model.codec.parameters())
        n_total_params = sum(p.numel() for p in raw_model.parameters())
        logger.info(
            f"Initialized latent world model with {(n_total_params - n_codec_params) / 1e6:.2f}M "
            f"parameters (+{n_codec_params / 1e6:.2f}M in the frozen codec)."
        )

    wm_metrics_config: WorldModelMetricsConfig = instantiate(cfg.world_model_metrics)
    train_loader, val_loader, metrics_loader = _create_dataloaders(cfg, wm_metrics_config, raw_model)


    optim_kwargs = {**cfg.optim.optimizer, "lr": torch.tensor(cfg.optim.optimizer.lr)}
    use_zero = bool(cfg.optim.get("zero_optimizer")) and is_distributed
    optimizer_checkpoint_component = None
    if use_zero:


        from torch.distributed.optim import ZeroRedundancyOptimizer


        zero_params = (
            raw_model.optimizer_param_groups(float(cfg.optim.optimizer.lr))
            if hasattr(raw_model, "optimizer_param_groups")
            else [p for p in model.parameters() if p.requires_grad]
        )
        optimizer = ZeroRedundancyOptimizer(
            zero_params,
            optimizer_class=torch.optim.AdamW,


            **{**optim_kwargs, "lr": float(cfg.optim.optimizer.lr)},
        )
        optimizer_checkpoint_component = _ZeroOptimizerCheckpointShim(optimizer, model)
    else:
        optimizer = torch.optim.AdamW(
            raw_model.optimizer_param_groups(float(cfg.optim.optimizer.lr))
            if hasattr(raw_model, "optimizer_param_groups")
            else model.parameters(),
            **optim_kwargs,
        )
    lr_scheduler = WarmupConstantCosineDecayLR(optimizer, **cfg.optim.scheduler)

    @torch.compile(disable=not cfg.run.get("compile"))
    def optimizer_step() -> None:
        optimizer.step()
        lr_scheduler.step()

    training_tracker = TrainingTracker(
        world_size=distributed_settings.world_size, device=device, total_steps=int(cfg.run.steps)
    )
    checkpoint_manager = CheckpointManager(
        raw_model,
        checkpoint_dir=cfg.run.output_dir,
        save_every=cfg.run.checkpoint_every,
        keep_recent=cfg.run.checkpoint_keep_recent,
        keep_permanent_every=cfg.run.checkpoint_keep_permanent_every,
        total_steps=int(cfg.run.steps),
        model_ema_decay=cfg.optim.model_ema_decay,
        model_ema_offload=bool(cfg.optim.get("model_ema_offload", False)),
        model_ema_every=int(cfg.optim.get("model_ema_every", 1)),
    )
    checkpoint_manager.register(
        {"optimizer": optimizer_checkpoint_component or optimizer, "lr_scheduler": lr_scheduler}
    )

    if optimizer_checkpoint_component is not None:


        resume_source = cfg.run.get("continue_from") or checkpoint_manager.latest_checkpoint
        if resume_source:


            source = Path(resume_source)
            optimizer_checkpoint_component.load_dir = source.parent if source.suffix == ".pth" else source
    start_step = _resume(cfg, checkpoint_manager)
    if cfg.run.get("reset_flow_map_head"):


        _reset_flow_map_head(raw_model, optimizer)


    opd = None
    opd_optimizer = None
    opd_optimizer_component = None
    if cfg.get("opd") and cfg.opd.get("enabled"):
        from donk.training.opd import OnPolicyDMD, OpdConfig


        opd_raw = OmegaConf.to_container(cfg.opd, resolve=True)
        opd_config = OpdConfig(**{k: v for k, v in opd_raw.items() if k in OpdConfig.model_fields})


        teacher_src = cfg.opd.get("teacher_checkpoint") or cfg.run.get("finetune_from")
        if not teacher_src:
            raise ValueError(
                "opd needs opd.teacher_checkpoint (or run.finetune_from) -- the real score must "
                "come from the Stage-1 checkpoint, never from the student."
            )


        teacher = instantiate(_plain_diffusion_architecture(cfg.model.architecture)).to(device)
        teacher_ckpt = resolve_checkpoint(teacher_src)
        if teacher_ckpt.suffix == ".safetensors":
            from safetensors.torch import load_file

            teacher_sd = load_file(str(teacher_ckpt), device="cpu")
        else:
            teacher_sd = torch.load(teacher_ckpt, map_location="cpu", weights_only=False)["state_dict"]

        prefixed = any(k.startswith("single_world_model.") for k in teacher_sd)
        teacher_keys = set(teacher_sd) if prefixed or not hasattr(teacher, "single_world_model") else {
            f"single_world_model.{k}" for k in teacher_sd
        }
        not_loaded = sorted(
            k for k in teacher.state_dict()
            if k not in teacher_keys and ".codec." not in f".{k}"
        )
        if not_loaded:
            raise ValueError(f"opd teacher: {len(not_loaded)} parameter(s) absent from {teacher_src}: {not_loaded[:5]}")
        teacher.load_state_dict(teacher_sd, strict=False)


        teacher.to(dtype=torch.bfloat16).eval().requires_grad_(False)


        _park_codec(teacher)
        if cfg.run.get("compile") == "blocks":
            _compile_blocks(teacher)


        if opd_config.fake_score_from_teacher:
            discriminator = instantiate(_plain_diffusion_architecture(cfg.model.architecture)).to(device)
            discriminator.load_state_dict(teacher_sd, strict=False)
        else:
            discriminator = instantiate(cfg.model.architecture).to(device)
            discriminator.load_state_dict(raw_model.state_dict())
        del teacher_sd
        discriminator.train()
        _park_codec(discriminator)

        DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(
            discriminator,
            [n for n, _ in discriminator.named_parameters() if ".codec." in f".{n}"]
            + [n for n, _ in discriminator.named_buffers() if ".codec." in f".{n}"],
        )

        _disc_inner = getattr(discriminator, "single_world_model", discriminator)
        _student_inner = getattr(raw_model, "single_world_model", raw_model)

        assert _disc_inner.config is not _student_inner.config
        if getattr(_disc_inner.config, "anyflow_enabled", False):
            _disc_inner.config.anyflow_diffusion_ratio = 1.0
            _disc_inner.config.anyflow_consistency_ratio = 0.0

        if cfg.run.get("compile") == "blocks":
            _compile_blocks(discriminator)

        ddp_discriminator = (
            DistributedDataParallel(discriminator, device_ids=[device], gradient_as_bucket_view=True)
            if is_distributed and ddp_wrap
            else discriminator
        )

        disc_lr = float(cfg.opd.get("discriminator_lr") or cfg.optim.optimizer.lr)
        disc_params = [p for p in discriminator.parameters() if p.requires_grad]
        if use_zero:
            from torch.distributed.optim import ZeroRedundancyOptimizer

            opd_optimizer = ZeroRedundancyOptimizer(
                disc_params, optimizer_class=torch.optim.AdamW, **{**optim_kwargs, "lr": disc_lr}
            )


            opd_optimizer_component = _ZeroOptimizerCheckpointShim(
                opd_optimizer, discriminator, prefix="opd_"
            )
        else:
            opd_optimizer = torch.optim.AdamW(disc_params, **{**optim_kwargs, "lr": disc_lr})


        checkpoint_manager.register(
            {
                "opd_discriminator": discriminator,
                "opd_optimizer": opd_optimizer_component or opd_optimizer,
            }
        )


        if start_step > 0:
            resume_src = cfg.run.get("continue_from") or checkpoint_manager.latest_checkpoint
            state_file = resolve_checkpoint(resume_src).parent / "training_state.pth"
            opd_state = torch.load(state_file, map_location="cpu", weights_only=False)
            if opd_optimizer_component is not None:
                opd_optimizer_component.load_dir = state_file.parent
            for name, comp in (
                ("opd_discriminator", discriminator),
                ("opd_optimizer", opd_optimizer_component or opd_optimizer),
            ):
                if name in opd_state:
                    comp.load_state_dict(opd_state[name])
                    logger.info("opd: restored %s from %s", name, state_file)
                else:
                    logger.warning(
                        "opd: %r missing from %s -- the fake score restarts from the student. "
                        "Expected only when turning opd on mid-run.", name, state_file
                    )

        readout = None
        if opd_config.readout_weight > 0:
            if not opd_config.readout_probe:
                raise ValueError("opd.readout_weight > 0 needs opd.readout_probe (probe_best.pth)")
            from donk.eval.state_probe import load_state_probe

            _swm = getattr(raw_model, "single_world_model", raw_model)
            readout = load_state_probe(
                opd_config.readout_probe, _swm.latent_dim, _swm.world_model.latent_width, device
            )
        if is_distributed and not ddp_wrap:


            for m in (raw_model, discriminator):
                for t in list(m.parameters()) + list(m.buffers()):
                    if t.is_cuda:
                        dist.broadcast(t.data, src=0)
        opd = OnPolicyDMD(model, ddp_discriminator, teacher, opd_config, readout=readout)
        if is_main_process:
            logger.info("[magenta]opd enabled[/magenta]: %s", opd_config.model_dump())
            if torch.cuda.is_available():


                logger.info(
                    "opd resident memory: allocated %.1f GB / reserved %.1f GB",
                    torch.cuda.memory_allocated() / 2**30,
                    torch.cuda.memory_reserved() / 2**30,
                )


    wm_metrics: WorldModelMetrics | None = None
    wm_metrics_disabled = False


    iter_train_loader = iter(train_loader)
    with display_execution_time("Warming up dataloader", print_output=is_main_process):
        next(iter_train_loader)


    grad_accum = int(cfg.run.get("grad_accum_steps") or 1)
    if grad_accum < 1 or (grad_accum > 1 and opd is not None):
        raise ValueError(f"run.grad_accum_steps={grad_accum}: must be >= 1, and 1 under stage-2 (opd)")
    if grad_accum > 1 and is_main_process:
        logger.info(
            f"Gradient accumulation: {grad_accum} micro-batches per step, global batch "
            f"{grad_accum * distributed_settings.world_size * int(cfg.run.batch_size)}"
        )

    losses: dict[str, torch.Tensor] = {}
    iter_num = start_step - 1
    for iter_num in range(start_step, int(cfg.run.steps)):
        step_start_time = time.monotonic()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        batch, _ = next(iter_train_loader)
        batch = batch.to(device)


        optimizer.zero_grad(set_to_none=grad_accum == 1)
        grad_clip_norm = cfg.optim.get("max_grad_norm", 0)
        if opd is not None:


            opd_optimizer.zero_grad(set_to_none=True)
            z, action_slice = raw_model.encode_batch(batch)

            state = raw_model.training_state(batch, n_latents=z.shape[1]) if opd.use_state else None
            losses, generated = opd.generator_step(z, action_slice, train_step=iter_num, state=state)


            average_gradients_([p for p in model.parameters() if p.requires_grad and p.is_cuda])


            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=grad_clip_norm if grad_clip_norm else torch.inf
            )
            if torch.isfinite(grad_norm):
                optimizer_step()
                checkpoint_manager.model_ema.step()
            elif is_main_process:
                logger.warning(f"Step {iter_num}: non-finite grad norm; skipping the optimizer update.")
            optimizer.zero_grad(set_to_none=True)


            disc_grad_norm = torch.zeros((), device=device)
            for _ in range(opd.config.discriminator_every):
                opd_optimizer.zero_grad(set_to_none=True)
                losses.update(
                    opd.discriminator_step(
                        generated, z, action_slice, train_step=iter_num,
                        s_gen=opd.last_generated_state, s_ctx=state,
                    )
                )
                average_gradients_([p for p in opd.discriminator.parameters() if p.requires_grad and p.is_cuda])


                disc_grad_norm = torch.nn.utils.clip_grad_norm_(
                    opd.discriminator.parameters(),
                    max_norm=grad_clip_norm if grad_clip_norm else torch.inf,
                )
                if torch.isfinite(disc_grad_norm):
                    opd_optimizer.step()
                elif is_main_process:
                    logger.warning(f"Step {iter_num}: non-finite discriminator grad norm; skipping it.")
            losses["disc_grad_norm"] = disc_grad_norm.detach()
        elif grad_accum > 1:
            def _next_micro_batch():
                b, _ = next(iter_train_loader)
                b = b.to(device)
                return b

            batch, losses = _accumulate_micro_batches(
                model, batch, _next_micro_batch, grad_accum, iter_num, device, training_tracker.on_batch_processed
            )
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=grad_clip_norm if grad_clip_norm else torch.inf
            )
            if torch.isfinite(grad_norm):
                optimizer_step()
                checkpoint_manager.model_ema.step()
            elif is_main_process:
                logger.warning(f"Step {iter_num}: non-finite grad norm; skipping the optimizer update.")
        else:
            with _autocast(device):
                losses = model(batch, train_step=iter_num)

            losses["loss_total"].backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=grad_clip_norm if grad_clip_norm else torch.inf
            )
            if torch.isfinite(grad_norm):
                optimizer_step()
                checkpoint_manager.model_ema.step()
            elif is_main_process:
                logger.warning(f"Step {iter_num}: non-finite grad norm; skipping the optimizer update.")
        losses["grad_norm"] = grad_norm.detach()
        if torch.cuda.is_available():


            losses["mem_peak_gb"] = torch.tensor(
                torch.cuda.max_memory_allocated() / 2**30, device=device
            )
            losses["mem_reserved_gb"] = torch.tensor(
                torch.cuda.max_memory_reserved() / 2**30, device=device
            )

        training_tracker.on_batch_processed(batch, losses)

        early_logging_steps = 10
        if periodic_event(iter_num, cfg.run.log_every, cfg.run.steps) or iter_num < early_logging_steps:

            stats = training_tracker.get_stats(step=iter_num)
            stats["train/learning_rate"] = optimizer.param_groups[0]["lr"]
            if cfg.optim.max_grad_norm:
                stats["train/grad_norm"] = grad_norm.item()
            if is_main_process:
                stats["System/step_ms"] = (time.monotonic() - step_start_time) * 1000
                detail = " ".join(
                    f"{key.split('/', 1)[1]}={stats[key]:.4f}"
                    for key in (
                        "train/loss_diffusion",
                        "train/loss_state",
                        "train/loss_flowmap",
                        "train/loss_dmd",
                        "train/loss_dmd_state",
                        "train/loss_traj_align",
                        "train/loss_readout",
                        "train/cotrain_loss_state",
                        "train/disc_loss_total",
                        "train/disc_loss_diffusion",
                        "train/disc_loss_state",
                        "train/cotrain_loss_diffusion",
                        "train/cotrain_loss_flowmap",
                        "train/grad_norm",
                        "train/rollout_depth",
                        "train/rollout_jump",
                        "train/mem_peak_gb",
                        "System/step_ms",
                    )
                    if key in stats
                )
                logger.info(f"Step {iter_num}: total loss {stats['train/loss_total']:.4f} {detail}")
                _wandb_log(stats, step=iter_num)

        if periodic_event(
            iter_num, cfg.validation.val_every, cfg.run.steps, include_0=cfg.validation.val_first
        ):
            with checkpoint_manager.model_ema.average_parameters():

                run_validation(cfg, device, raw_model, iter(val_loader), iter_num)

        if periodic_event(iter_num, cfg.run.checkpoint_every, cfg.run.steps, include_0=False):
            if is_main_process:
                checkpoint_manager.maybe_save_checkpoint(iter_num, extra_data=_extra_data(iter_num, losses))
            if is_distributed:
                dist.barrier()
            if use_zero:


                ckpt_dir = Path(cfg.run.output_dir) / f"checkpoint-{iter_num}"
                if os.environ.get("DONK_NODE_LOCAL_CKPT") == "1":


                    ckpt_dir.mkdir(parents=True, exist_ok=True)
                if ckpt_dir.is_dir():
                    optimizer_checkpoint_component.save_shard(ckpt_dir)
                    if opd_optimizer_component is not None:
                        opd_optimizer_component.save_shard(ckpt_dir)
                if is_distributed:
                    dist.barrier()

        if not wm_metrics_disabled and periodic_event(
            iter_num, cfg.validation.downstream_val_every, cfg.run.steps, include_0=False
        ):
            if wm_metrics is None:
                try:
                    wm_metrics = WorldModelMetrics(wm_metrics_config, iter(metrics_loader), device)
                except Exception as exc:
                    logger.warning(
                        "World-model metrics unavailable (%s: %s); skipping the downstream eval for "
                        "the rest of training. Install `donk[eval]` and make the DINO/"
                        "Inception weights reachable to enable it.",
                        type(exc).__name__,
                        exc,
                    )
                    wm_metrics_disabled = True
            if wm_metrics is not None:
                with checkpoint_manager.model_ema.average_parameters():
                    run_world_model_metrics(cfg, wm_metrics, metrics_loader, raw_model, iter_num)

        if is_distributed:
            dist.barrier()

    if is_main_process and iter_num >= start_step:
        checkpoint_manager.maybe_save_checkpoint(
            iter_num, extra_data=_extra_data(iter_num, losses), final=True
        )
    if use_zero and iter_num >= start_step:
        if is_distributed:
            dist.barrier()
        final_dir = Path(cfg.run.output_dir) / f"checkpoint-{iter_num}"
        if os.environ.get("DONK_NODE_LOCAL_CKPT") == "1":
            final_dir.mkdir(parents=True, exist_ok=True)
        if final_dir.is_dir():
            optimizer_checkpoint_component.save_shard(final_dir)
            if opd_optimizer_component is not None:
                opd_optimizer_component.save_shard(final_dir)
    logger.info("Done training")
    if is_distributed:
        dist.destroy_process_group()


def run_validation(
    cfg: DictConfig,
    device: torch.device | int | str,
    model: LatentWorldModel,
    iter_val_loader: Iterator[tuple],
    iter_num: int,
) -> None:
    """Average the world-model forward loss over a fixed validation subsample. Runs on all ranks."""
    t1 = time.time()
    distributed_settings = get_distributed_settings()
    is_distributed = dist.is_available() and dist.is_initialized()
    model.eval()
    world_size = distributed_settings.world_size
    val_batch_size = cfg.validation.batch_size or cfg.run.batch_size
    n_batches = cfg.validation.val_n_samples // (val_batch_size * world_size)

    metric_trackers: dict[str, DistributedMetric] = defaultdict(lambda: DistributedMetric(device=device))
    for _ in tqdm.trange(
        max(1, n_batches), disable=not distributed_settings.is_main_process, desc="Running validation"
    ):
        batch, _ = next(iter_val_loader)
        batch = batch.to(device)
        with torch.no_grad(), _autocast(device):
            for k, v in model(batch).items():
                metric_trackers[k].update(v)

    metrics = {k: tracker.compute_and_reset().item() for k, tracker in metric_trackers.items()}
    if distributed_settings.is_main_process:
        logger.info(f"Validation took {time.time() - t1:.2f}s")
        logger.info(
            f"Validation at step {iter_num}: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        )
        _wandb_log({f"test/{k}": v for k, v in metrics.items()}, step=iter_num)

    model.train()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if is_distributed:
        dist.barrier()


def run_world_model_metrics(
    cfg: DictConfig,
    wm_metrics: WorldModelMetrics,
    metrics_loader,
    model: LatentWorldModel,
    iter_num: int,
) -> None:
    """Unroll the world model on a held-out subsample, log metrics + rollout viz. Runs on all ranks."""
    distributed_settings = get_distributed_settings()
    is_main_process = distributed_settings.is_main_process
    is_distributed = dist.is_available() and dist.is_initialized()
    config = wm_metrics.config

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model.eval()

    num_eval_batches = max(
        1, config.num_samples // (config.per_device_batch_size * distributed_settings.world_size)
    )
    logger.info(f"Running world model metrics at step {iter_num} for {num_eval_batches} batches")


    wm_metrics.iter_dataloader = iter(metrics_loader)


    viz_batch_indices: set[int] = set()
    if is_main_process:
        viz_batch_indices = set(
            random.sample(range(num_eval_batches), min(config.num_viz_samples, num_eval_batches))
        )
    viz_samples: list[dict] = []

    t_start = time.time()
    for batch_idx in tqdm.trange(
        num_eval_batches, disable=not is_main_process, desc="Evaluating world model metrics"
    ):
        inference_outputs, metadata = wm_metrics.process_batch(model)
        if batch_idx in viz_batch_indices:
            viz_samples.append(_render_viz_sample(model, inference_outputs, metadata))
        if is_distributed:
            dist.barrier()

    if is_main_process and viz_samples:
        _log_viz_videos(viz_samples, fps=model.config.video.fps, iter_num=iter_num)

    metric_values, frechet_curves = wm_metrics.compute()

    if is_main_process:
        for k, v in metric_values.items():
            logger.info(f"  {k}: {float(v):.4f}")
        viz_plots = build_frechet_curve_plots(frechet_curves, config.fdd_slice_frames)
        _wandb_log(
            {f"metrics/{k}": float(v) for k, v in metric_values.items()}
            | viz_plots
            | {"metrics/time_min": (time.time() - t_start) / 60},
            step=iter_num,
        )

    model.train()
    if is_distributed:
        dist.barrier()


def _render_viz_sample(
    model: LatentWorldModel, inference_outputs: InferenceOutputs, metadata: list[ClipMeta]
) -> dict:
    """Render one already-generated rollout into a CPU viz tensor (rank 0, metrics loop)."""
    n_players = getattr(model, "n_players", 1)
    captions = [f"{m.match_id}:{m.perspective}" for m in metadata]
    grouped = [" + ".join(captions[i : i + n_players]) for i in range(0, len(captions), n_players)]

    viz_video = model.visualize(inference_outputs)["viz_video"]
    viz_video = draw_text_on_first_frame(viz_video, grouped)
    return {"viz_video": viz_video.cpu(), "captions": captions}


def _log_viz_videos(viz_samples: list[dict], fps: float, iter_num: int) -> None:
    """Concatenate per-sample rollout viz tensors and log them to W&B. Rank 0 only."""
    caption = ", ".join(cid for s in viz_samples for cid in s["captions"])
    video = torch.cat([s["viz_video"] for s in viz_samples], dim=0)
    with videos_for_wandb(
        {"videos/viz_video": VideoForWandb(video=video, caption=caption)}, fps=fps
    ) as wandb_videos:
        _wandb_log(dict(wandb_videos), step=iter_num)


def _create_dataloaders(cfg: DictConfig, wm_metrics_config: WorldModelMetricsConfig, model: LatentWorldModel):
    """Build the (train, val, metrics) dataloaders. The val/metrics loaders use fixed seeds so the"""
    if cfg.dataset.get("kind") == "opencs2":
        from donk.data.opencs2_loader import create_opencs2_loader


        n_players = int(getattr(model, "n_players", 1))

        if wm_metrics_config.n_context_frames is not None:
            model.set_inference_context(wm_metrics_config.n_context_frames)
        metrics_clip_len = _metrics_clip_len(model, wm_metrics_config)


        cs_common = dict(
            action_config=model.config.actions,
            frame_size=_frame_size(cfg),
            num_workers=cfg.dataloader.num_workers,

            world_state_prefix=cfg.dataset.get("world_state_prefix"),
            clip_fps=int(cfg.dataset.get("target_fps", 30)),
            n_players=n_players,
        )
        train_loader = create_opencs2_loader(
            bucket=cfg.dataset.bucket, prefix=cfg.dataset.train_prefix,
            clip_len=model.config.video.timesteps,
            batch_size=cfg.run.batch_size, seed=cfg.run.seed, **cs_common,
        )
        val_loader = create_opencs2_loader(
            bucket=cfg.dataset.bucket, prefix=cfg.dataset.get("val_prefix", cfg.dataset.train_prefix),
            clip_len=model.config.video.timesteps,
            batch_size=cfg.validation.batch_size or cfg.run.batch_size, seed=37, **cs_common,
        )
        metrics_loader = create_opencs2_loader(
            bucket=cfg.dataset.bucket, prefix=cfg.dataset.get("val_prefix", cfg.dataset.train_prefix),
            clip_len=metrics_clip_len,
            batch_size=wm_metrics_config.per_device_batch_size, seed=38, **cs_common,
        )
        return train_loader, val_loader, metrics_loader

    n_players = getattr(model, "n_players", 1)
    dataset_n_players = cfg.dataset.get("n_players", 1)
    if dataset_n_players != n_players:
        raise ValueError(
            f"dataset n_players ({dataset_n_players}) != model n_players ({n_players}); the "
            "match-grouped dataset must provide exactly as many perspectives as the model expects."
        )


    if wm_metrics_config.n_context_frames is not None:
        model.set_inference_context(wm_metrics_config.n_context_frames)

    common = dict(
        target_fps=model.config.video.fps,


        action_fps=model.config.actions.target_fps,
        n_players=n_players,
        num_workers=cfg.dataloader.num_workers,
        shuffle_buffer_size=cfg.dataloader.shuffle_buffer_size,
        frame_size=_frame_size(cfg),
        valid_keys=list(model.config.actions.valid_keys),
        infinite=True,

        shard_root=cfg.dataset.get("shard_root", None),
        mp_context=cfg.dataloader.get("mp_context", None),
    )
    metrics_clip_len = _metrics_clip_len(model, wm_metrics_config)

    train_loader = create_loader(
        index_path=cfg.dataset.train_index,
        clip_len=model.config.video.timesteps,
        batch_size=cfg.run.batch_size,
        seed=cfg.run.seed,
        exclude_replays=cfg.dataset.exclude_replays,
        **common,
    )
    val_loader = create_loader(
        index_path=cfg.dataset.test_index,
        clip_len=model.config.video.timesteps,
        batch_size=cfg.validation.batch_size or cfg.run.batch_size,
        seed=37,
        exclude_replays=True,
        **common,
    )
    metrics_loader = create_loader(
        index_path=cfg.dataset.test_index,
        clip_len=metrics_clip_len,
        batch_size=wm_metrics_config.per_device_batch_size,
        seed=38,
        exclude_replays=True,
        **common,
    )
    return train_loader, val_loader, metrics_loader


class _ZeroOptimizerCheckpointShim:
    """Checkpoint adapter between the trainable-only ZeRO optimizer and the checkpoint files."""

    SHARDED_MARKER = "zero-sharded"

    def __init__(
        self, optimizer: torch.optim.Optimizer, model: torch.nn.Module, prefix: str = ""
    ) -> None:


        self.prefix = prefix
        self.optimizer = optimizer
        self.load_dir: Path | None = None
        trainable_full_positions = [i for i, p in enumerate(model.parameters()) if p.requires_grad]
        self._full_to_trainable = {full: idx for idx, full in enumerate(trainable_full_positions)}

    @staticmethod
    def _rank_world() -> tuple[int, int]:
        return dist.get_rank(), dist.get_world_size()

    def _shard_path(self, directory: Path, rank: int) -> Path:
        return Path(directory) / f"{self.prefix}optimizer_shard_{rank:05d}.pth"

    def save_shard(self, checkpoint_dir: Path) -> None:
        """Write this rank's local optimizer shard next to the checkpoint (no communication)."""
        rank, _ = self._rank_world()
        tmp = self._shard_path(checkpoint_dir, rank).with_suffix(".tmp")
        torch.save(self.optimizer.optim.state_dict(), tmp)
        tmp.rename(self._shard_path(checkpoint_dir, rank))

    def state_dict(self) -> dict:
        rank, world = self._rank_world()
        return {"format": self.SHARDED_MARKER, "world": world}

    def load_state_dict(self, state_dict: dict) -> None:
        if isinstance(state_dict, dict) and state_dict.get("format") == self.SHARDED_MARKER:
            rank, world = self._rank_world()
            if state_dict["world"] != world:
                raise ValueError(
                    f"sharded optimizer state was saved at world={state_dict['world']} but this "
                    f"run has world={world}; merge the shards offline before resuming"
                )
            assert self.load_dir is not None, "train() must set load_dir before resuming"
            path = self._shard_path(self.load_dir, rank)
            if not path.exists() and os.environ.get("DONK_FRESH_MISSING_OPT_SHARD") == "1":


                logger.warning(f"rank {rank}: no {path.name}; this rank's optimizer moments start fresh")
                return
            shard = torch.load(path, map_location="cpu", weights_only=False)
            shard = self._sanitize_groups(shard)
            self.optimizer.optim.load_state_dict(shard)
            return
        self._load_full_state(state_dict)

    def _load_full_state(self, state_dict: dict) -> None:
        state_dict = self._sanitize_groups(state_dict)
        groups = state_dict["param_groups"]
        n_saved = sum(len(g["params"]) for g in groups)
        if n_saved != len(self._full_to_trainable):
            if len(groups) != 1:
                raise ValueError("full->trainable optimizer translation expects one param group")
            dropped = [i for i in groups[0]["params"] if i not in self._full_to_trainable]
            leftover = set(state_dict["state"]) & set(dropped)
            if leftover:
                raise ValueError(
                    f"optimizer state exists for non-trainable params {sorted(leftover)[:5]}; "
                    "refusing to drop real state in the full->trainable translation"
                )
            state_dict = {
                **state_dict,
                "param_groups": [
                    {**groups[0], "params": sorted(self._full_to_trainable[i] for i in groups[0]["params"] if i in self._full_to_trainable)}
                ],
                "state": {self._full_to_trainable[k]: v for k, v in state_dict["state"].items()},
            }
        self.optimizer.load_state_dict(state_dict)

    @staticmethod
    def _sanitize_groups(state_dict: dict) -> dict:
        """Sanitize group hyperparams saved by earlier recipes: a tensor lr flips AdamW's"""
        return {
            **state_dict,
            "param_groups": [
                {
                    **g,
                    "lr": float(g["lr"]) if isinstance(g.get("lr"), torch.Tensor) else g.get("lr"),
                    "capturable": False,
                }
                for g in state_dict["param_groups"]
            ],
        }


def _extra_data(iter_num: int, losses: dict[str, torch.Tensor]) -> dict:
    extra_data = {k: v.item() for k, v in losses.items() if v.numel() == 1}
    extra_data["iter_num"] = iter_num
    return extra_data


def _init_wandb(cfg: DictConfig) -> None:
    import wandb

    timestamp = datetime.now().strftime("%y%m%d-%H%M")
    cfg.wandb.name = f"{cfg.wandb.name}-{timestamp}"
    if cfg.wandb.group is not None:
        cfg.wandb.group = f"{cfg.wandb.group}-{timestamp}"

    Path(cfg.run.output_dir).mkdir(parents=True, exist_ok=True)
    wandb.init(
        entity=cfg.wandb.entity,
        project=cfg.wandb.project,
        name=cfg.wandb.name,
        group=cfg.wandb.group,
        config=OmegaConf.to_container(cfg, resolve=True),
        dir=cfg.run.output_dir,
        mode=cfg.wandb.mode,
    )

    OmegaConf.save(cfg, Path(cfg.run.output_dir) / LatentWorldModel.CONFIG_FILENAME, resolve=True)


def _wandb_log(stats: dict, step: int) -> None:
    import wandb

    if wandb.run is not None:
        wandb.log(stats, step=step)


def _reset_flow_map_head(raw_model: LatentWorldModel, optimizer: torch.optim.Optimizer) -> None:
    """Re-neutralise the tau_delta head and drop its optimizer momentum, leaving everything else."""
    backbone = raw_model.world_model
    delta_embed = getattr(backbone, "delta_embed", None)
    if delta_embed is None:
        logger.warning("reset_flow_map_head requested but the model has no tau_delta head; skipping")
        return

    linear = delta_embed.timestep_embedder.linear_2
    torch.nn.init.zeros_(linear.weight)
    torch.nn.init.zeros_(linear.bias)
    dropped = 0
    for p in delta_embed.parameters():
        if p in optimizer.state:
            optimizer.state.pop(p)
            dropped += 1
    logger.info(
        "Reset the flow-map head: zeroed the tau_delta embedder's output layer and dropped "
        f"optimizer state for {dropped} of its parameter tensors. The diffusion pathway is untouched."
    )


def _resume(cfg: DictConfig, checkpoint_manager: CheckpointManager) -> int:
    """Resume from continue_from / finetune_from / an auto-discovered checkpoint, else start at 0."""
    continue_from = cfg.run.get("continue_from")
    finetune_from = cfg.run.get("finetune_from")
    if continue_from and finetune_from:
        raise ValueError("Set at most one of run.continue_from and run.finetune_from")

    if continue_from:
        return checkpoint_manager.continue_from(continue_from)
    if finetune_from:
        checkpoint_manager.finetune_from(finetune_from)
        return 0
    if checkpoint_manager.latest_checkpoint is not None:
        logger.info(f"Auto-resuming from existing checkpoint in {cfg.run.output_dir}")
        return checkpoint_manager.continue_from(checkpoint_manager.latest_checkpoint)
    return 0


if __name__ == "__main__":
    train()
