"""Train the latents->state readout probe (see :mod:`donk.eval.state_probe` for why it exists)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
import yaml
from einops import rearrange
from torch.nn.parallel import DistributedDataParallel

from donk.codec.codec_model import VideoCodec
from donk.data.training_loader import create_loader
from donk.eval.state_probe import StateProbe, ego_first, probe_losses
from donk.world_model import state_stream

logger = logging.getLogger("state_probe")


def _setup() -> tuple[int, int, torch.device]:
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
        torch.cuda.set_device(device)
    else:
        rank, world = 0, 1
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return rank, world, device


def _state_norm(path: str) -> dict[str, list[float]]:
    """Load the state standardisation statistics from the world-model config."""
    cfg = yaml.safe_load(Path(path).read_text())
    norm = cfg["model"]["architecture"]["config"]["state_norm"]
    return {k: [float(x) for x in v] for k, v in norm.items()}


@torch.no_grad()
def _encode(codec: VideoCodec, batch, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    codec.preprocess_batch(batch)
    with torch.autocast("cuda", torch.bfloat16, enabled=batch.video.is_cuda):
        _, enc = codec.encode(batch.video)
    z = enc.z.float()
    return rearrange((z - mean) / std, "b t c h w -> b t h w c")


def _targets(batch, metas, n_latents: int, td: int, fpl: int, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
    physics = batch.physics
    if physics is None:
        raise ValueError("the loader yielded no physics track; the probe cannot be trained without it")
    standardised = (physics.float() - mean) / std
    y = state_stream.latent_state_targets(standardised, n_latents, td, fpl)


    ego = torch.tensor([m.perspective for m in metas], device=y.device)
    return ego_first(y, ego, fpl)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--codec", required=True)
    ap.add_argument("--train-index", required=True)
    ap.add_argument("--test-index", required=True)
    ap.add_argument("--shard-root", default=None)
    ap.add_argument("--state-norm-config", required=True, help="shared-state world model config (for state_norm)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--clip-len", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--num-workers", type=int, default=6)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-batches", type=int, default=20)
    ap.add_argument("--plateau-patience", type=int, default=5,
                    help="stop after this many evals without a --plateau-tol improvement (0 = never)")
    ap.add_argument("--plateau-tol", type=float, default=0.005, help="relative improvement that counts")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    rank, world, device = _setup()
    out = Path(args.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)

    codec = VideoCodec.load_from_checkpoint(args.codec, device=device).to(device).eval()
    for p in codec.parameters():
        p.requires_grad_(False)
    info = getattr(codec, "info_from_checkpoint", {}) or {}
    if "latent_mean_std" not in info:
        raise ValueError("codec checkpoint carries no latent_mean_std; the probe must see the same "
                         "normalised latents the world model does")
    lm, ls = (torch.as_tensor(x, dtype=torch.float32, device=device).reshape(-1) for x in info["latent_mean_std"])
    lm, ls = lm.reshape(1, 1, -1, 1, 1), ls.reshape(1, 1, -1, 1, 1)

    norm = _state_norm(args.state_norm_config)
    s_mean, s_std = state_stream.state_norm_tensors(norm)
    s_mean, s_std = s_mean.to(device), s_std.to(device)

    td = codec.temporal_downsampling
    fpl = td
    n_latents = args.clip_len // td
    video = codec.config.encoder.video
    grid = (video.height // codec.spatial_downsampling, video.width // codec.spatial_downsampling)
    probe = StateProbe(codec.latent_dim, fpl, width=args.width, depth=args.depth, grid=grid).to(device)
    if rank == 0:
        logger.info("probe over %dx%d latent grid, %d channels, fpl=%d, %.2fM params",
                    *grid, codec.latent_dim, fpl, sum(p.numel() for p in probe.parameters()) / 1e6)
    model = DistributedDataParallel(probe, device_ids=[device.index]) if world > 1 else probe
    opt = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.99))

    def loader(index: str, seed: int, shuffle: bool):
        return create_loader(
            index, clip_len=args.clip_len, target_fps=20, batch_size=args.batch_size,
            num_workers=args.num_workers, shuffle=shuffle, infinite=True, seed=seed,
            exclude_replays=True, shard_root=args.shard_root, mp_context="spawn",
        )

    train_it = iter(loader(args.train_index, 2025, True))
    test_it = iter(loader(args.test_index, 7, False))

    @torch.no_grad()
    def evaluate() -> dict[str, float]:
        probe.eval()
        acc: dict[str, float] = {}
        for _ in range(args.eval_batches):
            batch, metas = next(test_it)
            batch = batch.to(device)
            z = _encode(codec, batch, lm, ls)
            y = _targets(batch, metas, n_latents, td, fpl, s_mean, s_std)
            stats = probe_losses(probe(z[:, :n_latents]), y, s_std, fpl)
            for k, v in stats.items():
                acc[k] = acc.get(k, 0.0) + float(v) / args.eval_batches
        probe.train()
        if world > 1:
            t = torch.tensor([acc[k] for k in sorted(acc)], device=device)
            dist.all_reduce(t, op=dist.ReduceOp.AVG)
            acc = dict(zip(sorted(acc), t.tolist()))
        return acc

    t0 = time.time()
    best, stale = float("inf"), 0
    for step in range(args.steps + 1):
        batch, metas = next(train_it)
        batch = batch.to(device)
        z = _encode(codec, batch, lm, ls)
        y = _targets(batch, metas, n_latents, td, fpl, s_mean, s_std)
        stats = probe_losses(model(z[:, :n_latents]), y, s_std, fpl)
        opt.zero_grad(set_to_none=True)
        stats["loss"].backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        opt.step()

        if rank == 0 and step % args.log_every == 0:
            logger.info(
                "Step %d: loss %.4f ball %.1f uu ego %.1f uu others %.1f uu (%.2f s/step)",
                step, float(stats["loss"]), float(stats["pos_err_uu/ball"]),
                float(stats["pos_err_uu/ego"]), float(stats["pos_err_uu/others_matched"]),
                (time.time() - t0) / max(step, 1),
            )
        if step % args.eval_every == 0 and step > 0:
            res = evaluate()
            improved = res["loss"] < best * (1 - args.plateau_tol)
            stale = 0 if improved else stale + 1
            best = min(best, res["loss"])
            if rank == 0:
                logger.info("Eval @%d: %s%s", step, {k: round(v, 4) for k, v in res.items()},
                            "" if improved else f"  (no improvement, {stale}/{args.plateau_patience})")
                (out / f"eval_{step}.json").write_text(json.dumps(res, indent=2))
                payload = {"model": probe.state_dict(), "step": step, "args": vars(args), "eval": res}
                torch.save(payload, out / "probe.pth.tmp")
                os.replace(out / "probe.pth.tmp", out / "probe.pth")
                if improved:
                    torch.save(payload, out / "probe_best.pth.tmp")
                    os.replace(out / "probe_best.pth.tmp", out / "probe_best.pth")
            if args.plateau_patience and stale >= args.plateau_patience:
                if rank == 0:
                    logger.info("Plateau: %d evals without a %.1f%% improvement; stopping at step %d",
                                stale, 100 * args.plateau_tol, step)
                break
    if rank == 0:
        logger.info("Done training")
    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
