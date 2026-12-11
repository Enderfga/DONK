"""Train the action detector that the action-recoverability ratio is measured with."""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from donk.codec.dino import DinoModel
from donk.data.training_loader import create_loader
from donk.eval.action_probe import WINDOW, ActionProbe, mean_ap, probe_input, window_targets

logger = logging.getLogger("action_probe")


def _setup() -> tuple[int, int, torch.device]:
    if "RANK" in os.environ:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")
        torch.cuda.set_device(device)
        return rank, world, device
    return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _windows(video: torch.Tensor, keys: torch.Tensor, gen: torch.Generator, n: int, window: int = WINDOW):
    """Draw `n` random `window`-frame windows per clip: (b*n, window, C, H, W), (b*n, n_keys)."""
    b, t = video.shape[:2]
    if t < window:
        raise ValueError(f"clip of {t} frames is shorter than the {window}-frame decision window")
    starts = torch.randint(0, t - window + 1, (b, n), generator=gen)
    vid = torch.stack([video[i, s : s + window] for i in range(b) for s in starts[i].tolist()])
    lab = torch.cat([window_targets(keys[i : i + 1], int(s), window) for i in range(b) for s in starts[i].tolist()])
    return vid, lab


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-index", required=True)
    ap.add_argument("--test-index", required=True)
    ap.add_argument("--shard-root", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=2, help="clips per step (windows = this x --windows)")
    ap.add_argument("--windows", type=int, default=4, help="random windows drawn per clip")
    ap.add_argument("--clip-len", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-batches", type=int, default=40)
    ap.add_argument("--plateau-patience", type=int, default=6)
    ap.add_argument("--plateau-tol", type=float, default=0.005)


    ap.add_argument("--dataset", choices=["rl", "opencs2"], default="rl")
    ap.add_argument("--wm-config", default=None, help="opencs2: a CS2 run's world_model_config.yaml")
    ap.add_argument("--window", type=int, default=WINDOW, help="frames per decision (0.4 s)")
    ap.add_argument("--input-hw", default=None, help="H,W the probe reads frames at (CS2: 288,512)")


    ap.add_argument("--target", choices=["keys", "weapon"], default="keys")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    rank, world, device = _setup()
    input_hw = tuple(int(x) for x in args.input_hw.split(",")) if args.input_hw else None
    out = Path(args.out)
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)


    dino = DinoModel(dino_model="dinov3_vitb16", last_layer_only=True, compile=False).to(device).eval()
    for p in dino.parameters():
        p.requires_grad_(False)

    if args.dataset == "opencs2":
        from omegaconf import OmegaConf

        from donk.data.opencs2_loader import create_opencs2_loader
        from donk.world_model.actions_config import ActionConfig

        wcfg = OmegaConf.load(args.wm_config).dataset
        acfg = ActionConfig(**OmegaConf.to_container(wcfg.actions, resolve=True))

        def loader(index: str, seed: int, shuffle: bool):
            return create_opencs2_loader(
                bucket=wcfg.bucket, prefix=index, action_config=acfg, clip_len=args.clip_len,
                frame_size=tuple(wcfg.frame_size), batch_size=args.batch_size,
                num_workers=args.num_workers, seed=seed, clip_fps=int(wcfg.get("target_fps", 30)),

                prefetch_factor=1,
                world_state_prefix=wcfg.get("world_state_prefix") if args.target == "weapon" else None,
            )
    else:
        def loader(index: str, seed: int, shuffle: bool):
            return create_loader(
                index, clip_len=args.clip_len, target_fps=20, batch_size=args.batch_size,
                num_workers=args.num_workers, shuffle=shuffle, infinite=True, seed=seed,
                exclude_replays=True, shard_root=args.shard_root, mp_context="spawn",
            )

    train_it = iter(loader(args.train_index, 2026, True))
    test_it = iter(loader(args.test_index, 11, False))

    probe = None
    model = None
    opt = None
    gen = torch.Generator().manual_seed(1234 + rank)

    if args.target == "weapon" and args.dataset != "opencs2":
        raise SystemExit("--target weapon is CS2-only")

    def labels_of(batch) -> torch.Tensor:
        """Per-frame targets ``(b, t, K)``: held keys, or slot 0's weapon one-hot (CS2 state 13-18)."""
        if args.target == "weapon":
            return batch.physics[:, :, 13:19]
        return batch.actions.key_presses

    @torch.no_grad()
    def features(video_u8: torch.Tensor) -> torch.Tensor:
        """uint8 (b, t, C, H, W) -> DINO features; the backbone wants [0, 1]."""
        return dino.dino_forward(probe_input(video_u8.float() / 255.0, input_hw))[-1]

    @torch.no_grad()
    def evaluate() -> dict:
        model.eval()
        S, L = [], []
        for _ in range(args.eval_batches):
            batch, _ = next(test_it)
            batch = batch.to(device)
            vid, lab = _windows(batch.video, labels_of(batch), gen, args.windows, args.window)
            logits = model(features(vid.to(device)))
            S.append(torch.sigmoid(logits).float().cpu().numpy())
            L.append(lab.detach().cpu().numpy())
        model.train()
        scores, labels = np.concatenate(S), np.concatenate(L)
        m, per = mean_ap(scores, labels)
        res = {"mAP": m, "per_action_ap": per, "n_windows": int(len(scores))}
        if args.target == "weapon":
            one = labels.sum(1) == 1
            res["top1"] = float((scores[one].argmax(1) == labels[one].argmax(1)).mean())
        return res

    t0, best, stale, resume_at = time.time(), 0.0, 0, 0
    for step in range(args.steps + 1):
        if step < resume_at:
            continue
        batch, _ = next(train_it)
        batch = batch.to(device)
        vid, lab = _windows(batch.video, labels_of(batch), gen, args.windows, args.window)
        feats = features(vid.to(device))
        if probe is None:
            probe = ActionProbe(feats.shape[2], lab.shape[1], width=args.width, window=args.window).to(device)
            model = DistributedDataParallel(probe, device_ids=[device.index]) if world > 1 else probe
            opt = torch.optim.AdamW(probe.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.99))
            if rank == 0:
                logger.info("probe: %d-dim features, %d controls, %.2fM params",
                            feats.shape[2], lab.shape[1], sum(p.numel() for p in probe.parameters()) / 1e6)


            last = out / "action_probe.pth"
            if last.exists():
                ck = torch.load(last, map_location="cpu", weights_only=False)
                probe.load_state_dict(ck["model"])
                if "opt" in ck:
                    opt.load_state_dict(ck["opt"])
                resume_at, best = int(ck.get("step", 0)), float(ck.get("best", 0.0))
                if rank == 0:
                    logger.info("resumed from step %d (best mAP %.4f)", resume_at, best)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(feats), lab.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(probe.parameters(), 1.0)
        opt.step()

        if rank == 0 and step % args.log_every == 0:
            logger.info("Step %d: loss %.4f (%.2f s/step)", step, float(loss), (time.time() - t0) / max(step, 1))

        if step % args.eval_every == 0 and step > 0:
            res = evaluate()
            improved = res["mAP"] > best * (1 + args.plateau_tol)
            stale = 0 if improved else stale + 1
            best = max(best, res["mAP"])
            if rank == 0:
                logger.info("Eval @%d: mAP %.4f%s  per-action %s", step, res["mAP"],
                            "" if improved else f"  (no improvement, {stale}/{args.plateau_patience})",
                            [round(a, 3) if not np.isnan(a) else None for a in res["per_action_ap"]])
                payload = {"model": probe.state_dict(), "opt": opt.state_dict(), "best": best,
                           "step": step, "args": vars(args), "eval": res}
                torch.save(payload, out / "action_probe.pth.tmp")
                os.replace(out / "action_probe.pth.tmp", out / "action_probe.pth")
                if improved:
                    torch.save(payload, out / "action_probe_best.pth.tmp")
                    os.replace(out / "action_probe_best.pth.tmp", out / "action_probe_best.pth")
                (out / f"eval_{step}.json").write_text(json.dumps(res, indent=2))
            if args.plateau_patience and stale >= args.plateau_patience:
                if rank == 0:
                    logger.info("Done training (plateau at mAP %.4f)", best)
                break
    if rank == 0:
        logger.info("Done training")
    if world > 1:
        dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
