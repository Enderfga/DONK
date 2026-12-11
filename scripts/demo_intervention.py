"""Edit the world's physical state mid-rollout and watch the video follow."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from donk.data.physics import FIELD_X, FIELD_Y, FIELD_Z
from donk.data.physics_tensor import BALL_MAX_SPEED, STATE_DIM
from donk.inference.rollout import rollout
from donk.world_model import state_stream

POS_SCALE = torch.tensor([FIELD_X, FIELD_Y, FIELD_Z])


def _frames_scaled(model_space: torch.Tensor, inner) -> torch.Tensor:
    """One latent step's state in the model's space ``(b, state_dim)`` -> physically scaled frames."""
    fpl = inner.state_fpl
    per_frame = state_stream.from_entity_layout(model_space.unsqueeze(1), fpl)
    frames = per_frame.reshape(per_frame.shape[0], fpl, STATE_DIM)
    mean = inner.state_mean.to(frames.dtype).reshape(1, 1, STATE_DIM)
    std = inner.state_std.to(frames.dtype).reshape(1, 1, STATE_DIM)
    return frames * std + mean


def _ball_uu(model_space: torch.Tensor, inner) -> torch.Tensor:
    """Ball location in Unreal units at the step's last frame, ``(b, 3)``."""
    return _frames_scaled(model_space, inner)[:, -1, :3] * POS_SCALE.to(model_space.device)


def _ball_vel_uu_s(model_space: torch.Tensor, inner) -> torch.Tensor:
    """Ball velocity in uu/s at the step's last frame, ``(b, 3)``."""
    return _frames_scaled(model_space, inner)[:, -1, 3:6] * BALL_MAX_SPEED


def _kick_ball(model_space: torch.Tensor, inner, dv_uu_s: torch.Tensor) -> torch.Tensor:
    """Add ``dv_uu_s`` ``(b, 3)`` to the ball's velocity in one latent step, in the model's space."""
    fpl = inner.state_fpl
    frames = _frames_scaled(model_space, inner)
    frames[..., 3:6] = frames[..., 3:6] + (dv_uu_s / BALL_MAX_SPEED).to(frames.dtype).reshape(-1, 1, 3)
    mean = inner.state_mean.to(frames.dtype).reshape(1, 1, STATE_DIM)
    std = inner.state_std.to(frames.dtype).reshape(1, 1, STATE_DIM)
    frames = (frames - mean) / std
    return state_stream.to_entity_layout(frames.reshape(frames.shape[0], 1, fpl * STATE_DIM), fpl).squeeze(1)


def _signed_shift(ball_x_uu: torch.Tensor, magnitude: float) -> torch.Tensor:
    """Shift toward the field's centre line, so the target stays inside the arena."""
    return torch.where(ball_x_uu > 0, -magnitude, magnitude).to(ball_x_uu.dtype)


def _with_ball_of(s_new: torch.Tensor, s_src: torch.Tensor, inner) -> torch.Tensor:
    """``s_new`` with the ball's location channels taken from ``s_src`` (both in model space)."""
    fpl = inner.state_fpl
    a = state_stream.from_entity_layout(s_new.unsqueeze(1), fpl).reshape(s_new.shape[0], fpl, STATE_DIM)
    b = state_stream.from_entity_layout(s_src.unsqueeze(1), fpl).reshape(s_src.shape[0], fpl, STATE_DIM)
    a = a.clone()
    a[..., :3] = b[..., :3]
    return state_stream.to_entity_layout(a.reshape(a.shape[0], 1, fpl * STATE_DIM), fpl).squeeze(1)


def _edit_ball(model_space: torch.Tensor, inner, delta_uu: torch.Tensor) -> torch.Tensor:
    """Shift the ball by ``delta_uu`` in one latent step's state, staying in the model's own space."""
    fpl = inner.state_fpl
    per_frame = state_stream.from_entity_layout(model_space.unsqueeze(1), fpl)
    b = per_frame.shape[0]
    frames = per_frame.reshape(b, fpl, STATE_DIM)
    mean = inner.state_mean.to(frames.dtype).reshape(1, 1, STATE_DIM)
    std = inner.state_std.to(frames.dtype).reshape(1, 1, STATE_DIM)
    scaled = frames * std + mean

    d = (delta_uu / POS_SCALE.to(scaled.device)).to(scaled.dtype)
    scaled[..., :3] = scaled[..., :3] + (d.reshape(-1, 1, 3) if d.dim() == 2 else d)
    frames = (scaled - mean) / std
    return state_stream.to_entity_layout(frames.reshape(b, 1, fpl * STATE_DIM), fpl).squeeze(1)


def make_hooks(inner, at: int, dx: float, dz: float, persistent: bool, dv: float = 0.0):
    """The two rollout hooks of one intervention, plus a per-clip reset."""
    if dv and (dx or dz):
        raise ValueError("a kick and a shift at once would make the response unattributable")
    if dv and persistent:
        raise ValueError("a kick is an impulse; pinning it every step is not a kick")
    base: dict[int, torch.Tensor] = {}
    edited: dict[int, torch.Tensor] = {}
    signed: dict[str, torch.Tensor] = {}

    def record(s_new: torch.Tensor, k: int) -> torch.Tensor:
        base[k] = s_new[:, 0].clone()
        return s_new

    def _command() -> None:
        if signed:
            return


        x = _signed_shift(_ball_uu(base[at], inner)[:, 0], abs(dv) if dv else abs(dx))
        zero = torch.zeros_like(x)
        if dv:
            signed["dv"] = torch.stack([x, zero, zero], -1)
        else:
            signed["dx"] = torch.stack([x, zero, torch.full_like(x, dz)], -1)

    def edit(s_new: torch.Tensor, k: int) -> torch.Tensor:
        if k < at or (k > at and not persistent):
            return s_new
        _command()
        if dv:
            return _kick_ball(s_new[:, 0], inner, signed["dv"]).unsqueeze(1)
        target = _edit_ball(base[k], inner, signed["dx"])
        return _with_ball_of(s_new[:, 0], target, inner).unsqueeze(1)

    def hook(s_new: torch.Tensor, k: int) -> torch.Tensor:
        out = edit(s_new, k)
        edited[k] = out[:, 0].clone()
        return out

    def reset() -> None:
        base.clear()
        edited.clear()
        signed.clear()

    return SimpleNamespace(record=record, hook=hook, reset=reset, signed=signed, base=base, edited=edited)


def resolve_edit(args):
    """Fill in the shift default only when no kick was asked for."""
    if args.dx is None:
        args.dx = 0.0 if args.dv else 1500.0
    return args


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint")
    ap.add_argument("--codec", type=Path, default=None, help="Optional codec checkpoint/directory override")
    ap.add_argument("--data-dir", type=Path, default=None, help="Local Rocket League dataset root (contains test/index.json)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--at", type=int, default=None, help="latent step to edit; default = first generated one")
    ap.add_argument("--dx", type=float, default=None,
                    help="ball shift MAGNITUDE in Unreal units along x, pointed at the centre line so "
                         "the target stays inside the arena (half-width 4096). Default 1500, or 0 with --dv")
    ap.add_argument("--dz", type=float, default=0.0, help="ball shift in Unreal units (z, up)")
    ap.add_argument("--dv", type=float, default=0.0,
                    help="KICK instead of shift: add this many uu/s to the ball's velocity along x, "
                         "toward the centre line, once at the edit step (ball top speed is 6000)")
    ap.add_argument(
        "--persistent",
        action="store_true",
        help="Hold the ball on the UNEDITED run's trajectory shifted by the edit, at every generated "
        "step -- its location only; everything else stays the model's own. The shift is applied to "
        "the base run's position, not to whatever the model just generated: adding it to the model's "
        "own output would compound once the model starts following (x+dx, x+2dx, ...) and drive the "
        "ball out of the arena, so the better the model the worse the test.",
    )
    ap.add_argument("--clips", type=int, default=2)
    ap.add_argument("--nfe", type=int, default=None,
                    help="sampling steps per frame (default: the model's inference default, 10); set it to "
                         "score a few-step distilled checkpoint the way it is meant to be sampled")
    ap.add_argument("--shard", default=None, metavar="K/N",
                    help="take only the K-th of N disjoint slices of the test MATCHES (split before any "
                         "match is read, so shards cost nothing extra); needs --long")
    ap.add_argument("--max-windows-per-match", type=int, default=None,
                    help="windows taken per match (loader default 4: 62 test matches x 4 = 248 clips)")
    ap.add_argument("--probe", default=None, help="probe_best.pth: read the ball back out of the pixels")
    ap.add_argument("--seed", type=int, default=38)
    ap.add_argument(
        "--long", action="store_true",
        help="Stitch consecutive chunks instead of taking one clip per chunk. Required for the "
        "multiplayer model: its context alone is 78 frames and a chunk is 80, so the default "
        "loader leaves room for two generated frames -- not an intervention, a rounding error.",
    )
    ap.add_argument(
        "--manifest", default=None,
        help="Fixed RL evaluation clip list JSON (eval/lists/rocket_league/*.json); implies --long.",
    )
    ap.add_argument("--manifest-first", type=int, default=None)
    args = resolve_edit(ap.parse_args())
    from donk.world_model.config import WorldModelInferenceConfig
    icfg = WorldModelInferenceConfig(n_diffusion_steps=args.nfe) if args.nfe else None

    from donk.eval.state_probe import load_state_probe, probe_read
    from donk.inference.loading import load_world_model
    from scripts.eval_world_model_offline import (
        _build_loader,
        _metrics_clip_len,
        load_eval_metrics_config,
        load_manifest,
        load_run_config,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = Path(args.checkpoint)
    cfg = load_run_config(ckpt)
    if args.data_dir is not None:
        from omegaconf import open_dict

        data_root = args.data_dir.resolve()
        test_idx = data_root / "test" if (data_root / "test").is_dir() else data_root
        with open_dict(cfg):
            cfg.dataset.test_index = str(test_idx)
            cfg.dataset.shard_root = str(data_root)
    model, _ = load_world_model(ckpt, device=device, codec_path=args.codec)
    model = model.eval()
    inner = getattr(model, "single_world_model", model)
    if inner.state_dim is None:
        raise SystemExit("intervention needs the state stream; this checkpoint has no state stream to edit")
    manifest = None
    if args.manifest:
        manifest = load_manifest(Path(args.manifest), cfg.dataset.get("bucket"))
        if args.manifest_first:
            manifest = {**manifest, "entries": manifest["entries"][: args.manifest_first]}
        if args.shard:
            k, nsh = (int(x) for x in args.shard.split("/"))
            manifest = {**manifest, "entries": manifest["entries"][k::nsh]}
        args.long = True
        args.clips = min(args.clips, len(manifest["entries"])) if args.clips else len(manifest["entries"])
        model.set_inference_context(int(manifest["n_context_frames"]))

    probe = s_mean = s_std = None
    if args.probe:
        probe, s_mean, s_std, _ = load_state_probe(args.probe, inner.latent_dim, inner.world_model.latent_width, device)

    at = args.at if args.at is not None else inner.n_context_latents
    delta = torch.tensor([args.dx, 0.0, args.dz], device=device)
    print(f"editing the ball by ({args.dx:+.0f}, 0, {args.dz:+.0f}) uu at latent step {at} "
          f"(context ends at {inner.n_context_latents})")

    eval_config = load_eval_metrics_config(num_samples=args.clips, no_compile=True)
    clip_len = _metrics_clip_len(model, eval_config, eval_config.num_unrolled_frames)
    if manifest is not None:
        clip_len = int(manifest["clip_len"])
        model.frames_to_latents(clip_len)
    print(f"clip length {clip_len} frames ({inner.n_context_latents} context latents)")
    shard = None
    if args.shard and manifest is None:
        k, nsh = (int(x) for x in args.shard.split("/"))
        shard = (k, nsh)


    loader = _build_loader(
        cfg, model, clip_len=clip_len, batch_size=1, seed=args.seed, long_eval=args.long,
        max_windows_per_match=args.max_windows_per_match, match_shard=shard,
        no_repeat=shard is not None or args.max_windows_per_match is not None or manifest is not None,
        manifest=manifest,
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    hk = make_hooks(inner, at, args.dx, args.dz, args.persistent, dv=args.dv)
    record, hook, reset, signed = hk.record, hk.hook, hk.reset, hk.signed
    step_s = inner.temporal_downsampling / inner.config.video.fps

    n = 0
    for item in loader:
        if n >= args.clips:
            break
        batch = item[0] if isinstance(item, (tuple, list)) else item
        n += 1
        reset()


        torch.manual_seed(args.seed)
        z_base = rollout(model, batch.clone(), state_hook=record, config=icfg)
        torch.manual_seed(args.seed)
        z_edit = rollout(model, batch.clone(), state_hook=hook, config=icfg)

        with torch.no_grad():
            v_base = inner.decode_to_video(z_base)
            v_edit = inner.decode_to_video(z_edit)
        diff = (v_base - v_edit).abs()


        cut = inner.latents_to_frames(at)
        before = float(diff[:, :cut].mean()) * 255
        after = float(diff[:, cut:].mean()) * 255
        print(f"clip {n}: mean |base - edited| = {before:.2f}/255 before the edit, "
              f"{after:.2f}/255 after it", flush=True)


        if probe is not None:
            with torch.no_grad():
                st_b, views_b = probe_read(probe, z_base, s_mean, s_std, return_views=True)
                st_e, views_e = probe_read(probe, z_edit, s_mean, s_std, return_views=True)
            from donk.data.physics_tensor import BALL_LOCATION, unnormalize

            bb = unnormalize(st_b.float().cpu())[0, cut:, BALL_LOCATION].numpy()
            be = unnormalize(st_e.float().cpu())[0, cut:, BALL_LOCATION].numpy()
            moved = ((be - bb) ** 2).sum(-1) ** 0.5
            key = "dv" if "dv" in signed else "dx"
            cmd = float(signed[key][0, 0]) if key in signed else 0.0


            along = float((be - bb)[:, 0].mean()) * (1.0 if cmd >= 0 else -1.0)
            unit = " uu/s kick" if args.dv else " uu"
            print(f"        probe reads the ball {moved.mean():.0f} uu away from the unedited run "
                  f"(commanded {abs(args.dv) if args.dv else abs(args.dx) + abs(args.dz):.0f}{unit}); "
                  f"x-shift {along:+.0f} uu along the command (commanded x {cmd:+.0f})",
                  flush=True)


            last = max(hk.edited) if hk.edited else None
            if last is not None and last in hk.base:
                sgn = 1.0 if cmd >= 0 else -1.0
                s_along = float((_ball_uu(hk.edited[last], inner) - _ball_uu(hk.base[last], inner))[0, 0]) * sgn

                expected = abs(args.dv) * (last - at) * step_s if args.dv else abs(args.dx)
                print(f"        state moves the ball {s_along:+.0f} uu along the command "
                      f"(pixels {along:+.0f}); free-flight/commanded {expected:.0f} uu", flush=True)


            if views_e.shape[1] > 1:
                per = [
                    float(
                        (
                            (
                                unnormalize(views_e[:, i].float().cpu())[0, cut:, BALL_LOCATION]
                                - unnormalize(views_b[:, i].float().cpu())[0, cut:, BALL_LOCATION]
                            )
                            ** 2
                        ).sum(-1).sqrt().mean()
                    )
                    for i in range(views_e.shape[1])
                ]
                lo, hi = min(per), max(per)


                bl = torch.stack([
                    unnormalize(views_b[:, i].float().cpu())[0, cut:, BALL_LOCATION]
                    for i in range(views_b.shape[1])
                ])
                base_disagree = float(((bl - bl.mean(0, keepdim=True)) ** 2).sum(-1).sqrt().mean())
                print("        per view: " + " ".join(f"{v:.0f}" for v in per)
                      + f" uu  (spread {hi - lo:.0f}; views disagree {base_disagree:.0f} uu "
                        "without any edit)", flush=True)

        from donk.training.visualization import videos_to_grid, write_video_ffmpeg

        strip = torch.stack([v_base[0], v_edit[0], diff[0].clamp(0, 1)])
        write_video_ffmpeg(
            out_dir / f"intervention_{n}.mp4",
            videos_to_grid((strip * 255).round().clamp(0, 255).to(torch.uint8).cpu()),
            fps=inner.config.video.fps,
        )
    print(f"wrote {n} comparisons to {out_dir}")
    if n < args.clips:
        print(f"WARNING: the loader ran out after {n} of {args.clips} requested clips (no repeats)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
