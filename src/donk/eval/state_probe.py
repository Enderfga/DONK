"""Read physical game state from codec latents using a frozen probe."""

from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange
from torch import Tensor

from donk.data.physics import N_CARS
from donk.data.physics_tensor import RIGID_BODY_DIM, STATE_DIM


class StateProbe(nn.Module):
    """``(b, t, h, w, c)`` latents -> ``(b, t, fpl * STATE_DIM)`` standardised state per latent step."""

    def __init__(
        self,
        latent_dim: int,
        frames_per_latent: int,
        width: int = 512,
        depth: int = 6,
        n_heads: int = 8,
        grid: tuple[int, int] = (9, 16),
        anchored: bool = False,
    ):
        super().__init__()
        self.frames_per_latent = frames_per_latent
        self.anchored = anchored
        self.n_entities = 1 + N_CARS
        self.grid = grid
        self.proj = nn.Linear(latent_dim * (2 if anchored else 1), width)
        if anchored:
            self.anchor_ball = nn.Linear(RIGID_BODY_DIM, width)
            self.anchor_car = nn.Linear(RIGID_BODY_DIM, width)
        self.pos = nn.Parameter(0.02 * torch.randn(1, grid[0] * grid[1], width))
        self.queries = nn.Parameter(0.02 * torch.randn(1, self.n_entities, width))
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=n_heads,
            dim_feedforward=4 * width,
            batch_first=True,
            norm_first=True,
            dropout=0.0,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(width)


        self.ball_head = nn.Linear(width, RIGID_BODY_DIM * frames_per_latent)
        self.car_head = nn.Linear(width, RIGID_BODY_DIM * frames_per_latent)

    def forward(self, z: Tensor, s0: Tensor | None = None) -> Tensor:
        """``s0`` (anchored only): frame 0's standardised state ``(b, STATE_DIM)``, in the entity order"""
        b, t, h, w, c = z.shape
        if (h, w) != self.grid:
            raise ValueError(f"probe was built for grid {self.grid}, got {(h, w)}")
        if self.anchored != (s0 is not None):
            raise ValueError("an anchored probe needs frame 0's state s0, a plain one takes none")
        if self.anchored:
            z = torch.cat([z, z[:, :1].expand(-1, t, -1, -1, -1)], dim=-1)
        x = self.proj(rearrange(z, "b t h w c -> (b t) (h w) c"))
        x = x + self.pos
        q = self.queries.expand(x.shape[0], -1, -1)
        if self.anchored:
            e0 = s0.float().reshape(b, self.n_entities, RIGID_BODY_DIM)
            a = torch.cat([self.anchor_ball(e0[:, :1]), self.anchor_car(e0[:, 1:])], dim=1)
            q = q + a.repeat_interleave(t, dim=0)
        x = self.encoder(torch.cat([q, x], dim=1))[:, : self.n_entities]
        x = self.norm(x)
        ball = self.ball_head(x[:, 0])
        cars = self.car_head(x[:, 1:])
        fpl = self.frames_per_latent
        ball = ball.reshape(-1, fpl, RIGID_BODY_DIM)
        cars = cars.reshape(-1, N_CARS, fpl, RIGID_BODY_DIM)

        per_frame = torch.cat([ball.unsqueeze(1), cars], dim=1)
        if self.anchored:
            per_frame = per_frame + e0.repeat_interleave(t, dim=0).unsqueeze(2)
        per_frame = rearrange(per_frame, "n e f d -> n (f e d)")
        return per_frame.reshape(b, t, fpl * STATE_DIM)


def ego_first(state: Tensor, ego: Tensor, fpl: int) -> Tensor:
    """Reorder each frame's entities from ``[ball, car 0..3]`` (player_id order) to ego-first."""
    b, t, d = state.shape
    frames = state.reshape(b, t, fpl, 1 + N_CARS, RIGID_BODY_DIM)
    order = torch.stack(
        [torch.cat([e.reshape(1), torch.tensor([c for c in range(N_CARS) if c != int(e)], device=state.device)])
         for e in ego]
    )

    idx = order.reshape(b, 1, 1, N_CARS, 1).expand(b, t, fpl, N_CARS, RIGID_BODY_DIM)
    cars = torch.gather(frames[:, :, :, 1:], 3, idx)
    return torch.cat([frames[:, :, :, :1], cars], dim=3).reshape(b, t, d)


_OTHER_PERMS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]


def probe_losses(pred: Tensor, target: Tensor, state_std: Tensor, fpl: int) -> dict[str, Tensor]:
    """Loss and position errors under the ego-first, set-valued-others convention."""
    from donk.data.physics import FIELD_X, FIELD_Y, FIELD_Z

    b, t, _ = pred.shape
    p = pred.float().reshape(b, t, fpl, 1 + N_CARS, RIGID_BODY_DIM)
    g = target.float().reshape(b, t, fpl, 1 + N_CARS, RIGID_BODY_DIM)
    std = state_std.to(p.device).float().reshape(1, 1, 1, 1 + N_CARS, RIGID_BODY_DIM)
    scale = torch.tensor([FIELD_X, FIELD_Y, FIELD_Z], device=p.device, dtype=torch.float32)

    fixed = (p[:, :, :, :2] - g[:, :, :, :2]).pow(2).mean()
    others_p, others_g = p[:, :, :, 2:], g[:, :, :, 2:]
    per_perm = torch.stack(
        [(others_p[:, :, :, list(perm)] - others_g).pow(2).mean(dim=(1, 2, 3, 4)) for perm in _OTHER_PERMS]
    )
    best, which = per_perm.min(dim=0)
    n_fixed, n_other = 2 * RIGID_BODY_DIM, (N_CARS - 1) * RIGID_BODY_DIM
    out = {"loss": (fixed * n_fixed + best.mean() * n_other) / (n_fixed + n_other)}

    def pos_err(a: Tensor, bb: Tensor, s: Tensor) -> Tensor:
        return (((a[..., :3] - bb[..., :3]) * s[..., :3]) * scale).pow(2).sum(-1).sqrt().mean()

    out["pos_err_uu/ball"] = pos_err(p[:, :, :, 0], g[:, :, :, 0], std[:, :, :, 0])
    out["pos_err_uu/ego"] = pos_err(p[:, :, :, 1], g[:, :, :, 1], std[:, :, :, 1])
    matched = torch.stack([others_p[i, :, :, list(_OTHER_PERMS[k])] for i, k in enumerate(which)])
    out["pos_err_uu/others_matched"] = pos_err(matched, others_g, std[:, :, :, 2:])
    return out


def load_state_probe(path, latent_dim: int, latent_width: int, device) -> tuple:
    """``probe_best.pth`` -> ``(probe, state_mean, state_std, frames_per_latent)``, frozen."""
    from pathlib import Path

    import yaml

    from donk.world_model import state_stream

    payload = torch.load(path, map_location="cpu", weights_only=False)
    a = payload.get("args", {})
    n_pos = payload["model"]["pos"].shape[1]
    if n_pos % latent_width:
        raise ValueError(f"probe has {n_pos} grid positions, not divisible by latent width {latent_width}")
    fpl = int(a["frames_per_latent"]) if a.get("frames_per_latent") else None
    if fpl is None:
        head_out = payload["model"]["ball_head.weight"].shape[0]
        fpl = head_out // RIGID_BODY_DIM
    probe = StateProbe(latent_dim, fpl, width=int(a.get("width", 512)), depth=int(a.get("depth", 6)),
                       grid=(n_pos // latent_width, latent_width))
    probe.load_state_dict(payload["model"])
    probe = probe.to(device).eval().requires_grad_(False)
    norm_cfg = a.get("state_norm_config")
    if not norm_cfg:
        raise ValueError("probe checkpoint does not record which config its state statistics came from")
    norm = yaml.safe_load(Path(norm_cfg).read_text())["model"]["architecture"]["config"]["state_norm"]
    mean, std = state_stream.state_norm_tensors(norm)
    return probe, mean.to(device), std.to(device), fpl


def probe_read(probe: StateProbe, z: Tensor, s_mean: Tensor, s_std: Tensor, return_views: bool = False):
    """Generated latents -> per-frame physical state, undoing the probe's standardisation."""
    dt = next(probe.parameters()).dtype
    ph = probe.grid[0]
    h = z.shape[2]
    if h % ph:
        raise ValueError(f"latent height {h} is not a multiple of the probe's grid height {ph}")
    n_views = h // ph

    def _read(zv: Tensor) -> Tensor:
        out = probe(zv.to(dt))
        b, t, _ = out.shape
        frames = out.reshape(b, t * probe.frames_per_latent, -1)
        return frames * s_std.to(frames.device) + s_mean.to(frames.device)

    if n_views == 1:
        per_view = _read(z).unsqueeze(1)
    else:
        per_view = torch.stack([_read(z[:, :, i * ph : (i + 1) * ph]) for i in range(n_views)], dim=1)
    return (per_view.mean(1), per_view) if return_views else per_view.mean(1)
