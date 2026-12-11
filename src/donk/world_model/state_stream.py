"""The state half of the dual-stream world model: aligning, noising and scoring game state."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from donk.data.physics import N_CARS
from donk.data.physics_tensor import BALL_DIM, CAR_DIM

STATE_NORM_KEYS = ("ball_mean", "ball_std", "car_mean", "car_std")


@dataclass(frozen=True)
class StateSchema:
    """What one frame of game state is made of: the entities in frame order, each one token."""

    name: str
    groups: tuple[tuple[str, int, int], ...]

    @property
    def entity_widths(self) -> tuple[int, ...]:
        return tuple(w for _, n, w in self.groups for _ in range(n))

    @property
    def frame_dim(self) -> int:
        return sum(self.entity_widths)

    @property
    def norm_keys(self) -> tuple[str, ...]:
        return tuple(f"{g}_{s}" for g, _, _ in self.groups for s in ("mean", "std"))


ROCKET_LEAGUE = StateSchema("rocket_league", (("ball", 1, BALL_DIM), ("car", N_CARS, CAR_DIM)))
CS2_PLAYER_DIM = 19
CS2_PLAYERS = 10
CS2 = StateSchema("cs2", (("player", CS2_PLAYERS, CS2_PLAYER_DIM),))
SCHEMAS = {s.name: s for s in (ROCKET_LEAGUE, CS2)}


def get_schema(name: str) -> StateSchema:
    if name not in SCHEMAS:
        raise ValueError(f"unknown state_schema {name!r} (known: {sorted(SCHEMAS)})")
    return SCHEMAS[name]


def frames_per_latent(temporal_downsampling: int, configured: int | None) -> int:
    """How many video frames of state ride in one latent step."""
    n = temporal_downsampling if configured is None else configured
    if n < 1 or (configured is not None and n > temporal_downsampling):
        raise ValueError(
            f"state_frames_per_latent must be in [1, {temporal_downsampling}], got {configured}"
        )
    return n


def state_dim(base_dim: int, temporal_downsampling: int, configured: int | None) -> int:
    """Width of one latent step's state vector."""
    return base_dim * frames_per_latent(temporal_downsampling, configured)


def latent_state_targets(
    physics: Tensor,
    n_latents: int,
    temporal_downsampling: int,
    configured_fpl: int | None = None,
) -> Tensor:
    """``(b, T, D)`` frame-rate state -> ``(b, n_latents, D * fpl)`` latent-aligned state."""
    if physics.dim() != 3:
        raise ValueError(f"physics must be (b, T, D), got {tuple(physics.shape)}")
    fpl = frames_per_latent(temporal_downsampling, configured_fpl)
    need = n_latents * temporal_downsampling
    if physics.shape[1] < need:
        raise ValueError(
            f"physics has {physics.shape[1]} frames but {n_latents} latents at stride "
            f"{temporal_downsampling} need {need}"
        )
    b, _, d = physics.shape
    blocks = physics[:, :need].reshape(b, n_latents, temporal_downsampling, d)
    return blocks[:, :, temporal_downsampling - fpl :].reshape(b, n_latents, fpl * d)


def noise_state(s_1: Tensor, tau: Tensor) -> tuple[Tensor, Tensor]:
    """Flow-matching corruption of the state at the video's own per-frame tau."""
    tau_s = _tau_for_state(tau, s_1)
    s_0 = torch.randn_like(s_1)
    return tau_s * s_1 + (1 - tau_s) * s_0, s_1 - s_0


def _tau_for_state(tau: Tensor, s_1: Tensor) -> Tensor:
    """Reshape the video's tau to broadcast over ``(b, t, state_dim)``, checking it really matches."""
    if tau.shape[0] != s_1.shape[0] or tau.shape[1] != s_1.shape[1]:
        raise ValueError(
            f"tau {tuple(tau.shape)} does not align with the state {tuple(s_1.shape)}: the state "
            "must be corrupted at the video's own per-frame diffusion time, not its own"
        )
    return tau.reshape(tau.shape[0], tau.shape[1], 1)


def assert_shared_tau(tau_video: Tensor, tau_state: Tensor) -> None:
    """Both modalities are at one diffusion time. A leak here is silent, so it is asserted."""
    v = tau_video.reshape(tau_video.shape[0], tau_video.shape[1])
    s = tau_state.reshape(tau_state.shape[0], tau_state.shape[1])
    if not torch.equal(v, s):
        raise AssertionError(
            "video and state are at different diffusion times; a state cleaner than its video "
            "frame hands the model the answer it is supposed to predict"
        )


def shifted_clean_state(s_1: Tensor, bos: Tensor) -> Tensor:
    """The clean state history each frame conditions on: ``[bos, s_1[:-1]]``."""
    lead = bos.to(s_1.dtype).view(1, 1, -1).expand(s_1.shape[0], 1, -1)
    return torch.cat([lead, s_1[:, :-1]], dim=1)


def state_flow_loss(pred_v: Tensor, target_v: Tensor) -> Tensor:
    """Mean-squared velocity error, reduced per element so it sits on the video term's scale."""
    return torch.nn.functional.mse_loss(pred_v.float(), target_v.float())


def entity_dims(fpl: int, schema: StateSchema = ROCKET_LEAGUE) -> list[int]:
    """Width of each entity's slice in the entity layout (Rocket League: the ball, then car 0..3)."""
    return [w * fpl for w in schema.entity_widths]


def to_entity_layout(state: Tensor, fpl: int, schema: StateSchema = ROCKET_LEAGUE) -> Tensor:
    """``(b, t, STATE_DIM * fpl)`` grouped by frame -> the same values grouped by entity."""
    b, t, d = state.shape
    fd = schema.frame_dim
    if d != fd * fpl:
        raise ValueError(f"expected last dim {fd * fpl} for fpl={fpl}, got {d}")
    frames = state.reshape(b, t, fpl, fd)
    parts = torch.split(frames, list(schema.entity_widths), dim=-1)
    return torch.cat([p.reshape(b, t, -1) for p in parts], dim=-1)


def from_entity_layout(state: Tensor, fpl: int, schema: StateSchema = ROCKET_LEAGUE) -> Tensor:
    """Inverse of :func:`to_entity_layout`."""
    b, t, d = state.shape
    fd = schema.frame_dim
    if d != fd * fpl:
        raise ValueError(f"expected last dim {fd * fpl} for fpl={fpl}, got {d}")
    chunks = torch.split(state, entity_dims(fpl, schema), dim=-1)
    frames = [c.reshape(b, t, fpl, w) for c, w in zip(chunks, schema.entity_widths)]
    return torch.cat(frames, dim=-1).reshape(b, t, fpl * fd)


def state_norm_tensors(norm: dict[str, list[float]], schema: StateSchema = ROCKET_LEAGUE) -> tuple[Tensor, Tensor]:
    """``state_norm`` -> per-channel ``(mean, std)`` over one frame's ``STATE_DIM`` channels."""
    missing = [k for k in schema.norm_keys if k not in norm]
    if missing:
        raise ValueError(f"state_norm is missing {missing}")
    mean, std = [], []
    for g, n, w in schema.groups:
        for k in (f"{g}_mean", f"{g}_std"):
            if len(norm[k]) != w:
                raise ValueError(f"state_norm[{k!r}] has {len(norm[k])} values, expected {w}")
        if min(norm[f"{g}_std"]) <= 0:
            raise ValueError("state_norm standard deviations must be positive")
        mean += list(norm[f"{g}_mean"]) * n
        std += list(norm[f"{g}_std"]) * n
    return torch.tensor(mean, dtype=torch.float32), torch.tensor(std, dtype=torch.float32)
