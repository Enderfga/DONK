"""Turn a clip's per-frame game state into the fixed-width vector the dual-stream model reads."""

from __future__ import annotations

import numpy as np
import torch

from donk.data.physics import FIELD_X, FIELD_Y, FIELD_Z, N_CARS
from donk.data.state import CarState, FrameState, Vec3

RIGID_BODY_DIM = 15
BALL_DIM = RIGID_BODY_DIM
CAR_DIM = RIGID_BODY_DIM
STATE_DIM = BALL_DIM + N_CARS * CAR_DIM
N_ENTITIES = 1 + N_CARS


BALL_MAX_SPEED = 6000.0
CAR_MAX_SPEED = 2300.0
BALL_MAX_ANGULAR = 6.0
CAR_MAX_ANGULAR = 5.5
_POS_SCALE = np.array([FIELD_X, FIELD_Y, FIELD_Z], dtype=np.float32)


def _v3(d: Vec3) -> np.ndarray:
    return np.array([d["x"], d["y"], d["z"]], dtype=np.float32)


_IDENTITY_ROT6D = np.array([1, 0, 0, 0, 1, 0], dtype=np.float32)


def quat_to_rot6d(d) -> np.ndarray:
    """A logged ``{x, y, z, w}`` quaternion -> the first two columns of its rotation matrix."""
    q = np.array([d["x"], d["y"], d["z"], d["w"]], dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-8:
        return _IDENTITY_ROT6D.copy()
    x, y, z, w = q / n
    return np.array(
        [
            1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w),
            2 * (x * y - z * w), 1 - 2 * (x * x + z * z), 2 * (y * z + x * w),
        ],
        dtype=np.float32,
    )


def canonical_cars(frame: FrameState) -> list[CarState]:
    """The frame's cars ordered by ``player_id`` — the one ordering every perspective agrees on."""
    if frame.get("cars") is None:
        raise ValueError("physics frame has no cars")
    cars = sorted(frame["cars"], key=lambda c: c["player_id"])
    if len(cars) != N_CARS:
        raise ValueError(f"expected {N_CARS} cars in a physics frame, got {len(cars)}")
    return cars


def frame_to_vector(frame: FrameState) -> np.ndarray:
    """One ``FrameState`` -> a normalised ``(STATE_DIM,)`` float32 vector."""
    out = np.empty(STATE_DIM, dtype=np.float32)
    ball = frame.get("ball")
    if ball is None:
        raise ValueError("physics frame has no ball")
    out[0:3] = _v3(ball["location"]) / _POS_SCALE
    out[3:6] = _v3(ball["velocity"]) / BALL_MAX_SPEED
    out[6:12] = quat_to_rot6d(ball["rotation"])
    out[12:15] = _v3(ball["angular_velocity"]) / BALL_MAX_ANGULAR
    for i, car in enumerate(canonical_cars(frame)):
        o = BALL_DIM + i * CAR_DIM
        out[o : o + 3] = _v3(car["location"]) / _POS_SCALE
        out[o + 3 : o + 6] = _v3(car["velocity"]) / CAR_MAX_SPEED


        out[o + 6 : o + 12] = quat_to_rot6d(car["rotation"]) if "rotation" in car else _IDENTITY_ROT6D
        av = car.get("angular_velocity")
        out[o + 12 : o + 15] = (_v3(av) / CAR_MAX_ANGULAR) if av is not None else 0.0
    return out


def perspective_to_tensor(persp_physics: list[FrameState]) -> torch.Tensor:
    """One perspective's physics track -> ``(T, STATE_DIM)`` float32."""
    return torch.from_numpy(np.stack([frame_to_vector(f) for f in persp_physics]))


def unnormalize(state: torch.Tensor) -> torch.Tensor:
    """Undo :func:`frame_to_vector`'s scaling, so errors can be reported in uu / uu·s⁻¹."""
    if state.shape[-1] != STATE_DIM:
        raise ValueError(f"expected last dim {STATE_DIM}, got {tuple(state.shape)}")
    scale = torch.ones(STATE_DIM, dtype=state.dtype, device=state.device)
    pos = torch.tensor([FIELD_X, FIELD_Y, FIELD_Z], dtype=state.dtype, device=state.device)
    scale[0:3] = pos
    scale[3:6] = BALL_MAX_SPEED
    scale[12:15] = BALL_MAX_ANGULAR
    for i in range(N_CARS):
        o = BALL_DIM + i * CAR_DIM
        scale[o : o + 3] = pos
        scale[o + 3 : o + 6] = CAR_MAX_SPEED
        scale[o + 12 : o + 15] = CAR_MAX_ANGULAR
    return state * scale


BALL_LOCATION = slice(0, 3)
BALL_VELOCITY = slice(3, 6)
