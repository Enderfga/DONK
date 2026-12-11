"""Typed structure of the per-frame physics / game state attached to a clip."""

from __future__ import annotations

from typing import TypedDict


class Vec3(TypedDict):
    """A 3D vector (location, velocity, or angular velocity) in Unreal units."""

    x: float
    y: float
    z: float


class Quat(TypedDict):
    """An orientation quaternion."""

    x: float
    y: float
    z: float
    w: float


class GameInfo(TypedDict):
    """Match-wide state for one frame."""

    time_remaining: float
    score_blue: int
    score_orange: int
    is_overtime: bool


class BallState(TypedDict):
    location: Vec3
    velocity: Vec3
    rotation: Quat
    angular_velocity: Vec3


class _CarStateRequired(TypedDict):
    player_id: int
    team: int
    location: Vec3
    velocity: Vec3
    attacker_player_id: int


class CarState(_CarStateRequired, total=False):
    """One car in one frame."""

    is_local: bool
    rotation: Quat
    angular_velocity: Vec3
    boost_amount: float
    is_on_ground: bool
    is_supersonic: bool


class FrameState(TypedDict):
    """One frame of game state: match clock/score, the ball, and all cars."""

    game: GameInfo
    ball: BallState
    cars: list[CarState]
