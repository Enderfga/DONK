"""Typed schema for the Rocket League WebDataset index (`index.json`)."""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, model_validator


class Anchor(BaseModel):
    model_config = ConfigDict(extra="allow")
    event_type: int
    event_name: str
    master_sec: float


class Perspective(BaseModel):
    """One player's view of a match. Anchors are on the shared match clock (identical across"""

    model_config = ConfigDict(extra="allow")
    player_id: int
    team: int
    frames: int
    duration: float
    recording_offset_sec: float = 0.0
    anchors: list[Anchor] = []


class MatchEntry(BaseModel):
    """One match. `chunk_frames` are the frame counts of the ordered chunks (shared across"""

    model_config = ConfigDict(extra="allow")
    match_id: str
    shard: str
    n_players: int
    chunk_frames: list[int]
    chunk_indices: list[int] | None = None
    arena: str | None = None
    perspectives: list[Perspective]

    @model_validator(mode="after")
    def _check_chunk_indices(self) -> "MatchEntry":
        """`chunk_indices` must be a per-present-chunk map: one entry per `chunk_frames`, all"""
        if self.chunk_indices is not None:
            if len(self.chunk_indices) != len(self.chunk_frames):
                raise ValueError(
                    f"{self.match_id}: chunk_indices has {len(self.chunk_indices)} entries but "
                    f"chunk_frames has {len(self.chunk_frames)}"
                )
            if len(set(self.chunk_indices)) != len(self.chunk_indices):
                raise ValueError(f"{self.match_id}: chunk_indices has duplicate entries")
        return self

    def chunk_id(self, position: int) -> int:
        """Original source chunk index of the `position`-th present chunk (for the sample key)."""
        return self.chunk_indices[position] if self.chunk_indices is not None else position


class Index(BaseModel):
    model_config = ConfigDict(extra="allow")
    total_samples: int
    entries: list[MatchEntry]

    @classmethod
    def load(cls, index_path: str | Path) -> "Index":
        with open(index_path, encoding="utf-8") as f:
            return cls.model_validate(json.load(f))
