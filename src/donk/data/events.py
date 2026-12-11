"""Game events ("anchors") and their alignment to video frames."""

from __future__ import annotations

from dataclasses import dataclass

REPLAY_START = "GoalReplayStarted"
REPLAY_END = "GoalReplayEnded"


EVENT_LOG_LAG_SEC = 8.1


@dataclass(frozen=True)
class Event:
    event_type: int
    event_name: str
    master_sec: float

    def frame_index(self, fps: float, recording_offset_sec: float,
                    log_lag_sec: float = EVENT_LOG_LAG_SEC) -> int:
        """Frame index of this event on a given perspective's timeline (may be out of range)."""
        return round((self.master_sec - recording_offset_sec - log_lag_sec) * fps)


def parse_anchors(anchors: list) -> list[Event]:
    """Build Events from anchors given as dicts or as objects with the matching attributes."""

    def get(a, k):
        return a[k] if isinstance(a, dict) else getattr(a, k)

    return [Event(get(a, "event_type"), get(a, "event_name"), get(a, "master_sec")) for a in anchors]


def events_in_frame_window(
    events: list[Event], f_start: int, f_end: int, fps: float, recording_offset_sec: float,
    log_lag_sec: float = EVENT_LOG_LAG_SEC,
) -> list[Event]:
    """Events whose frame index falls in [f_start, f_end) on this perspective's timeline."""
    return [e for e in events if f_start <= e.frame_index(fps, recording_offset_sec, log_lag_sec) < f_end]


def replay_spans(
    events: list[Event], fps: float, recording_offset_sec: float, n_frames: int,
    log_lag_sec: float = EVENT_LOG_LAG_SEC,
) -> list[tuple[int, int]]:
    """Frame-index [start, end) spans covering goal-replay segments (non-live-gameplay)."""
    spans: list[tuple[int, int]] = []
    start: int | None = None
    for e in sorted(events, key=lambda x: x.master_sec):
        f = e.frame_index(fps, recording_offset_sec, log_lag_sec)
        if e.event_name == REPLAY_START:
            start = f
        elif e.event_name == REPLAY_END and start is not None:
            lo, hi = max(0, min(start, f)), min(n_frames, max(start, f))
            if hi > lo:
                spans.append((lo, hi))
            start = None
    if start is not None:
        lo = max(0, min(start, n_frames))
        if n_frames > lo:
            spans.append((lo, n_frames))
    return spans


def overlaps_any(f_start: int, f_end: int, spans: list[tuple[int, int]]) -> bool:
    """Whether [f_start, f_end) intersects any span."""
    return any(f_start < hi and lo < f_end for lo, hi in spans)


GOAL_LINE = 5120.0
BALL_RADIUS = 93.0


def physics_tracks(chunks: list[bytes]) -> tuple["np.ndarray", "np.ndarray"]:
    """Per-frame ball location ``(T, 3)`` and fastest car's speed ``(T,)`` from physics jsonl chunks."""
    import json

    import numpy as np

    ball, speed = [], []
    for raw in chunks:
        for line in raw.decode().splitlines():
            if not line.strip():
                continue
            f = json.loads(line)
            loc = (f.get("ball") or {}).get("location") or {"x": np.nan, "y": np.nan, "z": np.nan}
            ball.append([loc["x"], loc["y"], loc["z"]])
            vs = [np.linalg.norm([c["velocity"]["x"], c["velocity"]["y"], c["velocity"]["z"]])
                  for c in (f.get("cars") or []) if c.get("velocity")]
            speed.append(max(vs) if vs else np.nan)
    return np.asarray(ball, float), np.asarray(speed, float)


def kickoff_gos(speed: "np.ndarray", fps: float) -> list[int]:
    """Frames where the cars start moving after >= 2 s of all standing still (the kickoff countdown)."""
    out, run = [], 0
    for i, s in enumerate(speed < 50.0):
        if s:
            run += 1
        else:
            if run >= 2 * fps:
                out.append(i)
            run = 0
    return out


def goal_crossings(ball: "np.ndarray") -> list[int]:
    """Frames where the ball's centre first crosses a goal line."""
    import numpy as np

    inside = np.abs(ball[:, 1]) > GOAL_LINE + BALL_RADIUS
    return [i for i in range(1, len(inside)) if inside[i] and not inside[i - 1]]


def measure_log_lag(
    events: list[Event], ball: "np.ndarray", speed: "np.ndarray", fps: float, recording_offset_sec: float
) -> float | None:
    """This match's event-log lag in seconds, from its kickoff ends and goals; ``None`` if none are seen."""
    import numpy as np

    diffs = []
    for name, frames in (("KickoffEnded", kickoff_gos(speed, fps)), ("GoalScored", goal_crossings(ball))):
        logged = [e.frame_index(fps, recording_offset_sec, 0.0) for e in events if e.event_name == name]
        if logged:
            diffs += [(min(logged, key=lambda v: abs(v - f)) - f) / fps for f in frames]
    return float(np.median(diffs)) if diffs else None
