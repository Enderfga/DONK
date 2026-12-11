"""Evaluation-side long-clip loader: spans multiple consecutive chunks while avoiding goal replays."""

from __future__ import annotations

import json
import logging
import random
import re
import tarfile
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from itertools import count
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from donk.data.actions import KeyVocab, tensorize_actions
from donk.data.batch import VideoActionBatch
from donk.data.decode import decode_frames
from donk.data.events import (
    EVENT_LOG_LAG_SEC, measure_log_lag, parse_anchors, physics_tracks, replay_spans,
)
from donk.data.physics_tensor import perspective_to_tensor
from donk.data.training_loader import ClipMeta, _rank_and_world_size
from donk.world_model.actions_config import ActionTensors

logger = logging.getLogger(__name__)

DEFAULT_REPLAY_PAD_SEC = 3.0

DEFAULT_MAX_WINDOWS_PER_MATCH = 4


def rl_manifest_clip_id(entry: dict) -> str:
    """The name of one RL manifest window: ``<match_id>__s<start>`` (``[A-Za-z0-9._-]`` only)."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", f"{entry['match_id']}__s{int(entry['start'])}")


@dataclass
class LongManifestClipMeta(ClipMeta):
    """``ClipMeta`` of an RL manifest window's row, plus the window's name (``rl_manifest_clip_id``)."""

    manifest_id: str = ""


MAX_LAG_DEVIATION_SEC = 1.0


def replay_free_windows(
    entry: dict, clip_len: int, replay_pad_sec: float = DEFAULT_REPLAY_PAD_SEC,
    log_lag_sec: float = EVENT_LOG_LAG_SEC,
) -> list[int]:
    """Return all non-overlapping, chunk-aligned start frames in a match that avoid goal replays."""
    persp = entry["perspectives"][0]
    chunk_frames: list[int] = entry["chunk_frames"]
    total = sum(chunk_frames)
    spans = replay_spans(
        parse_anchors(persp["anchors"]), persp["fps"], persp["recording_offset_sec"], total, log_lag_sec
    )
    pad = int(round(replay_pad_sec * persp["fps"]))
    spans = [(max(0, lo - pad), min(total, hi + pad)) for lo, hi in spans]

    offsets, acc = [], 0
    for f in chunk_frames:
        offsets.append(acc)
        acc += f

    out: list[int] = []
    next_free = 0
    for start in offsets:
        if start < next_free or start + clip_len > total:
            continue
        if any(start < hi and lo < start + clip_len for lo, hi in spans):
            continue
        out.append(start)
        next_free = start + clip_len
    return out


class _LongClipIterable(IterableDataset):
    """Stream fixed-length multi-chunk clips sharded by (rank, worker), views contiguous per group."""

    def __init__(
        self,
        index_path: str | Path,
        shard_root: str | Path | None,
        clip_len: int,
        n_players: int,
        vocab: KeyVocab,
        action_config,
        frame_size: tuple[int, int] | None,
        seed: int,
        infinite: bool,
        replay_pad_sec: float = DEFAULT_REPLAY_PAD_SEC,
        max_windows_per_match: int = DEFAULT_MAX_WINDOWS_PER_MATCH,
        match_shard: tuple[int, int] | None = None,
        manifest: list[dict] | None = None,
    ):

        index_path = Path(index_path)
        self.index_path = index_path / "index.json" if index_path.is_dir() else index_path
        if not self.index_path.is_file():
            raise FileNotFoundError(f"Test index not found: {self.index_path}")
        self.shard_root = str(shard_root) if shard_root is not None else None
        self.clip_len = clip_len
        self.n_players = n_players
        self.vocab = vocab
        self.action_config = action_config
        self.frame_size = frame_size
        self.seed = seed
        self.infinite = infinite
        self.replay_pad_sec = replay_pad_sec
        self.max_windows_per_match = max_windows_per_match

        if match_shard is not None and not 0 <= match_shard[0] < match_shard[1]:
            raise ValueError(f"match_shard (k, n) needs 0 <= k < n, got {match_shard}")
        self.match_shard = match_shard


        if manifest is not None:
            if match_shard is not None:
                raise ValueError("manifest and match_shard are exclusive: the manifest already fixes the clips")
            bad = sorted({int(e["clip_len"]) for e in manifest} - {clip_len})
            if bad:
                raise ValueError(f"manifest windows of {bad} frames, this eval's clips are {clip_len} frames: "
                                 "export the manifest for this --n-context-frames / --num-unrolled-frames")
            short = [e["match_id"] for e in manifest if int(e.get("n_players", n_players)) < n_players]
            if short:
                raise ValueError(f"{len(short)} manifest window(s) have fewer than {n_players} players, e.g. {short[0]}")
        self.manifest = manifest

        self._rank, self._world_size = _rank_and_world_size()

    def _my_entries(self, entries: list[dict]) -> list[dict]:
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info is not None else (0, 1)
        return entries[self._rank :: self._world_size][wid::nw]

    def _match_lag(self, entry: dict, phys: list[list[bytes]]) -> float | None:
        """This match's event-log lag, measured on perspective 0's physics; ``None`` = do not use it."""
        p = entry["perspectives"][0]
        if not phys or not phys[0]:
            return EVENT_LOG_LAG_SEC
        ball, speed = physics_tracks(phys[0])
        lag = measure_log_lag(parse_anchors(p["anchors"]), ball, speed, p["fps"], p["recording_offset_sec"])
        if lag is None:
            return EVENT_LOG_LAG_SEC
        if abs(lag - EVENT_LOG_LAG_SEC) > MAX_LAG_DEVIATION_SEC:
            logger.warning("match %s: event log lags the physics by %.2f s, expected ~%.1f; skipping it",
                           entry["match_id"], lag, EVENT_LOG_LAG_SEC)
            return None
        return lag

    def _resolve_local_shard(self, shard_rel: str) -> Path:
        candidates: list[Path] = []
        if self.shard_root is not None:
            root = Path(self.shard_root)
            candidates.extend([root / shard_rel, root / Path(shard_rel).name])
        candidates.extend([
            self.index_path.parent / shard_rel,
            self.index_path.parent / Path(shard_rel).name,
            self.index_path.parent.parent / shard_rel,
        ])
        for cand in candidates:
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"Could not locate shard {shard_rel!r} under {[str(c) for c in candidates]}")

    def _read_match(
        self, entry: dict
    ) -> tuple[list[list[bytes]], list[list[bytes]], list[list[bytes]]] | None:
        """Collect per-perspective (mp4, action jsonl, physics jsonl) chunks for one match in order."""
        vids: list[list[bytes]] = [[] for _ in range(self.n_players)]
        acts: list[list[bytes]] = [[] for _ in range(self.n_players)]
        phys: list[list[bytes]] = [[] for _ in range(self.n_players)]

        def _consume_tar(tar: tarfile.TarFile) -> None:
            for m in tar:
                base = m.name.rsplit("/", 1)[-1]
                if entry["match_id"] not in m.name and entry["match_id"] not in base:
                    continue
                _, _, field = base.partition(".p")
                if not field:
                    continue
                p_str, _, ext = field.partition(".")
                p = int(p_str)
                if p >= self.n_players:
                    continue

                bucket_list = (
                    vids if ext == "mp4"
                    else phys if ext == "physics.jsonl"
                    else acts if ext == "jsonl"
                    else None
                )
                if bucket_list is None:
                    continue
                extracted = tar.extractfile(m)
                if extracted is not None:
                    bucket_list[p].append(extracted.read())

        if self.shard_root is not None and self.shard_root.startswith("s3://"):
            import boto3

            bucket, _, prefix = self.shard_root[5:].partition("/")
            key = f"{prefix.rstrip('/')}/{entry['shard']}"
            obj = boto3.client("s3").get_object(Bucket=bucket, Key=key)
            try:
                with tarfile.open(fileobj=obj["Body"], mode="r|*") as tar:
                    _consume_tar(tar)
            finally:
                obj["Body"].close()
        else:
            local_shard = self._resolve_local_shard(entry["shard"])
            with tarfile.open(local_shard, mode="r:*") as tar:
                _consume_tar(tar)


        want = len(vids[0]) if vids[0] else 0
        if not want:
            return None
        if any(len(x[p]) != want for x in (vids, acts, phys) for p in range(self.n_players)):
            return None
        return vids, acts, phys

    def _make_samples(
        self, entry: dict, vids: list[list[bytes]], acts: list[list[bytes]],
        phys: list[list[bytes]], start: int
    ) -> list[dict[str, Any]] | None:
        """Assemble n_players contiguous per-perspective samples for a single window."""
        chunk_frames: list[int] = entry["chunk_frames"]
        src_fps = entry["perspectives"][0]["fps"]

        offsets, acc = [], 0
        for f in chunk_frames:
            offsets.append(acc)
            acc += f

        c0 = max(c for c, off in enumerate(offsets) if off <= start)
        end = start + self.clip_len
        c1 = c0
        while c1 + 1 < len(chunk_frames) and offsets[c1] + chunk_frames[c1] < end:
            c1 += 1
        if c1 >= len(vids[0]):
            return None

        local0 = start - offsets[c0]

        frames_states: list[list[dict] | None] = []
        for p in range(self.n_players):
            fs = None
            if phys[p]:
                plines = b"".join(phys[p][c0 : c1 + 1]).decode().splitlines()
                fs = [json.loads(x) for x in plines[local0 : local0 + self.clip_len]]
                if len(fs) != self.clip_len:
                    fs = None
            frames_states.append(fs)
        out: list[dict[str, Any]] = []
        for p in range(self.n_players):
            frames = torch.cat(
                [decode_frames(vids[p][c], list(range(chunk_frames[c])), self.frame_size)
                 for c in range(c0, c1 + 1)]
            )[local0 : local0 + self.clip_len]
            if frames.shape[0] != self.clip_len:
                return None
            lines = b"".join(acts[p][c0 : c1 + 1]).decode().splitlines()
            keys = tensorize_actions(
                lines, self.vocab, source_fps=src_fps, target_fps=int(src_fps),
                keep_last_partial=True,
            )[local0 : local0 + self.clip_len]
            if keys.shape[0] != self.clip_len:
                return None

            state = None
            if frames_states[p] is not None:
                state = perspective_to_tensor(frames_states[p])
            out.append({
                "video": frames,
                "keys": keys,
                "physics": state,
                "meta": ClipMeta(
                    match_id=entry["match_id"], perspective=p,
                    player_id=entry["perspectives"][p]["player_id"],
                    clip_id=start, chunk_idx=c0, frame_indices=[start, start + self.clip_len],
                ),
            })
        return out

    def select_windows(self, entry: dict, phys: list[list[bytes]], cap: bool = True) -> list[int] | None:
        """This match's eval windows (start frames), or ``None`` if the match is not to be used."""
        lag = self._match_lag(entry, phys)
        if lag is None:
            return None
        windows = replay_free_windows(entry, self.clip_len, self.replay_pad_sec, lag)
        if cap and 0 < self.max_windows_per_match < len(windows):
            idx = np.linspace(0, len(windows) - 1, self.max_windows_per_match)
            windows = [windows[int(round(j))] for j in idx]
        return windows

    def _iter_manifest(self) -> Iterator[dict[str, Any]]:
        """The manifest's windows on this (rank, worker): ``manifest[rank::world][worker::workers]``."""
        assert self.manifest is not None
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info is not None else (0, 1)
        mine = self.manifest[self._rank :: self._world_size][wid::nw]
        index = {e["match_id"]: e for e in json.loads(self.index_path.read_text())["entries"]}
        by_match: dict[str, list[dict]] = {}
        for w in mine:
            by_match.setdefault(w["match_id"], []).append(w)
        for match_id, wins in by_match.items():
            entry = index.get(match_id)
            if entry is None:
                raise ValueError(f"manifest match {match_id} is not in the test index {self.index_path}")
            read = self._read_match(entry)
            if read is None:
                raise ValueError(f"manifest match {match_id}: its shard's members are missing or misaligned")
            vids, acts, phys = read


            clean = self.select_windows(entry, phys, cap=False)
            for w in wins:
                start = int(w["start"])
                if clean is None or start not in clean:
                    raise ValueError(f"manifest window {rl_manifest_clip_id(w)} is no longer a replay-free "
                                     "window of its match (lag or index changed?)")
                samples = self._make_samples(entry, vids, acts, phys, start)
                if samples is None:
                    raise ValueError(f"manifest window {rl_manifest_clip_id(w)} cannot be assembled")
                mid = rl_manifest_clip_id(w)
                for smp in samples:
                    smp["meta"] = LongManifestClipMeta(**asdict(smp["meta"]), manifest_id=mid)
                yield from samples

    def _entries(self) -> list[dict]:
        entries = json.loads(self.index_path.read_text())["entries"]
        entries = [e for e in entries if e["n_players"] >= self.n_players]
        if self.match_shard is not None:
            k, n = self.match_shard
            entries = entries[k::n]
        return entries

    def __iter__(self) -> Iterator[dict[str, Any]]:
        if self.manifest is not None:
            yield from self._iter_manifest()
            return
        mine = self._my_entries(self._entries())
        for epoch in count():
            order = list(range(len(mine)))
            random.Random(f"{self.seed}:{epoch}").shuffle(order)
            for i in order:
                entry = mine[i]

                read = self._read_match(entry)
                if read is None:
                    continue
                vids, acts, phys = read

                windows = self.select_windows(entry, phys)
                if not windows:
                    continue
                for start in windows:
                    samples = self._make_samples(entry, vids, acts, phys, start)
                    if samples is not None:
                        yield from samples
            if not self.infinite:
                return


def _collate(samples: list[dict[str, Any]], action_config) -> tuple[VideoActionBatch, list[ClipMeta]]:
    video = torch.stack([s["video"] for s in samples])
    n = video.shape[0]
    actions = ActionTensors(config=action_config, batch_size=n)
    actions.key_presses = torch.stack([s["keys"] for s in samples]).to(torch.int32)
    n_steps = actions.key_presses.shape[1]
    actions.mouse_movements = torch.zeros((n, n_steps, 2), dtype=torch.float32)
    actions.game_mouse_sensitivity = torch.full((n,), float("nan"), dtype=torch.float32)

    ph = [s.get("physics") for s in samples]
    physics = torch.stack(ph, dim=0) if all(x is not None for x in ph) else None
    return (
        VideoActionBatch(video=video, actions=actions, physics=physics),
        [s["meta"] for s in samples],
    )


def create_long_eval_loader(
    *,
    index_path: str | Path,
    shard_root: str | Path | None = None,
    clip_len: int,
    n_players: int,
    batch_size: int,
    valid_keys: list[str],
    action_config,
    frame_size: tuple[int, int] | None,
    num_workers: int = 2,
    seed: int = 38,
    infinite: bool = True,
    replay_pad_sec: float = DEFAULT_REPLAY_PAD_SEC,
    max_windows_per_match: int = DEFAULT_MAX_WINDOWS_PER_MATCH,
    match_shard: tuple[int, int] | None = None,
    manifest: list[dict] | None = None,
) -> DataLoader:
    """Multi-chunk replay-free evaluation loader. ``batch_size`` counts match groups (each group has ``n_players`` views)."""
    dataset = _LongClipIterable(
        index_path=index_path, shard_root=shard_root, clip_len=clip_len, n_players=n_players,
        vocab=KeyVocab(tuple(valid_keys)), action_config=action_config, frame_size=frame_size,
        seed=seed, infinite=infinite and manifest is None, replay_pad_sec=replay_pad_sec,
        max_windows_per_match=max_windows_per_match, match_shard=match_shard,
        manifest=manifest,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size * n_players,
        num_workers=num_workers,
        collate_fn=lambda s: _collate(s, action_config),
        pin_memory=True,

        drop_last=manifest is None,
    )
