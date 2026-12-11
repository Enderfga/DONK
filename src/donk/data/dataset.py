"""RocketScienceDataset: load time-aligned 4-perspective clips of Rocket League matches."""

from __future__ import annotations

import json
import logging
import random
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from .actions import KeyVocab, tensorize_actions
from .clips import compute_clip_frame_indices, compute_stride
from .decode import decode_frames
from .events import Event, events_in_frame_window, overlaps_any, parse_anchors, replay_spans
from .schema import Index, MatchEntry
from .state import FrameState

if TYPE_CHECKING:
    import torch

logger = logging.getLogger(__name__)

N_PLAYERS = 4


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    """Split ``'s3://bucket/prefix'`` into ``('bucket', 'prefix')`` (prefix without stray slashes)."""
    bucket, _, prefix = uri[len("s3://") :].partition("/")
    return bucket, prefix.strip("/")


class _S3StreamReader:
    """A sequential, self-reconnecting binary file object over one S3 object."""

    _MAX_RECONNECTS = 8

    def __init__(self, client, bucket: str, key: str) -> None:
        self._client = client
        self._bucket = bucket
        self._key = key
        self._pos = 0
        self._reconnects = 0
        self._body = None
        self._open_body()

    def _open_body(self) -> None:
        kwargs: dict = {"Bucket": self._bucket, "Key": self._key}
        if self._pos:
            kwargs["Range"] = f"bytes={self._pos}-"
        self._body = self._client.get_object(**kwargs)["Body"]

    def _reconnect(self) -> None:


        self._reconnects += 1
        if self._reconnects > self._MAX_RECONNECTS:
            raise OSError(
                f"S3 shard read for s3://{self._bucket}/{self._key} failed after "
                f"{self._MAX_RECONNECTS} consecutive reconnects at byte {self._pos}"
            )
        logger.warning(
            "S3 stream reconnect %d/%d for s3://%s/%s at byte %d",
            self._reconnects, self._MAX_RECONNECTS, self._bucket, self._key, self._pos,
        )
        try:
            if self._body is not None:
                self._body.close()
        except Exception:
            pass
        self._open_body()

    def read(self, size: int = -1) -> bytes:
        if size is None or size < 0:
            out = bytearray()
            while True:
                chunk = self.read(4 * 1024 * 1024)
                if not chunk:
                    break
                out += chunk
            return bytes(out)
        buf = bytearray()
        while len(buf) < size:
            try:
                chunk = self._body.read(size - len(buf))
            except Exception:
                self._reconnect()
                continue
            if not chunk:
                break
            buf += chunk
            self._pos += len(chunk)
            self._reconnects = 0
        return bytes(buf)

    def close(self) -> None:
        try:
            if self._body is not None:
                self._body.close()
        except Exception:
            pass

    def __enter__(self) -> "_S3StreamReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _read_member(tar: tarfile.TarFile, member: "tarfile.TarInfo | str") -> bytes:
    """Read a tar member's bytes, raising if it is missing or not a regular file."""
    info = tar.getmember(member) if isinstance(member, str) else member
    f = tar.extractfile(info)
    if f is None:
        raise ValueError(f"tar member is not a readable file: {info.name}")
    return f.read()


def _parse_member(name: str) -> tuple[str, str]:
    """Split a tar member basename into (sample_key, field). The WebDataset key is everything before"""
    key, _, field = name.partition(".")
    return key, field


def _perspective_index(field: str) -> int | None:
    """Perspective index from a field like `p0.mp4`/`p3.jsonl`, or None for non-`p{i}` fields."""
    if not field.startswith("p") or "." not in field:
        return None
    head = field.split(".", 1)[0][1:]
    return int(head) if head.isdigit() else None


def chunk_key(match_id: str, chunk_idx: int) -> str:
    """WebDataset sample key for one (match, chunk)."""
    if "." in match_id:
        raise ValueError(f"match_id must not contain '.': {match_id!r}")
    return f"{match_id}_c{chunk_idx:05d}"


def parse_chunk_key(key: str) -> tuple[str, int] | None:
    """Inverse of `chunk_key`: `{match_id}_c{idx}` -> (match_id, idx), or None if not a chunk key."""
    base, sep, idx = key.rpartition("_c")
    if not sep or not base or not idx.isdigit():
        return None
    return base, int(idx)


@dataclass
class MatchClip:
    """One time-aligned within-chunk window of the selected perspectives of a match."""

    match_id: str
    chunk_idx: int
    clip_id: int
    perspectives: list[int]
    frame_indices: list[int]
    stride: int
    target_fps: int
    src_fps: float
    player_ids: list[int]
    teams: list[int]
    recording_offsets: list[float]
    metadata: list[dict]
    actions: "torch.Tensor"
    events: list[Event]
    frames: "torch.Tensor | None" = None
    physics: list[list[FrameState]] | None = None


    global_frame_indices: list[int] | None = None


    video_bytes: list[bytes] | None = None


    def decode_perspective(self, p: int, frame_size: tuple[int, int] | None = None) -> "torch.Tensor":
        """Decode selected perspective `p`'s carried video bytes to a (T, C, H, W) uint8 tensor."""
        if self.video_bytes is None:
            raise ValueError("clip carries no video_bytes; read it with carry_video=True")
        return decode_frames(self.video_bytes[p], self.frame_indices, frame_size)


@dataclass
class _ClipPlan:
    """A single planned within-chunk clip (computed from the index, before any bytes are read)."""

    clip_id: int
    chunk_idx: int
    local: list[int]
    g0: int
    g_end: int


@dataclass
class _MatchPlan:
    """Per-match constants: the full within-chunk clip plan + alignment metadata."""

    entry: MatchEntry
    plan: list[_ClipPlan]
    stride: int
    src_fps: float
    events: list[Event]
    meta: list[dict]
    replays: list[tuple[int, int]]


class RocketScienceDataset:
    def __init__(
        self,
        index_path: str | Path,
        vocab: KeyVocab | None = None,
        shard_root: str | None = None,
    ):
        self.index_path = Path(index_path)


        self.shard_root = shard_root
        self.root = self.index_path.parent
        self._s3_client = None
        self.vocab = vocab or KeyVocab.default_rl()

        self.index: Index = Index.load(self.index_path)
        self.matches: dict[str, MatchEntry] = {}

        self._chunk_pos: dict[str, dict[int, int]] = {}
        for e in self.index.entries:
            e.perspectives.sort(key=lambda p: p.player_id)
            self.matches[e.match_id] = e
            self._chunk_pos[e.match_id] = {e.chunk_id(pos): pos for pos in range(len(e.chunk_frames))}

    @classmethod
    def from_local(cls, path: str | Path, **kwargs) -> "RocketScienceDataset":
        """`path` may be the dataset directory (containing index.json) or the index.json itself."""
        path = Path(path)
        if path.is_dir():
            path = path / "index.json"
        if not path.exists():
            raise FileNotFoundError(f"No index at {path}.")
        return cls(path, **kwargs)

    @classmethod
    def from_hub(
        cls,
        repo_id: str,
        split: str | None = None,
        subdir: str | None = None,
        revision: str | None = None,
        shards: int | None = None,
        **kwargs,
    ) -> "RocketScienceDataset":
        """Download one split of a dataset repo from the HuggingFace Hub and load it (random access)."""
        from huggingface_hub import snapshot_download

        prefix = subdir if subdir is not None else (split if split is not None else "data")

        if shards is None:

            local = snapshot_download(
                repo_id, repo_type="dataset", revision=revision, allow_patterns=[f"{prefix}/*"]
            )
            return cls.from_local(Path(local) / prefix, **kwargs)

        if shards < 1:
            raise ValueError(f"shards must be >= 1 (or None for all), got {shards}")

        index_local = snapshot_download(
            repo_id, repo_type="dataset", revision=revision, allow_patterns=[f"{prefix}/index.json"]
        )
        index = Index.load(Path(index_local) / prefix / "index.json")
        keep_shards = sorted({e.shard for e in index.entries})[:shards]
        local = snapshot_download(
            repo_id,
            repo_type="dataset",
            revision=revision,
            allow_patterns=[f"{prefix}/index.json", *(f"{prefix}/{s}" for s in keep_shards)],
        )
        ds = cls.from_local(Path(local) / prefix, **kwargs)
        ds._restrict_to_shards(set(keep_shards))
        return ds

    def _restrict_to_shards(self, keep_shards: set[str]) -> None:
        """Drop every match whose shard is not in `keep_shards` (used by `from_hub(shards=...)`)."""
        self.index.entries = [e for e in self.index.entries if e.shard in keep_shards]
        self.index.total_samples = len(self.index.entries)
        self.matches = {mid: e for mid, e in self.matches.items() if e.shard in keep_shards}
        self._chunk_pos = {mid: p for mid, p in self._chunk_pos.items() if mid in self.matches}

    def match_ids(self) -> list[str]:
        return list(self.matches)


    def max_clip_frames(self, target_fps: int) -> int:
        """Longest ``clip_len`` (in ``target_fps`` frames) that fits inside a single chunk of at"""
        best = 0
        for entry in self.matches.values():
            if not entry.chunk_frames or not entry.perspectives:
                continue
            duration = entry.perspectives[0].duration
            if duration <= 0:
                continue
            src_fps = sum(entry.chunk_frames) / duration
            try:
                stride = compute_stride(src_fps, target_fps)
            except ValueError:
                continue
            best = max(best, (max(entry.chunk_frames) - 1) // stride + 1)
        return best

    def _plan_match(self, entry: MatchEntry, clip_len: int, target_fps: int) -> _MatchPlan:
        """Enumerate every within-chunk clip of a match; a clip whose span exceeds the largest"""
        persp = entry.perspectives
        total = sum(entry.chunk_frames)
        for p in persp:
            if p.frames != total:
                raise ValueError(
                    f"{entry.match_id}: perspective {p.player_id} has {p.frames} frames != "
                    f"sum(chunk_frames)={total}"
                )
        src_fps = total / persp[0].duration
        stride = compute_stride(src_fps, target_fps)


        span = (clip_len - 1) * stride + 1
        biggest = max(entry.chunk_frames)
        if span > biggest:
            raise ValueError(
                f"{entry.match_id}: a clip_len={clip_len} clip @ {target_fps}fps spans {span} source "
                f"frames, but a clip must fit in one chunk (largest is {biggest} frames). "
                f"Reduce clip_len or raise target_fps."
            )

        offsets = [0]
        for f in entry.chunk_frames:
            offsets.append(offsets[-1] + f)

        plan: list[_ClipPlan] = []
        cid = 0
        for c, n_frames in enumerate(entry.chunk_frames):
            chunk_clips, _ = compute_clip_frame_indices(n_frames, src_fps, clip_len, target_fps)
            for local in chunk_clips:
                g0 = offsets[c] + local[0]
                g_end = offsets[c] + local[-1] + stride
                plan.append(_ClipPlan(cid, c, local, g0, g_end))
                cid += 1

        events_all = parse_anchors(persp[0].anchors)
        replays = replay_spans(events_all, src_fps, persp[0].recording_offset_sec, total)
        return _MatchPlan(entry, plan, stride, src_fps, events_all, [p.model_dump() for p in persp], replays)

    @staticmethod
    def _select_plan(
        mp: _MatchPlan, exclude_replays: bool, clip_ids: list[int] | None, max_clips: int | None
    ) -> list[_ClipPlan]:
        """Apply clip_ids / exclude_replays / max_clips to a match's clip plan. `clip_ids` selects by"""
        want = set(clip_ids) if clip_ids is not None else None
        out: list[_ClipPlan] = []
        for cp in mp.plan:
            if want is not None and cp.clip_id not in want:
                continue
            if exclude_replays and overlaps_any(cp.g0, cp.g_end, mp.replays):
                continue
            out.append(cp)
            if max_clips is not None and len(out) >= max_clips:
                break
        return out

    @staticmethod
    def _select_perspectives(perspective: str | int, n: int, rng: "random.Random") -> list[int]:
        """Resolve the `perspective` selector to a list of source-perspective indices."""
        if isinstance(perspective, int):
            if not 0 <= perspective < n:
                raise ValueError(f"perspective index {perspective} out of range [0,{n})")
            return [perspective]
        if perspective == "all":
            return list(range(n))
        if perspective == "random":
            return [rng.randrange(n)]
        if isinstance(perspective, str) and perspective.startswith("player"):
            k = int(perspective.removeprefix("player")) - 1
            if not 0 <= k < n:
                raise ValueError(f"{perspective!r} out of range (have {n} players)")
            return [k]
        raise ValueError(f"Invalid perspective {perspective!r}; use 'all', 'random', 'playerK', or int")


    def _assemble(
        self, mp: _MatchPlan, cp: _ClipPlan, chunk: list[dict], sel: list[int],
        target_fps: int, decode: bool, frame_size, action_fps: int | None = None,
        carry_video: bool = False,
    ) -> MatchClip:
        """Build a MatchClip for `cp` from a single chunk's bytes. `chunk[i]` is"""
        import torch

        persp = mp.entry.perspectives
        clip_len = len(cp.local)
        l0, l_end = cp.local[0], cp.local[-1] + mp.stride

        if action_fps is None:
            act_fps, n_action_steps = target_fps, clip_len
        else:
            if action_fps < target_fps or action_fps % target_fps != 0:
                raise ValueError(
                    f"action_fps ({action_fps}) must be a positive integer multiple of "
                    f"target_fps ({target_fps})"
                )
            act_fps, n_action_steps = action_fps, clip_len * (action_fps // target_fps)

        per_actions = []
        for i in sel:


            a = tensorize_actions(
                chunk[i]["lines"][l0:l_end], self.vocab, mp.src_fps, act_fps, keep_last_partial=True
            )


            if a.shape[0] < n_action_steps:
                a = torch.cat([a, a[-1:].expand(n_action_steps - a.shape[0], -1)], dim=0)
            if a.shape[0] != n_action_steps:
                raise ValueError(
                    f"{mp.entry.match_id} clip {cp.clip_id}: {a.shape[0]} action steps != {n_action_steps}"
                )
            per_actions.append(a)
        actions = torch.stack(per_actions, dim=0)

        frames = None
        if decode:
            frames = torch.stack([decode_frames(chunk[i]["video"], cp.local, frame_size) for i in sel], dim=0)
            if frames.shape[1] != clip_len:
                raise ValueError(
                    f"{mp.entry.match_id} clip {cp.clip_id}: decoded {frames.shape[1]} != {clip_len}"
                )

        physics = None
        if all(chunk[i].get("physics") is not None for i in sel):
            physics = [[json.loads(chunk[i]["physics"][f]) for f in cp.local] for i in sel]

        offs = [p.recording_offset_sec for p in persp]
        return MatchClip(
            match_id=mp.entry.match_id,
            chunk_idx=cp.chunk_idx,
            clip_id=cp.clip_id,
            perspectives=list(sel),
            frame_indices=cp.local,
            stride=mp.stride,
            target_fps=target_fps,
            src_fps=mp.src_fps,
            player_ids=[persp[i].player_id for i in sel],
            teams=[persp[i].team for i in sel],
            recording_offsets=[offs[i] for i in sel],
            metadata=[mp.meta[i] for i in sel],
            actions=actions,
            events=events_in_frame_window(mp.events, cp.g0, cp.g_end, mp.src_fps, offs[sel[0]]),
            frames=frames,
            physics=physics,
            global_frame_indices=[cp.g0 + (li - cp.local[0]) for li in cp.local],
            video_bytes=[chunk[i]["video"] for i in sel] if carry_video else None,
        )


    def _chunk_position(self, match_id: str, orig: int) -> int | None:
        """Position in `chunk_frames` of the chunk with original source index `orig`, or None."""
        return self._chunk_pos.get(match_id, {}).get(orig)

    def _read_chunk(self, tar: tarfile.TarFile, entry: MatchEntry, ci: int) -> list[dict]:
        """Read one chunk's perspectives (`{"video", "lines"}`, optional `"physics"`) from an open tar."""
        key = chunk_key(entry.match_id, entry.chunk_id(ci))


        members = {Path(m.name).name: m for m in tar.getmembers() if m.isfile()}

        def _member(name: str) -> tarfile.TarInfo:
            m = members.get(name)
            if m is None:
                raise ValueError(f"{entry.match_id}: tar member missing: {name}")
            return m

        out = []
        for i in range(entry.n_players):
            part = {
                "video": _read_member(tar, _member(f"{key}.p{i}.mp4")),
                "lines": _read_member(tar, _member(f"{key}.p{i}.jsonl")).splitlines(),
            }
            phys_name = f"{key}.p{i}.physics.jsonl"
            if phys_name in members:
                part["physics"] = _read_member(tar, members[phys_name]).splitlines()
            out.append(part)
        return out


    def load_match(
        self,
        match_id: str,
        clip_len: int = 16,
        target_fps: int = 10,
        exclude_replays: bool = False,
        decode: bool = True,
        max_clips: int | None = None,
        perspective: str | int = "all",
        frame_size: tuple[int, int] | None = None,
        seed: int = 0,
        clip_ids: list[int] | None = None,
        action_fps: int | None = None,
    ) -> list[MatchClip]:
        """Random access: build the requested clips, reading only the chunks they need."""
        entry = self.matches[match_id]
        rng = random.Random(seed)
        mp = self._plan_match(entry, clip_len, target_fps)
        selected = self._select_plan(mp, exclude_replays, clip_ids, max_clips)

        needed = sorted({cp.chunk_idx for cp in selected})
        chunks: dict[int, list[dict]] = {}
        if needed:
            if self.shard_root is not None and str(self.shard_root).startswith("s3://"):
                raise NotImplementedError(
                    "load_match (random access) needs seekable local shards; with an s3:// "
                    "shard_root use iter_clips (streaming) instead."
                )
            with tarfile.open(self.root / entry.shard, "r") as tar:
                for ci in needed:
                    chunks[ci] = self._read_chunk(tar, entry, ci)

        out = []
        for cp in selected:
            sel = self._select_perspectives(perspective, entry.n_players, rng)
            out.append(
                self._assemble(mp, cp, chunks[cp.chunk_idx], sel, target_fps, decode, frame_size, action_fps)
            )
        return out

    def iter_clips(
        self,
        clip_len: int = 16,
        target_fps: int = 10,
        exclude_replays: bool = False,
        decode: bool = True,
        perspective: str | int = "all",
        frame_size: tuple[int, int] | None = None,
        seed: int = 0,
        action_fps: int | None = None,
        carry_video: bool = False,
    ) -> Iterator[MatchClip]:
        """Stream shards, yielding one decoded clip at a time (each sample = one (match, chunk))."""
        rng = random.Random(seed)
        plans: dict[str, _MatchPlan] = {}
        failed: set[str] = set()
        for shard in sorted({e.shard for e in self.index.entries}):
            yield from self._stream_shard(
                shard,
                plans,
                failed,
                clip_len,
                target_fps,
                exclude_replays,
                decode,
                perspective,
                frame_size,
                rng,
                action_fps,
                carry_video,
            )

    def _s3(self):
        """A lazily-created, retrying S3 client (one per dataset instance / DataLoader worker)."""
        if self._s3_client is None:
            import os

            import boto3
            from botocore.config import Config

            self._s3_client = boto3.client(
                "s3",
                region_name=os.environ.get("AWS_REGION"),
                config=Config(retries={"max_attempts": 10, "mode": "adaptive"}),
            )
        return self._s3_client

    def _open_shard_stream(self, shard: str):
        """A binary, sequentially-read file object for one shard (local file or S3 stream)."""
        root = self.shard_root
        if root is not None and str(root).startswith("s3://"):
            bucket, prefix = _parse_s3_uri(str(root))
            key = f"{prefix}/{shard}" if prefix else shard
            return _S3StreamReader(self._s3(), bucket, key)
        base = Path(root) if root is not None else self.root
        return open(base / shard, "rb")

    def _stream_shard(
        self,
        shard,
        plans,
        failed,
        clip_len,
        target_fps,
        exclude_replays,
        decode,
        perspective,
        frame_size,
        rng,
        action_fps=None,
        carry_video=False,
    ) -> Iterator[MatchClip]:
        def emit(key: str, parts: dict[int, dict]) -> Iterator[MatchClip]:
            parsed = parse_chunk_key(key)
            if parsed is None:
                return
            match_id, orig = parsed
            entry = self.matches.get(match_id)
            if entry is None or match_id in failed:
                return
            mp = plans.get(match_id)
            if mp is None:


                try:
                    mp = plans[match_id] = self._plan_match(entry, clip_len, target_fps)
                except ValueError as err:
                    failed.add(match_id)
                    logger.warning("Skipping match %s while streaming: %s", match_id, err)
                    return
            pos = self._chunk_position(match_id, orig)
            if pos is None:
                return


            try:
                chunk = [self._require_part(parts, i) for i in range(entry.n_players)]
                clips = []
                for cp in mp.plan:
                    if cp.chunk_idx != pos:
                        continue
                    if exclude_replays and overlaps_any(cp.g0, cp.g_end, mp.replays):
                        continue
                    sel = self._select_perspectives(perspective, entry.n_players, rng)
                    clips.append(
                        self._assemble(
                            mp, cp, chunk, sel, target_fps, decode, frame_size, action_fps, carry_video
                        )
                    )
            except (ValueError, IndexError, KeyError, RuntimeError, OSError) as err:
                logger.warning("Skipping chunk %s c%05d while streaming: %s", match_id, orig, err)
                return
            yield from clips

        cur_key: str | None = None
        parts: dict[int, dict] = {}
        fileobj = self._open_shard_stream(shard)
        try:
            with tarfile.open(fileobj=fileobj, mode="r|*") as tar:
                for m in tar:
                    if not m.isfile():
                        continue
                    key, field = _parse_member(Path(m.name).name)
                    if key != cur_key:
                        if cur_key is not None:
                            yield from emit(cur_key, parts)
                        cur_key, parts = key, {}
                    i = _perspective_index(field)
                    if i is None:
                        continue
                    if field.endswith(".mp4"):
                        parts.setdefault(i, {})["video"] = _read_member(tar, m)
                    elif field.endswith(".physics.jsonl"):
                        parts.setdefault(i, {})["physics"] = _read_member(tar, m).splitlines()
                    elif field.endswith(".jsonl"):
                        parts.setdefault(i, {})["lines"] = _read_member(tar, m).splitlines()
                if cur_key is not None:
                    yield from emit(cur_key, parts)
        finally:
            fileobj.close()

    @staticmethod
    def _require_part(parts: dict[int, dict], i: int) -> dict:
        part = parts.get(i)
        if not part or "video" not in part or "lines" not in part:
            raise ValueError(f"chunk sample missing perspective {i} (have {sorted(parts)})")
        return part
