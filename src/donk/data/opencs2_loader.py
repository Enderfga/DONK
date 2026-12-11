"""DataLoader over the OpenCS2 (Counter-Strike 2) WebDataset shards, yielding DONK-ready batches."""

from __future__ import annotations

import io
import json
import random
import re
import tarfile
import time
from dataclasses import dataclass
from typing import Any, Iterator

import boto3
import numpy as np
import torch
from botocore.config import Config
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from donk.data.batch import VideoActionBatch
from donk.data.decode import decode_frames
from donk.data.training_loader import ClipMeta, _collate
from donk.world_model.actions_config import ActionConfig, ActionTensors, stack_action_tensors


CS2_KEYS = [
    "attack", "attack2", "back", "duck", "forward", "jump", "look_at_weapon",
    "move_left", "move_right", "reload", "score", "speed", "use",
]
N_KEYS = len(CS2_KEYS)


_MP4, _ACT, _META = "mp4", "action.npy", "meta.json"


_SHARD_READ_TRIES = 4


def pair_identity(meta: dict) -> tuple[str, str, int, tuple[str, ...]]:
    """What names one paired sample: ``(match, round, start_tick, steamids)``."""
    return (str(meta["match"]), str(meta["round"]), int(meta["start_tick"]),
            tuple(str(s) for s in meta["steamids"]))


def manifest_clip_id(entry: dict) -> str:
    """The name of one manifest window: ``<match>__<round>__<start_tick>__<steamid0>-<steamid1>__s<start>``."""
    match, rnd, tick, steamids = pair_identity(entry)
    name = f"{match}__{rnd}__{tick}__{'-'.join(steamids)}__s{int(entry['start'])}"
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


@dataclass
class ManifestClipMeta(ClipMeta):
    """``ClipMeta`` of a manifest window's row, plus the window's name (``manifest_clip_id``)."""

    manifest_id: str = ""


class _StartOutOfRange(ValueError):
    """A manifest's window start does not fit the sample it names (wrong clip length or a repack)."""


class _ManifestStart(random.Random):
    """Stands in for the window RNG: ``randint`` returns the start the manifest recorded."""

    def __init__(self, start: int):
        super().__init__(0)
        self.start = int(start)

    def randint(self, a: int, b: int) -> int:
        if not a <= self.start <= b:
            raise _StartOutOfRange(f"recorded start {self.start} outside [{a}, {b}]")
        return self.start


def _rank_world() -> tuple[int, int]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return 0, 1


def _s3():
    return boto3.client(
        "s3", config=Config(max_pool_connections=32, retries={"max_attempts": 6, "mode": "adaptive"})
    )


def list_shards(bucket: str, prefix: str) -> list[str]:
    """All ``.tar`` shard keys under ``s3://bucket/<prefix>`` (sorted for a deterministic split)."""
    cli = _s3()
    keys: list[str] = []
    for one_prefix in prefix.split(","):
        one_prefix = one_prefix.strip()
        if not one_prefix:
            continue
        for page in cli.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=one_prefix):
            for o in page.get("Contents", []):
                if o["Key"].endswith(".tar"):
                    keys.append(o["Key"])
    return sorted(keys)


class OpenCS2WebDataset(IterableDataset):
    """Streams OpenCS2 WDS shards from S3, one ``clip_len``-frame window per clip."""

    def __init__(
        self,
        bucket: str,
        prefix: str,
        action_config: ActionConfig,
        clip_len: int,
        frame_size: tuple[int, int],
        seed: int = 0,
        shuffle_shards: bool = True,
        infinite: bool = True,
        world_state_prefix: str | None = None,
        clip_fps: int = 30,
        n_players: int = 1,
        manifest: list[dict] | None = None,
    ):
        super().__init__()


        if n_players not in (1, 2):
            raise ValueError(f"opencs2 loader: n_players must be 1 or 2, got {n_players}")
        self.n_players = n_players


        self.world_state_prefix = world_state_prefix
        self.clip_fps = clip_fps
        self._world_cache: dict[str, dict[str, np.ndarray]] = {}
        self.bucket = bucket
        self.action_config = action_config
        self.clip_len = clip_len
        self.frame_size = frame_size
        self.seed = seed
        self.shuffle_shards = shuffle_shards
        self.infinite = infinite


        self.rank, self.world = _rank_world()


        self.manifest = None if manifest is None else self._check_manifest(manifest)
        if self.manifest is not None:
            self.all_shards = list(dict.fromkeys(e["shard"] for e in self.manifest))
            return
        self.all_shards = list_shards(bucket, prefix)
        if not self.all_shards:
            raise RuntimeError(f"No .tar shards under s3://{bucket}/{prefix}")

    def _check_manifest(self, manifest: list[dict]) -> list[dict]:
        """Refuse a manifest that cannot give this loader exactly its clips (before any worker starts)."""
        if not manifest:
            raise ValueError("opencs2 loader: the manifest has no entries")
        seen: set[tuple] = set()
        for e in manifest:
            if int(e["clip_len"]) != self.clip_len:
                raise ValueError(
                    f"opencs2 loader: manifest clips are {e['clip_len']} frames, this eval reads "
                    f"{self.clip_len}; export the manifest for this clip length")
            if "fps" in e and int(e["fps"]) != self.clip_fps:
                raise ValueError(f"opencs2 loader: manifest fps {e['fps']} != clip_fps {self.clip_fps}")
            key = (e["shard"], pair_identity(e))
            if key in seen:
                raise ValueError(f"opencs2 loader: manifest lists {key} twice")
            seen.add(key)
        return [dict(e) for e in manifest]

    def _my_shards(self, epoch: int) -> list[str]:
        rank, world = self.rank, self.world
        wi = get_worker_info()
        worker_id = wi.id if wi else 0
        num_workers = wi.num_workers if wi else 1


        consumer_id = rank * num_workers + worker_id
        n_consumers = world * num_workers
        shards = self.all_shards[consumer_id::n_consumers]
        if self.shuffle_shards:
            random.Random(self.seed + consumer_id + epoch * 7919).shuffle(shards)
        return shards

    def _stream_tar(self, key: str) -> Iterator[dict[str, bytes]]:
        """Yield ``{suffix: bytes}`` per clip from one tar, grouped by the clip key before the dot."""
        body = _s3().get_object(Bucket=self.bucket, Key=key)["Body"]
        cur_key: str | None = None
        group: dict[str, bytes] = {}
        with tarfile.open(fileobj=body, mode="r|") as tar:
            for m in tar:
                if not m.isfile():
                    continue
                name = m.name
                clip, _, suffix = name.partition(".")
                if clip != cur_key:
                    if group:
                        yield group
                    cur_key, group = clip, {}
                group[suffix] = tar.extractfile(m).read()
        if group:
            yield group

    def _iter_shard(self, key: str, rng: random.Random, domain: int) -> Iterator[dict[str, Any]]:
        """Yield samples from one shard, re-opening the S3 stream if the connection breaks mid-tar."""
        emitted = 0
        for attempt in range(_SHARD_READ_TRIES):
            try:
                seen = 0
                for group in self._stream_tar(key):
                    seen += 1
                    if seen <= emitted:
                        continue
                    emitted = seen
                    if self.n_players == 1:
                        sample = self._make_sample(group, rng, domain=domain)
                        if sample is not None:
                            yield sample
                    else:
                        views = self._make_pair_sample(group, rng, domain=domain)
                        if views is not None:
                            yield from views
                return
            except Exception as e:
                if attempt == _SHARD_READ_TRIES - 1:
                    print(f"[opencs2-loader] give up on shard {key} after {_SHARD_READ_TRIES} "
                          f"tries ({emitted} samples in): {e}", flush=True)
                    return
                print(f"[opencs2-loader] re-reading shard {key} from {emitted} after "
                      f"{type(e).__name__}", flush=True)
                time.sleep(2**attempt)

    @staticmethod
    def _shard_domain(shard_key: str) -> int:
        """Data-domain flag from the shard path: CS2-10k demo-rendered POVs carry no first-person"""
        return 1 if "cs2_10k" in shard_key else 0

    def _world(self, name: str) -> dict[str, np.ndarray] | None:
        """One round's world file, cached per worker (a shard holds many windows of the same rounds)."""
        if name not in self._world_cache:
            try:
                body = _s3().get_object(Bucket=self.bucket, Key=f"{self.world_state_prefix}{name}")["Body"].read()
            except Exception:
                return None
            with np.load(io.BytesIO(body)) as z:
                w = {"ticks": z["ticks"], "state": z["state"], "steamids": z["steamids"]}
            if len(self._world_cache) >= 32:
                self._world_cache.pop(next(iter(self._world_cache)))
            self._world_cache[name] = w
        return self._world_cache[name]

    def _world_state(self, meta: dict, frames: list[int]) -> torch.Tensor | None:
        """``(T, players * width)`` float32 for the clip frames ``frames`` (indices from the clip start)."""
        src_key = meta.get("source_key")
        if not src_key or "start_tick" not in meta:
            return None
        src, match, rnd = src_key.rstrip("/").split("/")[-4:-1]
        w = self._world(f"{src}__{match}__{rnd}".replace(".", "_") + ".npz")
        if w is None:
            return None
        j = np.asarray(frames, dtype=np.float64)
        ticks = int(meta["start_tick"]) + np.round(j * 64.0 / self.clip_fps).astype(np.int64)
        idx = ticks - int(w["ticks"][0])
        if idx.min() < 0 or idx.max() >= len(w["ticks"]):
            return None
        order = self._viewer_order(w["steamids"], meta.get("steamid"))
        if order is None:
            return None
        st = w["state"][idx][:, order].astype(np.float32)
        return torch.from_numpy(st.reshape(st.shape[0], -1))

    def _slot_in(self, meta: dict, steamid) -> int:
        """Slot of player ``steamid`` in the world ordered around ``meta``'s viewer (``_world_state``); -1 if unknown."""
        src_key = meta.get("source_key")
        if not src_key or steamid is None:
            return -1
        src, match, rnd = src_key.rstrip("/").split("/")[-4:-1]
        w = self._world(f"{src}__{match}__{rnd}".replace(".", "_") + ".npz")
        order = None if w is None else self._viewer_order(w["steamids"], meta.get("steamid"))
        if order is None:
            return -1
        hit = np.nonzero(w["steamids"][order].astype(np.int64) == int(steamid))[0]
        return int(hit[0]) if len(hit) == 1 else -1

    @staticmethod
    def _viewer_order(steamids: np.ndarray, viewer) -> np.ndarray | None:
        """Slot permutation: the viewer, then their side's other slots, then the other side's."""
        if viewer is None:
            return None
        hit = np.nonzero(steamids.astype(np.int64) == int(viewer))[0]
        if len(hit) != 1:
            return None
        e = int(hit[0])
        half = len(steamids) // 2
        mine = list(range(0, half)) if e < half else list(range(half, len(steamids)))
        theirs = list(range(half, len(steamids))) if e < half else list(range(0, half))
        return np.array([e] + [i for i in mine if i != e] + theirs)

    def _make_sample(self, group: dict[str, bytes], rng: random.Random, domain: int = 0) -> dict[str, Any] | None:
        if _MP4 not in group or _ACT not in group:
            return None
        action_full = np.load(io.BytesIO(group[_ACT]))
        n = action_full.shape[0]
        if n < self.clip_len:
            return None
        start = rng.randint(0, n - self.clip_len)
        idx = list(range(start, start + self.clip_len))

        video = decode_frames(group[_MP4], idx, self.frame_size)

        win = action_full[start:start + self.clip_len]
        actions = ActionTensors(config=self.action_config, batch_size=1)
        actions.key_presses = torch.from_numpy(win[:, :N_KEYS].astype(np.int32)).unsqueeze(0)
        actions.mouse_movements = torch.from_numpy(win[:, N_KEYS:N_KEYS + 2].astype(np.float32)).unsqueeze(0)
        if win.shape[1] > N_KEYS + 2:
            actions.weapon_ids = torch.from_numpy(win[:, N_KEYS + 2].astype(np.int32)).unsqueeze(0)
        actions.game_mouse_sensitivity = torch.full((1,), float("nan"), dtype=torch.float32)

        meta = json.loads(group[_META]) if _META in group else {}
        physics = None
        if self.world_state_prefix is not None:
            physics = self._world_state(meta, idx)
            if physics is None:
                return None
        return {
            "video": video,
            "actions": actions,
            "domain": domain,
            "physics": physics,
            "metadata": ClipMeta(
                match_id=meta.get("match_id", -1),
                perspective=meta.get("player_slot", 0),
                player_id=meta.get("player_slot", 0),
                clip_id=meta.get("media_id", ""),
                chunk_idx=meta.get("window_idx", 0),
                frame_indices=idx,
            ),
        }

    def _actions(self, win: np.ndarray) -> ActionTensors:
        actions = ActionTensors(config=self.action_config, batch_size=1)
        actions.key_presses = torch.from_numpy(win[:, :N_KEYS].astype(np.int32)).unsqueeze(0)
        actions.mouse_movements = torch.from_numpy(win[:, N_KEYS:N_KEYS + 2].astype(np.float32)).unsqueeze(0)
        if win.shape[1] > N_KEYS + 2:
            actions.weapon_ids = torch.from_numpy(win[:, N_KEYS + 2].astype(np.int32)).unsqueeze(0)
        actions.game_mouse_sensitivity = torch.full((1,), float("nan"), dtype=torch.float32)
        return actions

    def _make_pair_sample(self, group: dict[str, bytes], rng: random.Random,
                          domain: int = 0) -> list[dict[str, Any]] | None:
        """Two per-view rows over ONE random window of a paired sample (both POVs, same ticks)."""
        if "v0.mp4" not in group or "v1.mp4" not in group or _ACT not in group or _META not in group:
            return None
        action_full = np.load(io.BytesIO(group[_ACT]))
        n = action_full.shape[0]
        if action_full.ndim != 3 or action_full.shape[1] != 2 or n < self.clip_len:
            return None
        start = rng.randint(0, n - self.clip_len)
        idx = list(range(start, start + self.clip_len))
        meta = json.loads(group[_META])
        physics = None
        slots = [0, -1]
        if self.world_state_prefix is not None:
            try:
                view0 = {"source_key": meta["source_keys"][0], "start_tick": meta["start_tick"],
                         "steamid": meta["steamids"][0]}
            except (KeyError, IndexError, TypeError):
                return None
            physics = self._world_state(view0, idx)
            if physics is None:
                return None
            slots[1] = self._slot_in(view0, meta["steamids"][1] if len(meta["steamids"]) > 1 else None)
        rows = []
        for v in range(2):
            video = decode_frames(group[f"v{v}.mp4"], idx, self.frame_size)
            rows.append({
                "video": video,
                "actions": self._actions(action_full[start:start + self.clip_len, v]),
                "domain": domain,
                "physics": physics,
                "metadata": ClipMeta(
                    match_id=meta.get("match", -1), perspective=v, player_id=v,
                    clip_id=f"{meta.get('match', '')}/{meta.get('round', '')}/{meta.get('start_tick', '')}",
                    chunk_idx=0, frame_indices=idx, state_slot=slots[v],
                ),
            })
        return rows

    def _my_manifest_entries(self) -> list[dict]:
        """This consumer's entries: the manifest split by DDP rank, then by DataLoader worker."""
        wi = get_worker_info()
        worker_id = wi.id if wi else 0
        num_workers = wi.num_workers if wi else 1
        return self.manifest[self.rank::self.world][worker_id::num_workers]

    def _manifest_rows(self, group: dict[str, bytes], entry: dict, domain: int) -> list[dict[str, Any]] | None:
        """The rows of one manifest window: the pair's two views at the recorded start."""
        rows = self._make_pair_sample(group, _ManifestStart(entry["start"]), domain=domain)
        if rows is None:
            return None
        for r in rows:
            r["metadata"] = ManifestClipMeta(**vars(r["metadata"]), manifest_id=manifest_clip_id(entry))
        if self.n_players != 1 or self.world_state_prefix is None:
            return rows
        meta = json.loads(group[_META])
        view1 = {"source_key": meta["source_keys"][1], "start_tick": meta["start_tick"],
                 "steamid": meta["steamids"][1]}
        physics = self._world_state(view1, rows[1]["metadata"].frame_indices)
        if physics is None:
            return None
        rows[1]["physics"] = physics
        rows[1]["metadata"].state_slot = 0
        return rows

    def _iter_manifest_shard(self, key: str, want: dict[tuple, dict], yielded: set[tuple],
                             failed: dict[tuple, str], domain: int) -> Iterator[dict[str, Any]]:
        """Yield the wanted windows of one shard in tar order; stop reading once all are handled."""
        done: set[tuple] = set()
        for attempt in range(_SHARD_READ_TRIES):
            try:
                for group in self._stream_tar(key):
                    try:
                        ident = pair_identity(json.loads(group[_META]))
                    except (KeyError, TypeError, ValueError):
                        continue
                    if ident not in want or ident in done:
                        continue
                    try:
                        rows = self._manifest_rows(group, want[ident], domain)
                    except _StartOutOfRange as e:
                        rows, failed[ident] = None, str(e)
                    done.add(ident)
                    if rows is None:
                        failed.setdefault(ident, "the loader could not build this window (short, "
                                                 "malformed, or no state for it)")
                    else:
                        yielded.add((key, ident))
                        yield from rows
                    if len(done) == len(want):
                        return
                return
            except Exception as e:
                if attempt == _SHARD_READ_TRIES - 1:
                    print(f"[opencs2-loader] give up on shard {key} after {_SHARD_READ_TRIES} "
                          f"tries ({len(done)}/{len(want)} manifest windows in): {e}", flush=True)
                    return
                print(f"[opencs2-loader] re-reading shard {key} after {len(done)}/{len(want)} manifest "
                      f"windows, {type(e).__name__}", flush=True)
                time.sleep(2**attempt)

    def _iter_manifest(self) -> Iterator[dict[str, Any]]:
        """Exactly this consumer's manifest windows, once, grouped by shard in manifest order."""
        mine = self._my_manifest_entries()
        by_shard: dict[str, dict[tuple, dict]] = {}
        for e in mine:
            by_shard.setdefault(e["shard"], {})[pair_identity(e)] = e
        yielded: set[tuple] = set()
        failed: dict[tuple, str] = {}
        for shard, want in by_shard.items():
            yield from self._iter_manifest_shard(shard, want, yielded, failed, self._shard_domain(shard))
        missing = [(e["shard"], pair_identity(e)) for e in mine
                   if (e["shard"], pair_identity(e)) not in yielded]
        for shard, ident in missing:
            reason = failed.get(ident, "not in the shard (or the shard could not be read)")
            print(f"[opencs2-loader] manifest window not found: {shard} {ident}: {reason}", flush=True)
        if missing:
            raise RuntimeError(f"opencs2 loader: {len(missing)} of this reader's {len(mine)} manifest "
                               f"windows could not be produced (rank {self.rank}/{self.world}); "
                               "refusing to run a shorter eval")

    def __iter__(self) -> Iterator[dict[str, Any]]:
        if self.manifest is not None:
            yield from self._iter_manifest()
            return
        rank = self.rank
        wi = get_worker_info()
        rng = random.Random(self.seed + rank * 1000 + (wi.id if wi else 0) + 7)
        epoch = 0
        while True:
            shards = self._my_shards(epoch)
            if not shards:
                return
            for shard in shards:
                yield from self._iter_shard(shard, rng, self._shard_domain(shard))
            if not self.infinite:
                return
            epoch += 1


def create_opencs2_loader(
    bucket: str,
    prefix: str,
    action_config: ActionConfig,
    clip_len: int,
    frame_size: tuple[int, int],
    batch_size: int = 4,
    num_workers: int = 8,
    prefetch_factor: int = 2,
    seed: int = 0,
    world_state_prefix: str | None = None,
    clip_fps: int = 30,
    n_players: int = 1,
    manifest: list[dict] | None = None,
) -> DataLoader:
    """Build a DataLoader over the OpenCS2 shards yielding ``(VideoActionBatch, list[ClipMeta])``."""
    dataset = OpenCS2WebDataset(
        bucket=bucket, prefix=prefix, action_config=action_config,
        clip_len=clip_len, frame_size=frame_size, seed=seed,
        world_state_prefix=world_state_prefix, clip_fps=clip_fps, n_players=n_players,
        manifest=manifest,
    )
    return DataLoader(
        dataset,


        batch_size=batch_size * n_players,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        collate_fn=_collate,
        pin_memory=True,
        drop_last=manifest is None,


        multiprocessing_context="spawn" if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
    )
