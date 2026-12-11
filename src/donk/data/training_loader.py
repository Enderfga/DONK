"""A PyTorch ``DataLoader`` over the Rocket League dataset, yielding model-ready batches."""

from __future__ import annotations

import copy
import logging
import random
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import count
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from donk.world_model.actions_config import ActionConfig, ActionTensors, stack_action_tensors

from .actions import DEFAULT_RL_KEYS, KeyVocab
from .batch import VideoActionBatch
from .dataset import RocketScienceDataset
from .physics_tensor import perspective_to_tensor

logger = logging.getLogger(__name__)


@dataclass
class ClipMeta:
    """Per-row provenance for one perspective of one clip (not read by the models)."""

    match_id: str
    perspective: int
    player_id: int
    clip_id: int
    chunk_idx: int
    frame_indices: list[int]
    state_slot: int = 0


def _rank_and_world_size() -> tuple[int, int]:
    """Distributed (rank, world_size), or (0, 1) when not running under ``torch.distributed``."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank(), torch.distributed.get_world_size()
    return 0, 1


class _VideoActionIterable(IterableDataset):
    """Streams per-perspective ``{"video", "actions", "metadata"}`` samples from the dataset."""

    def __init__(
        self,
        index_path: str | Path,
        action_config: ActionConfig,
        *,
        clip_len: int,
        target_fps: int,
        n_players: int,
        exclude_replays: bool,
        frame_size: tuple[int, int] | None,
        shuffle: bool,
        infinite: bool,
        shuffle_buffer_size: int,
        seed: int,
        action_fps: int | None = None,
        shard_root: str | None = None,
        rank: int | None = None,
        world_size: int | None = None,
    ):
        if n_players < 1:
            raise ValueError(f"n_players must be >= 1, got {n_players}")
        self.index_path = Path(index_path)
        self.shard_root = shard_root
        self.action_config = action_config
        self.vocab = KeyVocab(tuple(action_config.valid_keys))
        self.clip_len = clip_len
        self.target_fps = target_fps
        self.action_fps = action_fps
        self.n_players = n_players
        self.exclude_replays = exclude_replays
        self.frame_size = frame_size
        self.shuffle = shuffle
        self.infinite = infinite
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed

        if (rank is None) != (world_size is None):
            raise ValueError("rank and world_size must be given together, or neither")
        if rank is None:
            self._rank, self._world_size = _rank_and_world_size()
        else:
            if not 0 <= rank < world_size:  # type: ignore[operator]
                raise ValueError(f"rank {rank} out of range for world_size {world_size}")
            self._rank, self._world_size = rank, world_size  # type: ignore[assignment]

    def _my_shards(self, dataset: RocketScienceDataset) -> list[str]:
        """The shards this (rank, worker) is responsible for, split rank-first then worker-second."""
        info = get_worker_info()
        worker_id, num_workers = (info.id, info.num_workers) if info is not None else (0, 1)

        all_shards = sorted({e.shard for e in dataset.index.entries})
        return all_shards[self._rank :: self._world_size][worker_id::num_workers]

    def _plan_perspective(self, clip, p: int) -> dict[str, Any]:
        """A lightweight buffered element for one perspective: an undecoded-clip reference plus the"""
        return {"clip": clip, "p": p}

    def _decode_sample(self, plan: dict[str, Any]) -> dict[str, Any]:
        """Decode one buffered plan into a model-ready per-perspective sample (drops the clip ref)."""
        clip, p = plan["clip"], plan["p"]

        actions = ActionTensors(config=self.action_config, batch_size=1)
        actions.key_presses = clip.actions[p].unsqueeze(0).to(torch.int32)
        n_steps = actions.key_presses.shape[1]
        actions.mouse_movements = torch.zeros((1, n_steps, 2), dtype=torch.float32)

        actions.game_mouse_sensitivity = torch.full((1,), float("nan"), dtype=torch.float32)


        physics = (
            perspective_to_tensor(clip.physics[p])
            if getattr(clip, "physics", None) is not None
            else None
        )

        return {
            "video": clip.decode_perspective(p, self.frame_size),
            "actions": actions,
            "physics": physics,
            "metadata": ClipMeta(
                match_id=clip.match_id,
                perspective=p,
                player_id=clip.player_ids[p],
                clip_id=clip.clip_id,
                chunk_idx=clip.chunk_idx,
                frame_indices=list(clip.frame_indices),
            ),
        }

    def _shard_view(self, dataset: RocketScienceDataset, shard: str) -> RocketScienceDataset:
        """A shard-scoped view of ``dataset``: same loaded match data, index restricted to one shard."""
        view = copy.copy(dataset)
        view.index = dataset.index.model_copy(update={"entries": self._entries_by_shard[shard]})
        return view

    def _groups(self, dataset: RocketScienceDataset, shard: str) -> Iterator[list[dict[str, Any]]]:
        """Yield groups of ``n_players`` contiguous per-perspective samples from one shard's clips."""
        dataset = self._shard_view(dataset, shard)
        for clip in dataset.iter_clips(
            clip_len=self.clip_len,
            target_fps=self.target_fps,
            exclude_replays=self.exclude_replays,
            decode=False,
            perspective="all",
            frame_size=self.frame_size,
            seed=self.seed,
            action_fps=self.action_fps,
            carry_video=True,
        ):
            assert clip.video_bytes is not None, "iter_clips must carry video for the training loader"
            p_data = len(clip.perspectives)
            if p_data % self.n_players != 0:
                raise ValueError(
                    f"clip has {p_data} perspectives, not divisible by n_players={self.n_players}"
                )
            for g in range(0, p_data, self.n_players):
                yield [self._plan_perspective(clip, p) for p in range(g, g + self.n_players)]

    def __iter__(self) -> Iterator[dict[str, Any]]:
        rank = self._rank
        info = get_worker_info()
        worker_id = info.id if info is not None else 0

        dataset = RocketScienceDataset.from_local(
            self.index_path, vocab=self.vocab, shard_root=self.shard_root
        )


        self._entries_by_shard: dict[str, list] = {}
        for e in dataset.index.entries:
            self._entries_by_shard.setdefault(e.shard, []).append(e)

        my_shards = self._my_shards(dataset)
        if not my_shards:
            return

        rng = random.Random(self.seed + rank * 1024 + worker_id)
        buffer: list[list[dict[str, Any]]] = []

        def drained(group: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:


            try:
                decoded = [self._decode_sample(plan) for plan in group]
            except Exception as err:


                clip = group[0]["clip"]
                logger.warning(
                    "Skipping clip %s c%05d at decode: %s: %s",
                    clip.match_id, clip.chunk_idx, type(err).__name__, err,
                )
                return
            yield from decoded

        for _epoch in count() if self.infinite else range(1):
            shard_order = list(my_shards)
            if self.shuffle:
                rng.shuffle(shard_order)
            for shard in shard_order:
                for group in self._groups(dataset, shard):
                    if not self.shuffle:
                        yield from drained(group)
                        continue
                    buffer.append(group)
                    if len(buffer) >= self.shuffle_buffer_size:
                        yield from drained(buffer.pop(rng.randrange(len(buffer))))

        if self.shuffle:
            rng.shuffle(buffer)
            for group in buffer:
                yield from drained(group)


def _collate(samples: list[dict[str, Any]]) -> tuple[VideoActionBatch, list[ClipMeta]]:
    """Stack per-perspective samples into one ``VideoActionBatch`` plus its per-row metadata."""
    video = torch.stack([s["video"] for s in samples], dim=0)
    actions = stack_action_tensors([s["actions"] for s in samples])
    metadata = [s["metadata"] for s in samples]

    domain = torch.tensor([int(s.get("domain", 0)) for s in samples], dtype=torch.long)


    phys = [s.get("physics") for s in samples]
    physics = torch.stack(phys, dim=0) if all(x is not None for x in phys) else None
    return VideoActionBatch(video=video, actions=actions, domain=domain, physics=physics), metadata


def create_loader(
    index_path: str | Path,
    *,
    clip_len: int = 16,
    target_fps: int = 10,
    n_players: int = 1,
    batch_size: int = 4,
    num_workers: int = 0,
    shuffle: bool = True,
    infinite: bool = True,
    shuffle_buffer_size: int = 100,
    seed: int = 2025,
    exclude_replays: bool = False,
    frame_size: tuple[int, int] | None = None,
    valid_keys: list[str] | None = None,
    source_fps: int = 20,
    action_fps: int | None = None,
    action_config: ActionConfig | None = None,
    prefetch_factor: int = 2,
    pin_memory: bool | None = None,
    shard_root: str | None = None,
    mp_context: str | None = None,
    rank: int | None = None,
    world_size: int | None = None,
) -> DataLoader:
    """Build a ``DataLoader`` yielding ``(VideoActionBatch, list[ClipMeta])`` from a dataset index."""
    if action_config is None:
        action_config = ActionConfig(
            valid_keys=list(valid_keys) if valid_keys is not None else list(DEFAULT_RL_KEYS),
            source_fps=source_fps,

            target_fps=action_fps if action_fps is not None else target_fps,
        )


    probe = RocketScienceDataset.from_local(index_path, vocab=KeyVocab(tuple(action_config.valid_keys)))
    longest = probe.max_clip_frames(target_fps)
    if clip_len > longest:
        raise ValueError(
            f"Requested clip_len={clip_len} @ {target_fps}fps but the longest clip that fits any "
            f"chunk in {index_path} is {longest} frames. Lower clip_len (for the world-model eval: "
            f"world_model_metrics.num_unrolled_frames / n_context_frames) or use longer-chunked data."
        )

    dataset = _VideoActionIterable(
        index_path,
        action_config,
        clip_len=clip_len,
        target_fps=target_fps,
        n_players=n_players,
        exclude_replays=exclude_replays,
        frame_size=frame_size,
        shuffle=shuffle,
        infinite=infinite,
        shuffle_buffer_size=shuffle_buffer_size,
        seed=seed,
        action_fps=action_fps,
        shard_root=shard_root,
        rank=rank,
        world_size=world_size,
    )


    mp_ctx = (
        torch.multiprocessing.get_context(mp_context)
        if (mp_context and num_workers > 0)
        else None
    )
    return DataLoader(
        dataset,


        batch_size=batch_size * n_players,
        num_workers=num_workers,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        pin_memory=torch.cuda.is_available() if pin_memory is None else pin_memory,
        collate_fn=_collate,
        multiprocessing_context=mp_ctx,
        persistent_workers=num_workers > 0,
    )
