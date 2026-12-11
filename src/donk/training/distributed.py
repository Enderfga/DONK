"""Distributed-training setup, single-GPU safe."""

from __future__ import annotations

import datetime
import os

import torch
from pydantic import BaseModel


class DistributedSettings(BaseModel):
    device: int
    rank: int
    world_size: int

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0


def get_distributed_settings() -> DistributedSettings:
    """Current ``(device, rank, world_size)``; ``(0, 0, 1)`` when not running distributed."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = torch.distributed.get_rank()
        world_size = torch.distributed.get_world_size()
    else:
        rank = 0
        world_size = 1

    if torch.accelerator.device_count() == 0:

        device = 0
    else:
        assert rank < torch.accelerator.device_count() * world_size
        device = rank % torch.accelerator.device_count()

    return DistributedSettings(device=device, rank=rank, world_size=world_size)


def set_up_distributed() -> DistributedSettings:
    """Initialize the process group from the ``torchrun`` env, or no-op for single-process runs."""
    local_rank = os.environ.get("LOCAL_RANK")
    if local_rank is None or torch.accelerator.device_count() == 0:
        return get_distributed_settings()

    torch.accelerator.set_device_index(int(local_rank))
    backend = torch.distributed.get_default_backend_for_device(
        torch.accelerator.current_accelerator(),  # type: ignore[arg-type]
    )


    timeout_sec = int(os.environ.get("DONK_PG_TIMEOUT_SEC", "1800"))
    torch.distributed.init_process_group(
        backend, device_id=int(local_rank), timeout=datetime.timedelta(seconds=timeout_sec)
    )

    return get_distributed_settings()


def average_gradients_(params, bucket_bytes: int = 256 << 20) -> None:
    """All-reduce and average ``p.grad`` over the process group, in place, bucketed."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return
    world = torch.distributed.get_world_size()
    if world == 1:
        return
    grads = []
    for p in params:
        if not p.requires_grad:
            continue
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        grads.append(p.grad)
    bucket: list[torch.Tensor] = []
    size = 0

    def flush() -> None:
        nonlocal bucket, size
        if not bucket:
            return
        flat = torch._utils._flatten_dense_tensors(bucket)
        torch.distributed.all_reduce(flat)
        flat.div_(world)
        for g, synced in zip(bucket, torch._utils._unflatten_dense_tensors(flat, bucket)):
            g.copy_(synced)
        bucket, size = [], 0

    for g in grads:
        if bucket and (g.dtype != bucket[0].dtype or g.device != bucket[0].device):
            flush()
        bucket.append(g)
        size += g.numel() * g.element_size()
        if size >= bucket_bytes:
            flush()
    flush()
