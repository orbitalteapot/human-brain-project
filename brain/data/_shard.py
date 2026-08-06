"""Splitting a corpus across DataLoader workers and distributed ranks."""

from __future__ import annotations

import os
from typing import List, Sequence, TypeVar

from torch.utils.data import get_worker_info

T = TypeVar("T")


def shard(items: Sequence[T]) -> List[T]:
    """This process+worker's slice of ``items``.

    Strided rather than contiguous so every reader sees the whole corpus's variety
    rather than one alphabetical corner of it. When readers outnumber items, each
    still gets one so no worker spins on an empty shard.
    """
    if not items:
        return []
    rank = int(os.environ.get("RANK", 0))
    world = max(int(os.environ.get("WORLD_SIZE", 1)), 1)
    worker = get_worker_info()
    worker_id = worker.id if worker else 0
    worker_count = worker.num_workers if worker else 1

    stride = world * worker_count
    offset = rank * worker_count + worker_id
    return list(items[offset::stride]) or [items[offset % len(items)]]
