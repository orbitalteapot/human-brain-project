"""Nothing is lost unless someone wants it lost (docs/data.md): the owner's rule.

What the life keeps that once went on its own: the episodes its ring overwrote, the
checkpoints its rotation dropped, the frames of the day it saw; and how all of it reaches
another machine every night (``./hbp backup --schedule nightly``) and comes back from any of
the last 30 nights. No real ssh, rsync or Docker: the backup machine is a folder here, behind
stand-ins for ssh and rsync, as tests/test_trip.py does it.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ the episodic ring
def test_the_episodic_ring_past_its_capacity_keeps_every_episode_and_recall_still_reaches_it(tmp_path):
    """Past its capacity the ring overwrites its oldest row; the episode that was there goes to
    the store's archive with the next save, vector, visual signature and text, and a deep
    search finds it there, as it did in the ring."""
    from brain.memory.episodic import EpisodicStore

    torch.manual_seed(0)
    store = EpisodicStore(16, capacity=8)
    vectors = [torch.randn(16) for _ in range(30)]
    for i, vector in enumerate(vectors):
        store.write(vector, text=f"moment {i}", timestamp=1000.0 + i, visual=vector * 2)
    assert len(store) == 8 and store.archived == 22, "the ring holds 8; the 22 it let go of wait for the save"
    assert store.search(vectors[0], 1, deep=True)[0].text == "moment 0", "found before it is even saved"
    path = tmp_path / "world.episodes"
    store.save(path)

    again = EpisodicStore.load(path)
    assert sorted(e.text for e in again.episodes if e is not None) == [f"moment {i}" for i in range(22, 30)]
    kept = again.archive.rows()
    assert [row[3]["text"] for row in kept] == [f"moment {i}" for i in range(22)], "every one, in order"
    assert np.allclose(kept[5][0].astype(np.float32), vectors[5].numpy(), atol=1e-2)
    assert np.allclose(kept[5][1].astype(np.float32), (vectors[5] * 2).numpy(), atol=2e-2) and kept[5][2]
    for i in (0, 7, 21, 25):
        assert again.search(vectors[i], 1, deep=True)[0].text == f"moment {i}", "recall reaches the archive"
    assert again.search(vectors[0], 1)[0].text != "moment 0", "the ring alone no longer holds it"

    for i in range(30, 34):                                  # more life, another save: one more segment
        again.write(torch.randn(16), text=f"moment {i}", timestamp=1000.0 + i)
    again.save(path)
    assert len(EpisodicStore.load(path).archive.rows()) == 26 and len(again.archive.segments()) == 2


def test_a_save_that_never_finished_does_not_keep_an_episode_twice(tmp_path):
    """The archive's segment is written before the store's file; a crash between the two leaves
    a segment the file does not count, whose episodes are still in the file's ring. Loading
    takes it away rather than keeping them twice, and the next save keeps them once."""
    from brain.memory.episodic import EpisodeArchive, EpisodicStore

    path = tmp_path / "world.episodes"
    store = EpisodicStore(4, capacity=2)
    for i in range(3):
        store.write(torch.eye(4)[i % 4], text=f"m{i}", timestamp=float(i))
    store.save(path)                                         # m0 archived; the ring holds m1, m2
    store.write(torch.eye(4)[3], text="m3", timestamp=3.0)  # m1 let go of
    EpisodeArchive(EpisodicStore.archive_of(path)).append(store._let_go)    # ... the crash comes here
    again = EpisodicStore.load(path)
    assert [r[3]["text"] for r in again.archive.rows()] == ["m0"]
    assert sorted(e.text for e in again.episodes if e) == ["m1", "m2"]
    again.write(torch.eye(4)[3], text="m3", timestamp=3.0)
    again.save(path)
    assert [r[3]["text"] for r in EpisodicStore.load(path).archive.rows()] == ["m0", "m1"]


def test_prune_and_an_undone_growth_move_episodes_to_the_archive_and_forgetting_reaches_it(tmp_path):
    """``prune`` (the ring keeps its most salient) and ``shrink_capacity`` (the night's undo of a
    growth that made things worse) take episodes out of the ring, not out of its life; a person
    who withdraws is forgotten in the ring, in what waits, and in the archive."""
    from brain.memory.episodic import EpisodicStore

    path = tmp_path / "world.episodes"
    store = EpisodicStore(4, capacity=10)
    for i in range(10):
        store.write(torch.randn(4), text=("Anna said hi" if i % 3 == 0 else f"m{i}"), salience=float(i),
                    timestamp=float(i))
    assert store.prune(6) == 4 and store.archived == 4
    store.grow_capacity(12)
    store.shrink_capacity(4)
    assert len(store) == 4 and store.archived == 6
    store.save(path)
    store = EpisodicStore.load(path)
    assert store.forget(lambda e: "Anna" in e.text, dry_run=True) == 4
    assert store.forget(lambda e: "Anna" in e.text) == 4
    store.save(path)
    left = EpisodicStore.load(path)
    texts = [r[3]["text"] for r in left.archive.rows()] + [e.text for e in left.episodes if e]
    assert sorted(texts) == ["m1", "m2", "m4", "m5", "m7", "m8"], "every episode but theirs"
