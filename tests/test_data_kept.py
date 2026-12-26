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


# ------------------------------------------------------------------ checkpoints
def _save_on(path: Path, when, value: float, policy) -> None:
    """One save as ``safe_save`` makes it, on the day ``when`` (a datetime): written, rotated,
    put in place, and with a ``policy`` kept in the history and the history pruned."""
    from brain import checkpoint

    temporary = path.with_suffix(".pt.tmp")
    torch.save({"model": {"w": torch.full((2,), value)}, "steps": int(value)}, temporary)
    os.utime(temporary, (when.timestamp(), when.timestamp()))
    checkpoint.rotate(path, 3, history=policy)
    temporary.replace(path)
    if policy is not None:
        checkpoint.keep_in_history(path)
        checkpoint.prune_history(path, policy)


def test_the_checkpoint_history_keeps_seven_nights_a_year_of_weeks_and_every_month(tmp_path):
    """The rotation keeps the last few saves only. The history keeps the newest save of each of
    the last 7 days, of each of the last 52 weeks, and of every month for good: after 400
    nights, 67 states, each one a night's."""
    import datetime as dt

    from brain import checkpoint

    policy = checkpoint.history_policy("7,52,all")
    assert policy == (7, 52, None) and checkpoint.history_policy("off") is None
    with pytest.raises(ValueError):
        checkpoint.history_policy("7,52")
    path = tmp_path / "life.pt"
    start = dt.datetime(2027, 1, 1, 4, 50)
    for night in range(400):
        _save_on(path, start + dt.timedelta(days=night), float(night), policy)
    kept = checkpoint.history(path)
    days = [checkpoint._when(p).date() for p in kept]
    last = (start + dt.timedelta(days=399)).date()
    assert days[:7] == [last - dt.timedelta(days=d) for d in range(7)], "the last seven nights"
    weeks = {d.isocalendar()[:2] for d in days}
    assert len(weeks) >= 52, "a night of each of the last 52 weeks"
    months = {(d.year, d.month) for d in days}
    assert months == {(start + dt.timedelta(days=n)).timetuple()[:2] for n in range(400)}, "every month"
    assert len(kept) == 67
    assert torch.load(kept[-1], weights_only=False)["steps"] == 30, "January's newest night, kept for good"
    assert all(checkpoint._when(p).time() == dt.time(4, 50) for p in kept)


def test_the_rotation_never_deletes_the_only_copy_of_a_save(tmp_path):
    """A generation the rotation would drop that the history does not hold (saved before there
    was a history) goes to the history first; the history never drops its newest; and loading
    falls back through the history when every generation is broken."""
    import datetime as dt

    from brain import checkpoint

    path = tmp_path / "life.pt"
    start = dt.datetime(2027, 3, 1, 4, 50)
    for night in range(4):                           # four generations, from before the history
        _save_on(path, start + dt.timedelta(days=night), float(night), None)
    assert not checkpoint.history(path) and len(checkpoint.generations(path)) == 4
    policy = (7, 52, None)
    _save_on(path, start + dt.timedelta(days=4), 4.0, policy)
    steps = sorted(torch.load(p, weights_only=False)["steps"] for p in checkpoint.history(path))
    assert steps == [0, 4], "the dropped generation (night 0) was kept, as was the new save"
    every = {torch.load(p, weights_only=False)["steps"] for p in checkpoint.generations(path) + checkpoint.history(path)}
    assert every == {0, 1, 2, 3, 4}, "no save lost"

    nothing = (0, 0, 0)                              # a policy that keeps nothing still keeps the newest
    assert checkpoint.prune_history(path, nothing) and [p.name for p in checkpoint.history(path)] == \
        [checkpoint.history(path)[0].name]
    for generation in checkpoint.generations(path):  # every generation broken (a bad disk, say)
        generation.unlink()
        generation.write_bytes(b"cut short")
    payload, source = checkpoint.load_newest_valid(path)
    assert payload["steps"] == 4 and source.parent == checkpoint.history_folder(path)


def test_safe_save_keeps_each_save_in_the_history_as_a_link_not_a_copy(tmp_path, monkeypatch):
    """Every save is kept in the history as a hard link to the file written (no second copy on
    disk), under the owner's policy; a mistyped policy never costs a save."""
    from brain import checkpoint

    monkeypatch.delenv(checkpoint.HISTORY_ENV, raising=False)
    path = tmp_path / "life.pt"
    for step in range(3):
        result = checkpoint.safe_save({"model": {"w": torch.ones(2) * step}, "steps": step}, path, keep=3)
        assert result["saved"] and result["history"] == 1, "three saves today: the day's newest is kept"
    (entry,) = checkpoint.history(path)
    assert entry.stat().st_ino == path.stat().st_ino and path.stat().st_nlink == 2
    monkeypatch.setenv(checkpoint.HISTORY_ENV, "every night")
    assert checkpoint.safe_save({"model": {"w": torch.ones(2)}, "steps": 3}, path)["saved"]
    monkeypatch.setenv(checkpoint.HISTORY_ENV, "off")
    result = checkpoint.safe_save({"model": {"w": torch.ones(2)}, "steps": 4}, path)
    assert result["saved"] and "history" not in result
