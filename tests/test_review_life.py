"""Defects found by reviewing the life's code (its body, agency and memory, the entry points
and scripts/): each test fails without its fix.

* a person met just before a crash keeps an id no one else is given after it
  (``PeopleMemory``: the ids it has given are kept the moment one is given);
* a life restarted in a container, where it gets the same process id as the life before it,
  sweeps that life's day frames (``brain/embodiment/life.py``: ``sweep_day_frames``);
* the toolbox keeps the newest results of its calls, not every one its life made
  (``ToolBox.history``);
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))


# ------------------------------------------------------------------ people's ids
def test_a_person_met_before_a_crash_keeps_an_id_no_one_else_is_given(tmp_path):
    """The lifelog keeps every row the moment it is lived, by the people memory's id of who
    said it; the people memory was saved only at night and on a clean stop. A life that
    crashed in the day lost the people it met that day, and the next life gave their ids to
    the next people it met: Ingrid's words became Tobias's (his last conversation, what he
    said on Tuesday, and what forgetting him would erase)."""
    from brain.memory.recollection import LifeMemory

    clock = {"t": 1_767_700_000.0}
    root = tmp_path / "memory"
    life = LifeMemory(root, clock=lambda: clock["t"], block=256, lists=16)
    ingrid = life.heard("Ingrid", "I grew up by the sea.").person
    life.log.close()                       # the crash: the rows are on disk, nothing was saved

    clock["t"] += 3600.0
    again = LifeMemory(root, clock=lambda: clock["t"], block=256, lists=16)
    tobias = again.heard("Tobias", "Good morning.").person
    try:
        assert tobias.pid != ingrid.pid
        theirs = again.log.rows(again.log.postings(f"who:{tobias.pid.lower()}").tolist())
        assert [row["text"] for row in theirs] == ["Good morning."]
    finally:
        again.close()


def test_the_ids_given_are_kept_beside_the_records_and_read_back_with_them(tmp_path):
    from brain.memory.people import PeopleMemory

    root = tmp_path / "people"
    memory = PeopleMemory.load(root)
    first = memory.perceive(name="Marit", when=0.0).person
    memory.save()
    second = memory.perceive(name="Ingrid", when=10.0).person   # not saved: the crash
    loaded = PeopleMemory.load(root)
    assert set(loaded.people) == {first.pid}
    third = loaded.perceive(name="Tobias", when=20.0).person
    assert third.pid not in (first.pid, second.pid)
    # A memory with no folder writes nothing (a measure's, a test's).
    PeopleMemory().perceive(name="Anna", when=0.0)
    assert sorted(p.name for p in root.iterdir()) == sorted(["people.json", "views.npz", "issued.json"])


# ------------------------------------------------------------------ day frames
@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="process start times are read from /proc")
def test_a_restarted_life_with_the_same_process_id_sweeps_the_frames_of_the_one_before(tmp_path):
    """In its container the life starts the same way every time, so it gets the same process
    id as the life before it, which crashed. That life's day frames (up to ~17 GB a day) were
    taken for this one's own and kept on the life's volume for ever."""
    from brain.embodiment import life as lives
    from brain.embodiment.life import OWNER_FILE, Recorder, sweep_day_frames

    from test_world_sight import _cfg

    before = tmp_path / "kit-before"                  # as the life before wrote it, same pid
    before.mkdir()
    (before / OWNER_FILE).write_text(f"{os.getpid()}\n")
    (before / "0.npy").write_bytes(b"\0" * 1024)
    marked = tmp_path / "kit-marked"                  # same pid, another process's start
    marked.mkdir()
    (marked / OWNER_FILE).write_text(f"{os.getpid()}\n0:1\n")

    recorder = Recorder(_cfg(), 0, "kit", limit=6, spill=tmp_path)
    try:
        assert not before.exists() and not marked.exists(), "the life before's frames are swept"
        owner = (recorder.spill / OWNER_FILE).read_text().split()
        assert owner == [str(os.getpid()), lives._started(os.getpid())]
        assert sweep_day_frames(tmp_path) == [], "its own folder is never swept"
    finally:
        recorder.close()


# ------------------------------------------------------------------ the toolbox
def test_the_toolbox_keeps_the_newest_results_not_every_one_its_life_made(tmp_path):
    from brain.agency.tools import ToolBox

    box = ToolBox(workspace=tmp_path)
    box.add("echo", "say it back", lambda text: text, text="str")
    for n in range(1000):
        assert box.call("echo", text=str(n)).ok
    assert len(box.history) <= 256, "every call its life made, kept in memory"
    assert box.history[-1].value == "999"
