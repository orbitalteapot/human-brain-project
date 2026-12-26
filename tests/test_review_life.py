"""Defects found by reviewing the life's code (its body, agency and memory, the entry points
and scripts/): each test fails without its fix.

* a person met just before a crash keeps an id no one else is given after it
  (``PeopleMemory``: the ids it has given are kept the moment one is given);
"""

from __future__ import annotations

import sys
from pathlib import Path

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
