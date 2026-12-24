"""The research record: a chain no edit can pass unseen, that can still forget a person.

Rows chain across days and restarts; any change to a row, a deleted row, rows swapped,
or a crash's half-written line is found. Sessions carry their id on every row written
while they are open. Forgetting a person's words keeps the chain intact, and the words
cannot be recovered from what is left.
"""

from __future__ import annotations

import json
import multiprocessing
from pathlib import Path

import pytest

from brain.research import record as rec


class Clock:
    def __init__(self, t: float = 1_767_600_000.0):          # 2026-01-05 08:00 UTC
        self.t = t

    def __call__(self) -> float:
        return self.t


def _record(root: Path, clock: Clock) -> rec.ResearchRecord:
    return rec.ResearchRecord(root, clock=clock, provenance_of={"commit": "test"})


def test_rows_chain_across_days_and_restarts(tmp_path):
    clock = Clock()
    with _record(tmp_path, clock) as record:
        record.event("heard", {"text": "hello little one", "speaker": "Anna"}, who="Anna", tick=1)
        record.event("said", {"text": "hello", "to": "Anna"}, who="entity", tick=2)
        clock.t += 86_400                                        # the next UTC day
        record.event("state", {"valence": 0.2, "needs": {"hunger": 0.4}}, who="entity")
    with _record(tmp_path, clock) as again:                      # a restart continues it
        again.event("action", {"verb": "wave"}, who="entity")
    days = rec.day_files(tmp_path)
    assert [p.stem for p in days] == ["2026-01-05", "2026-01-06"]
    verdict = rec.verify(tmp_path)
    assert verdict.ok, verdict.describe()
    kinds = [r["kind"] for r in rec.rows(tmp_path)]
    assert kinds == ["day.begin", "record.open", "heard", "said", "day.begin", "state",
                     "record.open", "action"]
    assert [r["seq"] for r in rec.rows(tmp_path)] == list(range(8))
    assert next(rec.rows(tmp_path, kinds=["heard"]))["data"]["text"] == "hello little one"


def _rewrite(path: Path, change) -> None:
    lines = path.read_text().splitlines()
    change(lines)
    path.write_text("\n".join(lines) + "\n")


@pytest.mark.parametrize("tamper", ["edit", "edit-personal", "delete", "swap", "append-forged"])
def test_any_edit_to_the_record_is_found(tmp_path, tamper):
    clock = Clock()
    with _record(tmp_path, clock) as record:
        for i in range(6):
            record.event("said", {"text": f"line {i}", "kind": "speech"}, who="entity", tick=i)
            record.event("state", {"valence": i / 10}, who="entity", tick=i)
    path = rec.day_files(tmp_path)[0]

    def first(lines, kind):
        return next(i for i, line in enumerate(lines) if json.loads(line)["kind"] == kind)

    def edit(lines):                                   # a state it was not in
        i = first(lines, "state")
        row = json.loads(lines[i])
        row["data"]["valence"] = 0.99
        lines[i] = json.dumps(row)

    def edit_personal(lines):                          # words it never said
        i = first(lines, "said")
        row = json.loads(lines[i])
        row["data"]["text"] = "something it never said"
        lines[i] = json.dumps(row)

    def append_forged(lines):
        last = json.loads(lines[-1])
        forged = {**last, "seq": last["seq"] + 1, "data": {"text": "forged"}, "prev": last["hash"]}
        forged["hash"] = "0" * 64
        lines.append(json.dumps(forged))

    changes = {"edit": edit, "edit-personal": edit_personal,
               "delete": lambda lines: lines.pop(5),
               "swap": lambda lines: lines.insert(3, lines.pop(4)),
               "append-forged": append_forged}
    _rewrite(path, changes[tamper])
    verdict = rec.verify(tmp_path)
    assert not verdict.ok, tamper


def test_a_crash_mid_row_loses_only_that_row(tmp_path):
    clock = Clock()
    with _record(tmp_path, clock) as record:
        record.event("note", {"text": "kept"})
    path = rec.day_files(tmp_path)[0]
    with path.open("a") as handle:
        handle.write('{"seq": 3, "t": 1, "kind": "no')               # cut off by a crash
    assert not rec.verify(tmp_path).ok
    assert rec.verify(tmp_path, live=True).ok, "a row being written is not a break"
    with _record(tmp_path, clock) as record:                            # the next start repairs
        record.event("note", {"text": "after"})
    assert rec.verify(tmp_path).ok
    assert [r["data"].get("text") for r in rec.rows(tmp_path, kinds=["note"])] == ["kept", "after"]


def test_an_anchor_copied_earlier_must_stay_in_the_chain(tmp_path):
    clock = Clock()
    with _record(tmp_path, clock) as record:
        record.event("note", {"text": "one"})
    anchor = json.loads((tmp_path / "head.json").read_text())["hash"]
    with _record(tmp_path, clock) as record:
        record.event("note", {"text": "two"})
    assert rec.verify(tmp_path, anchor=anchor).ok
    for path in rec.day_files(tmp_path):                       # rebuilt from scratch: a new chain
        path.unlink()
    with _record(tmp_path, clock) as record:
        record.event("note", {"text": "rewritten history"})
    assert rec.verify(tmp_path).ok and not rec.verify(tmp_path, anchor=anchor).ok


def test_sessions_mark_their_rows_and_say_whether_to_learn(tmp_path):
    clock = Clock()
    with _record(tmp_path, clock) as record:
        record.event("note", {"text": "before"})
        sid = record.begin("Mirror visit", protocol="mirror-1",
                           participants=[{"name": "Anna", "role": "researcher"}], learn=False)
        assert not record.learning()
        clock.t += 5
        record.mark("mark placed", note="red spot on forehead", who="Anna")
        record.event("heard", {"text": "who is that?", "speaker": "Anna"}, who="Anna")
        clock.t += 5
        record.end(sid, reason="done")
        assert record.learning()
        record.event("note", {"text": "after"})
    info = rec.session_info(tmp_path, sid)
    assert info["title"] == "Mirror visit" and info["learn"] is False and info["ended"]
    inside = [r["kind"] for r in rec.session_rows(tmp_path, sid)]
    assert inside == ["session.begin", "marker", "heard", "session.end"]
    ends = [r for r in rec.session_rows(tmp_path, sid) if r["kind"].startswith("session.")]
    assert [r["data"]["id"] for r in ends] == [sid, sid]
    assert [i["id"] for i in rec.list_sessions(tmp_path)] == [sid]


def test_a_forgotten_persons_words_are_gone_and_the_chain_holds(tmp_path):
    clock = Clock()
    with _record(tmp_path, clock) as record:
        record.event("heard", {"text": "my phone number is 4711", "speaker": "Anna",
                               "distance": 1.2}, who="Anna")
        record.event("said", {"text": "hello Anna", "to": "Anna"}, who="entity")
    path = rec.day_files(tmp_path)[0]
    lines = path.read_text().splitlines()
    heard = json.loads(lines[2])
    assert heard["salt"] and set(heard["salt"]) == {"text", "speaker", "@who"}
    before = heard["hash"]
    rec.erase(heard)
    assert heard["hash"] == before == rec.row_hash(heard)
    assert heard["data"] == {"text": rec.FORGOTTEN, "speaker": rec.FORGOTTEN, "distance": 1.2}
    assert heard["who"] == rec.FORGOTTEN and "salt" not in heard
    lines[2] = json.dumps(heard)
    path.write_text("\n".join(lines) + "\n")
    assert rec.verify(tmp_path).ok
    assert "phone number" not in path.read_text()     # words, not digits: hex is all over the file
    said = json.loads(lines[3])                                  # its own words: only "to" goes
    rec.erase(said, ["to"])
    assert said["data"]["text"] == "hello Anna" and said["hash"] == rec.row_hash(said)


def test_what_json_cannot_hold_is_made_plain(tmp_path):
    import numpy as np
    import torch

    with _record(tmp_path, Clock()) as record:
        row = record.event("state", {"valence": np.float32(0.25), "policy": torch.tensor([0.5, 0.5]),
                                     "broken": float("nan"), "where": tmp_path})
    assert row["data"]["valence"] == 0.25 and row["data"]["policy"] == [0.5, 0.5]
    assert row["data"]["broken"] is None and row["data"]["where"] == str(tmp_path)
    assert rec.verify(tmp_path).ok


def _hold(root: str, ready, release) -> None:
    with rec.ResearchRecord(root, provenance_of={}):
        ready.set()
        release.wait(10)


def test_one_process_writes(tmp_path):
    context = multiprocessing.get_context("spawn")
    ready, release = context.Event(), context.Event()
    other = context.Process(target=_hold, args=(str(tmp_path), ready, release))
    other.start()
    try:
        assert ready.wait(30)
        with pytest.raises(rec.RecordLocked):
            rec.ResearchRecord(tmp_path, provenance_of={})
        assert rec.verify(tmp_path).ok                                 # reading needs no lock
    finally:
        release.set()
        other.join(10)


def test_the_command_line_verifies_and_lists(tmp_path, capsys):
    from brain.research.__main__ import main

    with _record(tmp_path, Clock()) as record:
        record.end(record.begin("Visit", participants=[{"name": "Anna", "role": "researcher"}]))
    assert main(["--root", str(tmp_path), "verify"]) == 0
    assert main(["--root", str(tmp_path), "sessions"]) == 0
    out = capsys.readouterr().out
    assert "intact" in out and "Visit" in out and "Anna" in out


def test_listeners_see_each_row_and_a_failing_one_is_dropped(tmp_path):
    seen = []
    with _record(tmp_path, Clock()) as record:
        def alarm(row):                                       # writes rows of its own
            seen.append(row["kind"])
            if row["kind"] == "state" and row["data"].get("pain", 0) > 0.8:
                record.event("welfare", {"channel": "pain", "value": row["data"]["pain"]})

        def broken(row):
            raise ValueError("bad rule")

        record.listeners += [alarm, broken]
        record.event("state", {"pain": 0.9})
        record.event("state", {"pain": 0.1})
        assert record.listeners == [alarm]
    kinds = [r["kind"] for r in rec.rows(tmp_path)]
    assert kinds == ["day.begin", "record.open", "state", "welfare", "note", "state"]
    assert seen == ["state", "welfare", "state"]
    assert rec.verify(tmp_path).ok


def test_an_action_aimed_at_a_person_can_be_forgotten(tmp_path):
    with _record(tmp_path, Clock()) as record:
        row = record.event("action", {"verb": "wave", "target": "Anna", "move": 0.0}, who="entity")
    assert "target" in row["salt"]
    before = row["hash"]
    rec.erase(row, ["target"])
    assert row["data"] == {"verb": "wave", "target": rec.FORGOTTEN, "move": 0.0}
    assert rec.row_hash(row) == before


def test_a_clock_set_back_across_midnight_keeps_the_chain_in_order(tmp_path):
    clock = Clock(1_767_657_590.0)                               # 2026-01-05 23:59:50 UTC
    with _record(tmp_path, clock) as record:
        clock.t += 20                                            # 00:00:10 the next day
        record.event("note", {"text": "after midnight"})
        clock.t -= 30                                            # a time sync sets it back
        record.event("note", {"text": "clock went back"})
    with _record(tmp_path, clock) as record:                     # and after a restart
        record.event("note", {"text": "restarted, clock still behind"})
    assert rec.verify(tmp_path).ok
    notes = list(rec.rows(tmp_path, kinds=["note"]))
    assert [r["day"] for r in notes] == ["2026-01-06"] * 3
    assert notes[1]["t"] < notes[0]["t"], "a row keeps the time its clock gave"
