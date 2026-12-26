"""The verified prefix (``brain/research/verified.py``): closed days walked once, then confirmed
by their digest, without weakening what the whole walk catches.

The routine check confirms each closed day the anchored prefix vouches for by the SHA-256 of
its bytes and walks the rest row by row. A changed byte in a closed day, a truncated day, a day
and its entry rewritten together, an entry planted for a day not yet closed: each is caught.
Forgetting someone rewrites closed days; the writer walks each again, adds an entry for its new
bytes and says so in the record, and the next checks stay routine. The whole walk stays.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from brain.research import anchor as anchors
from brain.research import verified as vp
from brain.research.record import FORGOTTEN, ResearchRecord, erase, rows, verify

REPO = Path(__file__).resolve().parents[1]
T0 = 1_800_000_000.0                      # 2027-01-15 08:00 UTC


class Clock:
    def __init__(self, start: float = T0):
        self.now = start

    def __call__(self) -> float:
        return self.now


def _live(root: Path, clock: Clock, hours: int, who: str = "Anna") -> None:
    """A stretch of life: someone speaks, it answers, once an hour."""
    with ResearchRecord(root, clock=clock, provenance_of={}) as record:
        for i in range(hours):
            record.event("heard", {"text": f"hello {i}", "speaker": who}, who=who, tick=i)
            record.event("said", {"text": f"hello {who}", "to": who, "kind": "reply"}, who="entity", tick=i)
            record.event("state", {"valence": i / 100}, who="entity", tick=i)
            clock.now += 3600.0


def _days(root: Path):
    return sorted((root / "days").glob("*.jsonl"))


def _anchored(tmp_path: Path, days: int = 3):
    """A record of ``days`` days, anchored each day on another machine (a folder here)."""
    clock = Clock()
    root = tmp_path / "record"
    other = anchors.Folder(tmp_path / "other")
    for _ in range(days):
        _live(root, clock, 24)
        status, said = anchors.push(root, root / "anchors.jsonl", [other], clock=clock)
        assert status == 0, said
    return root, other, clock


def _rewrite_line(path: Path, number: int, change) -> None:
    lines = path.read_text().splitlines()
    row = json.loads(lines[number])
    change(row)
    lines[number] = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n")


def _check(root: Path, other) -> tuple:
    return anchors.check(root, root / "anchors.jsonl", [other], now=None)


# ------------------------------------------------------------------ the routine check
def test_closed_days_are_confirmed_by_their_digest_and_only_the_rest_is_walked(tmp_path):
    root, other, clock = _anchored(tmp_path)
    assert len(_days(root)) == 4                                   # three closed, one being written
    whole = verify(root)
    walked = vp.walk(root, live=True)
    assert walked.ok and walked.digested == 3 and walked.walked == 1, walked.how()
    fast = verify(root, incremental=True)
    assert fast.ok and (fast.rows, fast.head) == (whole.rows, whole.head)
    assert "confirmed by their digest" in fast.describe()
    # Every anchor carries the prefix's newest entry; the other machine has them.
    lines = anchors.parse(other.read())[0]
    assert len(lines) == 3 and all(a["verified"] for a in lines)
    prefix = vp.read(root)
    assert [e["day"] for e in prefix.entries] == [p.stem for p in _days(root)[:-1]]
    assert all(e["why"] == "closed" and e["prev"] == (prefix.entries[i - 1]["hash"] if i else vp.GENESIS)
               for i, e in enumerate(prefix.entries))
    assert prefix.position[lines[-1]["verified"]] == len(prefix.entries) - 1
    # The anchors inside closed days are known from the prefix, so a check through them
    # still confirms those days by their digest.
    status, said = _check(root, other)
    assert status == 0 and any("3 closed day(s) confirmed" in line for line in said), said
    assert verify(root, anchors=lines, incremental=True).ok
    assert verify(root, anchor=lines[0]["hash"], incremental=True).ok       # a hash alone, found in its day
    assert not verify(root, anchor="ab" * 32, incremental=True).ok


def test_without_an_anchored_prefix_the_routine_check_is_the_whole_walk(tmp_path):
    clock = Clock()
    root = tmp_path / "record"
    _live(root, clock, 60)
    walked = vp.walk(root)
    assert walked.ok and walked.digested == 0 and walked.walked == 3
    assert verify(root, incremental=True).rows == verify(root).rows
    # A prefix nobody anchored vouches for nothing: entries alone are not trusted.
    first = _days(root)[0]
    vp.append(root, [{"kind": "day", "day": first.stem, "bytes": 1, "sha256": "0" * 64, "rows": 1, "first": 0,
                      "start": "0" * 64, "head": "0" * 64, "anchors": {}, "why": "closed"}])
    walked = vp.walk(root)
    assert walked.ok and walked.digested == 0 and walked.trusted == 0


def test_the_cli_checks_the_routine_way_and_walks_whole_when_asked(tmp_path, capsys):
    from brain.research.__main__ import main

    root, other, clock = _anchored(tmp_path)
    assert main(["--root", str(root), "verify"]) == 0
    assert "confirmed by their digest" in capsys.readouterr().out
    assert main(["--root", str(root), "verify", "--full"]) == 0
    assert "confirmed by their digest" not in capsys.readouterr().out
    from brain.research.analysis import check

    assert "confirmed by their digest" in check(root).describe()
    whole = check(root, full=True)                              # the whole walk, as before
    assert whole.ok and not whole.how and whole.rows == check(root).rows


# ------------------------------------------------------------------ tampering
def test_a_changed_byte_in_a_closed_day_is_caught(tmp_path):
    root, other, clock = _anchored(tmp_path)
    closed = _days(root)[1]
    data = bytearray(closed.read_bytes())
    at = data.index(b'"valence":') + len(b'"valence":')
    data[at] = ord("9") if data[at] != ord("9") else ord("8")             # one byte of a state
    closed.write_bytes(bytes(data))
    for verdict in (verify(root), verify(root, incremental=True)):
        assert not verdict.ok and closed.name in verdict.problem and "do not match its hash" in verdict.problem
    assert "changed since it was verified" in verify(root, incremental=True).problem
    status, said = _check(root, other)
    assert status == 2 and any(line.startswith("BROKEN") for line in said), said
    assert anchors.push(root, root / "anchors.jsonl", [other], clock=clock)[0] == 2


def test_a_change_that_keeps_every_hash_is_caught_by_the_prefix(tmp_path):
    """Erasing a field by hand keeps every hash, so the whole walk cannot see it; the prefix,
    whose entry no longer describes the day, can."""
    root, other, clock = _anchored(tmp_path)
    closed = _days(root)[0]
    lines = closed.read_text().splitlines()
    number = next(i for i, line in enumerate(lines) if '"kind":"heard"' in line)
    _rewrite_line(closed, number, lambda row: erase(row))
    assert verify(root).ok                                                # the whole walk: nothing
    verdict = verify(root, incremental=True)
    assert not verdict.ok and "no entry says what changed it" in verdict.problem, verdict.problem
    assert _check(root, other)[0] == 2
    # An older copy put back (a forgetting undone) is said as such.
    root2, other2, clock2 = _anchored(tmp_path / "second")
    day = _days(root2)[0]
    before = day.read_bytes()
    with ResearchRecord(root2, clock=clock2, provenance_of={}) as record:
        record.rewrite_rows(lambda row: row.get("who") == "Anna" and row["day"] == day.stem and bool(erase(row)))
    assert anchors.push(root2, root2 / "anchors.jsonl", [other2], clock=clock2)[0] == 0
    day.write_bytes(before)
    assert verify(root2).ok
    verdict = verify(root2, incremental=True)
    assert not verdict.ok and "older copy" in verdict.problem, verdict.problem


def test_a_closed_day_and_its_prefix_rewritten_together_are_caught(tmp_path):
    root, other, clock = _anchored(tmp_path)
    closed = _days(root)[0]
    lines = closed.read_text().splitlines()
    number = next(i for i, line in enumerate(lines) if '"kind":"state"' in line)
    _rewrite_line(closed, number, lambda row: row["data"].update(valence=0.99))     # hash left wrong
    # Whoever did it rewrites the day's entry to the new bytes and chains the prefix again.
    prefix = vp.read(root)
    data = closed.read_bytes()
    import hashlib

    entries, head = [], vp.GENESIS
    for entry in prefix.entries:
        entry = dict(entry)
        if entry.get("day") == closed.stem:
            entry.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        entry["prev"] = head
        entry["hash"] = head = vp.entry_hash(entry)
        entries.append(entry)
    vp.log_path(root).write_text("".join(json.dumps(e, sort_keys=True, separators=(",", ":")) + "\n"
                                         for e in entries))
    verdict = verify(root, incremental=True)
    assert not verdict.ok and "no longer passes through the anchor" in verdict.problem
    assert "do not match its hash" in verdict.problem                      # the whole walk, instead
    status, said = _check(root, other)
    text = "\n".join(said)
    assert status == 2 and "PREFIX" in text and "BROKEN" in text, text
    # ...and the local copy's anchors too: the other machine's still catch it.
    local = root / "anchors.jsonl"
    local.write_text("".join(anchors.anchor_line({**a, "verified": head}) + "\n"
                             for a in anchors.parse(local.read_text())[0]))
    status, said = _check(root, other)
    text = "\n".join(said)
    assert status == 2 and "PREFIX" in text and "the local copy lacks" in text, text
    # Appending an entry for the new bytes instead of rewriting one: not anchored, so the
    # day is walked row by row, and the broken row found.
    root2, other2, clock2 = _anchored(tmp_path / "second")
    closed2 = _days(root2)[0]
    _rewrite_line(closed2, number, lambda row: row["data"].update(valence=0.99))
    walked = vp.walk(root2, live=True)
    entry = {**walked.prefix.entries[0]}
    data = closed2.read_bytes()
    entry.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest(), why="rewritten")
    vp.append(root2, [entry])
    verdict = verify(root2, incremental=True)
    assert not verdict.ok and "do not match its hash" in verdict.problem


def test_a_truncated_day_is_caught(tmp_path):
    root, other, clock = _anchored(tmp_path)
    closed = _days(root)[1]
    lines = closed.read_text().splitlines(keepends=True)
    closed.write_text("".join(lines[:-3]))                                  # whole rows cut off
    verdict = verify(root, incremental=True)
    assert not verdict.ok and closed.name in verdict.problem and "is not the day verified" in verdict.problem
    assert verdict.rows == verify(root).rows                               # the same break as the whole walk
    closed.write_text("".join(lines[:-1]) + lines[-1][:20])                 # cut mid-row
    verdict = verify(root, incremental=True)
    assert not verdict.ok and "unfinished" in verdict.problem
    assert _check(root, other)[0] == 2
    # A closed day removed whole, at the end: its entry says it is gone.
    root2, other2, clock2 = _anchored(tmp_path / "second")
    newest, last_closed = _days(root2)[-1], _days(root2)[-2]
    newest.unlink()
    last_closed.unlink()
    verdict = verify(root2, incremental=True)
    assert not verdict.ok and f"{last_closed.name} is gone" in verdict.problem, verdict.problem


def test_a_push_vouches_only_for_entries_it_confirmed(tmp_path):
    """An entry planted for the bytes of a copy prepared in advance is replaced by one the
    push confirmed, so the copy, put in later, is walked and caught."""
    import hashlib

    root, other, clock = _anchored(tmp_path)
    closed = _days(root)[0]
    planned = bytearray(closed.read_bytes())
    at = planned.index(b'"valence":') + len(b'"valence":')
    planned[at] = ord("9") if planned[at] != ord("9") else ord("8")
    entry = dict(vp.read(root).entries[0])
    entry.update(sha256=hashlib.sha256(bytes(planned)).hexdigest(), bytes=len(planned), why="rewritten")
    vp.append(root, [entry])
    status, said = anchors.push(root, root / "anchors.jsonl", [other], clock=clock)
    assert status == 0 and any("added" in line for line in said), said
    newest = [e for e in vp.read(root).entries if e.get("day") == closed.stem][-1]
    assert newest["why"] == "confirmed" and newest["sha256"] == hashlib.sha256(closed.read_bytes()).hexdigest()
    closed.write_bytes(bytes(planned))
    verdict = verify(root, incremental=True)
    assert not verdict.ok and "do not match its hash" in verdict.problem
    # An entry for the day still being written cannot be confirmed: the push refuses.
    root2, other2, clock2 = _anchored(tmp_path / "second")
    today = _days(root2)[-1]
    vp.append(root2, [{**vp.read(root2).entries[0], "day": today.stem}])
    status, said = anchors.push(root2, root2 / "anchors.jsonl", [other2], clock=clock2)
    assert status == 2 and any("still being written" in line for line in said), said


# ------------------------------------------------------------------ forgetting
def test_an_erase_walks_again_the_days_it_touched_and_the_checks_stay_routine(tmp_path):
    root, other, clock = _anchored(tmp_path)
    _live(root, clock, 2, who="Quinlan")                           # today, also them: no entry yet
    with ResearchRecord(root, clock=clock, provenance_of={}) as record:
        record.event("heard", {"text": "a word from Quinlan"}, who="Quinlan")
        before = {p.stem: p.read_bytes() for p in _days(root)}
        changed = record.rewrite_rows(lambda row: row.get("who") in ("Anna", "Quinlan") and
                                      row["day"] != _days(root)[1].stem and bool(erase(row)))
    assert changed > 0
    touched = [day for day, data in before.items() if (root / "days" / f"{day}.jsonl").read_bytes() != data]
    said = [r for r in rows(root) if r["kind"] == "record.verified"]
    assert len(said) == 1 and said[0]["who"] == ""
    closed = [p.stem for p in _days(root)[:-1]]
    redone = said[0]["data"]["days"]
    assert sorted(redone) == sorted(d for d in touched if d in closed) and all(v["ok"] for v in redone.values())
    assert _days(root)[1].stem not in redone                         # untouched: not walked again
    rewritten = [e for e in vp.read(root).entries if e.get("why") == "rewritten"]
    assert sorted(e["day"] for e in rewritten) == sorted(redone)
    assert said[0]["data"]["prefix"] == vp.read(root).head
    # Until the next anchor, the rewritten days are walked; the rest are confirmed by digest.
    walked = vp.walk(root, live=True)
    assert walked.ok and walked.digested == 1 and walked.walked == 3, walked.how()
    kept = _days(root)[1].stem
    assert all(r["who"] in ("", "entity", FORGOTTEN) for r in rows(root) if r["day"] != kept)
    # The next push vouches for the new entries, and the checks are routine again.
    status, lines = anchors.push(root, root / "anchors.jsonl", [other], clock=clock)
    assert status == 0, lines
    walked = vp.walk(root, live=True)
    assert walked.ok and walked.digested == 3 and walked.walked == 1, walked.how()
    assert _check(root, other)[0] == 0 and verify(root).ok


def test_forgetting_through_the_writer_keeps_the_prefix(tmp_path):
    """The record pass runs in the writer (governance): its rewrite walks again the closed
    days it touched, and the record pass's own chain check is the routine one. A fork's
    record kept on the research side is forgotten in place, beside it: it has no prefix of
    its own (a deposit brings days, sessions, head and alerts only), so its checks are the
    whole walk, before and after; and the sweep of other files leaves the prefix alone."""
    from brain.research import governance as gov
    from brain.research.participants import Registry

    root, other, clock = _anchored(tmp_path, days=2)
    kept = root / "experiments" / "fork-1" / "research"            # as the writer keeps a deposit
    fork_clock = Clock(T0 + 3600.0)
    _live(kept, fork_clock, 30)                                      # two days, naming Anna
    head = verify(kept).head
    registry = Registry.at(root)
    registry.add("Anna", "researcher", text_version="1")
    registry.save()
    prefix = vp.read(root)
    stores = gov.Stores(record=root, checkpoint=None, household=None, journal=None)
    report = gov.forget_person("Anna", stores, log=lambda text: None, clock=clock)
    assert report.passes["record"] == gov.DONE, report
    assert report.checks["chain"].startswith("ok: intact"), report.checks
    assert report.stores["deposited_forks"]["rows_erased"] > 0
    assert report.checks["deposited_forks"].startswith("ok:"), report.checks
    kinds = [r["kind"] for r in rows(root)]
    assert kinds.index("record.verified") < kinds.index("forget")
    assert vp.read(root).entries[:len(prefix.entries)] == prefix.entries    # added to, never changed
    assert not vp.log_path(kept).exists()
    for verdict in (verify(kept), verify(kept, incremental=True)):
        assert verdict.ok and verdict.head == head and not verdict.how
    assert all(r["who"] != "Anna" for r in rows(kept)) and "Anna" not in str(list(rows(kept)))
    assert vp.walk(root, live=True).ok
    assert anchors.push(root, root / "anchors.jsonl", [other], clock=clock)[0] == 0
    assert vp.walk(root, live=True).digested == 2


# ------------------------------------------------------------------ the whole walk, and rebase
def test_the_whole_walk_is_kept_and_a_lost_prefix_is_re_baselined(tmp_path):
    root, other, clock = _anchored(tmp_path)
    status, said = anchors.check(root, root / "anchors.jsonl", [other], full=True, clock=clock)
    assert status == 0 and any("walked whole" in line for line in said), said
    full = vp.read(root).newest_full()
    assert full["ok"] and full["rows"] == verify(root).rows
    assert vp.walk(root, live=True).ok                              # a full entry changes nothing
    # The prefix is lost: every check says so, until the owner re-baselines.
    vp.log_path(root).unlink()
    status, said = _check(root, other)
    assert status == 2 and any("PREFIX" in line for line in said), said
    status, said = anchors.rebase(root, root / "anchors.jsonl", [other], "verified.jsonl was lost", clock=clock)
    assert status == 0, said
    clock.now += 60
    assert _check(root, other)[0] == 0
    status, said = anchors.push(root, root / "anchors.jsonl", [other], clock=clock)
    assert status == 0 and any("3 closed day(s) added" in line for line in said), said
    assert vp.walk(root, live=True, trust=anchors.parse(other.read())[0]).digested == 3


def test_anchors_with_the_prefix_pass_the_forced_command(tmp_path):
    if not shutil.which("flock"):
        pytest.skip("flock (util-linux) is needed by the forced command")
    log = tmp_path / "nas" / "anchors.jsonl"
    log.parent.mkdir()
    script = REPO / "deploy" / "anchor-append.sh"

    def run(command, input=None, capture_output=True, text=True, timeout=None):
        env = {**os.environ, "SSH_ORIGINAL_COMMAND": command[-1], "HBP_ANCHOR_LOG": str(log)}
        return subprocess.run(["sh", str(script)], input=input, capture_output=True, text=True,
                              timeout=timeout, env=env)

    clock = Clock()
    root = tmp_path / "record"
    target = anchors.SSH("hbp-anchor@nas", run=run)
    for _ in range(2):
        _live(root, clock, 24)
        assert anchors.push(root, root / "anchors.jsonl", [target], clock=clock)[0] == 0
    lines = log.read_text().splitlines()
    assert '"verified"' in lines[-1] and all(anchors.LINE.match(line) for line in lines)
    assert anchors.check(root, root / "anchors.jsonl", [target], now=clock.now)[0] == 0
    # An old forced command refuses the new field: the push says what to do.
    def old(command, **kw):
        return subprocess.CompletedProcess(command, 1, "", "refused: not an anchor line\n")
    status, said = anchors.push(root, None, [anchors.SSH("x@old", run=old)], clock=clock)
    assert status == 1 and any("older than the verified prefix" in line for line in said), said


def test_the_writer_checks_the_chain_it_continues_as_it_starts(tmp_path):
    import time

    from brain.research.recorder import Recorder

    root, other, clock = _anchored(tmp_path)
    socket_path = tmp_path / "w.sock"
    if len(os.fsencode(str(socket_path))) > 100:
        pytest.skip("the temporary folder's path is too long for a Unix socket")
    said = []
    writer = Recorder(root, socket_path, [os.getuid()], [], log=said.append, clock=clock)
    try:
        deadline = time.monotonic() + 30
        while writer.chain is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert writer.chain is not None and writer.chain.ok
        assert any("confirmed by their digest" in line for line in said), said
    finally:
        writer.stop()
    closed = _days(root)[0]
    _rewrite_line(closed, 3, lambda row: row["data"].update(text="something else"))
    said = []
    writer = Recorder(root, socket_path, [os.getuid()], [], log=said.append, clock=clock)
    try:
        deadline = time.monotonic() + 30
        while writer.chain is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert writer.chain is not None and not writer.chain.ok
        deadline = time.monotonic() + 10
        while not any(r["kind"] == "note" and "broken as it started" in str(r["data"].get("text"))
                      for r in rows(root)) and time.monotonic() < deadline:
            writer.record._sync(force=True)
            time.sleep(0.02)
        assert any("BROKEN" in line for line in said), said
    finally:
        writer.stop()
    assert any(r["kind"] == "note" and "broken as it started" in str(r["data"].get("text")) for r in rows(root))


def test_system_check_says_the_chain_and_its_last_whole_walk(tmp_path):
    import system_check as sc

    root, other, clock = _anchored(tmp_path)
    local = root / "anchors.jsonl"

    def state(now, weekly=True):
        checklist = sc.Checklist()
        sc._check_chain(checklist, root, local, now, weekly=weekly)
        (found,) = checklist.checks
        assert found.name == "record's chain"
        return found

    found = state(clock.now)
    assert found.state == sc.WARN and "no whole walk kept yet" in found.detail and "confirmed by" in found.detail
    assert state(clock.now, weekly=False).state == sc.OK                 # no weekly timer here: nothing to miss
    assert anchors.check(root, local, [other], full=True, clock=clock)[0] == 0
    found = state(clock.now + 3600)
    assert found.state == sc.OK and "found it intact" in found.detail, found.detail
    found = state(clock.now + 9 * 86400)
    assert found.state == sc.WARN and "older than 8 days" in found.detail
    _rewrite_line(_days(root)[0], 2, lambda row: row["data"].update(text="something else"))
    found = state(clock.now + 3600)
    assert found.state == sc.FAIL and "do not match its hash" in found.detail


# ------------------------------------------------------------------ the research page's digests
def _same_size_change(path: Path) -> None:
    """One byte of a state value changed in place: the file keeps its size."""
    data = bytearray(path.read_bytes())
    at = data.index(b'"valence":') + len(b'"valence":')
    data[at] = ord("9") if data[at] != ord("9") else ord("8")
    with open(path, "r+b") as handle:
        handle.write(bytes(data))


def test_the_page_hashes_a_closed_day_once_and_again_when_it_changes(tmp_path):
    """The research page keeps each closed day's digest by the file's identity (device,
    inode, size, modification and change times): a re-check hashes no closed day that did
    not change, and every way of changing one is still caught."""
    import time

    from brain.research.page import Verifier

    root, other, clock = _anchored(tmp_path)
    page = Verifier(root)
    page.cache.RECENT = 0.0                         # the files here were written a moment ago
    first = page.describe(fresh=True)
    assert first["ok"] and page.cache.hashed == 3 and page.cache.hits == 0, first
    again = page.describe(fresh=True)
    assert again["ok"] and page.cache.hashed == 3 and page.cache.hits == 3, again
    assert "3 closed day(s) confirmed by their digest" in again["verdict"]
    _live(root, clock, 1)                           # today grows: walked again, no closed day hashed
    assert page.describe()["ok"] and page.cache.hashed == 3 and page.cache.hits == 6

    closed = _days(root)[1]
    original, before = closed.read_bytes(), closed.stat()
    time.sleep(0.05)                                # past one tick of the file system's clock
    # 1. Changed in place, the same size: its modification time moves on.
    _same_size_change(closed)
    assert closed.stat().st_size == before.st_size and closed.stat().st_mtime_ns != before.st_mtime_ns
    broken = page.describe()
    assert not broken["ok"] and "changed since it was verified" in broken["problem"], broken
    # 2. Put back, then changed again with its modification time set back: the change
    #    time still moved on, and only the clock could set it back.
    closed.write_bytes(original)
    os.utime(closed, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert page.describe(fresh=True)["ok"]
    hashed = page.cache.hashed
    time.sleep(0.05)
    _same_size_change(closed)
    os.utime(closed, ns=(before.st_atime_ns, before.st_mtime_ns))
    now = closed.stat()
    assert (now.st_dev, now.st_ino, now.st_size, now.st_mtime_ns) == \
        (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns)    # all but the change time
    broken = page.describe()
    assert not broken["ok"] and "changed since it was verified" in broken["problem"], broken
    assert page.cache.hashed == hashed + 1
    # 3. Grown by a line: its size.
    closed.write_bytes(original)
    assert page.describe(fresh=True)["ok"]
    with open(closed, "ab") as handle:
        handle.write(original.splitlines(keepends=True)[-1])
    assert not page.describe()["ok"]
    # 4. Another file renamed over it, the same size and times: its inode.
    copy = closed.with_name("copy")
    copy.write_bytes(original)
    time.sleep(0.05)
    _same_size_change(copy)
    os.utime(copy, ns=(before.st_atime_ns, before.st_mtime_ns))
    os.replace(copy, closed)
    assert not page.describe()["ok"]
    closed.write_bytes(original)
    assert page.describe()["ok"]


def test_a_day_changed_a_moment_ago_is_not_kept(tmp_path):
    """Within one tick of the file system's clock a second change could keep every time as
    it was: a file changed in the last ``RECENT`` seconds is hashed each time."""
    root, other, clock = _anchored(tmp_path, days=1)
    cache = vp.DigestCache()
    closed = _days(root)[0]
    for _ in range(2):
        assert cache.digest(closed)[1] == closed.stat().st_size
    assert cache.hashed == 2 and cache.hits == 0
    cache.RECENT = 0.0
    cache.digest(closed)
    cache.digest(closed)
    assert cache.hashed == 3 and cache.hits == 1


# ------------------------------------------------------------------ the checks of forgetting
def test_the_checks_of_forgetting_read_only_the_rows_the_prefix_indexes(tmp_path, monkeypatch):
    """``governance.verify_redactions`` and system_check's withdrawals read the forget rows,
    notes and redacted copies where the anchored prefix says they are in each closed day it
    vouches for, not every row; what they catch is still caught."""
    import system_check as sc

    from brain.research import governance as gov
    from brain.research import record as rec
    from brain.research.participants import Registry

    root, other, clock = _anchored(tmp_path, days=3)
    registry = Registry.at(root)
    registry.add("Anna", "researcher", text_version="1")
    registry.save()
    stores = gov.Stores(record=root, checkpoint=None, household=None, journal=None)
    report = gov.forget_person("Anna", stores, log=lambda text: None, clock=clock)
    assert report.passes["record"] == gov.DONE and report.checks["redactions"].startswith("ok:"), report.checks
    with ResearchRecord(root, clock=clock, provenance_of={}) as record:
        record.event("note", {"text": "the kettle is new"}, who="")
    clock.now += 86400.0
    _live(root, clock, 2, who="Bo")                 # a new day: the forget row's closes
    assert anchors.push(root, root / "anchors.jsonl", [other], clock=clock)[0] == 0
    every = [row for row in rows(root) if rec.indexed(row)]
    assert {r["kind"] for r in every} >= {"forget", "note"} and sum("redacted" in r for r in every) > 0
    closed = len(_days(root)) - 1
    entries = [e for e in vp.read(root).entries if vp.day_entry(e)]
    assert all("indexed" in e for e in entries)

    def no_whole_read(*args, **kwargs):
        raise AssertionError("every row of the record was read")

    with monkeypatch.context() as patched:
        patched.setattr(rec, "rows", no_whole_read)
        patched.setattr(gov, "rows", no_whole_read)
        walked = vp.walk(root, live=True)
        assert walked.ok and walked.digested == closed and walked.walked == 1, walked.how()
        found = vp.read_indexed(root, walked)
        assert found.rows == every and found.read_whole == 0 and not found.whole
        redactions = gov.verify_redactions(root)
        assert redactions.ok and redactions.copies == sum("redacted" in r for r in every)
        assert f"{closed} closed day(s) confirmed by their digest" in redactions.describe()
        checklist = sc.Checklist()
        sc.check_withdrawals(checklist, root, visitors_file=tmp_path / "none.json", experiments=tmp_path / "none")
        (check,) = checklist.checks
        assert check.state == sc.OK and "1 withdrawn" in check.detail and "confirmed by their digest" in check.detail

    # A day whose entry has no index (made before there was one), or whose row at an
    # offset is not the one indexed there, is read whole: the same rows.
    plain = vp.walk(root, live=True)
    plain.indexed = [(path, None) for path, _ in plain.indexed]
    assert vp.read_indexed(root, plain).rows == every and vp.read_indexed(root, plain).read_whole == closed + 1
    moved = vp.walk(root, live=True)
    path, places = next((p, o) for p, o in moved.indexed if o)
    moved.indexed[0] = (path, {seq: 0 for seq in places})
    assert vp.read_indexed(root, moved).rows == every and vp.read_indexed(root, moved).read_whole == 1

    # A redacted copy changed in a closed day the prefix vouches for is still found.
    day = next(p for p in _days(root)[:-1] if b'"redacted"' in p.read_bytes())
    lines = day.read_text().splitlines()
    i = next(i for i, line in enumerate(lines) if '"redacted"' in line)
    row = json.loads(lines[i])
    key = next(iter(row["redacted"]))
    row["redacted"][key] = "words nobody said"
    lines[i] = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
    day.write_text("\n".join(lines) + "\n")
    assert verify(root).ok                                              # outside every hash...
    redactions = gov.verify_redactions(root)
    assert not redactions.ok and "was changed" in redactions.problem       # ...but committed to
    checklist = sc.Checklist()
    sc.check_withdrawals(checklist, root, visitors_file=tmp_path / "none.json", experiments=tmp_path / "none")
    (check,) = checklist.checks
    assert check.state == sc.FAIL and "redacted copy was changed" in check.detail
