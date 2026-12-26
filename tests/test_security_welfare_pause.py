"""Security: only the entity's next night lifts the welfare pause, as the writer's clock says.

When sustained pain or distress ends a research session, no new session may begin until
after the entity's next night, unless the owner lifts the pause (``welfare.resume``). The
night's ``report`` row is the life's own, so a life whose code is faulty or changed by
itself could write one at any hour. Here (``docs/security-review.md``, H1): a report lifts
the pause only when the record's writer, by its own clock, sees it arrive inside the night
in the house's time (Europe/Oslo, 01:00-05:00 unless the writer is given another window),
after the welfare row, as the first report of that night. A report at any other time is
kept as a plain row, with a note saying it lifted nothing; a time the life gives changes
nothing; the owner's ``resume`` still works; and a restart keeps all of it, since the pause
is read back from rows the writer writes itself.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from brain.research import recorder as rec
from brain.research.capture import Capture
from brain.research.record import (LIFTED, NIGHT_ENV, RESUME, HouseNight, ResearchPaused,
                                   ResearchRecord, pause_of, rows, verify)
from brain.research.recorder import RecorderRefused
from test_research_recorder import Clock, _remote, _writer

OSLO = ZoneInfo("Europe/Oslo")
LIFE, OWNER = 5001, 5002


def oslo(day: str, hhmm: str) -> float:
    """Unix time of ``hhmm`` on ``day`` on the house's wall clock in Oslo."""
    return dt.datetime.fromisoformat(f"{day}T{hhmm}").replace(tzinfo=OSLO).timestamp()


def _paused_by_welfare(record: ResearchRecord, clock: Clock) -> dict:
    """A welfare rule ended a session, as the writer's rules write it."""
    sid = record.begin("a visit", participants=[{"name": "Anna", "role": "researcher"}])
    record.event("welfare", {"rule": "pain", "action": "end_sessions", "sessions": [sid],
                             "channel": "pain", "value": 0.9, "message": "pain 0.9 for 35 s"})
    record.end(sid, reason="welfare")
    assert record.paused is not None and record.paused["rule"] == "pain"
    return record.paused


def _report(record, **data):
    return record.event("night", {"phase": "report", "summary": "slept", "kept": False, **data},
                        who="entity")


def _kinds(root: Path, *kinds: str, record=None) -> list:
    if record is not None:
        record._sync(force=True)                          # what the writer holds, on disk to read
    return [r for r in rows(root, kinds=list(kinds))]


# ------------------------------------------------------------------ the house's night
def test_the_night_is_oslos_wall_clock_with_its_summer_time():
    night = HouseNight()
    assert str(night) == "01:00-05:00 Europe/Oslo"
    # Winter: Oslo is UTC+1. 03:30 UTC is 04:30 there (inside); 04:30 UTC is 05:30 (outside).
    assert night.night_of(dt.datetime(2027, 1, 15, 3, 30, tzinfo=dt.timezone.utc).timestamp()) == "2027-01-15"
    assert night.night_of(dt.datetime(2027, 1, 15, 4, 30, tzinfo=dt.timezone.utc).timestamp()) is None
    # Summer: UTC+2. 23:30 UTC on 30 June is 01:30 on 1 July there (inside); 03:30 UTC is
    # 05:30 (outside, though a fixed UTC+1 would say 04:30).
    assert night.night_of(dt.datetime(2027, 6, 30, 23, 30, tzinfo=dt.timezone.utc).timestamp()) == "2027-07-01"
    assert night.night_of(dt.datetime(2027, 7, 1, 3, 30, tzinfo=dt.timezone.utc).timestamp()) is None
    assert night.night_of(oslo("2027-01-15", "14:00")) is None
    assert night.night_of(oslo("2027-01-15", "00:59")) is None
    assert night.night_of(oslo("2027-01-15", "05:00")) is None
    # A window across midnight is one night, named by the day it began.
    late = HouseNight("23:30-04:00")
    assert late.night_of(oslo("2027-01-15", "23:45")) == "2027-01-15"
    assert late.night_of(oslo("2027-01-16", "03:59")) == "2027-01-15"
    assert late.night_of(oslo("2027-01-16", "12:00")) is None
    with pytest.raises(ValueError):
        HouseNight("after dark")


# ------------------------------------------------------------------ the writer's rule, in one process
def test_a_night_report_by_day_does_not_lift_the_pause(tmp_path):
    root, clock = tmp_path / "research", Clock(oslo("2027-01-15", "13:00"))
    with ResearchRecord(root, clock=clock, provenance_of={}) as record:
        pause = _paused_by_welfare(record, clock)
        clock.now = oslo("2027-01-15", "14:00")
        report = _report(record)
        assert record.paused == pause                             # still paused
        with pytest.raises(ResearchPaused, match="until after its next night"):
            record.begin("sneaking in after a report by day")
    assert pause_of(root)["seq"] == pause["seq"]
    # The report is kept, as the plain row it is; the writer says it lifted nothing.
    assert [r["seq"] for r in _kinds(root, "night")] == [report["seq"]]
    assert _kinds(root, LIFTED) == []
    (said,) = [r["data"]["text"] for r in _kinds(root, "note") if "night report" in r["data"]["text"]]
    assert f"row {report['seq']}" in said and "did not lift the welfare pause" in said
    assert "2027-01-15 14:00 (Europe/Oslo)" in said and "outside the night (01:00-05:00)" in said
    assert verify(root).ok


def test_the_first_report_inside_the_next_night_lifts_it(tmp_path):
    root, clock = tmp_path / "research", Clock(oslo("2027-01-15", "13:00"))
    with ResearchRecord(root, clock=clock, provenance_of={}) as record:
        pause = _paused_by_welfare(record, clock)
        clock.now = oslo("2027-01-16", "02:00")
        report = _report(record)
        assert record.paused is None
        (lifted,) = _kinds(root, LIFTED, record=record)
        assert lifted["seq"] > report["seq"] and lifted["who"] == ""
        assert lifted["data"] == {"by": "night", "night": "2027-01-16", "report": report["seq"],
                                  "at": "2027-01-16 02:00", "zone": "Europe/Oslo", "window": "01:00-05:00",
                                  "paused_by": pause["seq"], "rule": "pain"}
        clock.now = oslo("2027-01-16", "09:00")
        record.end(record.begin("the next morning"), "done")
    assert pause_of(root) is None and verify(root).ok


def test_a_time_the_sender_gives_changes_nothing(tmp_path):
    root, clock = tmp_path / "research", Clock(oslo("2027-01-15", "13:00"))
    with ResearchRecord(root, clock=clock, provenance_of={}) as record:
        _paused_by_welfare(record, clock)
        clock.now = oslo("2027-01-15", "14:00")
        # The row says 02:00, and so does its data; the writer's clock says 14:00.
        _report(record, t=oslo("2027-01-16", "02:00"), at="02:00")
        record.event("night", {"phase": "report"}, who="entity", t=oslo("2027-01-16", "02:00"))
        assert record.paused is not None
        # And the other way round: by the writer's clock it is the night, whatever the row says.
        clock.now = oslo("2027-01-16", "02:00")
        record.event("night", {"phase": "report"}, who="entity", t=oslo("2027-01-16", "14:00"))
        assert record.paused is None
    (lifted,) = _kinds(root, LIFTED)
    assert lifted["data"]["at"] == "2027-01-16 02:00"


def test_only_the_first_report_of_a_night_lifts_it_and_a_restart_remembers_which(tmp_path):
    root, clock = tmp_path / "research", Clock(oslo("2027-01-16", "02:00"))
    with ResearchRecord(root, clock=clock, provenance_of={}) as record:
        _report(record)                                       # the night's own report, before any pause
        clock.now = oslo("2027-01-16", "02:30")
        _paused_by_welfare(record, clock)
        clock.now = oslo("2027-01-16", "03:00")
        _report(record)                                       # a second report the same night
        assert record.paused is not None
    # A restart in the same night: still not the first report of that night.
    clock.now = oslo("2027-01-16", "03:30")
    with ResearchRecord(root, clock=clock, provenance_of={}) as record:
        assert record.paused is not None and record.reported_night == "2027-01-16"
        _report(record)
        assert record.paused is not None
        notes = [r["data"]["text"] for r in _kinds(root, "note", record=record)]
        assert sum("the night of 2027-01-16 had already reported" in text for text in notes) == 2
        clock.now = oslo("2027-01-17", "01:30")                 # the next night
        _report(record)
        assert record.paused is None
    assert len(_kinds(root, LIFTED)) == 1 and verify(root).ok


def test_the_owners_resume_still_lifts_it_and_a_restart_keeps_each_state(tmp_path):
    root, clock = tmp_path / "research", Clock(oslo("2027-01-15", "13:00"))
    with ResearchRecord(root, clock=clock, provenance_of={}) as record:
        _paused_by_welfare(record, clock)
        clock.now = oslo("2027-01-15", "18:00")
        _report(record)
    with ResearchRecord(root, clock=clock, provenance_of={}) as record:     # a restart: still paused
        assert record.paused is not None
        with pytest.raises(ResearchPaused):
            record.begin("x")
        lifted = record.resume("I sat with it; it is calm", who="Owner")
        assert lifted["kind"] == RESUME and record.paused is None
    with ResearchRecord(root, clock=clock, provenance_of={}) as record:     # and lifted after one
        assert record.paused is None
        record.end(record.begin("resumed"), "done")
    assert pause_of(root) is None and verify(root).ok


def test_reading_the_pause_back_reads_the_writers_rows_and_stops_at_its_newest_start(tmp_path):
    root, clock = tmp_path / "research", Clock(oslo("2027-01-15", "13:00"))
    with ResearchRecord(root, clock=clock, provenance_of={}) as record:
        pause = _paused_by_welfare(record, clock)
    clock.now = oslo("2027-01-20", "12:00")                     # days later, a new day file
    with ResearchRecord(root, clock=clock, provenance_of={}) as record:
        assert record.paused == pause
    (opened,) = [r for r in _kinds(root, "record.open") if r["day"] == "2027-01-20"]
    assert opened["data"]["paused"] == pause
    # Reading back needs only the newest day: the writer's record.open said the pause there.
    older = root / "days" / "2027-01-15.jsonl"
    older.write_text("\n" * len(older.read_text().splitlines()))
    assert pause_of(root) == pause


# ------------------------------------------------------------------ through the writer's process
def _life_through_the_writer(tmp_path, clock, accounts, **options):
    writer = _writer(tmp_path, life=(LIFE,), admin=(OWNER,), clock=clock,
                     credentials=lambda conn: (4242, accounts.pop(0), 4242), **options)
    accounts.append(LIFE)
    life = _remote(tmp_path)
    return writer, life


def _pain_through(capture: Capture, clock: Clock) -> None:
    sid = capture.begin("a hard session", participants=[{"name": "Anna", "role": "researcher"}])
    for _ in range(9):                                    # pain 0.9 for 40 s of the writer's time
        capture.state({"interoception": {"pain": 0.9}, "valence": 0.0, "arousal": 0.1})
        clock.now += 5.0
    assert sid not in capture.record.open_sessions and capture.paused is not None


def test_through_the_writer_the_life_lifts_nothing_by_day_nor_with_times_of_its_own(tmp_path):
    clock, accounts = Clock(oslo("2027-01-15", "13:00")), []
    writer, life = _life_through_the_writer(tmp_path, clock, accounts)
    try:
        capture = Capture(life, log=lambda text: None)
        _pain_through(capture, clock)
        clock.now = oslo("2027-01-15", "14:00")
        seen = []
        life.listeners.append(seen.append)
        capture.night("report", summary="slept", kept=False, t=oslo("2027-01-16", "02:00"), at="02:00")
        life.call("event", kind="night", data={"phase": "report"}, who="entity", t=oslo("2027-01-16", "02:00"))
        assert life.paused is not None
        with pytest.raises(ResearchPaused):
            capture.begin("again")
        # Every row's time is the writer's; the life gives none.
        assert [r["t"] for r in seen if r["kind"] == "night"] == [clock.now, clock.now]
        assert any(r["kind"] == "note" and "did not lift the welfare pause" in r["data"]["text"] for r in seen)
        with pytest.raises(ValueError, match="time"):
            life.event("night", {"phase": "report"}, t=oslo("2027-01-16", "02:00"))
        # The rows that lift the pause, or say it, are the writer's own.
        for kind in (LIFTED, RESUME, "record.open"):
            with pytest.raises(RecorderRefused, match="writer's own"):
                life.event(kind, {"by": "night", "paused": None, "reason": "it says so"})
        assert life.paused is not None
        # The owner's resume still lifts it.
        accounts.append(OWNER)
        with _remote(tmp_path) as owner:
            assert owner.resume("I checked on it; it is well", who="Owner")["kind"] == RESUME
        capture.note("after")                             # the life's view catches up
        assert capture.paused is None
        life.close()
    finally:
        writer.stop()
    root = tmp_path / "record"
    assert _kinds(root, LIFTED) == [] and verify(root).ok


def test_through_the_writer_the_next_night_lifts_it_and_restarts_keep_it(tmp_path):
    clock, accounts = Clock(oslo("2027-01-15", "13:00")), []
    writer, life = _life_through_the_writer(tmp_path, clock, accounts)
    try:
        capture = Capture(life, log=lambda text: None)
        _pain_through(capture, clock)
        clock.now = oslo("2027-01-15", "23:00")
        capture.night("report", summary="slept early", kept=False)
        assert life.paused is not None
        life.close()
    finally:
        writer.stop()

    # The writer restarts (an update, a reboot): still paused.
    clock.now = oslo("2027-01-16", "02:10")
    writer, life = _life_through_the_writer(tmp_path, clock, accounts)
    try:
        capture = Capture(life, log=lambda text: None)
        capture.note("awake again")                       # the first reply brings the writer's view
        assert life.paused is not None and life.paused["rule"] == "pain"
        assert life.hello["night"] == "01:00-05:00 Europe/Oslo"
        capture.night("report", summary="slept", kept=False)
        assert life.paused is None
        life.close()
    finally:
        writer.stop()

    # And again: lifted stays lifted.
    clock.now = oslo("2027-01-16", "09:00")
    writer, life = _life_through_the_writer(tmp_path, clock, accounts)
    try:
        capture = Capture(life, log=lambda text: None)
        capture.end(capture.begin("the next morning"), "done")
        life.close()
    finally:
        writer.stop()
    root = tmp_path / "record"
    (lifted,) = _kinds(root, LIFTED)
    assert lifted["data"]["at"] == "2027-01-16 02:10" and pause_of(root) is None and verify(root).ok


def test_the_writer_keeps_the_night_it_is_told(tmp_path, monkeypatch):
    clock, accounts = Clock(oslo("2027-01-15", "13:00")), []
    writer, life = _life_through_the_writer(tmp_path, clock, accounts, night_window="20:00-22:00")
    try:
        assert life.hello["night"] == "20:00-22:00 Europe/Oslo"
        capture = Capture(life, log=lambda text: None)
        _pain_through(capture, clock)
        clock.now = oslo("2027-01-16", "02:00")              # the default night, not this writer's
        capture.night("report", summary="slept", kept=False)
        assert life.paused is not None
        clock.now = oslo("2027-01-16", "21:00")
        capture.night("report", summary="slept", kept=False)
        assert life.paused is None
        life.close()
    finally:
        writer.stop()
    with pytest.raises(ValueError, match="HH:MM-HH:MM"):
        rec.Recorder(tmp_path / "other", tmp_path / "o.sock", [LIFE], night_window="dusk-dawn",
                     log=lambda text: None)
    # The command line's default is $HBP_NIGHT_WINDOW, as the units and containers set it.
    seen = {}
    monkeypatch.setattr(rec, "_serve", lambda args: seen.setdefault("window", args.night_window) and 0)
    monkeypatch.setenv(NIGHT_ENV, "23:30-04:00")
    rec.main(["serve", "--root", str(tmp_path / "x")])
    assert seen["window"] == "23:30-04:00"
    monkeypatch.delenv(NIGHT_ENV)
    seen.clear()
    rec.main(["serve", "--root", str(tmp_path / "x"), "--night-window", "00:30-04:30"])
    assert seen["window"] == "00:30-04:30"


def test_a_life_that_writes_its_own_record_judges_by_its_own_window(tmp_path, monkeypatch):
    """Without a writer process (one account), the record in the life's process keeps the
    life's ``--window``; else ``$HBP_NIGHT_WINDOW``; else 01:00-05:00."""
    from brain.research.capture import open_capture

    capture = open_capture(tmp_path / "own", token=False, night="19:48-21:48")
    try:
        assert str(capture.record.night) == "19:48-21:48 Europe/Oslo"
    finally:
        capture.close()
    monkeypatch.setenv(NIGHT_ENV, "00:30-04:30")
    with ResearchRecord(tmp_path / "env", provenance_of={}) as record:
        assert str(record.night.window) == "00:30-04:30"
    monkeypatch.delenv(NIGHT_ENV)
    with ResearchRecord(tmp_path / "default", provenance_of={}) as record:
        assert str(record.night.window) == "01:00-05:00"


def test_the_writer_says_which_real_night_reported_and_a_restart_remembers(tmp_path):
    """One night a night (docs/night.md): a life started again inside its window asks the
    record whether tonight's night already reported. The writer keeps the newest night a real
    night's report arrived in, by its own clock (``lived_night``): an accelerated day's
    compressed night does not count, a report by day does not, and a restart of the writer
    reads it back; through the writer's socket the life reads it from every reply's view."""
    root, clock = tmp_path / "research", Clock(oslo("2027-01-16", "01:20"))
    with ResearchRecord(root, clock=clock, provenance_of={}) as record:
        assert record.lived_night is None
        _report(record, accelerated=True)                      # its infancy, lived inside the window
        assert record.reported_night == "2027-01-16" and record.lived_night is None
        clock.now = oslo("2027-01-16", "04:45")
        _report(record, saved=True)                            # the night's own report
        assert record.lived_night == "2027-01-16"
        clock.now = oslo("2027-01-16", "14:00")
        _report(record)                                        # by day: no night's
        assert record.lived_night == "2027-01-16"
    with ResearchRecord(root, clock=clock, provenance_of={}) as record:
        assert record.lived_night == "2027-01-16"
        assert Capture(record, log=lambda text: None).lived_night == "2027-01-16"

    clock, accounts = Clock(oslo("2027-01-17", "02:00")), []
    writer, life = _life_through_the_writer(tmp_path / "w", clock, accounts)
    try:
        capture = Capture(life, log=lambda text: None)
        capture.note("awake")
        assert capture.lived_night is None
        capture.night("report", summary="slept", kept=True)
        assert capture.lived_night == "2027-01-17"
        life.close()
    finally:
        writer.stop()
    writer, life = _life_through_the_writer(tmp_path / "w", clock, accounts)     # ./hbp update at 03:00
    try:
        capture = Capture(life, log=lambda text: None)
        clock.now = oslo("2027-01-17", "03:00")
        capture.note("restarted")
        assert capture.lived_night == "2027-01-17"
        life.close()
    finally:
        writer.stop()
