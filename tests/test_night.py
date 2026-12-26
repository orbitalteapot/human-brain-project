"""It sleeps between 01:00 and 05:00, and is done by morning.

The clock is simulated: a phase "takes" the minutes it was given by moving the clock.
The night must stay inside its window, keep the margin before it closes, share the time
in order, skip what there is no time for, survive a phase that fails, and say what each
phase did. Outside the window it does not sleep at all. A phase that does not keep to
its time does not keep the night past its end (a clock that runs, faster than real
time): it is left behind, and the life wakes when the window closes whatever the night
is doing. What a phase's time cut short is said in the night's report.
"""

from __future__ import annotations

import datetime as dt
import threading
import time
from types import SimpleNamespace

import pytest

from brain.agency.night import DEFAULT_PHASES, NightReport, Window, remember_night, run_night

PHASES = ("consolidate", "practice", "connect", "tune", "improve")


class Clock:
    def __init__(self, start):
        self.now = start

    def __call__(self):
        return self.now


def _phase(clock, name, used=1.0, kept=True, fail=False, seen=None):
    def run(minutes):
        if seen is not None:
            seen[name] = minutes
        if fail:
            raise RuntimeError("a bad dream")
        clock.now += dt.timedelta(minutes=minutes * used)
        return {"summary": f"{name} done", "kept": kept}
    return run


def test_the_window_crosses_midnight_and_parses():
    window = Window.parse("23:30-04:00")
    assert window.contains(dt.datetime(2026, 1, 1, 23, 45))
    assert window.contains(dt.datetime(2026, 1, 2, 3, 59))
    assert not window.contains(dt.datetime(2026, 1, 2, 4, 0))
    assert window.closes(dt.datetime(2026, 1, 1, 23, 45)) == dt.datetime(2026, 1, 2, 4, 0)
    with pytest.raises(ValueError):
        Window.parse("1am-5am")


UTC = dt.timezone.utc
#: The nights the clocks change in Oslo in 2027, each as (the morning's date, then instants in
#: UTC): 22:00 the evening before, 01:00 when the window opens, 01:30 before the change, 03:30
#: after it, 01:00 and 05:00 on the house's clock, and 04:00 and 23:30 the evening before (the
#: 23:30-04:00 window). In March 02:00 CET becomes 03:00 CEST; in October 03:00 CEST becomes
#: 02:00 CET.
CHANGES = {
    "march": (dt.date(2027, 3, 28), dict(
        evening=dt.datetime(2027, 3, 27, 21, 0, tzinfo=UTC), opening=dt.datetime(2027, 3, 28, 0, 0, tzinfo=UTC),
        before=dt.datetime(2027, 3, 28, 0, 30, tzinfo=UTC), after=dt.datetime(2027, 3, 28, 1, 30, tzinfo=UTC),
        one=dt.datetime(2027, 3, 28, 0, 0, tzinfo=UTC), five=dt.datetime(2027, 3, 28, 3, 0, tzinfo=UTC),
        four=dt.datetime(2027, 3, 28, 2, 0, tzinfo=UTC), late=dt.datetime(2027, 3, 27, 22, 30, tzinfo=UTC)),
        180),
    "october": (dt.date(2027, 10, 31), dict(
        evening=dt.datetime(2027, 10, 30, 20, 0, tzinfo=UTC), opening=dt.datetime(2027, 10, 30, 23, 0, tzinfo=UTC),
        before=dt.datetime(2027, 10, 30, 23, 30, tzinfo=UTC), after=dt.datetime(2027, 10, 31, 2, 30, tzinfo=UTC),
        one=dt.datetime(2027, 10, 30, 23, 0, tzinfo=UTC), five=dt.datetime(2027, 10, 31, 4, 0, tzinfo=UTC),
        four=dt.datetime(2027, 10, 31, 3, 0, tzinfo=UTC), late=dt.datetime(2027, 10, 30, 21, 30, tzinfo=UTC)),
        300),
}


def _house_clock(source: str, monkeypatch):
    """The house's clock as ``source`` gives it, as a reading of an instant: ``fallback``, a
    machine without a zone database (``Locale.at``: the file's rule, an offset only);
    ``offset``, a zone database here but a clock that carries the offset alone (as
    ``datetime.now().astimezone()`` does on a machine set to Oslo); ``zone``, the zone
    database's own zone."""
    from world import locale

    house = locale.load_locale()
    if source == "fallback":
        monkeypatch.setattr(locale, "ZoneInfo", None)
        assert house.zone() is None
        return house.at
    zone = house.zone()
    if zone is None:
        pytest.skip("no zone database here")
    if source == "offset":
        return lambda instant: instant.astimezone(dt.timezone(instant.astimezone(zone).utcoffset()))
    return lambda instant: instant.astimezone(zone)


@pytest.mark.parametrize("change", sorted(CHANGES))
@pytest.mark.parametrize("source", ["fallback", "offset", "zone"])
def test_the_window_ends_on_the_mornings_own_clock_the_nights_the_clocks_change(change, source, monkeypatch):
    """Found in review: the window's ends kept the offset of the time they were asked at. On
    the house's clock without a zone database (an offset only), the night the clocks go
    forward closed at 06:00 and the night they go back at 04:00; asked the evening before,
    the next night opened an hour off too."""
    from brain.agency.night import minutes_between

    morning, at, hours = CHANGES[change]
    read = _house_clock(source, monkeypatch)
    window, late = Window(), Window.parse("23:30-04:00")
    for name in ("evening", "opening", "before", "after"):
        closes = window.closes(read(at[name]))
        assert closes == at["five"], (name, closes)                 # the same instant ...
        assert closes.strftime("%H:%M") == "05:00" and closes.date() == morning   # ... read as 05:00
    assert window.opens(read(at["evening"])) == at["one"]
    assert window.opens(read(at["evening"])).strftime("%H:%M") == "01:00"
    assert minutes_between(read(at["opening"]), window.closes(read(at["opening"]))) == pytest.approx(hours)
    assert late.opens(read(at["evening"])) == at["late"]
    assert late.closes(read(at["evening"])) == at["four"] and late.closes(read(at["before"])) == at["four"]
    assert late.closes(read(at["after"])).strftime("%H:%M") == "04:00"
    # The whole night on that clock: its phases get its real length, less the margin, and
    # it ends at 04:45 on the house's clock.
    instant = [at["opening"]]
    given = []

    def phase(minutes):
        given.append(minutes)
        instant[0] += dt.timedelta(minutes=minutes)
        return {"summary": "ok"}

    report = run_night({name: phase for name in PHASES}, window, clock=lambda: read(instant[0]),
                       log=lambda *_: None)
    assert sum(given) == pytest.approx(hours - 15, abs=0.01)
    assert instant[0] == at["five"] - dt.timedelta(minutes=15) and report.ended == "04:45"


def test_the_phases_and_their_shares():
    assert tuple(name for name, _ in DEFAULT_PHASES) == PHASES
    assert dict(DEFAULT_PHASES) == pytest.approx(
        {"consolidate": 0.20, "practice": 0.25, "connect": 0.25, "tune": 0.15, "improve": 0.15})
    assert sum(share for _, share in DEFAULT_PHASES) == pytest.approx(1.0)


def test_a_full_night_shares_the_time_and_ends_before_morning():
    clock = Clock(dt.datetime(2026, 3, 1, 1, 0))
    seen = {}
    phases = {n: _phase(clock, n, seen=seen) for n in PHASES}
    report = run_night(phases, Window(), clock=clock, log=lambda *_: None)
    assert [p["phase"] for p in report.phases] == list(PHASES)
    total = sum(seen.values())
    assert total == pytest.approx(240 - 15, abs=0.01)          # four hours minus the margin
    assert seen["practice"] == pytest.approx(total * 0.25, abs=0.5)
    assert seen["connect"] == pytest.approx(total * 0.25, abs=0.5)
    assert seen["consolidate"] == pytest.approx(total * 0.20, abs=0.5)
    assert seen["improve"] == pytest.approx(total * 0.15, abs=0.5)
    assert clock.now <= dt.datetime(2026, 3, 1, 4, 45)
    assert report.changed and report.began == "01:00"
    assert "connect done" in report.describe()


def test_a_late_start_still_finishes_in_time():
    clock = Clock(dt.datetime(2026, 3, 1, 4, 30))
    seen = {}
    phases = {n: _phase(clock, n, seen=seen) for n in PHASES}
    report = run_night(phases, Window(), clock=clock, log=lambda *_: None)
    assert clock.now <= dt.datetime(2026, 3, 1, 4, 45)
    assert sum(seen.values()) <= 15.01
    # Every phase still runs, in order, in the quarter of an hour left.
    assert [p["phase"] for p in report.phases] == list(PHASES)
    assert all(p["summary"].endswith("done") for p in report.phases)


def test_a_phase_that_overruns_leaves_the_rest_less_not_the_morning():
    clock = Clock(dt.datetime(2026, 3, 1, 1, 0))
    seen = {}
    phases = {n: _phase(clock, n, seen=seen) for n in PHASES}
    phases["consolidate"] = _phase(clock, "consolidate", used=3.0, seen=seen)   # 3x its share
    run_night(phases, Window(), clock=clock, log=lambda *_: None)
    assert seen["practice"] < 225 * 0.25 * 0.6               # the rest shrank to fit
    assert seen["connect"] < 225 * 0.25 * 0.6
    assert clock.now <= dt.datetime(2026, 3, 1, 4, 45)

    clock = Clock(dt.datetime(2026, 3, 1, 1, 0))             # one that eats the whole night
    phases = {n: _phase(clock, n) for n in PHASES}
    phases["consolidate"] = _phase(clock, "consolidate", used=5.0)
    report = run_night(phases, Window(), clock=clock, log=lambda *_: None)
    assert [p["summary"].startswith("skipped") for p in report.phases[1:]] == [True] * 4


def test_a_failing_phase_does_not_cost_the_rest_of_the_night():
    clock = Clock(dt.datetime(2026, 3, 1, 1, 0))
    phases = {n: _phase(clock, n) for n in PHASES}
    phases["consolidate"] = _phase(clock, "consolidate", fail=True)
    report = run_night(phases, Window(), clock=clock, log=lambda *_: None)
    assert report.phases[0]["summary"].startswith("failed: RuntimeError")
    assert [p["summary"] for p in report.phases[1:]] == ["practice done", "connect done", "tune done",
                                                         "improve done"]


def test_it_does_not_sleep_in_the_day_and_says_what_is_missing():
    clock = Clock(dt.datetime(2026, 3, 1, 14, 0))
    report = run_night({}, Window(), clock=clock, log=lambda *_: None)
    assert "not inside 01:00-05:00" in report.phases[0]["summary"]
    clock = Clock(dt.datetime(2026, 3, 1, 1, 0))
    report = run_night({"tune": _phase(clock, "tune")}, Window(), clock=clock, log=lambda *_: None)
    assert report.phases[0]["summary"] == "not part of this brain yet"


def test_the_night_is_remembered():
    remembered = []

    class Life:
        def remember_self(self, **kwargs):
            remembered.append(kwargs)

    report = NightReport(window="01:00-05:00", began="01:00", ended="04:44",
                         phases=[{"phase": "connect", "summary": "formed vision->speech"}], changed=True)
    remember_night(Life(), report)
    assert remembered[0]["kind"] == "sleep" and "formed vision->speech" in remembered[0]["text"]


# ------------------------------------------------------------------ a night that keeps its end
class Running:
    """The house's clock running ``ratio`` times faster than real time, from ``start``."""

    def __init__(self, start, ratio):
        self.start, self.ratio, self.origin = start, ratio, time.monotonic()

    def __call__(self):
        return self.start + dt.timedelta(seconds=(time.monotonic() - self.origin) * self.ratio)


def test_a_slow_phase_does_not_push_the_night_past_its_end():
    """A phase that ignores its budget (a survey that ran whole: 69 minutes against a night
    of 0.2) is left behind when the night has to end; nothing starts after it, nothing of
    the night is kept, and the night ends before its window closes."""
    clock = Running(dt.datetime(2026, 3, 1, 4, 30), 300.0)   # 30 minutes of night: 6 s here
    release = threading.Event()
    ran = []

    def stuck(minutes):
        ran.append(minutes)
        release.wait(15)                                       # far past its 3 minutes
        return {"summary": "done at last", "kept": True}

    phases = {n: (lambda minutes, n=n: ran.append(n) or {"summary": f"{n} done", "kept": True})
              for n in PHASES}
    phases["consolidate"] = stuck
    started = time.monotonic()
    report = run_night(phases, Window(), clock=clock, log=lambda *_: None, grace=0.3)
    elapsed = time.monotonic() - started
    try:
        assert clock() < dt.datetime(2026, 3, 1, 5, 0), clock()      # before the window closes
        assert elapsed < 6.0, elapsed
        assert len(ran) == 1                                          # nothing started after it
        assert report.abandoned == "consolidate" and not report.changed
        assert report.cut_short == ["consolidate"]
        assert report.phases[0]["summary"].startswith("left behind")
        assert all(p["summary"].startswith("skipped: consolidate was still running") for p in report.phases[1:])
        assert "consolidate was still running when the night had to end" in report.describe()
    finally:
        release.set()


def test_a_phase_that_runs_late_but_ends_is_waited_for_and_nothing_starts_after_the_end():
    clock = Clock(dt.datetime(2026, 3, 1, 1, 0))
    phases = {n: _phase(clock, n) for n in PHASES}
    phases["practice"] = _phase(clock, "practice", used=4.0)    # past the night's end, not its close
    report = run_night(phases, Window(), clock=clock, log=lambda *_: None, grace=0.0)
    assert not report.abandoned and report.phases[1]["summary"] == "practice done"
    assert [p["summary"].startswith("skipped") for p in report.phases[2:]] == [True] * 3


def test_what_a_phase_cut_short_is_in_the_report():
    clock = Clock(dt.datetime(2026, 3, 1, 1, 0))
    phases = {n: _phase(clock, n) for n in PHASES}
    improve = phases["improve"]
    phases["improve"] = lambda minutes: {**improve(minutes), "cut_short": "3 of 24 items per family"}
    report = run_night(phases, Window(), clock=clock, log=lambda *_: None)
    assert report.cut_short == ["improve"] and report.changed and not report.abandoned
    assert report.phases[-1]["cut_short"] == "3 of 24 items per family"
    assert "cut short: 3 of 24 items per family" in report.describe()


def test_an_accelerated_night_waits_for_its_phase_and_starts_nothing_after():
    """An accelerated day's night (run_life): the next day trains the same trainer, so a
    phase running late is waited for, never left behind."""
    clock = Running(dt.datetime(2026, 3, 1, 4, 30), 600.0)
    ran = []

    def slow(minutes):
        time.sleep(3.0)                                        # the night's end passes meanwhile
        ran.append("consolidate")
        return {"summary": "slept", "kept": True}

    phases = {n: (lambda minutes, n=n: ran.append(n) or {"summary": "x", "kept": True}) for n in PHASES}
    phases["consolidate"] = slow
    report = run_night(phases, Window(), clock=clock, log=lambda *_: None, grace=0.0, abandon=False)
    assert ran == ["consolidate"] and not report.abandoned and report.changed
    assert all(p["summary"].startswith("skipped") for p in report.phases[1:])


def test_the_life_wakes_when_its_window_closes_even_if_its_night_has_not_ended():
    from brain.embodiment.night import Night

    now = [dt.datetime(2026, 3, 1, 4, 50)]
    release = threading.Event()

    def phases():                                     # its phases are never ready
        release.wait(10)
        return {}

    reports = []
    night = Night(Window(), phases, clock=lambda: now[0], log=lambda *_: None, after=reports.append,
                  grace=0.2)
    lying = SimpleNamespace(body=SimpleNamespace(asleep=True, posture="lying"), seen=[], events=[])
    try:
        night.tick(lying)
        assert night.state == "sleeping" and night.tick(lying).verb != "wake"
        now[0] = dt.datetime(2026, 3, 1, 5, 0)        # the window closes
        assert night.tick(lying).verb != "wake"       # a grace of real time first
        time.sleep(0.3)
        assert night.tick(lying).verb == "wake" and night.late
    finally:
        release.set()
    night.wait(10)
    assert reports and reports[0].abandoned == "the night" and not reports[0].changed


def test_relive_says_how_much_of_the_day_it_could_relive():
    from brain.embodiment.night import relive_phase

    class Day:
        stretches = [(i, [], 0.0) for i in range(8)]

        def __len__(self):
            return 80

        def batches(self, rows=1):
            for i in range(len(self.stretches) // rows):
                yield i

        def clear(self):
            self.stretches = []

    class Trainer:
        def step(self, kind, batch):
            time.sleep(0.1)
            return {"loss": 1.0}

    out = relive_phase(Trainer(), Day(), rows=1)(0.35 / 60.0)
    assert out["kept"] and out["cut_short"].startswith("relived ") and "of 8 stretches" in out["cut_short"]
    out = relive_phase(Trainer(), Day(), rows=1)(1.0)
    assert out["kept"] and "cut_short" not in out


# ------------------------------------------------------------------ one night a night
def _asleep_in_bed():
    return SimpleNamespace(body=SimpleNamespace(asleep=True, posture="lying"), seen=[], events=[])


def _a_life_night(now, ledger, grown, reports, built, record_says=None):
    """A life's night as ``live_in_world.Living`` makes one: its phases (the owner's growth
    step in tune), its morning, its ledger beside the checkpoint."""
    from brain.embodiment.night import Night

    def phases():
        built.append(now[0])

        def relive(minutes):
            now[0] += dt.timedelta(minutes=minutes)
            return {"summary": "relived the day", "kept": True}

        def tune(minutes):
            grown.append(now[0])
            now[0] += dt.timedelta(minutes=minutes)
            return {"summary": "as its owner asked, one layer deeper", "kept": True}

        return {"relive": relive, "tune": tune}

    return Night(Window(), phases, clock=lambda: now[0], log=lambda *_: None, after=reports.append,
                 ledger=ledger, confirm=record_says, grace=0.0)


def _sleep_through(night, now, until=None):
    """Tick a night from bedtime to awake; the clock moved to ``until`` once its thread ended."""
    lying = _asleep_in_bed()
    night.tick(lying)
    night.wait(10)
    if until is not None:
        now[0] = until
    for _ in range(4):
        action = night.tick(lying)
        if night.state == "awake" or action is None:
            break
        if action.verb == "wake":
            lying = SimpleNamespace(body=SimpleNamespace(asleep=False, posture="lying"), seen=[], events=[])


def test_a_restart_after_its_night_rests_until_morning_and_sleeps_no_second_night(tmp_path):
    """The two-machine rehearsal's finding: restarting the life inside its window (./hbp update,
    backup, restore, a crash) put it to bed again, and it slept another night and took another
    of the owner's growth steps. One night a night: tonight's is in the ledger beside the
    checkpoint, and a start inside the same window rests in bed until the window closes, with no
    phase, no growth and no second report; the next night sleeps as ever."""
    from brain.agency.night import NightLedger

    ledger_path = tmp_path / "life.pt.night.json"
    now, grown, reports, built = [dt.datetime(2027, 1, 6, 1, 0)], [], [], []
    first = _a_life_night(now, NightLedger(ledger_path), grown, reports, built)
    _sleep_through(first, now)
    assert first.state == "awake" and len(grown) == 1 and len(reports) == 1
    kept = NightLedger(ledger_path).read()
    assert kept["night"] == "2027-01-05" and kept["state"] == "ended" and kept["how"] == "finished"
    assert kept["phases"] == ["relive", "tune"]

    # ./hbp update at 03:10: a new process, the same checkpoint, the same night.
    now[0] = dt.datetime(2027, 1, 6, 3, 10)
    again = _a_life_night(now, NightLedger(ledger_path), grown, reports, built)
    lying = _asleep_in_bed()
    assert again.tick(lying).verb == "none" and again.state == "resting"
    assert "the night of 2027-01-05 ran 01:00-" in again.resting
    for minute in range(0, 100, 10):                        # it rests, in bed, until 05:00
        now[0] = dt.datetime(2027, 1, 6, 3, 20) + dt.timedelta(minutes=minute)
        assert again.tick(lying).verb == "none" and again.state == "resting"
    up = SimpleNamespace(body=SimpleNamespace(asleep=False, posture="lying", position=(0.0, 0.0, 0.0),
                                              heading=0.0, gaze=(0.0, 0.0)), seen=[], events=[])
    assert again.tick(up).verb == "sleep" and again.state == "resting"     # woken: back to sleep
    now[0] = dt.datetime(2027, 1, 6, 5, 0)
    assert again.tick(lying).verb == "wake" and again.state == "waking"
    standing = SimpleNamespace(body=SimpleNamespace(asleep=False, posture="lying"), seen=[], events=[])
    assert again.tick(standing).verb == "stand" and again.state == "awake"
    assert again.thread is None and not again.due()
    assert len(built) == 1 and len(grown) == 1 and len(reports) == 1       # no second night
    assert NightLedger(ledger_path).read() == kept

    # The next night, after another restart by day: it sleeps, and takes the next step.
    now[0] = dt.datetime(2027, 1, 7, 1, 0)
    third = _a_life_night(now, NightLedger(ledger_path), grown, reports, built)
    _sleep_through(third, now)
    assert len(built) == 2 and len(grown) == 2 and len(reports) == 2
    assert NightLedger(ledger_path).read()["night"] == "2027-01-06"


def test_a_restart_in_the_middle_of_a_night_does_not_sleep_it_again(tmp_path):
    """A night whose process stopped after a phase began (nothing of it saved: a night saves
    in the morning) is not slept again in the same window: its diary, what improve wrote and
    the owner's step it took would be a second set. It rests until morning; the next night
    takes up what it did not keep. A night stopped before any phase began (its phases still
    being made: the shards awaited, the trainer loaded) begins again, since nothing of it
    happened."""
    from brain.agency.night import NightLedger

    ledger_path = tmp_path / "life.pt.night.json"
    stopped = NightLedger(ledger_path)                     # the process ./hbp update stopped
    stopped.began(dt.datetime(2027, 1, 6, 1, 2), Window())
    stopped.phase("diary", dt.datetime(2027, 1, 6, 1, 3))
    stopped.phase("relive", dt.datetime(2027, 1, 6, 1, 4))
    entry = NightLedger(ledger_path).unfinished()
    assert entry is not None and NightLedger.rule(entry) == "interrupted"
    assert "interrupted in relive" in NightLedger.describe(entry)

    now, grown, reports, built = [dt.datetime(2027, 1, 6, 2, 15)], [], [], []
    restarted = _a_life_night(now, NightLedger(ledger_path), grown, reports, built)
    lying = _asleep_in_bed()
    restarted.tick(lying)
    assert restarted.state == "resting" and "interrupted in relive" in restarted.resting
    now[0] = dt.datetime(2027, 1, 6, 5, 0)
    assert restarted.tick(lying).verb == "wake"
    assert not built and not grown and not reports
    # Settled once (the life says it, and writes that night's report, as it starts).
    ledger = NightLedger(ledger_path)
    ledger.settle(ledger.unfinished(), now=dt.datetime(2027, 1, 6, 2, 15))
    assert ledger.unfinished() is None and NightLedger.rule(ledger.read()) == "interrupted"

    # Stopped before any phase began: it begins again.
    early = NightLedger(ledger_path)
    early.began(dt.datetime(2027, 1, 7, 1, 1), Window())
    now[0] = dt.datetime(2027, 1, 7, 1, 4)
    assert NightLedger.rule(NightLedger(ledger_path).tonight(now[0])) == "again"
    restarted = _a_life_night(now, NightLedger(ledger_path), grown, reports, built)
    _sleep_through(restarted, now)
    assert len(built) == 1 and len(grown) == 1 and len(reports) == 1
    assert NightLedger(ledger_path).read()["how"] == "finished"


def test_the_record_confirms_a_night_the_ledger_does_not_know(tmp_path):
    """Where the ledger says nothing of tonight (lost, or written elsewhere) and the research
    record has a real night's report from tonight, it rests too."""
    from brain.agency.night import NightLedger

    now, grown, reports, built = [dt.datetime(2027, 1, 6, 2, 0)], [], [], []
    asked = []

    def record_says(when):
        asked.append(when)
        return Window().opened_on(when) == "2027-01-06"

    night = _a_life_night(now, NightLedger(tmp_path / "x.night.json"), grown, reports, built,
                          record_says=record_says)
    night.tick(_asleep_in_bed())
    assert night.state == "resting" and "research record" in night.resting and asked
    assert not built


def test_a_shard_lost_mid_night_is_said_once_plainly_and_its_error_in_full_once():
    """The rehearsal's finding: every phase skipped after a core shard was lost repeated
    gloo's whole message. Now it is said once, plainly (``shard1 was lost during relive: it
    stopped answering (Connection closed by peer ...)``), in the report and the record's
    ``lost``; the later phases say only that the night was abandoned; and the error in full
    is in the log once."""
    from brain.regionparallel.pipeline import ShardLost, plain_cause

    gloo = RuntimeError("[../third_party/gloo/gloo/transport/tcp/pair.cc:534] Connection closed by peer "
                        "[192.168.100.12]:41532\nException raised from handleRemotePendingIO at "
                        "../third_party/gloo/gloo/transport/tcp/pair.cc:534 (most recent call first):\n"
                        "frame #0: c10::Error::Error(...) + 0x96 (0x7f in libc10.so)")
    who = "core shard shard1 (rank 1)"
    lost = ShardLost(f"{who} stopped answering: RuntimeError: {str(gloo).splitlines()[0][:200]}",
                     shard="shard1", cause=plain_cause(gloo), detail=f"{who} stopped answering: RuntimeError: {gloo}")
    clock = Clock(dt.datetime(2027, 1, 6, 1, 0))

    def relive(minutes):
        raise lost

    phases = {name: _phase(clock, name) for name in PHASES}
    phases["relive"] = relive
    lines = []
    order = (("relive", 0.25),) + tuple((name, share * 0.75) for name, share in DEFAULT_PHASES)
    report = run_night(phases, Window(), order=order, clock=clock, log=lines.append)
    plain = "shard1 was lost during relive: it stopped answering (Connection closed by peer [192.168.100.12]:41532)"
    assert report.abandoned == "relive" and report.lost == plain and not report.changed
    later = [p["summary"] for p in report.phases[1:]]
    assert later == ["skipped: the night was abandoned in relive"] * len(PHASES)
    told = report.describe()
    assert told.count(plain) == 1 and "pair.cc" not in told and "nothing of tonight is saved" in told
    log = "\n".join(lines)
    assert log.count("frame #0") == 1 and log.count("Connection closed by peer") == 2   # plainly, and in full
    assert all("Connection closed" not in line for line in lines if "skipped" in line)
