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
    clock = Running(dt.datetime(2026, 3, 1, 4, 30), 400.0)   # 30 minutes of night: 4.5 s here
    release = threading.Event()
    ran = []

    def stuck(minutes):
        ran.append(minutes)
        release.wait(10)                                       # far past its 3 minutes
        return {"summary": "done at last", "kept": True}

    phases = {n: (lambda minutes, n=n: ran.append(n) or {"summary": f"{n} done", "kept": True})
              for n in PHASES}
    phases["consolidate"] = stuck
    started = time.monotonic()
    report = run_night(phases, Window(), clock=clock, log=lambda *_: None, grace=0.3)
    elapsed = time.monotonic() - started
    try:
        assert clock() < dt.datetime(2026, 3, 1, 5, 0), clock()      # before the window closes
        assert elapsed < 4.5, elapsed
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
            time.sleep(0.05)
            return {"loss": 1.0}

    out = relive_phase(Trainer(), Day(), rows=1)(0.12 / 60.0)
    assert out["kept"] and out["cut_short"].startswith("relived ") and "of 8 stretches" in out["cut_short"]
    out = relive_phase(Trainer(), Day(), rows=1)(1.0)
    assert out["kept"] and "cut_short" not in out
