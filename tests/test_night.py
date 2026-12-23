"""It sleeps between 01:00 and 05:00, and is done by morning.

The clock is simulated: a phase "takes" the minutes it was given by moving the clock.
The night must stay inside its window, keep the margin before it closes, share the time
in order, skip what there is no time for, survive a phase that fails, and say what each
phase did. Outside the window it does not sleep at all.
"""

from __future__ import annotations

import datetime as dt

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
