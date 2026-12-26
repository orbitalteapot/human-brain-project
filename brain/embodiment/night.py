"""Night in the world: at the window's opening it goes to bed, sleeps, and the night runs.

Between 01:00 and 05:00 in the house's local time (``brain/agency/night.py``'s ``Window``
and ``house_clock``: Europe/Oslo, whatever zone the machine keeps; any other window the
owner sets) a being that lives in a world goes to its bed — walking there the way its
caregiver would, if it does not yet find its own way — lies down and sleeps
(``verb="sleep"``). While its body sleeps, the brain's night runs: the phases
``night.py`` runs, plus **relive** — the day it lived in the world, replayed through the
same training step accelerated life uses (``LifespanTrainer.step("world", ...)``): its
moments with memory carried, every objective, and its actions scored by what followed.
When the night is done (or the window closes) it wakes (``verb="wake"``) and gets up.

**One night a night.** Given a ``NightLedger`` (``brain/agency/night.py``: the life keeps one
beside its checkpoint), a night writes there as it begins, as each phase starts and when it
ends; a life started again inside its window (``./hbp update``, ``backup``, ``restore``, a
crash) reads it at bedtime. When tonight's night ended, or was interrupted after a phase
began, it goes to bed and **rests** (``state="resting"``) until the window closes: no phase
runs, nothing grows, no second report. Only a night stopped before any phase began starts
again. ``confirm`` (the life's research record: a night's report already arrived tonight)
makes it rest too where the ledger says nothing.

**It wakes on time.** ``run_night`` leaves behind a phase still running near the window's
end; should the night still not be over when the window closes (its phases being made, a
morning that does not end), the body wakes all the same, a ``grace`` of real seconds
later at most, and what the night does after that is not taken (``Night.late``: its report
says the night was left behind, and the life keeps the brain it has).

The world keeps going while it sleeps; its body is sent nothing but rest.
"""

from __future__ import annotations

import datetime as dt
import math
import threading
import time
from typing import Callable, Dict, Optional, Sequence, Tuple

from world.api import Action, Observation

from ..agency.night import (DEFAULT_PHASES, GRACE_SECONDS, NightLedger, NightReport, Phase, Window,
                             house_clock, later_by, minutes_between, run_night)
from . import caregiver

#: The night with a world: the day relived first, then the phases every night has.
EMBODIED_PHASES: Tuple[Tuple[str, float], ...] = (("relive", 0.25),) + tuple(
    (name, share * 0.75) for name, share in DEFAULT_PHASES)


class Bedtime:
    """Getting to bed: toward the bed while it is in view (searching otherwise), then
    lie down and sleep; if no bed is found in ``patience`` ticks, it lies down where it
    is. At night a house is dark and a bed cannot be seen, so where the bed is has to
    be remembered: whenever it sees a bed it notes where that is, from its own felt
    position and heading (``remember``), and in the dark it walks there by feel."""

    def __init__(self, patience: int = 150):
        self.patience = patience
        self.ticks = 0
        self.bed: Optional[Tuple[str, float, float]] = None      # id, x, y (world frame)

    def reset(self) -> None:
        """Start counting its patience again (a new bedtime)."""
        self.ticks = 0

    def remember(self, obs: Observation) -> None:
        """Note where a bed in view is, in the world frame: from its own position and heading, the
        gaze, the bed's bearing and its floor distance."""
        for seen in obs.seen:
            if seen.kind in caregiver.BED and not seen.reflection:
                x, y = obs.body.position[0], obs.body.position[1]
                ahead = obs.body.heading + obs.body.gaze[0] + seen.bearing
                across = caregiver.across(seen)
                self.bed = (seen.id, x + across * math.cos(ahead), y + across * math.sin(ahead))
                return

    def action(self, obs: Observation) -> Action:
        """What to send on the way to bed: sleep once lying, stand up from a fall or a chair, lie
        down where it is once out of patience; walk to a bed in view as the caregiver would, or in
        the dark toward the bed it remembers, and lie on it once close."""
        self.ticks += 1
        self.remember(obs)
        body = obs.body
        if body.asleep:
            return Action()
        if body.posture == "lying":
            return Action(verb="sleep")
        if body.posture in ("fallen", "sitting"):
            return Action(verb="stand")
        if self.ticks > self.patience:
            return Action(verb="lie")
        if any(s.kind in caregiver.BED and not s.reflection for s in obs.seen) or self.bed is None:
            return caregiver.guide(obs, night=True)
        ident, bx, by = self.bed                      # in the dark: by feel, to where it was
        x, y = body.position[0], body.position[1]
        bearing = math.atan2(by - y, bx - x) - (body.heading + body.gaze[0])
        bearing = (bearing + math.pi) % (2 * math.pi) - math.pi
        distance = math.hypot(bx - x, by - y)
        too_far = any("too far" in e for e in obs.events)
        if distance < 1.8 and not too_far and abs(bearing) < 0.8:
            return Action(verb="lie", target=ident)   # a bed is big: its edge is nearer
        turn = max(min(bearing * 2.5, 1.0), -1.0)
        # Slowly, in the dark: walking into furniture at a run is how bodies fall.
        return Action(forward=0.5 if abs(bearing) < 0.4 else 0.0, turn=turn, target=ident)


def relive_phase(trainer, recorder, rows: int = 4) -> Phase:
    """Replay the day's recorded stretches through the world step, within the budget. A
    day longer than the budget is relived as far as it goes, and the report says how far
    (``cut_short``): the rest is let go with the day."""

    def run(minutes: float) -> Dict[str, object]:
        deadline = time.monotonic() + minutes * 60.0
        steps, ticks, losses = 0, len(recorder), []
        kept = len(getattr(recorder, "stretches", []) or [])
        planned = kept // max(1, min(rows, kept)) if kept else 0      # recorder.batches' count
        for batch in recorder.batches(rows=rows):
            if time.monotonic() > deadline:
                break
            metrics = trainer.step("world", batch)
            losses.append(float(metrics.get("loss", 0.0)))
            steps += 1
        recorder.clear()
        if not steps:
            if planned:
                return {"summary": f"no time to relive the day ({planned} stretches let go)",
                        "kept": False, "cut_short": f"relived none of {planned} stretches of the day"}
            return {"summary": "nothing lived today to relive", "kept": False}
        out = {"summary": f"relived {ticks} ticks of the day in {steps} stretches "
                          f"(loss {losses[0]:.3f} -> {losses[-1]:.3f})", "kept": True}
        if steps < planned:
            out["cut_short"] = f"relived {steps} of {planned} stretches of the day before its time ran out"
            out["summary"] = (f"relived {steps} of {planned} stretches of the day ({ticks} ticks lived) "
                              f"before its time ran out (loss {losses[0]:.3f} -> {losses[-1]:.3f})")
        return out

    return run


def compressed(phases: Dict[str, Phase], window: Window, start: dt.datetime, minutes: float
               ) -> Tuple[Dict[str, Phase], Callable[[], dt.datetime]]:
    """A whole night in ``minutes`` of real time: a clock that starts at ``start`` and runs
    as many times faster as the window's remaining span is longer than ``minutes``, and
    the phases given their budgets in real minutes. Every phase keeps its share and its
    order; only the wall-clock length changes (an accelerated day's night, a test)."""
    span = minutes_between(start, window.closes(start))
    ratio = max(span / max(float(minutes), 1e-6), 1.0)
    origin = time.monotonic()

    def clock() -> dt.datetime:
        return later_by(start, (time.monotonic() - origin) * ratio / 60.0)

    def scaled(run: Phase) -> Phase:
        return lambda budget: run(budget / ratio)

    return {name: scaled(run) for name, run in phases.items()}, clock


class Night:
    """One night for a being in a world: bedtime, the phases in a thread while its body
    sleeps, and waking. ``tick(obs)`` is called every tick by the living loop and says
    what to send; ``asleep`` is whether the brain is busy with the night.

    ``compress_to`` (minutes, 0: off): the night's phases run in that much real time,
    each with its share (``compressed``) — for accelerated days and tests.

    ``grace`` (real seconds): how long past the window's close (on the night's clock) a
    night still running is waited for before the body wakes without it (``late``).

    ``ledger`` (a ``NightLedger``): one night a night across restarts (the module's
    docstring); ``confirm(now)``: whether the record says tonight's night already reported.

    ``trained()``: what of the brain tonight trains when not all of it — asked once its
    phases are made (``phases()`` decides it: ``lifecore.night_plan``) — for the report's
    line (``NightReport.trained``: ``trained 3 of 8 layers ...`` or ``rested: ...``)."""

    def __init__(self, window: Window, phases: Callable[[], Dict[str, Phase]],
                 clock: Callable[[], dt.datetime] = house_clock,
                 order: Sequence[Tuple[str, float]] = EMBODIED_PHASES, margin: float = 15.0,
                 log: Callable[[str], None] = print,
                 after: Optional[Callable[[NightReport], None]] = None,
                 compress_to: float = 0.0, grace: float = GRACE_SECONDS,
                 ledger: Optional[NightLedger] = None,
                 confirm: Optional[Callable[[dt.datetime], bool]] = None,
                 trained: Optional[Callable[[], str]] = None):
        self.window, self.phases, self.clock = window, phases, clock
        self.order, self.margin, self.log, self.after = order, margin, log, after
        self.compress_to = float(compress_to or 0.0)
        self.grace = float(grace)
        self.ledger, self.confirm = ledger, confirm
        self.trained = trained
        self.bedtime = Bedtime()
        self.state = "awake"                  # awake | bedtime | sleeping | resting | waking
        #: Why it rests tonight instead of sleeping a night (tonight's ran), or None.
        self.resting: Optional[str] = None
        self.thread: Optional[threading.Thread] = None
        self.report: Optional[NightReport] = None
        self.slept_on: Optional[dt.date] = None
        #: The night's own clock (compressed or not) and when its window closes on it.
        self.night_clock: Callable[[], dt.datetime] = clock
        self.closes_at: Optional[dt.datetime] = None
        self._overdue_since: Optional[float] = None
        #: The body woke with the night still running: what it does after is not taken.
        self.late = False

    def due(self) -> bool:
        """Whether the window is open now and tonight's night has not been slept yet."""
        now = self.clock()
        return self.window.contains(now) and self.slept_on != self.window.closes(now).date()

    def already(self, now: dt.datetime) -> Optional[str]:
        """Why tonight's night is not to run (it ran, or was interrupted), in words; None when
        it is to run (no night yet tonight, or one stopped before any phase began)."""
        entry = self.ledger.tonight(now) if self.ledger is not None else None
        rule = NightLedger.rule(entry)
        if rule in ("ended", "interrupted"):
            return NightLedger.describe(entry)
        if self.confirm is not None:
            try:
                if self.confirm(now):
                    return "the research record already has tonight's night report"
            except Exception as error:  # noqa: BLE001 — the ledger is what it goes by
                self.log(f"[night] the research record could not be asked whether tonight's night "
                         f"ran ({type(error).__name__}: {error}); the ledger says it did not")
        if rule == "again":
            self.log(f"[night] {NightLedger.describe(entry)} when the life stopped: nothing of it "
                     f"happened, so it begins again")
        return None

    def tick(self, obs: Observation) -> Optional[Action]:
        """None while awake (the brain decides); otherwise the action to send."""
        if self.state == "awake":
            self.bedtime.remember(obs)                # where its bed is, for the dark
            if not self.due():
                return None
            now = self.clock()
            self.state = "bedtime"
            self.bedtime.reset()
            self.resting = self.already(now)
            if self.resting is None:
                self.log("[night] bedtime: going to bed")
            else:
                # One night a night: tonight's ran (or was interrupted) before this start.
                self.slept_on = self.window.closes(now).date()
                self.night_clock, self.closes_at = self.clock, self.window.closes(now)
                self.log(f"[night] bedtime: {self.resting}. One night a night: it rests in bed until "
                         f"{self.closes_at.strftime('%H:%M')}, and nothing trains or grows")
        if self.state == "bedtime":
            if obs.body.asleep:
                if self.resting is not None:
                    self.state = "resting"
                    return Action()
                self.state = "sleeping"
                self._begin()
                return Action()
            return self.bedtime.action(obs)
        if self.state == "resting":
            if self.clock() < self.closes_at:
                # The body rests; woken (a fall, someone), it goes back to bed.
                return Action() if obs.body.asleep else self.bedtime.action(obs)
            self.resting = None
            self.state = "waking"
            return Action(verb="wake")
        if self.state == "sleeping":
            if self.thread is not None and self.thread.is_alive():
                if not self.overdue():
                    return Action()                   # the body rests; the brain is busy
                # The window has closed and the night is still running: it wakes on time
                # all the same, and the night, when it ends, is not taken.
                self.late = True
                self.log("[night] the window closed with the night still running: it wakes now, "
                         "and what the night does after this is not taken")
                if self.ledger is not None:
                    self.ledger.ended(now=self.clock(), how="left behind", abandoned="the night", late=True)
            self.state = "waking"
            return Action(verb="wake")
        if self.state == "waking":
            if obs.body.asleep:
                return Action(verb="wake")
            self.state = "awake"
            self.log("[night] awake")
            return Action(verb="stand")
        return None

    @property
    def asleep(self) -> bool:
        """Whether the night's phases are running (the brain is busy)."""
        return self.state == "sleeping"

    def overdue(self) -> bool:
        """Whether the night's window has closed, on the night's own clock, and ``grace``
        real seconds have passed since it was first seen closed."""
        if self.closes_at is None or self.night_clock() < self.closes_at:
            return False
        if self._overdue_since is None:
            self._overdue_since = time.monotonic()
        return time.monotonic() - self._overdue_since >= self.grace

    def _begin(self) -> None:
        """Start tonight's night in a thread of its own (``name="night"``): the phases made,
        marked in the ledger, compressed when asked, and run by ``run_night`` within the window. A
        night that ends after the body woke without it is reported as left behind and not taken;
        one whose thread was replaced by a later night is dropped. A failure is logged (and
        written to the ledger) and costs only that night."""
        start = self.clock()
        self.slept_on = self.window.closes(start).date()
        self.late, self._overdue_since, self.report = False, None, None
        self.night_clock, self.closes_at = self.clock, self.window.closes(start)
        ledger = self.ledger
        if ledger is not None:
            ledger.began(start, self.window)           # before anything of it happens

        def night() -> None:
            try:
                phases, clock = self.phases(), self.clock
                if ledger is not None:
                    phases = ledger.marking(phases, self.clock)
                if self.compress_to > 0:
                    begun = self.clock()              # compressed from when its phases are ready
                    phases, clock = compressed(phases, self.window, begun, self.compress_to)
                    self.night_clock, self.closes_at = clock, self.window.closes(begun)
                    self._overdue_since = None
                report = run_night(phases, self.window, order=self.order, margin=self.margin,
                                   clock=clock, log=self.log, grace=self.grace,
                                   trained=self.trained() if self.trained is not None else "")
                if self.late:                         # it woke without this night
                    report.abandoned = report.abandoned or "the night"
                    report.changed = False
                if self.thread is not threading.current_thread():
                    self.log("[night] a night left behind ended after the next one began: not taken")
                    return
                self.report = report
                self.log(report.describe())
                if self.after is not None:
                    self.after(report)
                if ledger is not None and not self.late:
                    ledger.ended(report, now=self.clock())
            except Exception as error:  # noqa: BLE001 — a bad night does not cost the morning
                self.log(f"[night] failed: {type(error).__name__}: {error}")
                if ledger is not None and self.thread is threading.current_thread() and not self.late:
                    ledger.ended(now=self.clock(), how="failed", failed=f"{type(error).__name__}: {error}")

        self.thread = threading.Thread(target=night, name="night", daemon=True)
        self.thread.start()

    def wait(self, timeout: Optional[float] = None) -> None:
        """Wait for the night's thread to end (at most ``timeout`` seconds)."""
        if self.thread is not None:
            self.thread.join(timeout)
