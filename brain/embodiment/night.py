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

The world keeps going while it sleeps; its body is sent nothing but rest.
"""

from __future__ import annotations

import datetime as dt
import math
import threading
import time
from typing import Callable, Dict, Optional, Sequence, Tuple

from world.api import Action, Observation

from ..agency.night import (DEFAULT_PHASES, NightReport, Phase, Window, house_clock, later_by,
                             minutes_between, run_night)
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
        self.ticks = 0

    def remember(self, obs: Observation) -> None:
        for seen in obs.seen:
            if seen.kind in caregiver.BED and not seen.reflection:
                x, y = obs.body.position[0], obs.body.position[1]
                ahead = obs.body.heading + obs.body.gaze[0] + seen.bearing
                across = caregiver.across(seen)
                self.bed = (seen.id, x + across * math.cos(ahead), y + across * math.sin(ahead))
                return

    def action(self, obs: Observation) -> Action:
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
    """Replay the day's recorded stretches through the world step, within the budget."""

    def run(minutes: float) -> Dict[str, object]:
        deadline = time.monotonic() + minutes * 60.0
        steps, ticks, losses = 0, len(recorder), []
        for batch in recorder.batches(rows=rows):
            if time.monotonic() > deadline:
                break
            metrics = trainer.step("world", batch)
            losses.append(float(metrics.get("loss", 0.0)))
            steps += 1
        recorder.clear()
        if not steps:
            return {"summary": "nothing lived today to relive", "kept": False}
        return {"summary": f"relived {ticks} ticks of the day in {steps} stretches "
                           f"(loss {losses[0]:.3f} -> {losses[-1]:.3f})", "kept": True}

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
    each with its share (``compressed``) — for accelerated days and tests."""

    def __init__(self, window: Window, phases: Callable[[], Dict[str, Phase]],
                 clock: Callable[[], dt.datetime] = house_clock,
                 order: Sequence[Tuple[str, float]] = EMBODIED_PHASES, margin: float = 15.0,
                 log: Callable[[str], None] = print,
                 after: Optional[Callable[[NightReport], None]] = None,
                 compress_to: float = 0.0):
        self.window, self.phases, self.clock = window, phases, clock
        self.order, self.margin, self.log, self.after = order, margin, log, after
        self.compress_to = float(compress_to or 0.0)
        self.bedtime = Bedtime()
        self.state = "awake"                  # awake | bedtime | sleeping | waking
        self.thread: Optional[threading.Thread] = None
        self.report: Optional[NightReport] = None
        self.slept_on: Optional[dt.date] = None

    def due(self) -> bool:
        now = self.clock()
        return self.window.contains(now) and self.slept_on != self.window.closes(now).date()

    def tick(self, obs: Observation) -> Optional[Action]:
        """None while awake (the brain decides); otherwise the action to send."""
        if self.state == "awake":
            self.bedtime.remember(obs)                # where its bed is, for the dark
            if not self.due():
                return None
            self.state = "bedtime"
            self.bedtime.reset()
            self.log("[night] bedtime: going to bed")
        if self.state == "bedtime":
            if obs.body.asleep:
                self.state = "sleeping"
                self._begin()
                return Action()
            return self.bedtime.action(obs)
        if self.state == "sleeping":
            if self.thread is not None and self.thread.is_alive():
                return Action()                       # the body rests; the brain is busy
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
        return self.state == "sleeping"

    def _begin(self) -> None:
        self.slept_on = self.window.closes(self.clock()).date()

        def night() -> None:
            try:
                phases, clock = self.phases(), self.clock
                if self.compress_to > 0:
                    phases, clock = compressed(phases, self.window, self.clock(), self.compress_to)
                self.report = run_night(phases, self.window, order=self.order,
                                        margin=self.margin, clock=clock, log=self.log)
                self.log(self.report.describe())
                if self.after is not None:
                    self.after(self.report)
            except Exception as error:  # noqa: BLE001 — a bad night does not cost the morning
                self.log(f"[night] failed: {type(error).__name__}: {error}")

        self.thread = threading.Thread(target=night, name="night", daemon=True)
        self.thread.start()

    def wait(self, timeout: Optional[float] = None) -> None:
        if self.thread is not None:
            self.thread.join(timeout)
