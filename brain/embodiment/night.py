"""Night in the world: at the window's opening it goes to bed, sleeps, and the night runs.

Between 01:00 and 05:00 local time (``brain/agency/night.py``'s ``Window``; any other the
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
import threading
import time
from typing import Callable, Dict, Optional, Sequence, Tuple

from world.api import Action, Observation

from ..agency.night import DEFAULT_PHASES, NightReport, Phase, Window, run_night
from . import caregiver

#: The night with a world: the day relived first, then the phases every night has.
EMBODIED_PHASES: Tuple[Tuple[str, float], ...] = (("relive", 0.25),) + tuple(
    (name, share * 0.75) for name, share in DEFAULT_PHASES)


class Bedtime:
    """Getting to bed: toward the bed while it is in view (searching otherwise), then
    sleep; if no bed is found in ``patience`` ticks, it lies down where it is."""

    def __init__(self, patience: int = 150):
        self.patience = patience
        self.ticks = 0

    def reset(self) -> None:
        self.ticks = 0

    def action(self, obs: Observation) -> Action:
        self.ticks += 1
        body = obs.body
        if body.asleep:
            return Action()
        if self.ticks > self.patience:
            return Action(verb="sleep") if body.posture == "lying" else Action(verb="lie")
        return caregiver.guide(obs, night=True)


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


class Night:
    """One night for a being in a world: bedtime, the phases in a thread while its body
    sleeps, and waking. ``tick(obs)`` is called every tick by the living loop and says
    what to send; ``asleep`` is whether the brain is busy with the night."""

    def __init__(self, window: Window, phases: Callable[[], Dict[str, Phase]],
                 clock: Callable[[], dt.datetime] = dt.datetime.now,
                 order: Sequence[Tuple[str, float]] = EMBODIED_PHASES, margin: float = 15.0,
                 log: Callable[[str], None] = print,
                 after: Optional[Callable[[NightReport], None]] = None):
        self.window, self.phases, self.clock = window, phases, clock
        self.order, self.margin, self.log, self.after = order, margin, log, after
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
                self.report = run_night(self.phases(), self.window, order=self.order,
                                        margin=self.margin, clock=self.clock, log=self.log)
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
