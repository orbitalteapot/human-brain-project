"""The night: between 01:00 and 05:00 it sleeps — and by morning it is done.

What it lived, heard and was told during the day reaches the brain at night, and the
night is also when the brain changes shape. Nothing here waits for a week of training:
every change made tonight is measured tonight and kept or undone before the window
closes.

**The phases, in order**, each given a share of the time that is left:

1. **consolidate** — what it was told reaches the weights (``sleep.sleep``), with replay
   of what it already knew and the forgetting guard.
2. **practice** — it answers checkable questions about who said what, how it knows,
   what it was told, what it read and what others believe, then learns from the answers
   and from whether its confidence was right (``practice.py``), under the same guard.
3. **connect** — new connections between regions: evidence gathered by replaying the
   day with gradients, the most promising pathways formed (silent at birth), trained,
   measured against held-out text, kept or taken out; mature pathways that never came
   to matter are pruned (``regions/connectome.py``).
4. **tune** — it trains its core the way it has learned works for it, or grows it
   (``tuning.py``).
5. **improve** — it reads where it is weakest, chooses how to get better (practise,
   write a helper, change its code, tune), measures the target against a control, and
   keeps only what helped (``improve.py``).

**The deadline is hard.** Each phase stops at its budget; the last ``margin`` minutes
before the window closes are kept for measuring and saving, so a night that started
late, or a phase that ran long, never runs past the end. A phase with less than a minute
left is skipped and says so. A phase that fails is reported and the night goes on: a
bad dream does not cost the morning.

**Every night is remembered** — in its autobiography, with what each phase did, so the
self knows it slept and what changed in it.

The window is the house's local time (``world/locale.json``: Europe/Oslo, summer time
included), whatever zone the machine keeps: ``house_clock``. ``Window("01:00", "05:00")``
by default and any other the owner sets. A window may cross midnight (``23:30``–``04:00``).
Its length is real time: the night the clocks go forward (late March) has three hours
between 01:00 and 05:00, the night they go back (late October) five, and each phase's
budget is cut from what is really left.
"""

from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

DEFAULT_PHASES: Tuple[Tuple[str, float], ...] = (
    ("consolidate", 0.20), ("practice", 0.25), ("connect", 0.25), ("tune", 0.15),
    ("improve", 0.15))      # improve: brain/agency/improve.py
MARGIN_MINUTES = 15.0
#: Short phases run first when a caller provides them, outside the default order: the
#: diary is written about the day before the night changes anything (brain/memory/diary.py).
EARLY_PHASES: Tuple[Tuple[str, float], ...] = (("diary", 0.02),)


def house_clock() -> dt.datetime:
    """The house's local time now (aware, in its zone): the clock the night is kept by,
    and the world's real clock too (``world.locale``)."""
    from world.locale import load_locale

    return load_locale().now()


def house_time(timestamp: float) -> dt.datetime:
    """The house's local time at a Unix time (aware)."""
    from world.locale import load_locale

    return load_locale().at(dt.datetime.fromtimestamp(float(timestamp), dt.timezone.utc))


def minutes_between(earlier: dt.datetime, later: dt.datetime) -> float:
    """Real minutes from ``earlier`` to ``later``. Aware times are counted in UTC: an
    aware datetime's own arithmetic counts wall time within its zone, so across a change
    of summer time it would be an hour out."""
    if earlier.tzinfo is not None and later.tzinfo is not None:
        earlier, later = earlier.astimezone(dt.timezone.utc), later.astimezone(dt.timezone.utc)
    return (later - earlier).total_seconds() / 60.0


def later_by(when: dt.datetime, minutes: float) -> dt.datetime:
    """``when`` plus real minutes (in its own zone again, if it is aware)."""
    if when.tzinfo is None:
        return when + dt.timedelta(minutes=minutes)
    return (when.astimezone(dt.timezone.utc) + dt.timedelta(minutes=minutes)).astimezone(when.tzinfo)


@dataclass(frozen=True)
class Window:
    start: str = "01:00"
    end: str = "05:00"

    @staticmethod
    def parse(text: str) -> "Window":
        start, _, end = text.partition("-")
        window = Window(start.strip(), end.strip())
        window._times()                      # validates
        return window

    def _times(self) -> Tuple[dt.time, dt.time]:
        try:
            return (dt.datetime.strptime(self.start, "%H:%M").time(),
                    dt.datetime.strptime(self.end, "%H:%M").time())
        except ValueError as error:
            raise ValueError(f"a night window is HH:MM-HH:MM, not {self.start}-{self.end}") from error

    def contains(self, now: dt.datetime) -> bool:
        start, end = self._times()
        t = now.time()
        return start <= t < end if start < end else (t >= start or t < end)

    def closes(self, now: dt.datetime) -> dt.datetime:
        """When the window that ``now`` is in (or the next one) closes: on the wall clock
        of ``now``'s zone (an aware ``now`` gives an aware time in the same zone)."""
        start, end = self._times()
        close = dt.datetime.combine(now.date(), end, tzinfo=now.tzinfo)
        if close <= now:
            close += dt.timedelta(days=1)
        return close

    def opens(self, now: dt.datetime) -> dt.datetime:
        start, _ = self._times()
        opening = dt.datetime.combine(now.date(), start, tzinfo=now.tzinfo)
        if opening <= now:
            opening += dt.timedelta(days=1)
        return opening

    def __str__(self) -> str:
        return f"{self.start}-{self.end}"


@dataclass
class NightReport:
    window: str
    began: str
    ended: str = ""
    phases: List[Dict[str, object]] = field(default_factory=list)
    changed: bool = False                 # did anything kept change the brain

    def describe(self) -> str:
        lines = [f"Night {self.window}: slept {self.began} to {self.ended}"]
        for phase in self.phases:
            lines.append(f"  {phase['phase']:11s} {phase.get('minutes', 0):5.1f} min  {phase.get('summary', '')}")
        return "\n".join(lines)


Phase = Callable[[float], Dict[str, object]]   # minutes -> report with "summary", "kept"


def run_night(phases: Dict[str, Phase], window: Window, *,
              order: Sequence[Tuple[str, float]] = DEFAULT_PHASES,
              margin: float = MARGIN_MINUTES,
              clock: Callable[[], dt.datetime] = house_clock,
              log: Callable[[str], None] = print) -> NightReport:
    """Run the night's phases inside the window. ``phases`` maps a name to a callable
    taking its time budget in minutes; a name without one is skipped and says why."""
    began = clock()
    report = NightReport(window=str(window), began=began.strftime("%H:%M"))
    order = [p for p in EARLY_PHASES if p[0] in phases and p[0] not in dict(order)] + list(order)
    if not window.contains(began):
        report.ended = began.strftime("%H:%M")
        report.phases.append({"phase": "night", "minutes": 0.0,
                              "summary": f"not inside {window}; it sleeps at night"})
        return report
    deadline = later_by(window.closes(began), -margin)
    remaining_shares = [share for _, share in order]
    for index, (name, share) in enumerate(order):
        left = minutes_between(clock(), deadline)
        weight = share / max(sum(remaining_shares[index:]), 1e-9)
        budget = left * weight
        if budget < 1.0:
            report.phases.append({"phase": name, "minutes": 0.0,
                                  "summary": "skipped: less than a minute left before morning"})
            continue
        run = phases.get(name)
        if run is None:
            report.phases.append({"phase": name, "minutes": 0.0, "summary": "not part of this brain yet"})
            continue
        log(f"[night] {name}: {budget:.0f} min (until {later_by(clock(), budget).strftime('%H:%M')})")
        started = time.monotonic()
        try:
            result = dict(run(budget) or {})
        except Exception as error:  # noqa: BLE001 — a bad dream does not cost the morning
            result = {"summary": f"failed: {type(error).__name__}: {error}", "kept": False}
        result.setdefault("summary", "")
        result["phase"] = name
        result["minutes"] = round((time.monotonic() - started) / 60.0, 2)
        report.changed |= bool(result.get("kept"))
        report.phases.append(result)
        log(f"[night] {name}: {result['summary']}")
    report.ended = clock().strftime("%H:%M")
    return report


def remember_night(self_model, report: NightReport, age_years: float = 0.0) -> None:
    """The night goes into its autobiography."""
    if self_model is None:
        return
    text = "; ".join(f"{p['phase']}: {p.get('summary', '')}" for p in report.phases)
    remember = getattr(self_model, "remember_self", None)
    if callable(remember):
        remember(kind="sleep", text=f"I slept {report.began}–{report.ended}. {text}"[:600],
                 state=None, age_years=age_years, salience=0.6 if report.changed else 0.3)


# ------------------------------------------------------------------ phases
def consolidate_phase(trainer, journal, corpus, episodic=None, self_model=None, **options) -> Phase:
    from .sleep import describe, sleep

    def run(minutes: float) -> Dict[str, object]:
        report = sleep(trainer, journal, corpus, episodic, self_model, minutes=minutes, **options)
        return {"summary": describe(report).splitlines()[0] if report else "", "kept": report.get("kept"),
                "report": {k: v for k, v in report.items() if isinstance(v, (int, float, str, bool))}}
    return run


def tune_phase(trainer, journal, corpus, tuner, episodic=None, self_model=None,
               temperature: float = 1.0, since: Optional[int] = None,
               measure: Optional[Callable[[], object]] = None, checkpoint=None,
               record: Optional[Callable[[Dict[str, object]], None]] = None, **options) -> Phase:
    """``since``: the journal offset the night began at, so tuning trains on tonight's
    material even after consolidation marked it (``tonight(journal)``).

    ``measure``: the memory budget, measured now (``brain.growth.measure`` on this
    trainer by default) — every night, so a machine with more memory raises it by
    itself; the tuner grows only inside it.

    ``checkpoint``: where the owner's growth plan is kept (``./hbp grow``,
    ``brain/growth/owner.py``): tonight's step of it is taken first, and the round
    trains what it added. ``record``: a growth's row for the research record."""
    from ..growth import measure as measure_budget
    from .tuning import describe_round, tune

    def run(minutes: float) -> Dict[str, object]:
        try:
            tuner.set_budget(measure() if measure is not None else measure_budget(trainer))
        except Exception as error:  # noqa: BLE001 — no budget means no growth, not no night
            tuner.budget, tuner.memory_budget_bytes = None, None
            room = f"room to grow: not measured ({type(error).__name__}: {error})"
        else:
            room = tuner.room()
        stores = [s for s in (episodic, getattr(trainer, "episodic", None)) if s is not None]
        asked = []
        if checkpoint is not None:
            # The owner's growth plan, never the being's: only the owner's commands write it.
            from ..growth.owner import tonight as owners_step

            asked = owners_step(trainer, checkpoint, tuner.budget, stores, record=record, fold=False)
        if asked:
            plan, why = "steady", "training what the owner's growth added"
        else:
            plan, why = tuner.choose(trainer.model, trainer.cfg, temperature=temperature,
                                     stores=stores)
        grown = len(getattr(trainer, "growths", []))
        report = tune(trainer, plan, journal, corpus, episodic, self_model, minutes=minutes,
                      since=since, budget=tuner.budget, trained=asked, **options)
        if report.get("slept"):
            tuner.credit(plan, report)
        # Whatever grew it, the brain the night ends with must fit the budget it measured.
        from ..growth import ops

        over = ops.enforce(trainer, tuner.budget, since=grown)
        summary = f"{describe_round(report, why)}; {room}"
        if asked:
            summary = ("as its owner asked, " + "; ".join(g.detail for g in asked)
                       + f". {summary}")
        if over:
            report["grew"] = False
            summary += "; over the budget, so undone: " + "; ".join(g.detail for g in over)
        result = {"summary": summary, "kept": report.get("kept"), "plan": plan,
                  "report": {"room_to_grow_gb": dict(tuner.last_budget).get("room_gb"),
                             "layers_left": dict(tuner.last_budget).get("layers_left")}}
        if asked:
            result["growth"] = [dict(g.row(), by="the owner") for g in asked]
        if report.get("grew") and report.get("growth"):
            row = dict(report["growth"], by="the night", plan=plan)
            result.setdefault("growth", []).append(row)
            if self_model is not None and hasattr(self_model, "remember_self"):
                self_model.remember_self(kind="growth", text=f"I grew in the night: "
                                         f"{report['growth']['detail']}.", salience=0.6)
            if record is not None:
                try:
                    record(row)
                except Exception:  # noqa: BLE001 — the record's failure never undoes growth
                    pass
        return result
    return run


def tonight(journal) -> int:
    """Where tonight's material starts in the journal: the marker as the night begins."""
    from .sleep import consolidated_offset

    return consolidated_offset(journal)


def connect_phase(trainer, journal, corpus, **options) -> Optional[Phase]:
    """Forming and pruning connections, where the brain has a connectome."""
    round_ = getattr(trainer, "connection_round", None)
    if round_ is None or getattr(trainer.model, "connectome", None) is None:
        return None

    def run(minutes: float) -> Dict[str, object]:
        return round_(journal, corpus, minutes=minutes, **options)
    return run


def wait_for(window: Window, clock: Callable[[], dt.datetime] = house_clock,
             sleep: Callable[[float], None] = time.sleep, log: Callable[[str], None] = print) -> None:
    now = clock()
    if window.contains(now):
        return
    opening = window.opens(now)
    log(f"Waiting until {opening.strftime('%H:%M')} to sleep.")
    sleep(max(minutes_between(now, opening) * 60.0, 0.0))
