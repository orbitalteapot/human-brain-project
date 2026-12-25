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
left is skipped and says so, and none starts once the night's time is up. A phase that
fails is reported and the night goes on: a bad dream does not cost the morning.

**The night ends on time even if a phase does not.** Each phase runs in a thread of its
own while the night watches the clock. One still running half the margin before the
window closes (and at least ``grace`` seconds of real time after that, for a night
compressed into minutes) is left behind: the night says so (``NightReport.abandoned``,
and the phase's ``cut_short``), starts nothing more, and ends. Nothing a phase left
behind was working on may be saved, since it may still be changing it: the callers keep
the brain as it was (``night.py``, the life's morning). A phase that cut its own work short
to keep to its time (a survey that scored fewer items, a day not wholly relived) says so in
its result's ``cut_short``, and the night's report keeps it beside the phase. With
``abandon=False`` (an accelerated day's night, whose trainer the next day trains at once) a
phase still running is waited for, and only the phases after it are given up.

**A part of the brain lost mid-night ends the night the same way.** Where its core trains
on more than one machine, a phase that loses one (its error says ``abandons_night``) leaves
the brain half-changed across them: the night is abandoned there and then, nothing of it is
saved, and its report says why (``NightReport.lost``).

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
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

DEFAULT_PHASES: Tuple[Tuple[str, float], ...] = (
    ("consolidate", 0.20), ("practice", 0.25), ("connect", 0.25), ("tune", 0.15),
    ("improve", 0.15))      # improve: brain/agency/improve.py
MARGIN_MINUTES = 15.0
#: A phase still running when half the margin is left is left behind, once it has had at
#: least this many seconds of real time past that point (a night compressed into minutes
#: crosses half its margin in a fraction of a second).
GRACE_SECONDS = 30.0
#: How often the night looks at its clock while a phase runs (real seconds): at first,
#: then as the clock's own pace says the end is near, but at least every ``WATCH_MAX``.
WATCH_SECONDS, WATCH_MAX = 0.1, 5.0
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
    #: The phase left behind still running when the night had to end ("" if none): what it
    #: was working on may still be changing, so nothing of tonight is saved.
    abandoned: str = ""
    #: Why the night was abandoned when a part of the brain on another machine was lost in
    #: it ("" otherwise): ``abandoned`` names the phase it was lost in.
    lost: str = ""

    @property
    def cut_short(self) -> List[str]:
        """The phases whose work was cut short by the time (their own deadline, or the
        night's end)."""
        return [str(p["phase"]) for p in self.phases if p.get("cut_short")]

    def describe(self) -> str:
        lines = [f"Night {self.window}: slept {self.began} to {self.ended}"]
        for phase in self.phases:
            lines.append(f"  {phase['phase']:11s} {phase.get('minutes', 0):5.1f} min  {phase.get('summary', '')}")
            if phase.get("cut_short") and str(phase["cut_short"]) not in str(phase.get("summary", "")):
                lines.append(f"  {'':11s} {'':5s}      cut short: {phase['cut_short']}")
        if self.lost:
            lines.append(f"  abandoned in {self.abandoned}: {self.lost}; nothing of tonight is saved")
        elif self.abandoned:
            lines.append(f"  {self.abandoned} was still running when the night had to end: left "
                         f"behind, and nothing of tonight is saved")
        return "\n".join(lines)


#: minutes -> report with "summary", "kept", and "cut_short" (what was cut, in words) when
#: its time cut its work short.
Phase = Callable[[float], Dict[str, object]]


def _watched(name: str, run: Phase, budget: float, clock: Callable[[], dt.datetime],
             began: dt.datetime, stop: dt.datetime, grace: float,
             abandon: bool) -> Tuple[Optional[Dict[str, object]], bool]:
    """Run one phase in a thread of its own while the clock is watched: ``(result, left
    behind)``. Once the clock (``began`` as the phase began) has passed ``stop`` and
    ``grace`` real seconds more have gone, a phase still running is left behind
    (``abandon``; else waited for, and the clock not read). A phase's exception is raised
    here. The clock is read seldom: when the pace it has run at says ``stop`` is near."""
    outcome: Dict[str, object] = {}

    def work() -> None:
        try:
            outcome["result"] = dict(run(budget) or {})
        except BaseException as error:  # noqa: BLE001 — raised again in the night's thread
            outcome["error"] = error

    thread = threading.Thread(target=work, name=f"night-{name}", daemon=True)
    started = time.monotonic()
    thread.start()
    wait, past = WATCH_SECONDS, None
    while True:
        thread.join(wait)
        if not thread.is_alive():
            break
        if not abandon:
            wait = WATCH_MAX
            continue
        now, real = clock(), time.monotonic()
        if now >= stop:
            past = real if past is None else past
            if real - past >= grace:
                return None, True
            wait = min(max(grace - (real - past), 0.01), WATCH_MAX)
            continue
        ran = minutes_between(began, now) * 60.0          # its seconds, at its own pace
        pace = ran / max(real - started, 1e-6) if ran > 0 else 1.0
        wait = min(max(minutes_between(now, stop) * 60.0 / pace, WATCH_SECONDS), WATCH_MAX)
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("result") or {}, False


def run_night(phases: Dict[str, Phase], window: Window, *,
              order: Sequence[Tuple[str, float]] = DEFAULT_PHASES,
              margin: float = MARGIN_MINUTES,
              clock: Callable[[], dt.datetime] = house_clock,
              log: Callable[[str], None] = print,
              grace: float = GRACE_SECONDS, abandon: bool = True) -> NightReport:
    """Run the night's phases inside the window. ``phases`` maps a name to a callable
    taking its time budget in minutes; a name without one is skipped and says why.

    No phase starts once the night's time is up (the window's close less ``margin``), and
    one still running when half the margin is left (plus ``grace`` real seconds) is left
    behind (``abandon``; else waited for): see the module's docstring."""
    began = clock()
    report = NightReport(window=str(window), began=began.strftime("%H:%M"))
    order = [p for p in EARLY_PHASES if p[0] in phases and p[0] not in dict(order)] + list(order)
    if not window.contains(began):
        report.ended = began.strftime("%H:%M")
        report.phases.append({"phase": "night", "minutes": 0.0,
                              "summary": f"not inside {window}; it sleeps at night"})
        return report
    closes = window.closes(began)
    deadline = later_by(closes, -margin)
    stop = later_by(closes, -margin / 2.0)        # past this, a phase still running is left behind
    remaining_shares = [share for _, share in order]
    for index, (name, share) in enumerate(order):
        if report.abandoned:
            report.phases.append({"phase": name, "minutes": 0.0, "summary": (
                f"skipped: the night was abandoned in {report.abandoned} ({report.lost})" if report.lost
                else f"skipped: {report.abandoned} was still running when the night had to end")})
            continue
        now = clock()
        left = minutes_between(now, deadline)
        weight = share / max(sum(remaining_shares[index:]), 1e-9)
        budget = left * weight
        if now >= deadline or budget < 1.0:
            report.phases.append({"phase": name, "minutes": 0.0,
                                  "summary": "skipped: less than a minute left before morning"})
            continue
        run = phases.get(name)
        if run is None:
            report.phases.append({"phase": name, "minutes": 0.0, "summary": "not part of this brain yet"})
            continue
        log(f"[night] {name}: {budget:.0f} min (until {later_by(now, budget).strftime('%H:%M')})")
        started = time.monotonic()
        try:
            result, left_behind = _watched(name, run, budget, clock, now, stop, grace, abandon)
        except Exception as error:  # noqa: BLE001 — a bad dream does not cost the morning
            result, left_behind = {"summary": f"failed: {type(error).__name__}: {error}", "kept": False}, False
            if getattr(error, "abandons_night", False):
                # A part of the brain on another machine was lost mid-phase: the brain is
                # half-changed across machines, so the night ends here and nothing is saved.
                report.abandoned, report.lost = name, str(error)
                report.changed = False
                result = {"summary": f"abandoned: {error}", "kept": False, "cut_short": f"lost: {error}"}
                log(f"[night] {name}: {error} — the night is abandoned; nothing of tonight will be saved")
        if left_behind:
            report.abandoned = name
            report.changed = False             # what it left may still be changing: nothing is saved
            result = {"summary": (f"left behind: still running at {clock().strftime('%H:%M')}, when the "
                                  f"night had to end (its budget was {budget:.0f} min)"),
                      "kept": False, "cut_short": "still running when the night had to end; left behind"}
            log(f"[night] {name}: still running when the night had to end — left behind; nothing of "
                f"tonight will be saved")
        result.setdefault("summary", "")
        result["phase"] = name
        result["minutes"] = round((time.monotonic() - started) / 60.0, 2)
        if result.get("cut_short"):
            result["cut_short"] = str(result["cut_short"])
        report.changed = bool(report.changed or result.get("kept")) and not report.abandoned
        report.phases.append(result)
        if not left_behind:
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
        tonight_began = len(getattr(trainer, "growths", []))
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
        if len(getattr(trainer, "growths", [])) > tonight_began:
            ops.recut(trainer)            # across machines: each holds what its room says again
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
