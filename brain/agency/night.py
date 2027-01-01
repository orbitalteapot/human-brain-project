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

**A brain larger than its machine trains less** (``brain/growth/partial.py``, the owner's
"keep it whole, train less"): when the night's training state does not fit, the night trains
only the workspace layers that do (the others frozen, their moments kept on disk) or none,
and its report says so in one line (``NightReport.trained``: ``trained 3 of 8 layers
(layers 2..4); the rest on the next nights``, or ``rested: ...``). Growth waits on such a
night. The callers decide it before the trainer is built (``lifecore.night_plan``).

**A part of the brain lost mid-night ends the night the same way.** Where its core trains
on more than one machine, a phase that loses one (its error says ``abandons_night``) leaves
the brain half-changed across them: the night is abandoned there and then, nothing of it is
saved, and its report says why (``NightReport.lost``).

**Every night is remembered** — in its autobiography, with what each phase did, so the
self knows it slept and what changed in it.

**One night a night.** ``NightLedger`` keeps, beside the checkpoint, the night that last ran
on it and how far it got; a life or ``night.py`` started again inside the window after
tonight's night ended, or after one stopped in the middle of its phases, does not sleep it
again (docs/night.md, "One night a night"). ``run_night`` itself knows nothing of it: an
accelerated day's compressed night is not a night of the house.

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
#: diary is written about the day before the night changes anything (brain/memory/diary.py),
#: and the voice bridge's day is said kept or undone (brain/regions/voice_bridge.py: judged as the night began).
EARLY_PHASES: Tuple[Tuple[str, float], ...] = (("diary", 0.02), ("voice", 0.01))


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
    """The night's window, ``HH:MM`` to ``HH:MM`` on the house's clock (01:00-05:00 by default);
    one that ends before it starts spans midnight."""

    start: str = "01:00"
    end: str = "05:00"

    @staticmethod
    def parse(text: str) -> "Window":
        """A window from ``"HH:MM-HH:MM"``. Raises ValueError for anything else."""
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
        """Whether ``now`` is inside the window (spanning midnight when it ends before it starts)."""
        start, end = self._times()
        t = now.time()
        return start <= t < end if start < end else (t >= start or t < end)

    def closes(self, now: dt.datetime) -> dt.datetime:
        """When the window that ``now`` is in (or the next one) closes: its end on the house's
        wall clock, on the morning's own date (``next_at``)."""
        _, end = self._times()
        return self.next_at(now, end)

    def opens(self, now: dt.datetime) -> dt.datetime:
        """When the window next opens after ``now``: its start on the house's wall clock, on
        that night's own date (``next_at``)."""
        start, _ = self._times()
        return self.next_at(now, start)

    @staticmethod
    def next_at(now: dt.datetime, at: dt.time) -> dt.datetime:
        """The first time after ``now`` that the house's wall clock says ``at``.

        Naive ``now`` (a wall clock already): naive. Aware, in a zone with its rules (the
        zone database's, as the house's clock gives it): in that zone, which gives the offset
        that date has. Aware with an offset only (``datetime.timezone``: the house's clock
        on a machine without a zone database, ``world.locale.Locale.at``, or a clock that
        carries the offset alone): read on the house's clock, and the offset is the house's
        own on that date (``world/locale.json``: its zone database, or the file's rule) —
        never the offset ``now`` had. The evening before the clocks change has the other
        offset: kept, the March night's window would close at 06:00 and the October one's at
        04:00."""
        if now.tzinfo is None or not isinstance(now.tzinfo, dt.timezone):
            when = dt.datetime.combine(now.date(), at, tzinfo=now.tzinfo)
            return when if when > now else when + dt.timedelta(days=1)
        from world.locale import load_locale

        house = load_locale()
        wall = house.at(now)
        day = wall.date()
        if dt.datetime.combine(day, at) <= wall.replace(tzinfo=None):
            day += dt.timedelta(days=1)
        zone = house.zone()
        if zone is None:
            hours = at.hour + at.minute / 60.0 + at.second / 3600.0
            zone = dt.timezone(dt.timedelta(hours=house.utc_offset(day, hours)))
        return dt.datetime.combine(day, at, tzinfo=zone)

    def opened_on(self, now: dt.datetime) -> Optional[str]:
        """The date on ``now``'s wall clock the window ``now`` is in opened (``2027-01-06``
        for 02:00 on the 6th in 01:00-05:00, or in 23:30-04:00 for 23:45 on the 6th; the 5th
        for 02:00 on the 6th in 23:30-04:00), as the research record names its nights
        (``record.HouseNight.night_of``); None outside the window."""
        if not self.contains(now):
            return None
        start, end = self._times()
        day = now.date()
        if end <= start and now.time() < end:            # a window across midnight, after it
            day -= dt.timedelta(days=1)
        return day.isoformat()

    def __str__(self) -> str:
        return f"{self.start}-{self.end}"


@dataclass
class NightReport:
    """What one night did: its window, when it began and ended, each phase's report, whether
    anything kept changed the brain, and why it was abandoned, if it was."""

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
    #: What of the brain trained tonight, when not all of it (``partial.NightPlan.line``):
    #: "trained 3 of 8 layers (layers 2..4); the rest on the next nights", or "rested: ...";
    #: "" when the whole brain trained.
    trained: str = ""
    #: The threads of the phases left behind, still running when the night ended: what still
    #: computes with the night's brain, and holds its memory (the morning waits for them before
    #: it places the living brain on the offload's cards: ``live_in_world.py``).
    behind: List[threading.Thread] = field(default_factory=list, repr=False, compare=False)

    @property
    def cut_short(self) -> List[str]:
        """The phases whose work was cut short by the time (their own deadline, or the
        night's end)."""
        return [str(p["phase"]) for p in self.phases if p.get("cut_short")]

    def describe(self) -> str:
        """The night in lines for the log: when it slept, each phase's minutes and summary (and
        what was cut short), what of the brain trained when not all of it, and whether it was
        abandoned or left behind."""
        lines = [f"Night {self.window}: slept {self.began} to {self.ended}"]
        for phase in self.phases:
            lines.append(f"  {phase['phase']:11s} {phase.get('minutes', 0):5.1f} min  {phase.get('summary', '')}")
            if phase.get("cut_short") and str(phase["cut_short"]) not in str(phase.get("summary", "")):
                lines.append(f"  {'':11s} {'':5s}      cut short: {phase['cut_short']}")
        if self.trained and not self.abandoned:
            lines.append(f"  {self.trained}")
        if self.lost:
            # Said once: where the phase's own line already says what was lost, not again.
            said = any(self.lost in str(p.get("summary", "")) for p in self.phases)
            lines.append(f"  the night was abandoned in {self.abandoned}; nothing of tonight is saved" if said
                         else f"  abandoned in {self.abandoned}: {self.lost}; nothing of tonight is saved")
        elif self.abandoned:
            lines.append(f"  {self.abandoned} was still running when the night had to end: left "
                         f"behind, and nothing of tonight is saved")
        return "\n".join(lines)


#: minutes -> report with "summary", "kept", and "cut_short" (what was cut, in words) when
#: its time cut its work short.
Phase = Callable[[float], Dict[str, object]]


def _watched(name: str, run: Phase, budget: float, clock: Callable[[], dt.datetime],
             began: dt.datetime, stop: dt.datetime, grace: float,
             abandon: bool) -> Tuple[Optional[Dict[str, object]], Optional[threading.Thread]]:
    """Run one phase in a thread of its own while the clock is watched: ``(result, left
    behind)``, the second the phase's thread when it was left behind, else None. Once the clock
    (``began`` as the phase began) has passed ``stop`` and ``grace`` real seconds more have
    gone, a phase still running is left behind (``abandon``; else waited for, and the clock
    not read). A phase's exception is raised here. The clock is read seldom: when the pace it
    has run at says ``stop`` is near."""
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
                return None, thread
            wait = min(max(grace - (real - past), 0.01), WATCH_MAX)
            continue
        ran = minutes_between(began, now) * 60.0          # its seconds, at its own pace
        pace = ran / max(real - started, 1e-6) if ran > 0 else 1.0
        wait = min(max(minutes_between(now, stop) * 60.0 / pace, WATCH_SECONDS), WATCH_MAX)
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("result") or {}, None


def lost_plainly(error: BaseException, phase: str) -> str:
    """A part of the brain lost in ``phase``, once and plainly: ``shard1 was lost during
    relive: it stopped answering (Connection closed by peer ...)`` (``pipeline.ShardLost.during``);
    any other error that abandons a night, its first line."""
    during = getattr(error, "during", None)
    if callable(during):
        return str(during(phase))
    text = str(error).strip()
    return (text.splitlines()[0] if text else type(error).__name__)[:200]


def run_night(phases: Dict[str, Phase], window: Window, *,
              order: Sequence[Tuple[str, float]] = DEFAULT_PHASES,
              margin: float = MARGIN_MINUTES,
              clock: Callable[[], dt.datetime] = house_clock,
              log: Callable[[str], None] = print,
              grace: float = GRACE_SECONDS, abandon: bool = True, trained: str = "") -> NightReport:
    """Run the night's phases inside the window. ``phases`` maps a name to a callable
    taking its time budget in minutes; a name without one is skipped and says why.

    No phase starts once the night's time is up (the window's close less ``margin``), and
    one still running when half the margin is left (plus ``grace`` real seconds) is left
    behind (``abandon``; else waited for): see the module's docstring. ``trained``: what of
    the brain tonight's plan trains when not all of it (``NightReport.trained``)."""
    began = clock()
    report = NightReport(window=str(window), began=began.strftime("%H:%M"), trained=trained)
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
                f"skipped: the night was abandoned in {report.abandoned}" if report.lost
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
        said = False                           # its line already logged (left behind, lost)
        try:
            result, left_behind = _watched(name, run, budget, clock, now, stop, grace, abandon)
        except Exception as error:  # noqa: BLE001 — a bad dream does not cost the morning
            result, left_behind = {"summary": f"failed: {type(error).__name__}: {error}", "kept": False}, None
            if getattr(error, "abandons_night", False):
                # A part of the brain on another machine was lost mid-phase: the brain is
                # half-changed across machines, so the night ends here and nothing is saved.
                # Said once, plainly (the report, the record); the error in full, once, here.
                plain = lost_plainly(error, name)
                report.abandoned, report.lost = name, plain
                report.changed = False
                result = {"summary": f"abandoned: {plain}", "kept": False, "cut_short": plain}
                said = True
                log(f"[night] {name}: {plain} — the night is abandoned; nothing of tonight will be saved. "
                    f"The error, in full: {getattr(error, 'detail', '') or error}")
        if left_behind is not None:
            said = True
            report.abandoned = name
            report.behind.append(left_behind)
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
        if not said:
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
        remember(kind="sleep", text=f"slept {report.began}–{report.ended}. {text}"[:600],     # data
                 state=None, age_years=age_years, salience=0.6 if report.changed else 0.3)


# ------------------------------------------------------------------ one night a night
#: Beside the checkpoint: which night last ran on it, and how far it got (``NightLedger``).
LEDGER_SUFFIX = ".night.json"


def night_of(when: dt.datetime) -> str:
    """The night ``when`` belongs to, by the house's date twelve hours earlier, as the code
    writer counts its budget (``world/code_writer.py``'s ``night_key``): 01:00-05:00 on the
    6th, and 23:30 on the 5th, are the night of the 5th. A window that does not span noon is
    one night."""
    return (when - dt.timedelta(hours=12)).date().isoformat()


class NightLedger:
    """One night a night, kept beside the checkpoint (``<checkpoint>.night.json``): the
    night that last ran on it (``night_of``), written as it begins, as each of its phases
    starts and when it ends. A life (or ``night.py``) started again inside its window reads
    it before it sleeps (``rule``):

    * **no night yet tonight** (or another night's entry): tonight's night runs;
    * **begun, no phase started** (stopped while its phases were being made — the core's
      shards awaited, the trainer loaded): nothing of it happened, so it begins again;
    * **ended** (finished, abandoned, left behind or failed): no second night. It rests until
      the window closes: nothing trains, nothing grows, no second report;
    * **interrupted** (begun, a phase started, never ended: the process stopped in the
      middle, by ``./hbp update``, ``backup``, ``restore`` or a crash): no second night
      either. Nothing of it was saved (a night saves only in the morning), its diary and what
      improve wrote are already written, and the owner's growth step it may have taken was
      not kept: running the phases again would be a second set of them. It rests until
      morning, and the next night takes up what this one did not keep (the journal's
      marker did not move, the owner's step waits a night).

    An accelerated day's night (``brain/embodiment/growing.py``) is not a night of the house
    and never reads or writes it. Writing is best effort: a ledger that cannot be written
    is said in the log, and never costs the night."""

    def __init__(self, path, log: Callable[[str], None] = print):
        from pathlib import Path

        self.path = Path(path)
        self.log = log
        #: The night this process began (``night_of``): only its entry is written after.
        self.current: Optional[str] = None

    @classmethod
    def beside(cls, checkpoint, log: Callable[[str], None] = print) -> "NightLedger":
        """The ledger of the being whose checkpoint is ``checkpoint``: ``<checkpoint>`` +
        ``LEDGER_SUFFIX``."""
        from pathlib import Path

        checkpoint = Path(checkpoint)
        return cls(checkpoint.with_name(checkpoint.name + LEDGER_SUFFIX), log=log)

    # ---------------------------------------------------------------- reading
    def read(self) -> Dict[str, object]:
        """The ledger's one entry, the last night's; empty when there is none or it cannot be
        read."""
        import json

        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return data if isinstance(data, dict) else {}

    def tonight(self, now: dt.datetime) -> Optional[Dict[str, object]]:
        """The entry of the night ``now`` belongs to, or None when that night has not begun."""
        data = self.read()
        return data if data.get("night") == night_of(now) else None

    def unfinished(self) -> Optional[Dict[str, object]]:
        """The last night's entry when it began a phase and never ended (its process stopped
        in the middle), whichever night it was; else None."""
        data = self.read()
        return data if data.get("state") == "began" and data.get("phases") else None

    @staticmethod
    def rule(entry: Optional[Dict[str, object]]) -> str:
        """What a start inside the window does about tonight, given ``tonight``'s entry:
        ``"night"`` (it sleeps its night), ``"again"`` (begun, no phase started: it begins
        again), ``"ended"`` or ``"interrupted"`` (it rests until morning: no second night)."""
        if not entry:
            return "night"
        if entry.get("state") == "ended":
            return "interrupted" if entry.get("how") == "interrupted" else "ended"
        return "interrupted" if entry.get("phases") else "again"

    @staticmethod
    def describe(entry: Dict[str, object]) -> str:
        """The entry in words, for the log and the record."""
        began = str(entry.get("began") or "")[11:16] or "?"
        how = entry.get("how") or ("began" if entry.get("state") == "began" else "ended")
        phases = [str(p) for p in entry.get("phases") or []]
        if how == "interrupted" or (entry.get("state") == "began" and phases):
            return (f"the night of {entry.get('night')} began at {began} and was interrupted in "
                    f"{entry.get('phase') or phases[-1]} (the life stopped after {str(entry.get('at') or '')[11:16] or began}); "
                    f"nothing of it was saved")
        if entry.get("state") == "began":
            return f"the night of {entry.get('night')} began at {began}, and no phase had started"
        ended = str(entry.get("ended") or "")[11:16] or "?"
        if how == "finished":
            return f"the night of {entry.get('night')} ran {began}-{ended}" + (
                ", and kept what it changed" if entry.get("changed") else "")
        why = entry.get("lost") or entry.get("failed") or ""
        return (f"the night of {entry.get('night')} ran {began}-{ended} and was {how}"
                + (f" in {entry.get('abandoned')}" if entry.get("abandoned") else "")
                + (f" ({why})" if why else ""))

    # ---------------------------------------------------------------- writing
    def _write(self, data: Dict[str, object]) -> None:
        import json
        import os

        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(self.path.name + ".tmp")
            temporary.write_text(json.dumps(data, indent=1), encoding="utf-8")
            os.replace(temporary, self.path)
        except OSError as error:
            self.log(f"[night] the night's ledger ({self.path}) was not written: {error}; a restart "
                     f"inside the window may not know this night ran")

    def _mine(self) -> Optional[Dict[str, object]]:
        data = self.read()
        return data if self.current is not None and data.get("night") == self.current else None

    def began(self, now: dt.datetime, window: Window) -> None:
        """This process's night begins: a new entry for it, no phase started yet."""
        self.current = night_of(now)
        stamp = now.isoformat(timespec="seconds")
        self._write({"night": self.current, "window": str(window), "state": "began", "began": stamp,
                     "at": stamp, "phases": []})

    def phase(self, name: str, now: Optional[dt.datetime] = None) -> None:
        """A phase of this process's night starts: its name added to the entry (nothing after the
        night ended)."""
        data = self._mine()
        if data is None or data.get("state") != "began":
            return
        data["phases"] = [*list(data.get("phases") or []), name]
        data["phase"] = name
        data["at"] = (now or house_clock()).isoformat(timespec="seconds")
        self._write(data)

    def marking(self, phases: Dict[str, Phase], clock: Callable[[], dt.datetime] = house_clock
                ) -> Dict[str, Phase]:
        """``phases``, each writing its name here as it starts."""
        def marked(name: str, run: Phase) -> Phase:
            def run_marked(minutes: float) -> Dict[str, object]:
                self.phase(name, clock())
                return run(minutes)
            return run_marked

        return {name: marked(name, run) for name, run in phases.items()}

    def ended(self, report: Optional[NightReport] = None, now: Optional[dt.datetime] = None,
              how: str = "", **more) -> None:
        """This process's night ended: ``report`` (finished, or ``abandoned``/``lost``), or
        ``how`` (``late``: the body woke with it still running; ``failed``)."""
        data = self._mine()
        if data is None:
            return
        if report is not None:
            how = how or ("abandoned" if report.lost else "left behind" if report.abandoned else "finished")
            data.update(changed=bool(report.changed), abandoned=report.abandoned or None,
                        lost=report.lost or None, cut_short=report.cut_short or None)
        data.update(state="ended", how=how or "finished",
                    ended=(now or house_clock()).isoformat(timespec="seconds"), **more)
        self._write(data)

    def settle(self, entry: Dict[str, object], now: Optional[dt.datetime] = None) -> None:
        """An interrupted night (``unfinished``), found by the next start: ended, ``how``
        ``interrupted``, so that it is told once."""
        data = dict(entry)
        data.update(state="ended", how="interrupted",
                    found=(now or house_clock()).isoformat(timespec="seconds"))
        self._write(data)


# ------------------------------------------------------------------ phases
def consolidate_phase(trainer, journal, corpus, episodic=None, self_model=None, **options) -> Phase:
    """The consolidate phase: ``sleep`` on the journal within the phase's minutes, reported by the
    first line of its description, whether it was kept, and its numbers."""
    from .sleep import describe, sleep

    def run(minutes: float) -> Dict[str, object]:
        report = sleep(trainer, journal, corpus, episodic, self_model, minutes=minutes, **options)
        return {"summary": describe(report).splitlines()[0] if report else "", "kept": report.get("kept"),
                "report": {k: v for k, v in report.items() if isinstance(v, (int, float, str, bool))}}
    return run


def tune_phase(trainer, journal, corpus, tuner, episodic=None, self_model=None,
               temperature: float = 1.0, since: Optional[int] = None,
               measure: Optional[Callable[[], object]] = None, checkpoint=None,
               record: Optional[Callable[[Dict[str, object]], None]] = None,
               continuity: Optional[Callable[[], object]] = None,
               measured: Optional[Callable[[Dict[str, object]], None]] = None, **options) -> Phase:
    """``since``: the journal offset the night began at, so tuning trains on tonight's
    material even after consolidation marked it (``tonight(journal)``).

    ``measure``: the memory budget, measured now (``brain.growth.measure`` on this
    trainer by default) — every night, so a machine with more memory raises it by
    itself; the tuner grows only inside it.

    ``checkpoint``: where the owner's growth plan is kept (``./hbp grow``,
    ``brain/growth/owner.py``): tonight's step of it is taken first, and the round
    trains what it added. ``record``: a growth's row for the research record.

    ``continuity``: the being as it is now (``brain/eval/continuity_of_self.py``: ``Being``),
    with ``checkpoint`` (its measured nights are kept beside it). Each owner's step is then
    taken between two runs of the continuity battery and undone if it did not stay itself;
    the night's own growth is measured with the round that trains it, against what an
    ordinary night changes, and undone past it; and until ordinary nights have been measured,
    the night's own growth waits (there is nothing to judge it against). ``measured``: the
    battery's rows for the research record (``continuity_of_self.recorder``).

    **Where it is needed** (``brain/growth/need.py``): every step the night takes from here on
    feeds each part's error ledger (kept beside ``checkpoint``); the phase measures each part on
    held-out moments, and the neediest part that fits grows (``Tuner.choose_by_need``), the need
    that chose it in the summary, the result and the growth's research row. When what is needed
    fits nowhere it says it is full and what would let it grow (``need.write_full``); a night
    that grows again clears that."""
    from ..growth import measure as measure_budget
    from ..growth import need as needs_
    from ..growth.frozen import frozen_of
    from .tuning import PLANS, TARGETED, _held_out_moments, describe_round, tune

    ledger = needs_.ledger_of(trainer, checkpoint)
    needs_.watch(trainer, ledger)        # every step of the night from here on: each part's error

    def needed(stores, plateaued: bool):
        """Each part's need tonight, measured on held-out moments; ``(needs, seen, note)``."""
        from ..connectome_training import reading_gate

        try:
            shaped = dict(options)
            # Moments as the round reads them (``tune``): two rows at least, four at most.
            shaped.setdefault("sequence_length", max(2, min(int(trainer.cfg.sequence_length), 4)))
            windows = _held_out_moments(trainer, journal, corpus, shaped)
            seen = needs_.measure(trainer, windows, reading_gate(trainer), int(options.get("batch_size", 4)))
            for name, value in seen.terms.items():
                ledger.observe(f"moments_{name}", value)
            regions_away = getattr(getattr(trainer, "regions", None), "names", None)
            exclude = tuple(regions_away()) if callable(regions_away) else ()
            found = needs_.needs(trainer.model, ledger, seen, stores, plateaued=plateaued, exclude=exclude)
            return found, seen, ""
        except Exception as error:  # noqa: BLE001 — a need not measured: the plans' own choice
            return [], None, f"need not measured ({type(error).__name__}: {error})"

    def run(minutes: float) -> Dict[str, object]:
        try:
            tuner.set_budget(measure() if measure is not None else measure_budget(trainer))
        except Exception as error:  # noqa: BLE001 — no budget means no growth, not no night
            tuner.budget, tuner.memory_budget_bytes = None, None
            room = f"room to grow: not measured ({type(error).__name__}: {error})"
        else:
            room = tuner.room()
        frozen = frozen_of(trainer)
        if frozen is not None:
            # Tonight trains part of the brain: it does not fit, so nothing grows (the
            # budget counts the whole brain and has no room; ``ops.check`` refuses too).
            room = f"growth waits: tonight {frozen.plan.trains_words()}"
        stores = [s for s in (episodic, getattr(trainer, "episodic", None)) if s is not None]
        tonight_began = len(getattr(trainer, "growths", []))
        asked = []
        if checkpoint is not None:
            # The owner's growth plan, never the being's: only the owner's commands write it.
            from ..growth.owner import tonight as owners_step

            asked = owners_step(trainer, checkpoint, tuner.budget, stores, record=record, fold=False,
                                continuity=continuity, measured=measured)
        found, seen, need_note = needed(stores, tuner.plateaued()) if frozen is None else ([], None, "")
        wanted, target = None, ""
        if asked:
            plan, why = "steady", "training what the owner's growth added"
        else:
            chosen = tuner.choose_by_need(trainer.model, trainer.cfg, found, stores) if found else None
            if chosen is not None:
                plan, why, wanted = chosen
                target = wanted.target or wanted.part
            else:
                plan, why = tuner.choose(trainer.model, trainer.cfg, temperature=temperature,
                                         stores=stores)
        nights = watched = None
        if continuity is not None and checkpoint is not None and PLANS[plan].grow:
            from ..eval.continuity_of_self import NightLog, take

            nights = NightLog.beside(checkpoint)
            waiting = nights.waiting()
            if waiting:
                plan, why = "steady", f"its own growth waits: {waiting}"
            else:
                watched = take(continuity())
        grown = len(getattr(trainer, "growths", []))
        report = tune(trainer, plan, journal, corpus, episodic, self_model, minutes=minutes,
                      since=since, budget=tuner.budget, trained=asked, target=target if plan in TARGETED else "",
                      measured=seen, **options)
        if report.get("slept"):
            tuner.credit(plan, report)
        # Whatever grew it, the brain the night ends with must fit the budget it measured.
        from ..growth import ops

        kept_self = ""
        if watched is not None and report.get("grew"):
            from ..eval.continuity_of_self import compare, judge, night_row, take

            after = take(continuity(), reference=watched)
            thresholds = nights.thresholds()
            verdict = judge(compare(watched, after), thresholds)
            row = night_row(watched, after, kind="growth", ordinary=False,
                            what=f"{plan}, the night's own, with the round that trained it",
                            thresholds=thresholds)
            if not verdict.passed:
                for growth in reversed(list(getattr(trainer, "growths", []))[grown:]):
                    growth.take_back()
                report["grew"] = False
                row["undone"] = True
                kept_self = f"; its growth undone, as it did not stay itself ({verdict.words()})"
            nights.add(row)
            if measured is not None:
                try:
                    measured(row)
                except Exception:  # noqa: BLE001 — the record's failure never changes the verdict
                    pass
        over = ops.enforce(trainer, tuner.budget, since=grown)
        if len(getattr(trainer, "growths", [])) > tonight_began:
            ops.recut(trainer, budget=tuner.budget)   # across cards and machines: each its share again
        summary = f"{describe_round(report, why)}; {room}"
        if asked:
            summary = ("as its owner asked, " + "; ".join(g.detail for g in asked)
                       + f". {summary}")
        if over:
            report["grew"] = False
            summary += "; over the budget, so undone: " + "; ".join(g.detail for g in over)
        summary += kept_self
        # Where it is needed: the neediest parts said, and, when what was needed fit nowhere, that
        # it is full and what would let it grow (a night that grows again clears it).
        summary += "; " + (needs_.describe(found) if found else need_note or "need: not measured tonight")
        full = None
        if report.get("grew") or asked:
            needs_.clear_full(checkpoint)
        else:
            refused = [n for n in found if n.score >= needs_.NEED_FLOOR and not n.waits]
            reason = str(report.get("reason", ""))
            if refused and tuner.budget is not None and (
                    "does not fit" in reason or (chosen_none_fits(refused) if not wanted else False)):
                full = needs_.write_full(checkpoint, refused, reason or "nothing it needs fits the room it has",
                                         tuner.budget, float(getattr(tuner.budget, "layer_cost", 0.0) or 0.0))
                summary += f"; full: {full['next']}"
        ledger.save()
        # The owner's growth stays whatever the round did (the guard may undo its weights,
        # never the growth): the brain changed, so the night saves it.
        result = {"summary": summary, "kept": bool(report.get("kept")) or bool(asked), "plan": plan,
                  "report": {"room_to_grow_gb": dict(tuner.last_budget).get("room_gb"),
                             "layers_left": dict(tuner.last_budget).get("layers_left")},
                  "need": [n.row() for n in found[:8]]}
        if full is not None:
            result["full"] = full
        if asked:
            result["growth"] = [dict(g.row(), by="the owner") for g in asked]
        if report.get("grew") and report.get("growth"):
            row = dict(report["growth"], by="the night", plan=plan)
            if wanted is not None:
                row["need"] = wanted.row()
            result.setdefault("growth", []).append(row)
            if self_model is not None and hasattr(self_model, "remember_self"):
                self_model.remember_self(kind="growth", text=f"grew in the night: "     # data
                                         f"{report['growth']['detail']}.", salience=0.6)
            if record is not None:
                try:
                    record(row)
                except Exception:  # noqa: BLE001 — the record's failure never undoes growth
                    pass
        return result

    def chosen_none_fits(refused) -> bool:
        """Whether every need above the floor asks for growth the budget refuses tonight."""
        for found_need in refused:
            plan_ = tuner.plan_for(found_need)
            if plan_ is None or plan_ in TARGETED:
                return False
            able, why_ = tuner.can_grow_now(trainer.model, trainer.cfg, PLANS[plan_].grow,
                                            [s for s in (episodic, getattr(trainer, "episodic", None)) if s])
            if able or "does not fit" not in why_:
                return False
        return True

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
    """Return at once when the window is open; otherwise say until when, and sleep until it opens."""
    now = clock()
    if window.contains(now):
        return
    opening = window.opens(now)
    log(f"Waiting until {opening.strftime('%H:%M')} to sleep.")
    sleep(max(minutes_between(now, opening) * 60.0, 0.0))
