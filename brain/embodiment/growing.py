"""Growing up: accelerated days in the fast reference world, then real time.

A newborn body learns fastest where time is cheap. The fast reference world
(``world/world.py``) is the same house as the realistic one — the same rooms, the same
ids, the same people with the same routines and beliefs, the same senses and needs — so
what it learns there carries over when it moves into the realistic world. Its early life
is lived there **accelerated**: several beings at once, each in its own copy of the
house, the clock swept from morning to late evening over the day's stretches (so it meets
the household at breakfast, in the garden, by the evening fire), one of them in the
kitchen that resets for learning to eat (``reference.Feeding``); every stretch is lived
and then learned from (``life.Life``), with a caregiver's hand that fades with age. Each
accelerated day ends with a **compressed night** — the night's own phases (consolidate,
practice, connect, tune), each with its share, in ``night_minutes`` of real time.

``LifeSchedule`` (``<checkpoint>.life.json``) is where it is in that: how many
accelerated days it is to live, how many it has, and then ``realtime``. Every day is
saved before the next begins (the weights with its body and the connections it formed,
the optimizer, its age; the tuner; the practice logs; its autobiography), so a stopped
run continues where it stopped.

**When**: ``grow_when="now"`` lives the days straight away (the bring-up evening, say);
``"night"`` lives them inside the night window instead — ``grow_phase`` is a phase of its
real nights, beside relive/consolidate/practice/connect/tune — while by day it already
lives in the realistic world. Either way no training waits for a week: every day and
every night is measured and kept or undone before it ends.

**By default** its infancy is two accelerated days (``INFANCY_DAYS``): the caregiver's
hand fades from ``--guidance`` at birth to none by the end of day 2
(``LifeSchedule.fading``), and then it moves into the realistic world, where its owner
can visit and talk to it.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

#: The waking day an accelerated day's stretches are spread over (hours, world clock).
MORNING, EVENING = 7.0, 23.0
#: Its infancy: days 0-2 accelerated, then the realistic world in real time (the owner
#: talks to it from day 2 on).
INFANCY_DAYS = 2


@dataclass
class LifeSchedule:
    """Where it is in growing up: how many accelerated days it is to live, how many it has lived,
    the steps done today, its stage and when the days are lived. Kept beside the checkpoint as
    ``<checkpoint>.life.json``."""

    path: Optional[Path] = None
    accelerated_days: int = INFANCY_DAYS   # how many it is to live accelerated
    day_steps: int = 200               # learning steps (stretches x beings) in a day
    days_done: int = 0
    steps_today: int = 0
    stage: str = "accelerated"         # accelerated | realtime
    grow_when: str = "now"             # now | night
    history: List[Dict[str, object]] = field(default_factory=list)

    @staticmethod
    def path_for(checkpoint) -> Path:
        """Where the schedule of ``checkpoint`` is kept: ``<checkpoint>.life.json``."""
        checkpoint = Path(checkpoint)
        return checkpoint.with_name(checkpoint.name + ".life.json")

    @classmethod
    def load(cls, checkpoint, accelerated_days: Optional[int] = None,
             day_steps: Optional[int] = None, grow_when: Optional[str] = None) -> "LifeSchedule":
        """The schedule kept beside ``checkpoint`` (a new one if none), with any of the settings
        given replacing what was kept. The stage follows from the days: accelerated while days
        remain, real time after."""
        path = cls.path_for(checkpoint)
        schedule = cls(path=path)
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            for key in ("accelerated_days", "day_steps", "days_done", "steps_today", "stage",
                        "grow_when", "history"):
                if key in data:
                    setattr(schedule, key, data[key])
        if accelerated_days is not None:
            schedule.accelerated_days = int(accelerated_days)
        if day_steps is not None:
            schedule.day_steps = max(1, int(day_steps))
        if grow_when is not None:
            schedule.grow_when = grow_when
        if schedule.days_done < schedule.accelerated_days:
            schedule.stage = "accelerated"
        elif schedule.stage == "accelerated":
            schedule.stage = "realtime"
        return schedule

    def save(self) -> None:
        """Write the schedule file (atomically); nothing when it has no path."""
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {k: v for k, v in asdict(self).items() if k != "path"}
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(json.dumps(data, indent=1), encoding="utf-8")
        os.replace(temporary, self.path)

    @property
    def growing(self) -> bool:
        """Whether accelerated days remain to be lived."""
        return self.stage == "accelerated" and self.days_done < self.accelerated_days

    def progress(self) -> float:
        """How much of its accelerated infancy it has lived, 0..1."""
        if self.accelerated_days <= 0:
            return 1.0
        done = self.days_done + self.steps_today / max(self.day_steps, 1)
        return min(done / self.accelerated_days, 1.0)

    def fading(self, start: float) -> Callable[[float], float]:
        """The caregiver's hand over its infancy: ``start`` at birth, gone when it moves
        into real time (by the schedule's progress, not by the curriculum's age, which
        two days of steps barely move)."""
        return lambda age: max(float(start) * (1.0 - self.progress()), 0.0)

    def hour(self) -> float:
        """Where in the waking day the next stretch is lived (world clock)."""
        share = self.steps_today / max(self.day_steps, 1)
        return MORNING + (EVENING - MORNING) * min(share, 1.0)

    def describe(self) -> str:
        """One line on where it is: which accelerated day and how far into it, or real time."""
        if self.growing:
            return (f"growing up: accelerated day {self.days_done + 1} of "
                    f"{self.accelerated_days} ({self.steps_today}/{self.day_steps} steps; "
                    f"lived {'at night' if self.grow_when == 'night' else 'now'})")
        return (f"living in real time ({self.days_done} accelerated day(s) behind it)"
                if self.accelerated_days else "living in real time")


# ------------------------------------------------------------------ worlds
def reference_worlds(cfg, beings: int, seed: int = 0, body: Optional[str] = None, house=None
                     ) -> List[object]:
    """Its copies of the house: the first a kitchen that resets (learning to eat), the
    rest the whole house with the household in it. With vision, every one renders.
    ``body``: the body it lives in (``world/bodies``; default the reference body).
    ``house`` (--home / --vary, ``live_in_world.house_options``): the whole-house copies
    are that home, or varied (docs/houses.md); the kitchen stays the designed one. With the
    voices service (``$HBP_VOICES_URL``, ``world/voices.py``) the household are heard as
    sound as well as words in every whole-house copy, one cache of their lines for all."""
    from world import World
    from world.voices import from_env

    voices = from_env()

    from .reference import Feeding

    depth = "depth" in cfg.modalities               # API 3: depth beside the view
    renders = "vision" in cfg.modalities or depth
    size = max(int(cfg.image_size), 64)
    out: List[object] = []
    for index in range(max(int(beings), 1)):
        if index == 0 and beings > 1:
            out.append(Feeding(seed=seed, eyes=renders, view_size=size, body=body))
        elif house is not None and (house.home or house.vary):
            from world.homes import household_for, place_for

            out.append(World(seed=seed + index, start="07:00", eyes=renders, view_size=size,
                             place=place_for(house.home, house.vary, house.vary_seed + index, house.vary_level),
                             people=household_for(house.home), body=body, voices=voices))
        else:
            out.append(World(seed=seed + index, start="07:00", eyes=renders, view_size=size, body=body,
                             voices=voices))
        world = getattr(out[-1], "world", out[-1])
        world.sensors = getattr(cfg, "body_sensors", "") or world.sensors   # its body's sensors
        world.depth = depth
    return out


def sweep_clock(worlds, hour: float) -> None:
    """Every whole-house copy to ``hour`` (the kitchen that resets keeps its own time)."""
    for world in worlds:
        set_time = getattr(world, "set_time", None)
        if callable(set_time):
            set_time(hour)


def live_day(life, schedule: LifeSchedule, deadline: Optional[float] = None,
             log: Callable[[str], None] = print, log_every: int = 20) -> Dict[str, float]:
    """Live (and learn) the rest of today's accelerated day, or until ``deadline``
    (``time.monotonic()``). Returns the last step's metrics."""
    metrics: Dict[str, float] = {}
    began = time.monotonic()
    worlds = [being.world for being in life.beings]
    while schedule.steps_today < schedule.day_steps:
        if deadline is not None and time.monotonic() > deadline:
            break
        sweep_clock(worlds, schedule.hour())
        metrics = life.step()
        schedule.steps_today += 1
        if schedule.steps_today % log_every == 0 or schedule.steps_today == schedule.day_steps:
            log(f"[grow] day {schedule.days_done + 1}: step {schedule.steps_today}/"
                f"{schedule.day_steps} · {schedule.hour():05.2f}h · loss "
                f"{metrics.get('loss', float('nan')):.3f} · reward "
                f"{metrics.get('world_reward', 0):+.3f} · guidance "
                f"{metrics.get('guidance', 0):.2f} · "
                f"{(time.monotonic() - began) / max(schedule.steps_today, 1):.2f}s/step")
    return metrics


def end_of_day(schedule: LifeSchedule, metrics: Dict[str, float], seconds: float) -> None:
    """Close an accelerated day: note its length and its main measures in the history, count it,
    and move to real time after the last one. Saved."""
    schedule.history.append({"day": schedule.days_done + 1, "ended": time.time(),
                             "seconds": round(seconds, 1),
                             **{k: round(float(v), 4) for k, v in metrics.items()
                                if isinstance(v, (int, float)) and k in
                                ("loss", "world_reward", "agency", "imitation", "guidance",
                                 "age_years")}})
    schedule.days_done += 1
    schedule.steps_today = 0
    if schedule.days_done >= schedule.accelerated_days:
        schedule.stage = "realtime"
    schedule.save()


# ------------------------------------------------------------------ the day's words
#: At most this many bytes of an accelerated day's words go to the journal (the first said,
#: each once): a day of a few hundred stretches holds far less, and a night's phases share it.
DAY_WORDS_BYTES = 64 * 1024


class DayWords:
    """What an accelerated day's beings heard said to them, for the night's journal.

    A real day's night learns from what that day lived: its stretches relived, and the journal
    of what it was told consolidated, practised, tuned on and connected (``brain/agency/night.py``).
    An accelerated day learns from each stretch as it lives it, but its words reached no journal:
    there is no Mind in its house to write one, so its night's consolidate, practice and tune each
    said "nothing new in the journal since the last sleep" (docs/local-test-report.md, issue 30).

    ``Life.heard`` gives this every moment's perceptions; it keeps each line a person in the house
    said (not its own voice heard back, not a film's), as ``Speaker: words``, the first time it is
    said that day, up to ``DAY_WORDS_BYTES``. A being's copy-name (``Nova-2``: one copy of the house
    each) is its own name in the journal, as the people said it to it. ``write`` appends the day's
    lines to the journal at the day's end, before its night, a passage each (each ends with a blank
    line, ``sleep.passage_end``), and starts the next day empty."""

    def __init__(self, names: Optional[Dict[str, str]] = None, limit: int = DAY_WORDS_BYTES):
        #: Each being's copy-name and the name it goes by, longest first (``Nova-12`` before ``Nova-1``).
        self.names = sorted((dict(names or {})).items(), key=lambda item: -len(item[0]))
        self.limit = int(limit)
        self.lines: List[str] = []
        self.size = 0
        self._seen: set = set()

    @classmethod
    def of(cls, life, called: str, limit: int = DAY_WORDS_BYTES) -> "DayWords":
        """The day's words of ``life``'s beings, each copy-name read as ``called``; set as its hook."""
        words = cls({being.name: called for being in life.beings}, limit=limit)
        life.heard = words
        return words

    def __call__(self, moments) -> None:
        """Keep the lines people said this moment (``Moment.observation.heard``)."""
        from world.api import MEDIA_SPEAKERS

        for moment in moments:
            observation = getattr(moment, "observation", None)
            for heard in getattr(observation, "heard", None) or ():
                text = " ".join(str(heard.text or "").split())
                if not text or heard.own or heard.speaker in MEDIA_SPEAKERS:
                    continue
                for copy, name in self.names:
                    text = text.replace(copy, name)
                line = f"{heard.speaker or 'Someone'}: {text}"
                if line in self._seen:
                    continue
                cost = len(line.encode("utf-8")) + 2
                if self.size + cost > self.limit:
                    return
                self._seen.add(line)
                self.lines.append(line)
                self.size += cost

    def write(self, journal) -> int:
        """Append the day's lines to ``journal``, a passage each, and start the next day empty.
        Returns the bytes written (none when nothing was said)."""
        lines, self.lines, self.size, self._seen = self.lines, [], 0, set()
        if not lines or journal is None:
            return 0
        text = "".join(f"{line}\n\n" for line in lines)
        journal = Path(journal)
        journal.parent.mkdir(parents=True, exist_ok=True)
        with journal.open("a", encoding="utf-8") as handle:
            handle.write(text)
        return len(text.encode("utf-8"))


def words_to_journal(words: Optional[DayWords], journal, log: Callable[[str], None] = print,
                     day: Optional[int] = None) -> int:
    """The day's words (``DayWords``) into ``journal`` before its night, said in the log. Returns
    the bytes written."""
    if words is None:
        return 0
    lines = len(words.lines)
    written = words.write(journal)
    which = f"day {day}" if day is not None else "the day"
    log(f"[grow] {which}: {lines} line{'s' if lines != 1 else ''} said to it went to the journal its night "
        f"learns from ({written} bytes)" if written else
        f"[grow] {which}: nobody said anything to it; its night has no new words to learn from")
    return written


# ------------------------------------------------------------------ day learning
def day_learner(trainer, args=None, research=None, log: Callable[[str], None] = print):
    """Its day learning in the accelerated days (``brain/day_learning.py``): a ``DayLearner`` on
    the trainer's brain, as the owner set it (``--day-learning``: None when off), its ``day`` rows
    in the research record. Each stretch's moments teach the cerebellum's predictor and the
    striatum's critic as they are lived; the trainer's step after the stretch trains everything."""
    from ..day_learning import DayLearner, mode_of

    mode = mode_of(args)
    if mode == "off":
        return None
    record = (lambda row: research.write("day", {**row, "accelerated": True}, who="entity")) \
        if research is not None else None
    return DayLearner(trainer.model, mode=mode, record=record, log=log)


def day_at_night(day, research=None, log: Callable[[str], None] = print, **extra) -> Dict[str, object]:
    """An accelerated day's end, before its night: whether its day learning helped, on its held-out
    moments, each group's delta kept or dropped (``DayLearner.night``), said and written as a
    ``night`` row (``phase: "day"``) as a phase's is. Returns the decision."""
    decision = day.night()
    log(f"[grow] day: {decision['summary']}")
    if research is not None:
        research.night("day", summary=decision["summary"], kept=decision["kept"], report=decision["report"],
                       accelerated=True, **extra)
    return decision


# ------------------------------------------------------------------ nights
def night_phases(trainer, checkpoint: Path, corpora: Path, journal: Path, tuner,
                 state: Optional[Path] = None, batch_size: int = 4,
                 max_forgetting: float = 0.02, measure=None, record=None) -> Dict[str, object]:
    """The night's phases on ``trainer`` (consolidate, practice, connect, tune).
    ``measure``: its memory budget, measured again in the tune phase (``brain.growth``);
    the owner's growth plan beside ``checkpoint`` is stepped there, ``record`` given each
    growth's row."""
    from ..agency.night import connect_phase, consolidate_phase, tonight, tune_phase
    from ..agency.practice import practice_phase
    from ..agency.sleep import text_root

    if not Path(corpora).exists():
        return {}
    corpus = text_root(corpora)
    common = dict(batch_size=batch_size, max_forgetting=max_forgetting)
    began = tonight(journal)
    phases = {
        "consolidate": consolidate_phase(trainer, journal, corpus, None, trainer.self_model,
                                         **common),
        "practice": practice_phase(trainer, journal, corpus, None, trainer.self_model,
                                   state=state, logs=checkpoint, **common),
        "tune": tune_phase(trainer, journal, corpus, tuner, None, trainer.self_model,
                           since=began, measure=measure, checkpoint=checkpoint, record=record,
                           **common),
    }
    connect = connect_phase(trainer, journal, corpus, since=began, **common)
    if connect is not None:
        phases["connect"] = connect
    return phases


def compressed_night(trainer, phases: Dict[str, object], minutes: float, window=None,
                     log: Callable[[str], None] = print):
    """An accelerated day's night: every phase with its share, in ``minutes``. The next
    accelerated day trains this trainer at once, so a phase still running at the night's
    end is waited for, never left behind (``abandon=False``); no phase starts after it."""
    from ..agency.night import DEFAULT_PHASES, Window, remember_night, run_night
    from .night import compressed

    window = window or Window()
    start = dt.datetime.combine(dt.date.today(), window._times()[0])
    scaled, clock = compressed(phases, window, start, minutes)
    report = run_night(scaled, window, order=DEFAULT_PHASES, clock=clock, log=log, abandon=False)
    remember_night(trainer.self_model, report,
                   age_years=float(getattr(trainer.curriculum, "age_years", 0.0) or 0.0))
    return report


def save_everything(trainer, checkpoint: Path, tuner=None) -> bool:
    """The day kept: weights (with its body and the connections it formed), optimizer,
    age, its autobiography beside the checkpoint, and what it learned about tuning."""
    from ..agency.build import save_tuner, self_model_path

    saved = trainer.save(checkpoint)
    trainer.self_model.save(self_model_path(checkpoint))
    if tuner is not None:
        save_tuner(tuner, checkpoint)
    return bool(saved.get("saved"))


def grow_phase(trainer, schedule: LifeSchedule, make_worlds: Callable[[], list],
               guidance, names: Optional[List[str]] = None,
               log: Callable[[str], None] = print, day=None, research=None, journal=None):
    """A phase of its real nights (``grow_when="night"``): accelerated days in the
    reference world, within the phase's budget, until the schedule's days are lived. ``day``: its
    day learning in them (``day_learner``), checked at each accelerated day's end (``day_at_night``)
    before the phases after it train. ``journal``: where what was said to it in them goes
    (``DayWords``), at each day's end and the phase's, for the phases after it to learn from."""

    def run(minutes: float) -> Dict[str, object]:
        if not schedule.growing:
            return {"summary": "grown: no accelerated days left", "kept": False}
        from .life import Life

        deadline = time.monotonic() + minutes * 60.0
        worlds = make_worlds()
        life = Life(trainer, worlds, names=names, guidance=guidance, day=day)
        words = None
        if journal is not None:                      # what was said to it, for the phases after this
            words = DayWords({b.name: b.name.rsplit("-", 1)[0] for b in life.beings})
            life.heard = words
        began, days, metrics = time.monotonic(), 0, {}
        while schedule.growing and time.monotonic() < deadline:
            metrics = live_day(life, schedule, deadline=deadline, log=log)
            if schedule.steps_today >= schedule.day_steps:
                if day is not None:                  # day learning: kept or dropped at the day's end
                    day_at_night(day, research=research, log=log, accelerated_day=schedule.days_done + 1)
                words_to_journal(words, journal, log=log, day=schedule.days_done + 1)
                end_of_day(schedule, metrics, time.monotonic() - began)
                days += 1
        if day is not None and day.steps:            # the phase's end inside a day: checked as well
            day_at_night(day, research=research, log=log, accelerated_day=schedule.days_done + 1)
        if words is not None and words.lines:        # and its words so far
            words_to_journal(words, journal, log=log, day=schedule.days_done + 1)
        schedule.save()
        return {"summary": f"lived {days} accelerated day(s) in the reference house "
                           f"({schedule.days_done}/{schedule.accelerated_days} done; "
                           f"loss {metrics.get('loss', float('nan')):.3f})",
                "kept": bool(metrics)}

    return run
