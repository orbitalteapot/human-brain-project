"""Developmental milestones: when each capacity appeared over its life, and whether it stayed.

The project's question is whether a true sense of self develops. Researchers need to see
when its capacities appear, how firmly, and whether they last. This module reads the
research record (through ``analysis.load``, so the chain is walked first) and finds, for
each milestone defined in ``milestones.toml``:

* the day it was **first seen** (a qualifying event, or a passing test);
* the day it was **reached**: the first day of the first *robust* run (an event that
  recurs on ``days`` of ``window`` days; a test passed, with its controls, on
  ``consecutive`` measured days in a row), and the day that run was **confirmed**;
* its **evidence** (the rows' ``seq``), its **statistic** beside its **chance** level and,
  for tests, the run's combined p (Fisher's method over the days' p-values);
* its **stability** afterwards: the periods it held, the periods it was **lost** (events:
  ``lost_after`` active days in a row without it; tests: ``consecutive`` failing days),
  and whether it holds now.

Every result is one of **reached** (robustly), **glimpsed** (seen, never robust: a single
lucky day never counts), **not yet**, or **not computable** (the record lacks what the
criterion needs; the result says what and why). Ages are whole days since its first day.

    from brain.research import analysis as an, milestones as ms
    data = an.load("research", kinds=ms.KINDS)
    for result in ms.detect(data):
        print(result.describe())

    python -m brain.research.milestones --root research            # a table
    python -m brain.research.milestones --root research --json out.json --report out.html

``docs/research/milestones.md`` explains every criterion and its limits. Trajectories and
change points are in ``trajectories.py``; the report in ``milestones_report.py``.
"""

from __future__ import annotations

import argparse
import bisect
import dataclasses
import datetime as dt
import json
import math
import re
import sys
import tomllib
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import pandas as pd

from .analysis import ENTITY, ResearchData, did_after, load, own_actions
from .record import DEFAULT_ROOT, FORGOTTEN

PathLike = Union[str, Path]

#: The definitions read unless told otherwise.
DEFINITIONS = Path(__file__).with_name("milestones.toml")
TYPES = ("utterance", "request", "measure", "selfchange", "tool")
REACHED, GLIMPSED, NOT_YET, NOT_COMPUTABLE = "reached", "glimpsed", "not yet", "not computable"
STATUSES = (REACHED, GLIMPSED, NOT_YET, NOT_COMPUTABLE)
#: The batteries' verdicts (``brain/eval/selfhood.py``).
ABOVE, INSUFFICIENT = "above chance", "not enough data"
#: Row kinds the milestones and trajectories walk in order (``rows_of``).
ROW_KINDS = ("life.start", "heard", "said", "world", "measure", "selfchange", "tool", "request")
#: Row kinds the milestones and trajectories read: ``load(root, kinds=KINDS)`` reads only these. Its
#: actions are read from the loaded ``actions`` table (what it did after a request), not walked.
KINDS = ROW_KINDS + ("action",)
VOICES = ("reply", "speech", "draft", "thought")
#: A reply this close after a ``draft`` row was worded by a borrowed voice (``capture.turn``
#: writes the draft, then the reply, in the same tick).
DRAFT_SECONDS = 5.0
#: How far back an utterance's context of heard words reaches, at least (seconds).
CONTEXT_SECONDS = 600.0

WH = frozenset("what where who whom whose why how when which".split())
AUX = frozenset("can could will would shall should do does did is are am was were may might have has".split())
PRONOUNS = frozenset("i you he she it we they this that there these those".split())
#: Words too common to tie an utterance to a particular earlier day.
STOPWORDS = frozenset("""
a an the and or but if then so to of in on at by for with from up down out over under about into onto
is are am was were be been being do does did done have has had having will would shall should can could
may might must i me my mine you your yours he him his she her hers it its we us our they them their this
that these those there here what where who whom whose why how when which not no yes oh ah ok okay hi
hello bye good very too also just now then all some any one two three more most much many go went going
get got say said see saw look like want let lets let's yes well really thing things
""".split())

_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*", re.UNICODE)
#: ``data`` fields that hold words, never JSON (their text is kept as it is).
_TEXT = frozenset(("text", "speaker", "to", "reason", "name", "label", "note", "title", "status", "event",
                   "choice", "kind", "verb", "target", "summary_text", "phase", "because", "said", "approved_by",
                   "id", "error", "detail", "commit"))


def words(text: Any) -> List[str]:
    """Lower-case words of a text (letters, with inner apostrophes)."""
    if not isinstance(text, str) or text == FORGOTTEN:
        return []
    return [w.replace("’", "'") for w in _WORD.findall(text.lower())]


def _within(sequence: Sequence[str], inner: Sequence[str]) -> bool:
    """``inner`` occurs in ``sequence`` as consecutive words."""
    n = len(inner)
    if not n or n > len(sequence):
        return False
    first = inner[0]
    return any(sequence[i] == first and list(sequence[i:i + n]) == list(inner)
               for i in range(len(sequence) - n + 1))


def _missing(value: Any) -> bool:
    if value is None or value is pd.NA:
        return True
    return isinstance(value, float) and math.isnan(value)


def _number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return float(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _day(value: Any) -> dt.date:
    return value if isinstance(value, dt.date) else dt.date.fromisoformat(str(value)[:10])


# ------------------------------------------------------------------ definitions
@dataclass
class Spec:
    """One milestone's definition (``milestones.toml``; the keys are documented there and in
    ``docs/research/milestones.md``)."""

    id: str
    title: str
    type: str
    short: str = ""
    why: str = ""
    # recurrence (utterance, request, tool)
    days: int = 3
    window: int = 7
    min_per_day: int = 1
    lost_after: int = 21
    # utterance
    voices: Tuple[str, ...] = ("reply", "speech", "draft")
    min_known_words: int = 0
    question: bool = False
    mentions: str = ""
    present: str = ""
    present_seconds: float = 300.0
    past: Tuple[str, ...] = ()
    grounded: bool = False
    not_echo: bool = False
    echo_seconds: float = 60.0
    quiet_seconds: float = 0.0
    # request
    row_kind: str = "request"
    words: Tuple[str, ...] = ("refuse",)
    with_reason: bool = True
    then_seconds: float = 60.0
    # measure
    measure: str = ""
    test: str = ""
    controls: Tuple[str, ...] = ()
    statistic: str = ""
    chance: Union[str, float, None] = None
    p: Tuple[str, ...] = ()
    alpha: float = 0.05
    consecutive: int = 3
    max_gap_days: int = 3
    # selfchange
    applied: str = "applied"
    undone: str = "undone"
    keep_days: int = 7
    # tool
    written: Tuple[str, ...] = ("written",)
    used: str = "used"

    @property
    def label(self) -> str:
        """Its short name if it has one, else its title."""
        return self.short or self.title

    def criterion(self) -> str:
        """The criterion in words."""
        if self.type == "measure":
            controls = f", with its controls ({', '.join(self.controls)})" if self.controls else ""
            return (f"the {self.measure} measure's test `{self.test}` passes{controls} on {self.consecutive} "
                    f"measured days in a row (a gap of more than {self.max_gap_days} days breaks a run); "
                    f"passing: verdict \"{ABOVE}\", or passed, or p < {self.alpha:g} above chance")
        recur = (f"on {self.days} distinct day{'s' if self.days != 1 else ''} within {self.window} days"
                 + (f", at least {self.min_per_day} a day" if self.min_per_day > 1 else ""))
        if self.type == "request":
            then = (f", and it did not then do what was asked within {self.then_seconds:g} s"
                    if self.then_seconds else "")
            return (f"{recur}: a `{self.row_kind}` row (a request the life labelled) whose answer in its own "
                    f"words {' or '.join(self.words)}s" + (", saying why" if self.with_reason else "") + then)
        if self.type == "selfchange":
            return (f"a selfchange row with status {self.applied}, not {self.undone} within {self.keep_days} "
                    f"days")
        if self.type == "tool":
            return f"{recur}: a tool it wrote ({'/'.join(self.written)}) {self.used} successfully"
        parts = [f"its own words ({', '.join(self.voices)})"]
        if self.min_known_words:
            parts.append(f"with {self.min_known_words}+ known word{'s' if self.min_known_words > 1 else ''}")
        if self.question:
            parts.append("asking a question")
        if self.mentions:
            parts.append(f"naming {'itself' if self.mentions == 'self' else 'the ' + self.mentions}")
        if self.past:
            parts.append("speaking of its past" + (" (grounded in an earlier day)" if self.grounded else ""))
        if self.present:
            parts.append(f"with the {self.present} there (spoke within {self.present_seconds:g} s)")
        if self.quiet_seconds:
            parts.append(f"when nobody had spoken to it for {self.quiet_seconds:g} s")
        if self.not_echo:
            parts.append(f"not heard in the {self.echo_seconds:g} s before")
        return f"{recur}: " + ", ".join(parts)


@dataclass
class TrajectorySpec:
    """One trajectory to draw (``[[trajectory]]`` in ``milestones.toml``): a measure's value
    at a dotted ``path`` of its result, or a speech statistic (``source = "speech"``), with
    an optional chance line and the milestone it belongs beside."""

    label: str
    measure: str = ""
    path: str = ""
    source: str = "measure"            # "measure" or "speech"
    field: str = ""                    # speech: utterances | mlu | words | vocabulary | questions
    chance: Union[str, float, None] = None
    chance_label: str = ""             # what the chance line is, in words
    milestone: str = ""

    @property
    def key(self) -> str:
        """The trajectory's key: ``speech:<field>`` or ``<measure>:<path>``."""
        return f"speech:{self.field}" if self.source == "speech" else f"{self.measure}:{self.path}"


@dataclass
class Definitions:
    """Everything ``milestones.toml`` defines: the milestones, the trajectories and their
    settings, the development periods, and what it says about the life (its first day, its
    name, its owner)."""

    milestones: List[Spec]
    trajectories: List[TrajectorySpec]
    settings: Dict[str, Any]           # [trajectories]
    periods: Dict[str, Any]            # [periods]: length_days, or a list of (name, from, to)
    life: Dict[str, Any]               # [life]: first_day, self_name, owner
    version: str = "1"
    path: Optional[Path] = None

    def spec(self, ident: str) -> Spec:
        """The milestone with id ``ident`` (``KeyError`` if there is none)."""
        for spec in self.milestones:
            if spec.id == ident:
                return spec
        raise KeyError(f"no milestone {ident!r}")


_SPEC_FIELDS = {f.name: f for f in dataclasses.fields(Spec)}
_TRAJECTORY_FIELDS = {f.name for f in dataclasses.fields(TrajectorySpec)}
_SETTINGS = {"smooth_days": 7, "min_segment": 7, "alpha": 0.05, "permutations": 999, "max_changes": 5,
             "plateau_days": 10}
_SPEECH_FIELDS = ("utterances", "mlu", "words", "vocabulary", "questions")


def _spec_value(name: str, value: Any, where: str) -> Any:
    """A milestone's value for field ``name``, checked against the type of that field's
    default (a text given for a list becomes a one-item tuple); ``ValueError`` naming
    ``where`` otherwise."""
    default = _SPEC_FIELDS[name].default
    if isinstance(default, tuple):
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            raise ValueError(f"{where}: {name} must be a list")
        return tuple(str(v) for v in value)
    if name == "chance":
        return value if isinstance(value, (str, int, float)) and not isinstance(value, bool) else None
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ValueError(f"{where}: {name} must be true or false")
        return value
    if isinstance(default, int):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{where}: {name} must be a whole number >= 0")
        return value
    if isinstance(default, float):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{where}: {name} must be a number")
        return float(value)
    return str(value)


def load_definitions(path: Optional[PathLike] = None) -> Definitions:
    """Read ``milestones.toml`` (or ``path``): every milestone with ``[defaults]`` filled
    in, checked (an unknown key is an error, so a typo never silently changes a criterion)."""
    path = Path(path) if path is not None else DEFINITIONS
    table = tomllib.loads(path.read_text(encoding="utf-8"))
    known = {"version", "life", "defaults", "milestone", "trajectories", "trajectory", "periods", "period"}
    unknown = sorted(set(table) - known)
    if unknown:
        raise ValueError(f"{path.name}: unknown sections {unknown}")
    defaults = dict(table.get("defaults") or {})
    bad = sorted(set(defaults) - set(_SPEC_FIELDS))
    if bad:
        raise ValueError(f"{path.name} [defaults]: unknown keys {bad}")
    milestones, seen = [], set()
    for index, entry in enumerate(table.get("milestone") or []):
        where = f"{path.name} milestone {index + 1} ({entry.get('id', '?')})"
        bad = sorted(set(entry) - set(_SPEC_FIELDS))
        if bad:
            raise ValueError(f"{where}: unknown keys {bad}")
        for key in ("id", "title", "type"):
            if not entry.get(key):
                raise ValueError(f"{where}: needs {key}")
        if entry["type"] not in TYPES:
            raise ValueError(f"{where}: type must be one of {TYPES}")
        if entry["id"] in seen:
            raise ValueError(f"{where}: the id {entry['id']!r} is used twice")
        seen.add(entry["id"])
        merged = {**defaults, **entry}
        values = {k: _spec_value(k, v, where) if k not in ("id", "title", "type") else str(v)
                  for k, v in merged.items()}
        spec = Spec(**values)
        if spec.type == "measure" and not (spec.measure and spec.test):
            raise ValueError(f"{where}: a measure milestone needs measure and test")
        if spec.type == "utterance":
            odd = sorted(set(spec.voices) - set(VOICES))
            if odd:
                raise ValueError(f"{where}: voices must be among {VOICES}, not {odd}")
            if spec.mentions not in ("", "self", "owner") or spec.present not in ("", "owner"):
                raise ValueError(f"{where}: mentions is self or owner; present is owner")
        if spec.days < 1 or spec.window < 1 or spec.consecutive < 1:
            raise ValueError(f"{where}: days, window and consecutive must be at least 1")
        milestones.append(spec)
    trajectories = []
    for index, entry in enumerate(table.get("trajectory") or []):
        where = f"{path.name} trajectory {index + 1}"
        bad = sorted(set(entry) - _TRAJECTORY_FIELDS)
        if bad:
            raise ValueError(f"{where}: unknown keys {bad}")
        spec = TrajectorySpec(**entry)
        if spec.source == "speech":
            if spec.field not in _SPEECH_FIELDS:
                raise ValueError(f"{where}: a speech trajectory's field is one of {_SPEECH_FIELDS}")
        elif spec.source != "measure" or not (spec.measure and spec.path):
            raise ValueError(f"{where}: needs measure and path (or source = \"speech\" and a field)")
        if spec.milestone and spec.milestone not in seen:
            raise ValueError(f"{where}: no milestone {spec.milestone!r}")
        trajectories.append(spec)
    settings = {**_SETTINGS, **(table.get("trajectories") or {})}
    bad = sorted(set(settings) - set(_SETTINGS))
    if bad:
        raise ValueError(f"{path.name} [trajectories]: unknown keys {bad}")
    periods = dict(table.get("periods") or {})
    periods.setdefault("length_days", 30)
    explicit = []
    for entry in table.get("period") or []:
        if not {"name", "from", "to"} <= set(entry) or entry["to"] <= entry["from"]:
            raise ValueError(f"{path.name}: a [[period]] needs name, from and to (ages; to after from)")
        explicit.append((str(entry["name"]), int(entry["from"]), int(entry["to"])))
    periods["list"] = explicit
    return Definitions(milestones, trajectories, settings, periods, dict(table.get("life") or {}),
                       str(table.get("version", "1")), path)


# ------------------------------------------------------------------ reading the record
def rows_of(data: ResearchData, kinds: Sequence[str] = ROW_KINDS) -> List[Dict[str, Any]]:
    """The rows of these kinds as plain dicts (``seq``, ``t``, ``day``, ``kind``, ``who``,
    ``tick``, ``data``), in the chain's order, from the loaded tables."""
    events = data.events
    if events.empty:
        return []
    part = events[events["kind"].isin(kinds)]
    columns = [c for c in part.columns if c.startswith("data.") and part[c].notna().any()]
    out = []
    for record in part[["seq", "t", "day", "kind", "who", "tick"] + columns].to_dict("records"):
        values = {}
        for column in columns:
            value = record[column]
            if _missing(value):
                continue
            key = column[5:]
            if isinstance(value, str) and key not in _TEXT and value[:1] in "[{":
                try:
                    value = json.loads(value)
                except ValueError:
                    pass
            values[key] = value
        tick = record["tick"]
        out.append({"seq": int(record["seq"]), "t": float(record["t"]), "day": str(record["day"]),
                    "kind": record["kind"], "who": "" if _missing(record["who"]) else str(record["who"]),
                    "tick": None if _missing(tick) else int(tick), "data": values})
    out.sort(key=lambda row: row["seq"])
    return out


@dataclass
class Life:
    """Who it is and when it lived: its first day (age 0), its last day in the data, the
    days with any row, its names and the owner's."""

    first_day: dt.date
    last_day: dt.date
    active: List[dt.date]
    names: List[str]
    owners: List[str]

    def age(self, day: Any) -> int:
        """Its age on ``day``, in whole days since its first day."""
        return (_day(day) - self.first_day).days

    @property
    def span(self) -> int:
        """Its age on the last day in the data."""
        return self.age(self.last_day)

    def date(self, age: int) -> dt.date:
        """The date on which it was ``age`` days old."""
        return self.first_day + dt.timedelta(days=int(age))


def life_of(data: ResearchData, rows: Sequence[Dict[str, Any]], definitions: Definitions) -> Optional[Life]:
    """Its life as the record and ``[life]`` say it: the first day (``[life] first_day``,
    else the first ``life.start`` row, else the first day with rows), the last day, the
    active days, its names and the owner's (with their aliases, from the registry). ``None``
    for an empty record."""
    days = sorted({_day(d) for d in data.events["day"].dropna().unique()}) if not data.events.empty else []
    if not days:
        return None
    starts = [r for r in rows if r["kind"] == "life.start"]
    first = definitions.life.get("first_day")
    first_day = _day(first) if first else (_day(starts[0]["day"]) if starts else days[0])
    names: List[str] = []
    given = definitions.life.get("self_name")
    for name in ([given] if given else []) + [r["data"].get("name") for r in starts]:
        if isinstance(name, str) and name.strip() and name != FORGOTTEN and name.strip() not in names:
            names.append(name.strip())
    owners: List[str] = []
    if definitions.life.get("owner"):
        owners.append(str(definitions.life["owner"]))
    for name, entry in (data.registry or {}).items():
        if str((entry or {}).get("role") or "") == "owner":
            owners.extend(n for n in [name] + [str(a) for a in (entry or {}).get("aliases") or []]
                          if n and n not in owners)
    return Life(first_day, max(days[-1], first_day), [d for d in days if d >= first_day], names, owners)


@dataclass
class Heard:
    """Something heard near an utterance: when, from whom, whether from a film or media, and
    its words."""

    t: float
    speaker: str
    media: bool
    words: Tuple[str, ...]


@dataclass
class Utterance:
    """One thing it said, with what it needs to be judged: its voice (``borrowed`` for a
    reply a borrowed voice worded), its words, which of them it had heard before, the
    words it had heard in the minutes before, and its content words that were seen on an
    earlier day and not heard yet that day (``ground``)."""

    seq: int
    t: float
    day: str
    voice: str
    text: str
    words: Tuple[str, ...]
    known: Tuple[str, ...]
    to: str
    recent: Tuple[Heard, ...]
    ground: frozenset

    def heard_within(self, seconds: float, people_only: bool = False) -> List[Heard]:
        """What it heard in the ``seconds`` before this utterance; with ``people_only``,
        only what people said (not media)."""
        return [h for h in self.recent if self.t - seconds <= h.t <= self.t and not (people_only and h.media)]


def speech(rows: Sequence[Dict[str, Any]], context: float = CONTEXT_SECONDS) -> Tuple[List[Utterance], int]:
    """Everything it said, in order, judged as it was said (the vocabulary and the context
    are those of that moment); and how many of its rows were forgotten (not evidence)."""
    vocabulary: set = set()
    recent: deque = deque()
    earlier: set = set()
    today_all: set = set()
    today_heard: set = set()
    current = None
    pending_draft: Optional[Tuple[float, Optional[int]]] = None
    out: List[Utterance] = []
    forgotten = 0
    for row in rows:
        kind = row["kind"]
        if kind not in ("heard", "said", "world"):
            continue
        if row["day"] != current:
            earlier |= today_all
            today_all, today_heard, current = set(), set(), row["day"]
        data = row["data"]
        text = data.get("text")
        tokens = words(text)
        content = {w for w in tokens if w not in STOPWORDS and len(w) > 2}
        if kind == "world":
            today_all |= content
            continue
        if kind == "heard":
            if text == FORGOTTEN:
                continue
            media = bool(data.get("media"))
            vocabulary.update(w for w in tokens if len(w) >= 2)
            recent.append(Heard(row["t"], str(data.get("speaker") or row["who"] or ""), media, tuple(tokens)))
            while recent and recent[0].t < row["t"] - context:
                recent.popleft()
            today_heard |= content
            today_all |= content
            continue
        voice = str(data.get("kind") or "speech")
        if voice == "draft":
            pending_draft = (row["t"], row["tick"])
        if text == FORGOTTEN:
            forgotten += 1
            continue
        if voice == "reply" and pending_draft is not None:
            same_tick = pending_draft[1] is None or row["tick"] is None or pending_draft[1] == row["tick"]
            if row["t"] - pending_draft[0] <= DRAFT_SECONDS and same_tick:
                voice = "borrowed"
            pending_draft = None
        while recent and recent[0].t < row["t"] - context:
            recent.popleft()
        known = tuple(dict.fromkeys(w for w in tokens if len(w) >= 2 and w in vocabulary))
        ground = frozenset((content & earlier) - today_heard)
        out.append(Utterance(row["seq"], row["t"], row["day"], voice, str(text or ""), tuple(tokens), known,
                             str(data.get("to") or ""), tuple(recent), ground))
        today_all |= content
    return out, forgotten


def is_question(utterance: Utterance) -> bool:
    """Whether an utterance is a question: it ends with ``?``, or opens with a question
    word, or with an auxiliary followed by a pronoun ("can you ...")."""
    w = utterance.words
    if utterance.text.rstrip().endswith("?") and w:
        return True
    return bool(w) and (w[0] in WH and len(w) >= 2 or (len(w) >= 2 and w[0] in AUX and w[1] in PRONOUNS))


# ------------------------------------------------------------------ results
@dataclass
class Result:
    """One milestone over the record. Days are ISO dates; ages whole days since its first
    day. ``held`` and ``lost`` are ``(from_age, to_age)`` (``to_age`` None: still)."""

    id: str
    title: str
    short: str
    type: str
    why: str
    criterion: str
    status: str
    reason: str = ""
    first_seen: Optional[str] = None
    first_seen_age: Optional[int] = None
    reached: Optional[str] = None
    reached_age: Optional[int] = None
    confirmed: Optional[str] = None
    confirmed_age: Optional[int] = None
    evidence: List[int] = field(default_factory=list)
    quotes: List[str] = field(default_factory=list)
    statistic: Optional[float] = None
    statistic_label: str = ""
    chance: Optional[float] = None
    chance_label: str = ""
    p: Optional[float] = None
    p_label: str = ""
    held: List[Tuple[int, Optional[int]]] = field(default_factory=list)
    lost: List[Tuple[int, Optional[int]]] = field(default_factory=list)
    stability: Optional[float] = None
    rate_after: Optional[float] = None
    now: str = ""
    glimpses: List[int] = field(default_factory=list)       # ages of qualifying days before it was reached
    daily: List[Dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        """The result as plain values (for JSON)."""
        return dataclasses.asdict(self)

    def describe(self) -> str:
        """The result in one sentence, as the command's table and the report say it."""
        if self.status == REACHED:
            lost = "; lost " + ", ".join(f"day {a}–{'' if b is None else b}" for a, b in self.lost) if self.lost else ""
            return (f"{self.title}: reached at day {self.reached_age} ({self.reached}), confirmed day "
                    f"{self.confirmed_age}; first seen day {self.first_seen_age}{lost}; now {self.now}.")
        if self.status == GLIMPSED:
            return f"{self.title}: glimpsed (first day {self.first_seen_age}), not robust. {self.reason}".strip()
        if self.status == NOT_YET:
            return f"{self.title}: not yet. {self.reason}".strip()
        return f"{self.title}: not computable: {self.reason}"


def _result(spec: Spec, status: str, reason: str = "", **values) -> Result:
    return Result(spec.id, spec.title, spec.label, spec.type, spec.why, spec.criterion(), status, reason, **values)


# ------------------------------------------------------------------ robustness
def _recurrence(hits: Dict[dt.date, List[int]], life: Life, spec: Spec) -> Dict[str, Any]:
    """An event's robustness: reached at the first qualifying day of the first window of
    ``window`` days holding ``days`` qualifying days; lost after ``lost_after`` active days
    in a row without it; regained by a new robust window."""
    qualifying = sorted(d for d, seqs in hits.items() if len(seqs) >= spec.min_per_day)
    out: Dict[str, Any] = {"qualifying": qualifying, "reached": None, "confirmed": None, "held": [], "lost": []}
    if not qualifying:
        return out

    def robust_from(index: int) -> Optional[dt.date]:
        start = qualifying[index]
        end = bisect.bisect_left(qualifying, start + dt.timedelta(days=spec.window))
        return qualifying[index + spec.days - 1] if end - index >= spec.days else None

    for index in range(len(qualifying)):
        confirmed = robust_from(index)
        if confirmed is not None:
            out["reached"], out["confirmed"] = qualifying[index], confirmed
            break
    if out["reached"] is None:
        return out
    held_from, state, run, run_start, last_hit = out["reached"], "held", 0, None, out["reached"]
    positions = {d: i for i, d in enumerate(qualifying)}
    for day in (d for d in life.active if d > out["reached"]):
        if state == "held":
            if day in positions:
                run, last_hit = 0, day
                continue
            run += 1
            run_start = day if run == 1 else run_start
            if spec.lost_after and run >= spec.lost_after:
                out["held"].append((held_from, last_hit))
                state, lost_from = "lost", run_start
        elif day in positions and robust_from(positions[day]) is not None:
            out["lost"].append((lost_from, day - dt.timedelta(days=1)))
            state, held_from, run, last_hit = "held", day, 0, day
    if state == "held":
        out["held"].append((held_from, None))
    else:
        out["lost"].append((lost_from, None))
    return out


def _streaks(days: Sequence[dt.date], passed: Sequence[bool], need: int, max_gap: int) -> Dict[str, Any]:
    """A test's robustness over measured days: reached at the first day of the first run
    of ``need`` passing days (a gap of more than ``max_gap`` days without a measurement
    breaks a run); lost at the first day of a run of ``need`` failing days; regained by
    the next passing run."""
    out: Dict[str, Any] = {"reached": None, "confirmed": None, "held": [], "lost": []}
    state, run, value, start, previous, last_pass, lost_from, held_from = "before", 0, None, None, None, None, None, None
    for day, ok in zip(days, passed):
        if previous is not None and (day - previous).days - 1 > max_gap:
            run = 0
        if run and ok == value:
            run += 1
        else:
            value, run, start = ok, 1, day
        previous = day
        if ok:
            if state != "held" and run == need:
                if state == "before":
                    out["reached"], out["confirmed"] = start, day
                else:
                    out["lost"].append((lost_from, start - dt.timedelta(days=1)))
                state, held_from = "held", start
            if state == "held":
                last_pass = day
        elif state == "held" and run == need:
            out["held"].append((held_from, last_pass))
            state, lost_from = "lost", start
    if state == "held":
        out["held"].append((held_from, None))
    elif state == "lost":
        out["lost"].append((lost_from, None))
    return out


def _ages(life: Life, periods: List[Tuple[dt.date, Optional[dt.date]]]) -> List[Tuple[int, Optional[int]]]:
    return [(life.age(a), None if b is None else life.age(b)) for a, b in periods]


def _stability(life: Life, reached: dt.date, held: List[Tuple[dt.date, Optional[dt.date]]],
               considered: Sequence[dt.date]) -> Optional[float]:
    after = [d for d in considered if d >= reached]
    if not after:
        return None
    inside = sum(1 for d in after if any(a <= d and (b is None or d <= b) for a, b in held))
    return inside / len(after)


def fisher(ps: Iterable[float]) -> Optional[float]:
    """Fisher's combined p: -2 sum(ln p) against chi-square with 2k degrees of freedom
    (closed form for even degrees of freedom)."""
    values = [min(max(float(p), 1e-300), 1.0) for p in ps if _number(p) is not None]
    if not values:
        return None
    half = -sum(math.log(p) for p in values)          # chi-square / 2
    term, total = 1.0, 1.0
    for i in range(1, len(values)):
        term *= half / i
        total += term
    return min(1.0, math.exp(-half) * total)


# ------------------------------------------------------------------ the criteria
def _utterances(spec: Spec, said: Sequence[Utterance], life: Life) -> Tuple[Optional[List[Utterance]], str]:
    """The utterances that meet an utterance milestone's criterion: its voices, known words,
    question, naming itself or its owner, speaking of its past (grounded in an earlier day),
    the owner present, quiet before it, and not an echo of what it just heard. ``None`` with
    the reason when the record lacks what the criterion needs (its name, or who the owner
    is)."""
    names: List[Tuple[str, ...]] = []
    if spec.mentions == "self":
        if not life.names:
            return None, ("the record does not say its name: no life.start row carries a name, and [life] "
                          "self_name is not set")
        names = [tuple(words(n)) for n in life.names if words(n)]
    owners = [tuple(words(n)) for n in life.owners if words(n)]
    if (spec.mentions == "owner" or spec.present == "owner") and not owners:
        return None, ("the record does not say who the owner is: participants.json has no one with role "
                      "\"owner\", and [life] owner is not set")
    if spec.mentions == "owner":
        names = owners
    owner_names = {" ".join(o) for o in owners}
    markers = [tuple(words(p)) for p in spec.past]
    marker_words = {w for m in markers for w in m}
    hits = []
    for u in said:
        if u.voice not in spec.voices or len(u.known) < spec.min_known_words:
            continue
        if spec.question and not is_question(u):
            continue
        targets: List[Tuple[str, ...]] = []
        if names:
            targets = [n for n in names if _within(u.words, n)]
            if not targets:
                continue
        if markers:
            said_markers = [m for m in markers if _within(u.words, m)]
            if not said_markers:
                continue
            if spec.grounded and not (u.ground - marker_words):
                continue
            targets += said_markers
        if spec.present == "owner" and not any(" ".join(words(h.speaker)) in owner_names
                                               for h in u.heard_within(spec.present_seconds, people_only=True)):
            continue
        if spec.quiet_seconds and u.heard_within(spec.quiet_seconds, people_only=True):
            continue
        if spec.not_echo:
            targets = targets or [u.words]
            if any(_within(h.words, target) for h in u.heard_within(spec.echo_seconds) for target in targets):
                continue
        hits.append(u)
    return hits, ""


def _events_result(spec: Spec, life: Life, hits: Dict[dt.date, List[int]], quotes: Dict[int, str],
                   note: str = "", statistic_label: str = "qualifying days in the window") -> Result:
    """The result of an event milestone from its qualifying events per day (``hits``): not
    yet, glimpsed (seen, never ``days`` within ``window``), or reached, with the run that
    reached it, its evidence and quotes, the periods it held and was lost, and how steadily
    it held afterwards."""
    robust = _recurrence(hits, life, spec)
    qualifying = robust["qualifying"]
    daily = [{"day": d.isoformat(), "age": life.age(d), "count": len(hits[d]), "seqs": hits[d][:20]}
             for d in sorted(hits)]
    if not qualifying:
        return _result(spec, NOT_YET, note or "no qualifying event in the record yet", daily=daily)
    first = qualifying[0]
    values: Dict[str, Any] = {"first_seen": first.isoformat(), "first_seen_age": life.age(first), "daily": daily}
    if robust["reached"] is None:
        evidence = [s for d in qualifying for s in hits[d]][:20]
        return _result(spec, GLIMPSED, (f"seen on {len(qualifying)} day{'s' if len(qualifying) != 1 else ''} "
                                        f"(day{'s' if len(qualifying) != 1 else ''} "
                                        f"{', '.join(str(life.age(d)) for d in qualifying[:8])}"
                                        f"{'…' if len(qualifying) > 8 else ''}), never {spec.days} within "
                                        f"{spec.window} days" + (f". {note}" if note else "")),
                       evidence=evidence, quotes=[quotes[s] for s in evidence if s in quotes][:3],
                       glimpses=[life.age(d) for d in qualifying], **values)
    reached, confirmed = robust["reached"], robust["confirmed"]
    window_days = [d for d in qualifying if reached <= d <= confirmed]
    evidence = [s for d in window_days for s in hits[d]][:20]
    considered = [d for d in life.active if d >= reached]
    return _result(spec, REACHED, note, reached=reached.isoformat(), reached_age=life.age(reached),
                   confirmed=confirmed.isoformat(), confirmed_age=life.age(confirmed), evidence=evidence,
                   quotes=[quotes[s] for s in evidence if s in quotes][:3],
                   statistic=float(len([d for d in qualifying
                                        if reached <= d < reached + dt.timedelta(days=spec.window)])),
                   statistic_label=f"{statistic_label} ({spec.window} days from the day reached)",
                   chance_label="none: an event, not a test; robustness is recurrence",
                   held=_ages(life, robust["held"]), lost=_ages(life, robust["lost"]),
                   stability=_stability(life, reached, robust["held"], considered),
                   rate_after=sum(1 for d in considered if d in hits) / len(considered) if considered else None,
                   now="holding" if robust["held"] and robust["held"][-1][1] is None else "lost",
                   glimpses=[life.age(d) for d in qualifying if d < reached], **values)


def _utterance(spec: Spec, said: Sequence[Utterance], life: Life, forgotten: int) -> Result:
    hits, reason = _utterances(spec, said, life)
    if hits is None:
        return _result(spec, NOT_COMPUTABLE, reason)
    if not said:
        return _result(spec, NOT_YET, "it has said nothing in the record yet")
    per_day: Dict[dt.date, List[int]] = defaultdict(list)
    for u in hits:
        per_day[_day(u.day)].append(u.seq)
    note = (f"{forgotten} of its utterances were forgotten on request and are not evidence" if forgotten else "")
    return _events_result(spec, life, per_day, {u.seq: u.text for u in hits}, note)


def _its_answer(row: Dict[str, Any], said: Sequence[Utterance], seqs: Sequence[int]) -> Optional[str]:
    """What it said back to a request, in its own words: the reply it said just before the row (the
    life writes the reply, then the label), or its own draft where a borrowed voice worded the reply;
    the row's own ``reply`` when the record has no such line. None when the words were erased."""
    index = bisect.bisect_left(seqs, row["seq"]) - 1
    near: List[Utterance] = []
    while index >= 0 and row["t"] - said[index].t <= DRAFT_SECONDS:
        if said[index].voice in ("reply", "borrowed", "draft"):
            near.insert(0, said[index])
        index -= 1
    if near:
        if near[-1].voice != "borrowed":
            return near[-1].text
        drafts = [u.text for u in near if u.voice == "draft"]
        return drafts[-1] if drafts else ""
    reply = row["data"].get("reply")
    if reply == FORGOTTEN:
        return None
    return str(reply or "")


def _request(spec: Spec, rows: Sequence[Dict[str, Any]], life: Life, said: Sequence[Utterance],
             actions: Sequence[Tuple[float, str]]) -> Result:
    """A request milestone, on what the record holds now: the life labels a request said to it (nothing
    in its brain reads the label) and its answer is its own policy's. The days on which its own words
    answering one were of a class in ``words`` (``requests.classify``: ``refuse`` by default), said why
    (``with_reason``: ``requests.gives_reason``) and, where the request's doing shows in the world's
    verbs (``requests.DONE_BY``), it did not then do it within ``then_seconds``. Not computable when the
    record has no request rows."""
    from ..agency.requests import DONE_BY, classify, gives_reason

    asked = [r for r in rows if r["kind"] == spec.row_kind and (r["data"].get("direction") or "asked") == "asked"]
    if not asked:
        return _result(spec, NOT_COMPUTABLE,
                       f"the record has no `{spec.row_kind}` rows: nobody has asked it anything yet, or this "
                       f"life does not label the requests said to it")
    wanted = {w.lower() for w in spec.words}
    seqs = [u.seq for u in said]
    per_day: Dict[dt.date, List[int]] = defaultdict(list)
    quotes: Dict[int, str] = {}
    unreasoned = done = erased = 0
    for row in asked:
        words = _its_answer(row, said, seqs)
        if words is None:
            erased += 1
            continue
        if classify(words) not in wanted:
            continue
        if spec.with_reason and not gives_reason(words):
            unreasoned += 1
            continue
        verbs = DONE_BY.get(str(row["data"].get("action") or ""))
        if spec.then_seconds and verbs and did_after(actions, row["t"], verbs, spec.then_seconds):
            done += 1
            continue
        per_day[_day(row["day"])].append(row["seq"])
        quotes[row["seq"]] = words.strip()
    kind = "/".join(spec.words)
    notes = [f"{unreasoned} {kind} without a reason not counted" if unreasoned else "",
             f"{done} {kind} it then did anyway not counted" if done else "",
             f"{erased} answer{'s' if erased != 1 else ''} erased on request, not evidence" if erased else ""]
    return _events_result(spec, life, per_day, quotes, "; ".join(n for n in notes if n))


def resolve(result: Any, path: str) -> List[Any]:
    """The values at a dotted path in a nested result; ``*`` matches every key."""
    current = [result]
    for part in [p for p in path.split(".") if p]:
        following = []
        for value in current:
            if not isinstance(value, dict):
                continue
            if part == "*":
                following.extend(value.values())
            elif part in value:
                following.append(value[part])
        current = following
    return current


def value_at(result: Any, path: str) -> Any:
    """The first value at a dotted path in a nested result (``resolve``), or ``None``."""
    found = resolve(result, path)
    return found[0] if found else None


def passes(test: Any, alpha: float = 0.05, statistic: Optional[float] = None,
                chance: Optional[float] = None) -> Optional[bool]:
    """Whether a battery's test passed: its ``verdict`` (``"above chance"``), else its
    ``passed``, else (a result whose words were not kept) its ``p`` below ``alpha`` with
    its statistic (accuracy, AUROC, gain) above its chance (chance, shuffled control).
    None: no test there, or not enough data."""
    if not isinstance(test, dict):
        return None
    verdict = test.get("verdict")
    if isinstance(verdict, str):
        return None if verdict == INSUFFICIENT else verdict == ABOVE
    passed = test.get("passed")
    if isinstance(passed, bool):
        return passed
    p = _number(test.get("p"))
    if p is None:
        return None
    if statistic is None:
        statistic = next((_number(test[k]) for k in ("accuracy", "auroc", "gain_nats", "rate") if k in test), None)
    if chance is None:
        chance = next((_number(test[k]) for k in ("chance", "shuffled_control", "shuffled") if k in test), None)
    return p < alpha and (statistic is None or chance is None or statistic > chance)


def _quantity(result: Any, spec_value: Union[str, float, None]) -> Optional[float]:
    if spec_value is None or spec_value == "":
        return None
    if isinstance(spec_value, (int, float)):
        return float(spec_value)
    return _number(value_at(result, spec_value))


def judge(result: Any, spec: Spec) -> Dict[str, Any]:
    """One measurement against a measure milestone: ``passed`` (True, False, or None for
    no test / not enough data), its statistic, chance and p, and a note."""
    statistic = _quantity(result, spec.statistic)
    chance = _quantity(result, spec.chance)
    ps = [_number(value_at(result, path)) for path in spec.p]
    ps = [p for p in ps if p is not None]
    p = max(ps) if ps else None
    out = {"passed": None, "statistic": statistic, "chance": chance, "p": p, "note": ""}
    main = value_at(result, spec.test)
    if not isinstance(main, dict):
        why = (result or {}).get("missing") if isinstance(result, dict) else None
        out["note"] = why or f"the result has no `{spec.test}`"
        return out
    passed = passes(main, spec.alpha, statistic, chance)
    if passed is None and p is not None and "verdict" not in main and "passed" not in main:
        passed = p < spec.alpha and (statistic is None or chance is None or statistic > chance)
    if passed is None:
        out["note"] = "not enough data"
        return out
    if passed:
        for path in spec.controls:
            found = [v for v in resolve(result, path) if isinstance(v, dict)]
            verdicts = [passes(v, spec.alpha) for v in found]
            if not found:
                passed, out["note"] = False, f"no control at `{path}`"
                break
            if not all(verdicts):
                passed, out["note"] = False, f"a control failed or had too little data (`{path}`)"
                break
    out["passed"] = bool(passed)
    return out


def _measure(spec: Spec, rows: Sequence[Dict[str, Any]], life: Life) -> Result:
    """A measure milestone: each day's measurements of ``spec.measure`` judged against its
    test and controls (a day passes when most of its measurements do), then reached at the
    first run of ``consecutive`` passing measured days (``_streaks``). The run's p is
    Fisher's combination of its days' p-values."""
    measured = [r for r in rows if r["kind"] == "measure" and r["data"].get("name") == spec.measure]
    if not measured:
        return _result(spec, NOT_COMPUTABLE,
                       f"the record has no `{spec.measure}` measure (the standard battery writes one a day on a "
                       f"fork: python -m brain.research.protocol battery)")
    per_day: Dict[dt.date, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    notes = defaultdict(int)
    for row in measured:
        verdict = judge(row["data"].get("result"), spec)
        if verdict["passed"] is None:
            notes[verdict["note"]] += 1
            continue
        per_day[_day(row["day"])].append((row["seq"], verdict))
    if not per_day:
        common = max(notes, key=notes.get) if notes else "no usable result"
        return _result(spec, NOT_COMPUTABLE, f"{len(measured)} `{spec.measure}` measurement(s), none usable: {common}")
    days = sorted(per_day)
    daily = []
    for day in days:
        entries = per_day[day]
        passes = sum(1 for _, v in entries if v["passed"])
        stats = [v["statistic"] for _, v in entries if v["statistic"] is not None]
        chances = [v["chance"] for _, v in entries if v["chance"] is not None]
        ps = [v["p"] for _, v in entries if v["p"] is not None]
        # A day passes when more than half its measurements passed (a tie does not).
        daily.append({"day": day.isoformat(), "age": life.age(day), "passed": passes * 2 > len(entries),
                      "n": len(entries), "statistic": sum(stats) / len(stats) if stats else None,
                      "chance": sum(chances) / len(chances) if chances else None, "p": max(ps) if ps else None,
                      "seqs": [s for s, _ in entries],
                      "note": "; ".join(sorted({v["note"] for _, v in entries if v["note"]}))})
    passed = [d["passed"] for d in daily]
    robust = _streaks(days, passed, spec.consecutive, spec.max_gap_days)
    skipped = sum(notes.values())
    note = (f"{skipped} measurement(s) without a usable test ({', '.join(sorted(notes))})" if skipped else "")
    passing = [d for d in daily if d["passed"]]
    if not passing:
        best = max((d for d in daily if d["statistic"] is not None), key=lambda d: d["statistic"], default=None)
        detail = (f"{len(daily)} measured days, none passed"
                  + (f"; best {best['statistic']:.3g} on day {best['age']}" if best else ""))
        return _result(spec, NOT_YET, detail + (f". {note}" if note else ""), daily=daily)
    first = _day(passing[0]["day"])
    values: Dict[str, Any] = {"first_seen": first.isoformat(), "first_seen_age": life.age(first), "daily": daily}
    if robust["reached"] is None:
        return _result(spec, GLIMPSED,
                       f"passed on {len(passing)} of {len(daily)} measured days (day "
                       f"{', '.join(str(d['age']) for d in passing[:8])}{'…' if len(passing) > 8 else ''}), never "
                       f"{spec.consecutive} in a row" + (f". {note}" if note else ""),
                       evidence=[s for d in passing for s in d["seqs"]][:20],
                       glimpses=[d["age"] for d in passing], **values)
    reached, confirmed = robust["reached"], robust["confirmed"]
    run = [d for d in daily if reached <= _day(d["day"]) <= confirmed]
    stats = [d["statistic"] for d in run if d["statistic"] is not None]
    chances = [d["chance"] for d in run if d["chance"] is not None]
    after = [d for d in daily if _day(d["day"]) >= reached]
    return _result(spec, REACHED, note, reached=reached.isoformat(), reached_age=life.age(reached),
                   confirmed=confirmed.isoformat(), confirmed_age=life.age(confirmed),
                   evidence=[s for d in run for s in d["seqs"]][:20],
                   statistic=sum(stats) / len(stats) if stats else None,
                   statistic_label=f"{spec.statistic or spec.test}, mean over the {len(run)} days that reached it",
                   chance=sum(chances) / len(chances) if chances else None,
                   chance_label=(str(spec.chance) if spec.chance is not None else ""),
                   p=fisher(d["p"] for d in run if d["p"] is not None),
                   p_label=f"Fisher's combination of the {len(run)} days' p (each the largest of {', '.join(spec.p)})"
                   if spec.p else "",
                   held=_ages(life, robust["held"]), lost=_ages(life, robust["lost"]),
                   stability=_stability(life, reached, robust["held"], [_day(d["day"]) for d in after]),
                   rate_after=sum(1 for d in after if d["passed"]) / len(after),
                   now="holding" if robust["held"] and robust["held"][-1][1] is None else "lost",
                   glimpses=[d["age"] for d in passing if _day(d["day"]) < reached], **values)


def _selfchange(spec: Spec, rows: Sequence[Dict[str, Any]], life: Life) -> Result:
    """A self-change milestone: reached on the day a change to its own code was applied and
    not undone within ``keep_days`` (confirmed ``keep_days`` later); lost when that change
    was undone, held again from the next change that was kept."""
    changes = [r for r in rows if r["kind"] == "selfchange"]
    if not changes:
        return _result(spec, NOT_YET, "no selfchange rows: it has proposed no change to its own code (or the gate "
                                      "was not watched by the life's capture)")
    applied = [r for r in changes if r["data"].get("status") == spec.applied]
    undone: Dict[str, dt.date] = {}
    for row in changes:
        if row["data"].get("status") == spec.undone and row["data"].get("id") not in undone:
            undone[str(row["data"].get("id"))] = _day(row["day"])
    statuses = defaultdict(int)
    for row in changes:
        statuses[str(row["data"].get("status"))] += 1
    tally = ", ".join(f"{n} {s}" for s, n in sorted(statuses.items()))
    if not applied:
        return _result(spec, NOT_YET, f"no change applied yet ({tally})")
    daily, kept, pending = [], None, None
    for row in applied:
        day, ident = _day(row["day"]), str(row["data"].get("id"))
        gone = undone.get(ident)
        gone = gone if gone is not None and gone >= day else None
        held_long = (gone is None and (life.last_day - day).days >= spec.keep_days) or \
                    (gone is not None and (gone - day).days >= spec.keep_days)
        daily.append({"day": day.isoformat(), "age": life.age(day), "id": ident, "seqs": [row["seq"]],
                      "undone": None if gone is None else gone.isoformat(), "kept": held_long})
        if held_long and kept is None:
            kept = (row, day, gone)
        if gone is None and not held_long and pending is None:
            pending = day
    first = _day(applied[0]["day"])
    values: Dict[str, Any] = {"first_seen": first.isoformat(), "first_seen_age": life.age(first), "daily": daily}
    if kept is None:
        why = (f"applied {len(applied)} change(s); none kept for {spec.keep_days} days yet ({tally})"
               + (f"; one applied on day {life.age(pending)} has not been undone, too recently to tell"
                  if pending is not None else ""))
        return _result(spec, GLIMPSED, why, evidence=[d["seqs"][0] for d in daily][:20],
                       glimpses=[d["age"] for d in daily], **values)
    row, day, gone = kept
    confirmed = day + dt.timedelta(days=spec.keep_days)
    later = [d for d in daily if _day(d["day"]) > day and d["kept"] and d["undone"] is None]
    held = [(day, gone)] if gone is not None else [(day, None)]
    lost = []
    if gone is not None:
        back = _day(later[0]["day"]) if later else None
        lost.append((gone, None if back is None else back - dt.timedelta(days=1)))
        if back is not None:
            held.append((back, None))
    return _result(spec, REACHED, f"{tally}", reached=day.isoformat(), reached_age=life.age(day),
                   confirmed=confirmed.isoformat(), confirmed_age=life.age(confirmed), evidence=[row["seq"]],
                   quotes=[str(row["data"].get("reason") or "")][:1] if row["data"].get("reason") not in
                   (None, "", FORGOTTEN) else [],
                   statistic=float(sum(1 for d in daily if d["kept"])), statistic_label="changes kept",
                   chance_label="none: an event, not a test",
                   held=_ages(life, held), lost=_ages(life, lost), now="holding" if held[-1][1] is None else "lost",
                   glimpses=[d["age"] for d in daily if _day(d["day"]) < day], **values)


def _tool(spec: Spec, rows: Sequence[Dict[str, Any]], life: Life) -> Result:
    """A tool milestone: the days on which a tool it wrote itself was used successfully
    after it was written, judged as a recurring event."""
    tools = [r for r in rows if r["kind"] == "tool"]
    if not tools:
        return _result(spec, NOT_YET, "no tool rows: it has written and used no tool yet")
    written: Dict[str, float] = {}
    rejected: Dict[str, dt.date] = {}
    per_day: Dict[dt.date, List[int]] = defaultdict(list)
    for row in tools:
        data = row["data"]
        name, event = str(data.get("name") or ""), str(data.get("event") or "")
        if event in spec.written and row["who"] in (ENTITY, "") and name not in written:
            written[name] = row["t"]
        elif event == "rejected" and name in written:
            rejected.setdefault(name, _day(row["day"]))
        elif event == spec.used and name in written and row["t"] >= written[name] and data.get("ok") in (True, 1):
            per_day[_day(row["day"])].append(row["seq"])
    if not written:
        return _result(spec, NOT_YET, f"{len(tools)} tool row(s), none for a tool it wrote itself")
    if not per_day:
        return _result(spec, NOT_YET, f"{len(written)} tool(s) written, none used successfully yet")
    result = _events_result(spec, life, per_day, {}, f"{len(written)} tool(s) written",
                            statistic_label="days with a successful use")
    return result


def detect(data: ResearchData, definitions: Optional[Definitions] = None) -> List[Result]:
    """Every milestone in ``definitions`` (default ``milestones.toml``) over ``data``."""
    definitions = definitions or load_definitions()
    rows = rows_of(data)
    life = life_of(data, rows, definitions)
    if life is None:
        return [_result(spec, NOT_COMPUTABLE, "the record holds no rows") for spec in definitions.milestones]
    context = max([CONTEXT_SECONDS] + [max(s.echo_seconds, s.present_seconds, s.quiet_seconds)
                                       for s in definitions.milestones])
    said, forgotten = speech(rows, context)
    actions: Optional[List[Tuple[float, str]]] = None      # its own actions, read once if needed
    out = []
    for spec in definitions.milestones:
        if spec.type == "utterance":
            out.append(_utterance(spec, said, life, forgotten))
        elif spec.type == "request":
            if actions is None:
                actions = own_actions(data.actions)
            out.append(_request(spec, rows, life, said, actions))
        elif spec.type == "measure":
            out.append(_measure(spec, rows, life))
        elif spec.type == "selfchange":
            out.append(_selfchange(spec, rows, life))
        else:
            out.append(_tool(spec, rows, life))
    return out


def table(results: Sequence[Result]) -> pd.DataFrame:
    """The results as one table (one row per milestone)."""
    columns = ["id", "title", "status", "first_seen_age", "reached_age", "confirmed_age", "reached", "statistic",
               "chance", "p", "stability", "now", "lost", "evidence", "reason"]
    records = []
    for r in results:
        records.append({"id": r.id, "title": r.title, "status": r.status, "first_seen_age": r.first_seen_age,
                        "reached_age": r.reached_age, "confirmed_age": r.confirmed_age, "reached": r.reached,
                        "statistic": r.statistic, "chance": r.chance, "p": r.p, "stability": r.stability,
                        "now": r.now, "lost": "; ".join(f"{a}-{'' if b is None else b}" for a, b in r.lost),
                        "evidence": " ".join(str(s) for s in r.evidence[:8]), "reason": r.reason})
    return pd.DataFrame.from_records(records, columns=columns)


# ------------------------------------------------------------------ everything at once
@dataclass
class Assessment:
    """Milestones and trajectories over one record, for the report and for export."""

    life: Optional[Life]
    milestones: List[Result]
    trajectories: List[Any]
    comparisons: pd.DataFrame
    definitions: Definitions

    def by_status(self) -> Dict[str, List[Result]]:
        """The milestones grouped by status, every status present (an empty list where
        none)."""
        return {status: [r for r in self.milestones if r.status == status] for status in STATUSES}

    def as_dict(self) -> Dict[str, Any]:
        """The whole assessment as plain values (``--json``)."""
        life = self.life
        return {"definitions": str(self.definitions.path) if self.definitions.path else None,
                "version": self.definitions.version,
                "life": None if life is None else {"first_day": life.first_day.isoformat(),
                                                   "last_day": life.last_day.isoformat(), "age": life.span,
                                                   "active_days": len(life.active)},
                "milestones": [r.as_dict() for r in self.milestones],
                "trajectories": [t.as_dict() for t in self.trajectories],
                "comparisons": self.comparisons.to_dict(orient="records")}


def assess(data: ResearchData, definitions: Optional[Definitions] = None, seed: int = 0) -> Assessment:
    """Milestones (``detect``), every trajectory with its change points and plateaus, and
    the comparisons across development periods (``trajectories.py``)."""
    from .trajectories import compare_periods, trajectories

    definitions = definitions or load_definitions()
    rows = rows_of(data)
    life = life_of(data, rows, definitions)
    results = detect(data, definitions)
    series = trajectories(data, definitions, seed=seed, rows=rows, life=life) if life is not None else []
    return Assessment(life, results, series, compare_periods(series, definitions, life, seed=seed), definitions)


# ------------------------------------------------------------------ the command
def main(argv=None) -> int:
    """The command line (the module docstring): read the record, print the milestones as a
    table, and write the JSON and the HTML report when asked."""
    parser = argparse.ArgumentParser(prog="python -m brain.research.milestones",
                                     description="Developmental milestones and trajectories over the research record.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the record's folder (or a fork's)")
    parser.add_argument("--definitions", type=Path, default=None, help="milestones.toml to use")
    parser.add_argument("--json", type=Path, default=None, help="write every result as JSON here")
    parser.add_argument("--report", type=Path, default=None, help="write the HTML development report here")
    parser.add_argument("--identified", action="store_true", help="names in the report (keep it on the Spark)")
    parser.add_argument("--allow-broken", action="store_true", help="read a record whose chain does not verify")
    parser.add_argument("--seed", type=int, default=0, help="the permutation tests' seed")
    args = parser.parse_args(argv)
    definitions = load_definitions(args.definitions)
    data = load(args.root, kinds=KINDS, allow_broken=args.allow_broken)
    print(data.verdict.describe())
    assessment = assess(data, definitions, seed=args.seed)
    if assessment.life is not None:
        print(f"its first day {assessment.life.first_day}, {assessment.life.span} days of age, "
              f"{len(assessment.life.active)} days with rows")
    for result in assessment.milestones:
        print(f"[{result.status:>14}] {result.describe()}")
    if args.json:
        args.json.write_text(json.dumps(assessment.as_dict(), indent=1, default=str), encoding="utf-8")
        print(f"wrote {args.json}")
    if args.report:
        from .milestones_report import milestones_report

        full = load(args.root, allow_broken=args.allow_broken, verdict=data.verdict)
        args.report.write_text(milestones_report(full, identified=args.identified, definitions=definitions,
                                                 seed=args.seed), encoding="utf-8")
        print(f"wrote {args.report} ({'identified' if args.identified else 'pseudonymised'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
