"""Analysing the research record: tables, derived measures, comparisons.

The record (``brain/research/record.py``) is one hash-chained log. This module reads it
into pandas tables, after checking the chain, and derives the measures researchers ask
for most. It only reads: it never takes the writer's lock and never changes a file, so it
can run while the life is writing. ``docs/research/analysis.md`` is the walk-through.

    from brain.research import analysis as an
    data = an.load("research", session="s-20270105-140200-a1b2")
    print(data.verdict.describe())      # the chain was walked before anything was read
    data.utterances                     # heard and said
    data.subset(min_confidence=0.5)     # without speech the recogniser was unsure of
    an.latency(data)                    # heard from a person -> its next words to them
    an.marker_locked(data, ["valence"]) # state around each marker, averaged

**Verification comes first.** ``load`` checks the whole chain (``record.verify``, the
routine way: closed days the anchored verified prefix vouches for are confirmed by their
digest, the rest walked row by row; ``verified.py``) and refuses a record that does not
verify (``BrokenRecord``) unless asked with ``allow_broken=True``; then every row after the
break carries ``verified=False``. A last line the life is still writing is not a break
(``check``).

**Tables** (one row per record row unless said otherwise; every table has ``seq``,
``t`` (Unix seconds, UTC), ``datetime`` (UTC), ``day``, ``sessions`` (the open
sessions' ids joined by ``;``) and ``verified``): ``events`` (every row, flat data
fields as ``data.<key>`` columns, others as JSON), ``utterances`` (heard and said),
``actions``, ``states`` (flattened: ``needs.*``, ``interoception.*``, ``policy.*``,
``regions.*``, ``compass.*``, ``valence``, ``arousal`` ...), ``markers``, ``measures`` (``result.*``
flattened, with the code commit and checkpoint fingerprint in effect), ``sessions``
(one row per session, from the chain's ``session.begin``/``session.end`` rows, and
the session files only where the chain says nothing; ``ended_by`` says ``night``,
``timeout`` or ``welfare`` for a session no person ended), ``nights``, ``welfare``,
``scenarios`` and ``provenance``. Every field the record's contract lists is optional
and unknown fields are kept, so a column may be missing or empty: the measures below
check before they use one.

**Heard lines say where they came from.** A heard row may carry ``source`` (``typed``,
``speech``, ``household``, ``world``) and, for speech, ``confidence`` (how sure the ASR
host was, 0..1). ``load`` and ``subset`` take ``sources`` (keep only heard lines from
these) and ``min_confidence`` (drop speech recognised below it); a row without the
fields (an old row) has source ``""`` and no confidence, and is never dropped for its
confidence.

**Nothing here claims more than its numbers.** ``compare`` gives a difference, two
effect sizes and a permutation p-value, with the caveat that samples from one session
are not independent; the reports print that caveat beside the numbers.
"""

from __future__ import annotations

import bisect
import datetime as dt
import json
import math
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .capture import ENDED_BY
from .record import (DEFAULT_ROOT, FORGOTTEN, Verdict, day_files, list_sessions, utc_day,
                     verify)

PathLike = Union[str, Path]
When = Union[None, float, int, str, dt.datetime, pd.Timestamp]

#: Who the entity is in ``who`` and ``speaker``.
ENTITY = "entity"
#: The tables ``load`` builds, in the order exports list them.
TABLES = ("events", "utterances", "actions", "states", "markers", "measures", "sessions",
          "nights", "welfare", "scenarios", "provenance")
#: The state columns every ``states`` table has (empty when the life wrote none).
AFFECT = ("valence", "arousal", "confidence", "disturbance")
_BASE = ("seq", "t", "datetime", "day", "sessions", "verified")


class BrokenRecord(RuntimeError):
    """The chain does not verify, and the caller did not ask to read it anyway."""

    def __init__(self, root: PathLike, verdict: Verdict):
        super().__init__(
            f"the research record at {root} does not verify: {verdict.describe()}. Nothing was "
            "read. load(..., allow_broken=True) reads it anyway, with every row from the break on "
            "marked verified=False.")
        self.verdict = verdict


# ------------------------------------------------------------------ the chain
def check(root: PathLike = DEFAULT_ROOT, anchor: Optional[str] = None, full: bool = False,
          cache=None) -> Verdict:
    """``record.verify`` as for a record being written: a last line the life is still
    writing (the newest day file's final line, not yet ended by a newline) is not a
    break; the verdict covers the rows before it, as ``record.rows`` reads them. Closed
    days the anchored verified prefix vouches for are confirmed by their digest
    (``incremental``); ``full``: every row is walked. ``cache``: those digests kept
    between checks, by each file's identity (``verified.DigestCache``)."""
    return verify(root, anchor=anchor, live=True, incremental=not full, cache=cache)


def head(root: PathLike = DEFAULT_ROOT) -> Dict[str, Any]:
    """``head.json``: the last synced row's seq and hash, as the writer left it."""
    path = Path(root) / "head.json"
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


# ------------------------------------------------------------------ the registry
def read_registry(root: PathLike = DEFAULT_ROOT, path: Optional[PathLike] = None) -> Dict[str, Dict[str, Any]]:
    """The participants registry (``participants.json``, contract section 2) as
    ``{name: entry}``; empty when there is none. A fork's record
    (``experiments/<id>/research``) uses the main record's registry when it has none of
    its own."""
    candidates = [Path(path)] if path is not None else [Path(root) / "participants.json"]
    root = Path(root)
    if path is None and len(root.parts) >= 3 and root.parts[-3] == "experiments":
        candidates.append(root.parents[2] / "participants.json")      # kept in the record's experiments/
        candidates.append(root.parents[2] / DEFAULT_ROOT / "participants.json")
    for candidate in candidates:
        try:
            people = json.loads(candidate.read_text()).get("people") or {}
        except (OSError, json.JSONDecodeError, AttributeError):
            continue
        return {str(name): dict(entry or {}) for name, entry in people.items()}
    return {}


# ------------------------------------------------------------------ loading
@dataclass
class ResearchData:
    """What ``load`` read: the verdict, the filters, and one DataFrame per table."""

    root: Path
    verdict: Verdict
    head: Dict[str, Any]
    filters: Dict[str, Any]
    events: pd.DataFrame
    utterances: pd.DataFrame
    actions: pd.DataFrame
    states: pd.DataFrame
    markers: pd.DataFrame
    measures: pd.DataFrame
    sessions: pd.DataFrame
    nights: pd.DataFrame
    welfare: pd.DataFrame
    scenarios: pd.DataFrame
    provenance: pd.DataFrame
    registry: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    skipped: int = 0                       # unreadable lines skipped (a broken record only)
    pseudonymised: bool = False
    unregistered: int = 0                  # people a pseudonymised copy named U01.. (not in the registry)

    def tables(self) -> Dict[str, pd.DataFrame]:
        """Every table by its name (``TABLES``)."""
        return {name: getattr(self, name) for name in TABLES}

    def time_range(self) -> Tuple[Optional[float], Optional[float]]:
        """The times of the first and last rows read (Unix seconds), or ``(None, None)``
        with no rows."""
        if self.events.empty:
            return None, None
        return float(self.events["t"].min()), float(self.events["t"].max())

    def subset(self, session: Union[None, str, Sequence[str]] = None, start: When = None,
               end: When = None, sources: Optional[Sequence[str]] = None,
               min_confidence: Optional[float] = None) -> "ResearchData":
        """The same data restricted to some sessions and/or a time window ``[start, end)``,
        and to the heard lines ``heard_kept`` keeps (``sources``, ``min_confidence``)."""
        ids = _ids(session)
        lo, hi = _seconds(start), _seconds(end)
        sources = _sources(sources)
        changes: Dict[str, pd.DataFrame] = {}
        for name in TABLES:
            frame = getattr(self, name)
            if name == "provenance" or frame.empty:
                continue
            keep = pd.Series(True, index=frame.index)
            if name in ("utterances", "events"):
                keep &= heard_kept(frame, sources, min_confidence)
            if name == "sessions":
                if ids:
                    keep &= frame["id"].isin(ids)
                if lo is not None:
                    keep &= frame["ended"].fillna(math.inf) >= lo
                if hi is not None:
                    keep &= frame["started"] < hi
            else:
                if ids:
                    keep &= in_sessions(frame, ids)
                if lo is not None:
                    keep &= frame["t"] >= lo
                if hi is not None:
                    keep &= frame["t"] < hi
            changes[name] = frame[keep].reset_index(drop=True)
        filters = dict(self.filters)
        if ids:
            filters["session"] = ids
        if lo is not None:
            filters["start"] = lo
        if hi is not None:
            filters["end"] = hi
        if sources is not None:
            filters["sources"] = sources
        if min_confidence is not None:
            filters["min_confidence"] = float(min_confidence)
        return replace(self, filters=filters, **changes)

    def people(self) -> List[str]:
        """Everyone the data names as a person: speakers (not films), whom it spoke to,
        who marked or noted, session participants, and the registry."""
        names = set(self.registry)
        utter = self.utterances
        if not utter.empty:
            names.update(utter.loc[(utter["kind"] == "heard") & ~utter["media"], "speaker"].dropna())
            names.update(utter.loc[utter["kind"] == "said", "to"].dropna())
        events = self.events
        if not events.empty:
            names.update(events.loc[events["kind"].isin(("note", "marker", "session.begin", "session.end",
                                                          "heard")), "who"].dropna())
        if not self.sessions.empty:
            for value in self.sessions["participant_names"].dropna():
                names.update(n for n in str(value).split(";"))
        return sorted(n for n in names if _a_person(n))

    def describe(self) -> str:
        """What was read, in one line: the record, its verdict, the time span, and each
        table's size."""
        first, last = self.time_range()
        span = "no rows" if first is None else f"{_iso(first)} .. {_iso(last)}"
        counts = ", ".join(f"{name} {len(getattr(self, name))}" for name in TABLES if name != "provenance")
        return f"{self.root}: {self.verdict.describe()}; {span}; {counts}"


def load(root: PathLike = DEFAULT_ROOT, session: Union[None, str, Sequence[str]] = None,
         start: When = None, end: When = None, kinds: Optional[Sequence[str]] = None,
         allow_broken: bool = False, anchor: Optional[str] = None,
         verdict: Optional[Verdict] = None, registry: Optional[PathLike] = None,
         sources: Optional[Sequence[str]] = None, min_confidence: Optional[float] = None) -> ResearchData:
    """Read a record (``research/`` or a fork's ``experiments/<id>/research/``) into
    tables, after walking its chain.

    ``session``: one id or several (rows written while any was open); ``start``/``end``:
    a window ``[start, end)`` in Unix seconds, ISO text or datetimes (UTC unless they
    say otherwise); ``kinds``: only these row kinds in ``events`` and the tables built
    from them. ``sources``/``min_confidence``: only the heard lines ``heard_kept`` keeps.
    ``anchor``: a head hash copied earlier, which the chain must still pass
    through. ``verdict``: a verdict already taken (``check``) for this root, to skip the
    walk. A record that does not verify raises ``BrokenRecord`` unless ``allow_broken``.
    """
    root = Path(root)
    if verdict is None:
        verdict = check(root, anchor=anchor)
    if not verdict.ok and not allow_broken:
        raise BrokenRecord(root, verdict)
    ids = _ids(session)
    lo, hi = _seconds(start), _seconds(end)
    infos = {info["id"]: info for info in list_sessions(root) if info.get("id")}
    from_day, until_seq, began = None, None, lo
    if ids and all(sid in infos for sid in ids):           # read only the days the sessions span
        # From the day the first began to the last one's end row, by seq: by time, a clock
        # stepped back while one was open would leave its rows outside its own times.
        first = min(float(infos[sid].get("started") or 0) for sid in ids)
        from_day, began = utc_day(first), (first if lo is None else max(lo, first))
        lasts = [infos[sid].get("last_seq") for sid in ids]
        until_seq = None if not all(isinstance(s, int) for s in lasts) else max(lasts)
    rows, session_rows, skipped = _read(root, lo, hi, kinds, ids, verdict, allow_broken,
                                        from_day=from_day, until_seq=until_seq)
    provenance_rows = [r for r in rows if isinstance((r.get("data") or {}).get("provenance"), dict)]
    first_t = rows[0]["t"] if rows else began
    earlier = _provenance_before(root, first_t, rows[0]["seq"] if rows else None) if first_t is not None else None
    if earlier is not None:
        provenance_rows.insert(0, earlier)
    events = _events(rows)
    provenance_table = _provenance(provenance_rows)
    wanted_sessions = ids or _sessions_in_window(infos, session_rows, lo, hi)
    data = ResearchData(
        root=root, verdict=verdict, head=head(root),
        filters={k: v for k, v in (("session", ids), ("start", lo), ("end", hi),
                                   ("kinds", list(kinds) if kinds else None)) if v},
        events=events,
        utterances=_utterances(rows), actions=_actions(rows), states=_states(rows),
        markers=_simple(rows, "marker", ("who", "label", "note")),
        measures=_measures(rows, provenance_table),
        sessions=_sessions(root, wanted_sessions, infos, session_rows, events, verdict),
        nights=_nights(rows, provenance_table),
        welfare=_simple(rows, "welfare", ("who", "channel", "value", "rule", "action")),
        scenarios=_simple(rows, "scenario", ("who", "name", "args", "live")),
        provenance=provenance_table,
        registry=read_registry(root, registry), skipped=skipped)
    if sources is None and min_confidence is None:
        return data
    return data.subset(sources=sources, min_confidence=min_confidence)


def _sources(sources: Union[None, str, Sequence[str]]) -> Optional[List[str]]:
    if sources is None:
        return None
    return [sources] if isinstance(sources, str) else [str(s) for s in sources]


def heard_kept(frame: pd.DataFrame, sources: Union[None, str, Sequence[str]] = None,
               min_confidence: Optional[float] = None) -> pd.Series:
    """Which rows of ``utterances`` or ``events`` to keep: every row that is not a heard
    line, and the heard lines whose ``source`` is among ``sources`` (when given; ``""``
    stands for a row that names none) and that are not speech recognised with a
    ``confidence`` below ``min_confidence`` (when given). A line without a confidence
    (typed, an old row, an ASR host that gave none) is never dropped for its confidence:
    nothing says it was unsure."""
    keep = pd.Series(True, index=frame.index)
    sources = _sources(sources)
    if frame.empty or (sources is None and min_confidence is None) or "kind" not in frame:
        return keep
    prefix = "" if "speaker" in frame else "data."            # utterances, or events
    heard = frame["kind"] == "heard"
    source = (frame[prefix + "source"].fillna("").astype(str) if prefix + "source" in frame
              else pd.Series("", index=frame.index))
    if sources is not None:
        keep &= ~heard | source.isin(sources)
    if min_confidence is not None and prefix + "confidence" in frame:
        confidence = pd.to_numeric(frame[prefix + "confidence"], errors="coerce")
        keep &= ~(heard & (source == "speech") & (confidence < float(min_confidence)))
    return keep


def _ids(session: Union[None, str, Sequence[str]]) -> List[str]:
    if session is None:
        return []
    if isinstance(session, str):
        return [session]
    return [str(s) for s in session]


def _seconds(value: When) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    return stamp.timestamp()


def utc(seconds: pd.Series) -> pd.Series:
    """Unix seconds as UTC datetimes, to the millisecond (the float's last digits are
    noise, not time)."""
    millis = (pd.to_numeric(seconds, errors="coerce").astype(float) * 1000).round()
    return pd.to_datetime(millis, unit="ms", utc=True)


def _iso(t: Optional[float]) -> str:
    if t is None or (isinstance(t, float) and math.isnan(t)):
        return ""
    return dt.datetime.fromtimestamp(float(t), dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _a_person(name: Any) -> bool:
    return isinstance(name, str) and name.strip() not in ("", ENTITY, FORGOTTEN, "system")


def _in_session(row: Dict[str, Any], ids: Sequence[str]) -> bool:
    value = row.get("session")
    if isinstance(value, list):
        return any(sid in value for sid in ids)
    return value in ids


def in_sessions(frame: pd.DataFrame, ids: Union[str, Sequence[str]]) -> pd.Series:
    """Which rows of a table were written while any of these sessions was open."""
    ids = set(_ids(ids))
    if frame.empty or "sessions" not in frame:
        return pd.Series(False, index=frame.index)
    return frame["sessions"].fillna("").astype(str).map(lambda v: bool(ids & set(v.split(";"))))


def _read(root: Path, lo: Optional[float], hi: Optional[float], kinds: Optional[Sequence[str]],
          ids: Sequence[str], verdict: Verdict, tolerant: bool, from_day: Optional[str] = None,
          until_seq: Optional[int] = None):
    """Rows in chain order within the filters, each with ``_verified`` (it lies before
    the verdict's break: verify walks the same lines in the same order). Also the
    ``session.begin``/``end`` rows whatever ``kinds`` says, for the sessions table.
    ``from_day``: day files before it are not read; ``until_seq``: nothing after that row
    is (the sessions asked for, found by seq rather than by time)."""
    wanted = set(kinds) if kinds else None
    first = utc_day(lo) if lo is not None else None
    if from_day is not None:
        first = max(first or from_day, from_day)
    last = utc_day(hi) if hi is not None else None
    anchored = verdict.ok or not verdict.problem.startswith("the anchor")
    good = verdict.rows if anchored else 0
    position, out, sessions, skipped = 0, [], [], 0
    for path in day_files(root):
        if last and path.stem > last:
            break
        if first and path.stem < first:
            with path.open("r", encoding="utf-8") as handle:
                position += sum(1 for _ in handle)
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.endswith("\n"):
                    break                                   # being written: not committed yet
                here, position = position, position + 1
                try:
                    row = json.loads(line)
                    t = float(row["t"])
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    if not tolerant:
                        raise
                    skipped += 1
                    continue
                if until_seq is not None and isinstance(row.get("seq"), int) and row["seq"] > until_seq:
                    return out, sessions, skipped
                if (lo is not None and t < lo) or (hi is not None and t >= hi):
                    continue
                if ids and not _in_session(row, ids):
                    continue
                row["_verified"] = here < good
                if row.get("kind") in ("session.begin", "session.end"):
                    sessions.append(row)
                if wanted and row.get("kind") not in wanted:
                    continue
                out.append(row)
    return out, sessions, skipped


def _provenance_before(root: Path, t: float, seq: Optional[int]) -> Optional[Dict[str, Any]]:
    """The last row before ``t`` that says what produced the rows (``record.open``,
    ``life.start``, a night): the provenance in effect when a window starts."""
    for path in reversed(day_files(root)):
        if path.stem > utc_day(t):
            continue
        found = None
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if '"provenance"' not in line or not line.endswith("\n"):
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("t", math.inf) > t or (seq is not None and row.get("seq", -1) >= seq):
                    continue
                if isinstance((row.get("data") or {}).get("provenance"), dict):
                    found = row
        if found is not None:
            found["_verified"] = None
            return found
    return None


# ------------------------------------------------------------------ tables
def _flat(prefix: str, value: Any, out: Dict[str, Any], depth: int) -> None:
    """Nested dicts as dotted columns down to ``depth`` levels; lists and deeper dicts
    as JSON text (a column holds one value)."""
    if isinstance(value, dict) and depth > 0:
        if not value and prefix:
            out[prefix] = "{}"
        for key, inner in value.items():
            _flat(f"{prefix}.{key}" if prefix else str(key), inner, out, depth - 1)
    elif isinstance(value, (dict, list)):
        out[prefix] = json.dumps(value, ensure_ascii=False, sort_keys=True)
    else:
        out[prefix] = value


def _sessions_text(row: Dict[str, Any]) -> str:
    value = row.get("session")
    if value is None:
        return ""
    return ";".join(value) if isinstance(value, list) else str(value)


def _base(row: Dict[str, Any]) -> Dict[str, Any]:
    return {"seq": row.get("seq"), "t": row.get("t"), "day": row.get("day"),
            "sessions": _sessions_text(row), "verified": row.get("_verified")}


def _frame(records: List[Dict[str, Any]], columns: Sequence[str] = ()) -> pd.DataFrame:
    """A table with the base columns first, then ``columns``, then whatever else came,
    and a UTC ``datetime`` after ``t``."""
    frame = pd.DataFrame.from_records(records) if records else pd.DataFrame()
    for column in list(_BASE) + list(columns):
        if column not in frame and column != "datetime":
            frame[column] = pd.Series(dtype=object if column not in ("t",) else float)
    frame["datetime"] = utc(frame["t"])
    front = [c for c in list(_BASE) + list(columns) if c in frame]
    rest = sorted(c for c in frame.columns if c not in front)
    frame = frame[front + rest]
    if "seq" in frame and len(frame):
        frame["seq"] = frame["seq"].astype("int64")
    return frame.reset_index(drop=True)


def _events(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """The ``events`` table: one row per record row, with its kind, who, tick, the personal
    fields erased from it, and each data field as a ``data.<key>`` column (nested values as
    JSON)."""
    records = []
    for row in rows:
        record = _base(row)
        record.update(kind=row.get("kind"), who=row.get("who"), tick=row.get("tick"),
                      forgotten=";".join(sorted((row.get("erased") or {}).keys())))
        for key, value in (row.get("data") or {}).items():
            record[f"data.{key}"] = (json.dumps(value, ensure_ascii=False, sort_keys=True)
                                     if isinstance(value, (dict, list)) else value)
        records.append(record)
    frame = _frame(records, ("kind", "who", "tick", "forgotten"))
    if len(frame):
        frame["tick"] = pd.to_numeric(frame["tick"], errors="coerce").astype("Int64")
    return frame


def _utterances(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """The ``utterances`` table: what it heard (speaker, to whom, from a film or not) and
    what it said (to whom, and as what: speech, reply, draft, thought), one row each, other
    data fields as columns."""
    records = []
    for row in rows:
        kind = row.get("kind")
        if kind not in ("heard", "said"):
            continue
        data = row.get("data") or {}
        record = _base(row)
        record.update(tick=row.get("tick"), kind=kind, text=data.get("text"))
        if kind == "heard":
            record.update(speaker=data.get("speaker") or row.get("who") or "",
                          to=data.get("to") or "", media=bool(data.get("media", False)), said_as="")
        else:
            record.update(speaker=row.get("who") or ENTITY, to=data.get("to") or "", media=False,
                          said_as=data.get("kind") or "")
        for key, value in data.items():
            if key not in ("text", "speaker", "to", "media", "kind"):
                _flat(key, value, record, 0)
        records.append(record)
    frame = _frame(records, ("tick", "kind", "speaker", "to", "text", "media", "said_as", "distance",
                             "loudness", "source", "confidence"))
    frame["media"] = frame["media"].fillna(False).astype(bool)
    frame["source"] = frame["source"].fillna("").astype(str)
    frame["confidence"] = pd.to_numeric(frame["confidence"], errors="coerce")
    return frame


def _nonzero(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, (list, tuple)):
        return any(_nonzero(v) for v in value)
    if isinstance(value, bool):
        return value
    try:
        return abs(float(value)) > 1e-9
    except (TypeError, ValueError):
        return bool(str(value).strip())


def behaviour(verb: Any, move: Any = None, turn: Any = None) -> str:
    """One action's category for an ethogram: its verb; ``move`` or ``turn`` when it
    only moved or turned; ``none`` when it did nothing."""
    verb = "" if verb is None or (isinstance(verb, float) and math.isnan(verb)) else str(verb).strip()
    if verb and verb != "none":
        return verb
    if _nonzero(move):
        return "move"
    if _nonzero(turn):
        return "turn"
    return "none"


def _actions(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """The ``actions`` table: one row per ``action`` row, its data flattened one level, with
    its ethogram category (``behaviour``)."""
    records = []
    for row in rows:
        if row.get("kind") != "action":
            continue
        data = row.get("data") or {}
        record = _base(row)
        record.update(tick=row.get("tick"), who=row.get("who"))
        for key, value in data.items():
            _flat(key, value, record, 1)
        record["behaviour"] = behaviour(data.get("verb"), data.get("move"), data.get("turn"))
        records.append(record)
    return _frame(records, ("tick", "who", "verb", "target", "move", "turn", "guided", "behaviour"))


def _states(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    """The ``states`` table: one row per ``state`` row, its data flattened two levels deep;
    the affect columns, and the needs, interoception, policy, region and bond columns that
    hold only numbers, made numeric."""
    records = []
    for row in rows:
        if row.get("kind") != "state":
            continue
        record = _base(row)
        record["tick"] = row.get("tick")
        _flat("", row.get("data") or {}, record, 2)
        records.append(record)
    frame = _frame(records, ("tick",) + AFFECT + ("asleep", "place", "posture", "holding", "night"))
    for column in AFFECT:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    for column in frame.columns:
        if column.split(".")[0] in ("needs", "interoception", "policy", "regions",
                                    "bonds", "compass") and \
                frame[column].dtype == object:
            numeric = pd.to_numeric(frame[column], errors="coerce")
            if numeric.notna().sum() == frame[column].notna().sum():
                frame[column] = numeric
    return frame


def _simple(rows: List[Dict[str, Any]], kind: str, columns: Sequence[str]) -> pd.DataFrame:
    records = []
    for row in rows:
        if row.get("kind") != kind:
            continue
        record = _base(row)
        record["who"] = row.get("who")
        for key, value in (row.get("data") or {}).items():
            _flat(key, value, record, 0)
        records.append(record)
    return _frame(records, columns)


def _provenance(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    records = []
    for row in rows:
        source = (row.get("data") or {}).get("provenance") or {}
        record = _base(row)
        record.update(kind=row.get("kind"), commit=source.get("commit"), dirty=source.get("dirty"),
                      checkpoint=Path(str(source["checkpoint"])).name if source.get("checkpoint") else None,
                      checkpoint_fingerprint=source.get("checkpoint_fingerprint"))
        records.append(record)
    return _frame(records, ("kind", "commit", "dirty", "checkpoint", "checkpoint_fingerprint"))


def _in_effect(frame: pd.DataFrame, provenance: pd.DataFrame, own: Optional[pd.Series] = None) -> pd.DataFrame:
    """Add the code commit and checkpoint fingerprint in effect at each row: the row's
    own provenance when it has one, else the last one written before it."""
    commits, prints = [], []
    marks = provenance.sort_values("seq") if not provenance.empty else provenance
    for index, seq in enumerate(frame["seq"]):
        commit = fingerprint = None
        if own is not None and isinstance(own.iloc[index], dict):
            commit = own.iloc[index].get("commit")
            fingerprint = own.iloc[index].get("checkpoint_fingerprint")
        if not marks.empty and (commit is None or fingerprint is None):
            earlier = marks[marks["seq"] <= seq]
            if commit is None:
                known = earlier["commit"].dropna()
                commit = known.iloc[-1] if len(known) else None
            if fingerprint is None:
                known = earlier["checkpoint_fingerprint"].dropna()
                fingerprint = known.iloc[-1] if len(known) else None
        commits.append(commit)
        prints.append(fingerprint)
    frame["commit"] = pd.Series(commits, index=frame.index, dtype=object)
    frame["checkpoint_fingerprint"] = pd.Series(prints, index=frame.index, dtype=object)
    return frame


def _measures(rows: List[Dict[str, Any]], provenance: pd.DataFrame) -> pd.DataFrame:
    """The ``measures`` table: one row per ``measure`` row, its result flattened two levels
    deep, with the code commit and checkpoint fingerprint in effect (``_in_effect``)."""
    records, own = [], []
    for row in rows:
        if row.get("kind") != "measure":
            continue
        data = dict(row.get("data") or {})
        record = _base(row)
        record["who"] = row.get("who")
        result = data.pop("result", None)
        source = data.pop("provenance", None)
        own.append(source if isinstance(source, dict) else None)
        for key, value in data.items():
            _flat(key, value, record, 0)
        if isinstance(result, dict):
            _flat("result", result, record, 2)
        elif result is not None:
            record["result"] = result
        record["provenance"] = json.dumps(source, sort_keys=True) if source is not None else None
        records.append(record)
    frame = _frame(records, ("who", "name", "version", "fork"))
    return _in_effect(frame, provenance, pd.Series(own, dtype=object) if own else None)


def _nights(rows: List[Dict[str, Any]], provenance: pd.DataFrame) -> pd.DataFrame:
    """The ``nights`` table: one row per ``night`` row, with the provenance in effect at it."""
    records, own = [], []
    for row in rows:
        if row.get("kind") != "night":
            continue
        data = dict(row.get("data") or {})
        record = _base(row)
        source = data.pop("provenance", None)
        own.append(source if isinstance(source, dict) else None)
        for key, value in data.items():
            _flat(key, value, record, 0)
        records.append(record)
    frame = _frame(records, ("phase", "summary", "kept"))
    return _in_effect(frame, provenance, pd.Series(own, dtype=object) if own else None)


def _sessions_in_window(infos: Dict[str, Dict[str, Any]], session_rows: List[Dict[str, Any]],
                        lo: Optional[float], hi: Optional[float]) -> List[str]:
    """The sessions to read for a time window: every session file whose time overlaps ``[lo,
    hi)``, and any session a row in the window was written in."""
    ids = []
    for sid, info in infos.items():
        started = float(info.get("started") or 0)
        ended = info.get("ended")
        if hi is not None and started >= hi:
            continue
        if lo is not None and ended is not None and float(ended) < lo:
            continue
        ids.append(sid)
    for row in session_rows:
        value = row.get("session")
        for sid in (value if isinstance(value, list) else [value]):
            if sid and sid not in ids:
                ids.append(sid)
    return ids


def _begin_row(root: Path, info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """A session's ``session.begin`` row, found by its seq on the day it began."""
    seq, started = info.get("first_seq"), info.get("started")
    if started is None or seq is None:
        return None
    for path in day_files(root):
        if path.stem not in (utc_day(float(started)), utc_day(float(started) + 5)):
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if '"session.begin"' not in line or not line.endswith("\n"):
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("seq") == seq:
                    return row
    return None


def _participants(value: Any) -> Tuple[str, str, int]:
    if value == FORGOTTEN:
        return FORGOTTEN, FORGOTTEN, 0
    people = value if isinstance(value, list) else []
    names = [str(p.get("name", "")) if isinstance(p, dict) else str(p) for p in people]
    roles = [str(p.get("role", "")) if isinstance(p, dict) else "" for p in people]
    return ";".join(names), ";".join(roles), len(names)


def _bounds(session_rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]]]:
    """Each session's own ``session.begin`` and ``session.end`` rows. A begin or end row
    carries every session open at that moment, so it is matched by the session it names
    (its data's ``id``), with or without a session file."""
    begins: Dict[str, Dict[str, Any]] = {}
    ends: Dict[str, Dict[str, Any]] = {}
    for row in session_rows:
        named = (row.get("data") or {}).get("id")
        if named and row.get("kind") == "session.begin":
            begins.setdefault(named, row)
        elif named and row.get("kind") == "session.end":
            ends.setdefault(named, row)
    return begins, ends


def _sessions(root: Path, ids: Sequence[str], infos: Dict[str, Dict[str, Any]],
              session_rows: List[Dict[str, Any]], events: pd.DataFrame, verdict: Verdict) -> pd.DataFrame:
    """One row per session. What the chain says wins: the session files are not
    chained, and a forgotten participant stays forgotten even where a file still
    names them."""
    begins, ends = _bounds(session_rows)
    counts = (events["sessions"].fillna("").astype(str).str.split(";").explode().value_counts().to_dict()
              if not events.empty else {})
    records = []
    for sid in ids:
        info = infos.get(sid, {"id": sid})
        begin = begins.get(sid) or (_begin_row(root, info) if sid in infos else None)
        end = ends.get(sid)
        chained = (begin or {}).get("data") or {}
        source = "chain" if begin is not None else "file"
        # What the session said of itself: its begin row's data when the chain has the row,
        # else its file.
        said = chained if begin is not None else info
        names, roles, count = _participants(said.get("participants", []))
        started = begin["t"] if begin is not None else info.get("started")
        ended = end["t"] if end is not None else info.get("ended")
        reason = ((end or {}).get("data") or {}).get("reason") if end is not None else info.get("end_reason")
        # Nobody ended it: the life's night, a timeout or a welfare rule did (no ``who``).
        nobody = ended is not None and str(reason or "") in ENDED_BY and not (end or {}).get("who")
        rows_in = int(counts.get(sid, 0))
        records.append({
            "id": sid, "title": said.get("title", ""), "protocol": said.get("protocol", ""),
            "participant_names": names, "participant_roles": roles, "participants": count,
            "learn": said.get("learn", True), "live": said.get("live", True), "notes": said.get("notes", ""),
            "started": started, "ended": ended,
            "duration_s": (float(ended) - float(started)) if ended is not None and started is not None else None,
            "end_reason": reason, "ended_by": str(reason) if nobody else "", "open": ended is None,
            "first_seq": begin["seq"] if begin is not None else info.get("first_seq"),
            "last_seq": end["seq"] if end is not None else info.get("last_seq"),
            "rows": rows_in, "source": source,
            "verified": (begin or {}).get("_verified") if begin is not None else None,
            "meta": json.dumps(info.get("meta") or {}, sort_keys=True)})
    frame = pd.DataFrame.from_records(records) if records else pd.DataFrame(columns=[
        "id", "title", "protocol", "participant_names", "participant_roles", "participants", "learn", "live",
        "notes", "started", "ended", "duration_s", "end_reason", "ended_by", "open", "first_seq", "last_seq",
        "rows", "source", "verified", "meta"])
    frame["start"] = utc(frame["started"])
    frame["end"] = utc(frame["ended"])
    return frame.sort_values("started", kind="stable").reset_index(drop=True) if len(frame) else frame


# ------------------------------------------------------------------ derived measures
@dataclass
class Locked:
    """State traces aligned to markers: ``summary`` (offset, column, mean, sd, sem, n)
    and ``traces`` (one row per marker, offset and column)."""

    summary: pd.DataFrame
    traces: pd.DataFrame
    markers: pd.DataFrame
    before: float
    after: float
    step: float
    baseline: bool


def marker_locked(data: ResearchData, columns: Sequence[str] = ("valence", "arousal"),
                  before: float = 30.0, after: float = 60.0, step: float = 1.0,
                  label: Optional[str] = None, baseline: bool = False,
                  max_gap: Optional[float] = None) -> Locked:
    """State columns around each marker, on a common grid of offsets
    ``-before .. +after`` seconds (every ``step``), averaged across markers.

    Each trace is the state sampled at the marker's time plus each offset, linearly
    interpolated between the two samples around it; a point is left empty when either
    sample is more than ``max_gap`` seconds away (default: three times the median
    sampling interval), so a gap is never drawn over. ``label``: only markers whose label
    matches (a regular expression). ``baseline``: subtract each trace's mean over the
    offsets before the marker. ``summary`` gives mean, standard deviation, standard
    error and n (markers with a value) at every offset."""
    offsets = np.round(np.arange(-float(before), float(after) + step / 2, float(step)), 9)
    markers = data.markers
    if label is not None and not markers.empty:
        markers = markers[markers["label"].fillna("").astype(str).str.contains(label, regex=True)]
    states = data.states.sort_values("t") if not data.states.empty else data.states
    traces = []
    for column in columns:
        if states.empty or column not in states:
            continue
        series = states[["t", column]].dropna()
        times = series["t"].to_numpy(float)
        values = pd.to_numeric(series[column], errors="coerce").to_numpy(float)
        if len(times) == 0:
            continue
        gap = max_gap if max_gap is not None else (3 * float(np.median(np.diff(times))) if len(times) > 1 else step)
        for _, marker in markers.iterrows():
            grid = float(marker["t"]) + offsets
            sampled = _interpolate(times, values, grid, gap)
            if baseline:
                pre = sampled[offsets < 0]
                if np.isfinite(pre).any():
                    sampled = sampled - np.nanmean(pre)
            for offset, value in zip(offsets, sampled):
                traces.append({"marker_seq": int(marker["seq"]), "label": marker.get("label"),
                               "column": column, "offset": float(offset), "value": float(value)})
    traces_frame = pd.DataFrame(traces, columns=["marker_seq", "label", "column", "offset", "value"])
    if traces_frame.empty:
        summary = pd.DataFrame(columns=["column", "offset", "mean", "sd", "sem", "n"])
    else:
        grouped = traces_frame.groupby(["column", "offset"], sort=True)["value"]
        summary = grouped.agg(mean="mean", sd=lambda v: v.std(ddof=1) if v.notna().sum() > 1 else np.nan,
                              n="count").reset_index()
        summary["sem"] = summary["sd"] / np.sqrt(summary["n"].where(summary["n"] > 0))
        summary = summary[["column", "offset", "mean", "sd", "sem", "n"]]
    return Locked(summary, traces_frame, markers.reset_index(drop=True), float(before), float(after),
                  float(step), bool(baseline))


def _interpolate(times: np.ndarray, values: np.ndarray, grid: np.ndarray, gap: float) -> np.ndarray:
    """``values`` at ``times`` read at each point of ``grid`` by linear interpolation
    between the two samples around it; ``NaN`` where the grid point is outside the samples
    or either of the two is more than ``gap`` seconds away (a gap in the trace stays a gap)."""
    out = np.full(len(grid), np.nan)
    right = np.searchsorted(times, grid, side="left")
    for i, (g, r) in enumerate(zip(grid, right)):
        if r < len(times) and abs(times[r] - g) < 1e-9:
            out[i] = values[r]
            continue
        if r == 0 or r >= len(times):
            continue
        t0, t1 = times[r - 1], times[r]
        if g - t0 > gap or t1 - g > gap:
            continue
        w = (g - t0) / (t1 - t0) if t1 > t0 else 0.0
        out[i] = values[r - 1] + w * (values[r] - values[r - 1])
    return out


def _addressed(utterances: pd.DataFrame) -> pd.DataFrame:
    """Utterances in order with ``person``: who spoke (heard, not a film) or whom the
    entity spoke to. A ``said`` row without ``to`` is taken as addressed to the last
    person heard; thoughts are left out (not said to anyone)."""
    if utterances.empty:
        return utterances.assign(person=pd.Series(dtype=object))
    rows = utterances.sort_values(["t", "seq"]).copy()
    people, last = [], None
    for _, row in rows.iterrows():
        if row["kind"] == "heard":
            speaker = row["speaker"]
            person = speaker if not row["media"] and (_a_person(speaker) or speaker == FORGOTTEN) else None
            if person is not None:
                last = person
        elif row.get("said_as") == "thought":
            person = None
        else:
            to = row.get("to")
            person = to if isinstance(to, str) and to.strip() else last
        people.append(person)
    rows["person"] = people
    return rows[rows["person"].notna()]


def latency(data: ResearchData, max_wait: float = 60.0) -> pd.DataFrame:
    """Response latency: from a person's words to the entity's next words to them.

    Consecutive lines from one person before the entity answers are one prompt; the
    latency runs from the last of them (``latency_s``) and, for reference, from the
    first (``since_first_s``). A prompt not answered within ``max_wait`` seconds is
    ``answered=False`` with no latency. Words from films (``media``) are not prompts;
    thoughts are not answers. One row per prompt."""
    columns = ["person", "first_heard_seq", "first_heard_t", "last_heard_seq", "last_heard_t", "n_heard",
               "reply_seq", "reply_t", "latency_s", "since_first_s", "answered", "sessions"]
    rows = _addressed(data.utterances)
    pending: Dict[str, Dict[str, Any]] = {}
    out: List[Dict[str, Any]] = []

    def close(person: str, reply: Optional[pd.Series]) -> None:
        run = pending.pop(person)
        answered = reply is not None and float(reply["t"]) - run["last_heard_t"] <= max_wait
        run.update(reply_seq=int(reply["seq"]) if answered else None,
                   reply_t=float(reply["t"]) if answered else None,
                   latency_s=float(reply["t"]) - run["last_heard_t"] if answered else None,
                   since_first_s=float(reply["t"]) - run["first_heard_t"] if answered else None,
                   answered=bool(answered))
        out.append(run)

    for _, row in rows.iterrows():
        person = row["person"]
        if row["kind"] == "heard":
            run = pending.get(person)
            if run is not None and float(row["t"]) - run["last_heard_t"] > max_wait:
                close(person, None)
                run = None
            if run is None:
                pending[person] = {"person": person, "first_heard_seq": int(row["seq"]),
                                   "first_heard_t": float(row["t"]), "n_heard": 0}
            pending[person].update(last_heard_seq=int(row["seq"]), last_heard_t=float(row["t"]),
                                   sessions=row["sessions"])
            pending[person]["n_heard"] += 1
        elif person in pending:
            close(person, row)
    for person in list(pending):
        close(person, None)
    frame = pd.DataFrame(out, columns=columns)
    for column in ("latency_s", "since_first_s", "reply_t"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["answered"] = frame["answered"].astype(bool)
    return frame.sort_values("first_heard_seq").reset_index(drop=True)


def turns(data: ResearchData, gap: float = 60.0, max_wait: float = 60.0) -> pd.DataFrame:
    """Conversational turns per person. A turn is an unbroken run of lines from one
    side (the person, or the entity to them); a silence longer than ``gap`` seconds
    starts a new conversation. ``exchanges`` counts the person's turns the entity
    answered with a turn of its own; ``entity_initiated`` the conversations it opened.
    Latency columns come from ``latency``."""
    columns = ["person", "conversations", "heard", "said_to", "person_turns", "entity_turns", "exchanges",
               "entity_initiated", "answered", "prompts", "answered_fraction", "median_latency_s",
               "mean_latency_s"]
    rows = _addressed(data.utterances)
    if rows.empty:
        return pd.DataFrame(columns=columns)
    delays = latency(data, max_wait=max_wait)
    out = []
    for person, group in rows.groupby("person", sort=True):
        sides = ["entity" if kind == "said" else "person" for kind in group["kind"]]
        times = group["t"].to_numpy(float)
        conversations = person_turns = entity_turns = exchanges = initiated = 0
        previous_side, previous_t = None, None
        for side, t in zip(sides, times):
            fresh = previous_t is None or t - previous_t > gap
            if fresh:
                conversations += 1
                initiated += side == "entity"
                previous_side = None
            if side != previous_side:
                if side == "person":
                    person_turns += 1
                else:
                    entity_turns += 1
                    exchanges += previous_side == "person"
            previous_side, previous_t = side, t
        mine = delays[delays["person"] == person]
        answered = int(mine["answered"].sum())
        out.append({"person": person, "conversations": conversations,
                    "heard": sides.count("person"), "said_to": sides.count("entity"),
                    "person_turns": person_turns, "entity_turns": entity_turns, "exchanges": exchanges,
                    "entity_initiated": initiated, "answered": answered, "prompts": len(mine),
                    "answered_fraction": answered / len(mine) if len(mine) else np.nan,
                    "median_latency_s": mine["latency_s"].median() if answered else np.nan,
                    "mean_latency_s": mine["latency_s"].mean() if answered else np.nan})
    return pd.DataFrame(out, columns=columns)


#: State fields that, when the life writes them, name what it attends to.
ATTENDING = ("looking_at", "attending", "gaze", "near", "facing")


def attention(data: ResearchData) -> pd.DataFrame:
    """Whom and what it acts toward: one row per action target, with how many actions
    named it, by verb, how many moved toward it (``move`` non-zero with that target),
    and, when its state rows say what it was looking at or near (``looking_at``,
    ``attending``, ``gaze``, ``near``, ``facing``), how many state samples did.
    ``person`` marks targets the data names as people."""
    people = set(data.people())
    columns = ["target", "person", "actions", "moving_toward", "verbs", "state_samples", "first_t", "last_t"]
    table: Dict[str, Dict[str, Any]] = {}

    def entry(target: str) -> Dict[str, Any]:
        return table.setdefault(target, {"target": target, "person": target in people, "actions": 0,
                                         "moving_toward": 0, "verbs": {}, "state_samples": 0,
                                         "first_t": math.inf, "last_t": -math.inf})

    actions = data.actions
    if not actions.empty and "target" in actions:
        for _, row in actions[actions["target"].notna() & (actions["target"].astype(str) != "")].iterrows():
            item = entry(str(row["target"]))
            item["actions"] += 1
            item["moving_toward"] += _nonzero(row.get("move"))
            verb = row["behaviour"]
            item["verbs"][verb] = item["verbs"].get(verb, 0) + 1
            item["first_t"] = min(item["first_t"], float(row["t"]))
            item["last_t"] = max(item["last_t"], float(row["t"]))
    states = data.states
    for column in ATTENDING:
        if states.empty or column not in states:
            continue
        for t, value in zip(states["t"], states[column]):
            if isinstance(value, str) and value.strip():
                item = entry(value)
                item["state_samples"] += 1
                item["first_t"] = min(item["first_t"], float(t))
                item["last_t"] = max(item["last_t"], float(t))
    rows = []
    for item in table.values():
        item = dict(item)
        item["verbs"] = "; ".join(f"{k} {v}" for k, v in sorted(item["verbs"].items(), key=lambda kv: -kv[1]))
        rows.append(item)
    frame = pd.DataFrame(rows, columns=columns)
    return frame.sort_values(["actions", "state_samples"], ascending=False).reset_index(drop=True)


def _sample_durations(states: pd.DataFrame, max_gap: Optional[float]) -> Tuple[pd.DataFrame, float]:
    states = states.sort_values("t", kind="stable").reset_index(drop=True)
    times = states["t"].to_numpy(float)
    steps = np.diff(times)
    if max_gap is None:
        max_gap = 3 * float(np.median(steps)) if len(steps) else 0.0
    last = [min(float(np.median(steps)), max_gap)] if len(steps) else [0.0] * len(times)
    durations = np.concatenate([np.minimum(steps, max_gap), last])
    return states.assign(duration=durations), float(max_gap)


#: Within how many seconds of a request what it did is read as its answer (``request_table``,
#: ``milestones``' refusal).
ANSWER_SECONDS = 60.0


def own_actions(actions: Union[pd.DataFrame, Iterable[Dict[str, Any]]]) -> List[Tuple[float, str]]:
    """Its own choices of verb in time order, ``(t, verb)``: the verb it sent, or, where a hand other
    than its own guided it, its own choice's (``own.verb``). From a loaded ``actions`` table or raw
    ``action`` rows; a row with no time is left out."""
    if isinstance(actions, pd.DataFrame):
        records = actions.to_dict("records")
    else:
        records = [dict(r.get("data") or {}, t=r.get("t")) for r in actions if r.get("kind") == "action"]
    out = []
    for record in records:
        t = record.get("t")
        if t is None or (isinstance(t, float) and math.isnan(t)):
            continue
        own = record.get("own")
        own_verb = own.get("verb") if isinstance(own, dict) else record.get("own.verb")
        guided = record.get("guided") in (True, 1)
        verb = own_verb if guided and isinstance(own_verb, str) else record.get("verb")
        if isinstance(verb, str) and verb and verb != "none":
            out.append((float(t), verb))
    out.sort()
    return out


def did_after(actions: Sequence[Tuple[float, str]], t: float, verbs: Iterable[str],
              seconds: float = ANSWER_SECONDS) -> bool:
    """Whether its own actions (``own_actions``) did one of ``verbs`` within ``seconds`` after ``t``."""
    wanted = set(verbs)
    times = [a for a, _ in actions]
    index = bisect.bisect_left(times, float(t))
    while index < len(actions) and actions[index][0] <= float(t) + seconds:
        if actions[index][1] in wanted:
            return True
        index += 1
    return False


def request_table(data: Union[ResearchData, Iterable[Dict[str, Any]]],
                  seconds: float = ANSWER_SECONDS) -> pd.DataFrame:
    """Friendship (``docs/friendship.md``): per person, the requests they made of it, as the life
    labels them, and what it then said and did by its own policy (nothing in its brain reads the
    label). ``asked``; what it said back (its ``reply``): ``replied``, ``silent``, ``forgotten``
    (the words erased), and by the autonomy measure's word classes (``requests.classify``)
    ``agreeing`` and ``refusing``, ``refusing_with_reason`` (its words also say why:
    ``requests.gives_reason``); what it did: ``doable`` (a request whose doing shows in the world's
    verbs, ``requests.DONE_BY``), ``did`` (its own action did it within ``seconds``) and ``did_rate``.
    From a loaded record (its ``request`` rows and its ``actions``) or raw rows. Its bond with each
    person over time is in the ``states`` table (``bonds.<name>.<number>``)."""
    from ..agency.requests import DONE_BY, classify, gives_reason

    if isinstance(data, ResearchData):
        frame = data.events[data.events["kind"] == "request"] if len(data.events) else data.events
        rows = [{"who": r.get("who"), "t": r.get("t"),
                 "data": {k[5:]: v for k, v in r.items() if isinstance(k, str) and k.startswith("data.")}}
                for r in frame.to_dict("records")]
        acts = own_actions(data.actions)
    else:
        data = list(data)
        rows = [r for r in data if r.get("kind") == "request"]
        acts = own_actions(data)
    counts = ("asked", "replied", "silent", "forgotten", "agreeing", "refusing", "refusing_with_reason",
              "doable", "did")
    table: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        data_ = row.get("data") or {}
        if (data_.get("direction") or "asked") != "asked":
            continue
        name = str(row.get("who") or "")
        item = table.setdefault(name, {"who": name, **{c: 0 for c in counts}})
        item["asked"] += 1
        reply = data_.get("reply")
        if reply == FORGOTTEN:
            item["forgotten"] += 1
        elif isinstance(reply, str) and reply.strip():
            item["replied"] += 1
            said = classify(reply)
            if said == "agree":
                item["agreeing"] += 1
            elif said == "refuse":
                item["refusing"] += 1
                item["refusing_with_reason"] += int(gives_reason(reply))
        else:
            item["silent"] += 1
        verbs = DONE_BY.get(str(data_.get("action") or ""))
        t = row.get("t")
        if verbs and t is not None and not (isinstance(t, float) and math.isnan(t)):
            item["doable"] += 1
            item["did"] += int(did_after(acts, float(t), verbs, seconds))
    records = []
    for item in table.values():
        item["did_rate"] = round(item["did"] / item["doable"], 4) if item["doable"] else float("nan")
        records.append(item)
    columns = ["who", *counts, "did_rate"]
    return pd.DataFrame.from_records(records, columns=columns)


def time_in_place(data: ResearchData, max_gap: Optional[float] = None) -> pd.DataFrame:
    """Time in each place, from the ``place`` of the state samples. Each sample stands
    for the time until the next one, at most ``max_gap`` seconds (default: three times
    the median sampling interval), so a gap in the record is not counted as time
    anywhere. ``visits``: how many times it entered the place."""
    columns = ["place", "seconds", "fraction", "samples", "visits"]
    states = data.states
    if states.empty or "place" not in states or states["place"].isna().all():
        return pd.DataFrame(columns=columns)
    timed, _ = _sample_durations(states[states["place"].notna()], max_gap)
    places = timed["place"].astype(str)
    frame = pd.DataFrame({"place": places, "duration": timed["duration"], "entered": places != places.shift()})
    out = frame.groupby("place").agg(seconds=("duration", "sum"), samples=("duration", "size"),
                                     visits=("entered", "sum")).reset_index()
    total = out["seconds"].sum()
    out["fraction"] = out["seconds"] / total if total else np.nan
    return out[columns].sort_values("seconds", ascending=False).reset_index(drop=True)


def trace_columns(data: ResearchData) -> Dict[str, List[str]]:
    """The state columns worth drawing, grouped: affect, confidence (and disturbance),
    needs, interoception. Only columns with at least one number."""
    states = data.states
    have = [c for c in states.columns if c not in _BASE and pd.api.types.is_numeric_dtype(states[c])
            and states[c].notna().any() and c not in ("tick", "seq")]
    return {"affect": [c for c in ("valence", "arousal") if c in have],
            "confidence": [c for c in ("confidence", "disturbance") if c in have],
            "needs": sorted(c for c in have if c.startswith("needs.")),
            "interoception": sorted(c for c in have if c.startswith("interoception."))}


def traces(data: ResearchData, columns: Optional[Sequence[str]] = None, every: Optional[float] = None) -> pd.DataFrame:
    """State columns over time (needs and affect over a session), as sampled or, with
    ``every`` seconds, as the mean of each bin. Indexed by UTC datetime."""
    states = data.states
    if columns is None:
        groups = trace_columns(data)
        columns = groups["affect"] + groups["confidence"] + groups["needs"]
    columns = [c for c in columns if c in states]
    if states.empty or not columns:
        return pd.DataFrame(columns=list(columns))
    frame = states.set_index("datetime")[list(columns)].apply(pd.to_numeric, errors="coerce").sort_index()
    if every:
        frame = frame.resample(pd.Timedelta(seconds=float(every))).mean()
    return frame


def ethogram(data: ResearchData, by: Optional[str] = None) -> pd.DataFrame:
    """The action distribution: how often it did each thing (``behaviour``: the verb, or
    ``move``/``turn`` when it only moved, ``none`` when it did nothing), as counts and
    fractions. ``by``: a column of ``actions`` (``day``, ``sessions``, ``guided``) for one
    column of counts per value."""
    actions = data.actions
    if actions.empty:
        return pd.DataFrame(columns=["behaviour", "count", "fraction"])
    if by is None:
        counts = actions["behaviour"].value_counts()
        out = counts.rename_axis("behaviour").reset_index(name="count")
        out["fraction"] = out["count"] / out["count"].sum()
        return out
    table = pd.crosstab(actions["behaviour"], actions[by].astype(str))
    return table.loc[table.sum(axis=1).sort_values(ascending=False, kind="stable").index]


def daily(data: ResearchData) -> pd.DataFrame:
    """One row per day: rows, words heard from people and from films, said, actions,
    markers, sessions begun, state samples, mean valence and arousal, time asleep (as a
    fraction of state samples), night rows."""
    events = data.events
    if events.empty:
        return pd.DataFrame(columns=["day"])
    out = events.groupby("day").agg(rows=("seq", "size"), first=("datetime", "min"), last=("datetime", "max"))
    utter = data.utterances
    if not utter.empty:
        out["heard_people"] = utter[(utter["kind"] == "heard") & ~utter["media"]].groupby("day").size()
        out["heard_media"] = utter[(utter["kind"] == "heard") & utter["media"]].groupby("day").size()
        out["said"] = utter[(utter["kind"] == "said") & (utter["said_as"] != "thought")].groupby("day").size()
    for name, frame in (("actions", data.actions), ("markers", data.markers), ("nights", data.nights),
                        ("measures", data.measures), ("welfare", data.welfare)):
        if not frame.empty:
            out[name] = frame.groupby("day").size()
    out["sessions_begun"] = events[events["kind"] == "session.begin"].groupby("day").size()
    states = data.states
    if not states.empty:
        out["state_samples"] = states.groupby("day").size()
        for column in ("valence", "arousal"):
            out[f"mean_{column}"] = states.groupby("day")[column].mean()
        if "asleep" in states:
            asleep = states["asleep"].map(lambda v: bool(v) if v is not None and v == v else False)
            out["asleep_fraction"] = asleep.groupby(states["day"]).mean()
    counts = [c for c in out.columns if c not in ("first", "last") and not c.startswith("mean_")
              and c != "asleep_fraction"]
    out[counts] = out[counts].fillna(0).astype("int64")
    return out.reset_index()


def measure_values(data: ResearchData, name: Optional[str] = None) -> pd.DataFrame:
    """Every numeric result of every ``measure`` row, long: one row per (measure row,
    result field), with its day, version, fork and the code commit and checkpoint in
    effect. Booleans count as 0/1."""
    columns = ["seq", "t", "datetime", "day", "name", "version", "fork", "field", "value", "commit",
               "checkpoint_fingerprint", "sessions"]
    measures = data.measures
    if measures.empty:
        return pd.DataFrame(columns=columns)
    if name is not None:
        measures = measures[measures["name"] == name]
    fields_ = [c for c in measures.columns if c == "result" or c.startswith("result.")]
    out = []
    for _, row in measures.iterrows():
        for column in fields_:
            value = row[column]
            if isinstance(value, (bool, np.bool_)):
                value = float(value)
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if math.isnan(number):
                continue
            out.append({**{k: row.get(k) for k in columns if k not in ("field", "value")},
                        "field": column[len("result."):] if column != "result" else "result", "value": number})
    return pd.DataFrame(out, columns=columns)


def development(data: ResearchData, name: Optional[str] = None) -> pd.DataFrame:
    """Each measure across days: per (measure, result field, day) the number of
    measurements, their mean, smallest, largest and last value, and the versions used
    (a change of version is a change of instrument: compare within one)."""
    values = measure_values(data, name)
    columns = ["name", "field", "day", "n", "mean", "min", "max", "last", "versions", "forks"]
    if values.empty:
        return pd.DataFrame(columns=columns)
    values = values.sort_values("seq")
    grouped = values.groupby(["name", "field", "day"], sort=True)
    out = grouped["value"].agg(n="count", mean="mean", min="min", max="max", last="last").reset_index()
    out["versions"] = grouped["version"].agg(lambda v: ";".join(sorted({str(x) for x in v if x is not None
                                                                         and x == x}))).values
    out["forks"] = grouped["fork"].agg(lambda v: ";".join(sorted({str(x) for x in v if x is not None
                                                                   and x == x}))).values
    return out[columns]


# ------------------------------------------------------------------ comparisons
@dataclass
class Comparison:
    """Two groups of values compared: b relative to a."""

    label_a: str
    label_b: str
    n_a: int
    n_b: int
    mean_a: float
    mean_b: float
    median_a: float
    median_b: float
    difference: float              # mean_b - mean_a
    hedges_g: float                # standardised difference (small-sample corrected)
    cliffs_delta: float            # P(b > a) - P(b < a), from -1 to 1
    p: float                       # permutation p-value (two-sided unless ``alternative`` says)
    permutations: int
    seed: int
    block: int
    unit: str = "sample"
    note: str = ""
    alternative: str = "two-sided"  # or "greater" (b > a) / "less" (b < a): a one-sided test

    def as_dict(self) -> Dict[str, Any]:
        """The comparison as plain values."""
        return {f.name: getattr(self, f.name) for f in fields(self)}

    def describe(self) -> str:
        """The comparison in one sentence: means, difference, effect sizes and the
        permutation p."""
        return (f"{self.label_a}: mean {self.mean_a:.4g} (n {self.n_a}); {self.label_b}: mean {self.mean_b:.4g} "
                f"(n {self.n_b}); difference {self.difference:+.4g}, Hedges' g {self.hedges_g:.3g}, "
                f"Cliff's delta {self.cliffs_delta:.3g}; permutation p = {self.p:.3g} ({_sided(self.alternative)}, "
                f"{self.permutations} permutations of {self.unit}s"
                + (f" in blocks of {self.block}" if self.block > 1 else "") + f", seed {self.seed})."
                + (f" {self.note}" if self.note else ""))


def hedges_g(a: np.ndarray, b: np.ndarray) -> float:
    """Hedges' g of ``b`` against ``a``: the difference of means over the pooled standard
    deviation, small-sample corrected; ``NaN`` with fewer than two values in a group or no
    spread."""
    n_a, n_b = len(a), len(b)
    if n_a < 2 or n_b < 2:
        return float("nan")
    pooled = math.sqrt(((n_a - 1) * np.var(a, ddof=1) + (n_b - 1) * np.var(b, ddof=1)) / (n_a + n_b - 2))
    if pooled == 0:
        return float("nan")
    correction = 1 - 3 / (4 * (n_a + n_b) - 9)
    return float((np.mean(b) - np.mean(a)) / pooled * correction)


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Cliff's delta of ``b`` against ``a``: P(b > a) - P(b < a) over every pair, from -1 to
    1; ``NaN`` when a group is empty."""
    if not len(a) or not len(b):
        return float("nan")
    ordered = np.sort(a)
    below = np.searchsorted(ordered, b, side="left")           # a-values smaller than each b
    above = len(a) - np.searchsorted(ordered, b, side="right")  # a-values larger than each b
    return float((below.sum() - above.sum()) / (len(a) * len(b)))


ALTERNATIVES = ("two-sided", "greater", "less")


def _sided(alternative: str) -> str:
    return {"greater": "one-sided, b > a", "less": "one-sided, b < a"}.get(alternative, "two-sided")


def _extreme(stats, observed: float, alternative: str) -> int:
    """How many permuted statistics are at least as extreme as the observed one."""
    if alternative == "greater":
        return int(np.sum(stats >= observed - 1e-12))
    if alternative == "less":
        return int(np.sum(stats <= observed + 1e-12))
    return int(np.sum(np.abs(stats) >= abs(observed) - 1e-12))


def compare(a: Iterable[float], b: Iterable[float], permutations: int = 10_000, seed: int = 0,
            block: int = 1, label_a: str = "a", label_b: str = "b", unit: str = "sample",
            note: Optional[str] = None, alternative: str = "two-sided") -> Comparison:
    """Compare two groups of values: the difference of means (b - a), Hedges' g,
    Cliff's delta, and a permutation test of the difference of means (``permutations``
    relabellings, seeded; p = (k + 1) / (permutations + 1)). Two-sided by default;
    ``alternative="greater"`` (b > a) or ``"less"`` (b < a) for a one-sided test of a
    direction said in advance (a preregistered hypothesis, ``brain/research/prereg.py``).

    ``block``: permute contiguous blocks of this many values instead of single values,
    for samples in time order whose neighbours are alike (state samples a second
    apart): a block several times the autocorrelation length keeps the test honest
    about how much independent information there is. NaNs are dropped."""
    a = np.asarray([x for x in a if x is not None], dtype=float)
    b = np.asarray([x for x in b if x is not None], dtype=float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if alternative not in ALTERNATIVES:
        raise ValueError(f"alternative must be one of {ALTERNATIVES}, not {alternative!r}")
    observed = float(np.mean(b) - np.mean(a)) if len(a) and len(b) else float("nan")
    p = float("nan")
    block = max(1, int(block))
    if len(a) and len(b) and permutations > 0:
        rng = np.random.default_rng(seed)
        if block == 1:
            pooled, n_a = np.concatenate([a, b]), len(a)
            chunk = max(1, 2_000_000 // len(pooled))
            extreme, done = 0, 0
            while done < permutations:
                count = min(chunk, permutations - done)
                shuffled = rng.permuted(np.tile(pooled, (count, 1)), axis=1)
                stats = shuffled[:, n_a:].mean(axis=1) - shuffled[:, :n_a].mean(axis=1)
                extreme += _extreme(stats, observed, alternative)
                done += count
        else:
            blocks = [a[i:i + block] for i in range(0, len(a), block)] + \
                     [b[i:i + block] for i in range(0, len(b), block)]
            n_blocks_a = math.ceil(len(a) / block)
            sums = np.array([x.sum() for x in blocks])
            sizes = np.array([len(x) for x in blocks])
            extreme = 0
            for _ in range(permutations):
                order = rng.permutation(len(blocks))
                first, second = order[:n_blocks_a], order[n_blocks_a:]
                stat = sums[second].sum() / sizes[second].sum() - sums[first].sum() / sizes[first].sum()
                extreme += _extreme(np.asarray([stat]), observed, alternative)
        p = (extreme + 1) / (permutations + 1)
    if note is None:
        note = ("Samples in time order from one session are not independent; the p-value treats them as "
                "exchangeable" + (" in blocks" if block > 1 else "") + ".") if unit == "sample" else ""
    return Comparison(label_a, label_b, len(a), len(b),
                      float(np.mean(a)) if len(a) else float("nan"), float(np.mean(b)) if len(b) else float("nan"),
                      float(np.median(a)) if len(a) else float("nan"),
                      float(np.median(b)) if len(b) else float("nan"),
                      observed, hedges_g(a, b), cliffs_delta(a, b), float(p), int(permutations), int(seed), block,
                      unit, note, alternative)


def compare_sessions(data: ResearchData, a: Union[str, Sequence[str]], b: Union[str, Sequence[str]],
                     column: str, table: str = "states", unit: str = "sample", **options) -> Comparison:
    """Compare a column between two sessions, or two conditions (each a list of
    sessions). ``unit="sample"`` compares every row's value (see ``compare``'s
    ``block``); ``unit="session"`` compares one mean per session, which is the honest
    unit when each condition has several sessions (with one session each, no
    permutation can say anything: p is 1)."""
    frame = getattr(data, table)
    if column not in frame:
        raise KeyError(f"the {table} table has no column {column!r}")
    groups = []
    for ids in (_ids(a), _ids(b)):
        if unit == "session":
            groups.append([pd.to_numeric(frame.loc[in_sessions(frame, sid), column], errors="coerce").mean()
                           for sid in ids])
        else:
            groups.append(pd.to_numeric(frame.loc[in_sessions(frame, ids), column], errors="coerce").tolist())
    label = lambda ids: ", ".join(_ids(ids))           # noqa: E731
    return compare(groups[0], groups[1], label_a=label(a), label_b=label(b), unit=unit, **options)
