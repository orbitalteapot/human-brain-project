"""Blind coding: researchers judge what the being did, segment by segment, without
knowing which condition or session they are looking at; then how far they agree.

    python -m brain.research.coding validate studies/mirror-mark/codes.toml
    python -m brain.research.coding prepare studies/mirror-mark/codes.toml --who R01
    python -m brain.research.coding status mark-behaviour
    python -m brain.research.coding sheet mark-behaviour --coder R02 --out r02.html   # offline form
    python -m brain.research.coding import r02-judgements.json
    python -m brain.research.coding reliability mark-behaviour
    python -m brain.research.coding resolve mark-behaviour SEGMENT touches_mark=yes --who R01

or on the research page (``/coding``, the same token, the home network only).

A **coding scheme** is a TOML file (``docs/research/rigour.md``): its id and version, the
codes (each a question, its definition, and its values: ``["no", "yes"]`` by default, or
a count), which sessions to code (a preregistered study's, a protocol's, or named ones),
how to cut them into segments (windows around rows such as markers or a scenario's
steps, or fixed slices), and words to hide from coders.

**Preparing** cuts the sessions into segments, gives each an opaque id and writes a
``coding`` row (``action = "prepare"``) holding the scheme's text and SHA-256 and every
segment's record, session and window: the mapping from what coders see to where it came
from is in the chain, and coders never see it. Preparing again adds segments of sessions
that ended since.

**Blind.** A coder (by pseudonym) gets the segments in an order of their own (shuffled,
seeded by the scheme and the coder), each showing only what happened in it, timed from
its start: the words heard and said (names as pseudonyms), the being's actions, its state
traces, where it was and what it held, and a link to a replay when one is recorded.
Hidden: the session's id, title and time, its protocol, markers, scenarios and their
arguments, measures, notes, the session file's meta, and every word the scheme lists or
that names one of these (a session title, a protocol, a marker's label, a scenario or its
arguments) wherever it would appear in the words shown. Other coders' judgements are
never shown to a coder who has not finished.

**Judgements** are ``coding`` rows (``action = "judge"``, ``who`` = the coder's pseudonym,
``data.codes`` = {code: value}; a coder's latest judgement of a segment counts).
**Reliability**: percent agreement, Cohen's kappa (two coders), Fleiss' kappa (three or
more, on segments every coder coded), Krippendorff's alpha (any number, missing
judgements allowed; nominal, or interval for counts), each with a bootstrap confidence
interval over segments. Disagreements are listed; a resolution is a ``coding`` row
(``action = "resolve"``). A segment's agreed value: a resolution if there is one, else
the coders' common value, else a strict majority (or the one coder's value).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import secrets
import sys
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from . import _charts as c
from . import _rigour as rg
from .analysis import ATTENDING, behaviour, read_registry
from .record import DEFAULT_ROOT, FORGOTTEN, day_files, session_info

PathLike = Union[str, Path]
SCHEME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
CODE = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
PSEUDONYM = re.compile(r"^[A-Z][0-9]{2,}$")
#: What hidden words read as.
HIDDEN = "▒▒▒"
#: Roles that may code.
CODER_ROLES = ("researcher", "owner")


class SchemeError(ValueError):
    """A coding scheme that cannot be used, with every problem found in it."""

    def __init__(self, problems: Sequence[str], path: str = ""):
        self.problems = list(problems)
        super().__init__(f"{path + ': ' if path else ''}" + "; ".join(self.problems))


class CodingRefused(ValueError):
    """A judgement or resolution that cannot be taken (a 400 on the page)."""


# ------------------------------------------------------------------ the scheme
@dataclass
class Code:
    """One code of a scheme: the question a coder answers, what exactly counts, and its
    values (words, or for a count whole numbers from 0 to ``maximum``)."""

    id: str
    question: str
    definition: str
    values: List[str] = field(default_factory=lambda: ["no", "yes"])
    numeric: bool = False                   # a count: whole numbers, interval reliability
    maximum: int = 100

    def accepts(self, value: Any) -> bool:
        """Whether ``value`` is one of this code's values."""
        if self.numeric:
            return isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= self.maximum
        return isinstance(value, str) and value in self.values

    def as_dict(self) -> Dict[str, Any]:
        """The code as JSON, as coders' pages and sheets are given it."""
        return {"id": self.id, "question": self.question, "definition": self.definition,
                "values": [] if self.numeric else self.values, "numeric": self.numeric, "maximum": self.maximum}


@dataclass
class Scheme:
    """A parsed, checked coding scheme: its codes, which sessions it codes, how they are cut
    (a window around anchor rows, fixed ``slices`` of seconds, or whole sessions), what is
    hidden from coders and which state traces they see, with the text it was read from and
    that text's SHA-256."""

    id: str
    version: str
    description: str
    codes: List[Code]
    sessions: Dict[str, Any]
    window: Optional[rg.Window]
    slices: Optional[float]
    hide: List[str]
    show_state: List[str]
    seed: int = 0
    text: str = ""
    sha256: str = ""
    path: str = ""

    def code(self, cid: str) -> Optional[Code]:
        """The code with id ``cid``, or ``None``."""
        return next((code for code in self.codes if code.id == cid), None)


def load_scheme(path: PathLike) -> Scheme:
    """The scheme in the file at ``path``, read and checked (``SchemeError``)."""
    raw = Path(path).read_bytes()
    return parse_scheme(raw.decode("utf-8", "replace"), str(path), rg.sha256(raw))


def parse_scheme(text: str, path: str = "", sha: str = "") -> Scheme:
    """Read and check a scheme's TOML text; ``SchemeError`` with every problem found."""
    try:
        data = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise SchemeError([f"not valid TOML: {error}"], path) from None
    problems: List[str] = []
    for key in sorted(set(data) - {"scheme", "codes", "segments", "blind"}):
        problems.append(f"[{key}] is not a scheme section (scheme, codes, segments, blind)")
    head = data.get("scheme") or {}
    sid = head.get("id")
    if not isinstance(sid, str) or not SCHEME.match(sid):
        problems.append(f"scheme.id must be a short lowercase id (got {sid!r}); coders see it, so it names "
                        "neither a condition nor a protocol")
    version = str(head.get("version", "")).strip()
    if not version:
        problems.append("scheme.version must be given: a changed scheme is a new instrument")
    seed = head.get("seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool):
        problems.append("scheme.seed must be a whole number (it seeds each coder's order)")
        seed = 0
    codes: List[Code] = []
    for index, entry in enumerate(data.get("codes") or []):
        where = f"codes[{index}]"
        if not isinstance(entry, dict):
            problems.append(f"{where} must be a table")
            continue
        for key in sorted(set(entry) - {"id", "question", "definition", "values", "kind", "maximum"}):
            problems.append(f"{where}.{key} is not a code field (id, question, definition, values, kind, maximum)")
        cid = entry.get("id")
        if not isinstance(cid, str) or not CODE.match(cid):
            problems.append(f"{where}.id must be a short lowercase name (touches_mark)")
            continue
        if any(code.id == cid for code in codes):
            problems.append(f"{where}: {cid} is used twice")
        question, definition = entry.get("question"), entry.get("definition")
        if not isinstance(question, str) or not question.strip():
            problems.append(f"codes {cid}: question must ask what the coder judges")
        if not isinstance(definition, str) or not definition.strip():
            problems.append(f"codes {cid}: definition must say exactly what counts (and what does not)")
        kind = entry.get("kind", "category")
        if kind not in ("category", "count"):
            problems.append(f"codes {cid}: kind must be category or count")
        values = entry.get("values", ["no", "yes"])
        if kind == "category" and (not isinstance(values, list) or len(values) < 2
                                   or not all(isinstance(v, str) and v for v in values)
                                   or len(set(values)) != len(values)):
            problems.append(f"codes {cid}: values must be two or more different words")
            values = ["no", "yes"]
        maximum = entry.get("maximum", 100)
        if kind == "count" and (not isinstance(maximum, int) or maximum < 1):
            problems.append(f"codes {cid}: maximum must be a whole number ≥ 1")
            maximum = 100
        codes.append(Code(cid, str(question or "").strip(), str(definition or "").strip(),
                          list(values) if kind == "category" else [], kind == "count", int(maximum)))
    if not codes:
        problems.append("[[codes]] are needed: at least one code")
    segments = data.get("segments") or {}
    if not isinstance(segments, dict):
        problems.append("[segments] must be a table")
        segments = {}
    for key in sorted(set(segments) - {"sessions", "anchor", "start", "end", "until", "max", "slices"}):
        problems.append(f"segments.{key} is not a segments field (sessions, anchor, start, end, until, max, slices)")
    sessions = segments.get("sessions")
    if not isinstance(sessions, dict) or len(set(sessions) & {"study", "protocol", "ids"}) != 1:
        problems.append("segments.sessions must say which sessions are coded: { study = \"<preregistered study>\" }, "
                        "{ protocol = \"name@version\" } or { ids = [\"s-...\"] }")
        sessions = {}
    window = rg.Window.parse(segments, "segments", problems) if "anchor" in segments else None
    slices = segments.get("slices")
    if slices is not None and (isinstance(slices, bool) or not isinstance(slices, (int, float)) or slices < 5):
        problems.append("segments.slices must be a number of seconds, at least 5")
        slices = None
    if window is not None and slices is not None:
        problems.append("segments: give an anchor or slices, not both")
    blind = data.get("blind") or {}
    hide = blind.get("hide", [])
    if not isinstance(hide, list) or not all(isinstance(h, str) and h.strip() for h in hide):
        problems.append("blind.hide must be a list of words or phrases to hide from coders")
        hide = []
    show = blind.get("show_state", ["valence", "arousal"])
    if not isinstance(show, list) or not all(isinstance(s, str) for s in show) or len(show) > 4:
        problems.append("blind.show_state must list at most four state columns to draw")
        show = ["valence", "arousal"]
    for key in sorted(set(blind) - {"hide", "show_state"}):
        problems.append(f"blind.{key} is not a blind field (hide, show_state)")
    if problems:
        raise SchemeError(problems, path)
    return Scheme(sid, version, str(head.get("description", "")).strip(), codes, dict(sessions), window,
                  float(slices) if slices is not None else None, [h.strip() for h in hide], list(show), int(seed),
                  text, sha or rg.sha256(text), path)


# ------------------------------------------------------------------ what the chain holds
@dataclass
class Segment:
    """One segment as the ``prepare`` row records it: its opaque id, the record and session
    it comes from, its window (seconds since the epoch), and the anchor row's seq if it has
    one."""

    id: str
    record: str
    session: str
    start: float
    end: float
    anchor: Optional[int] = None


@dataclass
class Judgement:
    """A coder's judgement (or a resolution) of one segment as the record holds it: who, the
    codes and their values, its row's seq and time, and a note."""

    coder: str
    codes: Dict[str, Any]
    seq: int
    t: float
    note: str = ""


@dataclass
class SchemeState:
    """One scheme as the record holds it: its segments, judgements and resolutions."""

    id: str
    scheme: Optional[Scheme] = None
    shas: set = field(default_factory=set)
    segments: Dict[str, Segment] = field(default_factory=dict)
    judgements: Dict[str, Dict[str, Judgement]] = field(default_factory=dict)
    resolutions: Dict[str, Dict[str, Judgement]] = field(default_factory=dict)
    prepared_by: List[str] = field(default_factory=list)

    def coders(self) -> List[str]:
        """Every coder who has judged a segment of this scheme."""
        return sorted({coder for marks in self.judgements.values() for coder in marks})

    def coders_of(self, segment: str) -> List[str]:
        """The coders who have judged ``segment``."""
        return sorted(self.judgements.get(segment, {}))

    def value(self, segment: str, coder: str, code: str) -> Any:
        """The value ``coder`` gave ``code`` in ``segment`` (their latest judgement), or
        ``None``."""
        judgement = self.judgements.get(segment, {}).get(coder)
        return None if judgement is None else judgement.codes.get(code)

    def consensus(self, segment: str, code: str) -> Any:
        """The agreed value: resolved, unanimous, a strict majority, or the one coder's."""
        resolved = self.resolutions.get(segment, {}).get(code)
        if resolved is not None:
            return resolved.codes.get(code)
        values = [j.codes.get(code) for j in self.judgements.get(segment, {}).values() if j.codes.get(code) is not None]
        if not values:
            return None
        counts = Counter(json.dumps(v) for v in values).most_common()
        if len(counts) == 1 or counts[0][1] > len(values) / 2:
            return json.loads(counts[0][0])
        return None

    def order_for(self, coder: str) -> List[str]:
        """This coder's order: every segment, shuffled by the scheme's seed and the coder."""
        seed = int(rg.sha256(f"{self.scheme.seed if self.scheme else 0}:{self.id}:{coder}")[:16], 16)
        ids = list(self.segments)
        random.Random(seed).shuffle(ids)
        return ids

    def done_by(self, coder: str) -> int:
        """How many segments ``coder`` has judged."""
        return sum(1 for marks in self.judgements.values() if coder in marks)

    def next_for(self, coder: str) -> Optional[str]:
        """The next segment in ``coder``'s own order that they have not judged, or ``None``
        when they are done."""
        return next((sid for sid in self.order_for(coder) if coder not in self.judgements.get(sid, {})), None)


class CodingIndex:
    """Every scheme's ``coding`` rows in a record, read once and then only what was
    appended since (a day file rewritten by forgetting is read again in full)."""

    def __init__(self, root: PathLike = DEFAULT_ROOT):
        self.root = Path(root)
        self.schemes: Dict[str, SchemeState] = {}
        self._seen: Dict[str, Tuple[int, int]] = {}            # day file -> (inode, bytes read)
        self.refresh()

    def refresh(self) -> "CodingIndex":
        """Read what was appended to the record's day files since the last read; when a day
        file was replaced or shrank (forgetting rewrites them), everything is read again."""
        files = day_files(self.root)
        stats = {p.name: p.stat() for p in files}
        if any(name not in stats or stats[name].st_ino != ino or stats[name].st_size < done
               for name, (ino, done) in self._seen.items()):
            self.schemes, self._seen = {}, {}
        for path in files:
            ino, done = self._seen.get(path.name, (stats[path.name].st_ino, 0))
            if done >= stats[path.name].st_size:
                continue
            with path.open("rb") as handle:
                handle.seek(done)
                for line in handle:
                    if not line.endswith(b"\n"):
                        break
                    done += len(line)
                    if b'"kind":"coding"' not in line and b"[coding] " not in line:
                        continue
                    try:
                        row = rg._parse_tagged(json.loads(line), "coding")
                    except json.JSONDecodeError:
                        continue
                    if row is not None:
                        self._take(row)
            self._seen[path.name] = (ino, done)
        return self

    def _take(self, row: Dict[str, Any]) -> None:
        """Fold one ``coding`` row into its scheme's state: a ``prepare`` row's scheme text
        and segments (a segment id already known keeps its first window), or a judgement (a
        coder's latest counts) or a resolution (per code)."""
        data = row.get("data") or {}
        sid = data.get("scheme")
        if not isinstance(sid, str):
            return
        state = self.schemes.setdefault(sid, SchemeState(sid))
        action = data.get("action")
        who = str(row.get("who") or "")
        if action == "prepare":
            text = data.get("scheme_text")
            if isinstance(text, str):
                try:
                    state.scheme = parse_scheme(text, f"{sid} (from the record)", data.get("scheme_sha256", ""))
                except SchemeError:
                    pass
            if data.get("scheme_sha256"):
                state.shas.add(str(data["scheme_sha256"]))
            for item in data.get("segments") or []:
                try:
                    segment = Segment(str(item["id"]), str(item["record"]), str(item["session"]),
                                      float(item["start"]), float(item["end"]), item.get("anchor"))
                except (KeyError, TypeError, ValueError):
                    continue
                state.segments.setdefault(segment.id, segment)
            state.prepared_by.append(who)
        elif action in ("judge", "resolve") and isinstance(data.get("segment"), str) \
                and isinstance(data.get("codes"), dict):
            note = data.get("note") if isinstance(data.get("note"), str) else ""
            mark = Judgement(who, dict(data["codes"]), int(row["seq"]), float(row["t"]), note)
            if action == "judge":
                state.judgements.setdefault(data["segment"], {})[who] = mark
            else:
                for code in mark.codes:
                    state.resolutions.setdefault(data["segment"], {})[code] = mark


# ------------------------------------------------------------------ preparing
def _sessions_for(scheme: Scheme, records: rg.Records) -> List[Tuple[str, Path, Dict[str, Any]]]:
    """The ended sessions the scheme codes, as ``(record label, record root, session
    info)``: a preregistered study's (``study_sessions``), a protocol's, or the ids it
    names."""
    chosen = scheme.sessions
    out = []
    if "study" in chosen:
        from .prereg import study_sessions

        for status in study_sessions(str(chosen["study"]), records):
            out.append((status.record, status.root, status.info))
    else:
        wanted_ids = set(chosen.get("ids") or [])
        for root in records.roots:
            begun = rg.chained_begins(root)                  # the chain's protocol, not the file's
            for info in (rg.as_chained(filed, begun)[0] for filed in rg.sessions_of(root)):
                if ("ids" in chosen and info["id"] in wanted_ids) or \
                        ("protocol" in chosen and rg.protocol_matches(str(chosen["protocol"]), info.get("protocol"))):
                    out.append((records.label(root), root, info))
    return [item for item in out if item[2].get("ended") is not None]


def cut(scheme: Scheme, info: Dict[str, Any], rows: Sequence[Dict[str, Any]]) -> List[Tuple[float, float, Optional[int]]]:
    """The segments of one session, as (start, end, anchor seq)."""
    if scheme.window is not None:
        return scheme.window.spans(rows, info)
    started = float(info["started"])
    ended = float(info["ended"]) if info.get("ended") is not None else (float(rows[-1]["t"]) if rows else started)
    if scheme.slices:
        out, t = [], started
        while t < ended - 1e-9:
            out.append((t, min(t + scheme.slices, ended), None))
            t += scheme.slices
        return out
    return [(started, ended, None)]


def prepare(scheme: Union[Scheme, PathLike], records: Union[rg.Records, PathLike] = DEFAULT_ROOT,
            writer: Optional[rg.RowWriter] = None, who: str = "",
            log=print) -> Dict[str, Any]:
    """Cut the scheme's sessions into segments not prepared before and write them, with
    their opaque ids, in a ``coding`` row. Returns the row's data (``segments`` may be
    empty: nothing new)."""
    scheme = scheme if isinstance(scheme, Scheme) else load_scheme(scheme)
    records = records if isinstance(records, rg.Records) else rg.Records.find(records, experiments=True)
    if who and not PSEUDONYM.match(who):
        raise CodingRefused(f"--who must be a pseudonym such as R01 (got {who!r})")
    index = CodingIndex(records.main)
    state = index.schemes.get(scheme.id)
    if state is not None and scheme.sha256 not in state.shas:
        log(f"note: {scheme.id} was prepared before from another version of its file; segments prepared now "
            "carry this one's SHA-256 (the study report lists both)")
    known = {(s.record, s.session, round(s.start, 3), round(s.end, 3)) for s in (state.segments.values() if state else [])}
    taken = set(state.segments) if state else set()
    new = []
    for label, root, info in _sessions_for(scheme, records):
        rows = rg.session_rows(root, info)
        for start, end, anchor in cut(scheme, info, rows):
            key = (label, info["id"], round(start, 3), round(end, 3))
            if key in known or end - start < 1e-6:
                continue
            ident = secrets.token_hex(4)
            while ident in taken:
                ident = secrets.token_hex(4)
            taken.add(ident)
            known.add(key)
            new.append({"id": ident, "record": label, "session": info["id"], "start": round(start, 6),
                        "end": round(end, 6), "anchor": anchor})
    leaks = [code.id for code in scheme.codes
             for term in _hidden_terms(scheme, {}, [], extra=False) if term and _covers(code.definition, term)]
    if leaks:
        log(f"note: the definitions of {sorted(set(leaks))} hold words the scheme hides from coders")
    data = {"action": "prepare", "scheme": scheme.id, "scheme_sha256": scheme.sha256, "scheme_text": scheme.text,
            "segments": new}
    if new:
        row = (writer or rg.RowWriter(records.main, log=log)).write("coding", data, who=who)
        data["seq"], data["hash"] = row.get("seq"), row.get("hash")
    return data


# ------------------------------------------------------------------ judging
def coder_allowed(root: PathLike, coder: str) -> Tuple[bool, str]:
    """A coder is named by pseudonym; with a registry, one of a researcher or the owner
    who has not withdrawn."""
    if not isinstance(coder, str) or not PSEUDONYM.match(coder):
        return False, "a coder is named by pseudonym (R01), never by name"
    registry = read_registry(root)
    if not registry:
        return True, ""
    entry = next((e for e in registry.values() if e.get("pseudonym") == coder), None)
    if entry is None:
        return False, f"{coder} is not in the participants registry"
    if entry.get("withdrawn"):
        return False, f"{coder} has withdrawn"
    if entry.get("role") not in CODER_ROLES:
        return False, f"{coder} is a {entry.get('role')}: researchers and the owner code"
    return True, ""


def _checked(state: SchemeState, coder: str, segment: str, codes: Dict[str, Any], root: PathLike,
             partial: bool) -> Dict[str, Any]:
    """A judgement's or resolution's ``codes``, checked: the coder may code, the scheme and
    segment exist, and every value is one of its code's (a count given as digits taken as a
    number). Unless ``partial``, every code of the scheme must be judged at once. The
    cleaned codes; ``CodingRefused`` otherwise."""
    ok, why = coder_allowed(root, coder)
    if not ok:
        raise CodingRefused(why)
    if state.scheme is None:
        raise CodingRefused(f"the scheme {state.id} is not prepared in this record")
    if segment not in state.segments:
        raise CodingRefused(f"no segment {segment!r} in {state.id}")
    if not isinstance(codes, dict) or not codes:
        raise CodingRefused("codes must be {code: value}")
    clean = {}
    for cid, value in codes.items():
        code = state.scheme.code(cid)
        if code is None:
            raise CodingRefused(f"{state.id} has no code {cid!r}")
        if code.numeric and isinstance(value, str) and value.strip().isdigit():
            value = int(value)
        if not code.accepts(value):
            raise CodingRefused(f"{cid}: {value!r} is not one of its values "
                                f"({'0..' + str(code.maximum) if code.numeric else code.values})")
        clean[cid] = value
    missing = [code.id for code in state.scheme.codes if code.id not in clean]
    if missing and not partial:
        raise CodingRefused(f"every code is judged at once; missing: {missing}")
    return clean


def judge(state: SchemeState, coder: str, segment: str, codes: Dict[str, Any], root: PathLike,
          writer: Optional[rg.RowWriter] = None, note: str = "", seconds: Optional[float] = None) -> Dict[str, Any]:
    """A coder's judgement of one segment, as a ``coding`` row."""
    clean = _checked(state, coder, segment, codes, root, partial=False)
    data: Dict[str, Any] = {"action": "judge", "scheme": state.id, "scheme_sha256": state.scheme.sha256,
                            "segment": segment, "codes": clean}
    if note.strip():
        data["note"] = note.strip()[:2000]
    if seconds is not None and math.isfinite(seconds) and seconds >= 0:
        data["seconds"] = round(float(seconds), 1)
    return (writer or rg.RowWriter(root)).write("coding", data, who=coder)


def resolve(state: SchemeState, who: str, segment: str, codes: Dict[str, Any], root: PathLike,
            writer: Optional[rg.RowWriter] = None, note: str = "") -> Dict[str, Any]:
    """A disagreement settled: the agreed value of some codes of one segment."""
    clean = _checked(state, who, segment, codes, root, partial=True)
    data: Dict[str, Any] = {"action": "resolve", "scheme": state.id, "segment": segment, "codes": clean}
    if note.strip():
        data["note"] = note.strip()[:2000]
    return (writer or rg.RowWriter(root)).write("coding", data, who=who)


# ------------------------------------------------------------------ reliability
def cohen_kappa(pairs: Sequence[Tuple[Any, Any]]) -> float:
    """Cohen's kappa for two coders over the units both coded."""
    pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
    if len(pairs) < 2:
        return float("nan")
    n = len(pairs)
    agree = sum(1 for x, y in pairs if x == y) / n
    first, second = Counter(json.dumps(x) for x, _ in pairs), Counter(json.dumps(y) for _, y in pairs)
    chance = sum(first[k] * second[k] for k in first) / (n * n)
    if chance >= 1 - 1e-12:
        return float("nan")
    return (agree - chance) / (1 - chance)


def fleiss_kappa(table: Sequence[Sequence[int]]) -> float:
    """Fleiss' kappa from an N × k table of how many coders put each unit in each
    category (every unit rated by the same number of coders)."""
    counts = np.asarray(table, dtype=float)
    if counts.ndim != 2 or counts.shape[0] < 2:
        return float("nan")
    raters = counts.sum(axis=1)
    if np.any(raters != raters[0]) or raters[0] < 2:
        return float("nan")
    m, units = raters[0], counts.shape[0]
    agreement = ((counts ** 2).sum(axis=1) - m) / (m * (m - 1))
    shares = counts.sum(axis=0) / (units * m)
    chance = float((shares ** 2).sum())
    if chance >= 1 - 1e-12:
        return float("nan")
    return float((agreement.mean() - chance) / (1 - chance))


def krippendorff_alpha(units: Sequence[Sequence[Any]], metric: str = "nominal") -> float:
    """Krippendorff's alpha: each unit is the values its coders gave (None: not coded);
    units with fewer than two values are not pairable and left out. ``metric``:
    ``nominal`` or ``interval`` (numbers)."""
    pairable = [[v for v in unit if v is not None] for unit in units]
    pairable = [unit for unit in pairable if len(unit) >= 2]
    if not pairable:
        return float("nan")
    values = sorted({json.dumps(v) for unit in pairable for v in unit})
    where = {v: i for i, v in enumerate(values)}
    k = len(values)
    coincidence = np.zeros((k, k))
    for unit in pairable:
        counts = Counter(where[json.dumps(v)] for v in unit)
        for a, n_a in counts.items():
            for b, n_b in counts.items():
                coincidence[a, b] += n_a * (n_b - (a == b)) / (len(unit) - 1)
    totals = coincidence.sum(axis=1)
    n = totals.sum()
    if metric == "interval":
        numbers = np.asarray([float(json.loads(v)) for v in values])
        delta = (numbers[:, None] - numbers[None, :]) ** 2
    else:
        delta = 1.0 - np.eye(k)
    expected = float((np.outer(totals, totals) * delta).sum()) / (n - 1)
    if expected <= 1e-12:
        return float("nan")
    return float(1 - (coincidence * delta).sum() / expected)


@dataclass
class Disagreement:
    """Coders who gave one segment different values for one code, and the resolution if
    there is one."""

    segment: str
    code: str
    values: Dict[str, Any]
    resolved: Any = None


@dataclass
class ReliabilityStats:
    """How far the coders agree on one code: raw pairwise agreement, Krippendorff's alpha
    (with its metric), Cohen's kappa with two coders, Fleiss' kappa with three or more, each
    with its bootstrap interval over segments, and the disagreements."""

    code: str
    coders: List[str]
    segments: int
    paired: int                          # segments with two or more judgements
    agreement: float
    alpha: float
    alpha_ci: Tuple[float, float]
    cohen: Optional[float] = None
    cohen_ci: Tuple[float, float] = (float("nan"), float("nan"))
    fleiss: Optional[float] = None
    fleiss_ci: Tuple[float, float] = (float("nan"), float("nan"))
    metric: str = "nominal"
    disagreements: List[Disagreement] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        """The statistics as JSON (a value that is not finite becomes ``null``)."""
        out = dict(self.__dict__)
        out["disagreements"] = [d.__dict__ for d in self.disagreements]
        return _finite(out)


def _finite(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def reliability(state: SchemeState, code: str, segments: Optional[Sequence[str]] = None, seed: int = 0,
                draws: int = 2000, level: float = 0.95) -> ReliabilityStats:
    """How far the coders agree on one code over ``segments`` (default: all)."""
    scheme_code = state.scheme.code(code) if state.scheme else None
    metric = "interval" if scheme_code is not None and scheme_code.numeric else "nominal"
    ids = [s for s in (segments if segments is not None else list(state.segments)) if s in state.segments]
    coders = sorted({coder for sid in ids for coder in state.judgements.get(sid, {})
                     if state.value(sid, coder, code) is not None})
    matrix = [[state.value(sid, coder, code) for coder in coders] for sid in ids]
    units = [row for row in matrix if sum(v is not None for v in row) >= 2]
    pairs_agree = pairs_all = 0
    for row in units:
        present = [v for v in row if v is not None]
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                pairs_all += 1
                pairs_agree += present[i] == present[j]
    stats = ReliabilityStats(code, coders, len(ids), len(units),
                             pairs_agree / pairs_all if pairs_all else float("nan"),
                             krippendorff_alpha(units, metric), (float("nan"), float("nan")), metric=metric)
    units_array = units
    stats.alpha_ci = rg.bootstrap(lambda idx: krippendorff_alpha([units_array[i] for i in idx], metric),
                                  len(units_array), draws, seed, level)[:2]
    if len(coders) == 2:
        both = [(row[0], row[1]) for row in matrix if row[0] is not None and row[1] is not None]
        stats.cohen = cohen_kappa(both)
        stats.cohen_ci = rg.bootstrap(lambda idx: cohen_kappa([both[i] for i in idx]), len(both), draws,
                                      seed + 1, level)[:2]
    elif len(coders) >= 3:
        complete = [row for row in matrix if all(v is not None for v in row)]
        categories = sorted({json.dumps(v) for row in complete for v in row})
        table = [[sum(1 for v in row if json.dumps(v) == cat) for cat in categories] for row in complete]
        stats.fleiss = fleiss_kappa(table)
        stats.fleiss_ci = rg.bootstrap(lambda idx: fleiss_kappa([table[i] for i in idx]), len(table), draws,
                                       seed + 2, level)[:2]
    for sid, row in zip(ids, matrix):
        present = {coder: v for coder, v in zip(coders, row) if v is not None}
        if len({json.dumps(v) for v in present.values()}) > 1:
            resolved = state.resolutions.get(sid, {}).get(code)
            stats.disagreements.append(Disagreement(sid, code, present,
                                                    None if resolved is None else resolved.codes.get(code)))
    return stats


# ------------------------------------------------------------------ what a coder sees
def _covers(text: str, term: str) -> bool:
    return bool(re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", text or "", re.IGNORECASE))


def _hidden_terms(scheme: Scheme, info: Dict[str, Any], rows: Sequence[Dict[str, Any]], extra: bool = True) -> List[str]:
    """Words a coder must not see: the scheme's, and (``extra``) whatever names the
    session or its condition: its title and protocol, its markers' labels, the scenarios
    and protocol steps it ran and their arguments, its meta, and the scheme's study."""
    terms = set(scheme.hide)
    if extra:
        protocol = str(info.get("protocol") or "")
        terms |= {str(info.get("title") or ""), protocol, protocol.partition("@")[0], str(info.get("id") or "")}
        for value in (info.get("meta") or {}).values():
            if isinstance(value, str):
                terms.add(value)
        if "study" in scheme.sessions:
            terms.add(str(scheme.sessions["study"]))
        for row in rows:
            data = row.get("data") or {}
            kind = row.get("kind")
            if kind == "marker":
                terms.add(str(data.get("label") or ""))
            elif kind in ("scenario", "protocol.step", "perturbation"):
                for key in ("name", "kind", "protocol", "label", "title", "notes", "text", "stream"):
                    if isinstance(data.get(key), str):
                        terms.add(data[key])
                args = data.get("args") if isinstance(data.get("args"), dict) else {}
                for value in args.values():
                    if isinstance(value, str):
                        terms.add(value)
    out = set()
    for term in terms:
        term = " ".join(str(term).split())
        if len(term) < 3 or term == FORGOTTEN:
            continue
        out |= {term, term.replace("_", " "), term.replace("-", " "), term.replace("_", "-")}
    return sorted(out, key=len, reverse=True)


class _Hider:
    """Replaces each of the hidden terms in a text with ``HIDDEN``, as whole words, case
    aside."""

    def __init__(self, terms: Sequence[str]):
        self.pattern = (re.compile(r"(?<!\w)(?:" + "|".join(re.escape(t) for t in terms) + r")(?!\w)", re.IGNORECASE)
                        if terms else None)

    def __call__(self, text: Any) -> str:
        text = "" if text is None else str(text)
        return self.pattern.sub(HIDDEN, text) if self.pattern is not None else text


def replay_of(root: Path, info: Dict[str, Any], rows: Sequence[Dict[str, Any]], segment: Segment) -> Optional[Dict[str, Any]]:
    """A ``replay`` row for the session (``data``: ``url`` or ``path``, and ``start``, the
    time the replay begins, if not the session's): where it is and the segment's offset."""
    found = None
    for row in rows:
        if row.get("kind") == "replay":
            found = row
    if found is None:
        for row in rg.tagged(root, "replay"):
            if (row.get("data") or {}).get("session") == info["id"]:
                found = row
    if found is None:
        return None
    data = found.get("data") or {}
    begins = data.get("start") if isinstance(data.get("start"), (int, float)) else info.get("started")
    return {"url": data.get("url"), "path": data.get("path"),
            "offset": max(0.0, segment.start - float(begins or segment.start))}


def blind_view(state: SchemeState, segment_id: str, records: rg.Records, position: Optional[int] = None,
               total: Optional[int] = None) -> Dict[str, Any]:
    """What a coder sees of one segment, and nothing else (module docstring)."""
    from .export import Pseudonymiser

    segment = state.segments[segment_id]
    root = records.by_label().get(segment.record)
    if root is None:
        raise KeyError(f"segment {segment_id}'s record {segment.record} is not here")
    info = session_info(root, segment.session)
    every = rg.session_rows(root, info)
    rows = rg.within(every, segment.start, segment.end)
    hide = _Hider(_hidden_terms(state.scheme, info, every))
    # People as the analysis counts them (analysis.ResearchData.people): who spoke (not a film),
    # whom it spoke to, who marked or noted; not an action's target, which is mostly a thing.
    people = [str((r.get("data") or {}).get("speaker") or r.get("who") or "") for r in every
              if r.get("kind") == "heard" and not (r.get("data") or {}).get("media")]
    people += [str((r.get("data") or {}).get("to") or "") for r in every if r.get("kind") == "said"]
    people += [str(r.get("who") or "") for r in every if r.get("kind") in ("note", "marker", "session.begin")]
    people += [str(p.get("name") or "") for p in (info.get("participants") or []) if isinstance(p, dict)]
    names = Pseudonymiser(read_registry(records.main), people)

    def clean(text: Any) -> str:
        return hide(names.text(text if isinstance(text, str) else "" if text is None else str(text)))

    at = lambda row: round(float(row["t"]) - segment.start, 1)          # noqa: E731
    lines, actions, context, trace = [], [], [], {"offsets": [], "series": {}}
    attention: List[Dict[str, Any]] = []
    columns = list(state.scheme.show_state) if state.scheme else ["valence", "arousal"]
    previous = None
    for row in rows:
        data, kind = row.get("data") or {}, row.get("kind")
        if kind == "heard":
            film = bool(data.get("media"))
            lines.append({"at": at(row), "kind": "film" if film else "heard",
                          "from": "film" if film else clean(data.get("speaker") or row.get("who") or "someone"),
                          "to": clean(data.get("to") or ""), "words": clean(data.get("text"))})
        elif kind == "said":
            lines.append({"at": at(row), "kind": "thought" if data.get("kind") == "thought" else "said",
                          "from": "the being", "to": clean(data.get("to") or ""), "words": clean(data.get("text"))})
        elif kind == "action":
            what = behaviour(data.get("verb"), data.get("move"), data.get("turn"))
            if what == "none":
                continue
            target = clean(data.get("target") or "")
            if previous is not None and previous["what"] == what and previous["target"] == target:
                previous["times"] += 1
                continue
            previous = {"at": at(row), "what": what, "target": target, "times": 1}
            actions.append(previous)
        elif kind == "state":
            trace["offsets"].append(at(row))
            for column in columns:
                value = rg.get_path(data, column)
                trace["series"].setdefault(column, []).append(
                    float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None)
            now = {k: clean(data.get(k) or "") for k in ("place", "holding", "posture")}
            if not context or any(context[-1][k] != v for k, v in now.items()):
                context.append({"at": at(row), **now})
            for key in ATTENDING:
                value = data.get(key)
                if not isinstance(value, str) or not value.strip():
                    continue
                value = clean(value)
                run = next((r for r in reversed(attention) if r["field"] == key), None)
                if run is not None and run["value"] == value and run["open"]:
                    run["to"] = at(row)
                else:
                    if run is not None:
                        run["open"] = False
                    attention.append({"field": key, "value": value, "from": at(row), "to": at(row), "open": True})
    replay = replay_of(root, info, every, segment)
    for run in attention:
        run.pop("open", None)
    return {"segment": segment_id, "position": position, "of": total,
            "duration_s": round(segment.end - segment.start, 1), "lines": lines, "actions": actions,
            "state": trace, "context": context, "attention": attention, "replay": replay is not None and bool(replay.get("url")
                                                                                     or replay.get("path"))}


def segment_html(view: Dict[str, Any]) -> str:
    """One segment as coders see it (every text escaped)."""
    where = (f"Segment {view['position']} of {view['of']}" if view.get("position") else "Segment")
    head = (f'<h2>{c.esc(where)}</h2><p class="sub">Segment <span class="mono">{c.esc(view["segment"])}</span> · '
            f'{c.esc(c.duration(view["duration_s"]))} · times are from the segment\'s start. What session or '
            f'condition it comes from is not shown.</p>')
    lines = [[f"+{line['at']:.1f} s", line["from"], line["to"], line["words"],
              {"thought": "thought", "film": "film"}.get(line["kind"], "")] for line in view["lines"]]
    acts = [[f"+{a['at']:.1f} s", a["what"], a["target"], f"×{a['times']}" if a["times"] > 1 else ""]
            for a in view["actions"]]
    context = [[f"+{x['at']:.1f} s", x["place"], x["holding"], x["posture"]] for x in view["context"]]
    looked = [[f"+{r['from']:.1f} s", f"+{r['to']:.1f} s", r["field"].replace("_", " "), r["value"]]
              for r in view.get("attention", [])]
    trace = view["state"]
    chart = ""
    if trace["offsets"] and trace["series"]:
        chart = c.line_chart("Its inside", "State samples through the segment.", trace["offsets"],
                             [(name, values) for name, values in trace["series"].items()], x_kind="offset",
                             height=160)
    replay = ('<p><button type="button" class="replay" data-segment="' + c.esc(view["segment"])
              + '">Open the replay at this segment</button></p>') if view.get("replay") else ""
    return (f'<section class="card segment" data-segment="{c.esc(view["segment"])}">{head}{replay}'
            '<h3 class="sub">Words</h3>'
            + c.table(["at", "from", "to", "words", ""], lines, time_columns=[0], scroll=True,
                      empty="Nothing was heard or said.")
            + '<h3 class="sub" style="margin-top:12px">What it did</h3>'
            + c.table(["at", "action", "toward", ""], acts, time_columns=[0], scroll=True,
                      empty="It did nothing but stand or sit.")
            + '<h3 class="sub" style="margin-top:12px">Where it was</h3>'
            + c.table(["from", "place", "holding", "posture"], context, time_columns=[0], empty="No state samples.")
            + ('<h3 class="sub" style="margin-top:12px">What it attended to (state samples)</h3>'
               + c.table(["from", "to", "", "what"], looked, time_columns=[0, 1], scroll=True) if looked else "")
            + chart + "</section>")


def codes_form_html(scheme: Scheme, segment: str, mine: Optional[Dict[str, Any]] = None) -> str:
    """The questions for one segment, as a form (the offline sheet's)."""
    parts = []
    for code in scheme.codes:
        name = f"{segment}:{code.id}"
        chosen = (mine or {}).get(code.id)
        if code.numeric:
            field_html = (f'<input type="number" min="0" max="{code.maximum}" name="{c.esc(name)}" '
                          f'value="{c.esc("" if chosen is None else chosen)}">')
        else:
            field_html = " ".join(
                f'<label><input type="radio" name="{c.esc(name)}" value="{c.esc(v)}"'
                f'{" checked" if chosen == v else ""}> {c.esc(v)}</label>' for v in code.values)
        parts.append(f'<fieldset class="code"><legend>{c.esc(code.question)}</legend>'
                     f'<p class="sub">{c.esc(code.definition)}</p>{field_html}</fieldset>')
    parts.append(f'<label class="sub">Note (optional) <textarea name="{c.esc(segment)}:note" rows="2"></textarea>'
                 '</label>')
    return f'<form class="codes" data-segment="{c.esc(segment)}">{"".join(parts)}</form>'


CODING_STYLE = """
fieldset.code { border: 1px solid var(--ring); border-radius: 10px; margin: 8px 0; padding: 8px 12px; }
fieldset.code legend { font-weight: 600; padding: 0 4px; }
fieldset.code label { margin-right: 14px; white-space: nowrap; }
textarea, input[type=number], input[type=text], input[type=password], select { font: inherit; color: var(--ink); background: var(--surface);
  border: 1px solid var(--axis); border-radius: 8px; padding: 4px 8px; }
textarea { width: 100%; }
"""


def sheet(state: SchemeState, coder: str, records: rg.Records) -> str:
    """A coder's whole set of segments, in their order, as one offline page with a form;
    "Save my judgements" downloads them as JSON for ``coding import``."""
    order = state.order_for(coder)
    body = [f'<header class="top"><div><div class="eyebrow">Blind coding</div><h1>Coding sheet for {c.esc(coder)}</h1>'
            f'<p class="meta">Scheme {c.esc(state.id)} version {c.esc(state.scheme.version)} · {len(order)} segments, '
            f'in an order of your own. Judge each one on what it shows; nothing says where it came from.</p></div>'
            f'<button id="theme" type="button" aria-label="Switch between light and dark">Dark</button></header>']
    if state.scheme.description:
        hide = _Hider(_hidden_terms(state.scheme, {}, [], extra=False))
        body.append(f'<section class="card"><h2>What you are coding</h2><p>{c.esc(hide(state.scheme.description))}</p>'
                    + c.table(["code", "question", "definition"],
                              [[k.id, k.question, k.definition] for k in state.scheme.codes]) + "</section>")
    for position, sid in enumerate(order, 1):
        view = blind_view(state, sid, records, position, len(order))
        view["replay"] = False                         # the replay is opened from the coding page
        mine = state.judgements.get(sid, {}).get(coder)
        shown = segment_html(view)
        body.append(shown[:-len("</section>")] + codes_form_html(state.scheme, sid, mine.codes if mine else None)
                    + "</section>")
    body.append('<p><button id="save" type="button">Save my judgements</button> <span id="said" class="muted"></span></p>')
    script = ("<script>(() => { const coder = " + c.script_json(coder) + ", scheme = " + c.script_json(state.id)
              + ", sha = " + c.script_json(state.scheme.sha256) + """;
  document.getElementById('save').addEventListener('click', () => {
    const out = [];
    for (const form of document.querySelectorAll('form.codes')) {
      const segment = form.dataset.segment, codes = {}; let note = '';
      for (const el of form.elements) {
        if (!el.name) continue;
        const key = el.name.slice(segment.length + 1);
        if (key === 'note') { note = el.value; continue; }
        if (el.type === 'radio' && !el.checked) continue;
        if (el.value === '') continue;
        codes[key] = el.type === 'number' ? Number(el.value) : el.value;
      }
      if (Object.keys(codes).length) out.push({ segment, codes, note });
    }
    const blob = new Blob([JSON.stringify({ scheme, scheme_sha256: sha, coder, judgements: out }, null, 1)], { type: 'application/json' });
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = coder + '-' + scheme + '-judgements.json'; a.click();
    document.getElementById('said').textContent = out.length + ' segment(s) saved to a file: give it to whoever runs coding import.';
  });
})();</script>""")
    html = c.page(f"Blind coding — {state.id} — {coder}", "".join(body))
    return html.replace("</style>", CODING_STYLE + "</style>", 1).replace("</body>", script + "</body>", 1)


def import_judgements(path: PathLike, root: PathLike = DEFAULT_ROOT, writer: Optional[rg.RowWriter] = None) -> int:
    """Write the judgements a coder saved from their sheet; how many."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    index = CodingIndex(root)
    state = index.schemes.get(str(data.get("scheme")))
    if state is None:
        raise CodingRefused(f"no scheme {data.get('scheme')!r} is prepared in {root}")
    if data.get("scheme_sha256") and data["scheme_sha256"] not in state.shas:
        raise CodingRefused("the sheet was made from another version of the scheme")
    writer = writer or rg.RowWriter(root)
    count = 0
    for item in data.get("judgements") or []:
        judge(state, str(data.get("coder")), str(item.get("segment")), item.get("codes") or {}, root, writer,
              note=str(item.get("note") or ""))
        count += 1
    return count


# ------------------------------------------------------------------ the command
def _state(root: Path, scheme: str) -> SchemeState:
    sid = load_scheme(scheme).id if Path(scheme).is_file() else scheme
    state = CodingIndex(root).schemes.get(sid)
    if state is None or state.scheme is None:
        raise SystemExit(f"{sid} is not prepared in {root} (python -m brain.research.coding prepare SCHEME)")
    return state


def describe_reliability(stats: ReliabilityStats) -> str:
    """One code's reliability in one line, as ``reliability`` prints it."""
    def ci(pair):
        return f"[{_f(pair[0])}, {_f(pair[1])}]"
    parts = [f"{stats.code}: {stats.paired} of {stats.segments} segments coded by 2+ of {len(stats.coders)} coders "
             f"({', '.join(stats.coders)}); agreement {_f(stats.agreement)}; Krippendorff's alpha ({stats.metric}) "
             f"{_f(stats.alpha)} {ci(stats.alpha_ci)}"]
    if stats.cohen is not None:
        parts.append(f"Cohen's kappa {_f(stats.cohen)} {ci(stats.cohen_ci)}")
    if stats.fleiss is not None:
        parts.append(f"Fleiss' kappa {_f(stats.fleiss)} {ci(stats.fleiss_ci)}")
    open_ = sum(1 for d in stats.disagreements if d.resolved is None)
    parts.append(f"{len(stats.disagreements)} disagreement(s), {open_} unresolved")
    return "; ".join(parts)


def _f(value: Optional[float]) -> str:
    return "–" if value is None or not math.isfinite(value) else f"{value:.3f}"


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line (the module docstring)."""
    parser = argparse.ArgumentParser(prog="python -m brain.research.coding", description="Blind coding of sessions.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the life's record")
    parser.add_argument("--life", default=None, help=f"the life's research API, if it is writing (default {rg.LIFE})")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate", help="check a scheme file").add_argument("scheme")
    prep = sub.add_parser("prepare", help="cut the scheme's sessions into segments for coding")
    prep.add_argument("scheme")
    prep.add_argument("--who", default="", help="your pseudonym")
    for name, text in (("status", "progress per coder"), ("reliability", "agreement between coders"),
                       ("disagreements", "segments the coders disagree on")):
        sub.add_parser(name, help=text).add_argument("scheme")
    one = sub.add_parser("judge", help="one judgement: SCHEME SEGMENT code=value ...")
    one.add_argument("scheme")
    one.add_argument("segment")
    one.add_argument("codes", nargs="+")
    one.add_argument("--coder", required=True)
    one.add_argument("--note", default="")
    res = sub.add_parser("resolve", help="settle a disagreement: SCHEME SEGMENT code=value ...")
    res.add_argument("scheme")
    res.add_argument("segment")
    res.add_argument("codes", nargs="+")
    res.add_argument("--who", required=True)
    res.add_argument("--note", default="")
    sh = sub.add_parser("sheet", help="a coder's offline coding sheet (HTML)")
    sh.add_argument("scheme")
    sh.add_argument("--coder", required=True)
    sh.add_argument("--out", type=Path, required=True)
    imp = sub.add_parser("import", help="write the judgements saved from a sheet")
    imp.add_argument("file", type=Path)
    args = parser.parse_args(argv)
    writer = rg.RowWriter(args.root, life=args.life, log=print)
    try:
        if args.command == "validate":
            scheme = load_scheme(args.scheme)
            print(f"{scheme.id} version {scheme.version}: {len(scheme.codes)} codes; sha256 {scheme.sha256}")
            return 0
        if args.command == "prepare":
            done = prepare(args.scheme, rg.Records.find(args.root, experiments=True), writer, who=args.who)
            print(f"{done['scheme']}: {len(done['segments'])} new segment(s)"
                  + (f" (seq {done.get('seq')})" if done["segments"] else ": nothing new to prepare"))
            return 0
        if args.command == "import":
            print(f"{import_judgements(args.file, args.root, writer)} judgement(s) written")
            return 0
        state = _state(args.root, args.scheme)
        if args.command == "sheet":
            ok, why = coder_allowed(args.root, args.coder)
            if not ok:
                raise CodingRefused(why)
            args.out.write_text(sheet(state, args.coder, rg.Records.find(args.root, experiments=True)),
                                encoding="utf-8")
            print(f"wrote {args.out}: {len(state.segments)} segments for {args.coder}")
            return 0
        if args.command == "status":
            print(f"{state.id} version {state.scheme.version}: {len(state.segments)} segments")
            for coder in state.coders():
                print(f"  {coder}: {state.done_by(coder)} coded")
            return 0
        if args.command in ("reliability", "disagreements"):
            for code in state.scheme.codes:
                stats = reliability(state, code.id)
                if args.command == "reliability":
                    print(describe_reliability(stats))
                else:
                    for d in stats.disagreements:
                        print(f"{d.segment} {d.code}: " + ", ".join(f"{k} {v}" for k, v in d.values.items())
                              + (f" -> resolved {d.resolved}" if d.resolved is not None else ""))
            return 0
        codes = dict(item.split("=", 1) for item in args.codes)
        if args.command == "judge":
            judge(state, args.coder, args.segment, codes, args.root, writer, note=args.note)
        else:
            resolve(state, args.who, args.segment, codes, args.root, writer, note=args.note)
        print("written")
        return 0
    except (SchemeError, CodingRefused, rg.WriteRefused) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
