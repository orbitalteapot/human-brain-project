"""What preregistration (``prereg.py``), blind coding (``coding.py``) and the study report
(``study.py``) share: writing their rows, finding them again, the records a study spans,
picking rows out by what they hold, windows of a session, the bootstrap, and a
protocol's name, version and digest.

**Writing.** The life holds the record's writer lock while it lives, so a row is written
here directly only when nobody else is writing (``ResearchRecord`` opens and closes
around the one row, and writes its ``record.open`` row as every writer does); otherwise
it goes through the life's research API (``docs/research/contract.md`` §3),
``POST /api/research/rows``. A life whose API does not take the kind yet (it answers 400,
404 or 405) gets it as a ``note`` holding the row's JSON, ``[prereg] {"kind", "data"}``,
the form protocols use for the same fallback; ``tagged`` reads both forms back.

Standard library only, apart from numpy for the bootstrap.
"""

from __future__ import annotations

import fnmatch
import hashlib
import json
import math
import re
import tomllib
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

from .record import DEFAULT_ROOT, FORGOTTEN, RecordLocked, day_files, list_sessions

PathLike = Union[str, Path]
#: Where the life's research API is when the caller does not say (the Spark runs both).
LIFE = "http://127.0.0.1:8080"
#: The repository's committed protocols (``brain/research/protocol.py`` reads the same folder).
PROTOCOLS = Path(__file__).resolve().parents[2] / "protocols"


def sha256(data: Union[bytes, str]) -> str:
    """The SHA-256 of ``data`` (text as UTF-8), in hexadecimal."""
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


# ------------------------------------------------------------------ writing rows
class WriteRefused(RuntimeError):
    """The row could not be written: the record is locked and the life did not take it."""


class RowWriter:
    """Writes one row at a time into a record: directly when the record's writer lock is
    free, else through the life's research API at ``life`` (default ``LIFE``) with the
    research token. ``write(kind, data, who)`` returns the row as written (from the API:
    as the life answered, or ``{"via": "note", ...}`` for the fallback)."""

    def __init__(self, root: PathLike = DEFAULT_ROOT, life: Optional[str] = None, token: Optional[str] = None,
                 clock: Optional[Callable[[], float]] = None, timeout: float = 20.0,
                 log: Callable[[str], None] = lambda text: None):
        self.root = Path(root)
        self.life = life
        self.token = token
        self.clock = clock
        self.timeout = timeout
        self.log = log

    def write(self, kind: str, data: Dict[str, Any], who: str = "") -> Dict[str, Any]:
        """Write one row: directly, through the writer process or this process's own writer,
        when this account may; else through the life's research API (``_through_life``). The
        row as written."""
        from .recorder import RecorderUnavailable, open_writer

        try:
            options = {"clock": self.clock} if self.clock is not None else {}
            # the record's writer process when $HBP_RECORD_SOCKET names it (the owner may
            # write there); an account that may not write the record (the research page)
            # goes through the life's API
            with open_writer(self.root, **options) as record:
                return record.event(kind, data, who=who)
        except (RecordLocked, PermissionError, RecorderUnavailable):
            pass
        return self._through_life(kind, data, who)

    # -------------------------------------------------------------- the life's API
    def _token(self) -> str:
        if self.token:
            return self.token.strip()
        path = self.root / ".token"
        try:
            return path.read_text(encoding="utf-8").strip()
        except OSError:
            raise WriteRefused(f"the record at {self.root} is being written by the life, and there is no "
                               f"research token here ({path}) to write through its API") from None

    def _post(self, path: str, body: Dict[str, Any]) -> Any:
        from world.home_network import check_url, opener

        base = check_url((self.life or LIFE).rstrip("/"), "life's research API")
        request = urllib.request.Request(base + path, data=json.dumps(body).encode("utf-8"), method="POST",
                                         headers={"Authorization": f"Bearer {self._token()}",
                                                  "Content-Type": "application/json",
                                                  "Accept": "application/json"})
        with opener().open(request, timeout=self.timeout) as response:
            text = response.read().decode("utf-8")
        return json.loads(text) if text.strip() else {}

    def _through_life(self, kind: str, data: Dict[str, Any], who: str) -> Dict[str, Any]:
        """Write the row through the life's research API. A life that does not take this
        kind yet (400, 404 or 405) gets it as a note holding the row's JSON, which
        ``tagged`` reads back; any other refusal, or no answer, is ``WriteRefused``."""
        where = self.life or LIFE
        try:
            return self._post("/api/research/rows", {"kind": kind, "data": data, "who": who, "tick": None})
        except urllib.error.HTTPError as error:
            if error.code not in (400, 404, 405):
                raise WriteRefused(f"the life at {where} refused the {kind} row: {error.code} "
                                   f"{error.read().decode('utf-8', 'replace')[:300]}") from None
        except (urllib.error.URLError, OSError) as error:
            raise WriteRefused(f"the record at {self.root} is being written by another process and the "
                               f"life's research API at {where} did not answer ({error}); give the life's "
                               f"address (--life http://spark:8080)") from None
        self.log(f"[research] the life's API does not take {kind} rows yet: written as a note holding "
                 f"its JSON (docs/research/rigour.md)")
        text = f"[{kind}] " + json.dumps({"kind": kind, "data": data}, sort_keys=True, default=str)
        try:
            row = self._post("/api/research/notes", {"text": text, "who": who})
        except (urllib.error.URLError, OSError) as error:
            raise WriteRefused(f"the life at {where} did not take the note either: {error}") from None
        return {"via": "note", **(row if isinstance(row, dict) else {})}


# ------------------------------------------------------------------ reading rows back
def _parse_tagged(row: Dict[str, Any], kind: str) -> Optional[Dict[str, Any]]:
    """A row of ``kind`` as it is, or a note holding one (``[kind] {json}``), as a row of
    that kind with the note's seq, time, hash and who; None for anything else."""
    if row.get("kind") == kind:
        return row
    if row.get("kind") != "note":
        return None
    text = (row.get("data") or {}).get("text")
    prefix = f"[{kind}] "
    if not isinstance(text, str) or not text.startswith(prefix) or text == FORGOTTEN:
        return None
    try:
        inner = json.loads(text[len(prefix):])
    except json.JSONDecodeError:
        return None
    if not isinstance(inner, dict) or inner.get("kind") != kind or not isinstance(inner.get("data"), dict):
        return None
    return {**row, "kind": kind, "data": inner["data"], "via": "note"}


def tagged(root: PathLike, kind: str) -> Iterator[Dict[str, Any]]:
    """Every row of ``kind`` in the record, in chain order, and every note holding one.
    Lines are looked at before they are parsed, so a long record is read quickly."""
    plain = f'"kind":"{kind}"'.encode()
    noted = f'[{kind}] '.encode()
    for path in day_files(root):
        with path.open("rb") as handle:
            for line in handle:
                if not line.endswith(b"\n"):
                    break                                   # being written: not committed yet
                if plain not in line and noted not in line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                found = _parse_tagged(row, kind)
                if found is not None:
                    yield found


# ------------------------------------------------------------------ the records a study spans
@dataclass
class Records:
    """The life's record and the records of its forks (``experiments/<id>/research``).
    Each is named by its path relative to the folder holding the life's record: the
    life's own is ``research``, a fork's ``experiments/<id>/research``."""

    main: Path
    extra: List[Path] = field(default_factory=list)

    @classmethod
    def find(cls, main: PathLike = DEFAULT_ROOT, experiments: Union[None, bool, PathLike] = None,
             extra: Sequence[PathLike] = ()) -> "Records":
        """The life's record, any ``extra`` ones, and (``experiments``: a folder, or True
        for the forks' records the record's writer keeps in ``<record>/experiments/`` and
        those in ``experiments/`` beside the record, a single-user setup's) every fork's
        record under it. An experiment found in both is read once, from the record's."""
        main = Path(main)
        roots = [Path(p) for p in extra]
        if experiments:
            folders = [main / "experiments", main.parent / "experiments"] if experiments is True \
                else [Path(experiments)]
            seen: set = set()
            for folder in folders:
                for found in sorted(p for p in folder.glob("*/research") if (p / "days").is_dir()):
                    if found.parent.name not in seen:
                        seen.add(found.parent.name)
                        roots.append(found)
        unique: List[Path] = []
        for root in roots:
            if root.resolve() != main.resolve() and all(root.resolve() != r.resolve() for r in unique):
                unique.append(root)
        return cls(main, unique)

    @property
    def roots(self) -> List[Path]:
        """Every record: the life's first, then the others."""
        return [self.main] + list(self.extra)

    def label(self, root: Path) -> str:
        """A record's name: its path relative to the folder holding the life's record
        (``research``, ``experiments/<id>/research``)."""
        base = self.main.resolve().parent
        try:
            return Path(root).resolve().relative_to(base).as_posix()
        except ValueError:
            return Path(root).as_posix()

    def by_label(self) -> Dict[str, Path]:
        """Each record by its name."""
        return {self.label(root): root for root in self.roots}


# ------------------------------------------------------------------ picking rows
_MISSING = object()


def get_path(data: Any, path: str) -> Any:
    """``data["a"]["b"]`` for ``"a.b"`` (a key holding a dot is found whole first);
    ``_MISSING`` when it is not there."""
    if not isinstance(data, dict):
        return _MISSING
    if path in data:
        return data[path]
    head, _, rest = path.partition(".")
    if not rest or head not in data:
        return _MISSING
    return get_path(data[head], rest)


def missing(value: Any) -> bool:
    """Whether ``get_path`` found nothing there."""
    return value is _MISSING


def _same(expected: Any, value: Any) -> bool:
    if isinstance(expected, str) and expected.startswith("re:"):
        return isinstance(value, str) and re.search(expected[3:], value) is not None
    if isinstance(expected, bool) or isinstance(value, bool):
        return isinstance(expected, bool) and isinstance(value, bool) and expected == value
    if isinstance(expected, (int, float)) and isinstance(value, (int, float)):
        return float(expected) == float(value)
    return expected == value


@dataclass
class Match:
    """Rows of one kind whose data hold given values: ``{kind = "marker", where = {label =
    "re:^mirror"}}``. A ``where`` key is a dotted path into the row's data
    (``"args.mirror"``); a value is matched exactly, or as a regular expression when it is
    text that begins ``re:``. ``who`` matches the row's ``who`` the same way."""

    kind: str
    where: Dict[str, Any] = field(default_factory=dict)
    who: Any = None

    @classmethod
    def parse(cls, value: Any, where: str, problems: List[str]) -> Optional["Match"]:
        """A match given as a kind alone or as a table (``kind``, ``where``, ``who``),
        checked; every problem added to ``problems``, and ``None`` when it cannot be read at
        all."""
        if isinstance(value, str):
            return cls(value)
        if not isinstance(value, dict) or not isinstance(value.get("kind"), str) or not value.get("kind"):
            problems.append(f"{where} must be a table such as {{ kind = \"marker\", where = {{ label = "
                            f"\"re:^mirror\" }} }} (kind: the row's kind)")
            return None
        unknown = sorted(set(value) - {"kind", "where", "who"})
        if unknown:
            problems.append(f"{where}: {unknown} not understood (kind, where, who)")
        conditions = value.get("where", {})
        if not isinstance(conditions, dict):
            problems.append(f"{where}.where must be a table of data paths and values")
            conditions = {}
        for key, expected in conditions.items():
            if isinstance(expected, str) and expected.startswith("re:"):
                try:
                    re.compile(expected[3:])
                except re.error as error:
                    problems.append(f"{where}.where.{key}: {expected[3:]!r} is not a regular expression ({error})")
        return cls(value["kind"], dict(conditions), value.get("who"))

    def __call__(self, row: Dict[str, Any]) -> bool:
        if row.get("kind") != self.kind:
            return False
        if self.who is not None and not _same(self.who, row.get("who")):
            return False
        data = row.get("data") or {}
        for key, expected in self.where.items():
            value = get_path(data, key)
            if missing(value) or not _same(expected, value):
                return False
        return True

    def describe(self) -> str:
        """The match in words: the kind and the values it asks for."""
        parts = [f"{k} = {v!r}" for k, v in self.where.items()]
        return self.kind + (f" with {', '.join(parts)}" if parts else "")

    def as_dict(self) -> Dict[str, Any]:
        """The match as a plan writes it."""
        out: Dict[str, Any] = {"kind": self.kind}
        if self.where:
            out["where"] = self.where
        if self.who is not None:
            out["who"] = self.who
        return out


def in_session(row: Dict[str, Any], sid: str) -> bool:
    """Whether ``row`` was written while session ``sid`` was open (alone or with others)."""
    value = row.get("session")
    return value == sid or (isinstance(value, list) and sid in value)


def session_rows(root: PathLike, info: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The rows written while a session was open (its begin and end included), read from
    the day files it spans by their seq (``record.rows_of_session``: a clock stepped back
    while it was open loses none of them)."""
    from .record import rows_of_session

    if info.get("started") is None and not isinstance(info.get("first_seq"), int):
        return []
    return list(rows_of_session(root, info))


def sessions_of(root: PathLike) -> List[Dict[str, Any]]:
    """The record's session files that have an id, in the order the sessions began."""
    return [info for info in list_sessions(root) if info.get("id")]


#: What a session said of itself as it began, in its chained ``session.begin`` row, that a
#: study reads (its membership, ``meta.prereg``; its conditions, ``meta.*``, ``protocol``,
#: ``live``, ``learn``): the chain's wins over the session file, which is not chained.
CHAINED = ("protocol", "learn", "live", "meta")


def chained_begins(root: PathLike) -> Dict[str, Dict[str, Any]]:
    """Each session's ``session.begin`` row's data, by the session's id, as the chain holds
    it (the first row that begins it)."""
    out: Dict[str, Dict[str, Any]] = {}
    for row in tagged(root, "session.begin"):
        data = row.get("data") or {}
        sid = data.get("id") or (row.get("session") if isinstance(row.get("session"), str) else None)
        if sid:
            out.setdefault(str(sid), data)
    return out


def as_chained(info: Dict[str, Any], begun: Dict[str, Dict[str, Any]]) -> Tuple[Dict[str, Any], str]:
    """A session file's ``info`` with what its chained ``session.begin`` row says of it
    (``CHAINED``; ``begun``: ``chained_begins``) put over it, and how the file differed
    from the chain ("" when it does not, or the chain has no row to say). A field the
    chain holds forgotten (``FORGOTTEN``, someone withdrew) is the file's, redacted as it
    was."""
    data = begun.get(str(info.get("id")))
    if data is None:
        return info, ""
    out, differs = dict(info), []
    for key in CHAINED:
        if key not in data or data[key] == FORGOTTEN or (key == "meta" and not isinstance(data[key], dict)):
            continue
        given = info.get(key) if key != "meta" else (info.get("meta") or {})
        if given != data[key]:
            differs.append(key)
        out[key] = data[key]
    if not differs:
        return out, ""
    return out, (f"its session file says {', '.join(f'{k} = {json.dumps(info.get(k), sort_keys=True)}' for k in differs)}, "
                 f"its chained session.begin row {', '.join(f'{k} = {json.dumps(data[k], sort_keys=True)}' for k in differs)}"
                 f": the file is not chained, so the chain's is used")


# ------------------------------------------------------------------ windows
@dataclass
class Window:
    """Part of a session: rows from ``anchor`` (a matched row) plus ``start`` seconds to
    ``until`` (the next matching row, included) or ``end`` seconds after the anchor; the
    whole session when there is no anchor. ``max`` caps a window that waits for ``until``."""

    anchor: Optional[Match] = None
    start: float = 0.0
    end: Optional[float] = None
    until: Optional[Match] = None
    max: Optional[float] = None

    @classmethod
    def parse(cls, table: Dict[str, Any], where: str, problems: List[str]) -> "Window":
        """A window read from a plan's or scheme's table (``anchor``, ``start``, ``end``,
        ``until``, ``max``), checked for a window that has an anchor and an end; every
        problem added to ``problems``."""
        anchor = Match.parse(table["anchor"], f"{where}.anchor", problems) if "anchor" in table else None
        until = Match.parse(table["until"], f"{where}.until", problems) if "until" in table else None
        numbers = {}
        for key in ("start", "end", "max"):
            value = table.get(key)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                problems.append(f"{where}.{key} must be a number of seconds")
                continue
            numbers[key] = float(value)
        if anchor is None and (until is not None or "end" in numbers or "start" in numbers):
            problems.append(f"{where}: start, end and until are measured from an anchor: give anchor = {{ kind = ... }}")
        if anchor is not None and until is None and "end" not in numbers:
            problems.append(f"{where}: a window needs its end: end = <seconds after the anchor> or until = {{ kind = ... }}")
        if until is not None and "end" in numbers:
            problems.append(f"{where}: give end or until, not both (max caps until)")
        if "end" in numbers and numbers["end"] <= numbers.get("start", 0.0):
            problems.append(f"{where}: end must be after start")
        return cls(anchor, numbers.get("start", 0.0), numbers.get("end"), until, numbers.get("max"))

    def spans(self, rows: Sequence[Dict[str, Any]], info: Dict[str, Any]) -> List[Tuple[float, float, Optional[int]]]:
        """``(t0, t1, anchor seq)`` for each window in one session's rows (in order)."""
        started = float(info.get("started") or (rows[0]["t"] if rows else 0.0))
        ended = info.get("ended")
        last = float(ended) if ended is not None else (float(rows[-1]["t"]) if rows else started)
        if self.anchor is None:
            return [(started, last, None)]
        out = []
        for index, row in enumerate(rows):
            if not self.anchor(row):
                continue
            t = float(row["t"])
            t0 = t + self.start
            if self.until is not None:
                closing = next((r for r in rows[index + 1:] if self.until(r)), None)
                t1 = float(closing["t"]) if closing is not None else last
                if self.max is not None:
                    t1 = min(t1, t + self.max)
            else:
                t1 = t + float(self.end)
            out.append((t0, max(t0, t1), int(row["seq"])))
        return out

    def as_dict(self) -> Dict[str, Any]:
        """The window as a plan writes it (only the fields it uses)."""
        out: Dict[str, Any] = {}
        if self.anchor is not None:
            out["anchor"] = self.anchor.as_dict()
            out["start"] = self.start
        if self.end is not None:
            out["end"] = self.end
        if self.until is not None:
            out["until"] = self.until.as_dict()
        if self.max is not None:
            out["max"] = self.max
        return out

    def describe(self) -> str:
        """The window in words."""
        if self.anchor is None:
            return "the whole session"
        start = f"{self.start:+g} s from" if self.start else "from"
        if self.until is not None:
            end = f"to the next {self.until.describe()}" + (f" (at most {self.max:g} s)" if self.max else "")
        else:
            end = f"to {self.end:g} s after it"
        return f"{start} each {self.anchor.describe()} {end}"


def within(rows: Iterable[Dict[str, Any]], t0: float, t1: float) -> List[Dict[str, Any]]:
    """Rows with ``t0 <= t <= t1`` (closed: the row that ends a window belongs to it)."""
    return [row for row in rows if t0 - 1e-9 <= float(row["t"]) <= t1 + 1e-9]


# ------------------------------------------------------------------ the bootstrap
def bootstrap(statistic: Callable[[np.ndarray], float], n: int, draws: int = 2000, seed: int = 0,
              level: float = 0.95) -> Tuple[float, float, int]:
    """A percentile bootstrap interval for ``statistic(indices)`` over ``n`` units drawn
    with replacement: ``(low, high, draws that gave a number)``; NaN when fewer than half
    of the draws give one."""
    if n < 2 or draws < 1:
        return float("nan"), float("nan"), 0
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(int(draws)):
        value = statistic(rng.integers(0, n, n))
        if value is not None and math.isfinite(value):
            values.append(float(value))
    if len(values) < draws / 2:
        return float("nan"), float("nan"), len(values)
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high), len(values)


# ------------------------------------------------------------------ protocols
@dataclass
class ProtocolInfo:
    """What a study needs to know of a protocol: which one it is and which file."""

    name: str
    version: str
    sha256: str
    path: str

    @property
    def ident(self) -> str:
        """``name@version``."""
        return f"{self.name}@{self.version}"


def protocol_info(ref: str, folders: Sequence[PathLike] = (PROTOCOLS,)) -> Optional[ProtocolInfo]:
    """A protocol named ``name``, ``name@version`` or by its file's path: its name and
    version (the file's ``[protocol]`` table, as ``brain/research/protocol.py`` reads it)
    and the SHA-256 of the file. None when no file here has it."""
    candidates: List[Path] = []
    path = Path(ref)
    if path.suffix == ".toml" and path.is_file():
        candidates = [path]
    else:
        for folder in folders:
            candidates += sorted(Path(folder).glob("*.toml"))
    name, _, version = str(ref).partition("@")
    for candidate in candidates:
        try:
            raw = candidate.read_bytes()
            meta = tomllib.loads(raw.decode("utf-8")).get("protocol") or {}
        except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
            continue
        found = str(meta.get("name") or "")
        found_version = str(meta.get("version") or "")
        if candidates == [path] or (found == name and (not version or found_version == version)):
            return ProtocolInfo(found, found_version, sha256(raw), str(candidate))
    return None


def protocol_matches(wanted: str, session_protocol: Any) -> bool:
    """A session's ``protocol`` (``name@version``, or a name) is one the plan named:
    ``name@version`` exactly, or ``name`` at any version, or a glob (``mirror-*``)."""
    given = str(session_protocol or "")
    if not given:
        return False
    if any(ch in wanted for ch in "*?["):
        return fnmatch.fnmatchcase(given, wanted) or fnmatch.fnmatchcase(given.partition("@")[0], wanted)
    if "@" in wanted:
        return given == wanted
    return given.partition("@")[0] == wanted


# ------------------------------------------------------------------ names in text
def names_in(text: str, names: Iterable[str]) -> List[str]:
    """Which of ``names`` stand in ``text`` as words, in any spelling of them
    (``names.NameFinder``: letter case, folded letters, accents)."""
    from .names import NameFinder

    wanted = [str(n).strip() for n in names]
    wanted = [n for n in wanted if len(n) >= 2 and not n.startswith(FORGOTTEN)]
    found = {name for _, _, name in NameFinder(wanted).spans(text)}
    return [name for name in wanted if name in found]
