"""The verified prefix: closed day files walked once, then confirmed by their digest.

``record.verify`` walks every row of the whole life, about 22 µs a row. On the Spark the
record grows by about 0.5 GB and 0.9 million rows a day, so after a year one walk takes
about two hours, and the daily anchor walked it twice (``docs/soak.md``, finding C). Yet
a day file the writer has closed (any but the newest: it only appends to the newest)
never changes, except when someone is forgotten. So the routine check confirms a closed
day by the SHA-256 of its bytes (hashing is about 30 times faster than reading the rows)
and walks row by row only what came after: today's file, and yesterday's until the next
anchor. The whole walk stays (``verify(root)``, ``anchor check --full``, weekly).

**What is kept**: ``<root>/verified.jsonl``, beside the local copy of the anchors. One JSON
line per entry, each chained to the entry before by its hash, as the record's rows are::

    {"kind": "day", "day": "2027-01-05", "bytes": 512345678, "sha256": "<of the file's bytes>",
     "rows": 912345, "first": 1234, "start": "<prev of its first row>", "head": "<hash of its
     last row>", "anchors": {"<seq>": "<hash>"}, "indexed": {"<seq>": <byte offset>},
     "why": "closed", "t": 1767700000.0, "prev": "<hash of the entry before>",
     "hash": "<sha256 of this entry without hash>"}

``first`` is the seq of its first row; ``anchors`` are the anchored rows inside the day, as
the walk found them; ``indexed``, where in the file its forget rows, notes and rows holding a
redacted copy begin (``record.indexed``: what the checks of forgetting read; an entry made
before there was an index has none). ``why``: ``closed`` (a check walked the day after it closed),
``rewritten`` (the record's writer rewrote it to forget someone, walked it again and said
so in a ``record.verified`` row: ``ResearchRecord.rewrite_rows``) or ``confirmed`` (a check
walked it again and found it as an earlier entry said; it replaces a newer entry that does
not describe the file). A ``full`` entry (``{"kind": "full", "ok", "rows", "head",
"problem", "seconds"}``) is the result of a whole walk: said, never relied on.

**Trusted only as far as it is anchored.** Whoever can write the record's folder can write
this file too. So an entry counts only once an anchor committed to it: each daily anchor
carries the hash of the prefix's newest entry (``"verified"``), and the entries up to the
newest such hash are the *trusted* prefix. For each day, the newest trusted entry is the
one its bytes must match. ``anchor push`` commits only to entries its own walk confirmed:
for every closed day, the newest entry must describe the file's bytes, or the push adds
one that does (``confirmed``) and commits to that; an entry for a day that is not closed
makes it refuse. Every anchor's hash must still be in the chain of entries: one that is
not (an entry changed or removed since it was anchored) is reported, and the check walks
the whole chain instead. The anchors that count are those given (``anchor check``: the
other machines'), else the local copy (``<root>/anchors.jsonl``), and of those only the
ones written after the newest re-baseline (``anchor rebase`` sets the prefix aside).

**A routine check** (``walk``), day file by day file:

* a closed day whose newest trusted entry matches its size and SHA-256 is confirmed: its
  rows, its first seq, its link to the day before and its last hash are the entry's;
* every other day file (the newest; a closed day not yet in the prefix; one that changed)
  is walked row by row with ``verify``'s own checks. A closed day that changed must still
  be the day its trusted entry describes (same rows, links and last hash: forgetting keeps
  every hash), and its new bytes must be what a newer entry says (the writer's
  ``rewritten``). A change no entry describes is reported though every hash holds: fields
  forgotten, a redacted copy changed, or an older copy put back, by something other than
  the record's writer;
* a trusted entry whose day file is gone, or an entry for a day that is not closed, is
  reported.

**The checks of forgetting** read only a few kinds of row: forget rows, notes and the rows
that hold a redacted copy (``record.indexed``). Each entry keeps where those rows begin in
its day (``indexed``), so ``read_indexed`` reads them there in each closed day the walk
confirmed, and takes them from the walk in the rest: ``governance.verify_redactions`` and
``system_check``'s withdrawals read the record the routine way. The offsets are as trusted
as the bytes they point into: a row added, changed or removed in a closed day changes its
digest, and the day is walked row by row. When the chain does not verify, they read every
row, as before.

**A process that checks again and again** (the research page) keeps each closed day's
digest by the file's identity (``DigestCache``: device, inode, size, modification and change
times), so it hashes a closed day again only when that file changed.

A fork's record (``experiments/<id>/research``, and the copies the writer keeps of them) has
no prefix: a fork starts its own, a deposit brings only days, sessions, head and alerts, and
nobody anchors it. So its checks are the whole walk, and forgetting it in place (the record
pass) needs nothing here. The record pass's sweep of other files leaves ``verified.jsonl``
alone: it holds digests, no words.

What this catches, and what only the whole walk catches: ``docs/security-review.md``, M8.

No external services: the standard library and files.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .record import DEFAULT_ROOT, GENESIS, Verdict, _dumps, _Walk, day_files, file_mode

PathLike = Union[str, Path]

LOG_NAME = "verified.jsonl"
#: The local copy of the anchors (``anchor.LOG_NAME``), read when no anchors are given.
ANCHORS_NAME = "anchors.jsonl"
#: What forgetting never changes in a day: a day rewritten must keep these.
SAME = ("rows", "first", "start", "head")
_BLOCK = 1 << 20
_HEX = frozenset("0123456789abcdef")


def log_path(root: PathLike = DEFAULT_ROOT) -> Path:
    """The verified prefix's log in the record at ``root``: ``verified.jsonl``."""
    return Path(root) / LOG_NAME


def entry_hash(entry: Dict[str, Any]) -> str:
    """An entry's hash: SHA-256 of its canonical JSON without its own ``hash``."""
    return hashlib.sha256(_dumps({k: v for k, v in entry.items() if k != "hash"}).encode("utf-8")).hexdigest()


def _hex(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= _HEX


def _count(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def day_entry(entry: Dict[str, Any]) -> bool:
    """Whether an entry is a well-formed ``day`` entry (any other is never relied on)."""
    anchors = entry.get("anchors")
    return (entry.get("kind") == "day" and isinstance(entry.get("day"), str) and _count(entry.get("bytes"))
            and _hex(entry.get("sha256")) and _count(entry.get("rows")) and entry.get("rows") > 0
            and _count(entry.get("first")) and _hex(entry.get("start")) and _hex(entry.get("head"))
            and isinstance(anchors, dict) and all(str(k).isdigit() and _hex(v) for k, v in anchors.items()))


def _when(entry: Dict[str, Any]) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(float(entry.get("t"))))
    except (TypeError, ValueError):
        return "an unknown date"


# ------------------------------------------------------------------ the log
@dataclass
class Prefix:
    """The log as read: ``entries`` (those that chain, in order), ``position`` (an entry's
    hash -> its index), ``head`` (the newest entry's hash, ``GENESIS`` for none), ``junk``
    (lines that do not chain: skipped) and ``size`` (bytes read)."""
    entries: List[Dict[str, Any]] = field(default_factory=list)
    position: Dict[str, int] = field(default_factory=dict)
    head: str = GENESIS
    junk: int = 0
    size: int = 0

    def newest_full(self) -> Optional[Dict[str, Any]]:
        """The newest ``full`` entry (a walk of the whole chain), or ``None``."""
        return next((e for e in reversed(self.entries) if e.get("kind") == "full"), None)


def _parse(data: bytes) -> Prefix:
    """The log's bytes read as a prefix: each entry that links to the one before and has its
    own hash is kept; a line that does not chain is counted as junk and skipped; what
    follows the last newline is unfinished and not read."""
    prefix = Prefix(size=len(data))
    lines = data.split(b"\n")
    for raw in lines[:-1]:                     # what follows the last newline is unfinished
        if not raw.strip():
            continue
        try:
            entry = json.loads(raw.decode("utf-8"))
        except ValueError:
            prefix.junk += 1
            continue
        if not isinstance(entry, dict) or entry.get("prev") != prefix.head or \
                entry.get("hash") != entry_hash(entry):
            prefix.junk += 1
            continue
        prefix.position[entry["hash"]] = len(prefix.entries)
        prefix.entries.append(entry)
        prefix.head = entry["hash"]
    return prefix


def read(root: PathLike = DEFAULT_ROOT) -> Prefix:
    """The verified prefix at ``root`` (empty when there is none). Never through a link."""
    try:
        fd = os.open(log_path(root), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        return Prefix()
    with os.fdopen(fd, "rb") as handle:
        return _parse(handle.read())


def append(root: PathLike, new: Sequence[Dict[str, Any]], expect: Optional[str] = None,
           clock: Callable[[], float] = time.time) -> Optional[List[Dict[str, Any]]]:
    """Add entries after the newest, chained, under a lock, written and synced at once;
    returns them as written. ``expect``: the newest entry's hash the caller walked
    against: if another process added entries since, nothing is added and None is
    returned (the caller confirmed what it read, not what came after)."""
    path = log_path(root)
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
                 file_mode(path.parent))
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        chunks = []
        os.lseek(fd, 0, os.SEEK_SET)
        while True:
            chunk = os.read(fd, _BLOCK)
            if not chunk:
                break
            chunks.append(chunk)
        data = b"".join(chunks)
        prefix = _parse(data)
        if expect is not None and prefix.head != expect:
            return None
        head, out, text = prefix.head, [], ""
        if data and not data.endswith(b"\n"):
            text = "\n"                                  # a line a crash cut short stays apart
        for given in new:
            entry = {k: v for k, v in given.items() if k not in ("prev", "hash")}
            entry.setdefault("t", round(clock(), 3))
            entry["prev"] = head
            entry["hash"] = head = entry_hash(entry)
            out.append(entry)
            text += _dumps(entry) + "\n"
        if out:
            os.write(fd, text.encode("utf-8"))
            os.fsync(fd)
        return out
    finally:
        os.close(fd)


def set_aside(root: PathLike, clock: Callable[[], float] = time.time) -> Optional[Path]:
    """Move the prefix out of the way (a re-baseline: ``anchor rebase``); the next push
    walks every day once and starts a new one. Returns where it went, or None."""
    path = log_path(root)
    if not path.exists():
        return None
    target = path.with_name(f"{LOG_NAME}.before-{time.strftime('%Y%m%dT%H%M%S', time.gmtime(clock()))}")
    os.replace(path, target)
    return target


# ------------------------------------------------------------------ which anchors count
def local_anchors(root: PathLike) -> List[Dict[str, Any]]:
    """The anchors in the local copy beside the record (none if it cannot be read)."""
    from .anchor import parse, read_text

    try:
        return parse(read_text(Path(root) / ANCHORS_NAME))[0]
    except (OSError, ValueError):
        return []


def commitments(anchors: Iterable[Any]) -> List[Dict[str, Any]]:
    """The anchors that commit to the prefix: those that carry ``verified``, written after
    the newest re-baseline (which sets the prefix aside), oldest first."""
    given = [a for a in anchors if isinstance(a, dict)]
    rebased = [float(a.get("t") or 0) for a in given if a.get("rebase")]
    cut = max(rebased) if rebased else None
    out = [a for a in given if _hex(a.get("verified")) and (cut is None or float(a.get("t") or 0) > cut)]
    return sorted(out, key=lambda a: float(a.get("t") or 0))


# ------------------------------------------------------------------ the walk
def _digest(path: Path, needles: Sequence[str]) -> Tuple[str, int, bool]:
    """The file's SHA-256 and size, and whether any of ``needles`` (hashes) is in it."""
    hasher, size, found = hashlib.sha256(), 0, False
    marks = [n.encode("ascii") for n in needles]
    tail = b""
    with path.open("rb") as handle:
        while True:
            block = handle.read(_BLOCK)
            if not block:
                break
            hasher.update(block)
            size += len(block)
            if marks and not found:
                window = tail + block
                found = any(mark in window for mark in marks)
                tail = block[-64:]
    return hasher.hexdigest(), size, found


class DigestCache:
    """The SHA-256 of day files, by each file's identity: its device and inode, its size,
    and its modification and change times. A process that checks the chain again and again
    (the research page, ``page.Verifier``) hashes a closed day once, and again only when the
    file changed, so a re-check costs a ``stat`` per closed day and the rows of the days
    walked, not the record's bytes.

    A changed file has another identity. Writing to it changes its modification time (and
    its size, when it grows or shrinks); forgetting renames a new copy over it, which is
    another inode. The change time is in the identity too: the modification time can be set
    back by anyone who may write the file (``touch -d``), the change time cannot (only by
    setting the machine's clock), and any write or ``touch`` moves it on. A file changed in
    the last ``RECENT`` seconds is not kept: a second change inside one tick of the file
    system's clock could keep every time as it was."""

    #: Seconds a file must have been left alone before its digest is kept.
    RECENT = 2.0

    def __init__(self):
        self._known: Dict[str, Tuple[Tuple[int, ...], str, int]] = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.hashed = 0

    @staticmethod
    def identity(path: Path) -> Tuple[int, ...]:
        """What says a file is unchanged: its device, inode, size, and modification and
        change times."""
        st = os.stat(path)
        return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns

    def digest(self, path: Path) -> Tuple[str, int]:
        """``path``'s SHA-256 and size: kept from an earlier call if its identity is the same."""
        before = self.identity(path)
        with self._lock:
            known = self._known.get(str(path))
        if known is not None and known[0] == before:
            self.hits += 1
            return known[1], known[2]
        sha, size, _ = _digest(path, ())
        self.hashed += 1
        quiet = time.time_ns() - max(before[3], before[4]) > self.RECENT * 1e9
        if quiet and size == before[2] and self.identity(path) == before:
            with self._lock:
                self._known[str(path)] = (before, sha, size)
        return sha, size


class _Counted:
    """A hasher that also counts the bytes it was given."""

    def __init__(self):
        self.hasher, self.size = hashlib.sha256(), 0

    def update(self, data: bytes) -> None:
        """Hash ``data`` and count its bytes."""
        self.hasher.update(data)
        self.size += len(data)


@dataclass
class Walk:
    """What ``walk`` found. ``verdict``: the chain's (with the anchors given to it);
    ``problem``: the prefix's own, when it no longer passes through an anchor (then the
    whole chain was walked); ``hashes``: the hash of each row asked for (``collect``) the
    walk reached; ``confirmed``: the entries a push should add, for closed days it walked
    that no newest entry describes; ``prefix``: the log as read; ``trusted``: its entries
    an anchor vouched for; ``digested`` and ``walked``: closed days confirmed by their
    digest, and day files walked row by row; ``full``: whether every day was walked;
    ``indexed``: each day file it confirmed or walked, in order, with where its indexed rows
    begin (``{seq: offset}``; None for a day whose entry has no index), for ``read_indexed``."""
    verdict: Verdict
    problem: str = ""
    hashes: Dict[int, str] = field(default_factory=dict)
    confirmed: List[Dict[str, Any]] = field(default_factory=list)
    prefix: Prefix = field(default_factory=Prefix)
    trusted: int = 0
    digested: int = 0
    walked: int = 0
    full: bool = False
    seconds: float = 0.0
    indexed: List[Tuple[Path, Optional[Dict[int, int]]]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Whether the chain verifies and the prefix still passes through every anchor."""
        return self.verdict.ok and not self.problem

    def how(self) -> str:
        """How the chain was checked, in words: walked whole, or closed days confirmed by
        their digest and the rest walked."""
        if self.full or not self.digested:
            return f"walked whole: {self.walked} day file(s), {self.seconds:.1f} s"
        return (f"{self.digested} closed day(s) confirmed by their digest, {self.walked} day file(s) "
                f"walked row by row, {self.seconds:.1f} s")

    def as_verdict(self) -> Verdict:
        """``verify``'s verdict: the chain's, not ok when the prefix itself is wrong. It says
        how only when days were confirmed by their digest (a whole walk reads as before)."""
        verdict = self.verdict
        how = "" if self.full or not self.digested else \
            f"{self.digested} closed day(s) confirmed by their digest, {self.walked} walked row by row"
        if self.problem:
            return Verdict(False, verdict.rows, verdict.head, f"{self.problem}. The chain itself: {verdict.describe()}")
        return Verdict(verdict.ok, verdict.rows, verdict.head, verdict.problem, how)


def walk(root: PathLike = DEFAULT_ROOT, anchor: Optional[str] = None, live: bool = False,
         anchors: Optional[Sequence[Any]] = None, collect: Iterable[int] = (),
         trust: Optional[Sequence[Any]] = None, require: Optional[Sequence[Any]] = None,
         full: bool = False, cache: Optional[DigestCache] = None) -> Walk:
    """Check the chain at ``root``, confirming closed days by their digest where the
    trusted prefix allows (the module says how). ``anchor``, ``anchors``, ``live``: as
    ``record.verify``. ``collect``: seqs whose hashes to return. ``trust``: the anchors
    whose ``verified`` hashes vouch for the prefix (default: the dicts among ``anchors``
    when given, else the local copy); ``require``: those whose hashes must still be in it
    (default: ``trust``). ``full``: walk every row, still checking the prefix against the
    days it describes (the weekly whole walk). ``cache``: closed days' digests kept between
    walks (``DigestCache``), used when no anchor is to be looked for inside a day."""
    began = time.monotonic()
    root = Path(root)
    if trust is None:
        trust = [a for a in anchors if isinstance(a, dict)] if anchors is not None else local_anchors(root)
    require = trust if require is None else require
    prefix = read(root)
    result = Walk(Verdict(True, 0, GENESIS), prefix=prefix, full=full)
    missing = [a for a in commitments(require) if a["verified"] not in prefix.position]
    if missing:
        first = missing[0]
        result.problem = (f"the verified prefix ({LOG_NAME}) no longer passes through the anchor of "
                          f"{first.get('day')} (row {first.get('seq')}, entry {first['verified'][:16]}): it was "
                          f"changed or removed since that anchor, so it was not used and the whole chain was "
                          f"walked")
        full = result.full = True
    reached = [prefix.position[a["verified"]] for a in commitments(trust) if a["verified"] in prefix.position]
    upto = max(reached) if reached else -1
    result.trusted = upto + 1
    trusted: Dict[str, Dict[str, Any]] = {}            # day -> its newest trusted entry
    later: Dict[str, List[Dict[str, Any]]] = {}        # day -> entries after the trusted prefix
    every: Dict[str, List[Dict[str, Any]]] = {}        # day -> all its entries, oldest first
    if not result.problem:
        for index, entry in enumerate(prefix.entries):
            if not day_entry(entry):
                continue
            every.setdefault(entry["day"], []).append(entry)
            if index <= upto:
                trusted[entry["day"]] = entry
            else:
                later.setdefault(entry["day"], []).append(entry)

    walker = _Walk(anchor, anchors, collect)
    files = day_files(root)

    def done(verdict: Verdict) -> Walk:
        result.verdict, result.hashes = verdict, walker.hashes
        result.seconds = time.monotonic() - began
        return result

    for index, path in enumerate(files):
        day, closed = path.stem, index < len(files) - 1
        base = trusted.get(day) if closed else None
        digest: Optional[Tuple[str, int]] = None
        if base is not None and not full:
            needles = [h for h in walker.loose if h not in walker.seen]
            known = {int(s): h for s, h in base["anchors"].items()}
            known[base["first"] + base["rows"] - 1] = base["head"]
            needles = [h for h in needles if h not in known.values()]
            if cache is not None and not needles:
                (sha, size), found = cache.digest(path), False
            else:
                sha, size, found = _digest(path, needles)
            digest = (sha, size)
            last = base["first"] + base["rows"]
            inside = [s for s in walker.keep if base["first"] <= s < last]
            covered = all(s in known and (s not in walker.wanted or walker.wanted[s] == known[s]) for s in inside)
            if digest == (base["sha256"], base["bytes"]) and not found and covered:
                if base["first"] != walker.seq:
                    return done(walker.broken(f"{path.name} line 1: seq {base['first']}, expected {walker.seq}"))
                if base["start"] != walker.prev:
                    return done(walker.broken(f"{path.name} line 1: does not link to the row before"))
                walker.step(base["rows"], base["head"], known)
                result.digested += 1
                result.indexed.append((path, _places(base.get("indexed"))))
                if not _describes(every[day][-1], base):     # a newer entry not about this file
                    result.confirmed.append(_entry(day, base, why="confirmed"))
                continue
        counted = _Counted() if closed else None
        start = (walker.prev, walker.seq, walker.count)
        problem = walker.day(path, live=live and not closed, digest=counted)
        if problem:
            if base is not None and digest is not None and digest != (base["sha256"], base["bytes"]):
                problem += f" ({path.name} changed since it was verified on {_when(base)})"
            return done(walker.broken(problem))
        result.walked += 1
        result.indexed.append((path, dict(walker.indexed)))
        if not closed:
            continue
        now = {"kind": "day", "day": day, "bytes": counted.size, "sha256": counted.hasher.hexdigest(),
               "rows": walker.count - start[2], "first": start[1], "start": start[0], "head": walker.prev,
               "anchors": {str(s): walker.hashes[s] for s in sorted(walker.keep)
                           if start[1] <= s < walker.seq and s in walker.hashes},
               "indexed": {str(s): at for s, at in sorted(walker.indexed.items())}}
        if now["rows"] == 0:
            continue                                     # an empty file a crash left: nothing to vouch for
        if base is not None:
            if any(base[k] != now[k] for k in SAME):               # its rows chain: the break is at its end
                return done(walker.broken(
                    f"{path.name} is not the day verified on {_when(base)}: {base['rows']} rows from row "
                    f"{base['first']} ending at {base['head'][:16]} then, {now['rows']} from row {now['first']} "
                    f"ending at {now['head'][:16]} now"))
            if (now["sha256"], now["bytes"]) != (base["sha256"], base["bytes"]) and not any(
                    _describes(e, now) for e in later.get(day, []) + _added_since(root, prefix, day)):
                older = any(_describes(e, now) for e in every.get(day, []))
                what = ("it is an older copy of the day (a forgetting undone?)" if older else
                        "its rows still hash and chain, but no entry says what changed it (fields forgotten or "
                        "a redacted copy changed by something other than the record's writer, which says each "
                        "rewrite in a record.verified row)")
                return done(Verdict(False, start[2], start[0],
                                    f"{path.name} changed since it was verified on {_when(base)}: {what}"))
        newest = (every.get(day) or [None])[-1]
        if newest is None or not _describes(newest, now) or not set(now["anchors"]) <= set(newest["anchors"]):
            result.confirmed.append({**now, "why": "confirmed" if day in every else "closed"})
    verdict = walker.finish()
    if verdict.ok and not result.problem:
        names = [p.stem for p in files]
        gone = sorted(d for d in trusted if d not in names)
        stray = sorted(d for d in every if d not in names[:-1] and d not in gone)
        if gone:
            entry = trusted[gone[0]]
            more = f" ({len(gone)} verified days are gone)" if len(gone) > 1 else ""
            verdict = Verdict(False, verdict.rows, verdict.head,
                              f"days/{gone[0]}.jsonl is gone: it was verified on {_when(entry)} with "
                              f"{entry['rows']} rows from row {entry['first']}{more}: rows were removed")
        elif stray:
            day = stray[0]
            where = ("the day still being written" if names and day == names[-1] else "a day file that is not there")
            verdict = Verdict(False, verdict.rows, verdict.head,
                              f"{LOG_NAME} has an entry for days/{day}.jsonl, {where}: no check made it, so "
                              f"someone wrote the verified prefix by hand")
    return done(verdict)


def _added_since(root: Path, prefix: Prefix, day: str) -> List[Dict[str, Any]]:
    """Entries for ``day`` added after ``prefix`` was read: the writer, forgetting someone
    during this walk, adds its entry for a day just before the new copy replaces it."""
    entries = read(root).entries
    return [e for e in entries[len(prefix.entries):] if day_entry(e) and e["day"] == day]


def _describes(entry: Dict[str, Any], now: Dict[str, Any]) -> bool:
    """Whether an entry says what the walk found in the day: its bytes and its rows."""
    return all(entry.get(k) == now[k] for k in ("sha256", "bytes", *SAME))


def _entry(day: str, base: Dict[str, Any], why: str) -> Dict[str, Any]:
    """A new entry saying what ``base`` said about ``day``."""
    return {"kind": "day", "day": day, **{k: base[k] for k in ("bytes", "sha256", *SAME, "anchors")},
            **({"indexed": base["indexed"]} if "indexed" in base else {}), "why": why}


def _places(given: Any) -> Optional[Dict[int, int]]:
    """An entry's ``indexed`` as ``{seq: offset}``; None when it has none, or one that is not
    an index (then the day is read whole for its indexed rows)."""
    if not isinstance(given, dict):
        return None
    out = {}
    for seq, at in given.items():
        if not str(seq).isdigit() or not _count(at):
            return None
        out[int(seq)] = at
    return out


# ------------------------------------------------------------------ the indexed rows
@dataclass
class Indexed:
    """The record's indexed rows (``record.indexed``: forget rows, notes, rows holding a
    redacted copy), in order. ``how``: how they were found; ``whole``: whether the chain
    did not verify, so every row was read for them; ``read_whole``: day files read whole
    because their entry had no index (or the rows at its offsets were not the ones indexed
    there: changed since the walk)."""
    rows: List[Dict[str, Any]]
    how: str
    whole: bool = False
    read_whole: int = 0
    walk: Optional[Walk] = None


def read_indexed(root: PathLike = DEFAULT_ROOT, walked: Optional[Walk] = None) -> Indexed:
    """The indexed rows of the record at ``root``, read the routine way: a routine check
    (``walk``, or the one given), then, in each closed day it confirmed by its digest, only the
    rows its trusted entry indexes, read where the entry says they are; in each day file it
    walked, the rows the walk indexed. A closed day confirmed by its digest is the day the
    anchors vouch for, so its index is too: a row added, changed or removed in it changes its
    digest, and the day is then walked row by row (and the chain check says so).

    When the chain does not verify, every row of the record is read for them, as before
    (``record.rows``): what these rows are checked for is still found, and the chain's own
    problem is the chain check's to say."""
    from .record import indexed, rows

    if walked is None:
        walked = walk(root, live=True)
    if not walked.verdict.ok:
        return Indexed([row for row in rows(root) if indexed(row)], "every row read (the chain does not verify)",
                       whole=True, walk=walked)
    out: List[Dict[str, Any]] = []
    whole = 0
    for path, places in walked.indexed:
        found = _read_at(path, places) if places is not None else None
        if found is None:
            found, whole = _indexed_in(path), whole + 1
        out.extend(found)
    how = walked.how() + (f"; {whole} day file(s) without an index read whole" if whole else "")
    return Indexed(out, how, read_whole=whole, walk=walked)


def _read_at(path: Path, places: Dict[int, int]) -> Optional[List[Dict[str, Any]]]:
    """The rows at ``places`` (``{seq: offset}``) in ``path``; None if any is not the row
    indexed there (the file changed since it was walked or confirmed)."""
    from .record import row_hash

    out = []
    try:
        with path.open("rb") as handle:
            for seq, at in sorted(places.items()):
                handle.seek(at)
                raw = handle.readline()
                row = json.loads(raw.decode("utf-8")) if raw.endswith(b"\n") else None
                if not isinstance(row, dict) or row.get("seq") != seq or row_hash(row) != row.get("hash"):
                    return None
                out.append(row)
    except (OSError, ValueError):
        return None
    return out


def _indexed_in(path: Path) -> List[Dict[str, Any]]:
    """Every indexed row of one day file, each row read (a last line being written is not
    one yet)."""
    from .record import indexed

    out = []
    with path.open("rb") as handle:
        for raw in handle:
            if not raw.endswith(b"\n"):
                break
            row = json.loads(raw.decode("utf-8"))
            if isinstance(row, dict) and indexed(row):
                out.append(row)
    return out
