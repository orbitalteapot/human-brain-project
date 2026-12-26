"""Session replay: watch a research session again, from above or from any angle, and check it.

    python -m brain.research.replay SESSION_ID --root research --out replay.html    # in a browser
    python -m brain.research.replay SESSION_ID --verify                              # files vs the chain
    python -m brain.research.replay SESSION_ID --bundle DIR                          # for the 3D replay:
    godot --path world/realistic -- --replay DIR [--from T --to T] [--speed X]

The research record holds the entity's side of a session; the world's side (where
everyone was, how they stood, what they held, doors, lights, the time of day) is in the
**world snapshots** (``world/snapshots.py``) that both worlds write while a session is
open (or always, ``--snapshots DIR``). This module ties the two together:

* ``wire(record, world)`` is the life's one line: it makes or finds the world's snapshot
  writer and ``attach``es it. ``attach(record, snapshots)`` makes the record drive it: a
  ``session.begin`` row starts a session's segments, a ``session.end`` row seals them and
  writes one ``replay`` row per sealed file, ``{"path", "file", "hash" (SHA-256),
  "bytes", "frames", "keyframes", "first_tick", "last_tick", "t0", "t1", "sessions",
  "world", "format", "version"}``, into the chain. ``seal`` writes those rows for any
  segments; ``RemoteSnapshots`` is the realistic world's writer, over its admin socket.
* ``verify`` checks a session's files against the chain: the chain must verify, and each
  file's bytes must still hash to what its latest ``replay`` row says.
* ``browser_replay`` builds a self-contained page (no external resources, offline, light
  or dark): the house from above with everyone in it, a timeline with the markers and
  every line heard and said, the words as subtitles, the entity's state traces beside it,
  and a table of where everyone is at each moment; play, pause, seek and step.
* ``bundle`` writes a folder the 3D replay (``world/realistic/scripts/replay.gd``) plays:
  the session's segments and ``timeline.json`` (words, markers, the session's window).
* ``forget`` takes a person who withdrew out of every snapshot file (their body, their
  name), and writes a ``replay`` row for each rewritten file with ``"supersedes"`` (the
  hash it replaces) and ``"reason": "forget"``; ``brain.research.governance`` calls it.

Pseudonymised unless asked otherwise (``identified``), as the reports are: body names
and words go through the same pseudonyms (``export.Pseudonymiser``).
``docs/research/replay.md`` is the walk-through.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from world import snapshots as sn

from . import _charts as c
from .analysis import ResearchData, check, load, trace_columns
from .export import Pseudonymiser, people_seen
from .record import DEFAULT_ROOT, FORGOTTEN, ResearchRecord, Verdict, rows

PathLike = Union[str, Path]
KIND = "replay"
#: Where the life keeps its snapshot segments, under the record's folder.
FOLDER = "replay"
#: Most frames a browser replay carries; a longer session is thinned evenly.
MAX_FRAMES = 40_000


# ------------------------------------------------------------------ writing rows
def _relative(root: Path, path: PathLike) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return str(path)


def seal(record: ResearchRecord, segments: Iterable[Dict[str, Any]], **extra: Any) -> List[Dict[str, Any]]:
    """One ``replay`` row per sealed segment (``SnapshotWriter`` infos, or index
    entries); returns the rows. ``extra`` goes into each row's data (``supersedes``,
    ``reason``).

    A record written by its writer process (``recorder.RemoteRecord``: the life under its
    own account) cannot be given files by path: each file is sent to the writer
    (``send``), which keeps it in the record's ``replay/`` folder, checks its hash and
    writes the row; the life's own copy is then removed."""
    if getattr(record, "remote", False) and not extra:
        return [row for row in (send(record, info) for info in segments) if row is not None]
    out = []
    # The record's own folder: a life whose record is written by another process
    # (``recorder.RemoteRecord``) keeps its snapshots in its own folder, named absolutely.
    base = getattr(record, "record_root", None) or record.root
    for info in segments:
        data = {"path": _relative(base, info.get("path") or info["file"]), "file": info["file"],
                "hash": info["sha256"], "bytes": info.get("bytes"), "frames": info.get("frames"),
                "keyframes": info.get("keyframes"), "first_tick": info.get("first_tick"),
                "last_tick": info.get("last_tick"), "t0": info.get("t0"), "t1": info.get("t1"),
                "sessions": list(info.get("sessions") or []), "world": info.get("world"),
                "format": info.get("format", sn.FORMAT), "version": info.get("version", sn.VERSION), **extra}
        out.append(record.event(KIND, data, tick=info.get("last_tick")))
    return out


#: Bytes of a snapshot file per request to the record's writer (base64 keeps a request
#: under ``recorder.MAX_REQUEST``).
CHUNK = 512 << 10
#: The largest snapshot file the writer takes (an hour is well under a megabyte).
MAX_FILE = 256 << 20
_FILE = re.compile(r"^snap-[0-9A-Za-z._-]{1,120}\.jsonl\.gz$")


def send(record, info: Dict[str, Any], keep: bool = False) -> Optional[Dict[str, Any]]:
    """Send one sealed snapshot file to the record's writer process in pieces
    (``recorder`` op ``replay``) and return the ``replay`` row it wrote; the life's copy is
    removed once the writer has it (``keep``: not). A file that cannot be read is
    reported as a ``note`` and skipped."""
    import base64

    path = Path(info.get("path") or info["file"])
    try:
        data = path.read_bytes()
    except OSError as error:
        record.note(f"replay: the snapshot file {info.get('file')} could not be read ({error})")
        return None
    described = {k: info.get(k) for k in ("file", "sha256", "bytes", "frames", "keyframes", "first_tick",
                                          "last_tick", "t0", "t1", "sessions", "world", "format", "version")}
    row = None
    offset = 0
    while True:
        piece = data[offset:offset + CHUNK]
        last = offset + len(piece) >= len(data)
        row = record.call("replay", file=str(info["file"]), offset=offset,
                          data=base64.b64encode(piece).decode("ascii"), last=last,
                          info=described if last else None)
        offset += len(piece)
        if last:
            break
    if not keep:
        try:
            path.unlink()
        except OSError:
            pass
    return row


def receive(record: ResearchRecord, request: Dict[str, Any], uploads: Dict[str, int]) -> Optional[Dict[str, Any]]:
    """The writer's side of ``send``: one piece of a snapshot file (``file``, ``offset``,
    ``data`` in base64, ``last``; with the last, ``info``: what ``SnapshotWriter`` sealed).
    Pieces go into ``replay/<file>.part``; with the last, the file's SHA-256 must be the
    one sealed, it takes its name, and its ``replay`` row is written (returned)."""
    import base64
    import binascii

    from .record import file_mode, shared_with_group

    name = str(request.get("file") or "")
    if not _FILE.match(name):
        raise ValueError("a snapshot file is named snap-....jsonl.gz")
    offset = request.get("offset")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise ValueError('"offset" must be a whole number')
    try:
        piece = base64.b64decode(str(request.get("data") or ""), validate=True)
    except (binascii.Error, ValueError) as error:
        raise ValueError(f'"data" is not base64 ({error})') from None
    folder = Path(record.root) / FOLDER
    if not folder.exists():
        folder.mkdir(parents=True, exist_ok=True)
        os.chmod(folder, 0o2750 if shared_with_group(record.root) else 0o700)
    part = folder / (name + ".part")
    if offset != uploads.get(name, 0 if offset == 0 else -1):
        uploads.pop(name, None)
        raise ValueError(f"{name}: a piece at {offset} was not expected (start again at 0)")
    if offset + len(piece) > MAX_FILE:
        uploads.pop(name, None)
        raise ValueError(f"{name}: larger than {MAX_FILE} bytes")
    flags = os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if offset == 0 else os.O_APPEND) | getattr(os, "O_NOFOLLOW", 0)
    handle = os.open(part, flags, file_mode(record.root))
    try:
        os.write(handle, piece)
    finally:
        os.close(handle)
    uploads[name] = offset + len(piece)
    if not request.get("last"):
        return None
    uploads.pop(name, None)
    info = request.get("info")
    if not isinstance(info, dict):
        raise ValueError('the last piece carries "info"')
    digest = sn.sha256_file(part)
    if digest != info.get("sha256"):
        part.unlink()
        raise ValueError(f"{name}: its bytes hash to {digest}, not to {info.get('sha256')}")
    target = folder / name
    if target.exists() and sn.sha256_file(target) != digest:
        part.unlink()
        raise ValueError(f"{name}: a different file of that name is in the record")
    os.replace(part, target)
    entry = {k: info.get(k) for k in ("file", "sha256", "bytes", "frames", "keyframes", "first_tick", "last_tick",
                                      "t0", "t1", "sessions", "world", "format", "version")}
    entry.update(file=name, path=str(target), sha256=digest, bytes=target.stat().st_size)
    return seal(record, [entry])[0]


def seal_index(record: ResearchRecord, directory: PathLike) -> List[Dict[str, Any]]:
    """``replay`` rows for every segment in ``directory``'s index the record does not
    have yet (segments recorded outside any session, ``--snapshots`` always)."""
    known = {(row["data"].get("file"), row["data"].get("hash")) for row in rows(record.root, kinds=[KIND])}
    fresh = [dict(entry, path=str(Path(directory) / entry["file"])) for entry in sn.read_index(directory)
             if (entry["file"], entry["sha256"]) not in known]
    return seal(record, fresh)


class RemoteSnapshots:
    """The realistic world's snapshot writer, driven over its admin socket
    (``world.realistic_client.RealisticWorld``; the world runs with ``--snapshots DIR``).
    The paths in what ``end_session`` returns are the world PC's."""

    def __init__(self, world):
        self.world = world

    def begin_session(self, sid: str) -> Dict[str, Any]:
        """Ask the world to start recording session ``sid``'s snapshots."""
        return self.world._call("snapshots", op="begin", session=sid)

    def end_session(self, sid: str) -> List[Dict[str, Any]]:
        """Ask the world to seal session ``sid``'s snapshot files; the entries of the files
        it sealed."""
        return list(self.world._call("snapshots", op="end", session=sid).get("sealed") or [])

    def status(self) -> Dict[str, Any]:
        """What the world's snapshot writer is doing."""
        return self.world._call("snapshots", op="status")


def snapshots_of(world) -> Optional[Any]:
    """The snapshot writer of a world the life lives in: the reference world's
    ``snapshots`` attribute, or the realistic world's over its socket; None if neither."""
    writer = getattr(world, "snapshots", None)
    if writer is not None and hasattr(writer, "end_session"):
        return writer
    if hasattr(world, "_call"):
        return RemoteSnapshots(world)
    return None


def wire(record: ResearchRecord, world, folder: Optional[PathLike] = None, mode: str = "session",
         rate: float = sn.DEFAULT_RATE):
    """The one call a life makes, once it has its record and its world: the reference
    world in process gets a ``SnapshotWriter`` in the record's ``replay/`` folder
    (``mode="session"``: only while a research session is open); a world over a socket
    (the realistic world, started with ``--snapshots DIR``) is driven over its admin
    socket. Then ``attach``. Returns the snapshot writer (``close()`` it when the life
    ends), or None for a world that keeps no snapshots (the fake world)."""
    if hasattr(world, "_call"):
        snapshots = RemoteSnapshots(world)
    elif hasattr(world, "agents") and hasattr(getattr(world, "place", None), "to_dict") and hasattr(world, "tick"):
        # the reference world (its ``place`` a Place; the fake room's is a method: no snapshots)
        snapshots = getattr(world, "snapshots", None)
        if snapshots is None:
            snapshots = sn.SnapshotWriter(Path(folder) if folder is not None else Path(record.root) / FOLDER,
                                          rate=rate, mode=mode).attach(world)
    else:
        return None
    attach(record, snapshots)
    return snapshots


def attach(record: ResearchRecord, snapshots) -> Callable[[Dict[str, Any]], None]:
    """Let the record drive the snapshot writer: sessions begun and ended in the record
    begin and end the world's recording, and each sealed file gets its ``replay`` row
    (written while the session is still open, so it carries the session's id). Returns
    the listener. A failure is written as a ``note``; it never costs the record a row."""

    def replay_listener(row: Dict[str, Any]) -> None:
        kind = row.get("kind")
        if kind not in ("session.begin", "session.end"):
            return
        sid = (row.get("data") or {}).get("id")
        if not sid:
            return
        try:
            if kind == "session.begin":
                snapshots.begin_session(sid)
            else:
                seal(record, snapshots.end_session(sid))
        except Exception as error:  # noqa: BLE001 — the world may be gone; the record goes on
            record.note(f"replay: the world's snapshots could not be {'begun' if kind == 'session.begin' else 'sealed'}"
                        f" for {sid} ({type(error).__name__}: {error})")

    record.listeners.append(replay_listener)
    return replay_listener


# ------------------------------------------------------------------ finding and checking
@dataclass
class FileCheck:
    """One snapshot file checked against the ``replay`` row that sealed it: where it was
    found, the hash the row recorded and the file's own, and what is wrong (``""`` when
    nothing)."""

    file: str
    path: Optional[Path]
    recorded: str
    actual: Optional[str]
    row: Dict[str, Any]
    problem: str = ""

    @property
    def ok(self) -> bool:
        """Whether the file is there and matches its row."""
        return not self.problem


@dataclass
class ReplayVerdict:
    """A session's replay checked: the record's chain, and each snapshot file its rows name."""

    chain: Verdict
    files: List[FileCheck]

    @property
    def ok(self) -> bool:
        """Whether the chain verifies and the session has snapshot files, every one matching
        its row."""
        return self.chain.ok and bool(self.files) and all(f.ok for f in self.files)

    def describe(self) -> str:
        """The check in lines: the chain, then each file."""
        lines = [f"record: {self.chain.describe()}"]
        if not self.files:
            lines.append("no replay rows for this session")
        for f in self.files:
            lines.append(f"{f.file}: " + ("matches the chain (row "
                                          f"{f.row.get('seq')}, {f.row['data'].get('frames')} frames)"
                                          if f.ok else f.problem))
        return "\n".join(lines)


def replay_rows(root: PathLike, session: Optional[str] = None) -> List[Dict[str, Any]]:
    """The latest ``replay`` row for each snapshot file (a later row for the same file
    supersedes an earlier one: a file rewritten when a person was forgotten), optionally
    only those covering ``session``, in the order the files were sealed."""
    latest: Dict[str, Dict[str, Any]] = {}
    for row in rows(root, kinds=[KIND]):
        data = row.get("data") or {}
        if data.get("file"):
            latest[data["file"]] = row
    out = [row for row in latest.values()
           if session is None or session in (row["data"].get("sessions") or [])]
    return sorted(out, key=lambda row: (row["data"].get("t0") or 0, row["seq"]))


def locate(root: PathLike, data: Dict[str, Any], directories: Sequence[PathLike] = ()) -> Optional[Path]:
    """Where a ``replay`` row's file is: its own path (relative to the record's folder,
    or absolute), the record's ``replay/`` folder, or one of ``directories``."""
    root = Path(root)
    path = Path(str(data.get("path") or ""))
    candidates = [path if path.is_absolute() else root / path, root / FOLDER / str(data.get("file"))]
    candidates += [Path(d) / str(data.get("file")) for d in directories]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def verify(root: PathLike = DEFAULT_ROOT, session: Optional[str] = None,
           directories: Sequence[PathLike] = (), verdict: Optional[Verdict] = None) -> ReplayVerdict:
    """Check snapshot files against the chain: the record must verify, and each file's
    SHA-256 must be what its latest ``replay`` row says."""
    verdict = verdict or check(root)
    files = []
    for row in replay_rows(root, session):
        data = row["data"]
        path = locate(root, data, directories)
        if path is None:
            files.append(FileCheck(data["file"], None, data["hash"], None, row, "file not found"))
            continue
        actual = sn.sha256_file(path)
        problem = "" if actual == data["hash"] else (
            f"its bytes do not match the chain (row {row['seq']} says {data['hash'][:16]}, the file hashes to "
            f"{actual[:16]}): changed since it was sealed")
        if not verdict.ok and not problem:
            problem = "the record's chain does not verify, so its hash cannot be trusted"
        files.append(FileCheck(data["file"], path, data["hash"], actual, row, problem))
    return ReplayVerdict(verdict, files)


# ------------------------------------------------------------------ a session's frames
@dataclass
class Frames:
    """A session's world frames, full states, in time order, from one or more files."""

    head: Dict[str, Any]
    ticks: List[int]
    times: List[float]
    states: List[Dict[str, Any]]
    files: List[FileCheck] = field(default_factory=list)
    unsealed: List[str] = field(default_factory=list)       # files read that no replay row names

    @property
    def plan(self) -> Dict[str, Any]:
        """The world's plan (its rooms and furniture) as the first segment's head gives it."""
        return self.head.get("plan") or {}


def session_frames(root: PathLike, sid: str, directories: Sequence[PathLike] = (),
                   start: Optional[float] = None, end: Optional[float] = None,
                   checked: Optional[ReplayVerdict] = None, include_unsealed: bool = True) -> Frames:
    """Every frame of ``sid`` from its sealed files (``verify``'d), and, when the record
    names none, from segments in ``directories`` whose index says they cover it or
    whose frames fall in its window (recorded ``always``, not sealed into the record)."""
    checked = checked or verify(root, sid, directories)
    paths = [(f.path, f) for f in checked.files if f.path is not None]
    unsealed: List[str] = []
    if include_unsealed and not paths:
        window = _session_window(root, sid)
        for directory in list(directories) + [Path(root) / FOLDER]:
            for entry in sn.read_index(directory):
                covers = sid in (entry.get("sessions") or []) or (
                    window and entry.get("t0") is not None and entry["t0"] <= window[1] and entry["t1"] >= window[0])
                path = Path(directory) / entry["file"]
                if covers and path.is_file() and path.name not in unsealed:
                    paths.append((path, None))
                    unsealed.append(path.name)
    head: Dict[str, Any] = {}
    ticks, times, states = [], [], []
    for path, _ in sorted(paths, key=lambda item: item[0].name):
        segment = sn.read(path, start=start, end=end)
        head = head or segment.head
        ticks += segment.ticks
        times += segment.times
        states += segment.states
    order = sorted(range(len(times)), key=lambda i: (times[i], ticks[i]))
    return Frames(head, [ticks[i] for i in order], [times[i] for i in order], [states[i] for i in order],
                  checked.files, unsealed)


def _session_window(root: PathLike, sid: str) -> Optional[Tuple[float, float]]:
    path = Path(root) / "sessions" / f"{sid}.json"
    try:
        info = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    started = info.get("started")
    ended = info.get("ended")
    return (float(started), float(ended if ended is not None else math.inf)) if started is not None else None


# ------------------------------------------------------------------ the browser replay
def _cp(values: Sequence[Any]) -> List[List[Any]]:
    """Change points: ``[[frame index, value], ...]`` wherever the value changes."""
    out: List[List[Any]] = []
    last: Any = object()
    for i, value in enumerate(values):
        if value != last:
            out.append([i, value])
            last = value
    return out


def _names(data: ResearchData, frames: Frames, identified: bool) -> Callable[[Any], Any]:
    if identified:
        return lambda value: value
    extra = []
    for state in frames.states[:1] + frames.states[::max(1, len(frames.states) // 200)]:
        for body in state.get("bodies", {}).values():
            if body.get("kind") in ("person", "visitor") and body.get("name") not in extra:
                extra.append(body.get("name"))
    seen = people_seen(data)
    names = Pseudonymiser(data.registry, seen + [n for n in extra if n not in seen])
    return names.text


def _bin(t: np.ndarray, v: np.ndarray, most: int = 600) -> Tuple[List[float], List[Optional[float]]]:
    """At most ``most`` points of a trace for the replay's charts: the mean of equal-width
    time bins (non-finite values left out, a bin without one ``None``)."""
    if len(t) <= most:
        return [round(float(x), 2) for x in t], [None if not np.isfinite(y) else round(float(y), 4) for y in v]
    edges = np.linspace(t[0], t[-1], most + 1)
    which = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, most - 1)
    xs, ys = [], []
    for k in range(most):
        mask = which == k
        if mask.any():
            values = v[mask]
            values = values[np.isfinite(values)]
            xs.append(round(float(t[mask].mean()), 2))
            ys.append(round(float(values.mean()), 4) if len(values) else None)
    return xs, ys


def payload(data: ResearchData, sid: str, frames: Frames, identified: bool = False,
            max_frames: int = MAX_FRAMES) -> Dict[str, Any]:
    """Everything the browser replay draws, as plain JSON (positions in centimetres,
    angles in milliradians, times in seconds from the session's start)."""
    name = _names(data, frames, identified)
    subset = data.subset(session=sid)
    info = subset.sessions.iloc[0] if not subset.sessions.empty else None
    t0 = float(info["started"]) if info is not None and c.finite(info["started"]) is not None else (
        frames.times[0] if frames.times else (data.time_range()[0] or 0.0))
    t1 = float(info["ended"]) if info is not None and c.finite(info["ended"]) is not None else (
        frames.times[-1] if frames.times else (data.time_range()[1] or t0))
    keep = list(range(len(frames.states)))
    if len(keep) > max_frames:
        keep = sorted(set(np.linspace(0, len(keep) - 1, max_frames).astype(int).tolist()))
    states = [frames.states[i] for i in keep]
    times = [round(frames.times[i] - t0, 3) for i in keep]
    ticks = [frames.ticks[i] for i in keep]

    def column(category: str, key: str, fld: str) -> List[Any]:
        return [(s.get(category) or {}).get(key, {}).get(fld) if (s.get(category) or {}).get(key) is not None
                else None for s in states]

    def ids(category: str) -> List[str]:
        out: List[str] = []
        for s in states:
            for key in (s.get(category) or {}):
                if key not in out:
                    out.append(key)
        return out

    bodies = []
    for key in ids("bodies"):
        first = next(s["bodies"][key] for s in states if key in s.get("bodies", {}))
        present = [None if v is None else bool(v) for v in column("bodies", key, "present")]
        xs, ys = column("bodies", key, "x"), column("bodies", key, "y")
        bodies.append({
            "id": key, "name": name(first.get("name", key)), "kind": first.get("kind", ""),
            "color": first.get("color") or [0.5, 0.5, 0.5], "height": first.get("height"),
            "look": first.get("look"),                 # the being's look (world/being.py), or None
            "x": [x if p else None for x, p in zip(xs, present)], "y": [y if p else None for y, p in zip(ys, present)],
            "h": column("bodies", key, "h"),
            "gy": _cp(column("bodies", key, "gy")), "pose": _cp(column("bodies", key, "pose")),
            "say": _cp([bool(v) for v in column("bodies", key, "say")]),
            "hold": _cp(column("bodies", key, "hold")), "asleep": _cp([bool(v) for v in column("bodies", key, "asleep")]),
            "zone": _cp(column("bodies", key, "zone")), "doing": _cp([name(v) for v in column("bodies", key, "doing")]),
            "gest": _cp(column("bodies", key, "gest")), "present": _cp(present),
            "names": _cp([name(v) for v in column("bodies", key, "name")])})
    things = []
    for key in ids("things"):
        first = next(s["things"][key] for s in states if key in s.get("things", {}))
        pos = [None if (s.get("things") or {}).get(key) is None else
               [s["things"][key].get("x"), s["things"][key].get("y"), s["things"][key].get("z")] for s in states]
        things.append({"id": key, "kind": first.get("kind", ""), "color": first.get("color"),
                       "p": _cp(pos), "by": _cp(column("things", key, "by")), "lit": _cp(column("things", key, "lit")),
                       "open": _cp(column("things", key, "open")), "hidden": _cp(column("things", key, "hidden"))})
    doors = [{"id": key, "open": _cp(column("doors", key, "open")), "locked": _cp(column("doors", key, "locked"))}
             for key in ids("doors")]
    lights = [{"id": key, "kind": next(s["lights"][key].get("kind") for s in states if key in s.get("lights", {})),
               "on": _cp(column("lights", key, "on"))} for key in ids("lights")]
    mirrors = [{"id": key, "covered": _cp(column("mirrors", key, "covered"))} for key in ids("mirrors")]
    media = [{"id": key, "kind": next(s["media"][key].get("kind") for s in states if key in s.get("media", {})),
              "playing": _cp(column("media", key, "playing")), "title": _cp(column("media", key, "title"))}
             for key in ids("media")]
    env = {fld: _cp([(s.get("env") or {}).get(fld) for s in states]) for fld in ("clock", "day", "sun", "rain", "var")}

    utter = subset.utterances
    words = []
    for row in utter.sort_values(["t", "seq"]).itertuples() if not utter.empty else []:
        kind = "film" if row.media else ("thought" if row.said_as == "thought" else row.kind)
        words.append({"t": round(float(row.t) - t0, 3), "kind": kind, "who": name(row.speaker or ""),
                      "to": name(row.to or ""), "text": name(row.text if isinstance(row.text, str) else "")})
    markers = []
    for i, row in enumerate(subset.markers.sort_values("t").itertuples() if not subset.markers.empty else []):
        markers.append({"n": i + 1, "t": round(float(row.t) - t0, 3), "label": name(row.label or ""),
                        "note": name(row.note or "") if isinstance(row.note, str) else "",
                        "who": name(row.who or "") if isinstance(row.who, str) else ""})
    events = []
    for row in subset.scenarios.itertuples() if not subset.scenarios.empty else []:
        events.append({"t": round(float(row.t) - t0, 3), "kind": "scenario", "text": f"scenario: {getattr(row, 'name', '')}"})
    for row in subset.welfare.itertuples() if not subset.welfare.empty else []:
        rule = getattr(row, "rule", "") or getattr(row, "channel", "")
        events.append({"t": round(float(row.t) - t0, 3), "kind": "welfare",
                       "text": f"welfare: {rule} ({getattr(row, 'action', '') or ''})"})
    traces = []
    groups = trace_columns(subset)
    states_table = subset.states.sort_values("t") if not subset.states.empty else subset.states
    for group, columns in (("affect", groups["affect"]), ("confidence", groups["confidence"]),
                           ("needs", groups["needs"][:4]), ("interoception", groups["interoception"][:4])):
        for col in columns:
            xs, ys = _bin(states_table["t"].to_numpy(float) - t0, states_table[col].to_numpy(float))
            traces.append({"name": col.split(".", 1)[-1], "group": group, "t": xs, "v": ys})
    head = frames.head
    return {
        # The title is personal (it may name someone): pseudonymised as the words are.
        "sid": sid, "title": name(str(info["title"])) if info is not None and isinstance(info["title"], str) else sid,
        "t0": t0, "t1": t1, "duration": round(t1 - t0, 3), "pseudonymised": not identified,
        "plan": head.get("plan") or {}, "world": head.get("world", ""), "rate": head.get("rate"),
        "house": head.get("house") or {}, "variation": sn.variation_key(head.get("variation")),
        "t": times, "n": ticks, "bodies": bodies, "things": things, "doors": doors, "lights": lights,
        "mirrors": mirrors, "media": media, "env": env, "words": words, "markers": markers, "events": events,
        "traces": traces, "thinned": len(keep) < len(frames.states),
        "files": [{"file": f.file, "frames": f.row["data"].get("frames"), "ok": f.ok, "problem": f.problem}
                  for f in frames.files] + [{"file": u, "frames": None, "ok": False,
                                             "problem": "not sealed into the record (no replay row)"}
                                            for u in frames.unsealed]}


def browser_replay(data: ResearchData, sid: str, frames: Frames, identified: bool = False,
                   report_href: Optional[str] = None) -> str:
    """The self-contained HTML replay of a session (``data``: at least that session's
    rows, from ``analysis.load``; ``frames``: ``session_frames``)."""
    model = payload(data, sid, frames, identified)
    files = model["files"]
    sealed_ok = bool(files) and all(f["ok"] for f in files)
    badges = [c.badge(f"Chain intact: {data.verdict.rows:,} rows verified", "good", "✓") if data.verdict.ok
              else c.badge("Chain BROKEN", "critical", "✕")]
    if not files:
        badges.append(c.badge("No world snapshots for this session", "warning", "!"))
    elif sealed_ok:
        badges.append(c.badge(f"{len(files)} snapshot file{'s match' if len(files) != 1 else ' matches'} the chain",
                              "good", "✓"))
    else:
        badges.append(c.badge("Snapshot files NOT verified against the chain", "critical", "✕"))
    badges.append(c.badge("Pseudonymised", "info", "P") if not identified
                  else c.badge("Identified: names shown (keep on the Spark)", "warning", "!"))
    meta = (f"{sid} · {c.when(model['t0'])} – {c.when(model['t1'])} UTC · {c.duration(model['duration'])} · "
            f"{model['world'] or 'no'} world · {len(model['t']):,} frames"
            + (f" at {model['rate']:g} per second" if model.get("rate") else "")
            + (" (thinned)" if model["thinned"] else "")
            + (f" · house variation {model['variation']}" if model["variation"] else ""))
    link = (f' · <a href="{c.esc(report_href)}">the session report</a>' if report_href else "")
    problems = "".join(f'<li><span class="mono">{c.esc(f["file"])}</span>: {c.esc(f["problem"])}</li>'
                       for f in files if not f["ok"])
    body = (f'<style>{STYLE}</style>'
            f'<header class="top"><div><div class="eyebrow">Session replay</div><h1>{c.esc(model["title"])}</h1>'
            f'<p class="meta">{c.esc(meta)}{link}</p><div class="badges">{"".join(badges)}</div>'
            + (f'<ul class="problems">{problems}</ul>' if problems else "")
            + '</div><button id="theme" type="button" aria-label="Switch between light and dark">Dark</button></header>'
            + LAYOUT
            + f'<script type="application/json" id="replay-data">{c.script_json(model)}</script>'
            + f"<script>{PLAYER}</script>"
            + '<footer>Generated by brain.research.replay from the record folder and the world snapshots. Positions '
              'are the world\'s own, to the centimetre; words are exactly what the record holds (“[forgotten]” where a '
              'person withdrew). Times are UTC; “+” times are from the session\'s start.</footer>')
    return c.page(f"{model['title']} — session replay", body)


STYLE = """
main { max-width: 1320px; }
.problems { color: var(--critical); margin: 6px 0 0; padding-left: 18px; font-size: 13px; }
.stage { display: grid; grid-template-columns: minmax(0, 1fr) 380px; gap: 14px; align-items: start; }
@media (max-width: 980px) { .stage { grid-template-columns: 1fr; } }
.mapbox { position: relative; background: var(--surface); border: 1px solid var(--ring); border-radius: 12px; overflow: hidden; }
svg.map { width: 100%; height: auto; display: block; background: var(--page); touch-action: none; }
svg.map .zone { stroke: none; }
svg.map .zone-label { fill: var(--ink2); font: 0.32px system-ui, sans-serif; }
svg.map .furn { fill-opacity: .55; stroke: var(--axis); stroke-width: .02; }
svg.map .wall { stroke: var(--ink); stroke-width: .15; stroke-linecap: square; }
svg.map .wall.fence { stroke: var(--ink2); stroke-width: .05; stroke-dasharray: .2 .12; }
svg.map .wall.window { stroke: #6aaed6; stroke-width: .12; }
svg.map .mirror { stroke: #9ab8d8; stroke-width: .12; }
svg.map .mirror.covered { stroke: var(--ink2); stroke-dasharray: .1 .1; }
svg.map .door { stroke: #a5672f; stroke-width: .1; }
svg.map .door.open { stroke-width: .04; stroke-dasharray: .12 .08; }
svg.map .body-dot { stroke: var(--surface); stroke-width: .05; }
svg.map .being .body-dot { stroke: var(--ink); stroke-width: .07; }
svg.map .heading { stroke: var(--ink); stroke-width: .05; }
svg.map .gaze { stroke: var(--s1); stroke-width: .03; stroke-dasharray: .1 .08; }
svg.map .speaking { fill: none; stroke: var(--s2); stroke-width: .06; }
svg.map .body-label { fill: var(--ink); font: 600 0.34px system-ui, sans-serif; paint-order: stroke;
  stroke: var(--page); stroke-width: .08; }
svg.map .asleep-z { fill: var(--ink2); font: 0.4px system-ui, sans-serif; }
svg.map .thing { stroke: var(--ink2); stroke-width: .015; }
svg.map .glow { fill: #ffd166; opacity: .28; }
svg.map .trail { fill: none; stroke-width: .05; stroke-opacity: .45; }
.subs { position: absolute; left: 0; right: 0; bottom: 10px; display: flex; flex-direction: column; align-items: center;
  gap: 4px; pointer-events: none; }
.subs div { background: rgba(11,11,11,.72); color: #fff; padding: 3px 10px; border-radius: 6px; font-size: 15px; max-width: 90%; }
.subs .who { font-weight: 600; margin-right: 6px; }
.subs .thought { font-style: italic; opacity: .85; }
.controls { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; margin: 10px 0 6px; }
.controls .readout { font-variant-numeric: tabular-nums; color: var(--ink2); font-size: 13px; margin-left: 6px; }
.controls select, .controls label { font: inherit; font-size: 13px; color: var(--ink); }
.controls select { background: var(--surface); border: 1px solid var(--ring); border-radius: 8px; padding: 3px 6px; }
svg.timeline { width: 100%; height: auto; display: block; cursor: pointer; touch-action: none; }
svg.timeline text { fill: var(--ink2); font: 11px system-ui, sans-serif; }
svg.timeline .lane { fill: var(--wash); }
svg.timeline .head { stroke: var(--critical); stroke-width: 2; }
svg.timeline .tick { stroke: var(--axis); }
svg.timeline:focus { outline: none; }
svg.timeline:focus-visible { outline: 2px solid var(--axis); outline-offset: 2px; }
.side td:last-child { white-space: nowrap; }
.side h3 { font-size: 13px; margin: 0 0 4px; color: var(--ink2); font-weight: 600; }
.side .card { background: var(--surface); border: 1px solid var(--ring); border-radius: 12px; padding: 10px 12px; margin-bottom: 10px; }
.side table { font-size: 12px; }
.side svg.trace { width: 100%; height: auto; display: block; }
svg.trace text { fill: var(--ink2); font: 10px system-ui, sans-serif; }
svg.trace .series { fill: none; stroke-width: 1.6; }
svg.trace .now { stroke: var(--critical); stroke-width: 1; }
.lines { max-height: 260px; overflow: auto; font-size: 13px; }
.lines p { margin: 0; padding: 2px 4px; border-radius: 4px; cursor: pointer; }
.lines p:hover { background: var(--wash); }
.lines p.current { background: var(--wash); outline: 1px solid var(--axis); }
.lines .t { color: var(--ink2); font-variant-numeric: tabular-nums; margin-right: 6px; }
.lines .m { font-weight: 600; }
"""

LAYOUT = """
<section class="card" aria-label="The replay">
  <div class="stage">
    <div>
      <div class="mapbox"><svg class="map" id="map" role="img" aria-label="The house from above, with everyone in it">
        <g id="plan"></g><g id="glows"></g><g id="trails"></g><g id="things"></g><g id="bodies"></g></svg>
        <div class="subs" id="subs" aria-live="polite"></div></div>
      <div class="controls" role="group" aria-label="Playback">
        <button type="button" id="b-start" aria-label="To the start">⏮</button>
        <button type="button" id="b-back5" aria-label="Back five seconds">−5 s</button>
        <button type="button" id="b-prev" aria-label="One frame back">◀ frame</button>
        <button type="button" id="b-play" aria-label="Play">▶ Play</button>
        <button type="button" id="b-next" aria-label="One frame on">frame ▶</button>
        <button type="button" id="b-fwd5" aria-label="On five seconds">+5 s</button>
        <label>speed <select id="speed"><option>0.25</option><option>0.5</option><option selected>1</option>
          <option>2</option><option>4</option><option>8</option><option>16</option></select></label>
        <label><input type="checkbox" id="follow"> follow the entity</label>
        <label><input type="checkbox" id="trails-on" checked> trails</label>
        <span class="readout" id="readout"></span>
      </div>
      <svg class="timeline" id="timeline" viewBox="0 0 1000 96" role="slider" tabindex="0" aria-label="Session time"
        aria-valuemin="0"></svg>
      <p class="sub" id="legend"></p>
    </div>
    <div class="side">
      <div class="card"><h3>Now</h3><div id="now"></div></div>
      <div class="card"><h3>Its inside</h3><div id="traces"></div></div>
      <div class="card"><h3>Words and markers</h3><div class="lines" id="lines"></div></div>
    </div>
  </div>
</section>
"""

PLAYER = r"""
(() => {
  const D = JSON.parse(document.getElementById('replay-data').textContent);
  const NS = 'http://www.w3.org/2000/svg';
  const N = D.t.length;
  const el = (tag, attrs, parent) => { const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]); if (parent) parent.appendChild(e); return e; };
  const rgb = c => c ? `rgb(${Math.round(c[0] * 255)},${Math.round(c[1] * 255)},${Math.round(c[2] * 255)})` : '#888';
  const at = (series, i) => { let lo = 0, hi = series.length - 1, r = null;
    while (lo <= hi) { const m = (lo + hi) >> 1; if (series[m][0] <= i) { r = series[m][1]; lo = m + 1; } else hi = m - 1; }
    return r; };
  const frameAt = s => { let lo = 0, hi = N - 1, r = 0; while (lo <= hi) { const m = (lo + hi) >> 1;
    if (D.t[m] <= s) { r = m; lo = m + 1; } else hi = m - 1; } return r; };
  const fmt = s => { const neg = s < 0; s = Math.abs(s); const m = Math.floor(s / 60), x = s - 60 * m;
    return (neg ? '−' : '+') + m + ':' + x.toFixed(1).padStart(4, '0'); };
  const utc = s => new Date((D.t0 + s) * 1000).toISOString().slice(11, 19);
  const clockText = v => v == null ? '' : String(Math.floor(v / 3600)).padStart(2, '0') + ':' + String(Math.floor(v % 3600 / 60)).padStart(2, '0');

  // ---------------------------------------------------------------- the house
  const P = D.plan || {};
  const B = P.bounds || [-3, -8, 15, 8];
  const map = document.getElementById('map');
  const pad = 0.6;
  const full = [B[0] - pad, -B[3] - pad, (B[2] - B[0]) + 2 * pad, (B[3] - B[1]) + 2 * pad];
  map.setAttribute('viewBox', full.join(' '));
  if (!N) { map.style.display = 'none'; map.parentNode.style.minHeight = '150px'; }
  const plan = document.getElementById('plan');
  for (const z of P.zones || []) {
    const r = z.rect, col = Array.isArray(z.floor) ? z.floor : (z.floor_color || [0.8, 0.8, 0.8]);
    el('rect', {x: r[0], y: -r[3], width: r[2] - r[0], height: r[3] - r[1], class: 'zone', fill: rgb(col),
      'fill-opacity': z.indoor === false ? 0.18 : 0.32}, plan);
    const t = el('text', {x: r[0] + 0.15, y: -r[3] + 0.45, class: 'zone-label'}, plan); t.textContent = z.name;
  }
  for (const f of P.furniture || []) for (const b of f.boxes || []) {
    const r = el('rect', {x: b[0], y: -b[3], width: b[2] - b[0], height: b[3] - b[1], class: 'furn', fill: rgb(f.color)}, plan);
    el('title', {}, r).textContent = f.kind + ' (' + f.id + ')';
  }
  for (const w of P.walls || []) el('line', {x1: w.a[0], y1: -w.a[1], x2: w.b[0], y2: -w.b[1],
    class: 'wall ' + (w.kind || 'wall')}, plan);
  const mirrorEls = {};
  for (const m of P.mirrors || []) mirrorEls[m.id] = el('line', {x1: m.a[0], y1: -m.a[1], x2: m.b[0], y2: -m.b[1], class: 'mirror'}, plan);
  const doorEls = {}, doorGeo = {};
  for (const d of P.doors || []) { doorGeo[d.id] = d;
    doorEls[d.id] = el('line', {x1: d.a[0], y1: -d.a[1], x2: d.b[0], y2: -d.b[1], class: 'door'}, plan); }
  const furnById = {}; for (const f of P.furniture || []) furnById[f.id] = f;

  // ---------------------------------------------------------------- the moving parts
  const bodiesG = document.getElementById('bodies'), thingsG = document.getElementById('things');
  const glowsG = document.getElementById('glows'), trailsG = document.getElementById('trails');
  const being = D.bodies.find(b => b.kind === 'being');
  const B_EL = D.bodies.map(b => {
    const g = el('g', {class: b.kind === 'being' ? 'being' : 'body'}, bodiesG);
    const trail = el('polyline', {class: 'trail', stroke: rgb(b.color)}, trailsG);
    const gaze = el('line', {class: 'gaze'}, g);
    const ring = el('circle', {r: 0.42, class: 'speaking'}, g);
    const dot = el('ellipse', {rx: 0.25, ry: 0.25, class: 'body-dot', fill: rgb(b.color)}, g);
    const head = el('line', {class: 'heading'}, g);
    const held = el('circle', {r: 0.09, fill: '#888'}, g);
    const label = el('text', {class: 'body-label', 'text-anchor': 'middle'}, g);
    const z = el('text', {class: 'asleep-z'}, g); z.textContent = 'z';
    el('title', {}, g).textContent = b.name + ' (' + b.kind + ')'
      + (b.look ? ': ' + b.look.skin + ' skin, ' + b.look.hair + ' hair, ' + b.look.eyes + ' eyes' : '');
    return {g, trail, gaze, ring, dot, head, held, label, z};
  });
  const T_EL = D.things.map(t => el('circle', {r: 0.07, class: 'thing', fill: rgb(t.color)}, thingsG));
  const thingById = {}; D.things.forEach((t, k) => { thingById[t.id] = k; T_EL[k].appendChild(document.createElementNS(NS, 'title')).textContent = t.kind; });
  const L_EL = D.lights.map(() => el('circle', {r: 1.6, class: 'glow'}, glowsG));

  const pos = (b, i, f) => {          // interpolated position in metres, or null
    const x0 = b.x[i], y0 = b.y[i];
    if (x0 == null) return null;
    let x = x0, y = y0;
    if (f > 0 && i + 1 < N && b.x[i + 1] != null) { x += (b.x[i + 1] - x0) * f; y += (b.y[i + 1] - y0) * f; }
    return [x / 100, y / 100];
  };
  const thingPos = (t, i) => { const p = at(t.p, i); return p ? [p[0] / 100, p[1] / 100, p[2] / 100] : null; };

  let cur = 0, playing = false, speed = 1, follow = false, trailsOn = true;
  const draw = () => {
    const i = frameAt(cur);
    const f = N > 1 && i + 1 < N ? Math.max(0, Math.min(1, (cur - D.t[i]) / Math.max(1e-6, D.t[i + 1] - D.t[i]))) : 0;
    D.bodies.forEach((b, k) => {
      const e = B_EL[k], p = pos(b, i, playing ? f : 0);
      if (!p) { e.g.style.display = 'none'; e.trail.style.display = 'none'; return; }
      e.g.style.display = ''; const [x, y] = p; const h = (b.h[i] || 0) / 1000;
      const pose = at(b.pose, i) || 'standing';
      const lying = pose === 'lying' || pose === 'fallen';
      e.dot.setAttribute('cx', x); e.dot.setAttribute('cy', -y);
      e.dot.setAttribute('rx', lying ? 0.5 : pose === 'sitting' ? 0.3 : 0.25); e.dot.setAttribute('ry', lying ? 0.2 : pose === 'sitting' ? 0.3 : 0.25);
      e.dot.setAttribute('transform', lying ? `rotate(${-h * 180 / Math.PI} ${x} ${-y})` : '');
      e.dot.setAttribute('stroke-dasharray', pose === 'sitting' ? '0.08 0.05' : '');
      if (pose === 'fallen') e.dot.style.stroke = 'var(--critical)'; else e.dot.style.stroke = '';
      e.head.setAttribute('x1', x); e.head.setAttribute('y1', -y);
      e.head.setAttribute('x2', x + 0.42 * Math.cos(h)); e.head.setAttribute('y2', -(y + 0.42 * Math.sin(h)));
      const gy = (at(b.gy, i) || 0) / 1000;
      const showGaze = b.kind === 'being';
      e.gaze.style.display = showGaze ? '' : 'none';
      if (showGaze) { e.gaze.setAttribute('x1', x); e.gaze.setAttribute('y1', -y);
        e.gaze.setAttribute('x2', x + 2.2 * Math.cos(h + gy)); e.gaze.setAttribute('y2', -(y + 2.2 * Math.sin(h + gy))); }
      e.ring.setAttribute('cx', x); e.ring.setAttribute('cy', -y); e.ring.style.display = at(b.say, i) ? '' : 'none';
      const hold = at(b.hold, i);
      e.held.style.display = hold ? '' : 'none';
      if (hold) { e.held.setAttribute('cx', x + 0.38 * Math.cos(h - 0.5)); e.held.setAttribute('cy', -(y + 0.38 * Math.sin(h - 0.5)));
        const tk = thingById[hold]; e.held.setAttribute('fill', tk != null ? rgb(D.things[tk].color) : '#888'); }
      e.label.setAttribute('x', x); e.label.setAttribute('y', -y - 0.5); e.label.textContent = at(b.names, i) || b.name;
      e.z.setAttribute('x', x + 0.25); e.z.setAttribute('y', -y - 0.25); e.z.style.display = at(b.asleep, i) ? '' : 'none';
      if (trailsOn) {
        const pts = []; const from = frameAt(D.t[i] - 20);
        const step = Math.max(1, Math.floor((i - from) / 100));
        for (let j = from; j <= i; j += step) if (b.x[j] != null) pts.push((b.x[j] / 100).toFixed(2) + ',' + (-b.y[j] / 100).toFixed(2));
        pts.push(x.toFixed(2) + ',' + (-y).toFixed(2));
        e.trail.setAttribute('points', pts.join(' ')); e.trail.style.display = '';
      } else e.trail.style.display = 'none';
    });
    D.things.forEach((t, k) => {
      const p = thingPos(t, i), hidden = at(t.hidden, i), by = at(t.by, i);
      const e = T_EL[k];
      if (!p || hidden || by) { e.style.display = 'none'; return; }
      e.style.display = ''; e.setAttribute('cx', p[0]); e.setAttribute('cy', -p[1]);
      e.setAttribute('stroke', at(t.lit, i) ? '#f2a600' : ''); });
    D.lights.forEach((l, k) => {
      const on = at(l.on, i); const e = L_EL[k];
      let p = null;
      if (thingById[l.id] != null) p = thingPos(D.things[thingById[l.id]], i);
      else if (furnById[l.id]) { const bx = furnById[l.id].boxes[0]; p = [(bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2]; }
      if (!on || !p) { e.style.display = 'none'; return; }
      e.style.display = ''; e.setAttribute('cx', p[0]); e.setAttribute('cy', -p[1]);
      e.setAttribute('r', l.kind === 'fire' ? 1.2 : 1.8); });
    for (const d of D.doors) { const e = doorEls[d.id]; if (!e) continue;
      const open = at(d.open, i); e.classList.toggle('open', !!open);
      const g = doorGeo[d.id];
      if (open) { const dx = g.b[0] - g.a[0], dy = g.b[1] - g.a[1];
        e.setAttribute('x2', g.a[0] - dy); e.setAttribute('y2', -(g.a[1] + dx)); }
      else { e.setAttribute('x2', g.b[0]); e.setAttribute('y2', -g.b[1]); } }
    for (const m of D.mirrors) { const e = mirrorEls[m.id]; if (e) e.classList.toggle('covered', !!at(m.covered, i)); }
    if (follow && being) { const p = pos(being, i, playing ? f : 0);
      if (p) map.setAttribute('viewBox', [p[0] - 5, -p[1] - 3.5, 10, 7].join(' ')); }
    else map.setAttribute('viewBox', full.join(' '));
    subtitles(); readout(i); nowTable(i); traceCursor(); timelineHead(); currentLine();
  };

  // ---------------------------------------------------------------- words
  const subs = document.getElementById('subs');
  const subtitles = () => {
    const shown = D.words.filter(w => w.t <= cur && w.t > cur - 4.5).slice(-3);
    subs.replaceChildren(...shown.map(w => { const d = document.createElement('div');
      const who = document.createElement('span'); who.className = 'who';
      who.textContent = (w.kind === 'said' || w.kind === 'thought' ? (being ? being.name : 'entity') : (w.who || 'someone'))
        + (w.kind === 'film' ? ' (film)' : '') + (w.kind === 'thought' ? ' (thought)' : '') + (w.to ? ' → ' + w.to : '') + ':';
      const s = document.createElement('span'); if (w.kind === 'thought') s.className = 'thought'; s.textContent = w.text;
      d.append(who, s); return d; }));
  };
  const lines = document.getElementById('lines');
  const items = [...D.words.map(w => ({t: w.t, w})), ...D.markers.map(m => ({t: m.t, m})), ...D.events.map(e => ({t: e.t, e}))]
    .sort((a, b) => a.t - b.t);
  const lineEls = items.map(it => { const p = document.createElement('p');
    const t = document.createElement('span'); t.className = 't'; t.textContent = fmt(it.t); p.append(t);
    const s = document.createElement('span');
    if (it.m) { s.className = 'm'; s.textContent = `marker ${it.m.n}: ${it.m.label}` + (it.m.note ? ' — ' + it.m.note : ''); }
    else if (it.e) { s.className = 'm'; s.textContent = it.e.text; }
    else { const w = it.w; s.textContent = (w.kind === 'said' || w.kind === 'thought' ? 'it' : (w.who || 'someone'))
      + (w.kind === 'film' ? ' (film)' : '') + (w.kind === 'thought' ? ' (thought)' : '') + (w.to ? ' → ' + w.to : '') + ': ' + w.text; }
    p.append(s); p.addEventListener('click', () => seek(it.t)); lines.append(p); return p; });
  if (!items.length) lines.textContent = 'Nothing was heard, said or marked.';
  let lastCurrent = -1;
  const currentLine = () => { let k = -1; for (let j = 0; j < items.length && items[j].t <= cur; j++) k = j;
    if (k === lastCurrent) return; if (lastCurrent >= 0) lineEls[lastCurrent].classList.remove('current');
    lastCurrent = k; if (k >= 0) { lineEls[k].classList.add('current'); if (playing) lineEls[k].scrollIntoView({block: 'nearest'}); } };

  // ---------------------------------------------------------------- readouts
  const readoutEl = document.getElementById('readout');
  const readout = i => {
    const parts = [fmt(cur) + ' of ' + fmt(D.duration).slice(1), 'UTC ' + utc(cur)];
    if (N) { parts.push('world ' + clockText(at(D.env.clock, i)) + ' day ' + (at(D.env.day, i) ?? '')); parts.push('tick ' + D.n[i]); }
    if (N && at(D.env.rain, i)) parts.push('raining');
    readoutEl.textContent = parts.join(' · ');
    tl.setAttribute('aria-valuenow', cur.toFixed(1)); tl.setAttribute('aria-valuetext', parts[0]);
  };
  const nowEl = document.getElementById('now');
  const nowTable = i => {
    if (!N) { nowEl.textContent = 'No world snapshots for this session: the words, markers and traces are the record\'s.'; return; }
    const bp = being ? pos(being, i, 0) : null;
    const rows = D.bodies.filter(b => b.x[i] != null).map(b => {
      const p = [b.x[i] / 100, b.y[i] / 100];
      const dist = bp && b !== being ? Math.hypot(p[0] - bp[0], p[1] - bp[1]).toFixed(1) + ' m' : '';
      const hold = at(b.hold, i); const tk = hold != null ? thingById[hold] : null;
      return [at(b.names, i) || b.name, at(b.zone, i) || '', (at(b.pose, i) || '') + (at(b.asleep, i) ? ', asleep' : ''),
        hold ? (tk != null ? D.things[tk].kind : hold) : '', (at(b.say, i) ? 'speaking ' : '') + (at(b.gest, i) || '') + ' ' + (at(b.doing, i) || ''), dist]; });
    const table = document.createElement('table');
    const head = table.createTHead().insertRow();
    for (const h of ['who', 'where', 'posture', 'holding', 'doing', 'from it']) { const th = document.createElement('th'); th.textContent = h; head.append(th); }
    const body = table.createTBody();
    for (const r of rows) { const tr = body.insertRow(); for (const v of r) tr.insertCell().textContent = v; }
    const open = D.doors.filter(d => at(d.open, i)).map(d => d.id);
    const lit = D.lights.filter(l => at(l.on, i)).map(l => l.id);
    const playing_ = D.media.filter(m => at(m.playing, i)).map(m => m.id + ': ' + (at(m.title, i) || ''));
    const p = document.createElement('p'); p.className = 'sub';
    p.textContent = 'Open doors: ' + (open.join(', ') || 'none') + '. Lights on: ' + (lit.join(', ') || 'none') + '.'
      + (playing_.length ? ' Playing: ' + playing_.join('; ') + '.' : '');
    nowEl.replaceChildren(table, p);
  };

  // ---------------------------------------------------------------- traces
  const tracesEl = document.getElementById('traces');
  const groups = {};
  for (const tr of D.traces) (groups[tr.group] = groups[tr.group] || []).push(tr);
  const traceCursors = [];
  const colors = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)'];
  for (const [group, list] of Object.entries(groups)) {
    const w = 320, h = 70, l = 4, r = 4;
    const svg = el('svg', {viewBox: `0 0 ${w} ${h + 14}`, class: 'trace', role: 'img', 'aria-label': group}, null);
    let lo = Infinity, hi = -Infinity;
    for (const tr of list) for (const v of tr.v) if (v != null) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    if (!isFinite(lo)) continue; if (hi - lo < 1e-6) { hi += 0.5; lo -= 0.5; }
    const X = s => l + (w - l - r) * (D.duration > 0 ? s / D.duration : 0), Y = v => 4 + (h - 8) * (1 - (v - lo) / (hi - lo));
    list.forEach((tr, k) => { let d = '', pen = false;
      tr.t.forEach((s, j) => { const v = tr.v[j]; if (v == null) { pen = false; return; }
        d += (pen ? 'L' : 'M') + X(s).toFixed(1) + ' ' + Y(v).toFixed(1); pen = true; });
      el('path', {d, class: 'series', stroke: colors[k % 4]}, svg); });
    const now = el('line', {y1: 0, y2: h, class: 'now'}, svg);
    const legend = el('text', {x: 2, y: h + 11}, svg);
    const label = document.createElement('div'); label.className = 'sub'; label.style.margin = '6px 0 0';
    tracesEl.append(label, svg);
    traceCursors.push({now, X, list, legend, label, group});
  }
  if (!D.traces.length) tracesEl.textContent = 'No state samples in this session.';
  const traceCursor = () => { for (const tc of traceCursors) { const x = tc.X(cur);
    tc.now.setAttribute('x1', x); tc.now.setAttribute('x2', x);
    tc.label.textContent = tc.group + ': ' + tc.list.map(tr => { let v = null;
      for (let j = 0; j < tr.t.length && tr.t[j] <= cur; j++) if (tr.v[j] != null) v = tr.v[j];
      return tr.name + ' ' + (v == null ? '–' : v.toFixed(2)); }).join(', '); } };

  // ---------------------------------------------------------------- the timeline
  const tl = document.getElementById('timeline');
  const TX = s => 52 + 940 * (D.duration > 0 ? s / D.duration : 0);
  const lanes = [['heard', 8], ['said', 30], ['marks', 52], ['events', 74]];
  for (const [name, y] of lanes) { el('rect', {x: 52, y, width: 940, height: 18, class: 'lane', rx: 3}, tl);
    el('text', {x: 0, y: y + 13}, tl).textContent = name; }
  const speakers = {}; let nextColor = 0;
  for (const w of D.words) {
    const said = w.kind === 'said' || w.kind === 'thought';
    let color = 'var(--ink)';
    if (!said) { if (w.kind === 'film') color = 'var(--ink2)';
      else { if (!(w.who in speakers)) speakers[w.who] = nextColor < 3 ? colors[nextColor++] : 'var(--ink2)'; color = speakers[w.who]; } }
    const c = el('circle', {cx: TX(w.t), cy: said ? 39 : 17, r: 3.2, fill: w.kind === 'thought' || w.kind === 'film' ? 'none' : color,
      stroke: color, 'stroke-width': 1.2}, tl);
    el('title', {}, c).textContent = (said ? 'it' : w.who) + ': ' + w.text;
  }
  for (const m of D.markers) { const x = TX(m.t);
    const g = el('g', {}, tl); el('path', {d: `M${x} 54 l5 7 l-5 7 l-5 -7 z`, fill: 'var(--ink)'}, g);
    el('text', {x: x + 6, y: 66}, g).textContent = m.n; el('title', {}, g).textContent = `marker ${m.n}: ${m.label}`;
    el('line', {x1: x, x2: x, y1: 0, y2: 92, stroke: 'var(--axis)', 'stroke-dasharray': '3 3'}, tl); }
  for (const e of D.events) { const g = el('path', {d: `M${TX(e.t)} 76 l6 13 h-12 z`, fill: e.kind === 'welfare' ? 'var(--warning)' : 'var(--ink2)'}, tl);
    el('title', {}, g).textContent = e.text; }
  const head = el('line', {y1: 2, y2: 94, class: 'head'}, tl);
  const timelineHead = () => { const x = TX(cur); head.setAttribute('x1', x); head.setAttribute('x2', x); };
  const legend = document.getElementById('legend');
  legend.textContent = 'Heard (coloured by speaker: ' + (Object.keys(speakers).join(', ') || 'nobody') + '; rings are films), its words '
    + '(rings are thoughts), markers (numbered), scenarios and welfare rules (triangles). Click or drag to seek; Space plays, '
    + 'the arrow keys step a frame (with Shift five seconds).';
  const seekFromEvent = e => { const pt = tl.createSVGPoint(); pt.x = e.clientX; pt.y = e.clientY;
    const p = pt.matrixTransform(tl.getScreenCTM().inverse()); seek((p.x - 52) / 940 * D.duration); };
  let dragging = false;
  tl.addEventListener('pointerdown', e => { dragging = true; tl.setPointerCapture(e.pointerId); seekFromEvent(e); });
  tl.addEventListener('pointermove', e => { if (dragging) seekFromEvent(e); });
  tl.addEventListener('pointerup', () => { dragging = false; });

  // ---------------------------------------------------------------- playing
  const seek = s => { cur = Math.max(0, Math.min(D.duration, s)); draw(); };
  const step = k => { if (!N) return seek(cur + k * 0.2); const i = frameAt(cur) + k; seek(D.t[Math.max(0, Math.min(N - 1, i))]); };
  const playBtn = document.getElementById('b-play');
  let lastTime = null;
  const loop = now => { if (!playing) return; if (lastTime != null) cur += (now - lastTime) / 1000 * speed;
    lastTime = now; if (cur >= D.duration) { cur = D.duration; toggle(false); } draw(); if (playing) requestAnimationFrame(loop); };
  const toggle = on => { playing = on === undefined ? !playing : on; playBtn.textContent = playing ? '❚❚ Pause' : '▶ Play';
    playBtn.setAttribute('aria-label', playing ? 'Pause' : 'Play'); lastTime = null;
    if (playing) { if (cur >= D.duration) cur = 0; requestAnimationFrame(loop); } else draw(); };
  playBtn.addEventListener('click', () => toggle());
  document.getElementById('b-start').addEventListener('click', () => seek(0));
  document.getElementById('b-back5').addEventListener('click', () => seek(cur - 5));
  document.getElementById('b-fwd5').addEventListener('click', () => seek(cur + 5));
  document.getElementById('b-prev').addEventListener('click', () => { toggle(false); step(-1); });
  document.getElementById('b-next').addEventListener('click', () => { toggle(false); step(1); });
  document.getElementById('speed').addEventListener('change', e => { speed = parseFloat(e.target.value); });
  document.getElementById('follow').addEventListener('change', e => { follow = e.target.checked; draw(); });
  document.getElementById('trails-on').addEventListener('change', e => { trailsOn = e.target.checked; draw(); });
  document.addEventListener('keydown', e => {
    if (e.target.closest && e.target.closest('input, select, textarea')) return;
    if (e.key === ' ') { e.preventDefault(); toggle(); }
    else if (e.key === 'ArrowRight') { e.preventDefault(); if (e.shiftKey) seek(cur + 5); else { toggle(false); step(1); } }
    else if (e.key === 'ArrowLeft') { e.preventDefault(); if (e.shiftKey) seek(cur - 5); else { toggle(false); step(-1); } }
    else if (e.key === 'Home') seek(0); else if (e.key === 'End') seek(D.duration);
  });
  window.replay = {seek, step, toggle, get time() { return cur; }, frames: N, data: D};
  const start = location.hash.match(/t=([0-9.]+)/);
  seek(start ? parseFloat(start[1]) : (N ? D.t[0] : 0));
})();
"""


def write_browser_replay(root: PathLike, sid: str, out: PathLike, identified: bool = False,
                         directories: Sequence[PathLike] = (), allow_broken: bool = False,
                         report_href: Optional[str] = None) -> Path:
    """Write session ``sid``'s browser replay to ``out``: the record read (its chain walked)
    and the session's snapshot frames from their checked files; the file written."""
    data = load(root, session=sid, allow_broken=allow_broken)
    frames = session_frames(root, sid, directories, checked=verify(root, sid, directories, verdict=data.verdict))
    out = Path(out)
    out.write_text(browser_replay(data, sid, frames, identified, report_href), encoding="utf-8")
    return out


# ------------------------------------------------------------------ the 3D replay's folder
def _rewrite(source: Path, target: Path, change: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]]) -> Dict[str, Any]:
    """Write a segment again with ``change`` applied to each line (None drops it), as
    one gzip member; returns its new hash and size."""
    out = []
    for line in sn.lines(source):
        line = change(line)
        if line is not None:
            out.append(json.dumps(line, ensure_ascii=False, separators=(",", ":")))
    blob = gzip.compress(("\n".join(out) + "\n").encode("utf-8"), compresslevel=6, mtime=0)
    from .record import write_atomically

    write_atomically(target, blob)                 # whole or not at all, never through a link
    return {"sha256": sn.sha256_file(target), "bytes": len(blob)}


def _rename_bodies(text: Callable[[Any], Any]) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    def change(line: Dict[str, Any]) -> Dict[str, Any]:
        bodies = (line.get("s") or {}).get("bodies")
        for record in (bodies or {}).values():
            if isinstance(record, dict):
                for key in ("name", "doing"):
                    if isinstance(record.get(key), str):
                        record[key] = text(record[key])
        return line
    return change


def bundle(root: PathLike, sid: str, out: PathLike, identified: bool = False,
           directories: Sequence[PathLike] = (), allow_broken: bool = False) -> Path:
    """A folder for ``godot --path world/realistic -- --replay OUT``: the session's
    segments (names pseudonymised unless ``identified``) and ``timeline.json`` (the
    session's window and title, the words, markers and events, and the verdict)."""
    data = load(root, session=sid, allow_broken=allow_broken)
    checked = verify(root, sid, directories, verdict=data.verdict)
    frames = session_frames(root, sid, directories, checked=checked)
    model = payload(data, sid, frames, identified)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    name = _names(data, frames, identified)
    sources = [f.path for f in checked.files if f.path is not None]
    if not sources:
        sources = [p for d in list(directories) + [Path(root) / FOLDER] for p in
                   (Path(d) / u for u in frames.unsealed) if p.is_file()]
    for path in sources:
        if identified:
            shutil.copyfile(path, out / path.name)
        else:
            _rewrite(path, out / path.name, _rename_bodies(name))
    timeline = {"session": sid, "title": model["title"], "t0": model["t0"], "t1": model["t1"],
                "pseudonymised": not identified, "verified": checked.ok, "verdict": checked.describe(),
                "words": model["words"], "markers": model["markers"], "events": model["events"],
                "files": [p.name for p in sources]}
    (out / "timeline.json").write_text(json.dumps(timeline, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


# ------------------------------------------------------------------ forgetting
def forget(root: PathLike, names: Iterable[str], record: Optional[ResearchRecord] = None,
           directories: Sequence[PathLike] = (), redact: Optional[Callable[[str], str]] = None,
           dry_run: bool = False) -> Dict[str, int]:
    """Take a person who withdrew out of every snapshot file the record names (and
    every segment in its ``replay/`` folder and ``directories``): their body and its
    track are removed from every frame, what pointed at them (a thing they held, a
    gesture at them) is cleared, and their name in what others were doing is replaced
    (``redact``, or ``FORGOTTEN``). Each rewritten file's index entry is updated and,
    with ``record``, a ``replay`` row with the new hash, ``"supersedes"`` (the old one)
    and ``"reason": "forget"`` is written. Returns counts; never their name."""
    from world.join_tokens import fold_name

    from .names import NameFinder

    root = Path(root)
    # Their names in every spelling (world.join_tokens.fold_name), as forgetting finds them.
    folded = {fold_name(n) for n in names if n and fold_name(n)}
    if not folded:
        return {"files": 0, "bodies": 0}
    finder = NameFinder([str(n) for n in names if n and str(n).strip()])
    redact = redact or (lambda text: finder.sub(text, lambda _name: FORGOTTEN))
    files: Dict[str, Tuple[Path, Optional[Dict[str, Any]]]] = {}
    for row in replay_rows(root):
        path = locate(root, row["data"], directories)
        if path is not None:
            files[path.name] = (path, row)
    for directory in list(directories) + [root / FOLDER]:
        for path in sn.segment_files(directory) if Path(directory).is_dir() else []:
            files.setdefault(path.name, (path, None))
    counts = {"files": 0, "bodies": 0}
    for name, (path, row) in sorted(files.items()):
        removed: set = set()
        found = False
        for line in sn.lines(path):
            for key, body in ((line.get("s") or {}).get("bodies") or {}).items():
                if isinstance(body, dict) and fold_name(str(body.get("name", ""))) in folded:
                    found = True
                    removed.add(key)
        if not found:
            continue
        counts["files"] += 1
        counts["bodies"] += len(removed)
        if dry_run:
            continue
        before = sn.sha256_file(path)
        after = _rewrite(path, path, _without_bodies(removed, redact))
        index = path.parent / sn.INDEX
        entry: Dict[str, Any] = {}
        if index.exists():
            entries = sn.read_index(path.parent)
            for item in entries:
                if item.get("file") == name:
                    item.update(sha256=after["sha256"], bytes=after["bytes"], redacted=True)
                    entry = item
            from .record import write_atomically

            write_atomically(index, "".join(json.dumps(e, ensure_ascii=False, separators=(",", ":")) + "\n"
                                            for e in entries))
        if record is not None:
            base = dict((row or {}).get("data") or entry or {"file": name})
            base.update(file=name, path=str(path), sha256=after["sha256"], bytes=after["bytes"])
            seal(record, [base], supersedes=before, reason="forget")
    return counts


def _without_bodies(removed: Set[str], redact: Callable[[str], str]) -> Callable[[Dict[str, Any]], Dict[str, Any]]:
    """The change ``forget`` makes to each line of a snapshot file: the bodies ``removed`` (by
    their keys) taken out of its frame, what pointed at them (a gesture at them, a thing they
    held) cleared, and their names in what others were doing redacted."""
    def change(line: Dict[str, Any]) -> Dict[str, Any]:
        state = line.get("s")
        if not isinstance(state, dict):
            return line
        bodies = state.get("bodies") or {}
        for key in removed:
            bodies.pop(key, None)
        for body in bodies.values():
            if isinstance(body, dict):
                if body.get("at") in removed:
                    body["at"] = None
                if isinstance(body.get("doing"), str):
                    body["doing"] = redact(body["doing"])
        for thing in (state.get("things") or {}).values():
            if isinstance(thing, dict) and thing.get("by") in removed:
                thing["by"] = None
        return line
    return change


# ------------------------------------------------------------------ the command
def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line (the module docstring): check a session's snapshots against the
    record, and write its browser replay or its folder for the 3D replay."""
    parser = argparse.ArgumentParser(prog="python -m brain.research.replay",
                                     description="Replay a research session: in a browser, for the 3D replay, "
                                                 "or check its world snapshots against the record.")
    parser.add_argument("session", help="the session's id (python -m brain.research sessions lists them)")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the record's folder")
    parser.add_argument("--snapshots", type=Path, action="append", default=[],
                        help="a folder of world snapshots to look in (besides the record's replay/ folder); "
                             "may be given more than once")
    parser.add_argument("--out", type=Path, default=None, help="the HTML file to write")
    parser.add_argument("--bundle", type=Path, default=None,
                        help="write a folder for the 3D replay: godot --path world/realistic -- --replay DIR")
    parser.add_argument("--verify", action="store_true", help="only check the files against the chain")
    parser.add_argument("--identified", action="store_true", help="show people's names (keep the file on the Spark)")
    parser.add_argument("--allow-broken", action="store_true", help="replay even if the chain does not verify")
    args = parser.parse_args(argv)
    checked = verify(args.root, args.session, args.snapshots)
    print(checked.describe())
    if args.verify:
        return 0 if checked.ok else 1
    if args.bundle:
        bundle(args.root, args.session, args.bundle, args.identified, args.snapshots, args.allow_broken)
        print(f"wrote {args.bundle} ({'identified' if args.identified else 'pseudonymised'}): "
              f"godot --path world/realistic -- --replay {args.bundle}")
    if args.out or not args.bundle:
        out = args.out or Path(f"{args.session}.replay.html")
        write_browser_replay(args.root, args.session, out, args.identified, args.snapshots, args.allow_broken)
        print(f"wrote {out} ({'identified' if args.identified else 'pseudonymised'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
