"""World snapshots: the world's global state, recorded so a session can be watched again.

The research record (``brain/research/record.py``) holds the entity's side of a session:
what it heard, said and did and its inside. It does not hold the world's side: where
everyone was, how they stood, what they held, which doors stood open and which lights
were on. This module records that, compactly, for the replays
(``brain/research/replay.py``; ``world/realistic/scripts/replay.gd``) and for coding
behaviour afterwards. ``docs/research/replay.md`` is the walk-through.

Both worlds write the same format: the reference world through ``SnapshotWriter``
(attached with ``SnapshotWriter(...).attach(world)``; ``World._step`` calls
``after_tick``), the realistic world through ``scripts/snapshots.gd`` (``--snapshots
DIR``). This module reads either.

**The format.** A folder of *segments*, ``snap-<UTC start>-t<tick>.jsonl.gz``, and an
``index.jsonl`` with one line per sealed segment (its SHA-256, size, frame count, ticks,
times and the research sessions it covers). A segment is JSON lines, gzip-compressed in
independent members (one every ``flush_every`` seconds, so a crash loses at most that
much and what was written still reads). Lines, each with ``k`` (kind), ``n`` (world tick)
and ``t`` (Unix time, seconds) where it applies:

* ``{"k": "head", "format", "version", "world", "rate", "tick_seconds", "q",
  "keyframe_every", "started", "tick", "sessions", "house": {"name", "hash"},
  "variation", "plan"}`` — first. ``plan`` is the house from above (walls, doors,
  mirrors, furniture, zones, bounds; ``world.place.Place.to_dict``'s shape) so a replay
  needs nothing but the file. ``q``: the units below.
* ``{"k": "key", "n", "t", "s": state}`` — a keyframe: the whole state. The first frame
  and then one every ``keyframe_every`` seconds of world time, so a replay can seek.
* ``{"k": "d", "n", "t", "s": change}`` — a delta: only what changed since the frame
  before. In each category an id maps to the fields that changed (a new id to all its
  fields, a gone id to ``null``); ``env`` maps fields directly.
* ``{"k": "session", "n", "t", "end": id}`` — a research session ended: the last line
  before the ``end`` of the segment that held its last frames. No line marks a session's
  beginning: the segment before is sealed when one begins, and the next segment's head
  lists it in ``sessions`` (as it lists every session open while the segment is written).
* ``{"k": "end", "n", "t", "frames"}`` — last, when the segment was sealed (a segment
  without it was cut short).

**The state** (``state_of``), quantised: positions in centimetres and angles in
milliradians (integers), the clock in whole seconds since midnight::

    {"env":    {"clock", "day", "sun" (0..100), "rain", "var" (the house variation in force, "" if none),
                and in a world with a date "date", "outdoor_c", "snow_cm", "snowing", "flag", "bonfire"},
     "bodies": {id: {"name", "kind" (being|person|visitor), "present", "x", "y", "z", "h" (heading),
                     "gy", "gp" (gaze yaw, pitch), "pose" (standing|sitting|lying|fallen), "asleep",
                     "hold" (a thing's id or null), "say" (speaking now), "gest", "at" (what a gesture
                     is at), "zone", "doing", "height", "color",
                     "look" (a being, or its look-alike: {"skin", "hair", "eyes", "colors"},
                     world/being.py; absent for anyone else and for a robot body),
                     "skill" (a being with a body file: the skill under way, "" for none; docs/body.md),
                     "bat" (a body with a battery: its charge, whole percent; docs/senses.md)}},
     "things": {id: {"kind", "x", "y", "z", "on", "by" (held by), "open", "lit", "full", "hidden", "color"}},
     "doors":  {id: {"open", "locked"}},  "mirrors": {id: {"covered"}},
     "lights": {id: {"kind" (lamp|fire|ceiling lamp|standing lamp), "on"}},
     "media":  {id: {"kind" (screen|radio), "item", "title", "playing", "pos" (s)}}}

Words are not in the snapshots: what was said is in the research record (``heard``,
``said``), which can forget a person's words; ``say`` only says that a body was speaking.
Names are, and movement is: ``brain.research.replay.forget`` removes a person who
withdraws from every segment.

At 5 frames a second an hour is a few MB (``docs/research/replay.md`` has the numbers).
No external services: the standard library and files.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import math
import os
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from .being import shown as shown_look

FORMAT = "hbp-world-snapshots"
VERSION = 1
SUFFIX = ".jsonl.gz"
INDEX = "index.jsonl"
POS = 100                       # units per metre: centimetres
ANG = 1000                      # units per radian: milliradians
CATEGORIES = ("env", "bodies", "things", "doors", "mirrors", "lights", "media")
DEFAULT_RATE = 5.0              # frames per second of world time
#: What the being's token may begin (the owner's admin token is not bounded; the realistic
#: world's snapshots.gd has the same): research sessions begun in any hour, open at once,
#: and the folder's segments' size past which it begins none (each begin seals a segment and
#: starts a file: without them its code could fill the disk with files).
BEING_BEGINS_PER_HOUR = 20
BEING_OPEN_SESSIONS = 4
DEFAULT_MAX_BYTES = 20 * 1024 ** 3
TICK_SECONDS = 0.2              # world/api.py's; repeated so reading needs no world

PathLike = Union[str, Path]


def qp(value: float) -> int:
    """A length in metres as whole centimetres."""
    return int(round(float(value) * POS))


def qa(value: float) -> int:
    """An angle in radians, wrapped to (-pi, pi], as whole milliradians."""
    value = math.atan2(math.sin(float(value)), math.cos(float(value)))
    return int(round(value * ANG))


def _dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def utc_stamp(t: float) -> str:
    """A Unix time as a segment's name gives it, in UTC: ``20261226-101530``."""
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y%m%d-%H%M%S")


# ------------------------------------------------------------------ the reference world's state
def variation_key(variation: Any) -> str:
    """A short name for the house variation in force (``""`` for the house as drawn)."""
    if not variation:
        return ""
    if isinstance(variation, dict):
        parts = [str(variation.get(k)) for k in ("house", "seed", "day", "level") if variation.get(k) is not None]
        digest = hashlib.sha256(_dumps(variation).encode()).hexdigest()[:8]
        return ":".join(parts + [digest])
    return str(variation)


def house_of(world) -> Dict[str, Any]:
    """Which house, and the variation in force (``place.info["variation"]`` when the
    house is varied; nothing otherwise); ``key`` names the variation (``variation_key``)."""
    place = world.place
    variation = (getattr(place, "info", None) or {}).get("variation")
    plan = place.to_dict()
    return {"name": getattr(place, "name", "designed"),
            "hash": hashlib.sha256(_dumps(plan).encode()).hexdigest(),
            "variation": variation, "key": variation_key(variation)}


def plan_of(world) -> Dict[str, Any]:
    """The house from above, as ``Place.to_dict`` gives it."""
    return world.place.to_dict()


def state_of(world, variation: Optional[str] = None) -> Dict[str, Any]:
    """The reference world's global state now, quantised (the module docstring).
    ``variation``: the variation's key when the caller has it (it is derived otherwise)."""
    tick = world.tick
    if variation is None:
        variation = variation_key((getattr(world.place, "info", None) or {}).get("variation"))
    env = {"clock": int(round(world.seconds % 86400.0)) % 86400, "day": int(world.day),
           "sun": int(round(world.sun() * 100)), "rain": bool(world.raining()), "var": variation}
    if hasattr(world, "season_state"):
        env.update(world.season_state())             # a world with a date: snow, the air, the flag
    bodies: Dict[str, Any] = {}
    for a in world.agents.values():
        controller = a.controller
        bodies[a.id] = {
            "name": a.name, "kind": a.kind, "present": bool(a.present),
            "x": qp(a.x), "y": qp(a.y), "z": qp(a.base_z), "h": qa(a.heading),
            "gy": qa(a.gaze_yaw), "gp": qa(a.gaze_pitch), "pose": a.posture, "asleep": bool(a.asleep),
            "hold": a.holding, "say": a.speaking_until >= tick, "gest": a.gesture or "",
            "at": a.gesture_target if a.gesture else None,
            "zone": world.place.zone_at(a.x, a.y) if a.present else "away",
            "doing": str(getattr(controller, "doing", "") or "") if controller is not None else "",
            "height": qp(a.height), "color": [round(float(c), 2) for c in a.color]}
        look = shown_look(a)                                   # the being's look (world/being.py)
        if look is not None:
            bodies[a.id]["look"] = look.to_dict()
        if getattr(a, "spec", None) is not None:               # API 3: the skill under way
            bodies[a.id]["skill"] = a.skill.verb if a.skill is not None else ""
        senses = getattr(a, "senses", None)
        if senses is not None and senses.robot is not None and senses.robot.has_battery:
            bodies[a.id]["bat"] = int(round(senses.robot.soc * 100))   # API 3: its battery, percent
    things: Dict[str, Any] = {}
    for thing in world.things.values():
        x, y, z = world.thing_position(thing)
        hidden = world.shut_away(thing)                  # in a shut box or a shut fridge
        things[thing.id] = {"kind": thing.kind, "x": qp(x), "y": qp(y), "z": qp(z), "on": thing.on,
                            "by": thing.held_by, "open": bool(thing.open), "lit": bool(thing.lit),
                            "full": bool(thing.full), "hidden": bool(hidden),
                            "color": [round(float(c), 2) for c in thing.color]}
    lights: Dict[str, Any] = {}
    for thing in world.things.values():
        if thing.light > 0:
            lights[thing.id] = {"kind": "lamp", "on": bool(thing.lit)}
    for furn in world.furniture.values():
        if furn.fire:
            lights[furn.id] = {"kind": "fire", "on": bool(furn.lit)}
    for light in getattr(world, "lights", {}).values():         # the rooms' lamps
        lights[light.id] = {"kind": light.kind, "on": bool(light.lit)}
    media: Dict[str, Any] = {}
    activities = getattr(world, "activities", None)
    for group, kind in (("screens", "screen"), ("radios", "radio")):
        for pid, player in (getattr(activities, group, None) or {}).items():
            media[pid] = {"kind": kind, "item": player.item or "", "title": player.title or "",
                          "playing": bool(player.playing), "pos": int(player.position)}
    return {"env": env, "bodies": bodies, "things": things,
            "doors": {d.id: {"open": bool(d.open), "locked": bool(d.locked)} for d in world.doors.values()},
            "mirrors": {m.id: {"covered": bool(m.covered)} for m in world.mirrors.values()},
            "lights": lights, "media": media}


# ------------------------------------------------------------------ deltas
def diff(before: Optional[Dict[str, Any]], now: Dict[str, Any]) -> Dict[str, Any]:
    """What changed from ``before`` to ``now`` (the module docstring's delta)."""
    before = before or {}
    out: Dict[str, Any] = {}
    for category, entries in now.items():
        old = before.get(category) or {}
        if category == "env":
            changed = {k: v for k, v in entries.items() if old.get(k, _MISSING) != v}
            if changed:
                out[category] = changed
            continue
        changes: Dict[str, Any] = {}
        for key, record in entries.items():
            previous = old.get(key)
            if previous is None:
                changes[key] = record
                continue
            fields = {f: v for f, v in record.items() if previous.get(f, _MISSING) != v}
            fields.update({f: None for f in previous if f not in record})
            if fields:
                changes[key] = fields
        for key in old:
            if key not in entries:
                changes[key] = None
        if changes:
            out[category] = changes
    return out


def apply(state: Dict[str, Any], change: Dict[str, Any]) -> Dict[str, Any]:
    """``state`` with a delta applied (a new dict; ``state`` is not changed)."""
    out = {category: dict(entries) for category, entries in state.items()}
    for category, entries in change.items():
        target = out.setdefault(category, {})
        if category == "env":
            target.update(entries)
            continue
        for key, fields in entries.items():
            if fields is None:
                target.pop(key, None)
            elif key in target:
                target[key] = {**target[key], **fields}
            else:
                target[key] = dict(fields)
    return out


class _Missing:
    """What a field a state lacks reads as when states are compared, so that an absent field
    differs from every value, None included."""

    def __repr__(self) -> str:                                          # pragma: no cover
        return "missing"


_MISSING = _Missing()


# ------------------------------------------------------------------ writing
@dataclass
class _Segment:
    """The segment being written: its file (open) and its hash so far, the sessions it covers,
    its first and last tick and time, how many frames, keyframes and bytes it holds, and the
    lines waiting to be compressed and written, with when that last happened."""

    path: Path
    handle: Any
    hasher: Any
    sessions: List[str]
    first_tick: Optional[int] = None
    last_tick: Optional[int] = None
    t0: Optional[float] = None
    t1: Optional[float] = None
    frames: int = 0
    keyframes: int = 0
    bytes: int = 0
    buffer: List[str] = field(default_factory=list)
    flushed_at: float = 0.0


class SnapshotWriter:
    """Writes the world's state ``rate`` times a second of world time into segments in
    ``directory`` (the module docstring has the format).

    ``mode="always"`` records whenever the world runs; ``mode="session"`` only while a
    research session is open (``begin_session``/``end_session``; the research record's
    listener calls them, ``brain.research.replay.attach``). A segment is sealed (its last
    line written, its hash taken, a line added to ``index.jsonl``) when a session begins
    or ends, after ``rotate_every`` seconds, when the house variation changes, and at
    ``close``; so each session's frames start with a keyframe of their own.

    ``after_tick(world)`` is the hook the reference world calls after every tick;
    ``record(tick, state, plan=...)`` writes a frame from any world.
    """

    def __init__(self, directory: PathLike, rate: float = DEFAULT_RATE, mode: str = "always",
                 keyframe_every: float = 60.0, flush_every: float = 5.0, rotate_every: float = 3600.0,
                 clock: Callable[[], float] = time.time, world: str = "reference",
                 tick_seconds: float = TICK_SECONDS, fsync: bool = True, max_bytes: int = DEFAULT_MAX_BYTES):
        if mode not in ("always", "session"):
            raise ValueError("mode is 'always' or 'session'")
        if rate <= 0:
            raise ValueError("the rate is frames per second, above 0")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.rate, self.mode, self.world_kind = float(rate), mode, world
        self.keyframe_every, self.flush_every, self.rotate_every = float(keyframe_every), float(flush_every), \
            float(rotate_every)
        self.tick_seconds = float(tick_seconds)
        self.every = max(1, int(round(1.0 / (self.rate * self.tick_seconds))))
        self.clock, self.fsync = clock, fsync
        self.open_sessions: List[str] = []
        self.sealed: List[Dict[str, Any]] = []
        self._segment: Optional[_Segment] = None
        self._previous: Optional[Dict[str, Any]] = None
        self._last_key = 0
        self._last_tick: Optional[int] = None
        self._house: Dict[str, Any] = {}
        self._plan: Optional[Dict[str, Any]] = None
        self._world = None
        self._seen: Tuple[int, int] = (0, 0)
        self._world_house: Dict[str, Any] = {}
        self._session_segments: Dict[str, List[Dict[str, Any]]] = {}
        self.closed = False
        self.max_bytes = int(max_bytes)
        self._being_begins: List[float] = []       # when (monotonic) the being's token began one, last hour
        self._by_being: set = set()                # sessions begun with the being's token, open

    # -------------------------------------------------------------- the hook
    def attach(self, world) -> "SnapshotWriter":
        """Record this reference world (``world.snapshots`` is the hook ``_step`` calls)."""
        self._world = world
        world.snapshots = self
        return self

    def after_tick(self, world=None) -> None:
        """The reference world's hook after every tick: a frame on every ``every``-th tick
        while it records, the house read again (and the next segment begun) when the place or
        its variation is another."""
        world = world if world is not None else self._world
        if world is None or self.closed or not self.recording():
            return
        if world.tick % self.every:                              # frames at ticks divisible by `every`
            return
        place = world.place
        variation = (getattr(place, "info", None) or {}).get("variation")
        if self._seen != (id(place), id(variation)):           # a new house, or a new variation
            self._seen = (id(place), id(variation))
            self._world_house = house_of(world)
        house = self._world_house
        self.record(world.tick, state_of(world, house["key"]), plan=lambda: plan_of(world), house=house)

    def recording(self) -> bool:
        """Whether it records now: always, or while a research session is open."""
        return self.mode == "always" or bool(self.open_sessions)

    # -------------------------------------------------------------- frames
    def record(self, tick: int, state: Dict[str, Any], plan: Union[None, Dict[str, Any], Callable[[], Dict[str, Any]]] = None,
               house: Optional[Dict[str, Any]] = None, t: Optional[float] = None) -> None:
        """Write one frame of ``state`` at world ``tick`` (``t``: Unix time, now by
        default). ``plan`` (or a function giving it) and ``house`` are read when a
        segment opens."""
        if self.closed:
            raise RuntimeError("the snapshot writer is closed")
        t = float(self.clock() if t is None else t)
        house = house or self._house
        segment = self._segment
        if segment is not None and (house.get("key", "") != self._house.get("key", "")
                                    or (segment.t0 is not None and t - segment.t0 >= self.rotate_every)):
            self._seal()
            segment = None
        self._house = house
        if segment is None:
            self._plan = plan() if callable(plan) else (plan if plan is not None else self._plan)
            segment = self._open(tick, t)
        key = segment.frames == 0 or segment.frames - self._last_key >= max(1, int(round(self.keyframe_every * self.rate)))
        if key:
            line = {"k": "key", "n": int(tick), "t": round(t, 3), "s": state}
            self._last_key = segment.frames
            segment.keyframes += 1
        else:
            line = {"k": "d", "n": int(tick), "t": round(t, 3), "s": diff(self._previous, state)}
        self._previous = state
        self._last_tick = int(tick)
        segment.frames += 1
        segment.first_tick = int(tick) if segment.first_tick is None else segment.first_tick
        segment.last_tick = int(tick)
        segment.t0 = t if segment.t0 is None else segment.t0
        segment.t1 = t
        self._write(segment, line, t)

    def _open(self, tick: int, t: float) -> _Segment:
        """Begin a new segment file (``snap-<UTC start>-t<tick>``, numbered when that name is
        taken) with its header, written to disk at once; its first frame is a keyframe."""
        stem = f"snap-{utc_stamp(t)}-t{int(tick)}"
        path = self.directory / (stem + SUFFIX)
        n = 1
        while path.exists():
            n += 1
            path = self.directory / f"{stem}-{n}{SUFFIX}"
        segment = _Segment(path=path, handle=open(path, "xb"), hasher=hashlib.sha256(),
                           sessions=list(self.open_sessions), flushed_at=time.monotonic())
        self._segment = segment
        self._previous = None
        self._last_key = 0
        head = {"k": "head", "format": FORMAT, "version": VERSION, "world": self.world_kind, "rate": self.rate,
                "tick_seconds": self.tick_seconds, "q": {"pos": 1.0 / POS, "angle": 1.0 / ANG, "clock": 1.0},
                "keyframe_every": self.keyframe_every, "started": round(t, 3), "tick": int(tick),
                "sessions": list(self.open_sessions),
                "house": {"name": self._house.get("name", ""), "hash": self._house.get("hash", "")},
                "variation": self._house.get("variation"), "plan": self._plan}
        self._write(segment, head, t, force=True)        # a file always starts with its header on disk
        return segment

    def _write(self, segment: _Segment, line: Dict[str, Any], t: float, force: bool = False) -> None:
        segment.buffer.append(_dumps(line))
        if force or time.monotonic() - segment.flushed_at >= self.flush_every or len(segment.buffer) >= 2000:
            self._flush(segment)

    def _flush(self, segment: _Segment) -> None:
        if not segment.buffer:
            return
        member = gzip.compress(("\n".join(segment.buffer) + "\n").encode("utf-8"), compresslevel=6, mtime=0)
        segment.handle.write(member)
        segment.handle.flush()
        if self.fsync:
            os.fsync(segment.handle.fileno())
        segment.hasher.update(member)
        segment.bytes += len(member)
        segment.buffer = []
        segment.flushed_at = time.monotonic()

    def _seal(self) -> Optional[Dict[str, Any]]:
        """End the segment being written: its ``end`` line, the file closed, and a line for it
        in ``index.jsonl`` (its hash, size, frames, ticks, times and sessions). Returns that
        line's data, or None when no segment was open."""
        segment = self._segment
        if segment is None:
            return None
        self._segment = None
        t = float(self.clock())
        self._write(segment, {"k": "end", "n": segment.last_tick, "t": round(t, 3), "frames": segment.frames}, t,
                    force=True)
        segment.handle.close()
        info = {"file": segment.path.name, "path": str(segment.path.resolve()), "sha256": segment.hasher.hexdigest(),
                "bytes": segment.bytes, "frames": segment.frames, "keyframes": segment.keyframes,
                "first_tick": segment.first_tick, "last_tick": segment.last_tick,
                "t0": None if segment.t0 is None else round(segment.t0, 3),
                "t1": None if segment.t1 is None else round(segment.t1, 3),
                "sessions": sorted(set(segment.sessions)), "world": self.world_kind, "format": FORMAT,
                "version": VERSION, "sealed": round(t, 3)}
        with open(self.directory / INDEX, "a", encoding="utf-8") as index:
            index.write(_dumps(info) + "\n")
            index.flush()
            if self.fsync:
                os.fsync(index.fileno())
        self.sealed.append(info)
        for sid in info["sessions"]:
            self._session_segments.setdefault(sid, []).append(info)
        return info

    # -------------------------------------------------------------- sessions
    def begin_session(self, sid: str, by_being: bool = False) -> Dict[str, Any]:
        """A research session began: seal what came before (so the session's frames
        start with a keyframe of their own) and record while it is open. One the being's
        token begins (``by_being``) past its bounds (``being_refusal``) raises
        ``RuntimeError`` with why."""
        if sid in self.open_sessions:
            return {"recording": self.recording(), "session": sid}
        if by_being:
            why = self.being_refusal()
            if why:
                raise RuntimeError(why)
            self._being_begins.append(time.monotonic())
            self._by_being.add(sid)
        self._seal()
        self.open_sessions.append(sid)
        self._session_segments.setdefault(sid, [])
        return {"recording": True, "session": sid}

    def being_refusal(self) -> str:
        """Why the being's token may not begin a session now, or "": it began
        ``BEING_BEGINS_PER_HOUR`` in the last hour, has ``BEING_OPEN_SESSIONS`` open, or the
        folder's segments hold ``max_bytes``."""
        now = time.monotonic()
        self._being_begins = [at for at in self._being_begins if now - at < 3600.0]
        if len(self._being_begins) >= BEING_BEGINS_PER_HOUR:
            return (f"the being's token began {len(self._being_begins)} research sessions in the last hour: no more "
                    "until an hour has passed since the first (the owner's admin token is not bounded)")
        if len(self._by_being) >= BEING_OPEN_SESSIONS:
            return f"the being's token has {len(self._by_being)} research sessions open: one must end first"
        held = self.folder_bytes()
        if held >= self.max_bytes:
            return (f"the snapshots folder holds {held / 1024 ** 3:.1f} GB, at its bound "
                    f"({self.max_bytes / 1024 ** 3:.1f} GB, --snapshots-max-gb): the being's token begins no "
                    "session until there is room")
        return ""

    def folder_bytes(self) -> int:
        """The bytes the folder's segments hold (every ``*.jsonl.gz`` in it, this run's and
        earlier ones)."""
        return sum(path.stat().st_size for path in self.directory.glob("*" + SUFFIX) if path.is_file())

    def end_session(self, sid: str) -> List[Dict[str, Any]]:
        """A research session ended: seal the segment, and return every segment sealed
        now or earlier that covers it and has not been returned before (what the record's
        ``replay`` rows are written for)."""
        segment = self._segment
        if segment is not None and sid in segment.sessions:
            segment.buffer.append(_dumps({"k": "session", "n": self._last_tick, "t": round(float(self.clock()), 3),
                                          "end": sid}))
        self._seal()
        if sid in self.open_sessions:
            self.open_sessions.remove(sid)
        self._by_being.discard(sid)
        out = [info for info in self._session_segments.pop(sid, []) if not info.get("_returned")]
        for info in out:
            info["_returned"] = True
        return [{k: v for k, v in info.items() if k != "_returned"} for info in out]

    def status(self) -> Dict[str, Any]:
        """What it is doing, for the owner: where, how, whether it records now, the open
        sessions, the segment being written and its frames, and how many it has sealed."""
        segment = self._segment
        return {"directory": str(self.directory.resolve()), "mode": self.mode, "rate": self.rate,
                "recording": self.recording(), "sessions": list(self.open_sessions),
                "segment": segment.path.name if segment is not None else None,
                "frames": segment.frames if segment is not None else 0, "sealed": len(self.sealed)}

    def close(self) -> List[Dict[str, Any]]:
        """Seal what is open; returns everything sealed by this writer."""
        if not self.closed:
            self._seal()
            self.closed = True
        return list(self.sealed)

    def __enter__(self) -> "SnapshotWriter":
        return self

    def __exit__(self, *_) -> None:
        self.close()


# ------------------------------------------------------------------ reading
def sha256_file(path: PathLike) -> str:
    """The SHA-256 of a file in hex, read a megabyte at a time."""
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _members(data: bytes) -> Tuple[bytes, bool]:
    """The text of every complete gzip member, and whether the file ended cleanly."""
    out, rest = [], data
    while rest:
        inflater = zlib.decompressobj(wbits=31)
        try:
            text = inflater.decompress(rest)
        except zlib.error:
            return b"".join(out), False
        if not inflater.eof:
            return b"".join(out), False                    # cut short while being written
        out.append(text)
        rest = inflater.unused_data
    return b"".join(out), True


@dataclass
class Segment:
    """One segment, read: its header, its frames as full states, the session lines,
    and whether it ended with its ``end`` line (``complete``)."""

    path: Path
    head: Dict[str, Any]
    ticks: List[int]
    times: List[float]
    states: List[Dict[str, Any]]
    keyframes: List[int]
    sessions: List[Dict[str, Any]]
    complete: bool

    @property
    def plan(self) -> Dict[str, Any]:
        """The house from above as the header carries it (``{}`` when it has none)."""
        return self.head.get("plan") or {}


def lines(path: PathLike) -> Iterator[Dict[str, Any]]:
    """Every line of a segment, as written (deltas stay deltas)."""
    text, _ = _members(Path(path).read_bytes())
    for raw in text.decode("utf-8").splitlines():
        if raw.strip():
            yield json.loads(raw)


def read(path: PathLike, start: Optional[float] = None, end: Optional[float] = None) -> Segment:
    """A segment with every frame as a full state, optionally only frames with ``t`` in
    ``[start, end]``."""
    path = Path(path)
    text, clean = _members(path.read_bytes())
    head: Dict[str, Any] = {}
    ticks, times, states, keys, sessions = [], [], [], [], []
    state: Optional[Dict[str, Any]] = None
    ended = False
    for raw in text.decode("utf-8").splitlines():
        if not raw.strip():
            continue
        line = json.loads(raw)
        kind = line.get("k")
        if kind == "head":
            head = line
        elif kind in ("key", "d"):
            state = line["s"] if kind == "key" or state is None else apply(state, line["s"])
            t = float(line["t"])
            if (start is None or t >= start) and (end is None or t <= end):
                if kind == "key":
                    keys.append(len(states))
                ticks.append(int(line["n"]))
                times.append(t)
                states.append(state)
        elif kind == "session":
            sessions.append(line)
        elif kind == "end":
            ended = True
    if head.get("format") not in (None, FORMAT):
        raise ValueError(f"{path} is not a world snapshot file ({head.get('format')})")
    return Segment(path, head, ticks, times, states, keys, sessions, clean and ended)


def read_index(directory: PathLike) -> List[Dict[str, Any]]:
    """``index.jsonl``: one entry per sealed segment, oldest first."""
    path = Path(directory) / INDEX
    if not path.exists():
        return []
    out = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        try:
            out.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    return out


def segment_files(directory: PathLike) -> List[Path]:
    """The segment files in ``directory``, in the order they began (their names start with
    their UTC start)."""
    return sorted(Path(directory).glob("*" + SUFFIX))


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m world.snapshots DIR``: each segment, its frames and whether its bytes
    still match the index."""
    import argparse

    parser = argparse.ArgumentParser(prog="python -m world.snapshots", description=main.__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    index = {entry["file"]: entry for entry in read_index(args.directory)}
    for path in segment_files(args.directory):
        entry = index.get(path.name)
        segment = read(path)
        if entry is None:
            check = "not sealed (being written, or cut short)"
        else:
            check = "hash ok" if sha256_file(path) == entry["sha256"] else "HASH DIFFERS FROM THE INDEX"
        span = f"ticks {segment.ticks[0]}..{segment.ticks[-1]}" if segment.ticks else "no frames"
        print(f"{path.name}: {len(segment.states)} frames, {span}, {path.stat().st_size:,} bytes, "
              f"sessions {','.join(segment.head.get('sessions') or []) or '-'}; {check}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
