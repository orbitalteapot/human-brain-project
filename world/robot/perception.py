"""Perception: from what the head camera took to the ``Seen`` things of an observation.

A robot does not get a list of things from its world; it gets pixels and depth. This
step turns them into what the contract promises (``world.api.Seen``): each thing's
kind, where it is relative to where it looks (bearing, elevation, distance), and an
**id that stays the same** while the thing is about, so the being can act on what it
saw (``Action.target``) and re-identify it later.

Three parts, each replaceable:

* a **detector** (``Detector``): a frame in, ``Detection``\\ s out — kinds, boxes or
  directions, distances. Pluggable (``load_detector("package.module:Class")``). The
  stand-in (``StandInDetector``) reads what a simulator says is in view and makes it
  as imperfect as asked (noise, misses, no ids), for tests and the simulated body. A
  real one (an open-vocabulary detector on the DGX, faces matched against consented
  enrolments for names) is to be written against the same interface; ``docs/robot.md``
  says what it must give.
* **geometry** (``locate``): a box and the aligned depth frame to bearing, elevation
  and distance (pinhole camera, the depth frame's z turned into range).
* a **tracker** (``Tracker``): detections to stable ids (``cup-1``, ``person-2``),
  by the detector's own track ids or the driver's ids when there are any, otherwise
  by kind and nearness in the home's map frame (where things stay put while the body
  moves). It also remembers where each id was last seen, which is what a skill aimed
  at it is given (``Tracker.target``).

Reflections (a mirror) are tracked apart from the things themselves: what a mirror
shows is never where the thing is.
"""

from __future__ import annotations

import importlib
import math
import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from ..api import Seen
from .driver import CameraFrame, Detection, Pose, Sensing, Target

#: Kinds that are bodies to keep safe (people and animals), as detectors name them.
PEOPLE: Tuple[str, ...] = ("person", "visitor", "child", "baby", "dog", "cat", "pet", "being")


class Detector:
    """A frame in, detections out. ``detect`` must not keep the frame."""

    name = "detector"

    def detect(self, frame: CameraFrame) -> List[Detection]:          # pragma: no cover
        """The things found in ``frame``."""
        raise NotImplementedError


class StandInDetector(Detector):
    """What the simulator says is in view (``CameraFrame.truth``: the reference world's
    ``Seen`` list), made imperfect: ``noise`` (radians of bearing/elevation, and that
    fraction of distance, one standard deviation), ``dropout`` (chance a thing is missed
    in a frame), ``anonymous`` (no driver ids: the tracker has to tell things apart)."""

    name = "stand-in"

    def __init__(self, noise: float = 0.0, dropout: float = 0.0, anonymous: bool = False,
                 seed: int = 0, confidence: float = 0.9):
        self.noise, self.dropout, self.anonymous = float(noise), float(dropout), bool(anonymous)
        self.confidence = float(confidence)
        self.rng = random.Random(seed)

    def detect(self, frame: CameraFrame) -> List[Detection]:
        """The simulator's truth for ``frame`` (``CameraFrame.truth``), each thing missed with chance
        ``dropout`` and its bearing, elevation and distance blurred by ``noise``."""
        out: List[Detection] = []
        for seen in frame.truth or []:
            if self.dropout and self.rng.random() < self.dropout:
                continue
            jitter = (lambda: self.rng.gauss(0.0, self.noise)) if self.noise else (lambda: 0.0)
            out.append(Detection(
                kind=seen.kind, confidence=self.confidence,
                bearing=seen.bearing + jitter(), elevation=seen.elevation + jitter(),
                distance=max(seen.distance * (1.0 + jitter()), 0.05), size=seen.size,
                color=tuple(seen.color), name=seen.name,
                native=None if self.anonymous else seen.id, state=dict(seen.state or {}),
                reflection=bool(seen.reflection), marks=list(seen.marks or []),
                face=tuple(seen.face) if getattr(seen, "face", None) else None))
        return out


def load_detector(spec: str = "standin", **options) -> Detector:
    """``standin``, ``none``, or ``package.module:Class`` (built with ``options``)."""
    if not spec or spec == "standin":
        return StandInDetector(**options)
    if spec == "none":
        return _Blind()
    module, _, name = spec.partition(":")
    if not name:
        raise ValueError(f"a detector is 'standin', 'none' or 'package.module:Class', not {spec!r}")
    kind = getattr(importlib.import_module(module), name)
    return kind(**options)


class _Blind(Detector):
    """No detector (``load_detector('none')``): the camera sees nothing; only the robot's own detections
    count."""
    name = "none"

    def detect(self, frame: CameraFrame) -> List[Detection]:
        """Nothing."""
        return []


# ------------------------------------------------------------------ geometry
def locate(detection: Detection, frame: Optional[CameraFrame]) -> Optional[Tuple[float, float, float]]:
    """Bearing, elevation, distance of a detection relative to the camera's axis, or
    None if it cannot be placed (no direction, or no distance and no depth there). The
    elevation is the worlds': the angle above the plane through the eye, which off the
    image's middle column is not the box's vertical angle in the image."""
    bearing, elevation, distance = detection.bearing, detection.elevation, detection.distance
    if bearing is None or elevation is None:
        if detection.box is None or frame is None:
            return None
        left, top, right, bottom = detection.box
        tx = math.tan(frame.hfov / 2.0) * (1.0 - (left + right))          # +: left of centre
        ty = math.tan(frame.vfov / 2.0) * (1.0 - (top + bottom))          # +: above centre
        bearing, elevation = math.atan(tx), math.atan2(ty, math.sqrt(1.0 + tx * tx))
        if distance is None:
            depth = _box_depth(frame, detection.box)
            if depth is None:
                return None
            distance = depth * math.sqrt(1.0 + tx * tx + ty * ty)          # z along the axis -> range
    if distance is None:
        return None
    return float(bearing), float(elevation), float(distance)


def _box_depth(frame: CameraFrame, box: Tuple[float, float, float, float]) -> Optional[float]:
    """The median valid depth in the middle half of the box."""
    if frame.depth is None:
        return None
    import numpy as np

    depth = np.asarray(frame.depth, dtype=np.float32)
    if depth.ndim != 2:
        return None
    rows, cols = depth.shape
    left, top, right, bottom = box
    cx, cy, hw, hh = (left + right) / 2, (top + bottom) / 2, (right - left) / 4, (bottom - top) / 4
    r0, r1 = int(max(cy - hh, 0) * rows), int(math.ceil(min(cy + hh, 1) * rows))
    c0, c1 = int(max(cx - hw, 0) * cols), int(math.ceil(min(cx + hw, 1) * cols))
    patch = depth[r0:max(r1, r0 + 1), c0:max(c1, c0 + 1)]
    valid = patch[np.isfinite(patch) & (patch > 0.05)]
    return float(np.median(valid)) if valid.size else None


def to_map(pose: Pose, head: Tuple[float, float], eye_height: float,
           bearing: float, elevation: float, distance: float) -> Tuple[float, float, float]:
    """Where an egocentric sighting is in the home's map frame."""
    yaw = pose.heading + head[0] + bearing
    pitch = head[1] + elevation
    horizontal = distance * math.cos(pitch)
    return (pose.x + horizontal * math.cos(yaw), pose.y + horizontal * math.sin(yaw),
            pose.z + eye_height + distance * math.sin(pitch))


# ------------------------------------------------------------------ tracking
@dataclass
class Track:
    """What the tracker keeps of one thing: its id and kind, where in the map frame it was last seen and
    when (``last``, seconds), the driver's id and a person's name when known, and how many times it was
    seen."""
    id: str
    kind: str
    position: Tuple[float, float, float]
    last: float
    native: Optional[str] = None
    name: str = ""
    person: bool = False
    reflection: bool = False
    seen: int = 1
    state: Dict[str, object] = field(default_factory=dict)


class Tracker:
    """Stable ids for what is detected. ``gate``: metres within which a detection of the
    same kind is the same thing (``person_gate`` for bodies, which move); ``forget``:
    seconds after which a thing not seen again is dropped from memory. An id is never
    given to a second thing."""

    def __init__(self, gate: float = 0.6, person_gate: float = 1.5, forget: float = 1800.0,
                 people: Sequence[str] = PEOPLE):
        self.gate, self.person_gate, self.forget = float(gate), float(person_gate), float(forget)
        self.people = tuple(people)
        self.tracks: Dict[str, Track] = {}
        self.by_native: Dict[str, str] = {}
        self.by_track: Dict[str, str] = {}
        self.by_name: Dict[str, str] = {}
        self.counts: Dict[str, int] = {}

    def _new_id(self, kind: str) -> str:
        stem = "".join(c if c.isalnum() else "_" for c in (kind or "thing").lower()) or "thing"
        self.counts[stem] = self.counts.get(stem, 0) + 1
        return f"{stem}-{self.counts[stem]}"

    def update(self, sightings: Iterable[Tuple[Detection, Tuple[float, float, float]]],
               now: float) -> List[str]:
        """Assign an id to each (detection, map position); returns them in order."""
        taken: set = set()
        out: List[str] = []
        for detection, position in sightings:
            ident = self._match(detection, position, taken)
            person = detection.kind in self.people
            if ident is None:
                ident = self._new_id(detection.kind)
                self.tracks[ident] = Track(ident, detection.kind, position, now, person=person,
                                           reflection=detection.reflection)
            track = self.tracks[ident]
            track.seen += 1
            track.last = now
            track.kind = detection.kind or track.kind
            track.state = dict(detection.state)
            if not detection.reflection:
                track.position = position            # a reflection never moves the thing
            if detection.native and not detection.reflection:
                track.native = detection.native
                self.by_native[detection.native] = ident
            if detection.track:
                self.by_track[detection.track] = ident
            if detection.name and person:
                track.name = detection.name
                self.by_name[detection.name] = ident
            taken.add((ident, detection.reflection))
            out.append(ident)
        self._drop(now)
        return out

    def _match(self, detection: Detection, position, taken) -> Optional[str]:
        """The id of the track this detection continues, or None for a new thing: the one with the same
        driver id or detector track id, else a person by name, else the nearest track of the same kind
        within the gate. No two detections of one frame get the same id, and a reflection continues only
        a reflection (unless the track has a driver id, which tells them apart)."""
        for table, key in ((self.by_native, detection.native), (self.by_track, detection.track)):
            if key and key in table and (table[key], detection.reflection) not in taken:
                return table[key]
        person = detection.kind in self.people
        if person and detection.name and detection.name in self.by_name:
            return self.by_name[detection.name]
        gate = self.person_gate if person else self.gate
        best, best_distance = None, gate
        for track in self.tracks.values():
            if track.kind != detection.kind or (track.id, detection.reflection) in taken:
                continue
            if detection.reflection != track.reflection and not track.native:
                continue
            if detection.native and track.native and detection.native != track.native:
                continue                              # two things the driver tells apart
            d = math.dist(track.position[:2], position[:2])
            if d < best_distance:
                best, best_distance = track.id, d
        return best

    def _drop(self, now: float) -> None:
        for ident in [i for i, t in self.tracks.items() if now - t.last > self.forget]:
            track = self.tracks.pop(ident)
            for table in (self.by_native, self.by_track, self.by_name):
                for key in [k for k, v in table.items() if v == ident]:
                    del table[key]
            del track

    def target(self, ident: Optional[str]) -> Optional[Target]:
        """What a skill aimed at ``ident`` is given (kind, last position, ids, name), or None for an id
        it does not know."""
        track = self.tracks.get(ident or "")
        if track is None:
            return None
        return Target(id=track.id, kind=track.kind, position=track.position, native=track.native,
                      name=track.name, person=track.person)

    def id_of(self, native: Optional[str]) -> Optional[str]:
        """The being's id for a thing the driver names ``native``, or None when it has not been seen."""
        return self.by_native.get(native or "")


class Perception:
    """Detections (the detector's on the camera frame, and any the robot made itself)
    to ``Seen`` with stable ids. ``eye_height``: the camera above the floor, metres;
    ``min_confidence``: weaker detections are ignored."""

    def __init__(self, detector: Optional[Detector] = None, tracker: Optional[Tracker] = None,
                 eye_height: float = 1.6, min_confidence: float = 0.3):
        self.detector = detector if detector is not None else StandInDetector()
        self.tracker = tracker or Tracker()
        self.eye_height = float(eye_height)
        self.min_confidence = float(min_confidence)

    def seen(self, sensing: Sensing, now: Optional[float] = None) -> List[Seen]:
        """The ``Seen`` things of one reading: the detector's on the camera frame and the robot's own,
        those above ``min_confidence`` that can be placed, with the tracker's stable ids, nearest first.
        ``now``: the tracker's clock (default the reading's stamp)."""
        frame = sensing.camera
        detections: List[Detection] = []
        if frame is not None:
            detections.extend(self.detector.detect(frame))
        detections.extend(sensing.detections or [])
        head = frame.head if frame is not None else sensing.head
        placed = []
        for detection in detections:
            if detection.confidence < self.min_confidence:
                continue
            where = locate(detection, frame)
            if where is None:
                continue
            placed.append((detection, where, to_map(sensing.pose, head, self.eye_height, *where)))
        ids = self.tracker.update(((d, m) for d, _, m in placed),
                                  sensing.stamp if now is None else now)
        out = []
        for ident, (detection, (bearing, elevation, distance), _) in zip(ids, placed):
            track = self.tracker.tracks[ident]
            face = face_in_view(detection, frame, distance) if track.person else []
            out.append(Seen(id=ident, kind=detection.kind, name=detection.name or track.name,
                            bearing=round(bearing, 4), elevation=round(elevation, 4),
                            distance=round(distance, 4), size=round(float(detection.size), 4),
                            color=tuple(detection.color), state=self._state(detection.state),
                            reflection=detection.reflection, marks=list(detection.marks),
                            face=face))
        return sorted(out, key=lambda s: (s.distance, s.id))

    def _state(self, state: Dict[str, object]) -> Dict[str, object]:
        """A thing's state names other things by the driver's ids (``held_by``, ``on``,
        ``in``): those the tracker knows are given the being's ids; others are dropped."""
        out: Dict[str, object] = {}
        for key, value in state.items():
            if key in ("held_by", "on", "in", "gesture_at") and isinstance(value, str):
                mapped = self.tracker.id_of(value)
                if mapped:
                    out[key] = mapped
                continue
            out[key] = value
        return out


#: A face whose depth reading is nearer than the person by more than this (metres) is
#: hidden behind something (a hand, a door frame): no face to look at.
FACE_HIDDEN = 0.5


def face_in_view(detection: Detection, frame: Optional[CameraFrame], distance: float) -> List[float]:
    """A detected face (``Detection.face``, in the colour frame) in the contract's square
    view (``square_view``'s centre crop): ``[left, top, right, bottom]`` in 0..1, or empty
    when there is none — no face found (seen from behind), a reflection, wholly outside
    the crop, or hidden: the aligned depth in the face's middle much nearer than the
    person is (``FACE_HIDDEN``)."""
    if detection.face is None or detection.reflection:
        return []
    left, top, right, bottom = (float(v) for v in detection.face)
    if frame is not None and frame.width and frame.height:
        side = min(frame.width, frame.height)
        x0, y0 = (frame.width - side) / 2.0, (frame.height - side) / 2.0
        left, right = ((v * frame.width - x0) / side for v in (left, right))
        top, bottom = ((v * frame.height - y0) / side for v in (top, bottom))
        depth = _box_depth(frame, tuple(detection.face)) if frame.depth is not None else None
        if depth is not None and distance and depth < float(distance) - FACE_HIDDEN:
            return []
    if right <= 0.0 or left >= 1.0 or bottom <= 0.0 or top >= 1.0 or right <= left or bottom <= top:
        return []
    return [round(v, 4) for v in (left, top, right, bottom)]


def square_frame(frame: Optional[CameraFrame]):
    """The colour frame's centre square at the camera's own resolution, ``[s, s, 3]``
    uint8 (a view of the frame's bytes, not a copy), or None: what ``square_view`` shrinks
    to the view, kept for a face's crop (``Observation.full_view``, ``brain/memory/faces.py``)."""
    if frame is None or frame.color is None or not frame.width or not frame.height:
        return None
    import numpy as np

    image = np.frombuffer(frame.color, dtype=np.uint8)
    if image.size != frame.width * frame.height * 3:
        return None
    side = min(frame.width, frame.height)
    top, left = (frame.height - side) // 2, (frame.width - side) // 2
    return image.reshape(frame.height, frame.width, 3)[top:top + side, left:left + side]


def square_view(frame: Optional[CameraFrame], size: int) -> Optional[bytes]:
    """The colour frame as the contract's view: centre-cropped square, ``size`` pixels a
    side, RGB8 (nearest neighbour: no dependency beyond numpy)."""
    if frame is None or frame.color is None or size <= 0 or not frame.width or not frame.height:
        return None
    import numpy as np

    image = np.frombuffer(frame.color, dtype=np.uint8)
    if image.size != frame.width * frame.height * 3:
        return None
    image = image.reshape(frame.height, frame.width, 3)
    side = min(frame.width, frame.height)
    top, left = (frame.height - side) // 2, (frame.width - side) // 2
    image = image[top:top + side, left:left + side]
    if side != size:
        index = (np.arange(size) * side / size).astype(np.int64)
        image = image[index][:, index]
    return np.ascontiguousarray(image).tobytes()
