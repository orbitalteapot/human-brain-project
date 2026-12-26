"""Geometry the world is made of: angles, segments, boxes, and what blocks a line.

Everything is in metres and radians, x east, y north, z up; a heading of 0 faces +x
and angles grow anticlockwise (to the left). Two questions are asked of geometry
thousands of times a second, so they are vectorized over every ray at once:

* ``Occluders.blocked`` — does anything opaque lie on the straight line between two
  points (line of sight; walls and closed doors over a band of heights, furniture as
  solid boxes)?
* ``Blockers.collides`` — does a body of radius r at (x, y) overlap anything solid
  (movement)?
"""

from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

TAU = 2.0 * math.pi
EPS = 1e-6


def wrap(angle: float) -> float:
    """An angle folded into [-pi, pi)."""
    return (angle + math.pi) % TAU - math.pi


def reflect_point(x: float, y: float, ax: float, ay: float, bx: float, by: float) -> Tuple[float, float]:
    """(x, y) mirrored across the infinite line through a and b."""
    dx, dy = bx - ax, by - ay
    length2 = dx * dx + dy * dy
    t = ((x - ax) * dx + (y - ay) * dy) / length2
    px, py = ax + t * dx, ay + t * dy
    return 2.0 * px - x, 2.0 * py - y


def reflect_heading(heading: float, ax: float, ay: float, bx: float, by: float) -> float:
    """A direction mirrored across a line: the angle reflects about the line's angle."""
    line = math.atan2(by - ay, bx - ax)
    return wrap(2.0 * line - heading)


def side(x: float, y: float, ax: float, ay: float, bx: float, by: float) -> float:
    """Signed area: > 0 when (x, y) is to the left of a->b."""
    return (bx - ax) * (y - ay) - (by - ay) * (x - ax)


def point_segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    """The distance from (px, py) to the nearest point of the segment a-b (to a itself when
    the segment has no length)."""
    dx, dy = bx - ax, by - ay
    length2 = dx * dx + dy * dy
    if length2 <= 0.0:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / length2
    t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def point_rect_distance(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float:
    """The distance from (px, py) to the rectangle (x0, y0)-(x1, y1); 0 inside it."""
    dx = max(x0 - px, 0.0, px - x1)
    dy = max(y0 - py, 0.0, py - y1)
    return math.hypot(dx, dy)


def segments_cross(p: Tuple[float, float], q: Tuple[float, float],
                   a: Tuple[float, float], b: Tuple[float, float]) -> bool:
    """Whether segment p-q properly crosses segment a-b (touching ends count)."""
    rx, ry = q[0] - p[0], q[1] - p[1]
    sx, sy = b[0] - a[0], b[1] - a[1]
    denom = rx * sy - ry * sx
    if abs(denom) < 1e-12:
        return False
    qpx, qpy = a[0] - p[0], a[1] - p[1]
    t = (qpx * sy - qpy * sx) / denom
    u = (qpx * ry - qpy * rx) / denom
    return EPS < t < 1.0 - EPS and -EPS <= u <= 1.0 + EPS


class Occluders:
    """Opaque geometry for line of sight.

    ``segments``: rows of (ax, ay, bx, by, z0, z1) — a vertical strip of wall between
    heights z0 and z1 (a window is two strips, sill and lintel, with glass between).
    ``boxes``: rows of (x0, y0, z0, x1, y1, z1) — furniture, solid.
    Segments can be switched off (an open door) without rebuilding.
    """

    def __init__(self, segments: Sequence[Sequence[float]], boxes: Sequence[Sequence[float]],
                 segment_tags: Optional[Sequence[str]] = None, box_tags: Optional[Sequence[str]] = None):
        self.seg = np.asarray(segments, dtype=np.float64).reshape(-1, 6)
        self.box = np.asarray(boxes, dtype=np.float64).reshape(-1, 6)
        self.segment_tags = list(segment_tags or [""] * len(self.seg))
        self.box_tags = list(box_tags or [""] * len(self.box))
        self.active = np.ones(len(self.seg), dtype=bool)
        self._shown: Optional[Tuple[bytes, Tuple[np.ndarray, ...]]] = None

    def _active_rows(self) -> Tuple[np.ndarray, ...]:
        """The active segments as the test reads them (a, s = b - a, the band), kept while
        the same ones are active (``active`` may be set or replaced: it is what is read)."""
        key = self.active.tobytes()
        if self._shown is None or self._shown[0] != key:
            seg = self.seg[self.active]
            self._shown = (key, (seg, seg[:, 0][None, :], seg[:, 1][None, :],
                                 (seg[:, 2] - seg[:, 0])[None, :], (seg[:, 3] - seg[:, 1])[None, :],
                                 seg[:, 4][None, :], seg[:, 5][None, :]))
        return self._shown[1]

    def set_active(self, tag: str, active: bool) -> None:
        """Switch every segment tagged ``tag`` on or off (a door opened or closed)."""
        for index, name in enumerate(self.segment_tags):
            if name == tag:
                self.active[index] = active

    def blocked(self, start: np.ndarray, end: np.ndarray,
                ignore_box: Optional[np.ndarray] = None,
                ignore_segment_tag: Optional[Sequence[str]] = None) -> np.ndarray:
        """For n rays start[i] -> end[i] (n x 3), whether anything opaque lies between.

        The ends themselves never block (a thing standing on a table is seen; a ray
        that starts on a mirror's surface is not blocked by the mirror's wall).
        ``ignore_box[i]`` holds the box indices ray i may pass through (the furniture
        being looked at), -1 for none.
        """
        start = np.asarray(start, dtype=np.float64).reshape(-1, 3)
        end = np.asarray(end, dtype=np.float64).reshape(-1, 3)
        n = len(start)
        out = np.zeros(n, dtype=bool)
        if n == 0:
            return out
        seg, ax, ay, sx, sy, z0, z1 = self._active_rows()
        if len(seg):
            px, py, pz = start[:, 0:1], start[:, 1:2], start[:, 2:3]
            rx, ry, rz = end[:, 0:1] - px, end[:, 1:2] - py, end[:, 2:3] - pz
            denom = rx * sy - ry * sx
            safe = np.where(np.abs(denom) < 1e-12, np.inf, denom)
            qpx, qpy = ax - px, ay - py
            t = (qpx * sy - qpy * sx) / safe
            u = (qpx * ry - qpy * rx) / safe
            z = pz + t * rz
            hit = (t > EPS) & (t < 1.0 - EPS) & (u >= -EPS) & (u <= 1.0 + EPS)
            hit &= (z >= z0) & (z <= z1)
            out |= hit.any(axis=1)
        if len(self.box):
            box = self.box
            d = end - start
            d = np.where(np.abs(d) < 1e-12, 1e-12, d)
            inv = 1.0 / d
            t0 = (box[None, :, 0:3] - start[:, None, :]) * inv[:, None, :]
            t1 = (box[None, :, 3:6] - start[:, None, :]) * inv[:, None, :]
            tmin = np.minimum(t0, t1).max(axis=2)
            tmax = np.maximum(t0, t1).min(axis=2)
            hit = (tmax > tmin + 1e-9) & (tmax > EPS) & (tmin < 1.0 - EPS)
            if ignore_box is not None:
                ignore_box = np.asarray(ignore_box).reshape(n, -1)
                for column in range(ignore_box.shape[1]):
                    index = ignore_box[:, column]
                    rows = np.nonzero(index >= 0)[0]
                    hit[rows, index[rows]] = False
            out |= hit.any(axis=1)
        return out


class Blockers:
    """Solid geometry for movement: wall segments (2-D) and furniture footprints."""

    def __init__(self, segments: Iterable[Tuple[str, float, float, float, float]],
                 rects: Iterable[Tuple[str, float, float, float, float]]):
        self.segments: List[Tuple[str, float, float, float, float]] = list(segments)
        self.rects: List[Tuple[str, float, float, float, float]] = list(rects)
        self.off: set = set()                      # tags not blocking now (open doors)

    def collides(self, x: float, y: float, radius: float) -> Optional[str]:
        """The tag of the first solid thing a body at (x, y) overlaps, or None."""
        for tag, ax, ay, bx, by in self.segments:
            if tag in self.off:
                continue
            if x + radius < min(ax, bx) or x - radius > max(ax, bx):
                continue
            if y + radius < min(ay, by) or y - radius > max(ay, by):
                continue
            if point_segment_distance(x, y, ax, ay, bx, by) < radius:
                return tag
        for tag, x0, y0, x1, y1 in self.rects:
            if x + radius <= x0 or x - radius >= x1 or y + radius <= y0 or y - radius >= y1:
                continue
            if point_rect_distance(x, y, x0, y0, x1, y1) < radius:
                return tag
        return None

    def crossings(self, p: Tuple[float, float], q: Tuple[float, float]) -> List[str]:
        """Tags of every wall, closed door or window segment the straight line p-q crosses."""
        out = []
        minx, maxx = min(p[0], q[0]), max(p[0], q[0])
        miny, maxy = min(p[1], q[1]), max(p[1], q[1])
        for tag, ax, ay, bx, by in self.segments:
            if tag in self.off:
                continue
            if max(ax, bx) < minx or min(ax, bx) > maxx or max(ay, by) < miny or min(ay, by) > maxy:
                continue
            if segments_cross(p, q, (ax, ay), (bx, by)):
                out.append(tag)
        return out
