"""Turn a phone scan of a home into a house both worlds load.

    python -m world.realistic.import_home SCAN --out world/realistic/homes/NAME/ [--labels labels.json]

SCAN is one of:

* Apple **RoomPlan**'s USDZ export (walls, doors, windows, openings and categorised objects:
  bed, sofa, table, chair, storage, refrigerator, stove, oven, sink, toilet, bathtub,
  washer/dryer, television, fireplace, stairs, dishwasher) — read with ``usd-core``
  (``pip install usd-core``);
* the **JSON** RoomPlan-based apps export (CapturedRoom / CapturedStructure encoded as
  JSON), or a **glTF/GLB** converted from RoomPlan that keeps its element names;
* a plain **glTF/GLB mesh** (Polycam and others) with a small hand-written **labels** file
  saying where the rooms, doors and things are (``docs/houses.md``).

The output folder gets ``house.json`` — rooms with names, walls with doors and windows,
furniture with kinds, positions, sizes, the places to sit, lie and stand, the household's
small things on their surfaces, waypoints, the research scenario spots — in the format the
realistic world (``--home NAME``) and the reference world (``world.place.load_place``)
read, and, for a mesh scan, the mesh itself (``scan.glb``) to show. What it could not
find it says, and what it had to assign (a mirror, a desk) it says too.

Everything runs here, from the local file: the scan never leaves the owner's machines.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

if __package__ in (None, ""):                       # run as a file: python world/realistic/import_home.py
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from world.realistic.scan_formats import Element, Scan, read_scan
else:
    from .scan_formats import Element, Scan, read_scan

HERE = Path(__file__).resolve().parent
DESIGNED = HERE / "data" / "house.json"
#: The household's own small things a home is given (the cup, the bread, the ball, the tea tin...):
#: the old designed house's, the named house ``small``; the large house's toys, books and garden
#: tools stay in the large house.
HOUSEHOLD_THINGS = HERE / "data" / "houses" / "small.json"
CELL = 0.05                                          # the room-finding grid, metres
WALL_HALF = 0.06                                     # how thick a wall is drawn on it (each side)
ROOM_MIN_AREA = 0.6                                  # m²: smaller enclosed spaces are scan gaps

# A scanned object's category -> the world's kind, the id the first one gets, and its looks.
KINDS = {
    "bed": ("bed", "bed"), "sofa": ("sofa", "sofa"), "table": ("table", "table"), "chair": ("chair", "chair"),
    "storage": ("storage", "storage"), "refrigerator": ("fridge", "fridge"), "stove": ("stove", "stove"),
    "oven": ("oven", "oven"), "sink": ("sink", "sink"), "toilet": ("toilet", "toilet"),
    "bathtub": ("bathtub", "bathtub"), "washerdryer": ("washer", "washer"), "television": ("television", "tv"),
    "fireplace": ("fire", "hearth"), "stairs": ("stairs", "stairs"), "dishwasher": ("dishwasher", "dishwasher"),
    "desk": ("desk", "desk"), "shelf": ("shelf", "shelf"), "counter": ("counter", "counter"),
    "bedside table": ("bedside table", "bedside"), "bench": ("bench", "bench"), "fridge": ("fridge", "fridge"),
}
COLORS = {"bed": (0.75, 0.78, 0.9), "sofa": (0.62, 0.25, 0.22), "table": (0.58, 0.4, 0.24),
          "desk": (0.58, 0.4, 0.24), "chair": (0.55, 0.38, 0.23), "storage": (0.58, 0.4, 0.24),
          "shelf": (0.58, 0.4, 0.24), "counter": (0.8, 0.8, 0.78), "fridge": (0.9, 0.9, 0.88),
          "stove": (0.85, 0.85, 0.82), "oven": (0.85, 0.85, 0.82), "sink": (0.7, 0.75, 0.8),
          "toilet": (0.95, 0.95, 0.94), "bathtub": (0.95, 0.95, 0.94), "washer": (0.9, 0.9, 0.9),
          "television": (0.1, 0.1, 0.12), "fire": (0.45, 0.42, 0.4), "stairs": (0.55, 0.38, 0.23),
          "dishwasher": (0.88, 0.88, 0.86), "bedside table": (0.58, 0.4, 0.24), "bench": (0.58, 0.4, 0.24)}
MODELS = {"bed": "bed", "sofa": "sofa", "table": "table", "desk": "desk", "shelf": "shelf",
          "bedside table": "bedside", "bench": "bench"}
ROOM_OF = {"bed": "bedroom", "fridge": "kitchen", "stove": "kitchen", "oven": "kitchen", "dishwasher": "kitchen",
           "toilet": "bathroom", "bathtub": "bathroom", "sofa": "living room", "television": "living room",
           "fire": "living room", "washer": "laundry"}
SHORT = {"living room": "living", "kitchen": "kitchen", "bedroom": "bedroom", "study": "study", "hall": "hall_m",
         "bathroom": "bathroom", "dining room": "dining", "laundry": "laundry"}
# The household's routines name these rooms and places; a home without one maps it here.
CANONICAL_ROOMS = ("living room", "kitchen", "bedroom", "study", "hall", "garden")
FALLBACK_ROOM = {"study": ("bedroom 2", "dining room", "living room"), "hall": ("living room", "kitchen"),
                 "kitchen": ("dining room", "living room"), "living room": ("dining room", "kitchen"),
                 "bedroom": ("living room",)}
# Where the household's small things belong: furniture ids, then kinds, then a room's floor.
THING_HOMES = {
    "cup": (["counter", "sink", "table"], []), "apple": (["table", "counter"], []),
    "bread": (["counter", "table"], []), "ball": ([], ["living room"]),
    "book": (["shelf", "desk", "bedside", "table"], []), "lamp": (["bedside", "desk", "table"], []),
    "box": (["desk", "table", "counter"], []), "basket": ([], ["living room"]),
    "radio": (["counter", "table", "shelf"], []), "board": (["desk", "table"], []),
    "eggs": (["counter", "table"], []), "potatoes": (["counter", "table"], []),
}


def r3(v: float) -> float:
    """A coordinate rounded to the millimetre, as the house file keeps them."""
    return round(float(v), 3)


def wrap(a: float) -> float:
    """An angle in radians, brought into -pi..pi."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# ---------------------------------------------------------------- labels --
def load_labels(path: Optional[Path], scan_path: Path) -> Dict[str, object]:
    """The labels file for a scan: ``path``, else one beside the scan (``<scan>.labels.json``, then
    ``labels.json``); empty when there is none."""
    if path is None:
        for guess in (scan_path.with_suffix(".labels.json"), scan_path.parent / "labels.json"):
            if guess.exists() and guess != scan_path:
                path = guess
                break
    if path is None:
        return {}
    return json.loads(Path(path).read_text())


def _poly_of(room: Dict[str, object], scan: Scan) -> List[Tuple[float, float]]:
    if room.get("polygon"):
        return [(float(p[0]), float(p[1])) for p in room["polygon"]]
    if room.get("rect"):
        x0, y0, x1, y1 = (float(v) for v in room["rect"])
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if room.get("mesh") and str(room["mesh"]) in scan.nodes:
        pts = _plan_points(scan.nodes[str(room["mesh"])].points)
        return [(pts[:, 0].min(), pts[:, 1].min()), (pts[:, 0].max(), pts[:, 1].min()),
                (pts[:, 0].max(), pts[:, 1].max()), (pts[:, 0].min(), pts[:, 1].max())]
    return []


def _plan_points(points: np.ndarray, up: str = "y", scale: float = 1.0) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64) * scale
    if up == "z":
        return p[:, [0, 1, 2]]
    return np.stack([p[:, 0], -p[:, 2], p[:, 1]], axis=1)


def apply_labels(scan: Scan, labels: Dict[str, object]) -> Tuple[List[Dict[str, object]], List[str]]:
    """Elements the labels add (in scan plan coordinates) and rooms they draw. Returns the
    rooms with outlines (a mesh scan's walls are their edges) and notes."""
    notes = []
    up = str(labels.get("up", "y")).lower()
    scale = float(labels.get("scale", 1.0))
    outlines = []
    for room in labels.get("rooms", []):
        poly = _poly_of(room, scan)
        if poly:
            poly = [(x * scale, y * scale) for x, y in poly] if room.get("mesh") is None else poly
            outlines.append({"name": str(room.get("name", "")), "polygon": poly})
    for key, kind in (("doors", "door"), ("windows", "window"), ("openings", "opening")):
        for item in labels.get(key, []):
            at = item["at"]
            width = float(item.get("width", 0.9 if kind != "window" else 1.2))
            height = float(item.get("height", 2.03 if kind != "window" else 1.2))
            z = float(item.get("z", height * 0.5 if kind != "window" else 1.5))
            scan.elements.append(Element(kind, kind, (float(at[0]) * scale, float(at[1]) * scale, z), float("nan"),
                                         (width, height, 0.0), None, item.get("open"), str(item.get("id", "")),
                                         "", [], "label"))
    for item in labels.get("things", []):
        kind = str(item.get("kind", "")).lower()
        if not kind:
            continue
        if item.get("mesh") is not None:
            node = scan.nodes.get(str(item["mesh"]))
            if node is None:
                notes.append(f"labels: no mesh called {item['mesh']!r} in the scan (it has: "
                             f"{', '.join(sorted(scan.nodes)[:12])})")
                continue
            pts = _plan_points(node.points, up, scale)
            el = Element("object", kind, (float(pts[:, 0].mean()), float(pts[:, 1].mean()), float(pts[:, 2].min())),
                         0.0, (0.0, float(pts[:, 2].max() - pts[:, 2].min()), 0.0),
                         math.radians(float(item["facing"])) if item.get("facing") is not None else None,
                         None, str(item.get("id", "")), "", [], str(item["mesh"]))
            el.points = pts[:, :2]                                  # its footprint, aligned later
            scan.elements.append(el)
        elif item.get("box") is not None:
            x0, y0, x1, y1, h = (float(v) for v in item["box"])
            el = Element("object", kind, ((x0 + x1) * 0.5 * scale, (y0 + y1) * 0.5 * scale, h * 0.5 * scale), 0.0,
                         ((x1 - x0) * scale, h * scale, (y1 - y0) * scale),
                         math.radians(float(item["facing"])) if item.get("facing") is not None else None,
                         None, str(item.get("id", "")), "", [], "label")
            scan.elements.append(el)
        elif item.get("at") is not None:
            w, d, h = (float(v) for v in item.get("size", [0.8, 0.8, 0.8]))
            facing = math.radians(float(item.get("facing", -90.0)))
            el = Element("object", kind, (float(item["at"][0]) * scale, float(item["at"][1]) * scale, h * 0.5 * scale),
                         facing + math.pi / 2.0, (w * scale, h * scale, d * scale), facing, None,
                         str(item.get("id", "")), "", [], "label")
            scan.elements.append(el)
    return outlines, notes


# ------------------------------------------------------------- the frame --
class Frame:
    """Scan plan -> house plan: turned so the walls run along x and y, moved so the house
    starts at (0, 0). The realistic world places a scanned mesh with the same numbers."""

    def __init__(self, angle: float, offset: Tuple[float, float]):
        self.angle = angle                    # radians the scan is turned by
        self.offset = offset
        self.c = math.cos(angle)
        self.s = math.sin(angle)

    def point(self, x: float, y: float) -> Tuple[float, float]:
        """A scan plan point in the house plan."""
        return (self.c * x - self.s * y + self.offset[0], self.s * x + self.c * y + self.offset[1])

    def heading(self, h: Optional[float]) -> Optional[float]:
        """A scan plan heading in the house plan; an unknown one (None or NaN) is None."""
        return None if h is None or (isinstance(h, float) and math.isnan(h)) else wrap(h + self.angle)


def dominant_angle(segments: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]]) -> float:
    """The turn that lays the walls along the axes (a length-weighted mean of 4x angle)."""
    sx = sy = 0.0
    for (ax, ay), (bx, by) in segments:
        length = math.hypot(bx - ax, by - ay)
        a = math.atan2(by - ay, bx - ax)
        # Four times the angle: walls a quarter turn apart agree, so the mean finds the grid.
        sx += length * math.cos(4.0 * a)
        sy += length * math.sin(4.0 * a)
    if sx == 0.0 and sy == 0.0:
        return 0.0
    return -math.atan2(sy, sx) / 4.0


# --------------------------------------------------------------- walls --
class Wall:
    """A wall in the house plan from ``a`` to ``b``: its height, its style (``interior`` or
    ``exterior``) and its gaps, each ``[t0, t1, kind, id]`` in metres along it from ``a``, to which
    ``_openings`` adds the scanned element and ``_styles`` the rooms on its two sides."""
    def __init__(self, a, b, height: float = 2.5):
        self.a = (float(a[0]), float(a[1]))
        self.b = (float(b[0]), float(b[1]))
        self.height = height
        self.gaps: List[List[object]] = []      # [t0, t1, kind, id, ...] along from a (the class docstring)
        self.style = "interior"

    @property
    def length(self) -> float:
        """Its length, metres."""
        return math.hypot(self.b[0] - self.a[0], self.b[1] - self.a[1])

    @property
    def dir(self) -> Tuple[float, float]:
        """The unit vector from ``a`` to ``b``."""
        L = self.length or 1.0
        return ((self.b[0] - self.a[0]) / L, (self.b[1] - self.a[1]) / L)

    @property
    def angle(self) -> float:
        """Its plan heading from ``a`` to ``b``, radians."""
        return math.atan2(self.b[1] - self.a[1], self.b[0] - self.a[0])

    def horizontal(self) -> bool:
        """Whether it runs exactly along x."""
        return abs(self.a[1] - self.b[1]) < 1e-9

    def vertical(self) -> bool:
        """Whether it runs exactly along y."""
        return abs(self.a[0] - self.b[0]) < 1e-9

    def along(self, p) -> float:
        """How far along the wall from ``a`` a point lies (its projection on the wall's line)."""
        d = self.dir
        return (p[0] - self.a[0]) * d[0] + (p[1] - self.a[1]) * d[1]

    def off(self, p) -> float:
        """How far a point lies from the wall's line, positive to its left (looking from ``a`` to
        ``b``)."""
        d = self.dir
        return (p[0] - self.a[0]) * -d[1] + (p[1] - self.a[1]) * d[0]

    def at(self, t: float) -> Tuple[float, float]:
        """The point ``t`` metres along the wall's line from ``a``."""
        d = self.dir
        return (self.a[0] + d[0] * t, self.a[1] + d[1] * t)

    def order(self) -> None:
        """Horizontal walls run west to east, vertical south to north (the format's rule). A wall
        turned round keeps every field of its gaps, measured from its new ``a``, and the rooms on
        its two sides change places (its left is now the other side)."""
        if (self.horizontal() and self.a[0] > self.b[0]) or (self.vertical() and self.a[1] > self.b[1]) or \
                (not self.horizontal() and not self.vertical() and self.a[0] > self.b[0]):
            L = self.length
            self.a, self.b = self.b, self.a
            self.gaps = [_turned_gap(g, L) for g in self.gaps]


def _turned_gap(gap: List[object], length: float) -> List[object]:
    """A gap of a wall ``length`` long, as it is on the wall turned round: from and to measured
    from the other end, the rest kept, and the rooms on its two sides (``_styles``' sixth field,
    left then right) swapped."""
    out = [length - gap[1], length - gap[0], *gap[2:]]
    if len(out) > 5:
        left, right = out[5]
        out[5] = (right, left)
    return out


def straighten(walls: List[Wall], tolerance_deg: float = 6.0) -> None:
    """Lay each wall within ``tolerance_deg`` of an axis exactly along it (through its middle), and put
    its ends in the format's order."""
    for w in walls:
        a = math.degrees(w.angle) % 180.0
        if min(a, 180.0 - a) < tolerance_deg:
            y = (w.a[1] + w.b[1]) * 0.5
            w.a, w.b = (w.a[0], y), (w.b[0], y)
        elif abs(a - 90.0) < tolerance_deg:
            x = (w.a[0] + w.b[0]) * 0.5
            w.a, w.b = (x, w.a[1]), (x, w.b[1])
        w.order()


def merge_walls(walls: List[Wall], apart: float = 0.32, joint: float = 0.2) -> List[Wall]:
    """Walls that are one wall: the two faces of a partition scanned from each room, and a
    wall the scan broke at a junction. They become one, on the line between them."""
    walls = list(walls)
    changed = True
    while changed:
        changed = False
        for i in range(len(walls)):
            for j in range(i + 1, len(walls)):
                p, q = walls[i], walls[j]
                if abs(wrap(2.0 * (p.angle - q.angle))) > math.radians(8.0):
                    continue
                if abs(p.off(q.a)) > apart or abs(p.off(q.b)) > apart:
                    continue
                lo = min(p.along(q.a), p.along(q.b))
                hi = max(p.along(q.a), p.along(q.b))
                if lo > p.length + joint or hi < -joint:
                    continue
                q_off = 0.5 * (p.off(q.a) + p.off(q.b))
                if abs(q_off) > 0.02:                      # two faces of one wall: between them
                    shift = 0.5 * q_off
                else:                                      # one wall in pieces: where they lie
                    shift = q_off * q.length / (p.length + q.length)
                d = p.dir
                n = (-d[1], d[0])
                start = min(0.0, lo)
                end = max(p.length, hi)
                a = (p.a[0] + d[0] * start + n[0] * shift, p.a[1] + d[1] * start + n[1] * shift)
                b = (p.a[0] + d[0] * end + n[0] * shift, p.a[1] + d[1] * end + n[1] * shift)
                merged = Wall(a, b, max(p.height, q.height))
                walls = [w for k, w in enumerate(walls) if k not in (i, j)] + [merged]
                changed = True
                break
            if changed:
                break
    straighten(walls, 0.5)
    return walls


def split_at_junctions(walls: List[Wall]) -> List[Wall]:
    """A wall another wall meets in its middle becomes two (so each piece has one inside
    and one outside: an outside wall that turns into a partition is two walls)."""
    out = []
    for w in walls:
        cuts = sorted({round(w.along(end), 3) for o in walls if o is not w for end in (o.a, o.b)
                       if abs(w.off(end)) < 0.02 and 0.2 < w.along(end) < w.length - 0.2})
        if not cuts:
            out.append(w)
            continue
        ts = [0.0] + cuts + [w.length]
        for t0, t1 in zip(ts[:-1], ts[1:]):
            piece = Wall(w.at(t0), w.at(t1), w.height)
            piece.a = (r3(piece.a[0]), r3(piece.a[1]))
            piece.b = (r3(piece.b[0]), r3(piece.b[1]))
            out.append(piece)
    return out


def _intersect(p: Wall, q: Wall) -> Optional[Tuple[float, float]]:
    d1, d2 = p.dir, q.dir
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-6:
        return None
    t = ((q.a[0] - p.a[0]) * d2[1] - (q.a[1] - p.a[1]) * d2[0]) / den
    return p.at(t)


def join_corners(walls: List[Wall], reach: float = 0.35) -> None:
    """Make walls meet: an end near another wall's line is brought onto it (a corner or a T)."""
    for w in walls:
        for end in ("a", "b"):
            p = getattr(w, end)
            best = None
            for o in walls:
                if o is w or abs(wrap(2.0 * (o.angle - w.angle))) < math.radians(30.0):
                    continue
                if abs(o.off(p)) > reach:
                    continue
                t = o.along(p)
                if t < -reach or t > o.length + reach:
                    continue
                x = _intersect(w, o)
                if x is None:
                    continue
                dist = math.hypot(x[0] - p[0], x[1] - p[1])
                if dist <= reach and (best is None or dist < best[0]):
                    best = (dist, x, o)
            if best is not None:
                setattr(w, end, best[1])
                o = best[2]
                for oend in ("a", "b"):                        # its end comes to the corner too
                    q = getattr(o, oend)
                    if math.hypot(q[0] - best[1][0], q[1] - best[1][1]) <= reach:
                        setattr(o, oend, best[1])
    for w in walls:
        w.a = (r3(w.a[0]), r3(w.a[1]))
        w.b = (r3(w.b[0]), r3(w.b[1]))
        w.order()


# ---------------------------------------------------------------- rooms --
class Grid:
    """The room-finding grid over the plan, ``CELL`` metres a cell; ``label`` holds each cell's 0
    (free), -1 (wall), -2 (outside) or room number."""
    def __init__(self, x0: float, y0: float, x1: float, y1: float):
        self.x0, self.y0 = x0, y0
        self.nx = int(math.ceil((x1 - x0) / CELL)) + 1
        self.ny = int(math.ceil((y1 - y0) / CELL)) + 1
        self.label = np.zeros((self.ny, self.nx), dtype=np.int32)    # 0 free, -1 wall, -2 outside, k room

    def cell(self, x: float, y: float) -> Tuple[int, int]:
        """The cell (row, column) a plan point falls in, clamped to the grid."""
        return (min(max(int((y - self.y0) / CELL), 0), self.ny - 1), min(max(int((x - self.x0) / CELL), 0), self.nx - 1))

    def centre(self, i: int, j: int) -> Tuple[float, float]:
        """The plan point at the centre of cell (i, j)."""
        return (self.x0 + (j + 0.5) * CELL, self.y0 + (i + 0.5) * CELL)

    def draw(self, a, b, half: float) -> None:
        """Mark every cell within ``half`` of the segment from ``a`` to ``b`` as wall."""
        xs = self.x0 + (np.arange(self.nx) + 0.5) * CELL
        ys = self.y0 + (np.arange(self.ny) + 0.5) * CELL
        j0 = max(int((min(a[0], b[0]) - half - self.x0) / CELL) - 1, 0)
        j1 = min(int((max(a[0], b[0]) + half - self.x0) / CELL) + 2, self.nx)
        i0 = max(int((min(a[1], b[1]) - half - self.y0) / CELL) - 1, 0)
        i1 = min(int((max(a[1], b[1]) + half - self.y0) / CELL) + 2, self.ny)
        X, Y = np.meshgrid(xs[j0:j1], ys[i0:i1])
        ax, ay, bx, by = a[0], a[1], b[0], b[1]
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy or 1e-12
        t = np.clip(((X - ax) * dx + (Y - ay) * dy) / L2, 0.0, 1.0)
        d = np.hypot(X - (ax + t * dx), Y - (ay + t * dy))
        block = self.label[i0:i1, j0:j1]
        block[d <= half] = -1

    def flood(self, i: int, j: int, value: int) -> int:
        """Label the free cells joined to (i, j) (four neighbours) with ``value``; returns how many
        there were, 0 when (i, j) is not free."""
        if self.label[i, j] != 0:
            return 0
        queue = deque([(i, j)])
        self.label[i, j] = value
        count = 0
        while queue:
            a, b = queue.popleft()
            count += 1
            for da, db in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                p, q = a + da, b + db
                if 0 <= p < self.ny and 0 <= q < self.nx and self.label[p, q] == 0:
                    self.label[p, q] = value
                    queue.append((p, q))
        return count


def rects_of(mask: np.ndarray, grid: Grid) -> List[List[float]]:
    """A room's cells as rectangles: runs along each row, stacked while they stay the same."""
    rects = []
    open_: Dict[Tuple[int, int], int] = {}
    for i in range(mask.shape[0] + 1):
        runs = set()
        if i < mask.shape[0]:
            row = mask[i]
            j = 0
            while j < row.size:
                if row[j]:
                    k = j
                    while k < row.size and row[k]:
                        k += 1
                    runs.add((j, k))
                    j = k
                else:
                    j += 1
        for run in list(open_):
            if run not in runs:
                start = open_.pop(run)
                rects.append([grid.x0 + run[0] * CELL, grid.y0 + start * CELL, grid.x0 + run[1] * CELL, grid.y0 + i * CELL])
        for run in runs:
            if run not in open_:
                open_[run] = i
    return [r for r in rects if (r[2] - r[0]) >= 0.2 and (r[3] - r[1]) >= 0.2]


def snap_rects(rects: List[List[float]], walls: List[Wall], reach: float = 0.16) -> List[List[float]]:
    """A room's rectangles with their edges moved onto the walls' lines within ``reach``, and rectangles
    that share a whole side (within about two cells) joined into one."""
    xs = sorted({w.a[0] for w in walls if w.vertical()})
    ys = sorted({w.a[1] for w in walls if w.horizontal()})

    def snap(v: float, lines: List[float]) -> float:
        best = min(lines, key=lambda c: abs(c - v), default=None)
        return best if best is not None and abs(best - v) <= reach else v

    out = []
    for x0, y0, x1, y1 in rects:
        out.append([r3(snap(x0, xs)), r3(snap(y0, ys)), r3(snap(x1, xs)), r3(snap(y1, ys))])
    # Rectangles that share a whole side become one.
    merged = True
    while merged:
        merged = False
        for i in range(len(out)):
            for j in range(len(out)):
                if i == j:
                    continue
                a, b = out[i], out[j]
                # The same two x edges and touching in y (within about two cells), or the same y.
                if abs(a[0] - b[0]) < 1e-6 and abs(a[2] - b[2]) < 1e-6 and abs(a[3] - b[1]) < 0.11:
                    out[i] = [a[0], a[1], a[2], b[3]]
                elif abs(a[1] - b[1]) < 1e-6 and abs(a[3] - b[3]) < 1e-6 and abs(a[2] - b[0]) < 0.11:
                    out[i] = [a[0], a[1], b[2], a[3]]
                else:
                    continue
                del out[j]
                merged = True
                break
            if merged:
                break
    return out


# ------------------------------------------------------------- the import --
class Importer:
    """One import: a scan and its labels to a house (``run``). What it found, assigned (a mirror, a
    desk), could not find and noted along the way go into the house's ``import`` report."""
    def __init__(self, scan: Scan, labels: Dict[str, object], name: str):
        self.scan = scan
        self.labels = labels
        self.name = name
        self.found: List[str] = []
        self.assigned: List[str] = []
        self.missing: List[str] = []
        self.notes: List[str] = []

    # -------------------------------------------------------- steps --
    def run(self) -> Dict[str, object]:
        """Build the house: the walls laid along the axes (the turn that does it is the labels'
        ``rotate_deg``, else the walls' own), merged, joined and split where walls meet; then the rooms,
        the doors and windows, the furniture, the front door, a mirror, the household's things and the
        waypoints. Returns the house file's contents. Exits when the scan has no walls to build from."""
        outlines, notes = apply_labels(self.scan, self.labels)
        self.notes += notes
        raw_walls = self._raw_walls(outlines)
        if len(raw_walls) < 3:
            raise SystemExit("this scan has no walls to build a house from: a RoomPlan scan (USDZ or JSON), or a "
                             "mesh with a labels file that draws the rooms (docs/houses.md)")
        angle = float(self.labels.get("rotate_deg", math.degrees(dominant_angle(raw_walls))))
        turn = math.radians(angle)
        probe = Frame(turn, (0.0, 0.0))
        pts = [probe.point(*p) for seg in raw_walls for p in seg]
        offset = (-min(p[0] for p in pts), -min(p[1] for p in pts))
        self.frame = Frame(turn, offset)
        walls = [Wall(self.frame.point(*a), self.frame.point(*b), h) for (a, b), h in zip(raw_walls, self.heights)]
        straighten(walls)
        walls = merge_walls(walls)
        join_corners(walls)
        walls = split_at_junctions(walls)
        self.walls = [w for w in walls if w.length > 0.15]
        self.wall_height = float(np.median([w.height for w in self.walls])) if self.walls else 2.5
        self.wall_height = min(max(self.wall_height, 2.1), 4.0)
        self._rooms(outlines)
        self._openings()
        self._styles()
        self._furniture()
        self._front_door()
        self._mirror()
        self._things()
        self._waypoints()
        return self._house()

    def _raw_walls(self, outlines) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
        """The scan's walls as plan segments (from each one's centre, heading and width), and the edges
        of the rooms the labels draw for a mesh scan. Keeps each one's height (a scanned wall's own when
        above 1 m, else 2.5 m or the labels' ``wall_height``) and the outlines."""
        segs, heights = [], []
        for w in self.scan.of("wall"):
            cx, cy, _ = w.centre
            half = w.size[0] * 0.5
            dx, dy = math.cos(w.yaw) * half, math.sin(w.yaw) * half
            segs.append(((cx - dx, cy - dy), (cx + dx, cy + dy)))
            heights.append(w.size[1] if w.size[1] > 1.0 else 2.5)
        for room in outlines:                       # a mesh scan's rooms, drawn in its labels
            poly = room["polygon"]
            for k in range(len(poly)):
                segs.append((poly[k], poly[(k + 1) % len(poly)]))
                heights.append(float(self.labels.get("wall_height", 2.5)))
        self.heights = heights
        self.outlines = outlines
        return segs

    def _rooms(self, outlines) -> None:
        """Find the rooms: the walls drawn on the grid, the outside flooded from a corner, and each
        enclosed space left a room (those under ``ROOM_MIN_AREA`` are scan gaps, made wall), cut into
        rectangles. Each is named by the labels, else by the scan's own room labels, else by what stands
        in it (a bed: a bedroom), else ``hall`` for a long narrow space and ``room`` for any other; a
        second room of one name is numbered."""
        xs = [p for w in self.walls for p in (w.a[0], w.b[0])]
        ys = [p for w in self.walls for p in (w.a[1], w.b[1])]
        grid = Grid(min(xs) - 1.0, min(ys) - 1.0, max(xs) + 1.0, max(ys) + 1.0)
        for w in self.walls:
            grid.draw(w.a, w.b, WALL_HALF)
        grid.flood(0, 0, -2)
        rooms = []
        k = 1
        for i in range(grid.ny):
            for j in range(grid.nx):
                if grid.label[i, j] == 0:
                    count = grid.flood(i, j, k)
                    if count * CELL * CELL < ROOM_MIN_AREA:
                        grid.label[grid.label == k] = -1
                    else:
                        rooms.append(k)
                    k += 1
        self.grid = grid
        self.room_ids = rooms
        self.rects = {r: snap_rects(rects_of(grid.label == r, grid), self.walls) for r in rooms}
        # Names: labels, then the scan's own room labels, then what is in it.
        names: Dict[int, str] = {}
        for item in self.labels.get("rooms", []):
            point = item.get("at")
            if point is None:
                poly = _poly_of(item, self.scan)
                if poly:
                    point = (sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly))
            if point is not None and item.get("name"):
                rid = self._room_at(*self.frame.point(float(point[0]), float(point[1])))
                if rid:
                    names[rid] = str(item["name"])
        for label, point in self.scan.sections:
            rid = self._room_at(*self.frame.point(*point))
            if rid and rid not in names:
                names[rid] = label
        votes: Dict[int, Dict[str, int]] = {}
        for el in self.scan.of("object"):
            kind = KINDS.get(el.category, (el.category, el.category))[0]
            room_kind = ROOM_OF.get(kind)
            if room_kind:
                rid = self._room_at(*self.frame.point(el.centre[0], el.centre[1]))
                if rid:
                    votes.setdefault(rid, {}).setdefault(room_kind, 0)
                    votes[rid][room_kind] += 1
        for rid in rooms:
            if rid in names:
                continue
            if rid in votes:
                order = ["bathroom", "bedroom", "living room", "kitchen", "laundry"]
                names[rid] = max(votes[rid], key=lambda n: (votes[rid][n], -order.index(n) if n in order else -9))
                continue
            x0, y0, x1, y1 = self._bbox(rid)
            w, d = x1 - x0, y1 - y0
            names[rid] = "hall" if min(w, d) < 2.2 and max(w, d) > 2.5 * min(w, d) else "room"
        counts: Dict[str, int] = {}
        self.room_name: Dict[int, str] = {}
        for rid in sorted(rooms, key=lambda r: -self._area(r)):
            base = names[rid]
            counts[base] = counts.get(base, 0) + 1
            self.room_name[rid] = base if counts[base] == 1 else f"{base} {counts[base]}"
        self.notes.append("rooms: " + ", ".join(f"{self.room_name[r]} ({self._area(r):.1f} m²)" for r in rooms))

    def _room_at(self, x: float, y: float) -> int:
        i, j = self.grid.cell(x, y)
        v = int(self.grid.label[i, j])
        if v > 0:
            return v
        for rid in self.room_ids:                   # on a wall: the room whose rectangle holds it
            for r in self.rects.get(rid, []):
                if r[0] <= x <= r[2] and r[1] <= y <= r[3]:
                    return rid
        return 0

    def room_name_at(self, x: float, y: float) -> str:
        """The name of the room a plan point is in (empty outside every room)."""
        rid = self._room_at(x, y)
        return self.room_name.get(rid, "")

    def _area(self, rid: int) -> float:
        return float((self.grid.label == rid).sum()) * CELL * CELL

    def _bbox(self, rid: int) -> Tuple[float, float, float, float]:
        rects = self.rects[rid]
        return (min(r[0] for r in rects), min(r[1] for r in rects), max(r[2] for r in rects), max(r[3] for r in rects))

    def _openings(self) -> None:
        """Put each scanned door, window and opening into the wall it lies in (within 0.4 m of it and 30
        degrees of its direction) as a gap; one on no wall is left out with a note, and of two
        overlapping gaps the wider is kept. Sets the door height and the windows' sill and top from the
        scan's medians, within the wall's height."""
        self.doors: Dict[str, Dict[str, object]] = {}
        self.windows: List[Dict[str, object]] = []
        heights = {"door": [], "window_lo": [], "window_hi": []}
        for el in self.scan.of("door") + self.scan.of("window") + self.scan.of("opening"):
            c = self.frame.point(el.centre[0], el.centre[1])
            yaw = self.frame.heading(el.yaw)
            best = None
            for w in self.walls:
                if yaw is not None and abs(wrap(2.0 * (w.angle - yaw))) > math.radians(30.0):
                    continue
                t = w.along(c)
                if t < -0.1 or t > w.length + 0.1:
                    continue
                dist = abs(w.off(c))
                if dist < 0.4 and (best is None or dist < best[0]):
                    best = (dist, w, t)
            if best is None:
                self.notes.append(f"a {el.kind} at ({c[0]:.2f}, {c[1]:.2f}) is on no wall; left out")
                continue
            _, w, t = best
            half = max(el.size[0], 0.5) * 0.5
            t0, t1 = max(t - half, 0.05), min(t + half, w.length - 0.05)
            if t1 - t0 < 0.4:
                continue
            kind = {"door": "door", "window": "window", "opening": "arch"}[el.kind]
            w.gaps.append([r3(t0), r3(t1), kind, "", el])
            if el.kind == "door":
                heights["door"].append(el.size[1])
            elif el.kind == "window":
                heights["window_lo"].append(el.centre[2] - el.size[1] * 0.5)
                heights["window_hi"].append(el.centre[2] + el.size[1] * 0.5)
        for w in self.walls:                        # overlapping gaps: the wider wins
            w.gaps.sort(key=lambda g: g[0])
            kept = []
            for g in w.gaps:
                if kept and g[0] < kept[-1][1] + 0.05:
                    if g[1] - g[0] > kept[-1][1] - kept[-1][0]:
                        kept[-1] = g
                    continue
                kept.append(g)
            w.gaps = kept
        H = self.wall_height
        self.door_height = min(float(np.median(heights["door"])) if heights["door"] else 2.05, H - 0.1)
        self.window_sill = max(float(np.median(heights["window_lo"])) if heights["window_lo"] else 0.9, 0.2)
        self.window_top = min(float(np.median(heights["window_hi"])) if heights["window_hi"] else 2.1, H - 0.1)

    def _side_rooms(self, w: Wall, t: float) -> Tuple[str, str]:
        p = w.at(t)
        d = w.dir
        n = (-d[1], d[0])
        left = self.room_name_at(p[0] + n[0] * 0.3, p[1] + n[1] * 0.3)
        right = self.room_name_at(p[0] - n[0] * 0.3, p[1] - n[1] * 0.3)
        return left, right

    def _styles(self) -> None:
        """Mark each wall ``exterior`` when either side of it, near its ends or its middle, is outside
        every room, else ``interior``; and name each gap by the room it serves and its kind
        (``kitchen_door``, ``bedroom_window_2``), keeping the rooms on its two sides in it."""
        names: Dict[str, int] = {}
        for w in self.walls:
            outside = False
            for f in (0.15, 0.5, 0.85):
                left, right = self._side_rooms(w, w.length * f)
                if not left or not right:
                    outside = True
            w.style = "exterior" if outside else "interior"
            for g in w.gaps:
                left, right = self._side_rooms(w, (g[0] + g[1]) * 0.5)
                g.append((left, right))
                room = [r for r in (left, right) if r]
                inner = sorted(room, key=lambda r: (r.startswith("hall"), r))
                base = (inner[0] if inner else "outside").replace(" ", "_") + "_" + g[2].replace("arch", "opening")
                names[base] = names.get(base, 0) + 1
                g[3] = base if names[base] == 1 else f"{base}_{names[base]}"

    # ------------------------------------------------------ furniture --
    def _furniture(self) -> None:
        """The scanned objects as the house's furniture: each one's box in the plan (pulled back inside
        its room), its kind (a low kitchen cabinet is a counter, another storage unit of shelf height a
        shelf, the first table outside a kitchen or dining room once there is one a desk), a unique id,
        and which way it faces; then the piece itself (``_piece``)."""
        self.furniture: List[Dict[str, object]] = []
        taken: Dict[str, int] = {}
        objects = []
        for el in self.scan.of("object"):
            kind, first_id = KINDS.get(el.category, (el.category, el.category))
            centre = self.frame.point(el.centre[0], el.centre[1])
            if getattr(el, "points", None) is not None:
                pts = np.array([self.frame.point(x, y) for x, y in el.points])
                x0, y0 = pts.min(axis=0)
                x1, y1 = pts.max(axis=0)
                height = el.size[1]
            else:
                yaw = self.frame.heading(el.yaw) or 0.0
                c, s = abs(math.cos(yaw)), abs(math.sin(yaw))
                ex = 0.5 * (el.size[0] * c + el.size[2] * s)
                ey = 0.5 * (el.size[0] * s + el.size[2] * c)
                x0, y0, x1, y1 = centre[0] - ex, centre[1] - ey, centre[0] + ex, centre[1] + ey
                height = el.size[1]
            room = self.room_name_at(*centre)
            # A low storage unit in a kitchen is its counter; one in a living room or study, a shelf.
            if kind == "storage" and room.startswith("kitchen") and 0.7 <= height <= 1.1:
                kind, first_id = "counter", "counter"
            elif kind == "storage" and 0.5 <= height <= 1.7 and not room.startswith(("kitchen", "bath")):
                kind, first_id = "shelf", "shelf"
            elif kind == "sink" and room.startswith("bath"):
                first_id = "basin"
            objects.append([kind, first_id, self._inside([x0, y0, x1, y1], room), height, el, room])
        # The first table in a kitchen or dining room is "the table", whatever order they came in;
        # a table elsewhere, once there is one, is a desk.
        objects.sort(key=lambda o: (o[0] != "table" or not o[5].startswith(("kitchen", "dining")),
                                    o[0] != "bed" or not o[5].startswith("bedroom")))
        self._all_boxes = [(None, o[2]) for o in objects]
        placed = []
        for kind, first_id, box, height, el, room in objects:
            if kind == "table" and "table" in taken and not room.startswith(("kitchen", "dining")) and "desk" not in taken:
                kind, first_id = "desk", "desk"
            fid = str(el.ident) if el.name == "label" and el.ident else first_id
            if fid in taken:
                taken[fid] += 1
                fid = f"{first_id}_{taken[fid]}"
            else:
                taken[fid] = 1
            placed.append((fid, kind, box, height, el, room))
        self._all_boxes = [(o[0], o[2]) for o in placed]
        for fid, kind, box, height, el, room in placed:
            facing = self._facing(box, self.frame.heading(el.front), kind)
            self.furniture.append(self._piece(fid, kind, box, height, facing, room, el))
        for f in self.furniture:
            self.found.append(f"{f['id']} ({f['kind']}, {f['room']})")

    def _inside(self, box, room: str):
        """Pulled back inside its room if the scan put it a little into a wall."""
        rid = next((r for r, n in self.room_name.items() if n == room), 0)
        if not rid:
            return [r3(v) for v in box]
        x0, y0, x1, y1 = self._bbox(rid)
        out = list(box)
        for k, (lo, hi) in enumerate(((x0, x1), (y0, y1))):
            a = out[k]
            if a < lo + 0.02 and a > lo - 0.25:
                shift = lo + 0.02 - a
                out[k] += shift
                out[k + 2] = min(out[k + 2] + shift, hi - 0.02)
            if out[k + 2] > hi - 0.02 and out[k + 2] < hi + 0.25:
                shift = out[k + 2] - (hi - 0.02)
                out[k + 2] -= shift
                out[k] = max(out[k] - shift, lo + 0.02)
        return [r3(v) for v in out]

    def _facing(self, box, front: Optional[float], kind: str = "") -> float:
        """Where it faces: away from the wall it stands against (a bed: the wall at its
        head; anything else: the wall along its back), else the scan's own front."""
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        long_x = (x1 - x0) >= (y1 - y0)
        best = None
        for w in self.walls:
            if w.horizontal() and min(w.a[0], w.b[0]) < x1 - 0.05 and x0 + 0.05 < max(w.a[0], w.b[0]):
                Y = w.a[1]
                along_long = long_x                        # a wall along x touches its x-long side
                for gap, heading in ((abs(y0 - Y), math.pi / 2.0) if Y <= cy else (9.0, 0.0),
                                     (abs(y1 - Y), -math.pi / 2.0) if Y >= cy else (9.0, 0.0)):
                    prefer = along_long != (kind == "bed")
                    score = gap - (0.15 if prefer else 0.0)
                    if gap < 0.45 and (best is None or score < best[0]):
                        best = (score, heading)
            elif w.vertical() and min(w.a[1], w.b[1]) < y1 - 0.05 and y0 + 0.05 < max(w.a[1], w.b[1]):
                X = w.a[0]
                along_long = not long_x
                for gap, heading in ((abs(x0 - X), 0.0) if X <= cx else (9.0, 0.0),
                                     (abs(x1 - X), math.pi) if X >= cx else (9.0, 0.0)):
                    prefer = along_long != (kind == "bed")
                    score = gap - (0.15 if prefer else 0.0)
                    if gap < 0.45 and (best is None or score < best[0]):
                        best = (score, heading)
        if best is not None:
            return best[1]
        if front is not None:
            return wrap(round(front / (math.pi / 2.0)) * (math.pi / 2.0))
        return -math.pi / 2.0

    def _piece(self, fid: str, kind: str, box, height: float, facing: float, room: str, el: Element) -> Dict[str, object]:
        """One piece of furniture as the house file has it: its box and colour, the surface things stand
        on, and what can be done at it: a sink to drink at, a stove, a fire to light, a fridge that
        opens, a television's screen, a sofa's seat and back (and two seats on a long one), a bed's head
        and the side to sit on, a chair's seat, a bath to lie in; and where to stand to use it
        (``approach``; a note when there is no free place)."""
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        fx, fy = round(math.cos(facing), 6), round(math.sin(facing), 6)
        top = r3(max(height, 0.2))
        f: Dict[str, object] = {"id": fid, "kind": kind, "boxes": [[x0, y0, x1, y1, top]],
                                "color": list(COLORS.get(kind, (0.5, 0.45, 0.4))), "model": MODELS.get(kind, ""),
                                "facing": r3(facing), "room": room, "scan": {"category": el.category, "id": el.ident}}
        if kind in ("table", "desk", "counter", "shelf", "storage", "bedside table", "dishwasher", "washer", "stove",
                    "oven", "sink", "bench", "dresser"):
            f["surface"] = top
        if kind == "sink":
            f["drink"] = True
            f["material"] = "countertop"
        if kind in ("stove", "oven"):
            f["stove"] = True
        if kind == "fire":
            f["fire"] = True
            f["lit"] = False
        if kind == "fridge":                              # its door opens: things go in it
            f["opens"] = True
            f["open"] = False
        if kind == "television":
            f["screen"] = [fx, fy]
            f["boxes"] = [[x0, y0, x1, y1, max(top, 1.0)]]
        if kind == "sofa":
            # A seat in front, a back behind it (as the designed house draws its sofa).
            depth = (y1 - y0) if abs(fy) > 0.5 else (x1 - x0)
            back = min(0.3, depth * 0.35)
            seat_h = r3(min(0.45, top * 0.55))
            if fy < -0.5:                                 # facing south: its back to the north
                split = y1 - back
                seat, rest = [x0, y0, x1, split], [x0, split, x1, y1]
            elif fy > 0.5:
                split = y0 + back
                seat, rest = [x0, split, x1, y1], [x0, y0, x1, split]
            elif fx < 0:                                  # facing west: its back to the east
                split = x1 - back
                seat, rest = [x0, y0, split, y1], [split, y0, x1, y1]
            else:
                split = x0 + back
                seat, rest = [split, y0, x1, y1], [x0, y0, split, y1]
            seat = [r3(v) for v in seat]
            rest = [r3(v) for v in rest]
            f["boxes"] = [seat + [seat_h], rest + [top]]
            sx, sy = (seat[0] + seat[2]) * 0.5, (seat[1] + seat[3]) * 0.5
            f["surface"] = seat_h
            f["seat"] = [r3(sx), r3(sy), seat_h, r3(facing)]
            f["bed"] = [r3(sx), r3(sy), seat_h, r3(wrap(facing + math.pi / 2.0))]
            length = (x1 - x0) if abs(fy) > 0.5 else (y1 - y0)
            if length > 1.4:
                off = length * 0.5 - 0.35
                ax, ay = (1.0, 0.0) if abs(fy) > 0.5 else (0.0, 1.0)
                f["seats"] = [[r3(sx + ax * off), r3(sy + ay * off), seat_h, r3(facing)],
                              [r3(sx - ax * off), r3(sy - ay * off), seat_h, r3(facing)]]
        if kind == "bed":
            f["surface"] = top
            head = wrap(facing + math.pi)               # its head against the wall it faces away from
            f["bed"] = [r3(cx), r3(cy), top, r3(head)]
            side = self._open_side(box, facing, sideways=True)
            reach = 0.5 * abs((x1 - x0) * math.cos(side)) + 0.5 * abs((y1 - y0) * math.sin(side))
            f["seat"] = [r3(cx + (reach - 0.2) * math.cos(side)), r3(cy + (reach - 0.2) * math.sin(side)), top,
                         r3(side)]
        if kind in ("chair", "toilet", "bench"):
            seat_h = r3(min(top, 0.46))
            f["seat"] = [r3(cx), r3(cy), seat_h, r3(facing)]
            f["surface"] = seat_h if kind == "bench" else f.get("surface")
            if f["surface"] is None:
                del f["surface"]
        if kind == "bathtub":
            f["bed"] = [r3(cx), r3(cy), r3(max(top - 0.35, 0.15)), r3(facing + math.pi / 2.0)]
        approach = self._approach(box, facing, fid)
        if approach is not None:
            f["approach"] = approach
        else:
            self.notes.append(f"{fid}: no free place to stand at it")
        return f

    def _open_side(self, box, facing: float, sideways: bool = False) -> float:
        """The side of a piece with the most room in front of it (its long sides for a bed)."""
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        options = [wrap(facing + math.pi / 2.0), wrap(facing - math.pi / 2.0)] if sideways else [facing]
        best = options[0]
        best_room = -1.0
        for h in options:
            reach = 0.5 * abs((x1 - x0) * math.cos(h)) + 0.5 * abs((y1 - y0) * math.sin(h))
            room = 0.0
            for step in (0.3, 0.6, 0.9):
                px, py = cx + math.cos(h) * (reach + step), cy + math.sin(h) * (reach + step)
                if self._free(px, py, 0.2):
                    room += 1.0
            if room > best_room:
                best, best_room = h, room
        return best

    def _free(self, x: float, y: float, clearance: float, ignore: str = "") -> bool:
        """Whether a plan point is free: inside a room, with no wall cell within ``clearance`` of it,
        and ``clearance`` clear of every piece's box (all but ``ignore``'s)."""
        if not self.room_name_at(x, y):
            return False
        i, j = self.grid.cell(x, y)
        k = max(int(clearance / CELL), 1)
        block = self.grid.label[max(i - k, 0): i + k + 1, max(j - k, 0): j + k + 1]
        if (block == -1).any():
            return False
        for fid, b in getattr(self, "_all_boxes", []):
            if fid is not None and fid == ignore:
                continue
            if b[0] - clearance < x < b[2] + clearance and b[1] - clearance < y < b[3] + clearance:
                return False
        return True

    def _approach(self, box, facing: float, fid: str) -> Optional[List[float]]:
        x0, y0, x1, y1 = box
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        for turn in (0.0, math.pi / 2.0, -math.pi / 2.0, math.pi):
            h = wrap(facing + turn)
            reach = 0.5 * abs((x1 - x0) * math.cos(h)) + 0.5 * abs((y1 - y0) * math.sin(h))
            for step in (0.5, 0.65, 0.8):
                px, py = cx + math.cos(h) * (reach + step), cy + math.sin(h) * (reach + step)
                if self._free(px, py, 0.25, ignore=fid) and self._clear_of_box(px, py, box, 0.3):
                    return [r3(px), r3(py)]
        return None

    @staticmethod
    def _clear_of_box(x, y, box, gap) -> bool:
        return not (box[0] - gap < x < box[2] + gap and box[1] - gap < y < box[3] + gap)

    # --------------------------------------------------- doors and the outside --
    def _front_door(self) -> None:
        """The door to the outside nearest the labels' ``front_door`` (else the first found) becomes the
        front door; with no door to the outside, that is noted as missing."""
        exterior = []
        for w in self.walls:
            for g in w.gaps:
                if g[2] == "door" and (not g[5][0] or not g[5][1]):
                    exterior.append((w, g))
        wanted = self.labels.get("front_door")
        if wanted is not None and exterior:
            target = self.frame.point(float(wanted[0]), float(wanted[1]))
            exterior.sort(key=lambda wg: math.dist(wg[0].at((wg[1][0] + wg[1][1]) * 0.5), target))
        self.front = None
        if exterior:
            w, g = exterior[0]
            g[3] = "front_door"
            self.front = (w, g)
            self.found.append("front door (to the outside)")
        else:
            self.missing.append("a door to the outside: people come and go by the gate the tool put outside the "
                                "longest outside wall (label your front door in labels.json: \"front_door\": [x, y])")

    def _mirror(self) -> None:
        """Hang the mirror the mirror test needs: where the labels say, else on the longest free stretch
        of wall (at least 1.5 m, with room to stand before it) in a hall, else a bedroom, else a
        bathroom, else any room. Noted as assigned (RoomPlan does not see mirrors), or as missing when
        no wall has room for one."""
        spec = self.labels.get("mirror")
        self.mirrors: List[Dict[str, object]] = []
        if spec is not None:
            p = self.frame.point(float(spec["at"][0]), float(spec["at"][1]))
            w = min(self.walls, key=lambda w: abs(w.off(p)) if -0.1 <= w.along(p) <= w.length + 0.1 else 1e9)
            t = w.along(p)
            half = float(spec.get("width", 1.0)) * 0.5
            self._hang(w, max(t - half, 0.05), min(t + half, w.length - 0.05), p,
                       float(spec.get("bottom", 0.2)), float(spec.get("top", 2.0)))
            self.found.append("mirror (from labels)")
            return
        # None in the scan: the longest free stretch of wall in a hall, a bedroom or a bathroom.
        best = None
        for w in self.walls:
            for t0, t1 in self._free_stretches(w):
                if t1 - t0 < 1.5:
                    continue
                mid = (t0 + t1) * 0.5
                for side in (1.0, -1.0):
                    d = w.dir
                    n = (-d[1] * side, d[0] * side)
                    q = w.at(mid)
                    q = (q[0] + n[0] * 0.4, q[1] + n[1] * 0.4)
                    room = self.room_name_at(*q)
                    if not room:
                        continue
                    stand = (q[0] + n[0] * 0.8, q[1] + n[1] * 0.8)
                    if not self._free(*stand, 0.3):
                        continue
                    rank = 0 if room.startswith("hall") else 1 if room.startswith("bedroom") else \
                        2 if room.startswith("bath") else 3
                    key = (rank, -(t1 - t0))
                    if best is None or key < best[0]:
                        best = (key, w, mid, q, room)
        if best is None:
            self.missing.append("a mirror, and no free stretch of wall to hang one on (the mirror test needs one; "
                                "say where yours hangs in labels.json: \"mirror\": {\"at\": [x, y], \"width\": 1.0})")
            return
        _, w, mid, q, room = best
        self._hang(w, mid - 0.7, mid + 0.7, q, 0.2, 2.0)
        m = self.mirrors[0]
        self.assigned.append(f"a mirror on the {room}'s wall at ({(m['a'][0] + m['b'][0]) / 2:.2f}, "
                             f"{(m['a'][1] + m['b'][1]) / 2:.2f}): not in the scan (RoomPlan does not see mirrors); "
                             f"hang a real one there, or say where yours is in labels.json")

    def _free_stretches(self, w: Wall) -> List[Tuple[float, float]]:
        """The stretches of a wall (metres along it from ``a``) a mirror could hang on: 0.3 m clear of
        its ends, its gaps and any wall that meets it, with no furniture within 0.5 m."""
        cuts = [(g[0] - 0.3, g[1] + 0.3) for g in w.gaps]
        for o in self.walls:                       # where another wall meets it
            if o is w:
                continue
            for end in (o.a, o.b):
                if abs(w.off(end)) < 0.05 and -0.05 <= w.along(end) <= w.length + 0.05:
                    t = w.along(end)
                    cuts.append((t - 0.3, t + 0.3))
        cuts.sort()
        out, cursor = [], 0.3
        for a, b in cuts:
            if a > cursor:
                out.append((cursor, a))
            cursor = max(cursor, b)
        if w.length - 0.3 > cursor:
            out.append((cursor, w.length - 0.3))
        free = []
        for t0, t1 in out:                          # no furniture against it
            blocked = []
            for f in self.furniture:
                for b in f["boxes"]:
                    for t in np.arange(t0, t1, 0.1):
                        p = w.at(t)
                        if b[0] - 0.5 < p[0] < b[2] + 0.5 and b[1] - 0.5 < p[1] < b[3] + 0.5:
                            blocked.append(t)
            if not blocked:
                free.append((t0, t1))
            else:
                ts = sorted(set(round(t, 2) for t in blocked))
                lo = t0
                for t in ts:
                    if t - lo > 0.1:
                        free.append((lo, t - 0.1))
                    lo = t + 0.1
                if t1 - lo > 0.1:
                    free.append((lo, t1))
        return free

    def _hang(self, w: Wall, t0: float, t1: float, inside, z0: float, z1: float) -> None:
        d = w.dir
        n = (-d[1], d[0])
        rel = (inside[0] - w.a[0]) * n[0] + (inside[1] - w.a[1]) * n[1]
        front = n if rel > 0 else (-n[0], -n[1])
        a, b = w.at(t0), w.at(t1)
        self.mirrors.append({"id": "mirror", "a": [r3(a[0]), r3(a[1])], "b": [r3(b[0]), r3(b[1])], "z0": z0, "z1": z1,
                             "front": [round(front[0], 4), round(front[1], 4)], "covered": False})
        mid = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5)
        self.mirror_stand = [r3(mid[0] + front[0] * 1.2), r3(mid[1] + front[1] * 1.2),
                             r3(math.atan2(-front[1], -front[0]))]

    # ------------------------------------------------------- small things --
    def _things(self) -> None:
        """Put the household's small things (``HOUSEHOLD_THINGS``) into this home: each on the first piece its
        ``THING_HOMES`` entry names that has room on its surface, else on the floor of a room named
        there (or of the largest room); the buttons go in the box. Every stand-in is noted."""
        designed = json.loads(HOUSEHOLD_THINGS.read_text())
        by_id = {f["id"]: f for f in self.furniture}
        self.things: List[Dict[str, object]] = []
        used: Dict[str, List[Tuple[float, float]]] = {}
        for spec in designed.get("things", []):
            thing = dict(spec)
            if thing["id"] == "buttons":
                continue
            ids, rooms = THING_HOMES.get(thing["id"], ([], ["living room"]))
            placed = False
            for fid in ids:
                f = by_id.get(fid)
                if f is None or f.get("surface") is None:
                    continue
                spot = self._spot_on(f, used.setdefault(fid, []), float(thing.get("size", 0.1)))
                if spot is None:
                    continue
                thing["on"], thing["at"], thing["home"] = fid, spot, fid
                placed = True
                if fid != ids[0]:
                    self.notes.append(f"the {thing['id']} is on the {f['kind']} ({fid}): no {ids[0]} in this home")
                break
            if not placed:
                room = next((r for r in rooms if self._room_named(r)), None) or self._largest_room()
                spot = self._floor_spot(room)
                thing["on"], thing["at"] = "floor", spot
                thing["home"] = "floor" if thing["id"] != "ball" else "basket"
                if ids:
                    self.notes.append(f"the {thing['id']} is on the floor of the {room}: none of {ids} here")
            self.things.append(thing)
            if thing["id"] == "box":
                buttons = next(t for t in designed["things"] if t["id"] == "buttons")
                inner = dict(buttons)
                inner["on"], inner["at"], inner["home"] = "box", list(thing["at"]), "box"
                self.things.append(inner)
        self.notes.append("the household's things: " + ", ".join(f"{t['id']} on {t['on']}" for t in self.things))

    def _spot_on(self, f, used, size) -> Optional[List[float]]:
        """A free spot for a thing on a piece's top surface, 0.12 m in from its edges and 0.2 m from the
        things already there (the first in the middle, the next as far from them as it can be), added to
        ``used``; None when there is no room."""
        box = max(f["boxes"], key=lambda b: (b[4] == f.get("surface", b[4]), (b[2] - b[0]) * (b[3] - b[1])))
        x0, y0, x1, y1 = box[0] + 0.12, box[1] + 0.12, box[2] - 0.12, box[3] - 0.12
        if x1 < x0:
            x0 = x1 = (box[0] + box[2]) * 0.5
        if y1 < y0:
            y0 = y1 = (box[1] + box[3]) * 0.5
        best = None
        middle = ((x0 + x1) * 0.5, (y0 + y1) * 0.5)
        for fx in np.linspace(0.0, 1.0, 7):
            for fy in np.linspace(0.0, 1.0, 5):
                p = (x0 + (x1 - x0) * fx, y0 + (y1 - y0) * fy)
                gap = min((math.dist(p, q) for q in used), default=9.0)
                if gap < 0.2:
                    continue
                key = (-math.dist(p, middle),) if not used else (gap,)   # the first in the middle, then apart
                if best is None or key > best[0]:
                    best = (key, p)
        if best is None:
            return None
        used.append(best[1])
        return [r3(best[1][0]), r3(best[1][1])]

    def _room_named(self, name: str) -> Optional[int]:
        return next((r for r, n in self.room_name.items() if n == name), None)

    def _largest_room(self) -> str:
        return self.room_name[max(self.room_ids, key=self._area)]

    def _floor_spot(self, room: str) -> List[float]:
        """A spot for a thing on a room's floor: free, 0.8 m from the other things on the floor and 1 m
        from a doorway, and as near a wall as it can be (out of the way); the middle of the room when
        there is none."""
        rid = self._room_named(room)
        taken = [tuple(t["at"]) for t in getattr(self, "things", []) if t.get("on") == "floor"]
        cand = []
        for rect in self.rects.get(rid, []):
            for fx in np.linspace(0.15, 0.85, 8):
                for fy in np.linspace(0.15, 0.85, 8):
                    p = (rect[0] + (rect[2] - rect[0]) * fx, rect[1] + (rect[3] - rect[1]) * fy)
                    if self._free(p[0], p[1], 0.4) and all(math.dist(p, q) > 0.8 for q in taken) and \
                            not self._near_door(p, 1.0):
                        cand.append(p)
        if not cand:
            x0, y0, x1, y1 = self._bbox(rid)
            return [r3((x0 + x1) * 0.5), r3((y0 + y1) * 0.5)]
        # Near a wall, out of the way.
        x0, y0, x1, y1 = self._bbox(rid)
        p = min(cand, key=lambda q: min(q[0] - x0, x1 - q[0], q[1] - y0, y1 - q[1]))
        return [r3(p[0]), r3(p[1])]

    def _near_door(self, p, reach: float) -> bool:
        for w in self.walls:
            for g in w.gaps:
                if g[2] in ("door", "arch") and math.dist(p, w.at((g[0] + g[1]) * 0.5)) < reach:
                    return True
        return False

    # ------------------------------------------------------------ paths --
    def _waypoint_in(self, rid: int, near=None) -> Tuple[float, float]:
        """The free place in a room (0.45 m clear) nearest ``near`` (default the middle of its bounds),
        for its waypoint; that point itself when there is none. Large rooms are sampled."""
        best, best_key = None, None
        x0, y0, x1, y1 = self._bbox(rid)
        target = near or ((x0 + x1) * 0.5, (y0 + y1) * 0.5)
        mask = self.grid.label == rid
        idx = np.argwhere(mask)
        step = max(len(idx) // 1500, 1)
        for i, j in idx[::step]:
            p = self.grid.centre(int(i), int(j))
            if not self._free(p[0], p[1], 0.45):
                continue
            key = math.dist(p, target)
            if best is None or key < best_key:
                best, best_key = p, key
        if best is None:
            best = target
        return (r3(best[0]), r3(best[1]))

    def _waypoints(self) -> None:
        """The waypoint graph: one in each room, one in each doorway with one on each side of it (joined
        to the room's own, around furniture: ``_route``), and outside the porch, the garden, the gate
        and the way away, before the front door (or the longest outside wall). Also the garden zone, and
        the rooms the household's routines name mapped to this home's (``FALLBACK_ROOM``)."""
        wp: Dict[str, Tuple[float, float]] = {}
        edges: List[Tuple[str, str]] = []
        zone_wp: Dict[str, List[str]] = {}
        for rid in sorted(self.room_ids, key=lambda r: -self._area(r)):
            name = self.room_name[rid]
            key = SHORT.get(name, name.replace(" ", "_"))
            wp[key] = self._waypoint_in(rid)
            zone_wp[name] = [key]
        for w in self.walls:
            for g in w.gaps:
                if g[2] not in ("door", "arch"):
                    continue
                gid = g[3]
                mid = w.at((g[0] + g[1]) * 0.5)
                wp[gid] = (r3(mid[0]), r3(mid[1]))
                d = w.dir
                n = (-d[1], d[0])
                for side, room in ((1.0, g[5][0]), (-1.0, g[5][1])):
                    if not room:
                        continue
                    inside = (r3(mid[0] + n[0] * side * 0.6), r3(mid[1] + n[1] * side * 0.6))
                    side_name = f"{gid}_{room.replace(' ', '_')}"
                    wp[side_name] = inside
                    zone_wp.setdefault(room, []).append(side_name)
                    edges.append((gid, side_name))
                    room_key = zone_wp[room][0]
                    edges.extend(self._route(room_key, side_name, wp, room))
        # Outside: the porch and a garden before the front door, the gate and away beyond it.
        self.zones_out: List[Dict[str, object]] = []
        hx0 = min(min(w.a[0], w.b[0]) for w in self.walls)
        hy0 = min(min(w.a[1], w.b[1]) for w in self.walls)
        hx1 = max(max(w.a[0], w.b[0]) for w in self.walls)
        hy1 = max(max(w.a[1], w.b[1]) for w in self.walls)
        if self.front is not None:
            w, g = self.front
            mid = w.at((g[0] + g[1]) * 0.5)
            d = w.dir
            n = (-d[1], d[0])
            out_sign = 1.0 if not g[5][0] else -1.0
            out = (n[0] * out_sign, n[1] * out_sign)
        else:
            # No door out: the gate is outside the middle of the longest outside wall.
            w = max((w for w in self.walls if w.style == "exterior"), key=lambda w: w.length)
            mid = w.at(w.length * 0.5)
            d = w.dir
            n = (-d[1], d[0])
            out = n if not self.room_name_at(mid[0] + n[0] * 0.3, mid[1] + n[1] * 0.3) else (-n[0], -n[1])
        along = (out[1], -out[0])

        def outside(k: float, s: float = 0.0) -> Tuple[float, float]:
            return (r3(mid[0] + out[0] * k + along[0] * s), r3(mid[1] + out[1] * k + along[1] * s))

        wp["porch"] = outside(1.0)
        wp["garden_w"] = outside(1.8, 2.5)
        wp["garden_e"] = outside(1.8, -2.5)
        wp["garden_s"] = outside(4.0)
        wp["gate"] = outside(6.0)
        wp["away"] = outside(7.0)
        edges += [("porch", "garden_w"), ("porch", "garden_e"), ("porch", "garden_s"), ("garden_w", "garden_s"),
                  ("garden_e", "garden_s"), ("garden_s", "gate"), ("gate", "away")]
        if self.front is not None:
            edges.append(("front_door", "porch"))
        if abs(out[1]) > 0.5:                          # the garden: a band before the house's front
            yb = mid[1]
            ye = mid[1] + out[1] * 6.0
            self.zones_out.append({"name": "garden", "rect": [r3(hx0 - 3.0), r3(min(yb, ye)), r3(hx1 + 3.0), r3(max(yb, ye))],
                                   "indoor": False, "daylight": 1.0, "floor": "grass", "walls": "",
                                   "floor_color": [0.3, 0.52, 0.25]})
        else:
            xb = mid[0]
            xe = mid[0] + out[0] * 6.0
            self.zones_out.append({"name": "garden", "rect": [r3(min(xb, xe)), r3(hy0 - 3.0), r3(max(xb, xe)), r3(hy1 + 3.0)],
                                   "indoor": False, "daylight": 1.0, "floor": "grass", "walls": "",
                                   "floor_color": [0.3, 0.52, 0.25]})
        zone_wp["garden"] = ["porch", "garden_w", "garden_e", "garden_s"]
        # The rooms the household's routines name, mapped to this home's.
        aliases: Dict[str, str] = {}
        names = set(self.room_name.values()) | {"garden"}
        for canon in CANONICAL_ROOMS:
            if canon in names:
                continue
            for other in FALLBACK_ROOM.get(canon, ()) + (self._largest_room(),):
                if other in names:
                    aliases[canon] = other
                    break
        for canon, target in aliases.items():
            short = SHORT.get(canon, canon.replace(" ", "_"))
            if short not in wp and zone_wp.get(target):
                wp[short] = wp[zone_wp[target][0]]
                edges.append((short, zone_wp[target][0]))
            self.notes.append(f"no {canon}: the household's {canon} is the {target} here")
        self.waypoints, self.edges, self.zone_wp, self.aliases = wp, edges, zone_wp, aliases
        self.out_dir = out
        self.outside_mid = mid

    def _route(self, a: str, b: str, wp, room: str) -> List[Tuple[str, str]]:
        """Edges from waypoint a to b inside a room, with turns where furniture is in the way."""
        if self._clear(wp[a], wp[b]):
            return [(a, b)]
        rid = self._room_named(room)
        path = self._grid_path(wp[a], wp[b], rid)
        if not path:
            self.notes.append(f"no clear way from {a} to {b} in the {room}")
            return [(a, b)]
        names = [a]
        for k, p in enumerate(path):
            name = f"{b}_via{k}"
            wp[name] = (r3(p[0]), r3(p[1]))
            names.append(name)
        names.append(b)
        return list(zip(names[:-1], names[1:]))

    def _clear(self, p, q, clearance: float = 0.3) -> bool:
        n = max(int(math.dist(p, q) / 0.1), 1)
        for k in range(n + 1):
            x = p[0] + (q[0] - p[0]) * k / n
            y = p[1] + (q[1] - p[1]) * k / n
            if not self._free(x, y, clearance) and math.dist((x, y), q) > 0.35 and math.dist((x, y), p) > 0.35:
                return False
        return True

    def _grid_path(self, p, q, rid) -> List[Tuple[float, float]]:
        """A way from ``p`` to ``q`` over a room's free cells (breadth first), as the turns the straight
        line cannot skip; empty when there is none."""
        start, goal = self.grid.cell(*p), self.grid.cell(*q)
        walk = np.zeros_like(self.grid.label, dtype=bool)
        idx = np.argwhere((self.grid.label == rid))
        for i, j in idx:
            c = self.grid.centre(int(i), int(j))
            walk[i, j] = self._free(c[0], c[1], 0.3)
        walk[start] = walk[goal] = True
        prev = {start: None}
        queue = deque([start])
        while queue:
            cur = queue.popleft()
            if cur == goal:
                break
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nxt = (cur[0] + di, cur[1] + dj)
                if 0 <= nxt[0] < walk.shape[0] and 0 <= nxt[1] < walk.shape[1] and walk[nxt] and nxt not in prev:
                    prev[nxt] = cur
                    queue.append(nxt)
        if goal not in prev:
            return []
        cells = []
        cur = goal
        while cur is not None:
            cells.append(cur)
            cur = prev[cur]
        cells.reverse()
        points = [self.grid.centre(*c) for c in cells]
        # Keep only the turns the straight line cannot skip.
        out, anchor = [], points[0]
        for k in range(1, len(points) - 1):
            if not self._clear(anchor, points[k + 1]):
                out.append(points[k])
                anchor = points[k]
        return out

    # ------------------------------------------------------------ output --
    def _house(self) -> Dict[str, object]:
        """The house file: the walls as lines with their gaps (and for each door its rooms, which way it
        opens, and whether the scan saw it open), the rooms' rectangles as zones with the garden, the
        furniture, the things, the waypoints, the scenarios' spots, where the being, a visitor and a
        person start, and the bounds; with the import's report (found, assigned, missing, notes, and
        what the household's routines do here)."""
        lines = []
        doors = {}
        windows = []
        for k, w in enumerate(sorted(self.walls, key=lambda w: (not w.horizontal(), w.a[1], w.a[0]))):
            w.order()
            gaps = []
            for g in sorted(w.gaps, key=lambda g: g[0]):
                if w.horizontal():
                    s, e = w.a[0] + g[0], w.a[0] + g[1]
                elif w.vertical():
                    s, e = w.a[1] + g[0], w.a[1] + g[1]
                else:
                    s, e = g[0], g[1]
                gaps.append([r3(s), r3(e), g[2], g[3]])
                if g[2] == "door":
                    left, right = g[5]
                    # A door opens into the house, into a room off a hall, else into the smaller room.
                    if not left or not right:
                        hinge_side = 1.0 if left else -1.0
                    elif right.startswith("hall") != left.startswith("hall"):
                        hinge_side = 1.0 if right.startswith("hall") else -1.0
                    else:
                        hinge_side = 1.0 if self._area(self._room_named(left)) <= self._area(self._room_named(right)) else -1.0
                    d = w.dir
                    n = (-d[1], d[0])
                    mid = w.at((g[0] + g[1]) * 0.5)
                    el = g[4]
                    doors[g[3]] = {"rooms": [left or "garden", right or "garden"], "hinge": "start",
                                   "opens_to": [r3(mid[0] + n[0] * hinge_side * 0.8), r3(mid[1] + n[1] * hinge_side * 0.8)],
                                   "open": bool(el.open) if el.open is not None else False, "locked": False,
                                   "color": [0.55, 0.36, 0.2] if g[3] != "front_door" else [0.42, 0.27, 0.16]}
                elif g[2] == "window":
                    windows.append(g[3])
            lines.append({"prefix": f"w{k}_", "a": [r3(w.a[0]), r3(w.a[1])], "b": [r3(w.b[0]), r3(w.b[1])],
                          "kind": "wall", "style": w.style, "gaps": gaps})
        zones = []
        for rid in sorted(self.room_ids, key=lambda r: -self._area(r)):
            name = self.room_name[rid]
            floor = "floor_tiles" if name.startswith(("kitchen", "bath", "laundry")) else "floor_wood"
            for rect in self.rects[rid]:
                zones.append({"name": name, "rect": rect, "indoor": True, "daylight": 0.5 if name.startswith("hall") else 0.7,
                              "floor": floor, "walls": "wall_plaster",
                              "floor_color": [0.75, 0.72, 0.66] if floor == "floor_tiles" else [0.6, 0.45, 0.3]})
        zones += self.zones_out
        furniture = [{k: v for k, v in f.items() if k != "room"} for f in self.furniture]
        by_id = {f["id"]: f for f in self.furniture}
        spots: Dict[str, object] = {}
        wants = [("bed", "bed"), ("sofa", "sofa"), ("kitchen_table", "table"), ("counter", "counter"),
                 ("shelf", "shelf"), ("desk", "desk"), ("tv", "tv"), ("sink", "sink"), ("stove", "stove"),
                 ("fridge", "fridge"), ("hearth", "hearth")]
        for spot, fid in wants:
            f = by_id.get(fid)
            if f is None:
                self.missing.append(f"{spot.replace('_', ' ')} ({fid}): not in the scan"
                                    + {"desk": " (the tea tin and the board go on the table instead)",
                                       "shelf": " (the book goes elsewhere)",
                                       "counter": " (a kitchen cabinet 0.7-1.1 m high is taken for one)",
                                       "hearth": " (no fire to light)"}.get(fid, ""))
                continue
            entry = {"id": fid, "room": f["room"]}
            if f.get("approach"):
                entry["at"] = f["approach"]
            spots[spot] = entry
        if self.mirrors:
            spots["mirror"] = {"id": "mirror", "at": self.mirror_stand[:2], "heading": self.mirror_stand[2]}
        if self.front is not None:
            spots["front_door"] = {"id": "front_door", "at": list(self.waypoints["porch"])}
        outside_windows = [g for w in self.walls if w.style == "exterior" for g in w.gaps if g[2] == "window"]
        if outside_windows:
            spots["window"] = {"id": outside_windows[0][3]}
        else:
            self.missing.append("a window to the outside (the second-order scenario watches through one)")
        for room in ("living room", "kitchen", "bedroom"):
            target = room if room in self.room_name.values() else self.aliases.get(room)
            if target and self.zone_wp.get(target):
                spots[SHORT.get(room, room)] = {"at": list(self.waypoints[self.zone_wp[target][0]]), "room": target}
        being = spots.get("bed", {}).get("at") or list(self.waypoints[self.zone_wp[self._largest_room()][0]])
        visitor = list(self.waypoints["porch"])
        person = list(self.waypoints["gate"])
        heading_in = math.atan2(-self.out_dir[1], -self.out_dir[0])
        spawn = {"being": [r3(being[0]), r3(being[1]), 0.0], "visitor": [visitor[0], visitor[1], r3(heading_in)],
                 "person": [person[0], person[1], r3(heading_in)]}
        allx = [p for z in zones for p in (z["rect"][0], z["rect"][2])] + [p[0] for p in self.waypoints.values()]
        ally = [p for z in zones for p in (z["rect"][1], z["rect"][3])] + [p[1] for p in self.waypoints.values()]
        bounds = [r3(min(allx) - 1.0), r3(min(ally) - 1.0), r3(max(allx) + 1.0), r3(max(ally) + 1.0)]
        house: Dict[str, object] = {
            "about": f"The home '{self.name}', imported from a scan by world/realistic/import_home.py: the being's "
                     f"real home, for both worlds (docs/houses.md). Plan coordinates: metres, x east, y north, z up.",
            "name": self.name,
            "source": dict(self.scan.source, rotate_deg=round(math.degrees(self.frame.angle), 3),
                           offset=[r3(self.frame.offset[0]), r3(self.frame.offset[1])]),
            "wall_height": r3(self.wall_height), "wall_thickness": 0.15, "fence_height": 1.1,
            "door_height": r3(self.door_height), "window_sill": r3(self.window_sill), "window_top": r3(self.window_top),
            "bounds": bounds, "lines": lines, "doors": doors, "mirrors": self.mirrors, "zones": zones,
            "furniture": furniture, "things": self.things,
            "waypoints": {k: [v[0], v[1]] for k, v in self.waypoints.items()},
            "edges": [list(e) for e in dict.fromkeys(self.edges)], "zone_waypoints": self.zone_wp,
            "room_aliases": self.aliases, "spawn": spawn, "gate": list(self.waypoints["gate"]),
            "away": list(self.waypoints["away"]),
            "scenery": {"ground_size": 120.0,
                        "ground_centre": [r3((bounds[0] + bounds[2]) * 0.5), r3((bounds[1] + bounds[3]) * 0.5)]},
            "spots": spots,
            # The household lives here: the reference world maps their routines' spots (the
            # front door, the hearth, the study...) to this home's own, or leaves a step out
            # (world/household_spots.py). false: lived in without them.
            "household": True,
        }
        house["import"] = {"found": self.found, "assigned": self.assigned, "missing": self.missing, "notes": self.notes}
        house["import"]["household"] = household_lines(house)
        return house


def household_lines(house: Dict[str, object]) -> List[str]:
    """What the household's routines do in this home (``world/household_spots.py``): each
    spot of the designed house the routines name and what stands in for it, and the steps
    left out. Worked out on the reference world's Place for the home."""
    from world.place import place_from_house
    from world.world import World

    world = World(place=place_from_house(house), people=False, seed=0)
    report = world.household_spots.report()
    lines = []
    if report["door_out"] is None:
        lines.append(f"no door to the outside: the household comes and goes by {report['entrance']} "
                     f"(label your front door in labels.json)")
    for name, found in report["spots"].items():
        lines.append(f"{name}: {found if found is not None else 'none here (left out of the routines)'}")
    for plan, missing in report["left_out"].items():
        lines.append(f"{plan}: leaves out what needs {', '.join(sorted(set(missing)))}")
    return lines


def import_scan(scan_path: Path, out: Path, name: Optional[str] = None, labels_path: Optional[Path] = None,
                show_scan: Optional[bool] = None, log=print) -> Dict[str, object]:
    """Read the scan, build the house, write ``out/house.json`` (and the mesh). Returns it."""
    scan_path = Path(scan_path)
    out = Path(out)
    name = name or out.name or scan_path.stem
    labels = load_labels(labels_path, scan_path)
    scan = read_scan(scan_path)
    house = Importer(scan, labels, name).run()
    out.mkdir(parents=True, exist_ok=True)
    if scan.mesh_file is not None and scan.source.get("format") == "mesh-gltf":
        target = out / ("scan" + scan_path.suffix.lower())
        if scan_path.resolve() != target.resolve():
            shutil.copyfile(scan_path, target)
        show = bool(labels.get("show_scan", True)) if show_scan is None else show_scan
        house["scan_mesh"] = {"file": target.name, "rotation_deg": house["source"]["rotate_deg"],
                              "offset": house["source"]["offset"] + [0.0],
                              "scale": float(labels.get("scale", 1.0))}
        if show:
            house["walls_visible"] = False
            for f in house["furniture"]:
                f["visual"] = "scan"
    (out / "house.json").write_text(json.dumps(house, indent=1))
    report = house["import"]
    log(f"Imported {scan_path.name} ({house['source']['format']}) as the home '{name}': {out / 'house.json'}")
    for title, key in (("found", "found"), ("assigned (not in the scan)", "assigned"), ("missing", "missing"),
                       ("notes", "notes"), ("the household's routines here", "household")):
        if report[key]:
            log(f"  {title}:")
            for line in report[key]:
                log(f"    - {line}")
    log(f"Live in it: godot --path world/realistic -- --server --home {name}   (the realistic world)\n"
        f"            python live_in_world.py --world inprocess --home {name} ...   (the reference world)")
    return house


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line (the module docstring); returns 2 when there is no scan at the path given."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("scan", type=Path, help="RoomPlan .usdz or .json, or a .glb/.gltf mesh scan")
    parser.add_argument("--out", type=Path, required=True, help="the home's folder, e.g. world/realistic/homes/flat/")
    parser.add_argument("--name", default=None, help="the home's name (default: the folder's name)")
    parser.add_argument("--labels", type=Path, default=None,
                        help="labels.json: rooms, doors, things, the mirror (default: SCAN.labels.json or "
                             "labels.json beside the scan, if there)")
    parser.add_argument("--hide-scan", action="store_true", help="a mesh scan: draw the house from its "
                                                                   "description, not the scanned mesh")
    args = parser.parse_args(argv)
    if not args.scan.exists():
        print(f"no scan at {args.scan}")
        return 2
    import_scan(args.scan, args.out, args.name, args.labels, False if args.hide_scan else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
