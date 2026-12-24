"""The place: a small house with a garden, drawn as data.

Plan (metres; x east, y north; walls 2.6 m high, the garden fence 1.1 m)::

    y=8  +-----------------+--[mirror]--+--------------------+
         |  bedroom        |            |  kitchen           |
         |  bed, lamp      bedroom   kitchen  counter, sink, |
         |                 door        arch    table         |
    y=4  +-----------------+    hall    +--------------------+
         |  living room    |            |  study             |
         |  hearth, sofa,  arch      study door  desk, shelf, |
         |  basket, ball   |            |  tin, computer      |
    y=0  +---[window]------+-[front door]-+----[window]-------+
         |                    garden                          |
         |    tree                                bench       |
    y=-8 +--------------------[gate]-------------------------+   beyond: away
        x=-3  0               5      7                  12   15

The hall's north wall carries a full-length **mirror** (x 5.3-6.7, 0.2-2.0 m high)
facing south down the hall, so walking up the hall a body walks towards itself.

Everything here is plain data the world, the eyes and the browser page share; nothing
is drawn from a copy of it, so the being's view and the owner's map cannot disagree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

WALL_HEIGHT = 2.6
FENCE_HEIGHT = 1.1
DOOR_HEIGHT = 2.1
WINDOW_SILL = 0.9
WINDOW_TOP = 2.1

Color = Tuple[float, float, float]


@dataclass
class Wall:
    id: str
    a: Tuple[float, float]
    b: Tuple[float, float]
    kind: str = "wall"             # wall | fence | window
    color: Color = (0.86, 0.82, 0.74)

    @property
    def height(self) -> float:
        return FENCE_HEIGHT if self.kind == "fence" else WALL_HEIGHT

    def bands(self) -> List[Tuple[float, float]]:
        """Height bands that are opaque (a window is glass between sill and lintel)."""
        if self.kind == "window":
            return [(0.0, WINDOW_SILL), (WINDOW_TOP, WALL_HEIGHT)]
        return [(0.0, self.height)]


@dataclass
class Door:
    id: str
    a: Tuple[float, float]
    b: Tuple[float, float]
    open: bool = False
    locked: bool = False
    color: Color = (0.55, 0.36, 0.2)
    rooms: Tuple[str, str] = ("", "")


@dataclass
class Mirror:
    id: str
    a: Tuple[float, float]
    b: Tuple[float, float]
    z0: float = 0.2
    z1: float = 2.0
    covered: bool = False          # a cloth over it: it reflects nothing
    front: Tuple[float, float] = (0.0, -1.0)   # unit normal towards the reflecting side


@dataclass
class Furniture:
    id: str
    kind: str
    boxes: List[Tuple[float, float, float, float, float]]   # x0, y0, x1, y1, top
    color: Color = (0.5, 0.4, 0.3)
    surface: Optional[float] = None          # height things can be put on
    seat: Optional[Tuple[float, float, float, float]] = None   # x, y, z, heading to sit
    bed: Optional[Tuple[float, float, float, float]] = None    # x, y, z, heading lying
    approach: Optional[Tuple[float, float]] = None             # where to stand to use it
    drink: bool = False                       # a tap
    fire: bool = False                        # a hearth
    lit: bool = False
    # API 2 (activities, world/activities.py):
    seats: List[Tuple[float, float, float, float]] = field(default_factory=list)  # more places to sit
    screen: Optional[Tuple[float, float]] = None   # a television: unit normal its picture faces
    stove: bool = False                       # cooks what is put on it

    @property
    def top(self) -> float:
        return max(box[4] for box in self.boxes)

    @property
    def center(self) -> Tuple[float, float]:
        x0 = min(b[0] for b in self.boxes)
        x1 = max(b[2] for b in self.boxes)
        y0 = min(b[1] for b in self.boxes)
        y1 = max(b[3] for b in self.boxes)
        return (0.5 * (x0 + x1), 0.5 * (y0 + y1))

    @property
    def size(self) -> float:
        x0 = min(b[0] for b in self.boxes)
        x1 = max(b[2] for b in self.boxes)
        y0 = min(b[1] for b in self.boxes)
        y1 = max(b[3] for b in self.boxes)
        return max(x1 - x0, y1 - y0, self.top)


@dataclass
class Zone:
    name: str
    rect: Tuple[float, float, float, float]  # x0, y0, x1, y1
    indoor: bool = True
    daylight: float = 0.7                    # share of outdoor daylight reaching in
    floor: Color = (0.62, 0.48, 0.32)

    def contains(self, x: float, y: float) -> bool:
        x0, y0, x1, y1 = self.rect
        return x0 <= x <= x1 and y0 <= y <= y1


@dataclass
class ThingSpec:
    id: str
    kind: str
    on: str                                  # furniture id, "floor", or a container id
    at: Tuple[float, float]
    size: float
    color: Color
    movable: bool = True
    food: float = 0.0                        # energy when eaten
    container: bool = False
    lid: bool = False
    open: bool = True
    label: str = ""
    light: float = 0.0                       # brightness when lit
    lit: bool = False
    title: str = ""
    home: str = ""                           # where a tidy person returns it
    ingredient: float = 0.0                  # energy it gives once cooked (API 2: the stove)


@dataclass
class Place:
    walls: List[Wall]
    doors: List[Door]
    mirrors: List[Mirror]
    furniture: List[Furniture]
    zones: List[Zone]
    things: List[ThingSpec]
    waypoints: Dict[str, Tuple[float, float]]
    edges: List[Tuple[str, str]]
    zone_waypoints: Dict[str, List[str]]
    spawn: Dict[str, Tuple[float, float, float]]   # kind -> x, y, heading
    gate: Tuple[float, float]
    away: Tuple[float, float]
    bounds: Tuple[float, float, float, float] = (-3.0, -8.0, 15.0, 8.0)

    def zone_at(self, x: float, y: float) -> str:
        for zone in self.zones:
            if zone.contains(x, y):
                return zone.name
        return "away"

    def zone(self, name: str) -> Optional[Zone]:
        for zone in self.zones:
            if zone.name == name:
                return zone
        return None

    def furniture_by_id(self) -> Dict[str, Furniture]:
        return {f.id: f for f in self.furniture}

    def to_dict(self) -> Dict[str, object]:
        """The plan as JSON for the browser page (the same data the world runs on)."""
        return {
            "walls": [{"id": w.id, "a": w.a, "b": w.b, "kind": w.kind, "height": w.height,
                       "color": w.color} for w in self.walls],
            "doors": [{"id": d.id, "a": d.a, "b": d.b, "color": d.color} for d in self.doors],
            "mirrors": [{"id": m.id, "a": m.a, "b": m.b, "z0": m.z0, "z1": m.z1} for m in self.mirrors],
            "furniture": [{"id": f.id, "kind": f.kind, "boxes": f.boxes, "color": f.color}
                          for f in self.furniture],
            "zones": [{"name": z.name, "rect": z.rect, "indoor": z.indoor, "floor": z.floor}
                      for z in self.zones],
            "bounds": self.bounds,
        }


def _split(id_prefix: str, a: Tuple[float, float], b: Tuple[float, float],
           gaps: List[Tuple[float, float, str, str]], color: Color = (0.86, 0.82, 0.74),
           kind: str = "wall") -> Tuple[List[Wall], List[Tuple[str, str, Tuple[float, float], Tuple[float, float]]]]:
    """A straight wall from a to b with gaps (start, end along the wall, gap kind, id).

    Returns the solid walls and the gaps (kind, id, gap start point, gap end point).
    """
    (ax, ay), (bx, by) = a, b
    horizontal = ay == by
    lo = ax if horizontal else ay
    walls, holes = [], []
    cursor = lo
    piece = 0

    def point(v: float) -> Tuple[float, float]:
        return (v, ay) if horizontal else (ax, v)

    for start, end, gap_kind, gap_id in sorted(gaps):
        if start > cursor:
            walls.append(Wall(f"{id_prefix}{piece}", point(cursor), point(start), kind, color))
            piece += 1
        holes.append((gap_kind, gap_id, point(start), point(end)))
        cursor = end
    hi = bx if horizontal else by
    if hi > cursor:
        walls.append(Wall(f"{id_prefix}{piece}", point(cursor), point(hi), kind, color))
    return walls, holes


def default_place() -> Place:
    """The house and garden every being starts in (original; drawn for this project)."""
    walls: List[Wall] = []
    doors: List[Door] = []
    outer = (0.86, 0.82, 0.74)
    inner = (0.9, 0.87, 0.8)

    def build(prefix, a, b, gaps, color=outer, kind="wall", rooms=None):
        made, holes = _split(prefix, a, b, gaps, color, kind)
        walls.extend(made)
        for gap_kind, gap_id, p, q in holes:
            if gap_kind == "window":
                walls.append(Wall(gap_id, p, q, "window", color))
            elif gap_kind == "door":
                doors.append(Door(gap_id, p, q, rooms=(rooms or {}).get(gap_id, ("", ""))))
            # "arch" and "gate": an open gap

    # Outer walls of the house.
    build("south", (0.0, 0.0), (12.0, 0.0), [
        (1.5, 3.5, "window", "living_window"),
        (5.5, 6.5, "door", "front_door"),
        (8.5, 10.5, "window", "study_window"),
    ], rooms={"front_door": ("hall", "garden")})
    build("north", (0.0, 8.0), (12.0, 8.0), [])
    build("west", (0.0, 0.0), (0.0, 8.0), [])
    build("east", (12.0, 0.0), (12.0, 8.0), [])
    # Inner walls.
    build("hallw", (5.0, 0.0), (5.0, 8.0), [
        (1.5, 2.5, "arch", "living_arch"),
        (5.5, 6.5, "door", "bedroom_door"),
    ], color=inner, rooms={"bedroom_door": ("hall", "bedroom")})
    build("halle", (7.0, 0.0), (7.0, 8.0), [
        (1.5, 2.5, "door", "study_door"),
        (5.5, 6.5, "arch", "kitchen_arch"),
    ], color=inner, rooms={"study_door": ("hall", "study")})
    build("livbed", (0.0, 4.0), (5.0, 4.0), [], color=inner)
    build("stukit", (7.0, 4.0), (12.0, 4.0), [], color=inner)
    # The garden fence, with a gate to the south.
    fence = (0.55, 0.45, 0.32)
    build("fencew", (-3.0, -8.0), (-3.0, 0.0), [], color=fence, kind="fence")
    build("fencee", (15.0, -8.0), (15.0, 0.0), [], color=fence, kind="fence")
    build("fences", (-3.0, -8.0), (15.0, -8.0), [(5.5, 6.5, "gate", "gate")], color=fence, kind="fence")
    build("fencenw", (-3.0, 0.0), (0.0, 0.0), [], color=fence, kind="fence")
    build("fencene", (12.0, 0.0), (15.0, 0.0), [], color=fence, kind="fence")

    mirrors = [Mirror("mirror", (5.3, 8.0), (6.7, 8.0), front=(0.0, -1.0))]

    wood = (0.58, 0.4, 0.24)
    furniture = [
        Furniture("bed", "bed", [(0.2, 6.0, 2.2, 7.8, 0.5)], color=(0.75, 0.78, 0.9), surface=0.5,
                  seat=(1.2, 6.2, 0.5, -1.5708), bed=(1.2, 6.9, 0.5, 3.1416), approach=(2.6, 6.5)),
        Furniture("bedside", "bedside table", [(2.3, 7.3, 2.8, 7.8, 0.55)], color=wood, surface=0.55,
                  approach=(2.6, 6.9)),
        Furniture("sofa", "sofa", [(1.2, 2.7, 3.2, 3.5, 0.45), (1.2, 3.5, 3.2, 3.85, 0.85)],
                  color=(0.62, 0.25, 0.22), surface=0.45, seat=(2.2, 3.1, 0.45, -1.5708),
                  bed=(2.2, 3.1, 0.45, 3.1416), approach=(2.2, 2.2),
                  seats=[(2.85, 3.1, 0.45, -1.5708), (1.55, 3.1, 0.45, -1.5708)]),
        # API 2: the television (a low cabinet with the screen on it, facing the sofa's
        # side of the room) and the kitchen stove.
        Furniture("tv", "television", [(3.7, 0.05, 4.7, 0.45, 1.15)], color=(0.1, 0.1, 0.12),
                  approach=(4.2, 0.95), screen=(0.0, 1.0)),
        Furniture("stove", "stove", [(11.35, 5.0, 11.9, 6.0, 0.9)], color=(0.85, 0.85, 0.82),
                  surface=0.9, approach=(10.9, 5.5), stove=True),
        Furniture("hearth", "fire", [(0.0, 1.5, 0.6, 2.5, 0.35)], color=(0.45, 0.42, 0.4),
                  approach=(1.1, 2.0), fire=True),
        Furniture("counter", "counter", [(8.0, 7.3, 10.4, 7.9, 0.9)], color=(0.8, 0.8, 0.78),
                  surface=0.9, approach=(9.2, 6.7)),
        Furniture("sink", "sink", [(10.4, 7.3, 11.4, 7.9, 0.9)], color=(0.7, 0.75, 0.8),
                  surface=0.9, approach=(10.9, 6.7), drink=True),
        Furniture("table", "table", [(8.6, 5.0, 10.2, 6.0, 0.75)], color=wood, surface=0.75,
                  approach=(9.4, 6.5)),
        # The study desk, with its chair (sit at it) and the being's computer on it
        # (docs/computer.md).
        Furniture("desk", "desk", [(9.0, 2.9, 10.6, 3.6, 0.75)], color=wood, surface=0.75,
                  approach=(9.8, 2.3), seat=(9.8, 2.55, 0.45, 1.5708)),
        Furniture("shelf", "shelf", [(11.5, 0.6, 11.9, 3.4, 1.4)], color=wood, surface=1.4,
                  approach=(10.9, 2.0)),
        Furniture("tree", "tree", [(1.6, -4.5, 2.2, -3.9, 4.0)], color=(0.3, 0.5, 0.25)),
        Furniture("bench", "bench", [(9.0, -5.0, 10.6, -4.6, 0.45)], color=wood, surface=0.45,
                  seat=(9.8, -4.8, 0.45, 1.5708), approach=(9.8, -4.0)),
    ]

    zones = [
        Zone("living room", (0.0, 0.0, 5.0, 4.0), floor=(0.6, 0.45, 0.3)),
        Zone("bedroom", (0.0, 4.0, 5.0, 8.0), floor=(0.55, 0.5, 0.6)),
        Zone("hall", (5.0, 0.0, 7.0, 8.0), daylight=0.5, floor=(0.5, 0.42, 0.34)),
        Zone("study", (7.0, 0.0, 12.0, 4.0), floor=(0.58, 0.46, 0.33)),
        Zone("kitchen", (7.0, 4.0, 12.0, 8.0), floor=(0.75, 0.72, 0.66)),
        Zone("garden", (-3.0, -8.0, 15.0, 0.0), indoor=False, daylight=1.0, floor=(0.3, 0.52, 0.25)),
    ]

    things = [
        ThingSpec("cup", "cup", "counter", (8.5, 7.6), 0.1, (0.92, 0.92, 0.86), home="counter"),
        ThingSpec("apple", "apple", "table", (9.0, 5.5), 0.08, (0.8, 0.1, 0.1), food=0.2, home="table"),
        ThingSpec("bread", "bread", "counter", (9.4, 7.6), 0.25, (0.78, 0.55, 0.28), food=0.3, home="counter"),
        ThingSpec("ball", "ball", "floor", (3.8, 1.0), 0.22, (0.95, 0.75, 0.1), home="basket"),
        ThingSpec("book", "book", "shelf", (11.7, 2.0), 0.25, (0.2, 0.45, 0.5),
                  title="Notes on Clouds", home="shelf"),
        ThingSpec("lamp", "lamp", "bedside", (2.55, 7.55), 0.35, (0.95, 0.85, 0.55), light=0.8,
                  home="bedside"),
        ThingSpec("box", "box", "desk", (9.5, 3.25), 0.15, (0.25, 0.4, 0.3), container=True, lid=True,
                  open=False, label="tea", home="desk"),
        ThingSpec("buttons", "buttons", "box", (9.5, 3.25), 0.05, (0.85, 0.3, 0.6), home="box"),
        ThingSpec("basket", "basket", "floor", (4.3, 3.4), 0.4, (0.7, 0.55, 0.3), container=True,
                  home="floor"),
        # API 2: a radio for the owner's music, a board game, ingredients for the stove.
        ThingSpec("radio", "radio", "counter", (10.15, 7.55), 0.2, (0.55, 0.32, 0.2), home="counter"),
        ThingSpec("board", "board", "desk", (10.25, 3.25), 0.3, (0.78, 0.62, 0.36), home="desk"),
        # Its computer: used sitting at the desk (open it; standing up closes it). Its
        # look-ups go through the house's read-only web gateway, never through the world.
        ThingSpec("computer", "computer", "desk", (9.85, 3.4), 0.35, (0.16, 0.17, 0.19), movable=False,
                  home="desk"),
        ThingSpec("eggs", "eggs", "counter", (8.15, 7.45), 0.12, (0.95, 0.92, 0.82), home="counter",
                  ingredient=0.25),
        ThingSpec("potatoes", "potatoes", "counter", (8.2, 7.72), 0.15, (0.7, 0.55, 0.35), home="counter",
                  ingredient=0.2),
    ]

    waypoints = {
        "living": (3.6, 2.0), "living_arch": (5.0, 2.0),
        "hall_s": (6.0, 2.0), "hall_m": (6.0, 4.0), "hall_n": (6.0, 6.0), "hall_front": (6.0, 0.6),
        "bedroom_door": (5.0, 6.0), "bedroom": (3.2, 5.6),
        "study_door": (7.0, 2.0), "study": (8.6, 2.0),
        "kitchen_arch": (7.0, 6.0), "kitchen": (8.0, 6.6),
        "front_door": (6.0, 0.0), "porch": (6.0, -1.0),
        "garden_w": (3.0, -2.5), "garden_e": (10.0, -2.5), "garden_s": (6.0, -6.0),
        "gate": (6.0, -8.0), "away": (6.0, -9.0),
    }
    edges = [
        ("living", "living_arch"), ("living_arch", "hall_s"), ("hall_s", "hall_m"),
        ("hall_m", "hall_n"), ("hall_s", "hall_front"), ("hall_front", "front_door"),
        ("front_door", "porch"), ("porch", "garden_w"), ("porch", "garden_e"),
        ("porch", "garden_s"), ("garden_w", "garden_s"), ("garden_e", "garden_s"),
        ("garden_s", "gate"), ("gate", "away"), ("hall_n", "bedroom_door"),
        ("bedroom_door", "bedroom"), ("hall_s", "study_door"), ("study_door", "study"),
        ("hall_n", "kitchen_arch"), ("kitchen_arch", "kitchen"),
    ]
    zone_waypoints = {
        "living room": ["living"], "bedroom": ["bedroom"], "study": ["study"],
        "kitchen": ["kitchen"], "hall": ["hall_s", "hall_m", "hall_n", "hall_front"],
        "garden": ["porch", "garden_w", "garden_e", "garden_s"],
    }
    spawn = {"being": (3.0, 6.6, 0.0), "visitor": (6.0, -2.0, 1.5708), "person": (6.0, -7.5, 1.5708)}
    return Place(walls, doors, mirrors, furniture, zones, things, waypoints, edges,
                 zone_waypoints, spawn, gate=(6.0, -8.0), away=(6.0, -9.0))
