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

import copy
import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

WALL_HEIGHT = 2.6
FENCE_HEIGHT = 1.1
DOOR_HEIGHT = 2.1
WINDOW_SILL = 0.9
WINDOW_TOP = 2.1

Color = Tuple[float, float, float]


@dataclass
class Wall:
    """A straight stretch of wall, fence or window from ``a`` to ``b``."""

    id: str
    a: Tuple[float, float]
    b: Tuple[float, float]
    kind: str = "wall"             # wall | fence | window
    color: Color = (0.86, 0.82, 0.74)

    @property
    def height(self) -> float:
        """How high it stands: a fence ``FENCE_HEIGHT``, anything else ``WALL_HEIGHT``."""
        return FENCE_HEIGHT if self.kind == "fence" else WALL_HEIGHT

    def bands(self) -> List[Tuple[float, float]]:
        """Height bands that are opaque (a window is glass between sill and lintel)."""
        if self.kind == "window":
            return [(0.0, WINDOW_SILL), (WINDOW_TOP, WALL_HEIGHT)]
        return [(0.0, self.height)]


@dataclass
class Door:
    """A door in the gap from ``a`` to ``b``: open or shut, locked or not, and the rooms on
    its two sides (``("", "")`` when not known)."""

    id: str
    a: Tuple[float, float]
    b: Tuple[float, float]
    open: bool = False
    locked: bool = False
    color: Color = (0.55, 0.36, 0.2)
    rooms: Tuple[str, str] = ("", "")


@dataclass
class Mirror:
    """A mirror on a wall from ``a`` to ``b``, its glass from ``z0`` to ``z1`` high,
    reflecting towards ``front``."""

    id: str
    a: Tuple[float, float]
    b: Tuple[float, float]
    z0: float = 0.2
    z1: float = 2.0
    covered: bool = False          # a cloth over it: it reflects nothing
    front: Tuple[float, float] = (0.0, -1.0)   # unit normal towards the reflecting side


@dataclass
class Furniture:
    """A piece of furniture: solid boxes, and what it is for (a surface to put things on, a
    seat, a bed, a tap, a hearth, a television, a stove, a door of its own)."""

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
    # Furniture with a door (the fridge): opened and closed like a door or the box's lid;
    # what is put in it is inside, out of sight and out of reach while it is shut.
    opens: bool = False
    open: bool = False

    @property
    def inside(self) -> float:
        """The height things stand at inside it (a shelf at a little under half its height)."""
        return round(0.45 * self.top, 3)

    def _extent(self) -> Tuple[float, Tuple[float, float], float]:
        """(top, centre, size), measured once for these boxes: asked for many times a tick
        (every sight of it, every reach), and its boxes change only when the house is varied,
        which gives it a new list (``world/variation.py``), never an edited one."""
        boxes = self.boxes
        cached = self.__dict__.get("_measured")
        if cached is None or cached[0] is not boxes or cached[1] != len(boxes):
            top = max(box[4] for box in boxes)
            x0 = min(b[0] for b in boxes)
            x1 = max(b[2] for b in boxes)
            y0 = min(b[1] for b in boxes)
            y1 = max(b[3] for b in boxes)
            cached = (boxes, len(boxes), top, (0.5 * (x0 + x1), 0.5 * (y0 + y1)),
                      max(x1 - x0, y1 - y0, top))
            self.__dict__["_measured"] = cached
        return cached[2], cached[3], cached[4]

    @property
    def top(self) -> float:
        """The height of its highest box."""
        return self._extent()[0]

    @property
    def center(self) -> Tuple[float, float]:
        """The centre of its boxes' extent (x, y)."""
        return self._extent()[1]

    @property
    def size(self) -> float:
        """Its largest measure (metres): the width or depth of its boxes' extent, or its
        height."""
        return self._extent()[2]


@dataclass
class Zone:
    """A room, or a part of one: a rectangle with its name (several rectangles of one name are
    one room), whether it is indoors, the share of daylight that reaches in, and the floor's
    colour."""

    name: str
    rect: Tuple[float, float, float, float]  # x0, y0, x1, y1
    indoor: bool = True
    daylight: float = 0.7                    # share of outdoor daylight reaching in
    floor: Color = (0.62, 0.48, 0.32)

    def contains(self, x: float, y: float) -> bool:
        """Whether (x, y) is inside the rectangle (its edges included)."""
        x0, y0, x1, y1 = self.rect
        return x0 <= x <= x1 and y0 <= y <= y1


@dataclass
class ThingSpec:
    """A thing as the house keeps it: where it belongs (on furniture, on the floor or in a
    container), its size and colour, and what it is (food, a container with or without a lid,
    a lamp, a book with a title, an ingredient)."""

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


#: A room's own lamp hangs this far below the ceiling, and its switch is at this height.
LAMP_DROP = 0.3
SWITCH_HEIGHT = 1.1


@dataclass
class Light:
    """A room's own lamp: a ceiling lamp (or a standing one) that lights the room it is in,
    switched at its switch on the wall by the room's way in (``touch`` the light's id there).
    It lights only its own room: ``light`` at the point under it, falling to nothing 5 m away
    (``World.light_at``)."""
    id: str
    kind: str                                # "ceiling lamp" | "standing lamp"
    room: str                                # the zone it lights
    at: Tuple[float, float]
    z: float = 2.3                           # where the light is (a ceiling lamp's shade)
    switch: Tuple[float, float] = (0.0, 0.0) # its switch, just off the wall by the room's way in
    light: float = 0.8                       # brightness when lit
    lit: bool = False
    color: Color = (0.95, 0.92, 0.85)


@dataclass
class Place:
    """A house as data: its walls, doors, mirrors, furniture, rooms, lamps and the things it
    keeps, the paths people walk (waypoints, the edges between them and each room's
    waypoints), where bodies appear, the gate and the place beyond it (``away``)."""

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
    # Which house this is ("designed", or an imported home's name), the research spots it
    # names (``spots``: where scenarios stand and put things), and what made it (``info``:
    # where it came from, the variation it was given today) — docs/houses.md.
    name: str = "designed"
    spots: Dict[str, object] = field(default_factory=dict)
    info: Dict[str, object] = field(default_factory=dict)
    # Each indoor room's own lamp (docs/world.md, "The place"): switched by touch at its
    # switch, by the being and by the people.
    lights: List[Light] = field(default_factory=list)

    def own(self) -> "Place":
        """A copy for one world. Its doors, mirrors, furniture, rooms, lamps and notes are its
        own, so what one world opens, locks, covers, lights or moves is not carried into the
        next world built from the same Place. The walls, the paths and the things' specs are
        only read, and are shared."""
        return replace(self, doors=[replace(d) for d in self.doors], mirrors=[replace(m) for m in self.mirrors],
                       furniture=[copy.deepcopy(f) for f in self.furniture], zones=[replace(z) for z in self.zones],
                       lights=[replace(light) for light in self.lights], spots=dict(self.spots),
                       info=copy.deepcopy(self.info))

    def _zone_index(self) -> Tuple[Tuple[Tuple[float, float, float, float, str], ...], Dict[str, Zone]]:
        """The rooms' rectangles in order, and each room by name (its first rectangle), kept
        while the list of rooms is the same one (a house's rooms never change in place)."""
        zones = self.zones
        cached = self.__dict__.get("_zones_index")
        if cached is None or cached[0] is not zones or cached[1] != len(zones):
            rects = tuple((*zone.rect, zone.name) for zone in zones)
            by_name: Dict[str, Zone] = {}
            for zone in zones:
                by_name.setdefault(zone.name, zone)
            cached = (zones, len(zones), rects, by_name)
            self.__dict__["_zones_index"] = cached
        return cached[2], cached[3]

    def zone_at(self, x: float, y: float) -> str:
        """The room (x, y) is in, by the first rectangle that holds it; "away" outside every
        one."""
        for x0, y0, x1, y1, name in self._zone_index()[0]:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return name
        return "away"

    def zone(self, name: str) -> Optional[Zone]:
        """The room called ``name`` (its first rectangle), or None."""
        return self._zone_index()[1].get(name)

    def furniture_by_id(self) -> Dict[str, Furniture]:
        """Every piece of furniture by its id."""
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
            # Which house, and today's variation (docs/houses.md): what the research record stores.
            "house": {"name": self.name, "source": self.info.get("source", {}),
                      "variation": self.info.get("variation")},
        }


def _split(id_prefix: str, a: Tuple[float, float], b: Tuple[float, float],
           gaps: List[Tuple[float, float, str, str]], color: Color = (0.86, 0.82, 0.74),
           kind: str = "wall") -> Tuple[List[Wall], List[Tuple[str, str, Tuple[float, float], Tuple[float, float]]]]:
    """A straight wall from a to b with gaps (start, end along the wall, gap kind, id).

    A horizontal wall's gaps are given in x, a vertical wall's in y (the plan's own
    coordinates); a wall at any other angle (an imported home's) has them as distances
    from ``a`` along the wall. Returns the solid walls and the gaps (kind, id, gap start
    point, gap end point).
    """
    (ax, ay), (bx, by) = a, b
    horizontal = ay == by
    vertical = ax == bx and not horizontal
    length = math.hypot(bx - ax, by - ay)
    if horizontal:
        lo, hi = ax, bx
    elif vertical:
        lo, hi = ay, by
    else:
        lo, hi = 0.0, length
    walls, holes = [], []
    cursor = lo
    piece = 0

    def point(v: float) -> Tuple[float, float]:
        if horizontal:
            return (v, ay)
        if vertical:
            return (ax, v)
        t = v / length
        return (round(ax + (bx - ax) * t, 4), round(ay + (by - ay) * t, 4))

    for start, end, gap_kind, gap_id in sorted(gaps):
        if start > cursor:
            walls.append(Wall(f"{id_prefix}{piece}", point(cursor), point(start), kind, color))
            piece += 1
        holes.append((gap_kind, gap_id, point(start), point(end)))
        cursor = end
    if hi > cursor:
        walls.append(Wall(f"{id_prefix}{piece}", point(cursor), point(hi), kind, color))
    return walls, holes


def default_place() -> Place:
    """The house and garden every being starts in: the large designed house of
    ``world/realistic/data/house.json`` (original; drawn for this project), read once and
    handed out as a fresh copy (``Place.own``) each time. Its first five rooms are
    ``small_place``'s, with the same ids and spots (``docs/houses.md``, "The large house")."""
    global _DESIGNED_PLACE
    if _DESIGNED_PLACE is None:
        _DESIGNED_PLACE = place_from_house(json.loads(DESIGNED_HOUSE.read_text()))
    return _DESIGNED_PLACE.own()


_DESIGNED_PLACE: Optional["Place"] = None


def small_place() -> Place:
    """The old designed house, five rooms and the front garden (original; drawn for this
    project), kept as the named house ``small`` (``world/realistic/data/houses/small.json``,
    ``load_place("small")``) for tests and small PCs."""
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
        # The tablet on the kitchen counter: a call through it shows who is on it, and touching it
        # rings the owner (world/video_call.py, docs/calls.md).
        ThingSpec("tablet", "tablet", "counter", (9.78, 7.62), 0.25, (0.12, 0.13, 0.15), movable=False,
                  home="counter"),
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
    # A ceiling lamp in every room, its switch by the room's way in (on the side the door
    # does not swing to): the hall's by the front door, the kitchen's over the table.
    lights = [
        Light("living_light", "ceiling lamp", "living room", (2.5, 2.0), switch=(4.88, 2.75)),
        Light("bedroom_light", "ceiling lamp", "bedroom", (2.5, 6.0), switch=(4.88, 5.25)),
        Light("hall_light", "ceiling lamp", "hall", (6.0, 4.0), switch=(6.75, 0.12)),
        Light("study_light", "ceiling lamp", "study", (9.5, 2.0), switch=(7.12, 2.75)),
        Light("kitchen_light", "ceiling lamp", "kitchen", (9.4, 5.5), switch=(7.12, 5.25)),
    ]
    return Place(walls, doors, mirrors, furniture, zones, things, waypoints, edges,
                 zone_waypoints, spawn, gate=(6.0, -8.0), away=(6.0, -9.0), lights=lights, name="small")


# ------------------------------------------------------------ a house as data --
# The realistic world draws its house from a JSON description (world/realistic/data/
# house.json for the designed house; world/realistic/homes/<name>/house.json for a scanned
# home, made by ``python -m world.realistic.import_home``). The reference world reads the
# same description here, so the fast world and the realistic world are one house.
DESIGNED_HOUSE = Path(__file__).resolve().parent / "realistic" / "data" / "house.json"
HOMES = Path(__file__).resolve().parent / "realistic" / "homes"
#: The project's own named houses (``small``: the old designed house), beside the designed one.
HOUSES = Path(__file__).resolve().parent / "realistic" / "data" / "houses"
WALL_COLORS = {"exterior": (0.86, 0.82, 0.74), "interior": (0.9, 0.87, 0.8), "fence": (0.55, 0.45, 0.32)}
HIDDEN_WAYPOINTS = ("gate", "away", "front_door")


def _pair(value) -> Tuple[float, float]:
    return (float(value[0]), float(value[1]))


def _color(value, default: Color = (0.5, 0.4, 0.3)) -> Color:
    if value is None:
        return default
    return (float(value[0]), float(value[1]), float(value[2]))


def _tuple(value):
    return tuple(float(v) for v in value) if value is not None else None


def house_file(home: Optional[str] = None) -> Path:
    """The description of the designed house, or of the home called ``home`` (a name under
    world/realistic/homes/, or a path to a home's folder or its house.json)."""
    if not home or home == "designed":
        return DESIGNED_HOUSE
    if (HOUSES / f"{home}.json").exists():
        return HOUSES / f"{home}.json"
    path = Path(home)
    if path.suffix == ".json" and path.exists():
        return path
    if path.is_dir() and (path / "house.json").exists():
        return path / "house.json"
    found = HOMES / str(home) / "house.json"
    if not found.exists():
        known = sorted(p.parent.name for p in HOMES.glob("*/house.json")) if HOMES.exists() else []
        raise FileNotFoundError(f"no home called {home!r} (world/realistic/homes/<name>/house.json; "
                                f"imported with python -m world.realistic.import_home); known: {known}")
    return found


def read_house(home: Optional[str] = None) -> Dict[str, object]:
    """The house description (a dict, as in the JSON file)."""
    return json.loads(house_file(home).read_text())


def load_place(home: Optional[str] = None) -> "Place":
    """The reference world's Place for the designed house or an imported home."""
    data = read_house(home)
    place = place_from_house(data)
    if home and home != "designed" and not (HOUSES / f"{home}.json").exists():
        place.name = str(data.get("name") or Path(str(home)).name)
        place.info["home"] = str(house_file(home).parent)    # where it was read from (a fork finds it)
    return place


def place_from_house(data: Dict[str, object]) -> "Place":
    """A Place from a house description (the realistic world's house.json format)."""
    walls: List[Wall] = []
    doors: List[Door] = []
    ways: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []     # doorways, for lamps' switches
    door_info: Dict[str, dict] = dict(data.get("doors", {}))
    for line in data.get("lines", []):
        style = str(line.get("style", "exterior"))
        kind = str(line.get("kind", "wall"))
        color = _color(line.get("color"), WALL_COLORS.get(style, WALL_COLORS["exterior"]))
        gaps = [(float(g[0]), float(g[1]), str(g[2]), str(g[3])) for g in line.get("gaps", [])]
        made, holes = _split(str(line["prefix"]), _pair(line["a"]), _pair(line["b"]), gaps, color,
                             "fence" if kind == "fence" else "wall")
        walls.extend(made)
        for gap_kind, gap_id, p, q in holes:
            if gap_kind in ("door", "arch", "opening"):
                ways.append((p, q))
            if gap_kind == "window":
                walls.append(Wall(gap_id, p, q, "window", color))
            elif gap_kind == "door":
                info = door_info.get(gap_id, {})
                rooms = info.get("rooms", ["", ""])
                doors.append(Door(gap_id, p, q, open=bool(info.get("open", False)),
                                  locked=bool(info.get("locked", False)),
                                  color=_color(info.get("color"), (0.55, 0.36, 0.2)),
                                  rooms=(str(rooms[0]), str(rooms[1]))))
            # "arch", "opening" and "gate": an open gap
    mirrors = [Mirror(str(m["id"]), _pair(m["a"]), _pair(m["b"]), float(m.get("z0", 0.2)), float(m.get("z1", 2.0)),
                      bool(m.get("covered", False)), _pair(m.get("front", [0.0, -1.0])))
               for m in data.get("mirrors", [])]
    furniture = []
    for f in data.get("furniture", []):
        furniture.append(Furniture(
            str(f["id"]), str(f["kind"]), [tuple(float(v) for v in b) for b in f["boxes"]],
            color=_color(f.get("color")), surface=float(f["surface"]) if f.get("surface") is not None else None,
            seat=_tuple(f.get("seat")), bed=_tuple(f.get("bed")), approach=_tuple(f.get("approach")),
            drink=bool(f.get("drink", False)), fire=bool(f.get("fire", False)), lit=bool(f.get("lit", False)),
            seats=[tuple(float(v) for v in s) for s in f.get("seats", [])],
            screen=_tuple(f.get("screen")), stove=bool(f.get("stove", False)),
            opens=bool(f.get("opens", str(f["kind"]) == "fridge")), open=bool(f.get("open", False))))
    zones = [Zone(str(z["name"]), tuple(float(v) for v in z["rect"]), indoor=bool(z.get("indoor", True)),
                  daylight=float(z.get("daylight", 0.7)), floor=_color(z.get("floor_color"), (0.62, 0.48, 0.32)))
             for z in data.get("zones", [])]
    things = []
    for t in data.get("things", []):
        things.append(ThingSpec(
            str(t["id"]), str(t["kind"]), str(t.get("on", "floor")), _pair(t["at"]), float(t.get("size", 0.1)),
            _color(t.get("color")), movable=bool(t.get("movable", True)), food=float(t.get("food", 0.0)),
            container=bool(t.get("container", False)), lid=bool(t.get("lid", False)),
            open=bool(t.get("open", True)), label=str(t.get("label", "")), light=float(t.get("light", 0.0)),
            lit=bool(t.get("lit", False)), title=str(t.get("title", "")), home=str(t.get("home", "")),
            ingredient=float(t.get("ingredient", 0.0))))
    waypoints = {str(k): _pair(v) for k, v in data.get("waypoints", {}).items()}
    edges = [(str(a), str(b)) for a, b in data.get("edges", [])]
    zone_waypoints: Dict[str, List[str]] = {}
    explicit = data.get("zone_waypoints")
    for zone in zones:
        if zone.name in zone_waypoints:
            continue                          # a room drawn as several rectangles
        if isinstance(explicit, dict) and zone.name in explicit:
            zone_waypoints[zone.name] = [str(n) for n in explicit[zone.name]]
            continue
        # A waypoint belongs to the room it is inside (one on a boundary — a doorway — to
        # neither), as the designed house's lists have it.
        names = []
        for name, (x, y) in waypoints.items():
            if name in HIDDEN_WAYPOINTS:
                continue
            if any(z.name == zone.name and z.rect[0] + 1e-6 < x < z.rect[2] - 1e-6
                   and z.rect[1] + 1e-6 < y < z.rect[3] - 1e-6 for z in zones):
                names.append(name)
        zone_waypoints[zone.name] = names
    # Rooms a household's routines name that this house calls something else.
    for alias, target in dict(data.get("room_aliases", {})).items():
        if alias not in zone_waypoints and target in zone_waypoints:
            zone_waypoints[str(alias)] = list(zone_waypoints[target])
    spawn = {str(k): (float(v[0]), float(v[1]), float(v[2])) for k, v in data.get("spawn", {}).items()}
    bounds = tuple(float(v) for v in data.get("bounds", (-3.0, -8.0, 15.0, 8.0)))
    info = {"name": str(data.get("name", "designed")), "source": data.get("source", {})}
    lights = [Light(str(spec["id"]), str(spec.get("kind", "ceiling lamp")), str(spec["room"]), _pair(spec["at"]),
                    z=float(spec.get("z", 2.3)), switch=_pair(spec.get("switch", spec["at"])),
                    light=float(spec.get("light", 0.8)), lit=bool(spec.get("lit", False)),
                    color=_color(spec.get("color"), (0.95, 0.92, 0.85)))
              for spec in data.get("lights", [])]
    lights += room_lights(zones, ways, lights, float(data.get("wall_height", 2.6)))
    return Place(walls, doors, mirrors, furniture, zones, things, waypoints, edges, zone_waypoints, spawn,
                 gate=_pair(data.get("gate", (6.0, -8.0))), away=_pair(data.get("away", (6.0, -9.0))),
                 bounds=bounds, name=str(data.get("name", "designed")), spots=dict(data.get("spots", {})),
                 info=info, lights=lights)


def _zone_name_at(zones: List[Zone], x: float, y: float) -> str:
    for zone in zones:
        if zone.contains(x, y):
            return zone.name
    return "away"


def room_lights(zones: List[Zone], ways, given: List[Light], wall_height: float = 2.6) -> List[Light]:
    """A ceiling lamp for each indoor room the house gives none (an imported home: a scan has
    no lamps): over the middle of the room's largest rectangle, hanging ``LAMP_DROP`` below
    the ceiling, its switch beside the room's first doorway (``ways``: each door, arch or
    opening's ends, in the file's order), 0.25 m along the wall past the opening on the
    first side that is in the room, 0.12 m off the wall; under the lamp if the room has no
    doorway. The realistic world's ``layout.gd`` makes the same lamps."""
    lit_rooms = {light.room for light in given}
    biggest: Dict[str, Zone] = {}
    order: List[str] = []
    for zone in zones:
        if not zone.indoor or zone.name in lit_rooms:
            continue
        if zone.name not in biggest:
            order.append(zone.name)
            biggest[zone.name] = zone
        else:
            x0, y0, x1, y1 = zone.rect
            bx0, by0, bx1, by1 = biggest[zone.name].rect
            if (x1 - x0) * (y1 - y0) > (bx1 - bx0) * (by1 - by0):
                biggest[zone.name] = zone
    out = []
    for name in order:
        x0, y0, x1, y1 = biggest[name].rect
        at = (round(0.5 * (x0 + x1), 4), round(0.5 * (y0 + y1), 4))
        switch = at
        for p, q in ways:
            length = math.hypot(q[0] - p[0], q[1] - p[1])
            if length < 1e-9:
                continue
            ux, uy = (q[0] - p[0]) / length, (q[1] - p[1]) / length
            mx, my = 0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])
            found = None
            for nx, ny in ((-uy, ux), (uy, -ux)):
                if _zone_name_at(zones, mx + 0.3 * nx, my + 0.3 * ny) != name:
                    continue
                for ex, ey, sign in ((q[0], q[1], 1.0), (p[0], p[1], -1.0)):
                    sx = round(ex + sign * 0.25 * ux + 0.12 * nx, 4)
                    sy = round(ey + sign * 0.25 * uy + 0.12 * ny, 4)
                    if _zone_name_at(zones, sx, sy) == name:
                        found = (sx, sy)
                        break
                if found is not None:
                    break
            if found is not None:
                switch = found
                break
        out.append(Light(name.replace(" ", "_") + "_light", "ceiling lamp", name, at,
                         z=round(wall_height - LAMP_DROP, 4), switch=switch))
    return out
