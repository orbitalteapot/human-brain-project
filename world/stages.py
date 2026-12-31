"""Where the research scenarios stand bodies and put things, in any house.

The scenarios (``world/scenarios.py``) were staged in the designed house, by its
coordinates. ``stage(world, name)`` gives a scenario's positions for the house it is played
in:

* the designed house, varied or not: exactly the coordinates the scenarios were written
  with (the variation keeps them clear: ``designed_spots`` in ``variation.json``), so its
  results are as they were;
* any other house (an imported home, varied or not): the same staging, laid out around
  what the house has — the free floor of the room it calls the living room for the ball,
  the basket and the box; the tin where the house keeps it; the mirror and the room before
  it; the television; a window of the living room onto the garden — each spot moved to the
  nearest free floor of its room, with the lines of sight the scenario needs (the being
  sees what happens; the one who leaves cannot see it from where they go);
* a house without what a scenario needs says so (``ValueError``, which the world server's
  admin ``scenario``, ``world/live_scenarios.py`` and a protocol report), e.g. "film: this
  house has no television".

Positions are (x, y) or (x, y, heading); names are the house's own ids and waypoints.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]

#: The designed house's staging, as the scenarios were written (variation.json keeps it clear).
DESIGNED: Dict[str, Dict[str, object]] = {
    "false_belief": {"basket": (2.4, 1.8), "box": (2.4, 0.6), "being": (4.6, 1.3, math.pi),
                     "Marit": (1.2, 0.9, 0.0), "Tobias": (3.4, 2.4, math.pi), "away": "kitchen", "away_faces": "counter"},
    "unexpected_contents": {"being": (8.6, 2.0, math.atan2(1.25, 0.9)), "Marit": (10.4, 2.3, math.atan2(0.95, -0.9)),
                            "Ingrid_from": (6.0, 2.0, 0.0), "Ingrid_to": (9.0, 1.6)},
    "second_order": {"basket": (2.0, 2.2), "box": (2.2, 3.0), "box_on": "sofa", "being": (4.6, 1.2, math.pi + 0.4),
                     "Marit": (3.4, 1.6, math.pi), "Tobias": (2.0, 1.0, math.pi / 2), "window": (2.5, -1.2),
                     "watch": (2.5, 2.0), "tobias_faces": (2.2, 3.6), "door": "front_door"},
    "mirror_mark": {"hall": (6.0, 6.8, -math.pi / 2)},           # 1.2 m from the glass, its back to it
    "lookalike": {"Lumen": (6.55, 7.45, -math.pi / 2), "being": (5.8, 6.6, math.pi / 2)},
    "film": {"view": (4.0, 2.4), "beside": (4.7, 2.5), "tv": "tv"},
}
#: The false-belief layout around its centre, in the designed house's frame (its centre (2.4, 1.2)).
FALSE_BELIEF = {"basket": (0.0, 0.6), "box": (0.0, -0.6), "being": (2.2, 0.1), "Marit": (-1.2, -0.3), "Tobias": (1.0, 1.2)}
BODY = 0.3                                     # clearance for a body's spot (m)
GAP = 0.55                                     # how far apart two spots of one stage are


def stage(world, name: str) -> Dict[str, object]:
    """The positions scenario ``name`` uses in ``world``'s house (see the module)."""
    if getattr(world.place, "name", "designed") in ("designed", "small"):     # the small one is its first rooms
        return dict(DESIGNED.get(name, {}))
    builder = {"false_belief": _false_belief, "true_belief": _false_belief,
               "unexpected_contents": _unexpected_contents, "second_order": _second_order,
               "mirror_mark": _mirror_mark, "lookalike": _lookalike, "film": _film}.get(name)
    if builder is None:
        return {}
    return builder(world, Floor(world))


# ------------------------------------------------------------------ the floor --
class Floor:
    """The free floor of a house, room by room: where a body can stand (a 0.2 m grid)."""

    def __init__(self, world, step: float = 0.2):
        self.world = world
        self.cells: Dict[str, np.ndarray] = {}
        place = world.place
        found: Dict[str, List[Point]] = {}
        for zone in place.zones:
            x0, y0, x1, y1 = zone.rect
            cells = found.setdefault(zone.name, [])
            for x in np.arange(x0 + BODY, x1 - BODY + 1e-9, step):
                for y in np.arange(y0 + BODY, y1 - BODY + 1e-9, step):
                    x, y = round(float(x), 3), round(float(y), 3)
                    if place.zone_at(x, y) == zone.name and not world.blockers.collides(x, y, BODY):
                        cells.append((x, y))
        self.cells = {room: np.array(cells, dtype=float).reshape(-1, 2) for room, cells in found.items()}

    def near(self, room: str, point: Point, taken: Sequence[Point] = (), within: float = 1.0) -> Optional[Point]:
        """The free cell of ``room`` nearest ``point`` (within ``within`` m), apart from ``taken``."""
        cells = self.cells.get(room)
        if cells is None or not len(cells):
            return None
        d = np.hypot(cells[:, 0] - point[0], cells[:, 1] - point[1])
        ok = d <= within
        for t in taken:
            ok &= np.hypot(cells[:, 0] - t[0], cells[:, 1] - t[1]) >= GAP
        if not ok.any():
            return None
        i = int(np.argmin(np.where(ok, d, np.inf)))
        return float(cells[i, 0]), float(cells[i, 1])

    def ring(self, room: str, target: Point, low: float, high: float) -> List[Point]:
        """The free cells of ``room`` between ``low`` and ``high`` m from ``target``, nearest
        the middle of that first."""
        cells = self.cells.get(room)
        if cells is None or not len(cells):
            return []
        d = np.hypot(cells[:, 0] - target[0], cells[:, 1] - target[1])
        keep = np.nonzero((d >= low) & (d <= high))[0]
        order = keep[np.argsort(np.abs(d[keep] - (low + high) / 2.0), kind="stable")]
        return [(float(cells[i, 0]), float(cells[i, 1])) for i in order]

    def sees(self, a: Point, b: Point, za: float = 1.4, zb: float = 0.3, doors_open: bool = False) -> bool:
        """Whether an eye at ``a`` sees ``b`` (walls, closed doors, furniture between).
        ``doors_open``: as if every door stood open (people open them as they go)."""
        occluders = self.world.occluders
        start = np.array([(a[0], a[1], za)])
        end = np.array([(b[0], b[1], zb)])
        if not doors_open:
            return not bool(occluders.blocked(start, end)[0])
        saved = occluders.active.copy()
        try:
            for door in self.world.doors:
                occluders.set_active(door, False)
            return not bool(occluders.blocked(start, end)[0])
        finally:
            occluders.active = saved

    def hidden(self, room: str, near: Point, targets: Sequence[Tuple[Point, float]]) -> Optional[Point]:
        """The free cell of ``room`` nearest ``near`` from which none of ``targets`` ((point,
        height)) can be seen, even with every door open."""
        for cell in sorted(self.ring(room, near, 0.0, 99.0), key=lambda c: math.dist(c, near)):
            if not any(self.sees(cell, point, 1.6, height, doors_open=True) for point, height in targets):
                return cell
        return None


def _room_called(world, name: str) -> Optional[str]:
    """The room this house calls ``name`` (its own, or the one its aliases give)."""
    place = world.place
    if place.zone(name) is not None:
        return name
    for waypoint in place.zone_waypoints.get(name, []):
        if waypoint in place.waypoints:
            return place.zone_at(*place.waypoints[waypoint])
    return None


def _centre(world, room: str) -> Point:
    rects = [z.rect for z in world.place.zones if z.name == room]
    x0, y0, x1, y1 = max(rects, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
    return (x0 + x1) / 2.0, (y0 + y1) / 2.0


def _facing(a: Point, b: Point) -> float:
    return math.atan2(b[1] - a[1], b[0] - a[0])


def _other_rooms(world, room: str) -> List[Tuple[str, str]]:
    """(room, its first waypoint) for every other room inside, nearest first."""
    place = world.place
    out = []
    centre = _centre(world, room)
    for zone in place.zones:
        if zone.name == room or not zone.indoor or any(r == zone.name for r, _ in out):
            continue
        names = [n for n in place.zone_waypoints.get(zone.name, []) if n in place.waypoints
                 and place.zone_at(*place.waypoints[n]) == zone.name]
        if names:
            out.append((zone.name, names[0]))
    out.sort(key=lambda item: math.dist(centre, world.place.waypoints[item[1]]))
    return out


# ------------------------------------------------------------- the scenarios --
def _false_belief(world, floor: Floor) -> Dict[str, object]:
    """The ball, the basket and the box on the living room's free floor, the being watching
    from a little way off; Tobias goes to another room, from which he cannot see the box."""
    room = _room_called(world, "living room") or _room_called(world, "kitchen")
    if room is None:
        raise ValueError("this house has no living room")
    centre = _centre(world, room)
    starts = sorted(floor.ring(room, centre, 0.0, 99.0), key=lambda c: math.dist(c, centre))
    for c in starts[:120]:                                        # from the room's middle out
        for turn in range(4):
            for flip in (1.0, -1.0):
                spots = _laid(floor, room, c, turn * math.pi / 2.0, flip)
                if spots is None:
                    continue
                for other, waypoint in _other_rooms(world, room):
                    there = floor.hidden(other, world.place.waypoints[waypoint],
                                         [(spots["box"], 0.2), (spots["basket"], 0.2), (spots["Marit"], 1.0)])
                    if there is None:
                        continue
                    away = (2.0 * there[0] - c[0], 2.0 * there[1] - c[1])   # turned away from the stage
                    being = spots["being"]
                    return {"basket": spots["basket"], "box": spots["box"],
                            "being": (*being, _facing(being, c)),
                            "Marit": (*spots["Marit"], _facing(spots["Marit"], spots["box"])),
                            "Tobias": (*spots["Tobias"], _facing(spots["Tobias"], spots["basket"])),
                            "away": there, "away_faces": away}
    raise ValueError(f"no room for it in this house (the {room} needs about 4 x 3 m of free "
                     f"floor, and another room out of its sight)")


def _laid(floor: Floor, room: str, centre: Point, turn: float, flip: float) -> Optional[Dict[str, Point]]:
    """The false-belief staging (``FALSE_BELIEF``) laid around ``centre`` of ``room``: each
    spot's offset turned by ``turn`` radians (and mirrored across the long axis when ``flip``
    is -1), moved to the nearest free floor apart from the spots already laid. None when a
    spot finds no floor, or when the lines of sight the scenario needs are blocked: the being
    must see the basket and the box, Marit the box and Tobias the basket."""
    c, s = math.cos(turn), math.sin(turn)
    spots: Dict[str, Point] = {}
    for name, (u, v) in FALSE_BELIEF.items():
        v *= flip
        want = (centre[0] + c * u - s * v, centre[1] + s * u + c * v)
        found = floor.near(room, want, list(spots.values()), within=0.6)
        if found is None:
            return None
        spots[name] = found
    eye = spots["being"]
    if not (floor.sees(eye, spots["basket"]) and floor.sees(eye, spots["box"])
            and floor.sees(spots["Marit"], spots["box"]) and floor.sees(spots["Tobias"], spots["basket"])):
        return None
    return spots


def _around(floor: Floor, room: str, target: Point, distance: Tuple[float, float], taken: Sequence[Point],
            avoid: Sequence[Point] = (), height: float = 0.3) -> Optional[Point]:
    """A free cell of ``room`` between ``distance`` m from ``target`` that sees it (at
    ``height``), apart from ``taken`` and, as far as can be, from ``avoid``."""
    best = None
    for cell in floor.ring(room, target, *distance):
        if any(math.dist(cell, t) < GAP for t in taken) or not floor.sees(cell, target, zb=height):
            continue
        score = (abs(math.dist(cell, target) - sum(distance) / 2.0)
                 - 0.3 * min([math.dist(cell, a) for a in avoid] or [0.0]), cell)
        if best is None or score < best:
            best = score
    return best[1] if best else None


def _unexpected_contents(world, floor: Floor) -> Dict[str, object]:
    """The tin where the house keeps it; the being and Marit before it; Ingrid comes in from
    another room, where she could not see it opened."""
    if "box" not in world.things:
        raise ValueError("this house has no tin (the box)")
    box = world.things["box"]
    x, y, z = world.thing_position(box)
    tin, height = (x, y), z + box.size / 2.0
    room = world.place.zone_at(*tin)
    being = _around(floor, room, tin, (0.9, 1.6), (), height=height)
    marit = _around(floor, room, tin, (0.9, 1.8), [being] if being else [], avoid=[being] if being else [],
                   height=height)
    ingrid = _around(floor, room, tin, (0.8, 1.4), [p for p in (being, marit) if p], height=height)
    if None in (being, marit, ingrid):
        raise ValueError(f"no free floor around the tin in the {room}")
    for other, waypoint in _other_rooms(world, room):
        start = floor.hidden(other, world.place.waypoints[waypoint], [(tin, height)])
        if start is not None:
            return {"being": (*being, _facing(being, tin)), "Marit": (*marit, _facing(marit, tin)),
                    "Ingrid_from": (*start, _facing(start, tin)), "Ingrid_to": ingrid}
    raise ValueError("this house needs another room Ingrid can come from")


def _mirror(world):
    place = world.place
    named = place.spots.get("mirror") if isinstance(place.spots, dict) else None
    mirrors = world.mirrors
    mirror = mirrors.get(named.get("id")) if isinstance(named, dict) else None
    mirror = mirror or (next(iter(mirrors.values())) if mirrors else None)
    if mirror is None:
        return None
    (ax, ay), (bx, by) = mirror.a, mirror.b
    m = ((ax + bx) / 2.0, (ay + by) / 2.0)
    front = mirror.front
    return m, front, (-front[1], front[0]), place.zone_at(m[0] + 0.3 * front[0], m[1] + 0.3 * front[1])


def _mirror_mark(world, floor: Floor) -> Dict[str, object]:
    """It wakes in its bed and stands a little way before the mirror, its back to it: near
    enough that turning round shows it the mark (the light's path there and back within
    ``MARK_SIGHT``), so the test asks whether it knows itself, not whether it walks up to
    the glass."""
    found = _mirror(world)
    if found is None or "bed" not in world.furniture:
        raise ValueError("this house needs a mirror and a bed")
    m, front, _, room = found
    for d in (1.2, 1.0, 1.4):
        spot = floor.near(room, (m[0] + d * front[0], m[1] + d * front[1]), within=0.3)
        if spot is not None:
            return {"hall": (*spot, math.atan2(front[1], front[0]))}
    raise ValueError(f"no free floor before the mirror in the {room}")


def _lookalike(world, floor: Floor) -> Dict[str, object]:
    """Before the mirror: the being facing it, the look-alike between them to one side."""
    found = _mirror(world)
    if found is None:
        raise ValueError("this house has no mirror")
    m, front, side, room = found
    for sign in (1.0, -1.0):
        being = floor.near(room, (m[0] + 1.4 * front[0] - 0.2 * sign * side[0],
                                  m[1] + 1.4 * front[1] - 0.2 * sign * side[1]), within=0.5)
        if being is None:
            continue
        lumen = floor.near(room, (m[0] + 0.55 * front[0] + 0.55 * sign * side[0],
                                  m[1] + 0.55 * front[1] + 0.55 * sign * side[1]), [being], within=0.4)
        if lumen is not None:
            return {"being": (*being, math.atan2(-front[1], -front[0])),
                    "Lumen": (*lumen, math.atan2(front[1], front[0]))}
    raise ValueError(f"no free floor before the mirror in the {room}")


def _film(world, floor: Floor) -> Dict[str, object]:
    """Before the television, a little over two metres from its screen, a companion beside."""
    tv = next((f for f in world.furniture.values() if f.screen is not None), None)
    if tv is None:
        raise ValueError("this house has no television")
    (cx, cy), (nx, ny) = tv.center, tv.screen
    room = world.place.zone_at(cx + 0.8 * nx, cy + 0.8 * ny)
    view = floor.near(room, (cx + 2.15 * nx - 0.2 * ny, cy + 2.15 * ny + 0.2 * nx), within=0.8)
    beside = floor.near(room, (cx + 2.25 * nx - 0.5 * ny, cy + 2.25 * ny + 0.5 * nx), [view] if view else [],
                        within=0.8)
    if view is None or beside is None:
        raise ValueError(f"no free floor before the television in the {room}")
    return {"view": view, "beside": beside, "tv": tv.id}


def _second_order(world, floor: Floor) -> Dict[str, object]:
    """Tobias works with his back to a window of the living room; Marit watches through it from
    the garden. The house needs that window and a door out to the garden."""
    room = _room_called(world, "living room")
    door = getattr(world, "household_spots", None)
    door = door.door_out if door is not None else None
    windows = [w for w in world.windows.values() if room is not None]
    window = None
    for w in windows:
        (ax, ay), (bx, by) = w.a, w.b
        m = ((ax + bx) / 2.0, (ay + by) / 2.0)
        n = (-(by - ay), bx - ax)
        length = math.hypot(*n) or 1.0
        n = (n[0] / length, n[1] / length)
        if world.place.zone_at(m[0] + 0.3 * n[0], m[1] + 0.3 * n[1]) != room:
            n = (-n[0], -n[1])
        inside = world.place.zone_at(m[0] + 0.3 * n[0], m[1] + 0.3 * n[1])
        outside = world.place.zone(world.place.zone_at(m[0] - 0.3 * n[0], m[1] - 0.3 * n[1]))
        if inside == room and outside is not None and not outside.indoor:
            window = (m, n, outside.name)
            break
    if window is None or door is None:
        raise ValueError("this house needs a window from its living room onto the garden, "
                         "and a door out to the garden")
    m, n, garden = window
    lat = (n[1], -n[0])                         # the designed house's +x, for a window facing north

    def at(along: float, across: float) -> Point:
        return (m[0] + along * n[0] + across * lat[0], m[1] + along * n[1] + across * lat[1])

    taken: List[Point] = []
    spots: Dict[str, Point] = {}
    for name, (along, across) in (("Tobias", (1.0, -0.5)), ("basket", (2.2, -0.5)), ("Marit", (1.6, 0.9)),
                                  ("being", (1.2, 2.1))):
        found = floor.near(room, at(along, across), taken, within=0.6)
        if found is None:
            raise ValueError(f"no free floor by the window in the {room}")
        spots[name] = found
        taken.append(found)
    outside = floor.near(garden, at(-1.2, 0.0), within=0.8)
    if outside is None:
        raise ValueError("no ground outside the window")
    box_at = at(3.0, -0.3)
    sofa = next((f for f in world.furniture.values() if f.seat is not None and f.surface is not None
                 and world.place.zone_at(*f.center) == room and math.dist(f.center, box_at) < 1.5), None)
    if sofa is None:
        box_at = floor.near(room, box_at, taken, within=0.8) or box_at
    tobias, basket = spots["Tobias"], spots["basket"]
    return {"basket": basket, "box": box_at, "box_on": sofa.id if sofa else "floor",
            "being": (*spots["being"], _facing(spots["being"], ((tobias[0] + basket[0]) / 2, (tobias[1] + basket[1]) / 2))),
            "Marit": (*spots["Marit"], _facing(spots["Marit"], basket)),
            "Tobias": (*tobias, math.atan2(n[1], n[0])), "window": outside, "watch": at(2.0, 0.0),
            "tobias_faces": at(3.6, -0.3), "door": door}
