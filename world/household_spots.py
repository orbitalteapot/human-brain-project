"""Where the household's routines happen, in any house.

The routines and goals in ``world/household.json`` were written for the designed house:
they name its spots (the porch, the kitchen, the hearth, the front door, the stove, the
sofa, the garden). An imported home (``docs/houses.md``) has its own rooms and furniture,
and some of those spots not at all. ``HouseholdSpots`` says, for every spot the routines
and goals name, what stands in for it in this house:

* the spot itself, where the house has it under that name (the designed house, varied or
  not: every one, so its routines are exactly as written);
* what it *is* in the designed house, found here under another name: the door to the
  outside for ``front_door``, a fireplace for ``hearth``, the stove, a sofa (or another
  seat) for ``sofa``, the same kind of thing for a thing;
* for a room's waypoint (``kitchen``, ``study``, ``living``...), the first waypoint of the
  room this house calls by that name (its ``room_aliases``: no kitchen here, the living
  room is the kitchen);
* outside (the porch, the garden) only if a door leads there; a home scanned without its
  front door is entered and left by ``entrance``, the waypoint inside nearest the gate,
  as if by a door the scan did not see;
* nothing (None) when the house has nothing like it: a step that needs it is left out of
  the routine, and so is a line about it (a ``say`` step may name, as its third element,
  the spot it is about: "There, the fire is lit" only where there is a hearth). A goal
  that needs it is refused, saying so.

``adapt_plans`` gives the world's plans for its house; ``adapt_steps`` a goal's steps.
``report`` says what each role's spots became (the importer prints it; ``tests/
test_houses.py`` checks the household lives a day in each sample import).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

#: Step kinds and which of their arguments name a spot (by position).
SPOT_ARGS = {"goto": (1,), "face": (1,), "sit": (1,), "rest": (1,), "fetch": (1,), "put": (1, 2),
             "give": (1,), "open": (1,), "close": (1,), "lock": (1,), "unlock": (1,), "shut": (1,),
             "verb": (2,)}
#: Waypoints the routines reach that are the world's own comings and goings.
COMINGS = ("gate", "away")

_DESIGNED = None


def designed():
    """The designed house (``world.place.default_place``): what each name *is*."""
    global _DESIGNED
    if _DESIGNED is None:
        from .place import default_place

        _DESIGNED = default_place()
    return _DESIGNED


def _outdoors(place, x: float, y: float) -> bool:
    zone = place.zone(place.zone_at(x, y))
    return zone is None or not zone.indoor


class HouseholdSpots:
    """The household's spots in one world's house (see the module)."""

    def __init__(self, world):
        self.world = world
        self.cache: Dict[str, Tuple[Optional[str], bool]] = {}
        self.door_out = self._door_out()
        self.entrance = self._entrance()
        self.dropped: Dict[str, List[str]] = {}       # plan -> the steps left out of it, said

    # ------------------------------------------------------------ the house --
    def _door_out(self) -> Optional[str]:
        """The door to the outside: the one the house's spots name, else a door with an
        outdoor room on one side (the designed house's front door: hall and garden)."""
        world, place = self.world, self.world.place
        named = place.spots.get("front_door") if isinstance(place.spots, dict) else None
        if isinstance(named, dict) and named.get("id") in world.doors:
            return str(named["id"])
        if "front_door" in world.doors:
            return "front_door"
        outdoor = {z.name for z in place.zones if not z.indoor} | {"", "outside", "away"}
        for door in world.doors.values():
            if any(room in outdoor for room in getattr(door, "rooms", ("", ""))[:2]) and \
                    any(room not in outdoor for room in door.rooms[:2]):
                return door.id
        return None

    def _entrance(self) -> str:
        """Where people come in and go out: the gate when a door leads outside, else the
        waypoint inside nearest the gate."""
        place = self.world.place
        if self.door_out is not None:
            return "gate"
        gx, gy = place.gate
        rooms = {z.name for z in place.zones if z.indoor}         # its own rooms, not the aliases
        listed = {n for room, names in place.zone_waypoints.items() if room in rooms for n in names}
        inside = [(round(math.hypot(x - gx, y - gy), 2), name) for name, (x, y) in place.waypoints.items()
                  if name in listed and name not in COMINGS and not _outdoors(place, x, y)]
        return min(inside)[1] if inside else "gate"

    @property
    def outside(self) -> bool:
        """Whether people can walk out into the garden (a door leads there)."""
        return self.door_out is not None

    # ------------------------------------------------------------ one spot --
    def spot(self, name) -> Tuple[Optional[str], bool]:
        """(what stands in for ``name`` here, or None; whether it is the same spot or the
        same kind of spot, rather than a stand-in elsewhere)."""
        if not isinstance(name, str):
            return name, True                          # a point, (x, y)
        if name not in self.cache:
            self.cache[name] = self._find(name)
        return self.cache[name]

    def _find(self, name: str) -> Tuple[Optional[str], bool]:
        """What stands in for the spot ``name`` here, worked out once (``spot`` caches it),
        and whether it is the same spot or the same kind of spot. In order: a name this world
        already has (a body, a door, furniture, a thing, a waypoint); the world's comings and
        goings; then what the name is in the designed house (a door to the outside, a piece of
        furniture, a room's waypoint, a kind of thing) and its like here. None when nothing
        here is like it."""
        world, place = self.world, self.world.place
        if name in ("floor", "self") or name in world.agents or name in world.names:
            return name, True
        if name in world.doors or name in world.furniture or name in world.things \
                or any(spec.id == name for spec in place.things):
            return name, True
        if name in COMINGS:
            return (name, True) if self.outside or name == "away" else (self.entrance, False)
        if name in place.waypoints:
            x, y = place.waypoints[name]
            if _outdoors(place, x, y) and not self.outside:
                return self.entrance, False            # the garden, with no door to it
            return name, True
        house = designed()
        door = next((d for d in house.doors if d.id == name), None)
        if door is not None:
            outside = any(not (house.zone(r) and house.zone(r).indoor) for r in door.rooms[:2])
            return (self.door_out, True) if outside and self.door_out else (None, False)
        furn = next((f for f in house.furniture if f.id == name), None)
        if furn is not None:
            return self._like(furn)
        if name in house.waypoints:
            x, y = house.waypoints[name]
            room = house.zone_at(x, y)
            if _outdoors(house, x, y):
                if not self.outside:
                    return self.entrance, False
                names = [n for n in place.zone_waypoints.get(room, []) if n in place.waypoints]
                return (names[0], True) if names else ("gate", False)
            names = [n for n in place.zone_waypoints.get(room, []) if n in place.waypoints]
            if names:
                return names[0], place.zone(room) is not None
            return self._nearest_room(), False
        spec = next((s for s in house.things if s.id == name), None)
        if spec is not None:
            same = next((t.id for t in world.things.values() if t.kind == spec.kind), None)
            return (same, True) if same else (None, False)
        return None, False

    def _like(self, furn) -> Tuple[Optional[str], bool]:
        """Furniture here that does what ``furn`` does in the designed house."""
        pieces = list(self.world.furniture.values())
        for test in (lambda f: furn.fire and f.fire, lambda f: furn.stove and f.stove,
                     lambda f: furn.screen is not None and f.screen is not None,
                     lambda f: furn.drink and f.drink, lambda f: f.kind == furn.kind):
            found = [f for f in pieces if test(f)]
            if found:
                return found[0].id, True
        if furn.seat is not None:                      # the sofa: another seat, in the living room first
            seats = [f for f in pieces if f.seat is not None and f.id != "bed"]
            living = set(self.world.place.zone_waypoints.get("living room", []))
            seats.sort(key=lambda f: (self._room_of(f) not in self._rooms_of(living), f.bed is None))
            if seats:
                return seats[0].id, True
        if furn.surface is not None and furn.fire is False and not furn.stove:
            tops = [f for f in pieces if f.surface is not None and not f.stove and f.bed is None]
            if tops:
                return tops[0].id, False
        return None, False

    def _room_of(self, furn) -> str:
        return self.world.place.zone_at(*furn.center)

    def _rooms_of(self, waypoints) -> set:
        place = self.world.place
        return {place.zone_at(*place.waypoints[n]) for n in waypoints if n in place.waypoints}

    def _nearest_room(self) -> Optional[str]:
        place = self.world.place
        for room in ("living room", "kitchen", "hall"):
            names = [n for n in place.zone_waypoints.get(room, []) if n in place.waypoints]
            if names:
                return names[0]
        return self.entrance

    def bed(self, name: Optional[str]) -> Optional[str]:
        """A person's own place to sleep here (their card's ``bed``): somewhere to lie
        that is not the being's bed."""
        if not name:
            return None
        found, _ = self.spot(name)
        furn = self.world.furniture.get(found) if found else None
        if furn is not None and furn.bed is not None:
            return found
        others = [f.id for f in self.world.furniture.values() if f.bed is not None and f.id != "bed"]
        return others[0] if others else None

    # ------------------------------------------------------------ steps --
    def adapt_steps(self, steps: List[tuple]) -> Tuple[List[tuple], List[str]]:
        """``steps`` for this house: names mapped, and what cannot be done here left out
        (returned as the names it lacked)."""
        out: List[tuple] = []
        missing: List[str] = []
        for step in steps:
            step = tuple(step)
            kind = step[0] if step else ""
            if kind == "say":
                about = step[2] if len(step) > 2 else None
                if about is not None and not self.spot(about)[1]:
                    missing.append(str(about))
                    continue
                out.append(step)
                continue
            if kind == "fire":
                hearth, _ = self.spot("hearth")
                if hearth is None:
                    missing.append("hearth")
                    continue
                out.append(step if hearth == "hearth" else (step[0], step[1], hearth))
                continue
            if kind == "rest" and len(step) > 1:
                bed = self.bed(step[1])
                if bed is None:
                    missing.append(str(step[1]))
                    continue
                out.append((kind, bed) + step[2:])
                continue
            changed = list(step)
            lacking = None
            for index in SPOT_ARGS.get(kind, ()):
                if index >= len(step) or not isinstance(step[index], str) or step[index].startswith(("$", "@")):
                    continue
                found, _ = self.spot(step[index])
                if found is None:
                    lacking = step[index]
                    break
                changed[index] = found
            if lacking is not None:
                missing.append(str(lacking))
                continue
            out.append(tuple(changed))
        return out, missing

    def adapt_plans(self, plans: Dict[str, Tuple[bool, str, List[tuple]]]) -> Dict[str, Tuple[bool, str, List[tuple]]]:
        """The world's plans for this house; where the house is the designed one (every
        spot under its own name), the plans exactly as written."""
        out = {}
        for name, (present, where, steps) in plans.items():
            adapted, missing = self.adapt_steps(list(steps))
            found, _ = self.spot(where)
            if missing:
                self.dropped[name] = missing
            out[name] = (present, found if found is not None else self.entrance, adapted)
        return out

    def report(self) -> Dict[str, object]:
        """What the routines' spots became in this house: ``spots`` (a name -> what stands
        in for it; "... (instead)" when it is elsewhere, None when there is nothing like
        it), and the steps each plan leaves out (``left_out``)."""
        from .people import plans_of

        names = set()
        for _, (_, where, steps) in plans_of(self.world.household).items():
            names.add(where)
            for step in steps:
                for index in SPOT_ARGS.get(step[0], ()):
                    if index < len(step) and isinstance(step[index], str):
                        names.add(step[index])
                if step[0] == "fire":
                    names.add("hearth")
                if step[0] == "rest" and len(step) > 1:
                    names.add(step[1])
        mapped = {}
        for name in sorted(names):
            found, same = self.spot(name)
            if found != name:
                mapped[name] = found if same or found is None else f"{found} (instead)"
        return {"door_out": self.door_out, "entrance": self.entrance, "spots": mapped,
                "left_out": {k: v for k, v in sorted(self.dropped.items())}}
