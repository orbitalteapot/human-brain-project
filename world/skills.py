"""Skills: what a body does over time, as a robot's own controllers would do it.

A being decides at the level of skills — walk to something (``go_to``), grasp it
(``grab``), open a door — and its body carries them out (``docs/body.md``). How long each
takes, what it can reach and lift, and how often a grasp fails come from its body file
(``world/bodies.py``). The realistic world does the same in
``world/realistic/scripts/skills.gd``; ``tests/test_body_skills.py`` holds the two to it.

* **Timed skills.** A skill of ``s`` seconds takes ``round(s / TICK_SECONDS)`` ticks
  (counting the tick it was asked in); its result is in the observation after its last
  tick. While it runs the body is ``busy``: its own walking and turning are ignored, one
  further skill waits (``queued``) and any other is refused ("you are busy: ..."). The
  same verb for the same target again is just carrying on. ``stop`` ends the skill and
  forgets what waited. What it could already know is refused at once — out of reach, its
  hands full, too heavy — and what it only finds out by trying (a locked or stuck door,
  a grasp that slips) comes at the end.
* **go_to** (walk to a thing, a piece of furniture, a door or someone): a path on the floor
  plan round walls, furniture and floor things too tall to step over; through doors. It
  walks at the body's speed (time = distance / speed, plus turning on the spot), stops
  within reach of the target and turns to face it. It stops short at a closed door ("you
  stopped: the door is closed"), when someone stays in the way for a second, or when no
  way is left; "there is no way there" when none is found at all.
* An instant body (``human_adult``) does every skill but ``go_to`` within its tick, as the
  reference world always did, and nothing is left to chance.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from . import sensing
from .api import TICK_SECONDS
from .bodies import object_info
from .geometry import wrap

GRID = 0.1                     # metres per cell of the floor plan
WALL_MARGIN = 0.1              # beyond the body's radius: half a wall's thickness and a little room
FURNITURE_MARGIN = 0.05
CLOSED_DOOR_COST = 30.0        # cells: a closed door is on the way, at a price (it has to be opened)
STAND_OFF = 0.75               # a walk stops this share of the body's reach from its target
TURN_IN_PLACE = 0.5            # rad: further off its way than this, it turns on the spot first
FACE_TOLERANCE = 0.25          # rad: it has arrived once it faces its target this well
WAIT_TICKS = 5                 # someone in the way: it waits this long, then stops
MAX_EXPANSIONS = 150_000
#: What a busy body is still doing, in words ("you are busy: you are still ...").
DOING = {"go_to": "walking", "grab": "reaching for something", "put": "putting something down",
         "drop": "letting go", "give": "handing something over", "open": "opening something",
         "close": "closing something", "eat": "eating", "drink": "drinking", "sit": "sitting down",
         "lie": "lying down", "stand": "getting up", "touch": "reaching out", "point": "pointing",
         "wave": "waving", "read": "opening the book", "play": "starting to play", "cook": "cooking"}


# ------------------------------------------------------------------ the floor plan --
@dataclass
class Goal:
    """Where a walk ends: within ``stand_off`` of a point (minus ``size``), of a set of
    boxes, or of a segment."""

    kind: str                                   # point | boxes | segment
    x: float
    y: float
    size: float = 0.0                           # a point's own radius (a thing's half size)
    boxes: Sequence[Tuple[float, float, float, float]] = ()
    segment: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    stand_off: float = 0.8

    def distance(self, x: float, y: float) -> float:
        """How far (x, y) is from the goal: from the nearest of its boxes, from its segment,
        or from a point's edge (its centre less ``size``)."""
        if self.kind == "boxes":
            return min(_rect_distance(x, y, *b) for b in self.boxes)
        if self.kind == "segment":
            return _segment_distance(x, y, *self.segment)
        dx, dy = x - self.x, y - self.y
        return max(0.0, math.sqrt(dx * dx + dy * dy) - self.size)


# Distances as plain square roots (not math.hypot), so that both worlds compute the very
# same numbers and plan the very same paths (scripts/skills.gd).
def _segment_distance(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    t = 0.0 if l2 <= 1e-12 else min(max(((px - ax) * vx + (py - ay) * vy) / l2, 0.0), 1.0)
    dx, dy = px - (ax + t * vx), py - (ay + t * vy)
    return math.sqrt(dx * dx + dy * dy)


def _rect_distance(px: float, py: float, x0: float, y0: float, x1: float, y1: float) -> float:
    dx = max(x0 - px, 0.0, px - x1)
    dy = max(y0 - py, 0.0, py - y1)
    return math.sqrt(dx * dx + dy * dy)


class FloorPlan:
    """Where a body of ``radius`` can stand, on a ``GRID`` grid. Walls (windows and fences
    too) and furniture taller than it steps over are solid, grown by the radius and a
    margin; the cells of a doorway belong to its door: free when it is open, passable at
    ``CLOSED_DOOR_COST`` when it is closed (the walk is planned up to it, and stops there).
    """

    def __init__(self, walls: Sequence[Tuple[float, float, float, float]],
                 doors: Sequence[Tuple[str, float, float, float, float]],
                 boxes: Sequence[Tuple[float, float, float, float]],
                 bounds: Tuple[float, float, float, float], radius: float):
        x0, y0, x1, y1 = bounds
        self.x0, self.y0 = x0 - 0.5, y0 - 0.5
        self.nx = int(math.ceil((x1 - x0 + 1.0) / GRID))
        self.ny = int(math.ceil((y1 - y0 + 1.0) / GRID))
        self.radius = radius
        xs = self.x0 + (np.arange(self.nx) + 0.5) * GRID
        ys = self.y0 + (np.arange(self.ny) + 0.5) * GRID
        X, Y = np.meshgrid(xs, ys)
        solid = np.zeros((self.ny, self.nx), dtype=bool)
        grow = radius + WALL_MARGIN
        for ax, ay, bx, by in walls:
            solid |= _segment_grid(X, Y, ax, ay, bx, by) < grow
        for bx0, by0, bx1, by1 in boxes:
            dx = np.maximum(np.maximum(bx0 - X, 0.0), X - bx1)
            dy = np.maximum(np.maximum(by0 - Y, 0.0), Y - by1)
            solid |= np.sqrt(dx * dx + dy * dy) < radius + FURNITURE_MARGIN
        door = np.full((self.ny, self.nx), -1, dtype=np.int32)
        self.door_ids: List[str] = []
        for index, (door_id, ax, ay, bx, by) in enumerate(doors):
            self.door_ids.append(door_id)
            near = (_segment_grid(X, Y, ax, ay, bx, by) < grow) & ~solid
            door[near] = index
        self.solid = bytearray(solid.reshape(-1).astype(np.uint8).tobytes())
        self.door = door.reshape(-1).tolist()

    # ------------------------------------------------------------------ cells
    def cell(self, x: float, y: float) -> int:
        """The index of the cell (x, y) is in, clamped to the plan's edge."""
        i = min(max(int((x - self.x0) / GRID), 0), self.nx - 1)
        j = min(max(int((y - self.y0) / GRID), 0), self.ny - 1)
        return j * self.nx + i

    def centre(self, index: int) -> Tuple[float, float]:
        """The centre (x, y) of cell ``index``, in metres."""
        j, i = divmod(index, self.nx)
        return self.x0 + (i + 0.5) * GRID, self.y0 + (j + 0.5) * GRID

    def blocked(self, index: int, extra: Set[int]) -> bool:
        """Whether cell ``index`` cannot be walked through: solid, or one of the ``extra``
        cells (round small obstacles on the floor, ``discs``)."""
        return bool(self.solid[index]) or index in extra

    def discs(self, discs: Sequence[Tuple[float, float, float]]) -> Set[int]:
        """The cells a body of this radius cannot stand in round small obstacles
        ``(x, y, their radius)`` (things on the floor too tall to step over)."""
        out: Set[int] = set()
        for cx, cy, r in discs:
            grow = r + self.radius + FURNITURE_MARGIN
            i0, j0 = int((cx - grow - self.x0) / GRID), int((cy - grow - self.y0) / GRID)
            i1, j1 = int((cx + grow - self.x0) / GRID), int((cy + grow - self.y0) / GRID)
            for j in range(max(j0, 0), min(j1, self.ny - 1) + 1):
                for i in range(max(i0, 0), min(i1, self.nx - 1) + 1):
                    px, py = self.x0 + (i + 0.5) * GRID, self.y0 + (j + 0.5) * GRID
                    if math.sqrt((px - cx) * (px - cx) + (py - cy) * (py - cy)) < grow:
                        out.add(j * self.nx + i)
        return out

    def _free_near(self, start: int, extra: Set[int], cells: int = 8) -> Optional[int]:
        """The nearest free cell to ``start`` (it stands close to a wall, inside the
        margin the plan keeps from it)."""
        if not self.blocked(start, extra):
            return start
        sj, si = divmod(start, self.nx)
        best, best_d = None, None
        for j in range(max(sj - cells, 0), min(sj + cells, self.ny - 1) + 1):
            for i in range(max(si - cells, 0), min(si + cells, self.nx - 1) + 1):
                index = j * self.nx + i
                if self.blocked(index, extra):
                    continue
                d = (i - si) ** 2 + (j - sj) ** 2
                if best_d is None or d < best_d:
                    best, best_d = index, d
        return best

    # ------------------------------------------------------------------ search
    def plan(self, start: Tuple[float, float], goal: Goal, closed: Set[int],
             extra: Set[int] = frozenset()) -> Tuple[Optional[List[Tuple[float, float]]], bool]:
        """(waypoints from ``start`` to where ``goal`` is met, whether it is met there):
        A* over the grid (8 neighbours, no corner cutting; a closed door's cells cost
        ``CLOSED_DOOR_COST`` more), then shortened by line of sight. When no cell meets the
        goal, the waypoints lead as close as it gets (``False``); None when it cannot move."""
        first = self._free_near(self.cell(*start), extra)
        if first is None:
            return None, False
        nx, solid, door = self.nx, self.solid, self.door
        g_cost: Dict[int, float] = {first: 0.0}
        came: Dict[int, int] = {}
        heap = []
        cx, cy = self.centre(first)

        def h(x: float, y: float) -> float:
            dx, dy = x - goal.x, y - goal.y
            return max(0.0, math.sqrt(dx * dx + dy * dy) - goal.size - goal.stand_off) / GRID

        heapq.heappush(heap, (h(cx, cy), 0.0, first))
        best, best_d = first, goal.distance(cx, cy)
        reached = None
        expansions = 0
        done: Set[int] = set()
        diagonal = math.sqrt(2.0)
        while heap:
            _, g, index = heapq.heappop(heap)
            if index in done:
                continue
            done.add(index)
            x, y = self.centre(index)
            d = goal.distance(x, y)
            if d <= goal.stand_off:
                reached = index
                break
            if d < best_d:
                best, best_d = index, d
            expansions += 1
            if expansions > MAX_EXPANSIONS:
                break
            j, i = divmod(index, nx)
            for di, dj, step in ((1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
                                 (1, 1, diagonal), (1, -1, diagonal), (-1, 1, diagonal), (-1, -1, diagonal)):
                ni, nj = i + di, j + dj
                if ni < 0 or nj < 0 or ni >= nx or nj >= self.ny:
                    continue
                n = nj * nx + ni
                if solid[n] or n in extra or n in done:
                    continue
                if di and dj and (solid[j * nx + ni] or solid[nj * nx + i]
                                  or (j * nx + ni) in extra or (nj * nx + i) in extra):
                    continue                     # no cutting a corner
                cost = g + step + (CLOSED_DOOR_COST if door[n] >= 0 and door[n] in closed else 0.0)
                if cost < g_cost.get(n, 1e18):
                    g_cost[n] = cost
                    came[n] = index
                    px, py = self.centre(n)
                    heapq.heappush(heap, (cost + h(px, py), cost, n))
        end = reached if reached is not None else best
        cells = [end]
        while cells[-1] in came:
            cells.append(came[cells[-1]])
        cells.reverse()
        points = [self.centre(c) for c in cells]
        return self._shorten(start, points, extra), reached is not None

    def _clear(self, a: Tuple[float, float], b: Tuple[float, float], extra: Set[int]) -> bool:
        length = math.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2)
        steps = max(1, int(length / (GRID * 0.5)))
        for k in range(1, steps + 1):
            t = k / steps
            index = self.cell(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
            if self.blocked(index, extra):
                return False
        return True

    def _shorten(self, start: Tuple[float, float], points: List[Tuple[float, float]],
                 extra: Set[int]) -> List[Tuple[float, float]]:
        """Waypoints in straight lines of sight: from each, the furthest it sees."""
        if not points:
            return []
        out: List[Tuple[float, float]] = []
        here = start
        k = 0
        while k < len(points):
            far = k
            for m in range(len(points) - 1, k - 1, -1):
                if self._clear(here, points[m], extra):
                    far = m
                    break
            out.append(points[far])
            here = points[far]
            k = far + 1
        if out and math.sqrt((out[0][0] - start[0]) ** 2 + (out[0][1] - start[1]) ** 2) < 1e-9:
            out.pop(0)
        return out


def _segment_grid(X, Y, ax, ay, bx, by):
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 <= 1e-12:
        return np.hypot(X - ax, Y - ay)
    t = np.clip(((X - ax) * vx + (Y - ay) * vy) / l2, 0.0, 1.0)
    dx, dy = X - (ax + t * vx), Y - (ay + t * vy)
    return np.sqrt(dx * dx + dy * dy)


# ------------------------------------------------------------------------ skills --
@dataclass
class Skill:
    """One skill under way: the verb, its target and the held thing it uses; for a timed
    skill, its length and the ticks done; for ``go_to``, the path, the goal, whether the plan
    reaches it, the metres planned and walked, how long it has waited for someone or been
    stuck, and how often it planned again."""

    verb: str
    target: Optional[str]
    item: Optional[str] = None
    ticks: int = 0                               # a timed skill's length
    done: int = 0
    path: List[Tuple[float, float]] = field(default_factory=list)
    goal: Optional[Goal] = None
    reached: bool = True                         # go_to: the plan meets the goal
    length: float = 0.0                          # go_to: metres planned
    walked: float = 0.0
    waited: int = 0
    stuck: int = 0
    replans: int = 0
    what: str = "there"                          # go_to: what it walks to, in words

    @property
    def progress(self) -> float:
        """How far along it is, 0 to 1: metres walked over metres planned, or ticks done over
        its length."""
        if self.verb == "go_to":
            return min(self.walked / self.length, 1.0) if self.length > 1e-6 else 1.0
        return min(self.done / self.ticks, 1.0) if self.ticks else 1.0


class Skills:
    """The skills of every being in a reference ``World`` (``world/world.py`` calls
    ``request`` with each verb and ``advance`` every tick a skill runs)."""

    def __init__(self, world):
        self.world = world
        self._plans: Dict[Tuple[float, float], FloorPlan] = {}

    def forget_plans(self) -> None:
        """The house changed (furniture moved: a new day's variation): plan anew."""
        self._plans.clear()

    # --------------------------------------------------------------- requests
    def request(self, agent, verb: str, target: Optional[str], item: Optional[str]) -> None:
        """A verb the body asked for this tick. ``stop`` ends what it does and forgets what
        waited. While it is busy, the same verb for the same target is carrying on, one other
        verb waits (``queued``), and any more is refused, said at most once a second.
        Otherwise it starts."""
        world = self.world
        if verb == "stop":
            if agent.skill is not None or agent.queued is not None:
                doing = agent.skill.verb if agent.skill is not None else agent.queued[0]
                agent.skill, agent.queued = None, None
                world._event(agent, "you stopped")
                world.log.append((world.tick, agent.id, "stop", doing, "you stopped"))
            else:
                world._event(agent, "you are not doing anything")
            return
        running = agent.skill
        if running is not None:
            if running.verb == verb and running.target == target:
                return                                   # carrying on
            if agent.queued is not None and agent.queued[:2] == (verb, target):
                return
            if agent.queued is None:
                agent.queued = (verb, target, item)
                return
            if world.tick - agent.last_busy >= 5:      # said at most once a second, not every tick
                agent.last_busy = world.tick
                text = f"you are busy: you are still {DOING.get(running.verb, running.verb + 'ing')}"
                world._event(agent, text)
                world.log.append((world.tick, agent.id, verb, target, text))
            return
        self.start(agent, verb, target, item)

    def start(self, agent, verb: str, target: Optional[str], item: Optional[str]) -> None:
        """Begin ``verb``: ``go_to`` plans its walk; a skill this body does within its tick is
        done now; a timed one is first checked for what the body could already know (out of
        reach, its hands full, too heavy) and then runs for its ticks."""
        world = self.world
        if verb == "go_to":
            self._go(agent, target)
            return
        spec = agent.spec
        seconds = self.seconds(agent, verb, target)
        ticks = spec.ticks(seconds, TICK_SECONDS)
        if ticks == 0:
            world._run_verb(agent, verb, target, item)
            return
        if not world._precheck(agent, verb, target, item):
            agent.queued = None
            return
        agent.skill = Skill(verb, target, item, ticks=ticks)

    def seconds(self, agent, verb: str, target: Optional[str]) -> float:
        """How long ``verb`` on ``target`` takes this body (its posture, the target's kind
        and height count)."""
        spec = agent.spec
        world = self.world
        skill = verb
        kind, obj = world.resolve(agent, target) if target is not None else (None, None)
        if verb in ("open", "close") and kind == "thing":
            skill = verb + "_lid"
        elif verb == "put" and kind == "agent":
            skill = "give"
        elif verb == "stand" and agent.posture == "lying":
            skill = "stand_from_lying"
        elif verb == "stand" and agent.posture == "fallen":
            skill = "get_up"
        seconds = spec.seconds(skill)
        if seconds > 0 and verb == "grab" and kind == "thing" and spec.floor_extra > 0:
            if world.thing_position(obj)[2] < spec.low_height:
                seconds += spec.floor_extra                  # a squat down to it and up again
        return seconds

    # --------------------------------------------------------------- each tick
    def advance(self, agent) -> None:
        """One tick of the skill under way: a step of the walk, or a tick of a timed skill
        (done at its last tick, which gives its result). When it has finished, the skill that
        waited starts."""
        skill = agent.skill
        if skill is None:
            return
        world = self.world
        if skill.verb == "go_to":
            finished = self._walk(agent, skill)
        else:
            skill.done += 1
            finished = skill.done >= skill.ticks
            if finished:
                agent.skill = None
                world._run_verb(agent, skill.verb, skill.target, skill.item)
        if finished and agent.skill is skill:
            agent.skill = None
        if finished and agent.skill is None and agent.queued is not None:
            verb, target, item = agent.queued
            agent.queued = None
            self.start(agent, verb, target, item)

    def cancel(self, agent) -> None:
        """Forget the skill under way and the one that waited, saying nothing (a robot
        bridge's controllers stopped them)."""
        agent.skill, agent.queued = None, None

    def activity(self, agent) -> str:
        """What the body is doing, for its battery (``BodySpec.watts``)."""
        if agent.asleep:
            return "asleep"
        if agent.posture in ("lying", "fallen"):
            return "lying"
        if agent.posture == "sitting":
            return "sitting"
        if agent.speed > 0.05:
            return "walking"
        if agent.skill is not None:
            return "manipulating"
        return "standing"

    # ------------------------------------------------------------- carrying
    def carried(self, agent, metres: float) -> None:
        """Things in its hands may slip while it walks (``slip_per_metre``)."""
        spec = agent.spec
        if spec is None or not spec.slips or metres <= 0.0 or not agent.holding:
            return
        world = self.world
        for thing_id in dict.fromkeys([agent.holding, agent.left]):
            if thing_id is None or thing_id not in world.things:
                continue
            thing = world.things[thing_id]
            _, shape = object_info(thing.kind, thing.size)
            if world.rng.random() < spec.slip_chance(shape, metres):
                hx, hy, _ = agent.hand(1 if thing_id == agent.left and thing_id != agent.holding else 0)
                agent.holding = None if agent.holding == thing_id else agent.holding
                agent.left = None if agent.left == thing_id else agent.left
                world._place_on_floor(thing, hx, hy)
                world._event(agent, f"the {thing.kind} slipped from your hand")
                world.noise("thud", hx, hy, 0.35)
                world._settle_hands(agent)

    # ------------------------------------------------------------------ go
    def floor_plan(self, agent) -> FloorPlan:
        """The floor plan for a body of this radius and step, built once and kept: the house's
        walls, its doors, and the furniture boxes too tall to step over."""
        key = (round(agent.radius, 3), round(agent.spec.step_over, 3))
        plan = self._plans.get(key)
        if plan is None:
            world = self.world
            place = world.place
            walls = [(w.a[0], w.a[1], w.b[0], w.b[1]) for w in place.walls]
            doors = [(d.id, d.a[0], d.a[1], d.b[0], d.b[1]) for d in place.doors]
            boxes = [(b[0], b[1], b[2], b[3]) for f in place.furniture for b in f.boxes
                     if b[4] > agent.spec.step_over]
            xs = [p for w in place.walls for p in (w.a[0], w.b[0])]
            ys = [p for w in place.walls for p in (w.a[1], w.b[1])]
            plan = FloorPlan(walls, doors, boxes, (min(xs), min(ys), max(xs), max(ys)), agent.radius)
            self._plans[key] = plan
        return plan

    def goal_of(self, agent, kind: str, obj) -> Goal:
        """Where a walk to ``obj`` (of ``kind``) ends: near a thing, a piece of furniture's
        boxes, a door's, a window's or the mirror's segment, a room lamp's switch, or a body
        (at least 0.6 m off). It stops ``STAND_OFF`` of the body's reach away."""
        world = self.world
        stand_off = STAND_OFF * agent.reach
        if kind == "thing":
            x, y, _ = world.thing_position(obj)
            return Goal("point", x, y, size=obj.size / 2.0, stand_off=stand_off)
        if kind == "furniture":
            cx, cy = obj.center
            return Goal("boxes", cx, cy, boxes=[(b[0], b[1], b[2], b[3]) for b in obj.boxes], stand_off=stand_off)
        if kind in ("door", "window", "mirror"):
            mx, my = 0.5 * (obj.a[0] + obj.b[0]), 0.5 * (obj.a[1] + obj.b[1])
            return Goal("segment", mx, my, segment=(obj.a[0], obj.a[1], obj.b[0], obj.b[1]), stand_off=stand_off)
        if kind == "light":                       # a room's lamp: to its switch
            return Goal("point", obj.switch[0], obj.switch[1], size=0.0, stand_off=stand_off)
        return Goal("point", obj.x, obj.y, size=obj.radius, stand_off=max(stand_off, 0.6))

    def _what(self, agent, kind: str, obj) -> str:
        if kind == "agent":
            return self.world._what(agent, obj.id)
        return f"the {getattr(obj, 'kind', kind)}"

    def _go(self, agent, target: Optional[str]) -> None:
        """Start a walk to ``target``. It is refused, said, and what waited forgotten, when
        there is nothing like it there, it is the body itself, the body is not standing, or no
        way is found; nothing happens when the body already holds it. Within reach already,
        only turning to face it is left; otherwise a path is planned and the walk begins."""
        world = self.world
        kind, obj = world.resolve(agent, target) if target is not None else (None, None)
        if kind is None or kind == "self":
            text = "you are already here" if kind == "self" else "there is nothing like that to go to"
            world._event(agent, text)
            world.log.append((world.tick, agent.id, "go_to", target, text))
            agent.queued = None
            return
        if agent.posture != "standing":
            text = (f"you cannot walk while {agent.posture}; stand up first" if agent.posture != "fallen"
                    else "you are on the ground; stand up first")
            world._event(agent, text)
            world.log.append((world.tick, agent.id, "go_to", target, text))
            agent.queued = None
            return
        if kind == "thing" and obj.held_by == agent.id:
            world._event(agent, "you are already holding it")
            world.log.append((world.tick, agent.id, "go_to", target, "you are already holding it"))
            return
        goal = self.goal_of(agent, kind, obj)
        what = self._what(agent, kind, obj)
        if goal.distance(agent.x, agent.y) <= goal.stand_off:
            agent.skill = Skill("go_to", target, goal=goal, reached=True, what=what)   # only turning to face it is left
            return
        path, reached = self._plan(agent, goal, target)
        if not path:
            text = "there is no way there"
            world._event(agent, text)
            world.log.append((world.tick, agent.id, "go_to", target, text))
            agent.queued = None
            return
        length, here = 0.0, (agent.x, agent.y)
        for point in path:
            length += math.sqrt((point[0] - here[0]) ** 2 + (point[1] - here[1]) ** 2)
            here = point
        agent.skill = Skill("go_to", target, path=path, goal=goal, reached=reached, length=length, what=what)

    def _plan(self, agent, goal: Goal, target: Optional[str]):
        world = self.world
        plan = self.floor_plan(agent)
        closed = {k for k, door_id in enumerate(plan.door_ids) if not world.doors[door_id].open}
        discs = []
        for thing in world.things.values():
            if thing.on == "floor" and thing.held_by is None and thing.id != target \
                    and thing.size > agent.spec.step_over:
                discs.append((thing.x, thing.y, thing.size / 2.0))
        return plan.plan((agent.x, agent.y), goal, closed, plan.discs(discs))

    def _finish_go(self, agent, skill: Skill, text: str) -> None:
        world = self.world
        world._event(agent, text)
        world.log.append((world.tick, agent.id, "go_to", skill.target, text))

    def _walk(self, agent, skill: Skill) -> bool:
        """One tick of a walk; True once it has ended (arrived or stopped)."""
        world = self.world
        spec = agent.spec
        agent.speed = 0.0
        if agent.posture != "standing" or agent.asleep:
            agent.queued = None
            self._finish_go(agent, skill, "you stopped")
            return True
        scale = 1.0
        if agent.needs is not None:
            if agent.needs.rest < 0.1 or agent.needs.energy < 0.05:
                scale *= 0.5
            if agent.needs.pain > 0.6:
                scale *= 0.6
        scale *= sensing.speed_scale(agent)          # API 3: overheated legs walk at half speed
        budget = spec.walk_speed * scale * TICK_SECONDS
        turn = spec.turn_rate * TICK_SECONDS
        moved = 0.0
        while skill.path and moved < budget - 1e-9:
            wx, wy = skill.path[0]
            dx, dy = wx - agent.x, wy - agent.y
            d = math.sqrt(dx * dx + dy * dy)
            if d < 1e-6:
                skill.path.pop(0)
                continue
            err = wrap(math.atan2(dy, dx) - agent.heading)
            agent.heading = wrap(agent.heading + min(max(err, -turn), turn))
            if abs(err) > TURN_IN_PLACE:
                break                                    # turning on the spot this tick
            step = min(budget - moved, d)
            nx_, ny_ = agent.x + dx / d * step, agent.y + dy / d * step
            # The whole way of the step, not only where it ends (a door closed since the plan).
            hit = world._path_blocked(agent.x, agent.y, nx_ - agent.x, ny_ - agent.y, agent.radius, agent.id)
            if hit is not None:
                return self._blocked(agent, skill, hit, moved)
            agent.x, agent.y = nx_, ny_
            moved += step
            skill.walked += step
            skill.waited = 0
            if step >= d - 1e-9:
                skill.path.pop(0)
        agent.speed = moved / TICK_SECONDS
        if moved > 0:
            self.carried(agent, moved)
        if skill.path:
            return False
        # Arrived where the plan ends: face what it went to.
        tx, ty = skill.goal.x, skill.goal.y
        if skill.goal.kind == "boxes":
            tx = min(max(agent.x, min(b[0] for b in skill.goal.boxes)), max(b[2] for b in skill.goal.boxes))
            ty = min(max(agent.y, min(b[1] for b in skill.goal.boxes)), max(b[3] for b in skill.goal.boxes))
        elif skill.goal.kind == "segment":
            ax, ay, bx, by = skill.goal.segment
            tx, ty = 0.5 * (ax + bx), 0.5 * (ay + by)
        if math.sqrt((tx - agent.x) ** 2 + (ty - agent.y) ** 2) > 1e-3:
            err = wrap(math.atan2(ty - agent.y, tx - agent.x) - agent.heading)
            if abs(err) > FACE_TOLERANCE:
                if moved <= 0:
                    agent.heading = wrap(agent.heading + min(max(err, -turn), turn))
                if abs(wrap(math.atan2(ty - agent.y, tx - agent.x) - agent.heading)) > FACE_TOLERANCE:
                    return False
        if skill.reached:
            self._finish_go(agent, skill, f"you arrived at {skill.what}")
        else:
            agent.queued = None
            self._finish_go(agent, skill, f"you got as close as you could to {skill.what}")
        return True

    def _blocked(self, agent, skill: Skill, hit: str, moved: float) -> bool:
        """The walk ran into ``hit`` this tick, after ``moved`` metres. A closed door ends it;
        someone in the way is waited for ``WAIT_TICKS`` ticks; anything else is planned round,
        twice at most, once it has been stuck three ticks, and then ends it. Returns whether
        the walk is over."""
        world = self.world
        agent.speed = moved / TICK_SECONDS
        if hit in world.doors and not world.doors[hit].open:
            agent.queued = None
            self._finish_go(agent, skill, "you stopped: the door is closed")
            return True
        if hit in world.agents:
            skill.waited += 1
            if skill.waited > WAIT_TICKS:
                agent.queued = None
                self._finish_go(agent, skill, f"you stopped: {world._what(agent, hit)} is in the way")
                return True
            return False
        skill.stuck += 1
        if skill.stuck > 2:
            if skill.replans < 2:
                skill.replans += 1
                skill.stuck = 0
                path, reached = self._plan(agent, skill.goal, skill.target)
                if path:
                    skill.path, skill.reached = path, reached
                    return False
            agent.queued = None
            self._finish_go(agent, skill, f"you stopped: {world._what(agent, hit)} is in the way")
            return True
        return False
