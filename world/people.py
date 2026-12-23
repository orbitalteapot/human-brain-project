"""The people of the house: routines, simple goals, and beliefs of their own.

Each person is an ``Agent`` in the world (seen, heard and bumped into like any body)
driven by a ``Person``: a daily routine of plans, a template mind for talk, and
**beliefs** — where each thing is, as far as they know:

* a belief is formed only by **seeing** (their own eyes: line of sight, light, a wide
  field of view, looked at once a second), by **doing** (they put it there), or by
  being **told** ("the ball is in the box");
* a belief is lost when they look where they believed a thing was and it is not there;
* what is in a closed container is believed from its **label** until they have seen
  inside;
* each person also models what each *other* body believes (second order): A updates
  what B believes about a thing only when A sees B at a moment B can see that thing.

Nothing a person says about where things are comes from the world's truth: answers are
read from these beliefs, so false-belief situations arise by themselves when something
is moved while someone is out.

People are never stuck for good: if a step makes no progress for eight seconds they
skip the waypoint, and after twenty they step there directly (documented, rare).
"""

from __future__ import annotations

import heapq
import math
import random
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Deque, Dict, List, Optional, Tuple

from .api import TICK_SECONDS, Action
from .world import PERSON_FIELD_OF_VIEW, PERSON_VERTICAL_VIEW, MIN_LIGHT, TURN_RATE, WALK_SPEED, Agent

import numpy as np


@dataclass
class Belief:
    where: Optional[str]                     # furniture id, "floor", container id, agent id; None: unknown
    zone: str
    x: float
    y: float
    z: float
    tick: int
    source: str                              # saw | did | told | assumed | missing


@dataclass
class Character:
    name: str
    height: float
    color: Tuple[float, float, float]
    speed: float = 1.2
    key: bool = False                        # can lock and unlock the front door
    schedule: List[Tuple[float, str]] = field(default_factory=list)
    knows_inside: Dict[str, List[str]] = field(default_factory=dict)
    small_talk: List[str] = field(default_factory=list)
    talks: bool = True                       # False: never speaks or greets (the look-alike)


def household() -> List[Character]:
    """Three original characters who share the being's house by day."""
    return [
        Character("Mara", 1.68, (0.33, 0.55, 0.36), speed=1.2, key=True,
                  schedule=[(7.5, "mara_morning"), (10.0, "garden"), (12.0, "lunch"), (14.0, "read"),
                            (16.75, "light_fire"), (19.0, "evening"), (20.75, "mara_leave")],
                  knows_inside={"box": ["buttons"]},
                  small_talk=["The tomatoes are coming along.", "It's a good day for the garden.",
                              "I like the house when it's quiet."]),
        Character("Teo", 1.3, (0.88, 0.48, 0.16), speed=1.35,
                  schedule=[(15.5, "teo_home"), (17.25, "teo_living"), (18.75, "leave")],
                  small_talk=["Do you want to play ball?", "I can kick it really far.",
                              "I found a beetle in the garden."]),
        Character("Ilse", 1.6, (0.55, 0.36, 0.62), speed=1.0,
                  schedule=[(11.0, "ilse_visit"), (12.25, "leave"), (16.5, "ilse_afternoon"),
                            (18.25, "leave")],
                  small_talk=["When I was young this garden was all apple trees.",
                              "Everything has its place.", "My knees tell me it will rain."]),
    ]


# Plans: (present while it runs, where to stand if the world starts mid-plan, steps).
PLANS: Dict[str, Tuple[bool, str, List[tuple]]] = {
    "mara_morning": (True, "kitchen", [
        ("arrive",), ("goto", "porch"), ("unlock", "front_door"), ("goto", "kitchen"),
        ("restock",), ("say", "Good morning! I brought fresh bread."), ("wait", 900)]),
    "garden": (True, "garden_w", [
        ("stand",), ("put_away",), ("say", "I'll be in the garden for a while."), ("goto", "garden_w"),
        ("wait", 6000)]),
    "lunch": (True, "kitchen", [("goto", "kitchen"), ("wait", 1500), ("say", "That was a good lunch.")]),
    "read": (True, "living", [
        ("fetch", "book"), ("sit", "sofa"), ("say", "This book is all about clouds."), ("wait", 9000)]),
    "light_fire": (True, "living", [
        ("stand",), ("put_away",), ("fire", True), ("say", "There, the fire is lit. That's warmer."),
        ("wait", 1200)]),
    "evening": (True, "kitchen", [("stand",), ("goto", "kitchen"), ("wait", 5000)]),
    "mara_leave": (False, "away", [
        ("stand",), ("put_away",), ("fire", False), ("say", "Good night, everyone. Sleep well."),
        ("goto", "porch"), ("shut", "front_door"), ("lock", "front_door"), ("leave",)]),
    "teo_home": (True, "garden_e", [
        ("arrive",), ("say", "I'm home!"), ("fetch", "ball"), ("goto", "garden_e"),
        ("say", "Watch me kick it!"), ("wait", 3000)]),
    "teo_living": (True, "living", [
        ("goto", "living"), ("drop",), ("say", "I'll leave my ball here."), ("sit", "sofa"),
        ("screen", "play"), ("wait", 4000)]),
    "leave": (False, "away", [("screen", "stop"), ("stand",), ("put_away",), ("say", "Goodbye! See you tomorrow."),
                              ("leave",)]),
    "ilse_visit": (True, "living", [
        ("arrive",), ("goto", "living"), ("tidy",), ("sit", "sofa"),
        ("say", "Ah, it's nice and quiet here."), ("wait", 3600)]),
    "ilse_afternoon": (True, "kitchen", [("arrive",), ("goto", "kitchen"), ("tidy",), ("wait", 6000)]),
}

SEARCH_ORDER = ("living room", "kitchen", "study", "bedroom", "hall", "garden")


class Person:
    """One person's routine, beliefs, and talk, stepping their body tick by tick."""

    def __init__(self, world, agent: Agent, character: Character, seed: int):
        self.world = world
        self.agent = agent
        self.character = character
        self.rng = random.Random(seed)
        self.seed = seed
        self.stagger = seed % 5
        self.beliefs: Dict[str, Belief] = {}
        self.inside: Dict[str, List[str]] = {}
        self.others: Dict[str, Dict[str, Belief]] = {}
        self.plan: Deque[tuple] = deque()
        self.state: Dict[str, object] = {}
        self.scripted = False
        self.current: Optional[Tuple[int, int]] = None
        self.replies: List[Tuple[int, str]] = []
        self.inbox: List[Tuple[Agent, str, float]] = []
        self.greeted: Dict[str, int] = {}
        self.introduced: set = set()
        self.conversing: Dict[str, int] = {}
        self.reacted: set = set()
        self.doing = "idle"
        self._after_put: Optional[Tuple[str, str]] = None
        self._put_tries: Dict[str, int] = {}
        self._init_beliefs()

    # -------------------------------------------------------------- beliefs --
    def _truth(self, thing) -> Belief:
        world = self.world
        x, y, z = world.thing_position(thing)
        where = thing.held_by or thing.on
        return Belief(where, world.place.zone_at(x, y), x, y, z, world.tick, "saw")

    def _init_beliefs(self) -> None:
        """They live here: they start knowing where everything is, except inside closed boxes."""
        world = self.world
        for thing in world.things.values():
            box = world.things.get(thing.on) if thing.on in world.things else None
            if box is not None and box.lid and not box.open:
                continue
            self.beliefs[thing.id] = replace(self._truth(thing), source="assumed")
        for thing in world.things.values():
            if thing.container and thing.lid:
                self.inside[thing.id] = list(self.character.knows_inside.get(
                    thing.id, [thing.label] if thing.label else []))
        for container, kinds in self.character.knows_inside.items():
            for thing in world.things.values():
                if thing.on == container and thing.kind in kinds:
                    self.beliefs[thing.id] = replace(self._truth(thing), source="assumed")

    def where_is(self, thing: str) -> Optional[Belief]:
        belief = self.beliefs.get(thing)
        return belief if belief is not None and belief.where is not None else None

    def thinks_where(self, other: str, thing: str) -> Optional[Belief]:
        """Where this person believes ``other`` believes a thing is (second order)."""
        other_id = self.world.agent(other).id
        if other_id == self.agent.id:
            return self.where_is(thing)
        belief = self.others.get(other_id, {}).get(thing)
        return belief if belief is not None and belief.where is not None else None

    def believed_inside(self, container: str) -> Optional[List[str]]:
        if container in self.inside:
            return list(self.inside[container])
        kinds = [self.world.things[t].kind if t in self.world.things else t
                 for t, b in self.beliefs.items() if b.where == container]
        return kinds

    def tell(self, thing: str, where: str) -> None:
        """Someone said where a thing is: believe it (source 'told')."""
        world = self.world
        if where in world.furniture:
            furn = world.furniture[where]
            x, y = furn.center
            z = furn.surface or furn.top
        elif where in world.things:
            x, y, z = world.thing_position(world.things[where])
        else:
            return
        self.beliefs[thing] = Belief(where, world.place.zone_at(x, y), x, y, z, world.tick, "told")
        if where in world.things and world.things[where].lid:
            kind = world.things[thing].kind if thing in world.things else thing
            self.inside.setdefault(where, [])
            if kind not in self.inside[where]:
                self.inside[where].append(kind)

    def look(self, fov: float = PERSON_FIELD_OF_VIEW) -> None:
        """Look around once: update first- and second-order beliefs from what is seen."""
        world = self.world
        me = self.agent
        if not me.present or me.asleep:
            return
        seen = world.perceive(me, fov, PERSON_VERTICAL_VIEW, mirrors=False)
        seen_things = []
        seen_agents = []
        for item in seen:
            if item.id in world.things:
                thing = world.things[item.id]
                self.beliefs[item.id] = self._truth(thing)
                seen_things.append(thing)
                if thing.lid:
                    if thing.open:
                        self.inside[thing.id] = [t.kind for t in world.things.values() if t.on == thing.id]
                elif thing.on in world.things and world.things[thing.on].lid:
                    box = thing.on
                    kinds = [t.kind for t in world.things.values() if t.on == box]
                    self.inside[box] = kinds
            elif item.id in world.agents:
                seen_agents.append((world.agents[item.id], item))
        seen_ids = {t.id for t in seen_things}
        self._notice_missing(seen_ids, fov)
        self._model_others(seen_agents, seen_things)
        self._react(seen_agents)

    def sees(self, other: Agent) -> bool:
        """Whether this person can see another body now (wide field, line of sight, light)."""
        world, me = self.world, self.agent
        if not me.present or me.asleep or not other.present:
            return False
        yaw = me.heading + me.gaze_yaw
        points = []
        for x, y, z in other.points():
            if abs(_wrap(math.atan2(y - me.y, x - me.x) - yaw)) <= PERSON_FIELD_OF_VIEW / 2.0:
                points.append((x, y, z))
        if not points or world.light_at(other.x, other.y) < MIN_LIGHT:
            return False
        blocked = world.occluders.blocked(np.array([(me.x, me.y, me.eye_z)] * len(points)), np.array(points))
        return not bool(np.all(blocked))

    def witness(self, actor: Agent, thing_id: str) -> None:
        """Someone moved a thing: if I saw them do it, I know where it went — and so do they."""
        world, me = self.world, self.agent
        thing = world.things.get(thing_id)
        if thing is None or actor is me or not self.sees(actor):
            return
        truth = self._truth(thing)
        self.beliefs[thing_id] = truth
        self.others.setdefault(actor.id, {})[thing_id] = truth
        box = world.things.get(thing.on) if thing.on in world.things else None
        if box is not None and box.lid:
            kinds = self.inside.setdefault(box.id, [])
            if thing.kind not in kinds:
                kinds.append(thing.kind)

    def _notice_missing(self, seen_ids: set, fov: float) -> None:
        """Looking where a thing was believed to be and not finding it: belief lost."""
        world, me = self.world, self.agent
        zone = world.place.zone_at(me.x, me.y)
        ex, ey, ez = me.x, me.y, me.eye_z
        yaw = me.heading + me.gaze_yaw
        checks = []
        for thing_id, belief in self.beliefs.items():
            if belief.where is None or thing_id in seen_ids or belief.zone != zone:
                continue
            if belief.where in world.agents or belief.where == me.id:
                continue
            box = world.things.get(belief.where) if belief.where in world.things else None
            if box is not None and box.lid and not box.open:
                continue
            dx, dy = belief.x - ex, belief.y - ey
            distance = math.hypot(dx, dy)
            if distance > 6.0:
                continue
            if distance > 0.3 and abs(_wrap(math.atan2(dy, dx) - yaw)) > fov / 2.0:
                continue
            if world.light_at(belief.x, belief.y, belief.z) < MIN_LIGHT:
                continue
            checks.append((thing_id, (belief.x, belief.y, belief.z + 0.05)))
        if not checks:
            return
        start = np.array([(ex, ey, ez)] * len(checks))
        end = np.array([p for _, p in checks])
        ignore = []
        for thing_id, _ in checks:
            where = self.beliefs[thing_id].where
            boxes = (world._box_index.get(where, []) + [-1, -1])[:2]
            ignore.append(boxes)
        blocked = world.occluders.blocked(start, end, np.array(ignore))
        for (thing_id, _), hidden in zip(checks, blocked):
            if not hidden:
                old = self.beliefs[thing_id]
                self.beliefs[thing_id] = replace(old, where=None, tick=world.tick, source="missing")

    def _model_others(self, seen_agents, seen_things) -> None:
        """Second order: B now believes what B can see — if I can see B seeing it."""
        world = self.world
        for other, _ in seen_agents:
            if other.asleep or not seen_things:
                continue
            model = self.others.setdefault(other.id, {})
            yaw = other.heading + other.gaze_yaw
            points, things = [], []
            for thing in seen_things:
                x, y, z = world.thing_position(thing)
                if thing.held_by == other.id:
                    model[thing.id] = self._truth(thing)
                    continue
                dx, dy = x - other.x, y - other.y
                if math.hypot(dx, dy) > 12.0 or abs(_wrap(math.atan2(dy, dx) - yaw)) > PERSON_FIELD_OF_VIEW / 2:
                    continue
                points.append((x, y, z + thing.size / 2.0))
                things.append(thing)
            if not points:
                continue
            start = np.array([(other.x, other.y, other.eye_z)] * len(points))
            blocked = world.occluders.blocked(start, np.array(points))
            for thing, hidden in zip(things, blocked):
                if not hidden:
                    model[thing.id] = self._truth(thing)

    # ----------------------------------------------------------------- talk --
    def hear(self, speaker: Agent, text: str, level: float) -> None:
        if speaker.id != self.agent.id:
            self.inbox.append((speaker, text, level))

    def touched_by(self, other: Agent) -> None:
        if not self.character.talks:
            return
        name = other.name if other.id in self.agent.known else ""
        self._queue(f"Oh! Hello{', ' + name if name else ''}.", soon=True)
        self.conversing[other.id] = self.world.tick

    def answer(self, question: str, asker: Optional[Agent] = None) -> str:
        return self.world.mind.answer(self, asker, question)

    def _queue(self, text: str, soon: bool = False) -> None:
        delay = 1 if soon else 2 + self.rng.randrange(4)
        self.replies.append((self.world.tick + delay, text))

    def _addressed(self, speaker: Agent, text: str) -> bool:
        world, me = self.world, self.agent
        words = set(_words(text))
        if me.name.lower() in words:
            return True
        for other in world.agents.values():
            if other.kind == "person" and other.id != me.id and other.name.lower() in words:
                return False
        if speaker.kind == "person":
            return False
        if world.tick - self.conversing.get(speaker.id, -10_000) < 100:
            return True
        nearest, best = None, None
        for other in world.agents.values():
            if other.id == speaker.id or not other.present or other.kind != "person":
                continue
            d = math.hypot(other.x - speaker.x, other.y - speaker.y)
            if best is None or d < best:
                nearest, best = other, d
        return nearest is me and best is not None and best < 6.0

    def _react(self, seen_agents) -> None:
        """Greet a being or visitor the first time today; answer a wave or a point."""
        world, me = self.world, self.agent
        if not self.character.talks:
            return
        for other, item in seen_agents:
            if other.kind == "person" or other.asleep or item.distance > 7.0:
                continue
            if self.greeted.get(other.id) != world.day and item.distance < 6.0:
                self.greeted[other.id] = world.day
                name = other.name if other.id in me.known else ""
                hello = "Good morning" if world.clock < 12 else ("Good evening" if world.clock >= 18 else "Hello")
                line = f"{hello}{', ' + name if name else ''}!"
                if other.id not in self.introduced:
                    self.introduced.add(other.id)
                    line += f" I'm {me.name}."
                self._queue(line)
                self.conversing[other.id] = world.tick
            if other.gesture and (other.id, other.gesture_until) not in self.reacted:
                self.reacted.add((other.id, other.gesture_until))
                if other.gesture == "wave":
                    self._queue("Hello there!" if other.id not in me.known else f"Hello, {other.name}!")
                elif other.gesture == "point" and other.gesture_target:
                    self._queue(self.world.mind.name_of(self, other, other.gesture_target))
                self.conversing[other.id] = world.tick

    # ------------------------------------------------------------- schedule --
    def _jitter(self, day: int, index: int) -> float:
        return random.Random(self.seed * 1009 + day * 31 + index).uniform(-0.1, 0.1)

    def _active(self) -> Optional[Tuple[Tuple[int, int], str]]:
        schedule = self.character.schedule
        if not schedule:
            return None
        day, hour = self.world.day, self.world.clock
        active = None
        for index, (start, name) in enumerate(schedule):
            if hour >= start + self._jitter(day, index):
                active = ((day, index), name)
        if active is None:
            index = len(schedule) - 1
            active = ((day - 1, index), schedule[index][1])
        return active

    def settle(self) -> None:
        """Be where the routine says at the world's starting time (no walking there)."""
        active = self._active()
        world, me = self.world, self.agent
        if active is None:
            me.present = False
            return
        key, name = active
        present, where, steps = PLANS[name]
        self.current = key
        if not present:
            me.present = False
            self.plan = deque()
        else:
            x, y = world.place.waypoints.get(where, world.place.spawn["person"][:2])
            me.present = True
            me.x, me.y = world.free_spot(x, y, me.id)
            self.plan = deque(step for step in steps if step[0] != "arrive")
        self.doing = name
        if self.character.key:
            door = world.doors.get("front_door")
            if door is not None:
                world._set_door(door, False)
                door.locked = not present
            if name in ("light_fire", "evening"):
                world.set_fire(True)

    def _schedule(self) -> None:
        if self.scripted:
            return
        active = self._active()
        if active is None or active[0] == self.current:
            return
        key, name = active
        self.current = key
        self.plan = deque(PLANS[name][2])
        self.state = {}
        self.doing = name

    def do(self, steps: List[tuple]) -> None:
        """Script this person (scenarios): routines stop; these steps run in order."""
        self.scripted = True
        self.plan = deque(steps)
        self.state = {}
        self.doing = "scripted"

    @property
    def idle(self) -> bool:
        return not self.plan

    # --------------------------------------------------------------- ticking --
    def decide(self) -> Action:
        world, me = self.world, self.agent
        self._schedule()
        if hasattr(world.mind, "poll"):
            for text in world.mind.poll(self):
                self._queue(text, soon=True)
        for speaker, text, level in self.inbox:
            if self.character.talks and self._addressed(speaker, text):
                self.conversing[speaker.id] = world.tick
                reply = world.mind.reply(self, speaker, text)
                if reply:
                    self._queue(reply)
        self.inbox = []
        arriving = bool(self.plan) and self.plan[0][0] == "arrive"
        action = self._run() if (me.present or arriving) else Action()
        if me.present and not me.asleep and action.say is None:
            due = [r for r in self.replies if r[0] <= world.tick]
            if due:
                first = min(due)
                self.replies.remove(first)
                action.say = first[1]
        return action

    def after_tick(self) -> None:
        world, me = self.world, self.agent
        me.events = []
        me.heard, me.sounds = [], {}
        if self._after_put is not None:
            thing_id, target = self._after_put
            self._after_put = None
            thing = world.things.get(thing_id)
            if thing is not None and me.holding == thing_id:
                tries = self._put_tries.get(thing_id, 0) + 1
                self._put_tries[thing_id] = tries
                self.plan.appendleft(("put", thing_id, target) if tries < 3 else ("drop",))
            elif thing is not None:
                self._put_tries.pop(thing_id, None)
                self.beliefs[thing_id] = replace(self._truth(thing), source="did")
                if target in world.things and world.things[target].lid:
                    kinds = self.inside.setdefault(target, [])
                    if thing.kind not in kinds:
                        kinds.append(thing.kind)
        if me.present and (self.world.tick + self.stagger) % 5 == 0:
            self.look()

    # ----------------------------------------------------------------- steps --
    def _run(self) -> Action:
        for _ in range(8):                         # instantaneous steps chain within a tick
            if not self.plan:
                if not self.scripted:
                    self.doing = "idle"
                return Action()
            step = self.plan[0]
            done, action = self._exec(step)
            if done:
                self.plan.popleft()
                self.state = {}
            if action is not None:
                return action
            if not done:
                return Action()
        return Action()

    def _exec(self, step: tuple) -> Tuple[bool, Optional[Action]]:
        kind = step[0]
        world, me = self.world, self.agent
        if kind == "say":
            return True, Action(say=step[1])
        if kind == "wait":
            left = self.state.setdefault("left", int(step[1] / TICK_SECONDS))
            self.state["left"] = left - 1
            return left <= 0, (Action() if left > 0 else None)
        if kind == "verb":
            return True, Action(verb=step[1], target=step[2] if len(step) > 2 else None)
        if kind == "fidget":
            return self._fidget(step[1])
        if kind == "screen":                       # API 2: put a film on / turn off one's own
            if getattr(world, "activities", None) is not None:
                world.activities.person_screen(me, step[1])
            return True, None
        if kind == "drop":
            return True, (Action(verb="drop") if me.holding else None)
        if kind == "stand":
            return True, (Action(verb="stand") if me.posture != "standing" else None)
        if kind == "arrive":
            if not me.present:
                gx, gy = world.place.gate
                me.present = True
                me.x, me.y = world.free_spot(gx, gy + 0.4, me.id)
                me.heading = math.pi / 2.0
                me.posture, me.seat = "standing", None
            return True, None
        if kind == "leave":
            return self._leave()
        if kind == "goto":
            return self._goto(step[1])
        if kind == "face":
            return self._face(step[1])
        if kind == "sit":
            return self._sit(step[1])
        if kind == "fetch":
            return self._fetch(step[1])
        if kind == "put":
            return self._put(step[1], step[2] if len(step) > 2 else None)
        if kind == "put_away":
            if me.holding and me.holding in world.things:
                home = world.things[me.holding].home
                if home and home != "floor":
                    self.plan.popleft()
                    self.plan.appendleft(("put", me.holding, home))
                    return False, None
                return True, Action(verb="drop")
            return True, None
        if kind == "fire":
            if not self.state.get("there"):
                done, action = self._goto("hearth")
                if not done:
                    return False, action
                self.state = {"there": True}
            world.set_fire(bool(step[1]))
            return True, None
        if kind in ("lock", "unlock"):
            door = world.doors[step[1]]
            if self.character.key:
                door.locked = kind == "lock"
                world._noises.append(_noise("click", *world._mid(door)))
            return True, None
        if kind == "shut":
            door = world.doors[step[1]]
            if door.open:
                return True, Action(verb="close", target=door.id)
            return True, None
        if kind == "restock":
            for thing_id in world.restock():
                self.beliefs[thing_id] = replace(self._truth(world.things[thing_id]), source="did")
            return True, None
        if kind == "tidy":
            for thing_id in sorted(self.beliefs):
                belief = self.beliefs[thing_id]
                thing = world.things.get(thing_id)
                if thing is None or not thing.home or belief.where is None:
                    continue
                if belief.where == thing.home or belief.where in world.agents:
                    continue
                if thing.home == "floor":
                    continue
                self.plan.popleft()
                self.plan.appendleft(("put", thing_id, thing.home))
                self.plan.appendleft(("fetch", thing_id))
                return False, None
            return True, None
        return True, None                            # an unknown step is skipped

    def _fidget(self, seconds: float) -> Tuple[bool, Optional[Action]]:
        """Move on its own: small turns, a step now and then, a wave — never in step
        with anyone else (the look-alike's way of standing about)."""
        me = self.agent
        left = self.state.setdefault("left", int(seconds / TICK_SECONDS))
        self.state["left"] = left - 1
        if left <= 0:
            return True, None
        home = self.state.setdefault("home", (me.x, me.y, me.heading))
        if left % 8 == 0:
            self.state["turn"] = self.rng.uniform(-0.5, 0.5)
            self.state["step"] = self.rng.choice([0.0, 0.0, 0.3, -0.3])
        if self.rng.random() < 0.02:
            return False, Action(verb="wave")
        turn = self.state.get("turn", 0.0)
        drift = _wrap(me.heading - home[2])
        if abs(drift) > 0.6:
            turn = -0.5 if drift > 0 else 0.5
        step = self.state.get("step", 0.0)
        if math.hypot(me.x - home[0], me.y - home[1]) > 0.5:
            step = 0.0
            want = math.atan2(home[1] - me.y, home[0] - me.x)
            if abs(_wrap(want - me.heading)) < 0.5:
                step = 0.3
        return False, Action(turn=turn, forward=step)

    def _leave(self) -> Tuple[bool, Optional[Action]]:
        world, me = self.world, self.agent
        if me.holding:
            return False, Action(verb="drop")
        done, action = self._goto("gate")
        if not done:
            return False, action
        me.present = False
        me.posture, me.seat = "standing", None
        return True, None

    def _sit(self, furniture: str) -> Tuple[bool, Optional[Action]]:
        world, me = self.world, self.agent
        if me.seat == furniture:
            return True, None
        for other in world.agents.values():
            if other is not me and other.present and other.seat == furniture:
                return True, None                    # taken: carry on standing
        done, action = self._goto(furniture)
        if not done:
            return False, action
        return True, Action(verb="sit", target=furniture)

    def _face(self, target) -> Tuple[bool, Optional[Action]]:
        world, me = self.world, self.agent
        tx, ty = self._point(target)
        want = math.atan2(ty - me.y, tx - me.x)
        delta = _wrap(want - me.heading)
        if abs(delta) < 0.1:
            return True, None
        return False, Action(turn=max(-1.0, min(1.0, delta / (TURN_RATE * TICK_SECONDS))))

    def _point(self, target) -> Tuple[float, float]:
        world = self.world
        if isinstance(target, tuple):
            return target
        if target in world.place.waypoints:
            return world.place.waypoints[target]
        if target in world.furniture:
            furn = world.furniture[target]
            return furn.approach or furn.center
        if target in world.things:
            return world.thing_position(world.things[target])[:2]
        if target in world.agents:
            return world.agents[target].x, world.agents[target].y
        return world.agent(target).x, world.agent(target).y

    def stand_near(self, x: float, y: float) -> Tuple[float, float]:
        """A free spot within reach of (x, y), nearest this person, not behind a wall."""
        world, me = self.world, self.agent
        options = []
        for radius in (0.55, 0.75, 0.95):
            for k in range(12):
                a = k * math.pi / 6.0
                px, py = x + radius * math.cos(a), y + radius * math.sin(a)
                if world._body_blocked(px, py, me.radius + 0.02, me.id) is not None:
                    continue
                if world.blockers.crossings((px, py), (x, y)):
                    continue
                options.append((math.hypot(px - me.x, py - me.y), px, py))
            if options:
                break
        if not options:
            return world.free_spot(x, y, me.id)
        _, px, py = min(options)
        return px, py

    def route(self, tx: float, ty: float) -> List[Tuple[float, float]]:
        """Waypoints from here to (tx, ty) over the house's graph of doorways."""
        world, me = self.world, self.agent
        place = world.place
        here = place.zone_at(me.x, me.y)
        there = place.zone_at(tx, ty)
        if here == there and self._clear(me.x, me.y, tx, ty):
            return [(tx, ty)]
        start = self._nearest_waypoint(me.x, me.y, here)
        goal = self._nearest_waypoint(tx, ty, there)
        path = _shortest(place, start, goal)
        points = [place.waypoints[name] for name in path]
        if points and here == there and len(points) == 1 and self._clear(me.x, me.y, tx, ty):
            points = []
        return points + [(tx, ty)]

    def _nearest_waypoint(self, x: float, y: float, zone: str) -> str:
        place = self.world.place
        names = place.zone_waypoints.get(zone) or list(place.waypoints)
        clear = [n for n in names if self._clear(x, y, *place.waypoints[n])]
        names = clear or names
        return min(names, key=lambda n: math.hypot(place.waypoints[n][0] - x, place.waypoints[n][1] - y))

    def _clear(self, x0: float, y0: float, x1: float, y1: float) -> bool:
        world = self.world
        doors = world.doors
        for tag in world.blockers.crossings((x0, y0), (x1, y1)):
            if tag not in doors:
                return False
        steps = max(1, int(math.hypot(x1 - x0, y1 - y0) / 0.2))
        for i in range(1, steps):
            t = i / steps
            hit = world.blockers.collides(x0 + t * (x1 - x0), y0 + t * (y1 - y0), self.agent.radius * 0.9)
            if hit is not None and hit not in doors:
                return False
        return True

    def _goto(self, target) -> Tuple[bool, Optional[Action]]:
        world, me = self.world, self.agent
        if me.posture != "standing":
            return False, Action(verb="stand")
        if "route" not in self.state:
            if isinstance(target, str) and target in world.things:
                tx, ty = self.stand_near(*world.thing_position(world.things[target])[:2])
            else:
                tx, ty = self._point(target)
                if isinstance(target, str) and target in world.agents:
                    tx, ty = self.stand_near(tx, ty)
            self.state["route"] = self.route(tx, ty)
            self.state["stuck"] = 0
            self.state["last"] = (me.x, me.y)
        route: List[Tuple[float, float]] = self.state["route"]
        while route and math.hypot(route[0][0] - me.x, route[0][1] - me.y) < 0.25:
            route.pop(0)
        if not route:
            self.state.pop("route", None)
            return True, None
        px, py = route[0]
        # A closed door on the way: open it (unlocking it first with a key).
        for tag in world.blockers.crossings((me.x, me.y), (px, py)):
            door = world.doors.get(tag)
            if door is None or door.open:
                continue
            if world.reach(me, "door", door)[0] <= 1.0:
                if door.locked:
                    if not self.character.key:
                        self._queue("The door is locked.", soon=True)
                        self.state.pop("route", None)
                        return True, None
                    door.locked = False
                return False, Action(verb="open", target=door.id)
        moved = math.hypot(me.x - self.state["last"][0], me.y - self.state["last"][1])
        self.state["last"] = (me.x, me.y)
        self.state["stuck"] = 0 if moved > 0.02 else self.state["stuck"] + 1
        if self.state["stuck"] == 40 and len(route) > 1:
            route.pop(0)
        if self.state["stuck"] >= 100:
            me.x, me.y = world.free_spot(px, py, me.id)
            self.state["stuck"] = 0
            route.pop(0)
            return False, Action()
        want = math.atan2(py - me.y, px - me.x)
        delta = _wrap(want - me.heading)
        turn = max(-1.0, min(1.0, delta / (TURN_RATE * TICK_SECONDS)))
        distance = math.hypot(px - me.x, py - me.y)
        pace = self.character.speed / WALK_SPEED
        forward = 0.0
        if abs(delta) < 0.7:
            forward = min(pace, distance / (WALK_SPEED * TICK_SECONDS)) * math.cos(delta)
        return False, Action(forward=forward, turn=turn)

    def _fetch(self, thing_id: str) -> Tuple[bool, Optional[Action]]:
        """Go and get a thing from where they believe it is; search if it is not there."""
        world, me = self.world, self.agent
        if me.holding == thing_id:
            return True, None
        thing = world.things.get(thing_id)
        if "mode" not in self.state:
            self.state["mode"] = "go"
            self.state["searched"] = []
            self.state["first_look"] = None
        mode = self.state["mode"]
        belief = self.where_is(thing_id)
        if mode == "go":
            if belief is None:
                if self.state["first_look"] is not None:
                    self._queue(f"Hm, the {_kind(world, thing_id)} isn't where I thought.")
                self.state["mode"] = "search"
                return False, None
            if belief.where in world.agents and belief.where != me.id:
                holder = world.agents[belief.where]
                self._queue(f"{holder.name} has the {_kind(world, thing_id)}.")
                return True, None
            if self.state["first_look"] is None:
                self.state["first_look"] = (belief.where, belief.zone)
            key = (belief.where, round(belief.x, 2), round(belief.y, 2))
            if self.state.get("goal") != key:
                self.state["goal"] = key
                self.state["spot"] = self.stand_near(belief.x, belief.y)
                self.state.pop("route", None)
            done, action = self._goto(self.state["spot"])
            if not done:
                return False, action
            turned, action = self._face((belief.x, belief.y))
            if not turned:                               # turn to where it should be first
                return False, action
            self.look()
            belief = self.where_is(thing_id)
            if thing is not None and belief is not None and world._within_reach(me, "thing", thing) \
                    and (thing.held_by is None):
                return True, Action(verb="grab", target=thing_id)
            if belief is not None:                       # seen, but not reachable from here
                self.state["reach_tries"] = self.state.get("reach_tries", 0) + 1
                self.state.pop("goal", None)
                if self.state["reach_tries"] > 3:
                    self._queue(f"I can't reach the {_kind(world, thing_id)}.")
                    return True, None
                return False, None
            if belief is None:
                self._queue(f"Hm, the {_kind(world, thing_id)} isn't where I thought.")
                self.state["mode"] = "search"
                self.state.pop("route", None)
                self.state.pop("goal", None)
            return False, None
        # search: visit rooms in order, looking all around in each
        searched: List[str] = self.state["searched"]
        if belief is not None:
            self.state["mode"] = "go"
            self.state.pop("route", None)
            self.state.pop("goal", None)
            return False, None
        for zone in SEARCH_ORDER:
            if zone in searched:
                continue
            waypoint = world.place.zone_waypoints[zone][0]
            done, action = self._goto(waypoint)
            if not done:
                return False, action
            self.look(fov=2.0 * math.pi)
            searched.append(zone)
            self.state.pop("route", None)
            return False, Action()
        self._queue(f"I can't find the {_kind(world, thing_id)}.")
        return True, None

    def _put(self, thing_id: str, target: Optional[str]) -> Tuple[bool, Optional[Action]]:
        world, me = self.world, self.agent
        if target is None:
            thing_id, target = me.holding, thing_id
        if me.holding != thing_id:
            if self.state.get("fetched"):
                return True, None
            done, action = self._fetch(thing_id)
            if done:
                self.state = {"fetched": True}
            return False, action
        self.state.pop("fetched", None)
        if target in world.things:
            box = world.things[target]
            if "spot" not in self.state:
                self.state["spot"] = self.stand_near(*world.thing_position(box)[:2])
            tx, ty = self.state["spot"]
            if box.lid and not box.open:
                done, action = self._goto((tx, ty))
                if not done:
                    return False, action
                return False, Action(verb="open", target=target)
        elif target in world.furniture:
            tx, ty = world.furniture[target].approach or world.furniture[target].center
        else:
            return True, Action(verb="drop")
        done, action = self._goto((tx, ty))
        if not done:
            return False, action
        if self.state.get("tries", 0) >= 2:
            return True, Action(verb="drop")
        self.state["tries"] = self.state.get("tries", 0) + 1
        action = Action(verb="put", target=target)
        if target in world.things and world.things[target].lid:
            self.plan.insert(1, ("verb", "close", target))
        self._after_put = (thing_id, target)
        return True, action


def _noise(kind: str, x: float, y: float):
    from .world import Noise
    return Noise(kind, x, y, 0.2, "")


def _kind(world, thing_id: str) -> str:
    thing = world.things.get(thing_id)
    return thing.kind if thing else thing_id


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _words(text: str) -> List[str]:
    cleaned = "".join(c.lower() if c.isalnum() or c == "'" else " " for c in text)
    return cleaned.split()


def _shortest(place, start: str, goal: str) -> List[str]:
    graph: Dict[str, List[Tuple[str, float]]] = {}
    for a, b in place.edges:
        (ax, ay), (bx, by) = place.waypoints[a], place.waypoints[b]
        d = math.hypot(ax - bx, ay - by)
        graph.setdefault(a, []).append((b, d))
        graph.setdefault(b, []).append((a, d))
    best = {start: 0.0}
    previous: Dict[str, str] = {}
    queue = [(0.0, start)]
    while queue:
        cost, node = heapq.heappop(queue)
        if node == goal:
            break
        if cost > best.get(node, math.inf):
            continue
        for nxt, d in graph.get(node, []):
            new = cost + d
            if new < best.get(nxt, math.inf):
                best[nxt] = new
                previous[nxt] = node
                heapq.heappush(queue, (new, nxt))
    if goal != start and goal not in previous:
        return [goal]
    path = [goal]
    while path[-1] != start:
        path.append(previous[path[-1]])
    return list(reversed(path))
