"""The people of the house: routines, simple goals, and beliefs of their own.

The household is defined once, in ``world/household.json`` (``load_household``): role
cards, routines, plans, the goals a model may choose, the rule about what they are, and
each person's model endpoint. The realistic world reads the same file. Four people:
Marit, Tobias and Ingrid by day, and Nora, the housemate, who lives here (evenings, nights on
the sofa bed). Each may be **hosted**: played by a small model through a person-runner
(``world/people_host.py``); the world then runs the goals the model chooses with this
module's own steps (``host_goal``), speaks its words through the guard about what they
are (``host_say``), sends it what they perceive (``perception``), and keeps the routine
and the templates going whenever the model is slow, wrong, absent or set aside for a
scenario.

**They live in Norway** (``world/locale.json``, the owner's choice; they speak English
with the being). With a date (``World.date``) the year as it is kept there is in their
days (``world/household_days.py``): their first greeting carries the day ("God jul!"),
a few days change what they do (``schedule_of``: Christmas Eve dinner together, the
seventeenth of May, Midsummer Eve, New Year's Eve), and on a public holiday Nora does not
go to work. Without a date their days are as they always were.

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

**Talk is paced like people's** (``world/conversation.py``): one answer a turn, not every
remark answered, a conversation closed after a few answers and a rest from it after, and
at most a few answers a minute. The pacing decides whether they answer at all; the
template, the person's own model, or the model hosting them decides what they say.

**Household modes** (``world/household_control.py``, ``docs/research/household.md``): for
an experiment the owner or a protocol sets the household ``normal``, ``quiet`` (they stay,
start no conversation, put nothing on, and answer only the being), ``elsewhere`` (they
leave the session's room and keep out of it) or ``away`` (they walk out of the house and
stay out); per person or all (``Person.set_mode``). A scenario's script outranks a mode.
In ``quiet`` and ``elsewhere`` nobody talks over a visitor who is speaking near the being.
Beings and visitors in a room someone leaves are told so (``"Marit left the living
room"``), as they would notice it.
"""

from __future__ import annotations

import heapq
import json
import math
import os
import random
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

from . import household_days, household_life
from .api import TICK_SECONDS, Action, Body, Observation
from .conversation import TURN_SECONDS, Conversations
from .geometry import wrap as _wrap
from .moods import Mood                                     # friendship: how they feel
from .world import PERSON_FIELD_OF_VIEW, PERSON_VERTICAL_VIEW, MIN_LIGHT, TURN_RATE, WALK_SPEED, Agent

import numpy as np


@dataclass
class Belief:
    """Where a person believes a thing is: on or in what (None: they know it is not where they
    last saw it), in which room and at what point, since which tick, and how they came to
    believe it."""

    where: Optional[str]                     # furniture id, "floor", container id, agent id; None: unknown
    zone: str
    x: float
    y: float
    z: float
    tick: int
    source: str                              # saw | did | told | assumed | missing


@dataclass
class Character:
    """A person as their role card describes them: name, height, colour and walking speed,
    whether they hold the front door's key, their day (``schedule``: the hour and the plan of
    each part), what they know is inside the containers, their small talk, whether they talk
    at all, a line on who they are, the role card a model plays them from, their bed, their
    own model endpoint and their voice (``world/voices.py``: a model, its pitch and pace)."""

    name: str
    height: float
    color: Tuple[float, float, float]
    speed: float = 1.2
    key: bool = False                        # can lock and unlock the front door
    schedule: List[Tuple[float, str]] = field(default_factory=list)
    knows_inside: Dict[str, List[str]] = field(default_factory=dict)
    small_talk: List[str] = field(default_factory=list)
    talks: bool = True                       # False: never speaks or greets (the look-alike)
    description: str = ""                    # one line: who they are
    role: str = ""                           # the role card a model plays them from
    bed: Optional[str] = None                # where they sleep, if they live here (furniture id)
    mind: Dict[str, object] = field(default_factory=dict)   # their own model endpoint (url, model)
    voice: Dict[str, object] = field(default_factory=dict)  # how they sound (model, pitch, pace)


# ------------------------------------------------------------------ the household file --
HOUSEHOLD_FILE = Path(__file__).with_name("household.json")
_loaded: Dict[str, Tuple[float, Dict[str, object]]] = {}


def load_household(path: Optional[os.PathLike] = None) -> Dict[str, object]:
    """The household, defined once (``world/household.json``): role cards, routines,
    plans, the goals a person's model may choose, the rule about what they are, and
    each person's model endpoint. The realistic world reads the same file."""
    path = Path(path) if path else HOUSEHOLD_FILE
    stamp = path.stat().st_mtime
    key = str(path.resolve())
    cached = _loaded.get(key)
    if cached is None or cached[0] != stamp:
        cached = (stamp, json.loads(path.read_text(encoding="utf-8")))
        _loaded[key] = cached
    return cached[1]


def character_of(card: Dict[str, object]) -> Character:
    """A ``Character`` from a role card of the household file (the defaults where the card
    says nothing)."""
    return Character(
        str(card["name"]), float(card.get("height", 1.7)), tuple(card.get("color", (0.5, 0.5, 0.5))),
        speed=float(card.get("speed", 1.2)), key=bool(card.get("key", False)),
        schedule=[(float(h), str(p)) for h, p in card.get("schedule", [])],
        knows_inside={k: list(v) for k, v in dict(card.get("knows_inside", {})).items()},
        small_talk=list(card.get("small_talk", [])), description=str(card.get("description", "")),
        role=str(card.get("role", "")), bed=card.get("bed") or None, mind=dict(card.get("mind") or {}),
        voice=dict(card.get("voice") or {}))


def household(path: Optional[os.PathLike] = None) -> List[Character]:
    """The people of the house, from the household file (four original characters:
    Marit, Tobias and Ingrid by day, and Nora, the housemate, evenings and nights)."""
    return [character_of(card) for card in load_household(path).get("household", [])]


def _step(raw) -> tuple:
    return tuple(raw)


def plans_of(data: Dict[str, object]) -> Dict[str, Tuple[bool, str, List[tuple]]]:
    """Plans as (present while it runs, where to stand if the world starts mid-plan, steps)."""
    out: Dict[str, Tuple[bool, str, List[tuple]]] = {}
    for name, plan in dict(data.get("plans", {})).items():
        if not isinstance(plan, dict):
            continue                                   # the "about" note
        out[name] = (bool(plan.get("present", True)), str(plan.get("where", "living")),
                     [_step(step) for step in plan.get("steps", [])])
    return out


# Plans of the default household file (each world keeps its own copy, ``World.plans``).
PLANS: Dict[str, Tuple[bool, str, List[tuple]]] = plans_of(load_household())

SEARCH_ORDER = ("living room", "kitchen", "study", "bedroom", "hall", "garden")

#: Household modes (world/household_control.py): what each does is in Person.set_mode.
MODES = ("normal", "quiet", "elsewhere", "away")
#: Where someone keeping out of the session's room goes, in order (the first not in it).
REFUGES = ("kitchen", "study", "living room", "hall", "bedroom", "garden")
#: A visitor who stopped speaking less than this many ticks ago is still "speaking".
PAUSE_TICKS = 5
#: How near the being (metres) a speaking visitor is talking to it (etiquette).
ETIQUETTE_METRES = 6.0
#: How long (ticks) after a mode ends someone coming back is noticed coming in.
RETURN_TICKS = 1500
#: A room left with nobody awake in it has its lamp switched off this long (ticks) after:
#: a step through the doorway and back does not flick it off and on.
LAMP_OFF_TICKS = 15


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
        self.replies: List[Tuple[int, str, str]] = []     # (due tick, line, whom it answers or "")
        self.inbox: List[Tuple[Agent, str, float]] = []
        self.greeted: Dict[str, int] = {}
        self.introduced: set = set()
        self.conversing: Dict[str, int] = {}
        # Turns, conversations that end, and a bound a minute (world/conversation.py), on
        # a random stream of their own (the routines' stream is untouched).
        self.conversations = Conversations(seed=20_000 + seed)
        self._thinking: Deque[str] = deque()          # whom their own model is still answering
        self.reacted: set = set()
        self.doing = "idle"
        self.routine = "idle"                       # the routine plan running (or held behind a goal)
        self._after_put: Optional[Tuple[str, str]] = None
        self._put_tries: Dict[str, int] = {}
        # Hosted by a person-runner (world/people_host.py): a small model playing this
        # person's role card chooses goals and words; the world runs the goals with this
        # person's own steps, and the routine carries on whenever no goal is running.
        self.hosted = False
        self.goal: Optional[Dict[str, object]] = None
        self.goal_events: List[Dict[str, object]] = []
        self.addressed: List[Dict[str, object]] = []
        self._awaiting: Dict[int, Dict[str, object]] = {}
        self._utterances = 0
        self._sensed_heard: List[object] = []
        self._sensed_sounds: Dict[Tuple[str, str], object] = {}
        self._sensed_events: List[str] = []
        # Household control (world/household_control.py): normal | quiet | elsewhere | away.
        self.mode = "normal"
        self.mode_room: Optional[str] = None          # elsewhere: the session's room
        self.mode_since = 0
        self._was_zone: Optional[str] = None          # their zone after the last tick ("away")
        self._left_rooms: Dict[str, int] = {}         # rooms just left: when to see to their lamps
        # Friendship (docs/friendship.md): how they feel, on its own random stream — their
        # face shows it (World._person_state), training reads it (World.moods).
        self.mood = Mood.of(seed=10_000 + seed)
        self._returning_until = -1                    # coming back after a mode: noticed coming in
        self._resume_quietly = False                  # a day resumed after a mode: without its lines
        self._kept_out = False                        # elsewhere moved them or skipped a step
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
        """What they believe of where ``thing`` is, or None when they do not know."""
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
        """The kinds of things they believe are in ``container``: what they know is inside it
        (its label, or what they put or saw there), else what their beliefs put there; empty
        for nothing."""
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
        # And the one who did it, seeing me watch, knows I saw it (A believes B believes
        # what B could see while A saw B), at once: a box closed straight after leaves no
        # look in which to learn it (as in Godot, world/realistic/scripts/people.gd).
        doer = world.people.get(actor.id)
        if doer is not None and doer is not self and doer.sees(me):
            doer.others.setdefault(me.id, {})[thing_id] = truth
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
            furn = world.furniture.get(belief.where)
            if furn is not None and furn.opens and not furn.open:
                continue                               # a shut fridge shows nothing of what is in it
            dx, dy = belief.x - ex, belief.y - ey
            distance = math.hypot(dx, dy)
            if distance > 6.0:
                continue
            if distance > 0.3 and abs(_wrap(math.atan2(dy, dx) - yaw)) > fov / 2.0:
                continue
            # Out of the eyes' vertical field (a thing at their feet, looked over): not looked at,
            # so not missed — as ``look`` would not have seen it there either.
            if abs(math.atan2(belief.z + 0.05 - ez, distance) - me.gaze_pitch) > PERSON_VERTICAL_VIEW / 2.0:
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
        """A line someone else said reached them loud enough to understand (at ``level``): it
        waits for their next decision."""
        if speaker.id != self.agent.id:
            self.inbox.append((speaker, text, level))

    def touched_by(self, other: Agent) -> None:
        """``other`` touched them: they answer with a greeting when it is their turn
        (``world/conversation.py``), closing the conversation if it is time; the look-alike
        says nothing."""
        if not self.character.talks:
            return
        turn = self.conversations.turn(self.world.tick, other.id, kind="touch")
        if turn is None:
            return                                   # felt; their answer to it is still to come
        name = other.name if other.id in self.agent.known else ""
        line = f"Oh! Hello{', ' + name if name else ''}."
        if turn == "close":
            line += " " + self.conversations.closing()
            self.conversing.pop(other.id, None)
        elif other.id in self.conversations.open:
            self.conversing[other.id] = self.world.tick
        self._queue(line, soon=True, reply=other.kind == "being", to=other.id)

    def answer(self, question: str, asker: Optional[Agent] = None) -> str:
        """Their answer to ``question`` from ``asker``, always (``World.ask``: the measures'
        and the scenarios' questions, which are not paced)."""
        return self.world.mind.answer(self, asker, question)

    def _queue(self, text: str, soon: bool = False, reply: bool = False, to: str = "") -> None:
        """A line to say soon. ``reply``: it answers someone; in ``quiet`` nothing else is
        said, and ``away`` says nothing (a scenario's script outranks both). ``to``: the
        body whose turn it answers (``world/conversation.py``)."""
        if not self.scripted and (self.mode == "away" or (self.mode == "quiet" and not reply)):
            return
        delay = 1 if soon else 2 + self.rng.randrange(4)
        self.replies.append((self.world.tick + delay, text, to))

    def _addressed(self, speaker: Agent, text: str) -> bool:
        """Whether ``text`` from ``speaker`` is said to them: it names them; it names another
        person of the house (then it is not); a person speaking talks to someone else; someone
        they have been talking with in the last 20 seconds is talking to them; else they are
        spoken to when they are the person nearest the speaker, within 6 m."""
        world, me = self.world, self.agent
        words = set(_words(text))
        if me.name.lower() in words:
            return True
        for other in world.agents.values():
            if other.kind == "person" and other.id != me.id and other.name.lower() in words:
                return False
        if speaker.kind == "person":
            return False
        if world.tick - self.conversing.get(speaker.id, -10_000) < 100:     # spoke with them in the last 20 s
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
        controlled = self.mode != "normal" and not self.scripted
        for other, item in seen_agents:
            if other.kind == "person" or other.asleep or item.distance > 7.0:
                continue
            # quiet: no greetings, and only the being's own gestures answered; elsewhere:
            # nothing called into the session's room
            kept_out = self.mode == "elsewhere" and world.place.zone_at(other.x, other.y) == self.mode_room
            if controlled and (self.mode == "quiet" or kept_out):
                if other.gesture and (other.id, other.gesture_until) not in self.reacted:
                    self.reacted.add((other.id, other.gesture_until))
                    if self.mode == "quiet" and other.kind == "being" and other.gesture == "wave":
                        self._gesture_turn(other, "Hello there!" if other.id not in me.known
                                           else f"Hello, {other.name}!", reply=True)
                continue
            if self.greeted.get(other.id) != world.day and item.distance < 6.0:
                self.greeted[other.id] = world.day
                name = other.name if other.id in me.known else ""
                hello = "Good morning" if world.clock < 12 else ("Good evening" if world.clock >= 18 else "Hello")
                line = f"{hello}{', ' + name if name else ''}!"
                if other.id not in self.introduced:
                    self.introduced.add(other.id)
                    line += f" I'm {me.name}."
                day = household_days.greeting(world.household, household_days.date_of(world))
                if day:
                    line += f" {day}"              # "God jul!": the day, as they greet it
                self._queue(line)
                self.conversations.opened(world.tick, other.id)     # they began it: it counts
                self.conversing[other.id] = world.tick
            if other.gesture and (other.id, other.gesture_until) not in self.reacted:
                self.reacted.add((other.id, other.gesture_until))
                if other.gesture == "wave":
                    self._gesture_turn(other, "Hello there!" if other.id not in me.known else f"Hello, {other.name}!")
                elif other.gesture == "point" and other.gesture_target:
                    self._gesture_turn(other, self.world.mind.name_of(self, other, other.gesture_target))

    def _gesture_turn(self, other: Agent, line: str, reply: bool = False) -> None:
        """A wave or a point answered, when it is their turn (``world/conversation.py``)."""
        world = self.world
        turn = self.conversations.turn(world.tick, other.id, kind="gesture")
        if turn is None:
            return
        if turn == "close":
            line = f"{line} {self.conversations.closing()}"
            self.conversing.pop(other.id, None)
        elif other.id in self.conversations.open:
            self.conversing[other.id] = world.tick
        self._queue(line, reply=reply, to=other.id)

    # ------------------------------------------------------------- schedule --
    def _jitter(self, day: int, index: int) -> float:
        # A fixed draw for (seed, day, part), asked for every tick: drawn once and kept (a few
        # days' worth; seeding a generator each tick was most of a person's tick).
        key = (self.seed, day, index)
        kept = self.__dict__.setdefault("_jitters", {})
        value = kept.get(key)
        if value is None:
            if len(kept) > 256:
                kept.clear()
            value = kept[key] = random.Random(self.seed * 1009 + day * 31 + index).uniform(-0.1, 0.1)
        return value

    def schedule_of(self, day: int) -> List[Tuple[float, str]]:
        """Their day on world day ``day``: a day the year keeps may change it (Christmas
        Eve dinner together, ``world/household_days.py``), a public holiday may give
        them their card's ``holiday`` one; without a date, always their usual one."""
        date = household_days.date_of(self.world, day)
        if date is None:
            return self.character.schedule
        return household_days.schedule_on(getattr(self.world, "household", None) or {}, self.agent.name,
                                          self.character.schedule, date)

    def _active(self) -> Optional[Tuple[Tuple[int, int], str]]:
        """The part of their day under way now: its key (day, index) and its plan's name. Each
        part begins at its hour moved by a small jitter of their own; before today's first
        part, yesterday's last runs on (New Year's Eve's goes past midnight). None when they
        have no day at all."""
        day, hour = self.world.day, self.world.clock
        schedule = self.schedule_of(day)
        active = None
        for index, (start, name) in enumerate(schedule):
            if hour >= start + self._jitter(day, index):
                active = ((day, index), name)
        if active is None:                         # before today's first part: yesterday's last
            before = self.schedule_of(day - 1)     # (New Year's Eve's runs on past midnight)
            if not before:
                return None
            index = len(before) - 1
            active = ((day - 1, index), before[index][1])
        return active

    def settle(self) -> None:
        """Be where the routine says at the world's starting time (no walking there)."""
        active = self._active()
        world, me = self.world, self.agent
        if active is None:
            me.present = False
            return
        key, name = active
        present, where, steps = world.plans[name]
        self.current = key
        if not present:
            me.present = False
            self.plan = deque()
        else:
            x, y = world.place.waypoints.get(where, world.place.spawn["person"][:2])
            me.present = True
            me.posture, me.seat, me._seat_z, me.asleep = "standing", None, 0.0, False
            me.x, me.y = world.free_spot(x, y, me.id)
            self.plan = deque(step for step in steps if step[0] != "arrive")
            rest = next((step for step in steps if step[0] == "rest"), None)
            if rest is not None and rest[1] in world.furniture:
                world.lay_in_bed(me.name, asleep=True, bed=rest[1])   # asleep already, in their own bed
                self.plan = deque([rest])
        self.doing = self.routine = name
        if self.character.key:
            spots = world.household_spots
            door = world.doors.get(spots.door_out) if spots.door_out else None
            if door is not None:
                world._set_door(door, False)
                door.locked = not present
        lit = self._fire_by_now(key)
        hearth, _ = world.household_spots.spot("hearth")
        if lit is not None and hearth is not None:
            world.set_fire(lit, hearth)
        if me.present:                             # the lamp of the dark room they are in, on
            self._light_room(world.place.zone_at(me.x, me.y), quiet=True)

    def _fire_by_now(self, key: Tuple[int, int]) -> Optional[bool]:
        """Whether their routine has left the fire lit when the world starts in the middle of
        their day: the last fire step of yesterday's parts and of today's up to the one running
        now (``key``), or None if their days light none. So a world started at eleven on New
        Year's Eve has the fire Marit lit that evening still burning, as one started at half
        past seven on any evening has."""
        day, index = key
        lit = None
        for d in (day - 1, day):
            for i, (_, name) in enumerate(self.schedule_of(d)):
                if d == day and i > index:
                    break
                for step in self.world.plans.get(name, (False, "", []))[2]:
                    if step[0] == "fire":
                        lit = bool(step[1])
        return lit

    def _schedule(self) -> None:
        """Start the part of their day that is due, once (never while a scenario has them): a
        goal under way is cancelled for it, its lines are left out right after a household
        mode, and an arrival comes first when they are out for a part spent at home. While the
        household's mode keeps them away, only the routine's name moves on."""
        if self.scripted:
            return
        active = self._active()
        if active is None or active[0] == self.current:
            return
        key, name = active
        self.current = key
        if self.mode == "away":                    # out of the house: the day waits for them
            self.routine = name
            return
        if self.goal is not None:                  # the day goes on: the routine's next part wins
            self._end_goal("cancelled", f"time for {name}", restore=False)
        present, _, steps = self.world.plans[name]
        steps = list(steps)
        if self._resume_quietly:                   # back after a household mode: no lines again
            steps = [step for step in steps if step[0] != "say"]
            self._resume_quietly = False
        if present and not self.agent.present and (not steps or steps[0][0] != "arrive"):
            steps.insert(0, ("arrive",))           # back from away into a part spent at home
        self.plan = deque(steps)
        self.state = {}
        self.doing = self.routine = name

    def do(self, steps: List[tuple]) -> None:
        """Script this person (scenarios): routines stop; these steps run in order. A
        model hosting them is set aside: goals end, and their words are the templates'."""
        if self.goal is not None:
            self._end_goal("cancelled", "a scenario is running", restore=False)
        self._answer_awaiting(all_=True)
        self.scripted = True
        self.plan = deque(steps)
        self.state = {}
        self.doing = "scripted"

    @property
    def idle(self) -> bool:
        """Whether their plan has nothing left in it."""
        return not self.plan

    # --------------------------------------------------------------- ticking --
    def decide(self) -> Action:
        """Their action this tick: the part of the day due, their goal checked, the model's
        replies taken in, the lines said to them answered when it is their turn, the
        household's mode kept (out of the room, out of the house), the next step of their
        plan, and a line that is due said (unless they hold back while a visitor speaks)."""
        world, me = self.world, self.agent
        self._schedule()
        self._check_goal()
        if hasattr(world.mind, "poll"):
            for text in world.mind.poll(self):
                self._queue(text, soon=True, reply=True, to=self._thinking.popleft() if self._thinking else "")
        for speaker, text, _level in self.inbox:       # only lines loud enough to understand reach it
            if household_life.listen(self, speaker, text):  # its answer to "who was it?"
                continue
            if self.character.talks and self._addressed(speaker, text) and self._may_answer(speaker):
                self._take_turn(speaker, text)
        self.inbox = []
        self._answer_awaiting()
        household_life.tick(self)                    # told by name, "who was it?", the mirror
        if self.mode == "elsewhere" and me.present and not self.scripted:
            self._keep_out()
        elif self.mode == "away" and me.present and not self.scripted \
                and not any(step[0] == "leave" for step in self.plan):
            self._go_away(False)                   # back in the house (a scenario set them there)
        arriving = bool(self.plan) and self.plan[0][0] == "arrive"
        action = self._run() if (me.present or arriving) else Action()
        if me.present and not me.asleep and action.say is None and not self._holding_back():
            due = [r for r in self.replies if r[0] <= world.tick]
            if due:
                first = min(due)
                self.replies.remove(first)
                action.say = first[1]
                if first[2]:
                    self.conversations.said(first[2])     # the turn is over
        return action

    def _take_turn(self, speaker: Agent, text: str) -> None:
        """A line said to them: answered if it is their turn (``world/conversation.py``),
        by whatever speaks for them (``_respond``), or the conversation closed."""
        world, me = self.world, self.agent
        named = me.name.lower() in _words(text)
        grace = TURN_SECONDS
        if self.hosted and not self.scripted:            # their model's grace, and a little more
            grace = max(grace, float(world.host_settings.get("reply_grace_seconds", 12.0)) + 3.0)
        turn = self.conversations.turn(world.tick, speaker.id, text, named=named, grace_seconds=grace)
        household_life.asked(self, speaker, text, turn is not None)    # its questions, logged
        if turn is None:
            return
        if turn == "close":
            self._close_conversation(speaker, text)
            return
        if speaker.id in self.conversations.open:      # a question by name while resting: no new one
            self.conversing[speaker.id] = world.tick
        self._respond(speaker, text)

    def _close_conversation(self, speaker: Agent, text: str) -> None:
        """Their last turn: a question is still answered (from their beliefs), then they
        close the conversation and go back to what they were doing. The closing turn is
        the pacing's own: no model is asked for it."""
        from .minds import TemplateMind

        world = self.world
        mind = world.mind if isinstance(world.mind, TemplateMind) else TemplateMind()
        answer = TemplateMind.grounded(mind, self, speaker, text) if text else None
        line = self.conversations.closing()
        self.conversing.pop(speaker.id, None)
        self._queue(f"{answer} {line}" if answer else line, reply=True, to=speaker.id)
        if self.hosted:
            self._note_addressed(speaker, text, "closed")

    def _respond(self, speaker: Agent, text: str) -> None:
        """Someone spoke to this person and it is their turn. Hosted (and no scenario
        running), their model gets ``reply_grace_seconds`` to answer, and the template
        answers if it has not; a question about what they are is always the owner's
        (``world/nature.py``)."""
        world = self.world
        nature = world.nature
        if self.hosted and not self.scripted and not nature.asks(text):
            from .minds import TemplateMind
            mind = world.mind if isinstance(world.mind, TemplateMind) else TemplateMind()
            fallback = TemplateMind.reply(mind, self, speaker, text)        # grounded in beliefs; may learn
            uid = self._note_addressed(speaker, text, None)
            grace = float(world.host_settings.get("reply_grace_seconds", 12.0))
            self._awaiting[uid] = {"fallback": fallback, "due": world.tick + max(1, int(grace / TICK_SECONDS)),
                                   "to": speaker.id}
            return
        reply = world.mind.reply(self, speaker, text)
        if reply:
            self._queue(reply, reply=True, to=speaker.id)
        elif hasattr(world.mind, "poll"):
            self._thinking.append(speaker.id)            # their model is answering: the turn waits
        else:
            self.conversations.said(speaker.id)          # nothing to say after all
        if self.hosted:
            self._note_addressed(speaker, text, "deflected" if nature.asks(text) else "template")

    def _note_addressed(self, speaker: Agent, text: str, answered: Optional[str]) -> int:
        self._utterances += 1
        known = speaker.id in self.agent.known
        self.addressed.append({"id": self._utterances, "speaker": speaker.name if known else "",
                               "speaker_id": speaker.id, "text": text, "answered": answered,
                               "tick": self.world.tick})
        del self.addressed[:-50]
        return self._utterances

    def _answer_awaiting(self, all_: bool = False) -> None:
        """The model did not answer in time (or is set aside): the template's answer."""
        tick = self.world.tick
        for uid in sorted(self._awaiting):
            entry = self._awaiting[uid]
            if all_ or tick >= entry["due"]:
                del self._awaiting[uid]
                if entry["fallback"]:
                    self._queue(str(entry["fallback"]), soon=True, reply=True, to=str(entry.get("to", "")))
                else:
                    self.conversations.said(str(entry.get("to", "")))

    def after_tick(self) -> None:
        """After the world's tick: their mood moves on (a bump hurts it); what they sensed is
        kept for their runner; a put they tried is checked (tried again, then dropped after
        three tries) and believed where it went; they look round every fifth tick; leaving a
        room is noticed (its lamp turned off a while after) and a dark room's lamp lit."""
        world, me = self.world, self.agent
        self.mood.step(TICK_SECONDS)                                       # friendship
        if any("bump" in str(e) for e in me.events):                      # friendship
            self.mood.hurt(0.15)
        if self.hosted:                               # what they sensed, for their runner
            self._sensed_events.extend(me.events)
            self._sensed_heard.extend(me.heard)
            self._sensed_sounds.update(me.sounds)
            del self._sensed_events[:-200]
            del self._sensed_heard[:-200]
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
                household_life.put(self, thing_id, target)        # put where it could not see
                if target in world.things and world.things[target].lid:
                    kinds = self.inside.setdefault(target, [])
                    if thing.kind not in kinds:
                        kinds.append(thing.kind)
        if me.present and (self.world.tick + self.stagger) % 5 == 0:
            self.look()
        zone = world.place.zone_at(me.x, me.y) if me.present else "away"
        if self._was_zone is not None and zone != self._was_zone:
            self._moved(self._was_zone, zone)
            self._left_rooms[self._was_zone] = world.tick + LAMP_OFF_TICKS
        self._left_rooms.pop(zone, None)              # back in it: its lamp stays as it is
        self._was_zone = zone
        for room in sorted(self._left_rooms):
            if world.tick >= self._left_rooms[room]:
                del self._left_rooms[room]
                self._left_room(room)
        self._light_room(zone)

    # ------------------------------------------------------------- the lamps --
    def _light_room(self, room: str, quiet: bool = False) -> None:
        """Awake and up in a dark room, its lamp on: as they come in, or as the day goes. (They
        reach the switch by the doorway on their way in; one already sitting there is taken
        to get up to it without stopping what they do.) ``quiet``: already on when the world
        starts."""
        world, me = self.world, self.agent
        if not me.present or me.asleep or me.posture == "lying":
            return
        light = world.light_of(room)
        if light is None or light.lit or not world.dark(room):
            return
        zone_at = world.place.zone_at                 # in the room, not in its doorway
        if all(zone_at(me.x + dx, me.y + dy) == room for dx, dy in ((0.3, 0), (-0.3, 0), (0, 0.3), (0, -0.3))):
            world.set_light(light.id, True, None if quiet else me, quiet=quiet)

    def _left_room(self, room: str) -> None:
        """Out of a room with nobody awake left in it (``LAMP_OFF_TICKS`` after they left):
        its lamp off behind them."""
        world, me = self.world, self.agent
        light = world.light_of(room)
        if light is not None and light.lit and not world.awake_in(room, but=me):
            world.set_light(light.id, False, me)

    def _lights_out(self) -> None:
        """Going to sleep: every lamp in a room with nobody else awake in it off, so the house
        is dark for the night (the being's too, if it sleeps with its lamp on)."""
        world, me = self.world, self.agent
        for light in world.lights.values():
            if light.lit and not world.awake_in(light.room, but=me):
                world.set_light(light.id, False, me)

    # ------------------------------------------------------- household modes --
    def set_mode(self, mode: str, room: Optional[str] = None, immediate: bool = False) -> Dict[str, object]:
        """The household's mode for this person (``world/household_control.py``):

        * ``normal`` — their day as usual (coming back if they were away);
        * ``quiet`` — they stay and go on with their day, but start no conversation (no
          greetings, no lines of their routine, no film put on, no small talk); they
          answer only the being when it speaks to them, and wait while a visitor near the
          being is speaking;
        * ``elsewhere`` — they leave ``room`` (the session's) and keep out of it: steps
          that would take them in are skipped, things there are not fetched;
        * ``away`` — they leave the house (waking, putting down what they hold, walking out
          of the gate) and stay out; the day goes on without them until the mode ends.

        ``immediate``: be there at once (out of the room, out of the house, or back where
        their day has them) instead of walking. A running scenario's script outranks the
        mode (it applies again when the script is done). Returns their state."""
        if mode not in MODES:
            raise ValueError(f"a household mode is one of {MODES}")
        world, me = self.world, self.agent
        old = self.mode
        self.mode, self.mode_since = mode, world.tick
        self.mode_room = room if mode == "elsewhere" else None
        self._was_zone = world.place.zone_at(me.x, me.y) if me.present else "away"
        if old in ("elsewhere", "away") and mode != "away" and not (old == mode == "elsewhere"):
            self._returning_until = world.tick + RETURN_TICKS
        if self.scripted:
            return self.mode_state()
        if mode == "quiet" and old != "quiet":
            self.replies = []                       # quiet from now: nothing already on their lips
        if mode == "away":
            self._go_away(immediate)
            return self.mode_state()
        if old == "away":                           # back: the part of the day they would be in
            if immediate:
                self.settle()
                self.plan = deque(step for step in self.plan if step[0] != "say")
                self.state = {}
                self._was_zone = world.place.zone_at(me.x, me.y) if me.present else "away"
            else:
                self._resume_quietly = True
                self.current = None
        elif old == "elsewhere" and (self._kept_out or not self.plan):
            self._resume_quietly = True             # what was skipped: the day's part again
            self.current = None
        self._kept_out = False
        if mode == "elsewhere":
            if self.goal is not None and any(self._leads_in(step) for step in self.plan):
                self._end_goal("cancelled", f"keeping out of the {room}")
            if immediate and me.present and world.place.zone_at(me.x, me.y) == room:
                if me.holding:
                    world.move_thing(me.holding, "floor", (me.x, me.y))
                self._stand_now()
                x, y = world.place.waypoints[self._refuge()]
                me.x, me.y = world.free_spot(x, y, me.id)
                self.state = {}
                self._kept_out = True
        return self.mode_state()

    def mode_state(self) -> Dict[str, object]:
        """Their household mode as it is reported: the mode, its room, since when, whether
        they are in the house and where, and whether a scenario has them."""
        world, me = self.world, self.agent
        return {"name": me.name, "mode": self.mode, "room": self.mode_room, "since": self.mode_since,
                "present": me.present, "zone": world.place.zone_at(me.x, me.y) if me.present else "away",
                "scripted": self.scripted}

    def _stand_now(self) -> None:
        me = self.agent
        if me.seat or me.posture != "standing" or me.asleep:
            me.posture, me.seat, me.asleep = "standing", None, False
            me._seat_z = 0.0

    def _go_away(self, immediate: bool) -> None:
        """Leave the house for the ``away`` mode: their goal and pending lines dropped. With
        ``immediate`` they are gone at once, putting down what they hold; else they wake, turn
        off their screen, stand, put things away and walk out of the gate."""
        world, me = self.world, self.agent
        if self.goal is not None:
            self._end_goal("cancelled", "asked to leave the house", restore=False)
        self._awaiting.clear()
        self.replies = []
        self.state = {}
        if not me.present:
            self.plan = deque()
            return
        if immediate:
            if me.holding:
                world.move_thing(me.holding, "floor", (me.x, me.y))
            self._stand_now()
            me.present = False
            self.plan = deque()
        else:
            steps: List[tuple] = [("verb", "wake")] if me.asleep else []
            steps += [("screen", "stop"), ("stand",), ("put_away",), ("leave",)]
            self.plan = deque(steps)
        self.doing = "going out"

    def _may_answer(self, speaker: Agent) -> bool:
        """quiet: only the being is answered; away: no one (a scenario's script outranks
        both)."""
        if self.scripted:
            return True
        return self.mode in ("normal", "elsewhere") or (self.mode == "quiet" and speaker.kind == "being")

    def _holding_back(self) -> bool:
        """Etiquette (quiet, elsewhere): not a word while a visitor near the being speaks."""
        if self.mode not in ("quiet", "elsewhere") or self.scripted:
            return False
        world = self.world
        beings = [a for a in world.agents.values() if a.kind == "being" and a.present]
        for visitor in world.agents.values():
            if visitor.kind != "visitor" or not visitor.present:
                continue
            if visitor.speaking_until + PAUSE_TICKS < world.tick:
                continue
            for being in beings:
                if math.hypot(visitor.x - being.x, visitor.y - being.y) <= ETIQUETTE_METRES \
                        or world.place.zone_at(visitor.x, visitor.y) == world.place.zone_at(being.x, being.y):
                    return True
        return False

    def _refuge(self) -> str:
        """Where to wait out of the session's room: their day's own place if it is not in
        it, else the first of ``REFUGES`` that is not."""
        world = self.world
        candidates = []
        planned = world.plans.get(self.routine)
        if planned is not None:
            candidates.append(planned[1])
        for zone in REFUGES:
            candidates += world.place.zone_waypoints.get(zone, [])
        for name in candidates:
            if name in world.place.waypoints and name not in ("gate", "away") \
                    and self._well_inside(*world.place.waypoints[name]):
                return name
        return "gate"

    def _well_inside(self, x: float, y: float) -> bool:
        """A place well inside a room other than the session's (not a doorway on its edge)."""
        zone_at = self.world.place.zone_at
        zone = zone_at(x, y)
        if zone in (self.mode_room, "away"):
            return False
        return all(zone_at(x + dx, y + dy) == zone for dx, dy in ((0.5, 0), (-0.5, 0), (0, 0.5), (0, -0.5)))

    def _destinations(self, step: tuple) -> List[Tuple[float, float]]:
        """Where a step would take them (or what it reaches for), as far as can be told."""
        world, me = self.world, self.agent
        kind = step[0]
        out: List[Optional[Tuple[float, float]]] = []

        def at(target) -> Optional[Tuple[float, float]]:
            try:
                return self._point(target)
            except (KeyError, ValueError, TypeError, IndexError):
                return None

        def believed(thing) -> Optional[Tuple[float, float]]:
            belief = self.where_is(thing) if thing and me.holding != thing else None
            if belief is None or belief.where in world.agents:
                return None
            return belief.x, belief.y

        if kind in ("goto", "sit", "rest") and len(step) > 1:
            out.append(at(step[1]))
        elif kind == "give" and len(step) > 2:
            out.append(at(step[2]))
        elif kind == "fetch" and len(step) > 1:
            out.append(believed(step[1]))
        elif kind == "put" and len(step) > 1:
            thing, target = (step[1], step[2]) if len(step) > 2 else (me.holding, step[1])
            out.append(believed(thing))
            if target in world.furniture or target in world.things:
                out.append(at(target))
        elif kind == "fire":
            hearth = step[2] if len(step) > 2 else "hearth"
            out.append(at(hearth) if hearth in world.furniture else None)
        elif kind in ("open", "close") and len(step) > 1 and step[1] in world.things:
            out.append(at(step[1]))
        elif kind == "verb" and len(step) > 2 and step[2] and step[2] != me.id:
            target = step[2]
            if target in world.furniture or target in world.things or target in world.agents:
                out.append(at(target))
        elif kind == "screen" and len(step) > 1 and step[1] == "play" \
                and getattr(world, "activities", None) is not None:
            out += [world.furniture[s].center for s in world.activities.screens if s in world.furniture]
        return [p for p in out if p is not None]

    def _leads_in(self, step: tuple) -> bool:
        """elsewhere: whether a step would take them into the session's room."""
        room, zone_at = self.mode_room, self.world.place.zone_at
        return room is not None and any(zone_at(x, y) == room for x, y in self._destinations(step))

    def _keep_out(self) -> None:
        """elsewhere: skip what would take them into the room; if in it, go out first."""
        world, me = self.world, self.agent
        for _ in range(32):
            if not self.plan or not self._leads_in(self.plan[0]):
                break
            self.plan.popleft()
            self.state = {}
            self._kept_out = True
        if world.place.zone_at(me.x, me.y) != self.mode_room:
            return
        refuge = self._refuge()
        head = self.plan[0] if self.plan else None
        if head is not None and (head == ("goto", refuge) or head[0] == "leave" or head[:2] == ("verb", "wake")):
            return                                 # on their way out already
        steps: List[tuple] = [("verb", "wake")] if me.asleep else []
        steps.append(("goto", refuge))
        self.plan.extendleft(reversed(steps))
        self.state = {}
        self._kept_out = True

    def _moved(self, before: str, after: str) -> None:
        """Their zone changed. Leaving the session's room (elsewhere) or on their way out
        of the house (away), beings and visitors in the room they leave notice it; coming
        back after a mode ends, those in the room they come into do."""
        world, me = self.world, self.agent
        moving = not self.scripted and ((self.mode == "elsewhere" and before == self.mode_room)
                                        or self.mode == "away")
        returning = world.tick <= self._returning_until and after != "away"
        if not (moving or returning):
            return
        for other in world.agents.values():
            if other.kind not in ("being", "visitor") or not other.present or other.asleep:
                continue
            where = world.place.zone_at(other.x, other.y)
            who = me.name if me.id in other.known else "someone"
            if moving and where == before:
                world._event(other, f"{who} left" if after == "away" else f"{who} left the {before}")
            elif returning and where == after:
                world._event(other, f"{who} came into the {after}")
                self._returning_until = -1
        note = getattr(world, "household_events", None)
        if note is not None and (moving or returning):
            note.append({"tick": world.tick, "clock": round(world.clock, 4), "day": world.day,
                         "kind": "moved", "person": me.name, "from": before, "to": after,
                         "mode": self.mode})

    # ---------------------------------------------------------------- hosting --
    def host(self, on: bool = True) -> None:
        """A person-runner takes this person (``on``) or lets them go back to their
        routine and templates (any goal ends; any question waiting gets its template
        answer)."""
        if on and not self.hosted:
            self._sensed_events, self._sensed_heard, self._sensed_sounds = [], [], {}
            if getattr(self.world, "activities", None) is not None:
                self.world.activities.set_frame_size(self.agent, 0)     # words, not film frames
        if not on:
            if self.goal is not None:
                self._end_goal("cancelled", "the runner let go")
            self._answer_awaiting(all_=True)
            self.addressed, self.goal_events = [], []
        self.hosted = on

    def host_goal(self, goal: Dict[str, object], say: Optional[str] = None,
                  reply_to: Optional[int] = None) -> Tuple[bool, str]:
        """Run a goal the person's model chose (validated; see ``world/hosting.py``).
        Returns (accepted, what it became or why not). A ``talk`` goal's words are said
        on arriving (guarded like any line; they answer ``reply_to``, if given)."""
        from .hosting import expand_goal

        world, me = self.world, self.agent
        if self.scripted:
            return False, "a scenario is running: people follow its script"
        if not me.present:
            return False, f"{me.name} is not in the house"
        if not isinstance(goal, dict) or not goal.get("do"):
            return False, "a goal is {'do': ..., and its arguments}"
        do = str(goal["do"])
        if do == "routine":
            if self.goal is not None:
                self._end_goal("done", "back to the routine")
            return True, "back to the routine"
        if me.asleep and do != "sleep":
            return False, f"{me.name} is asleep"
        if self.mode == "away":
            return False, f"{me.name} is going out of the house (household mode: away)"
        if self.mode == "quiet" and do == "talk" and reply_to is None:
            return False, "the household is quiet: speak only when the young one speaks to you"
        if self.goal is not None and self.goal["goal"] == goal:
            return True, "already doing that"                # a model repeating itself: let it run
        steps, error = expand_goal(self, goal)
        if error:
            return False, error
        if self.mode == "elsewhere" and any(self._leads_in(step) for step in steps):
            return False, f"keep out of the {self.mode_room} for now (household mode: elsewhere)"
        if say and do == "talk":
            answered = None
            try:
                answered = self._awaiting.pop(int(reply_to), None)
            except (TypeError, ValueError):
                pass
            if answered is None:                         # words of their own: the minute's bound
                if not self.conversations.may_say(world.tick):
                    return False, self._enough()
                self.conversations.spoke(world.tick)
            line, _ = self.world.nature.guard(" ".join(str(say).split())[:300], me.name)
            steps.append(("say", line))
        saved = self.goal["saved"] if self.goal is not None else (self.plan, self.routine)
        if self.goal is not None:
            self._end_goal("cancelled", "a new goal", restore=False)
        seconds = float(world.host_settings.get("goal_max_seconds", 600.0))
        self.goal = {"goal": dict(goal), "started": world.tick, "saved": saved,
                     "deadline": world.tick + int(seconds / TICK_SECONDS)}
        self.plan = deque(steps)
        self.state = {}
        self.doing = f"goal:{do}"
        return True, " ".join(str(step[0]) for step in steps) or do

    def host_say(self, text: str, reply_to: Optional[int] = None) -> Tuple[bool, str, Optional[str]]:
        """Words from the person's model: (spoken, the line or why not, why it was guarded).
        A reply to someone (``reply_to``) that comes after the template answered is
        dropped; any line that breaks the rule about what they are becomes the
        deflection (``world/nature.py``)."""
        me = self.agent
        if self.scripted:
            return False, "a scenario is running: people follow its script", None
        if not me.present or me.asleep:
            return False, f"{me.name} is {'asleep' if me.asleep else 'not in the house'}", None
        text = " ".join(str(text or "").split())[:300]
        if not text:
            return False, "nothing to say", None
        if self.mode == "quiet" and reply_to is None:
            return False, "the household is quiet: speak only when the young one speaks to you", None
        text, why = self.world.nature.guard(text, me.name)
        to = ""
        if reply_to is not None:
            try:
                reply_to = int(reply_to)
            except (TypeError, ValueError):
                return False, "reply_to is the id of what was said to them", None
            entry = self._awaiting.pop(reply_to, None)
            if entry is None:
                return False, "too late: the template already answered", why
            to = str(entry.get("to", ""))
        elif not self.conversations.may_say(self.world.tick):
            return False, self._enough(), why               # unasked: the minute's bound
        else:
            self.conversations.spoke(self.world.tick)
        self._queue(text, soon=True, reply=True, to=to)
        return True, text, why

    def _enough(self) -> str:
        from .conversation import PER_MINUTE

        return (f"{self.agent.name} has said enough for now ({PER_MINUTE} lines a minute at most): "
                f"speak when someone speaks to you")

    def _check_goal(self) -> None:
        if self.goal is not None and self.world.tick >= int(self.goal["deadline"]):
            self._end_goal("cancelled", "it took too long")

    def _end_goal(self, status: str, why: str, restore: bool = True) -> None:
        goal, self.goal = self.goal, None
        if goal is None:
            return
        self.goal_events.append({"goal": goal["goal"], "status": status, "why": why, "tick": self.world.tick})
        del self.goal_events[:-20]
        if restore and not self.scripted:
            plan, routine = goal["saved"]
            self.plan, self.state, self.doing = plan, {}, routine
            if status == "done" and self.hosted:          # a moment for their model to choose again
                linger = float(self.world.host_settings.get("decide_every_seconds", 10.0))
                self.plan.appendleft(("wait", linger))

    def observation(self) -> Observation:
        """What this person senses, egocentric like a being's ``Observation``: what their
        eyes see now (their wide field), and everything heard, sounded and felt since the
        last one. Built for their runner; nothing in it is the world's truth."""
        world, me = self.world, self.agent
        seen = world.perceive(me, PERSON_FIELD_OF_VIEW, PERSON_VERTICAL_VIEW) if me.present else []
        touching = [t for t in (me.holding, me.seat) if t]
        touching += [c for c in me.contacts if c not in touching]
        body = Body(position=(round(me.x, 4), round(me.y, 4), round(me.base_z, 4)),
                    heading=round(_wrap(me.heading), 4), gaze=(round(me.gaze_yaw, 4), round(me.gaze_pitch, 4)),
                    posture=me.posture, speed=round(me.speed, 4), holding=me.holding, touching=touching,
                    asleep=me.asleep)
        media = []
        if getattr(world, "activities", None) is not None and me.present and not me.asleep:
            media = world.activities.media(me, seen)
            for m in media:
                m.frame, m.frame_size = None, 0
        obs = Observation(agent=me.name, tick=world.tick, clock=round(world.clock, 4), day=world.day, seen=seen,
                          heard=list(self._sensed_heard), sounds=list(self._sensed_sounds.values()), body=body,
                          events=list(self._sensed_events), media=media)
        self._sensed_events, self._sensed_heard, self._sensed_sounds = [], [], {}
        return obs

    def perception(self) -> Dict[str, object]:
        """One message for the runner: the observation, and this person's own state —
        their routine, goal, what was said to them, their beliefs (what they saw, did or
        were told; never the world's truth), and what they know today of the household's
        life (``household_life.known``: dinner, what happened)."""
        from .minds import TemplateMind

        world, me = self.world, self.agent
        words = TemplateMind()
        beliefs = []
        for thing_id, belief in sorted(self.beliefs.items()):
            entry = {"thing": thing_id, "kind": _kind(world, thing_id), "source": belief.source,
                     "tick": belief.tick, "zone": belief.zone}
            if belief.where is None:
                entry["where"], entry["words"] = None, "not where they last saw it"
            else:
                holder = world.agents.get(belief.where)
                entry["where"] = holder.name if holder is not None else belief.where
                entry["words"] = words.place_words(self, belief)
            beliefs.append(entry)
        person = {
            "name": me.name, "present": me.present, "asleep": me.asleep, "scripted": self.scripted,
            "hosted": self.hosted, "routine": self.routine, "doing": self.doing,
            "room": world.place.zone_at(me.x, me.y) if me.present else "away",
            "goal": dict(self.goal["goal"]) if self.goal is not None else None,
            "goal_events": list(self.goal_events), "addressed": list(self.addressed),
            "awaiting": sorted(self._awaiting), "beliefs": beliefs,
            "inside": {k: list(v) for k, v in self.inside.items()},
            "household": {"mode": self.mode, "room": self.mode_room},
            "today": household_days.today(world),       # the date, the day, where they live
            "known": household_life.known(self),        # dinner, what happened: theirs to know
        }
        self.goal_events, self.addressed = [], []
        return {"observation": self.observation().to_dict(), "person": person}

    # ----------------------------------------------------------------- steps --
    def _run(self) -> Action:
        """Work through their plan: steps that take no time chain within the tick (eight at
        most), and the first that needs one gives this tick's action. A goal whose steps are
        all done ends, and the routine carries on."""
        for _ in range(8):                         # instantaneous steps chain within a tick
            if self.goal is not None and not self.plan:
                self._end_goal("done", "")         # the goal is done: the routine carries on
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
        """One step of a plan, ``(kind, *arguments)``: whether it is done, and the action it
        takes this tick, if any. The kinds: say, wait, verb, fidget, screen, drop, stand,
        arrive, leave, goto, face, sit, fetch, put, open, close, give, rest, look, put_away,
        fire, lock, unlock, shut, restock, tidy and life (the mirror play's own,
        ``world/household_life.py``); an unknown step is skipped."""
        kind = step[0]
        world, me = self.world, self.agent
        if kind == "say":
            if self.mode == "quiet" and not self.scripted:
                return True, None                  # quiet: the routine's lines go unsaid
            if self._holding_back():
                return False, None                 # a visitor is speaking to the being: wait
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
            if step[1] == "play" and self.mode == "quiet" and not self.scripted:
                return True, None                  # quiet: nothing put on
            if getattr(world, "activities", None) is not None:
                world.activities.person_screen(me, step[1])
            return True, None
        if kind == "drop":
            return True, (Action(verb="drop") if me.holding else None)
        if kind == "stand":
            return True, (Action(verb="stand") if me.posture != "standing" else None)
        if kind == "arrive":
            if not me.present:
                spots = world.household_spots
                if spots.outside:                   # by the gate, and in at the door
                    gx, gy = world.place.gate
                    gy += 0.4
                else:                               # no door out in this home: by its way in
                    gx, gy = world.place.waypoints[spots.entrance]
                me.present = True
                me.x, me.y = world.free_spot(gx, gy, me.id)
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
        if kind in ("open", "close"):
            return self._open_close(str(step[1]), kind)
        if kind == "give":
            return self._give(str(step[1]), str(step[2]))
        if kind == "rest":
            return self._rest(str(step[1]))
        if kind == "look":
            self.look(fov=2.0 * math.pi)
            return True, None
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
            hearth = step[2] if len(step) > 2 else "hearth"
            if hearth not in world.furniture:
                return True, None                  # no hearth in this house (world/household_spots.py)
            if not self.state.get("there"):
                done, action = self._goto(hearth)
                if not done:
                    return False, action
                self.state = {"there": True}
            world.set_fire(bool(step[1]), hearth)
            return True, None
        if kind in ("lock", "unlock"):
            door = world.doors.get(step[1])
            if door is not None and self.character.key:
                door.locked = kind == "lock"
                world._noises.append(_noise("click", *world._mid(door)))
            return True, None
        if kind == "shut":
            door = world.doors.get(step[1])
            if door is not None and door.open:
                return True, Action(verb="close", target=door.id)
            return True, None
        if kind == "restock":
            for thing_id in world.restock():
                self.beliefs[thing_id] = replace(self._truth(world.things[thing_id]), source="did")
            return True, None
        if kind == "life":                           # the mirror play (world/household_life.py)
            return household_life.step(self, step)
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

    def _open_close(self, target: str, verb: str) -> Tuple[bool, Optional[Action]]:
        """Go up to a door or a box and open or close it."""
        world, me = self.world, self.agent
        kind, obj = world.resolve(me, target)
        if kind not in ("door", "thing", "furniture") or (kind == "thing" and not obj.lid) \
                or (kind == "furniture" and not obj.opens):
            return True, None
        if obj.open == (verb == "open"):
            return True, None
        if kind == "door":
            (ax, ay), (bx, by) = obj.a, obj.b
            mx, my = (ax + bx) / 2.0, (ay + by) / 2.0
            nx, ny = -(by - ay), bx - ax
            norm = math.hypot(nx, ny) or 1.0
            nx, ny = nx / norm, ny / norm
            if (me.x - mx) * nx + (me.y - my) * ny < 0:
                nx, ny = -nx, -ny
            centre = (mx, my)
            spot = (mx + 0.6 * nx, my + 0.6 * ny)
        elif kind == "furniture":                  # the fridge: stand at its front
            centre = obj.center
            spot = self.state.get("spot") or obj.approach or self.stand_near(*centre)
        else:
            centre = world.thing_position(obj)[:2]
            spot = self.state.get("spot") or self.stand_near(*centre)
        self.state["spot"] = spot
        if not world._within_reach(me, kind, obj):
            done, action = self._goto(spot)
            if not done:
                return False, action
        turned, action = self._face(centre)
        if not turned:
            return False, action
        return True, Action(verb=verb, target=target)

    def _give(self, thing_id: str, to: str) -> Tuple[bool, Optional[Action]]:
        """Take what they hold to someone and hand it over."""
        world, me = self.world, self.agent
        if me.holding != thing_id:
            return True, None                         # they could not get it
        other = world.agents.get(to) or (world.agent(to) if to in world.names else None)
        if other is None or not other.present or other is me:
            return True, None
        if not world._within_reach(me, "agent", other):
            tries = self.state.get("tries", 0)
            if tries > 6:
                return True, None                     # they keep moving away
            done, action = self._goto(other.id)
            if not done:
                return False, action
            self.state = {"tries": tries + 1}
            if not world._within_reach(me, "agent", other):
                return False, None
        turned, action = self._face(other.id)
        if not turned:
            return False, action
        return True, Action(verb="put", target=other.id)

    def _rest(self, furniture: str) -> Tuple[bool, Optional[Action]]:
        """Lie down in their own bed and sleep; woken, they stay awake while someone
        talks to them, then sleep again. Never done: the routine's next part ends it."""
        world, me = self.world, self.agent
        if me.asleep:
            return False, Action()
        if furniture not in world.furniture:
            return False, Action()
        if me.seat == furniture and me.posture == "lying":
            awake = self.state.get("awake", 0) + 1
            self.state["awake"] = awake
            recent = max(self.conversing.values(), default=-10_000)
            if awake >= 150 and world.tick - recent >= 150:
                self.state["awake"] = 0
                self._lights_out()
                return False, Action(verb="sleep")
            return False, Action()
        if world.tick < self.state.get("retry", 0):
            return False, Action()
        if me.posture != "standing" and me.seat != furniture:
            return False, Action(verb="stand")
        done, action = self._goto(furniture)
        if not done:
            return False, action
        furn = world.furniture[furniture]
        turned, action = self._face(furn.center)
        if not turned:
            return False, action
        self.state = {"retry": world.tick + 50}       # if it is taken, try again in a while
        return False, Action(verb="lie", target=furniture)

    def _leave(self) -> Tuple[bool, Optional[Action]]:
        world, me = self.world, self.agent
        if me.holding:
            return False, Action(verb="drop")
        done, action = self._goto(world.household_spots.spot("gate")[0])   # or the way in, with no door out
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
        """Turn towards ``target``: a piece of furniture itself (its middle, not the place to
        stand at it), else the point it stands for. Done when facing it."""
        me = self.agent
        furn = self.world.furniture.get(target) if isinstance(target, str) else None
        tx, ty = furn.center if furn is not None else self._point(target)
        want = math.atan2(ty - me.y, tx - me.x)
        delta = _wrap(want - me.heading)
        if abs(delta) < 0.1:
            return True, None
        return False, Action(turn=max(-1.0, min(1.0, delta / (TURN_RATE * TICK_SECONDS))))

    def _point(self, target) -> Tuple[float, float]:
        """The point (x, y) a target stands for: a point itself, a waypoint, a piece of
        furniture's place to stand (else its centre), a thing where it is, or a body."""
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
        """Whether a body can walk straight from (x0, y0) to (x1, y1): no wall crosses the
        line (a door may), and nothing solid but a door stands on it, checked every 20 cm."""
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
        """Walk to ``target`` (a point, a waypoint, furniture, a thing or a body: near enough
        to reach it) along the route through the house's doorways: a closed door on the way is
        opened (unlocked first by someone with the key; without it they say it is locked and
        stop). A waypoint it has been stuck on for eight seconds is skipped, and after twenty
        it steps there directly. Returns whether it has arrived, and this tick's action."""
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
        # Stuck 40 ticks (8 s): skip this waypoint; 100 (20 s): step there directly (the module's promise).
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
            holder = world.furniture.get(belief.where)
            if holder is not None and holder.opens and not holder.open:
                if not self.state.get("opened"):        # in the fridge: open it, look in
                    self.state["opened"] = True
                    self.plan.insert(1, ("verb", "close", holder.id))
                    return False, Action(verb="open", target=holder.id)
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
        for zone in self._search_order():
            if zone in searched or (self.mode == "elsewhere" and zone == self.mode_room and not self.scripted):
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

    def _search_order(self) -> List[str]:
        """The rooms to look through, in order: the designed house's order where this house
        has those rooms (an imported home's aliases count, once each), then its other rooms;
        the garden only if a door leads there."""
        place, seen, out = self.world.place, set(), []
        rooms = list(SEARCH_ORDER) + [z.name for z in place.zones]
        for zone in rooms:
            names = [n for n in place.zone_waypoints.get(zone, []) if n in place.waypoints]
            if not names or names[0] in seen or zone in out:
                continue
            if zone == "garden" and not self.world.household_spots.outside:
                continue
            seen.add(names[0])
            out.append(zone)
        return out

    def _turn_to_reach(self, kind: str, obj, centre: Tuple[float, float]) -> Tuple[bool, Optional[Action]]:
        """Near enough but turned away from it: turn to face it first (a hand reaches only
        so far round). Already within reach, nothing to do."""
        if self.world._within_reach(self.agent, kind, obj) or self.state.get("turned", 0) > 40:
            return True, None
        self.state["turned"] = self.state.get("turned", 0) + 1
        return self._face(centre)

    def _put(self, thing_id: str, target: Optional[str]) -> Tuple[bool, Optional[Action]]:
        """Put ``thing_id`` on or in ``target`` (with ``target`` None: what they hold, on
        ``thing_id``), fetching it first: walk there, open a shut box or the fridge, turn to
        reach, put it, and close the lid or the door after. Dropped after two tries that
        failed; anything but a thing or furniture to put it on is a drop. Returns whether it
        is done, and this tick's action."""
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
            reach = ("thing", box, world.thing_position(box)[:2])
            if box.lid and not box.open:
                done, action = self._goto((tx, ty))
                if not done:
                    return False, action
                turned, action = self._turn_to_reach(*reach)
                return False, action if not turned else Action(verb="open", target=target)
        elif target in world.furniture:
            furn = world.furniture[target]
            tx, ty = furn.approach or furn.center
            reach = ("furniture", furn, furn.center)
            if furn.opens and not furn.open:            # the fridge: open it first, close it after
                done, action = self._goto((tx, ty))
                if not done:
                    return False, action
                turned, action = self._turn_to_reach(*reach)
                return False, action if not turned else Action(verb="open", target=target)
        else:
            return True, Action(verb="drop")
        done, action = self._goto((tx, ty))
        if not done:
            return False, action
        turned, action = self._turn_to_reach(*reach)
        if not turned:
            return False, action
        if self.state.get("tries", 0) >= 2:
            return True, Action(verb="drop")
        self.state["tries"] = self.state.get("tries", 0) + 1
        action = Action(verb="put", target=target)
        if (target in world.things and world.things[target].lid) or \
                (target in world.furniture and world.furniture[target].opens):
            self.plan.insert(1, ("verb", "close", target))
        self._after_put = (thing_id, target)
        return True, action


def _noise(kind: str, x: float, y: float):
    from .world import Noise
    return Noise(kind, x, y, 0.2, "")


def _kind(world, thing_id: str) -> str:
    thing = world.things.get(thing_id)
    return thing.kind if thing else thing_id


def _words(text: str) -> List[str]:
    cleaned = "".join(c.lower() if c.isalnum() or c == "'" else " " for c in text)
    return cleaned.split()


def _shortest(place, start: str, goal: str) -> List[str]:
    """The shortest way from waypoint ``start`` to ``goal`` along the house's edges
    (Dijkstra), both ends included; ``[goal]`` alone when there is no way."""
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
