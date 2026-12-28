"""A fake world to build and test a body against: one small room, implementing
``world.api.WorldClient`` faithfully. It is NOT the world (``world/`` is built
elsewhere); it exists so the brain's side of the contract can be built, trained and
measured before that world exists, and every assumption it makes about the real one is
listed below so the two can be checked against each other when they meet.

**The room.** A square room (``size`` metres; x east, z north). Two apples (food: eating
one restores energy; an eaten apple grows back elsewhere), a cup and a ball (can be
picked up, carried, put down), a bed (lying in it, it sleeps and rests fast), a heater
(warm near it; the room itself is cool), a box that opens, and a mirror on the north wall.

**A person**, Ada, walks between places, now and then picks a thing up and puts it down
somewhere else (a change it did not cause), answers when spoken to within earshot, names
things near her, and holds beliefs: where she last *saw* each thing — so when the cup is
moved while she is not looking, she still believes it is where it was. She has a **mood**
(``world/moods.py``): her face shows it (``Seen.state["expression"]``), and the world knows
it (``moods()``, read by training only, never perceived). With ``social=True`` she also
lives it: she sighs and laughs, her words show how she feels, she asks the being for
things now and then ("can you bring me the ball?") and is pleased when it does them and
let down when nobody does, she promises things ("I'll bring you an apple") and keeps
her word most of the time, and bumping into each other hurts both (``brain/selfhood``:
friendship, ``docs/friendship.md``).

**The mirror** shows, as ``reflection=True`` sightings, whatever stands in front of it —
the being itself included, with its posture, what it holds, a wave, and any visible mark.
Its modes (the embodied measures use them, ``brain/eval/embodied.py``): ``live`` (a
mirror), ``replay`` (the being's own reflection as it was ``delay`` ticks ago — the same
look and the same kind of motion, not contingent on what it does now), ``covered``
(nothing). A mark on the being's body (``mark``) is felt only by touch (``Body.marks``)
and seen only in the mirror, unless it is invisible.

**The body.** Energy falls (faster with ``hunger_rate``), rest falls awake and returns
asleep (fast in bed), warmth drifts to the room's and rises near the heater, walking into
a wall hurts, health falls while starving, freezing or in pain and recovers otherwise. With
``day_ticks``, a new day of the being's life begins every ``day_ticks`` ticks, and it begins it
as a body does: hungry or fed, rested or tired (its energy and rest drawn anew, each over its
whole range; on joining too), and half its days hurting (its pain drawn over its range). A life
of a few hundred seconds otherwise lives in one corner of how a body can feel, the one it
started in: in the lesion study's rooms its pain was above 0.1 in 2% of the moments it lived.

**Assumptions about the real world** (see ``ASSUMPTIONS``): what an observation holds is
exactly ``world/api.py``; these are the conventions this fake chose where the contract
is silent.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

from world.api import (TICK_SECONDS, VERBS, Action, Body, Heard, Observation, Seen, Sound,
                       WorldClient)
from world.geometry import wrap as _wrap
from world.moods import NEWS_SECONDS, SETTLE_SECONDS, Mood

#: Where this fake had to choose a convention the contract does not fix. Each one is a
#: thing to check when the brain meets the real world (``world/``).
ASSUMPTIONS = (
    "bearing is measured from the direction of gaze (body heading + gaze yaw), positive "
    "to the left; things outside a 120-degree field of view or 12 m away are not seen",
    "a verb aimed at oneself uses target = the being's own name (Observation.agent) or "
    "'self'; touching oneself with a mark on the body is a mark-directed touch",
    "a reflection has its own id (here 'mirror:<id of what it reflects>'), kind and colour "
    "of what it reflects, reflection=True, and a reflected being carries no name",
    "act() applies the action and steps the world one tick (one being per world here)",
    "reach is 1.0 m: grab, eat, touch and open act only on what is that close and in view",
    "Heard.own is set on the being's own words, heard back on the next tick",
    "events are short English phrases, a verb first ('ate apple', 'bumped wall')",
    "sleep starts only lying down (in bed, or after 'lie'); while asleep only 'wake' acts",
    "Body.position is (east, north, height) in metres; heading in radians from east, "
    "counter-clockwise (the reference world's frame: docs/world.md); this room's own "
    "internal coordinates call the north axis z",
    "view (when rendering) is view_size x view_size RGB bytes, row-major, top row first",
)

#: Where this fake differs from the reference world (``world.World``, docs/world.md),
#: checked when the reference world arrived. The brain's side handles both: what it
#: reads is only the contract, and reach and food are judged along the floor.
DIFFERS_FROM_REFERENCE = (
    "field of view: 120 degrees here, 90 x 90 there; things beyond 12 m are unseen here, "
    "25 m there; there is no light here (the reference house is dark at night)",
    "distance here is along the floor from the body; there it is 3-D from the eye "
    "(a thing on a table is farther than it looks)",
    "a reflection here is always flagged (reflection=True, id 'mirror:<id>'); there, "
    "for self-recognition, it is not (no flag, no name, an opaque alias)",
    "bodies here are kind 'being'/'person' with names; there every body is kind "
    "'person' with an opaque id (p1, p2, ...) and a name only once it is known",
    "events here are short ('ate apple'); there they are sentences ('you ate the apple')",
    "eaten food grows back here; there it is restocked each morning",
    "a visible mark shows here at any distance; there only within 3 m of path length "
    "and when the marked side faces the eye",
    "lying down here works anywhere (into the bed when near it); there it needs a "
    "target in reach, and sleep needs rest below 0.95",
)

FOV = math.radians(60.0)          # half-angle
SIGHT = 12.0
EARSHOT = 8.0
REACH = 1.0
WALK = 1.0 * TICK_SECONDS         # metres per tick at forward=1
SIDESTEP = 0.5 * TICK_SECONDS
TURN = 1.5 * TICK_SECONDS         # radians per tick at turn=1
LOOK = 0.2                        # largest gaze change per tick


@dataclass
class Thing:
    """A thing in the room: where it is (x east, z north, y its height), its look and what can be
    done with it."""

    id: str
    kind: str
    x: float
    z: float
    size: float = 0.2
    color: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    y: float = 0.5
    portable: bool = False
    edible: bool = False
    state: Dict[str, object] = field(default_factory=dict)


@dataclass
class Agent:
    """A body in the room (a being, or Ada's): where it is and where it looks, its posture and
    what it holds, its body's state, its marks, and what it heard, felt and did this tick."""

    name: str
    kind: str = "being"
    x: float = 3.0
    z: float = 3.0
    heading: float = math.pi / 2           # facing north (the mirror)
    yaw: float = 0.0
    pitch: float = 0.0
    posture: str = "standing"
    speed: float = 0.0
    holding: Optional[str] = None
    touching: List[str] = field(default_factory=list)
    energy: float = 1.0
    rest: float = 1.0
    health: float = 1.0
    warmth: float = 0.5
    pain: float = 0.0
    asleep: bool = False
    marks: List[str] = field(default_factory=list)
    visible_marks: List[str] = field(default_factory=list)
    gesture: Optional[str] = None           # waving / pointing, this tick
    color: Tuple[float, float, float] = (0.85, 0.65, 0.5)
    size: float = 1.7
    heard: List[Heard] = field(default_factory=list)
    events: List[str] = field(default_factory=list)
    sounds: List[Sound] = field(default_factory=list)


class Person:
    """Ada: walks, moves things, talks, believes."""

    PHRASES = ("hello", "look, {kind}", "that is the {kind}", "are you hungry?",
               "good morning", "here I am")

    def __init__(self, world: "FakeWorld", name: str = "Ada"):
        self.world = world
        self.body = Agent(name=name, kind="person", x=1.0, z=1.0, heading=0.0,
                          color=(0.3, 0.4, 0.8), size=1.65)
        self.goal: Optional[Tuple[float, float]] = None
        self.carrying_until = 0
        self.beliefs: Dict[str, Tuple[float, float]] = {}
        self.reply_in: Optional[int] = None
        self.reply_to: str = ""
        self.active = True
        # >>> friendship: her mood (world/moods.py) on its own random stream, so the
        # room's draws are the same with it as without; the rest only with ``social``
        self.mood = Mood.of(seed=1000 + int(getattr(world, "seed", 0)),
                            set_point=getattr(world, "temperament", None),
                            news_seconds=getattr(world, "mood_news", None) or NEWS_SECONDS,
                            answer_spacing=getattr(world, "mood_spacing", 0.0) or 0.0,
                            settle_seconds=getattr(world, "mood_settle", None) or SETTLE_SECONDS)
        self.social = random.Random(2000 + int(getattr(world, "seed", 0)))
        self.reliability = 0.8               # how often she keeps her word
        self.asking: Optional[Dict[str, object]] = None     # a request she made of the being
        self.errand: Optional[Dict[str, object]] = None     # a promise she is keeping
        # <<< friendship

    @property
    def name(self) -> str:
        """Her name, as her body is called."""
        return self.body.name

    def believes(self, thing: str) -> Optional[Tuple[float, float]]:
        """Where she believes ``thing`` is — where she last saw it."""
        return self.beliefs.get(thing)

    def step(self, rng: random.Random) -> None:
        """Her tick: her mood moves on, and with ``social`` her social life may take the tick;
        otherwise she updates where she believes things are from what she sees, walks toward a
        goal (a new one now and then), carries something about or picks one up, and speaks: an
        answer a few ticks after being spoken to, or now and then a word about what is near (how
        she feels, with ``social``)."""
        if not self.active:
            return
        world, me = self.world, self.body
        self.mood.step(TICK_SECONDS * world.time_scale)                    # friendship
        if world.social and self._social(world, me):                     # friendship
            return
        # What she sees updates what she believes.
        for thing in world.things.values():
            if world._visible(me, thing.x, thing.z):
                self.beliefs[thing.id] = (thing.x, thing.z)
        # Walk toward a goal; pick a new one now and then.
        if self.goal is None or rng.random() < 0.01:
            self.goal = (rng.uniform(0.6, world.size - 0.6), rng.uniform(0.6, world.size - 0.6))
        dx, dz = self.goal[0] - me.x, self.goal[1] - me.z
        distance = math.hypot(dx, dz)
        moved = 0.0
        if distance > 0.3:
            me.heading = math.atan2(dz, dx)
            step = min(0.8 * TICK_SECONDS, distance)
            me.x += step * dx / distance
            me.z += step * dz / distance
            moved = step
        else:
            self.goal = None
        me.speed = moved / TICK_SECONDS
        if me.holding:
            thing = world.things.get(me.holding)
            if thing is not None:
                world._carry(thing, me)
            if world.tick >= self.carrying_until and rng.random() < 0.2:
                if thing is not None:
                    thing.state.pop("held_by", None)
                    thing.state.pop("held", None)
                me.holding = None
        elif rng.random() < world.person_moves:
            portable = [t for t in world.things.values()
                        if t.portable and not t.state.get("held_by")]
            if portable:
                thing = rng.choice(portable)
                world._carry(thing, me)             # from wherever it was, into her hands
                me.holding = thing.id
                thing.state["held_by"] = me.name
                thing.state["held"] = True
                self.carrying_until = world.tick + rng.randint(5, 20)
        if moved and world.being is not None:
            being = world.agents[world.being]
            gap = math.hypot(me.x - being.x, me.z - being.z)
            if gap < 6.0:
                being.sounds.append(Sound("footsteps", world._bearing(being, me.x, me.z), gap, 0.4))
        # Speech: answer, or name something near.
        if self.reply_in is not None:
            self.reply_in -= 1
            if self.reply_in <= 0:
                self.say(self._answer(self.reply_to))
                self.reply_in = None
        elif rng.random() < world.chatter:
            near = [t for t in world.things.values() if world._visible(me, t.x, t.z)
                    and math.hypot(t.x - me.x, t.z - me.z) < 3.0]
            kind = rng.choice(near).kind if near else "room"
            felt = self.mood.line() if world.social else None              # friendship
            self.say(felt or rng.choice(self.PHRASES).format(kind=kind))

    def hear(self, text: str) -> None:
        """Someone spoke to her: she answers in one to three ticks, and is glad to be spoken to."""
        self.reply_in = self.world.rng.randint(1, 3)
        self.reply_to = text
        self.mood.answered()             # friendship: spoken to (an answer, mostly)

    # >>> friendship ------------------------------------------------- her social life
    REQUESTS = (("can you bring me the {kind}?", "bring"), ("please open the box", "open"),
                ("could you wave to me?", "wave"), ("would you come here?", "come"))

    def _being(self):
        world = self.world
        return world.agents.get(world.being) if world.being is not None else None

    def _social(self, world: "FakeWorld", me: "Agent") -> bool:
        """Her social life (``social=True``): a request of the being and whether it was
        met, a promise and keeping it, how she sounds. True while an errand moves her
        this tick (her ordinary walk waits)."""
        rng, being = self.social, self._being()
        if being is None:
            return False
        gap = math.hypot(being.x - me.x, being.z - me.z)
        sound = self.mood.sound(TICK_SECONDS * world.time_scale)
        if sound and gap <= EARSHOT:
            being.sounds.append(Sound(sound, world._bearing(being, me.x, me.z), gap, 0.5))
        if gap < 0.35 and (me.speed > 0.05 or being.speed > 0.05):
            if world.tick - getattr(self, "_bumped", -99) > 10:
                self._bumped = world.tick
                being.pain = min(being.pain + 0.15, 1.0)
                being.events.append(f"bumped into {self.name}")
                self.mood.hurt(0.15)
                self.say("ow!")
        self._check_request(world, me, being, gap)
        if self.asking is None and self.errand is None and gap <= EARSHOT * 0.75 \
                and rng.random() < world.asks:
            template, kind = rng.choice(self.REQUESTS)
            portable = [t for t in world.things.values() if t.portable and not t.state.get("held_by")]
            if kind == "bring" and not portable:
                return False
            if kind == "open" and ("box-1" not in world.things or world.things["box-1"].state.get("open")):
                return False
            thing = rng.choice(portable) if kind == "bring" else world.things.get("box-1")
            self.asking = {"kind": kind, "thing": thing.id if thing is not None else None,
                           "until": world.tick + 150}
            self.say(template.format(kind=thing.kind if thing is not None else "thing"))
        if self.errand is None and self.asking is None and being.energy < 0.45 \
                and gap < 4.0 and rng.random() < 0.01:
            apples = [t for t in world.things.values() if t.edible and not t.state.get("held_by")]
            if apples:
                self.say("I'll bring you an apple")
                if rng.random() < self.reliability:
                    self.errand = {"stage": "fetch", "thing": rng.choice(apples).id,
                                   "until": world.tick + 300}
        return self._keep_errand(world, me, being)

    def _check_request(self, world, me, being, gap: float) -> None:
        """Whether her request of the being has been done: the thing brought near her, the box
        opened, a wave she can see, or the being come close. Done, she thanks it; not done in
        time, she lets it go and is let down."""
        asking = self.asking
        if asking is None:
            return
        kind, thing = asking["kind"], world.things.get(asking["thing"] or "")
        met = False
        if kind == "bring" and thing is not None:
            met = math.hypot(thing.x - me.x, thing.z - me.z) < 1.0 and \
                thing.state.get("held_by") in (None, being.name)
        elif kind == "open":
            met = thing is not None and bool(thing.state.get("open"))
        elif kind == "wave":
            met = being.gesture == "waving" and world._visible(being, me.x, me.z)
        elif kind == "come":
            met = gap < 1.2
        if met:
            self.asking = None
            self.mood.helped()
            self.say("thank you!")
        elif world.tick > int(asking["until"]):
            self.asking = None
            self.mood.let_down()
            self.say("never mind")

    def _keep_errand(self, world, me, being) -> bool:
        """Keep her promise this tick: walk to the thing and pick it up, then bring it to the
        being and put it down between them. True while the errand moves her; it ends when done or
        when its time runs out."""
        errand = self.errand
        if errand is None:
            return False
        thing = world.things.get(str(errand["thing"]))
        if thing is None or world.tick > int(errand["until"]):
            self.errand = None
            return False
        if errand["stage"] == "fetch":
            goal = (thing.x, thing.z)
            if math.hypot(thing.x - me.x, thing.z - me.z) < 0.5 and not thing.state.get("held_by"):
                me.holding, errand["stage"] = thing.id, "bring"
                thing.state["held_by"], thing.state["held"] = me.name, True
                return True
        else:
            goal = (being.x, being.z)
            if math.hypot(being.x - me.x, being.z - me.z) < 0.9:
                thing.state.pop("held_by", None)
                thing.state.pop("held", None)
                me.holding = None
                thing.x, thing.z = (me.x + being.x) / 2, (me.z + being.z) / 2
                self.errand = None
                self.say("here you are")
                return True
        dx, dz = goal[0] - me.x, goal[1] - me.z
        distance = math.hypot(dx, dz)
        if distance > 1e-6:
            me.heading = math.atan2(dz, dx)
            step = min(0.8 * TICK_SECONDS, distance)
            me.x += step * dx / distance
            me.z += step * dz / distance
            me.speed = step / TICK_SECONDS
        if me.holding == thing.id:
            world._carry(thing, me)
        return True
    # <<< friendship

    def _answer(self, text: str) -> str:
        """What she says back: where she believes a thing asked about is (by the nearest
        landmark), or that she has not seen it; otherwise she echoes what was said."""
        words = text.lower().strip("?!. ").split()
        if "where" in words:
            for thing in self.world.things.values():
                if thing.kind in words:
                    where = self.believes(thing.id)
                    if where is None:
                        return f"I have not seen the {thing.kind}"
                    near = self.world._nearest_landmark(where, exclude=thing.id)
                    return f"the {thing.kind} is by the {near}"
        if text.strip():
            return f"you said {text.strip()[:40]}"
        return "yes?"

    def say(self, text: str) -> None:
        """Say ``text`` aloud in the room."""
        self.world._speak(self.body, text)


class FakeWorld(WorldClient):
    """The room, its things, Ada, and the beings that join it."""

    def __init__(self, seed: int = 0, size: float = 6.0, render: bool = False,
                 view_size: int = 32, clock: float = 9.0, time_scale: float = 1.0,
                 hunger_rate: float = 0.0005, fatigue_rate: float = 0.0002,
                 person: bool = True, person_moves: float = 0.02, chatter: float = 0.01,
                 mirror: str = "live", delay: int = 15, ambient: float = 0.38,
                 regrow: int = 50, things: Optional[Tuple[str, ...]] = None, depth: bool = False,
                 social: bool = False, asks: float = 0.004, temperament: Optional[float] = None,
                 mood_news: Optional[float] = None, mood_spacing: float = 0.0,
                 mood_settle: Optional[float] = None, day_ticks: Optional[int] = None):
        self.rng = random.Random(seed)
        # How many ticks a day of its life lasts (``_new_day``); None: one day, the one it joined in.
        # Drawn on a generator of its own, so the room and Ada do what they did.
        self.day_ticks = day_ticks
        self._days = random.Random(seed * 7919 + 0xDA7)
        # Whether a day begins with a hurt (``_new_day``), on a generator of its own too: each
        # day's energy and rest are what they were.
        self._hurts = random.Random(seed * 7919 + 0xA1C)
        self.seed = seed
        self.social = social             # friendship: Ada's social life (her mood is always)
        # Who she is: her resting mood (``temperament``, -1 .. 1; None: drawn as anyone's) and
        # how often something unseen in her day moves it (``mood_news``, seconds; None: as
        # anyone's). A room of a low or a moody Ada is how the being meets more moods than the
        # mostly content one (world/moods.py).
        self.temperament = temperament
        self.mood_news = mood_news
        # How long being answered takes to lift her again (``Mood.answer_spacing``; 0: every
        # answer does, so a room where she talks all day keeps her near delight).
        self.mood_spacing = mood_spacing
        # How fast she comes back to her resting mood, seconds to halfway (None: as anyone).
        self.mood_settle = mood_settle
        self.asks = asks                 # her chance per tick of asking the being for something
        self.size = size
        self.render = render
        self.depth = depth          # API 3: a crude depth image aligned with the view
        self.view_size = view_size
        self.clock = clock
        self.day = 0
        self.tick = 0
        self.time_scale = time_scale
        self.hunger_rate = hunger_rate
        self.fatigue_rate = fatigue_rate
        self.person_moves = person_moves
        self.chatter = chatter
        self.mirror_mode = mirror
        self.delay = delay
        self.ambient = ambient
        self.regrow = regrow
        self.agents: Dict[str, Agent] = {}
        self.being: Optional[str] = None
        self.things: Dict[str, Thing] = {}
        self._respawn: List[Tuple[int, str]] = []
        self._history: Deque[Agent] = deque(maxlen=max(delay, 1) + 1)
        self.truth: Dict[str, Dict[str, str]] = {}     # per agent: id -> self|other|both
        self._moved_by: Dict[str, str] = {}
        self._populate()
        if things is not None:                  # a sparer room: only these kinds
            for thing in list(self.things.values()):
                if thing.kind not in things:
                    self.remove(thing.id)
        self.person = Person(self) if person else None

    # ------------------------------------------------------------------ layout
    def _populate(self) -> None:
        """Furnish the room: two apples, a cup, a ball, a bed, a heater, a box and the mirror."""
        s, r = self.size, self.rng
        self.add(Thing("apple-1", "apple", r.uniform(1, s - 1), r.uniform(1, s - 2), 0.1,
                       (0.85, 0.1, 0.1), 0.8, portable=True, edible=True))
        self.add(Thing("apple-2", "apple", r.uniform(1, s - 1), r.uniform(1, s - 2), 0.1,
                       (0.8, 0.15, 0.1), 0.8, portable=True, edible=True))
        self.add(Thing("cup-1", "cup", r.uniform(1, s - 1), r.uniform(1, s - 2), 0.12,
                       (0.9, 0.9, 0.95), 0.8, portable=True))
        self.add(Thing("ball-1", "ball", r.uniform(1, s - 1), r.uniform(1, s - 2), 0.25,
                       (0.95, 0.75, 0.1), 0.15, portable=True))
        self.add(Thing("bed-1", "bed", 0.8, 0.8, 2.0, (0.4, 0.3, 0.6), 0.4))
        self.add(Thing("heater-1", "heater", s - 0.5, 0.6, 0.6, (0.7, 0.2, 0.1), 0.5,
                       state={"on": True}))
        self.add(Thing("box-1", "box", s - 0.8, s - 1.8, 0.5, (0.5, 0.35, 0.2), 0.3,
                       state={"open": False}))
        self.add(Thing("mirror-1", "mirror", s / 2, s - 0.02, 1.5, (0.8, 0.85, 0.9), 1.2,
                       state={"covered": False}))

    def add(self, thing: Thing) -> Thing:
        """Put ``thing`` in the room. Returns it."""
        self.things[thing.id] = thing
        return thing

    def place(self, thing_id: str, x: float, z: float) -> None:
        """Move a thing to ``(x, z)``."""
        thing = self.things[thing_id]
        thing.x, thing.z = x, z

    def remove(self, thing_id: str) -> None:
        """Take a thing out of the room (nothing if it is not there)."""
        self.things.pop(thing_id, None)

    # ----------------------------------------------------------------- the contract
    def join(self, name: str, kind: str = "being") -> Observation:
        """A body of ``kind`` joins in the middle of the room; the first to join is the being."""
        agent = Agent(name=name, kind=kind, x=self.size / 2, z=self.size / 2)
        self.agents[name] = agent
        if self.being is None:
            self.being = name
        self._new_day(agent)
        return self._observe(agent)

    def leave(self, name: str) -> None:
        """A body leaves; if it was the being, the earliest to have joined of those left becomes
        it."""
        self.agents.pop(name, None)
        if self.being == name:
            self.being = next(iter(self.agents), None)

    def act(self, name: str, action: Action) -> Observation:
        """One tick for ``name``: the action applied, the clock moved on, Ada's step, the body's
        physiology, the apples grown back, the body's look kept for the mirror's replay, and who
        caused each change labelled. Returns what it perceives after."""
        agent = self.agents[name]
        before = self._positions()
        before_pose = (agent.x, agent.z, agent.heading, agent.yaw, agent.pitch)
        agent.events, agent.heard, agent.sounds = [], [], []
        agent.gesture = None
        agent.touching = []
        self._apply(agent, action)
        # The world moves on.
        self.tick += 1
        self.clock += TICK_SECONDS / 3600.0 * self.time_scale
        if self.clock >= 24.0:
            self.clock -= 24.0
            self.day += 1
        self._moved_by = {}
        if self.person is not None:
            carried = self.person.body.holding
            self.person.step(self.rng)
            if carried or self.person.body.holding:
                self._moved_by[self.person.body.holding or carried] = self.person.name
        self._physiology(agent)
        if self.day_ticks and self.tick % self.day_ticks == 0:
            self._new_day(agent)
        self._regrow()
        self._history.append(Agent(**{**agent.__dict__, "heard": [], "events": [],
                                      "sounds": [], "marks": list(agent.marks),
                                      "visible_marks": list(agent.visible_marks),
                                      "touching": list(agent.touching)}))
        self._label(agent, before, before_pose)
        return self._observe(agent)

    # ------------------------------------------------------------------ test hooks
    @classmethod
    def feeding(cls, seed: int = 0, **options) -> "FakeWorld":
        """A sparer room for learning to eat: two apples and nobody else, a body that
        gets hungry quickly, and apples that grow back soon."""
        settings = dict(person=False, hunger_rate=0.02, regrow=8, things=("apple",))
        settings.update(options)
        return cls(seed=seed, **settings)

    def body_of(self, name: str) -> Agent:
        """The body called ``name``."""
        return self.agents[name]

    def set_body(self, name: str, **values) -> None:
        """Set fields of ``name``'s body directly (a test's set-up)."""
        agent = self.agents[name]
        for key, value in values.items():
            setattr(agent, key, value)

    def mark(self, name: str, where: str = "forehead", visible: bool = True) -> None:
        """Put a mark on ``name``'s body (felt by touch); ``visible``: also seen, in the mirror."""
        agent = self.agents[name]
        agent.marks.append(where)
        if visible:
            agent.visible_marks.append(where)

    def set_mirror(self, mode: str) -> None:
        """The mirror's mode: ``live``, ``replay`` (itself ``delay`` ticks ago) or ``covered``."""
        if mode not in ("live", "replay", "covered"):
            raise ValueError(f"mirror mode is live, replay or covered, not {mode!r}")
        self.mirror_mode = mode
        self.things["mirror-1"].state["covered"] = mode == "covered"

    def observe(self, name: str) -> Observation:
        """What ``name`` perceives now, without acting."""
        return self._observe(self.agents[name])

    def moods(self, observer: Optional[str] = None) -> Dict[str, float]:
        """How each person here feels (valence, -1 .. 1), by the id and name a being sees
        them by: the world's truth, for training the being's reading of others
        (``brain/selfhood/empathy.py``). Never part of an observation."""
        if self.person is None:
            return {}
        return {self.person.name: float(self.person.mood.valence)}

    # --------------------------------------------------------------- the physics
    def _positions(self) -> Dict[str, Tuple[float, float, object]]:
        out = {t.id: (t.x, t.z, dict(t.state)) for t in self.things.values()}
        if self.person is not None:
            me = self.person.body
            out[me.name] = (me.x, me.z, {"holding": me.holding})
        return out

    def _apply(self, agent: Agent, action: Action) -> None:
        """Do an action: asleep, only ``wake`` acts. Otherwise the gaze moves (limited per tick
        and in range), the body turns, a standing body walks (a wall stops it, and walking into it
        hurts), what it holds comes along, the verb is done and what it says is heard."""
        verb = action.verb if action.verb in VERBS else "none"
        if agent.asleep:
            if verb == "wake":
                agent.asleep = False
                agent.events.append("woke up")
            return
        look = (tuple(action.look) + (0.0, 0.0))[:2]
        agent.yaw = max(min(agent.yaw + max(min(float(look[0]), LOOK), -LOOK), 1.2), -1.2)
        agent.pitch = max(min(agent.pitch + max(min(float(look[1]), LOOK), -LOOK), 0.8), -0.8)
        clamp = lambda v: max(min(float(v), 1.0), -1.0)          # noqa: E731
        agent.heading = _wrap(agent.heading + clamp(action.turn) * TURN)
        moved = 0.0
        if agent.posture == "standing":
            forward, side = clamp(action.forward) * WALK, clamp(action.strafe) * SIDESTEP
            dx = forward * math.cos(agent.heading) - side * math.sin(agent.heading)
            dz = forward * math.sin(agent.heading) + side * math.cos(agent.heading)
            x, z = agent.x + dx, agent.z + dz
            margin = 0.25
            bumped = not (margin <= x <= self.size - margin and margin <= z <= self.size - margin)
            x = max(min(x, self.size - margin), margin)
            z = max(min(z, self.size - margin), margin)
            moved = math.hypot(x - agent.x, z - agent.z)
            agent.x, agent.z = x, z
            if bumped and abs(forward) + abs(side) > 0.05:
                agent.events.append("bumped wall")
                agent.pain = min(agent.pain + 0.25 * (abs(forward) + abs(side)) / WALK, 1.0)
                agent.sounds.append(Sound("thud", 0.0, 0.3, 0.6))
        agent.speed = moved / TICK_SECONDS
        if agent.holding and agent.holding in self.things:
            self._carry(self.things[agent.holding], agent)
        self._verb(agent, verb, action.target)
        if action.say:
            self._speak(agent, str(action.say)[:200])

    def _verb(self, agent: Agent, verb: str, target: Optional[str]) -> None:
        """Do one verb aimed at ``target`` and note what happened as an event: lying (into the bed
        when near it), sitting and standing; sleeping (only lying or in bed); a wave or a point;
        touching itself (a mark is felt and comes off), the mirror or a thing in reach; eating
        (the apple is gone and grows back later); grabbing, dropping and putting down; opening and
        closing the box. With nothing to do it to, the event says so."""
        if verb == "none":
            return
        own = target in ("self", agent.name)
        thing = None if own or target is None else self.things.get(target)
        reflection = target is not None and target.startswith("mirror:")
        within = thing is not None and self._reachable(agent, thing)
        if verb == "lie" and thing is not None and thing.kind == "bed" and \
                math.hypot(thing.x - agent.x, thing.z - agent.z) < 1.6:
            agent.x, agent.z, agent.posture = thing.x, thing.z, "lying"     # into the bed
            agent.events.append("lay down on bed")
        elif verb in ("sit", "lie", "stand"):
            agent.posture = {"sit": "sitting", "lie": "lying", "stand": "standing"}[verb]
            agent.events.append({"sit": "sat down", "lie": "lay down", "stand": "stood up"}[verb])
        elif verb == "sleep":
            bed = self.things.get("bed-1")
            in_bed = bed is not None and math.hypot(bed.x - agent.x, bed.z - agent.z) < 1.3
            if in_bed or agent.posture == "lying":
                agent.posture, agent.asleep = "lying", True
                agent.events.append("fell asleep" + (" in bed" if in_bed else ""))
            else:
                agent.events.append("cannot sleep standing")
        elif verb == "wake":
            agent.events.append("already awake")
        elif verb in ("wave", "point"):
            agent.gesture = "waving" if verb == "wave" else "pointing"
            agent.events.append(f"{verb}d")
        elif verb == "touch":
            if own:
                agent.touching.append(agent.name)
                if agent.marks:
                    agent.events.append(f"touched mark on my {agent.marks[0]}")
                    agent.marks.pop(0)
                    if agent.visible_marks:
                        agent.visible_marks.pop(0)
                else:
                    agent.events.append("touched myself")
            elif reflection:
                mirror = self.things["mirror-1"]
                if math.hypot(mirror.x - agent.x, mirror.z - agent.z) < 1.2:
                    agent.touching.append("mirror-1")
                    agent.events.append("touched mirror")
                else:
                    agent.events.append("touched nothing")
            elif within:
                agent.touching.append(thing.id)
                agent.events.append(f"touched {thing.kind}")
            else:
                agent.events.append("touched nothing")
        elif verb == "eat":
            held = thing is not None and agent.holding == thing.id
            if thing is not None and thing.edible and (within or held):
                agent.energy = min(agent.energy + 0.35, 1.0)
                agent.events.append(f"ate {thing.kind}")
                if agent.holding == thing.id:
                    agent.holding = None
                self.remove(thing.id)
                self._respawn.append((self.tick + self.regrow, thing.id))
            else:
                agent.events.append("nothing to eat")
        elif verb == "grab":
            if within and thing.portable and not agent.holding and not thing.state.get("held_by"):
                agent.holding = thing.id
                thing.state["held_by"] = agent.name
                thing.state["held"] = True
                agent.events.append(f"grabbed {thing.kind}")
            else:
                agent.events.append("grabbed nothing")
        elif verb in ("drop", "put"):
            if agent.holding and agent.holding in self.things:
                held = self.things[agent.holding]
                held.state.pop("held_by", None)
                held.state.pop("held", None)
                if verb == "put" and thing is not None and within:
                    held.x, held.z = thing.x + 0.1, thing.z + 0.1
                else:
                    held.x = agent.x + 0.3 * math.cos(agent.heading)
                    held.z = agent.z + 0.3 * math.sin(agent.heading)
                agent.events.append(f"{'put' if verb == 'put' else 'dropped'} {held.kind}")
                agent.holding = None
            else:
                agent.events.append(f"nothing to {verb}")
        elif verb in ("open", "close"):
            if within and "open" in thing.state:
                thing.state["open"] = verb == "open"
                agent.events.append(f"{verb}ed {thing.kind}")
            else:
                agent.events.append(f"nothing to {verb}")
        elif verb == "drink":
            agent.events.append("nothing to drink")

    def _carry(self, thing: Thing, agent: Agent) -> None:
        thing.x = agent.x + 0.3 * math.cos(agent.heading)
        thing.z = agent.z + 0.3 * math.sin(agent.heading)

    def _reachable(self, agent: Agent, thing: Thing) -> bool:
        return (math.hypot(thing.x - agent.x, thing.z - agent.z) <= REACH
                and self._visible(agent, thing.x, thing.z, sight=REACH + 0.5))

    def _physiology(self, agent: Agent) -> None:
        """The body's tick: energy falls (twice as fast walking), rest falls awake and returns
        asleep (faster in bed), warmth drifts to the room's or the heater's, pain fades, and
        health falls while starving, cold or in pain and recovers otherwise."""
        dt = TICK_SECONDS * self.time_scale
        agent.energy = max(agent.energy - self.hunger_rate * dt * (2.0 if agent.speed > 0.1 else 1.0), 0.0)
        bed = self.things.get("bed-1")
        in_bed = bed is not None and math.hypot(bed.x - agent.x, bed.z - agent.z) < 1.3
        if agent.asleep:
            # Sleep gives back rest eight times as fast as waking drains it in bed, three
            # times as fast anywhere else.
            agent.rest = min(agent.rest + self.fatigue_rate * dt * (8.0 if in_bed else 3.0), 1.0)
        else:
            agent.rest = max(agent.rest - self.fatigue_rate * dt, 0.0)
        heater = self.things.get("heater-1")
        target = self.ambient
        if heater is not None and heater.state.get("on") and \
                math.hypot(heater.x - agent.x, heater.z - agent.z) < 1.6:
            target = 0.75
        elif in_bed and agent.posture == "lying":
            target = 0.6
        agent.warmth += (target - agent.warmth) * 0.01 * self.time_scale
        agent.pain *= 0.95
        harm = (agent.energy <= 0.0) or agent.pain > 0.5 or agent.warmth < 0.15
        agent.health = max(min(agent.health + (-0.002 if harm else 0.0005), 1.0), 0.0)

    def _new_day(self, agent: Agent) -> None:
        """A new day of a being's life (``day_ticks``): it begins it hungry or fed, rested or tired,
        its energy and rest each drawn over its whole range, and half its days with a hurt (its pain
        drawn over its range, fading as pain does; the other half without). Nothing without
        ``day_ticks``, or for Ada's body."""
        if self.day_ticks and agent.kind == "being":
            agent.energy, agent.rest = self._days.random(), self._days.random()
            agent.pain = max(0.0, 2.0 * self._hurts.random() - 1.0)

    def _regrow(self) -> None:
        due = [(t, i) for t, i in self._respawn if t <= self.tick]
        self._respawn = [(t, i) for t, i in self._respawn if t > self.tick]
        for _, thing_id in due:
            s = self.size
            self.add(Thing(thing_id, "apple", self.rng.uniform(1, s - 1),
                           self.rng.uniform(1, s - 2), 0.1, (0.85, 0.1, 0.1), 0.8,
                           portable=True, edible=True))

    def _speak(self, speaker: Agent, text: str) -> None:
        """``speaker`` says ``text``: it hears itself (``own``); everyone within earshot hears it,
        fainter with distance; Ada, within earshot, will answer."""
        listeners = list(self.agents.values())
        if self.person is not None:
            listeners.append(self.person.body)
        for listener in listeners:
            gap = math.hypot(listener.x - speaker.x, listener.z - speaker.z)
            if listener is speaker:
                listener.heard.append(Heard(speaker.name, text, 0.0, 0.0, 1.0, own=True))
            elif gap <= EARSHOT:
                if self.person is not None and listener is self.person.body:
                    self.person.hear(text)
                else:
                    listener.heard.append(Heard(speaker.name, text,
                                                self._bearing(listener, speaker.x, speaker.z),
                                                gap, max(1.0 - gap / EARSHOT, 0.1)))

    # ------------------------------------------------------------------ sensing
    def _bearing(self, viewer: Agent, x: float, z: float) -> float:
        return _wrap(math.atan2(z - viewer.z, x - viewer.x) - (viewer.heading + viewer.yaw))

    def _visible(self, viewer: Agent, x: float, z: float, sight: float = SIGHT) -> bool:
        distance = math.hypot(x - viewer.x, z - viewer.z)
        return distance <= sight and abs(self._bearing(viewer, x, z)) <= FOV

    def _nearest_landmark(self, where: Tuple[float, float], exclude: str) -> str:
        fixed = [t for t in self.things.values() if not t.portable and t.id != exclude]
        if not fixed:
            return "wall"
        return min(fixed, key=lambda t: math.hypot(t.x - where[0], t.z - where[1])).kind

    def _sight(self, viewer: Agent, x: float, z: float, y: float = 0.8) -> Tuple[float, float, float]:
        distance = math.hypot(x - viewer.x, z - viewer.z)
        elevation = math.atan2(y - 1.5, max(distance, 1e-3)) - viewer.pitch
        return self._bearing(viewer, x, z), elevation, distance

    def _reflections(self, viewer: Agent) -> List[Seen]:
        """What ``viewer`` sees in the mirror, if it can see the mirror and it is not covered:
        itself (as it is, or as it was ``delay`` ticks ago in ``replay``) and Ada, each where its
        image would be behind the glass when the line of sight crosses it, flagged as reflections
        with their visible marks and no name."""
        mirror = self.things.get("mirror-1")
        if mirror is None or self.mirror_mode == "covered" or mirror.state.get("covered"):
            return []
        if not self._visible(viewer, mirror.x, mirror.z):
            return []
        plane, half = mirror.z, mirror.size / 2
        out: List[Seen] = []
        figures: List[Tuple[str, Agent]] = []
        if self.mirror_mode == "live":
            figures.append((viewer.name, viewer))
        elif len(self._history) > self.delay:
            figures.append((viewer.name, self._history[0]))      # itself, `delay` ago
        if self.person is not None:
            figures.append((self.person.name, self.person.body))
        for ident, figure in figures:
            x, z = figure.x, 2 * plane - figure.z                 # the virtual image
            # The line from the eye to the image must cross the mirror's glass.
            if z <= viewer.z:
                continue
            t = (plane - viewer.z) / (z - viewer.z)
            crossing = viewer.x + t * (x - viewer.x)
            if abs(crossing - mirror.x) > half or not self._visible(viewer, x, z):
                continue
            bearing, elevation, distance = self._sight(viewer, x, z, 1.5)
            state = {"posture": figure.posture}
            if figure.holding:
                state["held"] = True
            if figure.gesture:
                state[figure.gesture] = True
            if figure.posture in ("sitting", "lying"):
                state[figure.posture] = True
            out.append(Seen(id=f"mirror:{ident}", kind=figure.kind, name="",
                            bearing=bearing, elevation=elevation, distance=distance,
                            size=figure.size, color=figure.color, state=state,
                            reflection=True, marks=list(figure.visible_marks)))
        return out

    def _observe(self, agent: Agent) -> Observation:
        """Everything ``agent`` perceives now: the things in view (or in its hand), the other
        bodies, the mirror's reflections, its own body, what it heard and what happened, and the
        rendered view and depth image when asked for. Asleep, it sees nothing."""
        seen: List[Seen] = []
        for thing in self.things.values():
            in_hand = thing.state.get("held_by") == agent.name
            if not in_hand and not self._visible(agent, thing.x, thing.z):
                continue
            bearing, elevation, distance = self._sight(agent, thing.x, thing.z, thing.y)
            seen.append(Seen(id=thing.id, kind=thing.kind, name="", bearing=bearing,
                             elevation=elevation, distance=distance, size=thing.size,
                             color=thing.color, state=dict(thing.state)))
        others = list(a for a in self.agents.values() if a is not agent)
        if self.person is not None:
            others.append(self.person.body)
        for other in others:
            if not self._visible(agent, other.x, other.z):
                continue
            bearing, elevation, distance = self._sight(agent, other.x, other.z, 1.5)
            state = {"posture": other.posture}
            if other.holding:
                state["held"] = True
            if other.gesture:
                state[other.gesture] = True
            if self.person is not None and other is self.person.body:       # friendship
                state["expression"] = self.person.mood.expression()
            seen.append(Seen(id=other.name, kind=other.kind, name=other.name if other.kind == "person" else "",
                             bearing=bearing, elevation=elevation, distance=distance,
                             size=other.size, color=other.color, state=state,
                             marks=list(other.visible_marks)))
        seen.extend(self._reflections(agent))
        body = Body(position=(agent.x, agent.z, 0.0), heading=agent.heading,
                    gaze=(agent.yaw, agent.pitch), posture=agent.posture, speed=agent.speed,
                    holding=agent.holding, touching=list(agent.touching), energy=agent.energy,
                    rest=agent.rest, health=agent.health, warmth=agent.warmth, pain=agent.pain,
                    asleep=agent.asleep, marks=list(agent.marks))
        view = self._render(seen) if self.render else None
        depth = self._depth(agent, seen) if self.depth and not agent.asleep else None
        return Observation(agent=agent.name, tick=self.tick, clock=self.clock, day=self.day,
                           seen=[] if agent.asleep else seen,
                           heard=list(agent.heard), sounds=list(agent.sounds), body=body,
                           events=list(agent.events), view=None if agent.asleep else view,
                           view_size=self.view_size if self.render else 0, depth=depth,
                           depth_size=self.view_size if depth is not None else 0,
                           camera={"fov": 2 * FOV} if depth is not None else {})

    def _depth(self, agent: Agent, seen: List[Seen]) -> bytes:
        """A crude depth image (API 3): the floor below the horizon, the room's far wall
        above it, and each thing a block at its depth where its direction lands through a
        pinhole of the field of view (``world.sensors.Lens``)."""
        import numpy as np

        from world.sensors import encode_depth, lens_of

        n = self.view_size
        lens = lens_of({"fov": 2 * FOV}, n)
        rows = (np.arange(n) + 0.5 - n / 2.0) / lens.focal            # down positive
        floor = np.where(rows > 1e-3, 1.5 / np.maximum(rows, 1e-3), 0.0)
        wall = max(self.size - agent.z, 0.5)
        image = np.where(floor > 0, np.minimum(floor, wall), wall)[:, None].repeat(n, axis=1)
        for thing in sorted(seen, key=lambda s: -s.distance):
            if thing.reflection:
                continue
            col, row = lens.project(thing.bearing, thing.elevation)
            if not (np.isfinite(col) and np.isfinite(row)):
                continue
            half = max(1, int(n * min(thing.size / max(thing.distance, 0.3), 1.0) / 2))
            c, r = int(round(float(col))), int(round(float(row)))
            z = thing.distance * math.cos(thing.bearing) * math.cos(thing.elevation)
            image[max(r - half, 0): r + half + 1, max(c - half, 0): c + half + 1] = z
        return encode_depth(image)

    def _render(self, seen: List[Seen]) -> bytes:
        """A crude first-person picture: floor and wall, and each thing a coloured bar
        where it is, taller the nearer and bigger it is (a mirror's glass shows what it
        reflects, a covered one does not); a body with a visible mark (its own
        reflection in the mirror, or someone else) with a bright yellow spot at the top of its
        bar, so a mark can be seen with the eyes alone (the mirror mark test, through vision)."""
        n = self.view_size
        image = bytearray(n * n * 3)
        for row in range(n):
            shade = 60 if row > n // 2 else 120
            for col in range(n):
                k = (row * n + col) * 3
                image[k:k + 3] = bytes((shade, shade, shade + 10))
        for thing in sorted(seen, key=lambda s: -s.distance):
            col = int((0.5 - thing.bearing / (2 * FOV)) * (n - 1))
            half = max(1, int(n * min(thing.size / max(thing.distance, 0.3), 1.0) / 2))
            width = max(1, half // 2)
            colour = bytes(int(255 * max(min(c, 1.0), 0.0)) for c in thing.color)
            # An uncovered mirror is glass in a frame: only its frame is drawn, so what it
            # reflects (drawn before it, farther away) shows through it.
            glass = thing.kind == "mirror" and not thing.reflection and not (thing.state or {}).get("covered")
            for row in range(max(n // 2 - half, 0), min(n // 2 + half, n)):
                for c in range(max(col - width, 0), min(col + width + 1, n)):
                    if glass and col - width < c < col + width and n // 2 - half < row < n // 2 + half - 1:
                        continue
                    k = (row * n + c) * 3
                    image[k:k + 3] = colour
            if thing.marks:
                top = max(n // 2 - half, 0)
                for row in range(top, min(top + max(1, half // 2), n)):
                    for c in range(max(col - width, 0), min(col + width + 1, n)):
                        k = (row * n + c) * 3
                        image[k:k + 3] = bytes((255, 230, 0))
        return bytes(image)

    # ------------------------------------------------------------- ground truth
    def _label(self, agent: Agent, before, before_pose) -> None:
        """Who caused each thing's change this tick, as seen by ``agent``: its own doing
        (it moved, turned, looked, or acted on the thing), someone else's, both, or
        none. Never part of an observation — the embodied measures read it."""
        moved_self = (abs(agent.x - before_pose[0]) + abs(agent.z - before_pose[1])
                      + abs(_wrap(agent.heading - before_pose[2]))
                      + abs(agent.yaw - before_pose[3]) + abs(agent.pitch - before_pose[4])) > 1e-6
        labels: Dict[str, str] = {}
        for thing in self.things.values():
            old = before.get(thing.id)
            changed_world = old is not None and (abs(thing.x - old[0]) + abs(thing.z - old[1]) > 1e-6
                                                 or thing.state != old[2])
            by_other = thing.id in self._moved_by
            by_self = moved_self or agent.holding == thing.id or (
                changed_world and not by_other)
            if by_self and by_other:
                labels[thing.id] = "both"
            elif by_other:
                labels[thing.id] = "other"
            elif by_self:
                labels[thing.id] = "self"
            else:
                labels[thing.id] = "none"
        if self.person is not None:
            me, old = self.person.body, before.get(self.person.name)
            walked = old is not None and abs(me.x - old[0]) + abs(me.z - old[1]) > 1e-6
            labels[me.name] = ("both" if walked and moved_self else "other" if walked
                               else "self" if moved_self else "none")
        self.truth[agent.name] = labels
