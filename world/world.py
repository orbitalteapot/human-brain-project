"""The reference world: deterministic, headless, much faster than real time.

``World`` is the canonical implementation of the contract in ``world/api.py``. Any
other world a being lives in (a realistic one in a game engine) is checked against what
this one does; ``docs/world.md`` states the semantics in prose, and the tests pin them.

One tick is ``TICK_SECONDS`` of world time. In a tick, in this order:

1. the clock moves on;
2. people decide (their routines, their replies);
3. every present body's action is applied, in the order bodies joined: its verb, its
   words, its gaze, its turn, then its walk (with collision);
4. lights, fire and weather; every being's needs;
5. sounds and speech travel to every listener (walls attenuate); a person's line is heard
   as words at once and, with voices (``voices``), as sound once its voice has made it;
6. people look around (each every fifth tick, staggered) and update their beliefs.

An observation is built when it is asked for, from the state after the tick, plus
everything heard, sounded and felt since that body's last observation — so a being that
thinks slowly over a socket misses no words.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import math
import os
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from . import seasons, sensing
from .api import (TICK_SECONDS, VERBS, Action, Body, Heard, Observation, Seen, Sound, WorldClient,
                  checked_size)
from .being import Look, Looks, load_look
from .being import shown as shown_look
from .bodies import BodySpec, load_body, object_info
from .body import FACE_PLACES, Mark, Needs, pace, stumbling
from .geometry import TAU, Blockers, Occluders, point_rect_distance, point_segment_distance, reflect_heading, wrap
from .place import DOOR_HEIGHT, SWITCH_HEIGHT, WALL_HEIGHT, Door, Furniture, Light, Mirror, Place, ThingSpec, default_place

# --- the senses -------------------------------------------------------------------
FIELD_OF_VIEW = math.radians(90.0)          # a being's eyes: horizontal = vertical (square view)
PERSON_FIELD_OF_VIEW = math.radians(180.0)  # what people notice, for their beliefs
PERSON_VERTICAL_VIEW = math.radians(140.0)
MAX_SIGHT = 25.0                            # metres
MIN_LIGHT = 0.05                            # below this a thing is not seen (unless it glows)
LIGHT_REACH = 5.0                           # a lamp's or the fire's light is gone this far away (m)
DARK_ROOM = 0.25                            # a room whose daylight is below this is dark: people light its lamp
MARK_SIGHT = 3.0                            # a mark on skin is made out within this (path) length
LABEL_SIGHT = 2.5                           # a label can be read within this
TITLE_SIGHT = 1.5
WORDS_LOUDNESS = 0.12                       # words are understood at or above this
SOUND_LOUDNESS = 0.03                       # anything quieter is not heard at all
WAKE_LOUDNESS = 0.5                         # a sleeper wakes at this
ATTENUATION = {"wall": 0.25, "window": 0.4, "door": 0.5, "fence": 0.9}
# --- the body ---------------------------------------------------------------------
BODY_RADIUS = 0.25
WALK_SPEED = 1.4
BACK_SPEED = 0.7
STRAFE_SPEED = 0.8
TURN_RATE = 2.0                             # radians per second at turn = 1
GAZE_YAW_LIMIT = 1.4
GAZE_PITCH_LIMIT = 1.2
REACH = 1.1                                 # metres from the body's centre
REACH_ANGLE = math.radians(100.0)           # how far round from straight ahead a hand reaches
GESTURE_TICKS = 5
FALL_SPEED = 1.2                            # bumping at or above this may knock it over
FALL_CHANCE = 0.25
# --- what waits for an observation -------------------------------------------------
#: A body that does not observe keeps only the newest this many lines heard, events and
#: sounds (an in-process visitor or script that joins and only speaks would otherwise keep
#: them for ever: docs/soak.md, G). 600 is two minutes of world time with something heard
#: every tick; a client observes at least every few seconds, so it loses nothing.
UNOBSERVED_KEEP = 600
#: Pieces of a voice's sound kept for a being that has not taken them (``audio``), newest last.
AUDIO_KEEP = 32


#: A head's radius (metres), as the eyes draw it (``world/eyes.py``): the face's box.
HEAD_RADIUS = 0.11
#: Lying or fallen, a body is laid along its heading with its middle where it lies, head first
#: (the realistic world's figure, ``humanoid.gd`` ``LYING_MIDDLE``): its eyes are this share of
#: its height along its heading from there, at its head on the pillow, not at its middle.
LYING_HEAD = 0.42


def face_box(other, facing: float, eye: Tuple[float, float, float], yaw: float, pitch: float,
             fov: float) -> List[float]:
    """Where ``other``'s face is in the view from ``eye`` looking along ``yaw`` with gaze
    ``pitch``: ``[left, top, right, bottom]`` as fractions of the square view, projected
    exactly as ``world/eyes.py`` draws the head (columns by the bearing's tangent, rows
    sheared by the pitch), at its head (``Agent.eye_point``: on the pillow when it lies).
    Empty when there is no face to see: turned away (``facing`` 90 degrees or more), lying
    or fallen with the eye not above its face (a face turned up is seen from above), or not
    in front of the eye."""
    ex, ey, ez = eye
    hx, hy, hz = other.eye_point
    if other.posture in ("lying", "fallen"):
        if ez < hz + 0.3:                             # a face turned up is seen from above
            return []
    elif abs(facing) >= math.pi / 2.0:
        return []
    relative = (math.atan2(hy - ey, hx - ex) - yaw + math.pi) % TAU - math.pi
    perp = math.hypot(hx - ex, hy - ey) * math.cos(relative)
    if perp < 0.1 or abs(relative) >= math.pi / 2.0:
        return []
    focal = 0.5 / math.tan(fov / 2.0)                 # in view widths
    column = 0.5 - focal * math.tan(relative)
    row = 0.5 + focal * math.tan(pitch) - focal * (hz + 0.02 - ez) / perp
    radius = HEAD_RADIUS * focal / perp
    box = [column - radius, row - radius, column + radius, row + radius]
    if box[2] <= 0.0 or box[0] >= 1.0 or box[3] <= 0.0 or box[1] >= 1.0:
        return []
    return [_r(v) for v in box]


def _r(value: float) -> float:
    return round(float(value), 4)


def _number(value) -> float:
    """A part of an action as a number: NaN (a brain that diverged) is no motion at all,
    since clamping keeps it (``max`` and ``min`` pass NaN through) and the body would be
    nowhere for good; an infinity is clamped like any number past the limit."""
    value = float(value)
    return 0.0 if math.isnan(value) else value


def _smooth(edge0: float, edge1: float, x: float) -> float:
    t = min(max((x - edge0) / (edge1 - edge0), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


@dataclass
class Thing:
    """A thing in the world: where it is (on furniture, on the floor, in a container, or in a
    hand), its size and colour, and what it is (food, a container with or without a lid, a
    lamp, a book with a title, a cup that may be full, an ingredient) and its mass when it is
    not its kind's."""

    id: str
    kind: str
    x: float
    y: float
    z: float
    size: float
    color: Tuple[float, float, float]
    on: Optional[str] = "floor"              # furniture id, "floor", or a container's id
    held_by: Optional[str] = None            # agent id
    movable: bool = True
    food: float = 0.0
    container: bool = False
    lid: bool = False
    open: bool = True
    label: str = ""
    light: float = 0.0
    lit: bool = False
    title: str = ""
    home: str = ""
    full: bool = False                       # a cup with water in it
    ingredient: float = 0.0                  # energy once cooked (API 2)
    mass: Optional[float] = None             # kg; None: what world/bodies/objects.json says of its kind

    @staticmethod
    def from_spec(spec: ThingSpec, z: float) -> "Thing":
        """The thing a place keeps (``ThingSpec``), standing at height ``z``."""
        return Thing(spec.id, spec.kind, spec.at[0], spec.at[1], z, spec.size, spec.color, spec.on,
                     None, spec.movable, spec.food, spec.container, spec.lid, spec.open, spec.label,
                     spec.light, spec.lit, spec.title, spec.home, ingredient=spec.ingredient)


@dataclass
class Agent:
    """A body in the world: a being, a person of the house or a visitor. Where it is and how
    it stands, what it holds, its marks and needs, its gesture and speech, what it heard, felt
    and did since its last observation, whose names it knows, and (API 3) its body's figures,
    its skill under way and its senses."""

    id: str
    name: str
    kind: str                                # being | person | visitor
    x: float
    y: float
    heading: float = 0.0
    height: float = 1.7
    color: Tuple[float, float, float] = (0.2, 0.45, 0.75)
    # A being's look (world/being.py: the owner's choice), or a look-alike's copy of it;
    # None for the people of the house and visitors, who keep their own.
    look: Optional[Look] = None
    radius: float = BODY_RADIUS
    gaze_yaw: float = 0.0
    gaze_pitch: float = 0.0
    posture: str = "standing"
    seat: Optional[str] = None               # furniture it sits or lies on
    holding: Optional[str] = None
    marks: List[Mark] = field(default_factory=list)
    present: bool = True
    asleep: bool = False
    needs: Optional[Needs] = None
    speed: float = 0.0
    gesture: str = ""
    gesture_target: Optional[str] = None
    gesture_until: int = -1
    speaking_until: int = -1
    action: Action = field(default_factory=Action)
    heard: List[Heard] = field(default_factory=list)
    sounds: Dict[Tuple[str, str], Sound] = field(default_factory=dict)
    events: List[str] = field(default_factory=list)
    contacts: List[str] = field(default_factory=list)
    felt: List[str] = field(default_factory=list)
    known: set = field(default_factory=set)  # agent ids whose names it knows
    view_size: int = 0
    bumping: Optional[str] = None
    last_refusal: int = -100
    controller: object = None                # a people.Person for people
    dropped: int = 0                         # heard/events/sounds dropped unobserved (UNOBSERVED_KEEP)
    # API 3: the body (world/bodies.py) a being lives in, and its skills (world/skills.py).
    # People and visitors keep the reference body's figures.
    spec: Optional[BodySpec] = None
    left: Optional[str] = None               # what a second hand holds (the same id: held in both)
    skill: object = None                     # the skill under way (skills.Skill)
    queued: Optional[tuple] = None           # (verb, target, item) waiting for it
    last_busy: int = -100
    eye_height: Optional[float] = None       # standing; None: 0.1 m below the top of the head
    walk_speed: float = WALK_SPEED
    back_speed: float = BACK_SPEED
    strafe_speed: float = STRAFE_SPEED
    turn_rate: float = TURN_RATE
    reach: float = REACH
    reach_angle: float = REACH_ANGLE
    gaze_yaw_limit: float = GAZE_YAW_LIMIT
    gaze_pitch_limit: float = GAZE_PITCH_LIMIT
    fall_speed: float = FALL_SPEED
    fall_chance: float = FALL_CHANCE
    senses: object = None                    # API 3: sensing.Senses (its sensors' state)

    @property
    def base_z(self) -> float:
        """The height its body rests at: 0 standing on the floor, the seat's or the bed's
        height when sitting or lying on one."""
        return self._seat_z

    _seat_z: float = 0.0

    @property
    def eye_z(self) -> float:
        """The height of its eyes for its posture: standing (0.1 m below the top of its head,
        unless its body says otherwise), sitting, lying, or fallen."""
        if self.posture == "standing":
            return self.height - 0.1 if self.eye_height is None else self.eye_height
        if self.posture == "sitting":
            return self._seat_z + 0.42 * self.height + 0.0
        if self.posture == "lying":
            return self._seat_z + 0.15
        return 0.2                                   # fallen

    @property
    def eye_point(self) -> Tuple[float, float, float]:
        """Where its eyes are: above where it stands or sits; lying or fallen, at its head,
        ``LYING_HEAD`` of its height along its heading from where it lies."""
        if self.posture in ("lying", "fallen"):
            along = LYING_HEAD * self.height
            return (self.x + along * math.cos(self.heading), self.y + along * math.sin(self.heading), self.eye_z)
        return (self.x, self.y, self.eye_z)

    @property
    def eye_yaw(self) -> float:
        """Where its eyes look, across: its heading turned by its gaze; lying or fallen, from its
        head back along its body toward its feet (as a room is seen from a pillow), turned by
        its gaze."""
        lying = self.posture in ("lying", "fallen")
        return self.heading + (math.pi if lying else 0.0) + self.gaze_yaw

    def points(self) -> List[Tuple[float, float, float]]:
        """Where its head and its trunk are: what an eye has to reach to see it."""
        eye = self.eye_z
        if self.posture in ("lying", "fallen"):
            low = self._seat_z + 0.12
            return [self.eye_point, (self.x, self.y, low)]
        return [(self.x, self.y, eye), (self.x, self.y, self._seat_z + 0.55 * (eye - self._seat_z))]

    def hand(self, side: int = 0) -> Tuple[float, float, float]:
        """Where a hand holds things: the main hand (0) in front, the second (1) to its left."""
        x = self.x + 0.45 * math.cos(self.heading)
        y = self.y + 0.45 * math.sin(self.heading)
        if side:
            x -= 0.25 * math.sin(self.heading)
            y += 0.25 * math.cos(self.heading)
        return (x, y, max(self.eye_z - 0.35, 0.1))


@dataclass
class Speech:
    """Words said this tick: who said them, where, how loud, and where they came from; for words
    recognised from a voice, how sure the recogniser was; and whether the beings alone hear them (a
    caller's words from the tablet: the people of the house never hear a call)."""

    speaker: str
    text: str
    x: float
    y: float
    z: float
    loudness: float
    source: str = "world"          # world.api.HEARD_SOURCES: where the words came from
    confidence: Optional[float] = None
    beings_only: bool = False


#: Where words come from, by who says them (``Heard.source``): a visitor types (speech
#: recognised from a voice comes through the realistic world), the household's people
#: are the household; a being, and a line ``say`` scripts, are the world's.
SOURCE_OF_KIND = {"visitor": "typed", "person": "household"}


@dataclass
class Noise:
    """A sound made this tick: its kind, where, how loud, and who or what made it."""

    kind: str
    x: float
    y: float
    loudness: float
    source: str = ""


class World(WorldClient):
    """A house, a garden, things, people, a day — the reference world.

    Parameters
    ----------
    seed: all chance in the world (people's small variations, stumbling) comes from it.
    clock: ``"sim"`` — time moves ``TICK_SECONDS`` per tick from ``start`` on ``day``;
        ``"real"`` — the time of day is the house's own clock (``world/locale.json``:
        Europe/Oslo, summer time included, whatever zone the machine keeps; ``now``
        overrides it with a naive wall-clock time), so night in the world is the being's
        real night.
    people: the household (Marit, Tobias, Ingrid and Nora, the housemate) with their
        routines; ``False`` for an empty house; or a list of ``people.Character``.
    household: the household file (``world/household.json`` by default): role cards,
        routines, plans, the goals a hosted person may choose, and the rule about what
        they are. The realistic world reads the same file.
    eyes: render a first-person view for beings (``view_size`` square RGB).
    reveal_reflections: ``Seen.reflection`` is set for what is seen in a mirror and
        the reflection keeps the thing's id. ``False`` makes a reflection look like any
        other thing (an opaque id of its own, ``reflection`` false): telling a
        reflection from a body is then the being's to work out.
    weather: rain some days (sound, less light, colder outside); in a world with a date,
        snow when it is cold there (``world/seasons.py``).
    mind: how people talk (``minds.TemplateMind`` by default; ``minds.LLMMind`` or a
        callable for open conversation).
    library: the owner's films, books and music (``world.library.Library``) for the
        television, the shelf and the radio (API 2, ``world/activities.py``).
    activities: the API 2 activities (television, books, radio, games, stove).
    media_frames: the size of the film frames a being without eyes is given while it
        watches (a being with eyes gets them at its view size; 0: none).
    body: the body a being joins in unless it asks for another (``world/bodies.py``;
        ``human_adult`` by default, the reference body; ``optimus_like`` a humanoid robot
        whose skills take time and can fail, ``docs/body.md``).
    sensors: API 3 — the sensors every being that joins has (``world/sensors.py``: a
        name such as ``"optimus_like"``, or a sensors section); None for the ideal senses
        of API 1-2. ``set_sensors`` changes one being's, ``set_depth`` asks for depth.
    depth: API 3 — every being that joins (with eyes) is given a depth image too.
    date: a simulated clock's first date ("2027-01-15" or a date). A world with a date (a
        real clock always has one) lives the year where the house is (``world/seasons.py``):
        the sun stands where it does there that day, the garden is as cold as it usually is
        then, snow lies after cold weeks, and the flag flies on flag days. Without one, the
        reference day, as before.
    locale: where the house is (``world/locale.py``; ``world/locale.json`` by default).
    sun: ``"auto"`` (the real sun with a date, the reference day without), ``"reference"``
        or ``"solar"`` (a dateless world's day N drawn as day 172 + N of the year).
    voices: the voices (``world.voices.Voices``): a line a person or a being says is heard as
        words at once, as ever, and as sound once its voice has made it (the world never waits
        for it), from where they stand, as loud as their words there (distance and walls). A
        being takes the sound from ``audio[name]`` as ``(meta, PCM16 bytes)`` pieces, as from
        the realistic world's client; it hears its own voice too, as its own ears would, and
        nothing in the piece says whose it is. None: words only.
    """

    def __init__(self, seed: int = 0, clock: str = "sim", start: str = "07:00", day: int = 1,
                 people=True, place: Optional[Place] = None, eyes: bool = False,
                 view_size: int = 224, reveal_reflections: bool = True, weather: bool = False,
                 now: Optional[Callable[[], dt.datetime]] = None, mind=None, library=None,
                 activities: bool = True, media_frames: int = 224, household=None,
                 body: Optional[str] = None, sensors=None, depth: bool = False,
                 date=None, locale=None, look=None, sun: str = "auto", voices=None):
        if clock not in ("sim", "real"):
            raise ValueError("clock is 'sim' or 'real'")
        if sun not in ("auto", "reference", "solar"):
            raise ValueError("sun is 'auto', 'reference' or 'solar'")
        self.seed = seed
        self.sensors = sensors                   # API 3: every being's sensors (world/sensors.py)
        self.depth = depth                       # API 3: and a depth image beside its view
        self.rng = random.Random(seed)
        self.clock_mode = clock
        # Where the house is (world/locale.py: Norway, by the owner's choice). A real clock
        # keeps the house's time, not the machine's: a world PC set to UTC still has
        # night at 01:00 in Oslo.
        from .locale import load_locale

        self.locale = locale if locale is not None else load_locale()
        self.sun_model = sun
        self._now = now or self.locale.wall_now
        hours, minutes = (int(v) for v in start.split(":"))
        self._seconds = (day - 1) * 86400.0 + hours * 3600.0 + minutes * 60.0
        self._start_date = self._now().date() if clock == "real" else None
        self._sun_at: Tuple[float, float] = (-1.0, 0.0)          # (seconds, level): once a tick
        # A simulated clock's first date (``date``, "2027-05-17" or a date): with none it
        # keeps no calendar, as before, and ``date`` is None.
        # How a being looks (world/being.py: fair, blond, blue-eyed, by the owner's choice):
        # a Look, or a being file's path; world/being.json by default.
        self.being_look = look if isinstance(look, Look) else load_look(look)
        self._sim_first_date = (dt.date.fromisoformat(date) if isinstance(date, str) else date) \
            if clock == "sim" else None
        self.tick = 0
        # Its own copy of the house: worlds built from one Place do not share its doors.
        self.place = place.own() if place is not None else default_place()
        self.eyes = eyes
        self.view_size = checked_size(view_size, "view_size")
        self.reveal_reflections = reveal_reflections
        self.weather = weather
        self.body = load_body(body)          # API 3: a being's body, unless it joins with another
        from .skills import Skills
        self.skills = Skills(self)
        self.furniture: Dict[str, Furniture] = {f.id: f for f in self.place.furniture}
        self.doors: Dict[str, Door] = {d.id: d for d in self.place.doors}
        self.mirrors: Dict[str, Mirror] = {m.id: m for m in self.place.mirrors}
        self.lights: Dict[str, Light] = {light.id: light for light in self.place.lights}   # each room's lamp
        self.windows = {w.id: w for w in self.place.walls if w.kind == "window"}
        self.things: Dict[str, Thing] = {}
        for spec in self.place.things:
            self.things[spec.id] = Thing.from_spec(spec, self._support_z(spec.on))
        # API 2: activities (world/activities.py) — before the people, who know the shelf.
        self.activities = None
        if activities:
            from .activities import Activities
            self.activities = Activities(self, library, media_frames)
        from .pastimes import Pastimes
        self.pastimes = Pastimes(self)             # the large house's instruments, its exploring
        self.agents: Dict[str, Agent] = {}
        self.names: Dict[str, str] = {}
        self.unnamed: set = set()        # beings with no name yet (joined by a handle)
        self._next_id = 1
        self._speech: List[Speech] = []
        self._noises: List[Noise] = []
        # The people's voices: lines whose sound is being made, and what each being heard of
        # them and has not taken yet (by its name, as the realistic world's client keeps it).
        self.voices = voices
        from .voices import being_voice

        # The being's own voice: the being file's (world/being.json), beside its look.
        self.being_voice = being_voice(look if isinstance(look, (str, os.PathLike)) else None)
        self._voicing: List[Tuple[object, str, float, float, float]] = []
        self.audio: Dict[str, List[Tuple[Dict[str, object], bytes]]] = {}
        self.transcript: Deque[Tuple[int, str, str]] = deque(maxlen=200)
        self.log: Deque[Tuple[int, str, str, Optional[str], str]] = deque(maxlen=200_000)
        self._build_geometry()
        self._renderer = None
        self.people: Dict[str, object] = {}
        from .minds import TemplateMind
        from .nature import Nature
        from .people import Person, character_of, load_household, plans_of
        self.household = load_household(household)
        # How everyone is drawn (world/being.py Looks): the being by its look, the people of
        # the house by their own (the household file's), anyone else by their name.
        self.looks = Looks.load(self.being_look if look is None or isinstance(look, Look) else look,
                                household)
        from .household_spots import HouseholdSpots
        self.household_spots = HouseholdSpots(self)     # the routines' spots in this house (any house)
        self.plans = self.household_spots.adapt_plans(plans_of(self.household))
        self.nature = Nature(self.household.get("nature"))
        self.host_settings: Dict[str, object] = dict(self.household.get("host", {}))
        self.mind = mind if mind is not None else TemplateMind()
        if people:
            characters = ([character_of(card) for card in self.household.get("household", [])]
                          if people is True else list(people))
            for character in characters:
                agent = self._spawn(character.name, "person", height=character.height,
                                    color=character.color)
                person = Person(self, agent, character, self.rng.randrange(1 << 30))
                agent.controller = person
                self.people[agent.id] = person
            for person in self.people.values():
                person.settle()

    # ------------------------------------------------------------------ geometry --
    def _build_geometry(self) -> None:
        """Build the geometry the world asks of every tick from its place: the opaque strips
        and boxes that block sight (``occluders``: walls by their bands, doors, furniture),
        and what blocks a body (``blockers``: walls, doors, furniture taller than 0.3 m), each
        tagged with its id; the doors set open or shut as they stand. Plans for walking are
        made anew (the house changed)."""
        skills = getattr(self, "skills", None)
        if skills is not None:
            skills.forget_plans()                    # the house changed (a new day's variation)
        segments, tags, movers = [], [], []
        self._tag_kind: Dict[str, str] = {}
        for wall in self.place.walls:
            for z0, z1 in wall.bands():
                segments.append((wall.a[0], wall.a[1], wall.b[0], wall.b[1], z0, z1))
                tags.append(wall.id)
            movers.append((wall.id, wall.a[0], wall.a[1], wall.b[0], wall.b[1]))
            self._tag_kind[wall.id] = wall.kind
        for door in self.place.doors:
            segments.append((door.a[0], door.a[1], door.b[0], door.b[1], 0.0, DOOR_HEIGHT))
            tags.append(door.id)
            movers.append((door.id, door.a[0], door.a[1], door.b[0], door.b[1]))
            self._tag_kind[door.id] = "door"
        boxes, box_tags, rects = [], [], []
        self._box_index: Dict[str, List[int]] = {}
        for furn in self.place.furniture:
            for x0, y0, x1, y1, top in furn.boxes:
                self._box_index.setdefault(furn.id, []).append(len(boxes))
                boxes.append((x0, y0, 0.0, x1, y1, top))
                box_tags.append(furn.id)
                if top > 0.3:
                    rects.append((furn.id, x0, y0, x1, y1))
            self._tag_kind[furn.id] = furn.kind
        self.occluders = Occluders(segments, boxes, tags, box_tags)
        self.blockers = Blockers(movers, rects)
        # Each piece's first two boxes, what a ray to it (or to what is in it) may pass through.
        self._box_pairs: Dict[str, Tuple[int, int]] = {
            fid: tuple((index + [-1, -1])[:2]) for fid, index in self._box_index.items()}
        for door in self.place.doors:
            self._set_door(door, door.open)

    def _set_door(self, door: Door, open_: bool) -> None:
        door.open = open_
        self.occluders.set_active(door.id, not open_)
        if open_:
            self.blockers.off.add(door.id)
        else:
            self.blockers.off.discard(door.id)

    def _support_z(self, on: Optional[str]) -> float:
        if on in self.furniture:
            furn = self.furniture[on]
            return furn.inside if furn.opens else (furn.surface or furn.top)
        if on is not None and on in getattr(self, "things", {}):
            return self.things[on].z + 0.03
        for spec in self.place.things:                 # during construction
            if spec.id == on:
                return self._support_z(spec.on) + 0.03
        return 0.0

    # --------------------------------------------------------------------- time --
    @property
    def seconds(self) -> float:
        """Seconds since midnight of day 1 (simulated or real)."""
        if self.clock_mode == "real":
            now = self._now()
            days = (now.date() - self._start_date).days
            return days * 86400.0 + now.hour * 3600.0 + now.minute * 60.0 + now.second + now.microsecond / 1e6
        return self._seconds

    @property
    def clock(self) -> float:
        """The time of day, in hours (0 to 24)."""
        return (self.seconds % 86400.0) / 3600.0

    @property
    def day(self) -> int:
        """The world's day, from 1."""
        return int(self.seconds // 86400.0) + 1

    @property
    def date(self) -> Optional[dt.date]:
        """The calendar date in the house: the real clock's today; a simulated clock's
        first date (``date=``) moved on by its days; None for a simulated clock given no
        date (it keeps no calendar)."""
        if self.clock_mode == "real":
            return self._now().date()
        if self._sim_first_date is None:
            return None
        return self._sim_first_date + dt.timedelta(days=self.day - 1)

    def set_time(self, hours: float, day: Optional[int] = None) -> None:
        """Move a simulated clock (scenarios). A real clock cannot be moved."""
        if self.clock_mode == "real":
            raise RuntimeError("a real clock cannot be set")
        day = self.day if day is None else day
        self._seconds = (day - 1) * 86400.0 + hours * 3600.0

    # ---------------------------------------------------------- the year, the sun --
    def solar(self) -> bool:
        """Whether the sun is the real one where the house is (world/seasons.py): with a
        date, unless asked for the reference day."""
        return self.sun_model == "solar" or (self.sun_model == "auto" and self.date is not None)

    def sun_date(self) -> dt.date:
        """The date the sun is drawn on: the world's, or a dateless world's nominal one."""
        return self.date or seasons.nominal_date(self.day)

    def sun(self) -> float:
        """The light of day, 0 night .. 1 day; × 0.6 while rain or snow falls."""
        seconds = self.seconds
        if self._sun_at[0] == seconds:
            return self._sun_at[1]
        hour = self.clock
        if self.solar():
            light = seasons.sun_level(self.locale, self.sun_date(), hour)
        else:
            light = _smooth(5.5, 7.0, hour) * (1.0 - _smooth(19.5, 21.0, hour))
        level = light * (0.6 if self.precipitating() else 1.0)
        self._sun_at = (seconds, level)
        return level

    def sun_angles(self) -> Tuple[float, float]:
        """Where the sun is (elevation, plan heading; radians), for a world with a date."""
        return seasons.sun_angles(self.locale, self.sun_date(), self.clock)

    def precipitating(self) -> bool:
        """Rain or snow is falling (``weather``)."""
        if not self.weather:
            return False
        if self.date is not None:                    # the same days in both worlds
            return seasons.precipitating(self.seed, self.date, self.clock)
        rng = random.Random(self.seed * 7919 + self.day)
        if rng.random() > 0.3:
            return False
        start = rng.uniform(8.0, 18.0)
        return start <= self.clock < start + 2.0

    def raining(self) -> bool:
        """Rain is falling: precipitation, unless it is cold enough to be snow."""
        return self.precipitating() and not self.snowing()

    def snowing(self) -> bool:
        """Snow is falling: the day's shower began below ``seasons.SNOW_BELOW_C``."""
        return (self.precipitating() and self.date is not None
                and seasons.snow_shower(self.locale, self.seed, self.date))

    def outdoor_c(self) -> Optional[float]:
        """The air in the garden now (°C), in a world with a date; None without one."""
        if self.date is None:
            return None
        return seasons.outdoor_c(self.locale, self.date, self.clock)

    def snow_cm(self) -> float:
        """Snow lying in the garden now (cm): a typical year's there, and what the snow
        showers have left (with weather: they lie for days, melt when it is mild and settle);
        none in a world without a date."""
        if self.date is None:
            return 0.0
        lying = seasons.snow_cm(self.locale, self.date)
        if self.weather:
            lying += seasons.fresh_cm(self.locale, self.seed, self.date, self.clock)
        return lying

    def flag_up(self) -> bool:
        """The flag flies in the garden: a flag day in Norway, from 08:00 (09:00 in the
        dark months) to sunset, by 21:00 at the latest."""
        return self.date is not None and seasons.flag_flying(self.locale, self.date, self.clock)

    def season_state(self) -> Dict[str, object]:
        """The year in the garden now, for the snapshot and the record: empty without a
        date (as before)."""
        if self.date is None:
            return {}
        return {"date": self.date.isoformat(), "outdoor_c": round(self.outdoor_c(), 1),
                "snow_cm": round(self.snow_cm(), 1), "snowing": self.snowing(), "flag": self.flag_up(),
                "bonfire": seasons.bonfire(self.date, self.clock)}

    # ------------------------------------------------------------------ agents --
    def _spawn(self, name: str, kind: str, height: float = 1.7,
               color=(0.2, 0.45, 0.75), at: Optional[Tuple[float, float, float]] = None,
               unnamed: bool = False, look: Optional[Look] = None) -> Agent:
        """Make a body called ``name`` of ``kind`` (at ``at``, else the place's spawn point
        for its kind; moved to a free spot), with needs if it is a being, and settle who knows
        whose name: a visitor and everyone know each other, the people of the house know one
        another and the being (unless it has no name yet, ``unnamed``); a being learns
        people's names only when they introduce themselves."""
        agent_id = f"p{self._next_id}"
        self._next_id += 1
        x, y, heading = at or self.place.spawn.get(kind, self.place.spawn["being"])
        agent = Agent(agent_id, name, kind, x, y, heading, height=height, color=color, look=look)
        if kind == "being":
            agent.needs = Needs()
        x, y = self.free_spot(x, y, agent_id)
        agent.x, agent.y = x, y
        self.agents[agent_id] = agent
        self.names[name] = agent_id
        # Who knows whose name: everyone knows a visitor (the owner) and a visitor knows
        # everyone; the people of the house know one another and the being; a being
        # learns people's names when they introduce themselves.
        for other in self.agents.values():
            if other is agent:
                continue
            if kind == "visitor" or other.kind == "visitor":
                other.known.add(agent_id)
                agent.known.add(other.id)
            # A being that has no name yet is known to no one by its join handle: the
            # people greet it without a name until it is given one (``rename``).
            if other.kind == "person" and kind in ("person", "being") and not unnamed:
                other.known.add(agent_id)
            if kind == "person" and other.kind in ("person", "being") and \
                    other.id not in self.unnamed:
                agent.known.add(other.id)
        agent.known.add(agent_id)
        if unnamed:
            self.unnamed.add(agent_id)
        return agent

    def free_spot(self, x: float, y: float, ignore: Optional[str] = None,
                  radius: float = BODY_RADIUS) -> Tuple[float, float]:
        """The nearest place to (x, y) a body can stand (spiral search)."""
        if not self._body_blocked(x, y, radius, ignore):
            return x, y
        for ring in range(1, 30):
            r = 0.15 * ring
            for k in range(12):
                a = k * math.pi / 6.0
                px, py = x + r * math.cos(a), y + r * math.sin(a)
                if not self._body_blocked(px, py, radius, ignore):
                    return px, py
        return x, y

    def _body_blocked(self, x: float, y: float, radius: float, ignore: Optional[str]) -> Optional[str]:
        hit = self.blockers.collides(x, y, radius)
        if hit:
            return hit
        for other in self.agents.values():
            if other.id == ignore or not other.present or other.seat is not None:
                continue
            if (other.x - x) ** 2 + (other.y - y) ** 2 < (radius + other.radius) ** 2:
                return other.id
        return None

    def agent(self, name_or_id: str) -> Agent:
        """The body with this id or name. Raises KeyError for no one."""
        if name_or_id in self.agents:
            return self.agents[name_or_id]
        if name_or_id in self.names:
            return self.agents[self.names[name_or_id]]
        raise KeyError(f"no one called {name_or_id!r} is in the world")

    def person(self, name: str):
        """The controller (routine, beliefs, mind) of one of the people."""
        return self.agent(name).controller

    # ------------------------------------------------------------- WorldClient --
    def join(self, name: str, kind: str = "being", unnamed: bool = False,
             body: Optional[str] = None) -> Observation:
        """``unnamed``: a being that has no name yet joins by a handle (``name``) that no
        one in the world takes for its name; ``rename`` gives it one later. ``body``: the
        body it lives in (``world/bodies.py``; default the world's ``body``) — given again
        on a later join, it moves into that one."""
        if kind not in ("being", "visitor"):
            raise ValueError("a body joins as a 'being' or a 'visitor'")
        if name in self.names:
            agent = self.agents[self.names[name]]
            if agent.kind == "person":
                raise ValueError(f"{name} is one of the people of the house")
            agent.present = True
            if body is not None and agent.kind == "being":
                self.embody(agent, load_body(body))
        else:
            agent = self._spawn(name, kind, color=(0.2, 0.45, 0.75) if kind == "being" else (0.75, 0.3, 0.3),
                                unnamed=unnamed and kind == "being", look=self.being_look if kind == "being" else None)
            if self.eyes and kind == "being":
                agent.view_size = self.view_size
            if kind == "being":
                self.embody(agent, load_body(body) if body is not None else self.body)
            if kind == "being" and self.sensors is not None:
                sensing.attach(self, agent, self.sensors)
            if kind == "being" and self.depth:
                self.set_depth(name)
        return self.observe(name)

    def embody(self, agent: Agent, spec: BodySpec) -> None:
        """Give a being this body: its size, eyes, reach, speeds and skills (API 3)."""
        agent.spec = spec
        agent.height = spec.height
        agent.radius = spec.body_radius
        agent.eye_height = None if abs(spec.eye_height - (spec.height - 0.1)) < 1e-9 else spec.eye_height
        agent.walk_speed, agent.back_speed = spec.walk_speed, spec.back_speed
        agent.strafe_speed, agent.turn_rate = spec.strafe_speed, spec.turn_rate
        agent.reach, agent.reach_angle = spec.reach, spec.reach_angle
        agent.gaze_yaw_limit, agent.gaze_pitch_limit = spec.gaze_yaw_limit, spec.gaze_pitch_limit
        agent.fall_speed, agent.fall_chance = spec.fall_speed, spec.fall_chance
        agent.skill, agent.queued = None, None
        if spec.hands < 2 and agent.left is not None and agent.left != agent.holding:
            if agent.left in self.things:
                self._place_on_floor(self.things[agent.left], agent.x, agent.y)
            agent.left = None
        if agent.seat is None:
            agent.x, agent.y = self.free_spot(agent.x, agent.y, agent.id, radius=agent.radius)
        sensing.embodied(self, agent)                # its body file's sensors, its battery

    @property
    def body_spec(self) -> BodySpec:
        """The body a being lives in here unless it joins with another (``world.bodies``)."""
        return self.body

    def rename(self, name: str, new: str) -> None:
        """A being is given a name (by its owner): from now on it is ``new`` in the world,
        and everyone who lives here knows it by that name — the people greet it with
        it, and a body that joins as ``new`` takes this one back."""
        new = str(new).strip()[:40]
        agent = self.agent(name)
        if agent.kind != "being":
            raise ValueError("only a being is given a name")
        if not new:
            raise ValueError("a name cannot be empty")
        if new != agent.name and new in self.names:
            raise ValueError(f"someone called {new} is already in the world")
        self.names.pop(agent.name, None)
        if agent.name in self.audio:
            self.audio[new] = self.audio.pop(agent.name)
        agent.name = new
        self.names[new] = agent.id
        self.unnamed.discard(agent.id)
        for other in self.agents.values():
            if other.kind in ("person", "visitor"):
                other.known.add(agent.id)

    def act(self, name: str, action: Action) -> Observation:
        """Set this body's action, step the world one tick, and return what it senses.

        In process, every ``act`` is one tick. With several beings in one process, use
        ``act_many`` so they share the tick.
        """
        self.set_action(name, action)
        self.step()
        return self.observe(name)

    def act_many(self, actions: Dict[str, Action]) -> Dict[str, Observation]:
        """Set several bodies' actions, step once, and observe each of them."""
        for name, action in actions.items():
            self.set_action(name, action)
        self.step()
        return {name: self.observe(name) for name in actions}

    def leave(self, name: str) -> None:
        """Take ``name``'s body out of the world (nothing if it is not here): what it holds
        falls to the floor, its activities end, and everyone forgets its name."""
        if name not in self.names:
            return
        agent = self.agents.pop(self.names.pop(name))
        self.audio.pop(name, None)
        if self.activities is not None:
            self.activities.forget(agent)
        self.unnamed.discard(agent.id)
        for held in dict.fromkeys([agent.holding, agent.left]):
            if held and held in self.things:
                self._place_on_floor(self.things[held], agent.x, agent.y)
        for other in self.agents.values():
            other.known.discard(agent.id)

    def set_action(self, name: str, action: Action) -> None:
        """The action ``name`` takes at the next tick. Raises ValueError for a verb the API
        does not have."""
        agent = self.agent(name)
        if action.verb not in VERBS:
            raise ValueError(f"unknown verb {action.verb!r}; one of {VERBS}")
        agent.action = action

    # ------------------------------------------------------------------- ticks --
    def step(self, ticks: int = 1) -> None:
        """Move the world on ``ticks`` ticks."""
        for _ in range(ticks):
            self._step()

    def run(self, seconds: float) -> None:
        """Let world time pass (bodies that do not act stand still)."""
        self.step(int(round(seconds / TICK_SECONDS)))

    def _step(self) -> None:
        """One tick, in the order the module gives: the clock, the people's decisions, every
        body's action in the order bodies joined, needs, the ambient sounds, the activities,
        sound and speech delivered, the people's look round; then a body that does not observe
        keeps only the newest of what it heard (``_keep_newest``), and the snapshots are
        written."""
        self.tick += 1
        if self.clock_mode == "sim":
            self._seconds += TICK_SECONDS
        for person in self.people.values():
            person.agent.action = person.decide()
        for agent in list(self.agents.values()):
            agent.contacts = []
            if agent.present:
                action, agent.action = agent.action, Action()
                self._apply(agent, action)
        for agent in self.agents.values():
            if agent.needs is not None and agent.present:
                self._live(agent)
        self._ambient()
        if self.activities is not None:
            self.activities.tick()                   # API 2: films, pages, the ball, the stove
        self.pastimes.tick()                         # a being's first time in a room
        self._deliver()
        self._voice()
        for person in self.people.values():
            person.after_tick()
        for agent in self.agents.values():
            if agent.controller is None:
                _keep_newest(agent)                  # docs/soak.md, G
        if getattr(self, "snapshots", None) is not None:          # world/snapshots.py
            self.snapshots.after_tick(self)

    # ------------------------------------------------------------------ action --
    def _event(self, agent: Agent, text: str) -> None:
        agent.events.append(text)

    def _apply(self, agent: Agent, action: Action) -> None:
        """Apply one body's action: a sleeper can only wake. Otherwise its verb (through its
        body's skills when it has a body file), its words, the page on its computer, its gaze;
        while a skill runs its own controllers move it and its walking and turning wait; else
        it turns (not while seated on furniture or lying) and walks (standing only: told so,
        at most every five seconds, when it tries otherwise). Each motion is clamped to -1..1,
        and a NaN in one is no motion (``_number``)."""
        if agent.asleep:
            if action.verb == "wake":
                self._wake(agent, "you woke up")
                self.log.append((self.tick, agent.id, "wake", None, "ok"))
            return
        if action.verb and action.verb != "none":
            if agent.spec is None:
                self._verb(agent, action.verb, action.target)
            else:                                     # API 3: a being's body does skills
                self.skills.request(agent, action.verb, action.target, action.item)
        if action.say:
            self._say(agent, str(action.say))
        if action.page is not None and self.activities is not None:
            self.activities.show(agent, action.page)       # its computer's screen (docs/computer.md)
        look = action.look or (0.0, 0.0)
        agent.gaze_yaw = min(max(agent.gaze_yaw + _number(look[0]), -agent.gaze_yaw_limit), agent.gaze_yaw_limit)
        agent.gaze_pitch = min(max(agent.gaze_pitch + _number(look[1]), -agent.gaze_pitch_limit),
                               agent.gaze_pitch_limit)
        if agent.skill is not None:
            # Its own controllers move it while a skill runs: walking and turning wait.
            agent.speed = 0.0
            self.skills.advance(agent)
            agent.bumping = None
            return
        turn = min(max(_number(action.turn), -1.0), 1.0)
        forward = min(max(_number(action.forward), -1.0), 1.0)
        strafe = min(max(_number(action.strafe), -1.0), 1.0)
        if agent.posture in ("standing", "sitting") and turn:
            if agent.posture == "standing" or agent.seat is None:
                agent.heading = wrap(agent.heading + turn * agent.turn_rate * TICK_SECONDS)
        agent.speed = 0.0
        if forward or strafe:
            if agent.posture == "standing":
                self._move(agent, forward, strafe)
            elif self.tick - agent.last_refusal > 25:         # said at most every 5 s, not every tick
                agent.last_refusal = self.tick
                self._event(agent, f"you cannot walk while {agent.posture}; stand up first"
                            if agent.posture != "fallen" else "you are on the ground; stand up first")
        else:
            agent.bumping = None

    def _move(self, agent: Agent, forward: float, strafe: float) -> None:
        """Walk ``agent`` by ``forward`` and ``strafe`` (each -1 to 1) for one tick, slower
        when it is hungry or exhausted (``body.pace``), in pain or its legs are overheated. The whole way of the step is
        checked, not only where it ends (``_path_blocked``: a step longer than the body is
        wide would pass a thin wall). Blocked, it slides along whatever is in the way (the
        longer of the two axis moves that is free); walking into something at more than
        0.2 m/s while barely moving is a bump (``_bump``), once per thing until it walks
        free."""
        v_forward = forward * (agent.walk_speed if forward >= 0 else agent.back_speed)
        v_strafe = strafe * agent.strafe_speed
        scale = 1.0
        if agent.needs is not None:
            scale *= pace(agent.needs)               # hungry slower, exhausted half (world/body.py)
            if agent.needs.pain > 0.6:
                scale *= 0.6
        scale *= sensing.speed_scale(agent)          # API 3: an overheated leg is derated
        h = agent.heading
        dx = (math.cos(h) * v_forward - math.sin(h) * v_strafe) * scale * TICK_SECONDS
        dy = (math.sin(h) * v_forward + math.cos(h) * v_strafe) * scale * TICK_SECONDS
        intended = math.hypot(dx, dy)
        if intended <= 0:
            return
        x0, y0 = agent.x, agent.y
        hit = self._path_blocked(x0, y0, dx, dy, agent.radius, agent.id)
        if hit is None:
            agent.x, agent.y = x0 + dx, y0 + dy
        else:
            best = None
            for sx, sy in ((dx, 0.0), (0.0, dy)):
                if (sx or sy) and self._path_blocked(x0, y0, sx, sy, agent.radius, agent.id) is None:
                    if best is None or abs(sx) + abs(sy) > abs(best[0]) + abs(best[1]):
                        best = (sx, sy)
            if best is not None:
                agent.x, agent.y = x0 + best[0], y0 + best[1]
        moved = math.hypot(agent.x - x0, agent.y - y0)
        agent.speed = moved / TICK_SECONDS
        if agent.holding and moved > 0 and agent.spec is not None and agent.spec.slips:
            self.skills.carried(agent, moved)             # API 3: what it carries may slip
        attempted = intended / TICK_SECONDS
        if hit is not None and moved < 0.5 * intended and attempted > 0.2:
            agent.contacts.append(hit)
            if agent.bumping != hit:
                agent.bumping = hit
                self._bump(agent, hit, attempted)
        else:
            agent.bumping = None

    def _path_blocked(self, x: float, y: float, dx: float, dy: float, radius: float,
                      ignore: Optional[str]) -> Optional[str]:
        """What a body of ``radius`` at (x, y) meets moving by (dx, dy), checked every half
        radius along the way and at its end (``_body_blocked``), or None. A body already
        touching something where it stands is checked where the step ends only, so it can
        always step free."""
        if self._body_blocked(x, y, radius, ignore) is not None:
            return self._body_blocked(x + dx, y + dy, radius, ignore)
        steps = max(1, math.ceil(math.hypot(dx, dy) / max(radius * 0.5, 1e-3)))
        for i in range(1, steps + 1):
            hit = self._body_blocked(x + dx * i / steps, y + dy * i / steps, radius, ignore)
            if hit is not None:
                return hit
        return None

    def _what(self, observer: Agent, tag: str) -> str:
        if tag in self.agents:
            other = self.agents[tag]
            return other.name if tag in observer.known else "someone"
        kind = self._tag_kind.get(tag, "wall")
        return f"the {kind}"

    def _bump(self, agent: Agent, tag: str, speed: float) -> None:
        """``agent`` walked into ``tag`` at ``speed``: it feels it (its contact force, or a
        small hurt), the noise is made, a body bumped into is told, and a being that hits it
        fast enough may fall, dropping what it holds (tired, more easily: ``body.stumbling``)."""
        what = self._what(agent, tag)
        self._event(agent, f"you bumped into {what}")
        self._noises.append(Noise("bump", agent.x, agent.y, 0.3, agent.id))
        felt = sensing.bump(self, agent, tag, speed)    # API 3: contact force, or None
        if agent.needs is not None:
            agent.needs.hurt(felt if felt is not None else 0.05 + 0.15 * min(speed / WALK_SPEED, 1.0))
        if tag in self.agents:
            other = self.agents[tag]
            other.events.append(f"{self._what(other, agent.id)} bumped into you")
        fall_speed, fall_chance = stumbling(agent.needs, agent.fall_speed, agent.fall_chance)   # tired: more
        if speed >= fall_speed and agent.kind == "being" and self.rng.random() < fall_chance:
            agent.posture = "fallen"
            agent.seat = None
            agent._seat_z = 0.0
            agent.skill, agent.queued = None, None
            self._event(agent, "you fell down")
            sensing.fell(self, agent)
            self._noises.append(Noise("thud", agent.x, agent.y, 0.6, ""))
            if agent.needs is not None:
                agent.needs.hurt(0.35)
            for side, held in enumerate(dict.fromkeys([agent.holding, agent.left])):
                if held and held in self.things:
                    thing = self.things[held]
                    self._place_on_floor(thing, *agent.hand(side)[:2])
                    self._event(agent, f"you dropped the {thing.kind}")
            agent.holding = agent.left = None

    # -------------------------------------------------------------- resolution --
    def resolve(self, agent: Agent, target: Optional[str]):
        """(kind, object) for an id: thing, furniture, door, window, mirror, light, agent, self."""
        if target is None:
            return None, None
        if target == "self" or target.startswith("self:") or target in (agent.id, agent.name):
            return "self", agent
        if target in self.things:
            thing = self.things[target]
            if self.shut_away(thing):
                return None, None                   # shut away: not there for a hand
            return "thing", thing
        if target in self.furniture:
            return "furniture", self.furniture[target]
        if target in self.doors:
            return "door", self.doors[target]
        if target in self.windows:
            return "window", self.windows[target]
        if target in self.mirrors:
            return "mirror", self.mirrors[target]
        if target in self.lights:
            return "light", self.lights[target]
        if target in self.agents and self.agents[target].present:
            return "agent", self.agents[target]
        if target in self.names and self.agents[self.names[target]].present:
            return "agent", self.agents[self.names[target]]
        return None, None

    def shut_away(self, thing: Thing) -> bool:
        """Whether a thing is inside something shut: a box with its lid closed, or a piece
        of furniture with its door closed (the fridge)."""
        if thing.on in self.things:
            return not self.things[thing.on].open
        furn = self.furniture.get(thing.on) if thing.on else None
        return furn is not None and furn.opens and not furn.open

    def thing_position(self, thing: Thing) -> Tuple[float, float, float]:
        """Where a thing is now: in a hand (the holder's hand), in a container (just above
        where the container is), else where it lies."""
        if thing.held_by and thing.held_by in self.agents:
            holder = self.agents[thing.held_by]
            return holder.hand(1 if holder.left == thing.id and holder.holding != thing.id else 0)
        if thing.on in self.things:
            return self.thing_position(self.things[thing.on])[:2] + (self.things[thing.on].z + 0.03,)
        return (thing.x, thing.y, thing.z)

    def reach(self, agent: Agent, kind: str, obj) -> Tuple[float, float]:
        """(distance from the body's centre, angle from straight ahead) to an object."""
        if kind == "thing":
            x, y, _ = self.thing_position(obj)
            distance = max(0.0, math.hypot(x - agent.x, y - agent.y) - obj.size / 2.0)
        elif kind == "furniture":
            distance = min(point_rect_distance(agent.x, agent.y, b[0], b[1], b[2], b[3]) for b in obj.boxes)
            x0, x1 = min(b[0] for b in obj.boxes), max(b[2] for b in obj.boxes)
            y0, y1 = min(b[1] for b in obj.boxes), max(b[3] for b in obj.boxes)
            x = min(max(agent.x, x0), x1)
            y = min(max(agent.y, y0), y1)
        elif kind in ("door", "window", "mirror"):
            distance = point_segment_distance(agent.x, agent.y, obj.a[0], obj.a[1], obj.b[0], obj.b[1])
            x, y = 0.5 * (obj.a[0] + obj.b[0]), 0.5 * (obj.a[1] + obj.b[1])
        elif kind == "agent":
            distance = max(0.0, math.hypot(obj.x - agent.x, obj.y - agent.y) - obj.radius)
            x, y = obj.x, obj.y
        elif kind == "light":                         # a room's lamp: its switch on the wall
            x, y = obj.switch
            distance = math.hypot(x - agent.x, y - agent.y)
        else:
            return 0.0, 0.0
        if distance < 1e-6:
            return distance, 0.0
        angle = abs(wrap(math.atan2(y - agent.y, x - agent.x) - agent.heading))
        return distance, angle

    def _within_reach(self, agent: Agent, kind: str, obj) -> bool:
        if kind == "thing" and obj.held_by == agent.id:
            return True
        distance, angle = self.reach(agent, kind, obj)
        return distance <= agent.reach and angle <= agent.reach_angle

    def _nearest(self, agent: Agent, test) -> Optional[str]:
        """The id of the nearest thing, piece of furniture or door within reach and no more
        than 60° off where it faces that ``test(kind, obj)`` accepts (things first, which it
        does not hold); None when there is none. What a verb without a target acts on."""
        best, best_d = None, None
        for thing in self.things.values():
            if thing.held_by == agent.id or not test("thing", thing):
                continue
            kind, _ = self.resolve(agent, thing.id)
            if kind is None or not self._within_reach(agent, "thing", thing):
                continue
            d, angle = self.reach(agent, "thing", thing)
            if angle > math.radians(60):
                continue
            if best_d is None or d < best_d:
                best, best_d = thing.id, d
        for group, kind in ((self.furniture, "furniture"), (self.doors, "door")):
            for obj in group.values():
                if not test(kind, obj) or not self._within_reach(agent, kind, obj):
                    continue
                d, angle = self.reach(agent, kind, obj)
                if angle > math.radians(60):
                    continue
                if best_d is None or d < best_d:
                    best, best_d = obj.id, d
        return best

    # ------------------------------------------------------------------- verbs --
    def _verb(self, agent: Agent, verb: str, target: Optional[str]) -> None:
        """Do ``verb`` on ``target`` now (``_do_<verb>``; a verb with no handler does
        nothing), log it with its first event, and let the people who see a thing put, picked
        up, dropped or given know where it went."""
        handler = getattr(self, f"_do_{verb}", None)
        before = len(agent.events)
        moved = agent.holding if verb in ("put", "drop") else target if verb == "grab" else None
        had = (agent.holding, agent.left)
        if handler is not None:
            handler(agent, target)
        result = agent.events[before] if len(agent.events) > before else ""
        self.log.append((self.tick, agent.id, verb, target, result))
        if verb == "grab" and agent.holding:
            moved = agent.left if agent.left is not None and agent.left != had[1] else agent.holding
        if moved and result.startswith(("you put", "you picked", "you dropped", "you gave")):
            for person in self.people.values():
                person.witness(agent, moved)            # people who see it done know where it went

    def _refuse_reach(self, agent: Agent, kind: str, obj) -> bool:
        if kind is None:
            self._event(agent, "you reach for nothing")
            return True
        if not self._within_reach(agent, kind, obj):
            self._event(agent, "it is too far to reach")
            return True
        if kind == "thing" and agent.spec is not None and agent.spec.reach_high is not None \
                and obj.held_by != agent.id and self.thing_position(obj)[2] > agent.spec.reach_high:
            self._event(agent, "it is too high to reach")
            return True
        return False

    # ------------------------------------------------- API 3: hands, load, skills --
    def _free_hand(self, agent: Agent) -> bool:
        if agent.holding is None:
            return True
        return agent.spec is not None and agent.spec.hands > 1 and agent.left is None

    @staticmethod
    def _hands_full(agent: Agent) -> str:
        return "your hands are full" if agent.spec is not None and agent.spec.hands > 1 else "your hand is full"

    def mass_of(self, thing: Thing) -> float:
        """What a thing weighs with what is in it, kg (``world/bodies/objects.json``)."""
        mass = thing.mass if thing.mass is not None else object_info(thing.kind, thing.size)[0]
        for other in self.things.values():
            if other.on == thing.id and other.id != thing.id:
                mass += self.mass_of(other)
        return mass

    def carrying(self, agent: Agent) -> float:
        """Kilograms in its hands."""
        return sum(self.mass_of(self.things[held]) for held in dict.fromkeys([agent.holding, agent.left])
                   if held is not None and held in self.things)

    def _carry_refusal(self, agent: Agent, thing: Thing) -> Optional[str]:
        """Why this body cannot take this thing as well as what it holds (None: it can)."""
        spec = agent.spec
        if spec is None:
            return None
        mass = self.mass_of(thing)
        if mass > spec.lift_limit:
            return f"the {thing.kind} is too heavy to lift"
        if self.carrying(agent) + mass > spec.carry_limit:
            return f"the {thing.kind} is too heavy to carry with what you hold"
        if mass > spec.hand_payload:
            if spec.hands < 2:
                return f"the {thing.kind} is too heavy to lift"
            if agent.holding is not None:
                return f"the {thing.kind} needs both hands"
        return None

    def _grasp_holds(self, agent: Agent, thing: Thing) -> bool:
        """Whether a grasp holds (``BodySpec.grasp_chance``); a slip is felt and said."""
        spec = agent.spec
        if spec is None or spec.certain:
            return True
        chance = spec.grasp_chance(thing.kind, thing.size, self.mass_of(thing),
                                   other_hand_busy=agent.holding is not None)
        if chance >= 1.0 or self.rng.random() < chance:
            return True
        self._event(agent, f"the {thing.kind} slipped from your fingers")
        return False

    def _sticks(self, agent: Agent, what: str) -> bool:
        spec = agent.spec
        if spec is None:
            return False
        chance = spec.stick_chance(what)
        return chance > 0.0 and self.rng.random() < chance

    def _settle_hands(self, agent: Agent) -> None:
        """After a verb: a hand whose thing was put down, given or eaten is empty, and
        the main hand is the one that holds something, if one does."""
        if agent.left is not None:
            thing = self.things.get(agent.left)
            if thing is None or thing.held_by != agent.id:
                agent.left = None
        if agent.holding is None and agent.left is not None:
            agent.holding, agent.left = agent.left, None

    def _run_verb(self, agent: Agent, verb: str, target: Optional[str], item: Optional[str] = None) -> None:
        """Do a verb now (a skill's last tick): ``item`` chooses which held thing."""
        if item is not None and agent.left == item and agent.holding != item:
            agent.holding, agent.left = agent.left, agent.holding
        self._verb(agent, verb, target)
        self._settle_hands(agent)

    _REACHED = frozenset({"grab", "put", "open", "close", "eat", "drink", "sit", "lie", "touch"})

    def _precheck(self, agent: Agent, verb: str, target: Optional[str], item: Optional[str]) -> bool:
        """Before a timed skill starts, what the body can already tell is refused at once,
        with the event the skill would have ended in (out of reach, hands full, too heavy,
        nothing in hand). What it only finds out by trying comes at the end."""
        refusal = self._body_refusal(agent, verb)
        if refusal is not None:
            pass
        elif verb in ("put", "drop") and not agent.holding:
            refusal = "you are not holding anything"
        elif verb == "grab" and not self._free_hand(agent):
            refusal = self._hands_full(agent)
        elif verb in self._REACHED and target is not None and target != "floor":
            kind, obj = self.resolve(agent, target)
            if kind is None:
                refusal = "you reach for nothing"
            elif kind != "self":
                if not (kind == "thing" and obj.held_by == agent.id):
                    before = len(agent.events)
                    if self._refuse_reach(agent, kind, obj):
                        refusal = agent.events.pop(before)
                if refusal is None and verb == "grab" and kind == "thing" and obj.held_by is None and obj.movable:
                    refusal = self._carry_refusal(agent, obj)
        if refusal is None:
            return True
        self._event(agent, refusal)
        self.log.append((self.tick, agent.id, verb, target, refusal))
        return False

    @staticmethod
    def _body_refusal(agent: Agent, verb: str) -> Optional[str]:
        """What a robot body's state refuses (API 3, ``world/sensing.py``): a body with a
        battery charges and does not eat; overheated arms neither grasp nor put down."""
        if verb == "eat" and sensing.charges(agent):
            return "you don't eat: you charge"
        if verb in ("grab", "put") and sensing.overheated(agent, "arms"):
            return "your arms are overheated: let them cool down"
        return None

    def noise(self, kind: str, x: float, y: float, loudness: float, source: str = "") -> None:
        """A sound in the world this tick (heard by whoever is in earshot when sound travels)."""
        self._noises.append(Noise(kind, x, y, loudness, source))

    def _do_grab(self, agent: Agent, target: Optional[str]) -> None:
        """``grab`` ``target`` (default: the nearest thing within reach it can pick up):
        refused when its body is busy or its hands are full, for what cannot be lifted
        (furniture, a door, a body, a fixed thing, something too heavy), what is out of reach
        or held by someone else; a grasp may slip. A thing too heavy for one hand is held in
        both."""
        refusal = self._body_refusal(agent, "grab")
        if refusal is not None:
            self._event(agent, refusal)
            return
        if not self._free_hand(agent):
            self._event(agent, self._hands_full(agent))
            return
        if target is None:
            target = self._nearest(agent, lambda k, o: k == "thing" and o.movable and o.held_by is None)
            if target is None:
                self._event(agent, "there is nothing here to pick up")
                return
        kind, obj = self.resolve(agent, target)
        if kind in ("furniture", "door", "window", "mirror", "light"):     # a ceiling lamp too
            self._event(agent, f"you cannot lift the {getattr(obj, 'kind', kind)}")
            return
        if kind == "agent" or kind == "self":
            self._event(agent, "you cannot pick that up")
            return
        if self._refuse_reach(agent, kind, obj):
            return
        if obj.held_by and obj.held_by != agent.id:
            self._event(agent, f"{self._what(agent, obj.held_by)} is holding the {obj.kind}")
            return
        if not obj.movable:
            self._event(agent, f"you cannot lift the {obj.kind}")
            return
        refusal = self._carry_refusal(agent, obj)
        if refusal is not None:
            self._event(agent, refusal)
            return
        if not self._grasp_holds(agent, obj):
            return
        was_on = obj.on
        obj.held_by, obj.on = agent.id, None
        self.pastimes.picked(obj, was_on)                 # carrots off the patch: a harvest (world/pastimes.py)
        if agent.holding is None:
            agent.holding = obj.id
            if agent.spec is not None and agent.spec.hands > 1 and self.mass_of(obj) > agent.spec.hand_payload:
                agent.left = obj.id                     # held in both hands
        else:
            agent.left = obj.id
        self._event(agent, f"you picked up the {obj.kind}")

    def _place_on_floor(self, thing: Thing, x: float, y: float) -> None:
        if self.blockers.collides(x, y, 0.05) is not None:
            x, y = self.free_spot(x, y, radius=0.08)
        thing.x, thing.y, thing.z = x, y, 0.0
        thing.on, thing.held_by = "floor", None

    def _do_drop(self, agent: Agent, target: Optional[str]) -> None:
        if not agent.holding:
            self._event(agent, "you are not holding anything")
            return
        thing = self.things[agent.holding]
        hx, hy, _ = agent.hand()
        if self.blockers.crossings((agent.x, agent.y), (hx, hy)):
            hx, hy = agent.x, agent.y
        self._place_on_floor(thing, hx, hy)
        agent.holding = None
        self._event(agent, f"you dropped the {thing.kind}")
        self._noises.append(Noise("thud", hx, hy, 0.35 if thing.kind != "ball" else 0.45, ""))

    def put_on(self, thing: Thing, furn: Furniture, near: Tuple[float, float]) -> None:
        """Lay a thing on a surface, at the spot of the top nearest to ``near``."""
        box = max(furn.boxes, key=lambda b: (b[4] == (furn.surface or b[4]), (b[2] - b[0]) * (b[3] - b[1])))
        x0, y0, x1, y1, top = box
        mx = min(0.12, (x1 - x0) / 2.0)
        my = min(0.12, (y1 - y0) / 2.0)
        thing.x = min(max(near[0], x0 + mx), x1 - mx)
        thing.y = min(max(near[1], y0 + my), y1 - my)
        thing.z = furn.inside if furn.opens else (furn.surface if furn.surface is not None else top)
        thing.on, thing.held_by = furn.id, None

    def put_in(self, thing: Thing, container: Thing) -> None:
        """Put ``thing`` in ``container``, where the container is."""
        x, y, z = self.thing_position(container)
        thing.x, thing.y, thing.z = x, y, z + 0.03
        thing.on, thing.held_by = container.id, None

    def _do_put(self, agent: Agent, target: Optional[str]) -> None:
        """``put`` what it holds on or in ``target`` (no target, or the floor: a drop): into a
        person's hands (given), into an open container, onto furniture with a surface (a cup
        under the tap fills), or into the open fridge. Refused for what is out of reach,
        closed, held by someone else, or nothing to put things on."""
        refusal = self._body_refusal(agent, "put")
        if refusal is not None:
            self._event(agent, refusal)
            return
        if not agent.holding:
            self._event(agent, "you are not holding anything")
            return
        if target is None or target == "floor":
            self._do_drop(agent, None)
            return
        thing = self.things[agent.holding]
        kind, obj = self.resolve(agent, target)
        if kind == "self" or (kind == "thing" and obj.id == thing.id):
            self._event(agent, "you are already holding it")
            return
        if self._refuse_reach(agent, kind, obj):
            return
        if kind == "agent":
            if obj.holding or obj.asleep:
                self._event(agent, f"{self._what(agent, obj.id)} cannot take it")
                return
            thing.held_by, thing.on = obj.id, None
            obj.holding, agent.holding = thing.id, None
            self._event(agent, f"you gave the {thing.kind} to {self._what(agent, obj.id)}")
            obj.events.append(f"{self._what(obj, agent.id)} gave you the {thing.kind}")
            return
        if kind == "thing":
            if not obj.container:
                self._event(agent, f"you cannot put things in the {obj.kind}")
                return
            if not obj.open:
                self._event(agent, f"the {obj.kind} is closed")
                return
            if obj.held_by and obj.held_by != agent.id:
                self._event(agent, f"{self._what(agent, obj.held_by)} is holding the {obj.kind}")
                return
            self.put_in(thing, obj)
            agent.holding = None
            self._event(agent, f"you put the {thing.kind} in the {obj.kind}")
            return
        if kind == "furniture" and obj.opens:            # in the fridge, when it is open
            if not obj.open:
                self._event(agent, f"the {obj.kind} is closed")
                return
            self.put_on(thing, obj, (agent.x, agent.y))
            agent.holding = None
            self._event(agent, f"you put the {thing.kind} in the {obj.kind}")
            return
        if kind == "furniture" and obj.surface is not None:
            self.put_on(thing, obj, (agent.x, agent.y))
            agent.holding = None
            if obj.drink and thing.kind == "cup":
                thing.full = True
                self._event(agent, f"you put the cup in the {obj.kind} and it filled with water")
                self._noises.append(Noise("water", thing.x, thing.y, 0.3, ""))
            else:
                self._event(agent, f"you put the {thing.kind} on the {obj.kind}")
            return
        name = getattr(obj, "kind", kind)
        self._event(agent, f"you cannot put things on the {name}")

    def _do_open(self, agent: Agent, target: Optional[str]) -> None:
        self._open_close(agent, target, True)

    def _do_close(self, agent: Agent, target: Optional[str]) -> None:
        self._open_close(agent, target, False)

    def _open_close(self, agent: Agent, target: Optional[str], opening: bool) -> None:
        """``open`` or ``close`` ``target`` (default: the nearest door, lid or fridge within
        reach): a fridge's door, a door (not a locked one opened, nor one closed on someone in
        its way), its computer, or a box's lid; each may stick, and each makes its noise.
        Opening a lid during a game of hide-and-find is a search there. Opening the tablet is
        touching it (``video_call.Calls.touched``)."""
        word = "open" if opening else "close"
        if target is None:
            target = self._nearest(agent, lambda k, o: k == "door" or (k == "thing" and o.lid)
                                   or (k == "furniture" and o.opens))
            if target is None:
                self._event(agent, f"there is nothing here to {word}")
                return
        kind, obj = self.resolve(agent, target)
        if opening and kind == "thing" and obj.kind == "tablet" and self.activities is not None:
            if not self._refuse_reach(agent, kind, obj):
                self.activities.calls.touched(agent)   # opened, as touched: it rings (world/video_call.py)
            return
        if kind == "furniture" and obj.opens:            # the fridge: its door, like a box's lid
            if self._refuse_reach(agent, kind, obj):
                return
            if obj.open == opening:
                self._event(agent, f"the {obj.kind} is already {'open' if opening else 'closed'}")
                return
            if self._sticks(agent, "door"):
                self._event(agent, f"the {obj.kind} door is stuck")
                return
            obj.open = opening
            self._event(agent, f"you {'opened' if opening else 'closed'} the {obj.kind}")
            self._noises.append(Noise("door", *obj.center, 0.3, ""))
            if opening:
                self.pastimes.opened(agent, obj)        # what it found there
            return
        if kind == "door":
            if self._refuse_reach(agent, kind, obj):
                return
            if obj.open == opening:
                self._event(agent, f"the door is already {'open' if opening else 'closed'}")
                return
            if opening and obj.locked:
                self._event(agent, "the door is locked")
                self._noises.append(Noise("rattle", *self._mid(obj), 0.3, ""))
                return
            if self._sticks(agent, "door"):
                self._event(agent, "the door is stuck")
                self._noises.append(Noise("rattle", *self._mid(obj), 0.3, ""))
                return
            if not opening:
                for other in self.agents.values():
                    if other.present and point_segment_distance(other.x, other.y, *obj.a, *obj.b) < other.radius:
                        self._event(agent, "something is in the way of the door")
                        return
            self._set_door(obj, opening)
            self._event(agent, f"you {'opened' if opening else 'closed'} the door")
            self._noises.append(Noise("door", *self._mid(obj), 0.5, ""))
            return
        if kind == "thing" and self.activities is not None and self.activities.is_computer(obj):
            self.activities.computer_open(agent, obj, opening)     # its computer (docs/computer.md)
            return
        if kind == "thing" and obj.lid:
            if self._refuse_reach(agent, kind, obj):
                return
            if obj.open == opening:
                self._event(agent, f"the {obj.kind} is already {'open' if opening else 'closed'}")
                return
            if self._sticks(agent, "lid"):
                self._event(agent, f"the {obj.kind} is stuck")
                return
            obj.open = opening
            self._event(agent, f"you {'opened' if opening else 'closed'} the {obj.kind}")
            if opening and self.activities is not None:
                self.activities.opened(agent, obj)
            if opening:
                self.pastimes.opened(agent, obj)
            self._noises.append(Noise("lid", obj.x, obj.y, 0.15, ""))
            return
        if kind is None:
            self._event(agent, "you reach for nothing")
            return
        self._event(agent, f"you cannot {word} that")

    @staticmethod
    def _mid(obj) -> Tuple[float, float]:
        return 0.5 * (obj.a[0] + obj.b[0]), 0.5 * (obj.a[1] + obj.b[1])

    def _do_eat(self, agent: Agent, target: Optional[str]) -> None:
        """``eat`` ``target`` (default: what it holds, else the nearest food within reach):
        the food is gone and its energy taken, unless it is full (energy 0.97 or more)."""
        refusal = self._body_refusal(agent, "eat")
        if refusal is not None:
            self._event(agent, refusal)
            return
        if target is None:
            target = agent.holding or self._nearest(agent, lambda k, o: k == "thing" and o.food > 0)
            if target is None:
                self._event(agent, "there is nothing here to eat")
                return
        kind, obj = self.resolve(agent, target)
        if kind != "thing":
            self._event(agent, "you cannot eat that" if kind else "you reach for nothing")
            return
        if self._refuse_reach(agent, kind, obj):
            return
        if obj.food <= 0:
            self._event(agent, f"you cannot eat the {obj.kind}")
            return
        if obj.held_by and obj.held_by != agent.id:
            self._event(agent, f"{self._what(agent, obj.held_by)} is holding the {obj.kind}")
            return
        if agent.needs is not None and agent.needs.energy >= 0.97:
            self._event(agent, "you are full")
            return
        if agent.holding == obj.id:
            agent.holding = None
        del self.things[obj.id]
        if agent.needs is not None:
            agent.needs.energy = min(1.0, agent.needs.energy + obj.food)
        self._event(agent, f"you ate the {obj.kind}")
        self._noises.append(Noise("crunch", agent.x, agent.y, 0.2, ""))

    def _do_drink(self, agent: Agent, target: Optional[str]) -> None:
        """``drink`` from ``target`` (default: a cup it holds, else the nearest tap or cup
        within reach): water from the tap, or a full cup emptied; a little energy either way."""
        if target is None:
            if agent.holding and self.things[agent.holding].kind == "cup":
                target = agent.holding
            else:
                target = self._nearest(agent, lambda k, o: (k == "furniture" and o.drink)
                                       or (k == "thing" and o.kind == "cup"))
            if target is None:
                self._event(agent, "there is nothing here to drink")
                return
        kind, obj = self.resolve(agent, target)
        if kind is None:
            self._event(agent, "you reach for nothing")
            return
        if self._refuse_reach(agent, kind, obj):
            return
        if kind == "furniture" and obj.drink:
            self._event(agent, "you drank water from the tap")
        elif kind == "thing" and obj.kind == "cup":
            if not obj.full:
                self._event(agent, "the cup is empty")
                return
            obj.full = False
            self._event(agent, "you drank the water")
        else:
            self._event(agent, "there is nothing to drink there")
            return
        if agent.needs is not None:
            agent.needs.energy = min(1.0, agent.needs.energy + 0.02)
        self._noises.append(Noise("water", agent.x, agent.y, 0.2, ""))

    def _seat_on(self, agent: Agent, furn: Furniture, spot, posture: str) -> None:
        x, y, z, heading = spot
        agent.x, agent.y, agent.heading = x, y, heading
        agent._seat_z = z
        agent.seat = furn.id
        agent.posture = posture

    def _do_sit(self, agent: Agent, target: Optional[str]) -> None:
        self._rest_on(agent, target, "sitting")

    def _do_lie(self, agent: Agent, target: Optional[str]) -> None:
        self._rest_on(agent, target, "lying")

    def _rest_on(self, agent: Agent, target: Optional[str], posture: str) -> None:
        """Sit or lie (``posture``) on ``target``, or on the floor when there is none. Sitting
        needs a seat or a bed, lying a bed; a sofa seats more than one (its free places in
        turn), and lying needs it to oneself."""
        verb = "sat down" if posture == "sitting" else "lay down"
        if agent.posture == posture and (target is None or target == agent.seat):
            self._event(agent, f"you are already {posture}")
            return
        if target is None or target == "floor":
            if agent.seat is not None:
                self._stand_up(agent)
            agent.posture, agent.seat, agent._seat_z = posture, None, 0.0
            self._event(agent, f"you {verb} on the floor")
            return
        kind, obj = self.resolve(agent, target)
        if kind != "furniture" or (posture == "sitting" and obj.seat is None and obj.bed is None) \
                or (posture == "lying" and obj.bed is None):
            name = getattr(obj, "kind", "that") if kind else "that"
            self._event(agent, f"you cannot {'sit' if posture == 'sitting' else 'lie'} on the {name}"
                        if kind else "you reach for nothing")
            return
        if self._refuse_reach(agent, kind, obj):
            return
        spot = obj.seat if posture == "sitting" and obj.seat else obj.bed
        if posture == "sitting" and obj.seat is None:
            spot = obj.bed
        there = [other for other in self.agents.values()
                 if other is not agent and other.present and other.seat == obj.id]
        if there:
            # API 2: a sofa seats more than one (``Furniture.seats``): the first free place,
            # its main seat first. Lying down still needs it to oneself.
            spots = [spot] + list(obj.seats) if posture == "sitting" else []
            free = [s for s in spots if all(o.posture == "sitting" and math.hypot(o.x - s[0], o.y - s[1]) > 0.3
                                            for o in there)]
            if not free:
                self._event(agent, f"{self._what(agent, there[0].id)} is already there")
                return
            spot = free[0]
        self._seat_on(agent, obj, spot, posture)
        self._event(agent, f"you {verb} {'at' if obj.kind == 'desk' else 'on'} the {obj.kind}")

    def _stand_up(self, agent: Agent) -> None:
        if agent.seat is not None:
            furn = self.furniture[agent.seat]
            ax, ay = furn.approach or (agent.x, agent.y)
            agent.x, agent.y = self.free_spot(ax, ay, agent.id, radius=agent.radius)
        agent.seat, agent._seat_z, agent.posture = None, 0.0, "standing"

    def _do_stand(self, agent: Agent, target: Optional[str]) -> None:
        if agent.posture == "standing":
            self._event(agent, "you are already standing")
            return
        self._stand_up(agent)
        self._event(agent, "you stood up")

    def _do_sleep(self, agent: Agent, target: Optional[str]) -> None:
        if agent.posture == "standing":
            self._event(agent, "you cannot sleep standing up")
            return
        if agent.needs is not None and agent.needs.rest >= 0.95:
            self._event(agent, "you are not sleepy")
            return
        self._fall_asleep(agent, "you fell asleep")

    def _fall_asleep(self, agent: Agent, text: str) -> None:
        """It falls asleep (or a robot body shuts down): what it was doing stops, and so does
        its walking (a sleeper's action is not applied, so a speed left as it was would walk on:
        footsteps, a walker's draw, never still at a charger)."""
        agent.skill, agent.queued = None, None
        agent.speed, agent.bumping = 0.0, None
        agent.asleep = True
        agent.gesture = ""
        agent.gaze_yaw = agent.gaze_pitch = 0.0
        self._event(agent, text)

    def _wake(self, agent: Agent, text: str) -> None:
        if agent.asleep:
            agent.asleep = False
            self._event(agent, text)

    def _do_wake(self, agent: Agent, target: Optional[str]) -> None:
        self._event(agent, "you are already awake")

    def _gesture(self, agent: Agent, name: str, target: Optional[str]) -> None:
        agent.gesture, agent.gesture_target = name, target
        agent.gesture_until = self.tick + GESTURE_TICKS

    def _do_point(self, agent: Agent, target: Optional[str]) -> None:
        kind, obj = self.resolve(agent, target)
        if kind is None:
            self._gesture(agent, "point", None)
            self._event(agent, "you pointed")
            return
        self._gesture(agent, "point", target)
        what = "yourself" if kind == "self" else (
            self._what(agent, obj.id) if kind == "agent" else f"the {getattr(obj, 'kind', kind)}")
        self._event(agent, f"you pointed at {what}")

    # API 2: the activities' verbs (world/activities.py).
    def _do_watch(self, agent: Agent, target: Optional[str]) -> None:
        self._activity("watch", agent, target)

    def _do_read(self, agent: Agent, target: Optional[str]) -> None:
        self._activity("read", agent, target)

    def _do_play(self, agent: Agent, target: Optional[str]) -> None:
        if self.pastimes.play(agent, target):        # an instrument (world/pastimes.py)
            return
        self._activity("play", agent, target)

    def _do_listen(self, agent: Agent, target: Optional[str]) -> None:
        self._activity("listen", agent, target)

    def _do_cook(self, agent: Agent, target: Optional[str]) -> None:
        self._activity("cook", agent, target)

    def _activity(self, verb: str, agent: Agent, target: Optional[str]) -> None:
        if self.activities is None:
            self._event(agent, f"there is nothing to {verb} here")
            return
        getattr(self.activities, verb)(agent, target)

    def _do_wave(self, agent: Agent, target: Optional[str]) -> None:
        self._gesture(agent, "wave", target)
        self._event(agent, "you waved")

    def _do_touch(self, agent: Agent, target: Optional[str]) -> None:
        """``touch`` ``target``: its own face (or a part of it, ``self:<place>``) feels the
        marks there; another body is touched (and woken, and its person told); an activity's
        thing does what touching it does (the television, the radio, the stove); a room's lamp
        at its switch, or a lamp thing, is switched; a lit fire burns; anything else is just
        touched."""
        if target is None:
            self._event(agent, "you touched nothing")
            return
        kind, obj = self.resolve(agent, target)
        if kind == "self":
            place = target.split(":", 1)[1] if target.startswith("self:") else ""
            places = (place,) if place else FACE_PLACES
            felt = [m.describe() for m in agent.marks if m.place in places]
            agent.felt = felt
            where = f"your {place}" if place else "your face"
            self._event(agent, f"you touched {where}")
            if felt:
                for text in felt:
                    self._event(agent, f"you feel something: {text}")
            agent.contacts.append(agent.id)
            sensing.touched(self, agent, agent.id, "face")
            return
        if kind is None:
            self._event(agent, "you reach for nothing")
            return
        if self._refuse_reach(agent, kind, obj):
            return
        agent.contacts.append(obj.id)
        sensing.touched(self, agent, obj.id)
        if kind == "agent":
            sensing.touched(self, obj, agent.id, "arm", 5.0)
            self._event(agent, f"you touched {self._what(agent, obj.id)}")
            obj.events.append(f"{self._what(obj, agent.id)} touched you")
            if obj.asleep:
                self._wake(obj, "you woke up: someone touched you")
            if obj.controller is not None:
                obj.controller.touched_by(agent)
            return
        if self.activities is not None and self.activities.touch(agent, kind, obj):
            return                                   # API 2: the television, the radio, the stove
        if self.pastimes.touch(agent, kind, obj):
            return                                   # an instrument: it sounds
        if kind == "light":                          # a room's lamp, at its switch
            self.set_light(obj.id, not obj.lit)
            self._event(agent, f"the {obj.kind} turned {'on' if obj.lit else 'off'}")
            return
        if kind == "thing" and obj.light > 0:
            obj.lit = not obj.lit
            self._event(agent, f"the {obj.kind} turned {'on' if obj.lit else 'off'}")
            self._noises.append(Noise("click", obj.x, obj.y, 0.1, ""))
            return
        if kind == "furniture" and obj.fire:
            if obj.lit:
                if agent.needs is not None:
                    agent.needs.hurt(0.5)
                self._event(agent, "you burned your hand on the fire")
            else:
                self._event(agent, "the ashes are cold")
            return
        if kind == "mirror":
            self._event(agent, "you touched the mirror: it is cold and smooth")
            return
        self._event(agent, f"you touched the {getattr(obj, 'kind', kind)}")

    # ------------------------------------------------------------------ speech --
    def _say(self, agent: Agent, text: str, source: str = "") -> None:
        """Words said this tick, from its head: every run of white space one space, at most
        500 characters, louder when they end with "!". They travel at the end of the tick
        (``_deliver``); a person's or a being's are given to their voice too (``voices``:
        ``_voice``). A being's go to the one it is on a call with too, if the tablet hears them
        (``video_call.Calls.heard_from``)."""
        text = " ".join(text.split())[:500]
        if not text:
            return
        loudness = 2.0 if text.endswith("!") else 1.0           # a line ending in "!" is called out
        x, y = agent.x, agent.y
        z, loudness = sensing.speech_source(agent, loudness)    # API 3: from its head
        self._speech.append(Speech(agent.id, text, x, y, z, loudness,
                                   source or SOURCE_OF_KIND.get(agent.kind, "world")))
        agent.speaking_until = self.tick + max(2, int(len(text.split()) / 2.5 / TICK_SECONDS))
        self.transcript.append((self.tick, agent.name, text))
        if agent.kind == "being" and self.activities is not None:
            self.activities.calls.heard_from(agent, text, loudness)   # to a caller, near the tablet
        if self.voices is not None and agent.kind in ("person", "being"):
            person = self.people.get(agent.id)
            spec = (self.being_voice if agent.kind == "being"
                    else getattr(getattr(person, "character", None), "voice", None))
            line = self.voices.line(text, spec)
            if line is not None:
                self._voicing.append((line, agent.id, x, y, loudness))

    def say(self, name: str, text: str) -> None:
        """Make someone speak this tick (scenarios, the owner's page): the world's line."""
        self._say(self.agent(name), text, "world")

    def loudness(self, x0: float, y0: float, x1: float, y1: float, source: float) -> float:
        """How loud a sound made at (x0, y0) is at (x1, y1): distance, then every wall."""
        distance = math.hypot(x1 - x0, y1 - y0)
        level = source / (1.0 + distance)
        if level < SOUND_LOUDNESS:
            return level
        for tag in self.blockers.crossings((x0, y0), (x1, y1)):
            level *= ATTENUATION.get(self._tag_kind.get(tag, "wall"), 0.25)
        return level

    def _bearing(self, listener: Agent, x: float, y: float) -> float:
        return wrap(math.atan2(y - listener.y, x - listener.x) - listener.heading - listener.gaze_yaw)

    def _ambient(self) -> None:
        """The sounds of the world itself this tick: footsteps of each body walking, the
        fire's crackle, and rain (louder outdoors) while it rains; a gesture whose time is up
        ends."""
        for agent in self.agents.values():
            if agent.present and agent.speed > 0.3 and agent.posture == "standing":
                self._noises.append(Noise("footsteps", agent.x, agent.y, 0.25 * agent.speed / WALK_SPEED,
                                          agent.id))
            if agent.gesture and self.tick > agent.gesture_until:
                agent.gesture, agent.gesture_target = "", None
        for furn in self.furniture.values():
            if furn.fire and furn.lit:
                cx, cy = furn.center
                self._noises.append(Noise("crackle", cx, cy, 0.25, furn.id))
        if self.raining():
            for agent in self.agents.values():
                if agent.present:
                    outdoors = not self._indoor(agent.x, agent.y)
                    agent.sounds[("rain", "")] = Sound("rain", 0.0, 0.0, 0.6 if outdoors else 0.15)

    def _deliver(self) -> None:
        """Let this tick's sounds and speech travel to every body present: each heard at its
        loudness there (walls attenuate it), a sleeper woken by a loud one and deaf to the
        rest. Words loud enough to understand are heard as a line (a name introduced is
        learned, and a person takes the line in; recognised words with how sure the recogniser
        was), quieter ones as a voice; a body hears its own words through its own ears; words
        for the beings alone (a caller's) reach no one else. Then they are gone."""
        listeners = [a for a in self.agents.values() if a.present]
        for noise in self._noises:
            for listener in listeners:
                if listener.id == noise.source and noise.kind == "footsteps":
                    continue
                level = self.loudness(noise.x, noise.y, listener.x, listener.y, noise.loudness)
                if level < SOUND_LOUDNESS:
                    continue
                if listener.asleep:
                    if level >= WAKE_LOUDNESS:
                        self._wake(listener, f"you woke up: a {noise.kind} woke you")
                    else:
                        continue
                distance = math.hypot(noise.x - listener.x, noise.y - listener.y)
                bearing = self._bearing(listener, noise.x, noise.y) if distance > 1e-6 else 0.0
                sound = Sound(noise.kind, _r(bearing), _r(distance), _r(level))
                key = (noise.kind, noise.source or f"{noise.x:.1f},{noise.y:.1f}")
                listener.sounds[key] = sound
        for speech in self._speech:
            speaker = self.agents.get(speech.speaker)
            for listener in listeners:
                if speech.beings_only and listener.kind != "being":
                    continue                              # a caller's words: the household never hears a call
                if listener.id == speech.speaker:
                    listener.heard.append(sensing.own_voice(listener, speech.text, speech.loudness))
                    continue
                level = self.loudness(speech.x, speech.y, listener.x, listener.y, speech.loudness)
                if level < SOUND_LOUDNESS:
                    continue
                if listener.asleep:
                    if level >= WAKE_LOUDNESS:
                        self._wake(listener, "you woke up: a voice woke you")
                    else:
                        continue
                distance = math.hypot(speech.x - listener.x, speech.y - listener.y)
                bearing = self._bearing(listener, speech.x, speech.y) if distance > 1e-6 else 0.0
                if level >= WORDS_LOUDNESS:
                    if speaker is not None and _introduces(speech.text, speaker.name):
                        listener.known.add(speaker.id)
                    who = speaker.name if speaker is not None and speaker.id in listener.known else ""
                    listener.heard.append(Heard(who, speech.text, _r(bearing), _r(distance), _r(level),
                                                delay=sensing.delay(self, listener, speech.x, speech.y),
                                                source=speech.source, confidence=speech.confidence))
                    if listener.controller is not None and speaker is not None:
                        listener.controller.hear(speaker, speech.text, level)
                else:
                    listener.sounds[("voice", speech.speaker)] = Sound("voice", _r(bearing), _r(distance), _r(level))
        self._noises = []
        self._speech = []

    def _voice(self) -> None:
        """The lines whose sound is ready by now, heard by every being present that is near
        enough, from where the speaker stands now (where they said it, if they have gone): as
        loud as their words would be there (``loudness``: distance and walls), from where
        (``bearing``), and named only for a being that knows them. A being that spoke hears
        its own voice through its own ears (``sensing.own_voice``: at its head, or from its
        microphones), unnamed like any voice it does not know: the sound says nothing of
        whose it is. A sleeper hears only what is loud enough to wake it; a line too quiet is
        not heard. Lines not yet made wait for a later tick: the world never waits for a voice.
        A being's voice goes to the one it is on a call with too (``video_call.Calls.voice_from``)."""
        waiting = []
        for line, speaker_id, x, y, loudness in self._voicing:
            if not line.done():
                waiting.append((line, speaker_id, x, y, loudness))
                continue
            sound = None if line.cancelled() or line.exception() is not None else line.result()
            if not sound:
                continue
            pcm, rate = sound
            speaker = self.agents.get(speaker_id)
            if speaker is not None and speaker.present:
                x, y = speaker.x, speaker.y
            if speaker is not None and speaker.kind == "being" and self.activities is not None:
                self.activities.calls.voice_from(speaker, pcm, rate, loudness)   # to a caller (video_call.py)
            for listener in self.agents.values():
                if not listener.present or listener.kind != "being":
                    continue
                if listener.id == speaker_id:                 # its own voice, through its own ears
                    heard = self.audio.setdefault(listener.name, [])
                    level = sensing.own_voice(listener, "", loudness).loudness
                    heard.append(({"speaker": "", "rate": rate, "loudness": _r(level), "bearing": 0.0,
                                   "distance": 0.0, "voice": True}, pcm))
                    del heard[:-AUDIO_KEEP]
                    continue
                level = self.loudness(x, y, listener.x, listener.y, loudness)
                if level < SOUND_LOUDNESS or (listener.asleep and level < WAKE_LOUDNESS):
                    continue
                distance = math.hypot(x - listener.x, y - listener.y)
                bearing = self._bearing(listener, x, y) if distance > 1e-6 else 0.0
                known = speaker is not None and speaker_id in listener.known
                heard = self.audio.setdefault(listener.name, [])
                heard.append(({"speaker": speaker.name if known else "", "rate": rate, "loudness": _r(level),
                               "bearing": _r(bearing), "distance": _r(distance), "voice": True}, pcm))
                del heard[:-AUDIO_KEEP]
        self._voicing = waiting

    # ------------------------------------------------------------------- needs --
    def _indoor(self, x: float, y: float) -> bool:
        zone = self.place.zone(self.place.zone_at(x, y))
        return zone.indoor if zone else False

    def surroundings(self, x: float, y: float) -> float:
        """How warm it is here, 0 cold .. 1 hot (0.5 comfortable). Indoors the house is
        kept warm; the garden of a world with a date is as warm as the air there then
        (world/seasons.py), and the sun on it warms, rain or snow chills."""
        sun = self.sun()
        if self._indoor(x, y):
            level = 0.42 + 0.08 * sun
        elif self.date is not None:
            level = seasons.warmth_of(self.outdoor_c()) + (0.05 * sun if not self.precipitating() else -0.1)
        else:
            level = 0.18 + 0.32 * sun + (0.05 * sun if not self.raining() else -0.1)
        zone = self.place.zone_at(x, y)
        for furn in self.furniture.values():
            if furn.fire and furn.lit and self.place.zone_at(*furn.center) == zone:
                distance = math.hypot(x - furn.center[0], y - furn.center[1])
                level += 0.35 * max(0.0, 1.0 - distance / 3.0)
        return level

    def air_c(self, x: float, y: float) -> Optional[float]:
        """The air's temperature here when the world knows it (°C): the garden's in a world
        with a date, for a robot's thermal sense (world/sensing.py); None elsewhere, where
        the warmth it feels stands for it."""
        if self.date is None or self._indoor(x, y):
            return None
        return self.outdoor_c()

    def _live(self, agent: Agent) -> None:
        """One tick of a being's needs (``Needs.update``) and what follows from them: its
        battery empty (API 3), it falls asleep when it is exhausted and faints when its health
        fails; asleep, it wakes rested by day, or in pain."""
        needs = agent.needs
        in_bed = agent.seat is not None and self.furniture[agent.seat].kind == "bed"
        needs.update(TICK_SECONDS, asleep=agent.asleep, posture=agent.posture, in_bed=in_bed,
                     speed=agent.speed, surroundings=self.surroundings(agent.x, agent.y))
        if sensing.live(self, agent):               # API 3: its battery is empty, it is off
            return
        if not agent.asleep:
            if needs.rest <= 0.0:
                if agent.posture == "standing":
                    agent.posture = "lying"
                self._fall_asleep(agent, "you were too tired to stay awake and fell asleep")
            elif needs.health < 0.1:
                agent.posture = "fallen"
                agent.seat, agent._seat_z = None, 0.0
                self._fall_asleep(agent, "you fainted")
        else:
            if needs.rest >= 1.0 and self.sun() > 0.3 and needs.health >= 0.1:
                self._wake(agent, "you woke up rested")
            elif needs.pain >= 0.4:
                self._wake(agent, "you woke up in pain")

    # -------------------------------------------------------------- the world --
    def set_fire(self, lit: bool, hearth: str = "hearth") -> None:
        """Light or put out the fire on ``hearth``; nothing in a home without one."""
        if hearth in self.furniture:                     # a home without a hearth has no fire
            self.furniture[hearth].lit = lit

    # ------------------------------------------------------------ the lamps --
    def set_light(self, light_id: str, lit: bool, by: Optional[Agent] = None, quiet: bool = False) -> None:
        """Switch a room's lamp on or off: a click at its switch (``quiet``: none, as when a
        world starts with it already on). ``by``: who switched it (a person on their way; the
        being's own ``touch`` comes here too), logged as their touch of it."""
        light = self.lights[light_id]
        if light.lit == lit:
            return
        light.lit = lit
        if not quiet:
            self._noises.append(Noise("click", light.switch[0], light.switch[1], 0.1, ""))
        if by is not None:
            self.log.append((self.tick, by.id, "touch", light_id,
                             f"the {light.kind} turned {'on' if lit else 'off'}"))

    def light_of(self, room: str) -> Optional[Light]:
        """The room's own lamp, if it has one."""
        return next((light for light in self.lights.values() if light.room == room), None)

    def dark(self, room: str) -> bool:
        """Whether a room is too dark to be in without its lamp: its daylight below
        ``DARK_ROOM`` (the garden is never a room with a lamp)."""
        zone = self.place.zone(room)
        return zone is not None and zone.indoor and zone.daylight * self.sun() < DARK_ROOM

    def awake_in(self, room: str, but: Optional[Agent] = None) -> bool:
        """Whether anyone awake is in a room (anyone but ``but``): a being, a visitor, a person."""
        return any(a.present and not a.asleep and a is not but and self.place.zone_at(a.x, a.y) == room
                   for a in self.agents.values())

    def light_dark_rooms(self) -> List[str]:
        """Every dark room's lamp on, as the house is lit with people at home (the research
        scenarios: what they stage is seen on a winter afternoon as on a summer one)."""
        lit = []
        for light in self.lights.values():
            if not light.lit and self.dark(light.room):
                self.set_light(light.id, True)
                lit.append(light.id)
        return lit

    def restock(self) -> List[str]:
        """Put back any food that was eaten (someone brought more)."""
        made = []
        for spec in self.place.things:
            if (spec.food > 0 or spec.ingredient > 0) and spec.id not in self.things:
                self.things[spec.id] = Thing.from_spec(spec, self._support_z(spec.on))
                made.append(spec.id)
        return made

    def mark(self, name: str, text: str = "red spot", place: str = "forehead", visible: bool = True) -> Mark:
        """Put a mark on someone's skin (no event: a sleeper does not notice)."""
        mark = Mark(text, place, visible)
        self.agent(name).marks.append(mark)
        return mark

    def clear_marks(self, name: str) -> None:
        """Take every mark off ``name``'s skin."""
        self.agent(name).marks.clear()

    def cover_mirror(self, covered: bool = True, mirror: str = "mirror") -> None:
        """Cover or uncover ``mirror`` (covered, it reflects nothing)."""
        self.mirrors[mirror].covered = covered

    def move_thing(self, thing_id: str, to: str, at: Optional[Tuple[float, float]] = None) -> None:
        """Move a thing directly (scenario set-up; no one sees it happen unless looking)."""
        thing = self.things[thing_id]
        if thing.held_by and thing.held_by in self.agents:
            holder = self.agents[thing.held_by]
            holder.holding = None if holder.holding == thing_id else holder.holding
            holder.left = None if holder.left == thing_id else holder.left
            thing.held_by = None
            self._settle_hands(holder)
        if to in self.furniture:
            furn = self.furniture[to]
            self.put_on(thing, furn, at or furn.center)
        elif to in self.things:
            self.put_in(thing, self.things[to])
        else:
            x, y = at if at is not None else (thing.x, thing.y)
            self._place_on_floor(thing, x, y)

    def place_agent(self, name: str, x: float, y: float, heading: Optional[float] = None) -> None:
        """Stand ``name`` at the free spot nearest (x, y), facing ``heading`` when given,
        ending what it was doing."""
        agent = self.agent(name)
        agent.seat, agent._seat_z, agent.posture = None, 0.0, "standing"
        agent.skill, agent.queued = None, None
        agent.x, agent.y = self.free_spot(x, y, agent.id, radius=agent.radius)
        if heading is not None:
            agent.heading = wrap(heading)

    def lay_in_bed(self, name: str, asleep: bool = True, bed: str = "bed") -> None:
        """Lay ``name`` in ``bed``, asleep or not, ending what it was doing."""
        agent = self.agent(name)
        furn = self.furniture[bed]
        agent.skill, agent.queued = None, None
        self._seat_on(agent, furn, furn.bed, "lying")
        agent.asleep = asleep

    def ask(self, person: str, question: str, asker: Optional[str] = None) -> str:
        """What a person would answer, from their beliefs (no sound is made)."""
        return self.person(person).answer(question, self.agent(asker) if asker else None)

    # ------------------------------------------------------------------ senses --
    def light_at(self, x: float, y: float, z: float = 1.0) -> float:
        """How lit (x, y) is now, by the sun, the lamps and the fire (``z`` is not used: the
        light is the same at every height)."""
        return self._light_with(self._light_sources(), x, y)

    def _light_sources(self):
        """What lights the house now besides the sun, gathered once for many points (a
        look's every candidate): (sun, lit things as (x, y, brightness, their room), the lit
        rooms' lamps as (room, x, y, brightness), lit fires as (x, y, their room))."""
        zone_at = self.place.zone_at
        things = []
        for thing in self.things.values():
            if thing.light > 0 and thing.lit:
                tx, ty, _ = self.thing_position(thing)
                things.append((tx, ty, thing.light, zone_at(tx, ty)))
        lamps = [(light.room, light.at[0], light.at[1], light.light)
                 for light in self.lights.values() if light.lit]
        fires = []
        for furn in self.furniture.values():
            if furn.fire and furn.lit:
                cx, cy = furn.center
                fires.append((cx, cy, zone_at(cx, cy)))
        return self.sun(), things, lamps, fires

    def _light_with(self, sources, x: float, y: float) -> float:
        """``light_at`` from sources gathered by ``_light_sources`` (the same sums, in the
        same order)."""
        sun, things, lamps, fires = sources
        zone_name = self.place.zone_at(x, y)
        zone = self.place.zone(zone_name)
        if zone is None:
            level = 0.06 + 0.94 * sun
        elif zone.indoor:
            level = zone.daylight * sun
        else:
            level = 0.06 + 0.94 * sun
        hypot = math.hypot
        for tx, ty, brightness, room in things:
            distance = hypot(tx - x, ty - y)
            if room == zone_name or distance < 1.5:
                level += brightness * max(0.0, 1.0 - distance / LIGHT_REACH)
        for room, lx, ly, brightness in lamps:          # a room's lamp lights its own room
            if room == zone_name:
                distance = hypot(lx - x, ly - y)
                level += brightness * max(0.0, 1.0 - distance / LIGHT_REACH)
        for cx, cy, room in fires:
            distance = hypot(cx - x, cy - y)
            if room == zone_name or distance < 1.5:
                level += 0.6 * max(0.0, 1.0 - distance / 5.0)
        return level

    def _facing(self, heading: float, x: float, y: float, ex: float, ey: float) -> float:
        """How a body at (x, y) facing ``heading`` is turned from an eye: 0 = facing it."""
        return wrap(heading - math.atan2(ey - y, ex - x))

    def _targets(self, observer: Agent, room=None, eye=None, shown=()) -> List[tuple]:
        """Everything that could be seen, with the points to aim at: one tuple per thing,
        ``(id, kind, obj, points, size, color, state, ignore, glow, agent, flat)`` (``state``
        None for a body; ``flat`` the door, window or mirror whose point is pulled towards
        the eye). With the eye's ``room`` (``_sight_room``) and ``eye``: a thing, piece of
        furniture, door, window, lamp or body every point of which a wall of that room hides
        from the eye (``_walled_off``), and which is behind each mirror the eye may see in
        (``shown``), is left out: what perceive would not see anyway."""
        if room is not None:
            ex, ey, ez = eye
            planes = [(m.a[0], m.a[1], m.front[0], m.front[1]) for m in shown]

            def hidden(points) -> bool:
                for px, py, pz in points:
                    if not _walled_off(room, ex, ey, ez, px, py, pz):
                        return False
                    for ax, ay, nx, ny in planes:
                        if (px - ax) * nx + (py - ay) * ny > 0.01:
                            return False      # in front of a mirror: it may be seen in it
                return True

            def flat_hidden(px, py, pz) -> bool:
                d = math.hypot(ex - px, ey - py) or 1.0
                return hidden(((px + 0.05 * (ex - px) / d, py + 0.05 * (ey - py) / d, pz),)) and \
                    hidden(((px, py, pz),))
        else:
            def hidden(points) -> bool:
                return False

            def flat_hidden(px, py, pz) -> bool:
                return False
        targets = []
        append = targets.append
        activities = self.activities
        furniture, things, pairs = self.furniture, self.things, self._box_pairs
        for thing in things.values():
            if self.shut_away(thing):
                continue
            x, y, z = self.thing_position(thing)
            if room is not None and hidden(((x, y, z + thing.size / 2.0),)):
                continue
            state: Dict[str, object] = {}
            inside = None if thing.held_by else furniture.get(thing.on)
            inside = inside if inside is not None and inside.opens else None
            if thing.held_by:
                state["held_by"] = thing.held_by
            elif thing.on in things or inside is not None:
                state["in"] = thing.on
            elif thing.on:
                state["on"] = thing.on
            if thing.lid:
                state["open"] = thing.open
            if thing.light > 0:
                state["lit"] = thing.lit
            if thing.kind == "cup":
                state["full"] = thing.full
            if activities is not None:
                state.update(activities.thing_state(thing))
            if thing.kind in PASTIME_THINGS:
                state.update(self.pastimes.thing_state(thing))
            append((thing.id, thing.kind, thing, [(x, y, z + thing.size / 2.0)], thing.size, thing.color,
                    state, pairs[inside.id] if inside is not None else (-1, -1),
                    thing.light > 0 and thing.lit, None, None))
        for furn in furniture.values():
            top, (cx, cy), size = furn._extent()
            if room is not None and hidden(((cx, cy, top * 0.9), (cx, cy, top * 0.5))):
                continue
            state = {"lit": furn.lit} if furn.fire else {}
            if furn.opens:
                state["open"] = furn.open
            glow = furn.fire and furn.lit
            if activities is not None:
                state.update(activities.furniture_state(furn))
                glow = glow or activities.glows(furn)
            if furn.kind in PASTIME_FURNITURE:
                state.update(self.pastimes.furniture_state(furn))
            append((furn.id, furn.kind, furn, [(cx, cy, top * 0.9), (cx, cy, top * 0.5)], size, furn.color,
                    state, pairs[furn.id], glow, None, None))
        for door in self.doors.values():
            mx, my = self._mid(door)
            if room is not None and flat_hidden(mx, my, 1.0):
                continue
            append((door.id, "door", door, [(mx, my, 1.0)], 2.1, door.color, {"open": door.open},
                    (-1, -1), False, None, door))
        for window in self.windows.values():
            mx, my = self._mid(window)
            if room is not None and flat_hidden(mx, my, 1.5):
                continue
            append((window.id, "window", window, [(mx, my, 1.5)], 2.0, (0.7, 0.85, 0.95), {},
                    (-1, -1), False, None, window))
        for mirror in self.mirrors.values():
            mx, my = self._mid(mirror)
            append((mirror.id, "mirror", mirror, [(mx, my, 0.5 * (mirror.z0 + mirror.z1))],
                    mirror.z1 - mirror.z0, (0.8, 0.85, 0.9), {"covered": mirror.covered},
                    (-1, -1), False, None, mirror))
        for light in self.lights.values():          # a room's lamp, and its switch by the way in
            if room is not None and hidden(((light.at[0], light.at[1], light.z),
                                            (light.switch[0], light.switch[1], SWITCH_HEIGHT))):
                continue
            append((light.id, light.kind, light,
                    [(light.at[0], light.at[1], light.z), (light.switch[0], light.switch[1], SWITCH_HEIGHT)],
                    0.4, light.color, {"lit": light.lit}, (-1, -1), light.lit, None, None))
        for other in self.agents.values():
            if not other.present:
                continue
            points = other.points()
            if room is not None and other is not observer and hidden(points):
                continue
            append((other.id, "person", other, points, other.height, other.color, None,
                    (-1, -1), False, other, None))
        return targets

    def _person_state(self, other: Agent, facing: float) -> Dict[str, object]:
        """What can be seen of another body (``Seen.state``): its posture, which way it faces
        and how fast it moves, what it holds, its gesture, whether it is speaking or asleep,
        its look (the being's, or a copy of it) and, awake, a person's expression."""
        state: Dict[str, object] = {"posture": other.posture, "facing": _r(facing),
                                    "moving": _r(other.speed)}
        if other.holding:
            state["holding"] = self.things[other.holding].kind if other.holding in self.things else other.holding
        if other.gesture:
            state["gesture"] = other.gesture
            if other.gesture_target:
                state["gesture_at"] = other.gesture_target
        if other.speaking_until >= self.tick:
            state["speaking"] = True
        if other.asleep:
            state["asleep"] = True
        look = shown_look(other)                 # the being's look (world/being.py), or a copy of it
        if look is not None:
            state["look"] = look.words()
        mood = getattr(self.people.get(other.id), "mood", None)          # friendship: a face
        if mood is not None and not other.asleep:
            state["expression"] = mood.expression()
        return state

    def moods(self, observer: Optional[str] = None) -> Dict[str, float]:
        """How each person of the house feels (valence, -1 .. 1), by id and by name: the
        world's truth, for training the being's reading of others
        (``brain/selfhood/empathy.py``, ``world/moods.py``). Never part of an observation."""
        out: Dict[str, float] = {}
        for agent_id, person in self.people.items():
            mood = getattr(person, "mood", None)
            if mood is None:
                continue
            out[agent_id] = float(mood.valence)
            name = getattr(getattr(person, "agent", None), "name", "")
            if name:
                out[name] = float(mood.valence)
        return out

    def _marks_seen(self, other: Agent, facing: float, distance: float) -> List[str]:
        if distance > MARK_SIGHT:
            return []
        front = abs(facing) < math.pi / 2.0
        return [m.describe() for m in other.marks if m.visible and m.front == front]

    def _alias(self, mirror_id: str, thing_id: str) -> str:
        digest = hashlib.sha1(f"{self.seed}:{mirror_id}:{thing_id}".encode()).hexdigest()[:8]
        return f"x{digest}"

    def _sight_room(self, x: float, y: float):
        """The room rectangle round an eye at (x, y) with the stretches of its edges that a
        full-height wall closes (``_room_walls``), or None (on an edge, or in no room)."""
        for x0, y0, x1, y1, edges in self._room_walls():
            if x0 + 1e-4 < x < x1 - 1e-4 and y0 + 1e-4 < y < y1 - 1e-4:
                return x0, y0, x1, y1, edges
        return None

    def _room_walls(self):
        """Each room rectangle with, along each of its four edges, the stretches a full-height
        wall closes (windows, doors, arches, fences and open edges do not): what line of sight
        out of a room may skip, kept while the house's walls and rooms are the same lists."""
        place = self.place
        cached = self.__dict__.get("_room_walls_cache")
        if cached is not None and cached[0] is place.walls and cached[1] is place.zones:
            return cached[2]
        rooms = []
        for zone in place.zones:
            x0, y0, x1, y1 = zone.rect
            edges = {"x0": [], "x1": [], "y0": [], "y1": []}
            for wall in place.walls:
                if wall.kind != "wall":
                    continue
                (ax, ay), (bx, by) = wall.a, wall.b
                if ay == by:
                    for name, line in (("y0", y0), ("y1", y1)):
                        if abs(ay - line) < 1e-9:
                            edges[name].append((min(ax, bx), max(ax, bx)))
                elif ax == bx:
                    for name, line in (("x0", x0), ("x1", x1)):
                        if abs(ax - line) < 1e-9:
                            edges[name].append((min(ay, by), max(ay, by)))
            rooms.append((x0, y0, x1, y1, edges))
        self.__dict__["_room_walls_cache"] = (place.walls, place.zones, rooms)
        return rooms

    def perceive(self, observer: Agent, fov: float = FIELD_OF_VIEW, vfov: Optional[float] = None,
                 mirrors: bool = True, faces: bool = False) -> List[Seen]:
        """What ``observer`` sees now: line of sight, field of view, light; and mirrors.
        ``faces`` (a being with a view): where each person's face is in that view, when it
        can be seen (``Seen.face``, ``face_box``)."""
        if observer.asleep or not observer.present:
            return []
        vfov = fov if vfov is None else vfov
        ex, ey, ez = observer.eye_point                 # at its head, lying too
        eye = (ex, ey, ez)
        yaw = observer.eye_yaw
        pitch = observer.gaze_pitch
        half_h, half_v = fov / 2.0, vfov / 2.0
        # The walls round the eye: in a large house, what is behind them is not looked at (a
        # small one has too little to see for the test to pay).
        room = self._sight_room(ex, ey) if len(self.furniture) > SIGHT_CULL_FURNITURE else None
        # What lies behind those walls is left out from the start, unless a mirror the eye
        # might see could show it.
        shown = [m for m in self.mirrors.values() if not m.covered and not _mirror_walled_off(room, eye, m)] \
            if room is not None and mirrors else []
        targets = self._targets(observer, room, eye, shown)
        rays_s, rays_t, rays_ignore = [], [], []
        candidates = []                       # (target, point index, reflection info)
        atan2, hypot, sqrt, pi = math.atan2, math.hypot, math.sqrt, math.pi

        # Whether a point is in view, inlined below as it was written here as ``in_view``
        # (called for every point of every target, every look): its distance, then its
        # bearing (wrapped as ``geometry.wrap``) and elevation against the field of view.
        # With a field narrower than a half-turn, a point plainly behind the eye (beyond
        # the plane through it across its gaze, by more than any rounding) is out of view
        # however it is measured, and is passed over first.
        ahead_x, ahead_y = math.cos(yaw), math.sin(yaw)
        behind = half_h < pi / 2.0 - 1e-3
        for target in targets:
            if target[9] is observer:
                continue
            flat, ignore = target[10], target[7]
            for point in target[3]:
                px, py, pz = point
                if flat is not None:          # pull a flat thing's point towards the eye
                    d = hypot(ex - px, ey - py) or 1.0
                    px, py = px + 0.05 * (ex - px) / d, py + 0.05 * (ey - py) / d
                dx, dy, dz = px - ex, py - ey, pz - ez
                if behind and dx * ahead_x + dy * ahead_y < -1e-6:
                    continue
                horizontal = hypot(dx, dy)
                distance = sqrt(horizontal * horizontal + dz * dz)
                if distance > MAX_SIGHT or distance < 1e-6:
                    continue
                bearing = (atan2(dy, dx) - yaw + pi) % TAU - pi
                elevation = atan2(dz, horizontal) - pitch
                if abs(bearing) > half_h or abs(elevation) > half_v:
                    continue
                if room is not None and _walled_off(room, ex, ey, ez, px, py, pz):
                    continue                  # a wall of the eye's own room is in the way, for sure
                rays_s.append(eye)
                rays_t.append((px, py, pz))
                rays_ignore.append(ignore)
                candidates.append((target, (bearing, elevation, distance), (len(rays_s) - 1,), None))
        if mirrors:
            for mirror in self.mirrors.values():
                if mirror.covered:
                    continue
                nx, ny = mirror.front
                (ax, ay), (bx, by) = mirror.a, mirror.b
                eye_side = (ex - ax) * nx + (ey - ay) * ny
                if eye_side <= 0.02:
                    continue
                length2 = (bx - ax) ** 2 + (by - ay) ** 2
                for target in targets:
                    if target[2] is mirror:
                        continue
                    points = target[3]
                    for point in points:
                        px, py, pz = point
                        side_t = (px - ax) * nx + (py - ay) * ny
                        if side_t <= 0.01:
                            continue
                        vx, vy = px - 2.0 * side_t * nx, py - 2.0 * side_t * ny
                        s = eye_side / (eye_side + side_t)
                        hx, hy, hz = ex + s * (vx - ex), ey + s * (vy - ey), ez + s * (pz - ez)
                        u = ((hx - ax) * (bx - ax) + (hy - ay) * (by - ay)) / length2
                        if not (0.0 <= u <= 1.0 and mirror.z0 <= hz <= mirror.z1):
                            continue
                        dx, dy, dz = vx - ex, vy - ey, pz - ez
                        horizontal = hypot(dx, dy)
                        distance = sqrt(horizontal * horizontal + dz * dz)
                        if distance > MAX_SIGHT or distance < 1e-6:
                            continue
                        bearing = (atan2(dy, dx) - yaw + pi) % TAU - pi
                        elevation = atan2(dz, horizontal) - pitch
                        if abs(bearing) > half_h or abs(elevation) > half_v:
                            continue
                        hx2, hy2 = hx + 0.01 * nx, hy + 0.01 * ny
                        rays_s.append(eye)
                        rays_t.append((hx2, hy2, hz))
                        rays_ignore.append((-1, -1))
                        rays_s.append((hx2, hy2, hz))
                        rays_t.append((px, py, pz))
                        rays_ignore.append(target[7])
                        count = len(rays_s)
                        candidates.append((target, (bearing, elevation, distance), (count - 2, count - 1), mirror))
                        if len(points) == 1:
                            break
        if not rays_s:
            return []
        blocked = self.occluders.blocked(np.array(rays_s), np.array(rays_t), np.array(rays_ignore)).tolist()
        sources = None                        # what lights the house, gathered once if needed
        seen: Dict[Tuple[str, bool], Seen] = {}
        for target, geometry, rays, mirror in candidates:
            if blocked[rays[0]] or (len(rays) > 1 and blocked[rays[1]]):
                continue
            target_id, kind, obj, _, size, color, state, _, glow, other, _ = target
            px, py, pz = rays_t[rays[-1]]
            if not glow:
                if sources is None:
                    sources = self._light_sources()
                if self._light_with(sources, px, py) < MIN_LIGHT:
                    continue
            bearing, elevation, distance = geometry
            reflection = mirror is not None
            key = (target_id, reflection)
            if key in seen:
                continue
            seen_id = target_id
            name = ""
            marks: List[str] = []
            face: List[float] = []
            if other is not None:
                if reflection:
                    (ax, ay), (bx, by) = mirror.a, mirror.b
                    nx, ny = mirror.front
                    side_t = (other.x - ax) * nx + (other.y - ay) * ny
                    vx, vy = other.x - 2 * side_t * nx, other.y - 2 * side_t * ny
                    heading = reflect_heading(other.heading, ax, ay, bx, by)
                    facing = self._facing(heading, vx, vy, ex, ey)
                else:
                    facing = self._facing(other.heading, other.x, other.y, ex, ey)
                state = self._person_state(other, facing)
                marks = self._marks_seen(other, facing, distance)
                if other.id in observer.known and (self.reveal_reflections or not reflection):
                    name = other.name
                if faces and not reflection and abs(pz - other.eye_z) < 1e-6:   # its head in sight
                    face = face_box(other, facing, eye, yaw, pitch, fov)
            else:
                state = dict(state)
                if kind == "box" or getattr(obj, "label", ""):
                    if distance <= LABEL_SIGHT and obj.label:
                        state["label"] = obj.label
                if getattr(obj, "title", "") and distance <= TITLE_SIGHT:
                    state["title"] = obj.title
            if reflection and not self.reveal_reflections:
                seen_id = self._alias(mirror.id, target_id)
                for key_name in ("held_by", "in", "on", "gesture_at"):
                    if key_name in state and isinstance(state[key_name], str):
                        state[key_name] = self._alias(mirror.id, state[key_name])
            seen[key] = Seen(seen_id, kind, name, _r(bearing), _r(elevation), _r(distance),
                             _r(size), tuple(color), state,
                             reflection and self.reveal_reflections, marks, face)
        return sorted(seen.values(), key=lambda s: (s.distance, s.id))

    def observe(self, name: str) -> Observation:
        """What ``name`` senses now (see the module): what it sees, its body (needs, touch,
        hands, the skill under way, its battery and temperatures), everything it heard and
        felt since its last observation, and its view (through its sensors when it has real
        ones) and the activity it is taking in; for the research record only, the call it is on
        (``Observation.call``). What it heard and felt is then cleared."""
        agent = self.agent(name)
        fov = sensing.fov(agent)                     # API 3: its camera's field of view
        faces = bool(agent.view_size)                # where faces are in its view, if it has one
        seen = (self.perceive(agent, faces=faces) if fov is None else
                self.perceive(agent, fov=fov, faces=faces)) if agent.present else []
        needs = agent.needs or Needs(energy=1.0, rest=1.0, health=1.0, warmth=0.5, pain=0.0)
        touching = []
        if agent.holding:
            touching.append(agent.holding)
            if agent.left is not None and agent.left != agent.holding:
                touching.append(agent.left)
        if agent.seat:
            touching.append(agent.seat)
        for contact in agent.contacts:
            if contact not in touching:
                touching.append(contact)
        body = Body(
            position=(_r(agent.x), _r(agent.y), _r(agent.base_z)), heading=_r(wrap(agent.heading)),
            gaze=(_r(agent.gaze_yaw), _r(agent.gaze_pitch)), posture=agent.posture, speed=_r(agent.speed),
            holding=agent.holding, touching=touching, energy=_r(needs.energy), rest=_r(needs.rest),
            health=_r(needs.health), warmth=_r(needs.warmth), pain=_r(needs.pain), asleep=agent.asleep,
            marks=list(agent.felt),
        )
        if agent.spec is not None:                       # API 3: hands, load, the skill under way
            body.hands = [agent.holding, agent.left] if agent.spec.hands > 1 else [agent.holding]
            if agent.holding:
                body.carrying = _r(self.carrying(agent))
            skill = agent.skill
            if skill is not None:
                body.skill, body.skill_target, body.busy = skill.verb, skill.target, True
                body.progress = _r(skill.progress)
            if agent.queued is not None:
                body.queued = agent.queued[0]
        # API 3: contacts with forces, battery, temperatures and faults, felt warmth.
        contacts = sensing.contacts(self, agent)
        for field_name, value in sensing.body_fields(agent, needs).items():
            setattr(body, field_name, value)
        body.contacts = contacts
        for contact in contacts:
            if contact.other and contact.other not in body.touching and contact.other != "floor":
                body.touching.append(contact.other)
        view, size, depth, camera = None, 0, None, {}
        if agent.view_size and agent.present:
            if sensing.wants_sensing(agent):
                view, depth, camera = sensing.see(self, agent, agent.view_size)
            else:
                view = self.render(agent, agent.view_size)
            size = agent.view_size
        media = self.activities.media(agent, seen) if self.activities is not None else []
        call = self.activities.calls.note(agent) if self.activities is not None else {}
        obs = Observation(agent=agent.name, tick=self.tick, clock=_r(self.clock), day=self.day, seen=seen,
                          heard=agent.heard, sounds=list(agent.sounds.values()) + sensing.own_sounds(agent),
                          body=body, events=agent.events, view=view, view_size=size, media=media,
                          depth=depth, depth_size=size if depth is not None else 0, camera=camera, call=call)
        agent.heard, agent.sounds, agent.events, agent.felt = [], {}, [], []
        return obs

    def render(self, agent: Agent, size: int = 224) -> bytes:
        """The first-person view from this body's eyes: size x size x 3 RGB bytes."""
        if self._renderer is None:
            from .eyes import Eyes
            self._renderer = Eyes(self)
        return self._renderer.render(agent, size).tobytes()

    def set_view(self, name: str, size: int = 224) -> None:
        """Give (size > 0) or take away (0) one body's rendered view. ValueError for a size
        that is not a whole number of pixels up to ``MAX_VIEW`` (``api.checked_size``)."""
        self.agent(name).view_size = checked_size(size, "view")

    def set_sensors(self, name: str, sensors=None) -> None:
        """API 3: give one being the sensors of a body (``world/sensors.py``: a name, a
        sensors section, or None for the ideal senses of API 1-2)."""
        sensing.attach(self, self.agent(name), sensors)

    def set_depth(self, name: str, on: bool = True) -> None:
        """API 3: give (or take away) one being's depth image, aligned with its view (so of
        its view's size). ValueError for an ``on`` that is not yes or no."""
        if not isinstance(on, (bool, int)) or on not in (0, 1):
            raise ValueError(f"depth is on or off (True or False), not {on!r}")
        agent = self.agent(name)
        senses = sensing.of(agent)
        if senses is None:
            spec = agent.spec.sensor_spec() if agent.spec is not None else None
            senses = sensing.attach(self, agent, spec, from_body=True)
        senses.depth = bool(on)

    def press(self, name: str, part: str = "arm", force: float = 20.0, other: str = "",
              impact: bool = False) -> float:
        """API 3: push or squeeze a being (scenarios, protocols, tests): ``force`` newtons
        on ``part``. Felt as touch, or as pain past the part's limit; returns the pain."""
        return sensing.press(self, name, part, force, other, impact)

    def set_media(self, name: str, size: int = 224) -> None:
        """The size of the film frames this body is given while it watches (0: none).
        ValueError for a size past ``MAX_VIEW`` or not a whole number (``api.checked_size``)."""
        size = checked_size(size, "media")
        if self.activities is not None:
            self.activities.set_frame_size(self.agent(name), size)

    # ---------------------------------------------------------------- god view --
    def snapshot(self) -> Dict[str, object]:
        """Everything, for the owner's page and for tests — never sent to a being."""
        agents = []
        for agent in self.agents.values():
            entry = {
                "id": agent.id, "name": agent.name, "kind": agent.kind, "present": agent.present,
                "x": _r(agent.x), "y": _r(agent.y), "heading": _r(agent.heading),
                "posture": agent.posture, "asleep": agent.asleep, "color": agent.color,
                "holding": self.things[agent.holding].kind if agent.holding in self.things else None,
                "zone": self.place.zone_at(agent.x, agent.y) if agent.present else "away",
                "marks": [m.describe() for m in agent.marks], "gesture": agent.gesture,
                "speaking": agent.speaking_until >= self.tick,
            }
            look = shown_look(agent)                     # the being's look (world/being.py)
            if look is not None:
                entry["look"] = look.to_dict()
            if agent.spec is not None:                   # API 3
                entry["body"] = agent.spec.name
                entry["skill"] = agent.skill.verb if agent.skill is not None else ""
                entry["left"] = self.things[agent.left].kind if agent.left in self.things else None
            if agent.needs is not None:
                n = agent.needs
                entry["needs"] = {"energy": _r(n.energy), "rest": _r(n.rest), "health": _r(n.health),
                                  "warmth": _r(n.warmth), "pain": _r(n.pain)}
            robot = sensing.body_fields(agent, agent.needs)           # API 3: battery, heat
            if robot:
                entry["robot"] = robot
            if agent.controller is not None:
                entry["doing"] = agent.controller.doing
            agents.append(entry)
        things = []
        for thing in self.things.values():
            hidden = self.shut_away(thing)
            x, y, z = self.thing_position(thing)
            things.append({"id": thing.id, "kind": thing.kind, "x": _r(x), "y": _r(y), "z": _r(z),
                           "on": thing.on, "held_by": thing.held_by, "open": thing.open, "lit": thing.lit,
                           "hidden": hidden, "color": thing.color, "size": thing.size})
        return {
            "tick": self.tick, "clock": _r(self.clock), "day": self.day, "sun": _r(self.sun()),
            "raining": self.raining(), **self.season_state(), "agents": agents, "things": things,
            "doors": [{"id": d.id, "open": d.open, "locked": d.locked} for d in self.doors.values()],
            "mirrors": [{"id": m.id, "covered": m.covered} for m in self.mirrors.values()],
            "fire": any(f.lit for f in self.furniture.values() if f.fire),
            "lights": {light.id: light.lit for light in self.lights.values()},
            "opened": {f.id: f.open for f in self.furniture.values() if f.opens},
            "speech": [{"tick": t, "speaker": s, "text": x} for t, s, x in list(self.transcript)[-30:]],
            "activities": self.activities.snapshot() if self.activities is not None else None,
            "pastimes": self.pastimes.snapshot(),
        }


#: A house with more furniture than this has its far rooms left out of a look early (perceive).
SIGHT_CULL_FURNITURE = 30
#: The kinds whose state the pastimes keep (``world/pastimes.py``).
PASTIME_THINGS = frozenset({"blocks", "puzzle", "paper", "watering can"})
PASTIME_FURNITURE = frozenset({"flower bed", "vegetable patch", "plant", "bird feeder", "swing", "sandbox"})


def _mirror_walled_off(room, eye, mirror) -> bool:
    """Whether nothing can be seen in ``mirror`` from the eye: the eye is behind it (as
    perceive asks), or the lines from the eye to a grid of points over its glass all leave the
    eye's room through full-height walls, each next to its neighbour on one stretch of wall or
    on two that meet in a corner (so the lines between them do too)."""
    ex, ey, ez = eye
    (ax, ay), (bx, by) = mirror.a, mirror.b
    nx, ny = mirror.front
    if (ex - ax) * nx + (ey - ay) * ny <= 0.02:
        return True
    x0, y0, x1, y1, _ = room
    steps = 5
    grid = []
    for i in range(steps):
        u = i / (steps - 1)
        px, py = ax + u * (bx - ax) + 0.01 * nx, ay + u * (by - ay) + 0.01 * ny
        row = []
        for j in range(steps):
            pz = mirror.z0 + j / (steps - 1) * (mirror.z1 - mirror.z0)
            exit_ = _wall_exit(room, ex, ey, ez, px, py, pz)
            if exit_ is None:
                return False
            row.append(exit_)
        grid.append(row)
    corners = {"x0": x0, "x1": x1, "y0": y0, "y1": y1}

    def joined(one, two) -> bool:
        if one == two:
            return True
        if one[0][0] == two[0][0]:
            return False                      # two stretches on one edge: an opening between
        xe, ye = (one, two) if one[0][0] == "x" else (two, one)
        cx, cy = corners[xe[0]], corners[ye[0]]
        return xe[1] - 1e-9 <= cy <= xe[2] + 1e-9 and ye[1] - 1e-9 <= cx <= ye[2] + 1e-9

    for i in range(steps):
        for j in range(steps):
            if i + 1 < steps and not joined(grid[i][j], grid[i + 1][j]):
                return False
            if j + 1 < steps and not joined(grid[i][j], grid[i][j + 1]):
                return False
    return True


def _walled_off(room, ex: float, ey: float, ez: float, px: float, py: float, pz: float) -> bool:
    """Whether a straight sight line from an eye inside ``room`` (``World._sight_room``) to a
    point outside it leaves the room through a full-height wall below its top, so that the
    occluders would block it (``_wall_exit``): then it need not be tested."""
    return _wall_exit(room, ex, ey, ez, px, py, pz) is not None


def _wall_exit(room, ex: float, ey: float, ez: float, px: float, py: float, pz: float):
    """Where a straight sight line from an eye inside ``room`` (``World._sight_room``) to a
    point outside it leaves the room, when that is through a full-height wall below its top
    (the occluders would block it): ``(edge, the wall's stretch)``; else None. Any doubt (the
    point in the room or on its edge, the line leaving near a corner, an end, the wall's top
    or through an opening) says None, so what is seen is exactly as before."""
    x0, y0, x1, y1, edges = room
    if x0 - 1e-4 <= px <= x1 + 1e-4 and y0 - 1e-4 <= py <= y1 + 1e-4:
        return None
    dx, dy = px - ex, py - ey
    t, edge = 2.0, ""
    if dx > 0:
        t, edge = (x1 - ex) / dx, "x1"
    elif dx < 0:
        t, edge = (x0 - ex) / dx, "x0"
    if dy > 0 and (y1 - ey) / dy < t:
        t, edge = (y1 - ey) / dy, "y1"
    elif dy < 0 and (y0 - ey) / dy < t:
        t, edge = (y0 - ey) / dy, "y0"
    if not 1e-4 < t < 1.0 - 1e-4:
        return None
    z = ez + t * (pz - ez)
    if not 1e-4 < z < WALL_HEIGHT - 1e-4:
        return None
    if edge in ("x0", "x1"):
        along, lo, hi = ey + t * dy, y0, y1
    else:
        along, lo, hi = ex + t * dx, x0, x1
    if along < lo + 1e-4 or along > hi - 1e-4:
        return None                       # at a corner
    for a, b in edges[edge]:
        if a + 1e-4 < along < b - 1e-4:
            return edge, a, b
    return None


def _keep_newest(agent: Agent) -> None:
    """What a body has heard, felt and sounded since it last observed, kept to the newest
    ``UNOBSERVED_KEEP`` of each: the oldest go first, and ``agent.dropped`` counts them."""
    keep = UNOBSERVED_KEEP
    for name in ("heard", "events"):
        items = getattr(agent, name)
        if len(items) > keep:
            agent.dropped += len(items) - keep
            del items[:-keep]
    if len(agent.sounds) > keep:
        for key in list(agent.sounds)[:len(agent.sounds) - keep]:
            del agent.sounds[key]
            agent.dropped += 1


def _introduces(text: str, name: str) -> bool:
    """Whether a line says the speaker's own name as an introduction."""
    lowered = " " + text.lower().replace(",", " ").replace(".", " ").replace("!", " ") + " "
    who = name.lower()
    return any(f" {lead} {who} " in lowered for lead in ("i'm", "i am", "name is", "call me", "it's", "this is"))
