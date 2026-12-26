"""The body a being lives in: its size, reach, hands, speed, battery and how long its
skills take — read from ``world/bodies/<name>.json`` (``docs/body.md``).

Both worlds (the reference world, ``world/world.py``, and the realistic one,
``world/realistic/scripts/skills.gd``) read the same file, so a skill takes the same
time and fails for the same reasons in either. ``human_adult`` is the body the reference
world always had (every skill done within its tick, nothing slips); ``optimus_like`` is a
humanoid robot like Tesla's Optimus, so that what a being learns in simulation carries
over to such a robot. Another robot is another file (``docs/body.md``: adding a body).

Every figure in a file is either sourced (``sources``: where it was published) or a
reasoned default (``estimated``: why that value); ``BodySpec.validate`` checks both, and
that the numbers make sense together.

A body file is also the one place for its **sensors** (``world/sensors.py``,
``docs/senses.md``): its ``sensors`` section names the set it starts from (``base``:
``ideal``, ``current``, ``optimus_like``) and what it changes, and ``sensor_spec()`` is what
both worlds and the robot bridge give a being in this body. Its **battery** is the body's
own (``battery``: capacity, voltage, the draw per activity, ``BodySpec.watts``): the senses'
battery model drains it by what the body is doing (``Skills.activity``), so there is one
battery, not two.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

HERE = Path(__file__).resolve().parent / "bodies"
DEFAULT_BODY = "human_adult"

#: Every skill a body file times, in seconds (0: done within the tick it is asked for).
#: ``open_lid``/``close_lid`` are a container's lid (a box, a drawer); ``give`` is ``put``
#: into someone's hands; ``stand_from_lying`` and ``get_up`` (from the floor after a fall)
#: are ``stand`` from those postures.
SKILLS: Tuple[str, ...] = (
    "go_to", "stop", "grab", "put", "drop", "give", "open", "close", "open_lid", "close_lid",
    "eat", "drink", "sit", "lie", "stand", "stand_from_lying", "get_up", "sleep", "wake",
    "touch", "point", "wave", "watch", "read", "play", "listen", "cook",
)
#: Activities a battery's draw is given for (``BodySpec.watts``).
ACTIVITIES: Tuple[str, ...] = ("asleep", "lying", "sitting", "standing", "manipulating", "walking")
#: The figures a body file must have, each sourced or estimated.
FIGURES: Tuple[str, ...] = (
    "height", "eye_height", "shoulder_height", "body_radius", "mass", "arm_length", "reach",
    "reach_angle_deg", "reach_high", "low_height", "hands", "hand_dof", "hand_payload",
    "arm_extended_hold", "carry_limit", "lift_limit", "walk_speed", "max_walk_speed",
    "back_speed", "strafe_speed", "turn_rate", "gaze_yaw_limit", "gaze_pitch_limit",
    "step_over", "fall_speed", "fall_chance",
)
#: What a body's ``sensors`` section starts from when it names nothing (``world/sensors.py``).
DEFAULT_SENSORS = "ideal"


@dataclass
class BodySpec:
    """One body, as its file describes it. Units: metres, seconds, kilograms, radians
    (``reach_angle`` here; degrees in the file), watts and watt-hours."""

    name: str
    title: str = ""
    kind: str = "human"
    look: str = "human"                    # how the realistic world draws it: human | robot
    height: float = 1.7
    eye_height: float = 1.6
    shoulder_height: float = 1.4
    body_radius: float = 0.25
    mass: float = 70.0
    arm_length: float = 0.72
    reach: float = 1.1                     # from the body's centre to what a hand closes on
    reach_angle: float = math.radians(100.0)
    reach_high: Optional[float] = None     # the highest a hand reaches (None: no limit)
    low_height: float = 0.0                # things below this are reached by squatting
    hands: int = 1
    hand_dof: Optional[int] = None
    hand_payload: float = 25.0             # the most one hand holds, kg
    arm_extended_hold: float = 8.0
    carry_limit: float = 25.0              # the most it carries in all, kg
    lift_limit: float = 50.0
    walk_speed: float = 1.4                # its usual walk (forward = 1, and ``go_to``)
    max_walk_speed: float = 2.5
    back_speed: float = 0.7
    strafe_speed: float = 0.8
    turn_rate: float = 2.0                 # rad/s at turn = 1
    gaze_yaw_limit: float = 1.4
    gaze_pitch_limit: float = 1.2
    step_over: float = 0.3                 # floor things lower than this are stepped over
    fall_speed: float = 1.2
    fall_chance: float = 0.25
    battery: Optional[Dict[str, object]] = None
    sensors: Dict[str, object] = field(default_factory=dict)   # world/sensors.py's section
    skills: Dict[str, float] = field(default_factory=dict)
    floor_extra: float = 0.0
    grasp: Dict[str, object] = field(default_factory=dict)
    slip_per_metre: Dict[str, float] = field(default_factory=dict)
    stick: Dict[str, float] = field(default_factory=dict)
    sources: Dict[str, str] = field(default_factory=dict)
    estimated: Dict[str, str] = field(default_factory=dict)
    path: str = ""

    # ------------------------------------------------------------------ reading
    @staticmethod
    def from_dict(data: Dict[str, object], path: str = "") -> "BodySpec":
        """A body read from a body file's parsed JSON (``path``: where it came from): its
        known fields (any others are ignored), the reach angle given in degrees
        (``reach_angle_deg``) turned to radians, and every skill's seconds as a number."""
        data = dict(data)
        known = {f for f in BodySpec.__dataclass_fields__}
        if "reach_angle_deg" in data:
            data["reach_angle"] = math.radians(float(data.pop("reach_angle_deg")))
        values = {k: v for k, v in data.items() if k in known}
        spec = BodySpec(**values)
        spec.path = path
        spec.skills = {k: float(v) for k, v in (spec.skills or {}).items()}
        return spec

    # ------------------------------------------------------------- the figures
    @cached_property
    def instant(self) -> bool:
        """Every skill is done within the tick it is asked for, and nothing is left to
        chance: the reference world's body as it always was."""
        return self.timed_skills == 0 and self.certain

    @cached_property
    def timed_skills(self) -> int:
        """How many skills take time (more than 0 seconds); ``go_to`` and ``stop`` are not
        counted."""
        return sum(1 for verb, seconds in self.skills.items() if seconds > 0 and verb not in ("go_to", "stop"))

    @cached_property
    def certain(self) -> bool:
        """No grasp fails, nothing slips, nothing sticks."""
        grasp = self.grasp or {}
        chances = [float(grasp.get("default", 1.0))] + [float(v) for v in dict(grasp.get("by_shape", {})).values()] \
            + [float(v) for v in dict(grasp.get("by_kind", {})).values()]
        return (all(c >= 1.0 for c in chances) and float(grasp.get("tiny_factor", 1.0)) >= 1.0
                and float(grasp.get("heavy_penalty", 0.0)) <= 0.0 and float(grasp.get("other_hand_busy", 1.0)) >= 1.0
                and not self.slips and all(float(v) <= 0.0 for v in self.stick.values()))

    @cached_property
    def slips(self) -> bool:
        """Whether anything slips from its hands as it walks (``slip_per_metre``)."""
        return any(float(v) > 0.0 for v in self.slip_per_metre.values())

    def seconds(self, skill: str) -> float:
        """How long ``skill`` takes (0: within its tick)."""
        return float(self.skills.get(skill, 0.0))

    def ticks(self, seconds: float, tick: float) -> int:
        """Ticks a skill of ``seconds`` takes: 0 for an instant one, else at least 1."""
        if seconds <= 0.0:
            return 0
        return max(1, int(math.floor(seconds / tick + 0.5)))     # as the realistic world rounds

    def grasp_chance(self, kind: str, size: float, mass: float, other_hand_busy: bool,
                     shape: Optional[str] = None) -> float:
        """The chance a grasp of this thing holds (both worlds use this formula)::

            p = by_kind[kind] or by_shape[shape] or default
            p *= tiny_factor                         if size < tiny_size
            p *= 1 - heavy_penalty * min(mass / hand_payload, 1)
            p *= other_hand_busy                     if the other hand holds something
        """
        grasp = self.grasp or {}
        shape = shape or object_info(kind, size)[1]
        by_kind = dict(grasp.get("by_kind", {}))
        by_shape = dict(grasp.get("by_shape", {}))
        if kind in by_kind:
            p = float(by_kind[kind])
        elif shape in by_shape:
            p = float(by_shape[shape])
        else:
            p = float(grasp.get("default", 1.0))
        if size < float(grasp.get("tiny_size", 0.0)):
            p *= float(grasp.get("tiny_factor", 1.0))
        if self.hand_payload > 0:
            p *= 1.0 - float(grasp.get("heavy_penalty", 0.0)) * min(mass / self.hand_payload, 1.0)
        if other_hand_busy:
            p *= float(grasp.get("other_hand_busy", 1.0))
        return min(max(p, 0.0), 1.0)

    def slip_chance(self, shape: str, metres: float) -> float:
        """The chance something of this shape slips from a hand over ``metres`` walked."""
        per = float(self.slip_per_metre.get(shape, self.slip_per_metre.get("default", 0.0)))
        if per <= 0.0 or metres <= 0.0:
            return 0.0
        return 1.0 - (1.0 - min(per, 1.0)) ** metres

    def stick_chance(self, what: str) -> float:
        """The chance a door (``"door"``) or a lid (``"lid"``) sticks on one try."""
        return float(self.stick.get(what, 0.0))

    def watts(self, activity: str, carrying: float = 0.0) -> float:
        """The battery's draw while doing ``activity`` (one of ``ACTIVITIES``) holding
        ``carrying`` kg (``battery.carry_w_per_kg`` a kilogram); 0 without a battery."""
        if not self.battery:
            return 0.0
        draw = dict(self.battery.get("watts", {}))
        watts = float(draw.get(activity, draw.get("standing", 0.0)))
        return watts + float(self.battery.get("carry_w_per_kg", 0.0)) * max(float(carrying), 0.0)

    # ------------------------------------------------------------- the sensors
    def sensors_section(self) -> Dict[str, object]:
        """The body's sensors section (``world/sensors.py``), its battery the body's own:
        the capacity and voltage in ``battery`` (none when the body has no battery and its
        sensors' set has none either)."""
        section = copy.deepcopy(dict(self.sensors or {}))
        section.setdefault("base", DEFAULT_SENSORS)
        if self.battery:
            battery = dict(section.get("battery") or {})
            battery["capacity_wh"] = self.battery_wh
            if self.battery.get("voltage") is not None:
                battery["voltage"] = float(self.battery["voltage"])
            section["battery"] = battery
        return section

    def sensor_spec(self):
        """The sensors a being in this body has (``world.sensors.SensorSpec``)."""
        from .sensors import sensor_spec

        return sensor_spec(self.sensors_section())

    @property
    def battery_wh(self) -> float:
        """Its battery's capacity (watt hours); 0 for a body without one."""
        return float(self.battery.get("capacity_wh", 0.0)) if self.battery else 0.0

    def drain(self, activity: str, seconds: float) -> float:
        """The share of a full battery ``seconds`` of ``activity`` uses (0 without one)."""
        capacity = self.battery_wh
        if capacity <= 0.0:
            return 0.0
        return self.watts(activity) * seconds / 3600.0 / capacity

    # ------------------------------------------------------------- validation
    def validate(self) -> List[str]:
        """What is wrong with this body, as sentences ([] when nothing is)."""
        problems: List[str] = []

        def positive(name: str) -> None:
            value = getattr(self, name)
            if value is None or not isinstance(value, (int, float)) or value <= 0:
                problems.append(f"{name} must be a positive number (is {value!r})")

        for name in ("height", "eye_height", "shoulder_height", "body_radius", "mass", "arm_length",
                     "reach", "hand_payload", "carry_limit", "lift_limit", "walk_speed",
                     "max_walk_speed", "back_speed", "strafe_speed", "turn_rate",
                     "gaze_yaw_limit", "gaze_pitch_limit", "fall_speed"):
            positive(name)
        if problems:
            return problems
        if not self.shoulder_height < self.eye_height < self.height:
            problems.append("the shoulders must be below the eyes, and the eyes below the top of the head")
        if self.reach_high is not None and self.reach_high <= self.shoulder_height:
            problems.append("reach_high must be above the shoulders")
        if not 0 < self.reach_angle <= math.pi:
            problems.append("reach_angle_deg must be in (0, 180]")
        if self.hands not in (1, 2):
            problems.append("a body has one or two hands")
        if self.max_walk_speed < self.walk_speed:
            problems.append("max_walk_speed must be at least walk_speed")
        if self.hand_payload > self.carry_limit:
            problems.append("one hand cannot hold more than the body carries (hand_payload > carry_limit)")
        if self.carry_limit > self.lift_limit:
            problems.append("it cannot carry more than it lifts (carry_limit > lift_limit)")
        if not 0.0 <= self.fall_chance <= 1.0:
            problems.append("fall_chance must be in [0, 1]")
        if self.body_radius * 2 > self.height:
            problems.append("body_radius is too large for its height")
        for skill in SKILLS:
            if skill not in self.skills:
                problems.append(f"skills: no time for {skill!r}")
        for skill, seconds in self.skills.items():
            if skill not in SKILLS:
                problems.append(f"skills: unknown skill {skill!r}")
            elif not isinstance(seconds, (int, float)) or seconds < 0 or seconds > 120:
                problems.append(f"skills: {skill} must take 0..120 s (is {seconds!r})")
        grasp = self.grasp or {}
        for key, value in [("default", grasp.get("default", 1.0))] + \
                list(dict(grasp.get("by_shape", {})).items()) + list(dict(grasp.get("by_kind", {})).items()):
            if not 0.0 <= float(value) <= 1.0:
                problems.append(f"grasp: {key} must be a chance in [0, 1]")
        for key in ("tiny_factor", "other_hand_busy"):
            if not 0.0 <= float(grasp.get(key, 1.0)) <= 1.0:
                problems.append(f"grasp: {key} must be in [0, 1]")
        if not 0.0 <= float(grasp.get("heavy_penalty", 0.0)) <= 1.0:
            problems.append("grasp: heavy_penalty must be in [0, 1]")
        for key, value in list(self.slip_per_metre.items()) + list(self.stick.items()):
            if not 0.0 <= float(value) <= 1.0:
                problems.append(f"{key}: a chance must be in [0, 1]")
        if self.sensors:
            from .sensors import SPECS

            base = str(self.sensors.get("base", DEFAULT_SENSORS))
            if base not in SPECS:
                problems.append(f"sensors: base must be one of {', '.join(sorted(SPECS))} (is {base!r})")
            own = dict(self.sensors.get("battery") or {})
            if self.battery and ({"capacity_wh", "voltage"} & set(own)):
                problems.append("sensors: the battery's capacity and voltage belong in battery, "
                                "the body's own (one battery)")
        if self.battery:
            if float(self.battery.get("capacity_wh", 0)) <= 0:
                problems.append("battery: capacity_wh must be positive")
            if float(self.battery.get("carry_w_per_kg", 0.0)) < 0:
                problems.append("battery: carry_w_per_kg cannot be negative")
            draw = dict(self.battery.get("watts", {}))
            for activity in ACTIVITIES:
                if float(draw.get(activity, -1)) < 0:
                    problems.append(f"battery: no draw for {activity!r}")
        # Every figure is sourced or estimated (a group may be covered as a whole).
        covered = set(self.sources) | set(self.estimated)
        for name in FIGURES:
            if name not in covered and not _group_covered(name, covered):
                problems.append(f"{name}: give its source (sources) or say why it is estimated (estimated)")
        if self.battery:
            for key in ("capacity_wh", "voltage"):
                if f"battery.{key}" not in covered and "battery" not in covered:
                    problems.append(f"battery.{key}: give its source or mark it estimated")
            if "carry_w_per_kg" in self.battery and "battery.carry_w_per_kg" not in covered \
                    and "battery" not in covered:
                problems.append("battery.carry_w_per_kg: give its source or mark it estimated")
            for activity in dict(self.battery.get("watts", {})):
                if f"battery.watts.{activity}" not in covered and "battery" not in covered \
                        and "battery.watts" not in covered:
                    problems.append(f"battery.watts.{activity}: give its source or mark it estimated")
        for group in ("skills", "grasp", "slip_per_metre", "stick", "floor_extra") + \
                (("sensors",) if self.sensors else ()):
            if group not in covered:
                problems.append(f"{group}: give its source or mark it estimated")
        both = set(self.sources) & set(self.estimated)
        for name in sorted(both):
            problems.append(f"{name}: is both sourced and estimated")
        return problems


def _group_covered(name: str, covered) -> bool:
    # A figure named in the notes under a sibling's key (gaze limits share one source).
    return any(key.startswith(name + ".") for key in covered)


# ----------------------------------------------------------------------- loading --
_CACHE: Dict[str, BodySpec] = {}


def body_path(name: str) -> Path:
    """The file of a body: a name in ``world/bodies/`` or a path to a ``.json`` file."""
    candidate = Path(name).expanduser()
    if candidate.suffix == ".json" or candidate.is_absolute() or "/" in name:
        return candidate
    return HERE / f"{name}.json"


#: The largest body file read (the shipped ones are a few kilobytes).
MAX_BODY_FILE = 1 << 20


def load_body(name: Union[str, BodySpec, None] = None) -> BodySpec:
    """The body called ``name`` (default ``human_adult``), checked. Raises ValueError for
    an unknown body or one whose file does not make sense. A being names its body in its
    join, so the name may come from a client: only a regular file of at most
    ``MAX_BODY_FILE`` bytes holding a JSON object is read (never a pipe or a device, which
    would be read for ever)."""
    if isinstance(name, BodySpec):
        return name
    name = str(name or DEFAULT_BODY)
    if name in _CACHE:
        return _CACHE[name]
    path = body_path(name)
    if not path.exists():
        raise ValueError(f"no body called {name!r} (one of {', '.join(available_bodies())}, "
                         f"or a path to a body file)")
    if not path.is_file() or path.stat().st_size > MAX_BODY_FILE:
        raise ValueError(f"{path} is not a body file (a JSON file of at most {MAX_BODY_FILE} bytes)")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("not a JSON object")
        spec = BodySpec.from_dict(data, str(path))
    except (ValueError, TypeError, UnicodeDecodeError) as error:
        raise ValueError(f"the body file {path} does not make sense: {error}") from None
    problems = spec.validate()
    if problems:
        raise ValueError(f"the body file {path} does not make sense: " + "; ".join(problems))
    _CACHE[name] = spec
    return spec


def available_bodies() -> List[str]:
    """The names of the body files there are (``world/bodies/<name>.json``), sorted."""
    return sorted(p.stem for p in HERE.glob("*.json") if p.stem != "objects")


# ------------------------------------------------------------------ the objects --
_OBJECTS: Optional[Dict[str, Dict[str, object]]] = None
DENSITY = 300.0                     # kg per cubic metre of a thing's size, when its kind is not listed


def objects() -> Dict[str, Dict[str, object]]:
    """The kinds of things ``objects.json`` lists, each with its mass and shape class (read
    once, then kept)."""
    global _OBJECTS
    if _OBJECTS is None:
        _OBJECTS = json.loads((HERE / "objects.json").read_text(encoding="utf-8")).get("kinds", {})
    return _OBJECTS


def object_info(kind: str, size: float) -> Tuple[float, str]:
    """(mass in kg, shape class) of a thing of ``kind`` and ``size`` (metres)."""
    entry = objects().get(kind)
    if entry is not None:
        return float(entry.get("mass", 0.1)), str(entry.get("shape", "other"))
    return max(DENSITY * float(size) ** 3, 0.05), "other"
