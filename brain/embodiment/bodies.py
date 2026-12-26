"""Which body it has: the body descriptor the brain is conditioned on.

One brain, several bodies. A body is described by the world's body file
(``world/bodies/<name>.json``, read by ``world.bodies.load_body``): eye height, reach,
speeds, hands, mass, how long its skills take and how often they fail, a battery. The
brain needs a small part of that, as numbers it can learn from — the **descriptor**:

======================  ==========================  =====================================
descriptor entry        from ``world.bodies``       scaled by (the human body reads ~1)
======================  ==========================  =====================================
``eye_height``          ``BodySpec.eye_height``     1.6 m
``height``              ``height``                  1.7 m
``reach``               ``reach``                   1.1 m
``walk_speed``          ``walk_speed``              1.4 m/s
``back_speed``          ``back_speed``              0.7 m/s
``strafe_speed``        ``strafe_speed``            0.8 m/s
``turn_rate``           ``turn_rate``               2.0 rad/s
``gaze_yaw_limit``      ``gaze_yaw_limit``          1.4 rad
``gaze_pitch_limit``    ``gaze_pitch_limit``        1.2 rad
``hands``               ``hands``                   2
``mass``                ``mass``                    70 kg
``hand_payload``        ``hand_payload``            25 kg
``skill_seconds``       mean of the timed           2 s (0: every skill within its tick)
                        ``skills`` (not go/stop)
``grasp``               ``grasp["default"]``        1 (a chance)
``battery``             ``battery`` is set          1 / 0
``robot``               ``look == "robot"`` or a    1 / 0
                        ``kind`` naming a robot
``sense_<name>``        the senses it has (below)   1 / 0, for vision, depth, hearing,
                                                    touch, battery, temperature
======================  ==========================  =====================================

**Senses.** A body file's ``sensors`` section (``world/sensors.py``) describes its
hardware, and the senses the brain is told of are read from it (``senses_of``), so the
file decides, not the body's kind: every body sees, feels touch and the warmth around it;
it hears when it has microphones, senses depth when it has a depth sensor (``active`` or
``stereo``; the ideal set's exact depth buffer is the world's, not a sense), and senses a
battery when the file gives it one. ``human_adult`` (ideal sensors) sees, hears, feels
touch and its own warmth; ``optimus_like`` (the owner's choice: camera with depth,
microphones and a speaker, touch and bumps, battery and temperature) has all six. Only
without the world's files (``KNOWN``) or the sensors to read do the senses follow the
kind (``DEFAULT_SENSES``).

**Interoception.** The brain's world-body channels (``energy``, ``rest``, ``warmth``,
``pain``, ``health``, ``brain/selfhood/interoception.py``) keep their names in every
body; what feeds each one is the body's (``feeds``): a human's ``energy`` is food, a
robot's is its battery. ``ALIASES`` names the dedicated channels a newer channel list
may give a robot (``battery``, ``temperature``) and the channel whose meaning each one
takes over, so ``change_body`` can carry what it learned by meaning
(``brain/embodiment/change_body.py``).

**Where the figures come from.** ``world.bodies`` when it is installed (it is
authoritative; ``tests/test_body_change.py`` checks this table against it); otherwise the
two bodies here (``KNOWN``), copied from the same files, so a brain can change bodies on
a checkout that does not have the world's body files yet.

The descriptor reaches three places (``docs/body-change.md``): the motor cortex's state,
the cerebellum's forward model (its context, and a gain on the efference copy), and the
body's own token in the workspace (the scene cortex's proprioception) — what its self
knows of the body it is in. Each starts at zero weight, so a brain made before the
descriptor existed acts exactly as it did until it learns what its body changes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

#: The descriptor's entries, in order (append only: a checkpoint's weights are indexed by it).
FIGURES: Tuple[str, ...] = (
    "eye_height", "height", "reach", "walk_speed", "back_speed", "strafe_speed", "turn_rate",
    "gaze_yaw_limit", "gaze_pitch_limit", "hands", "mass", "hand_payload", "skill_seconds",
    "grasp", "battery", "robot",
)
SENSES: Tuple[str, ...] = ("vision", "depth", "hearing", "touch", "battery", "temperature")
DESCRIPTOR: Tuple[str, ...] = FIGURES + tuple(f"sense_{s}" for s in SENSES)
#: Each figure's scale: the human adult body reads about 1 in each.
SCALE: Dict[str, float] = {
    "eye_height": 1.6, "height": 1.7, "reach": 1.1, "walk_speed": 1.4, "back_speed": 0.7,
    "strafe_speed": 0.8, "turn_rate": 2.0, "gaze_yaw_limit": 1.4, "gaze_pitch_limit": 1.2,
    "hands": 2.0, "mass": 70.0, "hand_payload": 25.0, "skill_seconds": 2.0, "grasp": 1.0,
    "battery": 1.0, "robot": 1.0,
}

#: The body every world so far gave it, and what a world says nothing about means.
DEFAULT = "human_adult"

#: The world-body interoceptive channels, and what each one is in a body of each kind.
FEEDS: Dict[str, Dict[str, str]] = {
    "human": {"energy": "food energy (hunger)", "rest": "rest (tiredness)",
              "warmth": "body warmth", "pain": "pain from bumps and falls",
              "health": "health"},
    # As the worlds and the robot bridge feed them (``world/sensors.py``: ``RobotBody.feel``,
    # ``Feeling``; ``docs/senses.md``, "How it is felt").
    "robot": {"energy": "battery charge",
              "rest": "rest (the need to sleep, from time awake; not a motor's heat)",
              "warmth": "the room's warmth, raised by hot actuators",
              "pain": "contact force past a body part's limit, and heat past 70 C",
              "health": "faults: an overheated part while it lasts, each fall once",
              # dedicated channels, where a brain's channel list has them (``ALIASES``)
              "battery": "battery charge", "temperature": "actuator temperatures"},
}
#: Dedicated channels a newer channel list may give a body, and the channel whose
#: meaning each takes over (``change_body`` copies the learned columns across).
ALIASES: Dict[str, str] = {"battery": "energy", "battery_charge": "energy",
                           "temperature": "warmth", "body_temperature": "warmth"}
#: What each kind of body senses when there is no body file's sensors to read.
DEFAULT_SENSES: Dict[str, Tuple[str, ...]] = {
    "human": ("vision", "hearing", "touch", "temperature"),
    "robot": ("vision", "depth", "hearing", "touch", "battery", "temperature"),
}

#: The bodies as the world's files give them (``world/bodies/*.json``), only the figures
#: the brain reads. Used when ``world.bodies`` is not installed.
KNOWN: Dict[str, Dict[str, object]] = {
    "human_adult": {
        "title": "a human adult body", "kind": "human", "look": "human",
        "height": 1.7, "eye_height": 1.6, "reach": 1.1, "walk_speed": 1.4, "back_speed": 0.7,
        "strafe_speed": 0.8, "turn_rate": 2.0, "gaze_yaw_limit": 1.4, "gaze_pitch_limit": 1.2,
        "hands": 1, "mass": 70.0, "hand_payload": 25.0, "skill_seconds": 0.0, "grasp": 1.0,
        "battery": False, "senses": ("vision", "hearing", "touch", "temperature"),
    },
    "optimus_like": {
        "title": "a humanoid robot body like Tesla's Optimus", "kind": "humanoid robot",
        "look": "robot",
        "height": 1.73, "eye_height": 1.6, "reach": 0.85, "walk_speed": 0.6, "back_speed": 0.3,
        "strafe_speed": 0.3, "turn_rate": 1.0, "gaze_yaw_limit": 1.2, "gaze_pitch_limit": 0.8,
        "hands": 2, "mass": 63.0, "hand_payload": 9.0,
        # the mean of its 21 timed skills (grab 2 s, put 1.5, ... get_up 8; go/stop excluded)
        "skill_seconds": 51.8 / 21, "grasp": 0.85, "battery": True,
        "senses": ("vision", "depth", "hearing", "touch", "battery", "temperature"),
    },
}


def _robot(kind: str, look: str) -> bool:
    return look == "robot" or "robot" in kind.lower()


def senses_of(sensors) -> Tuple[str, ...]:
    """The senses a body's sensors give it (a ``world.sensors.SensorSpec``, or anything
    with its parts), in ``SENSES`` order: what its body file's ``sensors`` section says,
    so another robot's file with no depth camera, or no microphones, tells the brain so.

    Every body sees (a camera with pixels), feels touch (contacts are reported whatever
    the touch model) and the warmth around it. It hears with microphones (none: deaf);
    it senses depth with a depth sensor (``active``, ``stereo``, or ``ideal`` in a
    sensor set of its own; the ideal set's exact depth buffer is the world's, given to a
    body that asks for it, not a sense the body has); it senses a battery when it has one
    (its body file's, or its sensors')."""
    camera = getattr(sensors, "camera", None)
    depth = str(getattr(getattr(sensors, "depth", None), "mode", "none") or "none")
    ideal = bool(getattr(sensors, "ideal", False))
    has = {
        "vision": camera is None or (int(getattr(camera, "width", 1)) > 0 and int(getattr(camera, "height", 1)) > 0),
        "depth": depth in ("active", "stereo") or (depth == "ideal" and not ideal),
        "hearing": int(getattr(getattr(sensors, "hearing", None), "microphones", 1) or 0) > 0,
        "touch": True,
        "battery": float(getattr(getattr(sensors, "battery", None), "capacity_wh", 0.0) or 0.0) > 0.0,
        "temperature": True,
    }
    return tuple(s for s in SENSES if has[s])


@dataclass(frozen=True)
class BodyDescriptor:
    """One body as the brain knows it: its figures in natural units, its senses, and
    what feeds each interoceptive channel."""

    name: str
    title: str
    kind: str
    figures: Tuple[Tuple[str, float], ...]
    senses: Tuple[str, ...]
    feeds: Tuple[Tuple[str, str], ...] = ()

    # ----------------------------------------------------------------- reading
    def figure(self, name: str) -> float:
        """One figure by name, in natural units (metres, seconds, radians)."""
        return dict(self.figures)[name]

    @property
    def robot(self) -> bool:
        """Whether this is a robot's body."""
        return bool(self.figure("robot"))

    def vector(self) -> List[float]:
        """The descriptor the brain reads: ``len(DESCRIPTOR)`` numbers, ~1 for a human."""
        values = dict(self.figures)
        out = [float(values[f]) / SCALE[f] for f in FIGURES]
        return out + [1.0 if s in self.senses else 0.0 for s in SENSES]

    def feeding(self) -> Dict[str, str]:
        """What feeds each interoceptive channel, by channel (a human's ``energy`` is food, a
        robot's its battery)."""
        return dict(self.feeds)

    # --------------------------------------------------------------- the motion
    def gains(self, native: "BodyDescriptor") -> Dict[str, float]:
        """How much of a command this body does, against the body a world natively moves
        (``BodiedWorld``): forward, back, strafe and turn as ratios of speeds."""
        return {
            "forward": self.figure("walk_speed") / native.figure("walk_speed"),
            "back": self.figure("back_speed") / native.figure("back_speed"),
            "strafe": self.figure("strafe_speed") / native.figure("strafe_speed"),
            "turn": self.figure("turn_rate") / native.figure("turn_rate"),
        }

    # ------------------------------------------------------------------ words
    def describe(self) -> str:
        """The body in one first-person-ready clause (no figure it does not have)."""
        f = dict(self.figures)
        hands = int(round(f["hands"]))
        bits = [f"eyes at {f['eye_height']:.2f} m", f"a reach of {f['reach']:.2f} m",
                f"walking {f['walk_speed']:.1f} m/s", f"turning {math.degrees(f['turn_rate']):.0f} "
                f"degrees a second", f"{'one hand' if hands == 1 else f'{hands} hands'}"]
        if f["skill_seconds"] > 0:
            bits.append(f"skills that take about {f['skill_seconds']:.0f} s and sometimes fail")
        if f["battery"]:
            bits.append("a battery")
        return f"{self.title} ({', '.join(bits)}; senses: {', '.join(self.senses)})"

    def as_dict(self) -> Dict[str, object]:
        """The body as a mapping, with its vector: what a checkpoint keeps of it (``body``,
        ``body_history``)."""
        return {"name": self.name, "title": self.title, "kind": self.kind,
                "figures": dict(self.figures), "senses": list(self.senses),
                "feeds": dict(self.feeds), "vector": self.vector()}

    @staticmethod
    def from_dict(data: Dict[str, object]) -> "BodyDescriptor":
        """A body as ``as_dict`` wrote it."""
        figures = dict(data["figures"])
        return BodyDescriptor(name=str(data["name"]), title=str(data.get("title", data["name"])),
                              kind=str(data.get("kind", "human")),
                              figures=tuple((f, float(figures[f])) for f in FIGURES),
                              senses=tuple(data.get("senses", ())),
                              feeds=tuple(dict(data.get("feeds", {})).items()))

    def differences(self, other: "BodyDescriptor") -> List[str]:
        """What changes from this body to ``other``, in words (for the record)."""
        mine, theirs = dict(self.figures), dict(other.figures)
        out = []
        for name in FIGURES:
            a, b = mine[name], theirs[name]
            if abs(a - b) > 1e-9:
                out.append(f"{name.replace('_', ' ')} {a:g} -> {b:g}")
        gained = [s for s in other.senses if s not in self.senses]
        lost = [s for s in self.senses if s not in other.senses]
        if gained:
            out.append("senses gained: " + ", ".join(gained))
        if lost:
            out.append("senses lost: " + ", ".join(lost))
        return out


# ---------------------------------------------------------------------- loading
def _from_figures(name: str, data: Dict[str, object]) -> BodyDescriptor:
    kind, look = str(data.get("kind", "human")), str(data.get("look", "human"))
    robot = _robot(kind, look)
    figures = {f: float(data[f]) for f in FIGURES if f not in ("battery", "robot")}
    figures["battery"] = 1.0 if data.get("battery") else 0.0
    figures["robot"] = 1.0 if robot else 0.0
    senses = tuple(data.get("senses") or DEFAULT_SENSES["robot" if robot else "human"])
    feeds = FEEDS["robot" if robot else "human"]
    return BodyDescriptor(name=name, title=str(data.get("title") or name), kind=kind,
                          figures=tuple((f, figures[f]) for f in FIGURES), senses=senses,
                          feeds=tuple(feeds.items()))


def from_spec(spec) -> BodyDescriptor:
    """A ``world.bodies.BodySpec`` (or anything with its fields) as the brain knows it."""
    skills = {k: float(v) for k, v in (getattr(spec, "skills", None) or {}).items()}
    timed = [v for k, v in skills.items() if v > 0 and k not in ("go", "stop")]
    grasp = getattr(spec, "grasp", None) or {}
    data = {f: getattr(spec, f) for f in FIGURES if f not in ("skill_seconds", "grasp",
                                                              "battery", "robot")}
    senses = getattr(spec, "senses", None)
    if not senses and callable(getattr(spec, "sensor_spec", None)):
        senses = senses_of(spec.sensor_spec())         # the body file's sensors decide
    data.update(skill_seconds=sum(timed) / len(timed) if timed else 0.0,
                grasp=float(dict(grasp).get("default", 1.0)),
                battery=bool(getattr(spec, "battery", None)),
                kind=getattr(spec, "kind", "human"), look=getattr(spec, "look", "human"),
                senses=senses)
    name = str(spec.name)
    data["title"] = KNOWN.get(name, {}).get("title") or str(getattr(spec, "title", "") or name)
    return _from_figures(name, data)


def known() -> List[str]:
    """Every body it can be given: the world's files when they are here, else ``KNOWN``."""
    try:
        from world.bodies import available_bodies
        return sorted(set(available_bodies()) | set(KNOWN))
    except ImportError:
        return sorted(KNOWN)


Body = Union[str, BodyDescriptor, object, None]


def load(body: Body = None) -> BodyDescriptor:
    """The descriptor of ``body``: a name (``human_adult``, ``optimus_like``, a body file),
    a ``world.bodies.BodySpec``, a descriptor (returned as is), or None (the default)."""
    if isinstance(body, BodyDescriptor):
        return body
    if body is not None and not isinstance(body, str):
        return from_spec(body)
    name = str(body or DEFAULT)
    try:
        from world.bodies import load_body
    except ImportError:
        load_body = None
    if load_body is not None:
        try:
            return from_spec(load_body(name))
        except ValueError:
            if name not in KNOWN:
                raise
    if name not in KNOWN:
        raise ValueError(f"no body called {name!r} (one of {', '.join(known())})")
    return _from_figures(name, KNOWN[name])


HUMAN = _from_figures(DEFAULT, KNOWN[DEFAULT])


def human_vector() -> List[float]:
    """The human body's descriptor vector."""
    return HUMAN.vector()


def of(thing) -> BodyDescriptor:
    """The body ``thing`` gives a being: a ``BodiedWorld`` (or any world, or being, that
    says which body it moves: ``body`` / ``body_spec``); the human body otherwise."""
    for attribute in ("body_descriptor", "body", "body_spec"):
        value = getattr(thing, attribute, None)
        if value is None or callable(value):
            continue
        if isinstance(value, BodyDescriptor):
            return value
        if isinstance(value, str) or hasattr(value, "eye_height"):
            try:
                return load(value)
            except ValueError:
                continue
    return HUMAN


def descriptor_tensor(body: Optional[Body], batch: int, device=None, dtype=None):
    """``[batch, len(DESCRIPTOR)]`` for ``body`` (the human body when None)."""
    import torch

    row = torch.tensor(load(body).vector() if body is not None else HUMAN.vector(),
                       device=device, dtype=dtype or torch.float32)
    return row.unsqueeze(0).expand(batch, -1).contiguous()
