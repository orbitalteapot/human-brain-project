"""What a robot body must offer the bridge: skills to command, senses to read.

``RobotDriver`` is the one interface between the bridge (``bridge.py``) and a body —
the simulated one (``sim_driver.py``), a ROS 2 humanoid (``ros2_driver.py``), or a
manufacturer's own SDK behind a driver written for it. The brain never sees it: the
bridge turns the brain's ``world.api.Action`` into the ``Skill``\\ s below and the
driver's ``Sensing`` into the contract's ``Observation``; the hard safety layer
(``safety.py``) sits between the bridge and the driver and sees every command and
every reading.

Control is at the **skill level**: "walk to the cup", "grasp the cup", "open the
door", "sit", not joint torques. A skill takes time and can fail; a driver starts it
(``start``), reports how it ended (``poll``) and stops everything at once (``stop``).
The only continuous command is ``walk`` — a body velocity held for a short time and
then dropped by the driver itself — because the brain's locomotion (forward, strafe,
turn) is decided anew every tick.

Frames and units: metres, seconds, radians, newtons, kilograms, degrees Celsius.
``Pose`` is in the home's map frame (x east, y north, heading from +x, counter-
clockwise). Body velocities are in the body frame (x ahead, y to the left).
Detections are egocentric like ``world.api.Seen``: relative to where the camera
(head) looks, bearing positive to the left, elevation positive up.

**What a driver must guarantee** (the bridge and the safety layer rely on it; a
manufacturer's interface must provide each, see ``docs/robot.md``):

* ``stop`` is safe to call from any thread at any time, returns quickly and leaves
  the body standing still and balanced (a controlled stop, not a power cut);
* ``walk`` velocities expire by themselves (``ttl``) on the robot, so a crashed brain
  process cannot leave the body walking;
* ``heartbeat(deadline)`` renews a deadman on the robot: if it is not renewed within
  ``deadline`` seconds the robot stops by itself, whatever this process does;
* ``limit`` is honoured by every skill (speed, turn rate, acceleration, grip force);
* the hardware emergency stop is read by ``estop()`` and cuts motion on the robot
  without any help from this code — this code only reacts to it as well.
"""

from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..api import Heard, Sound

#: The skills a body can be asked for. ``walk`` is a velocity held for ``ttl``;
#: ``rest`` lowers the body into its resting posture (seated on its dock or a bed's
#: edge, motors relaxed) — what "lie down" means for a humanoid that should not lie on
#: the floor; ``touch`` reaches until the hand meets the target, lightly.
SKILLS: Tuple[str, ...] = (
    "walk", "walk_to", "turn", "look_at", "reach", "grasp", "release", "place", "touch",
    "open", "close", "sit", "stand", "rest", "gesture", "say", "play_audio", "stop",
)
#: Skills that move the base (the legs).
LOCOMOTION = ("walk", "walk_to", "turn")
#: Skills that move an arm or a hand.
MANIPULATION = ("reach", "grasp", "release", "place", "touch", "open", "close", "gesture")
#: Skills that change posture (the whole body).
POSTURE = ("sit", "stand", "rest")
#: How skills share the body: a new skill on a channel replaces the one running there.
CHANNEL = {**{s: "base" for s in LOCOMOTION}, **{s: "arm" for s in MANIPULATION},
           **{s: "base" for s in POSTURE}, "look_at": "head", "say": "voice",
           "play_audio": "voice", "stop": "all"}

_ids = itertools.count(1)


@dataclass
class Pose:
    """Where the body is in the home's map frame."""

    x: float = 0.0
    y: float = 0.0
    heading: float = 0.0
    z: float = 0.0


@dataclass
class Target:
    """What a skill acts on, as the bridge knows it."""

    id: str                                       # the id the being knows (``Seen.id``)
    kind: str = ""
    position: Optional[Tuple[float, float, float]] = None   # map frame, if known
    native: Optional[str] = None                  # the driver's own id for it, if any
    name: str = ""                                # a person's name, if known
    person: bool = False                          # a person or an animal: a body to keep safe


@dataclass
class Skill:
    """One command to the body."""

    name: str                                     # one of ``SKILLS``
    target: Optional[Target] = None
    pose: Optional[Pose] = None                   # walk_to a place instead of a thing
    velocity: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # walk: vx, vy (m/s), wz (rad/s)
    ttl: float = 0.5                              # walk: seconds the velocity is held
    angle: float = 0.0                            # turn: radians, positive left
    head: Optional[Tuple[float, float]] = None    # look_at: head yaw, pitch (body frame)
    force: float = 0.0                            # grasp/touch/open: newtons (0: the default)
    text: str = ""                                # say: the words; gesture: its name
    pcm: Optional[bytes] = None                   # play_audio: PCM16 mono
    rate: int = 16000
    speed: float = 1.0                            # fraction of the allowed speed
    origin: str = "being"                         # being | script | safety
    id: str = field(default_factory=lambda: f"k{next(_ids)}")

    @property
    def channel(self) -> str:
        """The part of the body this skill occupies (``CHANNEL``; an unknown skill takes the arm)."""
        return CHANNEL.get(self.name, "arm")


@dataclass
class SkillResult:
    """How a skill ended (or that it is still going)."""

    id: str
    name: str
    status: str                                   # running | succeeded | failed | refused | cancelled
    reason: str = ""
    target: Optional[str] = None                  # the being's id of the target
    seconds: float = 0.0                          # how long it ran


@dataclass
class Detection:
    """One thing a detector found in a camera frame (or the robot reported)."""

    kind: str
    confidence: float = 1.0
    box: Optional[Tuple[float, float, float, float]] = None   # left, top, right, bottom in 0..1
    bearing: Optional[float] = None               # if already known (else from the box)
    elevation: Optional[float] = None
    distance: Optional[float] = None              # metres (else from the depth frame)
    size: float = 0.0
    color: Tuple[float, float, float] = (0.5, 0.5, 0.5)
    name: str = ""                                # a person recognised by an enrolment
    track: Optional[str] = None                   # a detector's own stable id, if it has one
    native: Optional[str] = None                  # the driver's id for it (a simulator's truth)
    state: Dict[str, object] = field(default_factory=dict)
    reflection: bool = False
    marks: List[str] = field(default_factory=list)
    # A person's face in the frame, when the detector found one (left, top, right, bottom
    # in 0..1 of the colour frame): only a face turned towards the camera has one. The
    # people memory looks there (``Seen.face``, ``brain/memory/faces.py``).
    face: Optional[Tuple[float, float, float, float]] = None


@dataclass
class CameraFrame:
    """One colour frame and its aligned depth, as the head camera took them."""

    color: Optional[bytes] = None                 # RGB8, height x width x 3
    width: int = 0
    height: int = 0
    depth: Optional[object] = None                # numpy float32 metres, height x width (0/NaN: none)
    hfov: float = 1.5708                          # horizontal field of view, radians
    vfov: float = 1.5708
    head: Tuple[float, float] = (0.0, 0.0)        # head yaw, pitch (body frame) when taken
    stamp: float = 0.0
    truth: List[object] = field(default_factory=list)   # simulated only: what is really in view


@dataclass
class AudioChunk:
    """What the microphones took in since the last reading."""

    pcm: Optional[bytes] = None                   # PCM16 mono, if the driver gives raw sound
    rate: int = 16000
    loudness: float = 1.0
    words: List[Heard] = field(default_factory=list)   # already transcribed (simulator, onboard ASR)
    sounds: List[Sound] = field(default_factory=list)


@dataclass
class Contact:
    """A touch on the body's surface (skin, bumper, a hand's sensors, a joint's torque)."""

    link: str                                     # torso, left_hand, right_foot, bumper, ...
    force: float = 0.0                            # newtons
    other: Optional[str] = None                   # what it touched (driver's id), if known
    person: bool = False                          # it was a person or an animal
    expected: bool = False                        # a hand closing on what it grasps


@dataclass
class Person:
    """A body near the robot, from a sensor that sees all round (lidar legs, radar)."""

    bearing: float                                # body frame, positive left
    distance: float                               # metres, centre to centre
    native: Optional[str] = None
    kind: str = "person"


@dataclass
class Sensing:
    """Everything the body senses at one moment. A driver fills what it has; the rest
    keeps its default and the bridge and the safety layer treat it as unknown."""

    stamp: float = 0.0                            # monotonic seconds
    pose: Pose = field(default_factory=Pose)
    velocity: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # measured vx, vy, wz (body frame)
    head: Tuple[float, float] = (0.0, 0.0)        # head yaw, pitch (body frame)
    posture: str = "standing"                     # standing | sitting | resting | fallen
    camera: Optional[CameraFrame] = None
    audio: Optional[AudioChunk] = None
    detections: Optional[List[Detection]] = None  # if the robot runs a detector itself
    people: Optional[List[Person]] = None         # None: the body has no all-round people sensor
    contacts: List[Contact] = field(default_factory=list)
    holding: Optional[str] = None                 # driver's id of what is in its hand
    payload: float = 0.0                          # kg in the hand (wrist force sensing)
    grip_force: float = 0.0                       # newtons the hand is closing with
    battery: float = 1.0                          # 0 empty .. 1 full
    charging: bool = False
    temperatures: Dict[str, float] = field(default_factory=dict)   # motor/board -> deg C
    ambient: Optional[float] = None               # deg C around it, if measured
    faults: List[str] = field(default_factory=list)
    estop: bool = False                           # the hardware emergency stop is pressed
    reset: bool = False                           # a person pressed the robot's resume button
    clock: Optional[float] = None                 # hours of the day (a simulator's), else the machine's
    day: Optional[int] = None


class RobotDriver:
    """A body. Subclasses implement ``connect``, ``sense``, ``start``, ``poll``, ``stop`` (and
    ``disconnect`` if there is more to it); the rest have safe defaults. Every method may be called
    from the bridge's thread; ``stop``, ``estop`` and ``heartbeat`` also from the safety watchdog's."""

    name = "robot"
    #: The skills this body can do (a subset of ``SKILLS``); others are refused.
    capabilities: Tuple[str, ...] = SKILLS
    #: Whether ``wait`` steps a simulated world (True) or lets real time pass (False).
    simulated = False

    # -------------------------------------------------------------- lifecycle
    def connect(self) -> None:                                     # pragma: no cover
        """Open the connection to the body (a simulator's world, a robot's middleware)."""
        raise NotImplementedError

    def disconnect(self) -> None:
        """Close the connection; the default only stops all motion."""
        self.stop("disconnecting")

    # -------------------------------------------------------------- senses
    def sense(self) -> Sensing:                                    # pragma: no cover
        """The newest reading of every sensor. Words and sounds heard are given once:
        a second call returns only what was heard since the first."""
        raise NotImplementedError

    def estop(self) -> bool:
        """Whether the hardware emergency stop is pressed now (cheap; polled often). A driver
        that cannot read it now says pressed (``estop_known`` False)."""
        return False

    def estop_known(self) -> bool:
        """Whether ``estop`` reads the hardware now (a driver whose e-stop arrives as messages
        says False before the first and when they stop: ``ros2_driver``). The robot role does
        not serve a body whose e-stop it cannot read."""
        return True

    # -------------------------------------------------------------- skills
    def start(self, skill: Skill) -> None:                         # pragma: no cover
        """Begin a skill (do not wait for it). A skill on a busy channel replaces the
        one running there, which ends ``cancelled``."""
        raise NotImplementedError

    def poll(self) -> List[SkillResult]:                           # pragma: no cover
        """Skills that ended since the last call (and, optionally, ``running`` ones)."""
        raise NotImplementedError

    def stop(self, reason: str = "") -> None:                      # pragma: no cover
        """Stop all motion now: every skill ends ``cancelled``, the body stands still."""
        raise NotImplementedError

    def cancel(self, channel: str, reason: str = "") -> None:
        """Stop the skill on one channel (base, arm, head, voice); default: stop all."""
        self.stop(reason)

    def limit(self, speed: float, turn: float, acceleration: float, grip: float) -> None:
        """The most the body may do from now on (m/s, rad/s, m/s^2, N); every skill
        keeps to it."""

    def heartbeat(self, deadline: float) -> None:
        """Renew the robot's own deadman: it stops if not renewed within ``deadline``."""

    def wait(self, seconds: float) -> None:
        """Let a tick pass: real time for a real body; one simulated step for a
        simulated one."""
        time.sleep(max(float(seconds), 0.0))

    # ------------------------------------------------- the skills by name
    # Each starts its skill (``start``) and returns it at once; ``poll`` later says how it ended.
    def walk(self, vx: float, vy: float, wz: float, ttl: float = 0.5) -> Skill:
        """Hold a body velocity (``vx``, ``vy`` in m/s, ``wz`` in rad/s) for ``ttl`` seconds."""
        return self._go(Skill("walk", velocity=(vx, vy, wz), ttl=ttl))

    def walk_to(self, target: Optional[Target] = None, pose: Optional[Pose] = None,
                speed: float = 1.0) -> Skill:
        """Walk to a thing (``target``) or a place (``pose``) at a fraction of the allowed speed."""
        return self._go(Skill("walk_to", target=target, pose=pose, speed=speed))

    def turn(self, angle: float) -> Skill:
        """Turn on the spot by ``angle`` radians, positive to the left."""
        return self._go(Skill("turn", angle=angle))

    def look_at(self, target: Optional[Target] = None,
                head: Optional[Tuple[float, float]] = None) -> Skill:
        """Turn the head towards a thing, or to a head yaw and pitch (body frame)."""
        return self._go(Skill("look_at", target=target, head=head))

    def reach(self, target: Target) -> Skill:
        """Move a hand to the target without closing it."""
        return self._go(Skill("reach", target=target))

    def grasp(self, target: Target, force: float = 0.0) -> Skill:
        """Take hold of the target, closing with ``force`` newtons (0: the driver's default)."""
        return self._go(Skill("grasp", target=target, force=force))

    def release(self) -> Skill:
        """Open the hand and let go of what it holds."""
        return self._go(Skill("release"))

    def open(self, target: Target) -> Skill:
        """Open the target (a door, a drawer)."""
        return self._go(Skill("open", target=target))

    def close(self, target: Target) -> Skill:
        """Close the target."""
        return self._go(Skill("close", target=target))

    def sit(self, target: Optional[Target] = None) -> Skill:
        """Sit down, on the target when one is given."""
        return self._go(Skill("sit", target=target))

    def stand(self) -> Skill:
        """Stand up from sitting or resting."""
        return self._go(Skill("stand"))

    def say(self, text: str) -> Skill:
        """Speak the words aloud."""
        return self._go(Skill("say", text=text))

    def play_audio(self, pcm: bytes, rate: int = 16000) -> Skill:
        """Play PCM16 mono sound through the body's speaker."""
        return self._go(Skill("play_audio", pcm=pcm, rate=rate))

    def _go(self, skill: Skill) -> Skill:
        self.start(skill)
        return skill


def describe_skill(skill: Skill) -> str:
    """A short phrase for a skill, as the being reads it in its events."""
    target = skill.target
    what = ""
    if target is not None:
        what = "yourself" if target.kind == "self" else (
            target.name or (f"the {target.kind}" if target.kind else "it"))
    if skill.name == "gesture":
        verb = skill.text or "gesture"
        return f"{verb} at {what}" if what else verb
    with_target = {"walk_to": "walk to", "look_at": "look at", "reach": "reach for",
                   "grasp": "take hold of", "place": "put it on", "sit": "sit on", "rest": "rest on"}
    alone = {"walk": "walk", "walk_to": "walk there", "turn": "turn", "look_at": "look",
             "release": "let go", "sit": "sit down", "stand": "stand up", "rest": "rest",
             "say": "speak", "play_audio": "play a sound", "stop": "stop", "place": "put it down"}
    if what:
        return f"{with_target.get(skill.name, skill.name.replace('_', ' '))} {what}"
    return alone.get(skill.name, skill.name.replace("_", " "))
