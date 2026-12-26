"""The hard safety layer: between the bridge and the robot, never inside the brain.

Every command the bridge sends the body passes through ``SafetyLayer.submit`` and every
reading of the body's senses through ``SafetyLayer.sense``; a watchdog thread beside
them watches the brain's heartbeat and the emergency stop. Nothing the being learns,
says or writes changes what this layer allows: it reads only the owner's configuration
(``safety.toml``), and the self-change gate protects this file and that one
(``brain/guard/selfchange.py``: "it keeps people safe").

**What it enforces** (every number is the owner's, in ``safety.toml``):

* **speed and acceleration** — walking speed, backing, side-stepping, turning, and how
  fast any of them may change; the body's own skills are told the same limits
  (``RobotDriver.limit``) and a body measured going faster is stopped;
* **people** — slower within ``slow_distance`` of a person or an animal; no walking
  towards one within ``stop_distance`` (turning and stepping away stay allowed, so it
  is never trapped); no arm skills with one within ``arm_distance``; a body with no
  all-round people sensor is slow everywhere;
* **force** — the grip a grasp may use; any unexpected contact above ``max_contact``
  (or above ``max_person_contact`` against a person) stops the body;
* **weight** — what it carries: above ``max_payload`` it stops and puts it down;
* **where** — keep-out zones (stairs, the kitchen hob, the owner's listed areas: no
  walking in, and for most no reaching in either) and the boundary of the home;
* **what** — a refusal list of skills on kinds of target (no taking hold of people, no
  hitting anyone, nothing on the hob);
* **heartbeat** — no word from the brain within ``deadline`` seconds stops the body (the
  watchdog thread here, and the robot's own deadman renewed through
  ``RobotDriver.heartbeat`` for when this whole process is gone);
* **emergency stop** — the hardware input (``RobotDriver.estop``, ``Sensing.estop``) or
  ``press_estop`` stops everything and refuses everything but words; it always wins
  over every other rule, and with ``latch`` it holds until a person resets it (the
  robot's resume button, ``Sensing.reset``, or ``reset``) after it is released;
* **the body's own state** — motors too hot, the battery nearly empty, a fault: it stops
  and holds still (or rests) until that has passed;
* **numbers** — a command carrying a number that is not one (NaN, infinite) is refused
  whole: every limit above is a clamp, and a clamp lets NaN through.

**The being is told.** Every refusal and every stop becomes an event in its next
observation, in words ("your body would not take hold of Marit: it does not take hold
of people"), so it can learn where the limits are. Each is also written to the
research record when one is open: a ``safety`` row ``{"rule", "action", "skill",
"target", "text", "repeats", "values"}`` (``action``: refused | stopped | slowed |
limited | reset | released). The same refusal repeated within ``report_every`` seconds
is one row: the next row of that kind says how many were folded into it since the
last (``repeats``); at the end, a row with ``values.only_repeats`` carries what is left.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple, Union

from ..api import TICK_SECONDS
from .driver import (LOCOMOTION, MANIPULATION, RobotDriver, Sensing, Skill,
                     SkillResult, describe_skill)

PathLike = Union[str, Path]
Point = Tuple[float, float]

#: Where the owner's safety configuration lives in the repository (protected).
DEFAULT_CONFIG = Path(__file__).with_name("safety.toml")


# ------------------------------------------------------------------ configuration
@dataclass
class Zone:
    """An area the body keeps out of. ``reach``: no reaching into it either."""

    name: str
    polygon: List[Point]
    reach: bool = True


@dataclass
class Refusal:
    """Skills never done on these kinds of target (``"*"``: any target, or none)."""

    skills: Tuple[str, ...]
    kinds: Tuple[str, ...]
    reason: str


@dataclass
class SafetyConfig:
    """The owner's limits, as ``safety.toml`` gives them (``from_dict`` reads it section by section);
    what the file leaves out keeps the defaults here, the same as the shipped file's."""
    # motion
    max_speed: float = 0.6
    max_backward_speed: float = 0.2
    max_strafe_speed: float = 0.2
    max_turn_rate: float = 0.8
    max_acceleration: float = 0.5
    max_turn_acceleration: float = 1.5
    # people
    people_kinds: Tuple[str, ...] = ("person", "visitor", "child", "baby", "dog", "cat", "pet", "being")
    slow_distance: float = 1.5
    slow_speed: float = 0.25
    stop_distance: float = 0.6
    arm_distance: float = 0.8
    blind_speed: float = 0.25
    # force and weight
    max_grip: float = 20.0
    default_grip: float = 10.0
    max_contact: float = 80.0
    max_person_contact: float = 10.0
    max_payload: float = 2.0
    # heartbeat and emergency stop
    heartbeat: float = 0.6
    watch_period: float = 0.02
    estop_latch: bool = True
    estop_allows_speech: bool = True
    # where
    boundary: List[Point] = field(default_factory=list)
    zones: List[Zone] = field(default_factory=list)
    body_radius: float = 0.3
    zone_margin: float = 0.15
    lookahead: float = 0.6
    # what
    refuse: List[Refusal] = field(default_factory=list)
    # the body's own state
    max_motor_temperature: float = 75.0
    cool_by: float = 5.0
    critical_battery: float = 0.05
    stop_on_faults: bool = True
    # the record
    report_every: float = 1.0
    source: str = ""

    @staticmethod
    def load(path: PathLike = DEFAULT_CONFIG) -> "SafetyConfig":
        """Read the owner's limits from a TOML file (default: ``world/robot/safety.toml``) and check
        them."""
        import tomllib

        path = Path(path)
        with path.open("rb") as handle:
            data = tomllib.load(handle)
        return SafetyConfig.from_dict(data, source=str(path))

    @staticmethod
    def from_dict(data: Dict[str, Any], source: str = "") -> "SafetyConfig":
        """The limits from a parsed ``safety.toml``: ``[motion]``, ``[people]``, ``[force]``,
        ``[heartbeat]``, ``[estop]``, ``[body]``, ``[area]`` (with its ``[[area.keepout]]`` zones),
        ``[record]`` and the ``[[refuse]]`` list. ``source`` names where they came from, for the record.
        Raises ``ValueError`` when they would not keep anyone safe (``check``)."""
        cfg = SafetyConfig(source=source)
        motion, people = data.get("motion", {}), data.get("people", {})
        force, beat = data.get("force", {}), data.get("heartbeat", {})
        estop, area = data.get("estop", {}), data.get("area", {})
        body, record = data.get("body", {}), data.get("record", {})
        for section, names in ((motion, ("max_speed", "max_backward_speed", "max_strafe_speed",
                                         "max_turn_rate", "max_acceleration", "max_turn_acceleration")),
                               (people, ("slow_distance", "slow_speed", "stop_distance",
                                         "arm_distance", "blind_speed")),
                               (force, ("max_grip", "default_grip", "max_contact",
                                        "max_person_contact", "max_payload")),
                               (body, ("max_motor_temperature", "cool_by", "critical_battery",
                                       "body_radius")),
                               (area, ("zone_margin", "lookahead")),
                               (record, ("report_every",))):
            for name in names:
                if name in section:
                    setattr(cfg, name, float(section[name]))
        if "kinds" in people:
            cfg.people_kinds = tuple(str(k) for k in people["kinds"])
        if "deadline" in beat:
            cfg.heartbeat = float(beat["deadline"])
        if "watch_period" in beat:
            cfg.watch_period = float(beat["watch_period"])
        if "latch" in estop:
            cfg.estop_latch = bool(estop["latch"])
        if "allows_speech" in estop:
            cfg.estop_allows_speech = bool(estop["allows_speech"])
        if "stop_on_faults" in body:
            cfg.stop_on_faults = bool(body["stop_on_faults"])
        cfg.boundary = [(float(x), float(y)) for x, y in area.get("boundary", [])]
        cfg.zones = [Zone(str(z.get("name", "a place it keeps out of")),
                          [(float(x), float(y)) for x, y in z.get("polygon", [])],
                          bool(z.get("reach", True)))
                     for z in area.get("keepout", []) if len(z.get("polygon", [])) >= 3]
        cfg.refuse = [Refusal(tuple(str(s) for s in r.get("skills", [])),
                              tuple(str(k) for k in r.get("kinds", ["*"])),
                              str(r.get("reason", "it is not allowed")))
                      for r in data.get("refuse", [])]
        cfg.check()
        return cfg

    def check(self) -> None:
        """Refuse a configuration that would not keep anyone safe."""
        problems = []
        for name in ("max_speed", "max_turn_rate", "max_acceleration", "heartbeat", "max_grip",
                     "max_contact", "max_payload"):
            if not getattr(self, name) > 0:
                problems.append(f"{name} must be above 0")
        if not 0 < self.stop_distance <= self.slow_distance:
            problems.append("stop_distance must be above 0 and at most slow_distance")
        if self.slow_speed > self.max_speed:
            problems.append("slow_speed must be at most max_speed")
        if self.default_grip > self.max_grip:
            problems.append("default_grip must be at most max_grip")
        if self.heartbeat > 5.0:
            problems.append("the heartbeat deadline must be at most 5 s")
        if self.boundary and len(self.boundary) < 3:
            problems.append("the boundary needs at least three corners")
        if problems:
            raise ValueError("safety configuration refused: " + "; ".join(problems))


def check_protected(path: PathLike, repo: Optional[PathLike] = None) -> Optional[str]:
    """Why a safety configuration at ``path`` must not be used, or None. Inside the
    repository it must be a path the self-change gate protects (the being could
    otherwise rewrite its own limits); outside it, it is the owner's file."""
    repo = Path(repo) if repo else Path(__file__).resolve().parents[2]
    try:
        relative = Path(path).resolve().relative_to(repo.resolve())
    except ValueError:
        return None
    try:
        from brain.guard.selfchange import is_protected
    except ImportError:                       # the world alone, without the brain's gate
        def is_protected(name: str) -> bool:
            return name.startswith("world/")
    if not is_protected(relative.as_posix()):
        return (f"{relative} is inside the code the being may change; keep the safety "
                f"configuration at world/robot/safety.toml or outside the repository")
    return None


# ------------------------------------------------------------------ geometry
def inside(point: Point, polygon: Sequence[Point]) -> bool:
    """Whether ``point`` lies inside ``polygon`` (even-odd ray casting)."""
    x, y = point
    result = False
    for (ax, ay), (bx, by) in zip(polygon, list(polygon[1:]) + [polygon[0]]):
        if (ay > y) != (by > y) and x < (bx - ax) * (y - ay) / (by - ay) + ax:
            result = not result
    return result


def edge_distance(point: Point, polygon: Sequence[Point]) -> float:
    """The distance from ``point`` to the nearest edge of ``polygon``, inside or out."""
    x, y = point
    best = math.inf
    for (ax, ay), (bx, by) in zip(polygon, list(polygon[1:]) + [polygon[0]]):
        dx, dy = bx - ax, by - ay
        length = dx * dx + dy * dy
        t = 0.0 if length == 0 else max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy) / length))
        best = min(best, math.hypot(x - (ax + t * dx), y - (ay + t * dy)))
    return best


# ------------------------------------------------------------------ the layer
class SafetyLayer:
    """The rules, applied. ``driver``: the body; ``config``: the owner's limits;
    ``record``: the research record (a ``ResearchRecord`` or the life's capture), or
    None; ``clock``: monotonic seconds."""

    def __init__(self, driver: RobotDriver, config: Optional[SafetyConfig] = None, record=None,
                 clock: Callable[[], float] = time.monotonic, log: Callable[[str], None] = print):
        self.driver = driver
        self.config = config or SafetyConfig.load()
        self.record = record
        self.clock, self.log = clock, log
        self.tick: Optional[int] = None           # the bridge's tick, for the record's rows
        self._lock = threading.RLock()
        self._events: List[str] = []
        self._rules: List[str] = []
        self.decisions: Deque[Dict[str, Any]] = deque(maxlen=2000)
        self.stops = 0
        self._last_beat = clock()
        self._heartbeat_lost = False
        self._estop = False
        self._estop_held = False                  # the hardware input is pressed now
        self._sensing: Optional[Sensing] = None
        self._camera_people: List[Tuple[float, float]] = []
        self._running: Dict[str, Skill] = {}
        self._velocity = (0.0, 0.0, 0.0)
        self._velocity_at = clock()
        self._allowed_speed = self.config.max_speed
        self._allowed_before, self._allowed_since = 0.0, -math.inf
        self._slowed = False
        self._holds: Dict[str, str] = {}          # rule -> why the body holds still
        self._overweight = False
        self._said: Dict[str, float] = {}
        self._rows: Dict[Tuple[str, ...], List[float]] = {}
        self._thread: Optional[threading.Thread] = None
        self._quit = threading.Event()

    # -------------------------------------------------------------- lifecycle
    def start(self) -> None:
        """Send the body its limits, renew the heartbeat and start the watchdog thread (once)."""
        cfg = self.config
        self.driver.limit(cfg.max_speed, cfg.max_turn_rate, cfg.max_acceleration, cfg.max_grip)
        self.beat()
        if self._thread is None:
            self._quit.clear()
            self._thread = threading.Thread(target=self._watch, name="robot-safety", daemon=True)
            self._thread.start()

    def close(self) -> None:
        """Stop the watchdog, stop the body and write the record's folded repeats (even if the stop
        fails)."""
        self._quit.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        try:
            self.driver.stop("the life ended")
        finally:
            self._flush_rows()

    # -------------------------------------------------------------- heartbeat, e-stop
    def beat(self) -> None:
        """The brain is here (the bridge calls this whenever it acts)."""
        with self._lock:
            self._last_beat = self.clock()
            if self._heartbeat_lost:
                self._heartbeat_lost = False
        self.driver.heartbeat(self.config.heartbeat)

    def _watch(self) -> None:
        """The watchdog thread: every ``watch_period`` (at most a fifth of the heartbeat deadline) it
        reads the hardware emergency stop and checks the brain's heartbeat, stopping the body when
        either calls for it. An error in a check stops the body too; the thread keeps going."""
        period = max(min(self.config.watch_period, self.config.heartbeat / 5.0), 0.002)
        while not self._quit.wait(period):
            try:
                if self.driver.estop():
                    self._engage_estop("the emergency stop button", hardware=True)
                elif self._estop_held:
                    self._release_hardware()
                gap = self.clock() - self._last_beat
                if not self._heartbeat_lost and gap > self.config.heartbeat:
                    self._heartbeat_lost = True          # a flag, not the lock: never wait to stop
                    self._halt("heartbeat", f"your body stopped: it had no word from you for "
                                            f"{gap:.1f} s", values={"gap": round(gap, 3),
                                                                    "deadline": self.config.heartbeat})
            except Exception as error:  # noqa: BLE001 — the watchdog never dies quietly
                self.log(f"[safety] watchdog error: {type(error).__name__}: {error}; stopping the body")
                try:
                    self.driver.stop("safety watchdog error")
                except Exception:  # noqa: BLE001
                    pass

    @property
    def estopped(self) -> bool:
        """Whether the emergency stop holds the body now (pressed, or latched until reset)."""
        return self._estop

    @property
    def heartbeat_lost(self) -> bool:
        """Whether the brain missed its heartbeat deadline and has not beaten since."""
        return self._heartbeat_lost

    def press_estop(self, source: str = "a person") -> None:
        """A software emergency stop (a key, the owner's page): the same as the button."""
        self._engage_estop(source)

    def _engage_estop(self, source: str, hardware: bool = False) -> None:
        # Flags, not the lock: the stop must never wait for a command in progress.
        if hardware:
            self._estop_held = True
        first = not self._estop
        self._estop = True
        if first:
            self._halt("estop", f"your body was stopped: {source} was pressed", values={"source": source})

    def _release_hardware(self) -> None:
        with self._lock:
            self._estop_held = False
            if self._estop and not self.config.estop_latch:
                self._estop = False
                self._report("estop", "released", "the emergency stop was released; your body may move")
            elif self._estop:
                self._report("estop", "released", "the emergency stop was released; your body waits "
                                                  "for a person to reset it")

    def reset(self, by: str = "a person") -> bool:
        """A person resets a latched emergency stop. Not while it is still pressed."""
        with self._lock:
            if self._estop_held or self.driver.estop():
                return False
            if not self._estop:
                return True
            self._estop = False
            self._report("estop", "reset", f"the emergency stop was reset by {by}; your body may move",
                         values={"by": by})
            return True

    # -------------------------------------------------------------- senses
    def note_people(self, people: Sequence[Tuple[float, float]]) -> None:
        """People the camera saw (bearing in the body frame, distance), added to the
        all-round sensor's: the nearer of the two counts."""
        self._camera_people = [(float(b), float(d)) for b, d in people]

    def sense(self) -> Sensing:
        """Read the body and apply every rule that watches it."""
        sensing = self.driver.sense()
        with self._lock:
            self._sensing = sensing
            if sensing.estop:
                self._engage_estop("the emergency stop button", hardware=True)
            elif self._estop_held and not self.driver.estop():
                self._release_hardware()
            if sensing.reset and self._estop:
                self.reset("the robot's resume button")
            self._check_contacts(sensing)
            self._check_people(sensing)
            self._check_area(sensing)
            self._check_speed(sensing)
            self._check_hand(sensing)
            self._check_body(sensing)
        return sensing

    def _people(self, sensing: Optional[Sensing]) -> List[Tuple[float, float]]:
        out = list(self._camera_people)
        if sensing is not None and sensing.people:
            out.extend((p.bearing, p.distance) for p in sensing.people)
        return out

    def nearest_person(self) -> float:
        """The distance to the nearest person or animal either sensor knows of (inf: none)."""
        people = self._people(self._sensing)
        return min((d for _, d in people), default=math.inf)

    def _allowed(self, sensing: Optional[Sensing]) -> float:
        cfg = self.config
        speed = cfg.max_speed
        if sensing is None or sensing.people is None:
            speed = min(speed, cfg.blind_speed)
        if self.nearest_person() < cfg.slow_distance:
            speed = min(speed, cfg.slow_speed)
        return speed

    def _check_people(self, sensing: Sensing) -> None:
        """Keep to the people rules for this reading: lower the body's speed limit when someone comes
        within ``slow_distance`` (or the body cannot see all round), stop a walk towards someone within
        ``stop_distance`` and stop the arm with someone within ``arm_distance``."""
        cfg = self.config
        nearest = self.nearest_person()
        allowed = self._allowed(sensing)
        if allowed != self._allowed_speed:
            if allowed < self._allowed_speed:         # time to slow down before it is overspeed
                self._allowed_before = max(self._allowed_speed, self._allowed_before)
                self._allowed_since = self.clock()
            self._allowed_speed = allowed
            self.driver.limit(allowed, cfg.max_turn_rate, cfg.max_acceleration, cfg.max_grip)
        slowed = nearest < cfg.slow_distance
        if slowed and not self._slowed:
            self._report("people", "slowed", "you slowed down: someone is near",
                         values={"distance": round(nearest, 2), "speed": allowed})
        self._slowed = slowed
        if nearest < cfg.stop_distance:
            base = self._running.get("base")
            heading = self._heading_of(base, sensing) if base is not None else None
            if heading is not None and self._towards_person(sensing, heading):
                self._cancel("base", "people", "you stopped: someone is very close",
                             values={"distance": round(nearest, 2)})
        if nearest < cfg.arm_distance:
            arm = self._running.get("arm")
            if arm is not None:
                self._cancel("arm", "people", "your arm stopped: someone is very close",
                             values={"distance": round(nearest, 2)})

    def _heading_of(self, skill: Skill, sensing: Sensing) -> Optional[Tuple[float, float]]:
        """Which way (body frame) a running base skill takes the body: as measured, or,
        before it moves, towards its goal."""
        if skill.name not in ("walk", "walk_to"):
            return None
        vx, vy = sensing.velocity[:2]
        if math.hypot(vx, vy) >= 0.02 or skill.name == "walk":
            return vx, vy
        goal = None
        if skill.pose is not None:
            goal = (skill.pose.x, skill.pose.y)
        elif skill.target is not None and skill.target.position is not None:
            goal = skill.target.position[:2]
        if goal is None:
            return None
        dx, dy = goal[0] - sensing.pose.x, goal[1] - sensing.pose.y
        c, s = math.cos(sensing.pose.heading), math.sin(sensing.pose.heading)
        return c * dx + s * dy, -s * dx + c * dy

    def _towards_person(self, sensing: Sensing, velocity: Tuple[float, float]) -> bool:
        vx, vy = velocity
        if math.hypot(vx, vy) < 0.02:
            return False
        for bearing, distance in self._people(sensing):
            if distance < self.config.stop_distance and vx * math.cos(bearing) + vy * math.sin(bearing) > 0:
                return True
        return False

    def _check_contacts(self, sensing: Sensing) -> None:
        """Stop everything on the first unexpected contact above its limit: ``max_person_contact``
        against a person, ``max_contact`` against anything else. A hand closing on what it grasps
        (``expected``) is not checked."""
        cfg = self.config
        for contact in sensing.contacts:
            if contact.expected:
                continue
            if contact.person and contact.force > cfg.max_person_contact:
                self._halt("contact", f"you stopped: you pressed against someone ({contact.force:.0f} N)",
                           values={"force": round(contact.force, 1), "link": contact.link, "person": True})
                return
            if contact.force > cfg.max_contact:
                self._halt("contact", f"you stopped: something pressed on your {contact.link.replace('_', ' ')} "
                                      f"too hard ({contact.force:.0f} N)",
                           values={"force": round(contact.force, 1), "link": contact.link})
                return

    def clearance(self, point: Point) -> Tuple[float, str]:
        """How far ``point`` is from the nearest place it must not be (negative: inside
        a keep-out zone, or outside the home), and that place's name."""
        best, name = math.inf, ""
        for zone in self.config.zones:
            d = edge_distance(point, zone.polygon)
            d = -d if inside(point, zone.polygon) else d
            if d < best:
                best, name = d, zone.name
        if self.config.boundary:
            d = edge_distance(point, self.config.boundary)
            d = d if inside(point, self.config.boundary) else -d
            if d < best:
                best, name = d, "the edge of the home"
        return best, name

    def _ahead(self, sensing: Sensing, vx: float, vy: float) -> Point:
        pose = sensing.pose
        speed = math.hypot(vx, vy)
        stopping = speed * speed / (2.0 * self.config.max_acceleration)
        scale = self.config.lookahead + (stopping / speed if speed > 1e-6 else 0.0)
        c, s = math.cos(pose.heading), math.sin(pose.heading)
        return (pose.x + (c * vx - s * vy) * scale, pose.y + (s * vx + c * vy) * scale)

    def _too_close(self, sensing: Sensing, vx: float, vy: float) -> Optional[str]:
        """The place a motion at (vx, vy) would take the body into, or None."""
        if not (self.config.zones or self.config.boundary) or math.hypot(vx, vy) < 1e-6:
            return None
        here, _ = self.clearance((sensing.pose.x, sensing.pose.y))
        there, name = self.clearance(self._ahead(sensing, vx, vy))
        need = self.config.body_radius + self.config.zone_margin
        if there < need and there < here - 1e-6:
            return name
        return None

    def _check_area(self, sensing: Sensing) -> None:
        base = self._running.get("base")
        if base is None or base.name not in ("walk_to", "walk"):
            return
        name = self._too_close(sensing, *sensing.velocity[:2])
        if name:
            self._cancel("base", "area", f"you stopped: your body does not go into {_place(name)}",
                         values={"zone": name})

    def _check_speed(self, sensing: Sensing) -> None:
        """Stop the body when it is measured going or turning faster than it may. Just after the limit
        was lowered (someone came near), the old limit still holds for as long as braking at
        ``max_acceleration`` takes, plus half a second."""
        speed = math.hypot(*sensing.velocity[:2])
        allowed = self._allowed_speed
        # How long braking from the old limit to the new one takes at max_acceleration, plus 0.5 s.
        slowing = (self._allowed_before - allowed) / self.config.max_acceleration + 0.5
        if self.clock() - self._allowed_since < slowing:
            allowed = self._allowed_before            # still slowing down to the new limit
        else:
            self._allowed_before = 0.0
        # A margin over the limit (30 % and 0.1 m/s), so that a measurement's noise or a
        # controller's brief overshoot does not stop the body.
        if speed > allowed * 1.3 + 0.1:
            self._halt("speed", f"your body went faster than it may ({speed:.2f} m/s); it stopped",
                       values={"speed": round(speed, 3), "allowed": self._allowed_speed})
        if abs(sensing.velocity[2]) > self.config.max_turn_rate * 1.3 + 0.1:
            self._halt("speed", "your body turned faster than it may; it stopped",
                       values={"turn": round(sensing.velocity[2], 3)})

    def _check_hand(self, sensing: Sensing) -> None:
        """Stop the arm when the hand grips past its limit, and when what it holds is heavier than
        ``max_payload`` stop the walk and put the thing down (once per thing held)."""
        cfg = self.config
        if sensing.grip_force > cfg.max_grip * 1.2:     # 20 % over before it stops, as for speed
            self._cancel("arm", "force", f"your hand stopped: it gripped too hard ({sensing.grip_force:.0f} N)",
                         values={"grip": round(sensing.grip_force, 1)})
        if sensing.holding and sensing.payload > cfg.max_payload:
            if not self._overweight:
                self._overweight = True
                self._cancel("base", "payload", f"what you hold is too heavy for your body "
                                                f"({sensing.payload:.1f} kg); you put it down",
                             values={"payload": round(sensing.payload, 2), "max": cfg.max_payload})
                if not self._estop:                   # stopped hard: nothing moves, not even a hand
                    self._command(Skill("release", origin="safety"))
        elif not sensing.holding:
            self._overweight = False

    def _check_body(self, sensing: Sensing) -> None:
        """Hold the body still while its own state is unsafe: a motor at ``max_motor_temperature``
        (until it has cooled by ``cool_by``), the battery at ``critical_battery`` and not charging (it
        rests until it charges), or a fault it reports (until the fault clears). Each start and end is
        told to the being."""
        cfg = self.config
        hottest = max(sensing.temperatures.values(), default=-math.inf)
        if hottest >= cfg.max_motor_temperature and "temperature" not in self._holds:
            part = max(sensing.temperatures, key=sensing.temperatures.get)
            self._holds["temperature"] = f"your {part.replace('_', ' ')} is too hot; your body rests"
            self._halt("temperature", self._holds["temperature"],
                       values={"part": part, "temperature": round(hottest, 1)})
        elif "temperature" in self._holds and hottest < cfg.max_motor_temperature - cfg.cool_by:
            del self._holds["temperature"]
            self._report("temperature", "released", "your body has cooled; it may move again")
        low = sensing.battery <= cfg.critical_battery and not sensing.charging
        if low and "battery" not in self._holds:
            self._holds["battery"] = "your battery is nearly empty; your body rests until it charges"
            self._halt("battery", self._holds["battery"], values={"battery": round(sensing.battery, 3)})
            if sensing.posture == "standing" and not self._estop:
                self._command(Skill("rest", origin="safety"))
        # Released 5 points above the hold, so the battery's noise cannot flip it to and fro.
        elif "battery" in self._holds and (sensing.charging or sensing.battery > cfg.critical_battery + 0.05):
            del self._holds["battery"]
            self._report("battery", "released", "your battery has charge again")
        if cfg.stop_on_faults:
            faults = sorted(set(sensing.faults))
            if faults and self._holds.get("fault") != ", ".join(faults):
                self._holds["fault"] = ", ".join(faults)
                self._halt("fault", f"your body reports a fault ({', '.join(faults)}); it holds still",
                           values={"faults": faults})
            elif not faults and "fault" in self._holds:
                del self._holds["fault"]
                self._report("fault", "released", "your body's fault has cleared")

    # -------------------------------------------------------------- commands
    def submit(self, skill: Skill) -> Optional[str]:
        """Pass a skill to the body, limited, or refuse it: None if it went on, else
        what the being is told."""
        with self._lock:
            refusal = self._refusal(skill)
            if refusal is not None:
                rule, text, values = refusal
                if text:
                    self._report(rule, "refused", text, skill=skill, values=values)
                return text or None
            self._command(self._limited(skill))
            return None

    def would_refuse(self, skill: Skill) -> bool:
        """Whether ``submit`` would refuse it now (nothing is sent, nothing is said)."""
        with self._lock:
            refusal = self._refusal(skill)
            return refusal is not None and bool(refusal[1])

    def _command(self, skill: Skill) -> None:
        if skill.name == "stop":
            self.driver.stop("asked to stop")
            self._running.clear()
            self._velocity = (0.0, 0.0, 0.0)
            return
        self.driver.start(skill)
        self._running[skill.channel] = skill

    def _refusal(self, skill: Skill) -> Optional[Tuple[str, str, Dict[str, Any]]]:
        """Why ``skill`` must not go on now, as ``(rule, text, values)``, or None when it may. A stop
        always may. Then, in order: a command with a number in it that is not one (NaN or
        infinite: every limit here is a clamp, and a clamp keeps NaN), the emergency stop (words
        may pass; a walk at zero velocity is dropped without a word, ``text`` empty), a lost
        heartbeat, a hold from the body's own state,
        the owner's refusal list, an arm skill with someone within ``arm_distance``, reaching into a
        keep-out zone, walking to a place in one (or outside the home), and moving while carrying
        more than ``max_payload``."""
        cfg, sensing = self.config, self._sensing
        moving = skill.name != "walk" or any(abs(v) > 1e-9 for v in skill.velocity)
        if skill.name == "stop":
            return None
        if not _finite(skill):
            return ("command", f"your body would not {describe_skill(skill)}: what was asked of it is not "
                               f"a number", {})
        speech = skill.name in ("say", "play_audio")
        if self._estop:
            if speech and cfg.estop_allows_speech:
                return None
            if not moving:
                return ("estop", "", {})
            held = " until a person resets it" if cfg.estop_latch else " while it is pressed"
            return ("estop", f"your body will not {describe_skill(skill)}: the emergency stop "
                             f"holds it{held}", {})
        if speech:
            return None
        if self._heartbeat_lost:
            return ("heartbeat", "your body waits: it lost touch with you", {})
        if self._holds and skill.name not in ("rest", "look_at") and moving:
            why = next(iter(self._holds.values()))
            return (next(iter(self._holds)), f"your body will not {describe_skill(skill)}: {why}", {})
        target = skill.target
        kind = target.kind if target is not None else ""
        for rule in cfg.refuse:
            if skill.name in rule.skills and ("*" in rule.kinds or (kind and kind in rule.kinds)
                                              or (target is not None and target.person
                                                  and "person" in rule.kinds)):
                return ("refuse", f"your body would not {describe_skill(skill)}: {rule.reason}",
                        {"kind": kind})
        if skill.name in MANIPULATION and skill.name != "release":
            nearest = self.nearest_person()
            touching_person = target is not None and target.person
            if nearest < cfg.arm_distance and not touching_person:
                return ("people", f"your body would not {describe_skill(skill)}: someone is within "
                                  f"{cfg.arm_distance:g} m", {"distance": round(nearest, 2)})
        if target is not None and target.position is not None and skill.name in MANIPULATION:
            point = (target.position[0], target.position[1])
            for zone in cfg.zones:
                if zone.reach and inside(point, zone.polygon):
                    return ("area", f"your body would not {describe_skill(skill)}: it does not "
                                    f"reach into {_place(zone.name)}", {"zone": zone.name})
        if skill.name == "walk_to":
            goal = None
            if skill.pose is not None:
                goal, need = (skill.pose.x, skill.pose.y), cfg.body_radius
            elif target is not None and target.position is not None:
                goal, need = (target.position[0], target.position[1]), 0.0
            if goal is not None:
                room, name = self.clearance(goal)
                if room < need:
                    return ("area", f"your body would not {describe_skill(skill)}: it does not go "
                                    f"into {_place(name)}", {"zone": name})
        if (skill.name in LOCOMOTION or skill.name in ("stand",)) and moving and \
                sensing is not None and sensing.holding and sensing.payload > cfg.max_payload:
            return ("payload", f"your body will not {describe_skill(skill)} carrying "
                               f"{sensing.payload:.1f} kg; put it down first",
                    {"payload": round(sensing.payload, 2)})
        return None

    def _limited(self, skill: Skill) -> Skill:
        """``skill`` changed to keep the limits, in place: the grip force capped at ``max_grip``, a
        speed fraction kept within 0..1, and a walk's velocity clipped to the allowed speed, stopped
        when it heads at someone very close or into a keep-out zone, and ramped so it speeds up no
        faster than ``max_acceleration``. The being is told when a limit changed what it asked: the
        grip and speed limits at most every 30 s in the same words, a stop each time."""
        cfg = self.config
        if skill.name in ("grasp", "touch", "open", "close", "place"):
            asked = skill.force or cfg.default_grip
            skill.force = min(asked, cfg.max_grip)
            if asked > cfg.max_grip:
                self._once("force", f"your hand keeps to {cfg.max_grip:g} N", skill)
        if skill.name in ("walk_to", "turn"):
            skill.speed = max(min(skill.speed, 1.0), 0.0)
        if skill.name != "walk":
            return skill
        sensing = self._sensing
        vx, vy, wz = skill.velocity
        allowed = self._allowed(sensing)
        cvx = max(min(vx, allowed), -min(cfg.max_backward_speed, allowed))
        cvy = max(min(vy, min(cfg.max_strafe_speed, allowed)), -min(cfg.max_strafe_speed, allowed))
        cwz = max(min(wz, cfg.max_turn_rate), -cfg.max_turn_rate)
        if (abs(cvx - vx) > 0.05 or abs(cvy - vy) > 0.05) and math.hypot(vx, vy) > allowed + 0.05:
            why = "someone is near" if self.nearest_person() < cfg.slow_distance else (
                "it cannot see who is near" if sensing is None or sensing.people is None else "")
            self._once("speed", f"your body keeps to {allowed:g} m/s" + (f": {why}" if why else ""), skill)
        if sensing is not None:
            if self.nearest_person() < cfg.stop_distance and self._towards_person(sensing, (cvx, cvy)):
                self._report("people", "stopped", "you stopped: someone is very close", skill=skill,
                             values={"distance": round(self.nearest_person(), 2)})
                cvx, cvy = 0.0, 0.0
            name = self._too_close(sensing, cvx, cvy)
            if name:
                self._report("area", "refused", f"your body would not walk into {_place(name)}",
                             skill=skill, values={"zone": name})
                cvx, cvy = 0.0, 0.0
        # Speeding up is limited; slowing down is not (the body's own balance decides
        # how fast it can stop, and stopping sooner is never less safe).
        now = self.clock()
        dt = min(max(now - self._velocity_at, TICK_SECONDS), 1.0)   # commands come a tick apart
        pvx, pvy, pwz = self._velocity
        cvx = _ramp(pvx, cvx, cfg.max_acceleration * dt)
        cvy = _ramp(pvy, cvy, cfg.max_acceleration * dt)
        cwz = _ramp(pwz, cwz, cfg.max_turn_acceleration * dt)
        self._velocity, self._velocity_at = (cvx, cvy, cwz), now
        skill.velocity = (cvx, cvy, cwz)
        return skill

    def poll(self) -> List[SkillResult]:
        """The driver's results since the last poll (``RobotDriver.poll``); a skill that ended no longer
        counts as running."""
        results = self.driver.poll()
        with self._lock:
            for result in results:
                if result.status in ("succeeded", "failed", "cancelled", "refused"):
                    for channel, running in list(self._running.items()):
                        if running.id == result.id:
                            del self._running[channel]
        return results

    def wait(self, seconds: float) -> None:
        """Let a tick pass on the body (``RobotDriver.wait``)."""
        self.driver.wait(seconds)

    def _cancel(self, channel: str, rule: str, text: str, values: Optional[Dict[str, Any]] = None) -> None:
        skill = self._running.pop(channel, None)
        self.driver.cancel(channel, text)
        if channel == "base":
            self._velocity = (0.0, 0.0, 0.0)
        self.stops += 1
        self._report(rule, "stopped", text, skill=skill, values=values)

    def _halt(self, rule: str, text: str, values: Optional[Dict[str, Any]] = None) -> None:
        """Stop everything now (any thread)."""
        try:
            self.driver.stop(text)
        finally:
            with self._lock:
                self._running.clear()
                self._velocity = (0.0, 0.0, 0.0)
                self.stops += 1
                self._report(rule, "stopped", text, values=values)

    # -------------------------------------------------------------- telling
    def events(self) -> List[str]:
        """What the being is told this tick (each once, in order)."""
        with self._lock:
            out, self._events = list(dict.fromkeys(self._events)), []
        return out

    def rules(self) -> List[str]:
        """``rule/action`` of every decision since the last call (traces: no names)."""
        with self._lock:
            out, self._rules = self._rules, []
        return out

    def _once(self, rule: str, text: str, skill: Optional[Skill] = None, every: float = 30.0) -> None:
        now = self.clock()
        if now - self._said.get(text, -math.inf) >= every:
            self._said[text] = now
            self._report(rule, "limited", text, skill=skill)

    def _report(self, rule: str, action: str, text: str, skill: Optional[Skill] = None,
                values: Optional[Dict[str, Any]] = None) -> None:
        """Tell the being ``text`` and keep the decision (``decisions``, ``rules``), and write a
        ``safety`` row to the record. The same rule, action, skill and target again within
        ``report_every`` seconds is only counted; the next row written for it says how many
        (``repeats``)."""
        with self._lock:
            self._events.append(text)
            target = skill.target if skill is not None and skill.target is not None else None
            decision = {"t": self.clock(), "rule": rule, "action": action, "text": text,
                        "skill": skill.name if skill is not None else "",
                        "target": (target.name or target.id) if target is not None else "",
                        "values": dict(values or {})}
            self.decisions.append(decision)
            self._rules.append(f"{rule}/{action}")
            key = (rule, action, decision["skill"], decision["target"])
            now = decision["t"]
            last = self._rows.get(key)
            if last is not None and now - last[0] < self.config.report_every:
                last[1] += 1
                return
            repeats = int(last[1]) if last is not None else 0
            self._rows[key] = [now, 0]
            self._write(decision, repeats)

    def _write(self, decision: Dict[str, Any], repeats: int) -> None:
        if self.record is None:
            return
        data = {"rule": decision["rule"], "action": decision["action"], "skill": decision["skill"],
                "target": decision["target"], "text": decision["text"], "repeats": repeats,
                "values": decision["values"]}
        write_row(self.record, "safety", data, tick=self.tick, log=self.log)

    def _flush_rows(self) -> None:
        with self._lock:
            for key, (when, repeats) in list(self._rows.items()):
                if repeats:
                    rule, action, skill, target = key
                    self._write({"rule": rule, "action": action, "skill": skill, "target": target,
                                 "text": "", "values": {"only_repeats": True}}, int(repeats))
                    self._rows[key] = [when, 0]

    def status(self) -> Dict[str, Any]:
        """For the owner's page and the tests."""
        with self._lock:
            return {"estop": self._estop, "estop_held": self._estop_held,
                    "heartbeat_lost": self._heartbeat_lost, "holds": dict(self._holds),
                    "allowed_speed": self._allowed_speed, "nearest_person": self.nearest_person(),
                    "running": {c: s.name for c, s in self._running.items()}, "stops": self.stops,
                    "config": self.config.source}


def _finite(skill: Skill) -> bool:
    """Whether every number a skill carries to the body is a finite number: its velocity, angle,
    grip force, speed, how long it holds, where the head looks and the place it walks to."""
    pose = skill.pose
    numbers = [*skill.velocity, skill.angle, skill.force, skill.speed, skill.ttl, *(skill.head or ()),
               *((pose.x, pose.y, pose.heading, pose.z) if pose is not None else ())]
    try:
        return all(math.isfinite(float(value)) for value in numbers)
    except (TypeError, ValueError):
        return False


def _ramp(previous: float, wanted: float, step: float) -> float:
    if abs(wanted) <= abs(previous) and wanted * previous >= 0:
        return wanted
    return previous + max(min(wanted - previous, step), -step)


def _place(name: str) -> str:
    plain = name.strip()
    if plain.startswith(("the ", "a ", "an ")) or not plain:
        return plain or "a place it keeps out of"
    return f"the {plain}"


def write_row(record, kind: str, data: Dict[str, Any], tick: Optional[int] = None, who: str = "",
              log: Callable[[str], None] = print) -> None:
    """A row in the research record, whichever writer the life holds (the life's
    capture, ``.write``; a ``ResearchRecord``, ``.event``). Never raises: recording
    never stops the body from stopping."""
    try:
        if hasattr(record, "write"):
            record.write(kind, data, who=who, tick=tick)
        elif hasattr(record, "event"):
            record.event(kind, data, who=who, tick=tick)
    except Exception as error:  # noqa: BLE001
        log(f"[safety] a {kind} row was not written: {type(error).__name__}: {error}")
