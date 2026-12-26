"""The simulated body: a humanoid's skills and senses over the reference world.

``SimDriver`` is a ``RobotDriver`` whose body is an agent of ``world.World``. It is
how the bridge and the safety layer are tested end to end today, and the "sim" side
of the sim-to-real checks (``sim2real.py``). It behaves like a robot, not like the
reference world: the being gets no narration from it, only what a robot's sensors
give — a camera frame (and, for the stand-in detector, what is truly in view), words
and sounds from the microphones, the pose, contacts with their forces, what the hands
hold and how heavy it is, a battery, motor temperatures, faults, the emergency stop.

**Its body is a body file** (``world/bodies/<name>.json``, ``docs/body.md``; ``body``,
default ``optimus_like``), the same one the worlds give a being: the agent joins the
world in that body, so its size, eye height, reach (and how high), hands, what it can
lift and carry, its speeds and turn rate are the file's, and its skills are the world's
own (``world/skills.py``): each takes the file's time, a grasp holds with the file's
chance (by shape, size and weight), a door or lid may stick, a thing too far, too high
or too heavy is refused. Nothing of a body is set here: another robot is another file.
The owner's safety limits (``safety.toml``, ``limit``) stay the owner's and may be stricter
than the body.

**One battery.** Its battery is the world's: the one the reference world keeps for a body
whose file has a battery (``world/sensing.py``, ``RobotBody``: the file's capacity, the draw
of what it is doing and of what it carries). The driver reads it and keeps none of its
own, so the charge the bridge feels is the charge the world drains, charges at its charger
(the robot's dock: standing, sitting or resting still by it) and shuts the body down at.

A velocity (``walk``) is held only for its ``ttl``, and the body's own deadman stops it
when the heartbeat is not renewed in time — as a real robot's controller must. While the
hands work (a skill under way in the world), the legs hold still.

What it does not simulate (``docs/robot.md``): balance and falls from the legs
themselves, joint torques, depth images (detections carry their distance instead),
lighting on the camera beyond the reference world's, the microphone's raw sound
(words come transcribed). The dock is the world's charger, without docking itself.
"""

from __future__ import annotations

import heapq
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..api import TICK_SECONDS, Action
from ..bodies import BodySpec, load_body
from ..geometry import wrap as _wrap
from .driver import (AudioChunk, CameraFrame, Contact, Person, Pose, RobotDriver, Sensing, Skill,
                     SkillResult)

#: The body the simulated robot has unless its configuration names another
#: (``world/bodies/``; ``sim.toml``: ``body``).
DEFAULT_BODY = "optimus_like"
#: The robot's skills done by the world's verbs (``world/skills.py`` times them).
VERB_OF = {"grasp": "grab", "release": "drop", "place": "put", "touch": "touch", "open": "open",
           "close": "close", "sit": "sit", "stand": "stand", "rest": "lie"}
#: How fast the neck turns the head, rad/s (a body file has no figure for it yet).
NECK_SPEED = 1.5


@dataclass
class _Run:
    """One skill under way on the simulated body: the skill, the tick it started and how many ticks it
    has had, whether the world was given its verb (``applied``) and its world skill is watched
    (``watching``), a ``walk_to``'s route (``path``) and the progress mark that tells a blocked walk."""
    skill: Skill
    started: int                       # tick
    ticks: int = 0
    applied: bool = False
    path: List[Tuple[float, float]] = field(default_factory=list)
    last_progress: Tuple[int, float, float] = (0, 0.0, 0.0)
    before: object = None              # a turn: the heading to reach; a verb: what _judge checks after it
    watching: bool = False             # the world has had its verb: its skill is watched
    world_skill: object = None         # the world's skill doing it (skills.Skill), while it runs


class SimDriver(RobotDriver):
    """A humanoid in the reference world. ``world``: one to live in (else a new
    ``world.World`` from ``seed``, ``people``, ``start``); ``body``: its body file (a name
    in ``world/bodies/`` or a path; default ``optimus_like``) — its size, eye height,
    reach, hands, loads, speeds, skills and battery; ``at``: where it stands at first (x,
    y, heading); ``view``: camera frame size (0: no frames, only what is in view);
    ``battery``: its charge at first (0..1), set on the world's battery, which is the only
    one (``battery_level``); ``realtime``: let real time pass in ``wait`` (for visitors) or
    not (tests)."""

    name = "sim"
    simulated = True

    def __init__(self, world=None, seed: int = 0, people: bool = True, start: str = "08:00",
                 at: Optional[Tuple[float, float, float]] = None, view: int = 0,
                 body: "str | BodySpec" = DEFAULT_BODY, battery: float = 1.0,
                 people_range: float = 10.0, ambient: float = 22.0, realtime: bool = False):
        self.body = load_body(body)
        if world is None:
            from ..world import World

            world = World(seed=seed, people=people, start=start, eyes=view > 0,
                          view_size=max(view, 16), body=self.body)
        self.world = world
        self.at = at
        self.view = int(view)
        self.people_range, self.ambient = float(people_range), float(ambient)
        self.realtime = bool(realtime)
        self.eye_height = self.body.eye_height       # the head camera above the floor (perception)
        self.start_charge = min(max(float(battery), 0.0), 1.0)   # given to the world's battery at connect
        self.temperatures = {"leg_motors": ambient + 8.0, "arm_motors": ambient + 5.0}
        self.agent_name = "robot"
        self._lock = threading.RLock()
        self._runs: Dict[str, _Run] = {}
        self._results: List[SkillResult] = []
        self._velocity = (0.0, 0.0, 0.0)          # what the legs are doing now
        self._walk: Optional[Tuple[Tuple[float, float, float], float]] = None   # wanted, until (world s)
        # speed, turn, acceleration, grip: the body's own until the safety layer says (limit)
        self._limits = (self.body.walk_speed, self.body.turn_rate, 1.5, 40.0)
        self._deadman: Optional[float] = None
        self._audio_words: list = []
        self._audio_sounds: list = []
        self._events: List[str] = []              # the world's words for what the verbs did
        self._contacts: List[Contact] = []
        self._obs = None
        self.estop_pressed = False
        self._reset = False
        self.faults: List[str] = []
        self.commands: List[Skill] = []           # every skill started (tests, the owner's page)
        self.stops: List[Tuple[float, str]] = []  # (monotonic time, why) of every stop
        self.deadman_stops = 0

    # -------------------------------------------------------------- lifecycle
    def connect(self, name: str = "robot") -> None:
        """Join the world as ``name`` in the body file's body, give the world's battery its first
        charge, place the body at ``at``, size its camera and take the first observation."""
        self.agent_name = name
        self._obs = self.world.join(name, "being", body=self.body)      # the body file's body
        cell = self._cell()
        if cell is not None:                                  # its charge at first, on the one battery
            cell.soc = self.start_charge
        if self.at is not None:
            x, y, heading = self.at
            self.world.place_agent(name, x, y, heading)
        if self.view:
            self.world.set_view(name, self.view)
        self._obs = self.world.observe(name)
        self._take(self._obs)

    def disconnect(self) -> None:
        """Stop, then leave the world (leaving twice is harmless)."""
        self.stop("disconnecting")
        try:
            self.world.leave(self.agent_name)
        except Exception:  # noqa: BLE001 — leaving twice is fine
            pass

    def rename(self, new: str) -> None:
        """Call its agent ``new`` in the world too."""
        rename = getattr(self.world, "rename", None)
        if rename is not None:
            rename(self.agent_name, new)
        self.agent_name = new

    @property
    def agent(self):
        """Its agent in the world."""
        return self.world.agent(self.agent_name)

    # -------------------------------------------------------------- the one battery
    def _cell(self):
        """The world's battery for its body (``world.sensing``'s ``RobotBody``), or None
        when its body file has none."""
        from ..sensing import of

        try:
            senses = of(self.agent)
        except KeyError:                           # not in the world (yet, or any more)
            return None
        robot = getattr(senses, "robot", None)
        return robot if robot is not None and robot.has_battery else None

    @property
    def battery_level(self) -> float:
        """Its charge (0..1): the world's battery, the only one. A body without a battery
        reads full, as the worlds report it."""
        cell = self._cell()
        return float(cell.soc) if cell is not None else 1.0

    @property
    def charging(self) -> bool:
        """Whether the world's battery is charging (at its charger)."""
        cell = self._cell()
        return bool(cell.charging) if cell is not None else False

    # -------------------------------------------------------------- the owner's buttons
    def press_estop(self) -> None:
        """The robot's emergency stop button pressed: everything stops, and ``estop`` reads pressed
        until ``release_estop``."""
        self.estop_pressed = True
        self.stop("the emergency stop")

    def release_estop(self) -> None:
        """The button released; a latched safety layer still holds the body until a person resets it
        (``press_reset``)."""
        self.estop_pressed = False

    def press_reset(self) -> None:
        """A person presses the resume button: the next reading says so (``Sensing.reset``), once."""
        self._reset = True

    def estop(self) -> bool:
        """Whether the emergency stop button is pressed."""
        return self.estop_pressed

    # -------------------------------------------------------------- commands
    def limit(self, speed: float, turn: float, acceleration: float, grip: float) -> None:
        """The most the body may do from now on (``RobotDriver.limit``); ``_compose`` keeps the legs to
        it."""
        with self._lock:
            self._limits = (float(speed), float(turn), float(acceleration), float(grip))

    def heartbeat(self, deadline: float) -> None:
        """Renew the robot's own deadman for ``deadline`` seconds of real time (``wait`` checks it)."""
        self._deadman = time.monotonic() + float(deadline)

    def start(self, skill: Skill) -> None:
        """Begin a skill: refused while the emergency stop is pressed (words excepted). A walk is a
        velocity held until ``ttl`` seconds of world time pass; any other skill replaces the one on its
        channel and is carried out tick by tick in ``wait``."""
        with self._lock:
            self.commands.append(skill)
            if self.estop_pressed and skill.name not in ("say", "play_audio"):
                self._results.append(SkillResult(skill.id, skill.name, "refused", "the emergency stop is on",
                                                 _tid(skill)))
                return
            if skill.name == "stop":
                self.stop("asked to stop")
                return
            if skill.name == "walk":
                if "base" in self._runs:
                    self._end(self._runs["base"], "cancelled", "replaced")
                self._walk = (skill.velocity, self.world.seconds + skill.ttl)
                return
            channel = skill.channel
            if channel == "base":
                self._walk = None
            if channel in self._runs:
                self._end(self._runs[channel], "cancelled", "replaced")
            self._runs[channel] = _Run(skill, self.world.tick)
            if skill.name in ("walk_to",):
                self._plan(self._runs[channel])

    def stop(self, reason: str = "") -> None:
        """Stop all motion now: the walk and every running skill end ``cancelled``; the stop is kept in
        ``stops``."""
        with self._lock:
            self.stops.append((time.monotonic(), reason))
            self._walk = None
            self._velocity = (0.0, 0.0, 0.0)
            for run in list(self._runs.values()):
                self._end(run, "cancelled", reason or "stopped")

    def cancel(self, channel: str, reason: str = "") -> None:
        """Stop the skill on one channel (``all``: every one); cancelling the base stops the walk too."""
        with self._lock:
            if channel in ("base", "all"):
                self._walk = None
                self._velocity = (0.0, 0.0, 0.0)
            for name, run in list(self._runs.items()):
                if channel in (name, "all"):
                    self._end(run, "cancelled", reason or "stopped")

    def poll(self) -> List[SkillResult]:
        """The skills that ended since the last call."""
        with self._lock:
            out, self._results = self._results, []
        return out

    def _end(self, run: _Run, status: str, reason: str = "") -> None:
        if status == "cancelled" and run.world_skill is not None:
            try:
                agent = self.agent
            except KeyError:                       # it has left the world
                agent = None
            if agent is not None and agent.skill is run.world_skill:
                self.world.skills.cancel(agent)    # its controllers stop what they were doing
        self._runs.pop(run.skill.channel, None)
        self._results.append(SkillResult(run.skill.id, run.skill.name, status, reason, _tid(run.skill),
                                         seconds=run.ticks * TICK_SECONDS))

    # -------------------------------------------------------------- time
    def wait(self, seconds: float) -> None:
        """Let ``seconds`` of world time pass, a tick at a time: the deadman is checked, the skills
        become the world's action, the world steps, the skills' progress is judged and the motors warm.
        With ``realtime`` each tick also takes a tick of real time."""
        ticks = max(int(round(float(seconds) / TICK_SECONDS)), 1)
        for _ in range(ticks):
            began = time.monotonic()
            if self._deadman is not None and began > self._deadman:
                self.deadman_stops += 1
                self._deadman = None
                self.stop("the robot's own deadman: no heartbeat")
            with self._lock:
                action = self._compose()
                obs = self.world.act(self.agent_name, action)
                self._take(obs)
                self._progress(obs)
                self._live(TICK_SECONDS)
            if self.realtime:
                time.sleep(max(TICK_SECONDS - (time.monotonic() - began), 0.0))

    # -------------------------------------------------------------- the body moving
    def _compose(self) -> Action:
        """The world's ``Action`` for this tick from the skills under way: the walk's or the base
        skill's velocity (held still while the hands work), the arm's verb, the head's turn and the
        words. The legs keep to the owner's limits and the body file's speeds, and speed up no faster
        than the allowed acceleration."""
        agent = self.agent
        speed, turn, accel, _ = self._limits
        # The owner's limits, and never more than its legs can: the body file's figures.
        speed_limit, turn_limit = min(speed, agent.walk_speed), min(turn, agent.turn_rate)
        busy = agent.skill is not None             # its hands are at work: the legs hold still
        wanted = (0.0, 0.0, 0.0)
        if self._walk is not None:
            velocity, until = self._walk
            if self.world.seconds < until:
                wanted = velocity if not busy else wanted
            else:
                self._walk = None
        base = self._runs.get("base")
        verb, target, look, say = "none", None, (0.0, 0.0), None
        if base is not None:
            wanted, verb, target = self._base(base, agent, speed_limit, turn_limit)
        arm = self._runs.get("arm")
        if arm is not None and verb == "none":
            verb, target = self._arm(arm, agent)
        head = self._runs.get("head")
        if head is not None:
            look = self._head(head, agent)
        voice = self._runs.get("voice")
        if voice is not None:
            if voice.skill.name == "say":
                say = voice.skill.text[:200] or None
            self._end(voice, "succeeded")
        # The legs: limited speed, turn rate and speeding up, as the robot's controller.
        vx, vy, wz = wanted if not busy else (0.0, 0.0, 0.0)
        scale = min(1.0, speed_limit / max(math.hypot(vx, vy), 1e-9))
        vx, vy = vx * scale, vy * scale
        vx = max(min(vx, agent.walk_speed), -agent.back_speed)
        vy = max(min(vy, agent.strafe_speed), -agent.strafe_speed)
        wz = max(min(wz, turn_limit), -turn_limit)
        pvx, pvy, pwz = self._velocity
        step = accel * TICK_SECONDS
        vx = vx if abs(vx) <= abs(pvx) and vx * pvx >= 0 else pvx + max(min(vx - pvx, step), -step)
        vy = vy if abs(vy) <= abs(pvy) and vy * pvy >= 0 else pvy + max(min(vy - pvy, step), -step)
        self._velocity = (vx, vy, wz)
        forward = vx / agent.walk_speed if vx >= 0 else vx / agent.back_speed
        return Action(forward=max(min(forward, 1.0), -1.0), strafe=max(min(vy / agent.strafe_speed, 1.0), -1.0),
                      turn=max(min(wz / agent.turn_rate, 1.0), -1.0), look=look, verb=verb, target=target, say=say)

    def _goal(self, skill: Skill) -> Optional[Tuple[float, float]]:
        if skill.pose is not None:
            return skill.pose.x, skill.pose.y
        if skill.target is None:
            return None
        where = self._position_of(skill.target.native)
        if where is None and skill.target.position is not None:
            where = skill.target.position
        return None if where is None else (where[0], where[1])

    def _plan(self, run: _Run) -> None:
        """A route along the house's waypoints when walls stand in the way."""
        goal = self._goal(run.skill)
        if goal is None:
            return
        agent = self.agent
        start = (agent.x, agent.y)
        run.path = [goal]
        if not self.world.blockers.crossings(start, goal):
            return
        place = self.world.place
        points = dict(place.waypoints)
        links: Dict[str, List[str]] = {}
        for a, b in place.edges:
            links.setdefault(a, []).append(b)
            links.setdefault(b, []).append(a)

        def visible(p, q) -> bool:
            return not self.world.blockers.crossings(p, q)

        firsts = [w for w, p in points.items() if visible(start, p)]
        lasts = {w for w, p in points.items() if visible(p, goal)}
        if not firsts or not lasts:
            return
        frontier = [(math.dist(start, points[w]), w, [w]) for w in firsts]
        heapq.heapify(frontier)
        done = set()
        while frontier:
            cost, here, path = heapq.heappop(frontier)
            if here in done:
                continue
            done.add(here)
            if here in lasts:
                run.path = [points[w] for w in path] + [goal]
                return
            for nxt in links.get(here, []):
                if nxt not in done:
                    heapq.heappush(frontier, (cost + math.dist(points[here], points[nxt]), nxt, path + [nxt]))

    def _base(self, run: _Run, agent, speed_limit: float, turn_limit: float):
        """One tick of a base skill: ``turn`` towards its heading, ``sit``, ``stand`` and ``rest``
        through the world's verb, ``walk_to`` along its route, slowing as it arrives. Returns the
        velocity wanted, the verb and its target. A walk that has not moved for 15 ticks fails as
        blocked, and one past 90 s as too long."""
        skill = run.skill
        run.ticks += 1
        if skill.name == "turn":
            if run.before is None:
                run.before = agent.heading + skill.angle
            error = _wrap(run.before - agent.heading)
            if abs(error) < 0.06:                    # within about 3 degrees
                self._end(run, "succeeded")
                return (0.0, 0.0, 0.0), "none", None
            return (0.0, 0.0, math.copysign(min(turn_limit * skill.speed, abs(error) / TICK_SECONDS), error)), \
                "none", None
        if skill.name in ("sit", "stand", "rest"):
            return (0.0, 0.0, 0.0), *self._timed_verb(run, agent)
        # walk_to
        goal = self._goal(skill)
        if goal is None:
            self._end(run, "failed", "you do not know where that is")
            return (0.0, 0.0, 0.0), "none", None
        if run.path:
            run.path[-1] = goal                      # a moving target
        # A place is reached within 0.25 m; a thing within most of the arm's reach, so a hand can get to it.
        arrive = 0.25 if skill.pose is not None else max(agent.reach * 0.8, 0.5)
        if math.dist((agent.x, agent.y), goal) <= arrive:
            self._end(run, "succeeded")
            return (0.0, 0.0, 0.0), "none", None
        while len(run.path) > 1 and math.dist((agent.x, agent.y), run.path[0]) < 0.35:   # a waypoint passed
            run.path.pop(0)
        aim = run.path[0] if run.path else goal
        error = _wrap(math.atan2(aim[1] - agent.y, aim[0] - agent.x) - agent.heading)
        # Steer towards the next point; more than about 50 degrees off, turn on the spot first.
        wz = max(min(error * 2.5, turn_limit), -turn_limit)
        vx = speed_limit * skill.speed * max(0.0, math.cos(error)) if abs(error) < 0.9 else 0.0
        # It slows as it arrives, as a robot's navigation does: never faster than it can stop
        # in the way left (within its acceleration), so it does not run up to what it goes to.
        points = [(agent.x, agent.y)] + (run.path or [goal])
        left = sum(math.dist(a, b) for a, b in zip(points, points[1:])) - arrive
        vx = min(vx, max(math.sqrt(2.0 * self._limits[2] * max(left, 0.0)), 0.1))
        tick, x, y = run.last_progress
        if run.ticks - tick >= 15:
            if math.dist((x, y), (agent.x, agent.y)) < 0.05 and vx > 0:
                self._end(run, "failed", "your way was blocked")
                return (0.0, 0.0, 0.0), "none", None
            run.last_progress = (run.ticks, agent.x, agent.y)
        if run.ticks * TICK_SECONDS > 90.0:
            self._end(run, "failed", "it took too long")
            return (0.0, 0.0, 0.0), "none", None
        return (vx, 0.0, wz), "none", None

    def _timed_verb(self, run: _Run, agent) -> Tuple[str, Optional[str]]:
        """A skill its own controllers carry out: the world's verb, which its body takes
        the body file's time over and may fail (out of reach, too heavy, a grasp that
        slips, a door that sticks). Given once the body is free; judged when the world's
        skill is over (``_progress``)."""
        skill = run.skill
        if run.applied:
            return "none", None
        if agent.skill is not None or agent.queued is not None:
            return "none", None                    # still doing something else: it waits
        run.applied = True
        run.before = self._state_of(skill, agent)
        native = skill.target.native if skill.target is not None else None
        if skill.name == "touch" and skill.target is not None and skill.target.kind == "self":
            native = skill.target.id
        if skill.name == "gesture":
            return (skill.text if skill.text in ("wave", "point") else "wave"), native
        return VERB_OF[skill.name], native

    def _state_of(self, skill: Skill, agent):
        native = skill.target.native if skill.target is not None else None
        _, obj = self.world.resolve(agent, native) if native else (None, None)
        return {"held": {h for h in (agent.holding, agent.left) if h}, "posture": agent.posture,
                "open": getattr(obj, "open", None) if obj is not None else None}

    def _judge(self, run: _Run, agent) -> None:
        """End a skill whose world verb is over: succeeded when the world shows what it was for (more
        held after a grasp, less after a release or a place, a door open or closed, the posture asked
        for, a touch the world said nothing against), else failed with the world's words for why."""
        skill, before = run.skill, run.before
        after = self._state_of(skill, agent)
        said = next((e for e in self._events if not e.startswith(("you picked", "you put", "you opened",
                                                                    "you closed", "you sat", "you lay",
                                                                    "you stood", "you touched",
                                                                    "you dropped"))), "")
        ok = {"grasp": bool(after["held"] - before["held"]),
              "release": after["held"] < before["held"], "place": after["held"] < before["held"],
              "open": after["open"] is True, "close": after["open"] is False,
              "sit": agent.posture == "sitting", "stand": agent.posture == "standing",
              "rest": agent.posture == "lying", "touch": not said, "gesture": True,
              "reach": True}.get(skill.name, True)
        self._end(run, "succeeded" if ok else "failed", "" if ok else (said or "it did not work"))

    def _arm(self, run: _Run, agent) -> Tuple[str, Optional[str]]:
        """One tick of an arm skill: ``reach`` waits the body's time for a touch, then succeeds when the
        thing is within reach and not too high; the others go to the world as its verb
        (``_timed_verb``)."""
        run.ticks += 1
        skill = run.skill
        if skill.name == "reach":
            # The arm reaching out takes as long as a touch, in this body.
            if run.ticks * TICK_SECONDS + 1e-9 < self.body.seconds("touch"):
                return "none", None
            native = skill.target.native if skill.target is not None else None
            kind, obj = self.world.resolve(agent, native) if native else (None, None)
            if kind is None:
                self._end(run, "failed", "you reach for nothing")
            else:
                distance, angle = self.world.reach(agent, kind, obj)
                high = kind == "thing" and self.body.reach_high is not None and obj.held_by != agent.id \
                    and self.world.thing_position(obj)[2] > self.body.reach_high
                ok = distance <= agent.reach and angle <= agent.reach_angle and not high
                self._end(run, "succeeded" if ok else "failed",
                          "" if ok else ("it is too high to reach" if high else "it is too far to reach"))
            return "none", None
        return self._timed_verb(run, agent)

    def _head(self, run: _Run, agent) -> Tuple[float, float]:
        """One tick of turning the head towards ``head``'s angles or the target, within the neck's
        limits and at most ``NECK_SPEED``. Returns the change of gaze for the world's ``look``; the
        skill succeeds once the head is within 0.03 rad of where it was sent."""
        skill = run.skill
        run.ticks += 1
        if skill.head is not None:
            yaw, pitch = skill.head
        else:
            where = self._position_of(skill.target.native if skill.target else None) or \
                (skill.target.position if skill.target is not None else None)
            if where is None:
                self._end(run, "failed", "you do not know where that is")
                return 0.0, 0.0
            dx, dy = where[0] - agent.x, where[1] - agent.y
            yaw = _wrap(math.atan2(dy, dx) - agent.heading)
            dz = (where[2] if len(where) > 2 else 0.8) - agent.eye_z      # no height: about a table's
            pitch = math.atan2(dz, math.hypot(dx, dy))
        yaw = max(min(yaw, agent.gaze_yaw_limit), -agent.gaze_yaw_limit)          # the body's neck
        pitch = max(min(pitch, agent.gaze_pitch_limit), -agent.gaze_pitch_limit)
        step = NECK_SPEED * TICK_SECONDS
        dyaw = max(min(yaw - agent.gaze_yaw, step), -step)
        dpitch = max(min(pitch - agent.gaze_pitch, step), -step)
        if abs(yaw - agent.gaze_yaw) < 0.03 and abs(pitch - agent.gaze_pitch) < 0.03:
            self._end(run, "succeeded")
        return dyaw, dpitch

    def _progress(self, obs) -> None:
        """Skills whose verb the world had are judged once its skill is over: at once
        when it was done within the tick or refused, else when the body is done with it."""
        agent = self.agent
        for run in list(self._runs.values()):
            if not run.applied or run.skill.channel not in ("arm", "base"):
                continue
            if not run.watching:
                run.watching, run.world_skill = True, agent.skill
                if run.world_skill is not None:
                    continue                       # under way: the body file's time
            elif agent.skill is run.world_skill:
                continue
            run.world_skill = None
            self._judge(run, agent)

    # -------------------------------------------------------------- the body living
    def _live(self, dt: float) -> None:
        """Its motors warm with work and cool at rest. The battery is not moved here: the
        world moves its one battery every tick (``world/sensing.py``)."""
        agent = self.agent
        speed = math.hypot(*self._velocity[:2])
        resting = agent.posture == "lying"
        load = {"leg_motors": 0.25 + speed / 1.0, "arm_motors": 0.15 + (0.5 if agent.holding else 0.0)}
        if resting:
            load = {k: 0.0 for k in load}
        # Warming 0.4 deg C a second per unit of load, cooling by 1 % of the gap to the room a second.
        for part, value in load.items():
            t = self.temperatures[part]
            self.temperatures[part] = t + (0.4 * value - 0.01 * (t - self.ambient)) * dt

    def _position_of(self, native: Optional[str]) -> Optional[Tuple[float, float, float]]:
        """Where the world has the thing, furniture, door or agent the driver names ``native`` (map
        frame, with a height), or None."""
        if not native:
            return None
        world = self.world
        if native in world.things:
            return world.thing_position(world.things[native])
        if native in world.furniture:
            furn = world.furniture[native]
            x, y = furn.center
            return (x, y, furn.top)
        if native in world.doors:
            door = world.doors[native]
            return ((door.a[0] + door.b[0]) / 2, (door.a[1] + door.b[1]) / 2, 1.0)
        if native in world.agents:
            other = world.agents[native]
            return (other.x, other.y, other.height * 0.8)
        return None

    def _take(self, obs) -> None:
        """Keep an observation: its words and sounds until the next reading, its events for ``_judge``,
        and the contacts the body feels. Another agent touching it presses on the torso with the force
        of stopping the body's mass within a quarter second; what a hand holds is an expected contact at
        half the grip limit."""
        self._obs = obs
        self._audio_words.extend(obs.heard)
        self._audio_sounds.extend(obs.sounds)
        self._events = list(obs.events)
        agent = self.agent
        contacts = []
        for tag in agent.contacts:
            if tag == agent.id or tag == agent.holding:
                continue
            other = self.world.agents.get(tag)
            speed = math.hypot(*self._velocity[:2])
            force = self.body.mass * max(speed, 0.05) / 0.25      # stopped within a quarter second
            contacts.append(Contact("torso", force, other=tag, person=other is not None))
        if agent.holding:
            contacts.append(Contact("right_hand", self._limits[3] * 0.5, other=agent.holding, expected=True))
        if agent.left is not None and agent.left != agent.holding:
            contacts.append(Contact("left_hand", self._limits[3] * 0.5, other=agent.left, expected=True))
        self._contacts = contacts

    # -------------------------------------------------------------- senses
    def sense(self) -> Sensing:
        """A robot's reading of the world: pose, measured velocity, head, posture (the world's lying is
        ``resting``), the camera frame with what is truly in view (for the stand-in detector), the words
        and sounds since the last reading, everyone within ``people_range`` as an all-round sensor finds
        them, contacts, what the hand holds and how heavy it is, the world's battery, motor heat, faults
        and the buttons."""
        with self._lock:
            agent = self.agent
            obs = self._obs
            words, sounds = self._audio_words, self._audio_sounds
            self._audio_words, self._audio_sounds = [], []
            people = []
            for other in self.world.agents.values():
                if other.id == agent.id or not other.present:
                    continue
                distance = math.hypot(other.x - agent.x, other.y - agent.y)
                if distance <= self.people_range:
                    bearing = _wrap(math.atan2(other.y - agent.y, other.x - agent.x) - agent.heading)
                    people.append(Person(bearing, distance, native=other.id))
            camera = CameraFrame(color=obs.view if obs is not None else None, width=obs.view_size if obs else 0,
                                 height=obs.view_size if obs else 0, hfov=math.radians(90.0),
                                 vfov=math.radians(90.0), head=(agent.gaze_yaw, agent.gaze_pitch),
                                 stamp=self.world.seconds, truth=list(obs.seen) if obs is not None else [])
            holding = agent.holding
            reset, self._reset = self._reset, False
            posture = {"lying": "resting"}.get(agent.posture, agent.posture)
            turning = self._velocity[2] if agent.skill is None else 0.0
            measured = (agent.speed * (1 if self._velocity[0] >= 0 else -1), 0.0, turning) \
                if agent.speed else (0.0, 0.0, turning)
            return Sensing(
                stamp=self.world.seconds, pose=Pose(agent.x, agent.y, agent.heading),
                velocity=measured, head=(agent.gaze_yaw, agent.gaze_pitch), posture=posture,
                camera=camera, audio=AudioChunk(words=list(words), sounds=list(sounds)),
                people=people, contacts=list(self._contacts), holding=holding,
                payload=self.world.carrying(agent) if holding else 0.0,       # the world's own masses
                grip_force=self._limits[3] * 0.5 if holding else 0.0,
                battery=self.battery_level, charging=self.charging,         # the world's battery
                temperatures={k: round(v, 2) for k, v in self.temperatures.items()},
                ambient=self.ambient, faults=list(self.faults), estop=self.estop_pressed, reset=reset,
                clock=self.world.clock, day=self.world.day)


def _tid(skill: Skill) -> Optional[str]:
    return skill.target.id if skill.target is not None else None
