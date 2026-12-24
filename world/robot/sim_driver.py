"""The simulated body: a humanoid's skills and senses over the reference world.

``SimDriver`` is a ``RobotDriver`` whose body is an agent of ``world.World``. It is
how the bridge and the safety layer are tested end to end today, and the "sim" side
of the sim-to-real checks (``sim2real.py``). It behaves like a robot, not like the
reference world: the being gets no narration from it, only what a robot's sensors
give — a camera frame (and, for the stand-in detector, what is truly in view), words
and sounds from the microphones, the pose, contacts with their forces, what the hand
holds and how heavy it is, a battery, motor temperatures, faults, the emergency stop.

Skills take time (``durations``, seconds) and can fail (``failures``, a chance per
skill, or the world refusing: "it is too far to reach"); a velocity (``walk``) is held
only for its ``ttl``, and the body's own deadman stops it when the heartbeat is not
renewed in time — as a real robot's controller must.

What it does not simulate (``docs/robot.md``): balance and falls from the legs
themselves, joint torques, depth images (detections carry their distance instead),
lighting on the camera beyond the reference world's, the microphone's raw sound
(words come transcribed), a charger dock (it charges while resting).
"""

from __future__ import annotations

import heapq
import math
import random
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..api import TICK_SECONDS, Action
from ..world import (BACK_SPEED, GAZE_PITCH_LIMIT, GAZE_YAW_LIMIT, REACH, REACH_ANGLE, STRAFE_SPEED,
                     TURN_RATE, WALK_SPEED)
from .driver import (AudioChunk, CameraFrame, Contact, Person, Pose, RobotDriver, Sensing, Skill,
                     SkillResult)

#: Seconds each skill takes in the simulated body (a real humanoid's are longer; the
#: sim-to-real check shows by how much).
DURATIONS: Dict[str, float] = {"reach": 0.6, "grasp": 0.8, "release": 0.4, "place": 0.8, "touch": 0.6,
                               "open": 1.0, "close": 1.0, "gesture": 0.8, "sit": 1.2, "stand": 1.2,
                               "rest": 1.6}
#: Kilograms of the reference world's things (what the wrist would feel).
MASSES: Dict[str, float] = {"cup": 0.3, "apple": 0.2, "bread": 0.4, "ball": 0.4, "book": 0.6,
                            "lamp": 1.5, "box": 0.8, "buttons": 0.05, "basket": 1.2, "radio": 1.4,
                            "board": 0.7, "eggs": 0.7, "potatoes": 1.5}
VERB_OF = {"grasp": "grab", "release": "drop", "place": "put", "touch": "touch", "open": "open",
           "close": "close", "sit": "sit", "stand": "stand", "rest": "lie"}


@dataclass
class _Run:
    skill: Skill
    started: int                       # tick
    ticks: int = 0
    applied: bool = False
    path: List[Tuple[float, float]] = field(default_factory=list)
    last_progress: Tuple[int, float, float] = (0, 0.0, 0.0)
    before: object = None              # what is checked after a verb is applied


class SimDriver(RobotDriver):
    """A humanoid in the reference world. ``world``: one to live in (else a new
    ``world.World`` from ``seed``, ``people``, ``start``); ``at``: where it stands at
    first (x, y, heading); ``view``: camera frame size (0: no frames, only what is in
    view); ``realtime``: let real time pass in ``wait`` (for visitors) or not (tests).
    ``eye_height``: the camera above the floor (an Optimus-sized humanoid's ~1.6 m)."""

    name = "sim"
    simulated = True

    def __init__(self, world=None, seed: int = 0, people: bool = True, start: str = "08:00",
                 at: Optional[Tuple[float, float, float]] = None, view: int = 0,
                 durations: Optional[Dict[str, float]] = None, failures: Optional[Dict[str, float]] = None,
                 masses: Optional[Dict[str, float]] = None, battery: float = 1.0,
                 battery_hours: float = 4.0, charge_hours: float = 1.5, mass: float = 60.0,
                 people_range: float = 10.0, ambient: float = 22.0, realtime: bool = False,
                 eye_height: float = 1.6):
        if world is None:
            from ..world import World

            world = World(seed=seed, people=people, start=start, eyes=view > 0,
                          view_size=max(view, 16))
        self.world = world
        self.at = at
        self.view = int(view)
        self.durations = {**DURATIONS, **(durations or {})}
        self.failures = dict(failures or {})
        self.masses = {**MASSES, **(masses or {})}
        self.mass, self.people_range, self.ambient = float(mass), float(people_range), float(ambient)
        self.realtime = bool(realtime)
        self.eye_height = float(eye_height)
        self.rng = random.Random(seed)
        self.battery = float(battery)
        self.drain_idle = 1.0 / (battery_hours * 3600.0 * 1.6)
        self.drain_walk = 1.0 / (battery_hours * 3600.0)
        self.charge = 1.0 / (charge_hours * 3600.0)
        self.temperatures = {"leg_motors": ambient + 8.0, "arm_motors": ambient + 5.0}
        self.agent_name = "robot"
        self._lock = threading.RLock()
        self._runs: Dict[str, _Run] = {}
        self._results: List[SkillResult] = []
        self._velocity = (0.0, 0.0, 0.0)          # what the legs are doing now
        self._walk: Optional[Tuple[Tuple[float, float, float], float]] = None   # wanted, until (world s)
        self._limits = (1.4, 2.0, 1.5, 40.0)     # speed, turn, acceleration, grip (until told)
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
        self.agent_name = name
        self._obs = self.world.join(name, "being")
        if self.at is not None:
            x, y, heading = self.at
            self.world.place_agent(name, x, y, heading)
        if self.view:
            self.world.set_view(name, self.view)
        self._obs = self.world.observe(name)
        self._take(self._obs)

    def disconnect(self) -> None:
        self.stop("disconnecting")
        try:
            self.world.leave(self.agent_name)
        except Exception:  # noqa: BLE001 — leaving twice is fine
            pass

    def rename(self, new: str) -> None:
        rename = getattr(self.world, "rename", None)
        if rename is not None:
            rename(self.agent_name, new)
        self.agent_name = new

    @property
    def agent(self):
        return self.world.agent(self.agent_name)

    # -------------------------------------------------------------- the owner's buttons
    def press_estop(self) -> None:
        self.estop_pressed = True
        self.stop("the emergency stop")

    def release_estop(self) -> None:
        self.estop_pressed = False

    def press_reset(self) -> None:
        self._reset = True

    def estop(self) -> bool:
        return self.estop_pressed

    # -------------------------------------------------------------- commands
    def limit(self, speed: float, turn: float, acceleration: float, grip: float) -> None:
        with self._lock:
            self._limits = (float(speed), float(turn), float(acceleration), float(grip))

    def heartbeat(self, deadline: float) -> None:
        self._deadman = time.monotonic() + float(deadline)

    def start(self, skill: Skill) -> None:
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
        with self._lock:
            self.stops.append((time.monotonic(), reason))
            self._walk = None
            self._velocity = (0.0, 0.0, 0.0)
            for run in list(self._runs.values()):
                self._end(run, "cancelled", reason or "stopped")

    def cancel(self, channel: str, reason: str = "") -> None:
        with self._lock:
            if channel in ("base", "all"):
                self._walk = None
                self._velocity = (0.0, 0.0, 0.0)
            for name, run in list(self._runs.items()):
                if channel in (name, "all"):
                    self._end(run, "cancelled", reason or "stopped")

    def poll(self) -> List[SkillResult]:
        with self._lock:
            out, self._results = self._results, []
        return out

    def _end(self, run: _Run, status: str, reason: str = "") -> None:
        self._runs.pop(run.skill.channel, None)
        self._results.append(SkillResult(run.skill.id, run.skill.name, status, reason, _tid(run.skill),
                                         seconds=run.ticks * TICK_SECONDS))

    # -------------------------------------------------------------- time
    def wait(self, seconds: float) -> None:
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
        agent = self.agent
        speed_limit, turn_limit, accel, _ = self._limits
        wanted = (0.0, 0.0, 0.0)
        if self._walk is not None:
            velocity, until = self._walk
            if self.world.seconds < until:
                wanted = velocity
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
        vx, vy, wz = wanted
        scale = min(1.0, speed_limit / max(math.hypot(vx, vy), 1e-9))
        vx, vy = vx * scale, vy * scale
        wz = max(min(wz, turn_limit), -turn_limit)
        pvx, pvy, pwz = self._velocity
        step = accel * TICK_SECONDS
        vx = vx if abs(vx) <= abs(pvx) and vx * pvx >= 0 else pvx + max(min(vx - pvx, step), -step)
        vy = vy if abs(vy) <= abs(pvy) and vy * pvy >= 0 else pvy + max(min(vy - pvy, step), -step)
        self._velocity = (vx, vy, wz)
        forward = vx / WALK_SPEED if vx >= 0 else vx / BACK_SPEED
        return Action(forward=max(min(forward, 1.0), -1.0), strafe=max(min(vy / STRAFE_SPEED, 1.0), -1.0),
                      turn=max(min(wz / TURN_RATE, 1.0), -1.0), look=look, verb=verb, target=target, say=say)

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
        skill = run.skill
        run.ticks += 1
        if skill.name == "turn":
            if run.before is None:
                run.before = agent.heading + skill.angle
            error = _wrap(run.before - agent.heading)
            if abs(error) < 0.06:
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
        arrive = 0.25 if skill.pose is not None else max(REACH * 0.8, 0.5)
        if math.dist((agent.x, agent.y), goal) <= arrive:
            self._end(run, "succeeded")
            return (0.0, 0.0, 0.0), "none", None
        while len(run.path) > 1 and math.dist((agent.x, agent.y), run.path[0]) < 0.35:
            run.path.pop(0)
        aim = run.path[0] if run.path else goal
        error = _wrap(math.atan2(aim[1] - agent.y, aim[0] - agent.x) - agent.heading)
        wz = max(min(error * 2.5, turn_limit), -turn_limit)
        vx = speed_limit * skill.speed * max(0.0, math.cos(error)) if abs(error) < 0.9 else 0.0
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
        """A skill that takes ``durations`` seconds, then is done by one of the
        reference world's verbs; whether it worked is seen on the next tick."""
        skill = run.skill
        if run.applied:
            self._judge(run, agent)
            return "none", None
        if run.ticks * TICK_SECONDS + 1e-9 < self.durations.get(skill.name, 0.6):
            return "none", None
        chance = float(self.failures.get(skill.name, 0.0))
        if chance and self.rng.random() < chance:
            self._end(run, "failed", "it slipped" if skill.name == "grasp" else "it did not work")
            return "none", None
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
        return {"holding": agent.holding, "posture": agent.posture,
                "open": getattr(obj, "open", None) if obj is not None else None}

    def _judge(self, run: _Run, agent) -> None:
        skill, before = run.skill, run.before
        after = self._state_of(skill, agent)
        said = next((e for e in self._events if not e.startswith(("you picked", "you put", "you opened",
                                                                    "you closed", "you sat", "you lay",
                                                                    "you stood", "you touched",
                                                                    "you dropped"))), "")
        ok = {"grasp": after["holding"] is not None and after["holding"] != before["holding"],
              "release": after["holding"] is None, "place": after["holding"] is None,
              "open": after["open"] is True, "close": after["open"] is False,
              "sit": agent.posture == "sitting", "stand": agent.posture == "standing",
              "rest": agent.posture == "lying", "touch": not said, "gesture": True,
              "reach": True}.get(skill.name, True)
        self._end(run, "succeeded" if ok else "failed", "" if ok else (said or "it did not work"))

    def _arm(self, run: _Run, agent) -> Tuple[str, Optional[str]]:
        run.ticks += 1
        skill = run.skill
        if skill.name == "reach":
            if run.ticks * TICK_SECONDS + 1e-9 < self.durations.get("reach", 0.6):
                return "none", None
            native = skill.target.native if skill.target is not None else None
            kind, obj = self.world.resolve(agent, native) if native else (None, None)
            if kind is None:
                self._end(run, "failed", "you reach for nothing")
            else:
                distance, angle = self.world.reach(agent, kind, obj)
                ok = distance <= REACH and angle <= REACH_ANGLE
                self._end(run, "succeeded" if ok else "failed", "" if ok else "it is too far to reach")
            return "none", None
        return self._timed_verb(run, agent)

    def _head(self, run: _Run, agent) -> Tuple[float, float]:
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
            dz = (where[2] if len(where) > 2 else 0.8) - agent.eye_z
            pitch = math.atan2(dz, math.hypot(dx, dy))
        yaw = max(min(yaw, GAZE_YAW_LIMIT), -GAZE_YAW_LIMIT)
        pitch = max(min(pitch, GAZE_PITCH_LIMIT), -GAZE_PITCH_LIMIT)
        step = 1.5 * TICK_SECONDS                     # the neck: 1.5 rad/s
        dyaw = max(min(yaw - agent.gaze_yaw, step), -step)
        dpitch = max(min(pitch - agent.gaze_pitch, step), -step)
        if abs(yaw - agent.gaze_yaw) < 0.03 and abs(pitch - agent.gaze_pitch) < 0.03:
            self._end(run, "succeeded")
        return dyaw, dpitch

    def _progress(self, obs) -> None:
        """Skills whose verb was applied in the step just taken are judged now."""
        agent = self.agent
        for run in list(self._runs.values()):
            if run.applied and run.skill.channel in ("arm", "base"):
                self._judge(run, agent)

    # -------------------------------------------------------------- the body living
    def _live(self, dt: float) -> None:
        agent = self.agent
        speed = math.hypot(*self._velocity[:2])
        resting = agent.posture == "lying"
        if resting:
            self.battery = min(1.0, self.battery + self.charge * dt)
        else:
            self.battery = max(0.0, self.battery - (self.drain_idle + self.drain_walk * speed / 1.4) * dt)
        load = {"leg_motors": 0.25 + speed / 1.0, "arm_motors": 0.15 + (0.5 if agent.holding else 0.0)}
        if resting:
            load = {k: 0.0 for k in load}
        for part, value in load.items():
            t = self.temperatures[part]
            self.temperatures[part] = t + (0.4 * value - 0.01 * (t - self.ambient)) * dt

    def _position_of(self, native: Optional[str]) -> Optional[Tuple[float, float, float]]:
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
            force = self.mass * max(speed, 0.05) / 0.25            # stopped within a quarter second
            contacts.append(Contact("torso", force, other=tag, person=other is not None))
        if agent.holding:
            contacts.append(Contact("right_hand", self._limits[3] * 0.5, other=agent.holding, expected=True))
        self._contacts = contacts

    # -------------------------------------------------------------- senses
    def sense(self) -> Sensing:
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
            kind = self.world.things[holding].kind if holding in self.world.things else ""
            reset, self._reset = self._reset, False
            posture = {"lying": "resting"}.get(agent.posture, agent.posture)
            measured = (agent.speed * (1 if self._velocity[0] >= 0 else -1), 0.0, self._velocity[2]) \
                if agent.speed else (0.0, 0.0, self._velocity[2])
            return Sensing(
                stamp=self.world.seconds, pose=Pose(agent.x, agent.y, agent.heading),
                velocity=measured, head=(agent.gaze_yaw, agent.gaze_pitch), posture=posture,
                camera=camera, audio=AudioChunk(words=list(words), sounds=list(sounds)),
                people=people, contacts=list(self._contacts), holding=holding,
                payload=self.masses.get(kind, 0.5) if holding else 0.0,
                grip_force=self._limits[3] * 0.5 if holding else 0.0,
                battery=self.battery, charging=agent.posture == "lying",
                temperatures={k: round(v, 2) for k, v in self.temperatures.items()},
                ambient=self.ambient, faults=list(self.faults), estop=self.estop_pressed, reset=reset,
                clock=self.world.clock, day=self.world.day)


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def _tid(skill: Skill) -> Optional[str]:
    return skill.target.id if skill.target is not None else None
