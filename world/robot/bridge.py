"""The bridge: a robot body, seen by the brain as one more world.

``RobotWorld`` implements ``world.api.WorldClient`` (``join``/``act``/``leave``), so the
brain lives in a robot exactly as it lives in the reference world or the Godot house::

    python live_in_world.py --world robot:world/robot/sim.toml ...       # the simulated body
    python live_in_world.py --world robot:/etc/hbp/robot.toml ...        # a real one (ROS 2)

Every tick (``TICK_SECONDS``):

1. the heartbeat is renewed (``SafetyLayer.beat``) and the body is read and checked
   (``SafetyLayer.sense``);
2. the brain's ``Action`` becomes **skills** (``translate``): its locomotion a body
   velocity (``walk``), its gaze a head motion (``look_at``), its verb a skill on the
   thing it names (``grab`` -> ``grasp``, ``open``, ``sit``, ``lie`` -> ``rest``, ...),
   its words ``say``; each goes through the safety layer, which limits or refuses it;
3. a tick passes (real time on a robot; one simulated step on the simulated body);
4. the body is read again and becomes the ``Observation``: what the camera saw, through
   the detector and tracker (``perception.py``), as ``Seen`` with stable ids; words and
   sounds heard; the body felt (pose, posture, what it holds, contact as touch and pain,
   the battery as energy, motor heat as warmth — ``world.sensors.Feeling``, exactly as the
   worlds feel a body with the same sensors, ``docs/senses.md``); depth beside the view and
   the camera's calibration (API 3); and **events**: how its skills ended
   ("you took hold of the cup", "you could not open the door: it is locked") and every
   refusal and stop of the safety layer, in words.

The brain does not change. What is different from the reference world it must learn:
skills take time and fail, it walks slower, it cannot eat or drink (it charges at its
charger, its dock), and "lying down" is the humanoid's resting posture (seated on its dock or a
bed's edge, motors relaxed) — the contract's ``lying``.

``RobotWorld.from_config(path)`` builds one from a driver configuration (``sim.toml``,
``ros2.example.toml``): which driver, which detector, which safety limits, and whether
to keep a trace of every tick for the sim-to-real checks (``sim2real.py``).

A tick on which the safety layer refused a command or clipped its velocity says so
(``Observation.limited``): what the body did is not what the brain sent, and the
embodiment objective masks that tick out of the efference loss.

**Its computer** (``computer.py``, ``docs/computer.md``) is handled as the worlds handle it:
sitting at its desk, ``open`` (or ``touch``) on a computer it sees switches the screen on,
the page its look-up brought back (``Action.page``) goes on it, and the observation
carries the screen (``Media(source="computer")``), turning at reading pace; standing up
closes it. Nothing moves for it, and the page reaches a real screen at the desk only when
the configuration names one (``[computer] screen``).
"""

from __future__ import annotations

import datetime as dt
import importlib
import inspect
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple, Union

from ..api import TICK_SECONDS, Action, Body, Contact, Heard, Observation, Sound, WorldClient
from ..body import Needs
from ..geometry import wrap as _wrap
from ..sensors import Feeling, depth_for_view, part_of, sensor_spec
from ..world import BACK_SPEED, STRAFE_SPEED, TURN_RATE, WALK_SPEED
from .computer import VERBS as COMPUTER_VERBS, DeskComputer
from .driver import RobotDriver, Sensing, Skill, SkillResult, Target, describe_skill
from .perception import PEOPLE, Perception, Tracker, load_detector, square_frame, square_view
from .safety import SafetyConfig, SafetyLayer, check_protected

PathLike = Union[str, Path]

#: The brain's verbs (``world.api.VERBS``, and skill names a later contract may add) and
#: the skill each becomes. A tuple gives the skill and its ``text`` (a gesture's name).
VERB_SKILL: Dict[str, Union[str, Tuple[str, str]]] = {
    "grab": "grasp", "drop": "release", "put": "place", "open": "open", "close": "close",
    "sit": "sit", "stand": "stand", "lie": "rest", "touch": "touch",
    "point": ("gesture", "point"), "wave": ("gesture", "wave"),
    "watch": "look_at", "read": "look_at", "listen": "look_at", "cook": "cook",
    # skill names, if the contract names skills itself
    "walk_to": "walk_to", "go_to": "walk_to", "go": "walk_to", "approach": "walk_to",
    "look_at": "look_at", "reach": "reach", "grasp": "grasp", "take": "grasp", "pick": "grasp",
    "release": "release", "let_go": "release", "place": "place", "rest": "rest", "stop": "stop",
}
#: Verbs this kind of body does not do, and what the being is told.
NOT_THIS_BODY = {
    "eat": "this body does not eat; it charges at its charger",
    "drink": "this body does not drink",
    "play": "this body does not play games yet",
}
#: Below this a velocity from the brain is standing still (m/s, rad/s).
DEADBAND = (0.05, 0.05)
#: A walk the safety layer changed by more than this (m/s, rad/s) was clipped.
CLIPPED = 0.05
PAST = {"walk_to": "you arrived at {what}", "grasp": "you took hold of {what}",
        "release": "you let go of {held}", "place": "you put {held} down", "touch": "you touched {what}",
        "open": "you opened {what}", "close": "you closed {what}", "sit": "you sat down",
        "stand": "you stood up", "rest": "you settled down to rest", "reach": "you reached {what}",
        "gesture": "you {gesture}"}


def _house_now() -> dt.datetime:
    """The house's wall clock (world/locale.json: Europe/Oslo), whatever zone the robot's
    computer keeps: its night is the house's night, as in the worlds."""
    from world.locale import load_locale

    return load_locale().wall_now()


class RobotWorld(WorldClient):
    """A robot body as a world. ``driver``: the body; ``safety``: a ``SafetyLayer``, or
    the ``SafetyConfig`` to build one with (default: ``world/robot/safety.toml``);
    ``perception``: detector and tracker (default: the stand-in detector); ``view_size``:
    the contract's square view from the camera (0: none); ``audio``: pass the
    microphones' raw sound on (``world.audio[name]`` as ``(meta, pcm16)``, as the
    realistic world's client does); ``record``: the research record for the safety
    layer's rows; ``trace``: a JSONL file of every tick (no words, no names);
    ``transcriber``: ``f(pcm, rate) -> [Heard]`` for a body that gives raw sound only;
    ``depth``: give the camera's depth beside the view (``Observation.depth``, API 3);
    ``sensors``: the body's sensors (``world/sensors.py``: a name, a section, a spec), what
    its readings are felt by (default: its body file's, ``body``); ``body``: the body it is
    (``world/bodies``: a name or a ``BodySpec``; default the driver's, ``body_spec`` or the
    simulated robot's ``body``); ``screen``: the real screen at its desk, which shows what
    its computer shows (``computer.py``; default none: only the being reads it)."""

    def __init__(self, driver: RobotDriver, safety: Union[SafetyLayer, SafetyConfig, None] = None,
                 perception: Optional[Perception] = None, view_size: int = 0, audio: bool = False,
                 record=None, trace: Union[PathLike, "TraceWriter", None] = None,
                 transcriber: Optional[Callable[[bytes, int], List[Heard]]] = None,
                 log: Callable[[str], None] = print, depth: bool = False, sensors=None, body=None,
                 screen=None):
        self.driver = driver
        if body is None:                              # the driver's body file, if it has one
            body = getattr(driver, "body_spec", None)
            if body is None and hasattr(getattr(driver, "body", None), "sensor_spec"):
                body = driver.body                        # the simulated robot's (sim_driver.py)
        if body is not None and not hasattr(body, "sensor_spec"):
            from ..bodies import load_body

            body = load_body(body)
        #: The body it moves (``world.bodies.BodySpec``), when it is known (``bodies.of``).
        self.body_spec = body
        if sensors is None and body is not None:
            sensors = body.sensor_spec()
        self.sensors = sensor_spec(sensors)
        self.feeling = Feeling(self.sensors)
        self.depth = bool(depth)
        self._needs = Needs()                        # rest: the need to sleep, as in the worlds
        self._fallen = False
        self._contacts_before: set = set()
        self._limited = False
        self.safety = safety if isinstance(safety, SafetyLayer) else \
            SafetyLayer(driver, safety or SafetyConfig.load(), record=record, log=log)
        if record is not None:
            self.safety.record = record
        self.perception = perception or Perception(eye_height=getattr(driver, "eye_height", 1.6))
        self.people_kinds = tuple(self.safety.config.people_kinds) or PEOPLE
        self.view_size = int(view_size)
        self.want_audio = bool(audio)
        self.audio: Dict[str, List[Tuple[Dict[str, Any], bytes]]] = {}
        self.transcriber = transcriber
        self.log = log
        self.trace = trace if isinstance(trace, TraceWriter) else TraceWriter(trace) if trace else None
        self.name: Optional[str] = None
        self.tick = 0
        self.joined = False
        self.sensing: Optional[Sensing] = None
        self.started = _house_now().date()
        self.sent: Deque[Tuple[int, Action, List[Skill]]] = deque(maxlen=500)   # the chain, for tests
        self._heard: List[Heard] = []
        self._sounds: List[Sound] = []
        self._events: List[str] = []
        self._skills: Dict[str, Skill] = {}
        self._running: Dict[str, Skill] = {}
        self._busy_said: set = set()
        self._walking = False
        self._holding: Optional[str] = None
        self._held_kind = ""
        self._asleep = False
        self._pain = 0.0
        self._posture = "standing"
        self._battery_told = False
        self.last_observation: Optional[Observation] = None
        #: Its computer at the desk: the screen its look-ups go on (computer.py).
        self.computer = DeskComputer(screen, log=log)

    # ------------------------------------------------------------------ building
    @classmethod
    def from_config(cls, path: PathLike, view_size: int = 0, audio: bool = False, record=None,
                    index: int = 0, seed: int = 0, realtime: Optional[bool] = None,
                    log: Callable[[str], None] = print, sim_options: Optional[Dict[str, Any]] = None,
                    trace: Union[PathLike, "TraceWriter", None] = None, depth: bool = False,
                    sensors=None, body=None) -> "RobotWorld":
        """A bridge from a driver configuration file (``docs/robot.md``).
        ``sim_options``: more of the simulated body's options (a script's start), ignored
        by a real driver; ``trace``: instead of the configuration's; ``depth``: depth
        beside the view; ``sensors`` and ``body``: the body's sensors and body file
        (default: the configuration's ``[body] sensors`` and ``[body] name``, else the
        driver's body: the simulated robot's ``[driver.options] body``)."""
        import tomllib

        path = Path(path)
        with path.open("rb") as handle:
            config = tomllib.load(handle)
        here = path.resolve().parent
        section = config.get("driver", {})
        kind = str(section.get("kind", "sim"))
        options = dict(section.get("options", {}))
        body_file = options.get("body")
        if kind == "sim" and isinstance(body_file, str) and (body_file.endswith(".json") or "/" in body_file) \
                and not Path(body_file).expanduser().is_absolute():
            options["body"] = str(here / body_file)   # a body file beside the configuration
        if kind == "sim" and sim_options:
            options.update(sim_options)
        driver = _driver(kind, options, seed=seed + index, view=view_size)
        if not driver.simulated:
            if index > 0:
                raise ValueError("one robot body is one being: a real driver cannot be shared")
            refusal = check_protected(path)
            if refusal:                               # it names the safety file: the owner's too
                raise PermissionError(f"not starting the body: {refusal}")
        safety_path = Path(config.get("safety", {}).get("config", "safety.toml"))
        if not safety_path.is_absolute():
            safety_path = here / safety_path
        if not safety_path.exists():
            raise FileNotFoundError(f"no safety configuration at {safety_path}: the body never "
                                    f"runs without one")
        refusal = check_protected(safety_path)
        if refusal:
            raise PermissionError(f"not starting the body: {refusal}")
        safety_config = SafetyConfig.load(safety_path)
        overrides = config.get("safety", {}).get("overrides")
        if overrides:
            if not driver.simulated:
                raise PermissionError("safety overrides are for the simulated body only; a real "
                                      "body's limits are the owner's safety file")
            merged = _merge(_toml_dict(safety_path), overrides)
            safety_config = SafetyConfig.from_dict(merged, source=f"{safety_path} (+ overrides in {path})")
        seen = config.get("perception", {})
        detector = load_detector(str(seen.get("detector", "standin")), **dict(seen.get("options", {})))
        perception = Perception(detector, Tracker(gate=float(seen.get("gate", 0.6)),
                                                  person_gate=float(seen.get("person_gate", 1.5)),
                                                  people=safety_config.people_kinds),
                                eye_height=float(seen.get("eye_height", getattr(driver, "eye_height", 1.6))),
                                min_confidence=float(seen.get("min_confidence", 0.3)))
        bridge = config.get("bridge", {})
        if trace is None:
            trace = bridge.get("trace") or None
        if isinstance(trace, TraceWriter):
            pass
        elif trace and not Path(trace).is_absolute():
            trace = here / trace
        if trace and index and not isinstance(trace, TraceWriter):
            trace = Path(trace).with_name(f"{Path(trace).stem}-{index}{Path(trace).suffix}")
        if realtime is None and "realtime" in bridge:
            realtime = bool(bridge["realtime"])
        if realtime is not None and driver.simulated and hasattr(driver, "realtime"):
            driver.realtime = bool(realtime)         # a simulated body keeps real time itself
        described = config.get("body", {})
        if body is None and described.get("name"):
            body = str(described["name"])
        if sensors is None and described.get("sensors"):
            sensors = described["sensors"]
        desk = config.get("computer", {})
        screen = None
        if desk.get("screen"):                        # the real screen at its desk
            module, _, name = str(desk["screen"]).partition(":")
            if not name:
                raise ValueError(f"[computer] screen is 'package.module:Class', not {desk['screen']!r}")
            screen = getattr(importlib.import_module(module), name)(**dict(desk.get("options", {})))
        return cls(driver, SafetyLayer(driver, safety_config, record=record, log=log), perception,
                   view_size=view_size, audio=audio, record=record, trace=trace, log=log,
                   depth=depth, sensors=sensors, body=body, screen=screen)

    def attach_record(self, record) -> None:
        """The life's research record (or its capture): the safety layer writes to it."""
        self.safety.record = record

    # ------------------------------------------------------------------ WorldClient
    def start(self, name: str = "robot") -> None:
        """Connect the body and start the safety layer (its limits sent, its watchdog on the
        heartbeat and the e-stop), before any being joins: the robot role does this before it
        accepts one (``serve.py``). ``join`` does it itself when nothing has."""
        if self.joined:
            return
        connect = self.driver.connect
        if "name" in inspect.signature(connect).parameters:
            connect(name=name)
        else:
            connect()
        self.safety.start()
        self.joined = True
        self.name = name

    def join(self, name: str, kind: str = "being", unnamed: bool = False) -> Observation:
        """The being takes the body: start it if nothing has (``start``), give a body started under
        another name to this one, and return the first observation. Only a being may join."""
        if kind != "being":
            raise ValueError("a robot body is a being's, not a visitor's")
        if not self.joined:
            self.start(name)
        elif self.name and self.name != name:
            self.rename(self.name, name)          # the body, started before it came, is its now
        self.name = name
        sensing = self.safety.sense()
        self._take(sensing)
        return self._observe(sensing, [])

    def rename(self, name: str, new: str) -> None:
        """Call the body ``new`` from now on: the driver (when it names its body) and the raw sound kept
        for it follow."""
        rename = getattr(self.driver, "rename", None)
        if rename is not None:
            rename(new)
        if name in self.audio:
            self.audio[new] = self.audio.pop(name)
        self.name = new

    def act(self, name: str, action: Action) -> Observation:
        """One tick: renew the heartbeat, read the body, send the skills ``action`` asks for through the
        safety layer, put its look-up's page on its computer, let the tick pass, and return the
        observation of the body read again."""
        began = time.monotonic()
        self._limited = False
        self.safety.beat()
        self.safety.tick = self.tick
        sensing = self.safety.sense()
        self._take(sensing)
        skills = self.translate(action, sensing)
        self.sent.append((self.tick, action, skills))
        for skill in skills:
            self._submit(skill)
        if action.page is not None:                   # its look-up's page, on its computer's screen
            told = self.computer.show(action.page)
            if told:
                self._events.append(told)
        # A simulated body steps its world one tick (and keeps real time itself, if asked
        # to); a real one: the rest of the tick passes.
        self.safety.wait(TICK_SECONDS if self.driver.simulated
                         else max(TICK_SECONDS - (time.monotonic() - began), 0.0))
        self.tick += 1
        self.safety.tick = self.tick
        sensing = self.safety.sense()
        self._take(sensing)
        results = self.safety.poll()
        self._computer_tick(sensing)
        obs = self._observe(sensing, results)
        self.safety.beat()
        return obs

    def leave(self, name: str) -> None:
        """End the life in the body: close its computer, stop the safety layer and the body, disconnect
        and close the trace. Each step runs even when one before it fails."""
        if not self.joined:
            return
        self.joined = False
        self.computer.close()
        try:
            self.safety.close()
        finally:
            try:
                self.driver.disconnect()
            finally:
                if self.trace is not None:
                    self.trace.close()

    # ------------------------------------------------------------------ the owner's
    def press_estop(self, source: str = "the owner") -> None:
        """The owner's software emergency stop: the same as the robot's button (``SafetyLayer``)."""
        self.safety.press_estop(source)

    def reset_estop(self, by: str = "the owner") -> bool:
        """A person resets a latched emergency stop; False while the button is still pressed."""
        return self.safety.reset(by)

    # ------------------------------------------------------------------ action -> skills
    def target(self, ident: Optional[str]) -> Optional[Target]:
        """What the being means by an id it saw."""
        if not ident:
            return None
        if ident == "self" or ident.startswith("self:") or ident == self.name:
            return Target(id=ident, kind="self")
        known = self.perception.tracker.target(ident)
        return known if known is not None else Target(id=ident)

    def translate(self, action: Action, sensing: Optional[Sensing] = None) -> List[Skill]:
        """The skills one tick's ``Action`` asks of the body."""
        sensing = sensing or self.sensing
        skills: List[Skill] = []
        verb = action.verb or "none"
        if self._asleep:
            if verb == "wake":
                self._asleep = False
                self._events.append("you woke up")
            elif action.say:
                skills.append(Skill("say", text=str(action.say)))
            return skills
        if verb == "sleep":
            if self._posture in ("lying", "sitting"):
                self._asleep = True
                self._events.append("you fell asleep")
                return [Skill("stop", origin="being")]
            self._events.append("you cannot sleep standing up; rest first")
            verb = "none"
        elif verb == "wake":
            verb = "none"
        target = self.target(action.target)
        if verb in COMPUTER_VERBS and target is not None and target.kind == "computer":
            # Its computer: the bridge's screen, as the worlds' (nothing moves for it).
            posture = {"resting": "lying"}.get(sensing.posture, sensing.posture) if sensing else self._posture
            pose = (sensing.pose.x, sensing.pose.y) if sensing is not None else (0.0, 0.0)
            self._events.append(self.computer.use(verb, target, posture, pose))
            verb = "none"
        verb_skill = self._verb_skill(verb, target)
        base_busy = self._running.get("base") is not None and self._running["base"].name != "walk"
        arm_busy = self._running.get("arm") is not None and self._running["arm"].name in (
            "reach", "grasp", "place", "open", "close", "touch")
        if not base_busy and not arm_busy and (verb_skill is None or verb_skill.channel != "base"):
            vx = float(action.forward) * (WALK_SPEED if action.forward >= 0 else BACK_SPEED)
            vy = float(action.strafe) * STRAFE_SPEED
            wz = float(action.turn) * TURN_RATE
            vx = vx if abs(vx) >= DEADBAND[0] else 0.0
            vy = vy if abs(vy) >= DEADBAND[0] else 0.0
            wz = wz if abs(wz) >= DEADBAND[1] else 0.0
            moving = bool(vx or vy or wz)
            if moving or self._walking:               # a zero walk once, to stop the last one
                # Held two ticks and a little: renewed every tick it never lapses between them,
                # and a brain that stops sending stops the body within two.
                skills.append(Skill("walk", velocity=(vx, vy, wz), ttl=2 * TICK_SECONDS + 0.1))
            self._walking = moving
        look = tuple(action.look or (0.0, 0.0))
        if abs(look[0]) > 1e-3 or abs(look[1]) > 1e-3:
            head = sensing.head if sensing is not None else (0.0, 0.0)
            skills.append(Skill("look_at", head=(head[0] + float(look[0]), head[1] + float(look[1]))))
        if verb_skill is not None:
            skills.append(verb_skill)
        if action.say:
            skills.append(Skill("say", text=" ".join(str(action.say).split())[:200]))
        return skills

    @property
    def speeds(self) -> Tuple[float, float, float, float]:
        """Walking, backwards, sideways (m/s) and turning (rad/s) at a full command as its
        body moves (its body file's, as the worlds move a being in that body; else the
        reference body's). The bridge asks the reference body's of the safety layer, which
        holds a body to its own and the owner's limits."""
        spec = self.body_spec
        if spec is None:
            return WALK_SPEED, BACK_SPEED, STRAFE_SPEED, TURN_RATE
        return spec.walk_speed, spec.back_speed, spec.strafe_speed, spec.turn_rate

    def expected(self, velocity: Tuple[float, float, float]) -> Tuple[float, float, float]:
        """What a walk command does in its own body: the reference body's velocity the
        bridge asks for, at this body's speeds (a full command walks at its walk speed)."""
        walk, back, strafe, turn = self.speeds
        vx, vy, wz = velocity
        return (vx * (walk / WALK_SPEED if vx >= 0 else back / BACK_SPEED),
                vy * strafe / STRAFE_SPEED, wz * turn / TURN_RATE)

    def _verb_skill(self, verb: str, target: Optional[Target]) -> Optional[Skill]:
        """The skill the brain's verb asks for on ``target``, or None for no verb and for one this body
        does not do (the being is told why). An unknown verb goes on as a skill of its own name, for the
        safety layer and the body to refuse or do; ``sit`` on itself sits where it is."""
        if verb in ("none", ""):
            return None
        if verb in NOT_THIS_BODY:
            self._events.append(NOT_THIS_BODY[verb])
            return None
        mapped = VERB_SKILL.get(verb)
        if mapped is None:
            return Skill(verb, target=target)          # unknown: the safety layer and the body decide
        name, text = (mapped, "") if isinstance(mapped, str) else mapped
        if name == "sit" and target is not None and target.kind == "self":
            target = None
        return Skill(name, target=target, text=text)

    def _submit(self, skill: Skill) -> None:
        if skill.origin == "being" and skill.name not in ("say", "play_audio"):
            # Clipped: the walk sent is not what this command does in its own body (a slow
            # body's walk is its walk, not a clip); refused: nothing was done.
            wanted = self.expected(tuple(skill.velocity))
            refused = self._submit_skill(skill)
            clipped = skill.name == "walk" and any(abs(a - b) > CLIPPED for a, b in zip(wanted, skill.velocity))
            if refused or clipped:
                self._limited = True                  # the body did not do what was sent
            return
        self._submit_skill(skill)

    def _submit_skill(self, skill: Skill) -> bool:
        """Pass one skill on; True when the safety layer refused it."""
        channel = skill.channel
        if skill.name == "grasp" and self._holding is not None and _tid(skill) == self._holding:
            return False                                # it holds it already
        target = skill.target
        if target is not None and not target.kind and target.position is None and target.native is None:
            self._events.append(f"you could not {describe_skill(skill)}: you do not know where that is")
            return False
        running = self._running.get(channel)
        if skill.name not in ("walk", "look_at", "say", "play_audio", "stop") and running is not None:
            same = running.name == skill.name and _tid(running) == _tid(skill)
            if same:
                return False                            # already doing it
            if running.name != "walk":
                if running.id not in self._busy_said:
                    self._busy_said.add(running.id)
                    self._events.append(f"you are still busy: you {describe_skill(running)}")
                return False
        if skill.name not in self.driver.capabilities and skill.name != "stop":
            if self.safety.would_refuse(skill):
                self.safety.submit(skill)                # refused, and recorded as such
                return True
            self._events.append(f"this body cannot {describe_skill(skill)}")
            return False
        refusal = self.safety.submit(skill)
        if refusal is None:
            self._skills[skill.id] = skill
            if skill.name == "stop":
                self._running.clear()
            elif skill.name != "say":
                self._running[channel] = skill
            if len(self._skills) > 400:                # bounded: the oldest half is forgotten
                for old in list(self._skills)[:200]:
                    del self._skills[old]
        return refusal is not None

    # ------------------------------------------------------------------ senses -> observation
    def _take(self, sensing: Sensing) -> None:
        """Keep what a reading gives once (words, sounds, raw sound) for the next observation."""
        self.sensing = sensing
        audio = sensing.audio
        if audio is None:
            return
        words = list(audio.words)
        if not words and audio.pcm and self.transcriber is not None:
            try:
                words = list(self.transcriber(audio.pcm, audio.rate))
                for heard in words:                   # recognised from its microphones: speech
                    heard.source = heard.source or "speech"
            except Exception as error:  # noqa: BLE001 — a deaf tick, not a dead body
                self.log(f"[robot] transcription failed: {type(error).__name__}: {error}")
        self._heard.extend(words)
        self._sounds.extend(audio.sounds)
        if audio.pcm and self.want_audio and self.name:
            self.audio.setdefault(self.name, []).append(
                ({"rate": audio.rate, "loudness": audio.loudness}, bytes(audio.pcm)))

    def _observe(self, sensing: Sensing, results: List[SkillResult]) -> Observation:
        """The ``Observation`` of a reading: what the camera saw (people among it also go to the safety
        layer), the events in words (its own, how skills ended, the safety layer's, the body's), the
        body felt, the clock (the simulator's, else the house's), the words and sounds kept since the
        last, and the view, depth and calibration when asked for. Writes the trace's row."""
        seen = self.perception.seen(sensing)
        head = sensing.head
        self.safety.note_people([(head[0] + s.bearing, s.distance) for s in seen
                                 if s.kind in self.people_kinds and not s.reflection])
        events = list(self._events)
        self._events = []
        for result in results:
            text = self._result_event(result)
            if text:
                events.append(text)
            for channel, running in list(self._running.items()):
                if running.id == result.id and result.status != "running":
                    del self._running[channel]
                    self._busy_said.discard(running.id)
        events.extend(self.safety.events())
        events.extend(self._body_events(sensing))
        body = self._body(sensing)
        clock, day = sensing.clock, sensing.day
        if clock is None:
            now = _house_now()                     # the house's clock, as the worlds keep it
            clock = now.hour + now.minute / 60.0 + now.second / 3600.0
            day = (now.date() - self.started).days + 1
        heard, self._heard = self._heard, []
        sounds, self._sounds = self._sounds, []
        view = square_view(sensing.camera, self.view_size) if self.view_size else None
        depth, camera = None, {}
        frame = sensing.camera
        if view is not None and frame is not None:
            camera = self._calibration(frame)
            if self.depth and frame.depth is not None:
                depth = depth_for_view(frame.depth, self.view_size)   # API 3: nearest per cell
        obs = Observation(agent=self.name or "", tick=self.tick, clock=round(float(clock), 4),
                          day=int(day or 1), seen=seen, heard=heard, sounds=sounds, body=body,
                          events=events, view=view, view_size=self.view_size if view is not None else 0,
                          media=self.computer.media(),
                          depth=depth, depth_size=self.view_size if depth is not None else 0, camera=camera,
                          limited=self._limited)
        if view is not None and frame is not None and min(frame.width, frame.height) > self.view_size \
                and any(s.face for s in seen):
            # A face in view and a camera sharper than the view: its own square, for the
            # face's crop (in this process only; never sent, ``Observation.to_dict``).
            obs.full_view = square_frame(frame)
        if self.trace is not None:
            self.trace.write(self, sensing, obs, results)
        return obs

    def _computer_tick(self, sensing: Sensing) -> None:
        """A tick of its computer: it closes when the body stands, sleeps or moves away;
        its pages turn at reading pace."""
        posture = {"resting": "lying"}.get(sensing.posture, sensing.posture)
        self._events.extend(self.computer.live(posture, self._asleep, (sensing.pose.x, sensing.pose.y)))

    def _result_event(self, result: SkillResult) -> str:
        """The words the being reads for how one of its skills ended (empty while it runs, when it was
        cancelled, and for the safety layer's own skills); keeps track of what the hand holds."""
        skill = self._skills.get(result.id)
        if result.status == "succeeded" and result.name in ("release", "place") and \
                (skill is None or skill.origin == "safety"):
            self._holding, self._held_kind = None, ""   # the safety layer put it down: it has said so
        if skill is None or skill.origin == "safety":
            return ""
        target = skill.target
        if target is None or not (target.kind or target.name):
            what = "it"
        elif target.kind == "self":
            what = "yourself"
        else:
            what = target.name or f"the {target.kind}"
        held = f"the {self._held_kind}" if self._held_kind else "it"
        if result.status == "succeeded":
            if skill.name == "grasp":
                self._holding = skill.target.id if skill.target is not None else "something"
                self._held_kind = skill.target.kind if skill.target is not None else ""
            text = PAST.get(skill.name, "")
            if skill.name in ("release", "place"):
                self._holding, self._held_kind = None, ""
            return text.format(what=what, held=held,
                               gesture={"wave": "waved", "point": "pointed"}.get(skill.text, "gestured"))
        if result.status == "failed":
            return f"you could not {describe_skill(skill)}: {result.reason or 'it did not work'}"
        if result.status == "refused":
            return f"your body would not {describe_skill(skill)}: {result.reason or 'it was refused'}"
        return ""                                       # cancelled: the safety layer has said why

    def _body_events(self, sensing: Sensing) -> List[str]:
        """What the body itself tells the being this tick: that it fell, that it dropped what it held,
        and that the battery is low (once each time it runs low)."""
        out = []
        posture = {"resting": "lying"}.get(sensing.posture, sensing.posture)
        if posture == "fallen" and self._posture != "fallen":
            out.append("you fell down")
        self._posture = posture
        if self._holding and not sensing.holding:
            out.append(f"you dropped the {self._held_kind or 'thing you held'}")
            self._holding, self._held_kind = None, ""
        low = sensing.battery < 0.2 and not sensing.charging
        if low and not self._battery_told:
            out.append("your battery is low; charge it at your charger")
        self._battery_told = low
        return out

    def _calibration(self, frame) -> Dict[str, float]:
        """``Observation.camera`` for the square view cut from the middle of ``frame``: its
        field of view (the narrower of the frame's two), the lens distortion if the frames
        are not rectified (0 when they are), and the depth sensor's range (the sensors')."""
        return {"fov": round(float(min(frame.hfov, frame.vfov)), 6),
                "k1": float(getattr(frame, "k1", 0.0) or 0.0), "k2": float(getattr(frame, "k2", 0.0) or 0.0),
                "baseline": self.sensors.camera.stereo_baseline_m,
                "depth_min": self.sensors.depth.min_m, "depth_max": self.sensors.depth.max_m}

    def _contacts(self, sensing: Sensing) -> List[Tuple[Contact, str]]:
        """The driver's contacts as the contract's (``docs/senses.md``), each with its
        link: the touch model's part for the link, the tracker's id for what it touched,
        ``grip`` when expected (a hand closing on what it grasps), ``bump`` for a bumper or
        a contact that was not there a tick before (an impact), else ``touch``."""
        out: List[Tuple[Contact, str]] = []
        now = set()
        for contact in sensing.contacts:
            ident = (self.perception.tracker.id_of(contact.other) if contact.other else None) or \
                (str(contact.other) if contact.other else "")
            key = (contact.link, ident)
            now.add(key)
            if contact.expected:
                kind = "grip"
            elif "bumper" in str(contact.link).lower() or key not in self._contacts_before:
                kind = "bump"
            else:
                kind = "touch"
            force = round(float(contact.force), 1)
            out.append((Contact(part_of(contact.link), ident, kind, force, force if kind == "bump" else 0.0),
                        str(contact.link)))
        self._contacts_before = now
        return out

    def _body(self, sensing: Sensing) -> Body:
        """The contract's ``Body`` for a reading: pose, posture (resting is the contract's ``lying``),
        what it holds and touches as the tracker's ids, and the readings felt as energy, warmth, pain
        and health (``world.sensors.Feeling``), with the need to sleep beside them. A fall is counted as
        a fault once, as the worlds count it."""
        holding = None
        if sensing.holding:
            holding = self.perception.tracker.id_of(sensing.holding) or self._holding or "something"
        linked = self._contacts(sensing)
        contacts = [c for c, _ in linked]
        touching = []
        for contact in contacts:
            if contact.other and contact.other not in touching:
                touching.append(contact.other)
        if holding and holding not in touching:
            touching.insert(0, holding)
        posture = {"resting": "lying"}.get(sensing.posture, sensing.posture)
        faults = list(sensing.faults)
        if posture == "fallen" and not self._fallen and "fell" not in faults:
            faults.append("fell")                      # a fall costs health once, as in the worlds
        self._fallen = posture == "fallen"
        # Felt exactly as the worlds feel a body with these sensors (world.sensors.Feeling):
        # the battery is energy, hot actuators warmth (and pain past 70 C), a contact past
        # its part's limit pain (ISO/TS 15066), an overheated part 0.3 health an hour.
        felt = self.feeling.feel(battery=sensing.battery, temperatures=sensing.temperatures,
                                 contacts=[(link, c.force, c.kind) for c, link in linked],
                                 faults=faults, ambient_c=sensing.ambient, seconds=TICK_SECONDS)
        # Rest is the need to sleep (time awake), as in the worlds: not a motor's heat.
        speed = math.hypot(*sensing.velocity[:2])
        self._needs.update(TICK_SECONDS, asleep=self._asleep, posture=posture, in_bed=False,
                           speed=speed, surroundings=0.5)
        self._pain = felt["pain"]
        pose = sensing.pose
        return Body(position=(round(pose.x, 4), round(pose.y, 4), round(pose.z, 4)),
                    heading=round(_wrap(pose.heading), 4),
                    gaze=(round(sensing.head[0], 4), round(sensing.head[1], 4)), posture=posture,
                    speed=round(speed, 4), holding=holding, touching=touching,
                    energy=felt["energy"], rest=round(self._needs.rest, 4), health=felt["health"],
                    warmth=felt["warmth"], pain=felt["pain"], asleep=self._asleep,
                    battery=round(max(min(float(sensing.battery), 1.0), 0.0), 4),
                    charging=bool(sensing.charging),
                    temperatures={str(k): round(float(v), 2) for k, v in sensing.temperatures.items()},
                    faults=[str(f) for f in sensing.faults], contacts=contacts)

    # ------------------------------------------------------------------ scripts (sim2real)
    def run_skill(self, skill: Skill, timeout: float = 60.0) -> SkillResult:
        """Run one skill to its end through the safety layer, ticking (scripts, checks)."""
        self.safety.beat()
        sensing = self.safety.sense()
        self._take(sensing)
        if skill.name == "walk":                      # a velocity, renewed every tick as the brain does
            ticks = max(int(round(skill.ttl / TICK_SECONDS)), 1)
            for _ in range(ticks):
                refusal = self.safety.submit(Skill("walk", velocity=skill.velocity, ttl=2 * TICK_SECONDS + 0.1,
                                                   origin=skill.origin))
                if refusal is not None:
                    return SkillResult(skill.id, skill.name, "refused", refusal, _tid(skill))
                self._step_once()
            self.safety.submit(Skill("walk", velocity=(0.0, 0.0, 0.0), origin=skill.origin))
            return SkillResult(skill.id, skill.name, "succeeded", "", _tid(skill), seconds=ticks * TICK_SECONDS)
        refusal = self.safety.submit(skill)
        if refusal is not None:
            return SkillResult(skill.id, skill.name, "refused", refusal, _tid(skill))
        self._skills[skill.id] = skill
        if skill.name in ("say", "stop"):
            self.step(TICK_SECONDS)
            return SkillResult(skill.id, skill.name, "succeeded", "", _tid(skill))
        self._running[skill.channel] = skill
        waited = 0.0
        while waited < timeout:
            for result in self._step_once():
                if result.id == skill.id and result.status != "running":
                    return result
            waited += TICK_SECONDS
        self.safety.submit(Skill("stop", origin="script"))
        return SkillResult(skill.id, skill.name, "failed", "the script's time ran out", _tid(skill))

    def step(self, seconds: float = TICK_SECONDS) -> List[SkillResult]:
        """Let time pass with no new command from the brain (scripts)."""
        out: List[SkillResult] = []
        for _ in range(max(int(round(seconds / TICK_SECONDS)), 1)):
            out.extend(self._step_once())
        return out

    def _step_once(self) -> List[SkillResult]:
        self.safety.beat()
        self.safety.wait(TICK_SECONDS)
        self.tick += 1
        self.safety.tick = self.tick
        sensing = self.safety.sense()
        self._take(sensing)
        results = self.safety.poll()
        self._computer_tick(sensing)
        self.last_observation = self._observe(sensing, results)
        return results


class TraceWriter:
    """Every tick of a body, one JSON line, for the sim-to-real checks. No words and no
    names: counts of what was heard, kinds of what was seen. The format is in
    ``docs/robot.md`` ("Recorded runs"); ``sim2real.py`` reads it. ``path=None`` keeps
    the rows in memory (``rows``)."""

    def __init__(self, path: Optional[PathLike] = None):
        self.path = Path(path) if path else None
        self.rows: List[Dict[str, Any]] = []
        self.handle = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.handle = self.path.open("a", encoding="utf-8")
        self.context: Dict[str, Any] = {}
        self.closed = False

    def write(self, world: RobotWorld, sensing: Sensing, obs: Observation, results: List[SkillResult]) -> None:
        """Write one tick's row (to the file, or to ``rows`` without one); nothing after ``close``."""
        if self.closed:
            return
        row = {
            **self.context,
            "t": round(float(sensing.stamp), 3), "tick": obs.tick,
            "driver": getattr(world.driver, "name", "robot"),
            "results": [{"skill": r.name, "status": r.status, "seconds": round(r.seconds, 3)}
                        for r in results],
            "running": sorted(s.name for s in world._running.values()),
            "pose": [round(sensing.pose.x, 3), round(sensing.pose.y, 3), round(sensing.pose.heading, 4)],
            "velocity": [round(v, 3) for v in sensing.velocity],
            "seen": [{"kind": s.kind, "id": s.id, "distance": s.distance, "bearing": s.bearing,
                      "reflection": s.reflection} for s in obs.seen],
            "heard": len([h for h in obs.heard if not h.own]), "sounds": len(obs.sounds),
            "contacts": [{"link": c.link, "force": round(c.force, 1), "person": c.person,
                          "expected": c.expected} for c in sensing.contacts],
            "holding": bool(sensing.holding), "payload": round(sensing.payload, 3),
            "battery": round(sensing.battery, 5),
            "temperatures": {k: round(v, 2) for k, v in sensing.temperatures.items()},
            "faults": len(sensing.faults), "estop": bool(sensing.estop),
            "safety": world.safety.rules(),
        }
        if self.handle is not None:
            self.handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        else:
            self.rows.append(row)

    def close(self) -> None:
        """Stop writing and close the file."""
        self.closed = True
        if self.handle is not None:
            self.handle.close()
            self.handle = None


# ------------------------------------------------------------------ helpers
def _driver(kind: str, options: Dict[str, Any], seed: int, view: int) -> RobotDriver:
    """The driver a configuration's ``[driver] kind`` names: ``sim`` (the simulated body), ``ros2``, or
    ``package.module:Class``, each built with the section's ``options``."""
    if kind == "sim":
        from .sim_driver import SimDriver

        at = options.pop("at", None)
        return SimDriver(seed=int(options.pop("seed", seed)), view=view,
                         at=tuple(at) if at is not None else None, **options)
    if kind == "ros2":
        from .ros2_driver import Ros2Driver

        return Ros2Driver(**options)
    module, _, name = kind.partition(":")
    if not name:
        raise ValueError(f"driver kind is 'sim', 'ros2' or 'package.module:Class', not {kind!r}")
    return getattr(importlib.import_module(module), name)(**options)


def _toml_dict(path: Path) -> Dict[str, Any]:
    import tomllib

    with path.open("rb") as handle:
        return tomllib.load(handle)


def _merge(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for key, value in extra.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def _tid(skill: Skill) -> Optional[str]:
    return skill.target.id if skill.target is not None else None
