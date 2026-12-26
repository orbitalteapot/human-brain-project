"""The reference world's robot senses: where ``world/sensors.py``'s models meet ``World``.

``World`` calls these at a few points (joining, a bump, a touch, a fall, speech, needs,
the observation), so its own rules stay where they are. A being whose sensors are
``ideal`` (the default) is untouched by all of it: same render, same pain, same voice
— everything before API 3 behaves as it did.

Which sensors a being has: the world's (``World(sensors=...)``) or a join's
(``set_sensors``) when given, else its body file's (``world/bodies``: the ``sensors``
section, ``BodySpec.sensor_spec``; ``embodied``). Its battery is its body's when the body
file has one (capacity and draw by activity, ``RobotBody(body=...)``), else its sensors'.

What a body with real sensors gets:

* its view through ``CameraModel`` (lens, exposure, noise, blur, white balance) and, if
  it asked (``set_depth``), a depth image through ``DepthModel`` aligned with it;
* ``Body.contacts`` — every touch, grip, bump, support and press since its last
  observation, with forces; a hard bump, or a held thing pressed into its hand by one,
  hurts by the force model instead of the old fixed amounts;
* a battery that drains and charges at the ``charger`` (added to the house when the
  first body with a battery joins), actuator temperatures and faults, and what they are
  felt as (``RobotBody.feel``);
* its own voice heard through its head's microphones, its speech coming from its head,
  how long a sound took to arrive (``delay``), and its own motors and fan as sounds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from .api import TICK_SECONDS, Contact, Heard, Sound
from .sensors import (CameraModel, DepthModel, RobotBody, SensorSpec, db_gain, encode_depth,
                      grip_force, impact_force, mass_of, optics, own_noise_db, pain_of, sensor_spec,
                      world_loudness)

#: The charger's place when the house has none: by the designed house's bedroom north wall,
#: near where a being wakes (``place.spawn["being"]``); another home's is found there
#: (``ensure_charger``).
CHARGER_AT = (3.6, 7.72)
#: A body that shut down away from its charger is carried there after this long (once a shut-down).
RESCUE_SECONDS = 600.0
#: Fall impact: the head's height fallen through, roughly (m).
FALL_HEIGHT = 1.0


@dataclass
class Senses:
    """One being's sensors and their state."""

    spec: SensorSpec
    robot: Optional[RobotBody] = None
    depth: bool = False                     # it asked for depth (``set_depth``)
    camera: Optional[CameraModel] = None
    depth_model: Optional[DepthModel] = None
    touches: Dict[Tuple[str, str, str], Contact] = field(default_factory=dict)
    felt_warmth: Optional[float] = None
    from_body: bool = False                 # chosen by its body file, not by the world or a join
    shut_down: bool = False
    shut_at: int = 0
    rescued: bool = False                   # carried to its charger in this shut-down already
    dock: Optional[Tuple[float, float]] = None    # where a rescue put it, out of the charger's reach
    last_turn: Tuple[float, float] = (0.0, 0.0)   # heading + gaze yaw, gaze pitch at the last view
    last_tick: int = -1

    @property
    def ideal(self) -> bool:
        """Whether its sensors are ideal (the reference world's perfect eyes, ears and touch)."""
        return self.spec.ideal


def battery_body(agent):
    """The body file whose battery is its battery (``world.bodies.BodySpec``), or None."""
    spec = getattr(agent, "spec", None)
    return spec if spec is not None and getattr(spec, "battery", None) else None


def attach(world, agent, value, from_body: bool = False) -> Senses:
    """Give ``agent`` the sensors of ``value`` (a name, a section, a spec, None). Its
    battery is its body file's when that has one (``battery_body``)."""
    spec = sensor_spec(value)
    old = getattr(agent, "senses", None)
    robot = None
    body = battery_body(agent)
    if spec.battery.capacity_wh > 0 or spec.thermal.enabled or body is not None:
        soc = old.robot.soc if old is not None and old.robot is not None else 0.8
        robot = RobotBody(spec, soc=soc, body=body)
    senses = Senses(spec, robot, depth=bool(old.depth) if old is not None else False, from_body=from_body)
    agent.senses = senses
    if robot is not None and robot.has_battery:
        ensure_charger(world)
    return senses


def embodied(world, agent) -> Optional[Senses]:
    """It has a body (a join, or a new body): its sensors follow the body file's
    ``sensors`` section, unless the world or a join chose them (those stay, their battery
    the new body's). A body whose sensors are ideal and that has no battery is given none:
    the reference world as it always was."""
    old = of(agent)
    if getattr(world, "sensors", None) is not None or (old is not None and not old.from_body):
        return attach(world, agent, old.spec, from_body=False) if old is not None else None
    spec = agent.spec.sensor_spec() if getattr(agent, "spec", None) is not None else sensor_spec(None)
    if spec.ideal and battery_body(agent) is None:
        if old is not None and old.depth:
            return attach(world, agent, spec, from_body=True)
        agent.senses = None
        return None
    return attach(world, agent, spec, from_body=True)


def of(agent) -> Optional[Senses]:
    """A body's senses (``Senses``), or None when it has the reference world's ideal ones."""
    return getattr(agent, "senses", None)


def real(agent) -> Optional[Senses]:
    """The senses of a body that has real (non-ideal) sensors, else None."""
    s = of(agent)
    return s if s is not None and not s.ideal else None


# ---------------------------------------------------------------- the charger --
def ensure_charger(world) -> None:
    """A ``charger`` in the house (a Seen thing, fixed to the floor), if none is: at
    ``CHARGER_AT`` when a room of the house holds that spot and it is clear (the designed
    house), else on free floor where the being wakes (an imported home, whose rooms are
    elsewhere: the spot would be outside every wall, where no body walks to it)."""
    from .place import ThingSpec
    from .world import Thing

    if any(t.kind == "charger" for t in world.things.values()):
        return
    x, y = CHARGER_AT
    place = world.place
    zone = place.zone(place.zone_at(x, y))
    if zone is None or not zone.indoor or world.blockers.collides(x, y, 0.2):
        wake = place.spawn.get("being", (x, y, 0.0))
        x, y = world.free_spot(float(wake[0]), float(wake[1]), radius=0.3)
    spec = ThingSpec("charger", "charger", "floor", (x, y), 0.35, (0.2, 0.22, 0.25), movable=False,
                     label="charger")
    world.things["charger"] = Thing.from_spec(spec, 0.0)


def charger(world):
    """The house's charger thing, or None when there is none."""
    return next((t for t in world.things.values() if t.kind == "charger"), None)


def charges(agent) -> bool:
    """A body with a battery: it charges, it does not eat."""
    s = of(agent)
    return s is not None and s.robot is not None and s.robot.has_battery


def overheated(agent, part: str) -> bool:
    """``part`` (``legs``, ``arms``) has overheated and not yet cooled (a fault)."""
    s = of(agent)
    return s is not None and s.robot is not None and s.robot.derated(part)


def docked(world, agent) -> bool:
    """Standing (or sitting, lying) still at the charger: it charges. Within ``dock_m`` of
    it, or still where a rescue put it when no free floor was within that reach (``dock``,
    forgotten once it moves from there)."""
    s = of(agent)
    found = charger(world)
    if s is None or s.robot is None or found is None or found.held_by:
        return False
    if s.dock is not None and math.hypot(agent.x - s.dock[0], agent.y - s.dock[1]) > 0.05:
        s.dock = None                                # it left the spot it was carried to
    x, y, _ = world.thing_position(found)
    near = math.hypot(agent.x - x, agent.y - y) <= s.spec.battery.dock_m or s.dock is not None
    return near and agent.speed < 0.05


def dock_spot(world, agent, x: float, y: float, reach: float) -> Optional[Tuple[float, float]]:
    """A free spot for ``agent`` beside the charger at (x, y) and within ``reach`` of it:
    rings from just clear of the charger (its body's radius and 0.2 m) out to ``reach``,
    0.1 m apart, 16 directions each, the first towards -y as a rescue always put it. None
    when the floor there is all taken."""
    radius = min(agent.radius + 0.2, reach)
    while radius <= reach + 1e-9:
        for k in range(16):
            angle = k * math.pi / 8.0 - math.pi / 2.0
            px, py = x + radius * math.cos(angle), y + radius * math.sin(angle)
            if world._body_blocked(px, py, agent.radius, agent.id) is None:
                return px, py
        radius += 0.1
    return None


# ------------------------------------------------------------------- needs --
def live(world, agent) -> bool:
    """Move its battery and temperatures on a tick and feel them. True when it is shut
    down (empty), so the world's own waking rules are skipped."""
    s = of(agent)
    if s is None or s.robot is None or agent.needs is None:
        return False
    robot, needs = s.robot, agent.needs
    if getattr(agent, "spec", None) is not None and hasattr(world, "carrying"):
        carrying = world.carrying(agent)             # both hands, by world/bodies/objects.json
    else:
        holding = world.things.get(agent.holding) if agent.holding else None
        carrying = mass_of(holding.kind, holding.size) if holding is not None else 0.0
    acting = bool(agent.gesture) or any(c.kind == "touch" for c in s.touches.values())
    activity = None
    if robot.body is not None and hasattr(world, "skills"):
        activity = world.skills.activity(agent)     # one battery model: the body file's draw
        if activity == "standing" and acting:
            activity = "manipulating"
    for text in robot.update(TICK_SECONDS, speed=agent.speed, carrying_kg=carrying, acting=acting,
                             asleep=agent.asleep, surroundings=world.surroundings(agent.x, agent.y),
                             docked=docked(world, agent), activity=activity,
                             air_c=world.air_c(agent.x, agent.y) if hasattr(world, "air_c") else None):
        world._event(agent, text)
    felt = robot.feel(needs.energy, needs.warmth, needs.pain, needs.health, TICK_SECONDS)
    needs.energy, needs.pain, needs.health = felt["energy"], felt["pain"], felt["health"]
    s.felt_warmth = felt["warmth"]
    if not robot.has_battery:
        return False
    stop = s.spec.battery.shutdown
    if not s.shut_down and robot.soc <= stop and not robot.charging:
        s.shut_down, s.shut_at, s.rescued = True, world.tick, False
        world._fall_asleep(agent, "your battery is empty: you shut down")
        return True
    if s.shut_down:
        if robot.soc > stop + 0.05:
            s.shut_down = False
            agent.asleep = True                       # so that waking says so
            world._wake(agent, "you started up again")
            return True
        if not robot.charging and not s.rescued and (world.tick - s.shut_at) * TICK_SECONDS >= RESCUE_SECONDS:
            found = charger(world)
            s.rescued = True                          # once a shut-down: not every tick after
            if found is not None:
                x, y, _ = world.thing_position(found)
                agent.seat, agent._seat_z, agent.posture = None, 0.0, "sitting"
                spot = dock_spot(world, agent, x, y, s.spec.battery.dock_m)
                if spot is None:                      # no free floor in its reach: it docks where it is put
                    spot = world.free_spot(x, y - 0.5, agent.id)
                    s.dock = spot
                agent.x, agent.y = spot
                world._event(agent, "someone carried you to your charger")
        agent.asleep = True
        return True
    return False


def speed_scale(agent) -> float:
    """How much of its speed its legs give now (an overheated leg is derated)."""
    s = of(agent)
    if s is None or s.robot is None:
        return 1.0
    return 0.5 if s.robot.derated("legs") else 1.0


# ---------------------------------------------------------------- contacts --
def _record(s: Senses, contact: Contact) -> None:
    key = (contact.part, contact.other, contact.kind)
    old = s.touches.get(key)
    if old is None:
        s.touches[key] = contact
    else:
        old.force = max(old.force, contact.force)
        old.impact = max(old.impact, contact.impact)


def bump(world, agent, tag: str, speed: float) -> Optional[float]:
    """A collision at ``speed``: recorded as a contact (and on the other body, if it was
    one). Returns the pain it causes by the force model, or None for an ideal body (the
    world's old fixed amounts)."""
    s = of(agent)
    if s is None:
        return None
    touch = s.spec.touch
    force = impact_force(speed, "torso", touch)
    _record(s, Contact("torso", tag, "bump", 0.0, round(force, 1)))
    pain = pain_of(force, "torso", touch, transient=True) if touch.enabled else None
    if agent.holding and touch.enabled:
        # What it held was pressed between it and what it hit: a crushed grip.
        hand = impact_force(speed, "right_hand", touch)
        _record(s, Contact("right_hand", agent.holding, "press", 0.0, round(hand, 1)))
        pain = max(pain or 0.0, pain_of(hand, "right_hand", touch, transient=True))
    other = world.agents.get(tag)
    if other is not None and of(other) is not None:
        _record(of(other), Contact("arm", agent.id, "bump", 0.0, round(impact_force(speed, "arm", touch), 1)))
    return pain


def fell(world, agent) -> None:
    """It fell: the floor's impact on its back, and (a robot) a fault that costs health."""
    s = of(agent)
    if s is None:
        return
    speed = math.sqrt(2.0 * 9.81 * FALL_HEIGHT)
    _record(s, Contact("back", "floor", "bump", 0.0, round(impact_force(speed, "back", s.spec.touch,
                                                                     s.spec.touch.body_mass_kg), 1)))
    if s.robot is not None:
        s.robot.fault("fell")


def touched(world, agent, other: str, part: str = "right_hand", force: float = 3.0,
            kind: str = "touch") -> None:
    """A gentle contact: its hand on something, or someone's hand on it."""
    s = of(agent)
    if s is not None:
        _record(s, Contact(part, other, kind, round(force, 1), 0.0))


def press(world, name: str, part: str = "arm", force: float = 20.0, other: str = "",
          impact: bool = False) -> float:
    """Push or squeeze a body (a scenario, a researcher's protocol, a test): ``force``
    newtons on ``part``, steady or (``impact``) as a blow. Returns the pain it caused."""
    agent = world.agent(name)
    s = of(agent) or attach(world, agent, None)
    contact = Contact(part, other, "press", 0.0 if impact else round(force, 1), round(force, 1) if impact else 0.0)
    _record(s, contact)
    pain = pain_of(force, part, s.spec.touch, transient=impact)
    if pain > 0.0 and agent.needs is not None:
        agent.needs.hurt(pain)
        world._event(agent, f"something pressed hard on your {part.replace('_', ' ')}")
    elif force >= s.spec.touch.detect_n:
        world._event(agent, f"something touched your {part.replace('_', ' ')}")
    return pain


def contacts(world, agent) -> List[Contact]:
    """Its contacts since the last observation, and the steady ones now: a grip on what
    it holds, the seat it sits or lies on."""
    s = of(agent)
    if s is None:
        return []
    out = list(s.touches.values())
    s.touches = {}
    touch = s.spec.touch
    if agent.holding and agent.holding in world.things:
        thing = world.things[agent.holding]
        out.append(Contact("right_hand", thing.id, "grip", round(grip_force(mass_of(thing.kind, thing.size), touch), 1)))
    if agent.seat:
        part = "back" if agent.posture == "lying" else "seat"
        out.append(Contact(part, agent.seat, "support", round(touch.body_mass_kg * 9.81, 1)))
    return out


# ------------------------------------------------------------------- hearing --
def speech_source(agent, loudness: float) -> Tuple[float, float]:
    """(height, loudness) its speech leaves its head with."""
    s = real(agent)
    if s is None:
        return agent.eye_z, loudness
    return agent.eye_z - s.spec.speaker.mouth_drop_m, loudness * db_gain(s.spec.speaker.level_db - s.spec.hearing.voice_db)


def own_voice(listener, text: str, loudness: float) -> Heard:
    """Its own voice, heard back through its own head's microphones."""
    s = real(listener)
    if s is None or s.spec.speaker.mic_distance_m <= 0:
        return Heard(listener.name, text, 0.0, 0.0, 1.0, own=True)
    d = s.spec.speaker.mic_distance_m
    return Heard(listener.name, text, 0.0, round(d, 4), round(loudness / (1.0 + d), 4), own=True,
                 delay=round(d / 343.0, 5))


def delay(world, listener, x: float, y: float) -> float:
    """How long a sound made at (x, y) took to reach ``listener``: the straight path if
    nothing is in the way, else round through the nearest open door. 0 for an ideal body."""
    if real(listener) is None or not real(listener).spec.hearing.acoustics:
        return 0.0
    return round(path_length(world, (x, y), (listener.x, listener.y)) / 343.0, 5)


def path_length(world, a: Tuple[float, float], b: Tuple[float, float]) -> float:
    """The shortest way sound goes from ``a`` to ``b``: straight, or through one open door."""
    straight = math.hypot(b[0] - a[0], b[1] - a[1])
    if not world.blockers.crossings(a, b):
        return straight
    best = None
    for door in world.doors.values():
        if not door.open:
            continue
        mid = ((door.a[0] + door.b[0]) / 2.0, (door.a[1] + door.b[1]) / 2.0)
        if world.blockers.crossings(a, mid) or world.blockers.crossings(mid, b):
            continue
        length = math.hypot(mid[0] - a[0], mid[1] - a[1]) + math.hypot(b[0] - mid[0], b[1] - mid[1])
        best = length if best is None else min(best, length)
    return best if best is not None else straight


def own_sounds(agent) -> List[Sound]:
    """Its own motors and fan, as its microphones hear them."""
    s = real(agent)
    if s is None or not s.spec.hearing.acoustics:
        return []
    warm = s.robot is not None and s.robot.warm()
    acting = bool(agent.gesture)
    db = own_noise_db(s.spec.hearing, agent.speed, warm, acting)
    if db <= 0.0:
        return []
    return [Sound("motors" if agent.speed > 0.02 or acting else "fan", 0.0, 0.0,
                  round(world_loudness(db, s.spec.hearing), 4))]


# ------------------------------------------------------------------- the body --
def body_fields(agent, needs) -> Dict[str, object]:
    """API 3 ``Body`` fields, and the felt warmth, for an observation."""
    s = of(agent)
    if s is None:
        return {}
    out: Dict[str, object] = {}
    if s.robot is not None:
        out.update(s.robot.body_fields())
        if s.felt_warmth is not None:
            out["warmth"] = round(s.felt_warmth, 4)
    return out


# ------------------------------------------------------------------- the eyes --
def fov(agent) -> Optional[float]:
    """The field of view (radians) of a body's real camera, its square view's; None for a body
    with ideal eyes (the world's ``FIELD_OF_VIEW``)."""
    s = real(agent)
    return None if s is None else s.spec.camera.square_fov


def wants_sensing(agent) -> bool:
    """Whether its view is made through its sensors (``see``) rather than rendered plainly: it
    has real sensors, or it asked for depth."""
    s = of(agent)
    return s is not None and (not s.ideal or s.depth)


def see(world, agent, size: int) -> Tuple[bytes, Optional[bytes], Dict[str, float]]:
    """The view (and depth, if asked for) through its camera: rendered at the lens's
    wider pinhole field, then through the camera and depth models."""
    s = of(agent)
    if s.camera is None or s.camera.lens.size != size:
        seed = world.seed * 1000 + int(agent.id[1:] or 0)
        s.camera = CameraModel(s.spec.camera, size, seed=seed)
        s.depth_model = DepthModel(s.spec.depth, s.spec.camera, size, seed=seed)
    lens = s.camera.lens
    if world._renderer is None:
        from .eyes import Eyes
        world._renderer = Eyes(world)
    rendered, z, glass, mirror = world._renderer.render(agent, lens.render_size, fov=lens.render_fov,
                                                        extras=True)
    yaw, pitch = agent.heading + agent.gaze_yaw, agent.gaze_pitch
    rates = (0.0, 0.0)
    if s.last_tick >= 0 and world.tick > s.last_tick:
        dt = (world.tick - s.last_tick) * TICK_SECONDS
        turned = math.atan2(math.sin(yaw - s.last_turn[0]), math.cos(yaw - s.last_turn[0]))
        rates = (turned / dt, (pitch - s.last_turn[1]) / dt)
    s.last_turn, s.last_tick = (yaw, pitch), world.tick
    view = s.camera.apply(rendered, dt=TICK_SECONDS, yaw_rate=rates[0], pitch_rate=rates[1])
    depth = None
    if s.depth and s.spec.depth.mode != "none":
        depth = encode_depth(s.depth_model.apply(z, view, glass, mirror))
    return np.ascontiguousarray(view, dtype=np.uint8).tobytes(), depth, optics(s.spec)
