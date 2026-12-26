"""The robot bridge and its hard safety layer (``world/robot/``, ``docs/robot.md``).

These hold:

* the brain lives a short life in the simulated humanoid through ``--world robot:``,
  and every tick its ``Action`` becomes skills and the body becomes an ``Observation``;
* the simulated body is its body file (``optimus_like`` unless the configuration names
  another): speeds, turn rate, reach, eye height, what it carries, how long a skill
  takes and its battery come from the file, and a changed file changes them; the
  owner's safety limits may be stricter;
* the chain holds in detail: what it sees has stable ids it can act on; turning,
  walking, grasping, speaking and letting go reach the body and come back as events;
* each safety rule refuses or stops as the owner configured, and the being is told
  (and the research record is written): speed and acceleration, people near, the
  refusal list, keep-out zones and the boundary, contact force, grip, carried weight;
* no heartbeat stops the body within the deadline; the emergency stop wins over
  everything and holds until a person resets it;
* the safety layer and its configuration are out of the self-change gate's reach;
* ``--world robot:`` makes self-change wait for the owner (``propose``);
* the ROS 2 skeleton loads without ROS 2; the sim-to-real check flags a gap.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from world.api import Action, Observation
from world.robot import (Perception, RobotWorld, SafetyConfig, SafetyLayer, Skill, StandInDetector,
                         Tracker)
from world.robot.driver import CameraFrame, Contact, Detection, Pose, Target
from world.robot.perception import locate
from world.robot.sim_driver import SimDriver

REPO = Path(__file__).resolve().parents[1]
COUNTER = (8.5, 6.9, math.pi / 2)            # in the kitchen, the cup on the counter ahead, in reach


def quiet(*_args, **_kwargs) -> None:
    pass


@pytest.fixture
def bodies():
    made = []

    def make(at=COUNTER, people=False, record=None, masses=None, body="optimus_like", **limits):
        from world import World

        # The old 90-degree pinhole eye: these places were chosen for it (a body file's own
        # camera, optimus_like's 83.6-degree square view, is tested in test_body_senses_replay).
        world = World(seed=1, people=people, start="10:00", sensors="ideal")
        for kind, mass in (masses or {}).items():                    # what the world says it weighs
            world.things[kind].mass = mass
        driver = SimDriver(world=world, at=at, body=body)
        config = SafetyConfig.load()                   # the owner's defaults
        config.heartbeat = 5.0                         # tests think between ticks
        for name, value in limits.items():
            setattr(config, name, value)
        safety = SafetyLayer(driver, config, record=record, log=quiet)
        bridge = RobotWorld(driver, safety, Perception(StandInDetector()), log=quiet)
        made.append(bridge)
        return bridge, bridge.join("kit")

    yield make
    for bridge in made:
        bridge.leave("kit")


def seen(obs: Observation, kind: str):
    return next(s for s in obs.seen if s.kind == kind)


def live(bridge: RobotWorld, action: Action, ticks: int = 1):
    events, obs = [], None
    for _ in range(ticks):
        obs = bridge.act("kit", action)
        events.extend(obs.events)
    return obs, events


def visitor(bridge: RobotWorld, x: float, y: float, name: str = "Ada"):
    world = bridge.driver.world
    if name not in world.names:
        world.join(name, "visitor")
    world.place_agent(name, x, y)


# ------------------------------------------------------------------ a life
def test_a_short_life_in_the_simulated_body_through_world_robot(tmp_path):
    import torch

    import live_in_world
    from test_embodiment import tiny

    config = tmp_path / "robot.toml"
    config.write_text(f"""
[driver]
kind = "sim"
[driver.options]
people = true
start = "08:00"
at = [8.0, 6.0, 1.5708]
[perception]
detector = "standin"
[perception.options]
noise = 0.01
dropout = 0.05
[safety]
config = "{(REPO / 'world/robot/safety.toml').as_posix()}"
[safety.overrides.heartbeat]
deadline = 5.0
[bridge]
trace = "trace.jsonl"
""")
    args = SimpleNamespace(
        world=f"robot:{config}", checkpoint=tmp_path / "brain.pt", state=tmp_path / "world.state",
        name="Kit", kind="being", window="01:00-05:00", corpora=tmp_path / "corpora",
        journal=tmp_path / "journal.txt", workspace=tmp_path / "workspace", voice="",
        consult=[], no_mind=True, fast=True, total_steps=100, seed=0)
    living = live_in_world.Living(args, tiny("text,scene"), torch.device("cpu"))
    try:
        assert isinstance(living.world, RobotWorld) and living.paced
        assert living.world.safety.config.heartbeat == 5.0           # overrides: simulated only
        living.run(ticks=12)
        assert len(living.recorder) == 12
        chain = list(living.world.sent)
        assert [tick for tick, _, _ in chain] == list(range(12))
        for _, action, skills in chain:                              # every Action became skills
            assert isinstance(action, Action)
            names = {s.name for s in skills}
            assert names <= {"walk", "walk_to", "look_at", "say", "grasp", "release", "place", "touch", "open",
                             "close", "sit", "stand", "rest", "gesture", "cook", "stop", "reach"}
        obs = living.being.observation
        assert isinstance(obs, Observation) and obs.tick == 12 and obs.agent == "Kit"
        assert Observation.from_dict(json.loads(json.dumps(obs.to_dict()))).tick == 12
        assert 0.0 < obs.body.energy <= 1.0 and obs.body.posture in ("standing", "sitting", "lying", "fallen")
        assert living.world.driver.commands                          # the body was commanded
        assert all(math.hypot(*c.velocity[:2]) <= 0.6 + 1e-9 for c in living.world.driver.commands)
    finally:
        living.close()
    lines = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    assert len(lines) == 13                                          # every tick: no words, no names
    assert all(set(s) == {"kind", "id", "distance", "bearing", "reflection"} for r in lines for s in r["seen"])
    assert all(isinstance(r["heard"], int) for r in lines)


def test_the_chain_of_observation_and_action_holds(bodies):
    bridge, obs = bodies()
    cup = seen(obs, "cup")
    assert cup.id != "cup" and cup.id.startswith("cup-")              # the tracker's id, not the simulator's
    heading = obs.body.heading
    obs, _ = live(bridge, Action(turn=0.5), 3)
    assert obs.body.heading != pytest.approx(heading)
    obs, _ = live(bridge, Action(turn=-0.5), 3)
    assert seen(obs, "cup").id == cup.id                              # still the same cup
    obs, events = live(bridge, Action(verb="grab", target=cup.id), 12)      # the body takes 2 s over it
    grasp = [c for c in bridge.driver.commands if c.name == "grasp"]
    assert len(grasp) == 1 and grasp[0].target.native == "cup"       # one skill, not one per tick
    assert grasp[0].force <= bridge.safety.config.max_grip
    assert "you took hold of the cup" in events and obs.body.holding == cup.id
    obs, events = live(bridge, Action(say="hello"), 2)
    assert any(h.own and h.text == "hello" for h in obs.heard) or any(
        c.name == "say" and c.text == "hello" for c in bridge.driver.commands)
    obs, events = live(bridge, Action(verb="drop"), 4)
    assert "you let go of the cup" in events and obs.body.holding is None
    _, events = live(bridge, Action(verb="eat", target=cup.id))
    assert "this body does not eat; it charges at its charger" in events
    obs, events = live(bridge, Action(verb="open", target="nothing-1"), 2)
    assert any(e.startswith("you could not open") for e in events)


# ------------------------------------------------------------------ its computer
DESK = (9.8, 2.3, math.pi / 2)              # in the study, the desk and its computer ahead


def test_its_computer_at_the_desk_shows_its_look_ups_as_the_worlds_do(bodies, tmp_path):
    """Sitting at its desk, the robot opens its computer: the bridge's screen lights (no
    skill is sent: nothing moves for it), the page its look-up brought back
    (``Action.page``) goes on it and comes back as ``Media(source="computer")``, a screenful
    at a time at reading pace, and a real screen at the desk shows the same; standing up
    closes it, and a page sent to a closed computer is refused in the worlds' words."""
    shown = []

    class Screen:                                   # the real screen at the desk
        def show(self, state):
            shown.append(state)

    bridge, obs = bodies(at=DESK)
    bridge.computer.screen = Screen()
    computer = seen(obs, "computer")
    obs, events = live(bridge, Action(verb="open", target=computer.id))
    assert "sit at the desk to use the computer" in events and obs.media == []
    obs, events = live(bridge, Action(verb="sit", target=seen(obs, "desk").id), 20)     # 3 s to sit
    assert obs.body.posture == "sitting"
    before = len(bridge.driver.commands)
    obs, events = live(bridge, Action(verb="open", target=computer.id))
    assert "you opened the computer: its screen lit up" in events
    assert bridge.driver.commands[before:] == []                     # nothing moved for it
    screen = [m for m in obs.media if m.source == "computer"]
    assert len(screen) == 1 and screen[0].item == "" and "Look something up" in screen[0].text
    assert shown[-1]["on"] is True

    page = {"title": "Clouds  & Rain", "text": "cumulonimbus " * 200, "url": "https://example.org/clouds"}
    obs, events = live(bridge, Action(page=page))
    assert "your computer shows Clouds & Rain" in events
    screen = next(m for m in obs.media if m.source == "computer")
    assert (screen.title, screen.url, screen.item) == ("Clouds & Rain", page["url"], page["url"])
    assert screen.position == 1.0 and screen.duration == 3.0 and screen.text.startswith("cumulonimbus")
    assert shown[-1]["title"] == "Clouds & Rain" and shown[-1]["screen"] == 1 and shown[-1]["text"]
    obs, events = live(bridge, Action(page=page))                    # the same page: it stays
    assert not any(e.startswith("your computer shows") for e in events)
    obs, _ = live(bridge, Action(), 100)                             # ~69 words: about 19 s a screenful
    assert next(m for m in obs.media if m.source == "computer").position == 2.0 and shown[-1]["screen"] == 2
    _, events = live(bridge, Action(page=["not", "a", "page"]))
    assert "your computer cannot show that" in events

    obs, events = live(bridge, Action(verb="stand"), 20)
    assert "the computer closed: you left the desk" in events and obs.media == []
    assert shown[-1]["on"] is False
    _, events = live(bridge, Action(page=page))
    assert "your computer is not open: sit at the desk and open it first" in events
    obs, events = live(bridge, Action(verb="close", target=computer.id))
    assert "the computer is already closed" in events

    # Sitting on the floor 1.8 m from it is not sitting at it; and the configuration names
    # the real screen.
    far, obs = bodies(at=(9.8, 1.6, math.pi / 2))
    obs, _ = live(far, Action(verb="sit"), 20)
    obs, events = live(far, Action(verb="open", target=seen(obs, "computer").id))
    assert obs.body.posture == "sitting" and "it is too far to reach" in events
    assert not far.computer.on and obs.media == []
    config = tmp_path / "robot.toml"
    config.write_text(f"""
[driver]
kind = "sim"
[driver.options]
people = false
[safety]
config = "{(REPO / 'world/robot/safety.toml').as_posix()}"
[computer]
screen = "test_robot_bridge:RecordingScreen"
[computer.options]
label = "study"
""")
    configured = RobotWorld.from_config(config, log=quiet)
    assert isinstance(configured.computer.screen, RecordingScreen) and configured.computer.screen.label == "study"


class RecordingScreen:
    """A real screen at the desk, for the configuration test."""

    def __init__(self, label: str = ""):
        self.label = label
        self.states = []

    def show(self, state) -> None:
        self.states.append(state)


# ------------------------------------------------------------------ the body file
def _body_file(folder: Path, name: str, **changes) -> Path:
    """optimus_like with ``changes`` (nested tables replaced whole), as a file of its own."""
    data = json.loads((REPO / "world" / "bodies" / "optimus_like.json").read_text())
    data.update(name=name, **changes)
    path = folder / f"{name}.json"
    path.write_text(json.dumps(data))
    return path


#: A grasp that never slips, a door that never sticks: what a body can do is then all reach
#: and load, not chance.
CERTAIN = {"grasp": {"default": 1.0, "by_shape": {}, "by_kind": {}, "tiny_size": 0.0, "tiny_factor": 1.0,
                     "heavy_penalty": 0.0, "other_hand_busy": 1.0},
           "slip_per_metre": {"default": 0.0}, "stick": {"door": 0.0, "lid": 0.0}}


def _driver(body, at=(8.5, 6.5, math.pi / 2)) -> SimDriver:
    from world import World

    driver = SimDriver(world=World(seed=1, people=False, start="10:00"), at=at, body=body)
    driver.connect("kit")
    driver.limit(5.0, 5.0, 100.0, 40.0)               # no owner's limits here: the body's own
    return driver


def _body_does(driver: SimDriver) -> dict:
    """What the body does: its top walking speed and turn rate, whether its arm reaches the
    cup 1.05 m away (and how long a grasp took), and the battery an idle half minute uses."""
    out = {}
    world = driver.world
    world.place_agent("kit", 6.0, 1.2, math.pi / 2)                 # up the hall
    driver.start(Skill("walk", velocity=(3.0, 0.0, 0.0), ttl=5.0))
    driver.wait(1.4)
    out["speed"] = driver.sense().velocity[0]
    driver.stop()
    heading = driver.agent.heading
    driver.start(Skill("walk", velocity=(0.0, 0.0, 6.0), ttl=5.0))
    driver.wait(0.4)
    out["turn"] = ((driver.agent.heading - heading + math.pi) % (2 * math.pi) - math.pi) / 0.4
    driver.stop()
    world.place_agent("kit", 8.5, 6.5, math.pi / 2)                 # the cup 1.05 m from its centre
    driver.poll()
    driver.start(Skill("grasp", target=Target(id="cup-1", kind="cup", native="cup")))
    results = []
    for _ in range(60):
        driver.wait(0.2)
        results += [r for r in driver.poll() if r.name == "grasp"]
        if results:
            break
    out["grasp"] = (results[0].status, results[0].reason, results[0].seconds)
    out["payload"] = driver.sense().payload
    if driver.agent.holding:
        driver.start(Skill("release"))
        driver.wait(2.0)
    before = driver.sense().battery
    driver.wait(30.0)
    out["battery"] = before - driver.sense().battery
    return out


def test_the_simulated_body_has_one_battery_the_worlds():
    """The charge the bridge feels is the charge the world keeps (world/sensing.py): the
    driver keeps no battery of its own. It starts where the driver says, drains as the
    world drains it, does not charge resting away from its charger, and charges at the
    world's charger (its dock) — the world's observation and the driver's reading agree."""
    from world import World
    from world.sensing import charger, of

    world = World(seed=1, people=False, start="10:00")
    driver = SimDriver(world=world, at=(8.5, 6.5, math.pi / 2), battery=0.5)
    driver.connect("kit")
    cell = of(driver.agent).robot
    assert cell.soc == pytest.approx(0.5) and driver.sense().battery == pytest.approx(0.5)

    def agree() -> float:
        reading = driver.sense()
        assert reading.battery == cell.soc and reading.charging == cell.charging
        assert world.observe("kit").body.battery == pytest.approx(reading.battery, abs=1e-4)
        return reading.battery

    driver.start(Skill("walk", velocity=(0.6, 0.0, 0.0), ttl=5.0))
    driver.wait(2.0)
    walked = agree()
    assert walked < 0.5
    driver.stop()
    driver.start(Skill("rest"))
    driver.wait(6.0)
    assert driver.agent.posture == "lying" and [r.status for r in driver.poll() if r.name == "rest"] == ["succeeded"]
    rested = agree()
    assert rested < walked and not driver.sense().charging          # resting is not its dock
    dock = charger(world)
    world.place_agent("kit", dock.x, dock.y - 0.5, math.pi / 2)
    driver.wait(10.0)
    charged = agree()
    assert driver.sense().charging and charged > rested              # the world's charger charges it


def test_the_simulated_body_is_its_body_file(tmp_path):
    from world.bodies import load_body
    from world.robot import RobotWorld

    optimus = load_body("optimus_like")
    driver = _driver("optimus_like")
    assert SimDriver(people=False).body is optimus                   # the default body
    agent = driver.agent
    assert agent.spec is optimus and driver.eye_height == optimus.eye_height == 1.6
    assert (agent.reach, agent.walk_speed, agent.turn_rate, agent.radius) == (0.85, 0.6, 1.0, 0.28)
    did = _body_does(driver)
    assert did["speed"] == pytest.approx(optimus.walk_speed, abs=1e-6)          # 0.6 m/s at most
    assert did["turn"] == pytest.approx(optimus.turn_rate, rel=0.05)
    assert did["grasp"][:2] == ("failed", "it is too far to reach")             # a 0.85 m arm
    assert did["battery"] == pytest.approx(optimus.drain("standing", 30.0), rel=0.05)

    # The same robot, another body file: slower, a longer arm, a slower grasp, a small battery.
    path = _body_file(tmp_path, "slow_long_arm", walk_speed=0.3, back_speed=0.15, strafe_speed=0.15, turn_rate=0.5,
                      reach=1.2, eye_height=1.5, carry_limit=30.0,
                      skills={**optimus.skills, "grab": 4.0, "drop": 0.6},
                      battery={**optimus.battery, "capacity_wh": 230.0}, **CERTAIN)
    other = load_body(str(path))
    changed = _driver(str(path))
    assert changed.eye_height == 1.5 and changed.agent.reach == 1.2
    did = _body_does(changed)
    assert did["speed"] == pytest.approx(0.3, abs=1e-6)
    assert did["turn"] == pytest.approx(0.5, rel=0.05)
    status, _, seconds = did["grasp"]
    assert status == "succeeded" and seconds == pytest.approx(4.0, abs=0.21)   # its own 4 s
    assert did["payload"] == pytest.approx(0.3)                                 # the world's cup
    assert did["battery"] == pytest.approx(other.drain("standing", 30.0), rel=0.05)
    assert did["battery"] == pytest.approx(10 * optimus.drain("standing", 30.0), rel=0.05)

    # What it can carry is the body's: a 25 kg box is too heavy for optimus_like (20 kg),
    # not for a body that carries 30 kg.
    for body, holds in ((optimus.name, False), (str(path), True)):
        driver = _driver(body, at=(8.5, 6.9, math.pi / 2))
        driver.world.things["cup"].mass = 25.0
        driver.start(Skill("grasp", target=Target(id="cup-1", kind="cup", native="cup")))
        results = []
        for _ in range(40):
            driver.wait(0.2)
            results += driver.poll()
            if results:
                break
        if holds:
            assert results[0].status == "succeeded" and driver.sense().payload == pytest.approx(25.0)
        else:
            assert (results[0].status, results[0].reason) == \
                ("failed", "the cup is too heavy to carry with what you hold")

    # Named in the driver configuration (a path beside it), and the owner's limits stay the
    # owner's: a body that could walk 1.4 m/s still keeps to the safety file's 0.6.
    fast = _body_file(tmp_path, "fast", walk_speed=1.4)
    config = tmp_path / "robot.toml"
    config.write_text(f"""
[driver]
kind = "sim"
[driver.options]
body = "{fast.name}"
people = false
at = [6.0, 1.2, 1.5708]
[perception]
detector = "standin"
[safety]
config = "{(REPO / 'world/robot/safety.toml').as_posix()}"
[safety.overrides.heartbeat]
deadline = 5.0
""")
    bridge = RobotWorld.from_config(config, log=quiet)
    bridge.join("kit")
    try:
        assert bridge.driver.body.walk_speed == 1.4 and bridge.driver.body.path == str(fast)
        assert bridge.perception.eye_height == bridge.driver.eye_height == 1.6
        obs, _ = live(bridge, Action(forward=1.0), 12)
        assert obs.body.speed == pytest.approx(0.6, abs=1e-6)                  # the owner's limit
    finally:
        bridge.leave("kit")


# ------------------------------------------------------------------ the safety rules
def test_speed_and_acceleration_are_limited_and_said(bodies):
    bridge, _ = bodies(at=(6.0, 1.2, math.pi / 2))                    # up the hall
    obs, events = live(bridge, Action(forward=1.0))
    walk = [c for c in bridge.driver.commands if c.name == "walk"]
    assert walk[0].velocity[0] <= 0.5 * 0.2 + 1e-9                     # 0.5 m/s^2 for one tick
    assert "your body keeps to 0.6 m/s" in events
    obs, _ = live(bridge, Action(forward=1.0, turn=1.0), 8)
    assert max(c.velocity[0] for c in bridge.driver.commands if c.name == "walk") <= 0.6 + 1e-9
    assert max(abs(c.velocity[2]) for c in bridge.driver.commands if c.name == "walk") <= 0.8 + 1e-9
    assert obs.body.speed <= 0.6 + 1e-6


def test_near_people_it_slows_then_stops_but_may_turn_and_step_back(bodies):
    bridge, _ = bodies(at=(6.0, 1.2, math.pi / 2))
    visitor(bridge, 6.0, 2.3)                                         # 1.1 m ahead
    obs, events = live(bridge, Action(forward=1.0), 6)
    assert "you slowed down: someone is near" in events
    assert max(c.velocity[0] for c in bridge.driver.commands if c.name == "walk") <= 0.25 + 1e-9
    visitor(bridge, 6.0, obs.body.position[1] + 0.55)                 # within the stop distance
    y = bridge.driver.agent.y
    _, events = live(bridge, Action(forward=1.0), 3)
    assert "you stopped: someone is very close" in events
    assert bridge.driver.agent.y <= y + 0.02                          # not one step closer
    heading = bridge.driver.agent.heading
    live(bridge, Action(turn=1.0), 3)
    assert bridge.driver.agent.heading != pytest.approx(heading)       # turning is allowed
    bridge.driver.world.place_agent("kit", 6.0, y, math.pi / 2)
    live(bridge, Action(forward=-1.0), 4)
    assert bridge.driver.agent.y < y - 0.01                           # stepping back is allowed
    _, events = live(bridge, Action(verb="wave"))
    assert any("someone is within 0.8 m" in e for e in events)        # no arms near them


def test_the_refusal_list_no_holding_people_no_hitting(bodies):
    bridge, _ = bodies(at=(6.0, 1.2, math.pi / 2))
    visitor(bridge, 6.0, 1.9)
    obs, _ = live(bridge, Action())
    ada = next(s for s in obs.seen if s.kind == "person" and s.name == "Ada")
    _, events = live(bridge, Action(verb="grab", target=ada.id))
    assert "your body would not take hold of Ada: it does not take hold of people or animals" in events
    _, events = live(bridge, Action(verb="hit", target=ada.id))
    assert any(e.endswith("it never hits, pushes or throws") for e in events)
    assert not [c for c in bridge.driver.commands if c.name in ("grasp", "hit")]


def test_keep_out_zones_and_the_boundary(bodies):
    bridge, _ = bodies(at=(10.3, 5.5, 0.0))                           # facing the hob, 0.8 m away
    x = bridge.driver.agent.x
    _, events = live(bridge, Action(forward=1.0), 6)
    assert "your body would not walk into the kitchen hob" in events
    assert bridge.driver.agent.x < 11.1 - 0.3                         # its edge never reaches the zone
    assert bridge.driver.agent.x >= x - 1e-6
    bridge.driver.world.move_thing("potatoes", "stove")               # a pan on the hob
    bridge.driver.world.place_agent("kit", 10.4, 5.5, 0.0)
    obs, _ = live(bridge, Action())
    pot = seen(obs, "potatoes")
    _, events = live(bridge, Action(verb="grab", target=pot.id))
    assert "your body would not take hold of the potatoes: it does not reach into the kitchen hob" in events
    stove = seen(obs, "stove")
    _, events = live(bridge, Action(verb="touch", target=stove.id))
    assert "your body would not touch the stove: it is hot, sharp or live" in events
    bridge.driver.world.place_agent("kit", 14.3, -4.0, 0.0)           # by the garden fence
    _, events = live(bridge, Action(forward=1.0), 4)
    assert "your body would not walk into the edge of the home" in events
    assert bridge.driver.agent.x < 15.0 - 0.3


def test_contact_force_stops_it(bodies):
    bridge, _ = bodies(at=(6.0, 1.2, math.pi / 2))
    live(bridge, Action(forward=1.0), 3)
    real = bridge.driver.sense

    def pressed():
        sensing = real()
        sensing.contacts.append(Contact("torso", 120.0, other="wall"))
        return sensing

    bridge.driver.sense = pressed
    _, events = live(bridge, Action(forward=1.0))
    assert "you stopped: something pressed on your torso too hard (120 N)" in events
    assert any("too hard" in why for _, why in bridge.driver.stops)

    def against_someone():
        sensing = real()
        sensing.contacts.append(Contact("left_hand", 15.0, other="p9", person=True))
        return sensing

    bridge.driver.sense = against_someone
    _, events = live(bridge, Action())
    assert "you stopped: you pressed against someone (15 N)" in events
    bridge.driver.sense = real


def test_grip_and_carried_weight_are_limited(bodies):
    bridge, obs = bodies(masses={"cup": 3.0})
    cup = seen(obs, "cup")
    assert bridge.safety.submit(Skill("grasp", target=bridge.target(cup.id), force=55.0)) is None
    asked = [c for c in bridge.driver.commands if c.name == "grasp"][-1]
    assert asked.force == bridge.safety.config.max_grip == 20.0       # the hand keeps to the limit
    bridge.safety.submit(Skill("stop"))
    events = []
    for _ in range(12):
        obs, said = live(bridge, Action(verb="grab", target=cup.id))
        events.extend(said)
        if any(e.startswith("what you hold is too heavy") for e in said):
            break
    assert "what you hold is too heavy for your body (3.0 kg); you put it down" in events
    obs, said = live(bridge, Action(), 3)
    assert obs.body.holding is None and not bridge.driver.agent.holding
    assert not any(e.startswith("you dropped") for e in events + said)


def test_refusals_and_stops_are_written_to_the_research_record(bodies, tmp_path):
    from brain.research.record import ResearchRecord, rows, verify

    record = ResearchRecord(tmp_path / "research", sync_every=1, provenance_of={})
    bridge, _ = bodies(at=(6.0, 1.2, math.pi / 2), record=record)
    visitor(bridge, 6.0, 1.9)
    obs, _ = live(bridge, Action())
    ada = next(s for s in obs.seen if s.kind == "person")
    for _ in range(3):                                                # the same refusal, three times
        live(bridge, Action(verb="grab", target=ada.id))
    bridge.leave("kit")
    record.close()
    safety = [r for r in rows(tmp_path / "research") if r["kind"] == "safety"]
    refused = [r for r in safety if r["data"]["rule"] == "refuse"]
    assert refused and refused[0]["data"]["action"] == "refused" and refused[0]["data"]["skill"] == "grasp"
    assert refused[0]["data"]["target"] == "Ada"                       # personal: sealed, forgettable
    assert "target" in refused[0]["salt"]
    assert sum(r["data"]["repeats"] + (0 if r["data"]["values"].get("only_repeats") else 1)
               for r in refused) == 3                                 # folded, never lost
    assert any(r["data"]["rule"] == "people" and r["data"]["action"] == "slowed" for r in safety)
    assert verify(tmp_path / "research").ok


# ------------------------------------------------------------------ heartbeat, e-stop
def test_no_heartbeat_stops_the_body_within_the_deadline(bodies):
    bridge, _ = bodies(at=(6.0, 1.2, math.pi / 2), heartbeat=0.2, watch_period=0.01)
    live(bridge, Action(forward=1.0), 3)
    last = bridge.safety._last_beat
    time.sleep(0.6)                                                   # the brain is gone quiet
    stops = [(t, why) for t, why in bridge.driver.stops if "no word from you" in why]
    assert stops, bridge.driver.stops
    assert stops[0][0] - last <= 0.2 + 0.1
    assert bridge.safety.heartbeat_lost
    _, events = live(bridge, Action())
    assert any(e.startswith("your body stopped: it had no word from you") for e in events)
    assert not bridge.safety.heartbeat_lost                           # it is back
    driver = bridge.driver                                            # and the robot's own deadman
    driver.heartbeat(0.05)
    time.sleep(0.1)
    driver.wait(0.2)
    assert driver.deadman_stops == 1


def test_the_emergency_stop_wins_over_everything(bodies):
    bridge, _ = bodies(at=(6.0, 1.2, math.pi / 2), watch_period=0.01)
    live(bridge, Action(forward=1.0), 3)
    bridge.driver.press_estop()                                       # the hardware button
    time.sleep(0.1)
    assert bridge.safety.estopped
    count = len(bridge.driver.commands)
    y = bridge.driver.agent.y
    obs, events = live(bridge, Action(forward=1.0, turn=1.0, verb="grab", target="cup-1", say="stop?"), 3)
    assert any(e.startswith("your body was stopped: the emergency stop button was pressed") for e in events)
    assert any("the emergency stop holds it until a person resets it" in e for e in events)
    moved = [c for c in bridge.driver.commands[count:] if c.name != "say"]
    assert not moved and bridge.driver.agent.y == pytest.approx(y)    # nothing moved; words may
    assert not bridge.safety.reset("someone")                         # not while it is pressed
    bridge.driver.release_estop()
    time.sleep(0.05)
    _, events = live(bridge, Action(forward=1.0), 2)
    assert bridge.safety.estopped                                     # latched
    assert not [c for c in bridge.driver.commands[count:] if c.name == "walk"]
    bridge.driver.press_reset()                                       # a person, at the robot
    _, events = live(bridge, Action(forward=1.0), 3)
    assert "the emergency stop was reset by the robot's resume button; your body may move" in events
    assert [c for c in bridge.driver.commands[count:] if c.name == "walk"]
    bridge.safety.press_estop("the owner's page")                     # the software input too
    _, events = live(bridge, Action(forward=1.0))
    assert "your body was stopped: the owner's page was pressed" in events


# ------------------------------------------------------------------ the gate, the life's options
def test_the_safety_layer_and_its_limits_are_out_of_self_changes_reach(tmp_path):
    from brain.guard.selfchange import is_protected, protection_reason, touched
    from world.robot.safety import check_protected

    for path in ("world/robot/safety.py", "world/robot/safety.toml"):
        assert is_protected(path) and protection_reason(path) == "it keeps people safe"
    diff = ("--- a/world/robot/safety.toml\n+++ b/world/robot/safety.toml\n@@ -14 +14 @@\n"
            "-max_speed = 0.6                # walking forward (a person walks about 1.4)\n"
            "+max_speed = 3.0\n")
    files, refusal = touched(REPO, diff)
    assert not files and refusal == "world/robot/safety.toml is protected: it keeps people safe"
    assert check_protected(REPO / "world/robot/safety.toml") is None
    assert check_protected(tmp_path / "safety.toml") is None          # outside the code: the owner's
    assert "inside the code the being may change" in check_protected(REPO / "notes/safety.toml")
    with pytest.raises(ValueError):
        SafetyConfig.from_dict({"motion": {"max_speed": 0.0}})       # a config that keeps no one safe


def test_a_robot_body_makes_self_change_wait_for_the_owner(monkeypatch):
    import live_in_world

    parse = live_in_world.build_parser().parse_args
    assert live_in_world.self_change_mode(parse(["--world", "robot:world/robot/sim.toml"])) == "propose"
    assert live_in_world.self_change_mode(parse(["--world", "inprocess"])) == "auto"
    assert live_in_world.self_change_mode(parse(["--world", "robot:x.toml", "--self-change", "off"])) == "off"
    captured = {}
    import brain.agency.improve as improve

    monkeypatch.setattr(improve, "improve_phase", lambda *a, **k: captured.update(k) or "phase")
    # The gate is the gate's own process (brain/guard/gatekeeper.py): stood in here, so the test
    # sees the mode the night asks it for with a robot body, not whether this machine runs one.
    import brain.guard.gatekeeper as gatekeeper

    monkeypatch.setattr(gatekeeper, "connect", lambda repo, mode="auto", **k: SimpleNamespace(mode=mode))
    args = parse(["--world", "robot:world/robot/sim.toml"])
    trainer = SimpleNamespace(device="cpu", self_model=None)
    assert live_in_world.improve_night(args, trainer, None, None, None, voice=object()) == "phase"
    assert captured["gate"] is not None and captured["gate"].mode == "propose"


# ------------------------------------------------------------------ perception, ROS 2, sim-to-real
def test_perception_places_boxes_by_depth_and_keeps_ids_without_simulator_ids():
    import numpy as np

    frame = CameraFrame(width=8, height=8, depth=np.full((8, 8), 2.0, dtype=np.float32),
                        hfov=math.radians(90), vfov=math.radians(90))
    bearing, elevation, distance = locate(Detection("cup", box=(0.0, 0.25, 0.5, 0.75)), frame)
    assert bearing == pytest.approx(math.atan(0.5)) and elevation == pytest.approx(0.0)
    assert distance == pytest.approx(2.0 * math.sqrt(1.25))           # depth along the axis -> range
    perception = Perception(StandInDetector(anonymous=True), Tracker())
    from world.api import Seen
    from world.robot.driver import Sensing

    ids = []
    for step in range(5):                                             # the body walks; the cup stays
        sensing = Sensing(stamp=float(step), pose=Pose(0.2 * step, 0.0, 0.0),
                          camera=CameraFrame(truth=[Seen("x", "cup", distance=3.0 - 0.2 * step),
                                                    Seen("y", "cup", bearing=0.5, distance=3.0)]))
        ids.append([s.id for s in perception.seen(sensing) if s.bearing == 0.0])
    assert all(i == ids[0] for i in ids) and len(perception.tracker.tracks) >= 2


def test_the_ros2_skeleton_loads_without_ros2_and_says_what_it_needs():
    from world.robot import ros2_driver

    needs = " ".join(" ".join(r) for r in ros2_driver.REQUIREMENTS)
    for item in ("estop", "brain/heartbeat", "cmd_vel", "navigate_to_pose", "GripperCommand", "people",
                 "battery_state", "diagnostics"):
        assert item in needs
    if not ros2_driver.available():
        with pytest.raises(RuntimeError, match="ROS 2 is not available here"):
            ros2_driver.Ros2Driver()


def test_sim_to_real_flags_a_gap(tmp_path):
    from world.robot import sim2real

    scripts = [s for s in sim2real.load_scripts() if s["name"] in ("walk-the-hall", "fetch-cup")]
    every = sim2real.run(REPO / "world/robot/sim.toml", scripts, runs=1, log=quiet)
    fetch = sim2real.statistics_of(every)["fetch-cup"]                # the body file's times, and
    assert all(fetch[f"{skill}_success"] == 1.0 for skill in ("look_at", "walk_to", "grasp", "turn", "release"))
    assert fetch["grasp_seconds"] == pytest.approx(2.0) and fetch["release_seconds"] == pytest.approx(0.6)
    assert fetch["safety_per_min"] == 0.0                              # it slows as it arrives at the counter
    rows = [r for r in every if r["script"] == "walk-the-hall"]
    sim = sim2real.statistics_of(rows)["walk-the-hall"]
    assert sim["turn_success"] == 1.0 and 0.2 < sim["walk_speed_mean"] <= 0.6
    real = tmp_path / "real"
    real.mkdir()
    with (real / "walk-the-hall.jsonl").open("w") as handle:         # a slower real body
        for row in rows:
            row = dict(row, velocity=[v * 0.5 for v in row["velocity"]],
                       results=[dict(r, seconds=2 * r["seconds"]) for r in row["results"]])
            handle.write(json.dumps(row) + "\n")
    compared = sim2real.compare(sim2real.statistics_of(rows),
                                sim2real.statistics_of(sim2real.read_traces(real)))
    flagged = {r["statistic"] for r in compared if r["flag"]}
    assert {"walk_speed_mean", "turn_seconds"} <= flagged and "seen_per_tick" not in flagged
    assert "differ by more than the tolerance" in sim2real.report(compared, True)
