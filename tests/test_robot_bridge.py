"""The robot bridge and its hard safety layer (``world/robot/``, ``docs/robot.md``).

These hold:

* the brain lives a short life in the simulated humanoid through ``--world robot:``,
  and every tick its ``Action`` becomes skills and the body becomes an ``Observation``;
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
from world.robot.driver import CameraFrame, Contact, Detection, Pose
from world.robot.perception import locate
from world.robot.sim_driver import SimDriver

REPO = Path(__file__).resolve().parents[1]
COUNTER = (8.5, 6.6, math.pi / 2)            # in the kitchen, the cup on the counter ahead


def quiet(*_args, **_kwargs) -> None:
    pass


@pytest.fixture
def bodies():
    made = []

    def make(at=COUNTER, people=False, record=None, masses=None, durations=None, **limits):
        from world import World

        world = World(seed=1, people=people, start="10:00")
        driver = SimDriver(world=world, at=at, masses=masses, durations=durations)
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
            assert names <= {"walk", "look_at", "say", "grasp", "release", "place", "touch", "open",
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
    obs, events = live(bridge, Action(verb="grab", target=cup.id), 6)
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
    assert "this body does not eat; it charges while it rests" in events
    obs, events = live(bridge, Action(verb="open", target="nothing-1"), 2)
    assert any(e.startswith("you could not open") for e in events)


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

    scripts = [s for s in sim2real.load_scripts() if s["name"] == "walk-the-hall"]
    rows = sim2real.run(REPO / "world/robot/sim.toml", scripts, runs=1, log=quiet)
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
