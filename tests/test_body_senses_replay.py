"""Where the body, the robot senses, the robot bridge and session replay meet.

* A body file is the one place for its sensors (its ``sensors`` section) and its battery
  (``battery``): both worlds give a being in that body those sensors, and the senses'
  battery drains by the body file's draw for what the body is doing (one battery model).
* A body with a battery charges and does not eat; overheated arms neither grasp nor put
  down; overheated legs walk at half speed, a ``go_to`` walk too.
* The robot bridge fills the API 3 fields from the driver's readings and feels them as
  the worlds do (``world.sensors.Feeling``); rest stays the need to sleep. A tick whose
  command the safety layer clipped or refused says so, and the efference loss leaves
  it out.
* A life with a research record records the world while a session is open, and seals
  the snapshots into the record (``replay`` rows that verify).
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from world.api import Action, Observation
from world.bodies import load_body
from world.sensors import OPTIMUS_LIKE, Feeling, RobotBody, decode_depth, sensor_spec
from world.world import World


def _eat_target(world: World, name: str):
    apple = next(t for t in world.things.values() if t.food > 0 and t.held_by is None)
    world.place_agent(name, apple.x - 0.45, apple.y, 0.0)
    return apple


# ------------------------------------------------------------- the body's sensors
def test_a_body_file_names_its_sensors_and_its_battery():
    robot, human = load_body("optimus_like"), load_body("human_adult")
    assert robot.sensor_spec().name == "optimus_like" and human.sensor_spec().ideal
    assert robot.sensor_spec().battery.capacity_wh == robot.battery_wh == 2300.0
    assert robot.watts("walking", 2.0) == pytest.approx(500.0 + 2.0 * 10.0)
    from world.bodies import BodySpec
    duplicated = BodySpec.from_dict({"name": "x", "battery": dict(robot.battery),
                                     "sensors": {"base": "optimus_like", "battery": {"capacity_wh": 9.0}}})
    assert any("one battery" in p for p in duplicated.validate())
    unknown = BodySpec.from_dict({"name": "x", "sensors": {"base": "a robot nobody made"}})
    assert any("sensors: base" in p for p in unknown.validate())

    # The reference world: the body file's sensors, unless the world chose others.
    world = World(seed=1, people=False, start="12:00", body="optimus_like")
    obs = world.join("Ada")
    senses = world.agent("Ada").senses
    assert senses is not None and senses.spec.name == "optimus_like" and senses.from_body
    assert obs.body.battery == pytest.approx(0.8) and set(obs.body.temperatures) == {"legs", "arms", "battery"}
    assert "charger" in world.things
    plain = World(seed=1, people=False, start="12:00")
    obs = plain.join("Bo")
    assert plain.agent("Bo").senses is None and obs.body.battery == 1.0 and "charger" not in plain.things
    # Joining again in the human body: its sensors follow the body file again.
    world.join("Ada", body="human_adult")
    assert world.agent("Ada").senses is None
    chosen = World(seed=1, people=False, start="12:00", body="optimus_like", sensors="current")
    chosen.join("Cy")
    assert chosen.agent("Cy").senses.spec.name == "current"
    assert chosen.agent("Cy").senses.robot.capacity_wh == 2300.0        # the body's battery still


def test_one_battery_model_the_body_files_draw_by_what_it_does():
    robot = load_body("optimus_like")
    standing = RobotBody(OPTIMUS_LIKE, soc=0.9, body=robot)
    walking = RobotBody(OPTIMUS_LIKE, soc=0.9, body=robot)
    carrying = RobotBody(OPTIMUS_LIKE, soc=0.9, body=robot)
    for _ in range(3600):
        standing.update(1.0, speed=0.0, activity="standing")
        walking.update(1.0, speed=0.6, activity="walking")
        carrying.update(1.0, speed=0.0, carrying_kg=4.0, activity="standing")
    assert 0.9 - standing.soc == pytest.approx(150.0 / 2300.0, rel=1e-3)
    assert 0.9 - walking.soc == pytest.approx(500.0 / 2300.0, rel=1e-3)
    assert 0.9 - carrying.soc == pytest.approx(190.0 / 2300.0, rel=1e-3)
    assert walking.temperatures["legs"] > standing.temperatures["legs"] + 10.0     # walking heats legs
    assert carrying.temperatures["arms"] > standing.temperatures["arms"] + 5.0      # a load heats arms

    # In the world, the body's activity (Skills.activity) is what drains it.
    world = World(seed=1, people=False, start="12:00", body="optimus_like")
    world.join("Ada")
    world.place_agent("Ada", 3.0, 3.0, 0.0)
    agent = world.agent("Ada")
    before = agent.senses.robot.soc
    for _ in range(50):                                          # 10 s standing still
        world.act("Ada", Action())
    assert before - agent.senses.robot.soc == pytest.approx(150.0 * 10.0 / 3600.0 / 2300.0, rel=0.05)
    agent.asleep = True                                          # asleep: 30 W (Skills.activity)
    before = agent.senses.robot.soc
    for _ in range(50):
        world.step()
    assert before - agent.senses.robot.soc == pytest.approx(30.0 * 10.0 / 3600.0 / 2300.0, rel=0.05)


def test_a_body_with_a_battery_charges_and_does_not_eat():
    for options in ({"body": "optimus_like"}, {"sensors": "optimus_like"}):  # the body's battery, or the senses'
        world = World(seed=1, people=False, start="12:00", **options)
        world.join("Ada")
        apple = _eat_target(world, "Ada")
        obs = world.act("Ada", Action(verb="eat", target=apple.id))
        assert "you don't eat: you charge" in obs.events, obs.events
        assert apple.id in world.things and obs.body.skill == ""            # refused at once
    human = World(seed=1, people=False, start="12:00")
    human.join("Bo")
    human.agent("Bo").needs.energy = 0.4
    apple = _eat_target(human, "Bo")
    assert "you ate the apple" in human.act("Bo", Action(verb="eat", target=apple.id)).events


def test_overheated_arms_neither_grasp_nor_put_down_and_hot_legs_walk_at_half_speed():
    world = World(seed=1, people=False, start="12:00", sensors="optimus_like")   # certain grasps
    world.join("Ada")
    apple = _eat_target(world, "Ada")
    robot = world.agent("Ada").senses.robot
    robot.temperatures["arms"] = 90.0
    obs = world.act("Ada", Action())
    assert "your arms overheated" in obs.events and obs.body.faults == ["arms overheated"]
    obs = world.act("Ada", Action(verb="grab", target=apple.id))
    assert "your arms are overheated: let them cool down" in obs.events and obs.body.holding is None
    robot.temperatures["arms"] = 40.0
    world.act("Ada", Action())                                   # cooled: the fault clears
    assert world.act("Ada", Action(verb="grab", target=apple.id)).body.holding == apple.id
    robot.temperatures["arms"] = 90.0
    world.act("Ada", Action())
    obs = world.act("Ada", Action(verb="put", target="floor"))
    assert "your arms are overheated: let them cool down" in obs.events and obs.body.holding == apple.id

    # A timed body is refused at once, before the skill starts.
    timed = World(seed=1, people=False, start="12:00", body="optimus_like")
    timed.join("Bo")
    thing = _eat_target(timed, "Bo")
    timed.agent("Bo").senses.robot.temperatures["arms"] = 90.0
    timed.act("Bo", Action())
    obs = timed.act("Bo", Action(verb="grab", target=thing.id))
    assert "your arms are overheated: let them cool down" in obs.events and obs.body.skill == ""

    # Legs: half the way per tick, by hand and on a go_to walk.
    def walked(hot: bool, verb: str) -> float:
        w = World(seed=2, people=False, start="12:00", body="optimus_like")
        w.join("Cy")
        w.place_agent("Cy", 2.0, 1.5, 0.0)
        if hot:                  # overheated, cooling: still derated (below 60 C it clears), not painful
            robot = w.agent("Cy").senses.robot
            robot.temperatures["legs"], robot.faults = 70.0, ["legs overheated"]
            w.act("Cy", Action())
            assert w.agent("Cy").needs.pain < 0.6
        start = w.agent("Cy").x
        action = Action(forward=1.0) if verb == "walk" else Action(verb="go_to", target="desk")
        for _ in range(8):
            w.act("Cy", action)
        return abs(w.agent("Cy").x - start) + abs(w.agent("Cy").y - 1.5)

    for verb in ("walk", "go_to"):
        cool, hot = walked(False, verb), walked(True, verb)
        assert cool > 0.3 and hot == pytest.approx(cool / 2.0, rel=0.25), (verb, cool, hot)


# ------------------------------------------------------------------- the bridge
@pytest.fixture
def bridge():
    from world.robot import Perception, RobotWorld, SafetyConfig, SafetyLayer, StandInDetector
    from world.robot.sim_driver import SimDriver

    world = World(seed=1, people=False, start="10:00")
    driver = SimDriver(world=world, at=(8.5, 6.6, math.pi / 2))
    config = SafetyConfig.load()
    config.heartbeat = 5.0
    made = RobotWorld(driver, SafetyLayer(driver, config, log=lambda *a: None),
                      Perception(StandInDetector()), log=lambda *a: None, view_size=32, depth=True,
                      sensors="optimus_like")
    made.join("kit")
    yield made
    made.leave("kit")


def _readings(made, **changes):
    """Make the simulated body's next readings say ``changes`` (a real robot's would)."""
    from world.robot.driver import CameraFrame

    original = made.driver.sense

    def sense():
        reading = original()
        depth = np.full((48, 64), 2.0, dtype=np.float32)
        depth[:, :8] = np.nan                                   # no reading on the far left
        reading.camera = CameraFrame(color=bytes(64 * 48 * 3), width=64, height=48, depth=depth,
                                     hfov=1.2, vfov=0.95)
        for key, value in changes.items():
            setattr(reading, key, value)
        return reading

    made.driver.sense = sense


def test_the_bridge_fills_the_new_fields_and_feels_as_the_worlds_do(bridge):
    from world.robot.driver import Contact

    _readings(bridge, battery=0.6, charging=True, temperatures={"knee": 78.0}, ambient=22.0,
              contacts=[Contact("right_hand_palm", 400.0)], faults=[])
    obs = bridge.act("kit", Action())
    assert obs.depth_size == 32 and np.allclose(decode_depth(obs.depth, 32)[:, 8:], 2.0)
    assert obs.camera["fov"] == pytest.approx(0.95) and obs.camera["k1"] == 0.0
    body = obs.body
    assert body.battery == 0.6 and body.charging and body.temperatures == {"knee": 78.0}
    contact = body.contacts[0]
    assert (contact.part, contact.kind, contact.impact) == ("right_hand", "bump", 400.0)
    expected = Feeling(sensor_spec("optimus_like")).feel(
        battery=0.6, temperatures={"knee": 78.0}, contacts=[("right_hand_palm", 400.0, "bump")],
        ambient_c=22.0)
    assert {k: getattr(body, k) for k in expected} == pytest.approx(expected, abs=1e-3)
    # The same heat is felt as warm in a simulated body with the same sensors.
    simulated = RobotBody(OPTIMUS_LIKE)
    simulated.temperatures["arms"] = 78.0
    assert body.warmth == pytest.approx(simulated.feel(0.6, 0.5, 0.0, 1.0, 0.2)["warmth"], abs=1e-3)
    assert body.rest == pytest.approx(0.9, abs=1e-3)              # hot motors are not tiredness
    # A held contact is touch, then; a fall costs health once.
    _readings(bridge, contacts=[Contact("right_hand_palm", 5.0)], posture="fallen", faults=[])
    first = bridge.act("kit", Action()).body
    second = bridge.act("kit", Action()).body
    assert first.contacts[0].kind == "touch" or first.contacts[0].kind == "bump"
    assert second.contacts[0].kind == "touch"
    assert first.health == pytest.approx(body.health - 0.05, abs=1e-3)
    assert second.health == pytest.approx(first.health, abs=1e-3)


def test_a_clipped_or_refused_tick_is_marked_and_left_out_of_the_efference_loss(bridge):
    from brain.embodiment.forward import efference_loss

    assert not bridge.act("kit", Action()).limited
    clipped = bridge.act("kit", Action(forward=1.0))              # 1.4 m/s asked, 0.6 at most
    assert clipped.limited
    assert "limited" in Observation.to_dict(clipped) and "limited" not in Observation.to_dict(
        bridge.act("kit", Action()))
    out = {k: torch.randn(2, 3, 4) for k in ("things", "things_null")}
    out.update({k: torch.randn(2, 5) for k in ("body", "body_null")})
    change, mask, body = torch.randn(2, 3, 4), torch.ones(2, 3), torch.randn(2, 5)
    assert efference_loss(out, change, mask, body, valid=torch.zeros(2)) == 0.0
    assert efference_loss(out, change, mask, body, valid=torch.ones(2)) == pytest.approx(
        float(efference_loss(out, change, mask, body)), rel=1e-5)
    one = efference_loss({k: v[:1] for k, v in out.items()}, change[:1], mask[:1], body[:1])
    assert efference_loss(out, change, mask, body, valid=torch.tensor([1.0, 0.0])) == pytest.approx(
        float(one), rel=1e-5)


def test_the_bridge_from_its_configuration_knows_its_body_depth_and_sensors():
    from pathlib import Path

    from world.robot import RobotWorld

    config = Path(__file__).resolve().parents[1] / "world" / "robot" / "sim.toml"
    made = RobotWorld.from_config(config, view_size=32, depth=True, log=lambda *a: None)
    try:
        assert made.depth and made.body_spec.name == "optimus_like"
        assert made.sensors.name == "optimus_like" and made.speeds[0] == pytest.approx(0.6)
        from brain.embodiment import bodies

        assert bodies.of(made).name == "optimus_like"             # a life does not move it twice
        other = RobotWorld.from_config(config, sensors="current", log=lambda *a: None)
        assert other.sensors.name == "current"
    finally:
        made.driver.disconnect()


# ------------------------------------------------------------------- a life's replay
def test_a_life_records_the_world_while_a_session_is_open(tmp_path, monkeypatch):
    import live_in_world
    from brain.research import replay
    from brain.research.record import rows, verify
    from test_embodiment import tiny

    monkeypatch.setattr(live_in_world, "world_factory",
                        lambda spec, cfg, seed=0, realtime=False, **_: (
                            lambda i: World(seed=3, people=False, start="10:00", body="optimus_like")))
    args = SimpleNamespace(
        world="inprocess", checkpoint=tmp_path / "brain.pt", state=tmp_path / "world.state",
        name="Kit", kind="being", window="01:00-05:00", corpora=tmp_path / "corpora",
        journal=tmp_path / "corpora" / "text" / "learned" / "journal.txt",
        workspace=tmp_path / "workspace", voice="", consult=[], no_mind=False, fast=True,
        total_steps=100, seed=0, owner="Owner",
        research_root=tmp_path / "research", research_state_hz=1000.0)
    torch.manual_seed(0)
    living = live_in_world.Living(args, tiny("text,scene"), torch.device("cpu"))
    assert living.snapshots is not None and living.world.snapshots is living.snapshots
    living.run(ticks=5)
    sid = living.research.begin("watching", participants=[{"name": "Anna", "role": "researcher"}])
    living.run(ticks=15)
    living.research.end(sid, reason="done")
    living.run(ticks=5)
    living.close()
    root = tmp_path / "research"
    assert verify(root).ok
    made = [row for row in rows(root, kinds=["replay"])]
    assert made and all(sid in row["data"]["sessions"] for row in made)
    assert len({row["data"]["file"] for row in made}) == len(made)        # one row a file
    assert replay.verify(root, sid).ok, replay.verify(root, sid).describe()
    frames = replay.session_frames(root, sid)
    being = next(b for b in frames.states[-1]["bodies"].values() if b["kind"] == "being")
    assert "skill" in being and 0 < being["bat"] <= 80                    # the robot body's state
    assert frames.ticks[0] >= 5 and frames.ticks[-1] <= 25                  # only while it was open


# ------------------------------------------------------------------- the Godot world
def test_godot_gives_the_body_files_sensors_one_battery_and_its_refusals():
    from test_realistic_world import GODOT, GodotWorld

    if GODOT is None:
        pytest.skip("no Godot binary")
    server = GodotWorld()
    try:
        world = server.client(timeout=60, body="optimus_like")      # no sensors asked: the body's
        obs = world.join("Bot")
        assert obs.body.battery == pytest.approx(0.8, abs=0.01) and obs.body.energy == obs.body.battery
        assert set(obs.body.temperatures) == {"legs", "arms", "battery"}
        apple = next(t for t in world.snapshot()["things"] if t["kind"] == "apple")
        world.place("Bot", apple["x"] - 0.45, apple["y"], 0.0)
        events = []
        for _ in range(3):
            obs = world.act("Bot", Action(verb="eat", target=apple["id"]))
            events += obs.events
        assert "you don't eat: you charge" in events
        start = obs.body.battery
        for _ in range(100):                                          # 20 s standing: 150 W
            obs = world.act("Bot", Action())
        assert start - obs.body.battery == pytest.approx(150.0 * 20.0 / 3600.0 / 2300.0, abs=1.2e-4)
        world.needs("Bot", temperatures={"arms": 90.0})
        world.act("Bot", Action())
        obs = world.act("Bot", Action(verb="grab", target=apple["id"]))
        assert "your arms are overheated: let them cool down" in obs.events and obs.body.skill == ""
        plain = server.client(timeout=60)
        assert plain.join("Human").body.battery == 1.0                 # the human body: no battery
    finally:
        server.close()


def test_the_life_under_its_own_account_sends_its_snapshots_through_the_writer(tmp_path):
    """The life cannot write into the record's folder (two accounts): its sealed snapshot
    files go through the record's writer, which keeps them with the record, checks their
    hash and writes their rows; the life's copies are removed."""
    from brain.research import replay
    from brain.research.record import ResearchRecord, rows
    from test_research_recorder import _remote, _writer

    writer = _writer(tmp_path)
    try:
        remote = _remote(tmp_path, root=tmp_path / "life")
        world = World(seed=3, people=False, start="10:00", body="optimus_like")
        world.join("Ada")
        snapshots = replay.wire(remote, world)
        assert Path(snapshots.directory) == tmp_path / "life" / replay.FOLDER
        sid = remote.begin("watching", participants=[{"name": "Anna", "role": "researcher"}])
        for _ in range(10):
            world.act("Ada", Action(turn=0.1))
        remote.end(sid, reason="done")
        remote.flush()                                    # the writer's rows on disk
        made = list(rows(tmp_path / "record", kinds=["replay"]))
        assert len(made) == 1 and made[0]["data"]["path"].startswith("replay/snap-")
        assert (tmp_path / "record" / made[0]["data"]["path"]).exists()
        assert not list((tmp_path / "life" / replay.FOLDER).glob("snap-*.jsonl.gz"))
        assert replay.verify(tmp_path / "record", sid).ok
        remote.close()
    finally:
        writer.stop()
    # What the writer refuses: another name, a hash that is not the one sealed.
    with ResearchRecord(tmp_path / "other") as record:
        with pytest.raises(ValueError, match="named"):
            replay.receive(record, {"file": "../x", "offset": 0, "data": "", "last": True}, {})
        with pytest.raises(ValueError, match="hash"):
            replay.receive(record, {"file": "snap-1-t0.jsonl.gz", "offset": 0, "data": "aGVsbG8=",
                                    "last": True, "info": {"sha256": "0" * 64}}, {})
        assert not list((tmp_path / "other" / replay.FOLDER).iterdir())
