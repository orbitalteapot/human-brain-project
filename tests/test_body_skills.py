"""A body like the robot it will live in: the body files, and skills that take time and
can fail (``world/bodies.py``, ``world/skills.py``, ``world/realistic/scripts/skills.gd``,
``docs/body.md``).

The reference world is tested in process; the realistic (Godot) world over its socket when
a Godot 4.3+ binary is available (``GODOT_BIN``), against the same scripted scenario.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest
import torch

from world import Action, World
from world.api import API_VERSION, TICK_SECONDS, VERBS, Body, Observation
from world.bodies import (FIGURES, SKILLS, BodySpec, available_bodies, load_body, object_info)

ROOT = Path(__file__).resolve().parents[1]


def robot(**options) -> World:
    options.setdefault("people", False)
    options.setdefault("start", "10:00")
    return World(body="optimus_like", **options)


def until_idle(world: World, name: str, limit: int = 400, action: Action = None):
    """Act (``action``, default nothing) until the body is not busy; (observations, events)."""
    seen, events = [], []
    for _ in range(limit):
        obs = world.act(name, action or Action())
        seen.append(obs)
        events += obs.events
        if not obs.body.busy:
            return seen, events
    raise AssertionError(f"still busy after {limit} ticks: {seen[-1].body}")


def sure_grasps(world: World) -> None:
    """For tests about something else: every grasp in this world holds."""
    world._grasp_holds = lambda agent, thing: True


def hold(world: World, name: str, thing_id: str, both: bool = False) -> None:
    """Scenario set-up: put a thing straight into the being's free hand."""
    agent = world.agent(name)
    thing = world.things[thing_id]
    thing.held_by, thing.on = agent.id, None
    if agent.holding is None:
        agent.holding = thing_id
        if both:
            agent.left = thing_id
    else:
        agent.left = thing_id


# ------------------------------------------------------------------ the body files --
def test_the_body_files_load_and_make_sense():
    assert {"human_adult", "optimus_like"} <= set(available_bodies())
    for name in available_bodies():
        spec = load_body(name)
        assert spec.validate() == [], name
        data = json.loads(Path(spec.path).read_text())
        for figure in FIGURES:                                   # every figure is there ...
            assert figure in data, (name, figure)
        assert set(SKILLS) == set(spec.skills)                   # ... and every skill is timed
    optimus = load_body("optimus_like")
    # Tesla's published figures (docs/body.md has the sources).
    assert optimus.height == pytest.approx(1.73) and optimus.hands == 2
    assert optimus.carry_limit == pytest.approx(20.0) and optimus.lift_limit == pytest.approx(68.0)
    assert optimus.walk_speed == pytest.approx(0.6) and optimus.max_walk_speed == pytest.approx(2.2)
    assert optimus.battery_wh == pytest.approx(2300.0)
    assert optimus.watts("sitting") == pytest.approx(100.0) and optimus.watts("walking") == pytest.approx(500.0)
    assert optimus.drain("walking", 3600.0) == pytest.approx(500.0 / 2300.0)
    for figure in ("height", "mass", "carry_limit", "walk_speed", "hand_dof"):
        assert figure in optimus.sources                         # published: sourced
    for figure in ("eye_height", "reach", "turn_rate", "step_over"):
        assert figure in optimus.estimated                       # not published: a reasoned default
    assert not optimus.instant and not optimus.certain
    human = load_body("human_adult")
    assert human.instant and human.certain and human.hands == 1
    assert human.walk_speed == pytest.approx(1.4) and human.reach == pytest.approx(1.1)


def test_a_body_that_does_not_make_sense_is_refused(tmp_path):
    data = json.loads((ROOT / "world" / "bodies" / "optimus_like.json").read_text())
    bad = dict(data, eye_height=1.9, hands=3)
    bad["sources"] = {k: v for k, v in data["sources"].items() if k != "carry_limit"}
    problems = BodySpec.from_dict(bad).validate()
    assert any("eyes below the top of the head" in p for p in problems)
    assert any("one or two hands" in p for p in problems)
    assert any(p.startswith("carry_limit:") for p in problems)
    path = tmp_path / "broken.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="does not make sense"):
        load_body(str(path))
    with pytest.raises(ValueError, match="no body called"):
        load_body("a_body_that_is_not_there")
    with pytest.raises(ValueError):
        World(body="a_body_that_is_not_there", people=False)


def test_api_3_is_additive():
    assert API_VERSION == 3
    assert VERBS[:21] == ("none", "grab", "drop", "put", "open", "close", "eat", "drink", "sit", "lie", "stand",
                          "sleep", "wake", "point", "wave", "touch", "watch", "read", "play", "listen", "cook")
    assert VERBS[21:] == ("go_to", "stop")
    # An API 2 observation (no skill fields) still parses; an API 3 one round-trips.
    old = {"agent": "Ada", "tick": 1, "clock": 9.0, "day": 1, "body": {"position": [0, 0, 0], "holding": "cup"}}
    obs = Observation.from_dict(old)
    assert obs.body.hands == [] and obs.body.busy is False and obs.body.skill == ""
    new = Observation("Ada", 1, 9.0, 1, body=Body(hands=["cup", None], skill="grab", progress=0.5, busy=True))
    again = Observation.from_dict(json.loads(json.dumps(new.to_dict())))
    assert again.body.hands == ["cup", None] and again.body.busy and again.body.progress == 0.5
    assert Action.from_dict({"verb": "put", "item": "cup"}).item == "cup"


def test_the_reference_body_is_the_world_as_it_was():
    world = World(people=False, start="10:00")                 # default: human_adult
    obs = world.join("Ada")
    assert world.agent("Ada").spec.name == "human_adult"
    assert obs.body.hands == [None] and not obs.body.busy
    world.place_agent("Ada", 8.5, 6.9, math.pi / 2)
    obs = world.act("Ada", Action(verb="grab", target="cup"))
    assert obs.events == ["you picked up the cup"] and obs.body.holding == "cup"   # within the tick
    assert obs.body.hands == ["cup"] and obs.body.carrying == pytest.approx(0.3)
    obs = world.act("Ada", Action(verb="grab", target="bread"))
    assert obs.events == ["your hand is full"]


# ------------------------------------------------------------------------ walking --
@pytest.mark.parametrize("body,speed", [("optimus_like", 0.6), ("human_adult", 1.4)])
def test_walking_takes_the_time_distance_over_speed_says(body, speed):
    world = World(people=False, start="10:00", body=body)
    world.join("R")
    world.move_thing("ball", "floor", at=(6.0, -2.0))          # in the garden, nothing in between
    world.place_agent("R", 6.0, -6.5, math.pi / 2)
    start = world.agent("R")
    x0, y0 = start.x, start.y
    seen, events = until_idle(world, "R", action=Action(verb="go_to", target="ball"))
    assert events == ["you arrived at the ball"]
    end = world.agent("R")
    walked = math.hypot(end.x - x0, end.y - y0)
    seconds = len(seen) * TICK_SECONDS
    assert walked > 3.0
    assert seconds == pytest.approx(walked / speed, abs=2 * TICK_SECONDS + 1e-6)
    assert all(abs(obs.body.speed - speed) < 1e-3 for obs in seen[:-2])
    distance, _ = world.reach(end, "thing", world.things["ball"])
    assert distance <= end.reach                                # it stops within reach ...
    assert abs(math.atan2(-2.0 - end.y, 6.0 - end.x) - end.heading) < 0.3   # ... facing it
    assert [obs.body.progress for obs in seen[:-1]] == sorted(obs.body.progress for obs in seen[:-1])


def test_walking_goes_round_furniture_and_turns_on_the_spot():
    world = robot()
    world.join("R")
    world.place_agent("R", 8.0, 4.6, 0.0)                     # kitchen, south of the table
    seen, events = until_idle(world, "R", action=Action(verb="go_to", target="cup"))
    assert events == ["you arrived at the cup"]
    path = [obs.body.position[:2] for obs in seen]
    for x, y in path:                                         # never through the table
        assert not (8.6 - 0.25 < x < 10.2 + 0.25 and 5.0 - 0.25 < y < 6.0 + 0.25), (x, y)
    distance, _ = world.reach(world.agent("R"), "thing", world.things["cup"])
    assert distance <= world.agent("R").reach


def test_a_closed_door_stops_a_walk_and_an_open_one_lets_it_through():
    world = robot()
    world.join("R")
    assert not world.doors["bedroom_door"].open
    world.place_agent("R", 6.0, 2.0, math.pi / 2)             # in the hall
    _, events = until_idle(world, "R", action=Action(verb="go_to", target="bed"))
    assert events == ["you stopped: the door is closed"]
    agent = world.agent("R")
    distance, _ = world.reach(agent, "door", world.doors["bedroom_door"])
    assert distance <= agent.reach                            # in front of it: it can open it
    for _ in range(10):                                       # a door can stick: try again
        _, events = until_idle(world, "R", action=Action(verb="open", target="bedroom_door"))
        if world.doors["bedroom_door"].open:
            break
        assert events == ["the door is stuck"]
    assert events == ["you opened the door"]
    _, events = until_idle(world, "R", action=Action(verb="go_to", target="bed"))
    assert events == ["you arrived at the bed"]
    assert world.place.zone_at(world.agent("R").x, world.agent("R").y) == "bedroom"


def test_a_walk_needs_somewhere_to_go_and_a_body_standing():
    world = robot()
    obs = world.join("R")
    obs = world.act("R", Action(verb="go_to", target="a_thing_that_is_not_there"))
    assert obs.events == ["there is nothing like that to go to"] and not obs.body.busy
    world.agent("R").posture = "sitting"
    obs = world.act("R", Action(verb="go_to", target="cup"))
    assert obs.events == ["you cannot walk while sitting; stand up first"]


def test_someone_in_the_way_stops_a_walk_after_a_second():
    world = robot()
    world.join("R")
    world.join("Owner", kind="visitor")
    world.place_agent("R", 6.0, -6.5, math.pi / 2)
    world.move_thing("ball", "floor", at=(6.0, -2.0))
    world.place_agent("Owner", 6.0, -5.0, -math.pi / 2)      # standing on the way
    seen, events = until_idle(world, "R", action=Action(verb="go_to", target="ball"))
    # Planned round a standing visitor or stopped by it: never through it.
    assert events in (["you arrived at the ball"], ["you stopped: Owner is in the way"])
    for obs in seen:
        x, y = obs.body.position[:2]
        assert math.hypot(x - 6.0, y + 5.0) >= 0.5


# ------------------------------------------------------------------ reach and grasp --
def test_out_of_reach_fails_at_once_with_a_reason_the_being_hears():
    world = robot()
    world.join("R")
    world.place_agent("R", 9.0, 6.6, math.pi / 2)             # 1 m from the counter's edge
    obs = world.act("R", Action(verb="grab", target="cup"))
    assert obs.events == ["it is too far to reach"] and not obs.body.busy and obs.body.holding is None
    # The human body (reach 1.1 m) would have reached it; the robot's arm is shorter.
    person = World(people=False, start="10:00")
    person.join("H")
    person.place_agent("H", 9.0, 6.6, math.pi / 2)
    assert person.act("H", Action(verb="grab", target="cup")).events == ["you picked up the cup"]
    # Too high: a thing above the highest a hand reaches.
    world.place_agent("R", 11.0, 2.0, 0.0)
    world.things["book"].z = 2.1
    obs = world.act("R", Action(verb="grab", target="book"))
    assert obs.events == ["it is too high to reach"]
    assert world.log[-1][2:] == ("grab", "book", "it is too high to reach")


def _grab_rate(world: World, kind_id: str, trials: int, other: str = None) -> float:
    held = 0
    agent = world.agent("R")
    for _ in range(trials):
        world.move_thing(kind_id, "table", at=(9.4, 5.8))
        if other is not None and agent.holding != other:
            hold(world, "R", other)
        world.place_agent("R", 9.4, 6.45, -math.pi / 2)
        _, events = until_idle(world, "R", action=Action(verb="grab", target=kind_id))
        thing = world.things[kind_id]
        assert events in ([f"you picked up the {thing.kind}"], [f"the {thing.kind} slipped from your fingers"])
        held += thing.held_by == agent.id
    return held / trials


@pytest.mark.parametrize("thing_id", ["cup", "apple", "book", "buttons"])
def test_grasps_succeed_as_often_as_the_body_file_says(thing_id):
    world = robot(seed=11)
    world.join("R")
    spec = world.agent("R").spec
    thing = world.things[thing_id]
    expected = spec.grasp_chance(thing.kind, thing.size, world.mass_of(thing), other_hand_busy=False)
    assert expected < 1.0
    rate = _grab_rate(world, thing_id, 300)
    assert rate == pytest.approx(expected, abs=0.06), (thing_id, rate, expected)


def test_a_busy_other_hand_and_a_heavy_thing_make_a_grasp_harder():
    world = robot(seed=5)
    world.join("R")
    spec = world.agent("R").spec
    cup = world.things["cup"]
    free = spec.grasp_chance("cup", cup.size, 0.3, other_hand_busy=False)
    busy = spec.grasp_chance("cup", cup.size, 0.3, other_hand_busy=True)
    heavy = spec.grasp_chance("cup", cup.size, 8.0, other_hand_busy=False)
    assert busy < free and heavy < free
    tiny = spec.grasp_chance("buttons", 0.02, 0.02, other_hand_busy=False)
    assert tiny == pytest.approx(spec.grasp["by_shape"]["tiny"] * spec.grasp["tiny_factor"] *
                                 (1 - spec.grasp["heavy_penalty"] * 0.02 / spec.hand_payload))
    rate = _grab_rate(world, "cup", 250, other="bread")
    assert rate == pytest.approx(busy, abs=0.07)
    assert world.agent("R").left in ("cup", None)


def test_the_carry_limit_refuses_a_heavy_second_object():
    world = robot()
    world.join("R")
    world.things["box"].mass = 6.0
    world.things["basket"].mass = 15.0
    world.move_thing("basket", "floor", at=(6.0, 2.8))
    world.place_agent("R", 6.0, 2.2, math.pi / 2)
    hold(world, "R", "box")
    obs = world.act("R", Action(verb="grab", target="basket"))
    assert obs.events == ["the basket is too heavy to carry with what you hold"] and not obs.body.busy
    assert obs.body.carrying == pytest.approx(6.0 + world.mass_of(world.things["buttons"]))
    # Lighter, it would fit the limit, but it is heavier than one hand holds.
    world.things["box"].mass = 3.0
    obs = world.act("R", Action(verb="grab", target="basket"))
    assert obs.events == ["the basket needs both hands"]
    # With both hands free it is carried in both.
    world.move_thing("box", "desk")
    sure_grasps(world)
    _, events = until_idle(world, "R", action=Action(verb="grab", target="basket"))
    assert events == ["you picked up the basket"]
    obs = world.act("R", Action())
    assert obs.body.hands == ["basket", "basket"] and obs.body.carrying == pytest.approx(15.0)
    obs = world.act("R", Action(verb="grab", target="ball"))
    assert obs.events == ["your hands are full"]
    # Heavier than it can lift at all.
    world.move_thing("basket", "floor", at=(5.5, 2.8))
    world.things["ball"].mass = 80.0
    world.move_thing("ball", "floor", at=(6.0, 2.8))
    obs = world.act("R", Action(verb="grab", target="ball"))
    assert obs.events == ["the ball is too heavy to lift"]


def test_two_hands_hold_two_things_and_put_down_the_one_asked_for():
    world = robot()
    world.join("R")
    world.place_agent("R", 9.4, 6.45, -math.pi / 2)
    hold(world, "R", "cup")
    hold(world, "R", "apple")
    obs = world.act("R", Action())
    assert obs.body.hands == ["cup", "apple"] and obs.body.holding == "cup"
    assert set(obs.body.touching) >= {"cup", "apple"}
    _, events = until_idle(world, "R", action=Action(verb="put", target="table", item="apple"))
    assert events == ["you put the apple on the table"]
    obs = world.act("R", Action())
    assert obs.body.hands == ["cup", None] and world.things["apple"].on == "table"


def test_carried_things_can_slip_while_walking():
    world = robot(seed=3)
    world.join("R")
    spec = world.agent("R").spec
    _, shape = object_info("ball", 0.22)
    assert spec.slip_chance(shape, 1.0) > spec.slip_chance("cylinder", 1.0) > 0.0
    spec.slip_per_metre["sphere"] = 0.5                      # a slippery ball, for the test
    try:
        world.move_thing("box", "floor", at=(6.0, -2.0))
        world.place_agent("R", 6.0, -6.5, math.pi / 2)
        hold(world, "R", "ball")
        _, events = until_idle(world, "R", action=Action(verb="go_to", target="box"))
    finally:
        spec.slip_per_metre["sphere"] = 0.004
    assert "the ball slipped from your hand" in events
    assert world.things["ball"].on == "floor" and world.agent("R").holding is None


# -------------------------------------------------------------- time, queues, stop --
def test_a_skill_takes_its_time_one_more_waits_others_are_refused():
    world = robot()
    world.join("R")
    world.place_agent("R", 9.4, 6.45, -math.pi / 2)
    world.move_thing("apple", "table", at=(9.4, 5.8))
    spec = world.agent("R").spec
    ticks = spec.ticks(spec.seconds("grab"), TICK_SECONDS)
    assert ticks == 10                                        # 2 s
    sure_grasps(world)
    if True:
        obs = world.act("R", Action(verb="grab", target="apple"))
        assert obs.body.busy and obs.body.skill == "grab" and obs.body.skill_target == "apple"
        assert obs.body.progress == pytest.approx(1 / ticks) and obs.events == []
        x0 = obs.body.position
        obs = world.act("R", Action(verb="grab", target="apple", forward=1.0, turn=1.0))   # carrying on
        assert obs.events == [] and obs.body.position == x0     # its controllers hold it still
        obs = world.act("R", Action(verb="wave"))
        assert obs.body.queued == "wave" and obs.events == []
        obs = world.act("R", Action(verb="point", target="cup"))
        assert obs.events == ["you are busy: you are still reaching for something"]
        events = []
        for _ in range(ticks - 4):
            obs = world.act("R", Action())
            events += obs.events
        assert events == ["you picked up the apple"] and obs.body.holding == "apple"
        assert obs.body.skill == "wave" and obs.body.queued == ""    # the waiting one began
        obs = world.act("R", Action(verb="stop"))
        assert obs.events == ["you stopped"] and not obs.body.busy
        obs = world.act("R", Action(verb="stop"))
        assert obs.events == ["you are not doing anything"]


@pytest.mark.parametrize("verb,target,posture,skill", [
    ("sit", "sofa", "sitting", "sit"), ("lie", "bed", "lying", "lie")])
def test_sitting_and_lying_down_take_time(verb, target, posture, skill):
    world = robot()
    world.join("R")
    furn = world.furniture[target]
    ax, ay = furn.approach
    world.place_agent("R", ax, ay, math.atan2(furn.center[1] - ay, furn.center[0] - ax))
    spec = world.agent("R").spec
    seen, events = until_idle(world, "R", action=Action(verb=verb, target=target))
    assert len(seen) == spec.ticks(spec.seconds(skill), TICK_SECONDS)
    assert seen[-1].body.posture == posture and seen[-2].body.posture == "standing"
    seen, events = until_idle(world, "R", action=Action(verb="stand"))
    up = "stand" if posture == "sitting" else "stand_from_lying"
    assert len(seen) == spec.ticks(spec.seconds(up), TICK_SECONDS) and events == ["you stood up"]


def test_go_to_then_grab_waits_for_the_walk():
    world = robot(seed=2)
    world.join("R")
    world.place_agent("R", 6.0, 2.0, math.pi / 2)
    sure_grasps(world)
    world.act("R", Action(verb="go_to", target="cup"))
    obs = world.act("R", Action(verb="grab", target="cup"))
    assert obs.body.skill == "go_to" and obs.body.queued == "grab"
    _, events = until_idle(world, "R")
    assert events[0] == "you arrived at the cup"
    assert events[-1] == "you picked up the cup"


# ---------------------------------------------------------------- the brain's side --
def test_a_brain_trained_on_api_2_verbs_keeps_what_it_learned():
    from brain.checkpoint import migrate_world_verbs

    dim, memory = 8, 6
    old_verbs, new_verbs = 21, len(VERBS)
    rows = torch.randn(old_verbs, dim)
    bias = torch.randn(old_verbs)
    efference = torch.randn(dim, 5 + old_verbs + 5)
    copy = torch.randn(memory, 5 + old_verbs + 5)
    saved = {"motor_cortex.verb.2.weight": rows, "motor_cortex.verb.2.bias": bias,
             "scene_cortex.efference.0.weight": efference, "cerebellum.efference.copy.weight": copy}
    target = {"motor_cortex.verb.2.weight": torch.empty(new_verbs, dim),
              "motor_cortex.verb.2.bias": torch.empty(new_verbs),
              "scene_cortex.efference.0.weight": torch.empty(dim, 5 + new_verbs + 5),
              "cerebellum.efference.copy.weight": torch.empty(memory, 5 + new_verbs + 5)}
    migrated, touched = migrate_world_verbs(saved, target)
    assert sorted(touched) == sorted(saved)
    assert torch.equal(migrated["motor_cortex.verb.2.weight"][:old_verbs], rows)
    assert torch.equal(migrated["motor_cortex.verb.2.weight"][old_verbs:], torch.zeros(new_verbs - old_verbs, dim))
    assert torch.allclose(migrated["motor_cortex.verb.2.bias"][old_verbs:], bias.mean().expand(new_verbs - old_verbs))
    for name in ("scene_cortex.efference.0.weight", "cerebellum.efference.copy.weight"):
        grown, old = migrated[name], saved[name]
        assert torch.equal(grown[:, :5 + old_verbs], old[:, :5 + old_verbs])
        assert torch.equal(grown[:, 5 + old_verbs:5 + new_verbs], torch.zeros(old.shape[0], new_verbs - old_verbs))
        assert torch.equal(grown[:, 5 + new_verbs:], old[:, 5 + old_verbs:])
    for name, tensor in migrated.items():
        assert tensor.shape == target[name].shape


def test_the_body_flag_reaches_the_worlds():
    import live_in_world

    args = live_in_world.build_parser().parse_args(["--body", "optimus_like", "--world", "inprocess"])
    assert live_in_world.body_option(args) == {"body": "optimus_like"}
    assert live_in_world.body_option(live_in_world.build_parser().parse_args([])) == {}
    from brain.embodiment.growing import reference_worlds

    class Cfg:
        modalities = "text,scene"
        image_size = 64

    worlds = reference_worlds(Cfg(), 2, 0, body="optimus_like")
    worlds[1].join("R")
    assert worlds[1].agent("R").spec.name == "optimus_like"
    worlds[0].join("K")
    assert worlds[0].world.agent("K").spec.name == "optimus_like"


def test_a_being_joins_the_served_world_in_the_body_it_asks_for():
    pytest.importorskip("websockets")
    pytest.importorskip("uvicorn")
    sys.path.insert(0, str(Path(__file__).parent))
    try:
        from test_world_server import BEING, serving
    finally:
        sys.path.pop(0)
    from world.client import RemoteWorld

    world = World(people=False, start="10:00")
    with serving(world, pace="lockstep") as port:
        client = RemoteWorld(f"ws://127.0.0.1:{port}/ws", body="optimus_like", token=BEING)
        obs = client.join("R")
        assert obs.body.hands == [None, None]
        assert world.agent("R").spec.name == "optimus_like" and world.agent("R").height == pytest.approx(1.73)
        client.leave("R")


# ------------------------------------------------------- both worlds, one scenario --
SCENARIO_TOLERANCE = 0.15            # walking time may differ by this share (physics, paths)


def run_scenario(world, place, *, godot: bool) -> dict:
    """The same steps in either world: walk to the cup; grab it; reach too far; walk into a
    closed door; ask for three skills at once; stop."""
    out = {}

    def idle(action, limit=400):
        seen, events = [], []
        for _ in range(limit):
            obs = world.act("R", action if not seen else Action())
            seen.append(obs)
            events += obs.events
            if not obs.body.busy:
                break
        return seen, events

    world.join("R")
    place("R", 6.0, 2.0, math.pi / 2)
    seen, events = idle(Action(verb="go_to", target="cup"))
    out["walk_to_cup"] = (events, len(seen), seen[-1].body.position[:2])
    seen, events = idle(Action(verb="grab", target="cup"))
    out["grab_cup"] = (events, len(seen))
    seen, events = idle(Action(verb="drop"))                  # empty hands: nothing to slip on the way
    out["drop"] = events
    place("R", 9.0, 6.5, math.pi / 2)
    obs = world.act("R", Action(verb="grab", target="radio"))
    out["too_far"] = (obs.events, obs.body.busy)
    place("R", 6.0, 2.0, math.pi / 2)
    seen, events = idle(Action(verb="go_to", target="bed"))
    out["closed_door"] = (events, len(seen), seen[-1].body.position[:2])
    place("R", 6.0, 3.0, 0.0)
    first = world.act("R", Action(verb="wave"))
    second = world.act("R", Action(verb="point", target="mirror"))
    third = world.act("R", Action(verb="touch", target="self"))
    out["busy"] = (first.body.skill, second.body.queued, third.events)
    obs = world.act("R", Action(verb="stop"))
    out["stop"] = (obs.events, obs.body.busy)
    return out


def check_scenario(out: dict) -> None:
    events, ticks, position = out["walk_to_cup"]
    assert events == ["you arrived at the cup"]
    events, ticks = out["grab_cup"]
    assert events in (["you picked up the cup"], ["the cup slipped from your fingers"]) and ticks == 10
    assert out["drop"] == (["you dropped the cup"] if events == ["you picked up the cup"]
                           else ["you are not holding anything"])
    assert out["too_far"] == (["it is too far to reach"], False)
    assert out["closed_door"][0] == ["you stopped: the door is closed"]
    assert out["busy"] == ("wave", "point", ["you are busy: you are still waving"])
    assert out["stop"] == (["you stopped"], False)


def test_the_reference_world_plays_the_shared_scenario():
    world = robot(start="09:00")
    check_scenario(run_scenario(world, world.place_agent, godot=False))


sys.path.insert(0, str(Path(__file__).parent))
from test_realistic_world import GODOT, GodotWorld  # noqa: E402

sys.path.pop(0)


@pytest.mark.skipif(GODOT is None, reason="no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")
def test_both_worlds_agree_on_the_shared_scenario():
    reference = robot(start="09:00")
    expected = run_scenario(reference, reference.place_agent, godot=False)
    served = GodotWorld(extra=["--body", "optimus_like", "--no-people"])
    try:
        client = served.client(timeout=120)
        got = run_scenario(client, client.place, godot=True)
        client.close()
        out = served.output()
    finally:
        served.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]
    check_scenario(got)
    for key in ("walk_to_cup", "closed_door"):
        (_, ticks_ref, at_ref), (_, ticks_got, at_got) = expected[key], got[key]
        assert abs(ticks_got - ticks_ref) <= max(3, SCENARIO_TOLERANCE * ticks_ref), (key, ticks_ref, ticks_got)
        assert math.dist(at_ref, at_got) < 0.25, (key, at_ref, at_got)
    assert expected["too_far"] == got["too_far"]
    assert expected["busy"] == got["busy"] and expected["stop"] == got["stop"]
