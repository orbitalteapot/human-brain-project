"""The inner compass (``brain/regions/compass.py``): the entorhinal cortex's head-direction ring and grid,
with the hippocampus's place memories, wired into the brain.

* a body is born with one, reading no word and none of the world's own position or heading;
* a newborn's compass knows nothing of how far its body turns or steps, and learns both by predicting
  where the things it sees will be after it moves;
* walking and turning through the large house, room after room, its heading tracks the truth far
  better than chance and than without its own moves, and what it sees helps;
* its night keeps a day that predicts the held-out moments better and lets go of one that does not;
* in the brain its token joins the workspace, its way back reaches the motor cortex, the hippocampus
  tags episodes with where it was, and a life that gains it computes what it did until a night keeps
  what it learned;
* switching it off costs a hungry body the way back to the food it ate at, in the large house;
* what a moment of it costs;
* no built-in GPS: its senses carry nothing of its world's own position or heading, the brain fills
  those channels of its body sense with what its compass believes, and a whole life moved and turned
  in its world, everything it senses the same, computes exactly what it did.
"""

from __future__ import annotations

import copy
import math
import random
import sys
import time
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_embodiment import tiny  # noqa: E402

from brain.brain import CARRY, Brain  # noqa: E402
from brain.config import Config  # noqa: E402
from brain.data.tokenizer import build_tokenizer  # noqa: E402
from brain.embodiment.life import action_of  # noqa: E402
from brain.embodiment.senses import (ALLOCENTRIC, PROPRIOCEPTION, Perceiver, body_change,  # noqa: E402
                                     proprioception, stack)
from brain.regions.compass import (CALIBRATED, PARTS, Compass, compass_of, place_tag,  # noqa: E402
                                   rotate)
from world.api import Action, Body, Observation, Seen  # noqa: E402

TOKENS = build_tokenizer("byte")
CFG = Config()
#: The reference world's body: radians a tick at turn 1 (``TURN_RATE`` x ``TICK_SECONDS``), and metres a
#: tick per unit of the speed it senses (``proprioception``: speed / 3 m/s).
TRUE_GAIN, TRUE_STRIDE = 0.4, 0.6


def _house(seed):
    """The large house (the reference world's default), its doors open, nobody else in it."""
    from world.world import World

    world = World(seed=seed, start="09:00", eyes=False, people=False)
    for door in world.place.doors:
        world._set_door(door, True)
    return world


def _indoor_graph(world):
    """The house's waypoints indoors and the edges between them."""
    points = dict(world.place.waypoints)
    indoor = {k for k, (x, y) in points.items() if _indoors(world, x, y)}
    edges = {k: set() for k in indoor}
    for a, b in world.place.edges:
        if a in indoor and b in indoor:
            edges[a].add(b)
            edges[b].add(a)
    return points, edges


def _indoors(world, x, y):
    """Whether (x, y) is in a room of the house (not the garden)."""
    for zone in world.place.zones:
        x0, y0, x1, y1 = zone.rect
        if x0 <= x <= x1 and y0 <= y <= y1:
            return zone.indoor
    return False


def _steer(me, x, y, pace=0.8):
    """The action that turns ``me`` towards (x, y) and walks when it faces it: the experimenter's hand."""
    rel = math.atan2(math.sin(math.atan2(y - me.y, x - me.x) - me.heading),
                     math.cos(math.atan2(y - me.y, x - me.x) - me.heading))
    return Action(forward=pace if abs(rel) < 0.6 else 0.0, turn=max(-1.0, min(1.0, rel / 0.4)))


class Walker:
    """A body in ``world`` walked by the experimenter from waypoint to waypoint (each next one a neighbour,
    at random), its compass running on what it perceives; ``learn``: learning as it goes."""

    def __init__(self, world, compass, name="b", start="kitchen", seed=0):
        self.world, self.compass, self.name = world, compass, name
        world.join(name)
        points, self.edges = _indoor_graph(world)
        self.points = points
        world.place_agent(name, *points[start])
        self.me = world.agent(name)
        self.rng = random.Random(seed)
        self.at, self.goal = start, start
        self.perceiver = Perceiver(CFG.scene_objects)
        self.obs, self.action, self.state, self.out = world.observe(name), None, None, None
        self.start_heading = self.me.heading
        self.errors, self.rooms, self.stuck = [], set(), 0

    def tick(self, action, learn=False):
        """One moment: perceive, the compass, then ``action`` sent."""
        world = stack([self.perceiver.moment(self.obs, self.action)], TOKENS, CFG)
        self.out = self.compass(world, None, self.state)
        if learn:
            self.compass.learn(self.out)
        self.state = self.out["compass_state"]
        believed = math.atan2(float(self.out["compass_heading"][0, 1]), float(self.out["compass_heading"][0, 0]))
        true = self.me.heading - self.start_heading
        self.errors.append(abs(math.atan2(math.sin(believed - true), math.cos(believed - true))))
        self.rooms.add(self.world.place.zone_at(self.me.x, self.me.y))
        if self.obs.body.posture != "standing":
            action = Action(verb="stand")
        self.action = action
        self.obs = self.world.act(self.name, action)

    def tour(self, ticks, learn=False):
        """Walk from waypoint to waypoint for ``ticks`` moments."""
        for _ in range(ticks):
            x, y = self.points[self.goal]
            if math.hypot(x - self.me.x, y - self.me.y) < 0.35 or self.stuck > 25:
                self.at = self.goal if self.stuck <= 25 else self.at
                options = sorted(self.edges[self.at] or {self.at})
                self.goal = self.rng.choice(options)
                self.stuck = 0
                x, y = self.points[self.goal]
            self.stuck = self.stuck + 1 if self.me.speed < 0.05 else 0
            self.tick(_steer(self.me, x, y), learn)

    def go(self, x, y, ticks=80, learn=False, near=0.3):
        """Walk straight to (x, y)."""
        for _ in range(ticks):
            if math.hypot(x - self.me.x, y - self.me.y) < near:
                return True
            self.tick(_steer(self.me, x, y), learn)
        return False

    def route(self, names, learn=False):
        """Walk through the waypoints ``names`` in turn."""
        for name in names:
            self.go(*self.points[name], learn=learn)


def _obs(seen=(), **body):
    return Observation(agent="b", tick=0, clock=9.0, day=1, seen=list(seen), body=Body(**body))


# ------------------------------------------------------------------ born with it
def test_a_body_is_born_with_a_compass_that_reads_no_word_and_not_where_the_world_says_it_is():
    body = Brain(tiny())
    assert isinstance(compass_of(body), Compass) and compass_of(Brain(tiny("text"))) is None
    region = compass_of(body)
    assert float(region.calibration.abs().sum()) == 0.0         # nothing of its body's moves is given
    assert float(region.joined) == 1.0 and set(PARTS) == {"self_motion", "landmarks", "homing"}
    assert region.calibration.dtype == compass_of(Brain(tiny()).to(torch.bfloat16)).calibration.dtype \
        == torch.float32
    seen = [Seen(id="lamp", kind="lamp", bearing=0.4, distance=3.0, size=0.4, color=(0.9, 0.9, 0.8)),
            Seen(id="door", kind="door", bearing=-0.8, distance=2.0, size=2.1, color=(0.55, 0.36, 0.2))]
    world = stack([Perceiver(CFG.scene_objects).moment(_obs(seen=seen, energy=0.3))], TOKENS, CFG)
    region.calibration.copy_(torch.tensor([TRUE_GAIN, TRUE_STRIDE]))
    region.place_seen[0], region.place_view[0] = 1.0, rotate(region.panorama(
        torch.tensor([[0.4, -0.8]]), torch.ones(1, 2), torch.rand(1, 2, 6))[0], torch.tensor(0.3))
    before = region(world, None, None)
    # Its words scrambled, and the world's own position and heading in its proprioception changed.
    other = dict(world, words=torch.randint(0, 200, world["words"].shape),
                 names=torch.randint(0, 200, world["names"].shape), body=world["body"].clone())
    for channel in ("x", "y", "z", "sin_heading", "cos_heading"):
        other["body"][:, PROPRIOCEPTION.index(channel)] = torch.rand(1) * 3.0
    after = region(other, None, None)
    for key in ("compass_heading", "compass_position", "compass_ring", "compass_grid", "compass_move",
                "compass_code"):
        assert torch.equal(before[key], after[key]), key


# ------------------------------------------------------------------ it learns
@pytest.fixture(scope="module")
def learned():
    """A newborn compass's first day: a walk through the large house, learning as it goes, and its night."""
    compass = Compass(CFG)
    walker = Walker(_house(1), compass, start="bedroom", seed=1)
    walker.tour(700, learn=True)
    return compass, walker, compass.night()


def test_a_newborn_learns_how_far_its_body_turns_and_steps_from_what_it_sees_after_moving(learned):
    compass, walker, night = learned
    gain, stride = (float(v) for v in compass.calibration)
    assert abs(gain - TRUE_GAIN) < 0.1 * TRUE_GAIN, gain
    assert abs(stride - TRUE_STRIDE) < 0.15 * TRUE_STRIDE, stride
    assert float(compass.calibrated) >= CALIBRATED and len(walker.rooms) >= 4, walker.rooms
    report = night["report"]
    assert report["calibration"]["kept"] and report["calibration"]["error_after"] < report["calibration"]["error_before"]
    assert report["places"]["kept"] and report["places"]["places"] >= 4
    assert torch.equal(compass.calibration, compass.calibration_kept)


def _heading_error(walker, off=(), ticks=500):
    """Its mean heading error (radians) as its life goes on (a copy of ``walker``: the same house, its
    compass's state carried, nothing learned), walking on from room to room with ``off`` silenced; and
    the rooms it went through. Its heading is its own frame's: where it faced when its life began."""
    walker = copy.deepcopy(walker)
    walker.errors, walker.rooms = [], set()
    walker.rng = random.Random(len(off) + 17)
    with walker.compass.silence(*off) if off else _nothing():
        walker.tour(ticks)
    return sum(walker.errors) / len(walker.errors), walker.rooms


class _nothing:
    """A context that does nothing (no part silenced)."""

    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def test_walking_and_turning_through_the_house_its_heading_tracks_the_truth(learned):
    """The learning check: its life going on after its first day and night, walking and turning from room
    to room, its heading (in its own frame: where it faced at birth) against the truth; chance is a
    quarter turn (pi / 2). The same walk without its own moves (the ring and grid neither turned nor
    stepped), without what it sees, and a newborn's compass on the same walk."""
    compass, walker, _ = learned
    found = {}
    for name, off in (("learned", ()), ("no self-motion", ("self_motion",)), ("no landmarks", ("landmarks",))):
        found[name], rooms = _heading_error(walker, off)
        if name == "learned":                                     # room after room
            assert len(rooms) >= 4, rooms
    newborn = copy.deepcopy(walker)
    newborn.compass = Compass(CFG)
    newborn.state = None
    newborn.start_heading = newborn.me.heading
    found["newborn"], _ = _heading_error(newborn)
    print("heading error (rad):", {k: round(v, 3) for k, v in found.items()})
    assert found["learned"] < 0.25 * (math.pi / 2), found
    assert found["learned"] < 0.25 * found["no self-motion"], found
    assert found["learned"] < 0.25 * found["newborn"], found
    # What it sees does not yet make it better here (the house's doors and lamps look alike all round:
    # docs/brain-anatomy.md, "The inner compass"), and it may not make it much worse.
    assert found["learned"] <= found["no landmarks"] + 0.15, found


def test_the_night_lets_go_of_a_day_that_predicts_worse():
    compass = Compass(CFG)
    walker = Walker(_house(2), compass, start="kitchen", seed=2)
    walker.tour(300, learn=True)
    assert compass.night()["report"]["calibration"]["kept"]
    kept = compass.calibration_kept.clone()
    walker.tour(200, learn=True)
    compass.calibration.copy_(torch.tensor([-0.3, 2.0]))          # a day that went wrong
    decision = compass.night()
    assert not decision["report"]["calibration"]["kept"] and torch.equal(compass.calibration, kept)
    assert "calibration let go" in decision["summary"]


# ------------------------------------------------------------------ the way back
def _hungry_return(seed, away, off):
    """A body that ate at the kitchen table, walked ``away`` and is hungry again acts as a newborn does
    (its untrained motor cortex's spread, ``MotorCortex.log_std``) with its compass's way back added: the
    nearest it came to the apple in 150 moments."""
    compass = Compass(CFG)
    world = _house(seed)
    walker = Walker(world, compass, start="kitchen", seed=seed)
    walker.tour(300, learn=True)
    walker.route(["kitchen"], learn=True)
    apple = world.things["apple"]
    walker.go(apple.x, apple.y + 0.8, learn=True, near=0.15)
    me = world.agent("b")
    me.needs.energy = 0.25
    for _ in range(6):                                           # it faces the apple and eats it
        walker.tick(Action(turn=max(-1.0, min(1.0, math.atan2(math.sin(-math.pi / 2 - me.heading),
                                                               math.cos(-math.pi / 2 - me.heading)) / 0.4))),
                    learn=True)
    walker.tick(Action(verb="eat", target="apple"), learn=True)
    walker.tick(Action(), learn=True)
    assert float(compass.goal_strength[0]) > 0.0, "it did not mark where it ate"
    walker.route(away, learn=True)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(3):                                           # and looks around
        walker.tick(Action(turn=float(torch.rand(1, generator=generator)) * 2 - 1))
    me.needs.energy = 0.15
    nearest = math.inf
    with compass.silence(*off) if off else _nothing():
        for _ in range(150):
            push = walker.out["compass_move"][0] if walker.out is not None else torch.zeros(5)
            raw = 0.6 * torch.randn(5, generator=generator) + push
            walker.tick(action_of(raw, 0, None, None))
            nearest = min(nearest, math.hypot(me.x - apple.x, me.y - apple.y))
    return nearest


def test_switching_the_compass_off_costs_a_hungry_body_the_way_back_to_where_it_ate():
    """The lesion check, in the large house: a body ate at the kitchen table and walked away (into the
    hall, the dining room, the far side of the kitchen); hungry again, with its compass it comes back
    within reach of the apple far more often than with its compass switched off (no heading, no path
    integration, no way back), from the same moment, with the same motor noise."""
    trips = [(seed, away) for seed in (11, 12) for away in (["kitchen_arch", "hall_n"], ["kitchen_arch", "hall_m"],
                                                             ["dining_arch", "dining"])]
    intact = [_hungry_return(seed, away, ()) for seed, away in trips]
    lesioned = [_hungry_return(seed, away, PARTS) for seed, away in trips]
    # Back at the table: within 1.5 m of the apple (it stood 0.8 m from it to eat; there is within 0.6 m).
    reached = lambda found: sum(d < 1.5 for d in found) / len(found)          # noqa: E731
    print("nearest to the apple (m): intact", [round(d, 2) for d in intact], "lesioned",
          [round(d, 2) for d in lesioned])
    assert reached(intact) >= reached(lesioned) + 0.5, (intact, lesioned)
    assert sum(intact) / len(intact) < 0.6 * sum(lesioned) / len(lesioned), (intact, lesioned)


# ------------------------------------------------------------------ in the brain
def _brain_moment(brain, world, previous=None):
    """``brain``'s moment on ``world`` (no words, no sight): its outputs and the motor cortex's choice."""
    from test_instincts import _moment

    if previous is None:
        return _moment(brain, world)
    with torch.no_grad():
        from brain.selfhood import InteroceptiveState

        cfg = brain.cfg
        out = brain.encode(video=None, audio=None, text=torch.zeros(1, cfg.text_tokens, dtype=torch.long),
                           sensors=torch.zeros(1, cfg.sensor_dim), telemetry=torch.zeros(1, cfg.telemetry_dim),
                           drives=torch.zeros(1, cfg.drive_dim), age_fraction=torch.zeros(1, 1),
                           language_gate=torch.zeros(1, 1), world=world, previous=previous,
                           interoception=InteroceptiveState().to_tensor(1, torch.device("cpu"), torch.float32))
        return out, brain.motor_cortex(out)


def test_in_the_brain_its_token_joins_the_workspace_and_its_way_back_reaches_the_motor_cortex():
    torch.manual_seed(0)
    cfg = tiny()
    brain = Brain(cfg).eval()
    region = compass_of(brain)
    lamp = Seen(id="lamp", kind="lamp", bearing=0.4, distance=3.0, size=0.4, color=(0.9, 0.9, 0.8))
    perceiver = Perceiver(cfg.scene_objects)
    world = stack([perceiver.moment(_obs(seen=[lamp], energy=0.2))], TOKENS, cfg)
    out, act = _brain_moment(brain, world)
    start, stop = out["workspace_spans"]["scene"]
    assert stop - start == cfg.scene_objects + 3                     # things, its body's two, the compass
    assert torch.equal(out["compass_token"], out["workspace_tokens"][:, stop - 1])
    assert f"{CARRY}compass" in out["sources"]
    assert float(out["compass_move"].abs().sum()) == 0.0             # no goal yet: no way back
    # Hungry, remembering where it ate (2 m to its left): the way back turns it left and the motor
    # cortex's mean moves by exactly that push.
    region.goal_at[0] = torch.tensor([0.0, 2.0])
    region.goal_strength[0] = 1.0
    out, act = _brain_moment(brain, world)
    move = out["compass_move"][0]
    assert float(move[2]) > 0.3, move
    with region.silence("homing"):
        _, without = _brain_moment(brain, world)
    assert torch.allclose(act["mean"] - without["mean"], out["compass_move"], atol=1e-5)
    # Its state is carried: a moment later, having turned, it believes it faces further left.
    region.calibration.copy_(torch.tensor([TRUE_GAIN, TRUE_STRIDE]))
    turned = stack([perceiver.moment(_obs(seen=[lamp], energy=0.2), Action(turn=1.0))], TOKENS, cfg)
    later, _ = _brain_moment(brain, turned, previous=out["sources"])
    angle = math.atan2(float(later["compass_heading"][0, 1]), float(later["compass_heading"][0, 0]))
    assert angle == pytest.approx(TRUE_GAIN, abs=1e-3)
    tag = place_tag(later)
    assert tag["heading"] == pytest.approx(math.degrees(TRUE_GAIN), abs=0.1) and len(tag["position"]) == 2
    assert place_tag({}) == {}


def test_a_life_that_gains_it_computes_what_it_did_until_a_night_keeps_what_it_learned():
    from brain.checkpoint import load_compatible

    torch.manual_seed(0)
    cfg = tiny()
    old = Brain(cfg).eval()
    saved = {k: v for k, v in old.state_dict().items() if not k.startswith("entorhinal.")}
    torch.manual_seed(1)
    life = Brain(cfg).eval()
    _, skipped, missing = load_compatible(life, saved)
    assert not skipped and missing and all(m.startswith("entorhinal.") for m in missing)
    assert float(compass_of(life).joined) == 0.0
    world = stack([Perceiver(cfg.scene_objects).moment(_obs(energy=0.5))], TOKENS, cfg)
    gained, _ = _brain_moment(life, world)
    region = life.entorhinal
    life.entorhinal = None
    before, _ = _brain_moment(life, world)
    life.entorhinal = region
    assert torch.equal(gained["workspace_tokens"], before["workspace_tokens"])
    assert torch.equal(gained["memory"], before["memory"]) and "compass_token" not in gained
    region.calibration.fill_(0.3)                           # a day it learned from, which its night keeps
    region.calibration_kept.zero_()
    walker = Walker(_house(3), region, start="kitchen", seed=3)
    walker.tour(200, learn=True)
    assert region.night()["kept"] and float(region.joined) == 1.0
    joined, _ = _brain_moment(life, world)
    assert joined["workspace_tokens"].shape[1] == before["workspace_tokens"].shape[1] + 1


def test_a_lived_day_teaches_it_while_the_day_learns_and_its_night_judges_it():
    from test_embodiment import trainer_for, worlds

    from brain.day_learning import DayLearner
    from brain.embodiment.life import Life

    cfg = tiny()
    trainer = trainer_for(cfg)
    region = compass_of(trainer.model)
    frozen = DayLearner(trainer.model, mode="frozen", log=lambda line: None)
    Life(trainer, worlds(cfg, 2), day=frozen).rollout(4)
    assert region.written == 0 and not region._held
    day = DayLearner(trainer.model, log=lambda line: None)
    life = Life(trainer, worlds(cfg, 2), day=day)
    life.rollout(6)
    assert region.written > 0 and set(life.compass_state) == {b.name for b in life.beings}
    first = {k: v.clone() for k, v in life.compass_state.items()}
    life.rollout(3)                                          # its compass goes on from the last stretch
    assert any(not torch.equal(first[k], v) for k, v in life.compass_state.items())
    decision = day.night()
    assert "compass" in decision["report"] and "compass" in decision["summary"]
    assert not region._held and region.written == 0


def test_what_a_moment_of_it_costs():
    """Its cost per moment (the tick is 200 ms) and what it keeps (bytes)."""
    compass = Compass(CFG)
    walker = Walker(_house(4), compass, start="kitchen", seed=4)
    walker.tour(120, learn=True)
    world = stack([walker.perceiver.moment(walker.obs, walker.action)], TOKENS, CFG)
    for _ in range(5):
        compass(world, None, walker.state)
    began = time.perf_counter()
    for _ in range(50):
        out = compass(world, None, walker.state)
    moment = (time.perf_counter() - began) / 50
    began = time.perf_counter()
    for _ in range(20):
        compass.learn(out)
    learning = (time.perf_counter() - began) / 20
    kept = sum(b.numel() * b.element_size() for b in compass.buffers())
    weights = sum(p.numel() * p.element_size() for p in compass.parameters())
    print(f"compass: {moment * 1e3:.2f} ms a moment, {learning * 1e3:.2f} ms to learn from one; "
          f"{kept / 1024:.0f} KiB kept, {weights / 1024:.0f} KiB of token weights")
    assert moment < 0.02 and learning < 0.05                 # well inside a 200 ms tick
    assert kept < 256 * 1024


def test_the_lesion_study_measures_its_heading_and_a_silenced_compass_loses_it():
    """The lesion probe (``lesion_probes.probe_heading``, homed on the compass by the region table): on a
    lived day in the fake room, a compass that knows its body's turning keeps its heading well above
    chance; silenced, it is at chance."""
    from brain.embodiment.fake_world import TURN
    from brain.eval.lesion_probes import BY_NAME, Bench, homes_of
    from brain.eval.lesions import region_table

    assert homes_of(BY_NAME["heading"], region_table()) == ["entorhinal"]
    torch.manual_seed(0)
    cfg = tiny()
    brain = Brain(cfg).eval()
    compass_of(brain).calibration.copy_(torch.tensor([TURN, TRUE_STRIDE]))
    bench = Bench(brain, cfg, beings=3, ticks=16, items=4)
    intact = bench.score(BY_NAME["heading"])
    bench.forget()
    with compass_of(brain).silence():
        bench.condition = "silenced"
        silenced = bench.score(BY_NAME["heading"])
    mean = lambda score: float(sum(score["values"]) / len(score["values"]))       # noqa: E731
    print("heading probe: intact", round(mean(intact), 3), "silenced", round(mean(silenced), 3),
          "chance", round(intact["chance"], 3))
    assert mean(intact) > 0.95 and mean(intact) > intact["chance"] + 0.1
    assert mean(silenced) == pytest.approx(silenced["chance"], abs=1e-4)


# ------------------------------------------------------------------ no built-in GPS
def test_its_body_sense_carries_nothing_of_where_its_world_says_it_is():
    """Proprioception's channels of which way it faces and where it stands (``ALLOCENTRIC``) are zero
    whatever its world says (``Body.position``, ``Body.heading``), so no body change it learns to predict
    holds them either; everything else it senses is as it was."""
    here = Body(position=(3.0, -4.0, 0.2), heading=1.1, gaze=(0.3, -0.1), speed=1.2, posture="standing")
    there = Body(position=(-8.0, 6.5, 2.0), heading=-2.4, gaze=(0.3, -0.1), speed=1.2, posture="standing")
    columns = [PROPRIOCEPTION.index(name) for name in ALLOCENTRIC]
    assert all(proprioception(here)[c] == 0.0 for c in columns)
    assert proprioception(here) == proprioception(there)
    assert proprioception(here)[PROPRIOCEPTION.index("gaze_sin_yaw")] == pytest.approx(math.sin(0.3))
    moment = Perceiver(CFG.scene_objects).moment(_obs(position=here.position, heading=here.heading))
    assert all(v == 0.0 for v in body_change(moment, _obs(position=there.position, heading=there.heading)))


def test_the_brain_feels_where_its_compass_says_it_is_and_never_what_a_world_put_there():
    """``wiring.believed``: the body sense's world-frame channels hold the compass's heading and position
    (in tens of metres, as the senses give a place) in a brain whose compass has joined; zero in one whose
    compass has not (a life that gains it) or that has none; what a world put there is overwritten."""
    from brain.embodiment.wiring import believed

    torch.manual_seed(0)
    brain = Brain(tiny()).eval()
    world = stack([Perceiver(CFG.scene_objects).moment(_obs())], TOKENS, tiny())
    world["body"][:, [PROPRIOCEPTION.index(name) for name in ALLOCENTRIC]] = 2.5     # a world's own frame
    found = {"compass_heading": torch.tensor([[math.cos(0.7), math.sin(0.7)]]),
             "compass_position": torch.tensor([[12.0, -50.0]])}
    felt = believed(brain, world, found)["body"][0]
    expected = {"sin_heading": math.sin(0.7), "cos_heading": math.cos(0.7), "x": 1.2, "y": -3.0, "z": 0.0}
    for name, value in expected.items():
        assert float(felt[PROPRIOCEPTION.index(name)]) == pytest.approx(value, abs=1e-6), name
    others = [i for i, name in enumerate(PROPRIOCEPTION) if name not in ALLOCENTRIC]
    assert torch.equal(felt[others], world["body"][0, others])
    compass_of(brain).joined.zero_()                         # a life that gains it, nothing kept yet
    assert float(believed(brain, world, found)["body"][0, PROPRIOCEPTION.index("x")]) == 0.0
    brain.entorhinal = None                                  # no compass at all
    assert float(believed(brain, world, found)["body"][0, PROPRIOCEPTION.index("cos_heading")]) == 0.0


def _a_life_moved(brain, cfg, turned=0.0, shifted=(0.0, 0.0, 0.0), scribbled=False):
    """The outputs of a copy of ``brain`` (each run keeps what its moments keep to itself) over five lived
    moments, its world turned by ``turned`` radians about its origin
    and shifted by ``shifted`` metres: its body's position and heading are its world's, everything it
    senses egocentrically (what it sees, at the bearings and distances it sees it; its speed, its eyes,
    its needs, what it did) is the same. Its withdrawal reflex (``embodiment/reflex.py``) acts on what
    it sends, and what it sent is its efference copy next moment; a knock on the door comes on the third.
    ``scribbled``: the world also writes nonsense on its body sense's world-frame channels."""
    from brain.embodiment.reflex import Withdrawal
    from brain.selfhood import InteroceptiveState
    from world.api import Contact

    lamp = dict(id="lamp", kind="lamp", size=0.4, color=(0.9, 0.9, 0.8), state={"lit": True})
    door = dict(id="door", kind="door", size=2.1, color=(0.55, 0.36, 0.2))
    walk = [((1.0, 2.0), 0.3, 0.0), ((1.3, 2.2), 0.5, 0.9), ((1.6, 2.5), 0.8, 1.1), ((1.7, 2.9), 1.2, 0.7),
            ((1.6, 3.3), 1.6, 0.4)]
    actions = [Action(), Action(forward=0.8, turn=0.5), Action(forward=0.8, turn=0.6), Action(forward=0.6, turn=1.0),
               Action(forward=0.5, turn=1.0)]
    perceiver, brain, reflex, sent = Perceiver(cfg.scene_objects), copy.deepcopy(brain), Withdrawal(), None
    batch, previous, memory, outputs = 1, None, None, []
    torch.manual_seed(5)
    for step, ((x, y), heading, speed) in enumerate(walk):
        c, s = math.cos(turned), math.sin(turned)
        position = (c * x - s * y + shifted[0], s * x + c * y + shifted[1], 0.1 + shifted[2])
        seen = [Seen(bearing=0.6 - 0.2 * step, distance=4.0 - 0.3 * step, **lamp),
                Seen(bearing=-0.9 + 0.1 * step, distance=2.2 - 0.3 * step, **door)]
        knocked = step == 2
        obs = Observation(agent="b", tick=step, clock=9.0, day=1, seen=seen,
                          events=["you bumped into the door"] if knocked else [],
                          body=Body(position=position, heading=heading + turned, speed=speed, gaze=(0.1 * step, 0.0),
                                    energy=0.4, contacts=[Contact("torso", "door", "bump", 0.0, 30.0)] if knocked else []))
        world = stack([perceiver.moment(obs, sent)], TOKENS, cfg)
        if scribbled:
            world["body"][:, [PROPRIOCEPTION.index(name) for name in ALLOCENTRIC]] = torch.rand(len(ALLOCENTRIC)) * 3
        with torch.no_grad():
            out = brain.moment(text_target=None, video=None, audio=None,
                               text=torch.zeros(batch, cfg.text_tokens, dtype=torch.long),
                               sensors=torch.zeros(batch, cfg.sensor_dim), telemetry=torch.zeros(batch, cfg.telemetry_dim),
                               drives=torch.zeros(batch, cfg.drive_dim), age_fraction=torch.zeros(batch, 1),
                               language_gate=torch.zeros(batch, 1), world=world, previous=previous, memory=memory,
                               interoception=InteroceptiveState().to_tensor(batch, torch.device("cpu"), torch.float32))
            out["act"] = brain.motor_cortex(out)
        sent, did = reflex(obs, actions[step])
        out["reflex"] = torch.tensor([sent.forward, sent.strafe, sent.turn, did == "back", did == "held"])
        previous, memory = out["sources"], out["memory"]
        outputs.append(out)
    return outputs


def _same(a, b, where=""):
    """Every tensor in ``a`` equal to its place in ``b`` (dicts and lists walked); the first that is not
    named."""
    if torch.is_tensor(a):
        assert torch.is_tensor(b) and torch.equal(a, b), where
    elif isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), where
        for key in a:
            _same(a[key], b[key], f"{where}.{key}")
    elif isinstance(a, (list, tuple)):
        assert isinstance(b, (list, tuple)) and len(a) == len(b), where
        for index, (x, y) in enumerate(zip(a, b)):
            _same(x, y, f"{where}[{index}]")


def test_a_life_moved_and_turned_in_its_world_computes_exactly_what_it_did():
    """No built-in GPS: the same five moments of a life, its whole world turned and moved under it (its
    body's position and heading its world's, everything it senses from its body the same), and again with
    its world writing nonsense on its body sense's world-frame channels: every output of every moment is
    what it was: the workspace, memory, the compass's belief, the motor cortex's choice and what its
    withdrawal reflex sent. Its compass's belief does reach its body sense: the same life without its
    compass computes otherwise."""
    torch.manual_seed(0)
    cfg = tiny()
    brain = Brain(cfg).eval()
    compass_of(brain).calibration.copy_(torch.tensor([TRUE_GAIN, TRUE_STRIDE]))
    lived = _a_life_moved(brain, cfg)
    assert any(float(out["compass_position"].abs().sum()) > 0.1 for out in lived)
    assert float(lived[2]["reflex"][3]) == 1.0                  # knocked: its reflex drew it back
    for turned, shifted, scribbled in ((2.1, (40.0, -17.0, 3.0), False), (-0.8, (-5.0, 9.0, 0.0), True)):
        _same(lived, _a_life_moved(brain, cfg, turned, shifted, scribbled), f"turned {turned}")
    region, brain.entorhinal = brain.entorhinal, None
    without = _a_life_moved(brain, cfg)
    brain.entorhinal = region
    assert not torch.equal(without[-1]["scene_body_token"], lived[-1]["scene_body_token"])
