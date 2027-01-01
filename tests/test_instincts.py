"""Instincts from birth (``brain/regions/instincts.py``): the brainstem's innate circuits act on a newborn's
body as biases, read only what it perceives, fade with age, are tuned by day and kept or let go at
night; and switching each one off changes what a newborn does in the reference world."""

from __future__ import annotations

import dataclasses
import math
import random
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_embodiment import tiny  # noqa: E402

from brain.brain import Brain  # noqa: E402
from brain.config import Config, apply_overrides  # noqa: E402
from brain.data.tokenizer import build_tokenizer  # noqa: E402
from brain.embodiment.life import action_of, withdrawal_strength  # noqa: E402
from brain.embodiment.reflex import Withdrawal  # noqa: E402
from brain.embodiment.senses import FEATURES, Perceiver, stack  # noqa: E402
from brain.regions.instincts import KINDS, Instincts, instincts_of, parse  # noqa: E402
from brain.sensitive_periods import INSTINCTS  # noqa: E402
from world.api import Action, Body, Heard, Observation, Seen, Sound  # noqa: E402

TOKENS = build_tokenizer("byte")
CFG = Config()
TURN, LOOK, FORWARD = 2, 3, 0


def _obs(tick=0, seen=(), heard=(), sounds=(), **body):
    return Observation(agent="b", tick=tick, clock=9.0, day=1, seen=list(seen), heard=list(heard),
                       sounds=list(sounds), body=Body(**body))


def _world(*observations, perceiver=None):
    """The ``world`` tensors of the last of ``observations``, perceived in turn (so onsets and motion
    are as a life would perceive them)."""
    perceiver = perceiver or Perceiver(CFG.scene_objects)
    moment = None
    for obs in observations:
        moment = perceiver.moment(obs)
    return stack([moment], TOKENS, CFG)


def _push(world, *off, age=0.0):
    circuits = Instincts(CFG)
    with circuits.silence(*off):
        return circuits(world, torch.full((1, 1), age / CFG.years))


APPLE = dict(id="a1", kind="apple", distance=1.5, size=0.08, color=(0.8, 0.1, 0.1))
FIRE = dict(id="h1", kind="fire", distance=2.5, size=1.0, color=(0.45, 0.42, 0.4), state={"lit": True})


# ------------------------------------------------------------------ born with them
def test_a_body_is_born_with_them_by_default_and_can_be_born_without_any():
    assert Config().instincts == "all" and parse("all") == KINDS == parse("on")
    assert parse("off") == () and parse("startle, orienting") == ("orienting", "startle")
    with pytest.raises(ValueError, match="rooting"):
        parse("rooting")
    born = apply_overrides(Config(), ["instincts=orienting,startle"])
    assert parse(born.instincts) == ("orienting", "startle")
    body = Brain(tiny())
    assert isinstance(instincts_of(body), Instincts) and instincts_of(body).born == KINDS
    assert not list(instincts_of(body).parameters())           # no weights: nothing drawn, nothing trained
    assert instincts_of(body.to(torch.bfloat16)).gain.dtype == torch.float32    # its gains keep their steps
    assert instincts_of(Brain(tiny(instincts="off"))) is None
    assert instincts_of(Brain(tiny("text"))) is None            # no body, no instincts
    some = Brain(tiny(instincts="seeking"))
    assert instincts_of(some).strengths(0.0) == {"withdrawal": 0.0, "orienting": 0.0, "startle": 0.0,
                                                 "seeking": 1.0}
    assert withdrawal_strength(some, 0.0) == 0.0 and withdrawal_strength(body, 0.0) == 1.0


def test_they_fade_with_age_as_the_cortex_takes_over_and_the_withdrawal_and_startle_remain():
    circuits = Instincts(CFG)
    for kind in KINDS:
        assert circuits.strength(kind, 0.0) == 1.0
        assert circuits.strength(kind, 1.0) < circuits.strength(kind, 0.3) <= 1.0
        assert circuits.fade(kind, 40.0) == pytest.approx(INSTINCTS[kind].floor, abs=1e-3)
    assert circuits.strength("orienting", 1.0) < circuits.strength("withdrawal", 1.0)
    assert INSTINCTS["withdrawal"].floor > INSTINCTS["seeking"].floor
    assert INSTINCTS["startle"].floor > INSTINCTS["orienting"].floor
    voice = _world(_obs(heard=[Heard(speaker="ada", text="hi", bearing=1.0, distance=2.0)]))
    young, old = _push(voice)["instinct_move"][0, TURN], _push(voice, age=3.0)["instinct_move"][0, TURN]
    assert young > 0 and 0 < old < 0.3 * young


# ------------------------------------------------------------------ the circuits
def test_orienting_turns_eyes_and_body_towards_a_voice_a_face_and_a_sudden_sound():
    for bearing in (1.2, -1.2, 2.8):
        voice = _push(_world(_obs(heard=[Heard(speaker="ada", text="hi", bearing=bearing, distance=2.0)])))
        move = voice["instinct_move"][0]
        assert math.copysign(1.0, float(move[TURN])) == math.copysign(1.0, bearing)
        assert math.copysign(1.0, float(move[LOOK])) == math.copysign(1.0, bearing)
        assert float(_push(_world(_obs(heard=[Heard(speaker="ada", text="hi", bearing=bearing)])),
                           "orienting")["instinct_move"].abs().sum()) == 0.0
    person = Seen(id="p1", kind="person", bearing=0.6, distance=2.0, size=1.7, state={"facing": 0.1})
    away = dataclasses.replace(person, state={"facing": 3.0})
    toward = _push(_world(_obs(seen=[person])))
    assert float(toward["instinct_move"][0, TURN]) > 0.0 and float(toward["instinct_aim"][0, 2]) > 0.0
    assert float(_push(_world(_obs(seen=[away])))["instinct_aim"][0, 2]) == 0.0
    bang = Sound("crash", bearing=-0.8, distance=2.0, loudness=0.5)
    perceiver = Perceiver(CFG.scene_objects)
    first = _push(_world(_obs(0, sounds=[bang]), perceiver=perceiver))
    assert float(first["instinct_move"][0, TURN]) < 0.0
    again = _world(_obs(1, sounds=[bang]), perceiver=perceiver)            # it goes on: no longer sudden
    assert float(again["features"][0, 0, FEATURES.index("new")]) == 0.0
    assert float(_push(again)["instinct_move"][0, TURN]) == 0.0


def test_startle_flinches_from_a_sudden_loud_sound_or_a_looming_thing_and_not_from_footsteps():
    crash = Sound("crash", bearing=0.3, distance=1.0, loudness=1.5)
    out = _push(_world(_obs(0, sounds=[crash])))
    assert float(out["startle"][0]) == pytest.approx(1.0) and float(out["instinct_parts"][0, 2, FORWARD]) < -1.0
    assert float(_push(_world(_obs(0, sounds=[crash])), "startle")["startle"][0]) == 0.0
    steps = Sound("footsteps", bearing=0.3, distance=1.0, loudness=0.25)
    assert float(_push(_world(_obs(0, sounds=[steps])))["startle"][0]) == 0.0
    perceiver = Perceiver(CFG.scene_objects)
    ball = Seen(id="ball", kind="ball", bearing=0.1, distance=2.0, size=0.22, color=(0.9, 0.7, 0.1))
    _world(_obs(0, seen=[ball]), perceiver=perceiver)
    coming = _push(_world(_obs(1, seen=[dataclasses.replace(ball, distance=0.9)]), perceiver=perceiver))
    assert float(coming["startle"][0]) > 0.5


def test_seeking_leans_a_hungry_body_to_food_and_a_cold_one_to_a_fire_it_sees():
    apple = Seen(bearing=0.5, **APPLE)
    hungry, sated = _push(_world(_obs(seen=[apple], energy=0.2))), _push(_world(_obs(seen=[apple], energy=1.0)))
    assert float(hungry["instinct_aim"][0, 2]) > 1.0 and float(sated["instinct_aim"][0, 2]) == 0.0
    assert float(hungry["instinct_parts"][0, 3, TURN]) > 0 and float(hungry["instinct_parts"][0, 3, FORWARD]) > 0
    assert float(sated["instinct_parts"][0, 3].abs().sum()) == 0.0
    fire = Seen(bearing=-0.4, **FIRE)
    cold, warm = _push(_world(_obs(seen=[fire], warmth=0.1))), _push(_world(_obs(seen=[fire], warmth=0.5)))
    assert float(cold["instinct_parts"][0, 3, TURN]) < 0 and float(cold["instinct_aim"][0, 2]) > 1.0
    assert float(warm["instinct_parts"][0, 3].abs().sum()) == 0.0
    unlit = Seen(bearing=-0.4, **{**FIRE, "state": {"lit": False}})
    assert float(_push(_world(_obs(seen=[unlit], warmth=0.1)))["instinct_aim"][0, 2]) == 0.0


def test_nothing_they_do_reads_a_word():
    scene = _obs(seen=[Seen(bearing=0.5, **APPLE), Seen(bearing=-0.4, **FIRE)],
                 heard=[Heard(speaker="ada", text="an apple", bearing=1.0)], energy=0.2, warmth=0.1)
    renamed = dataclasses.replace(scene, seen=[dataclasses.replace(s, kind="zq" + s.kind) for s in scene.seen],
                                  heard=[Heard(speaker="xo", text="blorp vim", bearing=1.0)])
    one, other = _push(_world(scene)), _push(_world(renamed))
    for key in ("instinct_move", "instinct_aim", "startle"):
        assert torch.equal(one[key], other[key]), key
    world = _world(scene)
    scrambled = dict(world, words=torch.randint(0, 200, world["words"].shape),
                     names=torch.randint(0, 200, world["names"].shape))
    assert torch.equal(_push(scrambled)["instinct_move"], one["instinct_move"])


# ------------------------------------------------------------------ in the brain
def _moment(brain, world, off=()):
    """``brain``'s moment on ``world`` (no words, no sight), with ``off`` silenced: its outputs and the
    motor cortex's distribution."""
    batch = world["features"].shape[0]
    cfg = brain.cfg
    inputs = dict(video=None, audio=None, text=torch.zeros(batch, cfg.text_tokens, dtype=torch.long),
                  sensors=torch.zeros(batch, cfg.sensor_dim), telemetry=torch.zeros(batch, cfg.telemetry_dim),
                  drives=torch.zeros(batch, cfg.drive_dim), age_fraction=torch.zeros(batch, 1),
                  language_gate=torch.zeros(batch, 1), interoception=None, world=world)
    from brain.selfhood import InteroceptiveState

    inputs["interoception"] = InteroceptiveState().to_tensor(batch, torch.device("cpu"), torch.float32)
    with torch.no_grad(), instincts_of(brain).silence(*off):
        out = brain.encode(**inputs)
        return out, brain.motor_cortex(out)


def test_in_a_newborn_brain_they_are_biases_on_the_motor_cortex_and_a_startle_arouses():
    torch.manual_seed(0)
    cfg = tiny()
    brain = Brain(cfg).eval()
    tokens = build_tokenizer("byte")
    perceiver = Perceiver(cfg.scene_objects)
    scene = _obs(seen=[Seen(bearing=0.5, **APPLE)], heard=[Heard(speaker="ada", text="hi", bearing=1.0)],
                 sounds=[Sound("crash", bearing=0.2, distance=1.0, loudness=1.5)], energy=0.2)
    world = stack([perceiver.moment(scene)], tokens, cfg)
    out, act = _moment(brain, world)
    for kind in ("orienting", "startle", "seeking"):
        _, without = _moment(brain, world, (kind,))
        assert not torch.allclose(act["mean"], without["mean"]), kind
    quiet, own = _moment(brain, world, KINDS)
    assert torch.allclose(act["mean"] - own["mean"], out["instinct_move"].float(), atol=1e-5)
    keep = (own["target_logits"] > -1e3) & (act["target_logits"] > -1e3)
    assert torch.allclose((act["target_logits"] - own["target_logits"])[keep], out["instinct_aim"][keep], atol=1e-4)
    # A startle's arousal, as signals: noradrenaline and the amygdala's salience rise.
    assert float(out["startle"][0]) > 0.9
    assert float(out["noradrenaline"][0]) > float(quiet["noradrenaline"][0])
    assert float(out["fast_salience"][0]) > float(quiet["fast_salience"][0])
    # Biases, not overrides: a learned policy that wants the other way outvotes them.
    with torch.no_grad():
        brain.motor_cortex.locomotion.weight.zero_()
        brain.motor_cortex.locomotion.bias.copy_(-10.0 * torch.sign(out["instinct_move"][0]))
    _, learned = _moment(brain, world)
    pushed = out["instinct_move"][0].abs() > 1e-3
    assert (torch.sign(learned["mean"][0][pushed]) == -torch.sign(out["instinct_move"][0][pushed])).all()


def test_the_reflex_acts_at_its_strength_and_not_at_all_when_switched_off():
    def bumped(strength):
        reflex, go = Withdrawal(), Action(forward=1.0)
        reflex(_obs(0), go, strength)
        knock = Observation(agent="b", tick=1, clock=9.0, day=1, events=["you bumped into the wall"], body=Body())
        return reflex(knock, go, strength)
    full, half, off = bumped(1.0), bumped(0.5), bumped(0.0)
    assert full[1] == half[1] == "back" and off == (Action(forward=1.0), "")
    assert full[0].forward < 0 < half[0].forward < 1.0


# ------------------------------------------------------------------ tuned by day, kept or let go at night
def test_the_day_tunes_their_gains_and_the_night_keeps_what_held_and_lets_go_what_did_not():
    def day(circuits, sign_held, plasticity=1.0):
        parts = torch.zeros(1, len(KINDS), 5)
        parts[0, 1, TURN] = 1.0                                      # orienting pushed it to the left
        rng = random.Random(0)
        for moment in range(400):
            went = rng.choice((-1.0, 1.0))                           # it went that way, or the other
            held = (moment + 1) % 4 == 0
            reward = 0.5 * went * (sign_held if held else 1.0)       # following it paid by day
            circuits.tune(parts, torch.tensor([[0.0, 0.0, went, 0.0, 0.0]]), [reward], 0.0,
                          plasticity=plasticity)
        return circuits

    kept = day(Instincts(CFG), 1.0)
    assert float(kept.trace[1]) > 0.1 and float(kept.trace[0]) == float(kept.trace[2]) == 0.0
    assert kept.strength("orienting", 0.0) > 1.1                     # at once, by day
    decision = kept.night()
    assert decision["report"]["orienting"]["kept"] and float(kept.gain[1]) > 1.1
    assert float(kept.trace.abs().sum()) == 0.0 and "orienting kept" in decision["summary"]
    let_go = day(Instincts(CFG), -1.0)                               # the held-out moments say otherwise
    assert not let_go.night()["report"]["orienting"]["kept"] and float(let_go.gain[1]) == 1.0
    assert float(day(Instincts(CFG), 1.0, plasticity=0.0).trace.abs().sum()) == 0.0


def test_a_lived_day_tunes_them_while_the_day_learns_and_its_night_judges_them():
    from test_embodiment import trainer_for, worlds

    from brain.day_learning import DayLearner
    from brain.embodiment.life import Life

    cfg = tiny()
    trainer = trainer_for(cfg)
    circuits = instincts_of(trainer.model)
    frozen = DayLearner(trainer.model, mode="frozen", log=lambda line: None)
    Life(trainer, worlds(cfg, 2), day=frozen).rollout(4)
    assert circuits.written == 0                                     # frozen: nothing tuned
    day = DayLearner(trainer.model, log=lambda line: None)
    Life(trainer, worlds(cfg, 2), day=day).rollout(6)
    assert circuits.written > 0
    decision = day.night()
    assert set(decision["report"]["instincts"]) == set(KINDS)
    assert float(circuits.trace.abs().sum()) == 0.0
    assert "instincts.gain" in {k.split("brainstem.", 1)[-1] for k in trainer.model.state_dict()}


# ------------------------------------------------------------------ lesions in the reference world
def _newborn(world, name, ticks, off=(), on_tick=None, seed=0):
    """A newborn in ``world``: an untrained motor cortex's random choice (the spread a newborn's policy
    has, ``MotorCortex.log_std``) with its instincts' pushes added, the reflex at its strength."""
    generator = torch.Generator().manual_seed(seed)
    circuits, perceiver, reflex = Instincts(CFG), Perceiver(CFG.scene_objects), Withdrawal()
    circuits.silenced = set(off)
    obs, sent_all = world.observe(name), []
    for tick in range(ticks):
        if on_tick is not None:
            on_tick(tick)
        out = circuits(stack([perceiver.moment(obs)], TOKENS, CFG), torch.zeros(1, 1))
        raw = 0.6 * torch.randn(5, generator=generator) + out["instinct_move"][0]
        sent, _ = reflex(obs, action_of(raw, 0, None, None), circuits.strength("withdrawal", 0.0),
                         carried=perceiver.carried)
        obs = world.act(name, sent)
        sent_all.append((sent, obs))
    return sent_all


def _knocks(off):
    from world.world import World

    world = World(seed=1, start="09:00", eyes=False)
    world.join("b")
    return sum(sum(e.startswith("you bumped") for e in obs.events) for _, obs in _newborn(world, "b", 600, off))


def _facing_a_voice(off):
    from world.world import World

    world = World(seed=2, start="10:00", eyes=False)
    world.join("b")
    world.join("ada")
    rng, facing = random.Random(5), []

    def talk(tick):
        me = world.agent("b")
        if tick % 40 == 0:                                  # someone comes, from anywhere, and talks to it
            angle = rng.uniform(-math.pi, math.pi)
            world.place_agent("ada", me.x + 1.8 * math.cos(angle), me.y + 1.8 * math.sin(angle))
            ada = world.agent("ada")
            ada.heading = math.atan2(me.y - ada.y, me.x - ada.x)
        world.act("ada", Action(say="ah" if tick % 5 == 0 else None))
        ada = world.agent("ada")
        looking = me.heading + me.gaze_yaw                  # where its eyes are turned
        facing.append(math.cos(math.atan2(ada.y - me.y, ada.x - me.x) - looking) > 0.7)

    _newborn(world, "b", 600, off, on_tick=talk)
    return sum(facing) / len(facing)


def _flinch(off):
    from world.world import World

    world = World(seed=1, start="09:00", eyes=False)
    world.join("b")

    def bang(tick):
        if tick % 20 == 10:                                 # a crash beside it, heard when the tick is lived
            me = world.agent("b")
            world.noise("crash", me.x, me.y, 1.5)

    lived = _newborn(world, "b", 400, off, on_tick=bang)
    after = [sent.forward for tick, (sent, _) in enumerate(lived) if tick % 20 == 11]
    return sum(after) / len(after)


def _distance_to_food(off):
    from brain.embodiment.reference import Feeding

    kitchen = Feeding(seed=4, episode=50, energy=0.3, metabolism=0.0)
    kitchen.join("b")
    ends = []

    def measure(tick):
        if tick % 50 == 49:
            me, (fx, fy) = kitchen.world.agent("b"), kitchen.food()
            ends.append(math.hypot(me.x - fx, me.y - fy))

    _newborn(kitchen, "b", 600, off, on_tick=measure)
    return sum(e < 1.0 for e in ends) / len(ends)


def test_switching_each_instinct_off_changes_what_a_newborn_does_in_the_reference_world():
    """The lesion check: in the reference house, a newborn with all its instincts against the same
    newborn with one switched off. Without withdrawal it is knocked far more often; without orienting
    it faces someone talking to it less; without startle it does not flinch back from a crash; without
    seeking a hungry newborn gets near the food it sees far less often. And switching off the others
    leaves each of these near what it was."""
    measures = {"withdrawal": (_knocks, -1), "orienting": (_facing_a_voice, 1),
                "startle": (_flinch, -1), "seeking": (_distance_to_food, 1)}
    found = {}
    for kind, (measure, better) in measures.items():
        intact, lesioned = measure(()), measure((kind,))
        found[kind] = (intact, lesioned)
        other = next(k for k in KINDS if k != kind and k != "withdrawal") if kind != "withdrawal" else "orienting"
        control = measure((other,))
        assert better * (intact - lesioned) > 0, (kind, intact, lesioned)
        assert abs(control - intact) < 0.5 * abs(lesioned - intact), (kind, intact, lesioned, other, control)
    assert found["withdrawal"][1] > 2 * found["withdrawal"][0]
    assert found["orienting"][0] > 1.4 * found["orienting"][1]
    assert found["startle"][0] < -0.15 and abs(found["startle"][1]) < 0.1
    assert found["seeking"][0] > found["seeking"][1] + 0.3


def _near_the_fire(off):
    from world.world import World

    world = World(seed=6, start="21:00", eyes=False)
    world.join("b")
    world.set_fire(True)
    rng, ends = random.Random(3), []
    hx, hy = world.furniture["hearth"].center

    def tick(number):
        me = world.agent("b")
        if number % 50 == 0:                                # across the room from the lit hearth, roughly facing it
            world.place_agent("b", hx + rng.uniform(2.4, 3.6), hy + rng.uniform(-1.2, 1.2))
            me.heading = math.atan2(hy - me.y, hx - me.x) + rng.uniform(-0.8, 0.8)
        me.needs.warmth = 0.15                              # and cold
        if number % 50 == 49:
            ends.append(math.hypot(me.x - hx, me.y - hy))

    _newborn(world, "b", 600, off, on_tick=tick)
    return sum(e < 2.0 for e in ends) / len(ends)


def test_a_cold_newborn_gets_near_a_fire_it_sees_more_often_with_its_seeking():
    intact, lesioned = _near_the_fire(()), _near_the_fire(("seeking",))
    assert intact > lesioned + 0.2, (intact, lesioned)



# ------------------------------------------------------------------ asleep, they rest
def test_asleep_they_rest_and_only_a_sound_loud_enough_to_wake_it_startles_it():
    hungry_cold = dict(energy=0.2, warmth=0.1)
    scene = dict(seen=[Seen(bearing=0.5, **APPLE), Seen(bearing=-0.4, **FIRE),
                       Seen(id="p1", kind="person", bearing=0.6, distance=2.0, size=1.7, state={"facing": 0.1})],
                 heard=[Heard(speaker="ada", text="hi", bearing=1.0)])
    awake, asleep = _push(_world(_obs(**scene, **hungry_cold))), _push(_world(_obs(**scene, asleep=True,
                                                                                   posture="lying", **hungry_cold)))
    assert float(awake["instinct_parts"][0, 1].abs().sum()) > 0 and float(awake["instinct_parts"][0, 3].abs().sum()) > 0
    assert float(asleep["instinct_move"].abs().sum()) == 0.0 and float(asleep["instinct_aim"].abs().sum()) == 0.0
    door = Sound("door", bearing=0.3, distance=1.0, loudness=0.4)             # startles it awake, not asleep
    crash = Sound("crash", bearing=0.3, distance=0.5, loudness=1.5)           # as loud as wakes a sleeper
    assert float(_push(_world(_obs(sounds=[door])))["startle"][0]) > 0.0
    assert float(_push(_world(_obs(sounds=[door], asleep=True, posture="lying")))["startle"][0]) == 0.0
    assert float(_push(_world(_obs(sounds=[crash], asleep=True, posture="lying")))["startle"][0]) > 0.5


def test_its_own_walk_and_a_move_its_world_made_are_not_a_thing_coming_at_it():
    table = Seen(id="t1", kind="table", bearing=0.0, distance=1.2, size=1.0, color=(0.6, 0.4, 0.2))
    perceiver = Perceiver(CFG.scene_objects)
    _world(_obs(0, seen=[table], position=(0.0, 0.0, 0.0)), perceiver=perceiver)
    walked = _world(_obs(1, seen=[dataclasses.replace(table, distance=0.92)], position=(0.28, 0.0, 0.0),
                         speed=1.4), perceiver=perceiver)
    assert float(_push(walked)["startle"][0]) == 0.0                         # it walked up to it
    perceiver = Perceiver(CFG.scene_objects)
    _world(_obs(0, seen=[table], position=(0.0, 0.0, 0.0)), perceiver=perceiver)
    moved = _world(_obs(1, seen=[dataclasses.replace(table, distance=0.6)], position=(4.0, 2.0, 0.0)),
                   perceiver=perceiver)
    assert float(moved["features"][0, 0, FEATURES.index("new")]) == 1.0     # a new place: new to it
    assert float(_push(moved)["startle"][0]) == 0.0
    coming = _world(_obs(2, seen=[dataclasses.replace(table, distance=0.3)], position=(4.0, 2.0, 0.0)),
                    perceiver=perceiver)
    assert float(_push(coming)["startle"][0]) > 0.5                          # it came at it, still as it stood


def test_put_to_bed_at_night_in_the_reference_house_a_newborn_sleeps_and_its_instincts_let_it():
    """As ``tests/test_life_in_godot.py`` puts its life to bed: a newborn that lived a little in the
    kitchen, put in the bedroom at one in the morning, lives two moments of its own, then goes to bed
    by the night's routine (``night.Bedtime``) and falls asleep within 300 ticks. Asleep, its instincts
    are quiet and it sleeps on through the quiet house; a crash beside it wakes it, and startles it."""
    from brain.embodiment.night import Bedtime
    from world.world import World

    world = World(seed=3, start="00:55", eyes=False)
    world.join("b")
    world.place_agent("b", 7.8, 5.5, 0.0)
    world.agent("b").needs.rest = 0.8
    circuits, perceiver, reflex = Instincts(CFG), Perceiver(CFG.scene_objects), Withdrawal()
    generator = torch.Generator().manual_seed(0)

    def own(obs):
        """The newborn's own moment: its random choice with its instincts' pushes, the reflex on it."""
        out = circuits(stack([perceiver.moment(obs)], TOKENS, CFG), torch.zeros(1, 1))
        raw = 0.6 * torch.randn(5, generator=generator) + out["instinct_move"][0]
        sent, _ = reflex(obs, action_of(raw, 0, None, None), circuits.strength("withdrawal", 0.0),
                         carried=perceiver.carried)
        return world.act("b", sent), out

    obs = world.observe("b")
    for _ in range(20):                                       # a little of its day, in the kitchen
        obs, _ = own(obs)
    world.place_agent("b", 3.4, 6.2, math.pi)                 # the bedroom, at one in the morning
    obs = world.act("b", Action(verb="wake"))
    for _ in range(2):
        obs, out = own(obs)
        assert float(out["startle"][0]) == 0.0                # the move was its world's, not a thing's
    bedtime = Bedtime()
    for _ in range(300):
        obs = world.act("b", bedtime.action(obs))
        if obs.body.asleep:
            break
    assert obs.body.asleep and obs.body.posture == "lying", (obs.body, obs.events)
    for _ in range(50):                                       # asleep: its instincts rest, it sleeps on
        obs, out = own(obs)
        assert float(out["instinct_move"].abs().sum()) == 0.0
        assert obs.body.asleep, obs.events
    me = world.agent("b")
    world.noise("crash", me.x, me.y, 1.5)
    obs, _ = own(obs)
    assert not obs.body.asleep and any(e.startswith("you woke up") for e in obs.events), obs.events
    obs, out = own(obs)
    assert float(out["startle"][0]) > 0.5
