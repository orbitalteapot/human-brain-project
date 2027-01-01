"""A body in a world: senses, a motor cortex, living and learning, the night, the measures.

Built against a FAKE world (``brain/embodiment/fake_world.py``, implementing
``world.api.WorldClient``), never the real one. These hold:

* an embodied brain (scene + text, with and without vision) has no dead parameter;
* a hungry body learns to walk to food and eat it, on a CPU, beating a random policy;
* the mirror mark test's scorer passes a synthetic oracle and fails random and
  always-touch policies; the other three measures run and say what is held out;
* a night in the world: to bed, asleep, the night's phases, awake;
* checkpoints round-trip; a brain without a body is made and loads exactly as before.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
import os
import random
import numpy as np
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader

from brain import modalities
from brain.brain import Brain
from brain.checkpoint import load_compatible
from brain.config import Config
from brain.curriculum import Curriculum
from brain.data import (LivedReadingDataset, MediaWindowDataset, SpeechCorpusDataset,
                        TextCorpusDataset)
from brain.embodiment.fake_world import ASSUMPTIONS, FakeWorld
from brain.embodiment.life import Actor, Being, Life, Recorder, decide, live_tick, random_action, target_kind
from brain.embodiment.senses import Perceiver, stack
from brain.selfhood.interoception import CHANNELS, InteroceptiveEncoder, InteroceptiveState
from brain.training import LifespanTrainer
from world.api import Action, Observation

EMBODIED = ("text,scene", "text,hearing,vision,scene")


def tiny(made: str = "text,scene", **changes) -> Config:
    cfg = dataclasses.replace(
        Config(), modalities=made,
        model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3, image_size=32, patch_size=8,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", sequence_length=3, scene_objects=8,
        negative_queue_size=64, warmup_steps=2, lifetime_experience_hours=1.0,
    )
    return dataclasses.replace(cfg, **changes)


def trainer_for(cfg: Config, total_steps: int = 500) -> LifespanTrainer:
    torch.manual_seed(0)
    return LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=total_steps,
                           curriculum=Curriculum(cfg))


def worlds(cfg: Config, count: int = 2, **options):
    return [FakeWorld(seed=i, render="vision" in cfg.modalities, **options) for i in range(count)]


# ------------------------------------------------------------------ made
def test_the_scene_modality_gives_a_body_and_only_it_does():
    bare = Brain(tiny("text"))
    assert not hasattr(bare, "motor_cortex") and not hasattr(bare, "scene_cortex")
    assert not hasattr(bare.cerebellum, "efference")
    body = Brain(tiny("text,scene"))
    assert body.motor_cortex is not None and body.scene_cortex is not None
    assert body.cerebellum.efference is not None
    assert modalities.embodied(tiny("text,scene")) and not modalities.embodied(Config())
    assert Config().modalities == ("text", "hearing", "vision")      # never the default
    assert tiny("scene,text").modalities == ("text", "scene")
    with pytest.raises(ValueError):
        tiny("scene")                                                 # text is never optional
    # The connectome can grow pathways into and out of the body.
    assert "motor" in body.connectome.targets and {"scene", "body"} <= set(body.connectome.sources)
    assert "motor" not in bare.connectome.targets


def test_seen_and_heard_words_share_the_lexicon():
    """'cup' seen is read through the same lexicon rows as 'cup' heard."""
    from brain.embodiment.scene import pool_words

    cfg = tiny("text,scene")
    brain = Brain(cfg)
    world = FakeWorld(seed=1, person=False)
    being = Being("kit", world)
    being.join()
    cup = world.things["cup-1"]
    me = world.body_of("kit")
    cup.x, cup.z = me.x, me.z + 1.0                                   # right in front of it
    being.observation = world.observe("kit")
    moment = Perceiver(cfg.scene_objects).moment(being.observation)
    from brain.data.tokenizer import tokenizer_for

    tokenizer = tokenizer_for(cfg)
    inputs = stack([moment], tokenizer, cfg)
    index = [t.kind for t in moment.tokens].index("cup")
    heard = tokenizer.encode("cup", max_tokens=cfg.scene_word_tokens)
    assert torch.equal(inputs["words"][0, index], heard)              # the same token ids
    lexicon = brain.language_cortex.embedding
    pooled = pool_words(lexicon, inputs["words"][0, index].unsqueeze(0), lexicon.padding_idx or 0)
    rows = lexicon.weight[heard[heard.ne(tokenizer.pad_id)]]
    assert torch.allclose(pooled[0], rows.mean(0))
    scene = brain.scene_cortex({k: v for k, v in inputs.items()}, lexicon)
    # (a layer norm's outputs sum to a constant: weigh them, or the gradient is zero)
    torch.manual_seed(1)
    (scene["tokens"][0, index] * torch.randn(cfg.model_dim)).sum().backward()
    grad = lexicon.weight.grad
    assert all(float(grad[i].abs().sum()) > 0 for i in heard[heard.ne(tokenizer.pad_id)].tolist())


def test_the_body_is_felt_and_new_channels_start_with_no_effect():
    assert CHANNELS[-5:] == ("energy", "rest", "warmth", "pain", "health")
    brain = Brain(tiny("text")).eval()
    calm = InteroceptiveState(confidence=0.7).to_tensor(1)
    starving = InteroceptiveState(confidence=0.7, energy=0.0, rest=0.1, warmth=0.1, pain=0.9,
                                  health=0.2).to_tensor(1)
    with torch.no_grad():
        assert torch.equal(brain.self_system.tokens(calm), brain.self_system.tokens(starving))
    state = InteroceptiveState(energy=0.2, pain=0.5, warmth=0.2)
    assert "hungry" in state.describe() and "in pain" in state.describe()
    assert "cold" in state.describe()


def test_a_brain_with_a_body_feels_it_from_the_start(monkeypatch):
    """Its body's channels were appended to the felt state with columns of zero in the thalamic
    relay and the insula's tokens, and stayed near zero through a whole life of the lesion study
    (column norms 0.13 to 0.37 where valence's were 1.0 to 1.2): nothing it perceived or read out
    carried its body (docs/lesions.md, round seven). A brain made with a body draws them as the
    columns beside them were, on a generator of its own: every other weight is what it was."""
    from brain.embodiment import wiring
    from brain.embodiment.senses import INTEROCEPTION
    from brain.selfhood.interoception import CHANNEL_INDEX

    cfg = tiny("text,scene")
    torch.manual_seed(0)
    felt = Brain(cfg).eval()
    with monkeypatch.context() as patch:
        patch.setattr(wiring, "feel_the_body", lambda brain: None)
        torch.manual_seed(0)
        numb = Brain(cfg).eval()
    body = [CHANNEL_INDEX[name] for name in INTEROCEPTION]
    group = list(InteroceptiveEncoder.GROUPS["condition"])
    drawn = {"thalamus.relay.0.weight": body,
             "insula.encoder.projections.condition.0.weight": [group.index(name) for name in INTEROCEPTION]}
    before = numb.state_dict()
    for name, tensor in felt.state_dict().items():
        if name in drawn:
            columns = drawn[name]
            assert torch.count_nonzero(before[name][:, columns]) == 0             # as it was: zero
            others = [c for c in range(tensor.shape[1]) if c not in columns]
            assert torch.equal(tensor[:, others], before[name][:, others])
            beside = float(tensor[:, others].norm(dim=0).max())
            assert all(0.25 * beside < float(tensor[:, c].norm()) <= 1.5 * beside for c in columns), name
        else:
            assert torch.equal(tensor, before[name]), name
    calm = InteroceptiveState(confidence=0.7).to_tensor(1)
    hurt = InteroceptiveState(confidence=0.7, energy=0.0, rest=0.1, warmth=0.1, pain=0.9, health=0.2).to_tensor(1)
    with torch.no_grad():
        assert not torch.equal(felt.self_system.tokens(calm), felt.self_system.tokens(hurt))
        assert torch.equal(numb.self_system.tokens(calm), numb.self_system.tokens(hurt))


def test_a_brain_without_the_body_is_made_and_loads_exactly_as_before(monkeypatch):
    """Adding the body changed nothing for a brain without one: the same random draws,
    the same tensors (the five new interoceptive columns zero), and a checkpoint from
    before loads with nothing skipped and perceives as it did."""
    cfg = tiny("text,hearing,vision")
    key = "insula.encoder.projections.condition.0.weight"
    before = ("sleep_pressure", "age_fraction", "parts_available", "compute_available")
    with monkeypatch.context() as patch:
        patch.setattr(InteroceptiveEncoder, "GROUPS",
                      {**InteroceptiveEncoder.GROUPS, "condition": before})
        patch.setattr(InteroceptiveEncoder, "APPENDED", {"condition": 2})
        torch.manual_seed(0)
        old = Brain(cfg).eval()
    saved = old.state_dict()
    torch.manual_seed(0)
    new = Brain(cfg).eval()
    assert set(new.state_dict()) == set(saved)
    for name, tensor in new.state_dict().items():
        if name == key:
            assert torch.equal(tensor[:, :4], saved[key])
            assert torch.count_nonzero(tensor[:, 4:]) == 0
        else:
            assert torch.equal(tensor, saved[name]), name
    torch.manual_seed(5)
    migrated = Brain(cfg).eval()
    loaded, skipped, missing = load_compatible(migrated, saved)
    assert not skipped and not missing and loaded == len(saved)
    for values in ({}, {"energy": 0.1, "pain": 0.8, "health": 0.3}):
        state = InteroceptiveState(confidence=0.8, surprise=0.3, sleep_pressure=0.6, **values)
        wide = state.to_tensor(2)
        with torch.no_grad():
            assert torch.allclose(old.self_system.tokens(wide),          # reads none of them
                                  migrated.self_system.tokens(wide))


# ------------------------------------------------------------- dead parameters
@pytest.mark.parametrize("made", EMBODIED)
def test_no_parameter_is_dead_in_an_embodied_brain(made, video_file, text_dir, speech_dir):
    cfg = tiny(made)
    trainer = trainer_for(cfg)
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    life = Life(trainer, worlds(cfg, chatter=0.3, person_moves=0.2), guidance=0.5)
    model = trainer.model
    loaders = {"text": DataLoader(TextCorpusDataset(text_dir, cfg, sequence_length=2),
                                  batch_size=2)}
    if modalities.senses(cfg):
        loaders["media"] = DataLoader(MediaWindowDataset(video_file, cfg, sequence_length=3,
                                                         video=modalities.sees(cfg)), batch_size=2)
    else:
        loaders["media"] = DataLoader(LivedReadingDataset(text_dir, cfg, sequence_length=3),
                                      batch_size=2)
    if modalities.hears(cfg):
        loaders["speech"] = DataLoader(SpeechCorpusDataset(speech_dir, cfg), batch_size=2,
                                       collate_fn=SpeechCorpusDataset.collate)
    reached = {name: False for name, p in model.named_parameters() if p.requires_grad}
    for _ in range(3):
        steps = [("world", None)] + [(source, loader) for source, loader in loaders.items()]
        for source, loader in steps:
            model.zero_grad(set_to_none=True)
            metrics = (life.step() if source == "world"
                       else trainer.step(source, next(iter(loader))))
            assert all(v == v for v in metrics.values() if isinstance(v, float)), source
            for name, parameter in model.named_parameters():
                if parameter.grad is not None and float(parameter.grad.abs().sum()) > 0:
                    reached[name] = True
    # Bonds and reading how someone feels learn only from moments she is in view; she comes
    # into view as she and it move, a few ticks sooner or later as its choices go. And what each
    # action of mind is worth, zero at first, learns only once a choice has earned something
    # (``BasalGanglia.worth``): a situation met, a few ticks sooner or later as its choices go. And
    # what its own voice will sound like (``cerebellum.speech``) learns only from moments it is
    # speaking (the sound it expects is taken from what it hears then: ``wiring.discharge``), which
    # a newborn's choice to speak decides too.
    waiting = ("social.", "temporoparietal.", "basal_ganglia.action_values.", "basal_ganglia.word_values.",
               "cerebellum.speech.")
    for _ in range(16):
        if all(seen for name, seen in reached.items() if name.startswith(waiting)):
            break
        model.zero_grad(set_to_none=True)
        life.step()
        for name, parameter in model.named_parameters():
            if parameter.grad is not None and float(parameter.grad.abs().sum()) > 0:
                reached[name] = True
    dead = sorted(name for name, seen in reached.items() if not seen)
    assert not dead, dead
    assert any(name.startswith("motor_cortex.") for name in reached)
    assert any(name.startswith("cerebellum.efference.") for name in reached)


# ------------------------------------------------------------------ learning
def _feeding_trial(policy, model, cfg, episodes: int = 20, ticks: int = 40, seed: int = 1000):
    """Episodes from a fresh room: hungry, two apples somewhere ahead (1-3 m); did it
    eat within ``ticks``?"""
    rng = random.Random(seed)
    eaten = 0
    actor = Actor(model, cfg) if policy != "random" else None
    for episode in range(episodes):
        world = FakeWorld.feeding(seed=seed + episode)
        being = Being("kit", world, perceiver=Perceiver(cfg.scene_objects))
        being.join()
        world.set_body("kit", energy=0.3)
        me = world.body_of("kit")
        for thing in world.things.values():
            distance, angle = rng.uniform(1.0, 3.0), me.heading + rng.uniform(-0.8, 0.8)
            thing.x = min(max(me.x + distance * math.cos(angle), 0.4), world.size - 0.4)
            thing.z = min(max(me.z + distance * math.sin(angle), 0.4), world.size - 0.4)
        being.observation = world.observe("kit")
        if actor is not None:
            actor.reset()
        for _ in range(ticks):
            if actor is None:
                action, option = random_action(being.perceive(cfg), rng)
                being.send(action, target_kind(option))
            else:
                actor.step([being], greedy=False)       # as it acts in life: sampled
            if any(e.startswith("ate") for e in being.observation.events):
                eaten += 1
                break
    return eaten / episodes


def test_a_hungry_body_learns_to_walk_to_food_and_eat_it():
    """Imitating a caregiver half the time and rewarded by its own hunger falling, a
    hungry body learns — within 100 steps (3,200 ticks of life) on a CPU — to walk to an
    apple and eat it, far more often than a random policy does. Measured in rooms it
    never lived in, acting alone (no caregiver), sampling its actions as it does in life.
    (Measured while building this: 0.65-1.0 across seeds against 0.05 for random; after the
    anatomy's rewiring, 0.8 against 0.0 on seeds 0-7.) Seeded, so what ran before it cannot
    change its draws: unseeded, inside the whole suite, one order of tests gave 0.3. With every
    layer adjustable by day, the same 100 steps gave 0.4-0.95 across four training streams
    (seeds 0-3), and 0.25-0.9 once no fixed words were trained into it and no fixed response was
    paid — always against 0.0 for random: the stream decides much, so the bar is far above
    chance and below that spread, not one stream's number."""
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    cfg = tiny("text,scene", sequence_length=8, learning_rate=1e-3, warmup_steps=5,
               lifetime_experience_hours=1000.0, dropout=0.0, connectome=False,
               scene_objects=6, text_tokens=16)
    trainer = trainer_for(cfg, total_steps=10_000)
    life = Life(trainer, [FakeWorld.feeding(seed=i) for i in range(4)], guidance=0.5)
    for being in life.beings:
        being.world.set_body(being.name, energy=0.3)
    life.run(100)
    learned = _feeding_trial("greedy", trainer.model, cfg)
    chance = _feeding_trial("random", trainer.model, cfg)
    assert learned >= 0.2 and learned >= chance + 0.2, (learned, chance)


def test_each_day_of_its_life_begins_hungry_or_fed_rested_or_tired():
    """A life of a few hundred seconds lived in a corner of how a body can feel: it joined fed and
    rested, the caregiver fed it at 0.6 of its energy, and in the lesion study's life it was hungry
    in 13-20% of the moments it said how it was and tired in 12-25%, neither in the first ~140
    rounds, while what it says is asked of every state. With ``day_ticks`` each day of its life
    begins with its energy and rest drawn anew over their whole range (on joining too), on a
    generator of its own: the room and Ada do what they did (docs/training.md, round six: the felt
    body)."""
    plain = FakeWorld(seed=3, chatter=0.3, person_moves=0.2)
    daily = FakeWorld(seed=3, chatter=0.3, person_moves=0.2, day_ticks=5)
    plain.join("being")
    first = daily.join("being")
    assert (first.body.energy, first.body.rest) != (1.0, 1.0)
    bodies = [(first.body.energy, first.body.rest)]
    for tick in range(1, 31):
        plain.act("being", Action(forward=0.5, turn=0.2))
        seen = daily.act("being", Action(forward=0.5, turn=0.2))
        if tick % 5 == 0:
            bodies.append((seen.body.energy, seen.body.rest))
        elif tick % 5 == 1:
            # between days the body goes on as a body does: hungrier and more tired by the tick
            assert seen.body.energy <= bodies[-1][0] and seen.body.rest <= bodies[-1][1]
    energies, rests = zip(*bodies)
    assert min(energies) < 0.5 < max(energies) and min(rests) < 0.5 < max(rests)
    assert len(set(energies)) == len(energies)
    # The room is the room: Ada and the things are where they would have been.
    assert {t.id: (t.x, t.z) for t in plain.things.values()} == {t.id: (t.x, t.z) for t in daily.things.values()}
    assert (plain.person.body.x, plain.person.body.z) == (daily.person.body.x, daily.person.body.z)
    assert plain.person.body.energy == daily.person.body.energy
    # Without it a body joins fed and rested, as before.
    assert (plain.agents["being"].energy, plain.agents["being"].rest) != bodies[-1]
    assert FakeWorld(seed=3).join("being").body.energy == 1.0


def test_half_its_days_begin_with_a_hurt():
    """In the lesion study's rooms its pain was above 0.1 in 2% of the moments it lived, and never
    near what the probes ask of it (a bump that hurts at 0.8; the felt states drawn over the whole
    range): how much it hurts was nothing it could learn to feel or to care about (docs/lesions.md,
    round seven). With ``day_ticks`` half its days begin with a hurt, its pain drawn over its range,
    fading as pain does; each day's energy and rest are what they were, and without days it joins
    unhurt."""
    world = FakeWorld(seed=3, chatter=0.3, person_moves=0.2, day_ticks=5)
    first = world.join("being")
    days = random.Random(3 * 7919 + 0xDA7)
    starts = [(first.body.energy, first.body.rest, first.body.pain)]
    for tick in range(1, 200):
        seen = world.act("being", Action(turn=0.1))
        if tick % 5 == 0:
            starts.append((seen.body.energy, seen.body.rest, seen.body.pain))
        elif tick % 5 == 1 and starts[-1][2] > 0:
            assert seen.body.pain < starts[-1][2]                  # a hurt fades
    expected = [(days.random(), days.random()) for _ in starts]
    for (energy, rest, _), (e, r) in zip(starts, expected):
        assert abs(energy - e) < 0.02 and abs(rest - r) < 0.02    # its days' needs as they were
    pains = [p for _, _, p in starts]
    unhurt = sum(p == 0.0 for p in pains)
    assert 0.25 * len(pains) < unhurt < 0.75 * len(pains)
    assert max(pains) > 0.7 and len({p for p in pains if p > 0}) == len(pains) - unhurt
    assert FakeWorld(seed=3).join("being").body.pain == 0.0


# ------------------------------------------------------------------ measures
def test_the_mark_test_scorer_passes_an_oracle_and_fails_random_and_always_touch():
    from brain.eval.embodied import plumbing

    checked = plumbing(episodes=20, ticks=30)
    assert checked["oracle"].passed
    assert checked["oracle"].rates == {"mirror": 1.0, "covered": 0.0, "invisible": 0.0}
    assert not checked["random"].passed
    assert not checked["always-touch"].passed
    assert checked["always-touch"].rates["covered"] == 1.0


def test_the_mirror_shows_itself_its_mark_and_a_replay():
    world = FakeWorld(seed=0, person=False)
    being = Being("kit", world)
    being.join()
    world.mark("kit", "forehead", visible=True)
    obs = world.observe("kit")
    image = [s for s in obs.seen if s.reflection and s.id == "mirror:kit"]
    assert image and image[0].marks == ["forehead"] and image[0].name == ""
    assert obs.body.marks == ["forehead"]                     # felt, by touch only
    after = world.act("kit", Action(verb="touch", target="kit"))
    assert "touched mark on my forehead" in after.events and not after.body.marks
    world.mark("kit", "cheek", visible=False)
    assert not [s for s in world.observe("kit").seen if s.reflection][0].marks
    world.set_mirror("covered")
    assert not [s for s in world.observe("kit").seen if s.reflection]
    world.set_mirror("replay")
    for _ in range(world.delay + 2):
        world.act("kit", Action(turn=0.1))
    assert [s for s in world.observe("kit").seen if s.reflection]
    assert len(ASSUMPTIONS) >= 5


def test_the_four_measures_run_and_say_what_is_held_out():
    from brain.eval.embodied import embodied_command, lines, run_battery

    cfg = tiny("text,scene")
    torch.manual_seed(0)
    model = Brain(cfg)
    battery = run_battery(model, cfg, episodes=2, with_plumbing=False)
    for result in battery.results():
        assert "held out" not in result.trained and result.held_out
        assert isinstance(result.passed, bool)
    assert 0.0 <= battery.mark.rates["mirror"] <= 1.0
    assert battery.agency.self_changes > 0 and battery.agency.other_changes > 0
    assert math.isfinite(battery.ownership.own_error) and battery.contingency.seen[0] > 0
    text = "\n".join(lines(battery))
    assert "(a) mirror mark test" in text and "(d) body ownership" in text
    assert "held out:" in text and "trained:" in text
    assert "no body" in embodied_command(Brain(tiny("text")), tiny("text"))[0]


# ------------------------------------------------------------------ the night
def test_a_night_in_the_world_bed_sleep_wake():
    from brain.agency.night import Window
    from brain.embodiment.night import Night

    now = [dt.datetime(2026, 12, 24, 0, 59)]
    world = FakeWorld(seed=0, person=False)
    being = Being("kit", world)
    being.join()
    bed = world.things["bed-1"]
    world.set_body("kit", x=bed.x + 2.0, z=bed.z + 0.3, heading=math.pi)
    being.observation = world.observe("kit")
    ran = []
    night = Night(Window(), lambda: {"relive": lambda minutes: ran.append(minutes)
                                     or {"summary": "relived the day", "kept": True}},
                  clock=lambda: now[0], log=lambda line: None)
    assert night.tick(being.observation) is None                # awake: the brain decides
    now[0] = dt.datetime(2026, 12, 24, 1, 0)
    events = []
    for _ in range(200):
        action = night.tick(being.observation)
        being.send(action, "none")
        events += being.observation.events
        if night.state == "sleeping":
            break
    assert being.observation.body.asleep and "fell asleep in bed" in events
    night.wait(10)
    for _ in range(4):
        action = night.tick(being.observation)
        if action is None:
            break
        being.send(action, "none")
    assert night.state == "awake" and not being.observation.body.asleep
    assert being.observation.body.posture == "standing"
    assert ran and night.report.phases[0]["phase"] == "relive"
    assert {p["phase"] for p in night.report.phases} >= {"relive", "consolidate", "tune"}
    now[0] = dt.datetime(2026, 12, 24, 3, 0)                    # done for tonight
    assert night.tick(being.observation) is None


def test_the_night_relives_the_day_it_lived():
    from brain.embodiment.night import relive_phase

    cfg = tiny("text,scene")
    trainer = trainer_for(cfg)
    world = FakeWorld(seed=2, chatter=0.2)
    being = Being("kit", world, perceiver=Perceiver(cfg.scene_objects))
    being.join()
    actor = Actor(trainer.model, cfg)
    recorder = Recorder(cfg, trainer.tokenizer.pad_id, "kit")
    for _ in range(3 * cfg.sequence_length + 1):
        moments, outputs = actor.perceive([being])
        actions, chosen = decide(trainer.model, outputs, moments, trainer.tokenizer)
        tick = live_tick(being, moments[0], actions[0], {k: v[0] for k, v in chosen.items()})
        world_inputs = stack(moments, trainer.tokenizer, cfg)
        recorder.add(tick, {k: v[0] for k, v in world_inputs.items()},
                     trainer.tokenizer.encode(moments[0].heard_text))
    steps = trainer.steps
    report = relive_phase(trainer, recorder, rows=1)(1.0)
    assert report["kept"] and trainer.steps == steps + 3
    assert len(recorder) == 0 and "relived" in report["summary"]


# ------------------------------------------------------------------ checkpoints
def test_an_embodied_brain_round_trips_through_a_checkpoint(tmp_path):
    from brain.config import read_config_sidecar

    cfg = tiny("text,scene")
    trainer = trainer_for(cfg)
    life = Life(trainer, worlds(cfg), guidance=0.5)
    life.run(2)
    path = tmp_path / "brain.pt"
    assert trainer.save(path)["saved"]
    assert read_config_sidecar(path).modalities == ("text", "scene")
    again = trainer_for(cfg)
    again.load(path)
    for name, tensor in trainer.model.state_dict().items():
        assert torch.equal(tensor, again.model.state_dict()[name]), name
    assert any(k.startswith("motor_cortex.") for k in again.model.state_dict())
    assert any(k.startswith("cerebellum.efference.") for k in again.model.state_dict())
    metrics = Life(again, worlds(cfg), guidance=0.0).step()
    assert metrics["loss"] == metrics["loss"]


def test_a_brain_gains_a_body_keeping_its_core(tmp_path, capsys):
    from brain.modalities import change_modalities

    plain = trainer_for(tiny("text"))
    path = tmp_path / "plain.pt"
    plain.save(path)
    payload = torch.load(path, weights_only=False)
    cfg = tiny("text,scene")
    body = Brain(cfg)
    payload = change_modalities(payload, cfg, body.state_dict().keys(), log=print)
    loaded, skipped, missing = load_compatible(body, payload["model"])
    # A body brings its own regions and the parts of others that read it: the parietal
    # cortex's input from its efference copy, the temporoparietal junction's reading of
    # how someone feels (docs/brain-anatomy.md), the striatum's values of what the body could
    # aim at and the default mode's foresight, which a body's life scores (docs/training.md),
    # the workspace's head for what its readout keeps of how it feels, its body's channels
    # among them (docs/lesions.md, round seven), and the amygdala's weighing of the people in
    # view, their faces, voices and how the junction reads them (round eight), the brainstem's
    # instincts' gains (brain/regions/instincts.py), and the inner compass (brain/regions/compass.py).
    assert not skipped and all(m.startswith(("scene_cortex.", "motor_cortex.",
                                             "cerebellum.efference.",
                                             "social.",                       # friendship
                                             "parietal.efference_in.",
                                             "temporoparietal.feeling",
                                             "basal_ganglia.option_",
                                             "default_mode.foresee.",
                                             "default_mode.foresee_act.",
                                             "prefrontal_cortex.readout_heads.felt.",
                                             "amygdala.lateral.others.",
                                             "brainstem.instincts.",
                                             "entorhinal.")) for m in missing)
    assert any(m.startswith("prefrontal_cortex.readout_heads.felt.") for m in missing)
    assert any(m.startswith("amygdala.lateral.others.") for m in missing)
    assert "GAINS scene" in capsys.readouterr().out


# ------------------------------------------------------------------ living
def test_it_lives_in_real_time_and_the_mind_page_shows_its_body(tmp_path, monkeypatch):
    import live_in_world
    from brain.interface.mindview import MindView

    monkeypatch.setattr(live_in_world, "world_factory",
                        lambda spec, cfg, seed=0, realtime=False:
                        (lambda i: FakeWorld(seed=4, chatter=0.4)))
    args = SimpleNamespace(
        world="fake", checkpoint=tmp_path / "brain.pt", state=tmp_path / "world.state",
        name="Kit", kind="being", window="01:00-05:00", corpora=tmp_path / "corpora",
        journal=tmp_path / "journal.txt", workspace=tmp_path / "workspace", voice="",
        consult=[], no_mind=False, fast=True, total_steps=100, seed=0)
    cfg = tiny("text,scene")
    living = live_in_world.Living(args, cfg, torch.device("cpu"))
    view = MindView(session=living.session, mind=living.mind)
    living.run(ticks=25)
    snap = view.snapshot()
    assert "motor_cortex" in snap["map"]["regions"] and "scene_cortex" in snap["map"]["regions"]
    assert "motor_cortex" in snap["activity"]
    # Its inner compass: on the map, measured, and each of its parts read (``Compass.readings``).
    assert snap["map"]["regions"]["entorhinal"]["label"] == "Inner compass" and "entorhinal" in snap["activity"]
    assert {"heading", "heading_certainty", "x", "y", "places", "way_back"} <= set(snap["compass"])
    world = snap["world"]
    assert world["name"] == "Kit" and set(world["needs"]) >= {"hunger", "fatigue"}
    assert world["action"]["verb"] in __import__("world.api", fromlist=["VERBS"]).VERBS
    assert "energy" in snap["self"]["channels"]
    assert len(living.recorder) == 25
    # Its body in the world, never its name: the name is the household's bookkeeping.
    assert "someone in fake" in living.body.describe() and "Kit" not in living.body.describe()
    said = [t for t in living.session.state.transcript if t.speaker == "being"]
    heard = [t for t in living.session.state.transcript if t.speaker == "Ada"]
    assert heard and said                     # Ada spoke; the self answered in the world
    living.save()
    view.close()


def test_a_life_hears_a_films_lines_but_never_answers_them(tmp_path, monkeypatch):
    """A film's dialogue (``Heard(speaker="film")``) is perceived like any sound of the
    house, but nobody on a screen is speaking to it: no turn is taken, nothing is said
    back to the television. Its owner's words, heard over the film, still are answered."""
    import live_in_world
    from world.api import MEDIA_SPEAKERS, Heard

    assert "film" in MEDIA_SPEAKERS

    class Screening(FakeWorld):
        line = 0

        def _with_film(self, obs: Observation) -> Observation:
            Screening.line += 1
            obs.heard = list(obs.heard) + [Heard("film", f"the river has it now, line {self.line}")]
            return obs

        def act(self, name, action):
            return self._with_film(super().act(name, action))

        def observe(self, name):
            return self._with_film(super().observe(name))

    monkeypatch.setattr(live_in_world, "world_factory",
                        lambda spec, cfg, seed=0, realtime=False:
                        (lambda i: Screening(seed=4, chatter=0.0)))
    args = SimpleNamespace(
        world="fake", checkpoint=tmp_path / "brain.pt", state=tmp_path / "world.state",
        name="Kit", kind="being", window="01:00-05:00", corpora=tmp_path / "corpora",
        journal=tmp_path / "journal.txt", workspace=tmp_path / "workspace", voice="",
        consult=[], no_mind=False, fast=True, total_steps=100, seed=0, owner="Owner")
    living = live_in_world.Living(args, tiny("text,scene"), torch.device("cpu"))
    living.run(ticks=8)
    assert Screening.line >= 8, "the film played throughout"
    # (The fake room's Ada answers what it says, so it may talk with her; never the film.)
    assert "film" not in {speaker for _, _, speaker, _ in living.replies}, "it answered the film"
    assert not [t for t in living.session.state.transcript if t.speaker == "film"]

    original = Screening._with_film

    def and_the_owner(self, obs):                   # its owner speaks over the film
        obs = original(self, obs)
        obs.heard.append(Heard("Owner", "what are you watching?"))
        return obs

    monkeypatch.setattr(Screening, "_with_film", and_the_owner)
    before = len(living.replies)
    living.run(ticks=3)
    answered = [speaker for _, _, speaker, _ in living.replies[before:]]
    assert "Owner" in answered and "film" not in answered


def test_the_mind_and_its_night_take_turns_with_one_voice_model():
    """The night's diary and improve phases write with the live Mind's voice while the
    page can still reach the Mind: calls to the shared model wait for one another, and
    it stays one model (never copied); what is not a call passes through unchanged."""
    import copy
    import threading
    import time

    from live_in_world import OneAtATime

    class Voice:
        tokenizer, device, running, most = "its tokenizer", "cpu", 0, 0

        def generate_text(self, **_):
            Voice.running += 1
            Voice.most = max(Voice.most, Voice.running)
            time.sleep(0.02)
            Voice.running -= 1
            return ["words"]

    shared = OneAtATime(Voice())
    callers = [threading.Thread(target=shared.generate_text) for _ in range(4)]
    for caller in callers:
        caller.start()
    for caller in callers:
        caller.join()
    assert Voice.most == 1
    assert shared.tokenizer == "its tokenizer" and getattr(shared, "complete", None) is None
    assert shared.generate_text() == ["words"]
    assert copy.deepcopy(shared) is shared


# ------------------------------------------------------- the reference world
# The fast reference world (``world.World``, docs/world.md) is the canonical meaning of
# the contract; the body is tested against it as well as against the fake room.
reference = pytest.importorskip("world.world", reason="the reference world (world.World)")


def _reference_feeding_trial(policy, model, cfg, episodes: int = 30, ticks: int = 40,
                             seed: int = 1000) -> float:
    from brain.embodiment.reference import Feeding

    rng = random.Random(seed)
    actor = Actor(model, cfg) if policy != "random" else None
    eaten = 0
    for episode in range(episodes):
        being = Being("kit", Feeding(seed=seed + episode, episode=10 ** 6),
                      perceiver=Perceiver(cfg.scene_objects))
        being.join()
        if actor is not None:
            actor.reset()
        for _ in range(ticks):
            if actor is None:
                action, option = random_action(being.perceive(cfg), rng)
                being.send(action, target_kind(option))
            else:
                actor.step([being], greedy=False)
            if any(e.startswith("you ate") for e in being.observation.events):
                eaten += 1
                break
    return eaten / episodes


def _feeding_cfg():
    return tiny("text,scene", sequence_length=8, learning_rate=1e-3, warmup_steps=5,
                lifetime_experience_hours=1000.0, dropout=0.0, connectome=False,
                scene_objects=8, text_tokens=16)


def _fed_life(cfg, init_seed: int, steps: int = 100):
    from brain.embodiment.reference import Feeding

    torch.manual_seed(init_seed)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=10_000,
                              curriculum=Curriculum(cfg))
    life = Life(trainer, [Feeding(seed=i) for i in range(4)], guidance=0.5)
    life.run(steps)
    return trainer, life


def test_a_hungry_body_lives_and_eats_in_the_reference_world():
    """The machinery, every run: a hungry body lives 100 steps in the reference
    world's kitchens with a fading caregiver, eats there, and is then tried alone in
    kitchens it never lived in. Whether it LEARNED is a statistical claim across
    initialisations — see the slow test below — because one brain trained once lands
    anywhere from 0.13 to 0.87 (measured over five initialisations)."""
    cfg = _feeding_cfg()
    trainer, life = _fed_life(cfg, init_seed=0)
    assert sum(b.world.ate for b in life.beings) > 0
    rate = _reference_feeding_trial("sampled", trainer.model, cfg)
    assert 0.0 <= rate <= 1.0


@pytest.mark.skipif(not os.environ.get("BRAIN_SLOW_TESTS"),
                    reason="statistical learning test (~4 min); set BRAIN_SLOW_TESTS=1")
def test_a_hungry_body_learns_to_eat_in_the_reference_world():
    """The claim, measured honestly: over five initialisations, a body that lived 100
    steps eats alone in unseen kitchens more often than a random policy, on average,
    by a clear margin. (Measured: means 0.43 and 0.53 on two code versions against a
    random policy's 0.23; single brains ranged 0.13–0.87.)"""
    cfg = _feeding_cfg()
    learned = []
    for init in range(5):
        trainer, _ = _fed_life(cfg, init_seed=100 + init)
        learned.append(_reference_feeding_trial("sampled", trainer.model, cfg))
    chance = _reference_feeding_trial("random", trainer.model, cfg)
    mean = sum(learned) / len(learned)
    assert mean >= chance + 0.12, (learned, chance)


def test_the_mark_test_scorer_in_the_reference_world():
    """``world.scenarios.MirrorMark`` (reflections hidden; it wakes with its back to the
    mirror; a mark shows only within 1.5 m of the glass): the scorer passes the oracle
    and fails random and always-touch policies there too."""
    from brain.eval.embodied import plumbing

    checked = plumbing(episodes=20, ticks=120, rooms="reference")
    assert checked["oracle"].passed
    assert checked["oracle"].rates == {"mirror": 1.0, "covered": 0.0, "invisible": 0.0}
    assert not checked["random"].passed and not checked["always-touch"].passed


def test_it_lives_in_the_reference_house():
    """A few stretches of accelerated life in the full house (people and all), and a
    night there: it finds the bed, lies down, sleeps, and wakes."""
    from world import World

    from brain.agency.night import Window
    from brain.embodiment.night import Night

    cfg = tiny("text,scene")
    trainer = trainer_for(cfg)
    life = Life(trainer, [World(seed=i, start="08:00") for i in range(2)], guidance=0.5)
    metrics = life.run(2)[-1]
    assert metrics["loss"] == metrics["loss"] and "efference" in metrics
    world = World(seed=3, people=False, start="18:00")
    being = Being("kit", world)
    being.join()
    world.place_agent("kit", 3.4, 6.2, math.pi)                  # in the bedroom, the bed ahead
    being.observation = world.observe("kit")
    now = [dt.datetime(2026, 12, 24, 0, 59)]
    night = Night(Window(), lambda: {}, clock=lambda: now[0], log=lambda line: None)
    assert night.tick(being.observation) is None                # awake, and it saw its bed
    world.set_time(1.0)                                           # night: the house is dark
    world.place_agent("kit", 3.4, 6.2, 0.0)                       # facing away, in the dark
    being.observation = world.observe("kit")
    assert not being.observation.seen
    now[0] = dt.datetime(2026, 12, 24, 1, 0)
    for _ in range(150):
        being.send(night.tick(being.observation), "none")
        if night.state == "sleeping":
            break
    assert being.observation.body.asleep and being.observation.body.posture == "lying"
    night.wait(10)
    for _ in range(4):
        action = night.tick(being.observation)
        if action is None:
            break
        being.send(action, "none")
    assert night.state == "awake" and not being.observation.body.asleep


def test_ada_carries_a_thing_by_holding_it_with_no_flag_that_does_nothing():
    """``FakeWorld._carry`` puts a thing in front of whoever holds it, wherever it was:
    picking it up from across the room is the same call as carrying it, so there is no
    ``teleport`` flag to pass (it was never read)."""
    import inspect

    assert list(inspect.signature(FakeWorld._carry).parameters) == ["self", "thing", "agent"]
    world = FakeWorld(seed=0)
    ada, cup = world.person.body, world.things["cup-1"]
    cup.x, cup.z = 5.5, 5.5
    world._carry(cup, ada)
    assert math.hypot(cup.x - ada.x, cup.z - ada.z) == pytest.approx(0.3)
