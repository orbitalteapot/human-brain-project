"""Body-change continuity: one brain, carried from one body to another.

``docs/body-change.md``. These hold:

* the body descriptor reads the world's body files (when they are here) and every
  embodied region reads it at zero weight, so a brain made before it is unchanged;
* the descriptor reaches a loss — in the human body and in the robot's — and no
  parameter is dead before or after a change of body;
* ``change_body`` keeps every non-body weight byte-identical (model and EMA copy),
  forgets the body's own optimizer moments and keeps everyone else's, records the change
  (``body_history``, the autobiography, the journal) and survives the trainer's saves;
* senses follow the body through the modalities machinery; interoception is remapped by
  meaning;
* in the reference world, the robot body moves as its file says, and who caused each
  change is kept for the measures;
* agency, learned in the human body, drops when the body changes and recovers with
  adaptation, and body ownership stays far above its control throughout (seeded; the
  multi-seed version is ``BRAIN_SLOW_TESTS=1``). Ownership no longer drops with the body:
  its body sense carries nothing of its world's position or heading, where the robot's
  gait showed (``docs/body-change.md``);
* identity and memory checks pass through the command line.
"""

from __future__ import annotations

import dataclasses
import math
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from brain.brain import Brain
from brain.checkpoint import load_compatible
from brain.config import Config
from brain.curriculum import Curriculum
from brain.data import LivedReadingDataset, TextCorpusDataset
from brain.embodiment import bodies
from brain.embodiment.adaptation import FORWARD_MODEL, Adaptation, body_specific, measure
from brain.embodiment.bodied import BodiedWorld
from brain.embodiment.change_body import (body_of, change_body, config_after, main,
                                          remap_interoception, save_changed)
from brain.embodiment.fake_world import FakeWorld
from brain.embodiment.life import Life
from brain.embodiment.senses import EFFERENCE
from brain.optim import adam_moments
from brain.training import LifespanTrainer
from world.api import Action

ROBOT = "optimus_like"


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


def trainer_for(cfg: Config, seed: int = 0) -> LifespanTrainer:
    torch.manual_seed(seed)
    return LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=500,
                           curriculum=Curriculum(cfg))


def fake_rooms(body=None, count: int = 2):
    worlds = [FakeWorld(seed=i, chatter=0.3, person_moves=0.2) for i in range(count)]
    return worlds if body is None else [BodiedWorld(w, body) for w in worlds]


# ------------------------------------------------------------------ the descriptor
def test_the_descriptor_reads_the_bodies_and_the_human_body_reads_about_one():
    human, robot = bodies.load("human_adult"), bodies.load(ROBOT)
    assert len(human.vector()) == len(bodies.DESCRIPTOR) == len(robot.vector())
    assert all(abs(v - 1.0) < 0.05 for v, name in zip(human.vector(), bodies.DESCRIPTOR)
               if name in ("eye_height", "reach", "walk_speed", "turn_rate", "mass"))
    assert any(v != 0 for v in human.vector())                       # never all zeros
    gains = robot.gains(human)
    assert gains["forward"] == pytest.approx(0.6 / 1.4) and gains["turn"] == pytest.approx(0.5)
    assert robot.robot and not human.robot
    assert {"depth", "battery"} <= set(robot.senses) - set(human.senses)
    assert dict(robot.feeds)["energy"] == "battery charge"
    assert "reach 1.1 -> 0.85" in human.differences(robot)
    assert bodies.BodyDescriptor.from_dict(robot.as_dict()) == robot
    with pytest.raises(ValueError):
        bodies.load("a body nobody described")


def test_the_brains_table_agrees_with_the_worlds_body_files():
    """Where ``world.bodies`` is installed, its files are authoritative; the brain's own
    table (used without them) must say the same."""
    pytest.importorskip("world.bodies", reason="the world's body files (world/bodies.py)")
    from world.bodies import load_body

    for name, figures in bodies.KNOWN.items():
        spec = bodies.from_spec(load_body(name))
        own = bodies._from_figures(name, figures)
        for (key, a), (_, b) in zip(spec.figures, own.figures):
            assert a == pytest.approx(b, abs=1e-3), (name, key)
        assert spec.senses == own.senses, name                     # read from the file's sensors


def test_the_senses_come_from_the_body_file_not_its_kind(tmp_path):
    """A body file's sensors decide what the brain is told it senses. Another robot's file
    with no depth camera and no microphones is still a robot, but it neither senses depth
    nor hears; a human-shaped body given a hobby robot's sensors (``current``: a depth
    module and a battery) senses both. A body without depth does not ask its world for
    depth."""
    pytest.importorskip("world.bodies", reason="the world's body files (world/bodies.py)")
    import json
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "world" / "bodies"

    def body_file(base: str, name: str, sensors: dict) -> str:
        data = json.loads((folder / f"{base}.json").read_text())
        data.update(name=name, sensors=sensors)
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(data))
        return str(path)

    plain = body_file(ROBOT, "plain_robot", {"base": "optimus_like", "depth": {"mode": "none"},
                                             "hearing": {"microphones": 0}})
    robot = bodies.load(plain)
    assert robot.robot and robot.senses == ("vision", "touch", "battery", "temperature")
    assert robot.vector()[-len(bodies.SENSES):] == [1.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    sensing = bodies.load(body_file("human_adult", "sensing_human", {"base": "current"}))
    assert not sensing.robot and sensing.senses == bodies.SENSES
    assert bodies.load(ROBOT).senses == bodies.SENSES and bodies.load("human_adult").senses == bodies.HUMAN.senses
    assert "senses lost: depth, hearing" in bodies.load(ROBOT).differences(robot)

    for body, depth in ((ROBOT, True), (plain, False)):
        room = FakeWorld(seed=0)
        BodiedWorld(room, body).join("Ada")
        assert room.depth is depth, body


def test_a_brain_made_before_the_descriptor_acts_exactly_as_it_did():
    """Every reading of the descriptor starts at zero: the same brain perceives, acts and
    predicts identically in either body until it has learned what the body changes, and
    a checkpoint from before loads with only those readings new."""
    from brain.embodiment.life import Being, encode_inputs
    from brain.embodiment.senses import Perceiver
    from brain.selfhood import InteroceptiveState

    cfg = tiny()
    torch.manual_seed(0)
    brain = Brain(cfg).eval()
    readings = [n for n in brain.state_dict() if n.endswith((".build.weight", ".gain.weight"))]
    assert set(readings) == {"scene_cortex.build.weight", "motor_cortex.build.weight",
                             "cerebellum.efference.build.weight", "cerebellum.efference.gain.weight"}
    assert all(torch.count_nonzero(brain.state_dict()[n]) == 0 for n in readings)
    old = {k: v for k, v in brain.state_dict().items() if k not in readings}
    torch.manual_seed(5)
    migrated = Brain(cfg).eval()
    loaded, skipped, missing = load_compatible(migrated, old)
    assert not skipped and set(missing) == set(readings)

    world = FakeWorld(seed=1)
    outs = []
    for body in ("human_adult", ROBOT):
        being = Being("kit", world, perceiver=Perceiver(cfg.scene_objects), body=body)
        being.join()
        moment = being.perceive(cfg)
        assert moment.build == bodies.load(body).vector()
        from brain.data.tokenizer import tokenizer_for

        inputs, _, _ = encode_inputs(
            cfg, torch.device("cpu"), tokenizer_for(cfg), [moment], [being],
            memory=None, narrative=None, drives=torch.zeros(1, cfg.drive_dim),
            telemetry=torch.zeros(1, cfg.telemetry_dim), age=torch.zeros(1, 1),
            interoception=InteroceptiveState().to_tensor(1), previous=None)
        with torch.no_grad():
            out = migrated.encode(**inputs)
            out.update({f"motor_{k}": v for k, v in migrated.motor_cortex(out).items()})
            copy = torch.zeros(1, len(EFFERENCE))
            copy[0, 0] = 1.0
            efference = migrated.cerebellum.efference(out["scene_tokens"], out["scene_body_token"],
                                                      out["memory"], copy, build=out["scene_build"])
        outs.append((out, efference))
        world.leave("kit")
    (human, h_eff), (robot, r_eff) = outs
    assert not torch.equal(human["scene_build"], robot["scene_build"])
    for key in ("workspace", "memory", "motor_mean", "motor_verb_logits", "motor_value"):
        assert torch.allclose(human[key], robot[key]), key
    for key in ("things", "body", "control"):
        assert torch.allclose(h_eff[key], r_eff[key]), key


def test_the_descriptor_reaches_a_loss_in_either_body():
    cfg = tiny()
    for body in (None, ROBOT):
        trainer = trainer_for(cfg)
        life = Life(trainer, fake_rooms(body), guidance=0.5)
        reached = set()
        for _ in range(2):
            trainer.model.zero_grad(set_to_none=True)
            life.step()
            for name, parameter in trainer.model.named_parameters():
                if parameter.grad is not None and float(parameter.grad.abs().sum()) > 0:
                    reached.add(name)
        assert {"scene_cortex.build.weight", "motor_cortex.build.weight",
                "cerebellum.efference.build.weight", "cerebellum.efference.gain.weight"} <= reached, body
        want = bodies.load(body).vector() if body else bodies.HUMAN.vector()
        assert life.beings[0].build == want


def _dead(trainer, life, text_dir) -> list:
    cfg, model = trainer.cfg, trainer.model
    loaders = {"text": DataLoader(TextCorpusDataset(text_dir, cfg, sequence_length=2), batch_size=2),
               "media": DataLoader(LivedReadingDataset(text_dir, cfg, sequence_length=3),
                                   batch_size=2)}
    reached = {name: False for name, p in model.named_parameters() if p.requires_grad}
    for _ in range(3):
        for source, loader in [("world", None)] + list(loaders.items()):
            model.zero_grad(set_to_none=True)
            metrics = life.step() if source == "world" else trainer.step(source, next(iter(loader)))
            assert all(v == v for v in metrics.values() if isinstance(v, float)), source
            for name, parameter in model.named_parameters():
                if parameter.grad is not None and float(parameter.grad.abs().sum()) > 0:
                    reached[name] = True
    # What each action of mind is worth, zero at first, learns only once a choice has earned
    # something (``BasalGanglia.worth``): a situation met, a few ticks sooner or later as its choices
    # go (as ``test_embodiment``'s dead-parameter test waits for it).
    waiting = ("basal_ganglia.action_values.", "basal_ganglia.word_values.")
    for _ in range(8):
        if all(seen for name, seen in reached.items() if name.startswith(waiting)):
            break
        model.zero_grad(set_to_none=True)
        life.step()
        for name, parameter in model.named_parameters():
            if parameter.grad is not None and float(parameter.grad.abs().sum()) > 0:
                reached[name] = True
    return sorted(name for name, seen in reached.items() if not seen)


def test_no_parameter_is_dead_before_or_after_a_change_of_body(text_dir, tmp_path):
    cfg = tiny()
    trainer = trainer_for(cfg)
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    life = Life(trainer, fake_rooms(), guidance=0.5)
    assert not _dead(trainer, life, text_dir)
    path = tmp_path / "brain.pt"
    assert trainer.save(path)["saved"]
    changed = change_body(torch.load(path, weights_only=False), None, ROBOT, log=lambda s: None)
    assert save_changed(changed, path)["saved"]
    after = trainer_for(config_after(changed), seed=1)
    after.load(path)
    after.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    robot_life = Life(after, fake_rooms(ROBOT), guidance=0.5)
    assert not _dead(after, robot_life, text_dir)
    assert after.body_history and after.body_history[-1]["to"] == ROBOT


# ------------------------------------------------------------------ the change
def test_a_change_keeps_every_non_body_weight_and_records_itself(tmp_path):
    cfg = tiny()
    trainer = trainer_for(cfg)
    Life(trainer, fake_rooms(), guidance=0.5).run(2)
    trainer.self_model.remember_self(kind="name", text="Owner gave me my name: Nova.")
    path = tmp_path / "brain.pt"
    assert trainer.save(path)["saved"]
    before = torch.load(path, weights_only=False)
    said = []
    after = change_body(before, "human_adult", ROBOT, log=said.append, now=1234.0)

    for part in ("model", "target"):
        for name, tensor in before[part].items():
            bare = name[len("modules_."):] if name.startswith("modules_.") else name
            if not body_specific(bare):
                assert torch.equal(tensor, after[part][name]), name
    assert set(before["model"]) <= set(after["model"])
    # only the motor cortex's exploration is changed among the body's weights, and only up
    for name, tensor in before["model"].items():
        if body_specific(name) and name != "motor_cortex.log_std":
            assert torch.equal(tensor, after["model"][name]), name
    assert torch.all(after["model"]["motor_cortex.log_std"] >= before["model"]["motor_cortex.log_std"])

    entry = after["body_history"][-1]
    assert (entry["from"], entry["to"], entry["at"]) == ("human_adult", ROBOT, 1234.0)
    assert entry["carried"] > 100 and "motor_cortex" in entry["adapting"]
    assert any("optimizer moments" in r for r in entry["reset"])
    # depth is a modality (the senses' depth encoder): gained; a battery gauge is the body's only
    assert entry["senses"]["gained"] == ["depth"] and entry["senses"]["body_only"] == ["battery"]
    assert entry["interoception"]["energy"].endswith("battery charge")
    assert body_of(after).name == ROBOT and body_of(before).name == "human_adult"
    episodes = after["self_model"]["autobiography"]
    assert episodes[:-1] == before["self_model"]["autobiography"]
    # The change is in its record as data, with no thought put in its mouth.
    assert episodes[-1]["kind"] == "body" and episodes[-1]["text"].startswith("body change: ")
    assert not any(w in episodes[-1]["text"].split() for w in ("I", "my", "me", "I'm"))
    assert episodes[-1]["source"] == "recorded"
    assert any("CARRIED unchanged" in line for line in said)
    assert before.get("body_history") is None                        # the given one untouched

    # The optimizer: the body's moments forgotten, every other parameter's kept by name.
    assert save_changed(after, path)["saved"]
    again = trainer_for(config_after(after), seed=3)
    again.load(path)
    names = {id(p): n for n, p in again.model.named_parameters()}
    kept = {names[id(p)]: s for p, s in again.optimizer.state.items() if id(p) in names}
    old_names = {id(p): n for n, p in trainer.model.named_parameters()}
    assert trainer.optimizer.state
    for parameter, state in trainer.optimizer.state.items():
        name = old_names.get(id(parameter))
        if name is None:
            continue
        if body_specific(name):
            assert name not in kept, name
        else:
            assert torch.equal(adam_moments(kept[name])[0], adam_moments(state)[0]), name

    # It survives the trainer's saves, and a second change is appended.
    assert again.save(path)["saved"]
    back = change_body(torch.load(path, weights_only=False), None, "human_adult",
                       log=lambda s: None)
    assert [e["to"] for e in back["body_history"]] == [ROBOT, "human_adult"]
    assert [e["kind"] for e in back["self_model"]["autobiography"]][-2:] == ["body", "body"]


def _moments(trainer):
    names = {id(p): n for n, p in trainer.model.named_parameters()}
    return {names[id(p)]: s for p, s in trainer.optimizer.state.items() if id(p) in names}


def test_moments_survive_a_change_with_formed_connections_and_an_older_checkpoint(tmp_path):
    """The real case: a brain that formed connections, saved before the descriptor
    existed. Every non-body parameter keeps its optimizer moments through the change and
    the trainer's load — the connections' included — and the body's own start fresh."""
    from brain.checkpoint import ADDED_SINCE, layout_before
    from brain.connectome_training import form
    from brain.regionparallel import assemble

    cfg = tiny()
    trainer = trainer_for(cfg)
    candidates = list(trainer.model.connectome._candidate_index)
    formed = form(trainer, names=candidates[:2])
    assert formed
    Life(trainer, fake_rooms(), guidance=0.5).run(2)
    path = tmp_path / "brain.pt"
    assert trainer.save(path)["saved"]
    checkpoint = torch.load(path, weights_only=False)
    readings = {k for k in checkpoint["model"] if k.endswith((".build.weight", ".gain.weight"))}
    assert readings and all(k.startswith(ADDED_SINCE) for k in readings)
    # As it would have been written before the readings existed.
    checkpoint["model"] = {k: v for k, v in checkpoint["model"].items() if k not in readings}
    checkpoint["target"] = {k: v for k, v in checkpoint["target"].items()
                            if k[len("modules_."):] not in readings}
    old = layout_before(trainer._group_names, checkpoint["model"])
    checkpoint["optimizer"] = assemble.merge_optimizer_states(
        [(trainer._group_names, checkpoint["optimizer"])], old)
    torch.save(checkpoint, path)

    plain = trainer_for(cfg, seed=2)               # it still loads as itself, moments and all
    plain.load(path)
    before = _moments(trainer)
    kept = _moments(plain)
    assert set(kept) == {n for n in before if n not in readings}

    said = []
    changed = change_body(torch.load(path, weights_only=False), None, ROBOT, log=said.append)
    assert any("optimizer moments of the body's own parameters" in r
               for r in changed["body_history"][-1]["reset"]), said
    assert save_changed(changed, path)["saved"]
    moved = trainer_for(config_after(changed), seed=3)
    moved.load(path)
    kept = _moments(moved)
    for name, state in before.items():
        if body_specific(name):
            assert name not in kept, name
        else:
            assert torch.equal(adam_moments(kept[name])[0], adam_moments(state)[0]), name
    assert any(n.startswith("connectome.pathways.") for n in kept)


def test_a_brain_without_a_body_has_none_to_change():
    cfg = tiny("text")
    with pytest.raises(ValueError, match="no body"):
        change_body({"config": dataclasses.asdict(cfg), "model": Brain(cfg).state_dict()},
                    "human_adult", ROBOT, log=lambda s: None)


def test_senses_follow_the_body_through_the_modalities_machinery():
    """A body without microphones takes hearing with it (said plainly, through
    ``change_modalities``); the core is kept."""
    cfg = tiny("text,hearing,scene")
    torch.manual_seed(0)
    payload = {"config": dataclasses.asdict(cfg), "model": Brain(cfg).state_dict()}
    deaf = dataclasses.replace(bodies.load(ROBOT), name="deaf_robot",
                               senses=("vision", "touch", "battery"))
    said = []
    after = change_body(payload, "human_adult", deaf, log=said.append)
    assert after["body_history"][-1]["senses"]["lost"] == ["hearing"]
    assert "LOSES hearing" in " ".join(said)
    new_cfg = config_after(after)
    assert new_cfg.modalities == ("text", "scene")
    assert not any(k.startswith("auditory_cortex.") for k in after["model"])
    brain = Brain(new_cfg)
    loaded, skipped, missing = load_compatible(brain, after["model"])
    assert not skipped and not missing


def test_interoception_is_remapped_by_meaning():
    """A dedicated channel for the robot's battery starts reading what it learned of
    food energy; a channel it already learned is never overwritten."""
    channels = ["confidence", "energy", "warmth", "battery", "temperature"]
    groups = {"condition": ["energy", "warmth", "battery", "temperature"]}
    torch.manual_seed(0)
    relay = torch.randn(8, 5)
    relay[:, 3] = 0.0                                   # battery: never trained
    condition = torch.randn(8, 4)
    condition[:, 2] = 0.0
    state = {"thalamus.relay.0.weight": relay.clone(),
             "insula.encoder.projections.condition.0.weight": condition.clone()}
    meanings = remap_interoception(state, bodies.HUMAN, bodies.load(ROBOT), channels, groups)
    assert torch.equal(state["thalamus.relay.0.weight"][:, 3], relay[:, 1])
    assert torch.equal(state["insula.encoder.projections.condition.0.weight"][:, 2],
                       condition[:, 0])
    assert torch.equal(state["insula.encoder.projections.condition.0.weight"][:, 3],
                       condition[:, 3])                 # temperature had learned: kept
    assert torch.equal(state["thalamus.relay.0.weight"][:, 4], relay[:, 4])
    assert "starts as energy" in meanings["battery"]
    assert meanings["energy"] == "food energy (hunger) -> battery charge"


# ------------------------------------------------------------- the robot body
reference = pytest.importorskip("world.world", reason="the reference world (world.World)")


def test_the_robot_body_moves_as_its_file_says_in_the_reference_world():
    from world import World

    moved = {}
    for body in ("human_adult", ROBOT):
        world = BodiedWorld(World(seed=0, people=False, start="10:00", reveal_reflections=False),
                            body)
        world.join("kit")
        world.world.place_agent("kit", 2.5, 1.5, 0.0)
        start = world.observe("kit").body
        after = world.act("kit", Action(forward=1.0))
        step = math.hypot(after.body.position[0] - start.position[0],
                          after.body.position[1] - start.position[1])
        turned = world.act("kit", Action(turn=1.0)).body.heading - after.body.heading
        for _ in range(10):
            looked = world.act("kit", Action(look=(0.0, 0.2))).body.gaze[1]
        moved[body] = (step, turned, looked, world.world.agent("kit").eye_z)
    human, robot = moved["human_adult"], moved[ROBOT]
    assert robot[0] == pytest.approx(human[0] * 0.6 / 1.4, rel=0.02)
    assert robot[1] == pytest.approx(human[1] * 0.5, rel=0.02)
    assert human[2] == pytest.approx(1.2) and robot[2] == pytest.approx(0.8)
    assert robot[3] == pytest.approx(1.6)


def test_reach_is_the_bodys_and_who_caused_what_is_kept():
    from brain.embodiment.reference import ReferenceRooms

    held = {}
    for body in (ROBOT, "human_adult"):
        world, being = ReferenceRooms(body).hands(0)
        world.world.place_agent("self", 9.0, 6.5, -math.pi / 2)      # the apple a metre off
        world.observe("self")
        distance, _ = world.world.reach(world.world.agent("self"), "thing",
                                        world.world.things["apple"])
        assert 0.85 < distance <= 1.1
        after = world.act("self", Action(verb="grab", target="apple"))
        held[body] = (after.body.holding, after.events)
    assert held["human_adult"][0] == "apple"
    assert held[ROBOT][0] is None and "it is too far to reach" in held[ROBOT][1]

    world, being = ReferenceRooms(ROBOT).agency(0)          # Ada walks the kitchen
    labels = []
    for tick in range(30):
        world.act("agency-test", Action(turn=0.5) if tick % 2 else Action())
        labels.append(dict(world.truth["agency-test"]))
    ada = world.world.agent("Ada").id
    assert {"self", "other"} <= {label.get(ada) for label in labels}
    assert all(label.get("table") in ("self", "none") for label in labels)


# ------------------------------------------------------ drop and recovery
def _lived_brain(seed: int, steps: int):
    cfg = tiny(dropout=0.0)
    torch.manual_seed(seed)
    brain = Brain(cfg)
    Adaptation(brain, cfg, "human_adult", seed=100 + seed).run(steps)
    return brain, cfg


def test_adaptation_trains_only_the_body():
    cfg = tiny(dropout=0.0)
    torch.manual_seed(0)
    brain = Brain(cfg)
    before = {k: v.clone() for k, v in brain.state_dict().items()}
    adaptation = Adaptation(brain, cfg, ROBOT, beings=3, window=4)
    adaptation.run(3)
    changed = {k for k, v in brain.state_dict().items() if not torch.equal(v, before[k])}
    assert changed and all(k.startswith(FORWARD_MODEL) for k in changed), changed
    assert {k.split(".")[0] for k in changed} >= {"cerebellum", "scene_cortex"}
    assert all(p.requires_grad for p in brain.parameters())          # restored
    assert set(adaptation._phases) == {"company", "mirror", "hands"}


def test_agency_drops_with_the_body_and_recovers_by_adapting_and_ownership_holds():
    """Seeded, one brain: learned in the human body (200 steps of babbling and
    self-observation), its agency in the reference world falls when it is put in the robot
    body, and 50 steps of adapting there bring it back; its body ownership stays far above
    its shuffled control in both bodies. Ownership used to fall with the body too (35 to 6
    on this seed), but what fell was its prediction of its world's own position and heading,
    which its body sense no longer carries: on what its body does sense it is 17, 13 moved
    and 25 adapted, its own-body error the same in both bodies (docs/body-change.md)."""
    brain, cfg = _lived_brain(0, 200)
    human = measure(brain, cfg, "human_adult", episodes=3)
    moved = measure(brain, cfg, ROBOT, episodes=3)
    Adaptation(brain, cfg, ROBOT, seed=7).run(50)
    adapted = measure(brain, cfg, ROBOT, episodes=3)
    assert human["agency_auroc"] > human["agency_shuffled"] + 0.1
    assert human["ownership_ratio"] > 2 * human["ownership_shuffled"]
    assert moved["agency_auroc"] < human["agency_auroc"] - 0.1
    assert moved["ownership_ratio"] > 2 * moved["ownership_shuffled"]
    assert adapted["agency_auroc"] > moved["agency_auroc"] + 0.1
    assert adapted["agency_auroc"] > adapted["agency_shuffled"] + 0.1
    assert adapted["ownership_ratio"] > 2 * adapted["ownership_shuffled"]
    assert adapted["own_error"] <= moved["own_error"]


@pytest.mark.skipif(not os.environ.get("BRAIN_SLOW_TESTS"),
                    reason="three seeds, the whole curve (~3 min); set BRAIN_SLOW_TESTS=1")
def test_the_drop_and_recovery_hold_across_seeds():
    """Agency's drop with the body and its recovery by adapting, on three seeds; ownership above
    its control in the moved body and after adapting (it no longer drops with the body: the
    seeded test's docstring)."""
    drops, recoveries = [], []
    for seed in range(3):
        brain, cfg = _lived_brain(seed, 200)
        human = measure(brain, cfg, "human_adult")
        moved = measure(brain, cfg, ROBOT)
        Adaptation(brain, cfg, ROBOT, seed=10 + seed).run(200)
        adapted = measure(brain, cfg, ROBOT)
        drops.append((human["agency_auroc"] - moved["agency_auroc"],
                      moved["ownership_ratio"] / moved["ownership_shuffled"]))
        recoveries.append((adapted["agency_auroc"] - moved["agency_auroc"],
                           adapted["ownership_ratio"] / adapted["ownership_shuffled"],
                           adapted["agency_auroc"] - adapted["agency_shuffled"]))
    assert all(d[0] > 0.1 and d[1] > 2 for d in drops), drops
    assert all(r[0] > 0.1 and r[1] > 2 and r[2] > 0.1 for r in recoveries), recoveries


@pytest.mark.skipif(not os.environ.get("BRAIN_SLOW_TESTS"),
                    reason="two brains practised in both bodies (~3 min); set BRAIN_SLOW_TESTS=1")
def test_with_the_descriptor_one_brain_keeps_both_bodies(monkeypatch):
    """Lived in the human body, moved to the robot's, then practised in both: with the
    descriptor it predicts each body better than it did when that was its only one; with
    the descriptor blinded (every body reads as the human body) it can only average them:
    its summed error over the two is about 1.4 times higher (0.0013 against 0.0019 on this
    seed) and its ownership lower in each body. The gap was 2.7-3.1 times while its body
    sense carried its world's position and heading, where the robot's gait showed most.
    (Measured: docs/body-change.md, "one brain, two bodies".)"""
    def practised():
        brain, cfg = _lived_brain(0, 200)
        Adaptation(brain, cfg, ROBOT, seed=20).run(100)
        Adaptation(brain, cfg, ["human_adult", ROBOT], seed=30, beings=4).run(200)
        return {b: measure(brain, cfg, b) for b in ("human_adult", ROBOT)}

    seen = practised()
    with monkeypatch.context() as patch:
        human = bodies.HUMAN.vector()
        patch.setattr(bodies.BodyDescriptor, "vector", lambda self: list(human))
        blind = practised()
    error = {arm: sum(r["own_error"] for r in rows.values())
             for arm, rows in (("seen", seen), ("blind", blind))}
    assert error["seen"] < 0.8 * error["blind"], (seen, blind)
    assert all(seen[b]["ownership_ratio"] > blind[b]["ownership_ratio"] for b in seen), (seen, blind)
    assert all(r["ownership_ratio"] > 10 for r in seen.values()), seen


# ------------------------------------------------------------ the command line
def test_the_command_line_keeps_its_name_its_memory_and_its_self(tmp_path, capsys):
    from brain.embodiment.identity import Identity
    from brain.memory.people import PeopleMemory
    from brain.selfhood.self_model import SelfModel

    cfg = tiny()
    trainer = trainer_for(cfg)
    Life(trainer, fake_rooms(), guidance=0.5).run(2)
    path = tmp_path / "brain.pt"
    assert trainer.save(path)["saved"]
    Identity.load(path).give("Nova", "Owner", how="said in the world")
    life = SelfModel.load(path.with_name(path.name + ".self.json"))
    life.remember_self(kind="name", text="Owner gave me my name: Nova.")
    life.save(path.with_name(path.name + ".self.json"))
    memory = tmp_path / "memory"
    people = PeopleMemory(memory / "people")
    people.enrol_owner("Owner", appearance_vector=np.array([0.9, 0.1, 0.1, 0.85, 0.0]))
    people.enrol("Ingrid", appearance_vector=np.array([0.1, 0.2, 0.9, 0.80, 0.0]))
    people.save()
    journal = tmp_path / "journal.txt"
    out = tmp_path / "robot" / "brain.pt"
    out.parent.mkdir()
    code = main(["--checkpoint", str(path), "--to", ROBOT, "--adapt", "4", "--out", str(out),
                 "--journal", str(journal), "--memory", str(memory)])
    printed = capsys.readouterr().out
    assert code == 0, printed
    assert "ok  carried" in printed and "ok  identity: its name is Nova" in printed
    assert "ok  memory: files untouched; 2 people, 2/2 recognised by name, 2/2 by how" in printed
    assert "ok  self-predictions" in printed and "largest difference 0.00e+00" in printed
    assert Identity.load(out).name == "Nova"
    episodes = SelfModel.load(out.with_name(out.name + ".self.json")).autobiography
    assert [e.kind for e in episodes][-2:] == ["name", "body"]
    # Nothing ready-made about the change goes into the material its nights learn from.
    assert not journal.exists() or journal.read_text() == ""
    written = torch.load(out, weights_only=False)
    assert written["body"]["name"] == ROBOT and len(written["body_history"]) == 1
    from brain.config import read_config_sidecar
    assert read_config_sidecar(out).modalities == ("text", "scene", "depth")   # the robot's depth sense
    # the original is untouched; loading the new one gives a brain in the robot body
    assert "body" not in torch.load(path, weights_only=False)
    again = trainer_for(cfg)
    again.load(out)
    assert again.body_record["name"] == ROBOT
    # Asked again for the body it is in (./hbp up settles its body at every start): nothing written.
    kept = out.read_bytes()
    assert main(["--checkpoint", str(out), "--to", ROBOT]) == 0
    assert "already" in capsys.readouterr().out and out.read_bytes() == kept


def test_a_life_lives_on_in_the_body_its_checkpoint_records(tmp_path):
    """live_in_world: a newborn keeps the body it is born in; a life that has lived lives on in the
    body its checkpoint records (without --body, in that one), and another asked for is refused until
    the change of body is recorded (./hbp up makes it)."""
    import live_in_world as L
    from brain.embodiment import bodies

    def args(body=None):
        return SimpleNamespace(body=body, checkpoint=tmp_path / "life.pt")

    newborn = SimpleNamespace(body_record=None)
    L.keep_body(newborn, args(ROBOT), lived=False)
    assert newborn.body_record["name"] == ROBOT                      # born in the robot body, kept
    human_born = SimpleNamespace(body_record=None)
    L.keep_body(human_born, args(), lived=False)
    assert human_born.body_record is None                           # the human body needs no record
    robot = bodies.load(ROBOT).as_dict()
    told = args()
    L.keep_body(SimpleNamespace(body_record=robot), told, lived=True)
    assert told.body == ROBOT                                       # without --body: the one it records
    L.in_its_body(args(ROBOT), robot)
    with pytest.raises(SystemExit, match="in the human_adult body .* asked to live in the optimus_like body"):
        L.in_its_body(args(ROBOT), None)                            # lived human: change recorded first
    with pytest.raises(SystemExit, match="./hbp up makes it"):
        L.keep_body(SimpleNamespace(body_record=robot), args("human_adult"), lived=True)


def test_a_body_change_puts_no_thought_in_its_mouth(tmp_path):
    """The change is in its record as data; nothing first-person goes into its autobiography, and
    nothing ready-made into the journal its nights learn from (the journal is left untouched)."""
    from brain.embodiment import bodies
    from brain.embodiment.change_body import change_line, remember
    from brain.selfhood.self_model import SelfModel

    old, new = bodies.load("human_adult"), bodies.load(ROBOT)
    journal = tmp_path / "journal.txt"
    record = SelfModel()
    remember(record, old, new)
    assert not journal.exists()
    text = record.autobiography[-1].text
    assert text == change_line(old, new) and text.startswith("body change: ")
    assert "I am the same" not in text and "learning how it moves" not in text and "I have" not in text
