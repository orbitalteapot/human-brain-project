"""No dead parameters across a whole life: every kind of training it does, together.

The owner's standing rule is that every part of the brain has a real connection and a
purpose. The day's steps are held per configuration elsewhere (``test_modalities``,
``test_embodiment``, ``test_borrowed_senses``, ``test_language_donor``,
``test_robot_senses``). This file lives the rest of a life on one brain — the day, then
each phase of the night (consolidate, practice, connect, tune with growth, improve),
then practice and the policy's improve in conversation — and holds:

* every trainable parameter, the trainer's narrative cortex included, takes a gradient
  that is not all zero from some kind of training it does;
* what only the night makes is trained by the night that made it: a pathway formed at
  night, and a workspace layer grown at night, which the night's text steps never
  reach (``brain/agency/tuning.py`` trains it on the rows read as moments);
* every buffer the brain and its trainer hold is read by something, and the trainer
  holds a bank of negatives only for an objective the brain has;
* the legacy blocks (``modern_blocks=False``) train, causal narrative included, with no
  dead parameter.

Gradients are seen by a hook on every parameter (re-installed before every backward
pass, so parameters made during a phase are watched too), because the night zeroes
gradients itself between its steps.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import random
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_modalities import loaders_for, tiny, trainer_for  # noqa: E402

from brain import modalities  # noqa: E402

TOLD = [("What is a zebra?", "A zebra is a striped wild horse."),
        ("Why is the sky blue?", "Sunlight scatters off the air."),
        ("What is rain?", "Rain is water falling from clouds.")]


class Reach:
    """Which parameters took a gradient that was not all zero, and in which kind."""

    def __init__(self, holders):
        self.holders = holders
        self.kind = "?"
        self.hooked = {}            # id -> the parameter itself, so no id is reused
        self.reached = collections.defaultdict(set)

    def watch(self):
        for prefix, module in self.holders().items():
            for name, parameter in module.named_parameters():
                if id(parameter) not in self.hooked:
                    self.hooked[id(parameter)] = parameter
                    parameter.register_hook(self._hook(prefix + name))

    def _hook(self, name):
        def hook(grad):
            if bool((grad != 0).any()):
                self.reached[name].add(self.kind)
            return grad
        return hook

    def names(self):
        return [prefix + name for prefix, module in self.holders().items()
                for name, _ in module.named_parameters()]

    @contextlib.contextmanager
    def during(self, kind, monkeypatch):
        """Watch every parameter there is before each backward pass and each
        ``autograd.grad`` while ``kind`` runs."""
        self.kind = kind
        backward, grad = torch.autograd.backward, torch.autograd.grad

        def watched_backward(*args, **kwargs):
            self.watch()
            return backward(*args, **kwargs)

        def watched_grad(*args, **kwargs):
            self.watch()
            return grad(*args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(torch.autograd, "backward", watched_backward)
            patch.setattr(torch.autograd, "grad", watched_grad)
            self.watch()
            yield


@contextlib.contextmanager
def buffer_reads():
    """Every read of a registered buffer by attribute, per module instance."""
    counts = collections.Counter()
    original = nn.Module.__getattr__

    def getattr_(module, name):
        buffers = module.__dict__.get("_buffers")
        if buffers is not None and name in buffers:
            counts[(id(module), name)] += 1
        return original(module, name)

    nn.Module.__getattr__ = getattr_
    try:
        yield counts
    finally:
        nn.Module.__getattr__ = original


def buffers_of(holders):
    return {(f"{prefix}{path}.{name}" if path else f"{prefix}{name}"): (id(module), name)
            for prefix, holder in holders.items() if holder is not None
            for path, module in holder.named_modules() for name in module._buffers}


def night_material(root: Path):
    corpus = root / "text"
    (corpus / "learned").mkdir(parents=True)
    (corpus / "book_a.txt").write_text("the quick brown fox jumps over the lazy dog. " * 400)
    (corpus / "book_b.txt").write_text("all happy families are alike. " * 400)
    journal = corpus / "learned" / "journal.txt"
    rows = [(f"{q} ({day})", f"{a} I was told this on day {day}.")
            for day in range(12) for q, a in TOLD]
    journal.write_text("".join(f"{q}\n{a}\n\n" for q, a in rows))
    return journal, corpus


@pytest.mark.parametrize("made", ["text", "text,hearing,vision"])
def test_every_parameter_learns_from_some_kind_of_training_a_life_does(
        made, video_file, text_dir, speech_dir, tmp_path, monkeypatch):
    from brain.agency import improve as I
    from brain.agency import practice as P
    from brain.agency.mind import Instruments, Mind
    from brain.agency.sleep import sleep
    from brain.agency.tuning import Tuner, tune
    from brain.connectome_training import connection_round
    from brain.interface import InteractionSession

    cfg = tiny(made, text_tokens=256, learning_rate=1e-3)
    trainer = trainer_for(cfg)
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    model = trainer.model
    reach = Reach(lambda: {"": trainer.model, "narrative.": trainer.narrative})
    holders = {"": model, "narrative.": trainer.narrative, "target.": trainer.target,
               "audiovisual_queue.": trainer.audiovisual_queue,
               "grounding_queue.": trainer.grounding_queue}
    journal, corpus = night_material(tmp_path)
    common = dict(batch_size=2, max_forgetting=float("inf"), eval_windows=4)
    grown = []

    with buffer_reads() as reads:
        with reach.during("day", monkeypatch):
            loaders = loaders_for(cfg, video_file, text_dir, speech_dir)
            for _ in range(3):
                for source, loader in loaders.items():
                    trainer.step(source, next(iter(loader)))
        with reach.during("consolidate", monkeypatch):
            assert sleep(trainer, journal, corpus, max_steps=2, **common)["steps"] == 2
        with reach.during("practice", monkeypatch):
            report = P.practice_night(trainer, journal, corpus, minutes=0.5,
                                      logs=tmp_path / "brain.pt", seed=0, max_steps=2,
                                      config=P.PracticeConfig(items=12), **common)
            assert report["slept"]
        with reach.during("connect", monkeypatch):
            connection_round(trainer, journal, corpus, minutes=0.5, max_steps=3, since=0,
                             **common)
        with reach.during("tune", monkeypatch):
            from brain.agency import tuning

            original = tuning.grow
            monkeypatch.setattr(tuning, "grow", lambda t: grown.append(original(t)) or grown[-1])
            grew = tune(trainer, "grow", journal, corpus, max_steps=3, since=0, **common)
            assert grew["steps"] == 3 and len(grown) == 1
        with reach.during("improve", monkeypatch):
            settings = I.ImproveConfig(n=6, practice_items=8, examples=4, lived_items=3,
                                       max_steps=2, eval_windows=4)
            improver = I.Improver()
            improver.choose_means = lambda domain, feasible, temperature=1.0: ("practice", "test")
            with I.night_context(trainer, journal, corpus, checkpoint=tmp_path / "brain.pt",
                                 workspace=tmp_path / "workspace", tuner=Tuner(),
                                 config=settings, seed=0) as ctx:
                I.cycle(ctx, improver, 0.5)
        with reach.during("conversation", monkeypatch):
            session = InteractionSession(model, cfg, torch.device("cpu"), ear_backend="learned")
            mind = Mind(session, instruments=Instruments())
            material = P.Material(transcript=[("you", "the sky is blue because light scatters")],
                                  journal=TOLD,
                                  passages=["The old man walked slowly down the long road.",
                                            "She opened the window and looked at the rain."])
            P.practise(mind, P.practice_items(material, 6, random.Random(0)))
            for heard in ("hello", "what is rain?", "who are you?"):
                mind.turn(heard)
            assert mind.improve(minimum=1) is not None

    names = reach.names()
    dead = sorted(name for name in names if not reach.reached.get(name))
    assert not dead, dead[:20]
    assert any(name.startswith("narrative.") for name in names)
    # The policy's improve in conversation trains the policy.
    assert any("conversation" in reach.reached[n] for n in names if n.startswith("basal_ganglia."))
    # A layer grown at night learns in the round that decides whether it stays, and
    # stays only if held-out moments are better with it.
    index = grew["workspace_layers_tried"] - 1
    block = {f"prefrontal_cortex.workspace.layers.{index}.{name}"
             for name, _ in grown[0].block.named_parameters()}
    assert all("tune" in reach.reached[name] for name in block), sorted(block)
    assert grew["grew"] == (grew.get("lesion", 0.0) > 0.0)
    # Every buffer is read by something. (A grown block is a copy of the last layer, and
    # its rotary table came with it already computed: nothing needs to read it again.)
    copied = f"workspace.layers.{index}.attention.rotary.inverse_frequency"
    unread = sorted(name for name, key in buffers_of(holders).items()
                    if reads[key] == 0 and not name.endswith(copied))
    assert not unread, unread


def test_the_trainer_holds_a_bank_of_negatives_only_for_an_objective_it_has():
    for made in ("text", "text,hearing", "text,vision", "text,hearing,vision", "text,scene"):
        cfg = tiny(made)
        trainer = trainer_for(cfg)
        sees, hears = modalities.sees(cfg), modalities.hears(cfg)
        assert (trainer.audiovisual_queue is not None) == (sees and hears), made
        assert (trainer.grounding_queue is not None) == sees, made


@pytest.mark.parametrize("made", ["text", "text,hearing,vision"])
def test_the_legacy_blocks_train_with_no_dead_parameter(made, video_file, text_dir, speech_dir):
    """``modern_blocks=False`` exists so a run on the old architecture can finish: it must
    train — the narrative cortex's causal attention included — and every parameter must
    take gradient."""
    cfg = dataclasses.replace(tiny(made), modern_blocks=False)
    trainer = trainer_for(cfg)
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    model = trainer.model
    reached = {name: False for name, _ in model.named_parameters()}
    loaders = loaders_for(cfg, video_file, text_dir, speech_dir)
    for _ in range(3):
        for source, loader in loaders.items():
            model.zero_grad(set_to_none=True)
            metrics = trainer.step(source, next(iter(loader)))
            assert all(v == v for v in metrics.values() if isinstance(v, float)), source
            for name, parameter in model.named_parameters():
                if parameter.grad is not None and float(parameter.grad.abs().sum()) > 0:
                    reached[name] = True
    assert not [name for name, ok in reached.items() if not ok]


def test_the_legacy_narrative_cannot_see_the_future():
    """The legacy stack is causal when asked: a later event changes no earlier output."""
    from brain.regions._encoder import build_encoder

    cfg = dataclasses.replace(tiny("text"), modern_blocks=False, dropout=0.0)
    stack = build_encoder(cfg, 2, rotary=False).eval()
    events = torch.randn(1, 5, cfg.model_dim)
    changed = events.clone()
    changed[:, -1] += 1.0
    with torch.no_grad():
        before = stack(events, is_causal=True)
        after = stack(changed, is_causal=True)
    assert torch.allclose(before[:, :-1], after[:, :-1], atol=1e-6)
    assert not torch.allclose(before[:, -1], after[:, -1])


# ------------------------------------------------- parts no moment reads
def test_what_no_moment_reads_is_an_objective_that_shapes_what_it_does_read():
    """Three parts are trained but read by nothing in a moment (docs/brain-map.md): the
    association cortex's word-to-object binding, the cerebellum's slot dynamics and the
    hippocampus's recall heads. Each is kept as an auxiliary objective, for what its
    gradient does to the representations a moment *does* read: the grounding sends it
    into the object slots and the word tokens the workspace binds; slot dynamics into
    the slots, which must carry how things move; recall into the memory trace and the
    workspace it is updated from, which must keep what was seen, heard and said. (That
    the heads themselves learn is the test above.)"""
    import torch.nn.functional as F

    from brain.brain import Brain
    from brain.losses import masked_contrastive_loss

    cfg = tiny("text,hearing,vision")
    torch.manual_seed(0)
    brain = Brain(cfg).train()
    batch = 2

    def moment(memory=None):
        return brain.encode(
            video=torch.rand(batch, cfg.video_frames, 3, cfg.image_size, cfg.image_size),
            audio=torch.randn(batch, cfg.audio_samples) * 0.1,
            text=torch.randint(1, 200, (batch, cfg.text_tokens)),
            sensors=torch.zeros(batch, cfg.sensor_dim), telemetry=torch.zeros(batch, cfg.telemetry_dim),
            drives=torch.zeros(batch, cfg.drive_dim), age_fraction=torch.full((batch, 1), 0.5),
            language_gate=torch.ones(batch, 1), memory=memory, decode_visual=False)

    now = moment()
    later = moment(now["memory"])

    def reaches(loss):
        regions = ("visual_cortex", "language_cortex", "prefrontal_cortex", "hippocampus")
        named = [(region, p) for region in regions for p in getattr(brain, region).parameters()]
        grads = torch.autograd.grad(loss, [p for _, p in named], retain_graph=True, allow_unused=True)
        out = {region: 0.0 for region in regions}
        for (region, _), grad in zip(named, grads):
            if grad is not None:
                out[region] += float(grad.abs().sum())
        return out

    grounded = brain.association.ground_words_to_objects(now["slots_mean"], now["text_tokens"],
                                                         now["text_padding"])
    grounding = masked_contrastive_loss(
        brain.association.object_projector(grounded["grounded_utterance"]),
        brain.association.text_projector(now["text"]), torch.ones(batch, dtype=torch.bool),
        cfg.contrastive_temperature)
    binding = reaches(grounding)
    assert binding["visual_cortex"] > 0 and binding["language_cortex"] > 0, binding

    dynamics = reaches(F.smooth_l1_loss(brain.cerebellum.predict_slots(now["slots_last"], 1),
                                        later["slots_last"].detach()))
    assert dynamics["visual_cortex"] > 0, dynamics

    recall = reaches(F.smooth_l1_loss(brain.hippocampus.reconstruct_text(now["memory"]),
                                      now["text"].detach()))
    memory_cell = sum(float(g.abs().sum()) for g in torch.autograd.grad(
        F.smooth_l1_loss(brain.hippocampus.reconstruct_text(now["memory"]), now["text"].detach()),
        list(brain.hippocampus.memory_cell.parameters())))
    assert memory_cell > 0 and recall["prefrontal_cortex"] > 0, (memory_cell, recall)


# ------------------------------------------------------------------ dead knobs
def test_every_config_field_is_read_by_the_code():
    """A config field nothing reads is a knob applied nowhere (``prosody_weight`` was one
    for its whole life: the objective it named was weighted by a constant). Every field
    must be read, as an attribute or through ``getattr``, outside ``brain/config.py``.
    ``workspace_self_tokens`` is the exception: it is read by the config itself, and a
    test asserts it equals the self-system's token groups."""
    import ast

    from brain.config import Config

    root = Path(__file__).resolve().parent.parent
    used = set()
    files = [p for p in root.glob("*.py")] + [
        p for folder in ("brain", "world", "scripts") for p in (root / folder).rglob("*.py")]
    for path in files:
        if path == root / "brain" / "config.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute):
                used.add(node.attr)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                used.add(node.value)
    fields = {f.name for f in dataclasses.fields(Config)} - {"workspace_self_tokens"}
    assert not sorted(fields - used)


def test_the_prosody_weight_weights_the_prosody_objective():
    from brain.brain import Brain

    assert Brain(tiny("text,hearing", prosody_weight=0.2)).self_system.weights.prosody == 0.2
