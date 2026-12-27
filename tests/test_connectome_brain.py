"""New connections in the whole brain: silent until they learn, found where they help,
kept only when they do, pruned when they never come to matter.

The unit tests of the structure are in ``test_connectome.py``. These hold the brain to
its promises: a brain with nothing formed computes exactly what it did, and so does a
brain the moment a pathway forms; candidates are not parameters, formed pathways learn;
evidence is gathered in a training step; what formed survives a checkpoint and a
conversation; and the night's round, on a setting where one relation is known to
exist, forms a pathway from the right region, trains it and keeps it — and on a setting
where none exists forms nothing — within its minutes.
"""

from __future__ import annotations

import dataclasses
import sys
import time
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_sleep import journal, tiny, trainer  # noqa: E402,F401

from brain.agency.night import connect_phase  # noqa: E402
from brain.brain import Brain  # noqa: E402
from brain.config import Config  # noqa: E402
from brain.checkpoint import load_compatible  # noqa: E402
from brain.connectome_training import form, moments, pathway_step, prune, reading_gate  # noqa: E402
from brain.curriculum import Curriculum  # noqa: E402
from brain.data import MediaWindowDataset  # noqa: E402
from brain.memory import MindState  # noqa: E402
from brain.regions.connectome import anatomy, key  # noqa: E402
from brain.selfhood import InteroceptiveState  # noqa: E402
from brain.optim import adam_moments  # noqa: E402
from brain.training import LifespanTrainer  # noqa: E402

#: One pathway into every target, each from a source present in a media step.
EVERY_TARGET = ["reading->senses", "workspace->thalamus", "vision->hippocampus",
                "hearing->cerebellum", "prediction->basal_ganglia", "choice->hypothalamus",
                "reading->self", "drives->production"]


def _inputs(cfg, seed: int, batch: int = 2):
    g = torch.Generator().manual_seed(seed)
    return dict(
        video=torch.rand(batch, cfg.video_frames, 3, cfg.image_size, cfg.image_size, generator=g),
        audio=torch.randn(batch, cfg.audio_samples, generator=g) * 0.1,
        text=torch.randint(1, 256, (batch, cfg.text_tokens), generator=g),
        sensors=torch.zeros(batch, cfg.sensor_dim), telemetry=torch.zeros(batch, cfg.telemetry_dim),
        drives=torch.full((batch, cfg.drive_dim), 0.5), age_fraction=torch.full((batch, 1), 0.5),
        language_gate=torch.ones(batch, 1),
        interoception=InteroceptiveState().to_tensor(batch, torch.device("cpu"), torch.float32))


@torch.no_grad()
def _lived(brain, cfg, count: int = 3):
    """``count`` consecutive moments, memory and sources carried."""
    outputs, memory, previous = [], None, None
    for moment in range(count):
        out = brain.encode(memory=memory, previous=previous, **_inputs(cfg, moment))
        memory, previous = out["memory"], out.get("sources")
        outputs.append(out)
    return outputs


def _differ(a, b):
    return [k for k, v in b.items() if torch.is_tensor(v) and not torch.equal(a[k], v)]


def _awake(trainer):
    """Old enough to read (and to describe what it reads)."""
    trainer.curriculum.experience_seconds = trainer.cfg.target_experience_seconds * 0.9
    return trainer


# A relation known to exist: what it expects of the next moment (the hypothalamus'
# expected progress) must equal a fixed reading of what it READ a moment ago. Only a
# pathway from reading at t-1 carries that directly.
_DIRECTION = torch.nn.functional.normalize(torch.randn(64, generator=torch.Generator().manual_seed(7)), dim=0)


def related(trainer, states, tokens):
    loss = 0.0
    for t in range(1, len(states)):
        read = torch.nn.functional.layer_norm(states[t - 1]["text"].detach().float(), (64,))
        loss = loss + (states[t]["expected_progress"].float() - 2.0 * read @ _DIRECTION).pow(2).mean()
    return loss / (len(states) - 1)


def unrelated(trainer, states, tokens):
    """Errors that are pure noise: nothing at t-1 tells anything about them."""
    loss = 0.0
    for t in range(1, len(states)):
        noise = torch.randn(states[t]["expected_progress"].shape)
        loss = loss + (states[t]["expected_progress"].float() * noise).mean()
    return loss


ROUND = dict(since=0, batch_size=4, max_forgetting=0.05, eval_windows=8, evidence_batches=40)


# ------------------------------------------------------------------ exactness
def test_with_nothing_formed_it_computes_exactly_what_it_did(tiny):
    torch.manual_seed(0)
    with_connectome = Brain(tiny).eval()
    torch.manual_seed(0)
    without = Brain(dataclasses.replace(tiny, connectome=False)).eval()
    assert without.connectome is None
    # Building it drew nothing from the random stream: every region is the same.
    mine = {k: v for k, v in with_connectome.state_dict().items() if not k.startswith("connectome.")}
    assert mine.keys() == without.state_dict().keys()
    assert all(torch.equal(v, without.state_dict()[k]) for k, v in mine.items())
    for a, b in zip(_lived(with_connectome, tiny), _lived(without, tiny)):
        assert not _differ(a, b)
        assert set(a) == set(b)                   # and nothing new is even reported


def test_a_pathway_just_formed_changes_nothing_in_the_whole_brain(tiny, video_file):
    torch.manual_seed(0)
    brain = Brain(tiny).eval()
    before = _lived(brain, tiny)
    for name in EVERY_TARGET:
        brain.connectome.add(name, step=0, age=0.0)
    after = _lived(brain, tiny)
    for a, b in zip(after, before):
        assert not _differ(a, b)                  # bit-identical, every output
    assert after[1]["sources"] and "production_state" in after[1]

    # And a training step on the whole brain: the same loss to the last bit.
    losses = []
    for formed in (False, True):
        torch.manual_seed(1)
        trainer = _awake(LifespanTrainer(Brain(tiny), tiny, torch.device("cpu"), total_steps=50,
                                         curriculum=Curriculum(tiny)))
        if formed:
            form(trainer, EVERY_TARGET)
        batch = next(iter(DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=3),
                                     batch_size=2)))
        torch.manual_seed(2)
        losses.append(trainer.step("media", batch)["loss"])
    assert losses[0] == losses[1]


def test_candidates_are_not_parameters_and_the_anatomy_is_never_a_candidate(tiny):
    brain = Brain(tiny)
    connectome = brain.connectome
    assert not list(connectome.parameters())
    assert not any(name.startswith("connectome.") for name, _ in brain.named_parameters())
    for source, target in anatomy():
        assert key(source, target) not in connectome.candidates
    # The live picture's edges (``mindview.EDGES``) are the traced connections between
    # regions (``tests/test_interfaces_mind.py``), not this list: one pair of regions can
    # carry an existing connection and a different one the night may form — memory is
    # read by the self-loop (drawn), and a pathway from memory into the self's workspace
    # tokens is a candidate.
    assert len(connectome.candidates) > 40
    with pytest.raises(ValueError):
        connectome.add("memory->hippocampus", step=0, age=0.0)


# --------------------------------------------------------------- life training
def test_a_training_step_gathers_evidence_and_formed_pathways_learn(trainer, tiny, video_file):
    _awake(trainer)
    connectome = trainer.model.connectome
    loader = DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=3), batch_size=2)
    batch = next(iter(loader))
    assert trainer.steps % tiny.connectome_evidence_every == 0
    trainer.step("media", batch)
    assert float(connectome.evidence.max()) > 0          # sampled step: evidence gathered
    seen = connectome.evidence.clone()
    trainer.step("media", batch)                          # not sampled: nothing gathered
    assert torch.equal(connectome.evidence, seen)
    assert trainer.model._connectome_probe is None

    form(trainer, ["reading->hypothalamus"])
    pathway = connectome.pathways["reading->hypothalamus"]
    optimized = {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
    assert all(id(p) in optimized for p in pathway.parameters())
    assert all(id(p) in {id(q) for q in trainer._trainable} for p in pathway.parameters())
    for _ in range(3):
        trainer.step("media", batch)
    assert pathway.up.weight.abs().sum() > 0              # it learned
    assert connectome.measured["reading->hypothalamus"] > 0


def test_life_training_forms_and_prunes_on_its_clock(tiny, text_dir):
    from brain.data import TextCorpusDataset

    cfg = dataclasses.replace(tiny, connect_every=2)
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=50,
                              curriculum=Curriculum(cfg))
    connectome = trainer.model.connectome
    g = torch.Generator().manual_seed(0)
    mixing = torch.randn(cfg.model_dim, cfg.memory_dim, generator=g)
    for _ in range(80):                                   # evidence that reading would help
        read = torch.randn(16, cfg.model_dim, generator=g)
        connectome.observe({"reading": read, "workspace": torch.randn(16, cfg.model_dim, generator=g)},
                           {"hypothalamus": read @ mixing, "thalamus": torch.randn(16, cfg.model_dim, generator=g)})
    text = DataLoader(TextCorpusDataset(text_dir, cfg, sequence_length=2), batch_size=2)
    trainer.step("text", next(iter(text)))               # step 1: not on the clock
    assert not connectome.pathways
    trainer.step("text", next(iter(text)))               # step 2: forms
    assert list(connectome.pathways) == ["reading->hypothalamus"]
    optimized = {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
    assert all(id(p) in optimized for p in connectome.pathways.parameters())


# ----------------------------------------------------------------- persistence
def test_what_formed_survives_a_checkpoint_and_an_old_one_loads_with_none(trainer, tiny, tmp_path,
                                                                        video_file):
    _awake(trainer)
    form(trainer, ["reading->hypothalamus", "workspace->thalamus"])
    loader = DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=3), batch_size=2)
    batches = iter(loader)
    for _ in range(2):
        trainer.step("media", next(batches))
    path = tmp_path / "brain.pt"
    assert trainer.save(path)["saved"]
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert payload["connectome"]["pathways"] == ["reading->hypothalamus", "workspace->thalamus"]

    again = LifespanTrainer(Brain(tiny), tiny, torch.device("cpu"), total_steps=200,
                            curriculum=Curriculum(tiny))
    again.load(path)
    mine, theirs = trainer.model.connectome, again.model.connectome
    assert list(theirs.pathways) == list(mine.pathways)
    assert theirs.born == mine.born and theirs.events[-1].pathway == mine.events[-1].pathway
    for name in mine.pathways:
        for a, b in zip(mine.pathways[name].parameters(), theirs.pathways[name].parameters()):
            assert torch.equal(a, b)
            assert torch.equal(adam_moments(trainer.optimizer.state[a])[0],
                               adam_moments(again.optimizer.state[b])[0])
    assert torch.equal(mine.evidence, theirs.evidence)

    # Any loader that reads the weights (talk.py, chat.py, live.py) gets them too, and
    # /connections reads the history from the checkpoint.
    from brain.connectome_training import describe_connections

    bare = Brain(tiny)
    load_compatible(bare, payload["model"])
    assert list(bare.connectome.pathways) == list(mine.pathways)
    assert bare.connectome.born == mine.born
    described = describe_connections(bare, path)
    assert "reading->hypothalamus" in described and "[formed]" in described

    # A checkpoint from before the connectome: none formed, nothing fails.
    old = dict(payload)
    old.pop("connectome")
    old["model"] = {k: v for k, v in payload["model"].items() if not k.startswith("connectome.")}
    old.pop("optimizer")
    torch.save(old, tmp_path / "old.pt")
    fresh = LifespanTrainer(Brain(tiny), tiny, torch.device("cpu"), total_steps=200,
                            curriculum=Curriculum(tiny))
    fresh.load(tmp_path / "old.pt")
    assert not fresh.model.connectome.pathways


def test_a_conversation_carries_the_previous_moment(tiny, tmp_path):
    from brain.interface import InteractionSession

    torch.manual_seed(0)
    brain = Brain(tiny).eval()
    brain.connectome.add("reading->production", step=0, age=0.0)
    with torch.no_grad():
        brain.connectome.pathways["reading->production"].up.weight.normal_(0, 0.1)
        # The default mode also writes into speech's state, live from birth in a new brain
        # (docs/brain-anatomy.md), with the insula's feeling and the felt state beside it; quieted
        # here, as in a life that gained them, to see the pathway.
        brain.default_mode.to_speech.weight.zero_()
        for layer in (brain.default_mode.feeling, brain.default_mode.interoceptive):
            last = layer if isinstance(layer, torch.nn.Linear) else layer[-1]
            last.weight.zero_()
            last.bias.zero_()
    session = InteractionSession(brain, tiny, torch.device("cpu"), ear_backend="learned",
                                 state_path=tmp_path / "mind.state")
    first = session.perceive("hello there")
    # A first moment carries nothing: speech's state is memory's readout.
    assert torch.equal(first["production_state"], first["memory_latent"])
    assert set(session.state.sources) >= {"reading"}
    second = session.respond("how are you")
    assert second["reply"] is not None
    assert "production_state" in session.last_outputs
    assert session.model.connectome.measured["reading->production"] > 0
    session.save()
    restored = MindState.load(tmp_path / "mind.state")
    assert torch.equal(restored.sources["reading"], session.state.sources["reading"].cpu())


def test_the_picture_draws_what_formed(tiny):
    from test_mind_round2 import make_mind

    from brain.interface.mindview import MindView

    mind = make_mind(tiny)
    view = MindView(session=mind.session, mind=mind)
    assert view.snapshot()["connections"]["formed"] == []
    mind.session.model.connectome.add("reading->hypothalamus", step=5, age=0.0)
    mind.turn("hello")
    mind.turn("and again")
    formed = view.snapshot()["connections"]["formed"]
    assert formed[0]["name"] == "reading->hypothalamus"
    assert formed[0]["from"] == "language_cortex" and formed[0]["to"] == ["hypothalamus"]
    assert formed[0]["born"] == 5
    page = (Path(__file__).resolve().parent.parent / "brain" / "interface" / "static" / "mind.html").read_text()
    assert "snap.connections" in page and "stroke-dasharray" in page
    view.close()


# ------------------------------------------------------------------- the night
def test_a_known_useful_pathway_forms_trains_and_is_kept(trainer, journal, text_dir):
    _awake(trainer)
    report = trainer.connection_round(journal, text_dir, minutes=1.0, max_steps=20,
                                      objective=related, **ROUND)
    print(report["summary"])
    assert report["tried"] and report["kept"]
    assert report["formed"] == report["tried"]
    for name in report["formed"]:
        source, target = name.split("->")
        assert source == "reading"                        # the region that carries it
        assert report["evidence"][name] >= 3.0
        assert report["lesion"][name] > 0.0               # held out: worse without it
        assert name in trainer.model.connectome.pathways
    assert report["moments_after"] < report["moments_before"]
    assert report["minutes"] < 1.0


def test_an_unrelated_setting_forms_nothing(trainer, journal, text_dir):
    _awake(trainer)
    report = trainer.connection_round(journal, text_dir, minutes=1.0, max_steps=20,
                                      objective=unrelated, **ROUND)
    print(report["summary"])
    assert report["tried"] == [] and not trainer.model.connectome.pathways
    assert report["evidence_batches"] == ROUND["evidence_batches"]
    assert max(trainer.model.connectome.scores().values()) < trainer.model.connectome.threshold
    assert not report["kept"]


def test_a_pathway_that_never_mattered_is_pruned(trainer, journal, text_dir):
    _awake(trainer)
    connectome = trainer.model.connectome
    connectome.mature_after = 5
    form(trainer, ["narrative->basal_ganglia"])           # nothing tonight reaches it
    report = trainer.connection_round(journal, text_dir, minutes=1.0, max_steps=12,
                                      objective=related, **ROUND)
    print(report["summary"])
    assert "narrative->basal_ganglia" in report["pruned"]
    assert "narrative->basal_ganglia" not in connectome.pathways
    assert connectome.events[-1].kind in ("pruned",) or any(
        e.kind == "pruned" and e.pathway == "narrative->basal_ganglia" for e in connectome.events)
    optimized = {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
    assert all(id(p) in optimized for p in connectome.parameters())
    assert len(optimized) == len({id(p) for p in trainer._trainable})


def test_an_undone_round_takes_its_pathways_out(trainer, journal, text_dir):
    """The guard refuses the round (any forgetting at all is too much here): every
    pathway formed tonight goes, its parameters with it."""
    _awake(trainer)
    params_before = sum(len(g["params"]) for g in trainer.optimizer.param_groups)
    report = trainer.connection_round(journal, text_dir, minutes=1.0, max_steps=6,
                                      objective=related, **{**ROUND, "max_forgetting": -1.0})
    print(report["summary"])
    assert report["tried"] and report["undone"] == report["tried"] and not report["formed"]
    assert not trainer.model.connectome.pathways and not report["kept"]
    assert sum(len(g["params"]) for g in trainer.optimizer.param_groups) == params_before
    assert all(e.kind == "undone" for e in trainer.model.connectome.events[-len(report["tried"]):])


def test_the_nights_connect_phase_finishes_within_its_minutes(trainer, journal, text_dir):
    _awake(trainer)
    run = connect_phase(trainer, journal, text_dir, since=0, batch_size=4, max_forgetting=0.05,
                        eval_windows=8, objective=related)
    assert run is not None
    minutes = 0.2
    started = time.monotonic()
    result = run(minutes)
    took = (time.monotonic() - started) / 60.0
    print(result["summary"], f"({took * 60:.1f} s of {minutes * 60:.0f})")
    assert took <= minutes * 1.1
    assert result["summary"] and isinstance(result["kept"], bool)
    assert result["steps"] > 0


def test_it_does_not_read_before_it_can(trainer, journal, text_dir):
    assert reading_gate(trainer) == 0.0                   # a newborn
    report = trainer.connection_round(journal, text_dir, minutes=0.5, **ROUND)
    assert "cannot read yet" in report["summary"] and not report["kept"]


def test_a_pathway_step_moves_only_the_pathways(trainer):
    _awake(trainer)
    form(trainer, ["reading->hypothalamus"])
    others = {n: p.detach().clone() for n, p in trainer.model.named_parameters()
              if not n.startswith("connectome.")}
    steps, lr = trainer.steps, trainer.scheduler.get_last_lr()
    tokens = torch.randint(1, 256, (4, 3, trainer.cfg.text_tokens))
    metrics = pathway_step(trainer, tokens, reading_gate(trainer), related)
    assert metrics["moments"] > 0
    pathway = trainer.model.connectome.pathways["reading->hypothalamus"]
    assert pathway.up.weight.abs().sum() > 0
    assert all(torch.equal(p, others[n]) for n, p in trainer.model.named_parameters()
               if not n.startswith("connectome."))
    assert trainer.steps == steps and trainer.scheduler.get_last_lr() == lr
    loss, _, _ = moments(trainer, tokens, reading_gate(trainer))
    assert torch.isfinite(loss)
    assert prune(trainer) == []                           # far too young to judge


# ------------------------------------------------------- senses on other machines
@pytest.mark.parametrize("micro_batches", [1, 2])
def test_with_senses_elsewhere_formed_pathways_compute_the_same_step(monkeypatch, micro_batches):
    """Region-parallel training (``--split``): the previous moment's sources are cut into
    micro-batches like every input, pathways into the senses' context reach the context
    sent to them, and the step is the single machine's (``test_region_parallel``)."""
    import test_region_parallel as harness

    built = harness.brain

    def with_pathways(cfg, deterministic=False):
        model = built(cfg, deterministic)
        generator = torch.Generator().manual_seed(11)
        for name in ("reading->senses", "workspace->thalamus", "choice->hypothalamus",
                     "reading->production", "hearing->cerebellum"):
            model.connectome.add(name, step=0, age=0.0)
            up = model.connectome.pathways[name].up.weight
            up.data = torch.randn(up.shape, generator=generator) * 0.05
        return model

    monkeypatch.setattr(harness, "brain", with_pathways)
    split = ("visual_cortex", "auditory_cortex")
    detached = harness.Run("detached", split, deterministic=True)
    apart = harness.Run("split", split, micro_batches=micro_batches, deterministic=True)
    assert apart.metrics["loss"] == pytest.approx(detached.metrics["loss"], rel=1e-6)
    scale = max(g.abs().max().item() for g in detached.grads.values())
    pathway_grads = [n for n in detached.grads if n.startswith("connectome.pathways.")]
    assert len(pathway_grads) >= 10
    for name, grad in detached.grads.items():
        assert harness.same(grad, apart.grads[name], scale), name


def test_the_night_forms_nothing_its_moments_never_reached(trainer, journal, text_dir):
    """Evidence from the day for a sense's pathway (vision is absent with the eyes
    closed) does not form it at night: it could be neither trained nor measured."""
    _awake(trainer)
    connectome = trainer.model.connectome
    g = torch.Generator().manual_seed(0)
    mixing = torch.randn(trainer.cfg.model_dim, trainer.cfg.memory_dim, generator=g)
    for _ in range(80):
        seen = torch.randn(16, trainer.cfg.model_dim, generator=g)
        connectome.observe({"vision": seen}, {"hypothalamus": seen @ mixing})
    assert connectome.scores()["vision->hypothalamus"] > connectome.threshold
    report = trainer.connection_round(journal, text_dir, minutes=1.0, max_steps=6,
                                      objective=unrelated, **ROUND)
    assert "vision->hypothalamus" not in report["tried"]
    assert "vision->hypothalamus" not in connectome.pathways


# ------------------------------------------------------------ made with text alone
def test_a_sense_it_was_made_without_is_neither_a_source_nor_fed(tiny):
    """``cfg.modalities``: an absent sense has no region, so no pathway may come from
    it, and the senses' context exists only while some sense perceives in it."""
    import types

    from brain.regions.connectome import for_brain

    def made_with(*modalities):
        return for_brain(types.SimpleNamespace(**{**dataclasses.asdict(tiny), "modalities": modalities}))

    text = made_with("text")
    assert "vision" not in text.sources and "hearing" not in text.sources
    assert "senses" not in text.targets
    assert not any(n.startswith(("vision->", "hearing->")) or n.endswith("->senses")
                   for n in text.candidates)
    hearing = made_with("text", "hearing")
    assert "hearing" in hearing.sources and "vision" not in hearing.sources
    assert "senses" in hearing.targets
    every = made_with("text", "hearing", "vision")
    assert len(text.candidates) < len(hearing.candidates) < len(every.candidates)
    # Evidence survives gaining a sense, row by row by name.
    g = torch.Generator().manual_seed(0)
    for _ in range(60):
        read = torch.randn(16, tiny.model_dim, generator=g)
        text.observe({"reading": read}, {"hypothalamus": read @ torch.ones(tiny.model_dim, tiny.memory_dim)})
    every.load_statistics(text.state()["statistics"])
    assert every.scores()["reading->hypothalamus"] == pytest.approx(text.scores()["reading->hypothalamus"])


TEXT_ALONE = "modalities" in {f.name for f in dataclasses.fields(Config)}


@pytest.mark.skipif(not TEXT_ALONE, reason="this brain cannot be made without senses yet")
def test_a_brain_made_with_text_alone_forms_and_keeps_connections(tiny, journal, text_dir):
    """Text alone is the main intended brain: nothing formed and just formed both compute
    exactly what it did, and the night's round forms, trains and keeps a pathway."""
    cfg = dataclasses.replace(tiny, modalities=("text",))
    torch.manual_seed(0)
    brain = Brain(cfg).eval()
    torch.manual_seed(0)
    plain = Brain(dataclasses.replace(cfg, connectome=False)).eval()
    assert "vision" not in brain.connectome.sources and "senses" not in brain.connectome.targets

    @torch.no_grad()
    def lived(model):
        outputs, memory, previous = [], None, None
        for moment in range(3):
            inputs = _inputs(cfg, moment)
            inputs.update(video=None, audio=None)
            out = model.encode(memory=memory, previous=previous, **inputs)
            memory, previous = out["memory"], out.get("sources")
            outputs.append(out)
        return outputs

    reference = lived(plain)
    for a, b in zip(lived(brain), reference):
        assert not _differ(a, b) and set(a) == set(b)
    for target in brain.connectome.targets:
        brain.connectome.add(f"reading->{target}" if f"reading->{target}" in brain.connectome.candidates
                             else next(n for n in brain.connectome.candidates if n.endswith("->" + target)),
                             step=0, age=0.0)
    for a, b in zip(lived(brain), reference):
        assert not _differ(a, b)

    torch.manual_seed(0)
    trainer = _awake(LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=200,
                                     curriculum=Curriculum(cfg)))
    report = trainer.connection_round(journal, text_dir, minutes=1.0, max_steps=20,
                                      objective=related, **ROUND)
    print(report["summary"])
    assert report["formed"] and report["kept"]
    assert all(name.startswith("reading->") and report["lesion"][name] > 0 for name in report["formed"])

    # Its life is reading in order: a pathway into every target it has learns there.
    from brain.data import LivedReadingDataset

    torch.manual_seed(0)
    trainer = _awake(LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=50,
                                     curriculum=Curriculum(cfg)))
    formed = form(trainer, ["reading->hippocampus", "workspace->thalamus", "reading->cerebellum",
                            "prediction->basal_ganglia", "choice->hypothalamus", "reading->self",
                            "drives->production"])
    assert {n.split("->")[1] for n in formed} == set(trainer.model.connectome.targets)
    loader = DataLoader(LivedReadingDataset(text_dir, cfg, sequence_length=3), batch_size=2)
    reached = set()
    for _ in range(3):
        trainer.model.zero_grad(set_to_none=True)
        trainer.step("media", next(iter(loader)))
        reached |= {n for n, p in trainer.model.connectome.named_parameters()
                    if p.grad is not None and float(p.grad.abs().sum()) > 0}
    assert reached == {n for n, _ in trainer.model.connectome.named_parameters()}
