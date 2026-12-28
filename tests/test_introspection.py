"""Introspection: trained on some kinds of disturbance, felt, and judged on others.

Each guarantee is pinned in a form that fails if it stops holding:

* training plants the battery's own perturbations (one definition), only in the rows
  drawn, only in a stream that carries something, never in place, never ``foreign`` by
  default, and labels micro-batched encodes row for row;
* the head's loss reaches the core, and the head is trained even with the rate at 0;
* its probability is an interoceptive channel, carried into the next moment;
* a checkpoint from before loads, and the new channel has exactly no effect on what it
  perceives — nor does the new head cost any other parameter its optimizer moments;
* the battery reports kinds the brain was trained on apart from kinds it never met, and
  only the second can pass.
"""

from __future__ import annotations

import dataclasses
import random
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))

from brain.brain import Brain  # noqa: E402
from brain.checkpoint import (  # noqa: E402
    ADDED_SINCE,
    QUIET_FOR_A_LIFE,
    layout_before,
    load_compatible,
    seed_self_cortex,
)
from brain.config import PERTURBATION_KINDS, Config, read_config_sidecar, write_config_sidecar  # noqa: E402
from brain.curriculum import Curriculum  # noqa: E402
from brain.data import MediaWindowDataset  # noqa: E402
from brain.eval import perturbation  # noqa: E402
from brain.eval.awareness import (  # noqa: E402
    InjectionTrial, awareness_lines, injection_awareness, trained_kinds)
from brain.eval.perturbation import KINDS, STREAM_ARGUMENT, STREAMS, Planting, streams_of  # noqa: E402
from brain.eval.selfhood import ABOVE, INSUFFICIENT  # noqa: E402
from brain.interface import InteractionSession  # noqa: E402
from brain.selfhood import CHANNEL_INDEX, CHANNELS, InteroceptiveEncoder, InteroceptiveState  # noqa: E402
from brain.selfhood.introspection import Introspection, introspection_loss  # noqa: E402
from brain.training import LifespanTrainer  # noqa: E402

DISTURBANCE = CHANNEL_INDEX["disturbance"]
COLUMN = InteroceptiveEncoder.GROUPS["condition"].index("disturbance")
CONDITION = "insula.encoder.projections.condition.0.weight"


@pytest.fixture(scope="module")
def tiny() -> Config:
    return dataclasses.replace(
        Config(), model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", sequence_length=3,
        negative_queue_size=64, warmup_steps=2, lifetime_experience_hours=1.0,
    )


def trainer_for(cfg: Config, seed: int = 0) -> LifespanTrainer:
    torch.manual_seed(seed)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=50,
                              curriculum=Curriculum(cfg))
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    return trainer


# ------------------------------------------------------------------ config
def test_the_config_names_the_perturbations_there_are_and_holds_foreign_out(tmp_path):
    assert PERTURBATION_KINDS == KINDS
    cfg = Config()
    assert cfg.introspection_kinds == ("noise", "amplify") and "foreign" not in cfg.introspection_kinds
    assert 0.0 < cfg.introspection_rate < 1.0
    write_config_sidecar(cfg, tmp_path / "brain.pt")             # JSON gives a list back
    assert read_config_sidecar(tmp_path / "brain.pt") == cfg
    assert dataclasses.replace(cfg, introspection_kinds="noise, foreign").introspection_kinds == \
        ("noise", "foreign")                                      # as an override gives it
    with pytest.raises(ValueError, match="among"):
        dataclasses.replace(cfg, introspection_kinds=("static",))
    with pytest.raises(ValueError, match="between 0 and 1"):
        dataclasses.replace(cfg, introspection_rate=1.5)
    assert trained_kinds(cfg) == ("noise", "amplify")
    assert trained_kinds(dataclasses.replace(cfg, introspection_rate=0.0)) == ()


# ------------------------------------------------------------------ planting
class Workspace(nn.Module):
    """Stands in for the prefrontal cortex: returns what it was given."""

    def forward(self, slots, audio_frames, text_tokens, sensor=None, brainstem=None,
                memory_tokens=None, **_):
        return {"slots": slots, "audio_frames": audio_frames, "text_tokens": text_tokens,
                "memory_tokens": memory_tokens}


def streams(batch=6, silent=()):
    out = {argument: torch.randn(batch, 3, 8) for argument in STREAM_ARGUMENT.values()}
    for stream in silent:
        out[STREAM_ARGUMENT[stream]].zero_()
    return out


def test_only_the_rows_drawn_are_perturbed_in_one_stream_and_never_in_place():
    generator = torch.Generator().manual_seed(0)
    planting = Planting.draw(6, 0.5, ("noise", "amplify"), (0.5, 1.0), generator)
    planting.planted = torch.tensor([True, False, True, False, True, False])
    planting.kinds = ["noise", "", "amplify", "", "noise", ""]
    planting.strengths = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]
    module, given = Workspace(), streams()
    kept = {k: v.clone() for k, v in given.items()}
    with planting.planted_in(module):
        seen = module(**given)
    assert not module._forward_pre_hooks                       # removed after
    for k in given:
        assert torch.equal(given[k], kept[k]), "perturbed in place"
    for row in range(6):
        moved = [s for s in STREAMS if not torch.equal(seen[STREAM_ARGUMENT[s]][row],
                                                       kept[STREAM_ARGUMENT[s]][row])]
        if planting.planted[row]:
            assert moved == [STREAMS[int(planting.stream[row])]]
        else:
            assert moved == [] and int(planting.stream[row]) == -1
    assert planting.perturbed.tolist() == planting.planted.tolist()


def test_a_silent_stream_is_never_where_a_perturbation_is_said_to_be():
    """A closed language gate or an empty memory reads as zeros: perturbing it changes
    nothing, so it must never be labelled as the stream that was disturbed."""
    generator = torch.Generator().manual_seed(1)
    module = Workspace()
    planting = Planting.draw(64, 1.0, ("noise", "amplify"), (0.5, 1.0), generator)
    with planting.planted_in(module):
        module(**streams(64, silent=("reading", "memory")))
    chosen = {STREAMS[int(s)] for s in planting.stream}
    assert chosen <= {"vision", "hearing"} and planting.perturbed.all()
    nothing = Planting.draw(4, 1.0, ("amplify",), (1.0, 1.0), generator)
    with nothing.planted_in(module):
        module(**streams(4, silent=STREAMS))
    assert not nothing.perturbed.any()                         # nothing live: labelled clean


def test_a_brain_is_only_perturbed_in_the_streams_it_has():
    """A brain built without some senses (``Config.modalities``) has fewer streams; a
    text-only one reads and remembers. Planting never touches a stream it lacks, even
    when something arrives there, and labels index its own streams."""
    class Cfg:
        modalities = ("text",)

    assert streams_of(Cfg) == ("reading", "memory")
    Cfg.modalities = ("text", "hearing")
    assert streams_of(Cfg) == ("hearing", "reading", "memory")
    assert streams_of(Config()) == STREAMS                 # every sense, the default
    own = ("reading", "memory")
    planting = Planting.draw(32, 1.0, ("noise", "amplify"), (1.0, 1.0),
                             torch.Generator().manual_seed(6), streams=own)
    module, given = Workspace(), streams(32)
    with planting.planted_in(module):
        seen = module(**given)
    assert planting.perturbed.all() and set(planting.stream.tolist()) == {0, 1}
    for absent in ("vision", "hearing"):
        argument = STREAM_ARGUMENT[absent]
        assert torch.equal(seen[argument], given[argument])


def test_a_text_only_brain_has_a_sense_of_disturbance_over_its_own_streams(tiny):
    """The main intended setup: a brain that only reads. Its head names reading or
    memory, and the channel is felt in conversation. (Runs where ``Config`` has
    ``modalities``, the optional senses.)"""
    if "modalities" not in {f.name for f in dataclasses.fields(Config)}:
        pytest.skip("this tree has no optional senses (Config.modalities)")
    cfg = dataclasses.replace(tiny, modalities=("text",))
    assert streams_of(cfg) == ("reading", "memory")
    torch.manual_seed(0)
    brain = Brain(cfg)
    assert brain.self_system.introspection.streams == 2
    assert brain.self_system.introspection.head[-1].out_features == 3
    session = InteractionSession(brain.eval(), cfg, torch.device("cpu"), ear_backend="learned")
    session.perceive("hello there")
    state = session.self_observation["state"]
    assert 0.0 <= state.disturbance <= 1.0
    assert float(session.state.interoception[0, DISTURBANCE]) == pytest.approx(state.disturbance)


def test_foreign_is_never_drawn_by_default_and_rate_zero_plants_nothing():
    generator = torch.Generator().manual_seed(2)
    kinds = Config().introspection_kinds
    drawn = set()
    for _ in range(50):
        planting = Planting.draw(8, 0.5, kinds, (0.25, 1.5), generator)
        drawn |= {k for k in planting.kinds if k}
        assert all(0.25 <= s <= 1.5 for s, p in zip(planting.strengths, planting.planted) if p)
    assert drawn == {"noise", "amplify"}
    assert not Planting.draw(8, 0.0, kinds, (0.25, 1.5), generator).planted.any()


def test_foreign_in_training_takes_another_rows_content():
    generator = torch.Generator().manual_seed(3)
    planting = Planting.draw(4, 1.0, ("foreign",), (1.0, 1.0), generator)
    module, given = Workspace(), streams(4)
    with planting.planted_in(module):
        seen = module(**given)
    for row in range(4):
        argument = STREAM_ARGUMENT[STREAMS[int(planting.stream[row])]]
        others = [given[argument][o] for o in range(4) if o != row]
        assert any(torch.equal(seen[argument][row], o) for o in others)


def test_training_on_foreign_when_asked_keeps_it_out_of_recall(tiny, video_file, monkeypatch):
    """``foreign`` trains only when named. Its rows were shown content the senses did
    not deliver, so memory is not asked to recall what they delivered."""
    import brain.training as training

    cfg = dataclasses.replace(tiny, introspection_rate=1.0, introspection_kinds=("foreign",))
    trainer = trainer_for(cfg)
    masks = []
    original = training.masked_reconstruction_loss

    def spy(prediction, target, mask):
        masks.append(mask.clone())
        return original(prediction, target, mask)

    monkeypatch.setattr(training, "masked_reconstruction_loss", spy)
    loader = iter(DataLoader(MediaWindowDataset(video_file, cfg, sequence_length=3), batch_size=2))
    metrics = trainer.step("media", next(loader))
    assert metrics["introspection_planted"] == 1.0
    assert all(torch.isfinite(torch.tensor(v)) for k, v in metrics.items() if isinstance(v, float))
    assert masks and not any(bool(m.any()) for m in masks)   # every row foreign: none recalled


def test_a_micro_batched_encode_is_labelled_row_for_row():
    """Senses trained elsewhere encode the batch a micro-batch at a time; the hook is
    called once per micro-batch and must label the batch's rows, not the slice's."""
    given = streams(6)
    whole = Planting.draw(6, 0.6, ("noise", "amplify"), (1.0, 1.0), torch.Generator().manual_seed(4))
    parts = Planting.draw(6, 0.6, ("noise", "amplify"), (1.0, 1.0), torch.Generator().manual_seed(4))
    module = Workspace()
    with whole.planted_in(module):
        all_at_once = module(**given)
    with parts.planted_in(module):
        first = module(**{k: v[:4] for k, v in given.items()})
        second = module(**{k: v[4:] for k, v in given.items()})
    assert torch.equal(whole.stream, parts.stream) and whole.perturbed.any()
    for argument in STREAM_ARGUMENT.values():
        assert torch.allclose(all_at_once[argument], torch.cat([first[argument], second[argument]]))


def test_the_battery_and_training_plant_the_same_thing():
    """One definition: the battery's noise on a row is training's noise on that row."""
    value = torch.randn(1, 3, 8)
    battery = perturbation.perturb(value, "noise", 0.7, torch.Generator().manual_seed(5))
    again = perturbation.perturb(value, "noise", 0.7, torch.Generator().manual_seed(5))
    assert torch.equal(battery, again) and not torch.equal(battery, value)
    assert torch.equal(perturbation.perturb(value, "amplify", 0.5, None), value * 1.5)
    assert perturbation.perturb(value, "foreign", 1.0, torch.Generator(), ()) is None


# ------------------------------------------------------------------ the head
def test_a_new_head_starts_feeling_nothing_off_and_learns_from_one_softmax():
    head = Introspection(memory_dim=16, streams=4)
    out = head(torch.zeros(5, 16))
    assert torch.allclose(out["disturbance"], torch.full((5,), 0.0474), atol=0.01)
    # A clean moment trains every output, the stream logits included: nothing is dead
    # with the rate at 0.
    head.zero_grad()
    introspection_loss(head(torch.randn(5, 16)), torch.zeros(5, dtype=torch.bool),
                       torch.zeros(5, dtype=torch.long)).backward()
    last = head.head[-1].weight.grad
    assert last is not None and bool((last.abs().sum(dim=1) > 0).all())


def test_the_head_reads_features_on_their_own_running_scale():
    """Identity until it has seen anything; learned only while training; one row reads
    as it would in a batch; and float32 inside a bf16 brain."""
    from brain.selfhood.introspection import RunningStandardiser

    scale = RunningStandardiser(3)
    x = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
    assert torch.equal(scale.eval()(x), x)
    assert torch.equal(scale.train()(x), x)          # a batch is never scaled by itself
    for _ in range(400):
        scale(torch.randn(8, 3) * torch.tensor([1.0, 2.0, 0.5]) + torch.tensor([5.0, -3.0, 0.0]))
    scale.eval()
    frozen = {n: b.clone() for n, b in scale.named_buffers()}
    batch = scale(torch.tensor([[5.0, -3.0, 0.0], [6.0, -1.0, 0.5]]))
    assert all(torch.equal(b, frozen[n]) for n, b in scale.named_buffers())   # eval: no update
    assert torch.allclose(batch[1:], scale(torch.tensor([[6.0, -1.0, 0.5]])))
    assert batch[1].abs().sub(1.0).abs().max() < 0.3                       # one spread each
    scale.to(dtype=torch.bfloat16)
    assert all(b.dtype == torch.float32 for b in scale.buffers())
    # A feature that has hardly varied is not amplified past GAIN times the typical spread.
    flat = RunningStandardiser(3).train()
    for _ in range(400):
        flat(torch.randn(8, 3) * torch.tensor([1.0, 1.0, 1e-5]))
    gain = flat.eval()(torch.tensor([[0.0, 0.0, 1.0]]))[0, 2]
    typical = float((flat.square - flat.mean.pow(2)).mean().sqrt())
    assert float(gain) * typical == pytest.approx(RunningStandardiser.GAIN, rel=1e-3)


@pytest.mark.parametrize("masked", [False, True])
def test_a_running_scale_held_over_micro_batches_scales_and_learns_as_the_whole_batch(masked):
    """A step encoded a micro-batch at a time (senses on other machines) scales each by what the
    running scale knew before the step and takes the whole batch in once, after the last, as one
    machine does with the whole batch: the second micro-batch is not scaled by statistics the
    first already moved (it was, and the default mode's read of the felt state then had another
    gradient on two machines than on one)."""
    from brain.selfhood.introspection import RunningStandardiser

    g = torch.Generator().manual_seed(3)
    warm = torch.randn(30, 6, 4, generator=g) * 2.0 + 0.5
    x = torch.randn(6, 5, 4, generator=g) * 3.0 - 1.0
    mask = torch.rand(6, 5, generator=g) > 0.3 if masked else None
    whole, apart = RunningStandardiser(4).train(), RunningStandardiser(4).train()
    for batch in warm:                                  # both have seen the same before the step
        whole(batch)
        apart(batch)
    expected = whole(x, mask=mask)
    with apart.held():
        got = torch.cat([apart(x[:2], mask=None if mask is None else mask[:2]),
                         apart(x[2:], mask=None if mask is None else mask[2:])])
    assert torch.allclose(got, expected, atol=1e-6)
    for name in ("mean", "square", "seen"):
        assert torch.allclose(getattr(apart, name), getattr(whole, name), atol=1e-6), name
    # Unheld, it learns from each batch as it comes, as before.
    before = apart.mean.clone()
    apart(x)
    assert not torch.equal(apart.mean, before)


def test_the_head_does_not_change_how_any_other_part_of_a_new_brain_starts(tiny, monkeypatch):
    torch.manual_seed(0)
    with_head = Brain(tiny).state_dict()
    import brain.regions.cingulate as cingulate

    class Nothing(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    monkeypatch.setattr(cingulate, "Introspection", Nothing)
    torch.manual_seed(0)
    without = Brain(tiny).state_dict()
    head = "anterior_cingulate.introspection."
    assert set(with_head) - set(without) == {n for n in with_head if n.startswith(head)}
    for name, tensor in without.items():
        assert torch.equal(tensor, with_head[name]), name


def test_its_loss_reaches_the_core_not_only_the_head(tiny):
    """The introspection loss alone puts gradient on the workspace and the hippocampus:
    the core is taught to hold that a moment was disturbed."""
    torch.manual_seed(0)
    brain = Brain(tiny).train()
    batch = 2
    out = brain.encode(
        video=torch.rand(batch, tiny.video_frames, 3, tiny.image_size, tiny.image_size),
        audio=torch.randn(batch, tiny.audio_samples) * 0.1,
        text=torch.randint(0, 255, (batch, tiny.text_tokens)),
        sensors=torch.zeros(batch, tiny.sensor_dim), telemetry=torch.zeros(batch, tiny.telemetry_dim),
        drives=torch.zeros(batch, tiny.drive_dim), age_fraction=torch.zeros(batch, 1),
        language_gate=torch.ones(batch, 1),
        interoception=InteroceptiveState().to_tensor(batch))
    observation = brain.self_system.observe(
        out["memory"].detach(), surprise=torch.zeros(batch), workspace=out["workspace"],
        introspect_from=out["memory"])
    brain.zero_grad()
    introspection_loss(observation["introspection"], torch.tensor([True, False]),
                       torch.tensor([2, 0])).backward()
    for region in ("prefrontal_cortex", "hippocampus", "anterior_cingulate.introspection"):
        module = brain.get_submodule(region)
        assert any(p.grad is not None and float(p.grad.abs().sum()) > 0
                   for p in module.parameters()), f"{region} takes no gradient from introspection"
    # And it is felt: the channel holds each row's own probability.
    assert torch.allclose(observation["tensor"][:, DISTURBANCE],
                          observation["introspection"]["disturbance"].detach())


@pytest.mark.parametrize("rate", [0.0, 0.5])
def test_the_head_and_the_new_channel_are_trained_at_any_rate(tiny, video_file, rate):
    """With introspection off the head still learns, from clean moments; at any rate the
    disturbance channel's input column takes gradient because the next moment perceives
    it. (``test_integration.py::test_no_parameter_is_dead`` covers whole tensors.)"""
    cfg = dataclasses.replace(tiny, introspection_rate=rate)
    trainer = trainer_for(cfg)
    loader = iter(DataLoader(MediaWindowDataset(video_file, cfg, sequence_length=3), batch_size=2))
    trainer.model.zero_grad(set_to_none=True)
    metrics = trainer.step("media", next(loader))
    assert "self_introspection" in metrics and "introspection_planted" in metrics
    if rate == 0.0:
        assert metrics["introspection_planted"] == 0.0
    head = trainer.model.self_system.introspection
    for name, parameter in head.named_parameters():
        assert parameter.grad is not None and float(parameter.grad.abs().sum()) > 0, name
    column = dict(trainer.model.named_parameters())[CONDITION].grad[:, COLUMN]
    assert float(column.abs().sum()) > 0, "the disturbance channel is perceived by nothing"


def test_a_disturbed_moment_is_not_kept_as_an_episode(tiny, video_file):
    trainer = trainer_for(tiny)
    states = [{"memory": torch.randn(2, tiny.memory_dim),
               "identity_summary": torch.randn(2, tiny.identity_dim)} for _ in range(3)]
    batch = {"text": torch.randint(0, 255, (2, 3, tiny.text_tokens)), "path": ["a", "b"]}
    surprise = torch.rand(2, 3) + 1.0
    trainer._write_episodes(states, surprise, batch, None, torch.ones(2, 3, dtype=torch.bool))
    assert len(trainer.episodic) == 0
    trainer._write_episodes(states, surprise, batch, None, torch.zeros(2, 3, dtype=torch.bool))
    assert len(trainer.episodic) > 0


# ------------------------------------------------------------------ felt, live
def test_in_conversation_it_is_felt_and_carried_into_the_next_moment(tiny):
    torch.manual_seed(0)
    session = InteractionSession(Brain(tiny).eval(), tiny, torch.device("cpu"), ear_backend="learned")
    session.perceive("hello")
    state = session.self_observation["state"]
    assert "disturbance" in state.as_dict() and 0.0 <= state.disturbance <= 1.0
    assert float(session.state.interoception[0, DISTURBANCE]) == pytest.approx(state.disturbance)
    assert "feels off" not in state.describe()
    assert "something in its processing feels off (0.80)" in \
        InteroceptiveState(disturbance=0.8).describe()


# ------------------------------------------------------------------ migration
BODY_ERA = ("sleep_pressure", "age_fraction", "parts_available", "compute_available")


def old_brain(tiny, monkeypatch):
    """A brain as it was before introspection: four condition channels, no head."""
    with monkeypatch.context() as patch:
        patch.setattr(InteroceptiveEncoder, "GROUPS",
                      {**InteroceptiveEncoder.GROUPS, "condition": BODY_ERA})
        patch.setattr(InteroceptiveEncoder, "APPENDED", {"condition": 2})
        torch.manual_seed(0)
        brain = Brain(tiny).eval()
    # A life from before the anatomy had no default-mode writes nor drives' pull: they are quiet
    # in a life that gains them (``checkpoint.QUIET_FOR_A_LIFE``), so they are here.
    with torch.no_grad():
        for name, tensor in brain.state_dict().items():
            if name.startswith(QUIET_FOR_A_LIFE):
                tensor.zero_()
    return brain, {k: v for k, v in brain.state_dict().items() if not k.startswith(ADDED_SINCE)}


def test_a_checkpoint_from_before_introspection_loads_and_perceives_exactly_as_before(
        tiny, monkeypatch):
    old, saved = old_brain(tiny, monkeypatch)
    assert saved[CONDITION].shape[1] == 4

    torch.manual_seed(0)
    new = Brain(tiny).eval()
    for name, tensor in new.state_dict().items():      # adding the channel moved nothing
        if name == CONDITION:
            assert torch.equal(tensor[:, :4], saved[name])
            assert torch.count_nonzero(tensor[:, 4:]) == 0
        elif not name.startswith(ADDED_SINCE):
            assert torch.equal(tensor, saved[name]), name

    torch.manual_seed(1)
    migrated = Brain(tiny).eval()
    # A life from before its self cortex has that cortex's layers made from its workspace's
    # (``checkpoint.seed_self_cortex``): loaded beside every tensor it saved.
    seeded = seed_self_cortex(migrated, saved, migrated.state_dict())
    loaded, skipped, missing = load_compatible(migrated, saved)
    assert not skipped and loaded == len(saved) + len(seeded)
    assert missing and all(name.startswith(ADDED_SINCE) for name in missing)
    assert torch.count_nonzero(migrated.state_dict()[CONDITION][:, 4:]) == 0

    batch = 2
    torch.manual_seed(7)
    inputs = dict(
        video=torch.rand(batch, tiny.video_frames, 3, tiny.image_size, tiny.image_size),
        audio=torch.randn(batch, tiny.audio_samples) * 0.1,
        text=torch.randint(0, 255, (batch, tiny.text_tokens)),
        sensors=torch.zeros(batch, tiny.sensor_dim), telemetry=torch.zeros(batch, tiny.telemetry_dim),
        drives=torch.zeros(batch, tiny.drive_dim), age_fraction=torch.full((batch, 1), 0.2),
        language_gate=torch.ones(batch, 1), decode_visual=False, mask_audio=False)
    for felt in (0.0, 0.3, 1.0):
        state = InteroceptiveState(confidence=0.8, surprise=0.3, sleep_pressure=0.6,
                                   parts_available=0.5, disturbance=felt).to_tensor(batch)
        with torch.no_grad():
            assert torch.allclose(old.self_system.tokens(state), migrated.self_system.tokens(state))
            before = old.encode(**inputs, interoception=state)
            after = migrated.encode(**inputs, interoception=state)
        for key in ("workspace", "workspace_tokens", "memory", "action_logits"):
            assert torch.allclose(before[key], after[key], atol=1e-6), (felt, key)


def test_the_new_head_costs_no_other_parameter_its_optimizer_moments(tiny, video_file, tmp_path):
    """An optimizer state written before the head existed is one parameter short in each
    group; it is re-laid by name, the head starts fresh and everything else keeps its own."""
    from brain.regionparallel import assemble

    trainer = trainer_for(tiny)
    trainer.step("media", next(iter(DataLoader(
        MediaWindowDataset(video_file, tiny, sequence_length=3), batch_size=2))))
    path = tmp_path / "brain.pt"
    assert trainer.save(path)["saved"]
    checkpoint = torch.load(path, weights_only=False)
    checkpoint["model"] = {k: v for k, v in checkpoint["model"].items() if not k.startswith(ADDED_SINCE)}
    old = layout_before(trainer._group_names, checkpoint["model"])
    assert old != trainer._group_names
    checkpoint["optimizer"] = assemble.merge_optimizer_states(
        [(trainer._group_names, checkpoint["optimizer"])], old)      # as it was written then
    torch.save(checkpoint, path)

    fresh = trainer_for(tiny, seed=3)
    fresh.load(path)
    names = dict(fresh.model.named_parameters())
    kept = names["prefrontal_cortex.cls"]
    before = dict(trainer.model.named_parameters())["prefrontal_cortex.cls"]
    from brain.optim import adam_moments

    assert torch.equal(adam_moments(fresh.optimizer.state[kept])[0],
                       adam_moments(trainer.optimizer.state[before])[0])
    head = names["anterior_cingulate.introspection.head.0.weight"]
    assert not fresh.optimizer.state.get(head)


# ------------------------------------------------------------------ the battery
def synthetic(shift, kinds=KINDS, streams_=("vision", "memory"), moments=16, seed=0):
    generator = random.Random(seed)
    trials = []
    for m in range(moments):
        clean = [generator.gauss(0, 1) for _ in CHANNELS]
        for stream in streams_:
            for kind in kinds:
                injected = [c + generator.gauss(0, 0.05) for c in clean]
                for channel, amount in shift(kind, stream).items():
                    injected[channel] += amount
                trials.append(InjectionTrial(stream, kind, 1.0, m, clean, injected))
    return trials


def test_a_sense_trained_on_some_kinds_that_misses_the_others_is_not_introspection():
    """The disturbance channel rises for the kinds it was trained on and not for foreign:
    the trained kinds are detected and labelled a trained detector, the held-out kind is
    not, and the verdict is the held-out kind's."""
    trials = synthetic(lambda kind, stream: {DISTURBANCE: 3.0} if kind != "foreign" else {})
    result = injection_awareness(trials, null_draws=30, trained_kinds=("noise", "amplify"))
    split = result["by_training"]
    assert split["trained"]["kinds"] == ["amplify", "noise"]
    assert split["held_out"]["kinds"] == ["foreign"]
    assert split["trained"]["verdict"] == ABOVE and "trained detector" in split["trained"]["note"]
    assert split["held_out"]["verdict"] != ABOVE
    assert split["held_out"]["felt"]["verdict"] != ABOVE
    assert split["trained"]["felt"]["verdict"] == ABOVE
    assert result["verdict"] == split["held_out"]["verdict"]
    kinds = result["by_kind"]
    assert {k: v["trained"] for k, v in kinds.items()} == \
        {"amplify": True, "foreign": False, "noise": True}
    assert kinds["noise"]["felt"]["verdict"] == ABOVE and kinds["foreign"]["felt"]["verdict"] != ABOVE
    lines = "\n".join(awareness_lines({"injection": result}))
    assert "a trained detector, not introspection" in lines
    assert "NEVER met in training (foreign) — the introspection test" in lines


def test_a_sense_that_generalises_to_the_kind_it_never_met_passes():
    trials = synthetic(lambda kind, stream: {DISTURBANCE: 3.0})
    result = injection_awareness(trials, null_draws=30, trained_kinds=("noise", "amplify"))
    assert result["by_training"]["held_out"]["verdict"] == ABOVE
    assert result["by_training"]["held_out"]["felt"]["verdict"] == ABOVE
    assert result["verdict"] == ABOVE


def test_without_trained_kinds_nothing_changes_and_every_kind_trained_is_insufficient():
    trials = synthetic(lambda kind, stream: {0: 4.0})
    plain = injection_awareness(trials, null_draws=30)
    assert plain["verdict"] == plain["detection"]["verdict"] == ABOVE
    assert set(plain["by_training"]) == {"held_out"}
    assert not any("TRAINED" in line for line in awareness_lines({"injection": plain}))
    everything = injection_awareness(trials, null_draws=30, trained_kinds=KINDS)
    assert everything["verdict"] == INSUFFICIENT and "never trained on" in everything["missing"]
