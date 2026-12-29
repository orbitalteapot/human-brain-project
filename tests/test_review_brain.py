"""Defects found by reviewing the brain package, each held by the test that proved it.

Tiny brains on the CPU, as the rest of the suite builds them.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader

from brain.brain import Brain
from brain.config import Config
from brain.curriculum import Curriculum
from brain.data import MediaWindowDataset
from brain.data.tokenizer import tokenizer_for
from brain.training import LifespanTrainer


@pytest.fixture(scope="module")
def tiny() -> Config:
    """The integration tests' tiny brain."""
    return dataclasses.replace(
        Config(),
        model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", sequence_length=2,
        negative_queue_size=64, warmup_steps=2, lifetime_experience_hours=1.0,
    )


# ------------------------------------------------------------- metacognition labels
def test_a_window_without_words_gives_confidence_no_label(tiny, video_file):
    """Whether its description was right is only known where there were words to
    describe. A silent window used to be scored as a wrong answer (0 of 0 tokens right):
    metacognition learned "no words, so wrong", which is difficulty rather than
    self-knowledge, and the calibration record counted every silent window as an error.
    """
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(tiny), tiny, torch.device("cpu"), total_steps=10,
                              curriculum=Curriculum(tiny))
    # Old enough that describing the moment is trained (the grounding gate is open).
    trainer.curriculum.experience_seconds = tiny.target_experience_seconds
    assert trainer.curriculum.gate("grounding") == 1.0
    batch = next(iter(DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=2),
                                 batch_size=2)))
    tokenizer = tokenizer_for(tiny)
    windows = batch["text"].shape[1]
    for window in range(windows):
        batch["text"][0, window] = tokenizer.encode("a red bar moves across")
        batch["text"][1, window] = tokenizer.encode("")              # nothing said
    batch["text_present"][0] = True
    batch["text_present"][1] = False

    trainer.step("media", batch)

    # One (confidence, correct) pair per window of the row that had words; none for the
    # silent row.
    assert len(trainer.correctness) == windows


def test_self_losses_score_confidence_only_on_labelled_rows(tiny):
    """``SelfSystem.losses`` with ``labelled``: the rows without a correctness label
    take no confidence or error-forecast gradient, and their labels are never read."""
    model = Brain(tiny)
    system = model.self_system
    memory = torch.randn(3, tiny.memory_dim)
    evidence = torch.rand(3, 4)
    observation = system.observe(memory, surprise=torch.zeros(3), evidence=evidence)
    correct = torch.tensor([1.0, 0.0, float("nan")])         # row 2 has no label
    labelled = torch.tensor([True, True, False])
    total, metrics = system.losses(observation, correct=correct, actual_error=1.0 - correct,
                                   labelled=labelled)
    assert torch.isfinite(total) and "self_confidence" in metrics
    nothing, quiet = system.losses(observation, correct=correct, actual_error=1.0 - correct,
                                   labelled=torch.zeros(3, dtype=torch.bool))
    assert "self_confidence" not in quiet


# ----------------------------------------------------------------- the microphone's rate
def test_sound_at_another_rate_is_heard_at_its_own_speed(tiny, tmp_path):
    """``InteractionSession.listen(chunk, sample_rate)`` kept the samples and dropped the
    rate, and everything after it (the moment's audio, both ears) read them as
    ``cfg.sample_rate``: a second of 48 kHz sound from the page (which sends its audio
    context's rate, 8-48 kHz accepted) was heard as three seconds, an octave and a half
    low. It is taken at the brain's rate, as ``live_in_world.py`` already hands it over."""
    import numpy as np

    from brain.interface import InteractionSession
    from brain.memory import EpisodicStore, MindState

    session = InteractionSession(
        Brain(tiny), tiny, torch.device("cpu"), state=MindState(),
        episodic=EpisodicStore(tiny.model_dim, 64), ear_backend="learned",
        state_path=tmp_path / "mind.state")
    second = np.sin(2 * np.pi * 440 * np.arange(48_000) / 48_000).astype(np.float32)
    session.listen(second, 48_000)
    heard = np.concatenate(list(session.audio))
    assert heard.size == tiny.sample_rate                    # one second, at its rate
    # The tone is still 440 Hz once it is read at the brain's rate.
    spectrum = np.abs(np.fft.rfft(heard))
    peak = np.fft.rfftfreq(heard.size, 1.0 / tiny.sample_rate)[int(spectrum.argmax())]
    assert abs(peak - 440) < 5
    session.listen(second[:16_000], tiny.sample_rate)        # at its own rate: as it is
    assert np.concatenate(list(session.audio)).size == 2 * tiny.sample_rate


# ----------------------------------------------------------- films it is still watching
def test_the_film_it_is_still_watching_keeps_its_trace(tiny):
    """The trainer keeps at most ``stream_limit`` films' traces and drops "films the
    loader has moved on from". It dropped the films *started* longest ago instead (a dict
    keeps a key where it was first inserted, however often it is updated), so a long film
    still being watched lost its trace mid-film once enough short clips had begun after it.
    """
    trainer = LifespanTrainer(Brain(tiny), tiny, torch.device("cpu"), total_steps=10,
                              curriculum=Curriculum(tiny))
    trainer.stream_limit = 2
    memory = torch.zeros(1, tiny.memory_dim)
    narrative = trainer.narrative.initial_state(1, torch.device("cpu"))

    def watched(stream: str, chunk: int) -> None:
        trainer._remember_streams({"stream": [stream], "chunk": torch.tensor([chunk])},
                                  memory + chunk, narrative, length=2)

    watched("long film", 0)
    watched("clip 1", 0)
    watched("long film", 1)          # still watching it
    watched("clip 2", 0)             # a third film: one must go
    assert "long film" in trainer.streams and "clip 1" not in trainer.streams
    _, _, resumed = trainer._resume_streams(
        {"stream": ["long film"], "chunk": torch.tensor([2])}, 1, torch.float32)
    assert resumed == 1


# ------------------------------------------- moments from a backend this machine lacks
#: A stand-in for torchao's 8-bit optimizer state (torchao.optim.subclass_8bit): a wrapper
#: tensor subclass holding its codes, block scales and code map, pickled as torchao's is.
_ABSENT_BACKEND = '''
import torch


class OptimState8bit(torch.Tensor):
    @staticmethod
    def __new__(cls, codes, scale, qmap, signed):
        return torch.Tensor._make_wrapper_subclass(cls, codes.shape, device=codes.device)

    def __init__(self, codes, scale, qmap, signed):
        self.codes, self.scale, self.qmap, self.signed = codes, scale, qmap, signed
        self.block_size = codes.numel() // scale.numel()

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        raise NotImplementedError(str(func))
'''

_SAVE_WITH_BACKEND = '''
import sys
import torch
from absent8bit.subclass_8bit import OptimState8bit

torch.manual_seed(0)
weight = torch.randn(8, 64)
moments = {}
for key, signed in (("exp_avg", True), ("exp_avg_sq", False)):
    qmap = torch.linspace(-1.0 if signed else 0.0, 1.0, 256)
    codes = torch.randint(0, 256, (8, 64), dtype=torch.uint8)
    scale = torch.rand(2) + 0.5
    moments[key] = OptimState8bit(codes, scale, qmap, signed)
    torch.save((qmap[codes.long()].reshape(2, 256) * scale[:, None]).reshape(8, 64),
               sys.argv[1] + "." + key)
optimizer = {"state": {0: {"step": torch.tensor(3.0), **moments}},
             "param_groups": [{"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8,
                               "weight_decay": 0.0, "amsgrad": False, "params": [0]}]}
torch.save({"model": {"weight": weight}, "optimizer": optimizer, "steps": 3}, sys.argv[1])
'''


def test_a_checkpoint_from_a_machine_with_another_optimizer_backend_loads(tmp_path, monkeypatch):
    """A brain trained where the 8-bit optimizer is torchao's (the containers fall back to
    it where bitsandbytes does not install) keeps its moments as torchao tensor
    subclasses, and ``torch.load`` cannot unpickle them where torchao is not installed:
    the WHOLE checkpoint was unreadable there — weights, self and age — so
    ``LifespanTrainer.load`` said "no loadable checkpoint" and began a new life, whose
    saves then rotated the old one away. Proven with the real torchao too. Now the
    moments come back as their plain parts and are carried into this optimizer's form."""
    import os
    import subprocess
    import sys

    from brain import checkpoint
    from brain.checkpoint import drop_mismatched_moments, load_newest_valid

    package = tmp_path / "site" / "absent8bit"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "subclass_8bit.py").write_text(_ABSENT_BACKEND)
    script = tmp_path / "save.py"
    script.write_text(_SAVE_WITH_BACKEND)
    path = tmp_path / "brain.pt"
    subprocess.run([sys.executable, str(script), str(path)], check=True,
                   env={**os.environ, "PYTHONPATH": str(tmp_path / "site")})
    # This process cannot import the package that wrote the moments.
    with pytest.raises(ImportError):
        __import__("absent8bit")
    monkeypatch.setattr(checkpoint, "OPTIONAL_STATE_PACKAGES",
                        getattr(checkpoint, "OPTIONAL_STATE_PACKAGES", ()) + ("absent8bit.",),
                        raising=False)

    payload, source = load_newest_valid(path)
    assert payload is not None and source == path
    assert payload["steps"] == 3 and payload["model"]["weight"].shape == (8, 64)

    parameter = torch.nn.Parameter(payload["model"]["weight"].clone())
    optimizer = torch.optim.AdamW([parameter], lr=1e-3)
    optimizer.load_state_dict(payload["optimizer"])
    assert drop_mismatched_moments(optimizer) == 0
    state = optimizer.state[parameter]
    for key in ("exp_avg", "exp_avg_sq"):
        expected = torch.load(str(path) + "." + key)
        assert torch.is_tensor(state[key]) and state[key].shape == parameter.shape
        assert torch.allclose(state[key].float(), expected, atol=1e-6)
    assert float(state["step"]) == 3.0
    parameter.grad = torch.randn_like(parameter)
    optimizer.step()                                  # it trains on, moments and all


# ------------------------------------------------- what counts as worth remembering
def test_what_was_worth_remembering_survives_a_restart(tiny, text_dir, tmp_path):
    """A passage (or an utterance) is kept as an episode only when it surprised the being
    more than its running bar, which "rises as the model gets better at each, so the store
    does not fill with material it already understood". The bars were not saved: every
    restart (each night's training) began at 0, and every passage it read was kept until
    the bar had climbed back."""
    from brain.data import TextCorpusDataset

    trainer = LifespanTrainer(Brain(tiny), tiny, torch.device("cpu"), total_steps=10,
                              curriculum=Curriculum(tiny))
    loader = DataLoader(TextCorpusDataset(text_dir, tiny, sequence_length=2), batch_size=2)
    batch = next(iter(loader))
    trainer.step("text", batch)
    trainer._reading_threshold, trainer._hearing_threshold = 4.5, 3.25
    path = tmp_path / "brain.pt"
    trainer.save(path)

    revived = LifespanTrainer(Brain(tiny), tiny, torch.device("cpu"), total_steps=10,
                              curriculum=Curriculum(tiny))
    revived.load(path)
    assert revived._reading_threshold == 4.5 and revived._hearing_threshold == 3.25
    # So an ordinary passage is not kept just because the being restarted.
    before = len(revived.episodic)
    revived._remember_reading(batch["text"].reshape(2, -1), surprise=4.0)
    assert len(revived.episodic) == before


# --------------------------------------------------------- inquiry under CUDA autocast
@pytest.mark.parametrize("senses", [("text", "hearing", "vision"), ("text", "hearing")])
def test_inquiry_is_scored_where_autocast_refuses_binary_cross_entropy(tiny, video_file,
                                                                       monkeypatch, senses):
    """A media step computes its losses inside ``torch.autocast`` on a GPU, and CUDA's
    autocast refuses ``binary_cross_entropy`` outright, whatever the dtype (asserted
    below on its own kernel). The inquiry objective was a ``binary_cross_entropy`` on the
    sigmoid of the worth head — with sight and without — so every media step on a GPU
    raised. It is scored on the worth head's logit, which autocast allows. Here the
    trainer's autocast region refuses the op the same way CUDA's does."""
    import contextlib
    import math

    import torch.nn.functional as F

    with pytest.raises(RuntimeError, match="unsafe to autocast"):
        torch.ops.aten.binary_cross_entropy.default.redispatch(
            torch._C.DispatchKeySet(torch._C.DispatchKey.AutocastCUDA),
            torch.rand(2), torch.rand(2), None, 1)

    inside = []

    @contextlib.contextmanager
    def autocast():
        inside.append(True)
        try:
            yield
        finally:
            inside.pop()

    real = F.binary_cross_entropy

    def refused(*args, **kwargs):
        if inside:
            raise RuntimeError("binary_cross_entropy is unsafe to autocast")
        return real(*args, **kwargs)

    monkeypatch.setattr(F, "binary_cross_entropy", refused)
    cfg = dataclasses.replace(tiny, modalities=senses)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=10,
                              curriculum=Curriculum(cfg))
    trainer._autocast = autocast
    batch = next(iter(DataLoader(MediaWindowDataset(video_file, cfg, sequence_length=2),
                                 batch_size=2)))
    metrics = trainer.step("media", batch)
    assert math.isfinite(metrics["inquiry"]) and metrics["inquiry"] > 0.0


# ----------------------------------------------------- the memory trace's precision
def test_the_memory_trace_recurs_in_float32_inside_autocast(tiny):
    """The hippocampal cell is kept in float32 so its recurrence does not lose the small
    updates that carry a slow timescale, and its docstring said a GRU cell has no autocast
    kernel. It has one on CUDA (``aten::gru_cell`` is in autocast's lower-precision list,
    checked below), and on any device its matrix products are autocast: inside a media
    step the recurrence ran in bf16 whatever the cell's dtype. Here on the CPU's
    autocast, the same effect: the trace must be what float32 computes."""
    from brain.regions.hippocampus import Hippocampus

    table = torch._C._dispatch_dump_table("aten::gru_cell")
    assert any(line.startswith("AutocastCUDA") and "[kernel]" in line
               for line in table.splitlines())
    torch.manual_seed(0)
    hippocampus = Hippocampus(tiny)
    latent, memory = torch.randn(4, tiny.model_dim), torch.randn(4, tiny.memory_dim)
    expected = hippocampus(latent, memory)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        inside = hippocampus(latent, memory)
    assert inside.dtype == torch.float32 and torch.equal(inside, expected)


# ------------------------------------------------------------------------- salience
def test_salience_learns_what_was_felt_strongly_both_ways(tiny):
    """Salience is trained to read how strongly the moment was felt, as measured (the
    affect anchor's targets: unexpectedness and how much better or worse than expected),
    so its head is pushed up where that was strong and down where it was weak. It used to
    take its only gradient from multiplying the recall loss, which can only push it down."""
    system = Brain(tiny).self_system
    head = system.affect.salience_head[0]
    memory = torch.randn(4, tiny.memory_dim)
    observation = system.observe(memory, surprise=torch.zeros(4), evidence=torch.rand(4, 4))
    signs = []
    for felt in (1.0, 0.0):
        observation["affect_targets"] = {"valence": torch.full((4,), 0.0),
                                         "arousal": torch.full((4,), felt)}
        head.bias.grad = None
        total, metrics = system.losses(observation)
        total.backward(retain_graph=True)
        assert "self_salience" in metrics
        signs.append(float(head.bias.grad.sum()))
    assert signs[0] < 0.0 < signs[1]           # strongly felt: up; not felt: down


def test_recall_no_longer_trains_salience_down(tiny, video_file):
    """With its own objective switched off, salience takes no gradient from a media step:
    weighting the recall loss by it no longer teaches it to shrink."""
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(tiny), tiny, torch.device("cpu"), total_steps=10,
                              curriculum=Curriculum(tiny))
    trainer.model.self_system.weights.salience = 0.0
    batch = next(iter(DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=2),
                                 batch_size=2)))
    trainer.step("media", batch)
    grad = trainer.model.self_system.affect.salience_head[0].weight.grad
    assert grad is None or float(grad.abs().max()) == 0.0


def test_salience_raises_or_lowers_the_chance_an_episode_is_written(tiny):
    """Two moments equally surprising: the one felt strongly is written, the one barely
    felt is not, and what is kept carries how strongly it was felt."""
    trainer = LifespanTrainer(Brain(tiny), tiny, torch.device("cpu"), total_steps=10,
                              curriculum=Curriculum(tiny))
    states = [{"memory": torch.randn(2, tiny.memory_dim)} for _ in range(3)]
    surprise = torch.tensor([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])
    observations = [{"salience": torch.tensor([0.9, 0.1]), "state": None} for _ in range(3)]
    trainer._remember_self = lambda observations: None
    batch = {"text": torch.zeros(2, 3, tiny.text_tokens, dtype=torch.long), "path": ["a", "b"]}
    trainer._write_episodes(states, surprise, batch, observations)
    sources = [e.source for e in trainer.episodic.episodes if e is not None]
    assert sources and set(sources) == {"a"}
    assert all(abs(e.salience - 1.8) < 1e-6 for e in trainer.episodic.episodes if e is not None)


def test_a_conversation_writes_what_it_felt_strongly(tiny, tmp_path):
    """In conversation too: the moment's salience scales the surprise the segmenter
    judges, and the strength the episode is kept with."""
    from brain.interface import InteractionSession
    from brain.memory import EpisodicStore, MindState

    session = InteractionSession(
        Brain(tiny), tiny, torch.device("cpu"), state=MindState(),
        episodic=EpisodicStore(tiny.model_dim, 64), ear_backend="learned",
        state_path=tmp_path / "mind.state")
    with torch.no_grad():                       # it feels everything strongly
        session.model.self_system.affect.salience_head[0].bias.fill_(20.0)
    judged = []
    session.segmenter.observe = lambda value: judged.append(value) or True
    session.perceive("the cat jumped")
    session.perceive("then it slept")
    assert judged[-1] == pytest.approx(2.0 * session.last_surprise)
    kept = [e for e in session.episodic.episodes if e is not None]
    assert kept and kept[-1].salience == pytest.approx(2.0 * session.last_surprise)


# ------------------------------------------------------------- contrastive negatives
def _cross_entropy(logits):
    import torch.nn.functional as F

    return F.cross_entropy(logits, torch.arange(logits.shape[0]))


def test_each_direction_contrasts_against_the_other_sides_bank():
    """Sight is told from the sound it goes with against other sounds, and sound from its
    sight against other sights: the bank of past sounds is the negatives for a sight, and
    a bank of past sights for a sound. Both directions used to draw on one bank, so a
    sound was contrasted against other sounds."""
    import torch.nn.functional as F

    from brain.losses import contrastive_loss

    torch.manual_seed(0)
    a, b = F.normalize(torch.randn(4, 16), dim=-1), F.normalize(torch.randn(4, 16), dim=-1)
    past_b, past_a = F.normalize(torch.randn(32, 16), dim=-1), F.normalize(torch.randn(32, 16), dim=-1)
    t = 0.1
    expected = 0.5 * (_cross_entropy(a @ torch.cat([b, past_b]).T / t)
                      + _cross_entropy(b @ torch.cat([a, past_a]).T / t))
    assert float(contrastive_loss(a, b, t, past_b, queue_a=past_a)) == pytest.approx(float(expected), rel=1e-5)
    only_b = 0.5 * (_cross_entropy(a @ torch.cat([b, past_b]).T / t) + _cross_entropy(b @ a.T / t))
    assert float(contrastive_loss(a, b, t, past_b)) == pytest.approx(float(only_b), rel=1e-5)


def test_a_duplicate_of_the_positive_is_not_a_negative():
    """A line said again (the same transcript in two rows, or one still in the bank from
    an earlier step) is the positive's double: counted as a negative it can never be beaten,
    and the loss pushes apart two copies of one thing."""
    import torch.nn.functional as F

    from brain.losses import contrastive_loss

    torch.manual_seed(0)
    x = F.normalize(torch.randn(3, 16), dim=-1)
    a = b = x
    clean = float(contrastive_loss(a, b, 0.05))
    assert float(contrastive_loss(a, b, 0.05, b.clone(), queue_a=a.clone())) == pytest.approx(clean, abs=1e-5)
    twice = torch.cat([x[:1], x])                       # row 0 and row 1 say the same
    assert float(contrastive_loss(twice, twice, 0.05)) == pytest.approx(clean, abs=1e-4)


def test_the_trainer_keeps_a_bank_for_each_side(tiny, video_file):
    trainer = LifespanTrainer(Brain(tiny), tiny, torch.device("cpu"), total_steps=10,
                              curriculum=Curriculum(tiny))
    trainer.curriculum.experience_seconds = tiny.target_experience_seconds
    batch = next(iter(DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=2),
                                 batch_size=2)))
    batch["text_present"][:] = True
    batch["audio_present"][:] = True
    trainer.step("media", batch)
    for bank in (trainer.audiovisual_queue, trainer.grounding_queue):
        assert int(bank.a.filled) > 0 and int(bank.b.filled) > 0


# ------------------------------------------------------------ rotary positions' precision
def test_rotary_frequencies_stay_float32_in_a_bf16_brain(tiny):
    """The rotary frequency tables were buffers, cast to bf16 with the rest of the brain:
    their 8-bit mantissa put a position-1024 angle up to ~0.45 rad off, so the same weights
    saw other positions under bf16 than under fp32. They stay float32 whatever the cast."""
    from brain.core.model import CoreConfig, RotaryEmbedding
    from brain.nn import Rotary

    exact = Rotary(64)
    cast = Rotary(64).to(torch.bfloat16)
    assert cast.inverse_frequency.dtype == torch.float32
    for got, want in zip(cast(1024, torch.device("cpu"), torch.float32),
                         exact(1024, torch.device("cpu"), torch.float32)):
        assert torch.equal(got, want)
    core = RotaryEmbedding(CoreConfig(dim=256, n_layers=1, n_heads=4, n_kv_heads=2)).to(torch.bfloat16)
    assert core.inverse_frequency.dtype == torch.float32
    brain = Brain(tiny).to(torch.bfloat16)
    tables = [m for m in brain.modules() if isinstance(m, Rotary)]
    assert tables and all(m.inverse_frequency.dtype == torch.float32 for m in tables)


# --------------------------------------------------------------------------- drives
def test_drives_carry_every_windows_regulation(tiny, video_file):
    """The hypothalamus moves the drives each window; the next step must begin where the
    last window left them (it began from the step's start plus the last window's change
    alone), and the world model's target for a window is computed under the drives that
    window was perceived under (it used the step's final drives for every window)."""
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(tiny), tiny, torch.device("cpu"), total_steps=10,
                              curriculum=Curriculum(tiny))
    perceived, targeted = [], []
    encode, target = trainer.model.encode, trainer._target_workspace

    def watching_encode(*args, **kwargs):
        out = encode(*args, **kwargs)
        perceived.append((kwargs["drives"].detach().float().clone(),
                          out["drive_delta"].detach().float().clone()))
        return out

    def watching_target(*args, **kwargs):
        targeted.append(kwargs["drives"].detach().float().clone())
        return target(*args, **kwargs)

    trainer.model.encode = watching_encode
    trainer._target_workspace = watching_target
    batch = next(iter(DataLoader(MediaWindowDataset(video_file, tiny, sequence_length=3),
                                 batch_size=2)))
    trainer.step("media", batch)
    drives = perceived[0][0]
    for seen, delta in perceived:
        assert torch.allclose(seen, drives, atol=1e-6)
        drives = (drives + 0.01 * delta).clamp(0.0, 1.0)
    assert torch.allclose(trainer.drives.float(), drives, atol=1e-6)
    # Every window's moment is perceived as the world model is trained to predict it, the first
    # too: it is what the trace of the place takes in (round six, docs/training.md).
    assert len(targeted) == len(perceived)
    for window, used in enumerate(targeted):
        assert torch.allclose(used, perceived[window][0], atol=1e-6)


# ------------------------------------------------------------- a step the scaler skips
def test_a_step_the_loss_scaler_skips_moves_nothing(tiny):
    """With fp16 loss scaling, an overflowing step is skipped by the scaler: the weights
    do not move. The schedule, the slow copy and the step count moved anyway, so the
    learning rate and the EMA ran ahead of the training that actually happened."""
    trainer = LifespanTrainer(Brain(tiny), tiny, torch.device("cpu"), total_steps=10,
                              curriculum=Curriculum(tiny))
    trainer.scaler = torch.amp.GradScaler("cpu", enabled=True)
    weight = trainer._trainable[0]
    slow = {k: v.clone() for k, v in trainer.target.state_dict().items()}
    before = (trainer.steps, trainer.scheduler.last_epoch, weight.detach().clone())
    overflowing = (weight.float() * 1e38).sum() * 1e38            # inf: the scaler skips
    trainer._optimize(overflowing)
    assert torch.equal(weight.detach(), before[2])
    assert (trainer.steps, trainer.scheduler.last_epoch) == before[:2]
    assert all(torch.equal(v, slow[k]) for k, v in trainer.target.state_dict().items())
    ordinary = sum(p.float().pow(2).sum() for p in trainer._trainable[:3])
    trainer._optimize(ordinary)                                   # a good step still counts
    assert (trainer.steps, trainer.scheduler.last_epoch) == (before[0] + 1, before[1] + 1)


# ------------------------------------------------------------------ cerebellum rollout
def test_the_cerebellum_has_no_imagined_rollout_that_nothing_calls(tiny):
    """``Cerebellum.rollout`` ("used when choosing what to attend to") had no caller, fed
    a predicted *workspace* back in as a *memory* state, and failed outright for a brain
    whose memory is narrower than its workspace. It is gone rather than kept as a claim."""
    from brain.regions.cerebellum import Cerebellum

    narrow = dataclasses.replace(tiny, model_dim=64, memory_dim=48)
    cerebellum = Cerebellum(narrow)
    assert not hasattr(cerebellum, "rollout"), "it raised: " + str(
        pytest.raises(RuntimeError, cerebellum.rollout, torch.randn(2, 48), 2).value)[:60]


# ------------------------------------------------------------- recall with few memories
def test_recall_pads_with_nothing_when_it_has_fewer_memories(tiny):
    """With an empty store recall gives zero tokens, "so early training needs no special
    casing". With fewer episodes than ``top_k`` the missing ones went through the projection
    and norm too and came back as a constant non-zero token, the same for every moment —
    something remembered that nobody lived. They are zero, as with an empty store."""
    from brain.regions.hippocampus import Hippocampus

    torch.manual_seed(0)
    hippocampus = Hippocampus(tiny)
    query = torch.randn(3, tiny.model_dim)
    assert torch.equal(hippocampus.recall(query, None, 4), torch.zeros(3, 4, tiny.model_dim))
    store = torch.randn(2, tiny.model_dim)
    recalled = hippocampus.recall(query, store, 4)
    assert recalled.shape == (3, 4, tiny.model_dim)
    assert recalled[:, :2].abs().sum() > 0
    assert torch.equal(recalled[:, 2:], torch.zeros(3, 2, tiny.model_dim))


# ------------------------------------------------------------------- noise or boredom
def test_flat_noise_is_noise_and_not_boredom():
    """``bored_with`` ("nothing left to learn here, because it is already understood") was
    True for any stream whose error had stopped moving — television static included — and
    ``is_noise`` was True for any flat stream with an error above zero, a mastered one
    included. Understood now means low against something: the error it began with (it
    came down) or the typical error of its other streams (it was easy from the start)."""
    import math

    from brain.curiosity import Curiosity

    curiosity = Curiosity(warmup_visits=3)
    for _ in range(60):
        curiosity.observe("static", 5.0)
    assert curiosity.is_noise("static") and not curiosity.bored_with("static")
    for step in range(1500):                              # learned, then nothing left
        curiosity.observe("lesson", 5.0 * math.exp(-step / 6))
    assert curiosity.bored_with("lesson") and not curiosity.is_noise("lesson")
    for _ in range(60):                                   # easy from the start
        curiosity.observe("wall", 0.001)
    assert curiosity.bored_with("wall") and not curiosity.is_noise("wall")
    revived = Curiosity(warmup_visits=3)
    revived.load_state(curiosity.state())
    assert revived.bored_with("lesson") and not revived.bored_with("static")


# ----------------------------------------------------------------- library symlinks
def test_the_library_does_not_read_a_link_swapped_in_after_the_scan(tmp_path):
    """The library checks at its scan that every document is inside its root, symlinks
    followed. A file replaced by a link to somewhere else after the scan was then read
    through the link: what it read was whatever the link pointed at."""
    from brain.library import Library

    root = tmp_path / "library"
    root.mkdir()
    (root / "book.txt").write_text("a story worth reading")
    secret = tmp_path / "secret.txt"
    secret.write_text("the owner's private notes")
    library = Library(root)
    document = library.documents["book.txt"]
    (root / "book.txt").unlink()
    (root / "book.txt").symlink_to(secret)
    chunk = library.read(document)
    assert chunk is None or "private" not in chunk["text"]
    assert "book.txt" not in library.documents


def test_the_narrative_recurs_in_float32_inside_autocast(tiny):
    """The narrative cortex's cell is floated for the same reason as the hippocampus' (a
    bf16 recurrence loses the small updates that carry a slow timescale), and inside a media
    step's autocast it ran in bf16 all the same."""
    from brain.memory.narrative import NarrativeCortex

    torch.manual_seed(0)
    cortex = NarrativeCortex(tiny)
    event, state = torch.randn(4, tiny.model_dim), torch.randn(4, tiny.model_dim)
    expected = cortex.step(event, state)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        inside = cortex.step(event, state)
    assert inside.dtype == torch.float32 and torch.equal(inside, expected)


# ------------------------------------------------------------------ a gap in a film
def test_a_gap_in_a_film_is_lived_as_black_and_silence(tmp_path):
    """"A gap means silence/black, which is true of the source and should not be skipped
    over" — but only the window that had just ended was emitted, and every window inside the
    gap was skipped: a film with eight seconds missing in the middle came out as two windows
    two seconds apart in "consecutive" experience, and its lived time was a third of it."""
    import fractions

    import av
    import numpy as np

    from brain.data.media import decode_media_windows

    path = tmp_path / "gap.mp4"
    container = av.open(str(path), mode="w")
    stream = container.add_stream("libx264", rate=10)
    stream.width, stream.height, stream.pix_fmt = 64, 64, "yuv420p"
    stream.time_base = fractions.Fraction(1, 10)
    for t in list(range(0, 20)) + list(range(100, 120)):     # 0-2 s, then 10-12 s
        frame = av.VideoFrame.from_ndarray(np.full((64, 64, 3), 200, np.uint8), format="rgb24")
        frame.pts, frame.time_base = t, stream.time_base
        for packet in stream.encode(frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()

    cfg = dataclasses.replace(Config(), image_size=32)
    windows = list(decode_media_windows(path, cfg))
    assert [w["start"] for w in windows] == [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    for gap in windows[1:5]:
        assert float(np.abs(gap["video"]).max()) == 0.0 and not gap["audio_present"]
    assert float(windows[0]["video"].max()) > 0.0 and float(windows[-1]["video"].max()) > 0.0


# ------------------------------------------------------------- speech too long to spell
def test_an_utterance_whose_transcript_would_be_cut_is_skipped(tmp_path, tiny):
    """CTC is given the utterance's transcript spelled in at most ``SPELLING_BYTES`` bytes.
    An over-long *audio* was skipped ("cropping the audio while keeping the full transcript
    would hand CTC an impossible alignment"), but an over-long *transcript* was cut and
    kept with all of its audio: CTC was taught that the speech past the cut says nothing."""
    import wave

    import numpy as np

    from brain.data.speech import SPELLING_BYTES, SpeechCorpusDataset

    folder = tmp_path / "speech"
    folder.mkdir()
    for name, text in (("short", "a short line"), ("long", "word " * 80)):
        with wave.open(str(folder / f"{name}.wav"), "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(tiny.sample_rate)
            tone = 0.3 * np.sin(np.arange(tiny.sample_rate * 3) * 0.05)
            handle.writeframes((tone * 32767).astype(np.int16).tobytes())
        (folder / f"{name}.txt").write_text(text)
    assert len(("word " * 80).strip().encode()) > SPELLING_BYTES
    dataset = SpeechCorpusDataset(folder, tiny, repeat=False)
    samples = {Path(s["path"]).stem: s for s in dataset}
    assert set(samples) == {"short"}
    assert int(samples["short"]["ctc_length"]) == len("a short line")


# ----------------------------------------------------------- footage added after indexing
def test_footage_added_after_the_index_is_found(tmp_path, video_file):
    """The loaders read the corpus index instead of walking the tree, and nothing refreshed
    it: footage added after ``index_corpus.py`` ran — a recorded life grows every day — was
    never found by training. The index knows its folders' modification times, and a change
    sends the loaders back to walking (as they did with no index) until it is rebuilt."""
    import shutil

    from brain.data.corpus_index import build
    from brain.data.media import find_media

    root = tmp_path / "life"
    (root / "day1").mkdir(parents=True)
    shutil.copy(video_file, root / "day1" / "morning.mp4")
    build(root)
    assert find_media(root) == [root / "day1" / "morning.mp4"]
    shutil.copy(video_file, root / "day1" / "evening.mp4")         # same folder
    (root / "day2").mkdir()
    shutil.copy(video_file, root / "day2" / "morning.mp4")         # a new folder
    assert set(find_media(root)) == {root / "day1" / "morning.mp4",
                                     root / "day1" / "evening.mp4",
                                     root / "day2" / "morning.mp4"}
    build(root)                                                   # indexed again: cached
    from brain.data.corpus_index import cached_paths

    assert cached_paths(root) is not None and len(cached_paths(root)) == 3


# ------------------------------------------------- sound that arrives after its window
def test_sound_demuxed_after_its_window_closed_is_heard_in_its_own_window(monkeypatch):
    """A container interleaves its streams loosely: an audio frame can come out of the
    demuxer after video frames of the next window. Every frame went to whichever window
    was open when it arrived, so the last half-second of a window's sound was heard at the
    start of the next one (and the window lost it). Frames are placed by their own time."""
    import fractions
    from types import SimpleNamespace

    import av
    import numpy as np

    from brain.data import media

    cfg = dataclasses.replace(Config(), image_size=32, sample_rate=16_000)
    base = fractions.Fraction(1, 10)

    def picture(tenths):
        frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), 99, np.uint8), format="rgb24")
        frame.pts, frame.time_base = tenths, base
        return frame

    def sound(tenths, level):
        frame = av.AudioFrame.from_ndarray(np.full((1, 8000), level, np.float32),
                                           format="fltp", layout="mono")
        frame.sample_rate, frame.pts, frame.time_base = 16_000, tenths, base
        return frame

    # Half-second sound frames, each its own level; window 0 is 0-2 s, window 1 2-4 s.
    order = [picture(0), sound(0, 0.1), picture(5), sound(5, 0.2), picture(10), sound(10, 0.3),
             picture(15), picture(20), picture(25),
             sound(15, 0.4),                               # window 0's last, demuxed late
             sound(20, 0.5), picture(30), sound(25, 0.6), picture(35), sound(30, 0.7),
             sound(35, 0.8)]
    video = SimpleNamespace(width=32, height=32, thread_type=None)
    container = SimpleNamespace(
        streams=SimpleNamespace(audio=[object()], video=[video]), duration=4 * av.time_base,
        decode=lambda *streams: iter(order), close=lambda: None)
    monkeypatch.setattr(av, "open", lambda *args, **kwargs: container)
    windows = list(media.decode_media_windows(Path("film.mp4"), cfg))
    assert [w["start"] for w in windows] == [0.0, 2.0]
    first, second = windows[0]["audio"], windows[1]["audio"]
    quarter = cfg.sample_rate // 2                                   # half a second
    assert [float(first[i * quarter]) for i in range(4)] == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert [float(second[i * quarter]) for i in range(4)] == pytest.approx([0.5, 0.6, 0.7, 0.8])


# ------------------------------------------------------- the mind view's region probe
def test_the_region_probe_does_not_sync_in_its_hooks(tiny, tmp_path, monkeypatch):
    """The mind view's probe reduced every hooked module's output to a Python float in the
    hook itself (``.item()``): on a GPU, a device sync after every region and child module
    of every moment, conversation and night alike. The hooks keep the reduction on the
    device, and the snapshot a frame asks for reads them all at once."""
    import sys

    from brain.interface import InteractionSession
    from brain.interface.mindview import RegionProbe, regions_of
    from brain.memory import EpisodicStore, MindState

    session = InteractionSession(
        Brain(tiny), tiny, torch.device("cpu"), state=MindState(),
        episodic=EpisodicStore(tiny.model_dim, 64), ear_backend="learned",
        state_path=tmp_path / "mind.state")
    probe = RegionProbe(session.model, regions=regions_of(session.model))
    synced = []
    for name in ("item", "tolist", "__float__"):
        real = getattr(torch.Tensor, name)

        def counting(self, *args, _real=real, _name=name, **kwargs):
            caller = sys._getframe(1).f_code.co_filename
            if caller.endswith(("mindview.py", "instrumentation.py")):
                synced.append(_name)
            return _real(self, *args, **kwargs)

        monkeypatch.setattr(torch.Tensor, name, counting)
    session.perceive("the cat jumped")
    assert synced == []                                       # nothing during the moment
    activity = probe.snapshot()
    assert len(synced) <= 1                                   # one read for the frame
    assert activity and all(0.0 <= value <= 1.0 for value in activity.values())
    assert {"prefrontal_cortex", "hippocampus", "insula"} <= set(activity)
    probe.remove()


# ----------------------------------------- every entry point opens another backend's brain
def _written_with_an_absent_backend(tmp_path, monkeypatch) -> Path:
    """A brain checkpoint whose Adam moments are an optimizer backend's tensor subclass,
    written by another process, with that backend absent from this one (as torchao is on a
    machine without it)."""
    import os
    import subprocess
    import sys

    from brain import checkpoint

    package = tmp_path / "site" / "absent8bit"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "subclass_8bit.py").write_text(_ABSENT_BACKEND)
    script = tmp_path / "save.py"
    script.write_text(_SAVE_WITH_BACKEND)
    path = tmp_path / "brain.pt"
    subprocess.run([sys.executable, str(script), str(path)], check=True,
                   env={**os.environ, "PYTHONPATH": str(tmp_path / "site")})
    monkeypatch.setattr(checkpoint, "OPTIONAL_STATE_PACKAGES",
                        checkpoint.OPTIONAL_STATE_PACKAGES + ("absent8bit.",))
    return path


def _script(name: str):
    """A script of the repository (its root, or ``scripts/``), imported by path."""
    import importlib.util

    root = Path(__file__).resolve().parents[1]
    path = next(p for p in (root / f"{name}.py", root / "scripts" / f"{name}.py") if p.exists())
    spec = importlib.util.spec_from_file_location(f"_entry_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_every_entry_point_opens_a_brain_another_backend_wrote(tmp_path, monkeypatch):
    """The trainer could open a brain whose moments torchao wrote on a machine without it
    (``checkpoint.load_payload``), but every other way in still called ``torch.load``: a
    conversation (talk, chat, live, life in a world), the self-check, a trip's check that
    the checkpoint loads, a fork, merging brains, changing its body, measuring it. Each now
    goes through ``load_payload``; those a test can drive are driven here."""
    import torch

    from brain.research.fork import _slim_checkpoint
    from brain.trip import checkpoint_loads

    path = _written_with_an_absent_backend(tmp_path, monkeypatch)
    loads, said = checkpoint_loads(path)
    assert loads, said                                        # a trip's check
    assert _script("selfcheck").load_state(path)["steps"] == 3          # the self-check
    assert _script("merge_brains").load_state(path)["weight"].shape == (8, 64)
    forked = tmp_path / "fork.pt"
    assert "optimizer" in _slim_checkpoint(path, forked)                 # a fork, slimmed
    assert torch.load(forked, weights_only=False)["model"]["weight"].shape == (8, 64)


def test_brain_checkpoints_are_opened_with_load_payload_everywhere():
    """No code of the repository opens a brain checkpoint with ``torch.load`` itself: each
    file that still calls it reads something that is not one, named here with what it is."""
    import re

    root = Path(__file__).resolve().parents[1]
    not_a_brain = {
        "brain/checkpoint.py": "load_payload itself",
        "brain/agency/mind.py": "the Mind's policy file (its own torch AdamW state)",
        "brain/agency/sleep.py": "a night's undo point (model and target weights only)",
        "brain/film/align.py": "the vision projector",
        "brain/film/memory.py": "a film's memory",
        "brain/growth/cli.py": "the episodic store",
        "brain/growth/fit.py": "the episodic store",
        "brain/memory/entities.py": "the entity store",
        "brain/memory/episodic.py": "the episodic store",
        "brain/memory/state.py": "the mind state",
        "brain/regionparallel/pipeline.py": "tensors on the wire (weights_only)",
        "brain/regionparallel/remote.py": "a night's undo point of the parts a shard holds (weights_only)",
        "brain/regionparallel/wire.py": "tensors on the wire (weights_only)",
        "brain/research/governance.py": "files redacted as plain tensors (weights_only)",
        "brain/trip.py": "the entity and episodic stores a trip holds back from, as data only (weights_only)",
        "watch.py": "the vision projector",
    }
    calls = re.compile(r"\btorch\.load\(")
    found = set()
    for path in list(root.glob("*.py")) + list((root / "brain").rglob("*.py")) \
            + list((root / "scripts").glob("*.py")):
        if calls.search(path.read_text(encoding="utf-8", errors="replace")):
            found.add(path.relative_to(root).as_posix())
    assert found <= set(not_a_brain), sorted(found - set(not_a_brain))
