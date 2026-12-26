"""Defects found by reviewing the brain package, each held by the test that proved it.

Tiny brains on the CPU, as the rest of the suite builds them.
"""

from __future__ import annotations

import dataclasses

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
