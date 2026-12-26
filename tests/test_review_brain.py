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
