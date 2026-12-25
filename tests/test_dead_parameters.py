"""No dead parameters, and no buffer the brain or its trainer holds and never reads.

The owner's standing rule is that every part of the brain has a real connection and a
purpose. The day's steps are held per configuration elsewhere (``test_modalities``,
``test_embodiment``, ``test_borrowed_senses``, ``test_language_donor``,
``test_robot_senses``). This file holds:

* the trainer holds a bank of negatives only for an objective the brain has;
* the legacy blocks (``modern_blocks=False``) train, causal narrative included, with no
  dead parameter.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_modalities import loaders_for, tiny, trainer_for  # noqa: E402

from brain import modalities  # noqa: E402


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
