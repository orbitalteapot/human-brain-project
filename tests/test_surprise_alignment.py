"""Surprise is how wrong the last moment's prediction was about this one.

Training scores the cerebellum's prediction made at t against the workspace at t+1.
Conversation and Brain.think scored the prediction of the NEXT moment against the
CURRENT one — the future graded against the present — so the surprise the self felt
live was not the quantity it was trained on.

And against the workspace training predicts: the moment as perceived alone, through the
target modules (``LifespanTrainer._target_workspace``) — not the online workspace with
memory, narrative and self in it, which the cerebellum never learned to predict
(``brain/interface/continuity.py``; measured 4-6x training's error on the same film).
"""

from __future__ import annotations

import dataclasses

import torch

from brain.brain import Brain
from brain.config import Config
from brain.interface import InteractionSession
from brain.interface.continuity import Continuity, perceived_target

CFG = dataclasses.replace(
    Config(), model_dim=64, transformer_heads=4, memory_dim=96, transformer_layers=1,
    frame_encoder_layers=1, temporal_encoder_layers=1, auditory_layers=1,
    text_encoder_layers=1, language_production_layers=1, narrative_layers=1,
    video_frames=2, num_object_slots=3, workspace_audio_tokens=4, workspace_text_tokens=4,
    workspace_memory_tokens=2, text_tokens=32, param_dtype="fp32", episodic_capacity=200,
)


def test_live_surprise_scores_the_previous_prediction(monkeypatch):
    torch.manual_seed(0)
    brain = Brain(CFG).eval()
    session = InteractionSession(brain, CFG, torch.device("cpu"), ear_backend="learned")
    felt = []
    original = Continuity.felt_surprise

    def spy(self, state, surprise):
        # The moment's own surprise; what the self-loop perceives of it is the last
        # chunk's mean, as in training (tests/test_continuity.py).
        felt.append(float(surprise))
        return original(self, state, surprise)

    monkeypatch.setattr(Continuity, "felt_surprise", spy)
    seen = []
    original_encode = brain.encode

    def recorded(**kwargs):
        seen.append(kwargs)
        return original_encode(**kwargs)

    monkeypatch.setattr(brain, "encode", recorded)
    with torch.no_grad():
        session.perceive("hello")
        predicted = session._predicted_next.clone()
        out = session.perceive("a red cup")
        moment = seen[-1]
        target = perceived_target(
            brain, CFG, video=moment["video"], audio=moment["audio"], text=moment["text"],
            sensors=moment["sensors"], telemetry=moment["telemetry"], drives=moment["drives"],
            age_fraction=moment["age_fraction"], language_gate=moment["language_gate"])
    expected = float(brain.cerebellum.surprise(predicted, target).mean())
    assert felt[0] == 0.0                              # nothing was predicted yet
    assert abs(felt[1] - expected) < 1e-6
    wrong = float(brain.cerebellum.surprise(
        brain.cerebellum.predict_next_passive(out["memory"]), out["workspace"]).mean())
    assert abs(felt[1] - wrong) > 1e-6                 # not the old, misaligned score
    online = float(brain.cerebellum.surprise(predicted, out["workspace"]).mean())
    assert abs(felt[1] - online) > 1e-6                # nor graded against the online workspace


def test_think_scores_the_prediction_it_is_given():
    torch.manual_seed(0)
    brain = Brain(CFG).eval()
    senses = dict(
        video=torch.rand(1, CFG.video_frames, 3, CFG.image_size, CFG.image_size),
        audio=torch.randn(1, CFG.audio_samples) * 0.1,
        text=torch.randint(1, 200, (1, CFG.text_tokens)),
        sensors=torch.zeros(1, CFG.sensor_dim), telemetry=torch.zeros(1, CFG.telemetry_dim),
        drives=torch.zeros(1, CFG.drive_dim), age_fraction=torch.zeros(1, 1),
        language_gate=torch.ones(1, 1),
    )
    with torch.no_grad():
        first = brain.think(speak=False, **senses)
        assert float(first["surprise"].abs().sum()) == 0.0
        second = brain.think(speak=False, previous_prediction=first["predicted_next"], **senses)
        # The moment grades the prediction it is given against what the world model is trained
        # to predict (``perceived_target``: perception alone, here through this brain's own
        # modules since no slow copy is passed), not against the online workspace.
        target = perceived_target(brain, CFG, **senses)
    expected = brain.cerebellum.surprise(first["predicted_next"], target)
    assert torch.allclose(second["surprise"], expected)
    online = brain.cerebellum.surprise(first["predicted_next"], second["workspace"])
    assert not torch.allclose(second["surprise"], online)
