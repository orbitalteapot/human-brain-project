"""The module trainers (train_hearing.py, train_vision.py) measure what their docstrings
promise: each holds a little of its corpus out of training and scores the organ on it at
``run_module``'s held-out interval, so a long run says how its ear or its eyes are doing."""

from __future__ import annotations

import dataclasses
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain import Brain  # noqa: E402
from brain.config import Config  # noqa: E402


@pytest.fixture(scope="module")
def tiny() -> Config:
    return dataclasses.replace(
        Config(), model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", episodic_capacity=200, sequence_length=2,
    )


def wired(module, monkeypatch, argv):
    """What the trainer's main hands run_module (its loader factory and its evaluate),
    without training anything."""
    given = {}
    monkeypatch.setattr(module, "run_module", lambda **kwargs: given.update(kwargs))
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    return given


def trainer_for(cfg):
    model = Brain(cfg)
    return SimpleNamespace(model=model, cfg=cfg, device=torch.device("cpu"))


def test_the_ear_is_scored_on_utterances_it_never_trains_on(speech_dir, tiny, monkeypatch):
    import train_hearing

    given = wired(train_hearing, monkeypatch, ["train_hearing.py", str(speech_dir), "--workers", "0"])
    loader = given["loader_factory"](tiny)
    scores = given["evaluate"](trainer_for(tiny))
    assert {"wer", "cer", "samples"} <= set(scores), scores
    assert scores["samples"] == 2                        # half of a corpus of four ...
    assert len(loader.dataset.utterances) == 2           # ... and the other half trained on
    held = train_hearing.hold_out(type(loader.dataset)(speech_dir, tiny))
    assert not set(held["path"]) & {str(u.audio) for u in loader.dataset.utterances}


def test_a_corpus_of_one_utterance_holds_nothing_out(speech_dir, tiny, tmp_path):
    import train_hearing
    from brain.data import SpeechCorpusDataset

    dataset = SpeechCorpusDataset(speech_dir, tiny)
    dataset.utterances = dataset.utterances[:1]
    assert train_hearing.hold_out(dataset) is None
    assert len(dataset.utterances) == 1                  # it still trains on what it has


def test_the_eyes_are_scored_on_a_film_they_never_train_on(video_file, tiny, tmp_path, monkeypatch):
    import train_vision

    films = tmp_path / "video"
    films.mkdir()
    for name in ("a.mp4", "b.mp4"):
        shutil.copy(video_file, films / name)
        shutil.copy(video_file.with_suffix(".transcript.jsonl"), (films / name).with_suffix(".transcript.jsonl"))
    given = wired(train_vision, monkeypatch, ["train_vision.py", str(films), "--workers", "0"])
    loader = given["loader_factory"](tiny)
    assert [p.name for p in loader.dataset.paths] == ["a.mp4"]
    scores = given["evaluate"](trainer_for(tiny))
    assert {"slot_usage_entropy", "slot_usage_uniformity"} <= set(scores), scores
    assert any(key.startswith("recall") or "retrieval" in key for key in scores), scores


def test_a_single_film_is_all_trained_on_and_nothing_is_scored(video_file, tiny, tmp_path, monkeypatch):
    import train_vision

    films = tmp_path / "video"
    films.mkdir()
    shutil.copy(video_file, films / "only.mp4")
    given = wired(train_vision, monkeypatch, ["train_vision.py", str(films), "--workers", "0"])
    loader = given["loader_factory"](tiny)
    assert [p.name for p in loader.dataset.paths] == ["only.mp4"]
    assert given["evaluate"](trainer_for(tiny)) == {}
