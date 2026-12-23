"""The trainer distils through a cut vocabulary, checks identity, and honours the cap.

The pieces were built and tested apart — the teacher's loader, the trimmed vocabulary,
the identity check. These tests run them together through LifespanTrainer, because
each seam is a place distillation can silently turn off: a size check that a cut
vocabulary fails, a fingerprint that looks through the wrapper and agrees for the
wrong reason, a cap that never reaches the loader.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from brain.brain import Brain
from brain.config import Config
from brain.core.backend import CoreSpec, build_core
from brain.core.tokenizer import BPETokenizer
from brain.curriculum import Curriculum
from brain.data import TextCorpusDataset
from brain.data.subvocab import (
    SubVocabulary, always_kept, clear_registry, fingerprint, select_kept,
)
from brain.data.tokenizer import _CACHE, tokenizer_for
from brain.teacher import LanguageTeacher, TeacherSpec
from brain.training import LifespanTrainer

PROSE = ("the quick brown fox jumps over the lazy dog while the cat watches "
         "from the warm windowsill and the kettle starts to sing. ") * 200


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("wiring")
    text = root / "text"
    text.mkdir()
    (text / "book.txt").write_text(PROSE)
    other = root / "other.txt"
    other.write_text("".join(chr(0x3041 + i % 80) for i in range(20000)))

    full_path = root / "teacher.json"
    teacher_tok = BPETokenizer.train([text / "book.txt"], vocab_size=300, save_to=full_path)
    counts = np.zeros(teacher_tok.vocab_size, dtype=np.int64)
    np.add.at(counts, teacher_tok.encode(PROSE[:2000]), 1)
    always = always_kept(teacher_tok)
    kept = select_kept(counts, 1, always["bytes"] + always["special"])
    cut = SubVocabulary(f"bpe:{full_path}", teacher_tok.vocab_size, kept, counts[kept],
                        fingerprint(teacher_tok, kept))
    cut_path = cut.save(root / "vocabulary.json")

    # A different tokenizer of exactly the same size: same width, other tokens.
    stranger_path = root / "stranger.json"
    BPETokenizer.train([other], vocab_size=300, save_to=stranger_path)
    yield {"text": text, "full": full_path, "cut": cut_path, "stranger": stranger_path,
           "kept": len(kept), "teacher_vocab": teacher_tok.vocab_size}
    clear_registry()
    _CACHE.clear()


def config(spec: str) -> Config:
    return dataclasses.replace(
        Config(), tokenizer=spec, model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", sequence_length=2,
        negative_queue_size=64, warmup_steps=1, lifetime_experience_hours=1.0,
    )


def teacher_from(path) -> LanguageTeacher:
    core = build_core(CoreSpec(kind="scratch", preset="tiny", tokenizer_path=str(path), device="cpu"))
    for parameter in core.parameters():
        parameter.requires_grad_(False)
    teacher = LanguageTeacher(TeacherSpec(name="scratch", temperature=2.0))
    teacher.core, teacher.tokenizer = core.eval(), core.tokenizer
    return teacher


def trainer_for(cfg, monkeypatch, teacher) -> LifespanTrainer:
    monkeypatch.setattr(LanguageTeacher, "load", classmethod(lambda cls, spec: teacher))
    return LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=20,
                           curriculum=Curriculum(cfg))


def text_batch(cfg, root):
    return next(iter(DataLoader(TextCorpusDataset(root, cfg, sequence_length=2), batch_size=2)))


def test_a_cut_vocabulary_distils(world, monkeypatch):
    _CACHE.clear()
    cfg = config(f"sub:{world['cut']}")
    trainer = trainer_for(cfg, monkeypatch, teacher_from(world["full"]))
    assert trainer.model.language_production.head.out_features == world["kept"] < world["teacher_vocab"]
    assert trainer.teacher.vocab_size() == world["kept"]
    assert trainer.teacher.agrees_with(trainer.tokenizer)

    metrics = trainer.step("text", text_batch(cfg, world["text"]))
    assert metrics["distillation"] > 0.0
    assert 0.0 <= metrics["teacher_dropped_mass"] < 0.5


def test_the_full_vocabulary_still_distils_and_reports_no_cut(world, monkeypatch):
    _CACHE.clear()
    clear_registry()
    cfg = config(f"bpe:{world['full']}")
    trainer = trainer_for(cfg, monkeypatch, teacher_from(world["full"]))
    metrics = trainer.step("text", text_batch(cfg, world["text"]))
    assert metrics["distillation"] > 0.0
    assert "teacher_dropped_mass" not in metrics


def test_a_same_size_stranger_is_refused(world, monkeypatch, capsys):
    _CACHE.clear()
    clear_registry()
    cfg = config(f"bpe:{world['full']}")
    stranger = teacher_from(world["stranger"])
    assert stranger.tokenizer.vocab_size == tokenizer_for(cfg).vocab_size   # same width
    trainer = trainer_for(cfg, monkeypatch, stranger)
    assert "DISABLED" in capsys.readouterr().out
    metrics = trainer.step("text", text_batch(cfg, world["text"]))
    assert metrics["distillation"] == 0.0


def test_a_cut_from_another_teacher_is_refused(world, monkeypatch):
    _CACHE.clear()
    cfg = config(f"sub:{world['cut']}")
    tokenizer = tokenizer_for(cfg)
    assert not teacher_from(world["stranger"]).agrees_with(tokenizer)


def test_the_memory_cap_reaches_the_loader(world, monkeypatch):
    seen = {}

    def capture(cls, spec):
        seen["spec"] = spec
        return LanguageTeacher(spec)                    # not ready: nothing loads

    monkeypatch.setattr(LanguageTeacher, "load", classmethod(capture))
    cfg = dataclasses.replace(config("byte"), teacher="anything", teacher_max_gb=6.5)
    LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=5, curriculum=Curriculum(cfg))
    assert seen["spec"].max_resident_gb == 6.5


def test_a_negative_cap_is_refused_at_once():
    with pytest.raises(ValueError, match="teacher_max_gb"):
        dataclasses.replace(Config(), teacher_max_gb=-1.0).validate() \
            if hasattr(Config, "validate") else Config(teacher_max_gb=-1.0)
