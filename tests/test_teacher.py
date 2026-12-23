"""Language from another model, from the first step — tested in a real subword vocabulary.

Every other test runs the byte tokenizer, which is exactly the case where none of this
code is exercised: a 257-token vocabulary has no padded teacher head, no token ids past
256, no tens-of-gigabyte logits. These tests train a BPE vocabulary on the fixture
corpus, give the brain and a scratch teacher that same vocabulary, and run the whole
brain through it — so a regression to byte assumptions anywhere fails here.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from brain.brain import Brain
from brain.config import Config
from brain.core.backend import CoreSpec, build_core
from brain.core.tokenizer import BPETokenizer
from brain.curriculum import Curriculum
from brain.data import MediaWindowDataset, SpeechCorpusDataset, TextCorpusDataset
from brain.data.tokenizer import ByteTokenizer, _CACHE, tokenizer_for
from brain.teacher import (
    LanguageTeacher, TeacherSpec, align_vocabulary, distillation_loss, reading_losses,
)
from brain.training import LifespanTrainer


@pytest.fixture(scope="module")
def vocabulary(text_dir, tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("bpe") / "tokenizer.json"
    BPETokenizer.train(sorted(text_dir.glob("*.txt")), vocab_size=400, save_to=path)
    return f"bpe:{path}"


@pytest.fixture(scope="module")
def subword(vocabulary) -> Config:
    _CACHE.clear()
    return dataclasses.replace(
        Config(), tokenizer=vocabulary,
        model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", sequence_length=3,
        negative_queue_size=64, warmup_steps=2, lifetime_experience_hours=1.0,
    )


def scratch_teacher(vocabulary: str) -> LanguageTeacher:
    """A teacher that loads offline: a small scratch core sharing the brain's BPE."""
    path = vocabulary.split(":", 1)[1]
    core = build_core(CoreSpec(kind="scratch", preset="tiny", tokenizer_path=path, device="cpu"))
    for parameter in core.parameters():
        parameter.requires_grad_(False)
    teacher = LanguageTeacher(TeacherSpec(name="scratch-teacher", temperature=2.0))
    teacher.core, teacher.tokenizer = core.eval(), core.tokenizer
    return teacher


@pytest.fixture
def trainer(subword, vocabulary) -> LifespanTrainer:
    trainer = LifespanTrainer(
        Brain(subword), subword, torch.device("cpu"), total_steps=50,
        curriculum=Curriculum(subword),
    )
    trainer.teacher = scratch_teacher(vocabulary)
    return trainer


# ------------------------------------------------------------- vocabulary
def test_the_language_path_speaks_the_configured_vocabulary(subword):
    vocab = tokenizer_for(subword).vocab_size
    brain = Brain(subword)
    assert brain.language_production.head.out_features == vocab
    assert brain.language_cortex.embedding.num_embeddings == vocab
    assert vocab != ByteTokenizer.VOCAB_SIZE


def test_reading_and_writing_share_one_lexicon(subword):
    brain = Brain(subword)
    lexicon = brain.language_production.embedding.weight
    assert brain.language_cortex.embedding.weight is lexicon
    assert brain.language_production.head.weight is lexicon
    # Counted once, not three times.
    total = sum(p.numel() for p in brain.parameters())
    assert total == sum(p.numel() for p in {id(p): p for p in brain.parameters()}.values())


def test_hearing_stays_on_characters(subword):
    assert Brain(subword).auditory_cortex.ctc_head.out_features == ByteTokenizer.VOCAB_SIZE


def test_the_byte_brain_is_unchanged():
    brain = Brain(dataclasses.replace(Config(), model_dim=64, transformer_heads=4, memory_dim=96,
                                      transformer_layers=1, text_tokens=32, param_dtype="fp32"))
    # Byte checkpoints keep separate reading and writing tables.
    assert brain.language_cortex.embedding.weight is not brain.language_production.embedding.weight
    assert brain.language_production.head.out_features == ByteTokenizer.VOCAB_SIZE


def test_prose_is_read_in_the_teachers_tokens_not_as_bytes(subword, text_dir):
    sample = next(iter(TextCorpusDataset(text_dir, subword, sequence_length=2)))
    tokens = sample["text"].reshape(-1).tolist()
    text = tokenizer_for(subword).decode(tokens)
    assert "quick brown fox" in text or "happy families" in text
    # Real subwords: the same window covers several times more prose than bytes would.
    assert len(text) > 2 * len(tokens)


def test_speech_carries_characters_for_hearing_and_tokens_for_language(subword, speech_dir):
    sample = next(iter(SpeechCorpusDataset(speech_dir, subword)))
    spelled = ByteTokenizer.decode(sample["ctc_text"][: int(sample["ctc_length"])].tolist())
    worded = tokenizer_for(subword).decode(sample["text"].tolist())
    assert spelled.strip() == worded.strip()
    assert int(sample["ctc_length"]) > int(sample["text_length"])


def test_language_hidden_is_what_language_model_projects(subword):
    # Eval mode: dropout would give the two passes different masks.
    broca = Brain(subword).language_production.eval()
    tokens = torch.randint(1, broca.vocab_size, (2, 9))
    assert torch.allclose(broca.head(broca.language_hidden(tokens)),
                          broca.language_model(tokens), atol=1e-5)


# ----------------------------------------------------------- distillation
def test_teacher_logits_are_aligned_to_the_shared_vocabulary():
    wider = torch.randn(1, 4, 105)
    narrower = torch.randn(1, 4, 99)
    assert align_vocabulary(wider, 100).shape[-1] == 100
    padded = align_vocabulary(narrower, 100)
    assert padded.shape[-1] == 100 and float(padded.softmax(-1)[..., 99:].max()) == 0.0


def test_mismatched_vocabularies_are_refused_not_broadcast():
    with pytest.raises(ValueError, match="undefined"):
        distillation_loss(torch.randn(1, 3, 50), torch.randn(1, 3, 100))


def test_a_teacher_with_another_vocabulary_is_not_used(trainer):
    assert trainer.teacher.agrees_with(trainer.model.language_production.vocab_size)
    assert not trainer.teacher.agrees_with(ByteTokenizer.VOCAB_SIZE)


def test_sparse_distillation_equals_the_exact_kl_at_full_width():
    torch.manual_seed(0)
    hidden = torch.randn(2, 21, 16, requires_grad=True)
    head = nn.Linear(16, 30)
    tokens = torch.randint(0, 30, (2, 21))
    teacher_logits = torch.randn(2, 21, 30)
    p = (teacher_logits[:, :-1] / 2.0).softmax(-1)
    targets = {"indices": torch.arange(30).expand(2, 20, 30).contiguous(),
               "probabilities": p, "temperature": 2.0}
    sparse = reading_losses(hidden, head, tokens, teacher=targets, chunk=6)["distillation"]
    exact = distillation_loss(head(hidden)[:, :-1], teacher_logits[:, :-1], temperature=2.0)
    assert torch.allclose(sparse, exact, atol=1e-4)


def test_the_teacher_speaks_from_day_one(trainer, subword, text_dir):
    trainer.curriculum.experience_seconds = 0.0           # newborn: cannot read yet
    assert trainer.curriculum.gate("reading") == 0.0
    assert trainer.curriculum.gate("teacher") == 1.0
    batch = next(iter(DataLoader(TextCorpusDataset(text_dir, subword, sequence_length=2), batch_size=2)))
    metrics = trainer.step("text", batch)
    assert metrics["distillation"] > 0.0
    assert "bits_per_token" in metrics and "bits_per_byte" not in metrics


def test_distillation_pulls_the_brain_toward_the_teacher(subword, vocabulary, text_dir):
    """Causal, not merely downhill: teaching must close the gap to the teacher further
    than reading the same text alone does. Same seed, same data, same steps; the only
    difference is whether the distillation term is in the loss. Both arms measure it."""
    cfg = dataclasses.replace(subword, learning_rate=3e-3, warmup_steps=1)
    batch = next(iter(DataLoader(TextCorpusDataset(text_dir, cfg, sequence_length=2), batch_size=2)))
    gaps = {}
    for weight in (0.0, 1.0):
        torch.manual_seed(0)
        arm = dataclasses.replace(cfg, distillation_weight=weight)
        trainer = LifespanTrainer(Brain(arm), arm, torch.device("cpu"), total_steps=100,
                                  curriculum=Curriculum(arm))
        torch.manual_seed(1)
        trainer.teacher = scratch_teacher(vocabulary)
        for _ in range(25):
            last = trainer.step("text", batch)["distillation"]
        gaps[weight] = last
    assert gaps[1.0] < 0.7 * gaps[0.0], gaps


def test_the_teacher_never_trains_and_is_not_saved(trainer, subword, text_dir, tmp_path):
    before = [p.clone() for p in trainer.teacher.core.parameters()]
    batch = next(iter(DataLoader(TextCorpusDataset(text_dir, subword, sequence_length=2), batch_size=2)))
    trainer.step("text", batch)
    assert all(torch.equal(a, b) for a, b in zip(before, trainer.teacher.core.parameters()))
    path = tmp_path / "brain.pt"
    trainer.save(path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    assert not any("teacher" in key for key in payload)
    assert not any(key.startswith("teacher") for key in payload["model"])


def test_no_parameter_is_dead_in_a_subword_brain(trainer, subword, video_file, text_dir, speech_dir):
    """The dead-parameter guarantee, re-measured with a real vocabulary and a teacher."""
    trainer.curriculum.experience_seconds = subword.target_experience_seconds * 0.9
    loaders = {
        "media": DataLoader(MediaWindowDataset(video_file, subword, sequence_length=3), batch_size=2),
        "text": DataLoader(TextCorpusDataset(text_dir, subword, sequence_length=2), batch_size=2),
        "speech": DataLoader(SpeechCorpusDataset(speech_dir, subword), batch_size=2,
                             collate_fn=SpeechCorpusDataset.collate),
    }
    model = trainer.model
    assert all(p.requires_grad for p in model.parameters()), "a grown brain has nothing frozen"
    reached = {name: False for name, p in model.named_parameters() if p.requires_grad}
    for _ in range(3):
        for source, loader in loaders.items():
            model.zero_grad(set_to_none=True)
            trainer.step(source, next(iter(loader)))
            for name, parameter in model.named_parameters():
                if parameter.grad is not None and float(parameter.grad.abs().sum()) > 0:
                    reached[name] = True
    dead = [name for name, ok in reached.items() if not ok]
    assert not dead, dead


@pytest.mark.parametrize("chunk", [1, 5, 7, 32, 64])
def test_one_description_equals_the_two_passes_it_replaced(subword, chunk):
    """describe_terms must equal language_production_loss(forward(...)), the old
    correctness label and the old evidence — for every chunk size, including ones where
    the last chunk is not fully masked (the case an earlier version got wrong)."""
    from brain.losses import language_production_loss
    from brain.selfhood.metacognition import prediction_evidence

    torch.manual_seed(0)
    broca = Brain(subword).language_production.eval()
    state = torch.randn(3, subword.model_dim, requires_grad=True)
    context = torch.randn(3, 5, subword.model_dim)
    tokens = torch.randint(3, broca.vocab_size, (3, subword.text_tokens))
    tokens[1, 9:] = broca.pad_id
    present = torch.tensor([True, True, False])
    # Make part of the answer right, so correctness is tested on something non-zero.
    with torch.no_grad():
        guess = broca(state, tokens, context=context)[:, : tokens.shape[1]].argmax(-1)
    tokens[0, :12] = guess[0, :12]

    logits = broca(state, tokens, context=context)
    old_loss = language_production_loss(logits, tokens, present, pad=broca.pad_id)
    valid = tokens.ne(broca.pad_id)
    predicted = logits[:, : tokens.shape[1]].argmax(-1)
    old_correct = (predicted.eq(tokens) & valid).sum(1).float() / valid.sum(1).clamp_min(1).float()

    new = broca.describe_terms(state, tokens, present, context=context, chunk=chunk)
    assert torch.allclose(new["loss"], old_loss, atol=1e-5)
    assert torch.allclose(new["correct"], old_correct)
    assert float(new["correct"][0]) > 0.0
    assert torch.allclose(new["evidence"], prediction_evidence(logits), atol=1e-5)
    grad_old = torch.autograd.grad(old_loss, state, retain_graph=True)[0]
    grad_new = torch.autograd.grad(new["loss"], state)[0]
    assert torch.allclose(grad_old, grad_new, atol=1e-6)
