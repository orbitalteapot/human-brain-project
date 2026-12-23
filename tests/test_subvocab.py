"""A teacher's vocabulary cut to the corpus, without losing any text.

A BPE vocabulary trained on synthetic text stands in for the teacher's (huggingface.co
is not reachable from the test machine). Part of the corpus decides which tokens are
kept; the rest, plus words the vocabulary never saw, must still round-trip exactly.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from brain.core.tokenizer import BPETokenizer, HFTokenizer
from brain.data.subvocab import (
    Respeller, SubVocabTokenizer, SubVocabulary, always_kept, build_subvocab_tokenizer,
    clear_registry, dropped_mass, fingerprint, gather_teacher_logits, select_kept,
    student_width, subvocabulary_for, teacher_logits,
)

ROOT = Path(__file__).resolve().parent.parent
SYLLABLES = ["ka", "ri", "mo", "the", "an", "ing", "er", "st", "ou", "lo", "ve", "qu",
             "ø", "é", "日", "本"]


def _lines(seed: int, count: int):
    rng = random.Random(seed)
    lexicon = ["".join(rng.choice(SYLLABLES) for _ in range(rng.randint(1, 4)))
               for _ in range(800)]
    return [" ".join(rng.choice(lexicon) for _ in range(12)) for _ in range(count)]


@pytest.fixture(scope="module")
def teacher(tmp_path_factory):
    folder = tmp_path_factory.mktemp("subvocab")
    lines = _lines(0, 4000)
    corpus = folder / "corpus.txt"
    corpus.write_text("\n".join(lines), encoding="utf-8")
    path = folder / "tokenizer.json"
    tokenizer = BPETokenizer.train([corpus], vocab_size=1500, save_to=path)
    yield tokenizer, path, lines
    clear_registry()


@pytest.fixture(scope="module")
def cut(teacher):
    tokenizer, path, lines = teacher
    counts = np.zeros(tokenizer.vocab_size, dtype=np.int64)
    for line in lines[:150]:
        np.add.at(counts, tokenizer.encode(line), 1)
    always = always_kept(tokenizer)
    kept = select_kept(counts, 2, always["bytes"] + always["special"])
    sub = SubVocabulary(f"bpe:{path}", tokenizer.vocab_size, kept, counts[kept],
                        fingerprint(tokenizer, kept))
    return sub, SubVocabTokenizer(tokenizer, sub, max_tokens=64)


def test_cut_is_real_and_keeps_bytes_and_specials(teacher, cut):
    tokenizer, _, _ = teacher
    sub, student = cut
    assert 256 + 5 < sub.size < tokenizer.vocab_size
    always = always_kept(tokenizer)
    assert len(always["bytes"]) == 256
    assert all(sub.is_kept(i) for i in always["bytes"] + always["special"])
    assert student.vocab_size == student.VOCAB_SIZE == sub.size
    assert student.pad_id == student.PAD == int(sub.teacher_to_student[tokenizer.pad_id])


def test_kept_ids_map_one_to_one(cut):
    sub, _ = cut
    ids = torch.tensor(sub.kept)
    assert sub.to_student(ids).tolist() == list(range(sub.size))
    assert sub.to_teacher(torch.arange(sub.size)).tolist() == sub.kept
    assert int((sub.teacher_to_student >= 0).sum()) == sub.size


@pytest.mark.parametrize("seed", [7, 8])
def test_round_trip_with_cut_tokens_and_unseen_words(teacher, cut, seed):
    tokenizer, _, lines = teacher
    sub, student = cut
    texts = lines[2000:2100] + [
        "Ellingsworth went to Trondheim, naïve — 日本語 ✓ \x00\ttab\n\n  end",
        "", " ", "zzzzqqqq",
    ]
    rng = random.Random(seed)
    grew = 0
    for text in rng.sample(texts, 40) + texts[-4:]:
        teacher_ids = tokenizer.encode(text)
        ids = student.encode_ids(text)
        assert all(0 <= i < sub.size for i in ids)
        assert student.decode(ids) == text
        grew += len(ids) - len(teacher_ids)
        if any(not sub.is_kept(i) for i in teacher_ids):
            assert len(ids) > len(teacher_ids)
    assert grew > 0, "the test text should contain cut tokens"


def test_respelling_uses_kept_pieces_shorter_than_bytes(teacher, cut):
    tokenizer, _, _ = teacher
    sub, student = cut
    respeller = Respeller(tokenizer)
    cut_ids = [i for i in range(tokenizer.vocab_size) if not sub.is_kept(i)]
    assert cut_ids
    lengths, byte_lengths = [], []
    for teacher_id in cut_ids:
        pieces = student.spell(teacher_id)
        assert pieces and all(0 <= p < sub.size for p in pieces)
        # The pieces are exactly the token's bytes.
        assert b"".join(respeller.token_bytes(int(sub.kept[p])) for p in pieces) == \
            respeller.token_bytes(teacher_id)
        lengths.append(len(pieces))
        byte_lengths.append(len(respeller.token_bytes(teacher_id)))
    assert np.mean(lengths) < np.mean(byte_lengths)
    bytes_only = SubVocabTokenizer(tokenizer, sub, respeller=Respeller(tokenizer, merges=False))
    assert [len(bytes_only.spell(i)) for i in cut_ids] == byte_lengths


def test_padded_encode_matches_adapter_contract(cut):
    _, student = cut
    tokens = student.encode("the ka mo")
    assert tokens.shape == (64,) and tokens.dtype == torch.long
    ids = student.encode_ids("the ka mo")
    assert tokens[: len(ids)].tolist() == ids
    assert (tokens[len(ids):] == student.pad_id).all()
    assert student.encode_ids("the", add_eos=True)[-1] == student.eos_id
    assert student.decode(tokens) == "the ka mo"


def test_hf_backend_matches_bpe_backend(teacher, cut):
    transformers = pytest.importorskip("transformers")
    tokenizer, _, lines = teacher
    sub, student = cut
    fast = transformers.PreTrainedTokenizerFast(
        tokenizer_object=tokenizer._backend, eos_token="<|eos|>", pad_token="<|pad|>"
    )
    hf = HFTokenizer(fast)
    assert sub.matches(hf)
    other = SubVocabTokenizer(hf, sub, max_tokens=64)
    for text in lines[3000:3030] + ["Ellingsworth naïve 日本語"]:
        assert other.encode_ids(text) == student.encode_ids(text)
        assert other.decode(other.encode_ids(text)) == text


def test_gathered_logits_are_teacher_softmax_renormalised(cut):
    sub, _ = cut
    torch.manual_seed(0)
    logits = torch.randn(2, 5, sub.teacher_vocab_size + 7)  # a padded head
    gathered = gather_teacher_logits(logits, sub)
    assert gathered.shape == (2, 5, sub.size)
    full = logits[..., : sub.teacher_vocab_size].softmax(-1)
    kept = full[..., sub.kept]
    expected = kept / kept.sum(-1, keepdim=True)
    assert torch.allclose(gathered.softmax(-1), expected, atol=1e-6)
    mass = dropped_mass(logits, sub)
    assert mass.shape == (2, 5)
    assert torch.allclose(mass, 1 - kept.sum(-1), atol=1e-5)


def test_dropped_mass_extremes_and_short_head(cut):
    sub, _ = cut
    width = sub.teacher_vocab_size
    on_kept = torch.full((1, width), -1e4)
    on_kept[0, sub.kept[-1]] = 10.0
    assert float(dropped_mass(on_kept, sub)) < 1e-6
    cut_id = next(i for i in range(width) if not sub.is_kept(i))
    on_cut = torch.full((1, width), -1e4)
    on_cut[0, cut_id] = 10.0
    assert float(dropped_mass(on_cut, sub)) > 0.999
    short = torch.zeros(1, sub.kept[-1])  # head lacks the last kept id
    gathered = gather_teacher_logits(short, sub)
    assert gathered.shape == (1, sub.size) and float(gathered[0, -1]) == -1e4


def test_teacher_hooks_map_both_ways(teacher, cut):
    tokenizer, _, _ = teacher
    sub, student = cut

    class Core:
        device = torch.device("cpu")
        seen = None

        def forward(self, input_ids):
            Core.seen = input_ids
            return torch.randn(*input_ids.shape, tokenizer.vocab_size)

    clear_registry()
    assert subvocabulary_for(tokenizer) is None
    assert student_width(tokenizer) == tokenizer.vocab_size
    from brain.data.subvocab import register

    register(sub)
    assert subvocabulary_for(tokenizer) is sub
    assert student_width(tokenizer) == sub.size
    tokens = student.encode("the ka mo").unsqueeze(0)
    out = teacher_logits(Core(), tokens, tokenizer)
    assert out.shape == (1, 64, sub.size)
    assert Core.seen.tolist() == sub.to_teacher(tokens).tolist()
    clear_registry()


def test_wrong_tokenizer_is_refused(cut, tmp_path):
    sub, _ = cut
    other_corpus = tmp_path / "other.txt"
    other_corpus.write_text("\n".join(_lines(99, 2000)), encoding="utf-8")
    other = BPETokenizer.train([other_corpus], vocab_size=1500)
    if other.vocab_size == sub.teacher_vocab_size:
        assert not sub.matches(other)
    with pytest.raises(ValueError):
        SubVocabTokenizer(other, sub)


def test_script_end_to_end(teacher, tmp_path):
    tokenizer, path, lines = teacher
    text = tmp_path / "corpus" / "books"
    video = tmp_path / "corpus" / "video"
    text.mkdir(parents=True)
    video.mkdir(parents=True)
    (text / "book.txt").write_text("\n".join(lines[:600]), encoding="utf-8")
    (video / "a.srt").write_text(
        "1\n00:00:01,000 --> 00:00:02,000\n<i>Ellingsworth went home</i>\n", encoding="utf-8")
    (video / "b.vtt").write_text(
        "WEBVTT\n\ncue-1\n00:00.000 --> 00:01.000\nGood morning, Trondheim\n",
        encoding="utf-8")
    (video / "c.transcript.jsonl").write_text(
        json.dumps({"start": 0, "end": 1, "text": "remember the fjord"}) + "\n",
        encoding="utf-8")
    out = tmp_path / "vocabulary.json"
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_vocabulary.py"),
         "--teacher", f"bpe:{path}", str(text), str(video), "--out", str(out),
         "--min-count", "2", "--model-dim", "64"],
        capture_output=True, text=True, cwd=ROOT, timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "coverage" in result.stdout and "saves" in result.stdout
    record = json.loads(out.read_text())
    assert record["teacher_vocab_size"] == tokenizer.vocab_size
    assert record["kept"] == sorted(record["kept"]) and len(record["counts"]) == record["size"]
    assert record["meta"]["per_root"][str(video)]["tokens"] > 0
    student = build_subvocab_tokenizer(f"sub:{out}", max_tokens=32)
    assert student.vocab_size == record["size"] < tokenizer.vocab_size
    sample = "Ellingsworth remembered Trondheim, naïve 日本語"
    assert student.decode(student.encode_ids(sample)) == sample
    assert subvocabulary_for(tokenizer) is student.subvocab
    clear_registry()
