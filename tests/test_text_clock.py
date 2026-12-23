"""Reading ages the being by the prose it covers, not by how many tokens that took.

The clock converts reading to lived time by bytes. Counting tokens as bytes is right
only for the byte vocabulary: under a teacher's subword vocabulary a token is ~4 bytes,
and the being aged ~4x too slowly on everything it read — which shifts every
developmental gate and diet keyed to age.
"""

from __future__ import annotations

import dataclasses
import io

import pytest
import torch

from brain.config import Config
from brain.core.tokenizer import BPETokenizer
from brain.data.text import TextCorpusDataset, _TokenQueue, prose_pieces
from brain.data.tokenizer import _CACHE, tokenizer_for
from brain.training import experience_seconds

PROSE = ("It was the best of times, it was the worst of times, it was the age of wisdom, "
         "it was the age of foolishness, it was the epoch of belief. ") * 300


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    root = tmp_path_factory.mktemp("prose")
    (root / "book.txt").write_text(PROSE)
    vocab = tmp_path_factory.mktemp("bpe") / "tok.json"
    BPETokenizer.train([root / "book.txt"], vocab_size=300, save_to=vocab)
    return root, f"bpe:{vocab}"


def lived(root, cfg) -> float:
    _CACHE.clear()
    seconds = 0.0
    for item in TextCorpusDataset(root, cfg, sequence_length=2, repeat=False):
        batch = {"text": item["text"].unsqueeze(0),
                 "text_bytes": item["text_bytes"].unsqueeze(0)}
        seconds += experience_seconds("text", batch, cfg)
    return seconds


def test_the_same_prose_ages_it_the_same_in_either_vocabulary(corpus):
    root, spec = corpus
    base = dataclasses.replace(Config(), text_tokens=32)
    by_bytes = lived(root, base)
    by_subwords = lived(root, dataclasses.replace(base, tokenizer=spec))
    whole = len(PROSE.encode("utf-8"))
    # Each reading drops its own trailing partial window, so both fall a little short.
    assert by_bytes > 0 and by_subwords > 0
    assert abs(by_subwords - by_bytes) / by_bytes < 0.05, (by_bytes, by_subwords)
    assert by_subwords <= experience_seconds("text", {"text_bytes": torch.tensor(whole)}, base)


def test_without_text_bytes_a_token_still_counts_as_a_byte():
    cfg = Config()
    tokens = torch.ones(2, 3, 32, dtype=torch.long)
    assert experience_seconds("text", {"text": tokens}, cfg) == \
        experience_seconds("text", {"text_bytes": torch.tensor(tokens.numel())}, cfg)


def test_a_file_with_no_line_breaks_streams_in_bounded_memory():
    block = 1 << 12
    text = ("word " * 400_000)                           # ~2 MB, no newline
    pieces = list(prose_pieces(io.StringIO(text), block=block))
    assert "".join(pieces) == text
    assert max(len(p) for p in pieces) <= 2 * block
    hard = "x" * 50_000                                   # no whitespace at all
    assert "".join(prose_pieces(io.StringIO(hard), block=block)) == hard


def test_the_token_queue_is_linear_and_conserves_bytes():
    queue = _TokenQueue()
    total_bytes = 0
    taken_bytes = 0
    for piece in range(200):
        ids = list(range(37))
        queue.extend(ids, 150)
        total_bytes += 150
        while len(queue) >= 64:
            chunk, covered = queue.take(64)
            assert len(chunk) == 64
            taken_bytes += covered
        assert queue.stored < 64 + 37 + 1                 # never more than a window + a piece
    left = len(queue)
    assert taken_bytes <= total_bytes
    assert total_bytes - taken_bytes <= 150 * (left // 37 + 2)
