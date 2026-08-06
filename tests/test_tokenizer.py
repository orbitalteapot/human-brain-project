"""The byte vocabulary the whole language path depends on."""

from __future__ import annotations

import pytest
import torch

from brain.data import ByteTokenizer


@pytest.mark.parametrize(
    "text",
    [
        "the fox jumps over the log",
        "héllo wörld",
        "日本語のテキスト",
        "punctuation! and — dashes…",
        "",
    ],
)
def test_round_trip(text):
    tokens = ByteTokenizer(256).encode(text)
    assert ByteTokenizer.decode(tokens.tolist()) == text


def test_encode_is_fixed_width_and_padded():
    tokenizer = ByteTokenizer(64)
    tokens = tokenizer.encode("short")
    assert tokens.shape == (64,)
    assert tokens.dtype == torch.long
    assert (tokens[5:] == ByteTokenizer.PAD).all()


def test_pad_never_collides_with_a_real_byte():
    """A NUL in the text must not be mistaken for padding — hence the +1 offset."""
    tokens = ByteTokenizer(16).encode("a\x00b")
    assert tokens[1] != ByteTokenizer.PAD
    assert tokens[:3].tolist() == [ord("a") + 1, 1, ord("b") + 1]


def test_overlong_text_is_truncated_not_dropped():
    tokens = ByteTokenizer(8).encode("abcdefghijklmnop")
    assert tokens.shape == (8,)
    assert ByteTokenizer.decode(tokens.tolist()) == "abcdefgh"


def test_decode_stops_at_first_pad():
    """PAD doubles as end-of-utterance; generation pads after it and decode must stop."""
    assert ByteTokenizer.decode([ord("h") + 1, ord("i") + 1, 0, ord("X") + 1]) == "hi"


def test_decode_surfaces_invalid_bytes_rather_than_dropping_them():
    """An untrained brain emits arbitrary bytes; babble must stay visible, not become ''."""
    assert ByteTokenizer.decode([0xFF + 1, 0xFE + 1]) != ""


def test_vocab_size_covers_pad_plus_every_byte():
    assert ByteTokenizer.VOCAB_SIZE == 257
    assert ByteTokenizer(4).encode("\xff").max() < ByteTokenizer.VOCAB_SIZE
