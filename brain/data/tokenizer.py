"""Byte-level tokenization.

Language reaches the brain as raw UTF-8 bytes. Nothing is pretrained: there is no
learned vocabulary, no subword merges, no word list — just the 256 possible byte
values plus a padding symbol that doubles as end-of-utterance. Whatever structure
words have, the language cortex has to discover for itself.

Token 0 is PAD/EOS; byte ``b`` maps to token ``b + 1``, so a genuine NUL byte in
the text never collides with padding.
"""

from __future__ import annotations

from typing import Optional, Sequence

import torch


class ByteTokenizer:
    """Maps text to a fixed-width tensor of byte tokens and back."""

    PAD = 0
    VOCAB_SIZE = 257  # PAD + 256 byte values

    def __init__(self, max_tokens: int = 256):
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self.max_tokens = max_tokens

    def encode(self, text: str, max_tokens: Optional[int] = None) -> torch.Tensor:
        """Encode to a padded ``[max_tokens]`` LongTensor, truncating overlong text."""
        limit = self.max_tokens if max_tokens is None else max_tokens
        raw = text.encode("utf-8")[:limit]
        tokens = torch.full((limit,), self.PAD, dtype=torch.long)
        if raw:
            tokens[: len(raw)] = torch.tensor([b + 1 for b in raw], dtype=torch.long)
        return tokens

    @staticmethod
    def decode(tokens: Sequence[int]) -> str:
        """Decode up to the first PAD. Invalid UTF-8 becomes U+FFFD rather than vanishing.

        An untrained brain emits arbitrary bytes; surfacing them as replacement
        characters keeps babble visible instead of silently decoding to "".
        """
        raw = bytearray()
        for token in tokens:
            value = int(token)
            if value == ByteTokenizer.PAD:
                break
            if 1 <= value <= 256:
                raw.append(value - 1)
        return raw.decode("utf-8", errors="replace")
