"""Tokenization for the brain's language path.

Two kinds, behind one interface, chosen by ``cfg.tokenizer``.

**byte** — the original scheme: 256 byte values plus a pad that doubles as
end-of-utterance. Nothing is pretrained and nothing is borrowed. It is also the reason
the language path is capped at about 57 words of context: ``text_tokens`` is 256 and a
byte is a quarter of a word.

**A shared subword vocabulary** — the tokenizer belonging to a teacher model, or a BPE
vocabulary trained on your own corpus. This does two things at once. It multiplies the
context by roughly 4.5 for the same token budget, and — the reason it exists — it lets
the brain and a teacher model speak the same token space, which is what token-level
distillation requires. You cannot take a KL divergence between distributions over
different vocabularies.

The factory is cached per specification so every caller gets the same instance without
threading one through a dozen signatures. The cortices read ``vocab_size`` off it, so
switching the specification resizes the language heads and the CTC head together.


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
        # Lowercase aliases so a byte tokenizer and a subword one are interchangeable
        # wherever one is read off ``tokenizer_for(cfg)``.
        self.vocab_size = self.VOCAB_SIZE
        self.pad_id = self.PAD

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


# ------------------------------------------------------------------- registry
_CACHE: dict = {}


def build_tokenizer(spec: str = "byte", max_tokens: int = 256):
    """A tokenizer from a specification string.

        byte                  the 256-value byte vocabulary (default)
        bpe:<path>            a BPE vocabulary trained on your corpus
        hf:<model name>       the tokenizer belonging to an open-weights model

    The last two make the brain and a teacher share a token space, which is the
    precondition for learning language from another model rather than from scratch.
    """
    spec = (spec or "byte").strip()
    key = (spec, max_tokens)
    if key in _CACHE:
        return _CACHE[key]

    kind, _, rest = spec.partition(":")
    if kind == "byte":
        built = ByteTokenizer(max_tokens)
    elif kind == "bpe":
        from ..core.tokenizer import BPETokenizer

        built = _Adapter(BPETokenizer.load(rest), max_tokens)
    elif kind == "hf":
        from ..core.tokenizer import HFTokenizer

        built = _Adapter(HFTokenizer.load(rest), max_tokens)
    else:
        raise ValueError(
            f"unknown tokenizer {spec!r}; expected byte, bpe:<path>, or hf:<name>"
        )
    _CACHE[key] = built
    return built


def tokenizer_for(cfg):
    """The tokenizer this configuration asks for."""
    return build_tokenizer(getattr(cfg, "tokenizer", "byte"), cfg.text_tokens)


class _Adapter:
    """Gives a subword tokenizer the fixed-width interface the loaders call.

    The data pipeline wants a padded ``[max_tokens]`` tensor and the losses want a pad
    id that doubles as the CTC blank. Both are satisfied here rather than at every call
    site, so a byte tokenizer and a 150k-vocabulary one are interchangeable.
    """

    def __init__(self, inner, max_tokens: int):
        self._inner = inner
        self.max_tokens = max_tokens
        self.vocab_size = inner.vocab_size
        self.pad_id = inner.pad_id
        self.PAD = inner.pad_id
        self.VOCAB_SIZE = inner.vocab_size

    def encode(self, text: str, max_tokens: Optional[int] = None) -> torch.Tensor:
        """Padded ``[max_tokens]`` LongTensor — the same contract ByteTokenizer has,
        so the data pipeline cannot tell the two apart."""
        limit = self.max_tokens if max_tokens is None else max_tokens
        ids = self._inner.encode(text)[:limit]
        tokens = torch.full((limit,), self.pad_id, dtype=torch.long)
        if ids:
            tokens[: len(ids)] = torch.tensor(ids, dtype=torch.long)
        return tokens

    def encode_ids(self, text: str, add_eos: bool = False):
        """The raw id list, for callers that want tokens rather than a padded tensor."""
        return self._inner.encode(text, add_eos=add_eos)

    def decode(self, ids) -> str:
        return self._inner.decode(ids)
