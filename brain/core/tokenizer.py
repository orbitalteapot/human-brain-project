"""Tokenization for the language core.

The original design fed raw UTF-8 bytes to everything, on the principle that nothing
should be pretrained. The principle is sound; bytes are the wrong way to honour it.
A byte stream is roughly 4.5x longer than the BPE encoding of the same text, and
since attention cost is quadratic in length and the corpus budget is fixed, going
byte-level means seeing about a quarter as much language for the same compute — and
capping the reachable context at a few hundred words.

A BPE vocabulary *trained on your own corpus* is still trained by you. It borrows no
weights and no external vocabulary. It just stops spending four tokens on the word
"remember".

Three implementations behind one interface:

``BPETokenizer``   trained on your corpus with HuggingFace ``tokenizers``. The default.
``HFTokenizer``    the tokenizer belonging to an open-weights core, when one is loaded.
``ByteTokenizer``  the original byte scheme, kept so old checkpoints still read.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Optional, Protocol, Sequence, Union

import torch


class Tokenizer(Protocol):
    """What the rest of the system needs from any tokenizer."""

    vocab_size: int
    pad_id: int
    eos_id: int

    def encode(self, text: str, add_eos: bool = False) -> List[int]:
        """Token ids for ``text``, ending with ``eos_id`` when ``add_eos``."""
        ...

    def decode(self, ids: Sequence[int]) -> str:
        """The text of ``ids``, padding and end-of-sequence left out."""
        ...


def encode_batch(
    tokenizer: Tokenizer,
    texts: Sequence[str],
    max_length: int,
    add_eos: bool = True,
    device: Optional[torch.device] = None,
) -> tuple:
    """Right-pad a batch of texts. Returns ``(ids [B,L], mask [B,L] bool)``.

    The mask marks *real* tokens; padding attends to nothing and is never a target.
    """
    rows = [tokenizer.encode(t, add_eos=add_eos)[:max_length] for t in texts]
    width = max((len(r) for r in rows), default=0) or 1
    ids = torch.full((len(rows), width), tokenizer.pad_id, dtype=torch.long, device=device)
    mask = torch.zeros(len(rows), width, dtype=torch.bool, device=device)
    for index, row in enumerate(rows):
        if row:
            ids[index, : len(row)] = torch.tensor(row, dtype=torch.long, device=device)
            mask[index, : len(row)] = True
    return ids, mask


class ByteTokenizer:
    """The original scheme: token 0 is PAD/EOS, byte ``b`` maps to ``b + 1``.

    Retained for compatibility with checkpoints trained before the core existed, and
    as a dependency-free fallback. Not recommended for new runs — see the module
    docstring for why.
    """

    PAD = 0
    VOCAB_SIZE = 257

    def __init__(self, max_tokens: int = 256):
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        self.max_tokens = max_tokens
        self.vocab_size = self.VOCAB_SIZE
        self.pad_id = self.PAD
        self.eos_id = self.PAD

    def encode(self, text: str, add_eos: bool = False) -> List[int]:
        """One token per UTF-8 byte (``b + 1``), and the PAD/EOS token at the end
        when ``add_eos``."""
        ids = [b + 1 for b in text.encode("utf-8")]
        return ids + [self.PAD] if add_eos else ids

    @staticmethod
    def decode(ids: Sequence[int]) -> str:
        """The text up to the first PAD/EOS; ids outside the byte range are skipped and
        broken UTF-8 is replaced, never raised."""
        raw = bytearray()
        for token in ids:
            value = int(token)
            if value == ByteTokenizer.PAD:
                break
            if 1 <= value <= 256:
                raw.append(value - 1)
        return raw.decode("utf-8", errors="replace")


# Special tokens the film pipeline relies on. <|vision|> marks positions whose
# embeddings are replaced by projected frame features; the others delimit turns.
SPECIAL_TOKENS = ["<|pad|>", "<|eos|>", "<|vision|>", "<|user|>", "<|assistant|>"]


class BPETokenizer:
    """Byte-level BPE trained on your own corpus.

    Byte-level fallback means it can encode anything — no unknown token, no
    out-of-vocabulary failure on an unusual name in a subtitle track.
    """

    def __init__(self, backend):
        self._backend = backend
        self.vocab_size = backend.get_vocab_size()
        self.pad_id = backend.token_to_id("<|pad|>")
        self.eos_id = backend.token_to_id("<|eos|>")
        self.vision_id = backend.token_to_id("<|vision|>")
        self.user_id = backend.token_to_id("<|user|>")
        self.assistant_id = backend.token_to_id("<|assistant|>")

    @staticmethod
    def train(
        files: Iterable[Union[str, Path]],
        vocab_size: int = 32_000,
        save_to: Optional[Union[str, Path]] = None,
    ) -> "BPETokenizer":
        """Learn a vocabulary from your corpus. Nothing pretrained is involved."""
        from tokenizers import Tokenizer as _Tokenizer, decoders, models, pre_tokenizers, trainers

        backend = _Tokenizer(models.BPE(unk_token=None))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=True,
        )
        paths = [str(p) for p in files]
        if not paths:
            raise ValueError("no files to train a tokenizer on")
        backend.train(paths, trainer)
        if save_to is not None:
            Path(save_to).parent.mkdir(parents=True, exist_ok=True)
            backend.save(str(save_to))
        return BPETokenizer(backend)

    @staticmethod
    def load(path: Union[str, Path]) -> "BPETokenizer":
        """A tokenizer saved by ``train`` (its ``tokenizer.json``)."""
        from tokenizers import Tokenizer as _Tokenizer

        return BPETokenizer(_Tokenizer.from_file(str(path)))

    def encode(self, text: str, add_eos: bool = False) -> List[int]:
        """Token ids for ``text``, and ``eos_id`` after them when ``add_eos``."""
        ids = self._backend.encode(text).ids
        return ids + [self.eos_id] if add_eos else ids

    def decode(self, ids: Sequence[int]) -> str:
        """The text of ``ids``, with padding and end-of-sequence tokens left out."""
        keep = [int(i) for i in ids if int(i) not in (self.pad_id, self.eos_id)]
        return self._backend.decode(keep)


class HFTokenizer:
    """The tokenizer belonging to an open-weights core.

    A ``<|vision|>`` placeholder is added if the model has no equivalent, because the
    film pipeline needs somewhere to put projected frame features.
    """

    def __init__(self, backend):
        self._backend = backend
        if backend.pad_token_id is None:
            backend.pad_token = backend.eos_token
        added = backend.add_special_tokens({"additional_special_tokens": ["<|vision|>"]})
        self.added_tokens = added
        self.vocab_size = len(backend)
        self.pad_id = backend.pad_token_id
        self.eos_id = backend.eos_token_id
        self.vision_id = backend.convert_tokens_to_ids("<|vision|>")

    @staticmethod
    def load(name: str) -> "HFTokenizer":
        """The tokenizer of the open-weights model ``name``, from the local model cache
        only (``brain.hub.cached``: nothing is downloaded here)."""
        from transformers import AutoTokenizer

        from ..hub import cached

        return HFTokenizer(cached(AutoTokenizer.from_pretrained, name))   # the cache only

    def encode(self, text: str, add_eos: bool = False) -> List[int]:
        """Token ids for ``text`` without the model's own special tokens (no BOS), and
        ``eos_id`` after them when ``add_eos``."""
        ids = self._backend.encode(text, add_special_tokens=False)
        return ids + [self.eos_id] if add_eos else ids

    def decode(self, ids: Sequence[int]) -> str:
        """The text of ``ids``, with padding and the model's special tokens left out."""
        return self._backend.decode(
            [int(i) for i in ids if int(i) != self.pad_id], skip_special_tokens=True
        )

    def apply_chat_template(self, messages: List[dict]) -> List[int]:
        """Use the model's own conversation format when it defines one."""
        if getattr(self._backend, "chat_template", None):
            return self._backend.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=True
            )
        joined = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        return self.encode(joined + "\nassistant:")
