"""Reading material.

Plain text streamed as contiguous byte windows, for the language cortex to read and
Broca's area to learn to write. Order *within* a document is preserved — that is where
the structure of language lives — while documents themselves are shuffled, since the
order of books on a shelf carries no signal.

A sample is ``[sequence_length, text_tokens]``, laid out so the rows are consecutive:
flattened it is one unbroken stretch of prose, which lets memory carry across the
sequence the same way it does for video.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Dict, Iterator, List, Union

import torch
from torch.utils.data import IterableDataset

from ..config import Config
from ._shard import shard
from .tokenizer import ByteTokenizer, tokenizer_for

SUPPORTED = {".txt", ".text", ".md"}

# Read this much at a time rather than whole books; Gutenberg has some large files.
_BLOCK_BYTES = 1 << 20


def find_text(root: Union[str, Path]) -> List[Path]:
    root = Path(root)
    if root.is_file():
        return [root] if root.suffix.lower() in SUPPORTED else []
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED)


class TextCorpusDataset(IterableDataset):
    """Streams contiguous byte windows from a folder tree of plain text."""

    SUPPORTED = SUPPORTED

    def __init__(
        self,
        root: Union[str, Path],
        cfg: Config,
        sequence_length: int = 8,
        repeat: bool = True,
        seed: int = 0,
    ):
        super().__init__()
        if sequence_length < 1:
            raise ValueError("sequence_length must be positive")
        self.root = Path(root)
        self.cfg = cfg
        self.sequence_length = sequence_length
        self.repeat = repeat
        self.seed = seed
        self.paths = find_text(self.root)
        if not self.paths:
            raise FileNotFoundError(
                f"No text files under {self.root} (looked for {sorted(SUPPORTED)})"
            )

    @property
    def window_bytes(self) -> int:
        return self.sequence_length * self.cfg.text_tokens

    def _windows(self, path: Path) -> Iterator[torch.Tensor]:
        """Yield ``[sequence_length, text_tokens]`` token windows from one file."""
        tokenizer = tokenizer_for(self.cfg)
        if not isinstance(tokenizer, ByteTokenizer):
            yield from self._subword_windows(path, tokenizer)
            return
        span = self.window_bytes
        carry = bytearray()
        try:
            handle = path.open("rb")
        except OSError:
            return
        with handle:
            while True:
                block = handle.read(_BLOCK_BYTES)
                if not block:
                    break
                carry.extend(block)
                while len(carry) >= span:
                    chunk = bytes(carry[:span])
                    del carry[:span]
                    # +1 mirrors ByteTokenizer: token 0 stays reserved for PAD/EOS.
                    tokens = torch.tensor([b + 1 for b in chunk], dtype=torch.long)
                    yield tokens.view(self.sequence_length, self.cfg.text_tokens)
        # A trailing partial window is dropped rather than padded, so the model never
        # sees PAD in the middle of otherwise-continuous prose.

    def _subword_windows(self, path: Path, tokenizer) -> Iterator[torch.Tensor]:
        """The same windows in a teacher's vocabulary.

        Reading bytes and handing them to a subword model would be worse than useless:
        byte 101 is "d", token 101 is whatever the teacher's vocabulary put there, and
        distillation would then compare the teacher's opinion of one text against the
        brain's reading of another. So prose is decoded and re-tokenized here, a block
        at a time, cut at the last line break so no word is split across two encodes.
        """
        span = self.sequence_length * self.cfg.text_tokens
        ids: List[int] = []
        pending = ""
        try:
            handle = path.open("r", encoding="utf-8", errors="replace")
        except OSError:
            return
        with handle:
            while True:
                block = handle.read(_BLOCK_BYTES)
                if not block:
                    text, pending = pending, ""
                else:
                    text = pending + block
                    cut = text.rfind("\n")
                    if cut == -1:
                        pending = text
                        continue
                    text, pending = text[: cut + 1], text[cut + 1:]
                if text:
                    ids.extend(tokenizer.encode_ids(text))
                while len(ids) >= span:
                    chunk, ids = ids[:span], ids[span:]
                    yield torch.tensor(chunk, dtype=torch.long).view(
                        self.sequence_length, self.cfg.text_tokens
                    )
                if not block:
                    break

    def __iter__(self) -> Iterator[Dict[str, object]]:
        mine = shard(self.paths)
        rng = random.Random(self.seed)
        while True:
            order = list(mine)
            rng.shuffle(order)
            for path in order:
                for tokens in self._windows(path):
                    yield {
                        "source": "text",
                        "text": tokens,
                        "text_present": torch.ones(self.sequence_length, dtype=torch.bool),
                        "path": str(path),
                    }
            if not self.repeat:
                return


def decode_text_window(tokens: torch.Tensor, cfg: Config = None) -> str:
    """Flatten a ``[sequence_length, text_tokens]`` window back to a string."""
    tokenizer = tokenizer_for(cfg) if cfg is not None else ByteTokenizer
    return tokenizer.decode(tokens.reshape(-1).tolist())
