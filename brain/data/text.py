"""Reading material.

Plain text streamed as contiguous byte windows, for the language cortex to read and
Broca's area to learn to write. Order *within* a document is preserved — that is where
the structure of language lives — while documents themselves are shuffled, since the
order of books on a shelf carries no signal.

A sample is ``[sequence_length, text_tokens]``, laid out so the rows are consecutive:
flattened it is one unbroken stretch of prose, which lets memory carry across the
sequence the same way it does for video.

Each sample also carries ``text_bytes``: how many UTF-8 bytes of prose the window
covers. The developmental clock converts reading into lived time by bytes, and a
token is a byte only in the byte vocabulary; a subword token is four or so. Counting
tokens as bytes ran the clock about four times slow on a teacher's vocabulary.
"""

from __future__ import annotations

import random
from collections import deque
from pathlib import Path
from typing import Dict, Iterator, List, Tuple, Union

import torch
from torch.utils.data import IterableDataset

from ..config import Config
from ._shard import shard
from .tokenizer import ByteTokenizer, tokenizer_for

SUPPORTED = {".txt", ".text", ".md"}

# Read this much at a time rather than whole books; Gutenberg has some large files.
_BLOCK_BYTES = 1 << 20

_SPACES = " \t\f\v\u00a0\u3000"


def _last_space(text: str) -> int:
    """Index of the last whitespace character in ``text``, or -1."""
    return max(text.rfind(space) for space in _SPACES)


def prose_pieces(handle, block: int = _BLOCK_BYTES) -> Iterator[str]:
    """Split a text stream into pieces that can be tokenized independently.

    Cut after the last line break, as before, so no word is split across two encodes.
    A stretch with no line break used to be held back whole until one arrived, which
    for a file with none meant the whole file in memory and one giant encode. Now a
    stretch longer than ``block`` is cut *before* its last whitespace character, so
    the space stays with the word after it, which is where a byte-level BPE
    pre-tokenizer puts it anyway. A stretch with no usable whitespace is cut hard.

    What is held back never exceeds ``block`` characters, so a piece never exceeds
    ``2 * block``.
    """
    pending = ""
    while True:
        chunk = handle.read(block)
        if not chunk:
            if pending:
                yield pending
            return
        text = pending + chunk
        cut = text.rfind("\n") + 1
        if cut == 0:
            if len(text) <= block:
                pending = text
                continue
            cut = _last_space(text)
            if cut <= 0 or len(text) - cut > block:
                cut = len(text)
        piece, pending = text[:cut], text[cut:]
        yield piece


class _TokenQueue:
    """FIFO of token ids, each run tagged with the UTF-8 bytes of prose it encodes.

    Linear in what passes through: a window is taken by advancing a head index rather
    than by re-slicing the list, which copied everything still queued on every window
    and made one long encode quadratic. The consumed prefix is dropped once per extend,
    when fewer than a window's ids remain.

    Bytes are known exactly per encoded piece, not per token, so a window is credited
    its share of each piece in proportion to the ids it takes from it. Shares are taken
    from what remains, so over a whole file the credited bytes sum exactly to the bytes
    encoded, less the trailing partial window that is dropped.
    """

    def __init__(self):
        self._ids: List[int] = []
        self._head = 0
        self._runs: deque = deque()   # [ids left, bytes left] per encoded piece
        self._orphan_bytes = 0

    def __len__(self) -> int:
        return len(self._ids) - self._head

    @property
    def stored(self) -> int:
        """Ids held in memory, consumed or not. Bounded by a window plus one piece."""
        return len(self._ids)

    def extend(self, ids: List[int], n_bytes: int) -> None:
        """Queue the ids one piece of prose encoded to, with the UTF-8 bytes it covers. A piece that
        encodes to nothing passes its bytes on to the next one, so no prose goes uncredited."""
        if self._head:
            del self._ids[: self._head]
            self._head = 0
        n_bytes += self._orphan_bytes
        if not ids:
            # Prose that encoded to nothing still happened; credit it to the next run.
            self._orphan_bytes = n_bytes
            return
        self._orphan_bytes = 0
        self._ids.extend(ids)
        self._runs.append([len(ids), n_bytes])

    def take(self, count: int) -> Tuple[List[int], int]:
        """The next ``count`` ids and the bytes of prose they cover. The caller makes sure ``count``
        are queued."""
        chunk = self._ids[self._head: self._head + count]
        self._head += count
        covered, left = 0, count
        while left:
            run = self._runs[0]
            step = min(left, run[0])
            if step == run[0]:
                share = run[1]
                self._runs.popleft()
            else:
                share = round(run[1] * step / run[0])
                run[0] -= step
                run[1] -= share
            covered += share
            left -= step
        return chunk, covered


def find_text(root: Union[str, Path]) -> List[Path]:
    """The text files under ``root`` (a supported suffix), sorted; ``root`` itself when it is one
    such file."""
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
        """Bytes of prose in one sample under the byte tokenizer: ``sequence_length`` windows of
        ``text_tokens`` bytes each."""
        return self.sequence_length * self.cfg.text_tokens

    def _windows(self, path: Path) -> Iterator[Tuple[torch.Tensor, int]]:
        """Yield ``[sequence_length, text_tokens]`` windows, with the UTF-8 bytes each covers."""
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
                    # One byte a token, PAD excepted (none here: windows are never padded).
                    covered = int((tokens != ByteTokenizer.PAD).sum())
                    yield tokens.view(self.sequence_length, self.cfg.text_tokens), covered
        # A trailing partial window is dropped rather than padded, so the model never
        # sees PAD in the middle of otherwise-continuous prose.

    def _subword_windows(self, path: Path, tokenizer) -> Iterator[Tuple[torch.Tensor, int]]:
        """The same windows in a teacher's vocabulary.

        Reading bytes and handing them to a subword model would be worse than useless:
        byte 101 is "d", token 101 is whatever the teacher's vocabulary put there, and
        distillation would then compare the teacher's opinion of one text against the
        brain's reading of another. So prose is decoded and re-tokenized here, a piece
        at a time (see ``prose_pieces``), cut where no word is split across two encodes.

        The bytes a window covers are the UTF-8 length of the decoded text that produced
        its ids (invalid input bytes count as the three of U+FFFD that replaced them).
        """
        span = self.sequence_length * self.cfg.text_tokens
        queue = _TokenQueue()
        try:
            handle = path.open("r", encoding="utf-8", errors="replace")
        except OSError:
            return
        with handle:
            for piece in prose_pieces(handle):
                queue.extend(tokenizer.encode_ids(piece), len(piece.encode("utf-8")))
                while len(queue) >= span:
                    chunk, covered = queue.take(span)
                    yield torch.tensor(chunk, dtype=torch.long).view(
                        self.sequence_length, self.cfg.text_tokens
                    ), covered

    def __iter__(self) -> Iterator[Dict[str, object]]:
        mine = shard(self.paths)
        rng = random.Random(self.seed)
        while True:
            order = list(mine)
            rng.shuffle(order)
            for path in order:
                for tokens, covered in self._windows(path):
                    yield {
                        "source": "text",
                        "text": tokens,
                        "text_present": torch.ones(self.sequence_length, dtype=torch.bool),
                        "text_bytes": torch.tensor(covered, dtype=torch.long),
                        "path": str(path),
                    }
            if not self.repeat:
                return


def decode_text_window(tokens: torch.Tensor, cfg: Config = None) -> str:
    """Flatten a ``[sequence_length, text_tokens]`` window back to a string."""
    tokenizer = tokenizer_for(cfg) if cfg is not None else ByteTokenizer
    return tokenizer.decode(tokens.reshape(-1).tolist())
