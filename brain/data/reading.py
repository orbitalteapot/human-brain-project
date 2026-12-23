"""Reading as lived experience, for a brain made without senses.

A brain made with ``modalities = text`` alone has no film and no sound to live through,
but the whole of it — perception, the workspace, memory, the self, choosing, prediction,
the narrative — is trained by the media step, which runs a sequence of moments through
every region with memory carried across them. Its moments are passages: a book read in
order, ``sequence_length`` windows of ``text_tokens`` at a time, the hippocampal trace
carried from one chunk to the next exactly as it is across the chunks of a film
(``stream`` and ``chunk``). Reading the same book again is a new reading.

Its lived time is what reading it takes, at the reading speed the trainer converts every
text to experience by (``brain.training.experience_seconds``).

Windows come from ``TextCorpusDataset``, so the vocabulary handling, the byte counting
and the sharding across workers and ranks are the reading corpus's own.
"""

from __future__ import annotations

import random
from typing import Dict, Iterator

import torch

from ._shard import shard
from .text import TextCorpusDataset


class LivedReadingDataset(TextCorpusDataset):
    """Media-shaped batches of prose: ``text [S, L]`` with every window present, no
    sound and no sight, and the book's identity and position for continuity."""

    def __iter__(self) -> Iterator[Dict[str, object]]:
        from ..training import BYTES_PER_WORD, WORDS_PER_MINUTE

        per_second = BYTES_PER_WORD * WORDS_PER_MINUTE / 60.0
        mine = shard(self.paths)
        rng = random.Random(self.seed)
        reading = 0
        while True:
            order = list(mine)
            rng.shuffle(order)
            for path in order:
                stream = f"{path}#{reading}"
                for chunk, (tokens, covered) in enumerate(self._windows(path)):
                    yield {
                        "text": tokens,
                        "text_present": torch.ones(self.sequence_length, dtype=torch.bool),
                        "audio_present": torch.zeros(self.sequence_length, dtype=torch.bool),
                        "sensors": torch.zeros(self.sequence_length, self.cfg.sensor_dim),
                        "text_bytes": torch.tensor(covered, dtype=torch.long),
                        "experience_seconds": torch.tensor(covered / per_second),
                        "path": str(path),
                        "stream": stream,
                        "chunk": torch.tensor(chunk, dtype=torch.long),
                    }
            reading += 1
            if not self.repeat:
                return
