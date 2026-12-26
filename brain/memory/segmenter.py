"""Event segmentation: cutting continuous experience into episodes.

Experience arrives as an unbroken stream, but memory is of *events*. People segment at
moments of surprise — when what happens stops matching what was expected — and the
boundaries they report line up with spikes in prediction error.

That signal already exists here: the cerebellum's world-model error. The same quantity
that drives curiosity also decides where one episode ends and the next begins, which is
a pleasing economy and not a coincidence — both are about the moment a model stops
working.

The threshold is a running percentile rather than a constant, so segmentation adapts as
the world model improves. A fixed threshold would fire constantly early in training and
never once the model got good.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Optional

import torch


class EventSegmenter:
    """Flags episode boundaries from world-model surprise."""

    def __init__(
        self,
        percentile: float = 0.85,
        window: int = 512,
        min_windows: int = 2,
        warmup: int = 32,
    ):
        if not 0.0 < percentile < 1.0:
            raise ValueError("percentile must lie strictly between 0 and 1")
        self.percentile = percentile
        self.min_windows = max(int(min_windows), 1)
        self.warmup = warmup
        self.history: Deque[float] = deque(maxlen=window)
        self.since_boundary = 0
        self.boundaries = 0

    @property
    def threshold(self) -> Optional[float]:
        """Current surprise level that counts as a boundary, once enough is known."""
        if len(self.history) < self.warmup:
            return None
        ordered = sorted(self.history)
        index = min(int(self.percentile * len(ordered)), len(ordered) - 1)
        return ordered[index]

    def observe(self, surprise: float) -> bool:
        """Record one window's surprise; return whether an episode just closed."""
        surprise = float(surprise)
        self.history.append(surprise)
        self.since_boundary += 1

        threshold = self.threshold
        if threshold is None or self.since_boundary < self.min_windows:
            return False
        if surprise < threshold:
            return False

        self.since_boundary = 0
        self.boundaries += 1
        return True

    def state(self) -> dict:
        """What to save with the mind state: the surprise history and the counters."""
        return {
            "history": list(self.history),
            "since_boundary": self.since_boundary,
            "boundaries": self.boundaries,
        }

    def load_state(self, state: dict) -> None:
        """Take back what ``state`` saved; a missing key leaves its default."""
        self.history = deque(state.get("history", []), maxlen=self.history.maxlen)
        self.since_boundary = int(state.get("since_boundary", 0))
        self.boundaries = int(state.get("boundaries", 0))


def batch_boundaries(surprise: torch.Tensor, percentile: float = 0.85) -> torch.Tensor:
    """Boundary flags for a whole ``[B, S]`` sequence at once, for offline use.

    The trainer uses this to segment a film in one pass; the live loop uses the
    incremental ``EventSegmenter`` instead.
    """
    flat = surprise.detach().float().reshape(-1)
    if flat.numel() == 0:
        return torch.zeros_like(surprise, dtype=torch.bool)
    threshold = torch.quantile(flat, percentile)
    return surprise >= threshold
