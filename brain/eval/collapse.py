"""Collapse monitor: the panel that catches silent failure.

Every failure mode in this architecture presents the same way from the loss curves —
everything goes down, smoothly, and nothing has been learned. A world model whose
target is derived from its own encoder can drive the workspace to a constant and score
perfectly; slot attention can hand every patch to one slot; a contrastive loss with too
few negatives can be satisfied by noise.

What all of those have in common is a representation that has lost its spread. These
metrics measure exactly that, cost almost nothing, and are meant to be logged on every
step of every long run.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, Optional

import torch

from ..losses import effective_rank


class CollapseMonitor:
    """Running spread and rank of the representations that matter."""

    def __init__(self, window: int = 200, rank_every: int = 20):
        self.window = window
        # The SVD behind effective rank is not free; sampling it is plenty to catch a
        # trend, and the standard deviation alone is computed every step regardless.
        self.rank_every = max(rank_every, 1)
        self.history: Dict[str, Deque[float]] = {}
        self.calls = 0

    def _record(self, name: str, value: float) -> None:
        self.history.setdefault(name, deque(maxlen=self.window)).append(float(value))

    @torch.no_grad()
    def observe(self, **tensors: Optional[torch.Tensor]) -> Dict[str, float]:
        """Measure a batch of named representations, each ``[..., dim]``."""
        self.calls += 1
        measured: Dict[str, float] = {}
        for name, tensor in tensors.items():
            if tensor is None or tensor.numel() == 0:
                continue
            flat = tensor.detach().float().reshape(-1, tensor.shape[-1])
            if flat.shape[0] < 2:
                continue

            spread = float(flat.std(dim=0).mean())
            measured[f"{name}_std"] = spread
            self._record(f"{name}_std", spread)

            if self.calls % self.rank_every == 0:
                rank = float(effective_rank(flat))
                measured[f"{name}_rank"] = rank
                self._record(f"{name}_rank", rank)
        return measured

    def trend(self, name: str) -> Optional[float]:
        """Change across the window: strongly negative on ``*_std`` means collapsing."""
        series = self.history.get(name)
        if series is None or len(series) < 10:
            return None
        half = len(series) // 2
        early = sum(list(series)[:half]) / half
        late = sum(list(series)[half:]) / (len(series) - half)
        return late - early

    def is_collapsing(self, name: str = "workspace_std", floor: float = 1e-3) -> bool:
        """True when spread has fallen near zero, or is heading there.

        Worth acting on rather than noting: once the workspace is constant, everything
        trained on top of it is learning from nothing.
        """
        series = self.history.get(name)
        if not series:
            return False
        latest = series[-1]
        if latest < floor:
            return True
        change = self.trend(name)
        return change is not None and change < -0.5 * latest

    def summary(self) -> Dict[str, float]:
        """The mean of each statistic over the window."""
        return {
            name: sum(series) / len(series)
            for name, series in self.history.items()
            if series
        }
