"""Hypothalamus: drive regulation.

Regulates the internal state that shapes how the being spends its attention: how
strongly curiosity pulls, how bored it is with what it is currently looking at, and how
much sleep pressure has built up since the last consolidation.

Sleep pressure is not decorative — it is the signal that triggers the consolidation
cycle in which episodic memory is replayed into cortical weights. A being that never
slept would accumulate episodes it never turned into knowledge.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ..config import Config

DRIVES = ("curiosity", "boredom", "sleep_pressure")


class Hypothalamus(nn.Module):
    """Drive regulation: from the memory state, how each drive in ``DRIVES`` (curiosity, boredom,
    sleep pressure) should change, and how much learning progress the situation affords."""

    def __init__(self, cfg: Config):
        super().__init__()
        if cfg.drive_dim != len(DRIVES):
            raise ValueError(f"drive_dim must be {len(DRIVES)} for {DRIVES}")
        dim = cfg.memory_dim
        self.trunk = nn.Sequential(nn.Linear(dim, 128), nn.GELU())
        self.drive_delta_head = nn.Sequential(nn.Linear(128, cfg.drive_dim), nn.Tanh())
        # Predicts how much learning progress the current situation affords, which is
        # what makes curiosity anticipatory rather than purely reactive.
        self.progress_head = nn.Linear(128, 1)

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        """The change to each drive, ``(batch, drive_dim)`` in [-1, 1], from ``memory`` ``(batch,
        memory_dim)``."""
        return self.drive_delta_head(self.trunk(memory))

    def regulate(self, memory: torch.Tensor) -> Dict[str, torch.Tensor]:
        """The change to each drive (``drive_delta``, ``(batch, drive_dim)``) and the learning progress
        it expects here (``expected_progress``, ``(batch,)``), from one shared trunk."""
        hidden = self.trunk(memory)
        return {
            "drive_delta": self.drive_delta_head(hidden),
            "expected_progress": self.progress_head(hidden).squeeze(-1),
        }
