"""Amygdala: affective appraisal.

Maps the memory state to a low-dimensional affect signal (e.g. valence / arousal).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import Config


class Amygdala(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.affect_head = nn.Sequential(
            nn.Linear(cfg.memory_dim, 64),
            nn.GELU(),
            nn.Linear(64, 3),
            nn.Tanh(),
        )

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        return self.affect_head(memory)
