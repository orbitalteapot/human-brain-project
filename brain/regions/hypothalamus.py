"""Hypothalamus: drive regulation.

Predicts incremental changes to the agent's internal drives from the memory state.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import Config


class Hypothalamus(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.drive_delta_head = nn.Sequential(
            nn.Linear(cfg.memory_dim, 64),
            nn.GELU(),
            nn.Linear(64, cfg.drive_dim),
            nn.Tanh(),
        )

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        return self.drive_delta_head(memory)
