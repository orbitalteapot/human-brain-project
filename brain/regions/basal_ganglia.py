"""Basal ganglia: action selection and value estimation.

Reads the hippocampal memory state to produce action logits (motor selection) and a
scalar value estimate of the current situation.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from ..config import Config


class BasalGanglia(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.action_head = nn.Linear(cfg.memory_dim, cfg.action_dim)
        self.value_head = nn.Linear(cfg.memory_dim, 1)

    def forward(self, memory: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        action_logits = self.action_head(memory)
        value = self.value_head(memory).squeeze(-1)
        return action_logits, value
