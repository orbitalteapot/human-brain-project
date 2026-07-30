"""Brainstem: homeostatic core.

Fuses hardware telemetry, internal drives, and developmental age into a single
low-level state signal that modulates the rest of the brain.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import Config


class Brainstem(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        dim = cfg.model_dim
        self.network = nn.Sequential(
            nn.Linear(cfg.telemetry_dim + cfg.drive_dim + 1, dim),
            nn.GELU(),
            nn.LayerNorm(dim),
        )

    def forward(
        self, telemetry: torch.Tensor, drives: torch.Tensor, age_fraction: torch.Tensor
    ) -> torch.Tensor:
        return self.network(torch.cat([telemetry, drives, age_fraction], dim=-1))
