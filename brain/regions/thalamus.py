"""Thalamus: sensory relay station.

Gates and projects the proprioceptive / interoceptive sensor channels into cortical
representation space before they reach the global workspace.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import Config


class Thalamus(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        dim = cfg.model_dim
        self.relay = nn.Sequential(
            nn.Linear(cfg.sensor_dim, dim), nn.GELU(), nn.LayerNorm(dim)
        )

    def forward(self, sensors: torch.Tensor) -> torch.Tensor:
        return self.relay(sensors)
