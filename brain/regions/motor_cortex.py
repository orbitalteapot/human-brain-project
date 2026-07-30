"""Motor cortex: continuous limb and vocal control.

Reads the hippocampal memory state and emits the mean of a Gaussian motor policy in
[-1, 1]. A learned global ``log_std`` makes the being explore its own movements
(motor babbling) so it can discover how to walk and vocalize.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import Config


class MotorCortex(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.memory_dim, 128),
            nn.GELU(),
            nn.Linear(128, cfg.motor_dim),
        )
        self.log_std = nn.Parameter(torch.full((cfg.motor_dim,), -0.5))

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(memory))

    def distribution(self, memory: torch.Tensor) -> torch.distributions.Normal:
        mean = self.forward(memory)
        std = self.log_std.clamp(-5.0, 2.0).exp().expand_as(mean)
        return torch.distributions.Normal(mean, std)
