"""Amygdala: affective appraisal.

Affect is grounded in prosody, which is exactly the information a transcript discards.
The head predicts the speaker's pitch and energy contours from the cognitive state —
self-supervised, since both are measurable directly from the waveform the auditory
cortex just heard. Getting them right requires representing *how* something was said,
not only what was said.

The valence/arousal output is what the rest of the brain reads; the prosody prediction
is what trains it.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ..config import Config


class Amygdala(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        dim = cfg.memory_dim
        self.trunk = nn.Sequential(nn.Linear(dim, 128), nn.GELU())
        self.affect_head = nn.Sequential(nn.Linear(128, 3), nn.Tanh())
        # Mean and spread of log-pitch and energy over the window.
        self.prosody_head = nn.Linear(128, 4)

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        return self.affect_head(self.trunk(memory))

    def appraise(self, memory: torch.Tensor) -> Dict[str, torch.Tensor]:
        hidden = self.trunk(memory)
        return {"affect": self.affect_head(hidden), "prosody": self.prosody_head(hidden)}
