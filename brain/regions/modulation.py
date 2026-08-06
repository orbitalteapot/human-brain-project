"""Top-down modulation: letting the rest of the brain shape what perception does.

Feedforward sensory processing is the smaller half of what cortex does. Anatomically,
descending connections from association areas back to primary sensory cortex outnumber
the ascending ones — perception is a negotiation between what arrives and what is
expected, not a pipeline.

Without this the being's eyes and ears work identically whether it is searching for
something, listening to someone, or idle. Attention has no mechanism to exist, and the
"global workspace" only ever reads; it never writes back.

The mechanism is feature-wise linear modulation: context produces a per-channel gain and
shift applied to sensory features. Gains start at one and shifts at zero, so an untrained
brain behaves exactly as it did before and the pathway has to earn its influence.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class TopDownModulation(nn.Module):
    """Context vector -> per-channel gain and shift on a sensory feature sequence."""

    def __init__(self, dim: int, context_dim: Optional[int] = None, strength: float = 1.0):
        super().__init__()
        context_dim = context_dim or dim
        self.strength = strength
        self.project = nn.Sequential(
            nn.Linear(context_dim, dim), nn.GELU(), nn.Linear(dim, 2 * dim)
        )
        # Zero-initialized: gain 1, shift 0 on the first step. The modulation starts as
        # the identity and has to learn to matter, so adding it cannot destabilize a
        # sensory cortex that was training fine without it.
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(
        self, features: torch.Tensor, context: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """``features`` [B, T, D] modulated by ``context`` [B, C]."""
        if context is None:
            return features
        gain, shift = self.project(context).chunk(2, dim=-1)
        gain = 1.0 + self.strength * torch.tanh(gain)
        return features * gain.unsqueeze(1) + self.strength * shift.unsqueeze(1)
