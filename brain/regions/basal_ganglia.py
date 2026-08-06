"""Basal ganglia: action selection.

With no body, choosing is epistemic. The being decides where to look, what to read,
what to ask about, what to consolidate, and when to speak — actions on its own
knowledge rather than on the world. The action head, which previously produced logits
nothing was ever trained against, now selects among those.

Each action is rewarded by learning progress on what it engaged with, so the policy
learns to spend attention where understanding is actually improving.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

from ..config import Config

# Index order is fixed: the interface and the autonomy loop both read it.
ACTIONS = ("attend", "ask", "read", "replay", "speak")


class BasalGanglia(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        if cfg.action_dim != len(ACTIONS):
            raise ValueError(f"action_dim must be {len(ACTIONS)} for {ACTIONS}")
        dim = cfg.memory_dim
        self.action_head = nn.Sequential(
            nn.Linear(dim, dim // 2), nn.GELU(), nn.Linear(dim // 2, cfg.action_dim)
        )
        self.value_head = nn.Sequential(
            nn.Linear(dim, dim // 4), nn.GELU(), nn.Linear(dim // 4, 1)
        )
        # Turn-taking: is a conversational boundary coming up? Supervised by the gaps
        # between transcript segments, so knowing when to speak is learned from how
        # people actually alternate rather than from a fixed timer.
        self.turn_head = nn.Sequential(
            nn.Linear(dim, dim // 4), nn.GELU(), nn.Linear(dim // 4, 1)
        )

    def forward(self, memory: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.action_head(memory), self.value_head(memory).squeeze(-1)

    def turn_logit(self, memory: torch.Tensor) -> torch.Tensor:
        """Unnormalized log-odds that it is this speaker's turn."""
        return self.turn_head(memory).squeeze(-1)

    def policy(self, memory: torch.Tensor, temperature: float = 1.0) -> Dict[str, torch.Tensor]:
        logits, value = self(memory)
        probabilities = (logits / max(temperature, 1e-6)).softmax(dim=-1)
        return {
            "logits": logits,
            "value": value,
            "probabilities": probabilities,
            "choice": probabilities.argmax(dim=-1),
        }
