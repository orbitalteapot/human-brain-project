"""Temporoparietal junction: self and other.

The temporoparietal junction and the posterior superior temporal sulcus beside it represent
other people's mental states — what they believe, how they feel (Saxe & Kanwisher 2003;
Frith & Frith 2006) — and the distinction between one's own perspective and another's (Decety
& Sommerville 2003; the same region is active when an action is attributed to someone else:
Farrer & Frith 2002). Empathy needs both halves: sharing what the other feels, and keeping it
theirs. Its parts here:

* **the other, from the self** (``attend``, ``other``, new: ``compare``) — from the insula's
  felt state as the query, it attends the workspace's tokens of others (the scene's people and
  things with a body; the words heard, what someone said, without one) and gives one token of
  the other as seen from the self beside how they differ: one of the self cortex's inputs;
* **reading how someone feels** (``feeling``, ``feeling_norm``: with a body only) — from a
  person's token, their words and the cues of face and voice, their valence (-1 .. 1),
  trained in the simulation where it is known (``brain/selfhood/empathy.py``). It was the
  social cortex's (``social.feeling``), whose bonds stay there: whom it knows and how close —
  the value of a person — is not the reading of their state.
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn

#: The workspace's streams that hold others: a body's scene, else the words it heard.
OTHERS = ("scene", "text")


class TemporoparietalJunction(nn.Module):
    """Self against other, and (with a body) reading how someone feels."""

    def __init__(self, model_dim: int, embodied: bool = False, born: int = 0):
        super().__init__()
        dim = int(model_dim)
        # The attention's scale: the root of the width it was born at (a brain grown wider
        # computes what it did: brain/growth/width.py).
        self.scale_width = int(born or dim)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed((torch.initial_seed() + 0x7B) % 2**63)
            self.norm = nn.LayerNorm(dim)
            self.attend = nn.Linear(dim, dim)              # the self's query
            self.other = nn.Linear(2 * dim, dim)           # the other, and how it differs
        if embodied:
            from ..selfhood.empathy import CUES

            with torch.random.fork_rng(devices=[]):
                hidden = max(dim // 2, 16)
                self.feeling = nn.Sequential(nn.Linear(2 * dim + len(CUES), hidden), nn.GELU(),
                                             nn.Linear(hidden, 1))
                self.feeling_norm = nn.LayerNorm(dim)

    def compare(self, felt: torch.Tensor, tokens: torch.Tensor,
                spans: Dict[str, Tuple[int, int]]) -> torch.Tensor:
        """``[B, D]``: the other as the self (``felt``, ``[B, D]``) attends them among the
        workspace's ``tokens``, beside how they differ from the self. Without any other in the
        moment, the self compared with no one (zeros for the other)."""
        dtype = self.attend.weight.dtype
        felt = felt.to(dtype)
        name = next((n for n in OTHERS if n in spans), None)
        if name is None:
            other = torch.zeros_like(felt)
        else:
            others = self.norm(tokens[:, slice(*spans[name])].to(dtype))
            query = self.attend(felt)
            weights = (others @ query.unsqueeze(-1)).squeeze(-1).float() / math.sqrt(self.scale_width)
            other = (weights.softmax(dim=-1).unsqueeze(-1).to(dtype) * others).sum(dim=1)
        return self.other(torch.cat([other, felt - other], dim=-1))

    def read(self, tokens: torch.Tensor, words: torch.Tensor, cues: torch.Tensor) -> torch.Tensor:
        """Estimated valence ``[B, N]`` (-1 .. 1) of whoever each scene token is (a body only)."""
        dtype = self.feeling[0].weight.dtype
        joined = torch.cat([self.feeling_norm(tokens.to(dtype)), words.to(dtype), cues.to(dtype)], dim=-1)
        return torch.tanh(self.feeling(joined).squeeze(-1))
