"""Parietal cortex: the body schema and the sense of agency.

The posterior parietal cortex holds where the body is and what it can do (the body schema:
Head & Holmes 1911; Haggard & Wolpert 2005), and the inferior parietal lobule compares what
an action was predicted to do — the efference copy run through the cerebellum's forward
model — with what was then felt, which is the comparator account of the sense of agency
(Frith, Blakemore & Wolpert 2000; Farrer & Frith 2002 found the right inferior parietal
cortex active when an action is attributed to someone else). Its parts here:

* **agency** (``agency``: ``AgencyModel``, ``brain/selfhood/agency.py``) — after the moment,
  the next state predicted with the action it chose and with none: how much of what happens
  next is its own doing (``control``), trained by whether both predictions were right. The
  embodied version of the same comparison, per thing it sees and for its own body, is the
  cerebellum's efference model (``brain/embodiment/forward.py``) compared here by
  ``compare`` against what then happened;
* **the body-schema token** (``schema``, new: ``sense``) — at the moment's start, from the
  efference copy of its last choice, the body channels it feels (control, parts and compute
  available, energy, rest, warmth, pain, health: ``brain/selfhood/body.py`` and the world's
  body) and, with a body in a world, the efference copy of what it last did: one of the self
  cortex's inputs.

The agency model was the self-system's (``self_system.agency``); it is the parietal cortex's
now, with its weights.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..selfhood.agency import AgencyModel
from ..selfhood.interoception import CHANNEL_INDEX, widen

#: The felt channels of the body schema and agency the parietal token reads.
SCHEMA = ("control", "parts_available", "compute_available",
          "energy", "rest", "warmth", "pain", "health")


class Parietal(nn.Module):
    """The agency model (after the moment) and the body-schema token (at its start)."""

    def __init__(self, memory_dim: int, model_dim: int, action_dim: int, efference: int = 0):
        """``efference``: the width of a body's efference copy (0: a brain without a body)."""
        super().__init__()
        # Drawn where the self-system drew it.
        self.agency = AgencyModel(memory_dim=memory_dim, action_dim=action_dim)
        self.action_dim, self.efference = int(action_dim), int(efference)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed((torch.initial_seed() + 0x9A) % 2**63)
            self.schema = nn.Linear(action_dim + len(SCHEMA), model_dim)
            self.schema_norm = nn.LayerNorm(model_dim)
            # A body's efference copy has its own input, so a brain that gains a body gains
            # this and keeps the rest as it was.
            if self.efference:
                self.efference_in = nn.Linear(self.efference, model_dim)

    def sense(self, choice: Optional[torch.Tensor], state: Optional[torch.Tensor],
              efference: Optional[torch.Tensor], batch: int, device) -> torch.Tensor:
        """The body-schema token ``[B, model_dim]``: the last ``choice`` (probabilities over the
        actions), the felt body channels of ``state`` and the body's ``efference`` copy; each
        absent one is zeros."""
        dtype = self.schema.weight.dtype
        parts = [choice.to(device, dtype) if choice is not None
                 else torch.zeros(batch, self.action_dim, device=device, dtype=dtype)]
        if state is not None:
            parts.append(widen(state)[..., [CHANNEL_INDEX[c] for c in SCHEMA]].to(device, dtype))
        else:
            parts.append(torch.zeros(batch, len(SCHEMA), device=device, dtype=dtype))
        hidden = self.schema(torch.cat(parts, dim=-1))
        if self.efference and efference is not None:
            hidden = hidden + self.efference_in(efference.to(device, dtype))
        return self.schema_norm(F.gelu(hidden))

    @staticmethod
    def compare(predicted: torch.Tensor, counterfactual: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
        """The comparator: how much knowing the action improved the prediction of what happened,
        per row or thing, in [0, 1] (``brain/embodiment/forward.py``: ``realized``)."""
        from ..embodiment.forward import realized

        return realized(predicted, counterfactual, actual)

    def felt_agency(self, predicted: Dict[str, torch.Tensor], changes: torch.Tensor, masks: torch.Tensor,
                    body_changes: torch.Tensor) -> torch.Tensor:
        """Felt agency, ``[B]`` in [0, 1]: the cerebellum's predictions from its efference copy
        (``predicted``: ``EfferenceModel``'s, with the action and with none) compared with what it
        then felt — each thing that moved (``changes`` ``[B, N, C]``, ``masks`` ``[B, N]``) and its
        own body (``body_changes``) — as how much knowing its action improved the prediction. The
        cerebellum predicts; this is the comparison (Frith, Blakemore & Wolpert 2000), so a lesion
        of the parietal cortex leaves it no sense of what it did."""
        device = predicted["things"].device
        changes, masks = changes.to(device).float(), masks.to(device).float()
        moved = masks * (changes.abs().sum(-1) > 1e-3).float()
        things = self.compare(predicted["things"], predicted["things_null"], changes)
        body = self.compare(predicted["body"], predicted["body_null"], body_changes.to(device))
        total = (things * moved).sum(-1) + body
        return total / (moved.sum(-1) + 1.0)
