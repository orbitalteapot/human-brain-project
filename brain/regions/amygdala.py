"""Amygdala: what matters, how much, and whether it is good or bad.

The amygdala evaluates — fast, from coarse percepts, before the cortex has finished — how
salient and how good or bad what is happening is, and its evaluation changes what the rest
of the brain does with it: it raises the gain of the sensory cortex on what matters
(Vuilleumier 2005; Amaral et al. 1992 traced its projections back to every stage of the
ventral visual stream), it tags what the hippocampus keeps (McGaugh 2004: emotional
arousal strengthens consolidation), and through its central nucleus it drives the locus
coeruleus's arousal (Van Bockstaele et al. 2001). LeDoux's two routes map onto its two parts
here:

* **the fast route** (``fast``, new: ``perceive``) reads the workspace's percept tokens
  (the objects, the sounds, the scene's things and people, the words) the moment they are
  there and estimates how salient the moment is, and which percepts carry it, before the
  self-loop has appraised anything. It is trained to predict what the slow appraisal will
  feel (``salience_target``: how strongly the moment was felt), the label arriving at the
  end of the same moment. Its token is one of the self cortex's inputs.
* **the slow appraisal** (``affect``: ``AffectCore``, ``brain/selfhood/affect.py``) reads
  the memory and the four appraisals (novelty, goal congruence, certainty, control) after
  the moment, and gives valence, arousal, the salience that tags memory, the gain on the
  senses, and the prosody it hears. Valence is anchored to dopamine's error and arousal to
  noradrenaline's (``regions/neuromodulators.py``).

The affect core was the self-system's (``self_system.affect``); it is the amygdala's now,
with its weights, less the exploration temperature, which went to the locus coeruleus.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from ..selfhood.affect import AffectCore

#: The workspace's streams that are percepts: what the fast route evaluates.
PERCEPTS = ("slots", "audio", "scene", "text")


class Amygdala(nn.Module):
    """The fast route over the percepts, and the slow appraisal into affect."""

    def __init__(self, memory_dim: int, model_dim: int, prosody: bool = True, gain: bool = True):
        super().__init__()
        # The appraisal: drawn where the self-system drew it, temperature head included (the
        # locus coeruleus takes that from it after).
        self.affect = AffectCore(memory_dim=memory_dim, model_dim=model_dim, prosody=prosody, gain=gain)
        # The appraisal the last moment made, for the forecast objective (mind state, not weights).
        self.last_appraisal: Optional[torch.Tensor] = None
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed((torch.initial_seed() + 0xA9) % 2**63)
            self.fast = nn.ModuleDict({
                "norm": nn.LayerNorm(model_dim),
                "score": nn.Linear(model_dim, 1),         # how much each percept matters
                "token": nn.Linear(model_dim, model_dim),  # what it evaluated, for the self cortex
                "salience": nn.Linear(model_dim, 1),       # how salient the moment is
            })

    def appraise(self, memory: torch.Tensor, arousal_drive: Optional[torch.Tensor] = None,
                 **appraisals: torch.Tensor) -> Dict[str, torch.Tensor]:
        """The slow appraisal (``AffectCore.appraise``): valence, arousal (around the locus
        coeruleus's burst, ``arousal_drive``, when it is given), the outlets."""
        return self.affect.appraise(memory, arousal_drive=arousal_drive, **appraisals)

    def perceive(self, tokens: torch.Tensor, spans: Dict[str, Tuple[int, int]]) -> Optional[Dict[str, torch.Tensor]]:
        """The fast route over this moment's workspace ``tokens`` ``[B, T, D]``: ``salience``
        ``[B]`` in [0, 1], ``weights`` over the percept tokens and a ``token`` ``[B, D]``.
        None when the moment has no percepts at all."""
        parts = [tokens[:, slice(*spans[name])] for name in PERCEPTS if name in spans]
        if not parts:
            return None
        percepts = torch.cat(parts, dim=1)
        dtype = self.fast["score"].weight.dtype
        normed = self.fast["norm"](percepts.to(dtype))
        weights = self.fast["score"](normed).squeeze(-1).float().softmax(dim=-1)
        pooled = (weights.unsqueeze(-1).to(dtype) * normed).sum(dim=1)
        return {"salience": torch.sigmoid(self.fast["salience"](pooled).squeeze(-1)),
                "weights": weights, "token": self.fast["token"](pooled)}
