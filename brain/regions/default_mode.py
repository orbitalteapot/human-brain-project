"""The default-mode network's self-model: medial prefrontal cortex and posterior cingulate.

The medial prefrontal cortex and the posterior cingulate/precuneus are the hubs of the
default-mode network: most active at rest and in thought directed inward — about oneself,
one's past and future — and suppressed when attention turns to an external task (Raichle et
al. 2001; Fox et al. 2005 for the anticorrelation; Buckner, Andrews-Hanna & Schacter 2008).
Self-referential judgement recruits the medial prefrontal cortex (Kelley et al. 2002;
Northoff et al. 2006), and the hippocampus and the mPFC replay the day together in sleep,
the hippocampus's memories becoming the cortex's (Buzsáki 1989; Frankland & Bontempi 2005).

This region is what the self cortex's queries make of the moment (``regions/self_cortex.py``),
and the one place the self cortex writes out from:

* **the self-model** (``predict``) — its own forthcoming felt state, all of its interoceptive
  channels, predicted before the self-loop measures it at the end of the same moment: a
  model of itself, self-supervised on every moment of its life (``self_prediction``; Seth
  2013's interoceptive inference is the idea), and the self cortex's own training signal;
* **back into the workspace** (``to_workspace``) — added to the insula's feeling tokens the
  next moment: the self tokens the workspace attends are then what it feels *and* what it
  makes of itself;
* **to choosing** (``to_choice``) — added to the striatum's input now (mPFC -> striatum);
* **to speech** (``to_speech``) — added to the state speech's prefix is made from, so it
  speaks from its self.

**What it writes has consequences.** In a new brain the projections out start live (a
linear layer's own initialisation, halved): what the basal ganglia choose from and what
speech speaks from carry the self cortex's reading of the moment from the first one, so
silencing the self cortex costs something (``tests/test_anatomy.py``, through the lesion
harness). A life from before it gets them at zero (``checkpoint.seed_self_cortex``), so it
computes exactly what it did until they learn. **The default mode's gain**: what it writes is at full strength at
rest (no words and no world reaching it) and when it chose to ``think`` the moment before,
and at half strength while it is engaged with the world — a fixed prior from the
anticorrelation of the default and task networks, not a learned one.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

#: What its projections out are scaled by while it is engaged with the world (1 at rest).
ENGAGED_GAIN = 0.5


#: The projections out (``LIVE``): a linear layer's own initialisation times this in a new
#: brain; zero in a life that gains them (``checkpoint.seed_self_cortex``).
LIVE_SCALE = 0.5
#: The default mode's projections that write into what already worked.
LIVE = ("to_workspace", "to_choice", "to_speech")


def _live(layer: nn.Linear) -> nn.Linear:
    with torch.no_grad():
        layer.weight.mul_(LIVE_SCALE)
        layer.bias.zero_()
    return layer


class DefaultMode(nn.Module):
    """The self-model and the self cortex's projections out."""

    def __init__(self, model_dim: int, memory_dim: int, channels: int):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed((torch.initial_seed() + 0xD3F) % 2**63)
            self.predict = nn.Linear(model_dim, channels)
            self.to_workspace = _live(nn.Linear(model_dim, model_dim))
            self.to_choice = _live(nn.Linear(model_dim, memory_dim))
            self.to_speech = _live(nn.Linear(model_dim, model_dim))

    @staticmethod
    def gain(engaged: torch.Tensor, thinking: Optional[torch.Tensor]) -> torch.Tensor:
        """``[B]``: 1 at rest or when it chose to think, ``ENGAGED_GAIN`` while engaged.
        ``engaged`` ``[B]`` in [0, 1]; ``thinking`` the probability it chose ``think`` last
        moment (None: it did not)."""
        inward = 1.0 - engaged.float()
        if thinking is not None:
            inward = torch.maximum(inward, thinking.float().to(inward.device))
        return ENGAGED_GAIN + (1.0 - ENGAGED_GAIN) * inward.clamp(0.0, 1.0)

    def forward(self, cortex: Dict[str, torch.Tensor], engaged: torch.Tensor,
                thinking: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """From the self cortex's ``tokens`` and ``readout``: ``prediction`` ``[B, channels]``,
        ``workspace`` ``[B, Q, D]`` (for the next moment's self tokens), ``choice`` ``[B, M]``,
        ``speech`` ``[B, D]``, and the ``gain`` they carry."""
        dtype = self.predict.weight.dtype
        tokens, readout = cortex["tokens"].to(dtype), cortex["readout"].to(dtype)
        gain = self.gain(engaged, thinking).to(readout.device, dtype)
        return {
            "prediction": self.predict(readout),
            "workspace": self.to_workspace(tokens) * gain[:, None, None],
            "choice": self.to_choice(readout) * gain[:, None],
            "speech": self.to_speech(readout) * gain[:, None],
            "gain": gain,
        }


def self_prediction_loss(prediction: torch.Tensor, felt: torch.Tensor) -> torch.Tensor:
    """The self-model against the felt state the self-loop then measured (its label, arriving
    at the end of the same moment): a squared error over every channel."""
    import torch.nn.functional as F

    return F.mse_loss(prediction.float(), felt.detach().float().to(prediction.device))
