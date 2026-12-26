"""Anterior cingulate cortex: monitoring itself, and asking for control when it is needed.

The dorsal anterior cingulate monitors processing for the signs that it is going wrong —
conflict between responses competing to be chosen (Botvinick et al. 2001), errors (the
error-related negativity: Gehring et al. 1993), and low confidence in what it just did
(Fleming & Dolan 2012 place confidence judgements in the medial and anterior prefrontal
network the ACC belongs to) — and signals how much control the moment needs to the
lateral prefrontal cortex and to the basal ganglia (Shenhav, Botvinick & Cohen 2013: the
expected value of control). It receives the anterior insula's feeling (Craig 2009;
Medford & Critchley 2010: the two are co-activated as one salience network) and is the
way a feeling reaches a decision. Its parts here:

* **metacognition** (``metacognition``: ``Metacognition``, ``brain/selfhood/metacognition.py``)
  — after the moment, how likely its own answer is to be right, and how wrong it will be;
* **the sense that something is off** (``introspection``: ``Introspection``,
  ``brain/selfhood/introspection.py``) — after the moment, whether one of the streams
  entering its workspace was disturbed, and which: an error signal about its own processing;
* **control** (``control``, new: ``regulate``) — at the moment's start, from the insula's
  feeling, the felt confidence, disturbance and surprise of the last moment and the conflict
  of its last choice (the normalised entropy of the policy), a control state that
  - biases the basal ganglia's choice now (``to_choice``: ACC -> striatum),
  - sets a gain and shift on the workspace's input next moment (``to_workspace``: ACC ->
    lateral prefrontal control, as biased competition),
  - and is one of the self cortex's inputs (``token``).

Metacognition and introspection were the self-system's; they are the anterior cingulate's
now, with their weights (``checkpoint.migrate_anatomy``). What scores them for the
evaluators (AUROC, calibration error, the meta-ratio) stays in ``metacognition.py``, which
the self-change gate protects.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn

from ..selfhood.interoception import CHANNEL_INDEX, widen
from ..selfhood.introspection import Introspection
from ..selfhood.metacognition import Metacognition
from .modulation import TopDownModulation

#: The felt channels the control state reads beside the feeling and the conflict.
MONITORED = ("confidence", "disturbance", "surprise")


def control_width(model_dim: int) -> int:
    """The control state's width: a quarter of the core's, between 16 and 256."""
    return max(16, min(256, int(model_dim) // 4))


class AnteriorCingulate(nn.Module):
    """Monitoring (metacognition, the sense that something is off, conflict) and the control
    signal it sends to choosing, to the workspace and to the self cortex."""

    def __init__(self, memory_dim: int, model_dim: int, streams: int = 4):
        super().__init__()
        # Drawn where the self-system drew it.
        self.metacognition = Metacognition(memory_dim=memory_dim)
        # Its own generator, seeded from the brain's seed without consuming a draw, as it
        # always was (``tests/test_introspection.py``).
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed((torch.initial_seed() + 0x1D) % 2**63)
            self.introspection = Introspection(memory_dim=memory_dim, workspace_dim=model_dim,
                                               streams=streams)
        width = control_width(model_dim)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed((torch.initial_seed() + 0xACC) % 2**63)
            self.control = nn.Sequential(nn.Linear(model_dim + len(MONITORED) + 1, width), nn.GELU(),
                                         nn.Linear(width, width), nn.LayerNorm(width))
            self.token = nn.Linear(width, model_dim)
            # Outputs into what already worked start at zero: the identity.
            self.to_choice = nn.Linear(width, memory_dim)
            nn.init.zeros_(self.to_choice.weight)
            nn.init.zeros_(self.to_choice.bias)
            self.to_workspace = TopDownModulation(model_dim, context_dim=width)

    @staticmethod
    def conflict(choice: Optional[torch.Tensor], batch: int, device, dtype) -> torch.Tensor:
        """The conflict of the last choice, ``[B]`` in [0, 1]: its policy's entropy over the
        entropy of choosing uniformly (Botvinick et al. 2001). Zero with no choice made."""
        if choice is None:
            return torch.zeros(batch, device=device, dtype=dtype)
        p = choice.float().clamp_min(1e-12)
        entropy = -(p * p.log()).sum(-1) / math.log(max(p.shape[-1], 2))
        return entropy.to(dtype)

    def regulate(self, felt: torch.Tensor, state: Optional[torch.Tensor],
                 choice: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """This moment's control from the insula's ``felt`` ``[B, D]``, the felt ``state``
        ``[B, channels]`` of the last moment and its ``choice`` (``[B, actions]``
        probabilities): ``control`` ``[B, width]``, ``conflict`` ``[B]``, its ``token`` for the
        self cortex and its bias on the striatum's input (``choice``, zero at first)."""
        dtype = self.token.weight.dtype
        batch = felt.shape[0]
        if state is not None:
            state = widen(state)
            monitored = state[..., [CHANNEL_INDEX[c] for c in MONITORED]].to(felt.device, dtype)
        else:
            monitored = torch.zeros(batch, len(MONITORED), device=felt.device, dtype=dtype)
        conflict = self.conflict(choice, batch, felt.device, dtype)
        control = self.control(torch.cat([felt.to(dtype), monitored, conflict.unsqueeze(-1)], dim=-1))
        return {"control": control, "conflict": conflict, "token": self.token(control),
                "choice": self.to_choice(control)}

    def bias_workspace(self, control: Optional[torch.Tensor]):
        """What the last moment's ``control`` asks of the workspace: a gain and a shift per channel,
        ``([B, D], [B, D])`` (``TopDownModulation``'s: one and zero at first), applied to its input
        tokens; None without control."""
        if control is None:
            return None
        modulation = self.to_workspace
        gain, shift = modulation.project(control.to(self.token.weight.dtype)).chunk(2, dim=-1)
        return 1.0 + modulation.strength * torch.tanh(gain), modulation.strength * shift
