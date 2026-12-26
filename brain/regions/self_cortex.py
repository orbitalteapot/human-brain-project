"""The self cortex: the association cortex the self's networks sit in.

In a human brain the self is not one structure. The default-mode network — medial
prefrontal cortex, posterior cingulate and precuneus, the angular gyrus and the medial
temporal lobe — is engaged when a person thinks about themselves, remembers their past and
imagines their future, and at rest (Buckner, Andrews-Hanna & Schacter 2008; Northoff et al.
2006 for self-reference); the salience network — anterior insula and dorsal anterior
cingulate — weighs what matters to the body (Seeley et al. 2007; Menon & Uddin 2010). Together
they are a large share of the cortex (docs/brain-anatomy.md has the figures and why this
cortex is as deep as the workspace).

This brain gave the self a few small heads and a share of the global workspace. This region
gives it a cortex of its own: a deep stack of the donor's layers (``brain/regions/donor.py``:
chosen as the workspace's are, evenly spaced, keeping Qwen3.5's three DeltaNet layers to one
attention layer), so it starts out understanding words and concepts rather than as noise.
The insula, amygdala, anterior cingulate, temporoparietal junction and parietal cortex keep
their own jobs around it; this is the substrate their outputs meet in, as those areas meet
in cortex.

**What it reads** (one causal sequence; each later token reads every earlier one):

* the workspace — its tokens, pooled by learned queries to ``self_cortex_pool`` (it attends
  the workspace, as association cortex reads the areas around it);
* memory — the hippocampus's readout of its trace, and the narrative (hippocampus <-> mPFC);
* the insula's felt state, the amygdala's evaluation, the anterior cingulate's control, the
  temporoparietal junction's self and other, the parietal cortex's body and agency;
* then its own queries, one per feeling token, whose outputs are what it writes.

**What it writes** is the default-mode network's to say (``regions/default_mode.py``): its
self-model, and the projections back into the workspace's self tokens, the basal ganglia's
choice and speech's prefix.

**A life that predates it** gets its layers from its own workspace — the same donor's layers,
matured by its life — at load (``checkpoint.seed_self_cortex``); what it writes starts at
zero, so the life computes exactly what it did until it learns.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn

from ._encoder import build_encoder, sinusoidal_position
from .prefrontal_cortex import PerceiverPool

#: What it reads, in the order of its sequence; one learned embedding each.
INPUTS: Sequence[str] = ("workspace", "memory", "narrative", "insula", "amygdala",
                         "anterior_cingulate", "temporoparietal", "parietal", "self")
#: The regions around it whose outputs it reads, one token each.
PARTS: Sequence[str] = ("insula", "amygdala", "anterior_cingulate", "temporoparietal", "parietal")


class SelfCortex(nn.Module):
    """A stack of its own over the self-relevant streams; ``queries`` tokens come out."""

    def __init__(self, cfg, queries: int):
        super().__init__()
        from ..nn import resize_feedforward
        from . import donor

        dim = int(cfg.model_dim)
        depth = donor.self_cortex_depth(cfg)
        self.queries_count = int(queries)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed((torch.initial_seed() + 0x5E1F) % 2**63)
            self.pool = PerceiverPool(dim, int(getattr(cfg, "self_cortex_pool", 16)),
                                      cfg.transformer_heads, cfg.dropout)
            self.embedding = nn.Parameter(torch.randn(len(INPUTS), dim) * 0.02)
            self.queries = nn.Parameter(torch.randn(self.queries_count, dim) * 0.02)
            self.stack = (donor.stack_for(cfg, "self")
                          or build_encoder(cfg, depth, rotary=True))
            hidden = int(getattr(cfg, "self_cortex_ffn_hidden", 0) or 0)
            if hidden:
                resize_feedforward(self.stack, hidden)
            self.norm = nn.LayerNorm(dim)

    @property
    def depth(self) -> int:
        """How many layers it has."""
        return len(self.stack.layers)

    def _tagged(self, x: torch.Tensor, name: str) -> torch.Tensor:
        return x + self.embedding[INPUTS.index(name)].to(x.dtype)

    def forward(self, workspace: torch.Tensor, memory: torch.Tensor, narrative: Optional[torch.Tensor],
                parts: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """``workspace`` ``[B, T, D]`` (its tokens), ``memory`` ``[B, D]`` (the hippocampus's
        readout), ``narrative`` ``[B, D]`` or None, ``parts``: a ``[B, D]`` token per region of
        ``PARTS`` (an absent one is left out). Returns ``tokens`` ``[B, queries, D]`` and their
        mean, ``readout`` ``[B, D]``."""
        dtype = self.queries.dtype
        batch = workspace.shape[0]
        sequence = [self._tagged(self.pool(workspace.to(dtype)), "workspace"),
                    self._tagged(memory.to(dtype).unsqueeze(1), "memory")]
        if narrative is not None:
            sequence.append(self._tagged(narrative.to(dtype).unsqueeze(1), "narrative"))
        for name in PARTS:
            if parts.get(name) is not None:
                sequence.append(self._tagged(parts[name].to(dtype).unsqueeze(1), name))
        sequence.append(self._tagged(self.queries.unsqueeze(0).expand(batch, -1, -1), "self"))
        tokens = torch.cat(sequence, dim=1)
        if not getattr(self.stack, "rotary", True):
            tokens = tokens + sinusoidal_position(tokens.shape[1], tokens.shape[-1], tokens.device, dtype)
        out = self.norm(self.stack(tokens)[:, -self.queries_count:])
        return {"tokens": out, "readout": out.mean(dim=1)}
