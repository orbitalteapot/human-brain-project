"""Insula: the felt state of the body, and of itself.

Interoceptive afferents reach the posterior insula through the thalamus; the mid insula
integrates them, and the anterior insula re-represents the body's state together with its
emotional salience as a feeling — the substrate, on Craig's account, of how one feels
right now (Craig 2002, 2009; Seth 2013 treats the same hierarchy as interoceptive
inference). That is this region's job, in three parts:

* **the monitor** (``monitor``: ``InteroceptiveMonitor``, ``brain/selfhood/interoception.py``)
  assembles each moment's felt state from what the rest of the brain measured — surprise,
  progress, confidence, valence and arousal, control, drives, the body — normalised
  against the being's own history: the posterior insula's map of the body's condition;
* **the feeling tokens** (``encoder``: ``InteroceptiveEncoder``) turn that state into the
  workspace's self tokens, grouped by what a question would ask about (certainty,
  novelty, progress, affect, condition): how it feels, as something it can attend to;
* **the anterior insula** (``anterior``, new) reads those tokens as one felt-state
  vector — the feeling the anterior cingulate monitors and the self cortex reads, so the
  felt state reaches its decisions through the insula, as in the body (insula -> ACC ->
  prefrontal: Craig 2009; Menon & Uddin 2010).

The monitor and the encoder were the self-system's (``self_system.encoder``); they are the
insula's now, with their weights (``checkpoint.migrate_anatomy``).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..selfhood.interoception import InteroceptiveEncoder, InteroceptiveMonitor


class Insula(nn.Module):
    """The felt state: the monitor that measures it, the tokens the workspace attends to, and the
    anterior insula's felt-state vector."""

    def __init__(self, model_dim: int, dropout: float = 0.0):
        super().__init__()
        # The feeling tokens: drawn first, exactly where the self-system drew them.
        self.encoder = InteroceptiveEncoder(model_dim, dropout=dropout)
        # The monitor's running scales are the mind's state, saved with it (``state``), not
        # weights.
        self.monitor = InteroceptiveMonitor()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed((torch.initial_seed() + 0x1A) % 2**63)
            self.anterior = nn.Sequential(nn.LayerNorm(model_dim), nn.Linear(model_dim, model_dim))

    @property
    def num_tokens(self) -> int:
        """How many feeling tokens it hands the workspace."""
        return self.encoder.num_tokens

    def tokens(self, state: torch.Tensor) -> torch.Tensor:
        """The felt state ``[B, channels]`` as feeling tokens ``[B, num_tokens, model_dim]``."""
        return self.encoder(state)

    def felt_state(self, state, disturbance: torch.Tensor, batch: int, device, dtype,
                   surprise: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The felt state the next moment perceives, ``[batch, channels]``: the monitor's
        reading of this one (``state``, an ``InteroceptiveState``), the sense that something is off
        per row (``disturbance``: each row of a batch feels its own, since moments are perturbed
        row by row), and, given, how surprised each row was (``surprise``, normalized as the
        monitor's is: each being of a batch met its own moment, and the batch's mean left every
        row at the same surprise, so noradrenaline, read from it, could not rise after a
        surprise); every other channel the batch's."""
        from ..selfhood.interoception import CHANNEL_INDEX

        tensor = state.to_tensor(batch, device, dtype)
        if disturbance.numel() == batch:
            tensor[:, CHANNEL_INDEX["disturbance"]] = disturbance.clamp(0.0, 1.0).to(device, dtype)
        if surprise is not None and surprise.numel() == batch:
            tensor[:, CHANNEL_INDEX["surprise"]] = surprise.reshape(-1).clamp(0.0, 1.0).to(device, dtype)
        return tensor

    def carry(self, state: torch.Tensor) -> torch.Tensor:
        """The felt state ``[B, channels]`` this moment begins from (the one it made at the end of
        the last: ``felt_state``), as the insula holds it for every region that reads how it feels
        — the nuclei, the cingulate, the parietal cortex, the hypothalamus's felt needs, its own
        tokens. The same tensor; a lesion of the insula leaves them all a constant one."""
        return state

    def receive(self, relayed: torch.Tensor) -> torch.Tensor:
        """The body's state as the thalamus relays it (``Thalamus.forward``: the interoceptive
        thalamus, VMpo), arriving at the posterior insula, and from it the workspace's ``sensor``
        token: interoception reaches the cortex through the insula, as it does in the body
        (Craig 2002), not as a copy beside it. The same vector it was, so a brain from before
        computes what it did; a lesion of the insula takes it away with the rest of the felt
        state."""
        return relayed

    def feel(self, tokens: torch.Tensor) -> torch.Tensor:
        """The anterior insula's felt-state vector ``[B, model_dim]`` from the feeling tokens."""
        return self.anterior(tokens.mean(dim=1))
