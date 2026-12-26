"""Narrative state: the slow timescale where a plot lives.

Three timescales are needed to follow a story, and only two existed. Frames integrate
into a window, windows integrate into a scene — and scenes have to integrate into
something, or a film is only ever the last sixteen seconds of itself.

This is the third: a recurrence that advances once per *event* rather than once per
window, so its horizon is measured in minutes rather than seconds. Its training signal
is next-event prediction — given the events so far, what kind of thing happens next —
which is the world model applied one level up, and is as close to "what happens next in
the plot" as a self-supervised objective gets.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from ..config import Config
from ..regions._encoder import build_encoder, sinusoidal_position


class NarrativeCortex(nn.Module):
    """Recurrence over event embeddings, plus next-event prediction."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        dim = cfg.model_dim

        self.cell = nn.GRUCell(dim, dim)
        self.context = build_encoder(cfg, cfg.narrative_layers, rotary=True)
        self.predict = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.norm = nn.LayerNorm(dim)
        from ..nn import born_norms

        born_norms(self, cfg, prefix="narrative.")    # grown wider: computes what it did (growth/width.py)

    def initial_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """The narrative state before any event: zeros, ``[batch_size, model_dim]``."""
        return torch.zeros(batch_size, self.cfg.model_dim, device=device)

    def step(self, event: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        """Advance one event. Called at boundaries, not every window.

        Inputs are cast to the cell's own dtype rather than to fp32. Casting to fp32
        and hoping the weights are fp32 too is what broke: the trainer casts the whole
        module to bf16, so a hardcoded ``.float()`` here produced an fp32 input meeting
        bf16 weights inside the kernel, which fails outright. Reading the dtype off the
        cell cannot be wrong, whatever a caller does to it. Autocast is switched off around
        the cell, or its dtype would not matter: on CUDA ``gru_cell`` is autocast to bf16,
        and on any device its matrix products are.
        """
        dtype = self.cell.weight_hh.dtype
        with torch.autocast(device_type=event.device.type, enabled=False):
            return self.cell(event.to(dtype), state.to(dtype)).to(state.dtype)

    def forward(self, events: torch.Tensor, state: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Run a whole sequence of events, ``[B, E, D]``.

        Returns the final state, the contextualized events, and — from every prefix —
        a prediction of the event that followed it.
        """
        batch, count, _ = events.shape
        if state is None:
            state = self.initial_state(batch, events.device).to(events.dtype)

        states = []
        for index in range(count):
            state = self.step(events[:, index], state)
            states.append(state)
        trace = torch.stack(states, dim=1)

        positioned = events
        if not self.context.rotary:
            positioned = events + sinusoidal_position(
                count, events.shape[-1], events.device, events.dtype
            )
        # Causal: position i may only see events up to i, or predicting event i+1 is
        # reading the answer. The modern stack refuses an explicit mask rather than
        # silently dropping one, which is how this stayed correct through the port.
        contextual = self.norm(self.context(positioned, is_causal=True))

        # The recurrent trace joins the prediction. Without this the GRU runs, is
        # returned, and is scored by nothing — 14.2M parameters frozen at their random
        # initialization for the life of the run, whose output is nonetheless fed back
        # into perception as top-down context and into the workspace as a token. The
        # transformer branch alone sees a fixed window; the GRU is the part that
        # carries an unbounded past, which is the whole reason a narrative timescale
        # exists. Predicting from both puts it on the loss path.
        return {
            "state": state,
            "trace": trace,
            "context": contextual,
            # Position i predicts event i+1; the last has nothing to be scored against.
            "predicted_next": self.predict(contextual + trace),
        }

    def next_event_loss(
        self,
        events: torch.Tensor,
        state: Optional[torch.Tensor] = None,
        result: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """How well the narrative anticipates what happens next.

        ``result`` lets the caller pass a forward pass it has already run. The trainer
        used to run the sequence once from the *resumed* state to update continuity and
        then call this, which ran it a second time from a *zero* state — so the loss
        never saw the carried narrative and the second pass was pure waste. Passing the
        result in scores the pass that actually happened.
        """
        if events.shape[1] < 2:
            return events.sum() * 0.0
        if result is None:
            result = self(events, state)
        predicted = result["predicted_next"][:, :-1]
        actual = events[:, 1:].detach()
        return torch.nn.functional.smooth_l1_loss(predicted, actual)
