"""Thalamus: the interoceptive relay.

Its anatomical job is to relay ascending interoceptive and sensory signal into cortex
before it reaches the workspace, and that is what it does — but for the life of this
project it relayed nothing. Every code path that produced ``sensors`` produced
``torch.zeros``: the media loader, the autonomy loop, the interface. Measured, its
first-layer weights received exactly zero gradient on every corpus, so the relay
emitted one constant vector (bias, GELU, LayerNorm) into the workspace forever. One of
the workspace's streams carried no information at all.

There was never a proprioceptive signal to carry, because the being has no body. What
it does have is an *interoceptive* one — prediction error, learning progress, retrieval
certainty, drive levels — which is precisely the class of signal a thalamic relay
handles, and which ``brain/selfhood/interoception.py`` now measures. So the relay takes
that instead of a zero vector, and its weights have something to learn.

The distinction from the workspace's ``self`` stream is real and worth keeping. The
self stream carries the interoceptive channels *grouped*, as several tokens attention
can address separately — "how certain am I" apart from "is this new". The relay carries
the same state pooled into one vector on the fast path, which is what a relay is: the
undifferentiated arrival, ahead of the cortical elaboration.

**Attention, when the senses are borrowed.** A grown sense perceives in the context the
rest of the brain holds: the memory a moment ago, the narrative, and the gain affect
puts on perception modulate its encoder from the first layer (``TopDownModulation``).
A frozen encoder cannot be modulated — it computes the same function whatever the being
is looking for. So with ``senses="pretrained"`` the top-down context moves here, to the
relay every sense passes through on its way to the workspace: one gain and shift per
sense on the tokens it hands the workspace (vision's slots, hearing's frames). The
context is the same one, so the affect gain head keeps its outlet, trained by whether
attending that way helped — on this machine, where the borrowed senses' trainable
parts always run.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .. import modalities
from ..config import Config
from .modulation import TopDownModulation


class Thalamus(nn.Module):
    """Interoceptive channels to one cortical vector."""

    def __init__(self, cfg: Config):
        super().__init__()
        dim = cfg.model_dim
        self.channels = cfg.sensor_dim
        self.relay = nn.Sequential(
            nn.Linear(cfg.sensor_dim, dim), nn.GELU(), nn.LayerNorm(dim)
        )
        if getattr(cfg, "senses", "grown") == "pretrained":
            # Identity at first (zero-initialised), as the grown senses' modulation is.
            # One per sense the brain is made with (``brain/modalities.py``).
            if modalities.sees(cfg):
                self.vision_gain = TopDownModulation(dim)
            if modalities.hears(cfg):
                self.hearing_gain = TopDownModulation(dim)

    def attend(self, seen: dict, heard: dict, context: Optional[torch.Tensor]):
        """The borrowed senses' tokens as the workspace receives them: each sense's
        slots / frames under a gain and shift set by the top-down ``context``. The
        senses' own token sets are left as they were (what the world was, for the
        objectives that score it); only what enters the workspace is attended."""
        if context is None:
            return seen, heard
        if seen is not None and hasattr(self, "vision_gain"):
            seen = dict(seen, slots_last=self.vision_gain(seen["slots_last"], context))
        if heard is not None and hasattr(self, "hearing_gain"):
            heard = dict(heard, frames=self.hearing_gain(heard["frames"], context))
        return seen, heard

    def forward(self, sensors: torch.Tensor) -> torch.Tensor:
        """``sensors`` is ``[B, sensor_dim]`` of measured interoceptive channels.

        Narrower or wider input is padded or truncated rather than rejected, so the
        channel list in ``brain/selfhood/interoception.py`` can grow by one without
        invalidating every checkpoint ever written.
        """
        if sensors.shape[-1] != self.channels:
            fitted = sensors.new_zeros(*sensors.shape[:-1], self.channels)
            width = min(sensors.shape[-1], self.channels)
            fitted[..., :width] = sensors[..., :width]
            sensors = fitted
        return self.relay(sensors)
