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

**The loop through the basal ganglia** (cortico-basal ganglia-thalamo-cortical: Alexander,
DeLong & Strick 1986). What the basal ganglia chose last moment opens or narrows the relay
this moment: the striatum's output disinhibits the thalamic nuclei of the channel it
selected. ``gate`` maps the last choice (its probabilities over the actions) to a gain on
each relayed stream (``RELAYED``: vision, hearing, the interoceptive token) — attending may
come to open the senses, thinking or replaying to turn them down. Beside it, acetylcholine
from the basal forebrain sets each stream's precision (``regions/neuromodulators.py``). Both
start at a gain of exactly one, and learn from what the workspace does with the relay.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from .. import modalities
from ..config import Config
from .modulation import TopDownModulation


class Thalamus(nn.Module):
    """Interoceptive channels to one cortical vector."""

    #: The relay's width when it was wired: the channel list's length then.
    WIRED = 16
    #: The streams the relay's gains act on, in their order.
    RELAYED = ("vision", "hearing", "interoception")

    def __init__(self, cfg: Config):
        super().__init__()
        from ..selfhood.interoception import CHANNELS, _grown_linear

        dim = cfg.model_dim
        # Every interoceptive channel. At 16 (the channel list's length when the relay
        # was wired) it dropped the 8 appended since: parts and compute available, the
        # sense of disturbance, and the body's energy, rest, warmth, pain and health
        # that a world writes. None of them is one a relay should not carry.
        if cfg.sensor_dim < len(CHANNELS):
            raise ValueError(
                f"sensor_dim {cfg.sensor_dim} is narrower than the {len(CHANNELS)} "
                f"interoceptive channels: the relay would drop {', '.join(CHANNELS[cfg.sensor_dim:])}. "
                f"A checkpoint made narrower is widened when its config is read "
                f"(brain.config.config_from_stored).")
        self.channels = cfg.sensor_dim
        # The columns past the first 16 start at zero, as the self's appended channels do
        # (``InteroceptiveEncoder.APPENDED``): a new brain's relay starts as the 16-wide one
        # did, every other region draws exactly what it drew before, and a checkpoint made
        # at 16 is carried into the same shape (``checkpoint.migrate_interoception``). They
        # are not dead: those channels are never all zero, so their columns take gradient.
        self.relay = nn.Sequential(
            _grown_linear(cfg.sensor_dim, cfg.sensor_dim - self.WIRED, dim), nn.GELU(),
            nn.LayerNorm(dim)
        )
        if getattr(cfg, "senses", "grown") == "pretrained":
            # Identity at first (zero-initialised), as the grown senses' modulation is.
            # One per sense the brain is made with (``brain/modalities.py``).
            if modalities.sees(cfg):
                self.vision_gain = TopDownModulation(dim)
            if modalities.hears(cfg):
                self.hearing_gain = TopDownModulation(dim)
        # The basal ganglia's loop back: zero, a gain of one (no random draws are consumed).
        from .basal_ganglia import ACTIONS

        with torch.random.fork_rng(devices=[]):
            self.gate = nn.Linear(len(ACTIONS), len(self.RELAYED))
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def gains(self, choice: Optional[torch.Tensor], precision: Optional[torch.Tensor],
              like: torch.Tensor) -> Optional[Dict[str, torch.Tensor]]:
        """Each relayed stream's gain this moment, ``{stream: [B]}``: the basal ganglia's last
        ``choice`` through ``gate`` (``1 + tanh``) times acetylcholine's ``precision``
        (``[B, len(RELAYED)]``). None when neither is there."""
        if choice is None and precision is None:
            return None
        factor = torch.ones(like.shape[0], len(self.RELAYED), device=like.device, dtype=like.dtype)
        if choice is not None:
            factor = factor * (1.0 + torch.tanh(self.gate(choice.to(like.device, self.gate.weight.dtype)))).to(like.dtype)
        if precision is not None:
            factor = factor * precision.to(like.device, like.dtype)
        return {name: factor[:, index] for index, name in enumerate(self.RELAYED)}

    @staticmethod
    def relay_gained(seen: Optional[dict], heard: Optional[dict], sensor: torch.Tensor,
                     gains: Optional[Dict[str, torch.Tensor]]):
        """``(seen, heard, sensor)`` as the workspace receives them under ``gains``: vision's
        slots, hearing's frames and the interoceptive token scaled. The senses' own token sets
        are left as they were (what the world was, for the objectives that score it)."""
        if gains is None:
            return seen, heard, sensor
        if seen is not None:
            seen = dict(seen, slots_last=seen["slots_last"] * gains["vision"].to(seen["slots_last"].dtype)[:, None, None])
        if heard is not None:
            heard = dict(heard, frames=heard["frames"] * gains["hearing"].to(heard["frames"].dtype)[:, None, None])
        return seen, heard, sensor * gains["interoception"].to(sensor.dtype)[:, None]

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

        Narrower input (an older carried state) is padded with zeros, and a relay
        wider than the channel list (``sensor_dim`` above it) reads zeros past the last
        channel. Wider input than the relay cannot come from the channel list, which the
        relay is built at least as wide as.
        """
        if sensors.shape[-1] != self.channels:
            fitted = sensors.new_zeros(*sensors.shape[:-1], self.channels)
            width = min(sensors.shape[-1], self.channels)
            fitted[..., :width] = sensors[..., :width]
            sensors = fitted
        return self.relay(sensors)
