"""Hypothalamus: drive regulation.

Regulates the internal state that shapes how the being spends its attention: how
strongly curiosity pulls, how bored it is with what it is currently looking at, and how
much sleep pressure has built up since the last consolidation.

Sleep pressure is not decorative — it is the signal that triggers the consolidation
cycle in which episodic memory is replayed into cortical weights. A being that never
slept would accumulate episodes it never turned into knowledge.

**Drives steer choice** (``motivate``; docs/brain-anatomy.md). The lateral hypothalamus
projects to the VTA and the ventral striatum, and through them a need becomes a pull on
what is chosen (Kandel ch. 41; Berridge 2004). Here its drives and the body's needs it feels
(energy, rest, warmth, pain, health) become a push on the basal ganglia's input and on the
state the motor cortex acts from: a hungry body leans toward what feeds it. Live from birth
in a new brain; zero in a life that gains it (``checkpoint.seed_self_cortex``), so it computes
what it did until it learns.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from ..config import Config

DRIVES = ("curiosity", "boredom", "sleep_pressure")
#: The body's felt needs it reads beside its drives (interoceptive channels).
NEEDS = ("energy", "rest", "warmth", "pain", "health")


class Hypothalamus(nn.Module):
    """Drive regulation: from the memory state, how each drive in ``DRIVES`` (curiosity, boredom,
    sleep pressure) should change, and how much learning progress the situation affords."""

    def __init__(self, cfg: Config):
        from ..modalities import embodied

        super().__init__()
        if cfg.drive_dim != len(DRIVES):
            raise ValueError(f"drive_dim must be {len(DRIVES)} for {DRIVES}")
        dim = cfg.memory_dim
        self.trunk = nn.Sequential(nn.Linear(dim, 128), nn.GELU())
        self.drive_delta_head = nn.Sequential(nn.Linear(128, cfg.drive_dim), nn.Tanh())
        # Predicts how much learning progress the current situation affords, which is
        # what makes curiosity anticipatory rather than purely reactive.
        self.progress_head = nn.Linear(128, 1)
        # Its drives and the felt needs, as a pull on choosing and, in a body, on acting (its
        # own generator: every other region of a new brain is initialised as it was).
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed((torch.initial_seed() + 0x47) % 2**63)
            width = cfg.drive_dim + len(NEEDS)
            self.motivation = nn.Linear(width, cfg.memory_dim)
            self.to_motor = nn.Linear(width, cfg.model_dim) if embodied(cfg) else None
            for layer in (self.motivation, self.to_motor):
                if layer is not None:
                    layer.weight.data.mul_(0.5)
                    layer.bias.data.zero_()

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        """The change to each drive, ``(batch, drive_dim)`` in [-1, 1], from ``memory`` ``(batch,
        memory_dim)``."""
        return self.drive_delta_head(self.trunk(memory))

    def needs_of(self, felt: Optional[torch.Tensor], batch: int, device, dtype) -> torch.Tensor:
        """How much each of the body's felt needs (``NEEDS``) is unmet, ``[B, len(NEEDS)]`` in 0..1:
        hunger (1 - energy), tiredness (1 - rest), cold ((0.5 - warmth) x 2), pain, injury (1 -
        health), read from the felt state (neutral without one). What the striatum's values of the
        body's options are scaled by (``BasalGanglia.option_values``): wanting by need (Berridge
        2004; Zhang, Berridge, Tindell, Smith & Aldridge 2009)."""
        from ..selfhood.interoception import CHANNEL_INDEX, InteroceptiveState, widen

        if felt is None:
            felt = InteroceptiveState().to_tensor(batch, device, dtype)
        level = widen(felt)[..., [CHANNEL_INDEX[n] for n in NEEDS]].to(device, torch.float32)
        energy, rest, warmth, pain, health = level.unbind(-1)
        unmet = torch.stack([1.0 - energy, 1.0 - rest, (0.5 - warmth) * 2.0, pain, 1.0 - health], dim=-1)
        return unmet.clamp(0.0, 1.0)

    def motivate(self, drives: torch.Tensor, felt: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
        """The pull its ``drives`` ``[B, drive_dim]`` and the felt needs (the ``NEEDS`` channels of
        ``felt``, the felt state; neutral without one) put on choosing (``choice``, ``[B,
        memory_dim]``, added to the striatum's input) and, in a body, acting (``motor``, ``[B,
        model_dim]``, added to the state the motor cortex acts from; None without a body)."""
        from ..selfhood.interoception import CHANNEL_INDEX, InteroceptiveState, widen

        dtype = self.motivation.weight.dtype
        if felt is None:
            felt = InteroceptiveState().to_tensor(drives.shape[0], drives.device, dtype)
        needs = widen(felt)[..., [CHANNEL_INDEX[n] for n in NEEDS]].to(drives.device, dtype)
        both = torch.cat([drives.to(dtype), needs], dim=-1)
        return {"choice": self.motivation(both),
                "motor": self.to_motor(both) if self.to_motor is not None else None}

    def regulate(self, memory: torch.Tensor) -> Dict[str, torch.Tensor]:
        """The change to each drive (``drive_delta``, ``(batch, drive_dim)``) and the learning progress
        it expects here (``expected_progress``, ``(batch,)``), from one shared trunk."""
        hidden = self.trunk(memory)
        return {
            "drive_delta": self.drive_delta_head(hidden),
            "expected_progress": self.progress_head(hidden).squeeze(-1),
        }
