"""The neuromodulator nuclei: small regions whose output is a broadcast, not a pathway.

Three brainstem and basal-forebrain nuclei send a handful of numbers to most of the brain,
and each number changes *how* its targets compute rather than *what* they receive
(Kandel, Principles of Neural Science, ch. 40; docs/brain-anatomy.md has the sources):

``VentralTegmental`` (``vta``, the VTA and substantia nigra pars compacta: dopamine)
    The reward prediction error: how much better or worse things went than expected
    (Schultz, Dayan & Montague 1997). Here the reward is learning progress, the being's
    intrinsic reward, and the expectation is the critic's. Its tonic scale
    (``rpe_scale``) says what a setback is *for this being*; the valence the amygdala is
    anchored to is this signal (``phasic``). Broadcast: a gain on the striatum's input
    (``invigorate``), so a moment that went better than expected sharpens what it
    chooses next, and the same error is the policy gradient's advantage
    (``basal_ganglia.policy_loss``).
``LocusCoeruleus`` (``locus_coeruleus``: noradrenaline)
    Unexpected uncertainty: surprise against its own running baseline (``phasic``,
    ``surprise_mean``/``surprise_var``), the arousal the amygdala is anchored to.
    Broadcast: adaptive gain on the workspace's input streams (Aston-Jones & Cohen 2005;
    Servan-Schreiber, Printz & Cohen 1990) and the exploration temperature of choosing
    (``explore``: the head the affect core used to hold).
``BasalForebrain`` (``basal_forebrain``: acetylcholine)
    Expected uncertainty: how unsure it already knows it is (Yu & Dayan 2005). Broadcast:
    the precision of the senses at the thalamic relay — more weight on what arrives when
    its own answers have been unreliable (Hasselmo 2006).

**Where their numbers come from in a moment.** A nucleus is read at the start of a moment
from the felt state the insula carried from the last one (``interoception``): the
progress error (dopamine), the surprise (noradrenaline) and the confidence
(acetylcholine). The felt state is what every caller of ``Brain.encode`` already carries,
so the broadcast reaches every path a moment is lived on.

**Their receptors are kept with them.** Each gain a nucleus sets on its targets (the
striatum's, the workspace's, the relay's) is a parameter of the nucleus, so lesioning the
nucleus (``brain/eval``'s lesion study) removes its whole effect. Every gain starts at
zero — a factor of exactly one — so a brain from before computes exactly what it did, and
each is trained by the losses its target serves.
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple

import torch
import torch.nn as nn


class Float32Scales:
    """A mixin for modules whose running scales (``SCALES``, registered buffers) stay float32
    whatever dtype the module is cast to.

    They are exponential moving averages at rate 0.01, and bf16 keeps 8 bits of mantissa: near
    a surprise level of 3 its step is 1/64, so most of each increment rounds away and the
    estimate stalls (``tests/test_selfhood_precision.py`` measures it). Restoring the tensor
    held before the cast costs these values nothing — not even one rounding — while device
    moves still apply."""

    SCALES: Tuple[str, ...] = ()

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True):
        before = {name: self._buffers[name] for name in self.SCALES}
        super()._apply(fn, recurse)
        for name, original in before.items():
            moved = self._buffers[name]
            if original is not None and moved is not None and moved.dtype != torch.float32:
                self._buffers[name] = original.to(device=moved.device, dtype=torch.float32)
        return self

    def _load_from_state_dict(self, *args, **kwargs) -> None:
        super()._load_from_state_dict(*args, **kwargs)
        for name in self.SCALES:
            value = self._buffers.get(name)
            if value is not None and value.dtype != torch.float32:
                self._buffers[name] = value.float()


def _channel(state: Optional[torch.Tensor], name: str) -> Optional[torch.Tensor]:
    """One interoceptive channel of a carried state ``[B, channels]`` as ``[B]`` float32, or None."""
    if state is None:
        return None
    from ..selfhood.interoception import CHANNEL_INDEX, widen

    return widen(state)[..., CHANNEL_INDEX[name]].float()


class VentralTegmental(Float32Scales, nn.Module):
    """Dopamine: the reward prediction error, its running scale, and its gain on the striatum."""

    SCALES = ("rpe_scale",)

    def __init__(self, memory_dim: int):
        super().__init__()
        self.register_buffer("rpe_scale", torch.tensor(0.05, dtype=torch.float32))
        # D1/D2 receptors on the striatum's input: zero, a gain of exactly one.
        self.vigor = nn.Parameter(torch.zeros(memory_dim))

    @torch.no_grad()
    def phasic(self, rpe: float, rows: int, device=None) -> torch.Tensor:
        """The phasic burst or dip for a reward prediction error ``rpe`` (progress less what was
        expected), in [-1, 1], one per row (``[rows]``, float32): ``tanh(rpe / (2 x
        rpe_scale))``. The scale learns, only while training, how large an error is for this
        being."""
        device = torch.device(device) if device is not None else self.rpe_scale.device
        with torch.autocast(device_type=device.type, enabled=False):
            if self.training:
                self.rpe_scale.mul_(0.99).add_(0.01 * abs(float(rpe))).clamp_(min=1e-4)
            scale = self.rpe_scale.to(device, torch.float32)
            return torch.full((int(rows),), float(rpe), device=device, dtype=torch.float32).div(2.0 * scale).tanh()

    def level(self, felt: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Dopamine at the start of a moment, ``[B]`` in [-1, 1]: the last moment's error
        (progress less expected, the felt ``progress_error`` negated) on this being's scale.
        None without a felt state."""
        error = _channel(felt, "progress_error")
        if error is None:
            return None
        return (-error / (2.0 * self.rpe_scale.to(error.device, torch.float32))).tanh()

    def teach(self, outcome: torch.Tensor, expected: torch.Tensor) -> torch.Tensor:
        """Dopamine as the teaching signal: the reward prediction error, what came (``outcome``:
        a return, or the step's learning progress) less what the striatum expected
        (``expected``), with no gradient: the third factor of a three-factor rule, which gates
        how much the striatum's values and its choosing are changed by what happened (Schultz,
        Dayan & Montague 1997; Reynolds, Hyland & Wickens 2001; Frémaux & Gerstner 2016). What
        the striatum learns from is this region's output, so a lesion of the VTA leaves it a
        constant and value stops being learned. One error per moment, flat (``[N]``), whatever
        the shape it was asked in: the caller shapes it back."""
        return (outcome.detach().float() - expected.detach().float()).reshape(-1)

    def invigorate(self, dopamine: Optional[torch.Tensor], dtype: torch.dtype) -> Optional[torch.Tensor]:
        """Dopamine's gain on the striatum's input, ``[B, memory_dim]``: ``1 + vigor x dopamine``
        per feature (the identity at first); None without dopamine."""
        if dopamine is None:
            return None
        return 1.0 + self.vigor.to(dtype) * dopamine.to(dtype).unsqueeze(-1)


class LocusCoeruleus(Float32Scales, nn.Module):
    """Noradrenaline: surprise against its baseline, the exploration temperature, and adaptive
    gain on the workspace's streams."""

    SCALES = ("surprise_mean", "surprise_var")

    def __init__(self, temperature: nn.Module, streams: Sequence[str]):
        """``temperature``: the head that turns the felt state into exploration temperature
        (``Linear(felt, 1)`` and a softplus) — moved here from the affect core, with its
        weights. ``streams``: the workspace's streams, one gain each."""
        super().__init__()
        self.temperature = temperature
        self.streams = tuple(streams)
        self.register_buffer("surprise_mean", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("surprise_var", torch.tensor(1.0, dtype=torch.float32))
        self.gain = nn.Parameter(torch.zeros(len(self.streams)))

    @torch.no_grad()
    def phasic(self, surprise: torch.Tensor) -> torch.Tensor:
        """The phasic response to ``surprise`` ``[B]``: ``sigmoid`` of its z-score against the
        running baseline, float32 in [0, 1]. The baseline learns only while training."""
        surprise = surprise.detach().float()
        with torch.autocast(device_type=surprise.device.type, enabled=False):
            if self.training:
                level = float(surprise.mean())
                delta = level - float(self.surprise_mean)
                self.surprise_mean.add_(0.01 * delta)
                self.surprise_var.mul_(0.99).add_(0.01 * delta * delta).clamp_(min=1e-6)
            mean = self.surprise_mean.to(surprise.device, torch.float32)
            var = self.surprise_var.to(surprise.device, torch.float32)
            return torch.sigmoid((surprise - mean) / var.sqrt())

    def level(self, felt: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Noradrenaline at the start of a moment, ``[B]`` in [-1, 1]: the felt surprise of the
        last moment (0.5 is ordinary for this being), centred. None without a felt state."""
        surprise = _channel(felt, "surprise")
        return None if surprise is None else (2.0 * surprise - 1.0).clamp(-1.0, 1.0)

    def explore(self, felt: torch.Tensor) -> torch.Tensor:
        """The policy's exploration temperature from the felt state (the affect's trunk with its
        valence and arousal), centred on 1.0: neutral affect leaves choosing as it was."""
        return 1.0 + self.temperature(felt).squeeze(-1) - 0.6931472

    def stream_gains(self, noradrenaline: Optional[torch.Tensor], dtype: torch.dtype) -> Optional[torch.Tensor]:
        """Noradrenaline's gain on each of the workspace's streams (``streams``, in their order),
        ``[B, len(streams)]``: ``1 + gain x NE`` (the identity at first); None without it. The
        workspace multiplies each stream's tokens by theirs (``Brain.encode``)."""
        if noradrenaline is None:
            return None
        return 1.0 + self.gain.to(dtype) * noradrenaline.to(dtype).unsqueeze(-1)


class BasalForebrain(nn.Module):
    """Acetylcholine: expected uncertainty, as the precision of what the thalamus relays."""

    #: What its gain acts on at the relay: vision's slots, hearing's frames, the relayed
    #: interoceptive token (``Thalamus.RELAYED``).
    def __init__(self, relayed: Sequence[str]):
        super().__init__()
        self.relayed = tuple(relayed)
        self.gain = nn.Parameter(torch.zeros(len(self.relayed)))

    def level(self, felt: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Acetylcholine at the start of a moment, ``[B]`` in [-1, 1]: how unsure it knew itself
        to be (1 - its felt confidence, centred). None without a felt state."""
        confidence = _channel(felt, "confidence")
        return None if confidence is None else (1.0 - 2.0 * confidence).clamp(-1.0, 1.0)

    def precision(self, acetylcholine: Optional[torch.Tensor], dtype: torch.dtype) -> Optional[torch.Tensor]:
        """``[B, len(relayed)]``: each relayed stream's gain ``1 + gain x ACh``; None without ACh."""
        if acetylcholine is None:
            return None
        return 1.0 + self.gain.to(dtype) * acetylcholine.to(dtype).unsqueeze(-1)
