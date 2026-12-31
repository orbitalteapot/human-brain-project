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
    ``surprise_mean``/``surprise_var``), the arousal the amygdala is anchored to, and its drive
    of that arousal (``arouse``). Broadcast: adaptive gain on the workspace's input streams
    (Aston-Jones & Cohen 2005; Servan-Schreiber, Printz & Cohen 1990) and the exploration
    temperature of choosing (``explore``: the head the affect core used to hold).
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
        before = {name: self._buffers.get(name) for name in self.SCALES}
        super()._apply(fn, recurse)
        for name, original in before.items():
            moved = self._buffers.get(name)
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

    @torch.no_grad()
    def plasticity(self, error: torch.Tensor) -> torch.Tensor:
        """Dopamine's say in what the day's fast traces write (``brain/plasticity_layers.importance``):
        the phasic reward prediction error (``phasic``, or the moment's ``level``), in [-1, 1], float32,
        no gradient. Its size is how much the moment matters for reward; its sign which way the
        connections it made are written: better than expected potentiates what was active together,
        worse depresses it (the third factor's sign, Reynolds, Hyland & Wickens 2001; Frémaux &
        Gerstner 2016)."""
        return error.detach().float().nan_to_num(0.0).clamp(-1.0, 1.0)

    def invigorate(self, dopamine: Optional[torch.Tensor], dtype: torch.dtype) -> Optional[torch.Tensor]:
        """Dopamine's gain on the striatum's input, ``[B, memory_dim]``: ``1 + vigor x dopamine``
        per feature (the identity at first); None without dopamine."""
        if dopamine is None:
            return None
        return 1.0 + self.vigor.to(dtype) * dopamine.to(dtype).unsqueeze(-1)


class LocusCoeruleus(Float32Scales, nn.Module):
    """Noradrenaline: surprise against its baseline, its drive of arousal, the exploration
    temperature, and adaptive gain on the workspace's streams."""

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
        # Adaptive gain where it survives the workspace's norm: on how much the workspace's own
        # integration of the moment moves its readout (``readout_gain``); zero, a gain of one.
        self.integration = nn.Parameter(torch.zeros(()))
        # Its phasic burst's drive of arousal (``arouse``): one in a new brain, so arousal rises
        # with the surprise from the start; zero in a life that gains it (``checkpoint.
        # QUIET_FOR_A_LIFE``), which then feels what it did. A constant: it draws nothing from
        # the generator, so every weight made after it is as it was.
        self.arousal = nn.Parameter(torch.ones(()))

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

    def arouse(self, phasic: torch.Tensor) -> torch.Tensor:
        """The phasic burst's drive of arousal, ``[B]`` float32: ``arousal x logit(phasic)``, the
        burst's z-score against the baseline, added to what the amygdala's appraisal makes of
        arousal before its sigmoid (``AffectCore``). The locus coeruleus is the arousal system
        (Aston-Jones & Cohen 2005; Sara 2009); the appraisal reads the memory beside the
        surprise, and a memory that changes with the moment carried the arousal it gave, so it
        did not rise at the unexpected (docs/training.md, round five). With this the appraisal
        shapes arousal around the burst, and a silenced locus coeruleus takes the burst away."""
        p = phasic.detach().float().clamp(1e-6, 1.0 - 1e-6)
        return self.arousal.float() * torch.log(p / (1.0 - p))

    def level(self, felt: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        """Noradrenaline at the start of a moment, ``[B]`` in [-1, 1]: the felt surprise of the
        last moment (0.5 is ordinary for this being), centred. None without a felt state."""
        surprise = _channel(felt, "surprise")
        return None if surprise is None else (2.0 * surprise - 1.0).clamp(-1.0, 1.0)

    def startled(self, level: Optional[torch.Tensor], startle: torch.Tensor) -> Optional[torch.Tensor]:
        """Noradrenaline's ``level`` ``[B]`` with a startle's burst on it (``startle`` ``[B]`` in [0, 1],
        the brainstem's: ``regions/instincts.py``): raised by twice it, within [-1, 1]. The startle
        circuit drives the locus coeruleus at once (Davis 1984; Aston-Jones & Cohen 2005), whatever the
        surprise felt a moment ago. None without a level."""
        if level is None:
            return None
        return (level + 2.0 * startle.to(level.device, level.dtype)).clamp(-1.0, 1.0)

    def explore(self, felt: torch.Tensor) -> torch.Tensor:
        """The policy's exploration temperature from the felt state (the affect's trunk with its
        valence and arousal), centred on 1.0: neutral affect leaves choosing as it was."""
        return 1.0 + self.temperature(felt).squeeze(-1) - 0.6931472

    def readout_gain(self, noradrenaline: Optional[torch.Tensor], dtype: torch.dtype) -> Optional[torch.Tensor]:
        """Noradrenaline's gain on the workspace's contribution to its readout, ``[B]``: ``1 +
        integration x NE`` (one at first; None without it). The readout is the CLS token as it
        entered plus what the workspace made of the moment, times this: adaptive gain on the
        integration itself (Aston-Jones & Cohen 2005; Servan-Schreiber, Printz & Cohen 1990), after
        the workspace's per-token norm, where a scale before it is normalised away."""
        if noradrenaline is None:
            return None
        return 1.0 + self.integration.to(dtype) * noradrenaline.to(dtype)

    def stream_gains(self, noradrenaline: Optional[torch.Tensor], dtype: torch.dtype) -> Optional[torch.Tensor]:
        """Noradrenaline's gain on each of the workspace's streams (``streams``, in their order),
        ``[B, len(streams)]``: ``1 + gain x NE`` (the identity at first); None without it. The
        workspace multiplies each stream's tokens by theirs (``Brain.encode``)."""
        if noradrenaline is None:
            return None
        return 1.0 + self.gain.to(dtype) * noradrenaline.to(dtype).unsqueeze(-1)


class BasalForebrain(Float32Scales, nn.Module):
    """Acetylcholine: expected uncertainty — how unsure it knew itself to be, and how unsteady
    what it sees is now — as the precision of the senses: at the relay, and in the workspace's
    readout."""

    SCALES = ("uncertainty_mean", "uncertainty_var")
    #: The workspace's streams of the senses whose weight in its readout it sets (``readout_mix``).
    SENSES = ("slots", "audio")

    #: What its gain acts on at the relay: vision's slots, hearing's frames, the relayed
    #: interoceptive token (``Thalamus.RELAYED``).
    def __init__(self, relayed: Sequence[str], sensing: bool = True, seeing: bool = True):
        super().__init__()
        self.relayed = tuple(relayed)
        self.gain = nn.Parameter(torch.zeros(len(self.relayed)))
        # The senses' weight in what the workspace reads out, under acetylcholine (zero at first:
        # the readout as it was), and the running baseline of how unsteady sight is. A brain with
        # neither sight nor hearing (``sensing`` False) has no sense to weigh, and one without
        # sight (``seeing`` False) nothing unsteady to see: none of either.
        if sensing:
            self.readout_mix = nn.Parameter(torch.zeros(len(self.SENSES)))
        else:
            self.register_parameter("readout_mix", None)
        self.seeing = seeing
        if seeing:
            self.register_buffer("uncertainty_mean", torch.tensor(0.0, dtype=torch.float32))
            self.register_buffer("uncertainty_var", torch.tensor(1.0, dtype=torch.float32))

    def uncertainty(self, seen: Optional[dict]) -> Optional[torch.Tensor]:
        """How unsteady what it sees is this moment, ``[B]`` float32: its slots' instability across
        the window's frames (noise, a blur, a moving scene make it high), against this being's own
        running baseline (``observe``), as a z-score. None without sight. It only reads the
        baseline: a step cut into micro-batches computes what it does whole."""
        instability = None if not seen else seen.get("slot_instability")
        if instability is None or not self.seeing:
            return None
        value = instability.detach().float().reshape(instability.shape[0], -1).mean(-1)
        mean = self.uncertainty_mean.to(value.device)
        return (value - mean) / self.uncertainty_var.to(value.device).sqrt()

    @torch.no_grad()
    def observe(self, instabilities: Sequence[Optional[torch.Tensor]]) -> None:
        """The running baseline of how unsteady sight is, moved toward a training step's moments
        (``instabilities``: each window's slot instability; ``LifespanTrainer`` calls it once a
        step, after the step, so every moment of the step was read against the same baseline)."""
        values = [v.detach().float().reshape(v.shape[0], -1).mean(-1) for v in instabilities if v is not None]
        if not values or not self.seeing:
            return
        level = float(torch.cat(values).mean())
        delta = level - float(self.uncertainty_mean)
        self.uncertainty_mean.add_(0.01 * delta)
        self.uncertainty_var.mul_(0.99).add_(0.01 * delta * delta).clamp_(min=1e-6)

    def level(self, felt: Optional[torch.Tensor], unsteady: Optional[torch.Tensor] = None
              ) -> Optional[torch.Tensor]:
        """Acetylcholine at the start of a moment, ``[B]`` in [-1, 1]: how unsure it knew itself
        to be (1 - its felt confidence, centred) and, with sight, how unsteady what it sees is
        (``uncertainty``'s z-score, squashed): expected uncertainty that varies with the stimulus
        (Yu & Dayan 2005). None without a felt state."""
        confidence = _channel(felt, "confidence")
        if confidence is None:
            return None
        level = 1.0 - 2.0 * confidence
        if unsteady is not None and unsteady.shape == level.shape:
            level = level + torch.tanh(unsteady.to(level.device))
        return level.clamp(-1.0, 1.0)

    def readout_precision(self, acetylcholine: Optional[torch.Tensor], dtype: torch.dtype
                          ) -> Optional[dict]:
        """``{stream: [B]}``: how much of each sense's tokens, as the workspace made them, joins its
        readout (``readout_mix x ACh``; zero at first): the precision of the senses relative to
        what the workspace integrated, after its norm (Feldman & Friston 2010 on attention as
        precision; Hasselmo 2006). None without acetylcholine, or without a sense to weigh."""
        if acetylcholine is None or self.readout_mix is None:
            return None
        return {name: self.readout_mix[index].to(dtype) * acetylcholine.to(dtype)
                for index, name in enumerate(self.SENSES)}

    @torch.no_grad()
    def plasticity(self, acetylcholine: torch.Tensor) -> torch.Tensor:
        """Acetylcholine's say in what the day's fast traces write (``brain/plasticity_layers.importance``):
        attention, ``(1 + ACh) / 2`` in [0, 1], float32, no gradient. High acetylcholine (unsure, attending
        to what arrives) is the encoding mode, in which what happens is written strongly; low is the
        retrieval mode, in which it is written less (Hasselmo 2006; Hasselmo & McGaughy 2004)."""
        return ((1.0 + acetylcholine.detach().float().nan_to_num(0.0).clamp(-1.0, 1.0)) / 2.0)

    def precision(self, acetylcholine: Optional[torch.Tensor], dtype: torch.dtype) -> Optional[torch.Tensor]:
        """``[B, len(relayed)]``: each relayed stream's gain ``1 + gain x ACh``; None without ACh."""
        if acetylcholine is None:
            return None
        return 1.0 + self.gain.to(dtype) * acetylcholine.to(dtype).unsqueeze(-1)
