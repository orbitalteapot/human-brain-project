"""Introspection: a learned sense that something is off in its own processing.

The awareness battery (``brain/eval/awareness.py``) plants a perturbation into one
stream entering the workspace and asks whether a reader of the self-state alone can
tell. Untrained, it cannot: nothing in the interoceptive channels was ever asked to
register that a moment had been tampered with, and the measured baseline sits at
chance. This module is the smallest thing that could change that honestly.

**What it is.** A small head that reads the core's state *after* the moment — the
workspace's summary of it (its CLS readout) and the hippocampal memory that summary has
just been written into — and predicts whether one of the streams entering the workspace
was disturbed, and which. It never sees the streams themselves, and never the record of
what was planted: only what the core made of the moment.

Both, and standardised, because the first version — memory only, raw — was measured to
learn nothing but the base rate. In a tiny brain trained 800 steps that way, a linear
probe on *standardised* features told amplified moments from clean ones at AUROC 0.60
from memory and 1.00 from the workspace summary; a head trained offline on the same
moments reached 0.57 from memory and 0.87 from memory and workspace together when its
inputs were standardised, and stayed at chance (0.48–0.52) when they were not. The
recurrent memory is mostly history, and what a disturbance changes is a few directions
of small variance that raw features bury. So the head reads both, each feature scaled
by its own running mean and spread (``RunningStandardiser``) — running statistics, never
a batch's, so one row standardises as it would in a batch of a hundred. Its probability becomes the ``disturbance`` interoceptive channel, so the next
moment perceives it like any other part of how it is, and the battery reads it with
everything else.

**How it is trained** (``brain/training.py``, ``Config.introspection_rate``). On a
fraction of moments one stream is perturbed by a kind from
``Config.introspection_kinds`` — noise and amplification by default
(``brain/eval/perturbation.py``) — and the head is scored on every moment: binary
cross-entropy on perturbed-against-clean, plus cross-entropy on the stream for the
moments that were perturbed. The head reads the memory *with its graph*, so the loss
reaches the core: the workspace and the hippocampus are trained to represent that their
processing was disturbed, not only the head to decode it.

**Why one softmax.** The head's outputs are "nothing is off" and one logit per stream.
Detection is ``logsumexp(stream logits) - nothing logit``, and naming is a softmax over
the stream logits alone. A clean moment then trains every output — the stream logits
are pushed down through the log-sum-exp — so with ``introspection_rate = 0`` the head
is still trained, on clean moments as negatives, and no part of it is dead. (It learns
only that nothing is ever off, which is what such a life teaches.)

**What it is not.** Trained on noise and amplification, a head that fires on noise and
amplification is a trained detector. The test that counts holds out a kind it never
met: a real percept or memory from another moment (``foreign``), which has exactly the
statistics of a real one. Whether the sense generalises to that is measured, not
assumed — see ``docs/introspection.md`` for what it did.
"""

from __future__ import annotations

import contextlib
import math
from typing import Dict, Iterator, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class RunningStandardiser(nn.Module):
    """Each feature scaled by its own running mean and spread, learned while training.

    Always the running statistics, never the batch's: a conversation is one row, and a
    reading must not depend on what else is in the batch. A batch is scaled by what was
    known *before* it, then added to what is known — so no moment is standardised by
    itself, which with two rows maps every feature to plus or minus one and makes the
    reading hang on float noise (measured: a step on two machines then differed from
    the same step on one). Updated only in training (a conversation cannot recalibrate
    what ordinary looks like). It starts as the identity — mean 0, spread 1, worth
    ``PRIOR`` updates — and the data takes over at a cumulative rate until the rate
    reaches ``momentum``. Kept in float32 whatever dtype the brain is cast to, for the
    reason ``SelfSystem._apply`` gives: an average at rate 0.01 in bf16 stalls.
    """

    BUFFERS = ("mean", "square")
    #: The most a feature is scaled up beyond the features' typical spread. A feature
    #: that has barely varied so far (or was estimated from two rows) would otherwise be
    #: multiplied a thousandfold, and the head's loss would reach the core a thousand
    #: times louder than it is weighted — measured: it made a step on two machines
    #: differ from the same step on one by 0.4% in gradient norm, amplified float noise.
    GAIN = 10.0
    #: How many updates the starting guess (the identity) is worth.
    PRIOR = 10.0

    def __init__(self, width: int, momentum: float = 0.01):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("mean", torch.zeros(width, dtype=torch.float32))
        self.register_buffer("square", torch.ones(width, dtype=torch.float32))
        self.register_buffer("seen", torch.zeros((), dtype=torch.float32))
        # What the batches seen while ``held`` bring, taken in when it ends (None: not held).
        self._held: Optional[list] = None

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """``x`` ``(..., width)`` minus the running mean, over the running spread (never scaled up more
        than ``GAIN`` past the features' typical spread). In training the statistics then take in
        this batch, so the batch is scaled by what was known before it.

        ``mask`` ``x.shape[:-1]`` (true: counts): only those rows are taken into the statistics (the
        words of a sentence, not the padding after them); a batch with none of them leaves the
        statistics as they were. Without a branch on the data, so a pass on the meta device (the
        brain's map) runs the same code. None: every row counts."""
        scaled = self.scaled(x)
        if self.training:
            with torch.no_grad():
                flat = x.detach().float().reshape(-1, x.shape[-1])
                weight = None if mask is None else mask.detach().reshape(-1, 1).float()
                held = getattr(self, "_held", None)
                if held is not None:
                    held.append((flat, weight))
                else:
                    self._take(flat, weight)
        return scaled

    def scaled(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` ``(..., width)`` scaled as ``forward`` scales it, by the statistics as they are, which
        it leaves as they were (in training too): for a reader that only reads them."""
        variance = self.square - self.mean.pow(2)
        floor = variance.mean().clamp_min(1e-8) / self.GAIN ** 2
        variance = variance.clamp_min(float(floor)).clamp_min(1e-6)
        return (x - self.mean.to(x.dtype)) * variance.rsqrt().to(x.dtype)

    def _take(self, flat: torch.Tensor, weight: Optional[torch.Tensor]) -> None:
        """Take the rows ``flat`` ``[N, width]`` into the running statistics (``weight`` ``[N, 1]``,
        1 where a row counts; None: every row does), at the cumulative rate ``forward`` describes."""
        rate = max(self.momentum, 1.0 / (float(self.seen) + self.PRIOR))
        if weight is None:
            self.mean.lerp_(flat.mean(0).to(self.mean.device), rate)
            self.square.lerp_(flat.pow(2).mean(0).to(self.square.device), rate)
            self.seen.add_(1.0)
        else:
            count = weight.sum()
            # No row that counts: a rate of zero, the statistics as they were.
            rate = rate * count.clamp_max(1.0)
            total = count.clamp_min(1.0)
            self.mean.lerp_(((flat * weight).sum(0) / total).to(self.mean.device),
                            rate.to(self.mean.device))
            self.square.lerp_(((flat.pow(2) * weight).sum(0) / total).to(self.square.device),
                              rate.to(self.square.device))
            self.seen.add_(count.clamp_max(1.0).to(self.seen.device))

    @contextlib.contextmanager
    def held(self) -> Iterator[None]:
        """While held, every batch is scaled by the statistics as they were when it began, and what
        the batches bring is taken in once, together, when it ends: a step whose batch is encoded a
        micro-batch at a time (senses on other machines, ``LifespanTrainer._encode_split``) is then
        scaled, and adds to what is known, as the whole batch does on one machine. Without it the
        second micro-batch was scaled by statistics the first had already moved (measured: the
        default mode's read of the felt state then had another gradient on two machines than on
        one). Not reentrant."""
        self._held = []
        try:
            yield
        finally:
            held, self._held = self._held, None
            if held:
                flat = torch.cat([rows for rows, _ in held])
                weight = None
                if any(counts is not None for _, counts in held):
                    weight = torch.cat([torch.ones(rows.shape[0], 1, device=rows.device)
                                        if counts is None else counts for rows, counts in held])
                with torch.no_grad():
                    self._take(flat, weight)

    def _apply(self, fn, recurse: bool = True):
        before = {name: self._buffers[name] for name in self.BUFFERS + ("seen",)}
        super()._apply(fn, recurse)
        for name, original in before.items():
            moved = self._buffers[name]
            if original is not None and moved is not None and moved.dtype != torch.float32:
                self._buffers[name] = original.to(device=moved.device, dtype=torch.float32)
        return self

    def _load_from_state_dict(self, *args, **kwargs) -> None:
        super()._load_from_state_dict(*args, **kwargs)
        for name in self.BUFFERS + ("seen",):
            value = self._buffers.get(name)
            if value is not None and value.dtype != torch.float32:
                self._buffers[name] = value.float()


class Introspection(nn.Module):
    """The core's state after the moment to p(perturbed) and which stream.

    Small on purpose, for the reason metacognition's head is: its job is to read a
    signal the core holds, and a large head could learn the detection itself from
    incidental features, leaving the core with nothing to represent.
    """

    def __init__(self, memory_dim: int, workspace_dim: int = 0, streams: int = 4,
                 hidden: int = 128):
        super().__init__()
        self.streams = streams
        self.workspace_dim = workspace_dim
        self.standardise = RunningStandardiser(memory_dim + workspace_dim)
        self.head = nn.Sequential(
            nn.Linear(memory_dim + workspace_dim, hidden), nn.GELU(), nn.Linear(hidden, 1 + streams)
        )
        with torch.no_grad():
            # A new brain starts feeling nothing off: with the stream logits near zero,
            # p(perturbed) = sigmoid(log(streams) - bias) = sigmoid(-3) ~ 0.05.
            self.head[-1].bias[0] = math.log(streams) + 3.0

    def forward(self, memory: torch.Tensor,
                workspace: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """``memory`` ``[B, memory_dim]`` and ``workspace`` ``[B, workspace_dim]`` (the
        workspace's summary of this moment; zeros when a caller has none)."""
        if self.workspace_dim:
            if workspace is None:
                workspace = memory.new_zeros(memory.shape[0], self.workspace_dim)
            memory = torch.cat([memory, workspace.to(memory.dtype)], dim=-1)
        logits = self.head(self.standardise(memory))
        nothing, streams = logits[..., 0].float(), logits[..., 1:].float()
        detect = torch.logsumexp(streams, dim=-1) - nothing
        return {
            "logits": logits,
            "perturbed_logit": detect,
            "stream_logits": streams,
            "disturbance": torch.sigmoid(detect),
        }


def introspection_loss(out: Dict[str, torch.Tensor], perturbed: torch.Tensor,
                       stream: torch.Tensor) -> torch.Tensor:
    """BCE on perturbed-against-clean, every moment; CE on the stream, perturbed ones.

    ``perturbed`` ``[B]`` bool; ``stream`` ``[B]`` long, the index into the brain's
    streams (``brain.eval.perturbation.streams_of``; ignored where nothing was planted).
    """
    perturbed = perturbed.to(out["perturbed_logit"].device).bool()
    loss = F.binary_cross_entropy_with_logits(out["perturbed_logit"], perturbed.float())
    if bool(perturbed.any()):
        loss = loss + F.cross_entropy(out["stream_logits"][perturbed],
                                      stream.to(perturbed.device)[perturbed].long())
    return loss


def dropout_free_step(cfg, step: int) -> bool:
    """Whether training step ``step`` (the trainer's count before it) runs with every dropout
    off: a share ``cfg.introspection_dropout_free`` of steps, drawn from a generator of its own
    seeded by the step, so the draw takes nothing from the stream dropout and the senses' masks
    draw from, and a resumed run draws as the first run would have."""
    share = float(getattr(cfg, "introspection_dropout_free", 0.0) or 0.0)
    if share <= 0.0:
        return False
    if share >= 1.0:
        return True
    generator = torch.Generator().manual_seed((2_000_029 * (int(step) + 1) + 104_729) % 2**63)
    return bool(torch.rand(1, generator=generator)[0] < share)


@contextlib.contextmanager
def dropout_free(model: nn.Module) -> Iterator[None]:
    """Every dropout in ``model`` off while the block runs, then each put back as it was.

    For the introspective head to learn partly from passes like a conversation's
    (``Config.introspection_dropout_free``): a conversation runs in eval mode, with no
    dropout, and a head trained only under dropout reads a core it never meets there.
    Training mode is kept for everything else (the running standardiser still learns, the
    senses' masks still apply). Dropout is a ``torch.nn`` dropout module's ``p``, or a float
    ``dropout`` an attention block passes to its kernel (``nn.MultiheadAttention`` and this
    project's own)."""
    saved = []
    for module in model.modules():
        if isinstance(module, nn.modules.dropout._DropoutNd):
            saved.append((module, "p", module.p))
            module.p = 0.0
        elif isinstance(getattr(module, "dropout", None), float):
            saved.append((module, "dropout", module.dropout))
            module.dropout = 0.0
    try:
        yield
    finally:
        for module, name, value in saved:
            setattr(module, name, value)
