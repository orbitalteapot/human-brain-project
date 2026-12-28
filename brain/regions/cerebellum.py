"""Cerebellum: internal forward models.

Predicts what is about to happen — the next workspace state, and the short-horizon
dynamics of object slots. Two things elsewhere in the brain are built directly on that
prediction error: curiosity, which rewards the rate at which it falls, and event
segmentation, which closes an episode when it spikes, and arousal rises with it (the locus
coeruleus's burst).

The next moment is predicted where it is lived: as a correction, read from the memory, on a slow
trace of the moment as perceived in this place (``place``: a running mean of the moments perceived
here, an exponential trace once it has seen enough of them, beginning from the usual moment;
docs/training.md, round six: the world model). A forward model that read the memory alone, fitted
to the six rooms it lived in, predicted their mean in a room it had not lived in.

The slot predictor looks several windows ahead rather than one. Slot identity is carried
across frames, so consecutive slots are nearly identical by construction; a one-step
objective is satisfied by the identity function and then supplies a gradient that pushes
slots to ignore motion altogether. A horizon forces it to model change.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from typing import Optional, Tuple

from .. import modalities
from ..config import Config, born_width
from .neuromodulators import Float32Scales

#: The least rate at which the trace of the place follows the moment, per moment: a running mean of
#: the moments perceived here until it has seen ``1 / PLACE_RATE`` of them, an exponential trace after
#: (a tenth: about the last ten moments of this place).
PLACE_RATE = 0.1
#: How many moments the usual moment counts for when a place is new (``Cerebellum.place``).
PLACE_PRIOR = 1.0
#: The least rate of the usual moment's running mean, per update (a running mean of every update
#: until there have been a hundred).
USUAL_RATE = 0.01


class Cerebellum(Float32Scales, nn.Module):
    """Forward models: the next workspace state from the memory state, and the object slots'
    dynamics a few windows ahead. Its prediction error is what curiosity and event segmentation
    are built on."""

    #: The place's buffers are float32 in a brain of any precision (``Float32Scales``; made so, so
    #: a brain built under a float64 default has them float32 too): the usual moment is a running
    #: mean at rate down to ``USUAL_RATE``, whose steps bf16 rounds away, and its count stops at 256
    #: in bf16 (256 + 1 rounds back to 256), so the rate would stall at 1/256.
    SCALES = ("place_gain", "usual", "usual_seen")

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        dim = cfg.model_dim
        self.horizon = cfg.slot_prediction_horizon

        # Depth before the prediction (``cfg.cerebellum_layers``): residual blocks over
        # the memory state. Zero blocks is the original two-layer predictor, so a brain
        # built before this keeps every tensor; with borrowed senses the preset spends
        # some of what the senses freed on a deeper forward model.
        hidden = cfg.memory_dim * max(int(getattr(cfg, "cerebellum_expansion", 4)), 1)
        self.forward_model = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(cfg.memory_dim), nn.Linear(cfg.memory_dim, hidden),
                          nn.GELU(), nn.Linear(hidden, cfg.memory_dim))
            for _ in range(int(getattr(cfg, "cerebellum_layers", 0)))
        )
        for block in self.forward_model:
            # Each block starts as the identity, so depth cannot destabilise the
            # predictor it is added in front of.
            nn.init.zeros_(block[-1].weight)
            nn.init.zeros_(block[-1].bias)
        self.passive_world_model = nn.Sequential(
            nn.Linear(cfg.memory_dim, cfg.memory_dim),
            nn.GELU(),
            nn.Linear(cfg.memory_dim, dim),
        )
        # One head per step of the horizon: predicting two windows ahead is a genuinely
        # different function from predicting one, and sharing weights blurs them.
        # Objects to predict exist only with sight (``brain/modalities.py``).
        self.slot_dynamics = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
            for _ in range(self.horizon if modalities.sees(cfg) else 0)
        )
        # Contrastive predictive coding's critic (van den Oord, Li & Vinyals 2018: the ``W_k``
        # of its score): the prediction mapped into the space the next moment is told apart in
        # (``LifespanTrainer._world_contrast``). Its gradient reaches what the forward model read,
        # through the forward model with its weights held, and not those weights: reaching them
        # (three times the world term's on its head in round four's brain) it spread the
        # predictions too far (docs/training.md, round five). Used in training only; drawn from a
        # generator of its own, so every other weight is as it was.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed((torch.initial_seed() + 0xC9C) % 2**63)
            from ..nn import projection_head

            self.contrast = projection_head(dim)
        # The place (docs/training.md, round six): the trace of the moment as perceived here is what
        # the prediction stands on (``place_gain``: one in a new brain, zero in a life that gains it,
        # which predicts what it did). Not learnt: fitted, it leant past the trace (1.1 at 900
        # rounds) to keep up with how the moments drift while it trains, which no room it lives in
        # does, and missed every room on the bench by as much (docs/training.md, round six).
        self.register_buffer("place_gain", torch.ones((), dtype=torch.float32))
        # The usual moment of the places it has lived in (a new place's trace begins from it), and
        # how many updates it has had: learnt in training (``observe``), kept with the brain.
        self.register_buffer("usual", torch.zeros(dim, dtype=torch.float32))
        self.register_buffer("usual_seen", torch.zeros((), dtype=torch.float32))

    #: How strongly the correction on the trace of the place shrinks toward nothing, per unit of the
    #: learning rate, on top of the optimizer's own decay (``LifespanTrainer._shrink_correction``):
    #: fitted without it to the rooms it lived in, the correction moved the prediction away from
    #: the trace of a room it had not; at ten it left the memory nothing to learn from the world
    #: model, and a hungry body no longer learnt to walk to food, nor at three under one of the
    #: test suite's interpreters (docs/training.md, round six).
    DECAY = 1.0

    def correction_parameters(self) -> list:
        """What ``DECAY`` shrinks: the forward model's residual blocks and its head, weights and
        biases (the correction on the trace of the place)."""
        return [p for module in (self.forward_model, self.passive_world_model) for p in module.parameters()]

    def _deliberate(self, memory: torch.Tensor) -> torch.Tensor:
        for block in self.forward_model:
            memory = memory + block(memory)
        return memory

    def place(self, trace: Optional[torch.Tensor], seen: Optional[torch.Tensor],
              perceived: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """The trace of the moment as perceived in this place, ``perceived`` ``(batch, model_dim)``
        taken in: ``(trace, seen)``, with how many moments it has seen here (``(batch, 1)``). A new
        place (``trace`` None, or not this batch's) begins from the usual moment, counted as
        ``PLACE_PRIOR`` moments; each moment moves it by ``1 / seen``, never less than
        ``PLACE_RATE``. No gradient: it is what was perceived, not how."""
        perceived = perceived.detach().float()
        rows = perceived.shape[0]
        if trace is None or seen is None or trace.shape != perceived.shape or seen.shape[0] != rows:
            trace = self.usual.float().unsqueeze(0).expand(rows, -1)
            seen = torch.full((rows, 1), PLACE_PRIOR, device=perceived.device)
        trace, seen = trace.detach().float().to(perceived.device), seen.detach().float().to(perceived.device)
        seen = seen.reshape(rows, 1) + 1.0
        rate = (1.0 / seen).clamp_min(PLACE_RATE)
        return trace + rate * (perceived - trace), seen.clamp_max(1.0 / PLACE_RATE)

    def reads(self, memory: torch.Tensor, trace: torch.Tensor) -> torch.Tensor:
        """Everything the forward model reads as one row, ``(batch, memory_dim + model_dim)``: the
        memory (with its graph) and the trace of the place (without). For a caller that keeps what
        it read (the day's learning, training's contrast); ``predict_next_passive`` takes it as its
        ``memory``."""
        return torch.cat([memory, trace.detach().to(memory.dtype)], dim=-1)

    def predict_next_passive(self, memory: torch.Tensor, place: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The predicted next workspace state ``(batch, model_dim)``: the trace of the place
        (``place``, times ``place_gain``) and the memory ``(batch, memory_dim)`` through the
        residual forward-model blocks and the world-model head, a correction on it. ``memory`` may
        be both as one row (``reads``); without a place, it is read as in a place it knows nothing
        of: the usual moment."""
        width = int(self.cfg.memory_dim)
        if place is None and memory.shape[-1] == width + int(self.cfg.model_dim):
            memory, place = memory[..., :width], memory[..., width:]
        predicted = self.passive_world_model(self._deliberate(memory))
        anchor = self.usual if place is None else place.detach()
        return predicted + self.place_gain.to(predicted.dtype) * anchor.to(predicted.dtype)

    def predict_slots(self, slots: torch.Tensor, steps: int = 1) -> torch.Tensor:
        """Predict slot state ``steps`` windows ahead (1-indexed)."""
        if not self.slot_dynamics:
            raise ValueError("this brain was made without sight: there are no slots to predict")
        if not 1 <= steps <= self.horizon:
            raise ValueError(f"steps must be in 1..{self.horizon}")
        return self.slot_dynamics[steps - 1](slots)

    def predictor_parameters(self) -> list:
        """The predictor of the next moment — the residual blocks and the world-model head, its
        correction on the trace of the place — and nothing else: the group a small step by day
        trains from its prediction error (``Brain.day_learning_groups``). The slot dynamics and a
        body's efference model are not in it."""
        return [p for module in (self.forward_model, self.passive_world_model)
                for p in module.parameters()]

    @torch.no_grad()
    def observe(self, perceived: torch.Tensor) -> None:
        """Moments it lived (``perceived`` ``(n, model_dim)``, a lived stretch's in training; a brain
        without a body, everything it perceives) into the usual moment a new place's trace begins
        from: a running mean of every update until ``1 / USUAL_RATE`` of them, exponential after. A
        film is not a place it lives in."""
        perceived = perceived.detach().float().reshape(-1, self.usual.shape[0])
        if perceived.shape[0]:
            self.usual_seen += 1
            rate = max(1.0 / float(self.usual_seen), USUAL_RATE)
            self.usual.lerp_(perceived.mean(0).to(self.usual), rate)

    def surprise(self, predicted: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
        """Per-sample prediction error — the signal curiosity and segmentation read."""
        # Over the width it was born at (a brain grown wider computes what it did: growth/width.py).
        return (predicted.float() - actual.float()).pow(2).sum(dim=-1) / born_width(self.cfg)
