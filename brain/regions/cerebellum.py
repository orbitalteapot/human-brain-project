"""Cerebellum: internal forward models.

Predicts what is about to happen — the next workspace state, and the short-horizon
dynamics of object slots. Two things elsewhere in the brain are built directly on that
prediction error: curiosity, which rewards the rate at which it falls, and event
segmentation, which closes an episode when it spikes, and arousal rises with it (the locus
coeruleus's burst).

The slot predictor looks several windows ahead rather than one. Slot identity is carried
across frames, so consecutive slots are nearly identical by construction; a one-step
objective is satisfied by the identity function and then supplies a gradient that pushes
slots to ignore motion altogether. A horizon forces it to model change.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .. import modalities
from ..config import Config, born_width


class Cerebellum(nn.Module):
    """Forward models: the next workspace state from the memory state, and the object slots'
    dynamics a few windows ahead. Its prediction error is what curiosity and event segmentation
    are built on."""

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

    def _deliberate(self, memory: torch.Tensor) -> torch.Tensor:
        for block in self.forward_model:
            memory = memory + block(memory)
        return memory

    def predict_next_passive(self, memory: torch.Tensor) -> torch.Tensor:
        """The predicted next workspace state ``(batch, model_dim)`` from ``memory`` ``(batch,
        memory_dim)``, through the residual forward-model blocks and the world-model head."""
        return self.passive_world_model(self._deliberate(memory))

    def predict_slots(self, slots: torch.Tensor, steps: int = 1) -> torch.Tensor:
        """Predict slot state ``steps`` windows ahead (1-indexed)."""
        if not self.slot_dynamics:
            raise ValueError("this brain was made without sight: there are no slots to predict")
        if not 1 <= steps <= self.horizon:
            raise ValueError(f"steps must be in 1..{self.horizon}")
        return self.slot_dynamics[steps - 1](slots)

    def predictor_parameters(self) -> list:
        """The predictor of the next moment — the residual blocks and the world-model head —
        and nothing else: the group a small step by day trains from its prediction error
        (``Brain.day_learning_groups``). The slot dynamics and a body's efference model are
        not in it."""
        return [p for module in (self.forward_model, self.passive_world_model)
                for p in module.parameters()]

    def surprise(self, predicted: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
        """Per-sample prediction error — the signal curiosity and segmentation read."""
        # Over the width it was born at (a brain grown wider computes what it did: growth/width.py).
        return (predicted.float() - actual.float()).pow(2).sum(dim=-1) / born_width(self.cfg)
