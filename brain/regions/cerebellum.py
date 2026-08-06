"""Cerebellum: internal forward models.

Predicts what is about to happen — the next workspace state, and the short-horizon
dynamics of object slots. Two things elsewhere in the brain are built directly on that
prediction error: curiosity, which rewards the rate at which it falls, and event
segmentation, which closes an episode when it spikes.

The slot predictor looks several windows ahead rather than one. Slot identity is carried
across frames, so consecutive slots are nearly identical by construction; a one-step
objective is satisfied by the identity function and then supplies a gradient that pushes
slots to ignore motion altogether. A horizon forces it to model change.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ..config import Config


class Cerebellum(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        dim = cfg.model_dim
        self.horizon = cfg.slot_prediction_horizon

        self.action_embedding = nn.Embedding(cfg.action_dim, 64)
        self.passive_world_model = nn.Sequential(
            nn.Linear(cfg.memory_dim, cfg.memory_dim),
            nn.GELU(),
            nn.Linear(cfg.memory_dim, dim),
        )
        self.action_conditioned_world_model = nn.Sequential(
            nn.Linear(cfg.memory_dim + 64, cfg.memory_dim),
            nn.GELU(),
            nn.Linear(cfg.memory_dim, dim),
        )
        # One head per step of the horizon: predicting two windows ahead is a genuinely
        # different function from predicting one, and sharing weights blurs them.
        self.slot_dynamics = nn.ModuleList(
            nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
            for _ in range(self.horizon)
        )

    def predict_next_passive(self, memory: torch.Tensor) -> torch.Tensor:
        return self.passive_world_model(memory)

    def predict_next_interactive(
        self, memory: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        action_latent = self.action_embedding(action)
        return self.action_conditioned_world_model(
            torch.cat([memory, action_latent], dim=-1)
        )

    def predict_slots(self, slots: torch.Tensor, steps: int = 1) -> torch.Tensor:
        """Predict slot state ``steps`` windows ahead (1-indexed)."""
        if not 1 <= steps <= self.horizon:
            raise ValueError(f"steps must be in 1..{self.horizon}")
        return self.slot_dynamics[steps - 1](slots)

    def surprise(self, predicted: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
        """Per-sample prediction error — the signal curiosity and segmentation read."""
        return (predicted.float() - actual.float()).pow(2).mean(dim=-1)

    def rollout(self, memory: torch.Tensor, steps: int) -> Dict[str, torch.Tensor]:
        """Imagine forward without acting. Used when choosing what to attend to."""
        states = []
        current = memory
        for _ in range(steps):
            predicted = self.passive_world_model(current)
            states.append(predicted)
            current = torch.cat(
                [predicted, current[..., predicted.shape[-1] :]], dim=-1
            ) if current.shape[-1] > predicted.shape[-1] else predicted
        return {"states": torch.stack(states, dim=1)}
