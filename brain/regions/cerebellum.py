"""Cerebellum: internal forward / predictive models.

Predicts future workspace states (passively and conditioned on a chosen action) and
the short-horizon dynamics of object slots.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import Config


class Cerebellum(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        dim = cfg.model_dim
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
        self.slot_dynamics = nn.Sequential(
            nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim)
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

    def predict_slots(self, slots: torch.Tensor) -> torch.Tensor:
        return self.slot_dynamics(slots)
