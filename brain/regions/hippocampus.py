"""Hippocampus: recurrent episodic memory.

Binds the current workspace state into a persistent memory trace and supports recall
by reconstructing modality latents from that trace.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import Config


class Hippocampus(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        dim = cfg.model_dim
        self.memory_cell = nn.GRUCell(dim, cfg.memory_dim)
        self.memory_to_latent = nn.Linear(cfg.memory_dim, dim)

        # Recall heads: read stored modality content back out of the memory trace.
        self.reconstruct_video_latent = nn.Linear(cfg.memory_dim, dim)
        self.reconstruct_audio = nn.Linear(cfg.memory_dim, dim)
        self.reconstruct_text = nn.Linear(cfg.memory_dim, dim)

    def initial_memory(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.cfg.memory_dim, device=device)

    def forward(self, workspace_latent: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        return self.memory_cell(workspace_latent, memory)
