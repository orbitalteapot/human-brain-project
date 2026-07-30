"""Prefrontal cortex: the global workspace.

Integrates all modality latents (vision, audition, language, thalamic sensors,
brainstem state) into a single unified cognitive state via cross-modal attention.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from ..config import Config
from ._encoder import build_transformer_encoder


class PrefrontalCortex(nn.Module):
    NUM_STREAMS = 5

    def __init__(self, cfg: Config):
        super().__init__()
        dim = cfg.model_dim
        self.modality_embedding = nn.Parameter(
            torch.randn(1, self.NUM_STREAMS, dim) * 0.02
        )
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=cfg.transformer_heads,
            dim_feedforward=4 * dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.workspace = build_transformer_encoder(
            layer, cfg.transformer_layers, cfg
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, streams: Sequence[torch.Tensor]) -> torch.Tensor:
        tokens = torch.stack(list(streams), dim=1) + self.modality_embedding
        tokens = self.workspace(tokens)
        return self.norm(tokens.mean(dim=1))
