"""Language cortex (Wernicke's and Broca's areas).

Learns language semantics locally from ASR bytes and grounded experience.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import Config
from ..data.tokenizer import ByteTokenizer
from ._encoder import build_transformer_encoder


class LanguageCortex(nn.Module):
    """Learns language semantics locally from ASR bytes and grounded experience."""

    def __init__(self, cfg: Config):
        super().__init__()
        dim = cfg.model_dim
        self.embedding = nn.Embedding(
            ByteTokenizer.VOCAB_SIZE, dim, padding_idx=ByteTokenizer.PAD
        )
        self.position = nn.Parameter(torch.randn(1, cfg.text_tokens, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=cfg.transformer_heads,
            dim_feedforward=4 * dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = build_transformer_encoder(
            layer, cfg.text_encoder_layers, cfg
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        padding_mask = tokens.eq(ByteTokenizer.PAD)
        empty = padding_mask.all(dim=1)
        safe_tokens = tokens.clone()
        safe_mask = padding_mask.clone()
        safe_tokens[empty, 0] = 1
        safe_mask[empty, 0] = False
        encoded = self.embedding(safe_tokens) + self.position[:, : tokens.shape[1]]
        encoded = self.transformer(encoded, src_key_padding_mask=safe_mask)
        valid = (~safe_mask).unsqueeze(-1)
        pooled = (encoded * valid).sum(1) / valid.sum(1).clamp_min(1)
        return pooled.masked_fill(empty.unsqueeze(-1), 0.0)
