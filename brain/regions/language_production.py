"""Broca's area: language production.

An autoregressive byte decoder that turns the being's current cognitive state into
text, one token at a time. The cognitive state is injected as a prefix token, then a
causal transformer predicts each following byte — so speech is grounded in what the
being currently perceives and remembers, rather than free-floating.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ..config import Config
from ..data.tokenizer import ByteTokenizer
from ._encoder import build_transformer_encoder


class LanguageProductionCortex(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        dim = cfg.model_dim
        self.max_tokens = cfg.text_tokens
        self.embedding = nn.Embedding(
            ByteTokenizer.VOCAB_SIZE, dim, padding_idx=ByteTokenizer.PAD
        )
        self.state_proj = nn.Linear(dim, dim)
        self.position = nn.Parameter(torch.randn(1, cfg.text_tokens + 1, dim) * 0.02)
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
            layer, cfg.language_production_layers, cfg
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, ByteTokenizer.VOCAB_SIZE)

    def forward(self, state: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Return logits [B, L+1, vocab]; position i predicts token i (prefix predicts token 0)."""
        prefix = self.state_proj(state).unsqueeze(1)
        if tokens.numel():
            sequence = torch.cat([prefix, self.embedding(tokens)], dim=1)
        else:
            sequence = prefix
        length = sequence.shape[1]
        sequence = sequence + self.position[:, :length]
        mask = torch.triu(
            torch.full((length, length), float("-inf"), device=sequence.device), diagonal=1
        )
        encoded = self.transformer(sequence, mask=mask)
        return self.head(self.norm(encoded))

    @torch.no_grad()
    def generate(self, state: torch.Tensor, max_len: int = 64, greedy: bool = True) -> torch.Tensor:
        batch = state.shape[0]
        tokens = torch.zeros(batch, 0, dtype=torch.long, device=state.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=state.device)
        for _ in range(min(max_len, self.max_tokens)):
            next_logits = self.forward(state, tokens)[:, -1]
            if greedy:
                nxt = next_logits.argmax(dim=-1)
            else:
                nxt = torch.distributions.Categorical(logits=next_logits).sample()
            nxt = torch.where(finished, torch.zeros_like(nxt), nxt)
            tokens = torch.cat([tokens, nxt.unsqueeze(1)], dim=1)
            finished |= nxt.eq(ByteTokenizer.PAD)
            if bool(finished.all()):
                break
        return tokens
