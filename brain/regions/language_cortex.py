"""Language cortex (Wernicke's area): comprehension.

Learns what language means from raw bytes and grounded experience — no pretrained
embeddings, no vocabulary handed down.

The important change from the earlier version is what leaves this module. It used to
mean-pool every byte into a single vector, which made word-to-object grounding
impossible in principle: there is no "the word *fox*" in an average over a sentence.
Now the encoded token sequence goes to the workspace and the association cortex, and
the pooled vector is kept only for whole-utterance comparisons.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ..config import Config
from ..data.tokenizer import ByteTokenizer
from ._encoder import build_transformer_encoder, sinusoidal_position


class LanguageCortex(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        dim = cfg.model_dim
        self.embedding = nn.Embedding(
            ByteTokenizer.VOCAB_SIZE, dim, padding_idx=ByteTokenizer.PAD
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
        self.transformer = build_transformer_encoder(layer, cfg.text_encoder_layers, cfg)
        self.norm = nn.LayerNorm(dim)
        # nn.Embedding defaults to N(0,1); at this width that swamps the positional
        # signal and starts training far from a sensible scale.
        nn.init.normal_(self.embedding.weight, std=0.02)
        with torch.no_grad():
            self.embedding.weight[ByteTokenizer.PAD].zero_()

    def forward(self, tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        """``tokens`` [B, L] -> encoded sequence, pooled vector, and padding mask."""
        padding_mask = tokens.eq(ByteTokenizer.PAD)
        # A fully padded row makes attention produce NaN. Keep one live column and
        # zero the result afterwards, so silent samples cost nothing downstream.
        empty = padding_mask.all(dim=1)
        safe_tokens = tokens.clone()
        safe_mask = padding_mask.clone()
        safe_tokens[empty, 0] = 1
        safe_mask[empty, 0] = False

        encoded = self.embedding(safe_tokens)
        encoded = encoded + sinusoidal_position(
            encoded.shape[1], encoded.shape[-1], encoded.device, encoded.dtype
        )
        encoded = self.norm(self.transformer(encoded, src_key_padding_mask=safe_mask))
        encoded = encoded.masked_fill(empty[:, None, None], 0.0)

        valid = (~safe_mask).unsqueeze(-1).to(encoded.dtype)
        pooled = (encoded * valid).sum(1) / valid.sum(1).clamp_min(1.0)
        return {
            "tokens": encoded,
            "latent": pooled.masked_fill(empty.unsqueeze(-1), 0.0),
            "padding_mask": safe_mask,
            "empty": empty,
        }
