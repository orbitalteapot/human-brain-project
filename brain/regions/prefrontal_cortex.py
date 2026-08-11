"""Prefrontal cortex: the global workspace.

The previous version received five vectors — one pooled summary per modality — and ran
eighteen transformer layers over them. Self-attention across five tokens is a mixer, not
a binder: by the time the workspace saw the world, every object had been averaged into
one visual vector and every word into one text vector, so there was nothing left to bind
a word *to*.

This version attends over real structure: individual object slots, audio frames, word
tokens, retrieved episodes, and the interoceptive channels, all as separate tokens with
modality embeddings. Binding a word to an object is now something attention can express,
which is the whole point of a workspace. Depth moves to where the evidence is instead.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from ..config import Config
from ._encoder import build_transformer_encoder, sinusoidal_position


class PerceiverPool(nn.Module):
    """Compress a long sequence to a fixed number of tokens by cross-attention.

    Audio arrives as ~40 frames and text as 256 bytes; neither should dominate the
    workspace by sheer count, and neither should be flattened to a single vector.
    Learned queries pick out what is worth carrying forward.
    """

    def __init__(self, dim: int, tokens: int, heads: int, dropout: float):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, tokens, dim) * 0.02)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(
        self, sequence: torch.Tensor, padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        queries = self.queries.expand(sequence.shape[0], -1, -1).to(sequence.dtype)
        pooled, _ = self.attention(
            queries, sequence, sequence, key_padding_mask=padding_mask, need_weights=False
        )
        return self.norm(pooled)


class PrefrontalCortex(nn.Module):
    """Integrates every stream into one cognitive state over a real token sequence."""

    # Order matters only for the modality embedding lookup.
    # "self" is the interoceptive stream: the brain's own measured state, attended
    # over on exactly the same footing as objects, sounds and words. Its absence is
    # what made self-directed attention impossible rather than merely untrained —
    # a workspace cannot attend to something that is not among its inputs.
    STREAMS = ("slots", "audio", "text", "memory", "self", "sensor", "brainstem", "cls")

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        dim = cfg.model_dim

        self.audio_pool = PerceiverPool(
            dim, cfg.workspace_audio_tokens, cfg.transformer_heads, cfg.dropout
        )
        self.text_pool = PerceiverPool(
            dim, cfg.workspace_text_tokens, cfg.transformer_heads, cfg.dropout
        )

        self.modality_embedding = nn.Parameter(
            torch.randn(len(self.STREAMS), dim) * 0.02
        )
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))

        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=cfg.transformer_heads,
            dim_feedforward=4 * dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.workspace = build_transformer_encoder(layer, cfg.transformer_layers, cfg)
        self.norm = nn.LayerNorm(dim)

    def _tagged(self, tokens: torch.Tensor, stream: str) -> torch.Tensor:
        index = self.STREAMS.index(stream)
        return tokens + self.modality_embedding[index].to(tokens.dtype)

    def forward(
        self,
        slots: torch.Tensor,
        audio_frames: torch.Tensor,
        text_tokens: torch.Tensor,
        sensor: torch.Tensor,
        brainstem: torch.Tensor,
        memory_tokens: Optional[torch.Tensor] = None,
        self_tokens: Optional[torch.Tensor] = None,
        audio_padding: Optional[torch.Tensor] = None,
        text_padding: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """``slots`` [B,K,D] · ``audio_frames`` [B,Ta,D] · ``text_tokens`` [B,Tt,D]."""
        batch = slots.shape[0]
        dtype = slots.dtype

        parts = [
            self._tagged(slots, "slots"),
            self._tagged(self.audio_pool(audio_frames, audio_padding), "audio"),
            self._tagged(self.text_pool(text_tokens, text_padding), "text"),
        ]
        if memory_tokens is not None and memory_tokens.shape[1] > 0:
            parts.append(self._tagged(memory_tokens, "memory"))
        if self_tokens is not None and self_tokens.shape[1] > 0:
            parts.append(self._tagged(self_tokens, "self"))
        parts.append(self._tagged(sensor.unsqueeze(1), "sensor"))
        parts.append(self._tagged(brainstem.unsqueeze(1), "brainstem"))
        parts.append(self._tagged(self.cls.expand(batch, -1, -1).to(dtype), "cls"))

        tokens = torch.cat(parts, dim=1)
        # Positions distinguish the slots and frames within a stream; the modality
        # embedding already separates the streams from each other.
        tokens = tokens + sinusoidal_position(
            tokens.shape[1], tokens.shape[-1], tokens.device, dtype
        )

        encoded = self.workspace(tokens)
        # The CLS token is the readout. Mean-pooling here would undo the whole point of
        # keeping the structure separate in the first place.
        return {"latent": self.norm(encoded[:, -1]), "tokens": encoded}
