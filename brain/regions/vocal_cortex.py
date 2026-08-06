"""Vocal cortex: speaking.

Replaces the motor cortex. Anatomically this is the same repurpose the brief implies —
the motor cortex is what drives the larynx — and it keeps the symmetry that matters:
the vocal cortex predicts exactly the representation the auditory cortex perceives, so
hearing and speaking share one spectrogram and can be trained against each other.

Two modes, matching the developmental arc:

* **Babble** — reconstruct heard mel with no text conditioning. This is what the voice
  is before it has words, and it is genuinely what comes out of the vocoder early on.
* **Speech** — mel conditioned on text and the current cognitive state, which is the
  inverse of the CTC head and closes the read-aloud cycle.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..config import Config
from ..data.tokenizer import ByteTokenizer
from ._encoder import build_transformer_encoder, sinusoidal_position


class VocalCortex(nn.Module):
    """(state, text) -> log-mel frames, at the same resolution the ear hears."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        dim = cfg.model_dim

        self.embedding = nn.Embedding(
            ByteTokenizer.VOCAB_SIZE, dim, padding_idx=ByteTokenizer.PAD
        )
        nn.init.normal_(self.embedding.weight, std=0.02)
        with torch.no_grad():
            self.embedding.weight[ByteTokenizer.PAD].zero_()
        self.state_proj = nn.Linear(dim, dim)
        # Learned queries, one per output frame group, cross-attending to what is to
        # be said. Non-autoregressive: mel frames are emitted in parallel, so speaking
        # does not cost one forward pass per 12.5 ms of audio.
        self.frame_queries = nn.Parameter(torch.randn(1, cfg.mel_frames, dim) * 0.02)

        layer = nn.TransformerDecoderLayer(
            d_model=dim,
            nhead=cfg.transformer_heads,
            dim_feedforward=4 * dim,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=cfg.vocal_layers)
        self.norm = nn.LayerNorm(dim)
        self.to_mel = nn.Linear(dim, cfg.mel_bins)

        # Duration is the hard part of non-autoregressive synthesis: how long each byte
        # should sound. Predicted per token and supervised by the CTC alignment.
        self.duration_head = nn.Sequential(nn.Linear(dim, dim // 4), nn.GELU(), nn.Linear(dim // 4, 1))

        self.encoder = build_transformer_encoder(
            nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=cfg.transformer_heads,
                dim_feedforward=4 * dim,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            ),
            max(cfg.vocal_layers // 2, 1),
            cfg,
        )

    def _context(
        self, state: torch.Tensor, tokens: Optional[torch.Tensor]
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Encode what is to be said: the cognitive state, optionally plus text."""
        prefix = self.state_proj(state).unsqueeze(1)
        if tokens is None or tokens.numel() == 0:
            return prefix, None

        embedded = self.embedding(tokens)
        sequence = torch.cat([prefix, embedded], dim=1)
        sequence = sequence + sinusoidal_position(
            sequence.shape[1], sequence.shape[-1], sequence.device, sequence.dtype
        )
        padding = torch.cat(
            [
                torch.zeros(tokens.shape[0], 1, dtype=torch.bool, device=tokens.device),
                tokens.eq(ByteTokenizer.PAD),
            ],
            dim=1,
        )
        return self.encoder(sequence, src_key_padding_mask=padding), padding

    def forward(
        self,
        state: torch.Tensor,
        tokens: Optional[torch.Tensor] = None,
        frames: Optional[int] = None,
    ) -> torch.Tensor:
        """Return log-mel ``[B, frames, mel_bins]`` in the front end's normalized units."""
        context, padding = self._context(state, tokens)
        count = frames or self.cfg.mel_frames

        queries = self.frame_queries[:, :count].expand(state.shape[0], -1, -1).to(state.dtype)
        if count > self.frame_queries.shape[1]:
            extra = sinusoidal_position(count, state.shape[-1], state.device, state.dtype)
            queries = extra.expand(state.shape[0], -1, -1)

        decoded = self.decoder(queries, context, memory_key_padding_mask=padding)
        return self.to_mel(self.norm(decoded))

    def durations(self, state: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        """Predicted frames per text token, ``[B, L]`` — non-negative by construction."""
        context, _ = self._context(state, tokens)
        return torch.nn.functional.softplus(self.duration_head(context[:, 1:]).squeeze(-1))
