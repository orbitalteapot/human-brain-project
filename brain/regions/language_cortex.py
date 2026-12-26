"""Language cortex (Wernicke's area): comprehension.

Learns what language means from its tokens and grounded experience. Grown, it starts
from raw bytes (or a teacher's token ids) with no pretrained embeddings; with an
inherited language (``brain/regions/donor.py``) its stack is the donor's first layers.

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

from ..config import Config, born_width
from ..data.tokenizer import tokenizer_for
from ._encoder import build_encoder, sinusoidal_position


class LanguageCortex(nn.Module):
    """Reading: token ids become a sequence of encoded tokens for the workspace and the association
    cortex, and a pooled vector for whole-utterance comparisons. The stack is grown, or the donor's
    first layers when its language is inherited."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        dim = cfg.model_dim
        tokenizer = tokenizer_for(cfg)
        self.pad_id = tokenizer.pad_id
        self.embedding = nn.Embedding(
            tokenizer.vocab_size, dim, padding_idx=tokenizer.pad_id
        )
        # >>> donor: with inherited language (brain/regions/donor.py) reading is the
        # donor's first layers above the shared lexicon; otherwise it is grown.
        from . import donor

        self.transformer = (donor.stack_for(cfg, "reading")
                            or build_encoder(cfg, cfg.text_encoder_layers, rotary=True))
        # <<< donor
        self.norm = nn.LayerNorm(dim)
        # nn.Embedding defaults to N(0,1); at this width that swamps the positional
        # signal and starts training far from a sensible scale.
        nn.init.normal_(self.embedding.weight, std=0.02)
        with torch.no_grad():
            self.embedding.weight[tokenizer.pad_id].zero_()

    def forward(self, tokens: torch.Tensor) -> Dict[str, torch.Tensor]:
        """``tokens`` [B, L] -> encoded sequence, pooled vector, and padding mask."""
        padding_mask = tokens.eq(self.pad_id)
        # A fully padded row makes attention produce NaN. Keep one live column and
        # zero the result afterwards, so silent samples cost nothing downstream.
        empty = padding_mask.all(dim=1)
        safe_tokens = tokens.clone()
        safe_mask = padding_mask.clone()
        safe_tokens[empty, 0] = 1 if self.pad_id != 1 else 2
        safe_mask[empty, 0] = False

        encoded = self.embedding(safe_tokens)
        if not self.transformer.rotary:
            encoded = encoded + sinusoidal_position(
            encoded.shape[1], encoded.shape[-1], encoded.device, encoded.dtype,
            born=born_width(self.cfg))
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
