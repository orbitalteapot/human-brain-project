"""Building a cortical stack, modern or legacy.

``build_encoder`` is what the cortices call. It returns the current block —
RMSNorm, grouped-query attention, SwiGLU, rotary positions, from ``brain/nn.py`` —
or, when ``cfg.modern_blocks`` is off, the 2017 ``nn.TransformerEncoderLayer`` stack
the project was built on. The flag exists so a run already underway can finish on the
architecture it started with: the two have different parameter names and the modern
one is not a drop-in for an existing checkpoint.

``rotary`` is a separate decision from the block. The visual cortex encodes patch
position in **two** dimensions and must keep its additive sine/cosine grid; the
auditory and language cortices read genuinely one-dimensional, variable-length
sequences and want rotary instead. Callers read ``encoder.rotary`` to decide whether
to add positions themselves.

The legacy path also recomputes each layer in the backward pass rather than storing
its activations — ~30% more compute for a large cut in activation memory.
"""

from __future__ import annotations

import copy
import functools
import math
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


@functools.lru_cache(maxsize=32)
def _position_table(length: int, dim: int, device: torch.device, dtype: torch.dtype):
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    frequency = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float32)
        * (-math.log(10_000.0) / dim)
    )
    table = torch.zeros(length, dim, device=device, dtype=torch.float32)
    table[:, 0::2] = (position * frequency).sin()
    table[:, 1::2] = (position * frequency).cos()
    return table.to(dtype).unsqueeze(0)


def sinusoidal_position(
    length: int, dim: int, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Deterministic 1-D positions, ``[1, length, dim]``.

    Unlearned, so sequences longer than anything seen in training still get sensible
    positions — which matters for audio, where utterance length varies freely.
    """
    return _position_table(length, dim, device, dtype)


class CheckpointedTransformerEncoder(nn.Module):
    def __init__(self, encoder_layer: nn.Module, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])

    def forward(
        self,
        src: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        out = src
        for layer in self.layers:
            if self.training and out.requires_grad:
                out = checkpoint(
                    lambda inp, layer=layer: layer(
                        inp,
                        src_mask=mask,
                        src_key_padding_mask=src_key_padding_mask,
                        is_causal=is_causal,
                    ),
                    out,
                    use_reentrant=False,
                )
            else:
                out = layer(
                    out,
                    src_mask=mask,
                    src_key_padding_mask=src_key_padding_mask,
                    is_causal=is_causal,
                )
        return out


def build_transformer_encoder(encoder_layer: nn.Module, num_layers: int, cfg) -> nn.Module:
    if getattr(cfg, "gradient_checkpointing", False):
        return CheckpointedTransformerEncoder(encoder_layer, num_layers)
    return nn.TransformerEncoder(
        encoder_layer, num_layers=num_layers, enable_nested_tensor=False
    )


def build_encoder(
    cfg,
    num_layers: int,
    rotary: bool = True,
    heads: Optional[int] = None,
    dim: Optional[int] = None,
):
    """A cortical stack sized from ``cfg``.

    Carries ``.rotary`` so the caller knows whether to add its own positions.
    """
    dim = dim or cfg.model_dim
    heads = heads or cfg.transformer_heads

    if getattr(cfg, "modern_blocks", True):
        from ..nn import CorticalEncoder

        return CorticalEncoder(
            dim=dim,
            heads=heads,
            num_layers=num_layers,
            kv_heads=getattr(cfg, "kv_heads", None),
            dropout=cfg.dropout,
            rotary=rotary,
            rope_theta=getattr(cfg, "rope_theta", 10_000.0),
            gradient_checkpointing=getattr(cfg, "gradient_checkpointing", False),
        )

    layer = nn.TransformerEncoderLayer(
        d_model=dim,
        nhead=heads,
        dim_feedforward=4 * dim,
        dropout=cfg.dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    built = build_transformer_encoder(layer, num_layers, cfg)
    built.rotary = False      # the legacy stack has no positions of its own
    return built
