"""Gradient-checkpointing transformer encoder.

A drop-in replacement for ``nn.TransformerEncoder`` that recomputes each layer during
the backward pass instead of storing its activations. This trades ~30% extra compute
for a large cut in activation memory, which is what lets the brain grow much wider and
deeper on a fixed-VRAM GPU.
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
