"""Optimizer construction: parameter groups and a memory-efficient 8-bit backend.

Two things matter here beyond picking an implementation.

Weight decay is applied only to matrices. Decaying LayerNorm gains, biases, embeddings
and learned priors like the slot mean shrinks parameters that carry no capacity, and it
is actively harmful for modules the curriculum has gated off: their gradients are zero
but decay is not, so a year of simulated development would quietly erode the language
cortex before it is ever used.

The 8-bit backend quantizes *optimizer state* — two Adam moments at ~2 bytes/parameter
instead of 8. Weights and compute stay in fp32/bf16.
"""

from __future__ import annotations

from typing import Iterable, List, Tuple

import torch
import torch.nn as nn


def parameter_groups(model: nn.Module, weight_decay: float) -> List[dict]:
    """Split into decayed matrices and undecayed 1-D parameters."""
    decayed, spared = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        # Anything one-dimensional is a gain, bias, or learned prior — never a weight
        # matrix whose magnitude should be regularized.
        (spared if param.ndim <= 1 else decayed).append(param)
    return [
        {"params": decayed, "weight_decay": weight_decay},
        {"params": spared, "weight_decay": 0.0},
    ]


def build_optimizer(
    parameters: Iterable[torch.nn.Parameter] | List[dict],
    lr: float,
    weight_decay: float,
    prefer_8bit: bool = True,
) -> Tuple[torch.optim.Optimizer, str]:
    """Prefer 8-bit AdamW, falling back cleanly when no backend loads.

    Accepts either a plain parameter iterable or pre-built parameter groups; when
    given groups, each group's own ``weight_decay`` wins.
    """
    params = list(parameters)
    grouped = bool(params) and isinstance(params[0], dict)
    default_decay = 0.0 if grouped else weight_decay

    if prefer_8bit:
        try:
            import bitsandbytes as bnb

            return (
                bnb.optim.AdamW8bit(params, lr=lr, weight_decay=default_decay),
                "AdamW8bit (bitsandbytes)",
            )
        except Exception:  # not installed, or incompatible CUDA build
            pass
        try:
            from torchao.optim import AdamW8bit

            return (
                AdamW8bit(params, lr=lr, weight_decay=default_decay),
                "AdamW8bit (torchao)",
            )
        except Exception:
            pass
    return (
        torch.optim.AdamW(params, lr=lr, weight_decay=default_decay),
        "AdamW (fp32 state)",
    )
