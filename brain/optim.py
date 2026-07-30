"""Optimizer selection with graceful 8-bit fallback.

Prefers a memory-efficient 8-bit AdamW (optimizer state stored in 8-bit, ~4x smaller),
which is what makes a much larger brain trainable on a fixed-VRAM GPU. Falls back
cleanly to torchao, then to standard fp32-state AdamW if no 8-bit backend is available
(or fails to load on this CUDA build).
"""

from __future__ import annotations

from typing import Iterable, Tuple

import torch


def build_optimizer(
    parameters: Iterable[torch.nn.Parameter],
    lr: float,
    weight_decay: float,
    prefer_8bit: bool = True,
) -> Tuple[torch.optim.Optimizer, str]:
    params = list(parameters)
    if prefer_8bit:
        try:
            import bitsandbytes as bnb

            return (
                bnb.optim.AdamW8bit(params, lr=lr, weight_decay=weight_decay),
                "AdamW8bit (bitsandbytes)",
            )
        except Exception:  # not installed, or incompatible CUDA build
            pass
        try:
            from torchao.optim import AdamW8bit

            return (
                AdamW8bit(params, lr=lr, weight_decay=weight_decay),
                "AdamW8bit (torchao)",
            )
        except Exception:
            pass
    return (
        torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay),
        "AdamW (fp32 state)",
    )
