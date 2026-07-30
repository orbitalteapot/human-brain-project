"""Checkpoint loading that survives architecture changes.

As the brain grows (new regions, wider layers), old checkpoints stop matching the
current module exactly. ``load_compatible`` copies over every parameter whose name
and shape still match and reports the rest, so growing the brain never hard-crashes
and never silently loads mismatched weights.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn


def load_compatible(model: nn.Module, state_dict: Dict[str, torch.Tensor]) -> Tuple[int, List[str], List[str]]:
    """Load matching parameters only.

    Returns (loaded_count, skipped_from_checkpoint, missing_in_checkpoint).
    """
    target = model.state_dict()
    matched: Dict[str, torch.Tensor] = {}
    skipped: List[str] = []
    for name, tensor in state_dict.items():
        if name in target and target[name].shape == tensor.shape:
            matched[name] = tensor
        else:
            skipped.append(name)
    missing = [name for name in target if name not in matched]
    model.load_state_dict(matched, strict=False)
    return len(matched), skipped, missing
