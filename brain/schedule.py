"""Learning-rate schedule: linear warmup into cosine decay.

Deep pre-LN transformers at small batch sizes are unstable for the first few thousand
steps — the attention logits have not settled and a full-size update early on can put
the model somewhere it never recovers from. Warmup costs nothing and removes the
failure mode; cosine decay afterwards is the standard finish.
"""

from __future__ import annotations

import math

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def warmup_cosine(
    optimizer: Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_ratio: float = 0.05,
) -> LambdaLR:
    """Ramp to full LR over ``warmup_steps``, then decay to ``min_ratio`` of it."""
    warmup_steps = max(int(warmup_steps), 0)
    total_steps = max(int(total_steps), warmup_steps + 1)

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return min_ratio + (1.0 - min_ratio) * cosine

    return LambdaLR(optimizer, factor)
