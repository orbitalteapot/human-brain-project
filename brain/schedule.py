"""Learning-rate schedule: linear warmup into cosine decay.

Deep pre-LN transformers at small batch sizes are unstable for the first few thousand
steps — the attention logits have not settled and a full-size update early on can put
the model somewhere it never recovers from. Warmup costs nothing and removes the
failure mode; cosine decay afterwards is the standard finish.

**A short run warms up early in it** (``warmup_for``). ``Config.warmup_steps`` (2,000) is a
long training run's: an infancy of two accelerated days of 200 steps ended at a fifth of the
full rate, and one of 20 steps at 1%, so it learned almost nothing (docs/local-test-report.md,
issue 22). Where a run's length is known — a life's infancy (``run_life.py``), an accelerated
run (``live_in_world.py --accelerated``) — the warm-up is a tenth of its steps, never longer
than the configured one. ``Config``'s own value is not changed: the lesion study and the
tests read it.
"""

from __future__ import annotations

import math
from typing import Sequence

from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

#: The share of a run's learning steps its learning rate warms up over, where the run's length
#: is known: at full rate after the first tenth.
SHORT_WARMUP_SHARE = 0.1


def warmup_for(steps: int, configured: int, share: float = SHORT_WARMUP_SHARE) -> int:
    """The warm-up for a run of ``steps`` learning steps: ``share`` of them (at least one step),
    never longer than ``configured`` (``Config.warmup_steps``). ``configured`` when the run's
    length is not known (``steps`` 0 or less)."""
    steps, configured = int(steps), max(int(configured), 0)
    if steps <= 0:
        return configured
    return max(1, min(configured, math.ceil(steps * float(share))))


def planned(cfg, steps: int, overrides: Sequence[str] = (), what: str = "", log=print):
    """``cfg`` with the warm-up ``warmup_for`` gives a run of ``steps`` learning steps (``what``: the
    run, in words for the log line: ``its infancy's 400``). A warm-up the owner chose is kept:
    ``--set warmup_steps=`` (``overrides``), or any value ``cfg`` already has other than
    ``Config``'s (a life's config sidecar keeps the one planned when it was born, or the owner's)."""
    import dataclasses

    from .config import Config

    default = {f.name: f.default for f in dataclasses.fields(Config)}["warmup_steps"]
    keys = {str(o).split("=", 1)[0].strip() for o in (overrides or ())}
    if "warmup_steps" in keys or int(cfg.warmup_steps) != int(default):
        return cfg
    chosen = warmup_for(steps, cfg.warmup_steps)
    if chosen == int(cfg.warmup_steps):
        return cfg
    log(f"Its learning rate warms up over its first {chosen} learning steps ({SHORT_WARMUP_SHARE:.0%} of "
        f"{what or f'its {steps}'}), not a long training run's {default:,}")
    return dataclasses.replace(cfg, warmup_steps=chosen)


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
