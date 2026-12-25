"""Exponential moving-average target encoder.

The world model is trained to predict the next workspace state. If that target comes
from the same weights doing the predicting, the objective has a trivial global optimum:
make the workspace constant and the prediction error vanishes. A predictor head alone
does not prevent this — it only slows it down.

A slowly-following copy of the encoder breaks the degeneracy. The target moves, but too
slowly for the online network to chase it into collapse. This is the mechanism behind
BYOL and its descendants, and it is what the collapse monitor exists to confirm.
"""

from __future__ import annotations

from typing import Iterable, Optional

import torch
import torch.nn as nn


class EmaTarget(nn.Module):
    """A frozen, slowly-updated copy of selected submodules."""

    def __init__(self, model: nn.Module, module_names: Iterable[str], momentum: float = 0.996):
        super().__init__()
        self.momentum = momentum
        self.module_names = tuple(module_names)
        self.modules_ = nn.ModuleDict()
        for name in self.module_names:
            source = getattr(model, name, None)
            if source is None:
                continue
            import copy

            replica = copy.deepcopy(source)
            for param in replica.parameters():
                param.requires_grad_(False)
            self.modules_[name] = replica

    def __getitem__(self, name: str) -> nn.Module:
        return self.modules_[name]

    def __contains__(self, name: str) -> bool:
        return name in self.modules_

    @torch.no_grad()
    def update(self, model: nn.Module, momentum: Optional[float] = None) -> None:
        """Pull the target a little way toward the online network."""
        decay = self.momentum if momentum is None else momentum
        for name, replica in self.modules_.items():
            source = getattr(model, name, None)
            if source is None:
                continue
            pairs = list(zip(replica.parameters(), source.parameters()))
            if pairs:
                # One call for every parameter (the same lerp on each, in place), not a
                # Python loop of them: the night's text steps spent a seventh of their time here.
                torch._foreach_lerp_([target for target, _ in pairs],
                                     [online.detach() for _, online in pairs], 1.0 - decay)
            # Buffers (positional tables, mel bases) are copied outright: they are not
            # learned, so averaging them would only blur an exact quantity.
            for target_buffer, online_buffer in zip(replica.buffers(), source.buffers()):
                target_buffer.copy_(online_buffer)
