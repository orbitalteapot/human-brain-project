"""Self-supervised learning objectives used to shape the brain during development."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def contrastive_loss(a: torch.Tensor, b: torch.Tensor, temperature: float) -> torch.Tensor:
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    logits = a @ b.T / temperature
    targets = torch.arange(a.shape[0], device=a.device)
    return 0.5 * (
        F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)
    )


def masked_contrastive_loss(
    a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor, temperature: float
) -> torch.Tensor:
    indices = mask.nonzero(as_tuple=False).flatten()
    if indices.numel() < 2:
        return a.sum() * 0.0
    return contrastive_loss(a[indices], b[indices], temperature)


def masked_reconstruction_loss(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    indices = mask.nonzero(as_tuple=False).flatten()
    if indices.numel() == 0:
        return prediction.sum() * 0.0
    return F.smooth_l1_loss(prediction[indices], target[indices].detach())


def object_mask_regularization(masks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Weak anti-collapse regularizers for decoder ownership masks [B,T,K,N]."""
    probability = masks.clamp_min(1e-8)
    mask_entropy = -(probability * probability.log()).sum(dim=2).mean()

    usage = probability.mean(dim=(0, 1, 3))
    usage = usage / usage.sum().clamp_min(1e-8)
    uniform = torch.full_like(usage, 1.0 / usage.numel())
    slot_usage = F.kl_div(usage.log(), uniform, reduction="sum")
    return mask_entropy, slot_usage


def language_production_loss(
    logits: torch.Tensor, tokens: torch.Tensor, present: torch.Tensor, pad: int = 0
) -> torch.Tensor:
    """Grounded next-token cross-entropy.

    ``logits`` are [B, L+1, vocab]; position i predicts ``tokens[:, i]``. Padding after
    the first PAD (treated as end-of-utterance) and samples without any text are ignored.
    """
    length = tokens.shape[1]
    logits = logits[:, :length]
    is_pad = tokens.eq(pad)
    target = tokens.clone()
    target[is_pad.cumsum(dim=1) > 1] = -100  # ignore everything past the first EOS
    target[~present] = -100                  # ignore samples with no transcript
    if not (target != -100).any():
        return logits.sum() * 0.0
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(), target.reshape(-1), ignore_index=-100
    )
