"""Held-out metrics: the numbers that say whether a capability actually arrived.

Each of these has a baseline it must beat, and the baseline is stated alongside it —
a WER of 80% sounds bad until you notice that emitting nothing scores 100%, and a
retrieval score means nothing without knowing what chance was.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch
import torch.nn.functional as F

from ..data.tokenizer import ByteTokenizer
from ..losses import ctc_greedy_decode


# ------------------------------------------------------------------- hearing
def edit_distance(reference: Sequence, hypothesis: Sequence) -> int:
    """Levenshtein distance, iterative and O(min(n, m)) in memory."""
    if len(reference) < len(hypothesis):
        reference, hypothesis = hypothesis, reference
    previous = list(range(len(hypothesis) + 1))
    for i, left in enumerate(reference, start=1):
        current = [i]
        for j, right in enumerate(hypothesis, start=1):
            current.append(
                min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (left != right))
            )
        previous = current
    return previous[-1]


def error_rate(reference: str, hypothesis: str, unit: str = "word") -> float:
    """WER or CER against a reference. Returns 1.0 when nothing is produced."""
    left = reference.split() if unit == "word" else list(reference)
    right = hypothesis.split() if unit == "word" else list(hypothesis)
    if not left:
        return 0.0 if not right else 1.0
    return edit_distance(left, right) / len(left)


@torch.no_grad()
def transcription_metrics(
    log_probs: torch.Tensor, references: List[str], blank: int = ByteTokenizer.PAD
) -> Dict[str, float]:
    """Greedy-decode CTC output and score it.

    Baseline: a model that emits nothing scores WER 1.0. Anything at or above that is
    not hearing, it is silence.
    """
    hypotheses = [
        ByteTokenizer.decode(tokens) for tokens in ctc_greedy_decode(log_probs, blank)
    ]
    words = [error_rate(r, h, "word") for r, h in zip(references, hypotheses)]
    chars = [error_rate(r, h, "char") for r, h in zip(references, hypotheses)]
    return {
        "wer": sum(words) / max(len(words), 1),
        "cer": sum(chars) / max(len(chars), 1),
        "empty_fraction": sum(1 for h in hypotheses if not h.strip()) / max(len(hypotheses), 1),
        "samples": len(hypotheses),
    }


# ---------------------------------------------------------------- cross-modal
@torch.no_grad()
def retrieval_at_k(a: torch.Tensor, b: torch.Tensor, k: int = 1) -> Dict[str, float]:
    """Recall@k for matching ``a[i]`` to ``b[i]`` among all of ``b``.

    Chance is ``k / n``, reported alongside so a number can be judged on sight. This is
    the honest read on whether audio-visual alignment learned anything.
    """
    count = a.shape[0]
    if count < 2:
        return {"recall": 0.0, "chance": 1.0, "n": count}

    a = F.normalize(a.float(), dim=-1)
    b = F.normalize(b.float(), dim=-1)
    ranking = (a @ b.T).argsort(dim=-1, descending=True)[:, :k]
    truth = torch.arange(count, device=a.device).unsqueeze(1)
    return {
        "recall": float((ranking == truth).any(dim=1).float().mean()),
        "chance": k / count,
        "n": count,
    }


# --------------------------------------------------------------------- slots
@torch.no_grad()
def slot_metrics(masks: torch.Tensor) -> Dict[str, float]:
    """Are the object slots being used, and do they hold still?

    ``masks`` is ``[B, T, K, N]``. Usage entropy near 0 means one slot has claimed the
    whole image — the collapse this architecture is most prone to.
    """
    probability = masks.float().clamp_min(1e-8)
    usage = probability.mean(dim=(0, 1, 3))
    usage = usage / usage.sum().clamp_min(1e-8)
    entropy = -(usage * usage.log()).sum()
    slots = usage.numel()

    ownership = probability.argmax(dim=2)
    stability = (
        (ownership[:, 1:] == ownership[:, :-1]).float().mean() if masks.shape[1] > 1 else torch.ones(())
    )
    return {
        "slot_usage_entropy": float(entropy),
        "slot_usage_max": float(usage.max()),
        # 1.0 means every slot pulls equal weight; near 0 means one slot took everything.
        "slot_usage_uniformity": float(entropy / torch.log(torch.tensor(float(slots)))),
        "slot_temporal_stability": float(stability),
        "slots": slots,
    }


# ---------------------------------------------------------------- prediction
@torch.no_grad()
def prediction_vs_baseline(
    predicted: torch.Tensor, actual: torch.Tensor, previous: torch.Tensor
) -> Dict[str, float]:
    """Compare the world model against copying the current state forward.

    A predictor that cannot beat "assume nothing changes" has not learned dynamics,
    however low its absolute loss looks.
    """
    model_error = float(F.smooth_l1_loss(predicted.float(), actual.float()))
    copy_error = float(F.smooth_l1_loss(previous.float(), actual.float()))
    return {
        "model_error": model_error,
        "copy_baseline": copy_error,
        "beats_baseline": model_error < copy_error,
        "improvement": (copy_error - model_error) / max(copy_error, 1e-8),
    }


# --------------------------------------------------------------------- voice
@torch.no_grad()
def mel_cepstral_distortion(predicted: torch.Tensor, target: torch.Tensor) -> Dict[str, float]:
    """Distance between predicted and true log-mel, in dB.

    The conventional MCD constant assumes cepstral coefficients; over log-mel it is a
    monotone proxy, so track it as a trend rather than against published numbers.
    """
    difference = (predicted.float() - target.float()).pow(2).sum(dim=-1).clamp_min(1e-10)
    constant = 10.0 / torch.log(torch.tensor(10.0)) * torch.sqrt(torch.tensor(2.0))
    return {
        "mcd": float((constant * difference.sqrt()).mean()),
        "mel_rmse": float((predicted.float() - target.float()).pow(2).mean().sqrt()),
    }


# ------------------------------------------------------------------- reading
@torch.no_grad()
def reading_metrics(logits: torch.Tensor, tokens: torch.Tensor) -> Dict[str, float]:
    """Bits per byte and top-1 accuracy. Uniform over the byte vocabulary is 8.0 bits."""
    loss = F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]).float(), tokens[:, 1:].reshape(-1)
    )
    predicted = logits[:, :-1].argmax(dim=-1)
    return {
        "bits_per_byte": float(loss / torch.log(torch.tensor(2.0))),
        "uniform_baseline": 8.0,
        "accuracy": float((predicted == tokens[:, 1:]).float().mean()),
    }
