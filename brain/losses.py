"""Self-supervised objectives that shape the brain during development.

Most of these are ordinary. Three deserve a note, because they are where the previous
design failed quietly rather than loudly:

* **Contrastive losses need negatives.** In-batch negatives number in the single digits
  at these batch sizes, which is far too few for InfoNCE to carry signal. ``NegativeQueue``
  supplies thousands at the cost of a few megabytes and no extra compute.
* **The world model needs a target that is not itself.** Predicting a stop-gradient copy
  of the online network has a trivial optimum — a constant workspace — so the target
  comes from an EMA encoder and ``variance_covariance`` penalizes the collapse directly.
* **CTC is what turns sound into words**, and it is the objective the whole hearing path
  is built around.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data.tokenizer import ByteTokenizer  # default pad only; callers may override


# ------------------------------------------------------------------ contrastive
class NegativeQueue(nn.Module):
    """A rolling bank of past projections, used as extra negatives.

    Keeps the last ``size`` embeddings seen. They are stale by a few steps, which is
    exactly the trade MoCo makes: slightly outdated negatives are far better than
    having only seven of them.
    """

    def __init__(self, dim: int, size: int = 8192):
        super().__init__()
        self.size = size
        self.register_buffer("queue", F.normalize(torch.randn(size, dim), dim=-1))
        self.register_buffer("pointer", torch.zeros(1, dtype=torch.long))
        self.register_buffer("filled", torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def enqueue(self, embeddings: torch.Tensor) -> None:
        """Add ``embeddings`` ``(n, dim)``, unit-normalized, over the oldest entries (at most ``size`` of
        them)."""
        embeddings = F.normalize(embeddings.detach().float(), dim=-1)
        count = min(embeddings.shape[0], self.size)
        start = int(self.pointer.item())
        indices = (torch.arange(count, device=embeddings.device) + start) % self.size
        self.queue[indices] = embeddings[:count].to(self.queue.dtype)
        self.pointer[0] = (start + count) % self.size
        self.filled[0] = min(int(self.filled.item()) + count, self.size)

    def negatives(self) -> Optional[torch.Tensor]:
        """The entries filled so far, ``(filled, dim)``; None while it is empty."""
        count = int(self.filled.item())
        return self.queue[:count] if count > 0 else None


class PairedQueue(nn.Module):
    """A bank of past projections for each side of a two-sided contrastive objective:
    ``a`` keeps the first side's (sights, or the objects words were grounded in), ``b`` the
    second's (sounds, or utterances). Each direction contrasts against the *other* side's
    bank — a sight against other sounds, a sound against other sights — which is the pair
    of banks a cross-modal objective needs; one bank of one side would contrast the other
    direction against its own modality."""

    def __init__(self, dim: int, size: int = 8192):
        super().__init__()
        self.a = NegativeQueue(dim, size)
        self.b = NegativeQueue(dim, size)

    @torch.no_grad()
    def enqueue(self, a: torch.Tensor, b: torch.Tensor) -> None:
        """Add one step's projections of both sides (``(n, dim)`` each)."""
        self.a.enqueue(a)
        self.b.enqueue(b)


#: Cosine at or above which a candidate counts as the positive's double rather than a
#: negative: the same line said in two rows, or kept in a bank from a step before (its
#: projection a little stale, so not exactly 1).
DUPLICATE_COSINE = 0.99


def _against(anchor: torch.Tensor, positives: torch.Tensor, bank: Optional[torch.Tensor],
             temperature: float) -> torch.Tensor:
    """Logits of each anchor (row ``i``'s positive is ``positives[i]``) against every
    positive and the ``bank`` of the positives' side; a candidate that duplicates the
    anchor's own positive (``DUPLICATE_COSINE``) is masked out rather than counted as a
    negative it could never beat. Every input is unit-normalized."""
    candidates = positives
    if bank is not None and bank.numel():
        candidates = torch.cat([positives, bank.to(positives.dtype)], dim=0)
    logits = anchor @ candidates.T / temperature
    with torch.no_grad():
        double = (positives @ candidates.T) >= DUPLICATE_COSINE
        double[:, : positives.shape[0]].fill_diagonal_(False)          # the positive stays
    return logits.masked_fill(double, float("-inf"))


def contrastive_loss(
    a: torch.Tensor,
    b: torch.Tensor,
    temperature: float,
    queue: Optional[torch.Tensor] = None,
    queue_a: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Symmetric InfoNCE between paired rows of ``a`` and ``b``, optionally against banks of
    extra negatives: ``queue`` holds past ``b``-side projections (the negatives of an ``a``
    anchor), ``queue_a`` past ``a``-side ones (the negatives of a ``b`` anchor). Without
    ``queue_a`` the ``b`` direction has the batch's negatives only. A duplicate of an
    anchor's positive is never one of its negatives."""
    a = F.normalize(a.float(), dim=-1)
    b = F.normalize(b.float(), dim=-1)
    targets = torch.arange(a.shape[0], device=a.device)
    queue_b = None if queue is None else F.normalize(queue.float(), dim=-1)
    queue_a = None if queue_a is None else F.normalize(queue_a.float(), dim=-1)
    logits_ab = _against(a, b, queue_b, temperature)
    logits_ba = _against(b, a, queue_a, temperature)
    return 0.5 * (F.cross_entropy(logits_ab, targets) + F.cross_entropy(logits_ba, targets))


def masked_contrastive_loss(
    a: torch.Tensor,
    b: torch.Tensor,
    mask: torch.Tensor,
    temperature: float,
    queue: Optional[torch.Tensor] = None,
    queue_a: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``contrastive_loss`` over the rows where ``mask`` is set. Fewer than two such rows have no
    negatives to contrast with, so the loss is a zero that keeps the graph."""
    indices = mask.nonzero(as_tuple=False).flatten()
    if indices.numel() < 2:
        return a.sum() * 0.0
    return contrastive_loss(a[indices], b[indices], temperature, queue, queue_a)


# -------------------------------------------------------------- anti-collapse
def variance_covariance(
    embeddings: torch.Tensor, gamma: float = 1.0
) -> Tuple[torch.Tensor, torch.Tensor]:
    """VICReg's variance and covariance terms.

    Variance keeps each dimension from flattening across the batch — the direct
    countermeasure to a workspace that has learned to be constant. Covariance
    decorrelates dimensions so capacity is not spent representing the same thing twice.
    """
    embeddings = embeddings.float()
    if embeddings.shape[0] < 2:
        zero = embeddings.sum() * 0.0
        return zero, zero

    centered = embeddings - embeddings.mean(dim=0, keepdim=True)
    deviation = (centered.var(dim=0) + 1e-4).sqrt()
    variance = F.relu(gamma - deviation).mean()

    count, dim = centered.shape
    covariance = (centered.T @ centered) / (count - 1)
    off_diagonal = covariance.pow(2).sum() - covariance.diagonal().pow(2).sum()
    return variance, off_diagonal / dim


def decorrelatable_share(moments: int, dim: int) -> float:
    """The share of ``dim`` dimensions that ``moments`` embeddings can decorrelate: at most
    ``moments - 1`` of them (the centred embeddings span no more), so ``min(1, (moments - 1) /
    dim)``. With fewer moments than dimensions VICReg's covariance term cannot reach zero and pulls
    against its variance term; weighted by this it counts only as far as it can be met."""
    return min(1.0, max(int(moments) - 1, 0) / float(max(int(dim), 1)))


def effective_rank(embeddings: torch.Tensor) -> torch.Tensor:
    """Entropy-based rank of the representation — the collapse monitor's headline.

    Falls toward 1 as the representation degenerates, well before the loss reveals it.
    """
    centered = (embeddings.float() - embeddings.float().mean(dim=0, keepdim=True))
    if centered.shape[0] < 2:
        return torch.ones((), device=embeddings.device)
    singular = torch.linalg.svdvals(centered)
    spectrum = singular / singular.sum().clamp_min(1e-8)
    entropy = -(spectrum * spectrum.clamp_min(1e-12).log()).sum()
    return entropy.exp()


# ------------------------------------------------------------- the world model
def world_error(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """The world model's error on the next moment it predicted: half the squared error, averaged
    over the rows and the width (``0.5 * MSE``; smooth L1's quadratic branch, kept for every size of
    error).

    Squared, because squared error is what every reader of the prediction grades it by: the
    cerebellum's surprise (``Cerebellum.surprise``, which arousal, curiosity and event boundaries
    read) and the lesion study's ``predict`` probe (R² against the mean). Its minimum is the
    expected next moment. Smooth L1 (what it was) is linear beyond an error of 1, so its minimum
    is a median: where the next moment flips between a few kinds (in a room, someone speaks or
    does not, a thing comes into view or not), it learns to commit to the commonest kind, and
    against the mean that scores below a prediction that never changes (docs/training.md, round
    five)."""
    return 0.5 * F.mse_loss(predicted, target)


# ------------------------------------------------------------- reconstruction
def masked_reconstruction_loss(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Smooth L1 between ``prediction`` and the detached ``target`` on the rows where ``mask`` is
    set; a zero that keeps the graph when no row is."""
    indices = mask.nonzero(as_tuple=False).flatten()
    if indices.numel() == 0:
        return prediction.sum() * 0.0
    return F.smooth_l1_loss(prediction[indices], target[indices].detach())


def masked_mel_loss(
    prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Reconstruct the mel frames that were hidden from the encoder.

    Scored only where masking happened; including visible frames would let the model
    score well by copying its input.
    """
    if mask is None or not mask.any():
        return prediction.sum() * 0.0
    selected = mask.unsqueeze(-1).expand_as(target)
    return F.smooth_l1_loss(prediction[selected], target.detach()[selected])


def object_mask_regularization(masks: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Keep decoder ownership masks [B,T,K,N] sharp but spread across slots.

    The entropy term sharpens — each patch should be owned by one slot. The usage term
    is the anti-collapse half: without it, one slot claims the whole image and the rest
    go unused.
    """
    probability = masks.float().clamp_min(1e-8)
    mask_entropy = -(probability * probability.log()).sum(dim=2).mean()

    usage = probability.mean(dim=(0, 1, 3))
    usage = usage / usage.sum().clamp_min(1e-8)
    uniform = torch.full_like(usage, 1.0 / usage.numel())
    slot_usage = F.kl_div(usage.log(), uniform, reduction="sum")
    return mask_entropy, slot_usage


# ------------------------------------------------------------------- identity
def identity_invariance_loss(identity: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """Teach the brain that a thing seen twice is the same thing.

    ``identity`` is ``[B, T, K, D]``: one embedding per object slot per frame. Slot
    attention carries a slot's identity across the frames of a window, so the *same*
    slot at different moments is a free positive pair — the same face at a different
    angle, under different light, part-occluded — and different slots are negatives.

    This is what makes recognition robust rather than a pixel-similarity check. Nothing
    else in the architecture teaches invariance, and without it the embedding drifts
    with pose and lighting exactly as a raw feature would.
    """
    batch, frames, slots, dim = identity.shape
    if frames < 2 or batch * slots < 2:
        return identity.sum() * 0.0

    # Two different moments of the same window: anchors and their positives.
    # Negatives are every *other* object in the batch, not only the other slots in this
    # sample. With a dozen slots that would be eleven negatives, which is the same
    # too-few-negatives failure that makes an InfoNCE objective look like it is training
    # while it learns almost nothing.
    anchor = F.normalize(identity[:, 0], dim=-1).reshape(batch * slots, dim)
    positive = F.normalize(identity[:, -1], dim=-1).reshape(batch * slots, dim)

    logits = anchor @ positive.T / temperature
    targets = torch.arange(batch * slots, device=identity.device)
    # Symmetric, so neither direction can be satisfied by a degenerate mapping.
    return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets))


# --------------------------------------------------------------------- language
def language_production_loss(
    logits: torch.Tensor, tokens: torch.Tensor, present: torch.Tensor, pad: int = ByteTokenizer.PAD
) -> torch.Tensor:
    """Grounded next-token cross-entropy.

    ``logits`` are [B, L+1, vocab]; position i predicts ``tokens[:, i]``. Everything
    after the first PAD is ignored (it is end-of-utterance, not content), as are
    samples with no transcript at all.
    """
    length = tokens.shape[1]
    logits = logits[:, :length]
    is_pad = tokens.eq(pad)
    target = tokens.clone()
    target[is_pad.cumsum(dim=1) > 1] = -100
    target[~present] = -100
    if not (target != -100).any():
        return logits.sum() * 0.0
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(), target.reshape(-1), ignore_index=-100
    )


def bits_per_byte(loss: torch.Tensor) -> torch.Tensor:
    """Convert a natural-log cross-entropy to bits/byte, the comparable reading metric."""
    return loss / torch.log(torch.tensor(2.0, device=loss.device))


# ---------------------------------------------------------------------- hearing
def ctc_loss(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    input_lengths: torch.Tensor,
    target_lengths: torch.Tensor,
    blank: int = ByteTokenizer.PAD,
) -> torch.Tensor:
    """Connectionist temporal classification: audio frames to bytes, no alignment given.

    ``log_probs`` is [B, T, V]. PAD doubles as the blank symbol, which is consistent
    with its role everywhere else in the byte vocabulary.

    Samples whose transcript cannot fit in the available frames are dropped — CTC
    requires at least one frame per output token, and an impossible alignment
    contributes an infinite loss that poisons the batch.
    """
    feasible = target_lengths <= input_lengths
    if not feasible.any():
        return log_probs.sum() * 0.0
    if not feasible.all():
        log_probs = log_probs[feasible]
        targets = targets[feasible]
        input_lengths = input_lengths[feasible]
        target_lengths = target_lengths[feasible]

    loss = F.ctc_loss(
        log_probs.transpose(0, 1),
        targets,
        input_lengths,
        target_lengths,
        blank=blank,
        reduction="mean",
        zero_infinity=True,
    )
    return loss


def ctc_greedy_decode(log_probs: torch.Tensor, blank: int = ByteTokenizer.PAD) -> list:
    """Collapse repeats and strip blanks — the standard CTC readout, for WER."""
    best = log_probs.argmax(dim=-1)
    decoded = []
    for row in best:
        tokens, previous = [], None
        for value in row.tolist():
            if value != previous and value != blank:
                tokens.append(value)
            previous = value
        decoded.append(tokens)
    return decoded
