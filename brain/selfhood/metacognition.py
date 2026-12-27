"""Metacognition: knowing what it knows.

Of everything in this project, this is the part that can be made to carry a hard claim.
"Is it self-aware" has no accepted test. "Does it know when it is wrong" has several,
they are standard, and they come with chance baselines — so this module is where the
self-system stops being architecture and starts being evidence.

The claim is narrow and falsifiable: **a confidence signal that predicts its own
correctness better than chance is a model of itself.** Not a rich one, not a conscious
one, but a real one — the system holds information about its own reliability that is
not present in the answer itself. That is measurable, and ``brain/eval/selfhood.py``
measures it three ways (AUROC, expected calibration error, Brier score).

The label is free, which is what makes any of this trainable. Every time the being
answers something checkable — the next byte of a passage, the transcript of an
utterance, which episode matches — the answer is scored anyway. Whether it was right
*is* the supervision signal for confidence. No annotation, no human in the loop, and a
label for every single step.

Two failure modes this is built to avoid.

**Confidence that is just difficulty.** A head reading only the input can learn "long
sentences are hard" and score respectably without modelling itself at all. So the head
is given the *evidence of its own processing* — the entropy of its own output
distribution, its margin, its retrieval margin — not only the cognitive state. The
distinguishing test is in the evaluator: confidence must beat a difficulty-only
baseline trained on the same inputs minus the self-evidence.

**Calibration without discrimination.** A model that always says 0.7 and is right 70%
of the time is perfectly calibrated and completely uninformative. Which is why AUROC
(does confidence *separate* right from wrong) is reported next to ECE, and why the
headline number is AUROC. Calibration without discrimination is a thermometer that
reads room temperature.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def prediction_evidence(logits: torch.Tensor) -> torch.Tensor:
    """What the being can observe about its own answer, ``[B, 4]``.

    Derived from the output distribution rather than the input, so it is evidence
    about *this* decision rather than about how hard the question looked. Normalized
    entropy, top-1 probability, the top-1/top-2 margin, and the log of the vocabulary
    size so a head shared across output spaces can tell them apart.
    """
    logits = logits.float()
    if logits.dim() == 3:
        return _sequence_evidence(logits)

    probabilities = logits.softmax(dim=-1)
    vocabulary = logits.shape[-1]
    log_vocabulary = math.log(max(vocabulary, 2))

    entropy = -(probabilities * probabilities.clamp_min(1e-12).log()).sum(dim=-1)
    normalized = entropy / log_vocabulary
    top2 = probabilities.topk(min(2, vocabulary), dim=-1).values
    top1 = top2[..., 0]
    margin = top1 - (top2[..., 1] if top2.shape[-1] > 1 else torch.zeros_like(top1))
    # Scaled so a head shared across output spaces of very different sizes can tell
    # them apart without the channel dominating by magnitude.
    size = torch.full_like(top1, log_vocabulary / 10.0)
    return torch.stack([normalized, top1, margin, size], dim=-1)


def _sequence_evidence(logits: torch.Tensor) -> torch.Tensor:
    """Mean evidence over positions of a ``[B, T, V]`` output."""
    batch, length, vocabulary = logits.shape
    flat = prediction_evidence(logits.reshape(batch * length, vocabulary))
    return flat.reshape(batch, length, -1).mean(dim=1)


def reading_errors(logits: torch.Tensor, target: torch.Tensor, real: torch.Tensor) -> torch.Tensor:
    """``[B, 2]``: the error it felt reading ``target`` ``[B, T]`` with its predictions ``logits``
    ``[B, T, V]`` over the ``real`` positions: its mean surprisal at the words that came (nats), the
    error signal the cingulate monitors, as ``Metacognition``'s extra evidence (the second column
    zero). Not whether its best guess was the word: that is the accuracy it is to judge."""
    log_p = F.log_softmax(logits.float(), dim=-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    count = real.sum(1).clamp_min(1).float()
    surprisal = -(log_p * real).sum(1) / count
    return torch.stack([surprisal, torch.zeros_like(surprisal)], dim=-1)


class Metacognition(nn.Module):
    """Predicts whether its own current answer is correct.

    Deliberately small. The job is reading a signal that is already present in the
    cognitive state and the output distribution, not computing anything new about the
    world — and a large head would have the capacity to re-solve the task, which would
    make the confidence a second answer rather than a judgement about the first.
    """

    EVIDENCE_DIM = 4

    def __init__(self, memory_dim: int, hidden: int = 256, extra_evidence: int = 2):
        super().__init__()
        self.extra_evidence = extra_evidence
        width = memory_dim + self.EVIDENCE_DIM + extra_evidence
        self.head = nn.Sequential(
            nn.Linear(width, hidden), nn.GELU(),
            nn.Linear(hidden, hidden // 2), nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )
        # Predicts the error it is about to make, in the units the task is scored in.
        # A second, denser signal than the binary right/wrong — a model that can
        # forecast the size of its error knows more about itself than one that can
        # only forecast the fact of it.
        self.error_head = nn.Sequential(
            nn.Linear(width, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 1)
        )

    def forward(
        self,
        memory: torch.Tensor,
        logits: Optional[torch.Tensor] = None,
        evidence: Optional[torch.Tensor] = None,
        extra: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Returns ``confidence`` in [0, 1] and ``expected_error``.

        Either ``logits`` (from which evidence is derived) or ``evidence`` directly.
        ``extra`` carries any further self-observations — retrieval margin, agreement
        between the ear and the reader — width ``extra_evidence``.
        """
        if evidence is None:
            if logits is None:
                raise ValueError("metacognition needs logits or evidence")
            evidence = prediction_evidence(logits)
        evidence = evidence.to(memory.dtype)

        if extra is None:
            extra = torch.zeros(
                memory.shape[0], self.extra_evidence, device=memory.device, dtype=memory.dtype
            )
        elif extra.shape[-1] != self.extra_evidence:
            raise ValueError(
                f"extra evidence is width {extra.shape[-1]}, expected {self.extra_evidence}"
            )

        features = torch.cat([memory, evidence, extra.to(memory.dtype)], dim=-1)
        logit = self.head(features).squeeze(-1)
        return {
            "logit": logit,
            "confidence": logit.sigmoid(),
            "expected_error": self.error_head(features).squeeze(-1),
        }


def confidence_loss(
    confidence_logit: torch.Tensor, correct: torch.Tensor
) -> torch.Tensor:
    """Binary cross-entropy against whether the answer was actually right.

    The label comes from scoring the answer the system just gave, so it is available
    on every step of every corpus at no cost. This is the objective that turns a
    number into self-knowledge.
    """
    return F.binary_cross_entropy_with_logits(
        confidence_logit.float(), correct.float().detach()
    )


def error_forecast_loss(expected: torch.Tensor, actual: torch.Tensor) -> torch.Tensor:
    """Predict the magnitude of the error, not only its occurrence."""
    return F.smooth_l1_loss(expected.float(), actual.float().detach())


# ---------------------------------------------------------------- measurement
def expected_calibration_error(
    confidence: Sequence[float], correct: Sequence[float], bins: int = 15
) -> float:
    """Standard ECE: the average gap between stated confidence and observed accuracy.

    Equal-width binning, which is the convention, and which is also its known weakness
    — a model whose confidences cluster leaves most bins empty and scores well by
    accident. ``adaptive_calibration_error`` below uses equal-mass bins for that
    reason, and the evaluator reports both.
    """
    confidence = torch.as_tensor(list(confidence), dtype=torch.float32)
    correct = torch.as_tensor(list(correct), dtype=torch.float32)
    if confidence.numel() == 0:
        return 0.0

    total = 0.0
    for index in range(bins):
        low, high = index / bins, (index + 1) / bins
        in_bin = (confidence > low) & (confidence <= high) if index else (confidence <= high)
        count = int(in_bin.sum())
        if count == 0:
            continue
        gap = (correct[in_bin].mean() - confidence[in_bin].mean()).abs()
        total += float(gap) * count / confidence.numel()
    return total


def adaptive_calibration_error(
    confidence: Sequence[float], correct: Sequence[float], bins: int = 15
) -> float:
    """ECE with equal-mass bins, which does not reward clustered confidences."""
    confidence = torch.as_tensor(list(confidence), dtype=torch.float32)
    correct = torch.as_tensor(list(correct), dtype=torch.float32)
    count = confidence.numel()
    if count == 0:
        return 0.0
    order = confidence.argsort()
    confidence, correct = confidence[order], correct[order]
    edges = [round(i * count / bins) for i in range(bins + 1)]

    total = 0.0
    for low, high in zip(edges, edges[1:]):
        if high <= low:
            continue
        gap = (correct[low:high].mean() - confidence[low:high].mean()).abs()
        total += float(gap) * (high - low) / count
    return total


def brier_score(confidence: Sequence[float], correct: Sequence[float]) -> float:
    """Mean squared error of the confidence as a probability forecast."""
    confidence = torch.as_tensor(list(confidence), dtype=torch.float32)
    correct = torch.as_tensor(list(correct), dtype=torch.float32)
    if confidence.numel() == 0:
        return 0.0
    return float(((confidence - correct) ** 2).mean())


def confidence_auroc(confidence: Sequence[float], correct: Sequence[float]) -> float:
    """Does confidence separate right answers from wrong ones? Chance is 0.5.

    This is the headline metacognition number — the practical estimator of
    metacognitive sensitivity, and the one that cannot be gamed by a constant output.
    Computed by the rank identity rather than by sweeping thresholds, with ties given
    average rank so a model that emits one repeated value scores exactly 0.5 instead
    of accidentally winning.
    """
    confidence = torch.as_tensor(list(confidence), dtype=torch.float64)
    correct = torch.as_tensor(list(correct), dtype=torch.float64)
    positives = correct > 0.5
    n_pos, n_neg = int(positives.sum()), int((~positives).sum())
    if n_pos == 0 or n_neg == 0:
        # Undefined with only one class; 0.5 is the honest report.
        return 0.5

    order = confidence.argsort()
    ranks = torch.empty_like(confidence)
    ranks[order] = torch.arange(1, confidence.numel() + 1, dtype=torch.float64)

    # Average ranks within tied groups.
    sorted_values = confidence[order]
    start = 0
    for index in range(1, sorted_values.numel() + 1):
        if index == sorted_values.numel() or sorted_values[index] != sorted_values[start]:
            if index - start > 1:
                span = order[start:index]
                ranks[span] = ranks[span].mean()
            start = index

    rank_sum = float(ranks[positives].sum())
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def meta_ratio(confidence: Sequence[float], correct: Sequence[float]) -> float:
    """Metacognitive efficiency: sensitivity relative to task performance.

    A rough M-ratio. True meta-d′ requires fitting a signal-detection model over
    confidence bins; the AUROC-derived approximation below is the standard practical
    stand-in and is monotonic with it. Reported so that improving metacognition can be
    distinguished from merely improving accuracy — a system that gets better at the
    task will look more "self-aware" on raw AUROC without knowing itself any better.
    """
    auroc = confidence_auroc(confidence, correct)
    accuracy = float(torch.as_tensor(list(correct), dtype=torch.float32).mean()) \
        if len(list(correct)) else 0.0
    if accuracy <= 0.0 or accuracy >= 1.0:
        return 0.0
    # Normal-approximation d′ from AUROC and from accuracy, then their ratio.
    def probit(p: float) -> float:
        p = min(max(p, 1e-4), 1 - 1e-4)
        # Acklam's inverse-normal approximation, adequate at this precision.
        a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
             1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
        b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
             6.680131188771972e+01, -1.328068155288572e+01]
        c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
             -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
        d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
             3.754408661907416e+00]
        plow, phigh = 0.02425, 1 - 0.02425
        if p < plow:
            q = math.sqrt(-2 * math.log(p))
            return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                   ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
        if p > phigh:
            q = math.sqrt(-2 * math.log(1 - p))
            return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / \
                    ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1)
        q, r = p - 0.5, (p - 0.5) ** 2
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / \
               (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1)

    meta_d = math.sqrt(2.0) * probit(auroc)
    task_d = 2.0 * probit(accuracy)
    return meta_d / task_d if abs(task_d) > 1e-6 else 0.0


class CorrectnessLog:
    """A rolling record of (confidence, correct) for measuring calibration.

    Kept on the trainer so metacognition can be scored continuously rather than only
    at a formal evaluation — the trajectory of AUROC over a run is the thing that
    shows self-modelling deepening, and it costs two floats a step to have it.
    """

    def __init__(self, capacity: int = 20_000):
        self.confidence: Deque[float] = deque(maxlen=capacity)
        self.correct: Deque[float] = deque(maxlen=capacity)
        #: How many lines of each practice log (by file name) are in the record already
        #: (``brain/agency/practice.ingest_live``): kept, and saved, with the record, so a
        #: record not saved (a night that kept nothing) takes the same lines in again.
        self.taken: Dict[str, int] = {}

    def __len__(self) -> int:
        return len(self.confidence)

    def record(self, confidence, correct) -> None:
        """Add one (confidence, correct) pair, or a tensor's worth, to the rolling record."""
        if torch.is_tensor(confidence):
            confidence = confidence.detach().float().reshape(-1).tolist()
            correct = correct.detach().float().reshape(-1).tolist()
        else:
            confidence, correct = [float(confidence)], [float(correct)]
        self.confidence.extend(confidence)
        self.correct.extend(correct)

    def metrics(self) -> Dict[str, float]:
        """How well its confidence tracks its correctness over the record: AUROC, calibration errors,
        Brier score, the meta-ratio, accuracy, mean confidence and the number of pairs."""
        confidence, correct = list(self.confidence), list(self.correct)
        return {
            "auroc": confidence_auroc(confidence, correct),
            "ece": expected_calibration_error(confidence, correct),
            "adaptive_ece": adaptive_calibration_error(confidence, correct),
            "brier": brier_score(confidence, correct),
            "m_ratio": meta_ratio(confidence, correct),
            "accuracy": float(sum(correct) / len(correct)) if correct else 0.0,
            "mean_confidence": float(sum(confidence) / len(confidence)) if confidence else 0.0,
            "n": len(confidence),
        }

    def state(self) -> Dict[str, object]:
        """The record, for saving."""
        return {"confidence": list(self.confidence), "correct": list(self.correct),
                "taken": dict(self.taken)}

    def load_state(self, state: Dict[str, object]) -> None:
        """Restore the record ``state`` saved, keeping this log's capacity."""
        state = state or {}
        self.confidence = deque(state.get("confidence", []), maxlen=self.confidence.maxlen)
        self.correct = deque(state.get("correct", []), maxlen=self.correct.maxlen)
        self.taken = {str(k): int(v) for k, v in dict(state.get("taken") or {}).items()}
