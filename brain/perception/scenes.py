"""Cutting a film into scenes.

A film is not a uniform stream and should not be sampled as one. Everyone's first
long-video system takes N evenly spaced frames, which spends the same budget on a
four-minute conversation as on a one-second cut and cannot answer "what happened
just before the fight" because it has no notion of *before*.

The original project already had the right idea in ``memory/segmenter.py``:
segment at moments of surprise, because that is where people report event boundaries
too. This module keeps that principle and makes the surprise signal cheap enough to
run over a two-hour film — a learned world model is not needed to notice a hard cut.

Two signals, combined:

* **Visual discontinuity** — cosine distance between consecutive frame embeddings.
  A shot change spikes it; camera motion within a shot does not.
* **Dialogue gaps** — a long silence between subtitle lines is a scene break the
  pixels often miss, because a conversation can continue over a cut and a new scene
  can open on the same set.

The threshold is a running percentile, inherited from ``EventSegmenter``, so it
adapts to a film's own pacing. A fixed threshold cuts an action film into hundreds
of fragments and a slow drama into none.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


@dataclass
class Scene:
    """A contiguous stretch of film with one dramatic identity."""

    index: int
    start: float                 # seconds into the film
    end: float
    frame_indices: List[int] = field(default_factory=list)
    dialogue: str = ""

    @property
    def duration(self) -> float:
        """How long the scene runs, in seconds (never negative)."""
        return max(self.end - self.start, 0.0)

    def timestamp(self) -> str:
        """``h:mm:ss-h:mm:ss`` — how the model refers to a moment when it answers."""
        return f"{_clock(self.start)}-{_clock(self.end)}"


def _clock(seconds: float) -> str:
    seconds = max(int(seconds), 0)
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def visual_novelty(features: torch.Tensor) -> torch.Tensor:
    """Per-frame discontinuity from frame embeddings ``[T, D]``. Returns ``[T]``.

    Frame 0 scores zero: there is no previous frame for it to differ from, and
    seeding it with a large value would force a spurious cut at the opening.
    """
    if features.shape[0] < 2:
        return torch.zeros(features.shape[0], device=features.device)
    normalized = F.normalize(features.float(), dim=-1)
    similarity = (normalized[1:] * normalized[:-1]).sum(dim=-1)
    return torch.cat([torch.zeros(1, device=features.device), 1.0 - similarity])


def cut_threshold(novelty: torch.Tensor, percentile: float, deviations: float = 6.0) -> float:
    """How large a jump has to be to count as a cut.

    Two rules, and a jump must satisfy both.

    A **percentile** alone fails on clean footage: in a film of three long shots,
    only two frames carry real discontinuity, so the 88th percentile lands in the
    within-shot camera-motion noise and cuts the film into a dozen fragments.

    A **robust outlier rule** alone fails on busy footage: a fast-cut action sequence
    has so many genuine jumps that the median absolute deviation rises to meet them
    and nothing is flagged.

    Taking the larger of the two thresholds means each covers the other's blind spot
    — MAD dominates on clean film, the percentile dominates on busy film. Median and
    MAD rather than mean and standard deviation because the cuts we are trying to
    find are themselves the outliers, and they would inflate a non-robust estimate.
    """
    values = novelty[novelty > 0]
    if values.numel() < 4:
        return float("inf")
    median = values.median()
    deviation = (values - median).abs().median()
    robust = float(median + deviations * deviation)
    # A degenerate MAD (every frame equally novel) would make the robust rule
    # infinitely permissive; fall back to the percentile alone.
    if deviation <= 1e-8:
        return float(torch.quantile(values, percentile))
    return max(robust, float(torch.quantile(values, percentile)))


def segment(
    features: torch.Tensor,
    timestamps: Sequence[float],
    percentile: float = 0.88,
    min_seconds: float = 4.0,
    max_seconds: float = 90.0,
    dialogue: Optional[Sequence[Tuple[float, float, str]]] = None,
    silence_gap: float = 6.0,
) -> List[Scene]:
    """Cut a film into scenes.

    ``features`` are one embedding per sampled frame, ``timestamps`` their positions
    in seconds. ``min_seconds`` suppresses cutting a rapid montage into confetti;
    ``max_seconds`` force-closes a long static take so no single scene grows big
    enough to swamp the resampler.
    """
    count = len(timestamps)
    if count == 0:
        return []
    if features.shape[0] != count:
        raise ValueError("features and timestamps must describe the same frames")

    novelty = visual_novelty(features)
    threshold = cut_threshold(novelty, percentile)

    breaks = set()
    for index in range(1, count):
        if float(novelty[index]) < threshold:
            continue
        # A dissolve spreads one transition over several frames. Keeping only the
        # local peak stops it becoming three scenes two frames long.
        before = float(novelty[index - 1]) if index > 1 else -1.0
        after = float(novelty[index + 1]) if index + 1 < count else -1.0
        if float(novelty[index]) >= before and float(novelty[index]) >= after:
            breaks.add(index)
    for index in _dialogue_breaks(timestamps, dialogue, silence_gap):
        breaks.add(index)

    scenes: List[Scene] = []
    start = 0
    for index in range(1, count + 1):
        closing = index == count
        if not closing:
            elapsed = timestamps[index] - timestamps[start]
            if elapsed < min_seconds:
                continue
            if index not in breaks and elapsed < max_seconds:
                continue
        end_time = timestamps[index - 1] if closing else timestamps[index]
        scenes.append(
            Scene(
                index=len(scenes),
                start=float(timestamps[start]),
                end=float(end_time),
                frame_indices=list(range(start, index)),
            )
        )
        start = index

    if dialogue:
        for scene in scenes:
            scene.dialogue = dialogue_between(dialogue, scene.start, scene.end)
    return scenes


def _dialogue_breaks(
    timestamps: Sequence[float],
    dialogue: Optional[Sequence[Tuple[float, float, str]]],
    silence_gap: float,
) -> List[int]:
    """Frame indices where a long silence separates two spoken lines."""
    if not dialogue:
        return []
    ordered = sorted(dialogue, key=lambda d: d[0])
    cuts = []
    for previous, following in zip(ordered, ordered[1:]):
        if following[0] - previous[1] >= silence_gap:
            moment = (previous[1] + following[0]) / 2.0
            index = _nearest(timestamps, moment)
            if index is not None:
                cuts.append(index)
    return cuts


def _nearest(timestamps: Sequence[float], moment: float) -> Optional[int]:
    best, best_distance = None, float("inf")
    for index, value in enumerate(timestamps):
        distance = abs(value - moment)
        if distance < best_distance:
            best, best_distance = index, distance
    return best


def dialogue_between(
    dialogue: Sequence[Tuple[float, float, str]], start: float, end: float
) -> str:
    """Every spoken line overlapping ``[start, end)``, in order."""
    lines = [
        text.strip()
        for line_start, line_end, text in sorted(dialogue, key=lambda d: d[0])
        if line_start < end and line_end > start and text.strip()
    ]
    return " ".join(lines)
