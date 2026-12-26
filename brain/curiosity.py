"""Curiosity: rewarding learning progress, not prediction error.

An agent that maximizes prediction error is captured by noise. Point a camera at
wind-blown leaves or television static and the error stays high forever, so the agent
stares forever and learns nothing — the noisy-TV problem, and the failure mode the
previous design would have hit immediately, had its world model not also been frozen.

The fix is to reward the *derivative*. Track a fast and a slow average of error per
stream; their difference is how quickly understanding is improving:

* noise — high error, flat, no progress, no reward
* mastered material — low error, flat, no progress, no reward
* the edge of comprehension — error falling, progress, reward

That last category is the only thing worth attending to, and it is exactly what a
learning-progress signal selects for.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class Stream:
    """Running statistics for one thing the being could pay attention to."""

    name: str
    fast: Optional[float] = None
    slow: Optional[float] = None
    visits: int = 0
    history: List[float] = field(default_factory=list)

    @property
    def progress(self) -> float:
        """How fast error is falling here. Zero for noise and for mastery alike."""
        if self.fast is None or self.slow is None:
            return 0.0
        return max(self.slow - self.fast, 0.0)

    @property
    def error(self) -> float:
        """The recent (fast-averaged) prediction error here; 0 before the first visit."""
        return self.fast if self.fast is not None else 0.0


class Curiosity:
    """Per-stream learning progress, and what to look at next."""

    def __init__(
        self,
        fast_decay: float = 0.85,
        slow_decay: float = 0.99,
        warmup_visits: int = 5,
        history: int = 64,
    ):
        if not 0.0 < fast_decay < slow_decay < 1.0:
            raise ValueError("need 0 < fast_decay < slow_decay < 1")
        self.fast_decay = fast_decay
        self.slow_decay = slow_decay
        self.warmup_visits = warmup_visits
        self.history = history
        self.streams: Dict[str, Stream] = {}

    def observe(self, name: str, error: float) -> float:
        """Record prediction error for one stream; return its learning progress."""
        error = float(error)
        stream = self.streams.setdefault(name, Stream(name))
        stream.visits += 1
        stream.fast = error if stream.fast is None else (
            self.fast_decay * stream.fast + (1 - self.fast_decay) * error
        )
        stream.slow = error if stream.slow is None else (
            self.slow_decay * stream.slow + (1 - self.slow_decay) * error
        )
        stream.history.append(error)
        if len(stream.history) > self.history:
            stream.history.pop(0)

        # Before enough visits the two averages differ only because they started
        # together, which would read as progress that has not happened.
        return stream.progress if stream.visits >= self.warmup_visits else 0.0

    def progress(self, name: str) -> float:
        """The learning progress on stream ``name``; 0 for a stream never seen or not yet past its
        warm-up visits."""
        stream = self.streams.get(name)
        if stream is None or stream.visits < self.warmup_visits:
            return 0.0
        return stream.progress

    def reward(self, name: str, error: float) -> float:
        """The intrinsic reward for having engaged with this stream."""
        return self.observe(name, error)

    def best(self, candidates: Optional[List[str]] = None) -> Optional[str]:
        """The stream currently affording the most learning.

        Unvisited streams win outright: something never tried might be anything, and
        optimism under uncertainty is what stops it settling into a rut.
        """
        names = candidates if candidates is not None else list(self.streams)
        if not names:
            return None
        unseen = [n for n in names if n not in self.streams]
        if unseen:
            return unseen[0]
        return max(names, key=self.progress)

    def ranking(self, candidates: Optional[List[str]] = None) -> List[Tuple[str, float]]:
        """``(name, progress)`` for each candidate (every stream seen when None), the most learning
        first."""
        names = candidates if candidates is not None else list(self.streams)
        return sorted(((n, self.progress(n)) for n in names), key=lambda p: p[1], reverse=True)

    def is_noise(self, name: str, floor: float = 1e-4) -> bool:
        """High error that will not come down — worth recognizing and ignoring."""
        stream = self.streams.get(name)
        if stream is None or stream.visits < self.warmup_visits * 2:
            return False
        return stream.progress < floor and stream.error > 0.0

    def bored_with(self, name: str, floor: float = 1e-4) -> bool:
        """Nothing left to learn here, because it is already understood."""
        stream = self.streams.get(name)
        if stream is None or stream.visits < self.warmup_visits * 2:
            return False
        errors = stream.history
        typical = sum(errors) / len(errors) if errors else 0.0
        return stream.progress < floor and typical <= stream.error

    def state(self) -> Dict[str, object]:
        """The averages and visit count of every stream, for saving (the error history is not kept)."""
        return {
            "streams": {
                name: {"fast": s.fast, "slow": s.slow, "visits": s.visits}
                for name, s in self.streams.items()
            }
        }

    def load_state(self, state: Dict[str, object]) -> None:
        """Restore the streams ``state`` saved; streams it does not name are kept as they are."""
        for name, values in (state or {}).get("streams", {}).items():
            self.streams[name] = Stream(
                name=name,
                fast=values.get("fast"),
                slow=values.get("slow"),
                visits=int(values.get("visits", 0)),
            )

    def summary(self, limit: int = 10) -> Dict[str, object]:
        """What the dashboard shows: where attention is currently being repaid."""
        ranked = self.ranking()[:limit]
        return {
            "top": [{"stream": n, "progress": round(p, 6)} for n, p in ranked],
            "total_progress": round(sum(p for _, p in ranked), 6),
            "streams": len(self.streams),
        }
