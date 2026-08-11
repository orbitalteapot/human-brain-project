"""Interoception: the brain's own state, made perceivable.

This is the load-bearing module of the whole self-system, and the argument for it is
narrow and concrete.

The workspace already attends over vision, hearing, language and recalled episodes as
separate token streams. It has a slot for interoceptive input too — ``Thalamus`` exists
precisely to relay it. That slot has always been fed a vector of **literal zeros**:
``brain/data/media.py`` builds ``torch.zeros(...)`` for ``sensors`` and every other
path does the same. The relay's first-layer weights consequently receive exactly zero
gradient for the entire run, which the audit confirmed by measurement. The being has an
interoceptive pathway wired to nothing.

Filling it is what makes self-directed attention mechanically possible. A system whose
own state is not among the things it can attend to cannot attend to its own state, and
no amount of training fixes that — it is missing an input, not missing a skill. Once
the channel carries real signal, "how confident am I" and "what do I see" are answered
by the same attention over the same workspace, which is the cheapest honest version of
self-modelling available.

**Every channel here is measured, not learned.** They are quantities the system already
computes for other reasons — prediction error, learning progress, retrieval margin,
drive levels — routed back to where they can be perceived. That matters for honesty: a
learned "self vector" would be unfalsifiable, whereas these can be checked against the
values they claim to represent, and ``brain/eval/selfhood.py`` does exactly that.

Nothing here asserts the being *feels* any of it. These are the signals a system would
need in order to report on itself accurately, and whether its reports track them is an
empirical question with a number attached.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn

# Channel order is fixed and persisted: a checkpoint's Thalamus weights are indexed by
# it, so inserting a channel in the middle would silently re-map every learned column.
# Append only.
CHANNELS: Sequence[str] = (
    "surprise",              # world-model prediction error, normalized
    "surprise_trend",        # rising or falling — the derivative curiosity cares about
    "learning_progress",     # how fast error is falling on what it is attending to
    "expected_progress",     # what it predicted that progress would be
    "progress_error",        # expected minus actual: a metacognitive residual
    "confidence",            # its own estimate that its current answer is right
    "memory_margin",         # top-1 minus top-2 episodic similarity — recall certainty
    "familiarity",           # best episodic similarity — have I been here before
    "valence",               # core affect: good/bad
    "arousal",               # core affect: activation
    "control",               # did my own attention change what happened
    "curiosity_drive",       # hypothalamic drives, carried through
    "boredom_drive",
    "sleep_pressure",
    "time_since_boundary",   # how long since an episode closed, log-compressed
    "age_fraction",          # where it is in its development
)

CHANNEL_INDEX: Dict[str, int] = {name: i for i, name in enumerate(CHANNELS)}


@dataclass
class InteroceptiveState:
    """One moment of self-measurement, in natural units.

    Kept as a plain dataclass rather than a tensor so it can be logged, persisted,
    compared against the being's own verbal report, and read by a human. The tensor
    form is derived by :meth:`to_tensor`.
    """

    surprise: float = 0.0
    surprise_trend: float = 0.0
    learning_progress: float = 0.0
    expected_progress: float = 0.0
    progress_error: float = 0.0
    confidence: float = 0.5
    memory_margin: float = 0.0
    familiarity: float = 0.0
    valence: float = 0.0
    arousal: float = 0.0
    control: float = 0.0
    curiosity_drive: float = 0.0
    boredom_drive: float = 0.0
    sleep_pressure: float = 0.0
    time_since_boundary: float = 0.0
    age_fraction: float = 0.0

    def to_tensor(
        self, batch: int = 1, device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """``[batch, len(CHANNELS)]``, every row identical."""
        values = [float(getattr(self, name)) for name in CHANNELS]
        row = torch.tensor(values, device=device, dtype=dtype)
        return row.unsqueeze(0).expand(batch, -1).contiguous()

    @classmethod
    def from_tensor(cls, tensor: torch.Tensor) -> "InteroceptiveState":
        flat = tensor.detach().float().reshape(-1, len(CHANNELS))[0].tolist()
        return cls(**{name: flat[i] for i, name in enumerate(CHANNELS)})

    def as_dict(self) -> Dict[str, float]:
        return {name: float(getattr(self, name)) for name in CHANNELS}

    def describe(self) -> str:
        """A plain-language rendering of the current state.

        Used two ways, and the difference matters. As a *prompt*, it lets the being
        answer questions about itself from measured values rather than from a guess.
        As a *reference*, it is the ground truth its unprompted self-reports are
        scored against in ``brain/eval/selfhood.py`` — which is how confabulation is
        caught: a report that does not track these numbers is a report about nothing.
        """
        def band(value: float, low: str, mid: str, high: str) -> str:
            return low if value < 0.33 else (mid if value < 0.66 else high)

        parts = [
            f"confidence {band(self.confidence, 'low', 'moderate', 'high')} "
            f"({self.confidence:.2f})",
            f"surprise {band(min(self.surprise, 1.0), 'low', 'moderate', 'high')} "
            f"({self.surprise:.2f})",
            f"familiarity {band(self.familiarity, 'unfamiliar', 'partly familiar', 'familiar')} "
            f"({self.familiarity:.2f})",
        ]
        if self.learning_progress > 0.01:
            parts.append(f"learning ({self.learning_progress:.3f})")
        elif self.boredom_drive > 0.5:
            parts.append("bored")
        parts.append(f"valence {self.valence:+.2f}, arousal {self.arousal:.2f}")
        if self.sleep_pressure > 0.7:
            parts.append("tired")
        return "; ".join(parts)


class InteroceptiveEncoder(nn.Module):
    """Measured self-state to workspace tokens.

    Several tokens rather than one. A single vector would force the workspace to
    attend to "how I am" as an undifferentiated lump, when the useful queries are
    specific — *how sure am I*, *is this new*, *am I getting anywhere*. Grouping the
    channels lets attention pick out the one that matters for the current question,
    which is the same argument that put object slots and word tokens in the workspace
    separately instead of pooling them.
    """

    # Which channels form each token. Grouped by what a question would ask about.
    GROUPS: Dict[str, Sequence[str]] = {
        "certainty": ("confidence", "memory_margin", "progress_error"),
        "novelty": ("surprise", "surprise_trend", "familiarity", "time_since_boundary"),
        "progress": ("learning_progress", "expected_progress", "curiosity_drive", "boredom_drive"),
        "affect": ("valence", "arousal", "control"),
        "condition": ("sleep_pressure", "age_fraction"),
    }

    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.groups = list(self.GROUPS)
        self.projections = nn.ModuleDict(
            {
                name: nn.Sequential(
                    nn.Linear(len(channels), dim), nn.GELU(), nn.Linear(dim, dim)
                )
                for name, channels in self.GROUPS.items()
            }
        )
        self.token_embedding = nn.Parameter(torch.randn(len(self.GROUPS), dim) * 0.02)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.indices = {
            name: [CHANNEL_INDEX[c] for c in channels]
            for name, channels in self.GROUPS.items()
        }

    @property
    def num_tokens(self) -> int:
        return len(self.GROUPS)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """``[B, len(CHANNELS)]`` to ``[B, num_tokens, dim]``."""
        if state.shape[-1] != len(CHANNELS):
            raise ValueError(
                f"interoceptive state has {state.shape[-1]} channels, expected {len(CHANNELS)}"
            )
        tokens = []
        for position, name in enumerate(self.groups):
            columns = state[..., self.indices[name]]
            projected = self.projections[name](columns)
            tokens.append(projected + self.token_embedding[position].to(projected.dtype))
        return self.dropout(self.norm(torch.stack(tokens, dim=1)))


class InteroceptiveMonitor:
    """Assembles the measured state each step, and keeps the running scales.

    Raw prediction error has no natural scale — it depends on model width, on what is
    being predicted, and it shrinks over a lifetime of training. Feeding it in raw
    would make "surprised" mean something different at age one and age twelve. Each
    channel that needs it is therefore normalized against its own running mean and
    spread, so *surprising* always means "surprising relative to how this usually
    goes", which is the only reading under which the word is stable across development.
    """

    NORMALIZED = ("surprise", "learning_progress", "expected_progress")

    def __init__(self, momentum: float = 0.99, warmup: int = 32):
        self.momentum = momentum
        self.warmup = warmup
        self.steps = 0
        self._mean: Dict[str, float] = {}
        self._second: Dict[str, float] = {}
        self._previous_surprise: Optional[float] = None
        self.since_boundary = 0

    def _normalize(self, name: str, value: float) -> float:
        mean = self._mean.get(name)
        second = self._second.get(name)
        if mean is None:
            self._mean[name], self._second[name] = value, value * value
            return 0.5
        self._mean[name] = self.momentum * mean + (1 - self.momentum) * value
        self._second[name] = self.momentum * second + (1 - self.momentum) * value * value
        variance = max(self._second[name] - self._mean[name] ** 2, 1e-8)
        z = (value - self._mean[name]) / math.sqrt(variance)
        if self.steps < self.warmup:
            return 0.5
        # Squash to [0, 1] so every channel shares a range and no single one can
        # dominate the projection by magnitude alone.
        return float(0.5 * (1.0 + math.tanh(z / 2.0)))

    def observe(
        self,
        *,
        surprise: float = 0.0,
        learning_progress: float = 0.0,
        expected_progress: float = 0.0,
        confidence: float = 0.5,
        memory_margin: float = 0.0,
        familiarity: float = 0.0,
        valence: float = 0.0,
        arousal: float = 0.0,
        control: float = 0.0,
        drives: Optional[Sequence[float]] = None,
        age_fraction: float = 0.0,
        boundary: bool = False,
    ) -> InteroceptiveState:
        """Record one moment and return the state the workspace will perceive."""
        self.steps += 1
        self.since_boundary = 0 if boundary else self.since_boundary + 1

        normalized_surprise = self._normalize("surprise", float(surprise))
        trend = 0.0
        if self._previous_surprise is not None:
            trend = float(0.5 * (1.0 + math.tanh(4.0 * (normalized_surprise - self._previous_surprise))))
        self._previous_surprise = normalized_surprise

        drive_values = list(drives) if drives is not None else [0.0, 0.0, 0.0]
        drive_values += [0.0] * (3 - len(drive_values))

        return InteroceptiveState(
            surprise=normalized_surprise,
            surprise_trend=trend,
            learning_progress=self._normalize("learning_progress", float(learning_progress)),
            expected_progress=self._normalize("expected_progress", float(expected_progress)),
            # Signed on purpose: whether it over- or under-estimated its own progress
            # is the metacognitive quantity, and an absolute value would discard it.
            progress_error=float(expected_progress - learning_progress),
            confidence=float(confidence),
            memory_margin=float(memory_margin),
            familiarity=float(familiarity),
            valence=float(valence),
            arousal=float(arousal),
            control=float(control),
            curiosity_drive=float(drive_values[0]),
            boredom_drive=float(drive_values[1]),
            sleep_pressure=float(drive_values[2]),
            time_since_boundary=float(math.tanh(self.since_boundary / 32.0)),
            age_fraction=float(age_fraction),
        )

    def state(self) -> Dict[str, object]:
        return {
            "steps": self.steps,
            "mean": dict(self._mean),
            "second": dict(self._second),
            "previous_surprise": self._previous_surprise,
            "since_boundary": self.since_boundary,
        }

    def load_state(self, state: Dict[str, object]) -> None:
        state = state or {}
        self.steps = int(state.get("steps", 0))
        self._mean = dict(state.get("mean", {}))
        self._second = dict(state.get("second", {}))
        self._previous_surprise = state.get("previous_surprise")
        self.since_boundary = int(state.get("since_boundary", 0))
