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
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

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
    # Embodiment (``brain/selfhood/body.py``): how much of the body it knows it can use
    # right now. 1.0 is whole — every part it knows is there and usable — which is
    # also what a brain on one machine always reads, and what training feeds.
    "parts_available",       # usable parts over known parts
    "compute_available",     # usable cores and GPU memory over known ones
    # Introspection (``brain/selfhood/introspection.py``): its own learned sense that
    # something is off in how this moment was processed — the probability, read from
    # its state after the moment, that a stream entering its workspace was disturbed.
    # Not measured like the rest: it is a head's output, and whether it means anything
    # is exactly what the injection test in ``brain/eval/awareness.py`` measures.
    "disturbance",
    # >>> embodiment: its body in a world (``world/api.py`` ``Body``,
    # ``brain/embodiment/``). Neutral — fed, rested, comfortable, unhurt, well — when it
    # has none, which is what training without a world feeds and what an older carried
    # state is widened with; their columns start at zero, so they change nothing until
    # a body is felt.
    *("energy", "rest", "warmth", "pain", "health"),
    # <<< embodiment
)

CHANNEL_INDEX: Dict[str, int] = {name: i for i, name in enumerate(CHANNELS)}

#: Channels that are 1.0 when nothing is known to be missing: what training feeds them
#: (a trained brain has only ever perceived itself whole) and what an older carried
#: state is widened with. Every other channel's neutral value is its dataclass default.
WHOLE = ("parts_available", "compute_available")
# >>> embodiment: the world body's channels and their neutral (bodiless) values.
WORLD_BODY = {"energy": 1.0, "rest": 1.0, "warmth": 0.5, "pain": 0.0, "health": 1.0}
# <<< embodiment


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
    parts_available: float = 1.0
    compute_available: float = 1.0
    disturbance: float = 0.0
    # >>> embodiment
    energy: float = 1.0
    rest: float = 1.0
    warmth: float = 0.5
    pain: float = 0.0
    health: float = 1.0
    # <<< embodiment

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
        """The state in the first row of ``tensor`` ``(..., len(CHANNELS))``."""
        flat = tensor.detach().float().reshape(-1, len(CHANNELS))[0].tolist()
        return cls(**{name: flat[i] for i, name in enumerate(CHANNELS)})

    def as_dict(self) -> Dict[str, float]:
        """Every channel's value, by name."""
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
        if self.parts_available < 1.0 or self.compute_available < 1.0:
            # Said only when something is missing: whole is the unremarkable case.
            parts.append(f"part of its body unavailable (parts {self.parts_available:.2f}, "
                         f"compute {self.compute_available:.2f})")
        if self.disturbance >= 0.5:
            # Said only when it is more likely than not: a sense that something in
            # how this moment was processed is off.
            parts.append(f"something in its processing feels off ({self.disturbance:.2f})")
        # >>> embodiment: said only when the world body is off its neutral state
        for felt, low, word in (("energy", 0.5, "hungry"), ("rest", 0.5, "weary"),
                                ("health", 0.7, "unwell")):
            if getattr(self, felt) < low:
                parts.append(f"{word} ({felt} {getattr(self, felt):.2f})")
        if abs(self.warmth - 0.5) > 0.2:
            parts.append(f"{'cold' if self.warmth < 0.5 else 'hot'} (warmth {self.warmth:.2f})")
        if self.pain > 0.1:
            parts.append(f"in pain ({self.pain:.2f})")
        # <<< embodiment
        return "; ".join(parts)


def widen(state: torch.Tensor) -> torch.Tensor:
    """A carried interoceptive state from before channels were appended, made current.

    Channels are append-only, so an older state's columns are this one's first columns;
    each missing channel is filled with its neutral value (1.0 for ``WHOLE``, the
    dataclass default otherwise). A state that is already current is returned as is.
    Wider than current is an error: it was written by a newer channel list.
    """
    width = state.shape[-1]
    if width == len(CHANNELS):
        return state
    if width > len(CHANNELS):
        raise ValueError(f"interoceptive state has {width} channels; this brain knows "
                         f"{len(CHANNELS)} — it was written by a newer one")
    neutral = InteroceptiveState().to_tensor(1, state.device, state.dtype)[0]
    grown = neutral.expand(*state.shape[:-1], len(CHANNELS)).clone()
    grown[..., :width] = state
    return grown


def _grown_linear(inputs: int, appended: int, dim: int) -> nn.Linear:
    """``nn.Linear(inputs, dim)`` whose last ``appended`` input columns are zero, and
    whose other weights are drawn exactly as ``nn.Linear(inputs - appended, dim)``'s
    would be (same fan-in, same random draws)."""
    layer = nn.Linear(inputs - appended, dim)
    if appended:
        weight = layer.weight.detach()
        layer.weight = nn.Parameter(torch.cat([weight, weight.new_zeros(dim, appended)], 1))
        layer.in_features = inputs
    return layer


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
    # Each group's list is append-only too: a checkpoint's projection columns are
    # indexed by it, and ``brain.checkpoint.migrate_interoception`` grows an older
    # projection by zero columns for the channels appended since. Embodiment joined
    # "condition" — how tired, how old, how much of its body it has — rather than
    # becoming a sixth token, so the workspace keeps its shape. So did the sense that
    # its processing is disturbed: the condition its processing is in.
    GROUPS: Dict[str, Sequence[str]] = {
        "certainty": ("confidence", "memory_margin", "progress_error"),
        "novelty": ("surprise", "surprise_trend", "familiarity", "time_since_boundary"),
        "progress": ("learning_progress", "expected_progress", "curiosity_drive", "boredom_drive"),
        "affect": ("valence", "arousal", "control"),
        "condition": ("sleep_pressure", "age_fraction", "parts_available", "compute_available",
                      "disturbance",
                      *("energy", "rest", "warmth", "pain", "health")),   # embodiment
    }
    # How many channels each group gained after brains had been trained on it. Their
    # input columns start at zero — in a new brain exactly as in a migrated one — and
    # everything else is initialized as before, with the same random draws, so adding
    # a channel changes no existing weight of any brain, new or old.
    # Appended to "condition" after the original layout: the body schema's 2, introspection's
    # disturbance, then the world body's 5 (embodiment) — in that order, so a checkpoint
    # from any earlier layout widens by zero columns at the end.
    APPENDED: Dict[str, int] = {"condition": 2 + 1 + 5}

    def __init__(self, dim: int, dropout: float = 0.0):
        super().__init__()
        self.groups = list(self.GROUPS)
        self.projections = nn.ModuleDict(
            {
                name: nn.Sequential(
                    _grown_linear(len(channels), self.APPENDED.get(name, 0), dim),
                    nn.GELU(), nn.Linear(dim, dim),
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
        """How many tokens it hands the workspace: one per channel group."""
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
    #: Channels whose usual value is kept beside them (``track``), the channel itself left as it
    #: is: how sure it usually is is what being unsure is told against (``report.truths``).
    TRACKED = ("confidence",)
    #: How far one value moves the usual value of a ``TRACKED`` channel toward itself.
    USUAL_STEP = 0.01

    def __init__(self, momentum: float = 0.99, warmup: int = 32):
        self.momentum = momentum
        self.warmup = warmup
        self.steps = 0
        self._mean: Dict[str, float] = {}
        self._second: Dict[str, float] = {}
        self._usual: Dict[str, float] = {}          # ``TRACKED`` channels' usual values
        self._seen: Dict[str, int] = {}             # values ``track`` has taken in, per channel
        self._previous_surprise: Optional[float] = None
        self.since_boundary = 0

    def usual(self, name: str) -> Optional[float]:
        """Channel ``name``'s usual value (one of ``TRACKED``), as ``track`` has taken it in: the value
        it has lately been above as often as below; None before it has taken in ``warmup`` values."""
        if self._seen.get(name, 0) < self.warmup:
            return None
        return self._usual.get(name)

    def track(self, name: str, value: float) -> None:
        """Take ``value`` into channel ``name``'s usual value (``usual``): a running median, moved
        ``USUAL_STEP`` toward each value (a mean would sit above most of a skewed channel's values:
        its felt confidence was below its mean in two moments of three). The trainer gives it the
        felt confidence of each lived moment it says how it is in (``LifespanTrainer._self_report``),
        so unsure is less sure than it usually is there; what it feels reading a book is another
        matter."""
        usual = self._usual.get(name)
        if usual is None:
            self._usual[name] = float(value)
        elif value != usual:
            self._usual[name] = usual + (self.USUAL_STEP if value > usual else -self.USUAL_STEP)
        self._seen[name] = self._seen.get(name, 0) + 1

    def rows(self, name: str, values: "torch.Tensor") -> Optional["torch.Tensor"]:
        """``values`` ``[B]`` scaled against channel ``name``'s running mean and spread as
        ``_normalize`` does, row by row, the statistics left as they are; None before they mean
        anything (the warm-up)."""
        mean, second = self._mean.get(name), self._second.get(name)
        if mean is None or self.steps < self.warmup:
            return None
        variance = max(second - mean ** 2, 1e-8)
        return 0.5 * (1.0 + torch.tanh((values.float() - mean) / math.sqrt(variance) / 2.0))

    def _normalize(self, name: str, value: float) -> float:
        """``value`` scaled against channel ``name``'s running mean and spread and squashed to [0, 1]
        (0.5 is ordinary), after the running statistics take it in. 0.5 until the warm-up is over,
        while the statistics mean little yet."""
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
        embodiment: Optional[Dict[str, float]] = None,
        disturbance: float = 0.0,
    ) -> InteroceptiveState:
        """Record one moment and return the state the workspace will perceive.

        ``embodiment`` is the body schema's reading this moment (``Body.channels``:
        ``parts_available``, ``compute_available``), given in conversation. Training
        gives none and the channels read whole (1.0): a training run is one body that
        does not change under it, and a checkpoint trained so loads and runs unchanged.

        ``disturbance`` is the introspective head's probability that this moment's
        processing was disturbed (``SelfSystem.observe``), clamped to [0, 1].
        """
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
            **_embodied(embodiment),
            disturbance=_unit(disturbance),
        )

    def state(self) -> Dict[str, object]:
        """The running scales and counters, for saving."""
        return {
            "steps": self.steps,
            "mean": dict(self._mean),
            "second": dict(self._second),
            "usual": dict(self._usual),
            "seen": dict(self._seen),
            "previous_surprise": self._previous_surprise,
            "since_boundary": self.since_boundary,
        }

    def load_state(self, state: Dict[str, object]) -> None:
        """Restore what ``state`` saved; missing entries start fresh."""
        state = state or {}
        self.steps = int(state.get("steps", 0))
        self._mean = dict(state.get("mean", {}))
        self._second = dict(state.get("second", {}))
        self._usual = {name: float(value) for name, value in dict(state.get("usual", {})).items()}
        self._seen = {name: int(count) for name, count in dict(state.get("seen", {})).items()}
        self._previous_surprise = state.get("previous_surprise")
        self.since_boundary = int(state.get("since_boundary", 0))


def _unit(value: float) -> float:
    """A probability as a channel: clamped to [0, 1], 0 when it is not a number."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    return min(max(value, 0.0), 1.0) if value == value else 0.0


def _embodied(embodiment: Optional[Dict[str, float]]) -> Dict[str, float]:
    """The embodiment channels from a body reading, each clamped to [0, 1]; whole when
    there is no reading (and the world body neutral when it has none)."""
    out = {}
    neutral = {**{name: 1.0 for name in WHOLE}, **WORLD_BODY}      # embodiment
    for name, default in neutral.items():
        value = (embodiment or {}).get(name, default)
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = default
        out[name] = min(max(value if value == value else default, 0.0), 1.0)
    return out
