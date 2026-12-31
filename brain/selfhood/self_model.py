"""The self-model: what the being knows about itself, accumulated over its life.

This is the module that answers "over time". Everything else in the self-system is a
signal computed in the moment; this is the part that *persists*, and persistence is the
difference between a system that has states and an entity that has a history.

Three things accumulate, and each is a different kind of self-knowledge:

**Autobiography.** Not episodes of the world, but episodes of the self: the moments
when something changed about it. Confusion that resolved, a capability that appeared, a
first encounter, a stretch where nothing was learned. These are written by the same
surprise-gated mechanism that writes world episodes, but tagged and kept separately —
because "what happened to me" and "what happened" are different questions, and a store
that conflates them cannot answer either.

**A capability model.** Per-domain running estimates of how well it does and how well
it *thinks* it does. This is what lets it say "I am poor at this" and be right, and it
is built from its own scored history, so it costs nothing to maintain and cannot be
flattered.

**Source memory.** Whether each thing it knows was perceived or was told to it. This is
reality monitoring, it is the classic self/other boundary, and it is the one component
here with a clean chance baseline — 50% for a two-way discrimination — which makes it
the cheapest honest test of whether a self/world distinction exists at all.

On the word "identity": the being is its history, not its weights. Weights are
replaced at every consolidation and change shape whenever the architecture does; the
autobiography survives both. So the self-model persists in its own file, is written far
more often than a checkpoint, and is explicitly versioned so a change to the brain does
not erase who it has been. A system that cannot remember being itself yesterday has no
"over time" to develop across, which is why this file exists before any of the
capability it is meant to track.

Nothing here claims the being *experiences* its history. It claims the being can
retrieve it, report it, and be scored on whether the report is true.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Union


from .interoception import InteroceptiveState

SCHEMA_VERSION = 1

# How a piece of knowledge arrived. The self/other boundary in its simplest form.
SOURCES = ("perceived", "told", "inferred", "replayed")


@dataclass
class SelfEpisode:
    """A moment when something about the being changed.

    ``state`` is the full interoceptive reading at the time, so a later self-report can
    be checked against what was actually true then rather than against a summary
    written by the same machinery being tested.
    """

    timestamp: float
    age_years: float
    kind: str                       # confusion | resolution | first | plateau | milestone
    text: str
    source: str = "perceived"
    state: Dict[str, float] = field(default_factory=dict)
    salience: float = 0.0

    def describe(self) -> str:
        """The episode on one line: local date and time, its age, its kind and what happened."""
        clock = time.strftime("%Y-%m-%d %H:%M", time.localtime(self.timestamp))
        return f"[{clock} · age {self.age_years:.2f}y · {self.kind}] {self.text}"


@dataclass
class Competence:
    """What it can do in one domain, and what it believes it can do.

    The gap between ``accuracy`` and ``believed`` is the per-domain calibration error,
    and it is the number that says whether self-knowledge is improving independently of
    whether the skill is.
    """

    domain: str
    attempts: int = 0
    correct: float = 0.0
    confidence_sum: float = 0.0
    error_sum: float = 0.0

    @property
    def accuracy(self) -> float:
        """The share of its attempts that were correct; 0 before the first."""
        return self.correct / self.attempts if self.attempts else 0.0

    @property
    def believed(self) -> float:
        """Its mean confidence over its attempts: how good it thinks it is; 0 before the first."""
        return self.confidence_sum / self.attempts if self.attempts else 0.0

    @property
    def overconfidence(self) -> float:
        """Positive means it thinks it is better than it is."""
        return self.believed - self.accuracy

    def observe(self, correct: float, confidence: float, error: float = 0.0) -> None:
        """Count one scored attempt: whether it was correct, how confident it was, and its error."""
        self.attempts += 1
        self.correct += float(correct)
        self.confidence_sum += float(confidence)
        self.error_sum += float(error)


class SelfModel:
    """Everything the being has learned about itself, persisted across its life."""

    def __init__(self, capacity: int = 20_000, born: Optional[float] = None):
        self.schema = SCHEMA_VERSION
        self.born = born if born is not None else time.time()
        self.capacity = capacity
        self.autobiography: List[SelfEpisode] = []
        self.competence: Dict[str, Competence] = {}
        # Provenance for retrievable knowledge: episode key -> how it arrived.
        self.provenance: Dict[str, str] = {}
        self.sessions = 0
        self.total_experience_seconds = 0.0
        # A trace of the headline self-measures over the life, for the longitudinal
        # view. Sampled rather than continuous — the point is the trajectory.
        self.history: List[Dict[str, float]] = []

    # ------------------------------------------------------------ autobiography
    def __len__(self) -> int:
        return len(self.autobiography)

    @property
    def age_seconds(self) -> float:
        """Wall-clock seconds since the life began (``born``)."""
        return max(time.time() - self.born, 0.0)

    def remember_self(
        self,
        kind: str,
        text: str,
        state: Optional[InteroceptiveState] = None,
        age_years: float = 0.0,
        source: str = "perceived",
        salience: float = 0.0,
        timestamp: Optional[float] = None,
    ) -> SelfEpisode:
        """Record a moment when something about the being changed."""
        episode = SelfEpisode(
            timestamp=time.time() if timestamp is None else timestamp,
            age_years=age_years,
            kind=kind,
            text=text,
            source=source,
            state=state.as_dict() if state is not None else {},
            salience=salience,
        )
        self.autobiography.append(episode)
        if len(self.autobiography) > self.capacity:
            # Drop the least salient from the middle of the record rather than the
            # oldest. The earliest episodes are what makes the history *its* history,
            # and a first encounter is not made less significant by being old.
            keep_early = self.autobiography[:64]
            rest = sorted(self.autobiography[64:], key=lambda e: -e.salience)
            trimmed = sorted(rest[: self.capacity - 64], key=lambda e: e.timestamp)
            self.autobiography = keep_early + trimmed
        return episode

    def recent(self, limit: int = 10, kind: str = "") -> List[SelfEpisode]:
        """The last ``limit`` self-episodes, of ``kind`` only when one is given."""
        episodes = [e for e in self.autobiography if not kind or e.kind == kind]
        return episodes[-limit:]

    def first_encounter(self, needle: str) -> Optional[SelfEpisode]:
        """The earliest self-episode mentioning something — "when did I first...?"."""
        needle = needle.lower()
        for episode in self.autobiography:
            if needle in episode.text.lower():
                return episode
        return None

    # --------------------------------------------------------------- competence
    def observe_outcome(
        self, domain: str, correct: float, confidence: float, error: float = 0.0
    ) -> None:
        """Record one scored attempt. This is how the capability model is built."""
        entry = self.competence.setdefault(domain, Competence(domain))
        entry.observe(correct, confidence, error)

    def capability_report(self) -> str:
        """What it would say if asked what it is good and bad at.

        Ordered worst-first, because the useful thing for a being to know about itself
        is where it fails.
        """
        entries = [c for c in self.competence.values() if c.attempts >= 20]
        if not entries:
            return "Not enough attempts yet at anything to say what it is good at."
        entries.sort(key=lambda c: c.accuracy)
        lines = []
        for entry in entries:
            drift = entry.overconfidence
            note = (
                " (overconfident here)" if drift > 0.1
                else " (underconfident here)" if drift < -0.1
                else ""
            )
            lines.append(
                f"{entry.domain}: {entry.accuracy:.0%} correct over {entry.attempts}"
                f"{note}"
            )
        return "; ".join(lines)

    def weakest(self) -> Optional[str]:
        """The domain it does worst in, among those with at least 20 attempts; None before any."""
        entries = [c for c in self.competence.values() if c.attempts >= 20]
        return min(entries, key=lambda c: c.accuracy).domain if entries else None

    # ------------------------------------------------------------- source memory
    def attribute(self, key: str, source: str) -> None:
        """Record how a piece of knowledge arrived."""
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}, got {source!r}")
        self.provenance[key] = source

    def source_of(self, key: str) -> Optional[str]:
        """How the knowledge kept under ``key`` arrived (one of ``SOURCES``); None if unrecorded."""
        return self.provenance.get(key)

    # -------------------------------------------------------------- longitudinal
    def record_measures(self, measures: Dict[str, float], age_years: float = 0.0) -> None:
        """Append one longitudinal sample of the headline self-measures."""
        row = {"timestamp": time.time(), "age_years": age_years}
        row.update({k: float(v) for k, v in measures.items()})
        self.history.append(row)

    def trajectory(self, metric: str) -> List[float]:
        """The recorded values of ``metric`` over the life, oldest first."""
        return [row[metric] for row in self.history if metric in row]

    def improving(self, metric: str, window: int = 5) -> Optional[bool]:
        """Is this measure rising over the recent record? None if too little data.

        The question the whole project turns on — is self-modelling deepening, or has
        it plateaued — asked of one number at a time.
        """
        values = self.trajectory(metric)
        if len(values) < window * 2:
            return None
        earlier = sum(values[-window * 2 : -window]) / window
        later = sum(values[-window:]) / window
        return later > earlier

    # -------------------------------------------------------------- self-report
    def describe(self, state: Optional[InteroceptiveState] = None) -> str:
        """An account of how it is and who it has been, as measured data (third person, never
        first-person sentences written for it).

        This is a *rendering of measured values*, not a generated introspection. That
        distinction is the whole design: the string produced here is ground truth, and
        ``brain/eval/selfhood.py`` scores the being's own generated self-reports
        against it. If the being were allowed to write this too, the test would be the
        model grading itself.
        """
        parts = []
        if state is not None:
            parts.append(f"Right now: {state.describe()}.")
        days = self.age_seconds / 86_400
        parts.append(
            f"Running for {days:.1f} days across {self.sessions} sessions; "
            f"{len(self.autobiography)} episodes in its autobiography."
        )
        if self.competence:
            parts.append(self.capability_report() + ".")
        recent = self.recent(3)
        if recent:
            parts.append("Lately: " + "; ".join(e.text for e in recent) + ".")
        return " ".join(parts)

    # ------------------------------------------------------------- persistence
    def state(self) -> Dict[str, object]:
        """Everything it knows about itself, as JSON-ready data."""
        return {
            "schema": self.schema,
            "born": self.born,
            "capacity": self.capacity,
            "sessions": self.sessions,
            "total_experience_seconds": self.total_experience_seconds,
            "autobiography": [asdict(e) for e in self.autobiography],
            "competence": {k: asdict(v) for k, v in self.competence.items()},
            "provenance": dict(self.provenance),
            "history": list(self.history),
        }

    def load_state(self, state: Dict[str, object]) -> None:
        """Restore what ``state`` holds. Refuses (``ValueError``) a record written by a newer schema
        rather than silently drop what it does not know."""
        state = state or {}
        version = int(state.get("schema", 0))
        if version > SCHEMA_VERSION:
            raise ValueError(
                f"self-model was written by a newer schema (v{version} > v{SCHEMA_VERSION}); "
                "refusing to load rather than silently dropping fields"
            )
        self.born = float(state.get("born", self.born))
        self.capacity = int(state.get("capacity", self.capacity))
        self.sessions = int(state.get("sessions", 0))
        self.total_experience_seconds = float(state.get("total_experience_seconds", 0.0))
        self.autobiography = [SelfEpisode(**e) for e in state.get("autobiography", [])]
        self.competence = {
            k: Competence(**v) for k, v in (state.get("competence", {}) or {}).items()
        }
        self.provenance = dict(state.get("provenance", {}) or {})
        self.history = list(state.get("history", []) or [])

    def save(self, path: Union[str, Path]) -> None:
        """Atomic JSON. Readable on purpose — the life should be inspectable by eye.

        JSON rather than a tensor pickle because this file must outlive every
        architecture change the brain goes through. A checkpoint is disposable; this
        is not.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.state(), indent=1), encoding="utf-8")
        temporary.replace(path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "SelfModel":
        """The self-model saved at ``path``."""
        model = cls()
        model.load_state(json.loads(Path(path).read_text(encoding="utf-8")))
        return model

    @classmethod
    def load_or_new(cls, path: Optional[Union[str, Path]]) -> "SelfModel":
        """Continue a life if there is one, otherwise begin one."""
        if path is not None and Path(path).exists():
            model = cls.load(path)
            model.sessions += 1
            return model
        return cls()


class SelfNarrator:
    """Decides when something is worth remembering about oneself.

    Without a gate the autobiography fills with every step and the record of a life
    becomes a log file. The gate fires on *changes of state* rather than on states:
    becoming confused, stopping being confused, encountering something for the first
    time, and going a long while without learning anything. Those are the four things a
    person would actually report about a stretch of time.
    """

    def __init__(
        self,
        confusion_threshold: float = 0.35,
        resolution_threshold: float = 0.65,
        plateau_steps: int = 500,
        novelty_threshold: float = 0.8,
    ):
        self.confusion_threshold = confusion_threshold
        self.resolution_threshold = resolution_threshold
        self.plateau_steps = plateau_steps
        self.novelty_threshold = novelty_threshold
        self.confused = False
        self.steps_without_progress = 0
        self.seen_domains: set = set()

    def observe(
        self, state: InteroceptiveState, domain: str = "", age_years: float = 0.0
    ) -> Optional[Dict[str, object]]:
        """Return a self-episode to write, or None. Call every step; it is cheap."""
        event: Optional[Dict[str, object]] = None

        if state.learning_progress > 0.02:
            self.steps_without_progress = 0
        else:
            self.steps_without_progress += 1

        if domain and domain not in self.seen_domains:
            self.seen_domains.add(domain)
            event = {
                "kind": "first",
                "text": f"first time with {domain}",
                "salience": 0.8,
            }
        elif not self.confused and state.confidence < self.confusion_threshold \
                and state.surprise > self.novelty_threshold:
            self.confused = True
            event = {
                "kind": "confusion",
                "text": f"lost the thread{' of ' + domain if domain else ''} — "
                        f"confidence {state.confidence:.2f}, surprise {state.surprise:.2f}",
                "salience": float(1.0 - state.confidence),
            }
        elif self.confused and state.confidence > self.resolution_threshold:
            self.confused = False
            event = {
                "kind": "resolution",
                "text": f"got it back{' with ' + domain if domain else ''} — "
                        f"confidence {state.confidence:.2f}",
                "salience": float(state.confidence),
            }
        elif self.steps_without_progress >= self.plateau_steps:
            self.steps_without_progress = 0
            event = {
                "kind": "plateau",
                "text": f"a long stretch{' of ' + domain if domain else ''} without "
                        f"learning anything",
                "salience": 0.4,
            }

        if event is not None:
            event["state"] = state
            event["age_years"] = age_years
        return event

    def state(self) -> Dict[str, object]:
        """Whether it is confused, how long it has gone without learning, and the domains it has met."""
        return {
            "confused": self.confused,
            "steps_without_progress": self.steps_without_progress,
            "seen_domains": sorted(self.seen_domains),
        }

    def load_state(self, state: Dict[str, object]) -> None:
        """Restore what ``state`` saved; missing entries start fresh."""
        state = state or {}
        self.confused = bool(state.get("confused", False))
        self.steps_without_progress = int(state.get("steps_without_progress", 0))
        self.seen_domains = set(state.get("seen_domains", []))
