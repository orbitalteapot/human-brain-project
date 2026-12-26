"""The developmental curriculum: what can be learned, and from what, at each age.

Two things advance together as the being ages: which objectives are active, and which
corpora it is fed. A one-year-old gets video and speech and does no reading; a
twelve-year-old is mostly reading. Gates ramp rather than switch, so nothing arrives as
a discontinuity in the loss.

Age is driven by **experience actually consumed**, not by step count. The previous
version added a fixed 3600 simulated seconds per optimizer step, which meant the whole
curriculum shifted when the batch size or the GPU changed — an eighteen-year-old on one
machine had seen three times as much as one on another.

Gates that read zero are not merely down-weighted, they are *skipped*: a module whose
gate is closed should not run a forward and backward pass to produce a gradient of
exactly zero while weight decay quietly erodes it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from . import modalities
from .config import Config

# Objectives, and the age window over which each fades in. Every one of them is about
# taking something in or writing it down; there is no gate for speaking, because there
# is nothing in this brain that speaks.
GATES = ("vision", "audio", "grounding", "hearing", "reading", "dialogue", "teacher")


@dataclass(frozen=True)
class Stage:
    """One developmental stage: its name, the age (in simulated years) it starts at, its corpus diet
    (relative weights per corpus) and what happens in it."""

    name: str
    start_years: float
    diet: Dict[str, float]
    description: str


# Diets are relative weights over corpora; the sampler normalizes them.
#
# Media carries the whole arc. An earlier version let it fall to a quarter of the diet
# by adolescence, which made sense when video was a supplementary corpus beside
# Gutenberg. It is wrong for the thing this is built for: a first-person recording of a
# life. A person does not stop seeing and hearing at twelve, and the recording does not
# stop either. Text is *added* as reading develops rather than displacing the senses.
#
# The ages are developmental, not arbitrary. Vision and hearing work from birth;
# grounding words to things starts around one; reading is a schooled skill that arrives
# years later; and the long stretch after eighteen is mostly consolidation rather than
# new faculties — which is exactly what the sleep cycle does with it.
STAGES: List[Stage] = [
    Stage("perception", 0.0, {"media": 0.85, "speech": 0.15},
          "See, hear, segment objects, predict. No language at all."),
    Stage("words", 1.0, {"media": 0.70, "speech": 0.30},
          "First words: grounding and hearing begin."),
    Stage("conversation", 3.0, {"media": 0.55, "speech": 0.35, "text": 0.10},
          "Hearing at full weight; turn-taking, answered in writing."),
    Stage("reading", 6.0, {"media": 0.45, "speech": 0.25, "text": 0.30},
          "Written language, while the senses keep running."),
    Stage("integration", 12.0, {"media": 0.40, "speech": 0.20, "text": 0.40},
          "Everything at full weight, longer context, dialogue."),
    Stage("maturity", 18.0, {"media": 0.40, "speech": 0.20, "text": 0.40},
          "No new faculties: breadth, consolidation, and a life that keeps arriving."),
]

# (start, full) in simulated years for each gate's ramp.
_RAMPS = {
    "vision": (0.0, 0.0),
    "audio": (0.0, 0.0),
    "grounding": (1.0, 3.0),
    "hearing": (1.0, 3.0),
    "reading": (6.0, 9.0),
    "dialogue": (3.0, 6.0),
    # Open from birth, unlike reading. Reading is a schooled skill and waits for
    # school; being spoken to is not, and a child is spoken to from the first day.
    # This is the gate on the teacher's channel — distillation and answered questions.
    "teacher": (0.0, 0.0),
}


# The sense each gate and each corpus needs; the rest need nothing but text.
_NEEDS = {"vision": "vision", "audio": "hearing", "hearing": "hearing"}
_CORPUS_NEEDS = {"speech": "hearing"}


class Curriculum:
    """Translates simulated age into gate weights and a corpus diet."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.experience_seconds = 0.0

    # ------------------------------------------------------------------- clock
    def observe(self, seconds: float) -> None:
        """Record experience consumed. This, and nothing else, advances age."""
        self.experience_seconds += max(float(seconds), 0.0)

    @property
    def age_years(self) -> float:
        """Simulated age, scaled so the target corpus spans the configured lifespan."""
        fraction = self.experience_seconds / max(self.cfg.target_experience_seconds, 1e-9)
        return min(fraction, 1.0) * self.cfg.years

    @property
    def age_fraction(self) -> float:
        """How far through its configured lifespan it is, from 0 at birth to 1."""
        return min(self.age_years / max(self.cfg.years, 1e-9), 1.0)

    @property
    def finished(self) -> bool:
        """Whether it has consumed all the experience its lifespan is worth."""
        return self.experience_seconds >= self.cfg.target_experience_seconds

    # ------------------------------------------------------------------- gates
    def gate(self, name: str) -> float:
        """Weight in [0, 1] for one objective at the current age. The gate of a sense
        the brain was made without is closed at every age (``brain/modalities.py``)."""
        if name not in _RAMPS:
            raise KeyError(f"unknown gate {name!r}; expected one of {GATES}")
        if _NEEDS.get(name) is not None and _NEEDS[name] not in modalities.present(self.cfg):
            return 0.0
        start, full = _RAMPS[name]
        age = self.age_years
        # A degenerate ramp means "on from birth" — seeing and hearing are not waited
        # for. Ordering this check first matters: at age 0 with start 0, testing
        # `age <= start` would otherwise report vision as closed for the whole of the
        # perception stage, which is the only stage in which it is the entire point.
        if full <= start:
            return 1.0 if age >= start else 0.0
        if age <= start:
            return 0.0
        if age >= full:
            return 1.0
        return (age - start) / (full - start)

    def gates(self) -> Dict[str, float]:
        """Every objective's gate weight at the current age, by name."""
        return {name: self.gate(name) for name in GATES}

    def is_open(self, name: str, epsilon: float = 1e-6) -> bool:
        """Whether the objective should run at all. Closed means skip, not down-weight."""
        return self.gate(name) > epsilon

    # ------------------------------------------------------------------ stages
    @property
    def stage(self) -> Stage:
        """The latest stage whose start age it has reached."""
        age = self.age_years
        current = STAGES[0]
        # STAGES is in order of start age, so the last one reached is the current one.
        for candidate in STAGES:
            if age >= candidate.start_years:
                current = candidate
        return current

    def diet(self) -> Dict[str, float]:
        """Corpus mixing weights for the current stage, for MixedCorpusSampler.

        A corpus for a sense the brain was made without is not in it: no speech for a
        brain without hearing. ``media`` — lived experience, through the whole brain —
        is in every diet: film for a brain that sees, the life's sound and what was
        said for one that only hears, and reading taken as experience for one made with
        text alone (``brain/data/reading.py``). So no stage ever waits for a corpus the
        brain cannot take in."""
        made = modalities.present(self.cfg)
        return {name: weight for name, weight in self.stage.diet.items()
                if _CORPUS_NEEDS.get(name) is None or _CORPUS_NEEDS[name] in made}

    # ------------------------------------------------------------- persistence
    def state(self) -> Dict[str, float]:
        """The experience consumed, which is all its age depends on, for saving."""
        return {"experience_seconds": self.experience_seconds}

    def load_state(self, state: Dict[str, float]) -> None:
        """Restore the experience consumed (0 when ``state`` has none)."""
        self.experience_seconds = float(state.get("experience_seconds", 0.0))

    def summary(self) -> Dict[str, object]:
        """What the dashboard shows: where the being is in its development."""
        return {
            "age_years": round(self.age_years, 4),
            "stage": self.stage.name,
            "description": self.stage.description,
            "experience_hours": round(self.experience_seconds / 3600.0, 2),
            "target_hours": self.cfg.lifetime_experience_hours,
            "gates": {name: round(value, 3) for name, value in self.gates().items()},
            "diet": self.diet(),
        }
