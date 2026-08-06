"""Autonomy: what the being does when nobody is prompting it.

Awake, it perceives and chooses — attend, ask, read, replay, speak — guided by where
learning progress is actually being made rather than by raw prediction error, which
would leave it hypnotized by noise.

Asleep, it replays episodes against the original corpora and consolidates them into
weights, with a regression alarm that rolls back if the process has cost it something
it already knew.
"""

from .consolidate import AWAKE_PLASTIC, Consolidator
from .loop import AutonomyLoop, Decision, Phase

__all__ = ["AWAKE_PLASTIC", "AutonomyLoop", "Consolidator", "Decision", "Phase"]
