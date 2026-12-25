"""Autonomy: what the being does when nobody is prompting it (``live.py --autonomous``).

Awake, it perceives and chooses — attend, ask, read, replay — guided by where learning
progress is actually being made rather than by raw prediction error, which would leave
it hypnotized by noise (``AutonomyLoop.unprompted``, run by ``drive`` while nobody speaks).

Asleep, it rests; what it lived is learned at night (``night.py``), with replay against
what it knew and every change measured and undone if it forgot.
"""

from .consolidate import AWAKE_PLASTIC
from .loop import AutonomyLoop, Decision, Phase, drive

__all__ = ["AWAKE_PLASTIC", "AutonomyLoop", "Decision", "Phase", "drive"]
