"""A neural simulation of the human brain, organized by anatomical region.

Each submodule under :mod:`brain.regions` implements one section of the brain as a
neural network; :class:`brain.brain.Brain` wires them together into a single
object-centric, predictive, memory-equipped agent.
"""

from .brain import Brain
from .config import Config
from .data import ByteTokenizer, MediaWindowDataset, decode_media_windows
from .instrumentation import BrainProbe
from .training import LifespanTrainer

__all__ = [
    "Brain",
    "BrainProbe",
    "ByteTokenizer",
    "Config",
    "LifespanTrainer",
    "MediaWindowDataset",
    "decode_media_windows",
]
