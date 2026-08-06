"""A neural simulation of the human brain, organized by anatomical region.

Each submodule under :mod:`brain.regions` implements one section of the brain as a
neural network; :class:`brain.brain.Brain` wires them into a single object-centric,
predictive, memory-equipped mind that sees, hears, reads, writes, and speaks.

Nothing in ``brain.regions`` is pretrained. What is borrowed lives in
:mod:`brain.periphery`, deliberately outside the brain, so the boundary stays visible.
"""

from .audio import AudioFrontEnd, GriffinLim
from .brain import Brain
from .config import Config
from .curiosity import Curiosity
from .curriculum import Curriculum
from .data import (
    ByteTokenizer,
    MediaWindowDataset,
    MixedCorpusSampler,
    SpeechCorpusDataset,
    TextCorpusDataset,
    decode_media_windows,
)
from .instrumentation import BrainProbe
from .library import Library
from .memory import EpisodicStore, EventSegmenter, MindState, NarrativeCortex
from .training import LifespanTrainer

__all__ = [
    "AudioFrontEnd",
    "Brain",
    "BrainProbe",
    "ByteTokenizer",
    "Config",
    "Curiosity",
    "Curriculum",
    "EpisodicStore",
    "EventSegmenter",
    "GriffinLim",
    "LifespanTrainer",
    "Library",
    "MediaWindowDataset",
    "MindState",
    "MixedCorpusSampler",
    "NarrativeCortex",
    "SpeechCorpusDataset",
    "TextCorpusDataset",
    "decode_media_windows",
]
