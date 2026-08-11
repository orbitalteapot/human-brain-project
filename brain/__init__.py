"""A mind that watches a film and answers questions about what happened.

Three packages carry the capability:

:mod:`brain.core`        the language core — reasoning, answering, and the embedding
                         space everything else joins. Trained from scratch or loaded
                         from open weights, behind one interface.
:mod:`brain.perception`  a frozen vision tower, scene segmentation, and the projector
                         that carries a scene into the core's embedding space. The
                         projector is the only part that must be trained.
:mod:`brain.film`        watching, remembering, and answering.

The original developmental design — fifteen anatomical regions wired into one
object-centric predictive learner, trained through a simulated lifecycle — is intact
under :mod:`brain.regions` and driven by :class:`brain.training.LifespanTrainer`. See
``docs/developmental-brain.md``. Two of its ideas were promoted rather than replaced:
surprise-based event segmentation, which is how the film is cut into scenes, and the
episodic store, which is how a film is remembered.

Importing this package pulls in no video or transformer stack; the heavy dependencies
are imported lazily by the modules that need them.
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
