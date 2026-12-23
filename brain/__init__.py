"""A brain trained on what one person saw and heard, with a self that decides.

Where things live:

:mod:`brain.regions`, :mod:`brain.training`  the developmental brain and the trainer
                         that lives a life through it (``LifespanTrainer``).
:mod:`brain.selfhood`    interoception, affect, metacognition, agency, self-model.
:mod:`brain.agency`      the Mind: the policy that decides each turn, the instruments it
                         may pick up, tools it writes, sleep.
:mod:`brain.teacher`     language borrowed from a frozen model from the first step.
:mod:`brain.distributed` owner-enrolled devices that lend compute.
:mod:`brain.core`, :mod:`brain.perception`, :mod:`brain.film`  watching a film and
                         answering questions about it.

The names below are imported on first use, not when the package is. A worker on a
phone runs ``python -m brain.distributed`` with the standard library alone, and an
eager ``from .brain import Brain`` here would make every such import pull in torch.
``from brain import Brain`` works exactly as before.
"""

from importlib import import_module

_LAZY = {
    "AudioFrontEnd": ".audio",
    "GriffinLim": ".audio",
    "Brain": ".brain",
    "Config": ".config",
    "Curiosity": ".curiosity",
    "Curriculum": ".curriculum",
    "ByteTokenizer": ".data",
    "MediaWindowDataset": ".data",
    "MixedCorpusSampler": ".data",
    "SpeechCorpusDataset": ".data",
    "TextCorpusDataset": ".data",
    "decode_media_windows": ".data",
    "BrainProbe": ".instrumentation",
    "Library": ".library",
    "EpisodicStore": ".memory",
    "EventSegmenter": ".memory",
    "MindState": ".memory",
    "NarrativeCortex": ".memory",
    "LifespanTrainer": ".training",
}

__all__ = sorted(_LAZY)


def __getattr__(name):
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module 'brain' has no attribute {name!r}")
    value = getattr(import_module(module, __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY))
