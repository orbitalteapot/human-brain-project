"""The borrowed ear: Whisper as a swappable peripheral.

One peripheral, because there is one direction. The being hears and it sees; it has no
voice and nothing else to drive, so nothing here goes outward.

Deliberately outside ``brain/regions/`` so the boundary between what is borrowed and
what is learned never blurs.

The mel spectrogram in ``brain.audio`` is a cochlea — fixed frequency transduction, the
same job a basilar membrane does, and not an interesting thing to learn. Whisper is not:
it is a cochlea plus an auditory cortex plus part of Wernicke's area, and it outputs
words. Using it hands over real cognition, which is a reasonable trade to make
knowingly and an unreasonable one to make by accident.

The trade is worth making because the hard parts are downstream — what words mean and
how they bind to objects — and because of how these are wired: raw mel always reaches
the auditory cortex regardless of which backend is driving. The brain's own ear keeps
training on every sample, on free supervision from the borrowed one, and gets promoted
when its word error rate says it is ready.
"""

from .ear import EarBackend, LearnedEar, WhisperEar, build_ear

__all__ = [
    "EarBackend",
    "LearnedEar",
    "WhisperEar",
    "build_ear",
]
