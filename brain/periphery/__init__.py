"""Borrowed senses: Whisper and Piper as swappable peripherals.

Deliberately outside ``brain/regions/`` so the boundary between what is borrowed and
what is learned never blurs.

The mel spectrogram in ``brain.audio`` is a cochlea — fixed frequency transduction, the
same job a basilar membrane does, and not a interesting thing to learn. Whisper is not:
it is a cochlea plus an auditory cortex plus part of Wernicke's area, and it outputs
words. Using it hands over real cognition, which is a reasonable trade to make
knowingly and an unreasonable one to make by accident.

The trade is worth making because the hard parts are downstream — what words mean, how
they bind to objects, when to speak — and because of how these are wired: raw mel
always reaches the auditory cortex regardless of which backend is driving. The brain's
own ear keeps training on every sample, on free supervision from the borrowed one, and
gets promoted when its word error rate says it is ready.
"""

from .ear import EarBackend, LearnedEar, WhisperEar, build_ear
from .voice import LearnedVoice, PiperVoice, VoiceBackend, build_voice

__all__ = [
    "EarBackend",
    "LearnedEar",
    "LearnedVoice",
    "PiperVoice",
    "VoiceBackend",
    "WhisperEar",
    "build_ear",
    "build_voice",
]
