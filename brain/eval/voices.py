"""Synthetic voices, for measuring recognition without recording anyone.

A source-filter voice: a glottal source (harmonics of a fundamental that wanders with
intonation and jitter, falling off with a speaker's spectral tilt), shaped by five
formant resonances whose frequencies scale with the speaker's vocal tract length, plus
breath noise and short consonant bursts. Each utterance is a fresh random string of
syllables, so two utterances of one speaker share the voice and not the words.

What makes speakers differ here is what makes real ones differ most: pitch, vocal tract
length (formant scale), tilt, breathiness, small speaker-specific formant offsets, and
how much the pitch moves. A ``lookalike`` of a speaker shares nearly all of that — a
sibling's voice — which is what false alarms are measured against.

Real voices vary more than these (illness, emotion, distance, microphones, rooms), so
the numbers measured on them bound what the signature can do; they do not promise it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

RATE = 16_000
#: Reference formants (Hz) of eight vowels, F1..F3, for a vocal tract of scale 1.
VOWELS = np.array([
    (270, 2290, 3010), (530, 1840, 2480), (730, 1090, 2440), (570, 840, 2410),
    (300, 870, 2240), (660, 1720, 2410), (490, 1350, 1690), (390, 1990, 2550),
], dtype=np.float32)


@dataclass(frozen=True)
class Speaker:
    """One synthetic voice: everything that stays the same across its utterances."""

    f0: float                     # Hz, typical pitch
    scale: float                  # formant scale (shorter tract -> higher formants)
    tilt: float                   # source roll-off exponent
    breath: float                 # breath noise share
    jitter: float                 # cycle-to-cycle pitch wobble
    swing: float                  # intonation range (fraction of f0)
    bandwidth: float              # formant bandwidth scale
    f3: float                     # speaker-specific F3/F4 offset (fraction)
    rate: float                   # syllables per second


def random_speaker(rng: np.random.Generator) -> Speaker:
    """A new random voice: female or male with equal chance, which sets the ranges of pitch
    and vocal tract scale; the rest drawn the same for both."""
    female = rng.random() < 0.5
    f0 = float(rng.uniform(165, 250) if female else rng.uniform(85, 150))
    scale = float(rng.uniform(1.05, 1.22) if female else rng.uniform(0.86, 1.04))
    return Speaker(f0=f0, scale=scale, tilt=float(rng.uniform(1.0, 1.7)),
                   breath=float(rng.uniform(0.01, 0.12)), jitter=float(rng.uniform(0.004, 0.02)),
                   swing=float(rng.uniform(0.06, 0.2)), bandwidth=float(rng.uniform(0.8, 1.3)),
                   f3=float(rng.uniform(-0.06, 0.06)), rate=float(rng.uniform(3.0, 5.5)))


def lookalike(speaker: Speaker, rng: np.random.Generator, closeness: float = 1.0) -> Speaker:
    """A different person who sounds very like ``speaker`` (a sibling): pitch within
    about 6%, vocal tract within about 3%, the rest drawn near."""
    def near(value, spread):
        return float(value * (1.0 + rng.choice([-1, 1]) * rng.uniform(0.5, 1.0) * spread * closeness))

    return replace(speaker, f0=near(speaker.f0, 0.06), scale=near(speaker.scale, 0.03),
                   tilt=near(speaker.tilt, 0.08), breath=float(np.clip(near(speaker.breath, 0.3), 0, 0.2)),
                   jitter=near(speaker.jitter, 0.3), swing=near(speaker.swing, 0.2),
                   f3=float(speaker.f3 + rng.uniform(-0.02, 0.02)), rate=near(speaker.rate, 0.15))


def _resonance(freq: np.ndarray, centre: np.ndarray, width: np.ndarray) -> np.ndarray:
    return centre ** 2 / np.sqrt((centre ** 2 - freq ** 2) ** 2 + (width * freq) ** 2 + 1e-6)


def utterance(speaker: Speaker, rng: np.random.Generator, seconds: Optional[float] = None,
              loudness: Optional[float] = None) -> np.ndarray:
    """A fresh utterance in this voice: float32 mono at 16 kHz."""
    seconds = seconds if seconds is not None else float(rng.uniform(1.8, 3.2))
    samples = int(seconds * RATE)
    frame = 80                                             # parameters every 5 ms
    frames = samples // frame + 2
    mood = float(rng.uniform(0.95, 1.05))                  # the day's pitch
    syllables = max(2, int(seconds * speaker.rate))
    bounds = np.sort(rng.uniform(0, frames, syllables - 1)).astype(int)
    vowel_of = np.zeros(frames, dtype=int)
    starts = np.concatenate([[0], bounds])
    for i, start in enumerate(starts):
        vowel_of[start:] = rng.integers(len(VOWELS))
    targets = VOWELS[vowel_of] * speaker.scale
    kernel = np.ones(9) / 9                                # glide between vowels
    formants = np.stack([np.convolve(targets[:, j], kernel, mode="same") for j in range(3)], 1)
    formants[:, 2] *= 1.0 + speaker.f3
    f4 = np.full(frames, 3500.0 * speaker.scale * (1.0 + speaker.f3))
    f5 = np.full(frames, 4500.0 * speaker.scale)
    formants = np.concatenate([formants, f4[:, None], f5[:, None]], 1)
    widths = np.array([80, 100, 140, 200, 250], dtype=np.float32) * speaker.bandwidth

    t = np.arange(frames) / (RATE / frame)
    contour = 1.0 + speaker.swing * (0.6 * np.sin(2 * np.pi * rng.uniform(0.3, 0.8) * t
                                                  + rng.uniform(0, 6.3))
                                     - 0.4 * t / max(t[-1], 1e-3))
    wobble = np.convolve(rng.normal(0, speaker.jitter, frames), np.ones(3) / 3, mode="same")
    f0 = speaker.f0 * mood * contour * (1.0 + wobble)

    # Harmonics up to 7.6 kHz, below the 8 kHz Nyquist limit of 16 kHz sound.
    harmonics = int(7600 / max(f0.min(), 40.0))
    k = np.arange(1, harmonics + 1, dtype=np.float32)[:, None]
    freq = k * f0[None, :]
    envelope = np.ones_like(freq)
    for j in range(5):
        envelope *= _resonance(freq, formants[None, :, j], widths[j])
    amplitude = envelope * k ** (-speaker.tilt)
    amplitude[freq > 7600] = 0.0
    # Consonant gaps: the voice drops briefly at each syllable start.
    voicing = np.ones(frames)
    for start in starts[1:]:
        voicing[start:start + int(rng.integers(4, 10))] = 0.05
    amplitude *= voicing[None, :]

    position = np.arange(samples) / frame
    f0_samples = np.interp(position, np.arange(frames), f0)
    phase = 2 * np.pi * np.cumsum(f0_samples) / RATE
    wave = np.zeros(samples, dtype=np.float64)
    for h in range(harmonics):
        a = np.interp(position, np.arange(frames), amplitude[h])
        wave += a * np.sin((h + 1) * phase + h * 0.7)
    wave /= max(np.abs(wave).max(), 1e-9)
    noise = rng.normal(0, 1, samples)
    noise = np.convolve(noise, np.ones(4) / 4, mode="same")
    gaps = np.interp(position, np.arange(frames), 1.0 - voicing)
    wave = wave + speaker.breath * noise + 0.25 * gaps * noise
    wave *= (loudness if loudness is not None else float(rng.uniform(0.3, 0.9))) / max(np.abs(wave).max(), 1e-9)
    return wave.astype(np.float32)


def made_up_voices(count: int = 12, seed: int = 7) -> list:
    """A dozen utterances of made-up voices (fixed seed): what enrolment scores against
    its person's new voice print, as a floor under its threshold (``voiceprint``)."""
    rng = np.random.default_rng(seed)
    return [utterance(random_speaker(rng), rng, seconds=2.5, loudness=0.6) for _ in range(count)]


# ------------------------------------------------------- a model of published accuracy
#: WavLM Base+ on SUPERB's speaker-verification task: 4.26% equal-error rate on
#: VoxCeleb1's test set — as published, not measured here (``voiceprint.py``).
from ..memory.voiceprint import PRIOR, PUBLISHED_EER  # noqa: E402


def equal_error_point(genuine: np.ndarray, impostor: np.ndarray):
    """``(rate, threshold)`` where misses (genuine below the threshold) equal false
    accepts (impostor at or above it)."""
    genuine, impostor = np.sort(np.asarray(genuine)), np.sort(np.asarray(impostor))
    candidates = np.unique(np.concatenate([genuine, impostor]))
    miss = np.searchsorted(genuine, candidates, side="left") / len(genuine)
    false = 1.0 - np.searchsorted(impostor, candidates, side="left") / len(impostor)
    best = int(np.argmin(np.abs(miss - false)))
    return float(0.5 * (miss[best] + false[best])), float(candidates[best])


def equal_error_rate(genuine: np.ndarray, impostor: np.ndarray) -> float:
    """The equal-error rate alone (``equal_error_point`` without its threshold)."""
    return equal_error_point(genuine, impostor)[0]


class PublishedEmbeddings:
    """Speaker embeddings drawn so that single utterances from two different sittings
    have a given equal-error rate — what a speaker model *as accurate as published*
    would hand the people memory. Not the model and not voices: a way to see what the
    memory's prints, thresholds and margins make of that accuracy.

    An embedding is ``common + speaker + sitting + utterance`` directions, normalised:
    the common part puts the equal-error point at ``at`` (where the memory's prior puts
    it, ``voiceprint.PRIOR``); the sitting part (a room, a microphone, a mood — half
    the noise) is what does not average away within a meeting. Optimistic where real
    voices are not Gaussian: colds, whispers, distance, and relatives, for whom nothing
    is published.
    """

    def __init__(self, eer: float = PUBLISHED_EER, dim: int = 128, seed: int = 0,
                 at: float = PRIOR[0], sitting_share: float = 0.5):
        self.dim, self.share = dim, sitting_share
        self.rng = np.random.default_rng(seed)
        self.common = self._unit(self.rng.normal(size=dim))
        self.voices: dict = {}
        self.sittings: dict = {}
        self.common_weight, self.noise = 2.0, 1.0
        for _ in range(2):           # the error rate hardly moves with the common part
            self.noise = self._fit(lambda rate, point: rate - float(eer), 0.01, 10.0, "noise")
            self.common_weight = self._fit(lambda rate, point: point - float(at), 0.1, 30.0,
                                           "common_weight")

    @staticmethod
    def _unit(v: np.ndarray) -> np.ndarray:
        return v / max(float(np.linalg.norm(v)), 1e-12)

    def _compose(self, voice, sitting, utterance, noise):
        v = self.common_weight * self.common + voice + noise * (
            np.sqrt(self.share) * sitting + np.sqrt(1.0 - self.share) * utterance)
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    def _fit(self, error, low: float, high: float, what: str) -> float:
        """Bisect ``what`` (``noise`` or ``common_weight``) until ``error(rate, point)``
        of cross-sitting trials crosses zero (both grow with it)."""
        rng = np.random.default_rng(12345)
        speakers = 2000
        unit = lambda a: a / np.linalg.norm(a, axis=-1, keepdims=True)      # noqa: E731
        voice = unit(rng.normal(size=(speakers, self.dim)))
        sitting = unit(rng.normal(size=(speakers, 2, self.dim)))
        utterance = unit(rng.normal(size=(speakers, 2, self.dim)))
        pairs = rng.integers(0, speakers, size=(20000, 2))
        pairs = pairs[pairs[:, 0] != pairs[:, 1]]

        def point(value):
            setattr(self, what, value)
            e = self._compose(voice[:, None], sitting, utterance, self.noise)
            genuine = (e[:, 0] * e[:, 1]).sum(-1)
            impostor = (e[pairs[:, 0], 0] * e[pairs[:, 1], 1]).sum(-1)
            return equal_error_point(genuine, impostor)

        for _ in range(30):
            middle = (low * high) ** 0.5
            low, high = (middle, high) if error(*point(middle)) < 0 else (low, middle)
        setattr(self, what, (low * high) ** 0.5)
        return (low * high) ** 0.5

    def __call__(self, speaker, sitting) -> np.ndarray:
        """One utterance of ``speaker`` (any hashable) in ``sitting`` (any hashable)."""
        if speaker not in self.voices:
            self.voices[speaker] = self._unit(self.rng.normal(size=self.dim))
        if (speaker, sitting) not in self.sittings:
            self.sittings[(speaker, sitting)] = self._unit(self.rng.normal(size=self.dim))
        utterance = self._unit(self.rng.normal(size=self.dim))
        return self._compose(self.voices[speaker], self.sittings[(speaker, sitting)],
                             utterance, self.noise).astype(np.float32)
