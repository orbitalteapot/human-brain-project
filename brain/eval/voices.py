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
