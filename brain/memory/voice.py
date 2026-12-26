"""A voice signature: who is speaking, from the sound of them, with nothing to train.

A newborn knows its mother's voice from before it is born, and tells it from a
stranger's within days, long before it understands a word. What it recognises is the
*sound* of a voice — its pitch and the resonances of the throat and mouth that make it —
not what is said. This is that signature, computed the classic way:

* the spectral envelope, as mel-frequency cepstral coefficients 1..19 of the speech
  frames (the vocal tract's resonances, which differ with its length and shape), their
  mean and their spread over an utterance;
* the pitch, as the median and spread of the log fundamental frequency over voiced
  frames (an autocorrelation pitch tracker);

compared in units of how much each part varies within one speaker, each part weighted
by how much more it varies between speakers. Utterances are pooled into a person's signature by keeping several of them
(exemplars) rather than an average (``brain/memory/people.py``).

Why fixed rather than learned: a stored signature must mean the same thing after the
brain has trained for a year. The brain's own auditory cortex changes as it learns, so
anything stored in its feature space would go stale; this front end does not change.
When the borrowed hearing encoder (a frozen Whisper, ``brain/regions/frozen.py``) is
running, its pooled frames can be used beside it — frozen, so equally stable.

Honest limits: tested here on synthetic voices (``brain/eval/memory.py``). Real voices
vary more — a cold, a whisper, a phone line, another room — and close relatives can
sound alike. The recognition threshold is calibrated on the voices it actually meets,
and a voice is one cue among several (``people.py``), never the only one.

When a feature host serves the borrowed speaker model, a voice *print* from it decides
instead (``voiceprint.py``); this signature is kept beside it, and is what knows a voice
whenever no machine serves the model.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

RATE = 16_000
FRAME, HOP, FFT = 400, 160, 512                    # 25 ms windows, every 10 ms
MELS, CEPSTRA = 40, 19
#: How much each part of the signature varies within one speaker (MFCC 1..19 means,
#: their spreads, log-F0 median and spread) and how much weight it gets — the squared
#: ratio of between- to within-speaker spread, clipped to [0.3, 5]. Estimated once on
#: synthetic speakers (``brain/eval/voices.py``, 15 speakers x 5 utterances) and fixed:
#: the threshold that decides "same person" is calibrated on the voices it meets
#: (``people.Calibration``), not here.
WITHIN = np.array([
    0.75, 0.98, 1.28, 0.78, 0.69, 0.69, 0.58, 0.56, 0.44, 0.37, 0.31, 0.25, 0.21, 0.22,
    0.24, 0.30, 0.24, 0.20, 0.19,
    0.33, 0.35, 0.63, 0.55, 0.34, 0.38, 0.38, 0.25, 0.23, 0.17, 0.10, 0.11, 0.09, 0.09,
    0.09, 0.09, 0.10, 0.07, 0.08,
    0.035, 0.02], dtype=np.float32)
WEIGHT = np.clip(np.array([
    4.27, 1.69, 0.97, 1.71, 0.88, 0.93, 0.72, 0.94, 1.40, 1.42, 1.72, 2.30, 2.71, 3.05,
    2.84, 2.46, 3.74, 3.62, 2.94,
    3.17, 1.54, 1.15, 0.70, 0.68, 0.58, 0.41, 0.59, 0.49, 0.58, 0.59, 0.61, 0.76, 1.41,
    1.22, 1.52, 1.33, 1.75, 1.71,
    5.00, 2.51], dtype=np.float32), 0.3, 5.0) ** 2
DIM = 2 * CEPSTRA + 2


def _mel_filters(bins: int = MELS, fmin: float = 60.0, fmax: float = 7600.0) -> np.ndarray:
    """Triangular mel filters, ``[bins, FFT // 2 + 1]``: each rises from the edge below its centre
    to 1 at the centre and falls to 0 at the edge above, the edges evenly spaced in mels between
    ``fmin`` and ``fmax``. Built once, into ``_FILTERS``."""
    def mel(hz):
        return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)

    def hz(m):
        return 700.0 * (10 ** (np.asarray(m) / 2595.0) - 1.0)

    edges = hz(np.linspace(mel(fmin), mel(fmax), bins + 2))
    freqs = np.linspace(0, RATE / 2, FFT // 2 + 1)
    lower, centre, upper = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    rising = (freqs - lower) / np.maximum(centre - lower, 1e-6)
    falling = (upper - freqs) / np.maximum(upper - centre, 1e-6)
    return np.maximum(0.0, np.minimum(rising, falling)).astype(np.float32)


_FILTERS = _mel_filters()
_DCT = np.sqrt(2.0 / MELS) * np.cos(
    np.pi / MELS * (np.arange(MELS)[None, :] + 0.5) * np.arange(CEPSTRA + 1)[:, None]
).astype(np.float32)


def resample(waveform: np.ndarray, rate: int) -> np.ndarray:
    """A waveform at ``rate`` Hz as a float32 waveform at 16 kHz (``RATE``), by linear
    interpolation; unchanged when it already is."""
    waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
    if rate == RATE or waveform.size == 0:
        return waveform
    count = int(round(waveform.size * RATE / rate))
    return np.interp(np.linspace(0, waveform.size - 1, count),
                     np.arange(waveform.size), waveform).astype(np.float32)


def _pitch(frames: np.ndarray) -> np.ndarray:
    """Fundamental frequency per frame (Hz; 0 where unvoiced), by autocorrelation of
    the low-passed waveform, unbiased for the window's taper; the shortest lag within
    10% of the best is taken, which keeps the tracker off octave-low errors."""
    width = frames.shape[1]
    window = np.hanning(width)
    spectrum = np.fft.rfft(frames * window[None, :], n=2 * width, axis=1)
    corr = np.fft.irfft(np.abs(spectrum) ** 2, axis=1)[:, :width]
    taper = np.fft.irfft(np.abs(np.fft.rfft(window, n=2 * width)) ** 2)[:width]
    corr = corr / np.maximum(taper[None, :] / taper[0], 0.05)
    low, high = int(RATE / 420), int(RATE / 65)
    region = corr[:, low:high] / np.maximum(corr[:, :1], 1e-9)
    best = region.max(axis=1)
    candidate = region >= 0.9 * best[:, None]
    lag = candidate.argmax(axis=1) + low
    return np.where(best > 0.4, RATE / lag, 0.0)


def signature(waveform: np.ndarray, rate: int = RATE) -> Optional[np.ndarray]:
    """One utterance's voice signature (``DIM`` floats), or None if there is not enough
    speech in it (under ~0.3 s of voiced sound)."""
    audio = resample(waveform, rate)
    if audio.size < FRAME * 4:
        return None
    audio = np.append(audio[0], audio[1:] - 0.97 * audio[:-1])           # pre-emphasis
    count = 1 + (audio.size - FRAME) // HOP
    index = np.arange(FRAME)[None, :] + HOP * np.arange(count)[:, None]
    frames = audio[index]
    power = np.abs(np.fft.rfft(frames * np.hanning(FRAME)[None, :], n=FFT, axis=1)) ** 2
    log_mel = np.log(power @ _FILTERS.T + 1e-8)
    energy = log_mel.max(axis=1)
    speech = energy > energy.max() - 5.0               # within ~22 dB of the peak
    if speech.sum() < 20:
        return None
    raw = resample(waveform, rate)
    for _ in range(2):                                   # low-pass (about 1.5 kHz) for pitch
        raw = np.convolve(raw, np.ones(6) / 6, mode="same")
    long_index = np.arange(2 * FRAME)[None, :] + HOP * np.arange(count)[:, None]
    long_index = long_index[long_index[:, -1] < raw.size]
    f0 = np.zeros(count)
    if len(long_index):
        f0[: len(long_index)] = _pitch(raw[long_index])
    voiced = (f0 > 0) & speech
    if voiced.sum() < 10:
        return None
    # The envelope of voiced frames (vowels): the vocal tract, not the consonants.
    cepstra = (log_mel[voiced] @ _DCT.T)[:, 1:]                     # drop c0 (loudness)
    f0 = f0[voiced]
    log_f0 = np.log(f0)
    median = float(np.median(log_f0))
    spread = float(np.subtract(*np.percentile(log_f0, [75, 25])))

    return np.concatenate([cepstra.mean(axis=0), cepstra.std(axis=0),
                           [median, spread]]).astype(np.float32)


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """1 for identical signatures; about 0.6 for two utterances of one speaker; towards
    0 for different speakers (a weighted distance in within-speaker spreads)."""
    z = (np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32)) / WITHIN
    return float(np.exp(-float((WEIGHT * z * z).sum()) / (4.0 * float(WEIGHT.sum()))))


def similarities(query: np.ndarray, bank: np.ndarray) -> np.ndarray:
    """``similarity`` of one signature against each row of ``bank`` ``[n, DIM]``."""
    if len(bank) == 0:
        return np.zeros(0, dtype=np.float32)
    z = (np.asarray(bank, dtype=np.float32) - np.asarray(query, dtype=np.float32)) / WITHIN
    return np.exp(-(z * z) @ WEIGHT / (4.0 * float(WEIGHT.sum())))
