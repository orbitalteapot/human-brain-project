"""What a being in the reference world hears as sound: an ear whose window is the brain's.

A world with voices (``world.World(voices=...)``, ``world/voices.py``) gives each being the
sound of what the people say as pieces (``world.audio[name]``: ``(meta, PCM16 bytes)``,
as the realistic world's client keeps them), each as loud as it is where the being stands
(``meta["loudness"]``: distance and walls). ``Ear`` mixes them into what it hears from now
on, and each tick moves on by a tick's worth of sound: its ``window`` is the last
``cfg.audio_samples`` (``window_seconds`` at ``cfg.sample_rate``), the moment's audio as the
brain's hearing reads it (Whisper's features, then the auditory cortex). A line of two
seconds is heard over the ten ticks it takes to say, not all at once; two people talking
at once are heard together.

Used by ``brain/embodiment/life.py`` (``Life``: its infancy's accelerated days in the
reference house), where every being of a brain that hears has one, and its windows are
recorded and trained with the stretch (``audio``, ``audio_present``).
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import torch

from world.api import TICK_SECONDS

#: The most sound an ear keeps to come (seconds): a backlog beyond it is let go.
AHEAD_SECONDS = 30.0


def resample(samples: np.ndarray, rate: int, target: int) -> np.ndarray:
    """``samples`` at ``rate`` as they are at ``target`` (linear interpolation; the voices
    are speech, well under either rate's half)."""
    if rate == target or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    count = max(int(round(samples.size * target / rate)), 1)
    where = np.linspace(0.0, samples.size - 1, count)
    return np.interp(where, np.arange(samples.size), samples).astype(np.float32)


def pcm_samples(pcm: bytes) -> np.ndarray:
    """16-bit little-endian mono PCM as floats in [-1, 1]."""
    return np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0


class Ear:
    """A being's ear in a world with voices (see the module): ``hear`` a piece of sound,
    ``tick`` once a tick, ``tensor`` the moment's window."""

    def __init__(self, cfg):
        self.rate = int(cfg.sample_rate)
        self.samples = int(cfg.audio_samples)
        self.step = max(int(round(TICK_SECONDS * self.rate)), 1)
        self.window = np.zeros(self.samples, dtype=np.float32)
        self.coming = np.zeros(0, dtype=np.float32)
        self.heard = 0                         # pieces of sound heard so far

    def hear(self, pcm: bytes, rate: int, loudness: float = 1.0) -> None:
        """A piece of sound from now on, at ``loudness`` (its gain where the being stands),
        mixed with whatever else it hears."""
        samples = resample(pcm_samples(pcm), int(rate), self.rate) * float(loudness)
        if samples.size == 0:
            return
        samples = samples[: int(AHEAD_SECONDS * self.rate)]
        if samples.size > self.coming.size:
            self.coming = np.concatenate([self.coming, np.zeros(samples.size - self.coming.size, np.float32)])
        self.coming[: samples.size] += samples
        self.heard += 1

    def tick(self) -> None:
        """A tick passes: its share of what was coming enters the window, the oldest leaves."""
        now = self.coming[: self.step]
        if now.size < self.step:
            now = np.concatenate([now, np.zeros(self.step - now.size, np.float32)])
        self.coming = self.coming[self.step:]
        if self.step >= self.samples:
            self.window = now[-self.samples:].copy()
        else:
            self.window = np.concatenate([self.window[self.step:], now])

    def tensor(self) -> torch.Tensor:
        """The moment's audio window, ``[audio_samples]``, held to [-1, 1]."""
        return torch.from_numpy(np.clip(self.window, -1.0, 1.0).astype(np.float32))

    @property
    def silent(self) -> bool:
        """Whether nothing is in the window."""
        return not np.any(self.window)


def sound_for(world, name: str) -> List[Tuple[Dict[str, object], bytes]]:
    """The pieces of sound ``world`` has for ``name`` since they were last taken (taken now):
    a world with voices keeps them in ``audio`` (a wrapped world's own, through ``world``:
    a body's or a kitchen's wrapper, ``bodied.py``, ``reference.py``)."""
    for _ in range(4):
        audio = getattr(world, "audio", None)
        if isinstance(audio, dict):
            return audio.pop(name, None) or []
        world = getattr(world, "world", None)
        if world is None:
            break
    return []


def listen(being, ear: Ear) -> None:
    """One tick of ``being``'s hearing: what its world sent mixed into its ear, then the
    tick passes."""
    for meta, pcm in sound_for(being.world, being.name):
        ear.hear(pcm, int(meta.get("rate") or ear.rate), float(meta.get("loudness", 1.0) or 0.0))
    ear.tick()
