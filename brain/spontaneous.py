"""Spontaneous waves: its own structured activity, before its senses mean anything.

Before birth, and before the eyes and ears carry anything of the world, the developing retina and
cochlea fire on their own in **structured waves**: retinal waves, bursts of activity that sweep across
patches of the retina in random directions (Meister, Wong, Baylor & Shatz 1991; Feller 2009), and
cochlear bursts, in which neighbouring hair cells, and so neighbouring frequencies, fire together
(Tritsch, Yi, Gale, Glowatzki & Bergles 2007; Wang & Bergles 2015). They carry no information about
the world, only about what lies next to what, and that is what the wiring forms on first: maps,
the binding of the two eyes, of neighbouring frequencies (Katz & Shatz 1996). Blocking them leaves
the maps disordered.

**Here** (``Waves``): a retinal wave is a front of activity travelling across a patch of the visual
field in a random direction over a few moments, grey (a wave is no colour), on a faint noise; a
cochlear burst is a band of neighbouring frequencies sounding together, its centre drifting along
the frequency axis from moment to moment. They are internal patterns: **never words** (no text goes
in), never anything of a world (no scene, no body), nothing taught.

**When** (``live``): a short phase of them (``moments``, 64 by default: some 13 seconds of its time)
in infancy, before the day's life (``--spontaneous-waves infancy``, the default: while its age is
below ``INFANCY`` years, at each life's start and each morning), and optionally in the night's quiet
moments before it wakes (``infancy+night``: then at every age). Each moment is perceived as any other
(the whole brain runs on it) and writes its fast connections and every layer's day trace
(``brain/plasticity.py``) by co-activity alone: at the waves' gate (``FastSettings.wave_gate``), never
held out (the night judges what the waves formed on the moments it lived). Nothing else of it stays:
its working state is put back as it was before (``practice.SessionSnapshot``), nothing goes into its
episodic or life memory, and the day learning does not see it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict

import numpy as np

#: The age (years) below which a life has its spontaneous phase each morning (``--spontaneous-waves
#: infancy``): its first year, while its senses are at their most plastic (``sensitive_periods``).
INFANCY = 1.0
#: The phases the owner may choose (``--spontaneous-waves``).
MODES = ("infancy", "infancy+night", "off")


@dataclass
class Waves:
    """Spontaneous retinal waves and cochlear bursts for a brain that sees at ``size`` pixels and hears
    ``samples`` samples at ``sample_rate`` a moment. ``wave``: the moments one retinal wave takes to
    cross its patch; ``seed``: its randomness (the same seed, the same waves)."""

    size: int
    samples: int
    sample_rate: int
    wave: int = 6
    seed: int = 0

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self._direction, self._centre, self._started = 0.0, (0.5, 0.5), -10 ** 9
        self._band = 0.3

    def frame(self, moment: int, step: float = 0.0) -> np.ndarray:
        """The retinal wave at ``moment`` (``step`` in [0, 1): a frame's place within it), ``[H, W, 3]``
        float32 in [0, 1]: a travelling front, ``exp(-(x . d - p)^2 / 2 s^2)``, confined to a soft patch
        of the field, on a faint noise. A new wave, in a new direction and patch, every ``wave``
        moments."""
        if moment - self._started >= self.wave or moment < self._started:
            self._started = moment
            self._direction = float(self.rng.uniform(0, 2 * math.pi))
            self._centre = tuple(float(c) for c in self.rng.uniform(0.2, 0.8, size=2))
        progress = (moment - self._started + step) / max(self.wave, 1)
        axis = np.linspace(0.0, 1.0, self.size, dtype=np.float32)
        y, x = np.meshgrid(axis, axis, indexing="ij")
        along = (x - self._centre[0]) * math.cos(self._direction) + (y - self._centre[1]) * math.sin(self._direction)
        front = np.exp(-((along - (-0.5 + 1.0 * progress)) ** 2) / (2 * 0.08 ** 2))
        patch = np.exp(-(((x - self._centre[0]) ** 2 + (y - self._centre[1]) ** 2) / (2 * 0.3 ** 2)))
        noise = 0.03 * self.rng.standard_normal((self.size, self.size)).astype(np.float32)
        value = np.clip(front * patch + noise, 0.0, 1.0).astype(np.float32)
        return np.repeat(value[:, :, None], 3, axis=2)

    def sound(self, moment: int) -> np.ndarray:
        """The cochlear burst at ``moment``: ``samples`` float32 samples of a band of neighbouring
        frequencies sounding together (a few partials within a sixth of an octave of its centre, each at
        a random phase), under a smooth envelope; its centre drifts along the log-frequency axis from
        moment to moment, between 150 Hz and four fifths of the highest it hears."""
        self._band = float(np.clip(self._band + self.rng.normal(0.0, 0.08), 0.0, 1.0))
        low, high = math.log(150.0), math.log(0.8 * self.sample_rate / 2)
        centre = math.exp(low + (high - low) * self._band)
        t = np.arange(self.samples, dtype=np.float32) / float(self.sample_rate)
        partials = centre * 2.0 ** (self.rng.uniform(-1 / 12, 1 / 12, size=5))
        phases = self.rng.uniform(0, 2 * math.pi, size=5)
        burst = sum(np.sin(2 * math.pi * f * t + p) for f, p in zip(partials, phases)) / 5.0
        envelope = np.hanning(self.samples).astype(np.float32)
        return (0.3 * envelope * burst).astype(np.float32)


def due(mode: str, age: float, night: bool = False) -> bool:
    """Whether a spontaneous phase runs now: ``mode`` the owner's (``MODES``), ``age`` the life's in
    years, ``night`` whether it is the night's quiet moments before waking (else a life's start or a
    morning)."""
    if mode == "off":
        return False
    if night:
        return mode == "infancy+night"
    return age < INFANCY


def live(session, moments: int = 64, seed: int = 0, log: Callable[[str], None] = print) -> Dict[str, object]:
    """A phase of spontaneous waves through the living ``session`` (see the module): ``moments``
    moments, each its ``video_frames`` frames of a retinal wave and a cochlear burst (for the senses it
    has) and no words, perceived with its fast connections writing at the waves' gate; then its working
    state put back as it was (``practice.SessionSnapshot``), nothing of it in its memories or the day's
    learning. Returns what it did: the moments, the traces written and the layers written."""
    from .agency.practice import SessionSnapshot

    fast = getattr(session, "fast", None)
    if fast is None or not getattr(fast, "learning", False) or moments <= 0:
        return {"moments": 0, "why": "no fast connections learning"}
    cfg = session.cfg
    waves = Waves(int(cfg.image_size), int(cfg.audio_samples), int(cfg.sample_rate), seed=seed)
    snapshot = SessionSnapshot(session)
    kept = {name: getattr(session, name) for name in ("life", "day", "world", "world_body")}
    frames, audio = list(session.frames), list(session.audio)
    episodic = session.episodic
    original = episodic.__dict__.get("write")
    episodic.write = lambda *args, **kwargs: None
    before = {name: trace.writes for name, trace in fast.traces.items()}
    for name in kept:
        setattr(session, name, None)
    session.frames.clear()
    session.audio.clear()
    try:
        with fast.spontaneous():
            for moment in range(int(moments)):
                count = int(cfg.video_frames)
                for index in range(count):
                    session.see(waves.frame(moment, index / max(count, 1)))
                session.listen(waves.sound(moment), int(cfg.sample_rate))
                session.perceive("")
    finally:
        snapshot.restore()
        for name, value in kept.items():
            setattr(session, name, value)
        session.frames.clear()
        session.frames.extend(frames)
        session.audio.clear()
        session.audio.extend(audio)
        if original is None:
            del episodic.write
        else:
            episodic.write = original
    written = sorted(n for n, t in fast.traces.items() if t.writes > before.get(n, 0))
    layers = fast.layers.summary()["written"] if fast.layers is not None else 0
    log(f"[waves] {int(moments)} moments of its own spontaneous waves (no words, no world): "
        f"{len(written)} pathway traces and {layers} layer traces written")
    return {"moments": int(moments), "pathways": written, "layers": layers}

