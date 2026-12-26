"""Brain instrumentation: measure which regions are at work each moment.

What a picture of the brain should show is which regions work when. A region's output is
never zero, and its size says little: normalised to each region's own recent peak (as
this module once did), nearly every region read close to 100% all the time. So each
region is read by how much its output **changed** since the last moment, against how much
it usually changes (``ChangeMeter``): a running mean and variance of its change, the
moment's change as a z-score, squashed to 0..1. A region that holds steady reads low
(0.12 at its usual change, less when it changes less than usual), one that suddenly
changes reads high (0.5 at two standard deviations above its usual, 0.88 at four).

``BrainProbe`` attaches forward hooks to every anatomical region and reads them so; the
live view's ``RegionProbe`` (``brain/interface/mindview.py``) hooks each region's parts
too. Restricted to the sensory regions, ``BrainProbe.cause`` says which input is driving
the being now.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Deque, Dict, Hashable, Optional

import torch

from .brain import Brain

# Regions treated as sensory inputs for the cause->effect readout.
_INPUT_REGIONS = (
    "visual_cortex",
    "auditory_cortex",
    "language_cortex",
    "thalamus",
    "brainstem",
)


def _mean_abs(value: object) -> float:
    """Recursively reduce a hook output (tensor / tuple / dict) to a scalar magnitude."""
    if torch.is_tensor(value):
        return value.detach().float().abs().mean().item()
    if isinstance(value, dict):
        if "latent" in value:
            return _mean_abs(value["latent"])
        parts = [_mean_abs(v) for v in value.values() if _contains_tensor(v)]
        return sum(parts) / len(parts) if parts else 0.0
    if isinstance(value, (list, tuple)):
        parts = [_mean_abs(v) for v in value if _contains_tensor(v)]
        return sum(parts) / len(parts) if parts else 0.0
    return 0.0


def summary(value: object) -> Optional[torch.Tensor]:
    """A hook output as one vector on its own device, to compare with the moment before: a
    tensor's mean over every dimension but its last (its features, averaged over batch and
    time), a dict's ``latent`` when it has one, else its tensors' vectors joined; None when it
    holds no tensor. Never read here: reading would sync the device."""
    if torch.is_tensor(value):
        if value.numel() == 0:
            return None
        value = value.detach()
        value = value.abs() if value.is_complex() else value
        value = value.float()
        if value.dim() == 0:
            return value.reshape(1)
        return value.reshape(-1, value.shape[-1]).mean(0)
    if isinstance(value, dict):
        if "latent" in value:
            return summary(value["latent"])
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        parts = [part for part in (summary(v) for v in value) if part is not None]
        if not parts:
            return None
        return torch.cat([part.to(parts[0].device) for part in parts])
    return None


class ChangeMeter:
    """How much each part's output changed since the last moment, against its usual change.

    ``feed(key, output)`` in a forward hook: the output's ``summary``, and its change since
    that key's last one (the mean absolute difference) queued on its device beside the
    summary's own size, with no sync. ``read()`` takes every queued change off its devices
    at once (one transfer per device) and, in order, scores each against the key's running
    mean and variance of its change before adding it to them (exponentially weighted over
    ``window`` moments, a plain mean until then):

        z = (change - mean) / (std + 0.001 x the outputs' usual size)
        reading = 1 / (1 + exp(-(z - 2)))

    so a steady part reads 0.12, one two standard deviations above its usual change 0.5,
    four 0.88. Until a key has ``warmup`` changes behind it there is nothing to say what is
    usual, and it reads as steady. A key's reading is the highest of the changes read at once
    (a part may run more than once a moment, the second time on the same input, and a page
    asks less often than moments pass: what happened between two looks is not lost).
    ``values()``: each key's latest reading (a key that ran once, with no change yet, reads
    as steady)."""

    def __init__(self, window: int = 100, warmup: int = 3, queued: int = 256):
        self.window, self.warmup = max(int(window), 1), max(int(warmup), 0)
        self._last: Dict[Hashable, torch.Tensor] = {}
        self._queued: Dict[Hashable, Deque[torch.Tensor]] = {}
        self._queue_size = queued
        self._stats: Dict[Hashable, list] = {}          # key -> [n, mean, var, size]
        self._read: Dict[Hashable, float] = {}

    def feed(self, key: Hashable, output: object) -> None:
        """One output of ``key`` (see the class)."""
        now = summary(output)
        if now is None:
            return
        before = self._last.get(key)
        self._last[key] = now
        self._read.setdefault(key, squash(0.0))
        if before is not None and before.shape == now.shape and before.device == now.device:
            self._queued.setdefault(key, deque(maxlen=self._queue_size)).append(
                torch.stack([(now - before).abs().mean(), now.abs().mean()]))

    def read(self) -> Dict[Hashable, float]:
        """Score every queued change (see the class); returns the keys read anew, each with its
        highest reading among them."""
        keys = [k for k, q in self._queued.items() if q]
        fresh: Dict[Hashable, float] = {}
        for device in {self._queued[k][0].device for k in keys}:
            here = [k for k in keys if self._queued[k][0].device == device]
            counts = [len(self._queued[k]) for k in here]
            rows = torch.stack([row for k in here for row in self._queued[k]]).tolist()
            start = 0
            for key, count in zip(here, counts):
                for change, size in rows[start:start + count]:
                    if change == change and size == size:          # NaN: not scored
                        fresh[key] = max(fresh.get(key, 0.0), self._score(key, change, size))
                start += count
                self._queued[key].clear()
        self._read.update(fresh)
        return fresh

    def _score(self, key: Hashable, change: float, size: float) -> float:
        stats = self._stats.setdefault(key, [0, 0.0, 0.0, 0.0])
        n, mean, var, usual = stats
        z = (change - mean) / (math.sqrt(max(var, 0.0)) + 1e-3 * usual + 1e-12) if n >= self.warmup else 0.0
        n += 1
        rate = max(1.0 / n, 1.0 / self.window)
        delta = change - mean
        mean += rate * delta
        var = (1.0 - rate) * (var + rate * delta * delta)
        usual += rate * (size - usual)
        stats[:] = [n, mean, var, usual]
        return squash(z)

    def values(self) -> Dict[Hashable, float]:
        """Each key's latest reading, 0..1."""
        return dict(self._read)


def squash(z: float) -> float:
    """A change's z-score as a reading in 0..1: a logistic centred at 2 standard deviations."""
    return 1.0 / (1.0 + math.exp(-max(min(z - 2.0, 50.0), -50.0)))


def _contains_tensor(value: object) -> bool:
    if torch.is_tensor(value):
        return True
    if isinstance(value, dict):
        return any(_contains_tensor(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_tensor(v) for v in value)
    return False


class BrainProbe:
    """Forward hooks on every anatomical region that record how much each one's output changes.
    ``snapshot`` gives each region's change since the last moment against its usual change, 0..1
    (``ChangeMeter``; a region not yet run reads 0), and ``cause`` says which sensory region is
    driving the being; ``remove`` takes the hooks off."""

    REGIONS = (
        "visual_cortex",
        "auditory_cortex",
        "language_cortex",
        "language_production",
        "thalamus",
        "brainstem",
        "prefrontal_cortex",
        "hippocampus",
        "basal_ganglia",
        "insula",
        "amygdala",
        "anterior_cingulate",
        "parietal",
        "temporoparietal",
        "self_cortex",
        "default_mode",
        "hypothalamus",
        "cerebellum",
        "association",
        "inquiry",
    )

    def __init__(self, brain: Brain, window: int = 100):
        self._meter = ChangeMeter(window=window)
        self._handles = []
        for name in self.REGIONS:
            module = getattr(brain, name, None)
            if module is not None:
                self._handles.append(
                    module.register_forward_hook(self._make_hook(name))
                )

    def _make_hook(self, name: str):
        def hook(_module, _inputs, output) -> None:
            self._meter.feed(name, output)

        return hook

    def snapshot(self) -> Dict[str, float]:
        """Per-region change since the last moment against its usual change, 0..1 (0 for a
        region that has not run)."""
        self._meter.read()
        read = self._meter.values()
        return {name: read.get(name, 0.0) for name in self.REGIONS}

    def cause(self) -> Dict[str, object]:
        """Which sensory region is currently driving the being (normalized 0..1)."""
        activations = self.snapshot()
        inputs = {name: activations.get(name, 0.0) for name in _INPUT_REGIONS}
        dominant = max(inputs, key=inputs.get) if inputs else None
        return {"inputs": inputs, "dominant": dominant}

    def remove(self) -> None:
        """Take every hook off the brain."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
