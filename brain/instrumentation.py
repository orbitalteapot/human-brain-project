"""Brain instrumentation: measure which regions are active each moment.

``BrainProbe`` attaches forward hooks to every anatomical region and records the
mean absolute activation of its output. This gives a live "which section is firing"
signal for the dashboard, and — restricted to the sensory regions — a simple
cause->effect readout of which input is currently driving the being.
"""

from __future__ import annotations

from typing import Dict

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


def _contains_tensor(value: object) -> bool:
    if torch.is_tensor(value):
        return True
    if isinstance(value, dict):
        return any(_contains_tensor(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_contains_tensor(v) for v in value)
    return False


class BrainProbe:
    """Forward hooks on every anatomical region that record how strongly each one is firing.
    ``snapshot`` gives each region's activation scaled to 0..1 by its own decaying peak, and
    ``cause`` says which sensory region is driving the being; ``remove`` takes the hooks off."""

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

    def __init__(self, brain: Brain, smoothing: float = 0.98):
        self._raw: Dict[str, float] = {}
        self._peak: Dict[str, float] = {name: 1e-6 for name in self.REGIONS}
        self._smoothing = smoothing
        self._handles = []
        for name in self.REGIONS:
            module = getattr(brain, name, None)
            if module is not None:
                self._handles.append(
                    module.register_forward_hook(self._make_hook(name))
                )

    def _make_hook(self, name: str):
        def hook(_module, _inputs, output) -> None:
            self._raw[name] = _mean_abs(output)

        return hook

    def snapshot(self) -> Dict[str, float]:
        """Per-region activation normalized to 0..1 by a decaying running peak."""
        activations: Dict[str, float] = {}
        for name in self.REGIONS:
            value = self._raw.get(name, 0.0)
            peak = max(self._peak[name] * self._smoothing, value, 1e-6)
            self._peak[name] = peak
            activations[name] = min(value / peak, 1.0)
        return activations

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
