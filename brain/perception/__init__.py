"""Perception: film in, tokens the language core can attend over."""

from .projector import PerceiverResampler, VisionProjector
from .scenes import Scene, dialogue_between, segment, visual_novelty
from .vision import OpenVision, ScratchVision, VisionEncoder, VisionSpec, build_vision

__all__ = [
    "OpenVision",
    "PerceiverResampler",
    "Scene",
    "ScratchVision",
    "VisionEncoder",
    "VisionProjector",
    "VisionSpec",
    "build_vision",
    "dialogue_between",
    "segment",
    "visual_novelty",
]
