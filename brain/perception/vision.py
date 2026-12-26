"""Seeing: frames in, feature tokens out.

Two encoders behind one interface, for the same reason the language core has two.

``OpenVision``     a pretrained image tower (SigLIP or CLIP). Trained on billions of
                   captioned images, which is precisely the supervision that is not
                   available from one person's video folder.
``ScratchVision``  the project's original ``VisualCortex``, whose slot attention
                   decomposes a scene into objects. Every weight trained by you.

The honest comparison: for "what is happening in this shot", the pretrained tower
wins by a distance no amount of training on a home video collection closes, because
the gap is data, not architecture. For "which object is which, across a cut", slot
attention is doing something the flat tower does not do at all. They are kept as
alternatives rather than one being deleted, and ``--vision`` picks.

Both return ``[B, N, D]`` — N feature tokens of width D for one frame — so the
projector downstream does not care which produced them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F


class VisionEncoder(Protocol):
    """What the projector needs of a vision encoder: its output width, its image size and ``encode``."""

    output_dim: int
    image_size: int

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """Feature tokens ``(batch, N, D)`` for ``frames`` ``(batch, 3, H, W)``."""
        ...


@dataclass
class VisionSpec:
    """Which vision encoder to build: ``scratch`` (the brain's own visual cortex) or ``open`` (the
    pretrained tower ``name``), the image size and the device."""

    kind: str = "scratch"           # scratch | open
    name: str = "google/siglip-base-patch16-224"
    image_size: int = 224
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.kind not in {"scratch", "open"}:
            raise ValueError("vision kind must be 'scratch' or 'open'")


class OpenVision(nn.Module):
    """A pretrained image tower. Frozen — only the projector below it trains."""

    def __init__(self, model, image_size: int, mean, std):
        super().__init__()
        self.model = model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.image_size = image_size
        self.output_dim = model.config.hidden_size
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    @classmethod
    def load(cls, spec: VisionSpec) -> "OpenVision":
        """The pretrained image tower ``spec`` names, from the local model cache only, with its text
        tower (for SigLIP or CLIP) left behind and the processor's input size and normalization."""
        from transformers import AutoConfig, AutoImageProcessor, AutoModel

        from ..hub import cached

        processor = cached(AutoImageProcessor.from_pretrained, spec.name)   # the cache only
        config = cached(AutoConfig.from_pretrained, spec.name)
        model = cached(AutoModel.from_pretrained, spec.name)
        # SigLIP and CLIP both wrap the image tower; take it alone so no text encoder
        # is carried into VRAM for nothing.
        tower = getattr(model, "vision_model", model)
        tower.config = getattr(config, "vision_config", config)
        size = processor.size
        edge = size.get("height") or size.get("shortest_edge") or spec.image_size
        return cls(tower, edge, processor.image_mean, processor.image_std)

    @torch.no_grad()
    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """``frames`` are ``[B, 3, H, W]`` in [0, 1]. Returns ``[B, N, D]``."""
        if frames.shape[-1] != self.image_size or frames.shape[-2] != self.image_size:
            frames = F.interpolate(
                frames, size=(self.image_size, self.image_size),
                mode="bilinear", align_corners=False,
            )
        normalized = (frames - self.mean) / self.std
        out = self.model(pixel_values=normalized.to(self.model.dtype))
        return out.last_hidden_state


class ScratchVision(nn.Module):
    """The original object-centric visual cortex, used as a feature encoder.

    Its slots are exactly the right shape for this job: a handful of tokens, each
    standing for a thing in the scene rather than a patch of the image.
    """

    def __init__(self, cfg):
        super().__init__()
        from ..regions.visual_cortex import VisualCortex

        self.cortex = VisualCortex(cfg)
        self.image_size = cfg.image_size
        self.output_dim = cfg.model_dim
        self.frames_per_window = cfg.video_frames

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        """``frames`` are ``[B, 3, H, W]``. Returns one token per object slot."""
        if frames.shape[-1] != self.image_size or frames.shape[-2] != self.image_size:
            frames = F.interpolate(
                frames, size=(self.image_size, self.image_size),
                mode="bilinear", align_corners=False,
            )
        # VisualCortex consumes a window; a single frame is a window of one.
        window = frames.unsqueeze(1).expand(-1, self.frames_per_window, -1, -1, -1)
        out = self.cortex(window, decode=False)
        return out["slots"][:, -1]


def build_vision(spec: VisionSpec, cfg=None) -> nn.Module:
    """The vision encoder ``spec`` asks for. The scratch encoder is a ``VisualCortex`` and needs the
    brain's ``cfg``."""
    if spec.kind == "open":
        return OpenVision.load(spec)
    if cfg is None:
        raise ValueError("the scratch vision encoder needs the legacy brain Config")
    return ScratchVision(cfg)
