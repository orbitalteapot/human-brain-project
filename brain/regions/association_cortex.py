"""Association cortex: cross-modal binding.

Projects modality latents into a shared space for contrastive alignment and grounds
spoken language to the visual object candidates produced by the visual cortex.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Config


class AssociationCortex(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        dim = cfg.model_dim
        self.video_projector = nn.Linear(dim, dim)
        self.audio_projector = nn.Linear(dim, dim)
        self.text_projector = nn.Linear(dim, dim)
        self.object_projector = nn.Linear(dim, dim)
        self.text_object_query = nn.Linear(dim, dim)

    def ground_text_to_objects(
        self, object_slots: torch.Tensor, text_latent: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Average each persistent slot through the short visual window, then let speech
        # select the object candidates that best explain the utterance.
        slots = object_slots.mean(dim=1)
        keys = F.normalize(self.object_projector(slots), dim=-1)
        query = F.normalize(self.text_object_query(text_latent), dim=-1).unsqueeze(1)
        attention = torch.einsum("bqd,bkd->bqk", query, keys).softmax(dim=-1)
        grounded = torch.einsum("bqk,bkd->bqd", attention, slots).squeeze(1)
        return grounded, attention.squeeze(1)
