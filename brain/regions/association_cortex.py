"""Association cortex: cross-modal binding.

Where words become attached to things. The earlier version compared one vector for an
entire utterance against one vector per object, which could at best learn a scene-level
topic match — there was no representation of an individual word to bind with.

Binding now happens token to slot: every word attends over every object, and the
alignment that falls out is the grounding.

**An objective, not a stage of the moment.** Nothing in a moment reads what this region
computes: ``Brain.think`` reports the alignment (``word_object_alignment``,
``binding_strength``) and a conversation's moment does not run it. What it is for is
training: the grounding loss (``LifespanTrainer``: the grounded utterance against what
was said) and the audio-visual one send their gradient into the object slots and the
word tokens the workspace attends over, so the representations the workspace binds are
shaped to be bindable. Feeding its alignment back into the workspace was considered and
not done (docs/brain-map.md): the grounded words are a softmax-weighted mixture of the
slots, so a token of them adds no information the workspace lacks — the words follow
the objects in its sequence and attend to them in every layer — and it would add a
stream the introspective test and the thalamic gain do not cover.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import modalities
from ..config import Config


class AssociationCortex(nn.Module):
    """Cross-modal binding: each word attends over the objects in view (``ground_words_to_objects``),
    and sight and sound are projected into one space for audio-visual alignment when it has both.
    Trained through its objectives; nothing in a moment reads it."""

    def __init__(self, cfg: Config):
        super().__init__()
        dim = cfg.model_dim
        # Audio-visual alignment needs both senses; binding words to objects needs
        # sight. A brain made without sight has no association cortex at all
        # (``Brain.__init__``, ``brain/modalities.py``).
        if modalities.sees(cfg) and modalities.hears(cfg):
            self.video_projector = nn.Linear(dim, dim)
            self.audio_projector = nn.Linear(dim, dim)
        self.text_projector = nn.Linear(dim, dim)
        self.object_projector = nn.Linear(dim, dim)
        self.word_query = nn.Linear(dim, dim)
        self.temperature = cfg.contrastive_temperature

    def ground_words_to_objects(
        self,
        object_slots: torch.Tensor,
        text_tokens: torch.Tensor,
        text_padding: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Align each word to the objects present.

        ``object_slots`` [B, T, K, D] (averaged over the window) · ``text_tokens``
        [B, L, D]. Returns the alignment [B, L, K] and, per word, the object mixture
        it selected.
        """
        slots = object_slots.mean(dim=1) if object_slots.dim() == 4 else object_slots
        keys = F.normalize(self.object_projector(slots), dim=-1)
        queries = F.normalize(self.word_query(text_tokens), dim=-1)

        alignment = torch.einsum("bld,bkd->blk", queries, keys) / self.temperature
        attention = alignment.softmax(dim=-1)
        grounded = torch.einsum("blk,bkd->bld", attention, slots)

        if text_padding is not None:
            live = (~text_padding).unsqueeze(-1).to(grounded.dtype)
            grounded = grounded * live
            # Padding must not vote in the utterance-level summary below.
            weight = live
        else:
            weight = torch.ones_like(grounded[..., :1])

        utterance = (grounded * weight).sum(1) / weight.sum(1).clamp_min(1.0)
        return {
            "alignment": attention,
            "grounded_words": grounded,
            "grounded_utterance": utterance,
            # Max over objects: a word that matches nothing strongly has no referent,
            # which is what makes it worth asking about.
            "binding_strength": attention.max(dim=-1).values,
        }
