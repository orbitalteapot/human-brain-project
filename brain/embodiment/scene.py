"""The scene cortex: what a body in a world perceives, as workspace tokens.

Each thing it sees, each voice, each sound and each event its own action caused is one
token — never pooled before the workspace, for the same reason vision hands it object
slots: binding a word to a thing needs the thing. A token is

    the kind's words + the name's words        through the brain's OWN lexicon
  + where it is and what state it is in         egocentric geometry, colour, flags, motion
  + what sort of token it is                    thing / voice / sound / event

The words go through the reading lexicon (``language_cortex.embedding``, the one table
reading and writing share in a subword brain), so the word "cup" seen and the word "cup"
heard begin as the same vector — and a gradient from either moves both. That is
grounding at the root, not a contrastive afterthought.

Two more tokens are its body: **proprioception** (posture, speed, holding, gaze, where
it stands) and the **efference copy** of the action it last sent. The workspace attends
over them on the same footing as everything it sees, so "what am I doing" and "what is
over there" are answered by one attention.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from .senses import EFFERENCE, FEATURES, PROPRIOCEPTION, TYPES


def pool_words(lexicon: nn.Embedding, ids: torch.Tensor, pad: int) -> torch.Tensor:
    """``[..., W]`` token ids to ``[..., D]``: the mean of the real tokens' rows (zero for
    an empty word). Read through the brain's own lexicon."""
    real = ids.ne(pad)
    embedded = lexicon(ids)
    weights = real.to(embedded.dtype).unsqueeze(-1)
    return (embedded * weights).sum(dim=-2) / weights.sum(dim=-2).clamp_min(1.0)


class SceneCortex(nn.Module):
    """``world`` (``brain/embodiment/senses.py``'s ``stack``) to workspace tokens."""

    #: The body's own tokens after the scene's: proprioception, then the efference copy.
    OWN = ("body", "efference")

    def __init__(self, cfg):
        super().__init__()
        dim = cfg.model_dim
        self.objects = int(cfg.scene_objects)
        self.features = nn.Sequential(nn.Linear(len(FEATURES), dim), nn.GELU(),
                                      nn.Linear(dim, dim))
        # A name is not a kind ("Ada" is not a sort of thing), so it is read through the
        # same lexicon and then moved into a subspace of its own.
        self.name_projection = nn.Linear(dim, dim)
        self.type_embedding = nn.Parameter(torch.randn(len(TYPES), dim) * 0.02)
        self.proprioception = nn.Sequential(nn.Linear(len(PROPRIOCEPTION), dim), nn.GELU(),
                                            nn.Linear(dim, dim))
        self.efference = nn.Sequential(nn.Linear(len(EFFERENCE), dim), nn.GELU(),
                                       nn.Linear(dim, dim))
        self.own_embedding = nn.Parameter(torch.randn(len(self.OWN), dim) * 0.02)
        self.norm = nn.LayerNorm(dim)

    @property
    def dtype(self) -> torch.dtype:
        return self.type_embedding.dtype

    def forward(self, world: Dict[str, torch.Tensor], lexicon: nn.Embedding,
                pad: int = 0) -> Dict[str, torch.Tensor]:
        dtype = self.dtype
        words = pool_words(lexicon, world["words"], pad).to(dtype)
        names = pool_words(lexicon, world["names"], pad).to(dtype)
        tokens = (words + self.name_projection(names)
                  + self.features(world["features"].to(dtype))
                  + self.type_embedding[world["types"]])
        tokens = self.norm(tokens)
        body = self.norm(self.proprioception(world["body"].to(dtype)) + self.own_embedding[0])
        copy = self.norm(self.efference(world["efference"].to(dtype)) + self.own_embedding[1])
        mask = world["mask"].bool()
        batch = tokens.shape[0]
        everything = torch.cat([tokens, body.unsqueeze(1), copy.unsqueeze(1)], dim=1)
        real = torch.cat([mask, mask.new_ones(batch, len(self.OWN))], dim=1)
        weights = real.to(dtype).unsqueeze(-1)
        latent = (everything * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return {
            "tokens": tokens,                    # [B, N, D] one per thing/voice/sound/event
            "mask": mask,                        # [B, N] real tokens
            "things": mask & world["types"].eq(TYPES.index("thing")),
            "body": body,                        # [B, D] proprioception
            "efference": copy,                   # [B, D] the last action, as sent
            "workspace": everything,             # [B, N + 2, D] what the workspace adds
            "padding": ~real,                    # [B, N + 2] True where nothing is
            "latent": latent,                    # [B, D] the scene, summarised
        }
