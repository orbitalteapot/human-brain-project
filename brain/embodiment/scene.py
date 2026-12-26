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

**Depth** (API 3, the ``depth`` modality only): a small convolutional encoder reads the
depth image (nearness and where there is a reading, ``senses.depth_input``) into one token
per quarter of the view — where the free space and the obstacles are — after the body's
two. They are trained as every scene token is: by the world model predicting the next
workspace (its EMA target perceives the same depth) and through the motor cortex, which
acts from the workspace. A brain made without depth has no such module and no such tokens.

The proprioceptive token also carries **which body it is in** (``world["build"]``, the
body descriptor of ``brain/embodiment/bodies.py``): its self's own token says what body
it has, beside how that body is now. Its weight starts at zero, so a brain made before
the descriptor perceives exactly as it did (``docs/body-change.md``).
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from .bodies import DESCRIPTOR, descriptor_tensor
from .senses import EFFERENCE, FEATURES, PROPRIOCEPTION, TYPES


class DepthEncoder(nn.Module):
    """``[B, 2, S, S]`` depth (nearness, valid) to ``[B, 4, D]``: one token per quarter."""

    #: Tokens: the view's quarters, top-left, top-right, bottom-left, bottom-right.
    TOKENS = 4

    def __init__(self, dim: int):
        super().__init__()
        self.convolutions = nn.Sequential(
            nn.Conv2d(2, 16, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d(2),
        )
        self.projection = nn.Linear(64, dim)
        self.position = nn.Parameter(torch.randn(self.TOKENS, dim) * 0.02)
        self.norm = nn.LayerNorm(dim)

    def forward(self, depth: torch.Tensor) -> torch.Tensor:
        """``[B, 2, S, S]`` depth to its four quarter tokens, ``[B, 4, D]``."""
        dtype = self.position.dtype
        features = self.convolutions(depth.to(dtype))            # [B, 64, 2, 2]
        quarters = features.flatten(2).transpose(1, 2)           # [B, 4, 64]
        return self.norm(self.projection(quarters) + self.position)


class BodyInput(nn.Module):
    """``x @ weight.T`` with a weight that starts at zero (and draws nothing from the
    random stream): a reading of the body descriptor added where a brain made before it
    had nothing, so it changes nothing until it is learned. It is never dead: the
    descriptor is never all zeros (``bodies.DESCRIPTOR``), so whatever reaches the sum
    it joins reaches the weight."""

    def __init__(self, inputs: int, outputs: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(outputs, inputs))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` through the (initially zero) weight, in the weight's dtype."""
        return torch.nn.functional.linear(x.to(self.weight.dtype), self.weight)


def build_of(world: Dict[str, torch.Tensor], batch: int, device, dtype) -> torch.Tensor:
    """This moment's body descriptor, ``[B, len(DESCRIPTOR)]``: the world's own
    (``senses.stack``), or the human body's for a stretch recorded before it existed."""
    found = world.get("build") if isinstance(world, dict) else None
    if found is not None:
        return found.to(device, dtype)
    return descriptor_tensor(None, batch, device, dtype)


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
        # Which body it is in, read into its body's token (zero at first: nothing changes;
        # it draws nothing from the random stream).
        self.build = BodyInput(len(DESCRIPTOR), dim)
        # API 3: only a body with a depth sense has one (made last: every other module's
        # random draws are as they were).
        if "depth" in (getattr(cfg, "modalities", None) or ()):
            self.depth = DepthEncoder(dim)

    @property
    def dtype(self) -> torch.dtype:
        """The dtype its parameters are kept in."""
        return self.type_embedding.dtype

    def forward(self, world: Dict[str, torch.Tensor], lexicon: nn.Embedding,
                pad: int = 0) -> Dict[str, torch.Tensor]:
        """``world`` (``senses.stack``'s tensors) to the scene's tokens: one per thing, voice,
        sound and event (kind's words, name's words, features, type), then its body's two
        (proprioception with which body it is in, and the efference copy), then the depth quarters
        when it has a depth sense. Returns them with their masks, the parts the workspace adds and
        a masked mean of them all (``latent``)."""
        dtype = self.dtype
        words = pool_words(lexicon, world["words"], pad).to(dtype)
        names = pool_words(lexicon, world["names"], pad).to(dtype)
        tokens = (words + self.name_projection(names)
                  + self.features(world["features"].to(dtype))
                  + self.type_embedding[world["types"]])
        tokens = self.norm(tokens)
        build = build_of(world, tokens.shape[0], tokens.device, dtype)
        body = self.norm(self.proprioception(world["body"].to(dtype)) + self.own_embedding[0]
                         + self.build(build))
        copy = self.norm(self.efference(world["efference"].to(dtype)) + self.own_embedding[1])
        mask = world["mask"].bool()
        batch = tokens.shape[0]
        parts = [tokens, body.unsqueeze(1), copy.unsqueeze(1)]
        real_parts = [mask, mask.new_ones(batch, len(self.OWN))]
        depth = getattr(self, "depth", None)
        if depth is not None:
            image = world.get("depth")
            if image is None:
                image = torch.zeros(batch, 2, 8, 8, device=tokens.device, dtype=dtype)
            parts.append(depth(image))
            # A moment without a depth image (its eyes shut, no sensor) adds nothing.
            seen = image[:, 1].flatten(1).gt(0).any(-1)
            real_parts.append(seen.unsqueeze(1).expand(batch, DepthEncoder.TOKENS))
        everything = torch.cat(parts, dim=1)
        real = torch.cat(real_parts, dim=1)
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
            "build": build,                      # [B, len(DESCRIPTOR)] which body it is in
        }
