"""The bridge: many frames of film become a few tokens the language core can read.

This module is the only thing that has to be trained to connect a pretrained vision
tower to a pretrained language core, and it is small enough to train on one consumer
GPU in hours rather than months. That asymmetry is the whole reason the system is
buildable at this budget.

The arithmetic that forces the design. A two-hour film sampled at 1 fps is 7,200
frames. A SigLIP tower emits 196 tokens per frame, so the naive encoding is 1.4
million tokens — three orders of magnitude past any context window, and quadratic
attention makes the gap worse than it looks.

So compression happens twice, at two different timescales:

1. **Within a scene** — a ``PerceiverResampler`` cross-attends a fixed set of learned
   latents over every patch of every frame in the scene, returning a constant
   ``latents`` tokens no matter how long the scene ran. Constant, not proportional:
   a thirty-second scene and a three-second scene both become sixteen tokens, which
   is what keeps a whole film's worth of scenes bounded.
2. **Across the film** — scenes become *text* (see ``brain/film/watch.py``), and text
   is what the episodic store retrieves over. Language is a far better compression of
   "what happened" than any fixed-width vector, and it is inspectable: you can read
   the model's memory of the film and see where it was wrong.

The resampler carries a temporal position embedding, so "he picks it up and *then*
puts it down" is expressible. Without it the latents see a bag of frames and event
order is unrecoverable — the single most common failure in long-video QA.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class _CrossAttentionBlock(nn.Module):
    """One Perceiver layer: the latents cross-attend over the frame tokens (pre-normed, residual),
    then pass through a GELU feed-forward (pre-normed, residual)."""

    def __init__(self, dim: int, heads: int, context_dim: int):
        super().__init__()
        self.norm_latents = nn.LayerNorm(dim)
        self.norm_context = nn.LayerNorm(context_dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_kv = nn.Linear(context_dim, dim * 2, bias=False)
        self.to_out = nn.Linear(dim, dim, bias=False)
        self.heads = heads
        self.head_dim = dim // heads

        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)
        )

    def forward(
        self, latents: torch.Tensor, context: torch.Tensor, mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """``latents`` ``(batch, L, dim)`` updated from ``context`` ``(batch, tokens, context_dim)``;
        ``mask`` ``(batch, tokens)`` is True where a context token is real. Returns ``(batch, L, dim)``."""
        batch, num_latents, _ = latents.shape
        q = self.to_q(self.norm_latents(latents))
        k, v = self.to_kv(self.norm_context(context)).chunk(2, dim=-1)

        def split(t):
            return t.view(batch, -1, self.heads, self.head_dim).transpose(1, 2)

        attn_mask = None
        if mask is not None:
            attn_mask = mask[:, None, None, :].expand(batch, self.heads, num_latents, -1)
        attended = F.scaled_dot_product_attention(
            split(q), split(k), split(v), attn_mask=attn_mask
        )
        attended = attended.transpose(1, 2).reshape(batch, num_latents, -1)
        latents = latents + self.to_out(attended)
        return latents + self.ffn(self.norm_ffn(latents))


class PerceiverResampler(nn.Module):
    """Compress a variable number of frame tokens into a fixed number of latents."""

    def __init__(
        self,
        input_dim: int,
        dim: int = 1024,
        latents: int = 16,
        depth: int = 2,
        heads: int = 8,
        max_frames: int = 64,
    ):
        super().__init__()
        self.latents = nn.Parameter(torch.randn(latents, dim) * 0.02)
        self.time_embedding = nn.Parameter(torch.randn(max_frames, input_dim) * 0.02)
        self.max_frames = max_frames
        self.blocks = nn.ModuleList(
            _CrossAttentionBlock(dim, heads, input_dim) for _ in range(depth)
        )
        self.norm = nn.LayerNorm(dim)

    def forward(
        self, features: torch.Tensor, frame_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """``features`` is ``[B, T, N, D]`` — T frames of N tokens. Returns ``[B, L, dim]``.

        ``frame_mask`` marks real frames ``[B, T]``; a scene shorter than the batch's
        longest is padded, and without the mask the latents would attend to zeros as
        though they were content.
        """
        batch, frames, tokens, _ = features.shape
        if frames > self.max_frames:
            # Sample evenly rather than truncating: the end of a long scene usually
            # carries the outcome, and truncation throws exactly that away.
            index = torch.linspace(0, frames - 1, self.max_frames, device=features.device)
            index = index.round().long()
            features = features[:, index]
            frame_mask = None if frame_mask is None else frame_mask[:, index]
            frames = self.max_frames

        features = features + self.time_embedding[:frames].unsqueeze(0).unsqueeze(2)
        context = features.reshape(batch, frames * tokens, -1)

        mask = None
        if frame_mask is not None:
            mask = frame_mask.unsqueeze(-1).expand(batch, frames, tokens)
            mask = mask.reshape(batch, frames * tokens)

        latents = self.latents.unsqueeze(0).expand(batch, -1, -1).to(features.dtype)
        for block in self.blocks:
            latents = block(latents, context, mask)
        return self.norm(latents)


class VisionProjector(nn.Module):
    """Frames of a scene to tokens in the language core's embedding space.

    The two-layer GELU MLP on the output is the LLaVA-1.5 finding: a linear map
    measurably underfits the vision-to-language interface, and a deeper stack buys
    nothing. It is the cheapest part of the system and worth getting right.
    """

    def __init__(
        self,
        vision_dim: int,
        core_dim: int,
        latents: int = 16,
        depth: int = 2,
        heads: int = 8,
        resampler_dim: Optional[int] = None,
        max_frames: int = 64,
    ):
        super().__init__()
        inner = resampler_dim or min(core_dim, 1024)
        self.resampler = PerceiverResampler(
            input_dim=vision_dim, dim=inner, latents=latents,
            depth=depth, heads=heads, max_frames=max_frames,
        )
        self.projection = nn.Sequential(
            nn.Linear(inner, core_dim), nn.GELU(), nn.Linear(core_dim, core_dim)
        )
        self.num_tokens = latents

    def forward(
        self, features: torch.Tensor, frame_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """``[B, T, N, D_vision]`` to ``[B, latents, D_core]``."""
        return self.projection(self.resampler(features, frame_mask))
