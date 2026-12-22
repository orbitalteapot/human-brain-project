"""Modern transformer primitives, shared by every part of the brain.

The cortices were built on ``nn.TransformerEncoderLayer`` — multi-head attention,
LayerNorm, a GELU feed-forward, and absolute positions added to the input. That is a
2017 block. The language core added in ``brain/core/model.py`` already uses a current
one, which left the brain in the odd position of having its reasoning substrate
modernized and its sensory cortices not.

This module holds the primitives both now use, so there is one implementation of each
rather than two that drift:

**RMSNorm** — one statistic instead of two. On a bandwidth-limited machine that is not
a rounding error: normalization is pure memory traffic, and there is one fewer pass
over the activations.

**Grouped-query attention** — fewer key/value heads than query heads. Originally a
KV-cache optimization for generation, it matters here for a different reason: the
attention projections are a large share of the weights a training step must stream, and
GQA cuts the K and V halves by ``n_heads / n_kv_heads``.

**SwiGLU** — better loss per parameter than a GELU MLP at every scale anyone has
published. Three matrices of width ``8/3 d`` instead of two of width ``4 d``, so the
parameter count is matched on purpose.

**Rotary positions** — relative rather than absolute, so a sequence longer than
anything seen in training still gets sensible positions. For the auditory cortex that
is the whole game: utterances vary in length freely, and an absolute table caps them at
whatever the training window happened to be.

A note on where rotary does *not* belong. The visual cortex adds **2-D** sine/cosine
positions across the patch grid, which is the right encoding for a grid and carries
information one-dimensional rotary cannot express. Those call sites keep their additive
positions and take only the block. Position scheme and block are independent choices,
and conflating them would quietly lose the second dimension.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class RMSNorm(nn.Module):
    """Root-mean-square normalization, computed in fp32."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # fp32 regardless of the activation dtype: the mean of squares over a few
        # thousand channels exhausts bf16's mantissa long before its exponent, and the
        # resulting norm is visibly wrong rather than slightly wrong.
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rotary(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate queries and keys. ``q``/``k`` are [B, H, T, D]; cos/sin are [T, D/2]."""
    cos = torch.cat([cos, cos], dim=-1)[None, None]
    sin = torch.cat([sin, sin], dim=-1)[None, None]
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class Rotary(nn.Module):
    """Rotary position tables, grown on demand.

    Unlearned and unbounded: a longer sequence than any seen before simply extends the
    table. That is the property an absolute embedding cannot have, and the reason the
    auditory cortex can hear an utterance longer than its training window.
    """

    def __init__(self, head_dim: int, theta: float = 10_000.0, scaling: float = 1.0):
        super().__init__()
        if head_dim % 2:
            raise ValueError("rotary needs an even head dimension")
        self.head_dim = head_dim
        self.scaling = max(scaling, 1.0)
        inverse = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inverse_frequency", inverse, persistent=False)
        self._length = 0
        self._cos: Optional[torch.Tensor] = None
        self._sin: Optional[torch.Tensor] = None

    def forward(
        self, length: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if (
            self._cos is None or length > self._length
            or self._cos.device != device or self._cos.dtype != dtype
        ):
            position = torch.arange(length, device=device, dtype=torch.float32)
            if self.scaling > 1.0:
                position = position / self.scaling
            angles = torch.outer(position, self.inverse_frequency.to(device))
            self._cos, self._sin = angles.cos().to(dtype), angles.sin().to(dtype)
            self._length = length
        return self._cos[:length], self._sin[:length]


class SwiGLU(nn.Module):
    """Gated feed-forward. Hidden width defaults to 8/3 d, matching a 4 d GELU MLP."""

    def __init__(self, dim: int, hidden: Optional[int] = None, dropout: float = 0.0):
        super().__init__()
        if hidden is None:
            hidden = 256 * ((int(8 * dim / 3) + 255) // 256)
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x)))


class GroupedQueryAttention(nn.Module):
    """Self-attention with fewer key/value heads than query heads."""

    def __init__(
        self,
        dim: int,
        heads: int,
        kv_heads: Optional[int] = None,
        dropout: float = 0.0,
        rotary: bool = True,
        rope_theta: float = 10_000.0,
    ):
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        kv_heads = kv_heads or max(heads // 4, 1)
        if heads % kv_heads:
            raise ValueError("heads must be divisible by kv_heads")

        self.heads, self.kv_heads = heads, kv_heads
        self.head_dim = dim // heads
        self.repeats = heads // kv_heads
        self.dropout = dropout

        self.q_proj = nn.Linear(dim, heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(heads * self.head_dim, dim, bias=False)
        self.rotary = Rotary(self.head_dim, theta=rope_theta) if rotary else None

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        causal: bool = False,
    ) -> torch.Tensor:
        """``x`` is [B, T, D]. ``padding_mask`` marks **real** tokens, [B, T]."""
        batch, length, _ = x.shape
        q = self.q_proj(x).view(batch, length, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)

        if self.rotary is not None:
            cos, sin = self.rotary(length, x.device, q.dtype)
            q, k = apply_rotary(q, k, cos, sin)

        if self.repeats > 1:
            # repeat_interleave, not repeat: query head h must see group h // repeats,
            # and `repeat` would pair it with the wrong group.
            k = k.repeat_interleave(self.repeats, dim=1)
            v = v.repeat_interleave(self.repeats, dim=1)

        mask = None
        if padding_mask is not None:
            mask = torch.zeros(batch, 1, 1, length, device=x.device, dtype=q.dtype)
            mask = mask.masked_fill(~padding_mask[:, None, None, :], float("-inf"))
            # A row that is entirely padding would softmax over all -inf and produce
            # NaN. Such rows are themselves padding and their output is discarded, so
            # letting them attend to everything is both harmless and finite.
            empty = (~padding_mask).all(dim=-1)
            if bool(empty.any()):
                mask = mask.masked_fill(empty[:, None, None, None], 0.0)
            if causal:
                triangle = torch.ones(length, length, device=x.device, dtype=torch.bool).tril()
                mask = mask.masked_fill(~triangle[None, None], float("-inf"))

        if mask is None and causal:
            # No padding to combine with, so the flash kernel can do the masking.
            attended = F.scaled_dot_product_attention(
                q, k, v, is_causal=True,
                dropout_p=self.dropout if self.training else 0.0,
            )
        else:
            attended = F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask,
                dropout_p=self.dropout if self.training else 0.0,
            )
        return self.o_proj(attended.transpose(1, 2).reshape(batch, length, -1))


class CorticalBlock(nn.Module):
    """Pre-norm block: RMSNorm, grouped-query attention, RMSNorm, SwiGLU."""

    def __init__(
        self,
        dim: int,
        heads: int,
        kv_heads: Optional[int] = None,
        dropout: float = 0.0,
        rotary: bool = True,
        rope_theta: float = 10_000.0,
        depth: int = 1,
    ):
        super().__init__()
        self.attention_norm = RMSNorm(dim)
        self.attention = GroupedQueryAttention(
            dim, heads, kv_heads, dropout=dropout, rotary=rotary, rope_theta=rope_theta
        )
        self.ffn_norm = RMSNorm(dim)
        self.ffn = SwiGLU(dim, dropout=dropout)

        # Scale the residual projections down by depth, or the residual stream's
        # variance grows with the layer count and a deep stack starts badly conditioned.
        scale = (2 * max(depth, 1)) ** -0.5
        nn.init.normal_(self.attention.o_proj.weight, std=0.02 * scale)
        nn.init.normal_(self.ffn.down_proj.weight, std=0.02 * scale)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: Optional[torch.Tensor] = None,
        causal: bool = False,
    ) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x), padding_mask, causal)
        return x + self.ffn(self.ffn_norm(x))


class CorticalEncoder(nn.Module):
    """A stack of modern blocks, optionally recomputed in the backward pass.

    The interface matches the ``nn.TransformerEncoder`` it replaces — including
    ``src_key_padding_mask``, which keeps PyTorch's inverted convention where ``True``
    marks padding — so the call sites did not have to change their masking.
    """

    def __init__(
        self,
        dim: int,
        heads: int,
        num_layers: int,
        kv_heads: Optional[int] = None,
        dropout: float = 0.0,
        rotary: bool = True,
        rope_theta: float = 10_000.0,
        gradient_checkpointing: bool = False,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            CorticalBlock(
                dim, heads, kv_heads, dropout=dropout, rotary=rotary,
                rope_theta=rope_theta, depth=num_layers,
            )
            for _ in range(num_layers)
        )
        self.gradient_checkpointing = gradient_checkpointing
        # Read by the cortices: a stack with rotary positions needs none added to its
        # input, and one without needs the caller's own (2-D for the patch grid).
        self.rotary = rotary

    def forward(
        self,
        src: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        src_key_padding_mask: Optional[torch.Tensor] = None,
        is_causal: bool = False,
    ) -> torch.Tensor:
        if mask is not None:
            # Refusing is the point. The narrative cortex passes an explicit causal
            # mask, and an encoder that accepted the argument and quietly dropped it
            # would let that module see the future — making its next-event objective
            # trivially solvable and the failure invisible. Causal masking is available
            # through ``is_causal``; anything else must be asked for deliberately.
            raise NotImplementedError(
                "CorticalEncoder takes is_causal, not an explicit attention mask. "
                "Pass is_causal=True for causal attention."
            )

        # PyTorch's convention is True == padding; this module's attention takes the
        # opposite, so invert once here rather than at six call sites.
        keep = None if src_key_padding_mask is None else ~src_key_padding_mask.bool()

        out = src
        for layer in self.layers:
            if self.gradient_checkpointing and self.training and out.requires_grad:
                out = checkpoint(layer, out, keep, is_causal, use_reentrant=False)
            else:
                out = layer(out, keep, is_causal)
        return out
