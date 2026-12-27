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

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


#: The rank of a training head's projection in a brain wider than it (``projection_head``).
HEAD_RANK = 128


def projection_head(dim: int, rank: int = HEAD_RANK) -> nn.Module:
    """A training objective's projection head from ``dim`` to ``dim``: a full ``Linear`` in a brain
    no wider than ``rank``, and through a ``rank``-wide bottleneck in a wider one (``2 dim rank``
    parameters, not ``dim**2``: at a life's width a full head per objective would cost its night
    the memory of a layer). Contrastive heads need little rank (Chen et al. 2020 project to 128)."""
    if dim <= rank:
        return nn.Linear(dim, dim)
    return nn.Sequential(nn.Linear(dim, rank, bias=False), nn.Linear(rank, dim))


class RMSNorm(nn.Module):
    """Root-mean-square normalization, computed in fp32."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` ``(..., dim)`` divided by its root mean square over the last axis and scaled; same
        shape and dtype."""
        # fp32 regardless of the activation dtype: the mean of squares over a few
        # thousand channels exhausts bf16's mantissa long before its exponent, and the
        # resulting norm is visibly wrong rather than slightly wrong.
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


class GrownLayerNorm(nn.LayerNorm):
    """A LayerNorm over a residual stream grown wider (``brain/growth/width.py``): its mean and
    variance are those of the ``born`` channels it was made over, so with the new channels at
    zero it computes exactly what it did; the new channels are normalised by those statistics.
    A LayerNorm's gain cannot do this: over a zero-padded vector its mean is ``D/D'`` of the old
    one, which moves every centred value by an amount that depends on the input. The same
    parameters as ``nn.LayerNorm`` (a checkpoint loads either way)."""

    def __init__(self, dim: int, born: int, eps: float = 1e-5):
        super().__init__(dim, eps=eps)
        self.born = int(born)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` normalised by its first ``born`` channels' mean and variance, then scaled and shifted."""
        kept = x[..., : self.born].float()
        mean = kept.mean(-1, keepdim=True)
        variance = kept.var(-1, unbiased=False, keepdim=True)
        out = (x.float() - mean) * torch.rsqrt(variance + self.eps)
        return (out * self.weight.float() + self.bias.float()).to(x.dtype)


def born_norms(module: nn.Module, cfg, prefix: str = "") -> int:
    """A brain whose width grew (``brain/growth/width.py``) made again with the norms it grew with,
    from ``cfg.width_norms`` (JSON: ``layer``, the LayerNorms by path and the width each was born
    over; ``rms``, the RMSNorms by path and the factor their epsilon was scaled by, the root of
    which their gains carry): a LayerNorm keeps its statistics on its born channels
    (``GrownLayerNorm``), an RMSNorm its scaled epsilon, so it computes what the grown one did.
    ``prefix``: ``module``'s path in the record (``narrative.`` for the trainer's narrative).
    Returns how many norms it changed; nothing for a brain that never grew wider."""
    import json

    text = getattr(cfg, "width_norms", "") or ""
    if not text:
        return 0
    record = json.loads(text)
    layers, rms = record.get("layer", {}), record.get("rms", {})
    changed = 0
    for path, child in module.named_modules():
        key = prefix + path
        if key in layers and isinstance(child, nn.LayerNorm):
            if not isinstance(child, GrownLayerNorm):
                child.__class__ = GrownLayerNorm
            child.born = int(layers[key])
            changed += 1
        elif key in rms and isinstance(child, (RMSNorm, ZeroCenteredRMSNorm)) \
                and not getattr(child, "_born_eps", False):
            child.eps = child.eps * float(rms[key])
            child._born_eps = True
            changed += 1
    return changed


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """The two halves of the last axis swapped, the second negated: the rotation rotary positions use."""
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

    def _apply(self, fn, recurse: bool = True):
        """Move with the module, but keep the frequencies float32: cast to bf16 with the
        brain, their 8-bit mantissa would put a far position's angle a large fraction of a
        radian off, and the same weights would see other positions in another precision.
        The table held before the cast is restored on the device the cast left it on."""
        original = self._buffers.get("inverse_frequency")
        super()._apply(fn, recurse)
        moved = self._buffers.get("inverse_frequency")
        if original is not None and moved is not None and moved.dtype != torch.float32:
            self._buffers["inverse_frequency"] = original.to(device=moved.device, dtype=torch.float32)
        return self

    def forward(
        self, length: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(cos, sin)``, each ``(length, head_dim / 2)``, for positions ``0..length-1``. The table is
        recomputed only when a longer sequence, another device or another dtype asks for it."""
        if (
            self._cos is None or length > self._length
            or self._cos.device != device or self._cos.dtype != dtype
        ):
            position = torch.arange(length, device=device, dtype=torch.float32)
            if self.scaling > 1.0:
                # Position interpolation: a longer context is squeezed into the range of
                # positions the stack was trained on.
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
        """``down(silu(gate(x)) * up(x))`` for ``x`` ``(..., dim)``, plus the units a night is still
        trying when it has any."""
        out = self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
        # Units a night is still trying (brain/growth/ops.py's widen): their own SwiGLU,
        # added until they are folded into this one or taken out again.
        extra = self._modules.get("extra")
        if extra is not None:
            out = out + extra.down_proj(F.silu(extra.gate_proj(x)) * extra.up_proj(x))
        return self.dropout(out)


def resize_feedforward(stack: nn.Module, hidden: int) -> int:
    """Give every block of ``stack`` a feed-forward of ``hidden`` units (a fresh SwiGLU
    where the width differs: its weights come from a checkpoint). How a brain whose
    workspace was widened (``brain/growth/ops.py``) is rebuilt; returns how many changed."""
    changed = 0
    for layer in getattr(stack, "layers", ()):
        ffn = getattr(layer, "ffn", None)
        if not isinstance(ffn, SwiGLU) or ffn.down_proj.in_features == hidden:
            continue
        dim = ffn.down_proj.out_features
        replacement = SwiGLU(dim, hidden=hidden, dropout=ffn.dropout.p)
        replacement.to(device=ffn.down_proj.weight.device, dtype=ffn.down_proj.weight.dtype)
        layer.ffn = replacement
        changed += 1
    return changed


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
        """``x`` ``(batch, tokens, dim)`` through attention and the feed-forward, each pre-normed and
        added back to the residual stream. ``padding_mask`` here is True where a token is real."""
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
        #: A per-row gain ``[B]`` on each block's contribution to the stream, set by the caller for
        #: one pass (noradrenaline's, ``LocusCoeruleus.block_gain``); None: each block as it is.
        self.block_gain: Optional[torch.Tensor] = None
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
        """``src`` ``(batch, tokens, dim)`` through every block, with ``src_key_padding_mask`` True where a
        token is padding, as ``nn.TransformerEncoder`` takes it. Layers are recomputed in the backward
        pass when ``gradient_checkpointing`` is on and the module is training."""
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
        gain = self.block_gain
        for layer in self.layers:
            before = out
            if self.gradient_checkpointing and self.training and out.requires_grad:
                out = checkpoint(layer, out, keep, is_causal, use_reentrant=False)
            else:
                out = layer(out, keep, is_causal)
            if gain is not None:            # (gain - 1) x: at a gain of one, exactly as it was
                out = out + (gain.to(out.dtype) - 1.0)[:, None, None] * (out - before)
        return out


# >>> hybrid blocks — the block types of an inherited language model (brain/regions/donor.py)
#
# The Qwen3.5 family (the teachers' family, ``brain/teachers.py``) is not a stack of the
# blocks above. Reading the installed ``transformers`` (models/qwen3_5) it is a HYBRID:
# three of every four layers are Gated DeltaNet — linear attention whose state is a
# fast-weight matrix updated by the delta rule under a learned per-head decay — and the
# fourth is full attention with the head outputs gated by a sigmoid, RMS-normed queries
# and keys, and rotary positions on only the first quarter of each head. Every norm
# stores its weight as an offset from one. A CorticalBlock cannot hold those weights, so
# the block types are written here, parameter for parameter, and grafted as they are.
#
# Names follow this module's, not the donor's: the token mixer is ``attention`` (both
# kinds) with its output projection ``o_proj``, the feed-forward is ``ffn`` — so code
# that edits a workspace block (``brain/agency/tuning.py``'s identity growth) works on
# either kind. ``brain/regions/donor.py`` maps the donor's names onto these.
#
# Both mixers are causal by construction (the recurrence has no future to read), and
# both can carry a cache, so speech generates one token at a time without recomputing.


@dataclass
class HybridShape:
    """The architecture of a hybrid language model's blocks, from its config."""

    hidden: int
    intermediate: int
    heads: int
    kv_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float = 10_000_000.0
    eps: float = 1e-6
    attention_bias: bool = False
    linear_k_heads: int = 16
    linear_v_heads: int = 32
    linear_k_dim: int = 128
    linear_v_dim: int = 128
    conv_kernel: int = 4

    def to_dict(self) -> Dict[str, object]:
        """The shape as a plain dict, to store beside a checkpoint."""
        return asdict(self)

    @staticmethod
    def from_dict(data: Dict[str, object]) -> "HybridShape":
        """The shape a stored dict describes; keys this version does not know are ignored."""
        names = set(HybridShape.__dataclass_fields__)
        return HybridShape(**{k: v for k, v in data.items() if k in names})


class ZeroCenteredRMSNorm(nn.Module):
    """RMSNorm whose weight is an offset from one: ``norm(x) * (1 + w)``, in fp32.

    Initialised at zero it is the plain normalisation, and weight decay pulls it toward
    the identity scale rather than toward zero."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` normalized in fp32 and scaled by ``1 + weight``; same shape and dtype."""
        out = x.float()
        out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * (1.0 + self.weight.float())).type_as(x)


class GatedRMSNorm(nn.Module):
    """RMSNorm of the DeltaNet read-out, gated by ``silu(z)``: norm before gate."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        """``x`` normalized in fp32, scaled by ``weight``, then gated by ``silu(gate)``; same shape
        and dtype."""
        dtype = x.dtype
        out = x.float()
        out = out * torch.rsqrt(out.pow(2).mean(-1, keepdim=True) + self.eps)
        out = self.weight * out.to(dtype)
        return (out * F.silu(gate.float())).to(dtype)


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def chunk_gated_delta_rule(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, g: torch.Tensor,
    beta: torch.Tensor, chunk_size: int = 64, initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """The gated delta rule over a whole sequence, a chunk at a time.

    ``query``/``key`` ``[B, T, Hk, Dk]``, ``value`` ``[B, T, Hv, Dv]``, ``g`` (log decay,
    <= 0) and ``beta`` ``[B, T, Hv]``. Query and key are L2-normalised here and the query
    scaled by ``Dk ** -0.5``. Returns ``[B, T, Hv, Dv]`` and, if asked, the final state
    ``[B, Hv, Dk, Dv]``. A transcription of the reference PyTorch implementation in
    ``transformers`` (models/qwen3_5), so grafted weights compute what they did there;
    computed in fp32 whatever the activations' dtype.
    """
    dtype = query.dtype
    batch, length, k_heads, k_dim = key.shape
    v_heads, v_dim = value.shape[-2:]
    if k_heads != v_heads:
        query = query.repeat_interleave(v_heads // k_heads, dim=2)
        key = key.repeat_interleave(v_heads // k_heads, dim=2)
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, g)
    ]
    query, key = _l2norm(query), _l2norm(key)
    query = query * query.shape[-1] ** -0.5

    pad = (chunk_size - length % chunk_size) % chunk_size
    query, key, value = (F.pad(x, (0, 0, 0, pad)) for x in (query, key, value))
    beta, decay = (F.pad(x, (0, pad)) for x in (beta, decay))
    chunks = (length + pad) // chunk_size

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
        for x in (query, key, k_beta, v_beta)
    ]
    decay = decay.reshape(decay.shape[0], decay.shape[1], -1, chunk_size)
    upper = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device).triu(1)
    cumulative = decay.cumsum(dim=3)
    pairwise = (cumulative.unsqueeze(4) - cumulative.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()

    system = (k_beta @ key.transpose(-1, -2)) * pairwise
    intra = (query @ key.transpose(-1, -2)) * pairwise
    decayed_k_beta = k_beta * cumulative.exp().unsqueeze(-1)
    new_values = torch.linalg.solve_triangular(system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(system, decayed_k_beta, upper=False,
                                               unitriangular=True)

    state = (torch.zeros(batch, v_heads, k_dim, v_dim, dtype=new_values.dtype, device=new_values.device)
             if initial_state is None else initial_state.to(new_values))
    out = torch.zeros_like(new_values)
    query = query * cumulative.exp().unsqueeze(-1)
    key = key * (cumulative[..., -1:] - cumulative).exp().unsqueeze(-1)
    chunk_decay = cumulative[..., -1].exp()[..., None, None]
    pieces = []
    for index in range(chunks):
        v_new = new_values[:, :, index] - k_cumdecay[:, :, index] @ state
        pieces.append(query[:, :, index] @ state + intra[:, :, index] @ v_new)
        state = state * chunk_decay[:, :, index] + key[:, :, index].transpose(-1, -2) @ v_new
    out = torch.stack(pieces, dim=2).reshape(batch, v_heads, -1, v_dim)[:, :, :length]
    out = out.transpose(1, 2).to(dtype, memory_format=torch.contiguous_format)
    return out, (state if output_final_state else None)


def recurrent_gated_delta_rule(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, g: torch.Tensor,
    beta: torch.Tensor, initial_state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The same rule one token at a time (generation): output and the new state."""
    dtype = query.dtype
    batch, length, k_heads, k_dim = key.shape
    v_heads, v_dim = value.shape[-2:]
    if k_heads != v_heads:
        query = query.repeat_interleave(v_heads // k_heads, dim=2)
        key = key.repeat_interleave(v_heads // k_heads, dim=2)
    query, key, value, beta, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, g)
    ]
    query, key = _l2norm(query), _l2norm(key)
    query = query / (query.shape[-1] ** 0.5)
    state = (torch.zeros(batch, v_heads, k_dim, v_dim, dtype=value.dtype, device=value.device)
             if initial_state is None else initial_state.to(value))
    out = []
    for i in range(length):
        state = state * decay[:, :, i].exp()[..., None, None]
        remembered = (state * key[:, :, i].unsqueeze(-1)).sum(dim=-2)
        delta = (value[:, :, i] - remembered) * beta[:, :, i].unsqueeze(-1)
        state = state + key[:, :, i].unsqueeze(-1) * delta.unsqueeze(-2)
        out.append((state * query[:, :, i].unsqueeze(-1)).sum(dim=-2))
    return torch.stack(out, dim=2).transpose(1, 2).contiguous().to(dtype), state


class GatedDeltaNet(nn.Module):
    """Linear attention by the gated delta rule (Qwen3.5's ``linear_attn``).

    A short causal depthwise convolution over the fused q/k/v projection, then a
    fast-weight state per value head that decays by ``exp(g)`` and is corrected toward
    each new value by ``beta`` (the delta rule), read by the query; the read-out is
    RMS-normed and gated by ``silu(z)``. Cache: ``{"conv": [B, C, K-1], "state":
    [B, Hv, Dk, Dv]}``.
    """

    def __init__(self, shape: HybridShape):
        super().__init__()
        dim = shape.hidden
        self.k_heads, self.v_heads = shape.linear_k_heads, shape.linear_v_heads
        self.k_dim, self.v_dim = shape.linear_k_dim, shape.linear_v_dim
        self.key_size = self.k_heads * self.k_dim
        self.value_size = self.v_heads * self.v_dim
        self.kernel = shape.conv_kernel
        channels = self.key_size * 2 + self.value_size
        self.in_proj_qkv = nn.Linear(dim, channels, bias=False)
        self.in_proj_z = nn.Linear(dim, self.value_size, bias=False)
        self.in_proj_b = nn.Linear(dim, self.v_heads, bias=False)
        self.in_proj_a = nn.Linear(dim, self.v_heads, bias=False)
        self.conv1d = nn.Conv1d(channels, channels, self.kernel, groups=channels, bias=False)
        self.dt_bias = nn.Parameter(torch.ones(self.v_heads))
        self.A_log = nn.Parameter(torch.empty(self.v_heads).uniform_(0.01, 16).log())
        self.norm = GatedRMSNorm(self.v_dim, eps=shape.eps)
        self.o_proj = nn.Linear(self.value_size, dim, bias=False)

    def forward(self, x: torch.Tensor, keep: Optional[torch.Tensor] = None,
                cache: Optional[Dict[str, torch.Tensor]] = None, offset: int = 0,
                want_cache: bool = False):
        """Mix ``x`` ``(batch, tokens, hidden)`` causally; returns ``(out, cache)`` with ``out`` the same
        shape. ``keep`` (True where a token is real) zeroes padding before it can enter the recurrence.
        Given a ``cache`` (or ``want_cache``) the convolution's last inputs and the recurrent state are
        carried on, so one token at a time costs a single recurrent step; otherwise the cache is None."""
        if keep is not None:
            # Padding is silenced before it can enter the recurrence.
            x = x * keep[..., None].to(x.dtype)
        batch, length, _ = x.shape
        mixed = self.in_proj_qkv(x).transpose(1, 2)                   # [B, C, T]
        z = self.in_proj_z(x).reshape(batch, length, -1, self.v_dim)
        b, a = self.in_proj_b(x), self.in_proj_a(x)

        previous = None if cache is None else cache.get("conv")
        padded = (F.pad(mixed, (self.kernel - 1, 0)) if previous is None
                  else torch.cat([previous.to(mixed.dtype), mixed], dim=-1))
        weight = self.conv1d.weight
        mixed = F.silu(F.conv1d(padded.to(weight.dtype), weight, groups=mixed.shape[1]))
        mixed = mixed.to(x.dtype).transpose(1, 2)
        query, key, value = torch.split(mixed, [self.key_size, self.key_size, self.value_size], dim=-1)
        query = query.reshape(batch, length, -1, self.k_dim)
        key = key.reshape(batch, length, -1, self.k_dim)
        value = value.reshape(batch, length, -1, self.v_dim)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)

        state = None if cache is None else cache.get("state")
        keep_cache = want_cache or cache is not None
        if state is not None and length == 1:
            out, state = recurrent_gated_delta_rule(query, key, value, g, beta, state)
        else:
            out, state = chunk_gated_delta_rule(query, key, value, g, beta, initial_state=state,
                                                output_final_state=keep_cache)
        out = self.norm(out.reshape(-1, self.v_dim), z.reshape(-1, self.v_dim))
        out = self.o_proj(out.reshape(batch, length, -1))
        new = ({"conv": padded[..., -(self.kernel - 1):].detach() if self.kernel > 1 else padded[..., :0],
                "state": state.detach()} if keep_cache else None)
        return out, new


class GatedAttention(nn.Module):
    """Full attention as Qwen3.5 writes it (``self_attn``).

    Grouped-query attention whose queries and keys are RMS-normed per head (offset
    weights), with rotary positions on the first ``rotary_dim`` channels of each head
    only, and every head's output gated by a sigmoid computed with the query. Cache:
    ``{"k", "v"}`` ``[B, Hkv, S, D]`` — rotated keys, for the positions so far.
    """

    def __init__(self, shape: HybridShape):
        super().__init__()
        dim, bias = shape.hidden, shape.attention_bias
        self.heads, self.kv_heads, self.head_dim = shape.heads, shape.kv_heads, shape.head_dim
        self.repeats = self.heads // self.kv_heads
        self.rotary_dim = shape.rotary_dim
        self.q_proj = nn.Linear(dim, self.heads * self.head_dim * 2, bias=bias)
        self.k_proj = nn.Linear(dim, self.kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(dim, self.kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.heads * self.head_dim, dim, bias=bias)
        self.q_norm = ZeroCenteredRMSNorm(self.head_dim, eps=shape.eps)
        self.k_norm = ZeroCenteredRMSNorm(self.head_dim, eps=shape.eps)
        self.rope_theta = float(shape.rope_theta)

    def _angles(self, offset: int, length: int, device: torch.device):
        """cos/sin ``[T, rotary_dim/2]`` for positions ``offset..offset+T-1``, always in
        fp32 and never stored as a buffer: a brain cast to bf16 would round its inverse
        frequencies, and at a theta of 1e7 that moves a late position by radians."""
        steps = torch.arange(0, self.rotary_dim, 2, device=device, dtype=torch.float32)
        inverse = 1.0 / (self.rope_theta ** (steps / self.rotary_dim))
        position = torch.arange(offset, offset + length, device=device, dtype=torch.float32)
        angles = torch.outer(position, inverse)
        return angles.cos(), angles.sin()

    def _rotate(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        cos = torch.cat([cos, cos], dim=-1)[None, None]
        sin = torch.cat([sin, sin], dim=-1)[None, None]
        turned, kept = x[..., : self.rotary_dim], x[..., self.rotary_dim:]
        return torch.cat([turned * cos + rotate_half(turned) * sin, kept], dim=-1)

    def forward(self, x: torch.Tensor, keep: Optional[torch.Tensor] = None,
                cache: Optional[Dict[str, torch.Tensor]] = None, offset: int = 0,
                want_cache: bool = False):
        """Attend ``x`` ``(batch, tokens, hidden)`` causally; returns ``(out, cache)`` with ``out`` the
        same shape. ``offset`` is the position of the first token (for rotary positions after a cache);
        a ``cache`` puts the earlier keys and values in front. ``keep`` (True where a token is real)
        hides padding keys. The cache is None unless given or asked for."""
        batch, length, _ = x.shape
        query, gate = torch.chunk(
            self.q_proj(x).view(batch, length, self.heads, self.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(batch, length, -1)
        query = self.q_norm(query).transpose(1, 2)
        key = self.k_norm(self.k_proj(x).view(batch, length, self.kv_heads, self.head_dim)).transpose(1, 2)
        value = self.v_proj(x).view(batch, length, self.kv_heads, self.head_dim).transpose(1, 2)
        if self.rotary_dim:
            cos, sin = self._angles(offset, length, x.device)
            cos, sin = cos.to(query.dtype), sin.to(query.dtype)
            query, key = self._rotate(query, cos, sin), self._rotate(key, cos, sin)
        if cache is not None and cache.get("k") is not None:
            key = torch.cat([cache["k"].to(key.dtype), key], dim=2)
            value = torch.cat([cache["v"].to(value.dtype), value], dim=2)
        new = ({"k": key.detach(), "v": value.detach()}
               if (want_cache or cache is not None) else None)
        total = key.shape[2]
        if self.repeats > 1:
            key = key.repeat_interleave(self.repeats, dim=1)
            value = value.repeat_interleave(self.repeats, dim=1)

        mask = None
        if keep is not None or total != length:
            # Causal with the cached positions in front, and no key that is padding.
            visible = torch.ones(length, total, dtype=torch.bool, device=x.device).tril(total - length)
            visible = visible[None, None].expand(batch, 1, length, total)
            if keep is not None:
                keys = keep if keep.shape[1] == total else F.pad(keep, (total - keep.shape[1], 0), value=True)
                visible = visible & keys[:, None, None, :].bool()
                # A row with nothing visible (padding before any real token) would be
                # NaN; it is padding itself, so it may see its own position.
                lonely = ~visible.any(dim=-1, keepdim=True)
                if bool(lonely.any()):
                    visible = visible | lonely
            mask = torch.zeros(visible.shape, dtype=query.dtype, device=x.device).masked_fill(
                ~visible, float("-inf"))
            attended = F.scaled_dot_product_attention(query, key, value, attn_mask=mask)
        else:
            attended = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        attended = attended.transpose(1, 2).reshape(batch, length, -1) * torch.sigmoid(gate)
        return self.o_proj(attended), new


class HybridBlock(nn.Module):
    """One layer of a hybrid stack: offset RMSNorm, token mixer (``linear_attention``
    or ``full_attention``), offset RMSNorm, SwiGLU — pre-norm and residual."""

    def __init__(self, shape: HybridShape, kind: str):
        super().__init__()
        if kind not in ("linear_attention", "full_attention"):
            raise ValueError(f"unknown hybrid layer type {kind!r}")
        self.kind = kind
        self.attention_norm = ZeroCenteredRMSNorm(shape.hidden, eps=shape.eps)
        self.attention = GatedDeltaNet(shape) if kind == "linear_attention" else GatedAttention(shape)
        self.ffn_norm = ZeroCenteredRMSNorm(shape.hidden, eps=shape.eps)
        self.ffn = SwiGLU(shape.hidden, hidden=shape.intermediate)

    def forward(self, x: torch.Tensor, keep: Optional[torch.Tensor] = None,
                cache=None, offset: int = 0, want_cache: bool = False):
        """``x`` ``(batch, tokens, hidden)`` through the token mixer and the feed-forward, each pre-normed
        and residual. Returns ``(x, cache)``, the mixer's cache as it returns it."""
        mixed, new = self.attention(self.attention_norm(x), keep, cache=cache, offset=offset,
                                    want_cache=want_cache)
        x = x + mixed
        return x + self.ffn(self.ffn_norm(x)), new

    def plain(self, x: torch.Tensor, keep: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Without a cache — what activation checkpointing recomputes."""
        return self(x, keep)[0]


class HybridStack(nn.Module):
    """A stack of hybrid blocks with the ``CorticalEncoder`` interface.

    Causal whatever ``is_causal`` says: the recurrent layers cannot read the future, so
    neither may the attention layers beside them (they were trained causal). A stack
    that is *more* restrictive than asked is the safe direction; the reason
    ``CorticalEncoder`` refuses an explicit mask — a future it would silently leak —
    cannot arise. ``entry`` (optional) is an RMSNorm on the way in, for inputs that are
    not the donor's own token embeddings: it sets them to the scale its layers expect.
    """

    def __init__(self, shape: HybridShape, kinds: Sequence[str], entry: bool = False,
                 gradient_checkpointing: bool = False):
        super().__init__()
        self.shape = shape
        self.layers = nn.ModuleList(HybridBlock(shape, kind) for kind in kinds)
        self.entry = RMSNorm(shape.hidden) if entry else None
        self.gradient_checkpointing = gradient_checkpointing
        #: A per-row gain ``[B]`` on each block's contribution to the stream, set by the caller for
        #: one pass (noradrenaline's, ``LocusCoeruleus.block_gain``); None: each block as it is.
        self.block_gain: Optional[torch.Tensor] = None
        self.rotary = True        # its positions are its own: callers add none
        self.causal = True

    @property
    def kinds(self) -> List[str]:
        """Each layer's kind, ``linear_attention`` or ``full_attention``, in order."""
        return [layer.kind for layer in self.layers]

    def run(self, x: torch.Tensor, keep: Optional[torch.Tensor] = None,
            caches: Optional[List[Optional[Dict[str, torch.Tensor]]]] = None,
            offset: int = 0, want_cache: bool = False):
        """``(output, caches)``; caches are kept when given or asked for."""
        if self.entry is not None:
            x = self.entry(x)
        keeping = want_cache or caches is not None
        updated: List[Optional[Dict[str, torch.Tensor]]] = []
        gain = self.block_gain
        for index, layer in enumerate(self.layers):
            cache = caches[index] if caches is not None and index < len(caches) else None
            before = x
            if (not keeping and self.gradient_checkpointing and self.training
                    and x.requires_grad):
                x = checkpoint(layer.plain, x, keep, use_reentrant=False)
                updated.append(None)
            else:
                x, new = layer(x, keep, cache=cache, offset=offset, want_cache=keeping)
                updated.append(new)
            if gain is not None:
                # Each block's contribution to the stream, scaled before it is added (the gain the
                # caller set, ``[B]``): what survives the next block's pre-norm.
                # (gain - 1) x: at a gain of one, exactly as it was.
                x = x + (gain.to(x.dtype) - 1.0)[:, None, None] * (x - before)
        return x, updated

    def forward(self, src: torch.Tensor, mask: Optional[torch.Tensor] = None,
                src_key_padding_mask: Optional[torch.Tensor] = None,
                is_causal: bool = True) -> torch.Tensor:
        """``src`` ``(batch, tokens, hidden)`` through the stack, causally; ``src_key_padding_mask`` is True
        where a token is padding, as ``CorticalEncoder`` takes it. Refuses an explicit ``mask``."""
        if mask is not None:
            raise NotImplementedError("HybridStack is causal by construction; pass no mask")
        keep = None if src_key_padding_mask is None else ~src_key_padding_mask.bool()
        return self.run(src, keep)[0]
# <<< hybrid blocks
