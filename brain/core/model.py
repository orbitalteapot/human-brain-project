"""The language core: a modern decoder-only transformer.

This is where reasoning and answering live. Everything else in the project —
perception, memory, retrieval — exists to put the right tokens in front of this
model and to read its answer back out.

The architecture is deliberately ordinary, because ordinary is what works:

* **RMSNorm** instead of LayerNorm — one fewer statistic, marginally faster, and
  what every model since LLaMA uses.
* **RoPE** instead of learned or sinusoidal absolute positions. This is the load-
  bearing choice. Absolute positions bake the training context length into the
  weights; rotary positions are relative, so context can be *extended* after
  training by scaling the frequency base. A system that must reason over a
  two-hour film cannot have its horizon fixed at training time.
* **Grouped-query attention** — the KV cache is what limits how much film fits in
  VRAM at answer time, and GQA cuts it by ``n_heads / n_kv_heads``. At 8:1 a
  32k-token cache costs gigabytes instead of tens of gigabytes.
* **SwiGLU** feed-forward — better loss per parameter than GELU-MLP at every
  scale anyone has published.

``forward`` accepts ``inputs_embeds`` as well as ``input_ids``. That is not a
convenience: it is how a frame of film enters the model at all. Vision tokens are
projected into this embedding space and interleaved with text, so the core
attends over what it saw and what was said with one mechanism.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# One RMSNorm for the core and the brain (fp32 statistics, a learned scale).
from ..nn import RMSNorm

# One layer's cache: (keys, values), each [B, n_kv_heads, T, head_dim].
LayerCache = Tuple[torch.Tensor, torch.Tensor]


@dataclass
class CoreConfig:
    """Shape of the language core."""

    vocab_size: int = 32_000
    dim: int = 2048
    n_layers: int = 24
    n_heads: int = 16
    n_kv_heads: int = 4          # GQA: heads per key/value group = n_heads // n_kv_heads
    ffn_hidden: Optional[int] = None  # default: 8/3 * dim, rounded to a multiple of 256
    max_position: int = 8_192
    rope_theta: float = 500_000.0
    # Post-training context extension. ``linear`` divides positions (position
    # interpolation); ``ntk`` raises the base instead, which preserves high-frequency
    # detail better at modest factors. 1.0 means no extension.
    rope_scaling: float = 1.0
    rope_scaling_kind: str = "linear"
    norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_embeddings: bool = True
    # Set on models that must stay in fp32 (CPU tests); bf16 everywhere else.
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if self.dim % self.n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.rope_scaling_kind not in {"linear", "ntk"}:
            raise ValueError("rope_scaling_kind must be 'linear' or 'ntk'")
        if self.rope_scaling < 1.0:
            raise ValueError("rope_scaling must be >= 1.0")
        if self.ffn_hidden is None:
            hidden = int(8 * self.dim / 3)
            self.ffn_hidden = 256 * ((hidden + 255) // 256)

    @property
    def head_dim(self) -> int:
        """Width of one attention head."""
        return self.dim // self.n_heads

    @property
    def torch_dtype(self) -> torch.dtype:
        """``dtype`` as a ``torch.dtype``."""
        return {"float32": torch.float32, "bfloat16": torch.bfloat16,
                "float16": torch.float16}[self.dtype]

    @property
    def effective_context(self) -> int:
        """Context length after RoPE scaling — how much film can be in view at once."""
        return int(self.max_position * self.rope_scaling)


class RotaryEmbedding(nn.Module):
    """Rotary positions with optional post-hoc context extension."""

    def __init__(self, cfg: CoreConfig):
        super().__init__()
        self.cfg = cfg
        theta = cfg.rope_theta
        if cfg.rope_scaling > 1.0 and cfg.rope_scaling_kind == "ntk":
            # NTK-aware scaling: stretch the base so low frequencies cover the longer
            # context while high frequencies — which carry local word order — move least.
            theta = theta * cfg.rope_scaling ** (cfg.head_dim / (cfg.head_dim - 2))
        inverse = 1.0 / (theta ** (torch.arange(0, cfg.head_dim, 2).float() / cfg.head_dim))
        self.register_buffer("inverse_frequency", inverse, persistent=False)
        self._cached_length = 0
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

    def _build(self, length: int, device: torch.device, dtype: torch.dtype) -> None:
        position = torch.arange(length, device=device, dtype=torch.float32)
        if self.cfg.rope_scaling > 1.0 and self.cfg.rope_scaling_kind == "linear":
            position = position / self.cfg.rope_scaling
        angles = torch.outer(position, self.inverse_frequency.to(device))
        self._cos = angles.cos().to(dtype)
        self._sin = angles.sin().to(dtype)
        self._cached_length = length

    def forward(
        self, length: int, offset: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The cos and sin tables ``[length, head_dim / 2]`` for positions ``offset`` to
        ``offset + length``, rebuilt (and kept) when longer than the cached ones or
        wanted on another device or dtype."""
        need = offset + length
        if self._cos is None or need > self._cached_length or self._cos.device != device \
                or self._cos.dtype != dtype:
            self._build(max(need, 1), device, dtype)
        return self._cos[offset:need], self._sin[offset:need]


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rotary(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate queries and keys. ``q``/``k`` are [B, H, T, D]; cos/sin are [T, D/2]."""
    cos = torch.cat([cos, cos], dim=-1)[None, None]
    sin = torch.cat([sin, sin], dim=-1)[None, None]
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


class Attention(nn.Module):
    """Grouped-query causal self-attention with a key/value cache."""

    def __init__(self, cfg: CoreConfig):
        super().__init__()
        self.cfg = cfg
        self.n_heads, self.n_kv_heads = cfg.n_heads, cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.repeats = cfg.n_heads // cfg.n_kv_heads

        self.q_proj = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)
        self.dropout = cfg.dropout

    def forward(
        self,
        x: torch.Tensor,
        rotary: RotaryEmbedding,
        cache: Optional[LayerCache] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, LayerCache]:
        """Attend over ``x`` ``[B, T, dim]`` (and the cached keys and values before it);
        returns the output and this layer's updated cache. ``padding_mask``
        ``[B, past + T]`` marks real tokens. Each new token sees the whole cache and the
        new tokens up to itself, so a sequence fed in pieces after a cache attends as it
        would in one pass."""
        batch, length, _ = x.shape
        offset = cache[0].shape[2] if cache is not None else 0

        q = self.q_proj(x).view(batch, length, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, length, self.n_kv_heads, self.head_dim).transpose(1, 2)

        cos, sin = rotary(length, offset, x.device, q.dtype)
        q, k = apply_rotary(q, k, cos, sin)

        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        present = (k, v)

        # Expand the key/value groups to match the query heads. repeat_interleave
        # rather than repeat: head h must see group h // repeats, and `repeat` would
        # pair it with the wrong group.
        if self.repeats > 1:
            k = k.repeat_interleave(self.repeats, dim=1)
            v = v.repeat_interleave(self.repeats, dim=1)

        total = k.shape[2]
        dropout = self.dropout if self.training else 0.0
        if padding_mask is None and (length == 1 or total == length):
            # No cache (both alignments of the causal mask agree), or one new token (nothing
            # to mask: every past key is visible): ``is_causal`` masks internally and lets
            # the flash kernel run.
            attended = F.scaled_dot_product_attention(
                q, k, v, dropout_p=dropout, is_causal=length > 1
            )
        else:
            # Query i is position total - length + i: it sees every cached key and the new
            # ones up to itself, the causal mask aligned to the bottom right. (``is_causal``
            # aligns it to the top left, which after a cache would hide most of the past.)
            mask = torch.zeros(batch, 1, 1, total, device=x.device, dtype=q.dtype)
            if padding_mask is not None:
                # [B, total] -> broadcastable additive mask over the key axis.
                mask = mask.masked_fill(~padding_mask[:, None, None, :], float("-inf"))
            if length > 1:
                causal = torch.ones(length, total, device=x.device, dtype=torch.bool).tril(
                    diagonal=total - length
                )
                mask = mask.masked_fill(~causal[None, None], float("-inf"))
            attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=dropout)

        attended = attended.transpose(1, 2).reshape(batch, length, -1)
        return self.o_proj(attended), present


class SwiGLU(nn.Module):
    """The gated feed-forward: ``down(silu(gate(x)) * up(x))``."""

    def __init__(self, cfg: CoreConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.dim, cfg.ffn_hidden, bias=False)
        self.up_proj = nn.Linear(cfg.dim, cfg.ffn_hidden, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_hidden, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """The feed-forward of ``x`` ``[..., dim]``."""
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    """One pre-norm transformer layer: attention, then the feed-forward, each added to
    the residual stream."""

    def __init__(self, cfg: CoreConfig):
        super().__init__()
        self.attention_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.attention = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        rotary: RotaryEmbedding,
        cache: Optional[LayerCache] = None,
        padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, LayerCache]:
        """The layer's output for ``x`` and its updated key/value cache."""
        attended, present = self.attention(
            self.attention_norm(x), rotary, cache=cache, padding_mask=padding_mask
        )
        x = x + attended
        return x + self.ffn(self.ffn_norm(x)), present


class LanguageCore(nn.Module):
    """Decoder-only transformer. The reasoning substrate of the whole system."""

    def __init__(self, cfg: CoreConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.rotary = RotaryEmbedding(cfg)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self.gradient_checkpointing = False
        self.apply(self._init_weights)
        # Scale the residual projections down by depth. Without this the residual
        # stream's variance grows linearly with layer count and deep stacks start
        # training in a badly conditioned regime.
        scale = (2 * cfg.n_layers) ** -0.5
        for block in self.blocks:
            nn.init.normal_(block.attention.o_proj.weight, std=0.02 * scale)
            nn.init.normal_(block.ffn.down_proj.weight, std=0.02 * scale)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    @property
    def hidden_size(self) -> int:
        """The core's model width (the name ``transformers`` models use)."""
        return self.cfg.dim

    def num_parameters(self) -> int:
        """Parameters in the core, a tied embedding counted once."""
        seen, total = set(), 0
        for p in self.parameters():
            if id(p) not in seen:      # tied embeddings must not be counted twice
                seen.add(id(p))
                total += p.numel()
        return total

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[LayerCache]] = None,
        padding_mask: Optional[torch.Tensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[LayerCache]]]:
        """Logits ``[B, T, vocab]`` and, if requested, the updated cache.

        Exactly one of ``input_ids`` / ``inputs_embeds`` is required. The embeds path
        is how projected vision tokens enter the model alongside text.
        """
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("pass exactly one of input_ids or inputs_embeds")
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds

        presents: List[LayerCache] = []
        for index, block in enumerate(self.blocks):
            cache = past_key_values[index] if past_key_values is not None else None
            if self.gradient_checkpointing and self.training and hidden.requires_grad:
                hidden, present = torch.utils.checkpoint.checkpoint(
                    block, hidden, self.rotary, cache, padding_mask, use_reentrant=False
                )
            else:
                hidden, present = block(hidden, self.rotary, cache=cache, padding_mask=padding_mask)
            if use_cache:
                presents.append(present)

        hidden = self.norm(hidden)
        return self.lm_head(hidden), (presents if use_cache else None)

    def hidden_states(
        self, input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Final-layer representations — used to embed episodes for retrieval."""
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("pass exactly one of input_ids or inputs_embeds")
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        for block in self.blocks:
            hidden, _ = block(hidden, self.rotary)
        return self.norm(hidden)

    @torch.no_grad()
    def generate(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_p: float = 0.9,
        greedy: bool = False,
        eos_id: Optional[int] = None,
    ) -> torch.Tensor:
        """Sample a continuation. Returns only the newly generated token ids."""
        was_training = self.training
        self.eval()
        try:
            logits, cache = self.forward(
                input_ids=input_ids, inputs_embeds=inputs_embeds, use_cache=True
            )
            batch = logits.shape[0]
            device = logits.device
            finished = torch.zeros(batch, dtype=torch.bool, device=device)
            emitted: List[torch.Tensor] = []

            for _ in range(max_new_tokens):
                nxt = _sample(logits[:, -1], temperature, top_p, greedy)
                if eos_id is not None:
                    nxt = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
                    finished |= nxt.eq(eos_id)
                emitted.append(nxt)
                if eos_id is not None and bool(finished.all()):
                    break
                logits, cache = self.forward(
                    input_ids=nxt.unsqueeze(1), past_key_values=cache, use_cache=True
                )

            if not emitted:
                return torch.zeros(batch, 0, dtype=torch.long, device=device)
            return torch.stack(emitted, dim=1)
        finally:
            self.train(was_training)


def _sample(
    logits: torch.Tensor, temperature: float, top_p: float, greedy: bool
) -> torch.Tensor:
    """The next token for each row of ``logits`` ``[B, vocab]``: the most likely when
    ``greedy`` (or at temperature 0), else sampled at ``temperature`` from the
    smallest set of tokens whose probability reaches ``top_p`` when it is below 1
    (nucleus sampling)."""
    logits = logits.float()
    if greedy or temperature <= 0:
        return logits.argmax(dim=-1)
    logits = logits / temperature
    if 0 < top_p < 1.0:
        ordered, indices = logits.sort(dim=-1, descending=True)
        cumulative = ordered.softmax(dim=-1).cumsum(dim=-1)
        # Keep everything up to and including the token that crosses top_p, so the
        # most likely token is never itself filtered out.
        remove = cumulative - ordered.softmax(dim=-1) > top_p
        ordered = ordered.masked_fill(remove, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, indices, ordered)
    return torch.multinomial(logits.softmax(dim=-1), num_samples=1).squeeze(-1)


# Scales that fit a card, for training the core from scratch. Inference-only budgets
# are far smaller; these leave room for optimizer state, activations and a KV cache.
CORE_PRESETS = {
    "tiny":  CoreConfig(dim=256,  n_layers=4,  n_heads=8,  n_kv_heads=2, max_position=2048),
    "350m":  CoreConfig(dim=1024, n_layers=24, n_heads=16, n_kv_heads=4, max_position=4096),
    "1b":    CoreConfig(dim=2048, n_layers=22, n_heads=16, n_kv_heads=4, max_position=8192),
    "3b":    CoreConfig(dim=2560, n_layers=32, n_heads=20, n_kv_heads=4, max_position=8192),
}
