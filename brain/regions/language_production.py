"""Broca's area: language production.

An autoregressive byte decoder. The cognitive state is injected as a prefix token and a
causal transformer predicts each following byte, so what it says is grounded in what it
currently perceives and remembers rather than free-floating.

Two objectives train it. Grounded production conditions on the memory state and learns
to describe; plain next-byte modelling over a text corpus teaches the structure of
written language itself. The same weights serve reading and writing.

Generation keeps a key/value cache. Without one, emitting sixty bytes means sixty full
forward passes through the stack, which is affordable in a training loop and not
affordable in a conversation.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn

from ..config import Config
from ..data.tokenizer import tokenizer_for
from ._encoder import sinusoidal_position


class _CachedBlock(nn.Module):
    """Pre-LN decoder block that can append to a running key/value cache."""

    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.norm_attention = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_feedforward = nn.LayerNorm(dim)
        self.feedforward = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        hidden: torch.Tensor,
        cache: Optional[torch.Tensor] = None,
        causal: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        normed = self.norm_attention(hidden)
        keys = normed if cache is None else torch.cat([cache, normed], dim=1)

        mask = None
        if causal and normed.shape[1] > 1:
            length = normed.shape[1]
            mask = torch.triu(
                torch.full((length, keys.shape[1]), float("-inf"), device=hidden.device),
                diagonal=1 + keys.shape[1] - length,
            )

        attended, _ = self.attention(normed, keys, keys, attn_mask=mask, need_weights=False)
        hidden = hidden + self.dropout(attended)
        hidden = hidden + self.dropout(self.feedforward(self.norm_feedforward(hidden)))
        return hidden, keys


class LanguageProductionCortex(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        dim = cfg.model_dim
        self.max_tokens = cfg.text_tokens
        tokenizer = tokenizer_for(cfg)
        self.vocab_size = tokenizer.vocab_size
        self.pad_id = tokenizer.pad_id
        self.embedding = nn.Embedding(
            tokenizer.vocab_size, dim, padding_idx=tokenizer.pad_id
        )
        self.state_proj = nn.Linear(dim, dim)
        self.context_proj = nn.Linear(dim, dim)
        self.blocks = nn.ModuleList(
            _CachedBlock(dim, cfg.transformer_heads, cfg.dropout)
            for _ in range(cfg.language_production_layers)
        )
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, tokenizer.vocab_size)
        # Reading and writing are the same statistics; tying the embedding to the
        # output saves ~0.4M parameters and couples the two directions.
        self.head.weight = self.embedding.weight
        # nn.Embedding defaults to N(0,1), which through a tied head produces logits
        # scaled by sqrt(dim) — initial cross-entropy an order of magnitude above
        # ln(vocab) and a model that starts by unlearning its own initialization.
        nn.init.normal_(self.embedding.weight, std=0.02)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.embedding.weight[tokenizer.pad_id].zero_()

    def _run(
        self,
        sequence: torch.Tensor,
        offset: int = 0,
        caches: Optional[List[Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        positions = sinusoidal_position(
            offset + sequence.shape[1], sequence.shape[-1], sequence.device, sequence.dtype
        )
        hidden = sequence + positions[:, offset : offset + sequence.shape[1]]

        updated: List[torch.Tensor] = []
        for index, block in enumerate(self.blocks):
            cache = caches[index] if caches is not None else None
            hidden, keys = block(hidden, cache=cache)
            updated.append(keys)
        return self.head(self.norm(hidden)), updated

    def _prefix(
        self, state: torch.Tensor, context: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """What the utterance is conditioned on, as a sequence of tokens.

        Conditioning on ``state`` alone squeezes the whole scene through one vector,
        which is the same bottleneck that made word-to-object binding impossible on the
        input side. Passing the workspace tokens lets a description attend to the
        particular object or the particular word it is about.
        """
        projected = self.state_proj(state).unsqueeze(1)
        if context is None or context.numel() == 0:
            return projected
        return torch.cat([self.context_proj(context), projected], dim=1)

    def forward(
        self,
        state: torch.Tensor,
        tokens: torch.Tensor,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Teacher-forced logits ``[B, L+1, vocab]``; position i predicts token i."""
        prefix = self._prefix(state, context)
        sequence = (
            torch.cat([prefix, self.embedding(tokens)], dim=1) if tokens.numel() else prefix
        )
        logits, _ = self._run(sequence)
        # Trim the conditioning away so position 0 is always "predict the first byte",
        # whatever the prefix length. Callers and the loss keep one contract.
        return logits[:, prefix.shape[1] - 1 :]

    def language_hidden(self, tokens: torch.Tensor) -> torch.Tensor:
        """The normed states ``language_model`` would project, ``[B, L, dim]``.

        For callers that apply ``self.head`` a slice at a time: with a teacher's
        vocabulary the full ``[B, L, vocab]`` logits of one text step are tens of
        gigabytes at full size, and nothing needs them all at once.
        """
        positions = sinusoidal_position(
            tokens.shape[1], self.embedding.embedding_dim, tokens.device,
            self.embedding.weight.dtype,
        )
        hidden = self.embedding(tokens) + positions[:, : tokens.shape[1]]
        for block in self.blocks:
            hidden, _ = block(hidden)
        return self.norm(hidden)

    def language_model(self, tokens: torch.Tensor) -> torch.Tensor:
        """Ungrounded next-byte logits over a text corpus, ``[B, L, vocab]``.

        No state prefix: this is reading for its own sake, which is what teaches the
        shape of written language rather than how to describe a scene.
        """
        logits, _ = self._run(self.embedding(tokens))
        return logits

    @torch.no_grad()
    def generate(
        self,
        state: torch.Tensor,
        max_len: int = 64,
        greedy: bool = True,
        temperature: float = 1.0,
        context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Autoregressive sampling with a key/value cache."""
        batch = state.shape[0]
        device = state.device
        finished = torch.zeros(batch, dtype=torch.bool, device=device)
        emitted: List[torch.Tensor] = []

        hidden = self._prefix(state, context)
        caches: Optional[List[Optional[torch.Tensor]]] = None
        offset = 0

        for _ in range(min(max_len, self.max_tokens)):
            logits, caches = self._run(hidden, offset=offset, caches=caches)
            offset += hidden.shape[1]

            step = logits[:, -1].float()
            if greedy:
                nxt = step.argmax(dim=-1)
            else:
                nxt = torch.distributions.Categorical(
                    logits=step / max(temperature, 1e-6)
                ).sample()

            nxt = torch.where(finished, torch.full_like(nxt, self.pad_id), nxt)
            emitted.append(nxt)
            finished |= nxt.eq(self.pad_id)
            if bool(finished.all()):
                break
            hidden = self.embedding(nxt).unsqueeze(1)

        if not emitted:
            return torch.zeros(batch, 0, dtype=torch.long, device=device)
        return torch.stack(emitted, dim=1)
