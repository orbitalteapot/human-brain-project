"""Broca's area: language production.

An autoregressive decoder over the language path's tokens (bytes under the default byte
tokenizer, a teacher's ids under a subword one). The cognitive state is injected as a
prefix token and a causal transformer predicts each following token, so what it says is
grounded in what it currently perceives and remembers rather than free-floating.

Two objectives train it. Grounded production conditions on the memory state and learns
to describe; plain next-token modelling over a text corpus teaches the structure of
written language itself. The same weights serve reading and writing.

Generation keeps a key/value cache. Without one, emitting sixty tokens means sixty full
forward passes through the stack, which is affordable in a training loop and not
affordable in a conversation.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import Config, born_width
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
        """``hidden`` ``(batch, tokens, dim)`` through causal self-attention and the feed-forward, both
        pre-normed and residual. ``cache`` holds the normed inputs of the positions before (as keys and
        values); returns ``(hidden, keys)``, the keys being the next call's cache."""
        normed = self.norm_attention(hidden)
        keys = normed if cache is None else torch.cat([cache, normed], dim=1)

        mask = None
        if causal and normed.shape[1] > 1:
            # The cached positions come first: new position i may see every cached key
            # and the new ones up to itself, hence the diagonal's offset.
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
    """Broca's area: an autoregressive decoder that writes in the language path's tokens, conditioned
    on the cognitive state as a prefix (and optionally on the workspace's tokens). Its output head
    is tied to its embedding; generation keeps a key/value cache per block."""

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
        hidden, updated = self._trunk(sequence, offset, caches)
        return self.head(hidden), updated

    def _trunk(
        self,
        sequence: torch.Tensor,
        offset: int = 0,
        caches: Optional[List[Optional[torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Everything ``_run`` does except the vocabulary projection."""
        positions = sinusoidal_position(
            offset + sequence.shape[1], sequence.shape[-1], sequence.device, sequence.dtype,
            born=born_width(self.cfg))
        hidden = sequence + positions[:, offset : offset + sequence.shape[1]]

        updated: List[torch.Tensor] = []
        for index, block in enumerate(self.blocks):
            cache = caches[index] if caches is not None else None
            hidden, keys = block(hidden, cache=cache)
            updated.append(keys)
        return self.norm(hidden), updated

    def _prefix(
        self, state: torch.Tensor, context: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """What the utterance is conditioned on, as a sequence of tokens.

        Conditioning on ``state`` alone squeezes the whole scene through one vector,
        which is the same bottleneck that made word-to-object binding impossible on the
        input side. Passing the workspace tokens lets a description attend to the
        particular object or the particular word it is about.

        ``state`` ``[B, D]``, or ``[B, K, D]`` for a state written as several tokens (what it says
        of how it is: ``DefaultMode``'s ``report``), each projected alike.
        """
        projected = self.state_proj(state)
        projected = projected.unsqueeze(1) if projected.dim() == 2 else projected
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
        hidden, _ = self._trunk(self.embedding(tokens))
        return hidden

    def grounded_hidden(
        self, state: torch.Tensor, tokens: torch.Tensor, context: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """The states ``forward`` would project, ``[B, L+1, dim]``, same trimming."""
        prefix = self._prefix(state, context)
        sequence = (
            torch.cat([prefix, self.embedding(tokens)], dim=1) if tokens.numel() else prefix
        )
        hidden, _ = self._trunk(sequence)
        return hidden[:, prefix.shape[1] - 1 :]

    def describe_terms(
        self,
        state: torch.Tensor,
        tokens: torch.Tensor,
        present: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        chunk: int = 64,
        with_loss: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Describing the moment, once: the loss, whether it was right, and how sure.

        The trainer used to run ``forward`` twice per window — once for this loss and
        once as "its own answer" for metacognition — and keep both ``[B, L+1, vocab]``
        outputs alive for backpropagation through the whole sequence. With a teacher's
        152k vocabulary at full size that is about 25 GB of logits per step. Here the
        trunk runs once and the vocabulary projection runs a chunk of positions at a
        time: under activation checkpointing for the loss, and without gradient for the
        two things read off the answer.

        * ``loss`` — exactly ``language_production_loss(forward(...))``.
        * ``correct`` — per sample, the fraction of real tokens it would have produced.
        * ``checkable`` — per sample, whether ``correct`` means anything: the sample is
          ``present`` and has at least one real token. A window with no words has no
          answer to be right or wrong about (its ``correct`` is 0 of 0), so it is no
          label for metacognition.
        * ``evidence`` — what metacognition reads about this answer (entropy, top-1,
          margin, vocabulary size), averaged over positions as before. It is an
          *observation* of the answer and carries no gradient: otherwise the confidence
          loss could reshape the language model's distribution to make its own
          confidence easier to predict.

        ``with_loss=False``: only what is read off the answer (``loss`` is None) — what
        ``Brain.think`` asks when it judges its own attempt at the words it perceived.
        """
        from torch.utils.checkpoint import checkpoint

        from ..selfhood.metacognition import prediction_evidence

        hidden = self.grounded_hidden(state, tokens, context)          # [B, L+1, D]
        length = tokens.shape[1]
        batch = tokens.shape[0]

        target = tokens.clone()
        target[tokens.eq(self.pad_id).cumsum(dim=1) > 1] = -100        # after end-of-utterance
        target[~present] = -100                                        # no transcript at all
        count = int((target != -100).sum())

        def piece(h, t):
            logits = self.head(h).float()
            return F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), t.reshape(-1),
                ignore_index=-100, reduction="sum",
            )

        if not with_loss:
            loss = None
        elif count == 0:
            loss = hidden.sum() * 0.0
        else:
            total = hidden.new_zeros((), dtype=torch.float32)
            # Position i predicts token i, so the loss reads the first L positions;
            # the (L+1)-th predicts past the end and has no target.
            for start in range(0, length, chunk):
                h = hidden[:, start : min(start + chunk, length)]
                t = target[:, start : start + chunk]
                if not bool((t != -100).any()):
                    continue
                if torch.is_grad_enabled() and h.requires_grad:
                    total = total + checkpoint(piece, h, t, use_reentrant=False)
                else:
                    total = total + piece(h, t)
            loss = total / count

        with torch.no_grad():
            right = torch.zeros(batch, device=tokens.device)
            real = torch.zeros(batch, device=tokens.device)
            evidence = torch.zeros(batch, 4, device=tokens.device)
            positions = hidden.shape[1]
            for start in range(0, positions, chunk):
                logits = self.head(hidden[:, start : start + chunk].detach()).float()
                width = logits.shape[1]
                evidence += prediction_evidence(
                    logits.reshape(-1, logits.shape[-1])
                ).reshape(batch, width, 4).sum(dim=1)
                stop = min(start + width, length)
                if start < length:
                    span = tokens[:, start:stop]
                    valid = span.ne(self.pad_id)
                    predicted = logits[:, : stop - start].argmax(dim=-1)
                    right += (predicted.eq(span) & valid).sum(dim=1)
                    real += valid.sum(dim=1)
            correct = right / real.clamp_min(1)
            checkable = present.to(real.device).bool() & real.gt(0)
            evidence = evidence / positions

        return {"loss": loss, "correct": correct, "checkable": checkable, "evidence": evidence}

    def language_model(self, tokens: torch.Tensor) -> torch.Tensor:
        """Ungrounded next-byte logits over a text corpus, ``[B, L, vocab]``.

        No state prefix: this is reading for its own sake, which is what teaches the
        shape of written language rather than how to describe a scene.
        """
        logits, _ = self._run(self.embedding(tokens))
        return logits

    #: Whether ``generate`` keeps itself from looping: on where whole words are the tokens (inherited
    #: language layers); off for bytes, whose short runs repeat in any ordinary sentence.
    repeat_guard = False

    def _begin(self, prefix: torch.Tensor) -> torch.Tensor:
        """What an utterance starts from: the prefix, and the words it continues if it has any."""
        return prefix

    def _ending(self, token: torch.Tensor) -> torch.Tensor:
        """``token``, or the end of the utterance where it ends one."""
        return token

    def _speakable(self, step: torch.Tensor) -> torch.Tensor:
        """``step``'s logits with the tokens it may not say ruled out (here none; inherited
        language layers know many scripts, ``donor.GraftedSpeech``)."""
        return step

    def _without_repeats(self, step: torch.Tensor, said: torch.Tensor, penalty: float = 1.3,
                         run: int = 3) -> torch.Tensor:
        """``step``'s logits with the tokens already ``said`` made less likely, and none that would
        complete a run of ``run`` tokens said before (the end of the utterance is never touched)."""
        step = step.clone()
        end = step[:, self.pad_id].clone()
        seen = step.gather(1, said)
        step.scatter_(1, said, torch.where(seen > 0, seen / penalty, seen * penalty))
        if said.shape[1] >= run:
            for row, words in enumerate(said.tolist()):
                last = words[len(words) - run + 1:]
                again = [words[i + run - 1] for i in range(len(words) - run + 1) if words[i:i + run - 1] == last]
                if again:
                    step[row, again] = float("-inf")
        step[:, self.pad_id] = end
        return step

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
        steps = self.generate_steps(state, max_len=max_len, greedy=greedy, temperature=temperature,
                                    context=context)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                return done.value

    @torch.no_grad()
    def generate_steps(
        self,
        state: torch.Tensor,
        max_len: int = 64,
        greedy: bool = True,
        temperature: float = 1.0,
        context: Optional[torch.Tensor] = None,
    ):
        """``generate`` one token at a time: a generator that yields after each token and returns
        the ids, so that a caller short of time (a slow machine's tick: ``live_in_world.py``) can
        speak across several ticks. Driven to its end it is ``generate``, token for token."""
        batch = state.shape[0]
        device = state.device
        finished = torch.zeros(batch, dtype=torch.bool, device=device)
        emitted: List[torch.Tensor] = []

        hidden = self._begin(self._prefix(state, context))
        caches: Optional[List[Optional[torch.Tensor]]] = None
        offset = 0

        for _ in range(min(max_len, self.max_tokens)):
            logits, caches = self._run(hidden, offset=offset, caches=caches)
            offset += hidden.shape[1]

            step = self._speakable(logits[:, -1].float())
            if self.repeat_guard and emitted:
                step = self._without_repeats(step, torch.stack(emitted, dim=1))
            if greedy:
                nxt = step.argmax(dim=-1)
            else:
                nxt = torch.distributions.Categorical(
                    logits=step / max(temperature, 1e-6)
                ).sample()

            nxt = torch.where(finished, torch.full_like(nxt, self.pad_id), self._ending(nxt))
            emitted.append(nxt)
            finished |= nxt.eq(self.pad_id)
            if bool(finished.all()):
                break
            hidden = self.embedding(nxt).unsqueeze(1)
            yield len(emitted)

        if not emitted:
            return torch.zeros(batch, 0, dtype=torch.long, device=device)
        return torch.stack(emitted, dim=1)
