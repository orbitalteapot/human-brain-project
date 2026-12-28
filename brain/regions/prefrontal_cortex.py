"""Prefrontal cortex: the global workspace.

The previous version received five vectors — one pooled summary per modality — and ran
eighteen transformer layers over them. Self-attention across five tokens is a mixer, not
a binder: by the time the workspace saw the world, every object had been averaged into
one visual vector and every word into one text vector, so there was nothing left to bind
a word *to*.

This version attends over real structure: individual object slots, audio frames, word
tokens, retrieved episodes, and the interoceptive channels, all as separate tokens with
modality embeddings. Binding a word to an object is now something attention can express,
which is the whole point of a workspace. Depth moves to where the evidence is instead.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .. import modalities
from ..config import WORKSPACE_ORDERS, Config, born_width
from ._encoder import build_encoder, sinusoidal_position


class PerceiverPool(nn.Module):
    """Compress a long sequence to a fixed number of tokens by cross-attention.

    Audio arrives as ~40 frames and text as 256 bytes; neither should dominate the
    workspace by sheer count, and neither should be flattened to a single vector.
    Learned queries pick out what is worth carrying forward.
    """

    def __init__(self, dim: int, tokens: int, heads: int, dropout: float):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, tokens, dim) * 0.02)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(
        self, sequence: torch.Tensor, padding_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """``sequence`` ``(batch, length, dim)`` pooled to ``(batch, tokens, dim)`` by the learned
        queries; ``padding_mask`` is True where a position is padding."""
        queries = self.queries.expand(sequence.shape[0], -1, -1).to(sequence.dtype)
        pooled, _ = self.attention(
            queries, sequence, sequence, key_padding_mask=padding_mask, need_weights=False
        )
        return self.norm(pooled)


class PrefrontalCortex(nn.Module):
    """Integrates every stream into one cognitive state over a real token sequence."""

    # The rows of the modality embedding, by stream: this tuple's order is the table's
    # and is persisted (append only). It is NOT the order the tokens enter the sequence:
    # that is ``cfg.workspace_order`` (``brain.config.WORKSPACE_ORDERS``).
    # "self" is the interoceptive stream: the brain's own measured state, attended
    # over on exactly the same footing as objects, sounds and words. Its absence is
    # what made self-directed attention impossible rather than merely untrained —
    # a workspace cannot attend to something that is not among its inputs.
    STREAMS = ("slots", "audio", "text", "memory", "self", "sensor", "brainstem", "cls")

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        dim = cfg.model_dim

        # The pool over sound exists only in a brain made with hearing; a brain made
        # without a sense has no stream for it (``brain/modalities.py``). The modality
        # table below keeps a row for every stream a brain can have, so a sense gained
        # later leaves it whole; an absent stream's row is never read.
        if modalities.hears(cfg):
            self.audio_pool = PerceiverPool(
                dim, cfg.workspace_audio_tokens, cfg.transformer_heads, cfg.dropout
            )
        self.text_pool = PerceiverPool(
            dim, cfg.workspace_text_tokens, cfg.transformer_heads, cfg.dropout
        )

        self.modality_embedding = nn.Parameter(
            torch.randn(len(self.STREAMS), dim) * 0.02
        )
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))

        # >>> donor: with inherited language (brain/regions/donor.py) the workspace is
        # the donor's layers, evenly spaced; otherwise it is grown.
        from . import donor

        self.workspace = (donor.stack_for(cfg, "workspace")
                          or build_encoder(cfg, cfg.transformer_layers, rotary=True))
        # <<< donor
        # A workspace widened by growth (brain/growth/ops.py) rebuilds at its width.
        hidden = int(getattr(cfg, "workspace_ffn_hidden", 0) or 0)
        if hidden:
            from ..nn import resize_feedforward

            resize_feedforward(self.workspace, hidden)
        self.norm = nn.LayerNorm(dim)
        # The sequence's order (``WORKSPACE_ORDERS`` says why): in a causal workspace,
        # percepts, words, memory, the self, the CLS; in a bidirectional one, where every
        # token sees every other whatever the order, the order it always had.
        name = getattr(cfg, "workspace_order", "auto")
        if name == "auto":
            name = "percepts-first" if getattr(self.workspace, "causal", False) else "legacy"
        self.order_name = name
        self.order = WORKSPACE_ORDERS[name]
        # What the readout must carry of each sense (``LifespanTrainer._readout_senses``): one
        # head per sense stream it has, the readout mapped into that sense's own space. Used in
        # training only; drawn from a generator of its own, so every other weight of a new
        # brain is what it was.
        senses = (("slots",) if modalities.sees(cfg) else ()) + \
            (("audio",) if modalities.hears(cfg) else ()) + ("text",)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed((torch.initial_seed() + 0x5E) % 2**63)
            from ..nn import projection_head

            self.readout_heads = nn.ModuleDict({stream: projection_head(dim) for stream in senses})
            # And of how it feels, in a brain with a body (its felt state then is its own and its
            # body's, row by row): the readout mapped to the felt state's channels. Nothing asked it
            # to keep them, and where the words or the scene of a moment moved the readout the
            # length of itself, the felt state's mark on it turned with them (docs/lesions.md,
            # round seven). Drawn after the senses' heads, so theirs are as they were, and drawn as
            # theirs are, not zero: it is read in training only, so it changes nothing a moment
            # computes, and a head of zeros hands the readout no gradient toward a channel it does
            # not already carry (a 300-round pilot with one: its body's channels read at r 0.0).
            if modalities.embodied(cfg):
                from ..selfhood.interoception import CHANNELS

                self.readout_heads["felt"] = nn.Linear(dim, len(CHANNELS))

    def _tagged(self, tokens: torch.Tensor, stream: str) -> torch.Tensor:
        index = self.STREAMS.index(stream)
        return tokens + self.modality_embedding[index].to(tokens.dtype)

    def forward(
        self,
        slots: Optional[torch.Tensor],
        audio_frames: Optional[torch.Tensor],
        text_tokens: torch.Tensor,
        sensor: torch.Tensor,
        brainstem: torch.Tensor,
        memory_tokens: Optional[torch.Tensor] = None,
        self_tokens: Optional[torch.Tensor] = None,
        audio_padding: Optional[torch.Tensor] = None,
        text_padding: Optional[torch.Tensor] = None,
        extra_tokens: Optional[torch.Tensor] = None,                # embodiment
        extra_padding: Optional[torch.Tensor] = None,               # embodiment
        stream_gain: Optional[torch.Tensor] = None,                 # anatomy
        stream_names: Tuple[str, ...] = (),                         # anatomy
        control_gain: Optional[torch.Tensor] = None,                # anatomy
        control_shift: Optional[torch.Tensor] = None,               # anatomy
        readout_gain: Optional[torch.Tensor] = None,                # anatomy
        sense_mix: Optional[Dict[str, torch.Tensor]] = None,        # anatomy
    ) -> Dict[str, torch.Tensor]:
        """``slots`` [B,K,D] · ``audio_frames`` [B,Ta,D] · ``text_tokens`` [B,Tt,D].

        ``slots`` / ``audio_frames`` are None in a brain made without that sense: the
        workspace runs on the streams it has.

        ``extra_tokens`` [B, E, D] (a body's scene, ``brain/embodiment/scene.py``) come
        already tagged by the stream that made them and enter as the ``scene`` stream;
        ``extra_padding`` [B, E] marks the empty ones, which nothing attends to. Without
        them the workspace is computed as always.

        The streams are concatenated in ``self.order`` (``cfg.workspace_order``), and
        ``spans`` says where each one is: ``{stream: (start, stop)}`` over the returned
        ``tokens``. Whatever reads one stream's tokens back out of the workspace (the
        motor cortex reads the scene's) reads them by span, never by position.

        Before the stack reads the sequence (anatomy, ``Brain.encode``): ``stream_gain``
        ``[B, len(stream_names)]``, noradrenaline's gain on each of the ``stream_names`` streams
        (the locus coeruleus's); ``control_gain`` and ``control_shift`` ``[B, D]``, the anterior
        cingulate's control on every channel. None: the sequence as it is.

        After the stack, on its readout (where a gain survives the stack's per-token norm):
        ``readout_gain`` ``[B]``, noradrenaline's gain on what the workspace made of the moment (the
        readout is the CLS token as it entered plus that, times the gain); ``sense_mix`` ``{stream:
        [B]}``, acetylcholine's weight of each sense's tokens, as the workspace made them, added to
        the readout. None: the readout as it was.

        Returns ``latent`` (the readout), ``tokens`` and ``spans``."""
        batch = text_tokens.shape[0]
        dtype = (slots if slots is not None else
                 audio_frames if audio_frames is not None else sensor).dtype

        streams: Dict[str, torch.Tensor] = {}
        if slots is not None:
            streams["slots"] = self._tagged(slots, "slots")
        if audio_frames is not None:
            streams["audio"] = self._tagged(self.audio_pool(audio_frames, audio_padding), "audio")
        streams["text"] = self._tagged(self.text_pool(text_tokens, text_padding), "text")
        if memory_tokens is not None and memory_tokens.shape[1] > 0:
            streams["memory"] = self._tagged(memory_tokens, "memory")
        if self_tokens is not None and self_tokens.shape[1] > 0:
            streams["self"] = self._tagged(self_tokens, "self")
        # >>> embodiment
        if extra_tokens is not None and extra_tokens.shape[1] > 0:
            streams["scene"] = extra_tokens.to(dtype)
        # <<< embodiment
        streams["sensor"] = self._tagged(sensor.unsqueeze(1), "sensor")
        streams["brainstem"] = self._tagged(brainstem.unsqueeze(1), "brainstem")
        streams["cls"] = self._tagged(self.cls.expand(batch, -1, -1).to(dtype), "cls")

        parts, spans, at = [], {}, 0
        for name in self.order:
            if name in streams:
                parts.append(streams[name])
                spans[name] = (at, at + streams[name].shape[1])
                at += streams[name].shape[1]
        tokens = torch.cat(parts, dim=1)
        # >>> anatomy: noradrenaline's gain per stream, then the cingulate's control
        if stream_gain is not None:
            factor = torch.ones(tokens.shape[:2], device=tokens.device, dtype=tokens.dtype)
            for index, name in enumerate(stream_names):
                if name in spans:
                    factor[:, slice(*spans[name])] = stream_gain[:, index : index + 1].to(tokens.dtype)
            tokens = tokens * factor.unsqueeze(-1)
        if control_gain is not None:
            tokens = (tokens * control_gain.to(tokens.dtype).unsqueeze(1)
                      + control_shift.to(tokens.dtype).unsqueeze(1))
        # <<< anatomy
        # >>> embodiment
        padding = None
        if "scene" in spans and extra_padding is not None:
            padding = torch.zeros(batch, at, dtype=torch.bool, device=tokens.device)
            padding[:, slice(*spans["scene"])] = extra_padding.bool()
        # <<< embodiment
        # Positions distinguish the slots and frames within a stream; the modality
        # embedding already separates the streams from each other.
        if not self.workspace.rotary:
            tokens = tokens + sinusoidal_position(
            tokens.shape[1], tokens.shape[-1], tokens.device, dtype, born=born_width(self.cfg)
        )

        encoded = (self.workspace(tokens) if padding is None                 # embodiment
                   else self.workspace(tokens, src_key_padding_mask=padding))
        # The CLS token is the readout. Mean-pooling here would undo the whole point of
        # keeping the structure separate in the first place.
        cls = spans["cls"][0]
        state = encoded[:, cls]
        # >>> anatomy: the nuclei's gains where they survive the norm (zero changes at first)
        if readout_gain is not None:
            state = state + (readout_gain.to(state.dtype) - 1.0).unsqueeze(-1) * (state - tokens[:, cls])
        for name, weight in (sense_mix or {}).items():
            if name in spans and weight is not None:
                state = state + weight.to(state.dtype).unsqueeze(-1) * encoded[:, slice(*spans[name])].mean(1)
        # <<< anatomy
        return {"latent": self.norm(state), "tokens": encoded, "spans": spans}
