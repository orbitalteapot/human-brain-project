"""Hippocampus: episodic memory, fast and slow.

Two mechanisms, because remembering happens on two timescales.

The **recurrent trace** is a GRU carrying the last few seconds, trained through the
sequence with truncated BPTT. Previously this was reset to zeros on every step, which
made it a projection of the present rather than a memory of anything.

**Recall** is content-addressable retrieval from a store of past episodes, keyed by the
current workspace state — pattern completion, which is what the hippocampus is actually
for. Retrieval reaches back arbitrarily far without paying backprop for the distance,
and because the store is a plain tensor it survives a shutdown.

"Without paying backprop for the distance" has to hold for memory too, not just for
compute. Scoring the query against the whole store *with* gradient made autograd keep a
``[store_size, model_dim]`` copy of the store per window until backward: at a million
episodes and model_dim 2816 in bf16 that is about 5.6 GB per window, ~90 GB per
16-window step. So the search that picks the episodes runs without gradient, in chunks,
and only the ``top_k`` rows it picked are scored again with gradient.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import modalities
from ..config import Config


class Hippocampus(nn.Module):
    """Episodic memory on two timescales: a GRU trace carrying the last few seconds from moment to
    moment, and content-addressed recall from the store of past episodes, which comes back as
    workspace tokens. It also writes each episode's summary to the store and reads the senses and
    words back out of the trace for the memory objectives."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        dim = cfg.model_dim

        self.memory_cell = nn.GRUCell(dim, cfg.memory_dim)
        self.memory_to_latent = nn.Linear(cfg.memory_dim, dim)

        # Recall heads: read stored modality content back out of the trace. Deeper than
        # a single projection, because a linear map from the trace makes the memory
        # reconstruction objective almost free to satisfy and therefore uninformative.
        # Only for the senses the brain is made with (``brain/modalities.py``): there
        # is nothing to recall of a sense it does not have.
        if modalities.sees(cfg):
            self.reconstruct_video_latent = self._recall_head(cfg.memory_dim, dim)
        if modalities.hears(cfg):
            self.reconstruct_audio = self._recall_head(cfg.memory_dim, dim)
        self.reconstruct_text = self._recall_head(cfg.memory_dim, dim)

        # Retrieval: query the episodic store, project what comes back into workspace
        # tokens the prefrontal cortex can attend over.
        # Sharpness of the recall weighting. Low enough that one clearly-matching
        # episode dominates, high enough that gradient reaches the runners-up.
        self.retrieval_temperature = 0.1
        # Elements of the store converted and scored at once by the gradient-free
        # search. Bounds the transient copy (64 MiB of fp32 here) instead of
        # materialising the whole store in the query's dtype every window; the result is
        # the same up to float rounding, because each row is normalised on its own.
        self.search_chunk_elements = 1 << 24
        self.retrieval_query = nn.Linear(dim, dim)
        self.retrieval_project = nn.Linear(dim, dim)
        self.retrieval_norm = nn.LayerNorm(dim)

        # Compressed summary of an episode, written to the store at event boundaries.
        self.episode_encoder = nn.Sequential(
            nn.Linear(cfg.memory_dim, dim), nn.GELU(), nn.Linear(dim, dim)
        )

    @staticmethod
    def _recall_head(memory_dim: int, dim: int) -> nn.Module:
        return nn.Sequential(nn.Linear(memory_dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def initial_memory(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """An empty trace, ``(batch_size, memory_dim)`` zeros: the state before a first moment."""
        return torch.zeros(batch_size, self.cfg.memory_dim, device=device)

    def forward(self, workspace_latent: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """The next trace ``(batch, memory_dim)`` from this moment's ``workspace_latent`` ``(batch,
        model_dim)`` and the previous trace ``memory``, in ``memory``'s dtype."""
        # A GRU recurrence is numerically touchy in low precision, so the trainer keeps
        # this cell in fp32 while the rest of the brain is bf16. Autocast is switched off
        # around it, or the cell's dtype would not matter: on CUDA ``gru_cell`` itself is
        # autocast to bf16, and on any device its matrix products are. The inputs follow
        # the cell's OWN dtype rather than a hardcoded .float(): if some caller has not
        # applied that exception, an fp32 input would meet bf16 weights inside the kernel
        # and fail. Reading it off the cell holds either way.
        dtype = self.memory_cell.weight_hh.dtype
        with torch.autocast(device_type=workspace_latent.device.type, enabled=False):
            return self.memory_cell(
                workspace_latent.to(dtype), memory.to(dtype)
            ).to(memory.dtype)

    def summarize(self, memory: torch.Tensor) -> torch.Tensor:
        """The episode vector written to the store when an event closes."""
        return self.episode_encoder(memory)

    def recall(
        self, query_latent: torch.Tensor, store: Optional[torch.Tensor], top_k: int
    ) -> torch.Tensor:
        """Retrieve ``top_k`` episodes from ``store`` [N, D]; ``[B, top_k, D]``.

        Returns zero tokens when the store is empty or ``top_k`` is zero, so early
        training — when nothing has been remembered yet — needs no special casing; with
        fewer episodes than ``top_k``, the tokens past them are zero too.

        Two passes, because the output only ever depends on the selected episodes. The
        search scores the query against every episode with no gradient and keeps the
        ``top_k`` indices; then only those rows are gathered, normalised and scored again
        with gradient, and the softmax runs over those recomputed scores. That is the
        same function with the same gradient as scoring everything with gradient — the
        hard top-k already zeroed every other score's gradient — but autograd now keeps
        ``[B, top_k, D]`` for backward instead of the whole store. Measured in
        ``tests/test_recall_memory.py``, against a copy of the old formulation.
        """
        batch, dim = query_latent.shape[0], self.cfg.model_dim
        empty = torch.zeros(batch, top_k, dim, device=query_latent.device, dtype=query_latent.dtype)
        if top_k <= 0 or store is None or store.numel() == 0:
            return empty

        device, dtype = query_latent.device, query_latent.dtype
        query = F.normalize(self.retrieval_query(query_latent), dim=-1)
        take = min(top_k, store.shape[0])
        indices = self._search(query, store, take, dtype)

        # Gather on the store's own device, so a CPU-resident store sends only the
        # selected rows to the accelerator rather than all of itself. If the store
        # itself carries gradient, it still flows into exactly the selected rows.
        retrieved = store[indices.to(store.device)].to(device, dtype)
        keys = F.normalize(retrieved, dim=-1)
        scores = (keys @ query.unsqueeze(-1)).squeeze(-1)

        # Scale each retrieved episode by its own (differentiable) similarity.
        #
        # Without this the gradient path dies at ``topk``, which returns integer
        # indices, and ``retrieval_query`` receives exactly zero gradient for the whole
        # run — measured. The consequence is not subtle: which memory gets recalled
        # would be decided forever by a random projection. Softmax over the selected
        # scores restores the path, so the query learns what is worth recalling, while
        # the hard top-k keeps retrieval sparse and the store searchable.
        weights = (scores / max(self.retrieval_temperature, 1e-4)).softmax(dim=-1)
        retrieved = retrieved * weights.unsqueeze(-1).to(retrieved.dtype) * take

        tokens = self.retrieval_norm(self.retrieval_project(retrieved))
        if take < top_k:
            # Fewer episodes than tokens: the rest are zero, as with an empty store. Put
            # through the projection and norm they would be one constant token for every
            # moment, a memory nobody lived.
            tokens = torch.cat([tokens, empty[:, take:].to(tokens.dtype)], dim=1)
        return tokens

    @torch.no_grad()
    def _search(
        self, query: torch.Tensor, store: torch.Tensor, take: int, dtype: torch.dtype
    ) -> torch.Tensor:
        """Indices ``[B, take]`` of the most similar episodes, best first. No gradient.

        Each chunk is converted to ``dtype`` and normalised exactly as the gradient pass
        does, so the ranking is the one the old whole-store matmul produced (up to float
        rounding in the matmul). Only the ``[B, N]`` similarity is held across chunks,
        which is ``model_dim / B`` times smaller than the store.
        """
        rows = max(1, self.search_chunk_elements // max(1, store.shape[-1]))
        parts = []
        for start in range(0, store.shape[0], rows):
            keys = F.normalize(store[start : start + rows].to(query.device, dtype), dim=-1)
            parts.append(query @ keys.T)
        return torch.cat(parts, dim=-1).topk(take, dim=-1).indices
