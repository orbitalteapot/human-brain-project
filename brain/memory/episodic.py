"""The episodic store: what happened, and when.

A ring of episode vectors with the raw text that accompanied them, searched by cosine
similarity against the current cognitive state. Retrieval reaches back arbitrarily far
without paying backprop for the distance, which is what lets a conversation resume after
a restart and a film be recalled from its opening scene.

Storing raw text beside the embeddings is deliberate. It makes memory *inspectable* —
you can read exactly what was retained — and it lets the being quote what you actually
said rather than merely behave as though it knew.

Scale is comfortable: one episode per event means roughly 225k entries for a thousand
hours, which is a few hundred megabytes and a single matmul to search.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import torch


@dataclass
class Episode:
    """One remembered event. ``vector`` lives in the tensor store, keyed by ``index``."""

    index: int
    timestamp: float
    age_years: float
    salience: float
    text: str = ""
    source: str = ""
    metadata: Dict[str, object] = field(default_factory=dict)


class EpisodicStore:
    """A ring of up to ``capacity`` episode vectors, persisted alongside their text.

    The ring's memory is taken as it fills, not when it is made: it starts at ``FIRST``
    rows and doubles (up to ``capacity``) when a write needs the next row. Until it is
    full the ring is a prefix of rows ``[0, count)`` either way, and once it is full the
    whole capacity is held and the oldest row is overwritten, as before; so what is
    written, searched, recognised and saved is the same. A store made whole up front was
    5.4 GB on the Spark's preset (1,000,000 x (2,560 + 128) halves) before a moment was in
    it, and a night held four: the live session's, the night trainer's, and the throwaway
    sessions of practice and improve (``docs/soak.md``, finding F)."""

    #: Rows held before the first write that needs more (then doubled each time).
    FIRST = 1024

    def __init__(
        self,
        dim: int,
        capacity: int = 250_000,
        device: Union[str, torch.device] = "cpu",
        identity_dim: Optional[int] = None,
    ):
        self.dim = dim
        # The visual signature is an *identity* embedding, which is a different width
        # from the multimodal episode vector.
        self.identity_dim = identity_dim or dim
        self.capacity = capacity
        self.device = torch.device(device)
        rows = min(capacity, self.FIRST)
        self.vectors = torch.zeros(rows, dim, dtype=torch.float16, device=self.device)
        # A separate visual signature per episode. The main vector mixes every modality,
        # which is right for "what was happening" and wrong for "have I seen this face
        # before" — a familiar face in an unfamiliar room would not match on the mixture.
        self.visual = torch.zeros(
            rows, self.identity_dim, dtype=torch.float16, device=self.device
        )
        self.has_visual = torch.zeros(rows, dtype=torch.bool, device=self.device)
        self.episodes: List[Optional[Episode]] = [None] * rows
        self.pointer = 0
        self.count = 0

    @property
    def allocated(self) -> int:
        """Rows held in memory now (at most ``capacity``)."""
        return int(self.vectors.shape[0])

    def reserve(self, rows: int) -> None:
        """Hold at least ``rows`` rows (at most ``capacity``): doubled, the rows already
        written copied across. Rows past ``count`` are zero, as in a ring made whole."""
        rows = min(int(rows), self.capacity)
        held = self.allocated
        if rows <= held:
            return
        size = min(self.capacity, max(rows, 2 * held))
        for name in ("vectors", "visual", "has_visual"):
            old = getattr(self, name)
            new = torch.zeros((size,) + tuple(old.shape[1:]), dtype=old.dtype, device=old.device)
            new[:held] = old
            setattr(self, name, new)
        self.episodes.extend([None] * (size - held))

    def grow_capacity(self, capacity: int) -> int:
        """Hold up to ``capacity`` episodes from now on (never fewer than now). Every
        episode stays, with its vector, its visual signature and its text, and is found
        exactly as before; a full ring is laid out oldest first, so the next episode goes
        after the newest instead of overwriting the oldest. Memory is still taken as the
        ring fills (``reserve``). Returns the capacity it had."""
        before = self.capacity
        capacity = int(capacity)
        if capacity <= before:
            return before
        if self.count >= before and self.pointer:
            # Unroll the ring: rows [pointer, capacity) are older than [0, pointer).
            order = list(range(self.pointer, before)) + list(range(self.pointer))
            index = torch.tensor(order, device=self.vectors.device)
            self.vectors = self.vectors[index].clone()
            self.visual = self.visual[index].clone()
            self.has_visual = self.has_visual[index].clone()
            moved: List[Optional[Episode]] = [None] * before
            for position, row in enumerate(order):
                episode = self.episodes[row]
                if episode is not None:
                    episode.index = position
                moved[position] = episode
            self.episodes = moved
        self.capacity = capacity
        self.pointer = self.count
        return before

    def shrink_capacity(self, capacity: int) -> None:
        """Back to ``capacity`` (undoing ``grow_capacity``): what it holds beyond that, the
        oldest, is let go."""
        capacity = int(capacity)
        if capacity >= self.capacity:
            return
        stored = sorted((e for e in self.episodes if e is not None), key=lambda e: e.timestamp)
        self.capacity = capacity
        self._keep_only(stored[-capacity:])

    def __len__(self) -> int:
        return self.count

    @property
    def is_empty(self) -> bool:
        """Whether nothing has been stored yet."""
        return self.count == 0

    def write(
        self,
        vector: torch.Tensor,
        text: str = "",
        salience: float = 0.0,
        age_years: float = 0.0,
        source: str = "",
        metadata: Optional[Dict[str, object]] = None,
        timestamp: Optional[float] = None,
        visual: Optional[torch.Tensor] = None,
    ) -> Episode:
        """Append one episode, overwriting the oldest when full."""
        vector = vector.detach().reshape(-1).float()
        if vector.numel() != self.dim:
            raise ValueError(f"expected a {self.dim}-d episode vector, got {vector.numel()}")

        slot = self.pointer
        if slot >= self.allocated:
            self.reserve(slot + 1)
        self.vectors[slot] = vector.to(self.vectors.dtype).to(self.device)
        self.has_visual[slot] = visual is not None
        if visual is not None:
            self.visual[slot] = (
                visual.detach().reshape(-1).float().to(self.visual.dtype).to(self.device)
            )
        episode = Episode(
            index=slot,
            timestamp=time.time() if timestamp is None else timestamp,
            age_years=age_years,
            salience=salience,
            text=text,
            source=source,
            metadata=dict(metadata or {}),
        )
        self.episodes[slot] = episode
        self.pointer = (self.pointer + 1) % self.capacity
        self.count = min(self.count + 1, self.capacity)
        return episode

    def active(self) -> torch.Tensor:
        """The written portion of the store, ``[count, dim]``."""
        if self.count == 0:
            return torch.zeros(0, self.dim, device=self.device)
        if self.count < self.capacity:
            return self.vectors[: self.count]
        return self.vectors

    def search(self, query: torch.Tensor, top_k: int = 8) -> List[Episode]:
        """Most similar episodes to ``query``, nearest first."""
        if self.count == 0:
            return []
        query = torch.nn.functional.normalize(query.detach().reshape(1, -1).float(), dim=-1)
        keys = torch.nn.functional.normalize(self.active().float(), dim=-1)
        scores = (query.to(keys.device) @ keys.T).squeeze(0)
        _, indices = scores.topk(min(top_k, scores.numel()))
        return [self.episodes[int(i)] for i in indices if self.episodes[int(i)] is not None]

    def recognize(self, visual: torch.Tensor, top_k: int = 5) -> Dict[str, object]:
        """Have I seen this before? Returns familiarity and the closest episodes.

        Familiarity is cosine similarity to the nearest stored visual signature. It is a
        graded "this resembles something I have seen", not an identity claim — the
        episodes it returns carry whatever was *said* at the time, which is how a name
        becomes attached to a face: you tell it, and the words are stored alongside.

        Honest limit: this is appearance matching over learned visual features. It will
        confuse people who look alike, and lighting or angle will move the score. Robust
        re-identification is a harder problem than this architecture solves.
        """
        known = self.has_visual[: self.count] if self.count < self.capacity else self.has_visual
        if self.count == 0 or not bool(known.any()):
            return {"familiarity": 0.0, "episodes": [], "seen_before": False}

        bank = (self.visual[: self.count] if self.count < self.capacity else self.visual).float()
        query = torch.nn.functional.normalize(visual.detach().reshape(1, -1).float(), dim=-1)
        keys = torch.nn.functional.normalize(bank, dim=-1)
        scores = (query.to(keys.device) @ keys.T).squeeze(0)
        scores = scores.masked_fill(~known.to(scores.device), -1.0)

        take = min(top_k, int(known.sum()))
        best, indices = scores.topk(take)
        return {
            "familiarity": float(best[0]),
            "seen_before": float(best[0]) > 0.7,
            "episodes": [
                self.episodes[int(i)] for i in indices if self.episodes[int(i)] is not None
            ],
            "scores": [float(s) for s in best],
        }

    def recent(self, limit: int = 20) -> List[Episode]:
        """The ``limit`` most recent episodes still held, oldest first (none for 0)."""
        stored = sorted((e for e in self.episodes if e is not None), key=lambda e: e.timestamp)
        return stored[max(len(stored) - int(limit), 0):]                 # not [-limit:]: 0 is all

    def prune(self, keep: int) -> int:
        """Drop the least salient episodes after consolidation.

        Once an episode has been replayed into cortical weights, its trace has served
        its purpose; keeping every one forever would grow the store without bound and
        starve replay of the material that still has something to teach.
        """
        stored = [e for e in self.episodes if e is not None]
        if len(stored) <= keep:
            return 0

        survivors = sorted(stored, key=lambda e: e.salience, reverse=True)[:keep]
        dropped = len(stored) - len(survivors)
        self._keep_only(survivors)
        return dropped

    def forget(self, drop: Callable[[Episode], bool]) -> int:
        """Remove every episode ``drop`` chooses — its text, its vector and its visual
        signature — and close the gaps (for forgetting a person on their request,
        ``brain/research/governance.py``). The rest keep their order in time. Returns
        how many were removed."""
        stored = [e for e in self.episodes if e is not None]
        survivors = [e for e in stored if not drop(e)]
        if len(survivors) == len(stored):
            return 0
        self._keep_only(survivors)
        return len(stored) - len(survivors)

    def _keep_only(self, survivors: List[Episode]) -> None:
        """The ring rebuilt from ``survivors``, in their order in time, from row 0; held
        at the size they need (it grows again as it is written)."""
        size = min(self.capacity, max(self.FIRST, len(survivors)))
        vectors = torch.zeros((size,) + tuple(self.vectors.shape[1:]), dtype=self.vectors.dtype,
                              device=self.vectors.device)
        visual = torch.zeros((size,) + tuple(self.visual.shape[1:]), dtype=self.visual.dtype,
                             device=self.visual.device)
        has_visual = torch.zeros(size, dtype=self.has_visual.dtype, device=self.has_visual.device)
        episodes: List[Optional[Episode]] = [None] * size
        for position, episode in enumerate(sorted(survivors, key=lambda e: e.timestamp)):
            vectors[position] = self.vectors[episode.index]
            visual[position] = self.visual[episode.index]
            has_visual[position] = self.has_visual[episode.index]
            episode.index = position
            episodes[position] = episode
        self.vectors, self.visual, self.has_visual = vectors, visual, has_visual
        self.episodes = episodes
        self.count, self.pointer = len(survivors), len(survivors) % self.capacity

    # ------------------------------------------------------------- persistence
    def save(self, path: Union[str, Path]) -> None:
        """Write atomically — a crash mid-save must not destroy a lifetime of memory."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # A slice of a tensor on the CPU is a view of the whole ring, and torch.save writes
        # a view's whole storage: without the copy, ten episodes cost the file the full
        # capacity (250k x (dim + identity_dim) x 2 bytes).
        payload = {
            "dim": self.dim,
            "identity_dim": self.identity_dim,
            "capacity": self.capacity,
            "pointer": self.pointer,
            "count": self.count,
            "vectors": self.active().cpu().clone(),
            "visual": (self.visual[: self.count] if self.count < self.capacity else self.visual).cpu().clone(),
            "has_visual": (self.has_visual[: self.count] if self.count < self.capacity
                           else self.has_visual).cpu().clone(),
            "episodes": [asdict(e) for e in self.episodes if e is not None],
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)

    @classmethod
    def load(
        cls, path: Union[str, Path], device: Union[str, torch.device] = "cpu",
        capacity: Optional[int] = None,
    ) -> "EpisodicStore":
        """``capacity``: at least this many (a brain whose memory grew since this file was
        written, ``cfg.episodic_capacity``); never fewer than the file's."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        store = cls(payload["dim"], payload["capacity"], device=device,
                    identity_dim=payload.get("identity_dim"))
        vectors = payload["vectors"]
        # Only the rows the file holds are taken (it holds what was written, or the whole
        # ring once it was full; a file from before growing on demand loads the same).
        store.reserve(max(int(vectors.shape[0]), int(payload["pointer"])))
        store.vectors[: vectors.shape[0]] = vectors.to(store.vectors.dtype).to(store.device)
        if "visual" in payload:
            visual = payload["visual"]
            store.visual[: visual.shape[0]] = visual.to(store.visual.dtype).to(store.device)
            flags = payload["has_visual"]
            store.has_visual[: flags.shape[0]] = flags.to(store.device)
        for record in payload["episodes"]:
            store.episodes[record["index"]] = Episode(**record)
        store.count, store.pointer = payload["count"], payload["pointer"]
        if capacity is not None and int(capacity) > store.capacity:
            store.grow_capacity(int(capacity))
        return store

    def export_text(self, path: Union[str, Path], limit: int = 1000) -> None:
        """Dump recent episodes as readable JSONL, so memory can be inspected by eye."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for episode in self.recent(limit):
                handle.write(json.dumps(asdict(episode), default=str) + "\n")


def familiarity(model, memory_latent, episodic, chunk_elements: int = 1 << 24) -> float:
    """Cosine similarity to the nearest stored episode. Zero when nothing is stored.

    Shared by training and conversation so the being's sense of "I have been here
    before" means the same thing in both. An earlier version read the magnitude of the
    latent, which is not a similarity to anything — a channel that cannot be measured
    must read zero, not something plausible.

    Runs every window, so it must not cost a copy of the store: converting all of it
    to float32 on the device was about 11 GB at a million episodes of width 2816. The
    store is walked ``chunk_elements`` at a time instead, keeping a running maximum.
    Each chunk goes through the same conversions as before (the query's dtype, then
    float32), so the value matches the whole-store computation up to float rounding in
    the matmul — checked in ``tests/test_recall_memory.py``. No gradient: the result is
    a float.
    """
    import torch.nn.functional as F

    if episodic is None or not len(episodic):
        return 0.0
    keys = episodic.active()
    if keys.numel() == 0:
        return 0.0
    with torch.no_grad():
        query = model.hippocampus.retrieval_query(memory_latent.detach())
        dtype = query.dtype
        query = F.normalize(query.float(), dim=-1)
        best = torch.full(query.shape[:-1], float("-inf"), device=query.device)
        rows = max(1, chunk_elements // max(1, keys.shape[-1]))
        for start in range(0, keys.shape[0], rows):
            chunk = keys[start : start + rows].to(query.device, dtype)
            similarity = query @ F.normalize(chunk.float(), dim=-1).T
            best = torch.maximum(best, similarity.max(dim=-1).values)
    return float(best.mean().clamp(0.0, 1.0))
