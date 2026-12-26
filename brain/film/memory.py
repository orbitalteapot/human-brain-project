"""What the system remembers of a film.

This is the part of the original project that was right, pointed at the job it was
always suited to. ``EpisodicStore`` already held vectors beside the raw text of what
happened, searchable by similarity, persisting across restarts. What it lacked was a
*timeline* — and for questions about a film, time is most of the answer. "What
happened after they reached the house" is not a similarity query.

So a film's memory is three indexes over the same scenes:

* **semantic** — embedding similarity, for "where does anyone mention the letter"
* **temporal** — ordered scenes with timestamps, for "what happened next"
* **lexical** — exact term matching, for names and objects the embedding blurs

Retrieval blends the first and last, then expands the winners along the second, so
an answer arrives with its neighbours in view rather than as isolated fragments.
That expansion is what makes causal questions answerable at all.

Above the scenes sits a **synopsis**: chapter summaries over runs of scenes, and one
film-level summary over the chapters. "What is this film about" should not require
retrieving forty scenes and hoping the answer emerges; it is a different question
answered from a different level, and building the hierarchy once at watch time
costs a few hundred tokens and saves them on every question after.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import torch
import torch.nn.functional as F

from ..perception.scenes import _clock


@dataclass
class SceneRecord:
    """One remembered scene: when it happened, what was said, what it looked like."""

    index: int
    start: float
    end: float
    summary: str = ""
    dialogue: str = ""
    characters: List[str] = field(default_factory=list)

    @property
    def timestamp(self) -> str:
        """The scene's span as ``start-end`` clock times."""
        return f"{_clock(self.start)}-{_clock(self.end)}"

    def as_context(self, with_dialogue: bool = True) -> str:
        """How this scene is written into a prompt."""
        parts = [f"[{self.timestamp}] {self.summary}".strip()]
        if with_dialogue and self.dialogue:
            parts.append(f'  Dialogue: "{self.dialogue}"')
        return "\n".join(parts)


@dataclass
class Chapter:
    """A run of consecutive scenes summarized together."""

    index: int
    start: float
    end: float
    summary: str
    scene_range: Sequence[int]

    @property
    def timestamp(self) -> str:
        """The chapter's span as ``start-end`` clock times."""
        return f"{_clock(self.start)}-{_clock(self.end)}"


def _tokenize(text: str) -> set:
    """Lowercased alphanumeric terms, for the lexical index."""
    return {
        word
        for word in "".join(c.lower() if c.isalnum() else " " for c in text).split()
        if len(word) > 2
    }


class FilmMemory:
    """Everything the system retains about one film."""

    def __init__(self, title: str = "", path: str = "", duration: float = 0.0):
        self.title = title
        self.path = path
        self.duration = duration
        self.scenes: List[SceneRecord] = []
        self.chapters: List[Chapter] = []
        self.synopsis: str = ""
        self.embeddings: Optional[torch.Tensor] = None    # [n_scenes, D], normalized
        self._terms: List[set] = []

    def __len__(self) -> int:
        return len(self.scenes)

    # ---------------------------------------------------------------- building
    def add(self, record: SceneRecord) -> None:
        """Remember one more scene, and index its summary and dialogue for lexical search."""
        self.scenes.append(record)
        self._terms.append(_tokenize(f"{record.summary} {record.dialogue}"))

    def set_embeddings(self, embeddings: torch.Tensor) -> None:
        """Store one embedding per scene, ``(n_scenes, D)``, unit-normalized on the CPU, for semantic
        search. Raises ``ValueError`` when the count does not match the scenes."""
        if embeddings.shape[0] != len(self.scenes):
            raise ValueError(
                f"got {embeddings.shape[0]} embeddings for {len(self.scenes)} scenes"
            )
        self.embeddings = F.normalize(embeddings.float().cpu(), dim=-1)

    # --------------------------------------------------------------- retrieval
    def search(
        self,
        query_embedding: Optional[torch.Tensor] = None,
        query_text: str = "",
        top_k: int = 6,
        neighbours: int = 1,
        time_range: Optional[tuple] = None,
    ) -> List[SceneRecord]:
        """Scenes most likely to contain the answer, in film order.

        Semantic and lexical scores are combined because they fail differently: an
        embedding reliably finds "the argument in the kitchen" from a paraphrase and
        reliably loses a proper noun it never saw during training, which exact term
        matching gets for free.

        Results are returned in **chronological** order, not by score. A model reading
        scenes out of order will narrate them out of order, and the timestamps in the
        prompt are not enough to stop it.
        """
        if not self.scenes:
            return []

        candidates = range(len(self.scenes))
        if time_range is not None:
            low, high = time_range
            candidates = [
                i for i in candidates
                if self.scenes[i].end >= low and self.scenes[i].start <= high
            ]
            if not candidates:
                return []

        scores = torch.zeros(len(self.scenes))
        if query_embedding is not None and self.embeddings is not None:
            query = F.normalize(query_embedding.float().reshape(1, -1).cpu(), dim=-1)
            scores += (query @ self.embeddings.T).squeeze(0)

        terms = _tokenize(query_text)
        if terms:
            overlap = torch.tensor(
                [len(terms & scene_terms) / len(terms) for scene_terms in self._terms]
            )
            # Weighted below the semantic score: term overlap is a useful tie-breaker
            # and a poor primary ranking, since common words match everywhere.
            scores += 0.5 * overlap

        mask = torch.full((len(self.scenes),), float("-inf"))
        mask[list(candidates)] = 0.0
        scores = scores + mask

        take = min(top_k, len([c for c in candidates]))
        if take <= 0:
            return []
        chosen = set(int(i) for i in scores.topk(take).indices)

        # Pull in each winner's neighbours: the cause of an event is usually in the
        # scene before it, and a question about consequence needs the scene after.
        expanded = set()
        for index in chosen:
            for offset in range(-neighbours, neighbours + 1):
                neighbour = index + offset
                if 0 <= neighbour < len(self.scenes):
                    expanded.add(neighbour)
        return [self.scenes[i] for i in sorted(expanded)]

    def between(self, start: float, end: float) -> List[SceneRecord]:
        """Every scene overlapping a time range, in order."""
        return [s for s in self.scenes if s.end >= start and s.start <= end]

    def timeline(self, with_dialogue: bool = False) -> str:
        """The whole film as an ordered list of scene summaries."""
        return "\n".join(s.as_context(with_dialogue) for s in self.scenes)

    def outline(self) -> str:
        """Synopsis plus chapter summaries — the film at a glance."""
        parts = []
        if self.synopsis:
            parts.append(self.synopsis)
        for chapter in self.chapters:
            parts.append(f"[{chapter.timestamp}] {chapter.summary}")
        return "\n".join(parts)

    def characters(self) -> Dict[str, int]:
        """Every named character and how many scenes they appear in."""
        counts: Dict[str, int] = {}
        for scene in self.scenes:
            for name in scene.characters:
                counts[name] = counts.get(name, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: -kv[1]))

    # ------------------------------------------------------------- persistence
    def save(self, path: Union[str, Path]) -> None:
        """Write atomically. Watching a film is expensive; losing it to a crash is not on."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "title": self.title,
            "path": self.path,
            "duration": self.duration,
            "synopsis": self.synopsis,
            "scenes": [asdict(s) for s in self.scenes],
            "chapters": [asdict(c) | {"scene_range": list(c.scene_range)} for c in self.chapters],
            "embeddings": None if self.embeddings is None else self.embeddings,
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "FilmMemory":
        """The film memory ``save`` wrote at ``path``, with its scenes re-indexed for search."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        memory = cls(payload["title"], payload["path"], payload["duration"])
        memory.synopsis = payload.get("synopsis", "")
        for record in payload["scenes"]:
            memory.add(SceneRecord(**record))
        for record in payload.get("chapters", []):
            memory.chapters.append(Chapter(**record))
        if payload.get("embeddings") is not None:
            memory.set_embeddings(payload["embeddings"])
        return memory

    def export_text(self, path: Union[str, Path]) -> None:
        """Dump the memory as readable JSONL, so it can be checked by eye.

        Being able to read what the system thinks happened is how you tell a wrong
        answer caused by bad retrieval from one caused by a bad viewing.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps({"title": self.title, "synopsis": self.synopsis}) + "\n")
            for scene in self.scenes:
                handle.write(json.dumps(asdict(scene)) + "\n")
