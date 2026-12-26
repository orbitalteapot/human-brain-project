"""Entities: the people and things it knows, across every time it has seen them.

Recognition is not similarity to one stored picture. It is matching against an identity
that has accumulated many views — you from the front and in profile, in this room and
that one, in daylight and lamplight. Each encounter makes the next easier, which is why
people get better at recognizing someone over time rather than worse.

So an entity keeps several *exemplars* rather than one average. Averaging views of a
face blurs exactly the distinctions that separate one person from another; matching
against the nearest exemplar does not, and it is what lets one entity cover appearances
that are individually quite different.

Names come from being told. You say "I'm Kenneth" while on camera, the words are bound
to whichever entity is in view, and afterwards it greets you by name — which is how a
child learns your name too.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch


@dataclass
class Entity:
    """One thing or person it has learned to tell apart from the others."""

    identifier: int
    name: str = ""
    encounters: int = 0
    first_seen: float = 0.0
    last_seen: float = 0.0
    contexts: List[str] = field(default_factory=list)
    #: What it is, where that was known: ``person``, ``thing``, or "" (not known). Whoever was
    #: told a name is a person; a perceiver that knows a slot is a thing says so. A training trip
    #: lets a thing's views go, and holds back those of a person (and of what it cannot tell).
    kind: str = ""

    @property
    def known(self) -> bool:
        """Whether it has been told this one's name."""
        return bool(self.name)

    def describe(self) -> str:
        """A short phrase for it: its name (or "an unnamed thing") and how often it was seen."""
        if self.name:
            return f"{self.name} (seen {self.encounters}x)"
        return f"an unnamed thing (seen {self.encounters}x)"


class EntityStore:
    """Identities, each backed by several exemplar embeddings.

    The bank holds ``capacity`` identities at most, and its memory is taken as they come:
    ``FIRST`` rows, doubled when a new identity needs the next (a bank made whole was
    4,096 x 16 x ``dim`` floats, 33.5 MB, in every session and fork however few it knew).
    """

    #: Identities held before the first new one that needs more (then doubled each time).
    FIRST = 64

    def __init__(
        self,
        dim: int,
        capacity: int = 4096,
        exemplars: int = 16,
        threshold: float = 0.72,
        device: Union[str, torch.device] = "cpu",
    ):
        self.dim = dim
        self.capacity = capacity
        self.exemplars = exemplars
        # Above this cosine similarity, two views are the same entity. Too low and
        # everyone becomes one person; too high and every glance creates a stranger.
        self.threshold = threshold
        self.device = torch.device(device)

        rows = min(capacity, self.FIRST)
        self.bank = torch.zeros(rows, exemplars, dim, device=self.device)
        self.filled = torch.zeros(rows, dtype=torch.long, device=self.device)
        self.entities: List[Entity] = []

    def reserve(self, rows: int) -> None:
        """Hold at least ``rows`` identities (at most ``capacity``), doubling."""
        rows = min(int(rows), self.capacity)
        held = int(self.bank.shape[0])
        if rows <= held:
            return
        size = min(self.capacity, max(rows, 2 * held))
        bank = torch.zeros(size, self.exemplars, self.dim, dtype=self.bank.dtype, device=self.bank.device)
        filled = torch.zeros(size, dtype=self.filled.dtype, device=self.filled.device)
        bank[:held], filled[:held] = self.bank, self.filled
        self.bank, self.filled = bank, filled

    def __len__(self) -> int:
        return len(self.entities)

    def _normalize(self, embedding: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(
            embedding.detach().reshape(-1).float(), dim=-1
        ).to(self.device)

    def match(self, embedding: torch.Tensor) -> Tuple[Optional[Entity], float]:
        """Nearest known entity and its similarity, by best exemplar.

        Max over exemplars rather than mean: a person matches if the current view
        resembles *any* view stored of them, which is what makes profile and front-on
        the same person.
        """
        if not self.entities:
            return None, 0.0
        query = self._normalize(embedding)
        count = len(self.entities)

        bank = self.bank[:count]
        valid = (
            torch.arange(self.exemplars, device=self.device).unsqueeze(0)
            < self.filled[:count].unsqueeze(1)
        )
        similarity = torch.einsum("ked,d->ke", bank, query)
        similarity = similarity.masked_fill(~valid, -1.0)

        best_per_entity = similarity.max(dim=1).values
        index = int(best_per_entity.argmax())
        return self.entities[index], float(best_per_entity[index])

    def observe(
        self, embedding: torch.Tensor, context: str = "", create: bool = True, kind: str = ""
    ) -> Tuple[Optional[Entity], float, bool]:
        """Record a sighting. Returns (entity, similarity, whether it is new). ``kind``:
        ``person`` or ``thing`` where the one seeing knows which (kept on the entity).

        A confident match adds this view to what it already knows of them, so the entity
        gets easier to recognize with every encounter.
        """
        entity, score = self.match(embedding)
        now = time.time()

        if entity is not None and score >= self.threshold:
            self._add_exemplar(entity.identifier, embedding)
            entity.encounters += 1
            entity.last_seen = now
            if context and context not in entity.contexts:
                entity.contexts = (entity.contexts + [context])[-8:]
            if kind:
                entity.kind = kind
            return entity, score, False

        if not create or len(self.entities) >= self.capacity:
            return entity, score, False

        fresh = Entity(
            identifier=len(self.entities), encounters=1, first_seen=now, last_seen=now,
            contexts=[context] if context else [], kind=kind,
        )
        self.reserve(len(self.entities) + 1)
        self.entities.append(fresh)
        self._add_exemplar(fresh.identifier, embedding)
        return fresh, score, True

    def _add_exemplar(self, identifier: int, embedding: torch.Tensor) -> None:
        """Keep a new view, replacing the least distinctive one once full.

        Discarding the exemplar closest to another keeps the set *spread* — sixteen
        near-identical frames of one moment would be worth far less than sixteen
        genuinely different views.
        """
        vector = self._normalize(embedding)
        stored = int(self.filled[identifier])
        if stored < self.exemplars:
            self.bank[identifier, stored] = vector
            self.filled[identifier] = stored + 1
            return

        current = self.bank[identifier]
        similarity = current @ current.T
        similarity.fill_diagonal_(-1.0)
        crowded = int(similarity.max(dim=1).values.argmax())
        self.bank[identifier, crowded] = vector

    def name(self, identifier: int, name: str) -> Optional[Entity]:
        """Attach a name — the thing that turns 'seen before' into 'that's Kenneth'."""
        if not 0 <= identifier < len(self.entities):
            return None
        self.entities[identifier].name = name.strip()
        return self.entities[identifier]

    def name_current(self, embedding: torch.Tensor, name: str) -> Optional[Entity]:
        """Name whoever is being looked at now, creating them if unfamiliar: someone, a person."""
        entity, _, _ = self.observe(embedding, context=f"named {name}", kind="person")
        return self.name(entity.identifier, name) if entity else None

    def by_name(self, name: str) -> Optional[Entity]:
        """The entity called ``name`` (any letter case), or None."""
        lowered = name.strip().lower()
        for entity in self.entities:
            if entity.name.lower() == lowered:
                return entity
        return None

    def known(self) -> List[Entity]:
        """Every entity it has a name for."""
        return [e for e in self.entities if e.known]

    def forget(self, names) -> int:
        """Forget whoever is called any of ``names`` (on their request,
        ``brain/research/governance.py``): their name, their contexts and every stored
        view of them. The slot stays, empty and nameless, so other identifiers do not
        move; with no views it matches nothing. Returns how many were forgotten."""
        lowered = {str(n).strip().lower() for n in names if str(n).strip()}
        forgotten = 0
        for entity in self.entities:
            if entity.name and entity.name.strip().lower() in lowered:
                self.bank[entity.identifier].zero_()
                self.filled[entity.identifier] = 0
                entity.name, entity.contexts, entity.encounters = "", [], 0
                forgotten += 1
        return forgotten

    # ------------------------------------------------------------- persistence
    def save(self, path: Union[str, Path]) -> None:
        """Write the store to ``path`` (atomically, through a temporary file): the settings, the
        exemplar bank of the entities it knows and their records."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dim": self.dim,
            "capacity": self.capacity,
            "exemplars": self.exemplars,
            "threshold": self.threshold,
            # Copies, not views: torch.save writes a view's whole storage (the full
            # capacity's bank, 4096 x exemplars x dim floats, however few it knows).
            "bank": self.bank[: len(self.entities)].cpu().clone(),
            "filled": self.filled[: len(self.entities)].cpu().clone(),
            "entities": [asdict(e) for e in self.entities],
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)

    @classmethod
    def load(
        cls, path: Union[str, Path], device: Union[str, torch.device] = "cpu"
    ) -> "EntityStore":
        """A store as ``save`` wrote it, its bank on ``device``."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        store = cls(
            payload["dim"], payload["capacity"], payload["exemplars"],
            payload["threshold"], device=device,
        )
        bank = payload["bank"]
        store.reserve(bank.shape[0])
        store.bank[: bank.shape[0]] = bank.to(store.device)
        store.filled[: bank.shape[0]] = payload["filled"].to(store.device)
        store.entities = [Entity(**record) for record in payload["entities"]]
        return store

    def summary(self) -> Dict[str, object]:
        """Counts for a status line: how many entities, how many named, and who."""
        return {
            "entities": len(self.entities),
            "named": len(self.known()),
            "people": [
                {"name": e.name, "encounters": e.encounters} for e in self.known()
            ],
        }


# ------------------------------------------------------------- what each slot is looking at
def _field(item: Any, name: str, default: Any = None) -> Any:
    """A percept's field, from a ``world.api.Seen`` or the dict it travels as."""
    return item.get(name, default) if isinstance(item, dict) else getattr(item, name, default)


def slot_kinds(attention: Any, seen: Sequence[Any], camera: Optional[Dict[str, float]] = None) -> List[str]:
    """What each visual slot is looking at, from what the world (or a robot's face detector)
    says the same view holds: ``person`` for the slot that holds most of a face's box in the view
    (``Seen.face``), or the spot a person is at; ``thing`` for the slot at a thing's spot (its
    bearing and elevation through the view's lens, ``Observation.camera``); "" (not known) for
    the rest. A slot at both a person and a thing is a person. ``attention``: each slot's share of
    each patch of the view, ``[slots, patches]``, the patches a square grid; ``seen``: the view's
    percepts (``world.api.Seen``, or dicts of its fields); a percept in a mirror is not placed."""
    import numpy as np

    weights = attention.detach().float().cpu().numpy() if hasattr(attention, "detach") else np.asarray(attention)
    slots, patches = int(weights.shape[0]), int(weights.shape[1])
    side = int(round(math.sqrt(patches)))
    kinds = [""] * slots
    if not slots or side * side != patches:
        return kinds
    owner = weights.argmax(axis=0).reshape(side, side)                  # [row, column]
    persons: List[int] = []
    things: List[int] = []
    lens = None
    for item in seen or ():
        if _field(item, "reflection", False):
            continue
        person = str(_field(item, "kind", "") or "") == "person"
        box = list(_field(item, "face", None) or [])
        if person and len(box) == 4:                                    # the face's box: who holds most of it
            left, top, right, bottom = (min(max(float(v), 0.0), 1.0) for v in box)
            rows = range(min(int(top * side), side - 1), max(min(math.ceil(bottom * side), side), int(top * side) + 1))
            columns = range(min(int(left * side), side - 1),
                            max(min(math.ceil(right * side), side), int(left * side) + 1))
            held = [int(owner[r, c]) for r in rows for c in columns]
            if held:
                persons.append(max(set(held), key=held.count))
            continue
        if lens is None:
            from world.sensors import lens_of

            lens = lens_of(camera or {}, side)
        column, row = (float(v) for v in lens.project(float(_field(item, "bearing", 0.0) or 0.0),
                                                       float(_field(item, "elevation", 0.0) or 0.0)))
        if not (math.isfinite(column) and math.isfinite(row)):
            continue
        x, y = (column + 0.5) / side, (row + 0.5) / side
        if 0.0 <= x < 1.0 and 0.0 <= y < 1.0:
            (persons if person else things).append(int(owner[int(y * side), int(x * side)]))
    for slot in things:
        kinds[slot] = "thing"
    for slot in persons:
        kinds[slot] = "person"
    return kinds
