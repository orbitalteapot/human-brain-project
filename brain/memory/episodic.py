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

**Nothing it remembered is lost when the ring is full.** Past ``capacity`` the ring
overwrites its oldest row, as before, but the episode it held (its vector, its visual
signature and its text) is kept first: it waits in memory until the store is next saved
and is then written to the store's archive beside its file (``<store>.archive/``,
``EpisodeArchive``), for good. So is an episode let go by ``prune`` or ``shrink_capacity``.
The archive is reached by ``search(..., deep=True)`` (the session's recall, when the life
memory finds nothing) and by ``archived_search``; a person who withdraws is forgotten there
too (``forget``), and that is the only way an episode leaves it.
"""

from __future__ import annotations

import fcntl
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple, Union

import numpy as np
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


#: What an archived episode is: its vector, its visual signature, whether it has one, and its
#: record (``Episode`` as a dict).
Archived = Tuple[np.ndarray, np.ndarray, bool, Dict[str, object]]


def _sync_folder(folder: Path) -> None:
    """The renames in ``folder`` on disk (a power cut keeps them)."""
    handle = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def _key(record: Dict[str, object]) -> str:
    """Which episode a record is, wherever it is kept (the ring, a segment): when, from where, what."""
    return json.dumps([record.get("timestamp"), record.get("source"), record.get("text")], default=str)


class EpisodeArchive:
    """The episodes a store's ring let go of, kept for good beside the store's file:
    ``<store>.archive/NNNNNN.npz``, one segment for each save that had some to keep, each a
    single file (written to a temporary name and renamed, so a segment is whole or absent)
    holding their vectors and visual signatures (float16), which of them have one, and their
    records as JSON. The store's file says how many segments it counted when it was written
    (``archived_segments``, ``vouched``): a segment past that was written by a save that never
    finished. Some of its episodes may be in that file's ring still, and some nowhere else (let go
    twice over between saves), so it is never deleted: reading (``rows``, ``search``, ``len``) is
    of the segments the file vouches for, and the store's next save, the one writer, under its
    lock, takes out of it only the episodes it holds itself (``trim``) and vouches for the rest."""

    def __init__(self, folder: Union[str, Path], vouched: Optional[int] = None):
        self.folder = Path(folder)
        self.vouched = vouched

    def segments(self) -> List[Path]:
        """Every segment there is, oldest first (those of a save that never finished included)."""
        if not self.folder.is_dir():
            return []
        return sorted(p for p in self.folder.glob("*.npz") if p.stem.isdigit())

    def own(self) -> List[Path]:
        """The segments the store's file vouches for (``vouched``; all of them when it says none)."""
        found = self.segments()
        return found if self.vouched is None else found[:max(int(self.vouched), 0)]

    def __len__(self) -> int:
        return sum(len(self._records(p)) for p in self.own())

    @staticmethod
    def _load(path: Path) -> Dict[str, np.ndarray]:
        with np.load(path, allow_pickle=False) as data:
            return {key: data[key] for key in data.files}

    def _records(self, path: Path) -> List[Dict[str, object]]:
        with np.load(path, allow_pickle=False) as data:
            return json.loads(bytes(data["records"]).decode("utf-8"))

    def _write(self, path: Path, rows: Sequence[Archived], widths: Tuple[int, int] = (0, 0)) -> None:
        """One segment holding ``rows``, through a temporary file and a rename (``widths``: the
        vector's and the visual signature's, for a segment left with none)."""
        self.folder.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        records = json.dumps([row[3] for row in rows], default=str).encode("utf-8")

        def column(k: int) -> np.ndarray:
            if rows:
                return np.stack([row[k] for row in rows]).astype(np.float16)
            return np.zeros((0, widths[k]), np.float16)

        with open(temporary, "wb") as handle:
            np.savez(handle, vectors=column(0), visual=column(1),
                     has_visual=np.array([bool(row[2]) for row in rows], dtype=bool),
                     records=np.frombuffer(records, dtype=np.uint8))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _sync_folder(path.parent)

    def append(self, rows: Sequence[Archived]) -> int:
        """Keep ``rows`` as the next segment. Returns how many segments there are now."""
        found = self.segments()
        if rows:
            number = int(found[-1].stem) + 1 if found else 1
            self._write(self.folder / f"{number:06d}.npz", rows)
            return len(found) + 1
        return len(found)

    def trim(self, count: int, held: Set[str]) -> int:
        """The writer's alone, under its lock (``EpisodicStore.save``): out of each segment past the
        first ``count`` (written by a save whose store file never followed), the episodes ``held``
        names (``_key``: those its ring and what it is about to archive hold) taken out, so none is
        kept twice; every other episode in them stays, archived; and any temporary file removed.
        Never a segment deleted. Returns how many episodes were taken out."""
        taken = 0
        for path in self.segments()[max(int(count), 0):]:
            data = self._load(path)
            records = json.loads(bytes(data["records"]).decode("utf-8"))
            keep = [i for i, record in enumerate(records) if _key(record) not in held]
            if len(keep) == len(records):
                continue
            taken += len(records) - len(keep)
            self._write(path, [(data["vectors"][i], data["visual"][i], bool(data["has_visual"][i]), records[i])
                               for i in keep], widths=(data["vectors"].shape[1], data["visual"].shape[1]))
        for stale in self.folder.glob("*.tmp") if self.folder.is_dir() else ():
            stale.unlink()
        return taken

    def rows(self) -> List[Archived]:
        """Every archived episode, oldest segment first (for tests and exports: the search reads
        one segment at a time)."""
        out: List[Archived] = []
        for path in self.own():
            data = self._load(path)
            records = json.loads(bytes(data["records"]).decode("utf-8"))
            out += [(data["vectors"][i], data["visual"][i], bool(data["has_visual"][i]), records[i])
                    for i in range(len(records))]
        return out

    def search(self, query: torch.Tensor, top_k: int = 8) -> List[Tuple[float, Episode]]:
        """The ``top_k`` archived episodes most like ``query`` (cosine), as ``(score, Episode)``,
        best first; one segment in memory at a time."""
        best: List[Tuple[float, Dict[str, object]]] = []
        q = query.detach().reshape(-1).float().cpu().numpy()
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        for path in self.own():
            data = self._load(path)
            keys = data["vectors"].astype(np.float32)
            if keys.shape[1] < q.shape[0]:            # archived before it grew wider: zero-padded
                keys = np.pad(keys, ((0, 0), (0, q.shape[0] - keys.shape[1])))
            if keys.shape[1] != q.shape[0]:
                continue
            scores = keys @ q / np.maximum(np.linalg.norm(keys, axis=1), 1e-12)
            records = json.loads(bytes(data["records"]).decode("utf-8"))
            for i in np.argsort(-scores)[:top_k]:
                best.append((float(scores[i]), records[int(i)]))
            best = sorted(best, key=lambda pair: -pair[0])[:top_k]
        return [(score, Episode(**{**record, "index": -1})) for score, record in best]

    def forget(self, drop: Callable[[Episode], bool], dry_run: bool = False) -> int:
        """Remove every archived episode ``drop`` chooses, vector and all (a person who withdrew),
        each segment written again without them (or removed, left empty). Returns how many (only
        counted with ``dry_run``)."""
        removed = 0
        for path in self.segments():
            data = self._load(path)
            records = json.loads(bytes(data["records"]).decode("utf-8"))
            keep = [i for i, record in enumerate(records) if not drop(Episode(**{**record, "index": -1}))]
            if len(keep) == len(records):
                continue
            removed += len(records) - len(keep)
            if dry_run:
                continue
            # A segment left empty stays, holding none: the store's count of segments still holds.
            self._write(path, [(data["vectors"][i], data["visual"][i], bool(data["has_visual"][i]), records[i])
                               for i in keep], widths=(data["vectors"].shape[1], data["visual"].shape[1]))
        return removed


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
        #: Where the episodes it lets go of are kept (set by ``load`` and ``save``), and those
        #: let go of since it was last saved, waiting to be written there.
        self.archive: Optional[EpisodeArchive] = None
        self._let_go: List[Archived] = []
        # The store's file as this store last read or wrote it, and its count of segments.
        self._on_disk: Optional[Tuple[Tuple[int, int, int, int], int]] = None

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
        oldest, goes to the archive (``EpisodeArchive``) with the next save."""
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
        """Append one episode, overwriting the oldest when full (which is kept first: it goes to
        the archive with the next save)."""
        vector = vector.detach().reshape(-1).float()
        if vector.numel() > self.dim:
            # A brain grown wider (brain/growth/width.py): the store widens with it, its vectors
            # zero-padded, so cosine recall finds what it found.
            self.vectors = torch.nn.functional.pad(self.vectors, (0, vector.numel() - self.dim))
            self.dim = int(vector.numel())
        if vector.numel() != self.dim:
            raise ValueError(f"expected a {self.dim}-d episode vector, got {vector.numel()}")

        slot = self.pointer
        if slot >= self.allocated:
            self.reserve(slot + 1)
        if self.episodes[slot] is not None:
            self._let_go.append(self._row(slot))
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

    def search(self, query: torch.Tensor, top_k: int = 8, deep: bool = False) -> List[Episode]:
        """Most similar episodes to ``query``, nearest first: in the ring, and with ``deep`` also
        among those it let go of (waiting to be saved, and in its archive)."""
        found = self._scored(query, top_k)
        if deep:
            found += self.archived_search(query, top_k)
            found = sorted(found, key=lambda pair: -pair[0])[:top_k]
        return [episode for _, episode in found]

    def _scored(self, query: torch.Tensor, top_k: int) -> List[Tuple[float, Episode]]:
        """The ring's ``top_k`` nearest to ``query``, as ``(cosine, Episode)``, best first."""
        if self.count == 0:
            return []
        if query.numel() > self.dim:          # a brain grown wider: the store widens with it
            self.vectors = torch.nn.functional.pad(self.vectors, (0, query.numel() - self.dim))
            self.dim = int(query.numel())
        query = torch.nn.functional.normalize(query.detach().reshape(1, -1).float(), dim=-1)
        keys = torch.nn.functional.normalize(self.active().float(), dim=-1)
        scores = (query.to(keys.device) @ keys.T).squeeze(0)
        values, indices = scores.topk(min(top_k, scores.numel()))
        return [(float(v), self.episodes[int(i)]) for v, i in zip(values, indices) if self.episodes[int(i)] is not None]

    def archived_search(self, query: torch.Tensor, top_k: int = 8) -> List[Tuple[float, Episode]]:
        """The ``top_k`` nearest to ``query`` among the episodes the ring let go of (those waiting
        for the next save, then the archive), as ``(cosine, Episode)``, best first."""
        found: List[Tuple[float, Episode]] = []
        if self._let_go:
            q = query.detach().reshape(-1).float().cpu().numpy()
            q = q / max(float(np.linalg.norm(q)), 1e-12)
            for vector, _, _, record in self._let_go:
                v = vector.astype(np.float32)
                if v.shape[0] < q.shape[0]:
                    v = np.pad(v, (0, q.shape[0] - v.shape[0]))
                if v.shape[0] != q.shape[0]:
                    continue
                found.append((float(v @ q / max(float(np.linalg.norm(v)), 1e-12)), Episode(**{**record, "index": -1})))
        if self.archive is not None:
            found += self.archive.search(query, top_k)
        return sorted(found, key=lambda pair: -pair[0])[:top_k]

    @property
    def archived(self) -> int:
        """How many episodes it has let go of to its archive (those not yet saved included)."""
        return len(self._let_go) + (len(self.archive) if self.archive is not None else 0)

    def _row(self, slot: int) -> Archived:
        """Row ``slot`` as the archive keeps it (a copy, on the CPU)."""
        return (self.vectors[slot].detach().cpu().numpy().astype(np.float16).copy(),
                self.visual[slot].detach().cpu().numpy().astype(np.float16).copy(),
                bool(self.has_visual[slot]), asdict(self.episodes[slot]))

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
        """Keep only the ``keep`` most salient episodes in the ring after consolidation; the rest
        go to the archive with the next save (out of the ring, not lost).

        Once an episode has been replayed into cortical weights, its trace has served
        its purpose in the ring; holding every one there would grow the ring without bound
        and starve replay of the material that still has something to teach.
        """
        stored = [e for e in self.episodes if e is not None]
        if len(stored) <= keep:
            return 0

        survivors = sorted(stored, key=lambda e: e.salience, reverse=True)[:keep]
        dropped = len(stored) - len(survivors)
        self._keep_only(survivors)
        return dropped

    def forget(self, drop: Callable[[Episode], bool], dry_run: bool = False) -> int:
        """Remove every episode ``drop`` chooses — its text, its vector and its visual
        signature — from the ring, from those waiting to be archived and from the archive,
        and close the gaps (for forgetting a person on their request,
        ``brain/research/governance.py``). The rest keep their order in time. Returns
        how many were removed (only counted, with ``dry_run``)."""
        stored = [e for e in self.episodes if e is not None]
        survivors = [e for e in stored if not drop(e)]
        waiting = [row for row in self._let_go if not drop(Episode(**{**row[3], "index": -1}))]
        removed = len(stored) - len(survivors) + len(self._let_go) - len(waiting)
        if self.archive is not None:
            removed += self.archive.forget(drop, dry_run=dry_run)
        if dry_run:
            return removed
        self._let_go = waiting
        if len(survivors) != len(stored):
            self._keep_only(survivors, archive_rest=False)
        return removed

    def _keep_only(self, survivors: List[Episode], archive_rest: bool = True) -> None:
        """The ring rebuilt from ``survivors``, in their order in time, from row 0; held
        at the size they need (it grows again as it is written). The others go to the archive
        with the next save, unless ``archive_rest`` is False (a forgetting)."""
        if archive_rest:
            kept = {id(e) for e in survivors}
            self._let_go += [self._row(e.index) for e in sorted((e for e in self.episodes if e is not None
                                                                 and id(e) not in kept), key=lambda e: e.timestamp)]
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
    @staticmethod
    def archive_of(path: Union[str, Path]) -> Path:
        """Where the store saved at ``path`` keeps the episodes it let go of."""
        path = Path(path)
        return path.with_name(path.name + ".archive")

    def _vouched(self, path: Path, archive: EpisodeArchive) -> int:
        """How many segments the store's file on disk at ``path`` vouches for: as this store last
        read or wrote it, when it is that file still; else as the file says (read as data only);
        every segment there is when there is no file, or it does not say."""
        try:
            info = path.stat()
        except OSError:
            return len(archive.segments())
        mark = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
        if self._on_disk is not None and self._on_disk[0] == mark:
            return int(self._on_disk[1])
        try:
            count = torch.load(path, map_location="cpu", weights_only=True, mmap=True).get("archived_segments")
        except Exception:  # noqa: BLE001 — a file it cannot read vouches for every segment there is
            count = None
        return len(archive.segments()) if count is None else int(count)

    def _mark(self, path: Path, segments: int) -> None:
        """Note the store's file at ``path`` as this store last read or wrote it, and its count."""
        try:
            info = path.stat()
        except OSError:
            self._on_disk = None
            return
        self._on_disk = ((info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns), int(segments))

    def save(self, path: Union[str, Path]) -> None:
        """Write atomically — a crash mid-save must not destroy a lifetime of memory. The
        episodes it let go of since the last save are written to its archive first, as one
        segment; the store's file, written after, counts the segments it vouches for. One save
        at a time (a lock beside the file): the segments a save that never finished left are
        trimmed of what this store holds (``EpisodeArchive.trim``) and vouched for from now on."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        archive = EpisodeArchive(self.archive_of(path))
        lock = os.open(path.with_name(path.name + ".lock"), os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            held = {_key(asdict(e)) for e in self.episodes if e is not None} | {_key(r[3]) for r in self._let_go}
            archive.trim(self._vouched(path, archive), held)
            segments = self._write_file(path, archive)
        finally:
            os.close(lock)
        self._let_go = []
        self.archive = EpisodeArchive(archive.folder, vouched=segments) if segments else self.archive

    def _write_file(self, path: Path, archive: EpisodeArchive) -> int:
        """``save``'s writing, its lock held: what it let go of as a segment, then the store's file.
        Returns how many segments that file vouches for."""
        segments = archive.append(self._let_go)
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
            "archived_segments": segments,
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save(payload, temporary)
        with open(temporary, "rb") as handle:        # its bytes on disk before it is renamed into place
            os.fsync(handle.fileno())
        temporary.replace(path)
        _sync_folder(path.parent)                    # and the rename too
        self._mark(path, segments)
        self._write_header(path)               # its count, readable without loading it
        return segments

    #: Beside the store's file: how many episodes it holds, read without loading it (``counts``).
    HEADER_SUFFIX = ".header.json"

    def _write_header(self, path: Path) -> None:
        """How many episodes the file at ``path`` holds and its capacity, with the file's size (a
        header that does not match its file is not believed), beside it; best effort."""
        header = path.with_name(path.name + self.HEADER_SUFFIX)
        try:
            temporary = header.with_name(header.name + ".tmp")
            with open(temporary, "w", encoding="utf-8") as handle:
                handle.write(json.dumps({"count": int(self.count), "capacity": int(self.capacity),
                                         "dim": int(self.dim), "size": path.stat().st_size}))
                handle.flush()
                os.fsync(handle.fileno())        # synced before its name, as every file here
            os.replace(temporary, header)
            _sync_folder(header.parent)          # and the rename too
        except OSError:
            pass

    @classmethod
    def counts(cls, path: Union[str, Path]) -> Optional[Tuple[int, int]]:
        """``(count, capacity)`` of the store saved at ``path`` without loading it: from the header
        beside it (``save`` writes one) when it matches the file, else from the file with its
        tensors mapped, not read (an older store). None when there is no store there or it
        cannot be read."""
        path = Path(path)
        if not path.exists():
            return None
        try:
            header = json.loads(path.with_name(path.name + cls.HEADER_SUFFIX).read_text(encoding="utf-8"))
            if int(header["size"]) == path.stat().st_size:
                return int(header["count"]), int(header["capacity"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            return int(payload.get("count", 0)), int(payload.get("capacity", 1))
        except Exception:  # noqa: BLE001 — not a store this can read: nothing known
            return None

    @classmethod
    def load(
        cls, path: Union[str, Path], device: Union[str, torch.device] = "cpu",
        capacity: Optional[int] = None,
    ) -> "EpisodicStore":
        """``capacity``: at least this many (a brain whose memory grew since this file was
        written, ``cfg.episodic_capacity``); never fewer than the file's."""
        payload = torch.load(path, map_location="cpu", weights_only=True)
        store = cls(payload["dim"], payload["capacity"], device=device,
                    identity_dim=payload.get("identity_dim"))
        vectors = payload["vectors"]
        # Only the rows the file holds are taken (it holds what was written, or the whole
        # ring once it was full).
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
        vouched = payload.get("archived_segments")
        archive = EpisodeArchive(cls.archive_of(path), vouched=None if vouched is None else int(vouched))
        if archive.folder.is_dir():
            # Read only: a segment past the file's count (a save that never wrote the file) is
            # not read, nor touched; the next save, under its lock, takes it up (``save``).
            store.archive = archive
        store._mark(Path(path), len(archive.segments()) if vouched is None else int(vouched))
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
