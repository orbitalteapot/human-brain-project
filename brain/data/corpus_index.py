"""A corpus too large to walk twice.

``find_media`` globbed the corpus tree on every construction, and a ``MediaWindowDataset``
is constructed once per DataLoader worker. On a folder of a few home videos that is
invisible. On a first-person recording of a life — hundreds of thousands of files
across tens of terabytes, very likely on external or network storage — it is twenty
simultaneous filesystem walks every time a trainer starts, before a single frame is
decoded.

So the walk happens once and is cached beside the corpus. The index also carries each
file's **duration**, read from the container header rather than by decoding, which
turns out to matter more than the speed:

The developmental clock divides experience consumed by
``lifetime_experience_hours`` to get an age. That denominator has to match the corpus
actually present. Guess it low and the being reaches adulthood in its first week,
runs the whole curriculum against the opening hours of infancy, and spends the rest of
the run at full gates having learned nothing of the arc. There is no way to set it
correctly by hand, because nobody knows how many hours are in their own archive. It is
measured here instead, and ``scripts/index_corpus.py`` writes it into the config.

The index is rebuilt when the file count changes, which catches the ordinary case of
adding more footage. It does not notice a file being *replaced* at the same count;
``--rebuild`` is for that.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

INDEX_NAME = ".corpus_index.json"
SUPPORTED = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}


@dataclass
class Entry:
    """One media file in the index: its path, how long it runs in seconds (0 when unreadable) and its size in
    bytes."""

    path: str
    seconds: float = 0.0
    bytes: int = 0


@dataclass
class CorpusIndex:
    """Every media file under a root, with how long it runs."""

    root: str = ""
    entries: List[Entry] = field(default_factory=list)
    built_at: float = 0.0
    incomplete: int = 0          # files whose duration could not be read

    # ------------------------------------------------------------------ totals
    @property
    def paths(self) -> List[Path]:
        """Every indexed file's path."""
        return [Path(e.path) for e in self.entries]

    @property
    def seconds(self) -> float:
        """The running time of the whole corpus, in seconds."""
        return sum(e.seconds for e in self.entries)

    @property
    def hours(self) -> float:
        """The running time of the whole corpus, in hours."""
        return self.seconds / 3600.0

    @property
    def terabytes(self) -> float:
        """The corpus's size on disk, in terabytes (10^12 bytes)."""
        return sum(e.bytes for e in self.entries) / 1e12

    def summary(self) -> Dict[str, object]:
        """The index's totals for a person to read: files, hours, the years of waking life that is
        (sixteen waking hours a day), terabytes, and how many files' durations could not be read."""
        return {
            "files": len(self.entries),
            "hours": round(self.hours, 1),
            "years_of_waking_life": round(self.hours / (365.25 * 16), 2),
            "terabytes": round(self.terabytes, 2),
            "unreadable_durations": self.incomplete,
        }

    # ------------------------------------------------------------- persistence
    def save(self, path: Union[str, Path]) -> None:
        """Write the index to ``path`` as JSON, through a temporary file that replaces the old one, so
        an interrupted save never leaves half an index."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "root": self.root,
            "built_at": self.built_at,
            "incomplete": self.incomplete,
            "entries": [[e.path, e.seconds, e.bytes] for e in self.entries],
        }
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload))
        temporary.replace(path)

    @classmethod
    def load(cls, path: Union[str, Path]) -> "CorpusIndex":
        """The index saved at ``path``."""
        payload = json.loads(Path(path).read_text())
        return cls(
            root=payload.get("root", ""),
            built_at=float(payload.get("built_at", 0.0)),
            incomplete=int(payload.get("incomplete", 0)),
            entries=[Entry(p, float(s), int(b)) for p, s, b in payload.get("entries", [])],
        )


def index_path(root: Union[str, Path]) -> Path:
    """Where the index of the corpus under ``root`` is kept: a hidden file at its top."""
    return Path(root) / INDEX_NAME


def walk(root: Union[str, Path]) -> List[Path]:
    """Every supported media file under ``root``, in stable order.

    ``os.scandir`` rather than ``Path.rglob`` — it avoids building a ``Path`` object
    for every entry in a tree that may hold millions, and it lets a directory that
    cannot be read be skipped rather than aborting the walk.
    """
    root = Path(root)
    if root.is_file():
        return [root] if root.suffix.lower() in SUPPORTED else []

    found: List[Path] = []
    stack = [str(root)]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif Path(entry.name).suffix.lower() in SUPPORTED:
                            found.append(Path(entry.path))
                    except OSError:
                        continue
        except OSError:
            continue
    return sorted(found)


def read_duration(path: Union[str, Path]) -> Tuple[float, int]:
    """``(seconds, bytes)`` for one file, from its header. No decoding."""
    path = Path(path)
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    try:
        import av

        with av.open(str(path)) as container:
            if container.duration:
                return float(container.duration / av.time_base), size
            # Some containers carry no overall duration; the video stream may.
            for stream in container.streams.video:
                if stream.duration and stream.time_base:
                    return float(stream.duration * stream.time_base), size
    except Exception:
        pass
    return 0.0, size


def build(
    root: Union[str, Path],
    progress=None,
    save_every: int = 2_000,
    existing: Optional["CorpusIndex"] = None,
) -> CorpusIndex:
    """Walk the corpus and read every duration, resumably.

    Saved periodically because reading a few hundred thousand headers off external
    storage is measured in hours, and losing that to a interrupted terminal would be
    a needless way to spend an afternoon twice.
    """
    root = Path(root)
    files = walk(root)
    known = {e.path: e for e in (existing.entries if existing else [])}

    index = CorpusIndex(root=str(root), built_at=time.time())
    for position, file in enumerate(files, start=1):
        cached = known.get(str(file))
        if cached is not None and cached.seconds > 0.0:
            index.entries.append(cached)
        else:
            seconds, size = read_duration(file)
            index.entries.append(Entry(str(file), seconds, size))
            if seconds <= 0.0:
                index.incomplete += 1
        if progress is not None and position % 50 == 0:
            progress({"done": position, "total": len(files), "hours": index.hours})
        if save_every and position % save_every == 0:
            index.save(index_path(root))
    index.save(index_path(root))
    return index


def cached_paths(root: Union[str, Path]) -> Optional[List[Path]]:
    """File list from the cache, or None if there is no usable cache.

    Used by the loaders: a worker should read the index rather than walk the tree, but
    must not *build* one — twenty workers racing to build the same index would each do
    the whole job and the last writer would win.
    """
    path = index_path(root)
    if not path.exists():
        return None
    try:
        index = CorpusIndex.load(path)
    except (ValueError, OSError):
        return None
    return index.paths or None
