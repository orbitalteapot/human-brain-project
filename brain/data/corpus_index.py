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

The index records each folder's modification time. A loader uses it only while every
folder is as it was when indexed: footage added or removed since (a recorded life grows
every day) changes a folder, and the loaders walk the tree again, as they did with no
index, until ``scripts/index_corpus.py`` brings it up to date (reusing every duration it
already read). A file *replaced* in place changes no folder; ``--rebuild`` is for that.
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
    #: Every folder under the root walked, with its modification time (ns) then, and the
    #: root's own entries (``_top``: the index file is written there, which changes the
    #: root's time): what ``current`` checks. None while the index is partial (saved part-way
    #: through ``build``, to be resumed): such an index is never current.
    folders: Optional[Dict[str, int]] = None
    top: Optional[str] = None

    def current(self) -> bool:
        """Whether every folder is as it was when indexed (no file or folder added or removed
        in any of them since). An index that recorded no folders cannot say: False."""
        if self.folders is None or self.top is None:
            return False
        if _top(self.root) != self.top:
            return False
        for folder, stamp in self.folders.items():
            try:
                if os.stat(folder).st_mtime_ns != stamp:
                    return False
            except OSError:
                return False
        return True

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
            "folders": self.folders,
            "top": self.top,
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
            folders=({str(k): int(v) for k, v in payload["folders"].items()}
                     if isinstance(payload.get("folders"), dict) else None),
            top=payload.get("top"),
        )


def index_path(root: Union[str, Path]) -> Path:
    """Where the index of the corpus under ``root`` is kept: a hidden file at its top."""
    return Path(root) / INDEX_NAME


def _top(root: Union[str, Path]) -> Optional[str]:
    """The names directly in ``root`` but the index's own files, as one digest: what is at
    the top of the corpus, which the index's writing there does not change. None when the
    root cannot be read."""
    import hashlib

    try:
        names = sorted(name for name in os.listdir(root)
                       if name not in (INDEX_NAME, INDEX_NAME + ".tmp"))
    except OSError:
        return None
    return hashlib.sha256("\0".join(names).encode("utf-8", "surrogateescape")).hexdigest()


def walk(root: Union[str, Path]) -> List[Path]:
    """Every supported media file under ``root``, in stable order.

    ``os.scandir`` rather than ``Path.rglob`` — it avoids building a ``Path`` object
    for every entry in a tree that may hold millions, and it lets a directory that
    cannot be read be skipped rather than aborting the walk.
    """
    return _walk(root)[0]


def _walk(root: Union[str, Path]) -> Tuple[List[Path], Dict[str, int]]:
    """``walk``, and every folder it read with its modification time (ns) as it was read."""
    root = Path(root)
    if root.is_file():
        return ([root] if root.suffix.lower() in SUPPORTED else []), {}
    found: List[Path] = []
    folders: Dict[str, int] = {}
    stack = [str(root)]
    while stack:
        current = stack.pop()
        try:
            folders[current] = os.stat(current).st_mtime_ns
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
    return sorted(found), folders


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
    files, folders = _walk(root)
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
    # The folders only with the finished index: a partial save (resumable) is not current.
    # The root's own time changes as the index is written there; its entries are kept.
    folders.pop(str(root), None)
    index.folders, index.top = folders, _top(root)
    index.save(index_path(root))
    return index


def cached_paths(root: Union[str, Path]) -> Optional[List[Path]]:
    """File list from the cache, or None if there is no usable cache.

    Used by the loaders: a worker should read the index rather than walk the tree, but
    must not *build* one — twenty workers racing to build the same index would each do
    the whole job and the last writer would win. An index whose folders changed since it
    was built (``CorpusIndex.current``) is not used: it would hide what was added.
    """
    path = index_path(root)
    if not path.exists():
        return None
    try:
        index = CorpusIndex.load(path)
    except (ValueError, OSError):
        return None
    if not index.current():
        _say_stale(Path(root))
        return None
    return index.paths or None


_STALE_SAID: set = set()


def _say_stale(root: Path) -> None:
    """Say once per process that ``root``'s index is out of date and the tree is walked."""
    if str(root) in _STALE_SAID:
        return
    _STALE_SAID.add(str(root))
    print(f"The corpus index of {root} is older than its folders (footage added or removed "
          f"since): walking the tree instead. Bring it up to date with "
          f"`python scripts/index_corpus.py {root}`.")
