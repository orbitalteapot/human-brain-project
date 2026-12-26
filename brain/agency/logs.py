"""The logs the Mind keeps beside its checkpoint, one file a day.

``Mind.write_logs(prefix)`` appends what the measures read to ``<prefix>.<kind>.jsonl``
(its decisions, competence, instrument calls, thoughts and requests; ``selfcheck.py``
reads them). Appended to for as long as the life lived, each was one file that grew
without bound, and every fork copied it whole (``docs/soak.md``, finding B).

Now the file beside the checkpoint holds the current day: when a row is appended on a
later day than the file was last written (local time), or once the file has grown past
``ROTATE_BYTES``, the file is first moved, whole and unchanged, to
``<prefix>.logs/<kind>/<day>.jsonl`` (``<day>.1.jsonl``, ... for a second the same day).
Nothing is dropped and nothing is rewritten: ``read_rows(path)`` (and
``brain.eval.selfhood.load_records``) reads the days kept there, oldest first, then the
current file, and returns the same rows in the same order as the one file held.

A fork copies the files beside the checkpoint (``brain/research/fork.py``: files only),
not the ``.logs`` folder: its own measures write their own rows, and none of them reads
the life's earlier days.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Union

PathLike = Union[str, Path]

#: A current file this big is moved aside even on the day it was begun.
ROTATE_BYTES = 64 * 1024 * 1024

_SEGMENT = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:\.(\d+))?\.jsonl$")


def kept_days(path: PathLike) -> Path:
    """Where the days of ``<prefix>.<kind>.jsonl`` are kept: ``<prefix>.logs/<kind>/``."""
    path = Path(path)
    stem = path.name[: -len(".jsonl")] if path.name.endswith(".jsonl") else path.name
    prefix, _, kind = stem.rpartition(".")
    if not prefix:
        prefix, kind = stem, "log"
    return path.parent / f"{prefix}.logs" / kind


def _day(seconds: float) -> str:
    return time.strftime("%Y-%m-%d", time.localtime(seconds))


def _order(path: Path):
    found = _SEGMENT.match(path.name)
    return (found.group(1), int(found.group(2) or 0)) if found else (path.name, 0)


def segments(path: PathLike) -> List[Path]:
    """The files that hold ``path``'s rows, oldest first: its kept days, then itself
    (when it exists)."""
    path = Path(path)
    folder = kept_days(path)
    out = sorted((p for p in folder.glob("*.jsonl") if _SEGMENT.match(p.name)), key=_order) \
        if folder.is_dir() else []
    if path.is_file():
        out.append(path)
    return out


def rotate(path: PathLike, now: Optional[float] = None, limit: int = ROTATE_BYTES) -> Optional[Path]:
    """Move ``path`` to its kept days if it was last written on an earlier day than
    ``now`` (or has grown past ``limit``). Returns where it went, or None if it stays."""
    path = Path(path)
    try:
        info = path.stat()
    except FileNotFoundError:
        return None
    now = time.time() if now is None else float(now)
    day = _day(info.st_mtime)
    if info.st_size == 0 or (day == _day(now) and info.st_size < limit):
        return None
    folder = kept_days(path)
    folder.mkdir(parents=True, exist_ok=True)
    target, n = folder / f"{day}.jsonl", 0
    while target.exists():
        n += 1
        target = folder / f"{day}.{n}.jsonl"
    try:
        os.rename(path, target)
    except FileNotFoundError:                 # another writer moved it a moment ago
        return None
    return target


def append(path: PathLike, rows: Iterable[Dict[str, object]], now: Optional[float] = None,
           limit: int = ROTATE_BYTES) -> Path:
    """Append ``rows`` (JSON lines) to ``path``, moving it to its kept days first if it
    belongs to an earlier day (``rotate``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rotate(path, now=now, limit=limit)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, default=str) + "\n")
    return path


def read_text(path: PathLike) -> List[str]:
    """The text of each file that holds ``path``'s rows, oldest first."""
    return [p.read_text(encoding="utf-8", errors="replace") for p in segments(path)]


def read_rows(path: PathLike, keep: Optional[Callable[[dict], bool]] = None) -> List[Dict[str, object]]:
    """Every row of ``path`` and its kept days, oldest first (a line that does not parse
    is skipped rather than guessed at; a file written as one JSON list is read whole)."""
    rows: List[Dict[str, object]] = []
    for text in read_text(path):
        text = text.strip()
        if not text:
            continue
        if text.startswith("["):
            try:
                loaded = json.loads(text)
            except ValueError:
                loaded = []
            rows += [row for row in loaded if isinstance(row, dict)]
            continue
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                rows.append(row)
    return [row for row in rows if keep(row)] if keep is not None else rows


class Recent:
    """The newest ``keep`` of something appended to all its life, held in memory, with
    positions counted from its first: ``len`` counts every one ever appended, so
    ``recent[seen:]`` is what came since ``seen`` (as long as fewer than ``keep`` came),
    and iterating gives the ones kept, oldest first. For what a life keeps in memory only
    for convenience, its whole history being on disk elsewhere (``Living.replies``: what
    it answered, also in the research record, the lifelog and the transcript)."""

    def __init__(self, keep: int):
        self.keep = int(keep)
        self.total = 0
        self._items: list = []

    def append(self, item) -> None:
        """Append one item. The memory is trimmed to the newest ``keep`` only when it has grown
        past them by a margin, so trimming is not paid on every append; with ``keep`` 0 nothing
        is held at all."""
        self.total += 1
        self._items.append(item)
        trim_to_newest(self._items, self.keep)

    def kept(self) -> list:
        """The ones held, oldest first."""
        return self._items[-self.keep:] if self.keep else []

    def __len__(self) -> int:
        return self.total

    def __bool__(self) -> bool:
        return self.total > 0

    def __iter__(self):
        return iter(self.kept())

    def __getitem__(self, index):
        items = self.kept()
        first = self.total - len(items)
        if isinstance(index, slice):
            start, stop, step = index.indices(self.total)
            if step == 1:
                return items[max(start - first, 0): max(stop - first, 0)]
            return [items[i - first] for i in range(start, stop, step) if first <= i < self.total]
        position = int(index) + (self.total if int(index) < 0 else 0)
        if not first <= position < self.total:
            raise IndexError("only the newest are kept in memory")
        return items[position - first]

    def __repr__(self) -> str:
        return f"Recent({len(self.kept())} of {self.total} kept)"


def trim_to_newest(items: list, keep: int) -> None:
    """Cut ``items`` back, in place, to its newest ``keep`` once it holds more than a margin
    over them (an eighth of ``keep``, at least 64), so the cut is not paid on every append;
    ``keep`` 0 holds none, with no margin. Not ``del items[:-keep]``: at 0 that deletes
    nothing. For ``Recent`` and the Mind's ``Decisions``."""
    keep = max(int(keep), 0)
    if len(items) > keep + (max(64, keep // 8) if keep else 0):
        del items[:len(items) - keep]
