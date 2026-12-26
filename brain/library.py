"""The library: what the being may read, and how it chooses.

A single allow-listed directory, read-only, no network and no writes. The being chooses
*what to read within it*, and nothing more — the scope is yours to set, and the code
resolves every path against the root so a symlink cannot lead outside it.

Choice is driven by learning progress, which produces a zone-of-proximal-development
curriculum without anyone having to design one: documents that are already predicted
well stop paying out, documents far beyond reach never start, and what remains is the
material currently able to teach it something. When nobody is interacting, this is what
it does.
"""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, Optional, Union

from .curiosity import Curiosity

READABLE = {".txt", ".text", ".md", ".rst", ".json", ".csv", ".py"}


@dataclass
class Document:
    """One readable file in the library: where it is, its name there, its size, and how far it has read."""

    path: Path
    name: str
    size: int
    offset: int = 0  # how far in it has read, so it can resume where it left off

    @property
    def finished(self) -> bool:
        """Whether it has read the whole file."""
        return self.offset >= self.size


class Library:
    """A bounded corpus the being reads at its own pace and in its own order."""

    def __init__(
        self,
        root: Union[str, Path],
        curiosity: Optional[Curiosity] = None,
        chunk_bytes: int = 4096,
    ):
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise NotADirectoryError(f"library root is not a directory: {self.root}")
        self.chunk_bytes = chunk_bytes
        self.curiosity = curiosity or Curiosity()
        self.documents: Dict[str, Document] = {}
        self.refresh()

    def _permitted(self, path: Path) -> bool:
        """Inside the root after resolution, so a symlink cannot escape the allow-list."""
        try:
            resolved = path.resolve()
        except OSError:
            return False
        return resolved.is_file() and self.root in resolved.parents

    def refresh(self) -> int:
        """Rescan the root. New files become available; removed ones disappear."""
        found = 0
        seen = set()
        for path in sorted(self.root.rglob("*")):
            if path.suffix.lower() not in READABLE or not self._permitted(path):
                continue
            name = str(path.relative_to(self.root))
            seen.add(name)
            if name not in self.documents:
                self.documents[name] = Document(path, name, path.stat().st_size)
                found += 1
        for name in set(self.documents) - seen:
            del self.documents[name]
        return found

    # ------------------------------------------------------------------ choose
    def choose(self) -> Optional[Document]:
        """The document currently affording the most learning.

        Unread documents are tried first — an unopened book could be anything, and
        that optimism is what stops it rereading its favourite forever.
        """
        available = [d for d in self.documents.values() if not d.finished]
        if not available:
            for document in self.documents.values():
                document.offset = 0  # a second pass; it has changed since the first
            available = list(self.documents.values())
        if not available:
            return None

        names = [d.name for d in available]
        chosen = self.curiosity.best(names)
        return self.documents.get(chosen, available[0])

    def read(self, document: Optional[Document] = None) -> Optional[Dict[str, object]]:
        """Read the next chunk of a document, advancing its position. A document that is no
        longer a regular file inside the root (a link swapped in since the scan) is dropped
        and not read: None."""
        document = document or self.choose()
        if document is None:
            return None
        try:
            # Checked again as it is opened, not only at the scan: a document replaced
            # since by a link to somewhere else (or moved out of the root) is not read.
            # The last component is opened without following a link.
            if document.path.is_symlink() or not self._permitted(document.path):
                raise PermissionError(f"{document.name} is no longer a file inside the library")
            descriptor = os.open(document.path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
            with os.fdopen(descriptor, "rb") as handle:
                if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                    raise PermissionError(f"{document.name} is not a regular file")
                handle.seek(document.offset)
                raw = handle.read(self.chunk_bytes)
        except OSError:
            self.documents.pop(document.name, None)
            return None

        if not raw:
            document.offset = document.size
            return None

        document.offset += len(raw)
        return {
            "name": document.name,
            "text": raw.decode("utf-8", errors="replace"),
            "offset": document.offset,
            "size": document.size,
            "progress": document.offset / max(document.size, 1),
        }

    def report(self, name: str, error: float) -> float:
        """Tell the library how hard that passage was; returns learning progress."""
        return self.curiosity.observe(name, error)

    def __len__(self) -> int:
        return len(self.documents)

    def __iter__(self) -> Iterator[Document]:
        return iter(self.documents.values())

    def summary(self, limit: int = 10) -> Dict[str, object]:
        """The library at a glance: its root, how many documents it holds and has finished, and the
        ``limit`` that have paid out the most learning progress."""
        ranked = self.curiosity.ranking([d.name for d in self.documents.values()])[:limit]
        return {
            "root": str(self.root),
            "documents": len(self.documents),
            "finished": sum(1 for d in self.documents.values() if d.finished),
            "most_rewarding": [{"name": n, "progress": round(p, 6)} for n, p in ranked],
        }
