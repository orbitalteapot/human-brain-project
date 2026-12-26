"""The lifelog: everything it lived and everything said, on disk, for good.

The episodic ring (``episodic.py``) holds a million model-space vectors and overwrites
the oldest; ``MindState.transcript`` keeps the conversation's words but not who was there,
where, or what happened around them. Neither is a memory you can be sure of in ten years. This is: an append-only log of structured rows,
never compacted and never rewritten, that survives restarts and crashes, and is indexed
four ways so that any row can be found again in milliseconds:

* by **time**: rows are appended in time order, so a time window is a binary search on
  ``times.f64`` (memory-mapped);
* by **word** and by **field** (who said it, who was there, where, what thing, what
  kind of row), and by the **form** of a statement made only of common words ("you are
  from here", "your name is ..."; ``STATEMENT_FORMS``): an inverted index, built per
  sealed block of ``block`` rows and kept as three ``.npy`` arrays per block (term
  hashes, posting starts, postings), memory-mapped;
* by **meaning**: one vector per row in ``vectors.f16`` (memory-mapped), searched
  through a coarse inverted-file index (k-means lists; per sealed block, the rows sorted
  by list) — or exactly, over a time window or a field's postings when those are small;
* by **row id**: ``ends.u64`` holds where each row ends in ``rows.jsonl``.

Rows are plain JSON, so memory is inspectable with ``less``, and the text in them is
exactly what was said — a quote recalled is the quote, not a paraphrase. The vectors
and every index are *derived* from the rows: ``reembed`` and ``rebuild`` regenerate
them, which is how the meaning space can change (a better embedder, later) without
losing a word.

One exception to "never rewritten": a person who withdraws from research is forgotten
(``redact``, run by ``brain/research/governance.py`` while nothing lives): their words
and name are replaced in place, the rows keep their ids and times, and the vectors and
indexes are derived again so that nothing finds them.

Durability: a row is written to ``rows.jsonl`` first, then its vector and time, and its
end offset last; the end offset is the commit. On open, every file is cut back to the
last committed row, so a crash mid-write loses at most the row being written. One
process writes (an exclusive lock on ``.writer``); another opening the same log reads.

No external services, no downloads: numpy, the standard library, and files.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np

#: A redaction's new files, written beside the old ones, and the mark that they are
#: complete (``LifeLog.redact``).
REDACTED = ".redacted"
REDACT_READY = "redact.ready"


def _sync_directory(path: Path) -> None:
    """Make renames in ``path`` durable."""
    try:
        handle = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(handle)
    except OSError:
        pass
    finally:
        os.close(handle)


def _atomic_text(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    _sync_directory(path.parent)

#: Words too common to find anything by. They still count, lightly, towards meaning.
STOPWORDS = frozenset("""
a an the and or but if then so of to in on at by for with from as is are was were be been
being am do does did have has had i you he she it we they me him her us them my your his
its our their this that these those there here what which who whom whose when where why
how not no yes just very too also can could will would shall should may might must
s t d ll m re ve o y ok oh um uh
""".split())

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def words(text: str) -> List[str]:
    """Lowercased words; "don't" stays one word, "Marit's" becomes "marit"."""
    out = []
    for word in _WORD.findall(str(text).lower()):
        if word.endswith("'s"):
            word = word[:-2]
        out.append(word.replace("'", ""))
    return [w for w in out if w]


def content_words(text: str) -> List[str]:
    """The words of ``text`` without the common ones (``STOPWORDS``)."""
    return [w for w in words(text) if w not in STOPWORDS]


#: Statements whose telling words are all common ones, so no word of theirs finds them:
#: "you are from here", "we live here", "your name is ...". A row that says one (a
#: statement, not a question) is indexed as ``form:<name>`` beside its words, so a
#: question of the same form finds it ("Where am I from?": ``recollection.QUESTION_FORMS``).
#: How people say things, like any child learns it; nothing in them says where it lives.
STATEMENT_FORMS: Dict[str, "re.Pattern[str]"] = {
    "home": re.compile(
        r"\b(?:you|we|i|they|he|she)(?:'re|'m| are| am| is| were| was)?\s+(?:all\s+)?"
        r"(?:live|lives|living|from|come from|comes from|came from|born|grew up)\b"
        r"|\bthis is (?:our|your|my) (?:home|house|country|town|city)\b|\bwelcome (?:home|to)\b"),
    "name": re.compile(
        r"\b(?:your|my|his|her|our|their) name(?:'s| is)\b"
        r"|\b(?:you|i|we|they|he|she)(?:'re|'m| are| am| is)? called\b|\bcall (?:you|me|him|her)\b"),
}
#: The kinds of row a statement form is read from: words people said, what an instrument
#: told it, and its own words (a film's lines and its own notes are not statements to it).
FORM_KINDS = ("heard", "told", "said")
#: The version of what the word index holds (``row_terms``). Raise it whenever ``row_terms``
#: changes: a log indexed by an older version is indexed again, once, the first time it is
#: opened for writing (``_reindex_terms``).
TERMS_VERSION = 1


def statement_forms(text: str) -> List[str]:
    """The forms (``STATEMENT_FORMS``) that ``text`` states; a sentence that asks states
    nothing ("Where do you live?" is not "you live")."""
    found: List[str] = []
    lowered = str(text or "").lower().replace("\u2019", "'")
    for sentence in re.split(r"(?<=[.!?])\s+", lowered):
        if not sentence.strip() or sentence.rstrip().endswith("?"):
            continue
        for name, pattern in STATEMENT_FORMS.items():
            if name not in found and pattern.search(sentence):
                found.append(name)
    return found


def term_hash(term: str) -> int:
    """A stable 63-bit hash of a term (the same in every process and every year)."""
    digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFF_FFFF_FFFF_FFFF


def being_written(root: Union[str, Path]) -> bool:
    """Whether a process holds the writer's lock of the lifelog at ``root`` (``.writer``): a
    life, or ``talk.py``, is living on this memory now. What changes its memory from outside
    (an enrolment, a withdrawal) waits until it stops, or the life writes over it."""
    lock = Path(root) / ".writer"
    if not lock.exists():
        return False
    with open(lock, "a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return False


# ------------------------------------------------------------------- meaning
class HashEmbedder:
    """Text to a fixed ``dim``-d unit vector: signed feature hashing of words, word
    pairs and the letter triples inside words.

    Fixed by construction — it never trains, so a vector written today means the same
    thing in fifteen years and the index never goes stale. What it captures is shared
    wording: the same words, word pairs, and word stems ("keys" ~ "key", "cooking" ~
    "cooked"). It does not know that "car" and "automobile" are one thing; that needs a
    learned embedder, and the rows keep the text so ``LifeLog.reembed`` can swap one in.
    """

    name = "hash-v1"

    def __init__(self, dim: int = 128):
        self.dim = int(dim)
        self._cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    def _feature(self, key: str, weight: float) -> Tuple[int, float]:
        h = term_hash(key)
        return h % self.dim, (weight if (h >> 40) & 1 else -weight)

    def _word(self, word: str) -> Tuple[np.ndarray, np.ndarray]:
        """One word's hashed features, ``(indexes, values)``: the word itself (weighted 0.15 if it
        is a common word, else 1) and, for an uncommon word, its letter triples (``<word>``
        padded), each weighted 0.6 / sqrt(their count) so that a long word's triples weigh no
        more together than a short word's. Cached for up to 200,000 words."""
        cached = self._cache.get(word)
        if cached is not None:
            return cached
        weight = 0.15 if word in STOPWORDS else 1.0
        index, value = [], []
        i, v = self._feature("w:" + word, weight)
        index.append(i)
        value.append(v)
        padded = f"<{word}>"
        grams = [padded[j:j + 3] for j in range(max(len(padded) - 2, 1))]
        if word not in STOPWORDS and len(grams) > 1:
            share = 0.6 / math.sqrt(len(grams))
            for gram in grams:
                i, v = self._feature("g:" + gram, share)
                index.append(i)
                value.append(v)
        cached = (np.asarray(index, dtype=np.int64), np.asarray(value, dtype=np.float32))
        if len(self._cache) < 200_000:
            self._cache[word] = cached
        return cached

    def __call__(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        tokens = words(text)
        for word in tokens:
            index, value = self._word(word)
            np.add.at(vector, index, value)
        content = [w for w in tokens if w not in STOPWORDS]
        for a, b in zip(content, content[1:]):
            i, v = self._feature(f"b:{a} {b}", 0.5)
            vector[i] += v
        norm = float(np.linalg.norm(vector))
        return vector / norm if norm > 0 else vector

    def batch(self, texts: Sequence[str]) -> np.ndarray:
        """``[len(texts), dim]`` vectors, one per text."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self(t) for t in texts])


# ------------------------------------------------------------------- the log
def row_text(row: Dict[str, object]) -> str:
    """What a row says, for word search and meaning: its text, and its names."""
    parts = [str(row.get("text", "") or "")]
    for key in ("name", "thing", "where", "place", "title"):
        value = row.get(key)
        if value:
            parts.append(str(value))
    return " ".join(p for p in parts if p)


def row_terms(row: Dict[str, object]) -> List[str]:
    """Every term a row can be found by: its content words, and its fields."""
    terms = set(content_words(row_text(row)))
    kind = row.get("k")
    if kind:
        terms.add(f"k:{kind}")
    for key in ("who", "place", "thing", "source"):
        value = row.get(key)
        if value:
            terms.add(f"{key}:{str(value).lower()}")
    for pid in row.get("with", ()) or ():
        terms.add(f"with:{str(pid).lower()}")
    if kind in FORM_KINDS:
        terms.update(f"form:{form}" for form in statement_forms(str(row.get("text", "") or "")))
    return sorted(terms)


def _kmeans(data: np.ndarray, lists: int, iterations: int = 8, seed: int = 0) -> np.ndarray:
    """Spherical k-means (cosine), enough to split a meaning space into coarse lists."""
    rng = np.random.default_rng(seed)
    data = data.astype(np.float32)
    data = data / np.maximum(np.linalg.norm(data, axis=1, keepdims=True), 1e-6)
    lists = max(1, min(lists, len(data)))
    centroids = data[rng.choice(len(data), lists, replace=False)].copy()
    for _ in range(iterations):
        assign = np.empty(len(data), dtype=np.int64)
        for start in range(0, len(data), 8192):
            assign[start:start + 8192] = (data[start:start + 8192] @ centroids.T).argmax(1)
        sums = np.zeros_like(centroids)
        np.add.at(sums, assign, data)
        counts = np.bincount(assign, minlength=lists)
        empty = counts == 0
        if empty.any():                         # re-seed an empty list from a random row
            sums[empty] = data[rng.choice(len(data), int(empty.sum()))]
        centroids = sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-6)
    return centroids.astype(np.float32)


class LifeLog:
    """Append-only, disk-backed, indexed rows. See the module docstring."""

    VERSION = 1
    FILES = ("rows.jsonl", "ends.u64", "times.f64", "vectors.f16", "ivf.blocks.u32",
             "ivf.codes.i8", "ivf.scales.f32")

    def __init__(
        self,
        root: Union[str, Path],
        dim: int = 128,
        block: int = 65_536,
        lists: int = 1024,
        embedder=None,
        writable: bool = True,
    ):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        meta_path = self.root / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            dim, block, lists = int(meta["dim"]), int(meta["block"]), int(meta["lists"])
        else:
            meta = {"version": self.VERSION, "dim": int(dim), "block": int(block),
                    "lists": int(lists), "terms": TERMS_VERSION,
                    "embedder": getattr(embedder, "name", HashEmbedder.name)}
            if writable:
                meta_path.write_text(json.dumps(meta, indent=1))
        self.meta = meta
        self.dim, self.block, self.lists = int(dim), int(block), int(lists)
        self.embedder = embedder if embedder is not None else HashEmbedder(self.dim)
        if getattr(self.embedder, "dim", self.dim) != self.dim:
            raise ValueError(f"embedder width {self.embedder.dim} != log width {self.dim}")
        self.record = self.block + self.lists + 1          # u32 per sealed block record

        self.writable = False
        self._lock = None
        if writable:
            self._lock = open(self.root / ".writer", "a+")
            try:
                fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.writable = True
            except OSError:
                self._lock.close()
                self._lock = None
                print(f"[lifelog] {self.root} is being written by another process; "
                      f"reading only.")
        self._paths = {name: self.root / name for name in self.FILES + ("ivf.centroids.npy",)}
        (self.root / "terms").mkdir(exist_ok=True)
        for name in self.FILES:
            self._paths[name].touch(exist_ok=True)
        self._recover()
        self._handles: Dict[str, object] = {}
        if self.writable:
            for name in ("rows.jsonl", "ends.u64", "times.f64", "vectors.f16"):
                self._handles[name] = open(self._paths[name], "ab")
        self._reader = os.open(self._paths["rows.jsonl"], os.O_RDONLY)
        self._open_index()
        if self._pending_redaction is not None:
            self._finish_redaction(self._pending_redaction)
        if self.writable and int(self.meta["terms"]) < TERMS_VERSION:
            self._reindex_terms()

    # ------------------------------------------------------------ recovery
    def _sizes(self) -> Dict[str, int]:
        return {name: self._paths[name].stat().st_size for name in self.FILES}

    def _recover(self) -> None:
        """Cut every file back to the last committed row (the end offset is the commit).
        A redaction (``redact``) that stopped after its new files were complete is
        finished; one that stopped before leaves the old files as they were."""
        self._pending_redaction: Optional[List[int]] = None
        ready = self.root / REDACT_READY
        if self.writable and ready.exists():
            for name in ("rows.jsonl", "ends.u64"):
                swap = self.root / (name + REDACTED)
                if swap.exists():
                    os.replace(swap, self._paths[name])
            self._pending_redaction = [int(i) for i in json.loads(ready.read_text())["changed"]]
        elif self.writable:
            for name in ("rows.jsonl", "ends.u64"):
                (self.root / (name + REDACTED)).unlink(missing_ok=True)
        sizes = self._sizes()
        count = min(sizes["ends.u64"] // 8, sizes["times.f64"] // 8,
                    sizes["vectors.f16"] // (2 * self.dim))
        text_end = 0
        if count:
            ends = np.fromfile(self._paths["ends.u64"], dtype=np.uint64, count=count)
            while count and int(ends[count - 1]) > sizes["rows.jsonl"]:
                count -= 1                         # its text never reached the disk
            text_end = int(ends[count - 1]) if count else 0
        if self.writable:
            for name, size in (("rows.jsonl", text_end), ("ends.u64", 8 * count),
                               ("times.f64", 8 * count),
                               ("vectors.f16", 2 * self.dim * count)):
                if sizes[name] != size:
                    os.truncate(self._paths[name], size)
            sealed = min(sizes["ivf.blocks.u32"] // (4 * self.record), count // self.block,
                         sizes["ivf.codes.i8"] // (self.dim * self.block),
                         sizes["ivf.scales.f32"] // (4 * self.block))
            for name, size in (("ivf.blocks.u32", 4 * self.record * sealed),
                               ("ivf.codes.i8", self.dim * self.block * sealed),
                               ("ivf.scales.f32", 4 * self.block * sealed)):
                if sizes[name] != size:
                    os.truncate(self._paths[name], size)
            for stale in (self.root / "terms").glob("b*.npy"):
                if int(stale.name[1:9]) >= sealed:
                    stale.unlink()
        self.count = count

    # ------------------------------------------------------------- indexes
    def _open_index(self) -> None:
        self.sealed = min(self._paths["ivf.blocks.u32"].stat().st_size // (4 * self.record),
                          self._paths["ivf.codes.i8"].stat().st_size // (self.dim * self.block),
                          self._paths["ivf.scales.f32"].stat().st_size // (4 * self.block),
                          self.count // self.block)
        self.centroids = (np.load(self._paths["ivf.centroids.npy"])
                          if self._paths["ivf.centroids.npy"].exists() else None)
        self._map_sealed()
        # A block that filled and was not indexed before a crash is indexed now.
        while self.writable and self.sealed < self.count // self.block:
            self._seal(self.sealed)
        self._load_tail()

    def _map_sealed(self) -> None:
        """Map the sealed blocks' files read-only: row ends, times, vectors, the coarse index's
        list offsets and int8 codes, and each block's word index; the cache of term
        frequencies starts again. Called on open and again whenever the sealed blocks change."""
        rows = self.sealed * self.block
        self._ends = (np.memmap(self._paths["ends.u64"], dtype=np.uint64, mode="r", shape=(rows,))
                      if rows else np.zeros(0, dtype=np.uint64))
        self._times = (np.memmap(self._paths["times.f64"], dtype=np.float64, mode="r",
                                 shape=(rows,))
                       if rows else np.zeros(0, dtype=np.float64))
        self._vectors = (np.memmap(self._paths["vectors.f16"], dtype=np.float16, mode="r",
                                   shape=(rows, self.dim))
                         if rows else np.zeros((0, self.dim), dtype=np.float16))
        self._blocks = (np.memmap(self._paths["ivf.blocks.u32"], dtype=np.uint32, mode="r",
                                  shape=(self.sealed, self.record))
                        if self.sealed else np.zeros((0, self.record), dtype=np.uint32))
        # Each sealed block's vectors again, in list order and as int8 codes with a scale
        # per row: a probed list is one contiguous read, not thousands of scattered rows.
        self._codes = (np.memmap(self._paths["ivf.codes.i8"], dtype=np.int8, mode="r",
                                 shape=(rows, self.dim))
                       if rows else np.zeros((0, self.dim), dtype=np.int8))
        self._scales = (np.memmap(self._paths["ivf.scales.f32"], dtype=np.float32, mode="r",
                                  shape=(rows,))
                        if rows else np.zeros(0, dtype=np.float32))
        self._terms: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for b in range(self.sealed):
            stem = self.root / "terms" / f"b{b:08d}"
            self._terms.append(tuple(np.load(f"{stem}.{part}.npy", mmap_mode="r")
                                     for part in ("keys", "starts", "post")))
        self._df: Dict[int, int] = {}

    def _load_tail(self) -> None:
        """The unsealed rows (fewer than ``block``), held in memory and indexed there."""
        start = self.sealed * self.block
        tail = self.count - start
        self._tail_ends: List[int] = []
        self._tail_times: List[float] = []
        self._tail_vectors = np.zeros((self.block, self.dim), dtype=np.float16)
        self._tail_terms: Dict[int, List[int]] = {}
        if tail <= 0:
            return
        ends = np.fromfile(self._paths["ends.u64"], dtype=np.uint64, count=self.count)[start:]
        times = np.fromfile(self._paths["times.f64"], dtype=np.float64, count=self.count)[start:]
        with open(self._paths["vectors.f16"], "rb") as handle:
            handle.seek(2 * self.dim * start)
            vectors = np.frombuffer(handle.read(2 * self.dim * tail), dtype=np.float16)
        self._tail_ends = [int(e) for e in ends]
        self._tail_times = [float(t) for t in times]
        self._tail_vectors[:tail] = vectors.reshape(tail, self.dim)
        for local in range(tail):
            for term in row_terms(self.row(start + local)):
                self._tail_terms.setdefault(term_hash(term), []).append(local)

    # ------------------------------------------------------------- writing
    def __len__(self) -> int:
        return self.count

    @property
    def last_time(self) -> float:
        """The time of the newest row (``-inf`` when the log is empty)."""
        if self._tail_times:
            return self._tail_times[-1]
        return float(self._times[-1]) if len(self._times) else float("-inf")

    def append(self, row: Dict[str, object], vector: Optional[np.ndarray] = None) -> int:
        """Write one row; returns its id. ``row["t"]`` (seconds) is required; a time
        before the last row's is moved up to it, so time order holds."""
        if not self.writable:
            raise RuntimeError("this lifelog is open read-only")
        row = {k: v for k, v in row.items() if k != "id"}
        t = float(row.get("t", 0.0))
        if t < self.last_time:
            row["t"] = t = self.last_time
        if vector is None:
            vector = self.embedder(row_text(row))
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        if vector.size != self.dim:
            raise ValueError(f"expected a {self.dim}-d vector, got {vector.size}")
        line = (json.dumps(row, ensure_ascii=False, separators=(",", ":"), default=str)
                + "\n").encode("utf-8")
        previous = self._tail_ends[-1] if self._tail_ends else (
            int(self._ends[-1]) if len(self._ends) else 0)
        end = previous + len(line)
        handles = self._handles
        handles["rows.jsonl"].write(line)
        handles["vectors.f16"].write(vector.astype(np.float16).tobytes())
        handles["times.f64"].write(np.float64(t).tobytes())
        for name in ("rows.jsonl", "vectors.f16", "times.f64"):
            handles[name].flush()
        handles["ends.u64"].write(np.uint64(end).tobytes())        # the commit
        handles["ends.u64"].flush()

        index = self.count
        local = index - self.sealed * self.block
        self._tail_ends.append(end)
        self._tail_times.append(t)
        self._tail_vectors[local] = vector.astype(np.float16)
        for term in row_terms(row):
            h = term_hash(term)
            self._tail_terms.setdefault(h, []).append(local)
            if h in self._df:
                self._df[h] += 1
        self.count += 1
        if self.count - self.sealed * self.block >= self.block:
            self._seal(self.sealed)
            self._load_tail()
        return index

    def extend_raw(self, lines: Sequence[bytes], vectors: np.ndarray, times: np.ndarray,
                   terms: Sequence[np.ndarray]) -> None:
        """Bulk append of whole blocks, already encoded: ``lines`` are JSON rows ending
        in a newline, ``terms`` each row's term hashes (``term_hash``). For building large
        logs (the latency measurement) without a Python call per row; the log must sit
        on a block boundary and receive whole blocks, in time order."""
        if not self.writable:
            raise RuntimeError("this lifelog is open read-only")
        rows = len(lines)
        if self.count % self.block or rows % self.block:
            raise ValueError("extend_raw takes whole blocks onto a block boundary")
        lengths = np.fromiter((len(line) for line in lines), dtype=np.uint64, count=rows)
        base = np.uint64(int(self._ends[-1]) if len(self._ends) else 0)
        ends = base + np.cumsum(lengths, dtype=np.uint64)
        self._handles["rows.jsonl"].write(b"".join(lines))
        self._handles["vectors.f16"].write(np.ascontiguousarray(vectors, dtype=np.float16).tobytes())
        self._handles["times.f64"].write(np.ascontiguousarray(times, dtype=np.float64).tobytes())
        for handle in self._handles.values():
            handle.flush()
        self._handles["ends.u64"].write(ends.astype(np.uint64).tobytes())
        self._handles["ends.u64"].flush()
        first = self.count // self.block
        self.count += rows
        for b in range(first, self.count // self.block):
            local = slice((b - first) * self.block, (b - first + 1) * self.block)
            self._seal(b, vectors=np.asarray(vectors[local]), terms=terms[local])
        self._load_tail()

    def _seal(self, b: int, vectors: Optional[np.ndarray] = None,
              terms: Optional[Sequence[np.ndarray]] = None) -> None:
        """Index block ``b``: its rows sorted by coarse list, and its word postings."""
        start = b * self.block
        for handle in self._handles.values():
            handle.flush()
        if vectors is None:
            with open(self._paths["vectors.f16"], "rb") as handle:
                handle.seek(2 * self.dim * start)
                vectors = np.frombuffer(handle.read(2 * self.dim * self.block),
                                        dtype=np.float16).reshape(self.block, self.dim)
        data = vectors.astype(np.float32)
        if self.centroids is None:
            centroids = _kmeans(data, self.lists)
            if len(centroids) < self.lists:          # pad (never chosen) to the fixed width
                pad = np.zeros((self.lists - len(centroids), self.dim), np.float32)
                centroids = np.concatenate([centroids, pad])
            self.centroids = centroids
            np.save(self._paths["ivf.centroids.npy"], self.centroids)
        assign = np.empty(self.block, dtype=np.int64)
        for s in range(0, self.block, 16_384):
            assign[s:s + 16_384] = (data[s:s + 16_384] @ self.centroids.T).argmax(1)
        perm = np.argsort(assign, kind="stable").astype(np.uint32)
        offsets = np.searchsorted(assign[perm], np.arange(self.lists + 1)).astype(np.uint32)

        if terms is None:
            hashes, owners = self._block_terms(start)
        else:
            counts = np.fromiter((len(t) for t in terms), dtype=np.int64, count=len(terms))
            hashes = (np.concatenate([np.asarray(t, dtype=np.uint64) for t in terms])
                      if len(terms) else np.zeros(0, np.uint64))
            owners = np.repeat(np.arange(len(terms), dtype=np.uint32), counts)
        ordered = data[perm.astype(np.int64)]
        scales = np.maximum(np.abs(ordered).max(axis=1), 1e-9) / 127.0
        codes = np.clip(np.rint(ordered / scales[:, None]), -127, 127).astype(np.int8)
        with open(self._paths["ivf.codes.i8"], "ab") as handle:
            handle.write(codes.tobytes())
        with open(self._paths["ivf.scales.f32"], "ab") as handle:
            handle.write(scales.astype(np.float32).tobytes())
        self._save_terms(b, hashes, owners)
        with open(self._paths["ivf.blocks.u32"], "ab") as handle:   # the block's commit
            handle.write(np.concatenate([perm, offsets]).astype(np.uint32).tobytes())
        self.sealed = b + 1
        self._map_sealed()

    def _block_terms(self, start: int) -> Tuple[np.ndarray, np.ndarray]:
        """Every term of the block starting at row ``start``: (term hashes, local rows)."""
        hashes, owners = [], []
        for local, row in enumerate(self._rows_on_disk(start, self.block)):
            for term in row_terms(row):
                hashes.append(term_hash(term))
                owners.append(local)
        return np.asarray(hashes, dtype=np.uint64), np.asarray(owners, dtype=np.uint32)

    def _save_terms(self, b: int, hashes: np.ndarray, owners: np.ndarray) -> None:
        """Block ``b``'s word postings, sorted by term: three arrays, each written whole
        beside the old one and then put in its place."""
        order = np.lexsort((owners, hashes))
        hashes, owners = hashes[order], owners[order]
        keys, starts = np.unique(hashes, return_index=True)
        stem = self.root / "terms" / f"b{b:08d}"
        for part, array in (("keys", keys),
                            ("starts", np.append(starts, len(hashes)).astype(np.uint64)),
                            ("post", owners)):
            temporary = Path(f"{stem}.{part}.npy.tmp")
            with open(temporary, "wb") as handle:
                np.save(handle, array)
            os.replace(temporary, f"{stem}.{part}.npy")

    def _reindex_terms(self) -> None:
        """Index every sealed block's words again, as ``row_terms`` reads rows now (a
        log indexed by an older ``TERMS_VERSION``). Only the
        word postings change; the rows, their vectors and the coarse lists do not. Once
        per log, when it is opened for writing."""
        if self.sealed:
            print(f"[lifelog] indexing {self.sealed} sealed block(s) of {self.root} again "
                  f"(word index version {self.meta['terms']} -> {TERMS_VERSION}).")
        for b in range(self.sealed):
            self._save_terms(b, *self._block_terms(b * self.block))
        self._map_sealed()
        self._load_tail()
        self.meta["terms"] = TERMS_VERSION
        _atomic_text(self.root / "meta.json", json.dumps(self.meta, indent=1))

    def _rows_on_disk(self, start: int, count: int) -> List[Dict[str, object]]:
        """Rows ``start .. start + count``, read straight from the files (the offsets in
        ``ends.u64``, not the maps in memory, which ``rebuild`` is redrawing while it
        seals: reading through them there found the wrong rows)."""
        first = max(start - 1, 0)
        ends = np.fromfile(self._paths["ends.u64"], dtype=np.uint64, count=start + count - first,
                           offset=8 * first).astype(np.int64)
        begin = int(ends[0]) if start else 0
        ends = ends[1:] if start else ends
        data = os.pread(self._reader, int(ends[-1]) - begin, begin)
        rows, at = [], 0
        for end in ends.tolist():
            rows.append(json.loads(data[at:end - begin].decode("utf-8")))
            at = end - begin
        return rows

    def flush(self, sync: bool = False) -> None:
        """Push every open file's buffer to the operating system (``sync``: to the disk)."""
        for handle in self._handles.values():
            handle.flush()
            if sync:
                os.fsync(handle.fileno())

    def close(self) -> None:
        """Flush (to the disk when writing), close the files and give up the writer's lock, if
        held. The log can no longer be written after it."""
        self.flush(sync=self.writable)
        for handle in self._handles.values():
            handle.close()
        self._handles = {}
        if self._reader is not None:
            os.close(self._reader)
            self._reader = None
        if self._lock is not None:
            fcntl.flock(self._lock.fileno(), fcntl.LOCK_UN)
            self._lock.close()
            self._lock = None
        self.writable = False

    # ------------------------------------------------------------- reading
    def _end(self, i: int) -> int:
        sealed_rows = self.sealed * self.block
        if i < sealed_rows:
            return int(self._ends[i])
        return self._tail_ends[i - sealed_rows]

    def time(self, i: int) -> float:
        """The time of row ``i``."""
        sealed_rows = self.sealed * self.block
        return float(self._times[i]) if i < sealed_rows else self._tail_times[i - sealed_rows]

    def row(self, i: int) -> Dict[str, object]:
        """Row ``i``, exactly as written, with its id."""
        if not 0 <= i < self.count:
            raise IndexError(i)
        start = self._end(i - 1) if i else 0
        data = os.pread(self._reader, self._end(i) - start, start)
        row = json.loads(data.decode("utf-8"))
        row["id"] = int(i)
        return row

    def iter_rows(self, block: int = 4096) -> Iterator[Dict[str, object]]:
        """Every row in order, with its id, read from the files a block at a time."""
        for start in range(0, self.count, block):
            for local, row in enumerate(self._rows_on_disk(start, min(block, self.count - start))):
                row["id"] = start + local
                yield row

    def rows(self, ids: Iterable[int]) -> List[Dict[str, object]]:
        """The rows with these ids, in the order given, each with its id."""
        return [self.row(int(i)) for i in ids]

    def vector(self, ids: np.ndarray) -> np.ndarray:
        """Meaning vectors of ``ids`` (float32), from the memory map and the tail."""
        ids = np.asarray(ids, dtype=np.int64)
        out = np.empty((len(ids), self.dim), dtype=np.float32)
        sealed_rows = self.sealed * self.block
        old = ids < sealed_rows
        if old.any():
            wanted = ids[old]
            order = np.argsort(wanted, kind="stable")           # read in disk order
            picked = np.asarray(self._vectors[wanted[order]], dtype=np.float32)
            placed = np.empty_like(picked)
            placed[order] = picked
            out[old] = placed
        if (~old).any():
            out[~old] = self._tail_vectors[ids[~old] - sealed_rows].astype(np.float32)
        return out

    # ------------------------------------------------------------- queries
    def time_range(self, t0: Optional[float] = None, t1: Optional[float] = None) -> Tuple[int, int]:
        """Row ids ``[lo, hi)`` with ``t0 <= t < t1`` (either bound may be None)."""
        sealed_rows = self.sealed * self.block
        tail = np.asarray(self._tail_times, dtype=np.float64)

        def position(t: float) -> int:
            if sealed_rows and t <= float(self._times[-1]):
                return int(np.searchsorted(self._times, t, side="left"))
            return sealed_rows + int(np.searchsorted(tail, t, side="left"))

        lo = position(float(t0)) if t0 is not None else 0
        hi = position(float(t1)) if t1 is not None else self.count
        return lo, max(lo, hi)

    def postings(self, term: str) -> np.ndarray:
        """Every row id a term occurs in, ascending."""
        h = term_hash(term)
        parts = []
        for b, (keys, starts, post) in enumerate(self._terms):
            at = int(np.searchsorted(keys, np.uint64(h)))
            if at < len(keys) and int(keys[at]) == h:
                parts.append(np.asarray(post[int(starts[at]):int(starts[at + 1])],
                                        dtype=np.int64) + b * self.block)
        tail = self._tail_terms.get(h)
        if tail:
            parts.append(np.asarray(tail, dtype=np.int64) + self.sealed * self.block)
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)

    def frequency(self, term: str) -> int:
        """How many rows a term occurs in: counted once, then kept up to date as rows are
        appended."""
        h = term_hash(term)
        if h not in self._df:
            total = 0
            for keys, starts, _ in self._terms:
                at = int(np.searchsorted(keys, np.uint64(h)))
                if at < len(keys) and int(keys[at]) == h:
                    total += int(starts[at + 1]) - int(starts[at])
            self._df[h] = total + len(self._tail_terms.get(h, ()))
        return self._df[h]

    def keyword(self, terms: Sequence[str], k: int = 10, lo: int = 0,
                hi: Optional[int] = None,
                candidates: Optional[np.ndarray] = None) -> List[Tuple[int, float]]:
        """Rows sharing the most informative terms with ``terms`` (idf-weighted; newer
        first among equals), within row ids ``[lo, hi)`` and ``candidates`` if given."""
        hi = self.count if hi is None else hi
        allowed = None if candidates is None else set(np.asarray(candidates).tolist())
        scores: Dict[int, float] = {}
        total = max(self.count, 1)
        for term in dict.fromkeys(terms):
            ids = self.postings(term)
            if not len(ids):
                continue
            ids = ids[(ids >= lo) & (ids < hi)]
            weight = math.log(1.0 + total / max(self.frequency(term), 1))
            for i in ids.tolist():
                if allowed is None or i in allowed:
                    scores[i] = scores.get(i, 0.0) + weight
        ranked = sorted(scores.items(), key=lambda item: (-item[1], -item[0]))
        return ranked[:k]

    def nearest(self, query: np.ndarray, k: int = 10, lo: int = 0, hi: Optional[int] = None,
                candidates: Optional[np.ndarray] = None, nprobe: int = 24,
                exact_below: int = 50_000) -> List[Tuple[int, float]]:
        """Rows nearest in meaning to ``query`` (cosine), within ``[lo, hi)`` and, if
        given, among ``candidates``. Exact when the allowed set is small (at most
        ``exact_below`` rows) or nothing is sealed yet; otherwise through the coarse
        index — the ``nprobe`` nearest lists of every sealed block in range — and
        exactly over the unsealed tail."""
        hi = self.count if hi is None else min(hi, self.count)
        if hi <= lo or self.count == 0:
            return []
        query = np.asarray(query, dtype=np.float32).reshape(-1)
        query = query / max(float(np.linalg.norm(query)), 1e-9)
        if candidates is not None:
            ids = np.asarray(candidates, dtype=np.int64)
            return self._score(query, ids[(ids >= lo) & (ids < hi)], k)
        if hi - lo <= exact_below or self.centroids is None or self.sealed == 0:
            return self._score(query, np.arange(lo, hi, dtype=np.int64), k)

        probes = np.sort(np.argsort(-(self.centroids @ query))[:max(1, nprobe)])
        sealed_rows = self.sealed * self.block
        # Every probed list of every sealed block in range, gathered in one pass: the
        # positions are increasing, so the reads run forward through the files.
        first, last = lo // self.block, min((hi - 1) // self.block, self.sealed - 1)
        ids = np.zeros(0, dtype=np.int64)
        approx = np.zeros(0, dtype=np.float32)
        if last >= first:
            offsets = np.asarray(self._blocks[first:last + 1, self.block:], dtype=np.int64)
            starts, ends = offsets[:, probes], offsets[:, probes + 1]
            lengths = (ends - starts).ravel()
            blocks = np.repeat(np.arange(first, last + 1), len(probes))
            keep = lengths > 0
            starts, lengths, blocks = starts.ravel()[keep], lengths[keep], blocks[keep]
            total = int(lengths.sum())
            if total:
                runs = np.cumsum(lengths) - lengths
                local = np.repeat(starts, lengths) + (np.arange(total) - np.repeat(runs, lengths))
                owner = np.repeat(blocks, lengths)
                position = owner * self.block + local
                ids = np.asarray(self._blocks.reshape(-1)[owner * self.record + local],
                                 dtype=np.int64) + owner * self.block
                approx = (self._codes[position].astype(np.float32) @ query) * self._scales[position]
        best: List[Tuple[int, float]] = []
        if len(ids):
            keep = (ids >= lo) & (ids < hi)
            ids, approx = ids[keep], approx[keep]
            take = min(max(20 * k, 200), len(ids))       # re-ranked exactly from the f16 rows
            if take:
                shortlist = ids[np.argpartition(-approx, take - 1)[:take]]
                best = self._score(query, np.sort(shortlist), k)
        if hi > sealed_rows:
            best += self._score(query, np.arange(max(lo, sealed_rows), hi, dtype=np.int64), k)
        best.sort(key=lambda item: (-item[1], -item[0]))
        return best[:k]

    def _score(self, query: np.ndarray, ids: np.ndarray, k: int) -> List[Tuple[int, float]]:
        """The ``k`` rows of ``ids`` nearest to ``query`` (a unit vector) by exact cosine, best
        first and newer first among equals. Read in chunks of 262,144 rows so a long span never
        holds all its vectors at once."""
        if ids is None or not len(ids) or k <= 0:
            return []
        best: List[Tuple[int, float]] = []
        for s in range(0, len(ids), 262_144):
            chunk = ids[s:s + 262_144]
            vectors = self.vector(chunk)
            norms = np.maximum(np.linalg.norm(vectors, axis=1), 1e-9)
            scores = (vectors @ query) / norms
            take = min(k, len(scores))
            top = np.argpartition(-scores, take - 1)[:take]
            best.extend((int(chunk[i]), float(scores[i])) for i in top)
        best.sort(key=lambda item: (-item[1], -item[0]))
        return best[:k]

    def brute_nearest(self, query: np.ndarray, k: int = 10) -> List[Tuple[int, float]]:
        """Exact search over every row — the reference the index is checked against."""
        query = np.asarray(query, dtype=np.float32).reshape(-1)
        query = query / max(float(np.linalg.norm(query)), 1e-9)
        return self._score(query, np.arange(self.count, dtype=np.int64), k)

    # ---------------------------------------------------------- derived data
    def reembed(self, embedder) -> None:
        """Recompute every meaning vector from the rows' text with ``embedder`` and
        rebuild the indexes — the rows themselves are untouched. For when a better
        meaning space exists; one pass over the log."""
        if not self.writable:
            raise RuntimeError("this lifelog is open read-only")
        if embedder.dim != self.dim:
            raise ValueError("a new embedder must keep the log's width")
        self.flush()
        if self.count:
            vectors = np.memmap(self._paths["vectors.f16"], dtype=np.float16, mode="r+",
                                shape=(self.count, self.dim))
            for start in range(0, self.count, 4096):
                stop = min(start + 4096, self.count)
                batch = embedder.batch([row_text(self.row(i)) for i in range(start, stop)])
                vectors[start:stop] = batch.astype(np.float16)
            vectors.flush()
            del vectors
        self.embedder = embedder
        self.meta["embedder"] = getattr(embedder, "name", "custom")
        (self.root / "meta.json").write_text(json.dumps(self.meta, indent=1))
        self.rebuild()

    def redact(self, change: Callable[[Dict[str, object]], Optional[Dict[str, object]]]) -> List[int]:
        """Rewrite rows, to forget a person — the one exception to "never rewritten".
        ``change(row)`` gets each row (without its id) and returns the row to keep in its
        place, or None to leave it as it is. A changed row keeps its id and its time; its
        meaning vector is computed again from its new text, and every index is rebuilt,
        so words that are gone cannot be found by word or by meaning. Returns the ids
        changed.

        Crash-safe: the new rows file and its offsets are written beside the old ones;
        ``redact.ready`` (the ids changed) marks them complete; then they are swapped
        in, the vectors redone and the indexes rebuilt, and the mark removed. A log
        opened with the mark present finishes the job; without it, the old files stand."""
        if not self.writable:
            raise RuntimeError("this lifelog is open read-only")
        self.flush(sync=True)
        swap_rows, swap_ends = self.root / ("rows.jsonl" + REDACTED), self.root / ("ends.u64" + REDACTED)
        ends = np.zeros(self.count, dtype=np.uint64)
        changed: List[int] = []
        offset, block = 0, 4096
        with open(swap_rows, "wb") as out:
            for start in range(0, self.count, block):
                for local, row in enumerate(self._rows_on_disk(start, min(block, self.count - start))):
                    new = change(dict(row))
                    if new is not None and new != row:
                        new = {k: v for k, v in new.items() if k != "id"}
                        new["t"] = row.get("t", new.get("t"))
                        changed.append(start + local)
                        row = new
                    line = (json.dumps(row, ensure_ascii=False, separators=(",", ":"), default=str)
                            + "\n").encode("utf-8")
                    out.write(line)
                    offset += len(line)
                    ends[start + local] = offset
            out.flush()
            os.fsync(out.fileno())
        if not changed:
            swap_rows.unlink()
            return []
        with open(swap_ends, "wb") as out:
            out.write(ends.tobytes())
            out.flush()
            os.fsync(out.fileno())
        _atomic_text(self.root / REDACT_READY, json.dumps({"changed": changed}))
        for name in ("rows.jsonl", "ends.u64"):
            self._handles[name].close()
        os.close(self._reader)
        os.replace(swap_rows, self._paths["rows.jsonl"])
        os.replace(swap_ends, self._paths["ends.u64"])
        _sync_directory(self.root)
        for name in ("rows.jsonl", "ends.u64"):
            self._handles[name] = open(self._paths[name], "ab")
        self._reader = os.open(self._paths["rows.jsonl"], os.O_RDONLY)
        self._map_sealed()
        self._load_tail()
        self._finish_redaction(changed)
        return changed

    def _finish_redaction(self, changed: Sequence[int]) -> None:
        """The second half of ``redact``: the changed rows' vectors, every index, then
        the mark that said the job was not done."""
        if changed and self.count:
            vectors = np.memmap(self._paths["vectors.f16"], dtype=np.float16, mode="r+",
                                shape=(self.count, self.dim))
            ids = sorted(i for i in set(int(i) for i in changed) if 0 <= i < self.count)
            for start in range(0, len(ids), 4096):
                chunk = ids[start:start + 4096]
                texts = [row_text(row) for row in (self._rows_on_disk(i, 1)[0] for i in chunk)]
                vectors[chunk] = self.embedder.batch(texts).astype(np.float16)
            vectors.flush()
            del vectors
        self.rebuild()
        self.flush(sync=True)
        (self.root / REDACT_READY).unlink(missing_ok=True)
        _sync_directory(self.root)

    def rebuild(self) -> None:
        """Re-derive every index from the rows and vectors (new coarse lists too)."""
        if not self.writable:
            raise RuntimeError("this lifelog is open read-only")
        self.flush()
        for name in ("ivf.blocks.u32", "ivf.codes.i8", "ivf.scales.f32"):
            os.truncate(self._paths[name], 0)
        for stale in (self.root / "terms").glob("b*.npy"):
            stale.unlink()
        if self._paths["ivf.centroids.npy"].exists():
            self._paths["ivf.centroids.npy"].unlink()
        self.sealed, self.centroids = 0, None
        self._map_sealed()
        while self.sealed < self.count // self.block:
            self._seal(self.sealed)
        self._load_tail()
        if int(self.meta["terms"]) != TERMS_VERSION:
            self.meta["terms"] = TERMS_VERSION
            _atomic_text(self.root / "meta.json", json.dumps(self.meta, indent=1))

    def disk_bytes(self) -> int:
        """Bytes the log's files take on disk."""
        return sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())

    def stats(self) -> Dict[str, object]:
        """Sizes and settings, for a status line."""
        return {"rows": self.count, "sealed_blocks": self.sealed,
                "tail_rows": self.count - self.sealed * self.block,
                "dim": self.dim, "lists": self.lists, "block": self.block,
                "disk_mb": round(self.disk_bytes() / 1e6, 2), "writable": self.writable,
                "embedder": self.meta.get("embedder", "")}
