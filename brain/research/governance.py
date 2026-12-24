"""Forgetting a person who withdraws, everywhere the life keeps them, and saying what stays.

    python -m brain.research.participants withdraw R01 --dry-run    # count, change nothing
    python -m brain.research.participants withdraw R01              # forget, for good

``forget_person`` runs while the life is stopped: it needs the writers' locks (the
record's ``.writer``, the lifelog's ``.writer``), and refuses, changing nothing, while a
life, ``talk.py``, a night or training on these checkpoints, or the people of the house
are running. It finds the person by their name as the world knows them (and every alias
the people memory has for them), gathers what they said (their words in the record, the
lifelog, the Mind's transcripts, the household's memories, what they told it about
themselves), and then, store by store:

* **the research record** (``research/``): each row they acted or spoke in is erased
  (``record.erase``: every personal field, their name as ``who`` included); a personal
  field of any other row that names them or quotes them is erased too, with a redacted
  copy beside the row (the entity's "hello Anna" becomes "hello [forgotten]"), which
  the new ``forget`` row commits to (``verify_redactions``); session files lose their
  name and words. The chain still verifies: erasing keeps every hash.
* **the lifelog** (``memory/lifelog``): their rows keep only their kind, time and place;
  other rows lose their name and their words; vectors and every index are derived again
  (``LifeLog.redact``), so neither word search nor meaning search finds them; the
  moment vectors of those rows (``memory/episodes``) are removed.
* **the people memory** (``memory/people``): their record, every view of their voice,
  look and face, their voice prints, their token (``PeopleMemory.forget``); others'
  facts and relationships that name them.
* **the diary** (``<checkpoint>.diary.jsonl`` and ``.md``), **the Mind's transcripts**
  (``*.state``: their turns removed, their name taken out of the rest), **the episodic
  stores** (``*.episodes``: every episode that names or quotes them, vector and all),
  **the entity store** (``*.entities``: the named face views), **the household's
  memories** (``world/.people``), **the journal** its nights learn from, and any other
  text, JSON or small torch file beside the checkpoint or in the record's folder.
* **the world snapshots** (``research/replay/``, ``brain/research/replay.py``): their body and
  its track leave every frame; each rewritten file gets a ``replay`` row superseding its old hash.
* **its bond with them** (``memory/people/bonds.json``, ``brain/selfhood/bonds.py``):
  how warm it felt toward them, how far it trusted them, all of it, removed.
* **the registry**: ``withdrawn`` set, the entry re-keyed ``[forgotten] R01``.

Then it checks: the chain and every redacted copy verify, the lifelog's indexes find
nothing of them, and no file under the record, the checkpoint folder (memory included),
the household's memories or the journal still holds their name or a distinctive phrase
of theirs (a scan of the bytes). The ``Report`` gives every number per store, and says
what cannot be forgotten (``KEPT``). It never contains their name.

No external services: the standard library, numpy and torch, and files.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from .participants import Registry, today_utc
from .record import (DEFAULT_ROOT, FORGOTTEN, WHO, RecordLocked, ResearchRecord, erase,
                     personal_keys, rows, verify)

PathLike = Union[str, Path]

#: Their words are looked for elsewhere as runs of words: any run of ``RUN`` words they
#: said, with at least ``RUN_CONTENT`` that are not common ones, is removed wherever it
#: appears (a clause of theirs repeated in the entity's words, a diary, a question to a
#: model, an export) — and so is a whole sentence of theirs of at least
#: ``MIN_PHRASE_CHARS`` characters with ``RUN_CONTENT`` uncommon words, however short.
#: Shorter things they said ("yes", "hello there") are removed only from their own rows.
RUN = 5
RUN_CONTENT = 2
MIN_PHRASE_CHARS = 12
#: A quote ("...") of at least this many characters and three words that is part of
#: something they said is removed wherever it is quoted.
MIN_QUOTE_CHARS = 8
#: Torch files above this size are scanned, not rewritten (a brain checkpoint is tens of
#: GB): one that holds their name is reported.
REWRITE_LIMIT = 2 << 30
#: Seconds since the household's memories were last saved before they count as stopped.
HOUSEHOLD_QUIET = 90.0
TEXT_SUFFIXES = (".json", ".jsonl", ".md", ".txt", ".csv", ".tsv", ".log", ".toml")
#: Names that are also everyday words are matched only as written ("Will", not "will").
COMMON_WORDS = frozenset("""
will may rose bill mark grace faith hope joy june april august art sue pat dawn summer sky
ray jack frank rich gene max sandy holly ivy iris amber ruby pearl autumn chase hunter
victor guy page bob sunny story miles case lane
""".split())

#: What forgetting cannot reach, said in every report.
KEPT = (
    "What the entity's weights learned from them at night (consolidation, practice, "
    "tuning) is spread through the weights and cannot be taken out of them; only going "
    "back to a checkpoint from before their first visit would undo it, and that undoes "
    "everything learned since.",
    "Its working state (the mind state's memory, narrative, drives and carried tensors) "
    "may still carry a trace of the last moments with them; it fades as it lives on and "
    "cannot be edited selectively.",
    "Thresholds pooled over everyone it has met (voice, look and voice-print calibration) "
    "keep similarity numbers their views contributed: numbers, not views, not traceable "
    "to them.",
    "That something happened stays: rows keep their time, kind, place and measurements "
    "(the entity's state at that moment, a loudness, a distance); the record says that "
    "someone spoke at 14:02, not who or what.",
    "Words heard from someone the world did not name cannot be attributed to them; and "
    "something short they said (fewer than five words, or a common phrase) is removed "
    "from their own rows but not where someone else said it too.",
    "Copies outside these folders: backups, exports already given to researchers, "
    "researchers' own notes, and what the household's models hold in a conversation "
    "still open.",
)


# ------------------------------------------------------------------ errors
class LifeIsRunning(RuntimeError):
    """Something that writes these stores is running: nothing was changed."""


class AlreadyWithdrawn(RuntimeError):
    """The person withdrew before: there is nothing of them left to find by name."""


# ------------------------------------------------------------------ matching
_QUOTE = re.compile(r'(["\u201c\u201d\u201e])([^"\u201c\u201d\u201e\n]{%d,800})(["\u201c\u201d\u201e])'
                    % MIN_QUOTE_CHARS)
_TALK = re.compile(r"^(\[[^\]]*\]\s*)([^:\n]{1,80}):\s?(.*)$", re.S)


def _norm(text: str) -> str:
    return " ".join(str(text).casefold().split()).strip(" .,!?;:'\"")


_WORD = re.compile(r"\w+(?:'\w+)*")
_JSON_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")
#: Numeric files that cannot hold text (the lifelog's vectors, offsets and index codes):
#: the scan does not read them.
NUMERIC_SUFFIXES = (".f16", ".f32", ".f64", ".u32", ".u64", ".i8", ".i64")


def tokens(text: str) -> List[str]:
    """Casefolded words, apostrophes kept inside a word ("grandmother's")."""
    return _WORD.findall(str(text).casefold())


def _common() -> frozenset:
    from brain.memory.lifelog import STOPWORDS

    return STOPWORDS


def _uncommon(words: Sequence[str]) -> int:
    common = _common()
    return sum(1 for w in words if w not in common and len(w) > 1)


def distinctive(utterances: Iterable[str]) -> List[str]:
    """Each utterance and each of its sentences that is long enough and not made of
    common words: what the lifelog check searches for afterwards."""
    found: Dict[str, str] = {}
    for utterance in utterances:
        for piece in [utterance] + re.split(r"(?<=[.!?])\s+", str(utterance)):
            piece = " ".join(str(piece).split()).strip()
            if len(piece) >= MIN_PHRASE_CHARS and _uncommon(tokens(piece)) >= RUN_CONTENT:
                found.setdefault(piece.casefold(), piece)
    return sorted(found.values(), key=len, reverse=True)


class Redactor:
    """Their name and their words, found and replaced by ``FORGOTTEN`` in text, in
    nested JSON-like values, and found in the bytes of files."""

    def __init__(self, names: Iterable[str], utterances: Iterable[str] = (),
                 case_sensitive: Optional[bool] = None):
        self.names = sorted({str(n).strip() for n in names if n and str(n).strip()
                             and not str(n).strip().startswith(FORGOTTEN)}, key=len, reverse=True)
        self.folded = {n.casefold() for n in self.names}
        self.utterances = [str(u).strip() for u in utterances
                           if isinstance(u, str) and u.strip() and u.strip() != FORGOTTEN]
        self.phrases = distinctive(self.utterances)
        self._said = [_norm(u) for u in self.utterances]
        self._said_exact = set(self._said)
        self.case_sensitive = case_sensitive
        # Runs of their words, by first word: every RUN-word window of what they said
        # (with enough uncommon words), and every distinctive sentence shorter than RUN.
        self._runs: Dict[str, Set[Tuple[str, ...]]] = {}
        for utterance in self.utterances:
            words = tokens(utterance)
            for i in range(len(words) - RUN + 1):
                window = tuple(words[i:i + RUN])
                if _uncommon(window) >= RUN_CONTENT:
                    self._runs.setdefault(window[0], set()).add(window)
        for phrase in self.phrases:
            words = tuple(tokens(phrase))
            if 0 < len(words) < RUN:
                self._runs.setdefault(words[0], set()).add(words)
        self._lengths = sorted({len(r) for runs in self._runs.values() for r in runs}, reverse=True)

        def sensitive(name: str) -> bool:
            return case_sensitive if case_sensitive is not None else name.casefold() in COMMON_WORDS

        parts = []
        for name in self.names:
            body = r"\s+".join(re.escape(w) for w in name.split())
            parts.append(body if sensitive(name) else f"(?i:{body})")
        self._names = re.compile(r"(?<!\w)(?:" + "|".join(parts) + r")(?!\w)") if parts else None
        self._heads = sorted({n.split()[0].casefold() for n in self.names})
        # Their names in bytes, for scanning files: as UTF-8 and as JSON escapes them.
        byte_names = []
        for name in self.names:
            for form in {name, json.dumps(name)[1:-1]}:
                body = rb"\s+".join(re.escape(w.encode("utf-8")) for w in form.split())
                byte_names.append(body if sensitive(name) else b"(?i:" + body + b")")
        self._byte_names = (re.compile(rb"(?<![A-Za-z0-9])(?:" + b"|".join(byte_names) + rb")(?![A-Za-z0-9])")
                            if byte_names else None)
        self.widest = max([len(n.encode()) for n in self.names] + [4096])

    # -------------------------------------------------------------- text
    def is_name(self, value: Any) -> bool:
        return isinstance(value, str) and value.strip().casefold() in self.folded

    def _covered(self, words: Sequence[str]) -> List[bool]:
        """Which of ``words`` lie inside a run of theirs."""
        covered = [False] * len(words)
        for i, word in enumerate(words):
            runs = self._runs.get(word)
            if not runs:
                continue
            for length in self._lengths:
                if i + length <= len(words) and tuple(words[i:i + length]) in runs:
                    for j in range(i, i + length):
                        covered[j] = True
                    break
        return covered

    def _runs_out(self, text: str) -> str:
        found = [(m.start(), m.end(), m.group(0).casefold()) for m in _WORD.finditer(text)]
        covered = self._covered([w for _, _, w in found])
        if not any(covered):
            return text
        out, at, i = [], 0, 0
        while i < len(found):
            if not covered[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(found) and covered[j + 1]:
                j += 1
            out += [text[at:found[i][0]], FORGOTTEN]
            at, i = found[j][1], j + 1
        out.append(text[at:])
        return "".join(out)

    def _quote(self, match: "re.Match") -> str:
        quoted = _norm(match.group(2))
        if len(quoted) >= MIN_QUOTE_CHARS and (quoted in self._said_exact or (
                len(quoted.split()) >= 3 and any(quoted in said for said in self._said))):
            return match.group(1) + FORGOTTEN + match.group(3)
        return match.group(0)

    def text(self, text: str) -> str:
        """``text`` with runs of their words, quotes of their words and their name
        replaced."""
        if not isinstance(text, str) or not text:
            return text
        out = text
        if self._runs:
            out = self._runs_out(out)
        if self._said and any(q in out for q in '"\u201c\u201d\u201e'):
            out = _QUOTE.sub(self._quote, out)
        if self._names is not None and any(h in out.casefold() for h in self._heads):
            out = self._names.sub(FORGOTTEN, out)
        return out

    def deep(self, value: Any) -> Any:
        """A JSON-like value with every string (dictionary keys too) redacted."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict):
            return {(self.text(k) if isinstance(k, str) else k): self.deep(v) for k, v in value.items()}
        if isinstance(value, list):
            return [self.deep(v) for v in value]
        if isinstance(value, tuple):
            return tuple(self.deep(v) for v in value)
        return value

    def mentions(self, value: Any) -> bool:
        return self.deep(value) != value

    # -------------------------------------------------------------- bytes
    def found_in(self, data: bytes) -> Optional[str]:
        """``"name"`` or ``"words"`` if ``data`` holds their name or a run of their
        words (in text, JSON, a pickle's strings)."""
        if self._byte_names is not None and self._byte_names.search(data):
            return "name"
        if self._runs:
            text = data.decode("utf-8", errors="ignore")
            if "\\u" in text:
                text = _JSON_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), text)
            if any(self._covered(tokens(text))):
                return "words"
        return None

    def _members(self, path: Path) -> Optional[List[bytes]]:
        """A zip archive's members that can hold text (torch's pickled objects, an npz's
        string arrays), or None when ``path`` is not a zip archive."""
        import zipfile

        if not zipfile.is_zipfile(path):
            return None
        out = []
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                parts = info.filename.split("/")
                if len(parts) >= 2 and parts[-2] == "data" and parts[-1].isdigit():
                    continue                                   # a tensor's storage: numbers
                with archive.open(info) as member:
                    head = member.read(256)
                    if info.filename.endswith(".npy") and b"'descr': '<U" not in head \
                            and b"'descr': '|O" not in head and b"'descr': '|S" not in head:
                        continue                               # a numeric array
                    out.append(head + member.read())
        return out

    def file_holds(self, path: Path, chunk: int = 1 << 24) -> Optional[str]:
        """Whether the file at ``path`` holds their name or words, and which."""
        path = Path(path)
        if path.name.endswith(NUMERIC_SUFFIXES):
            return None
        members = self._members(path)
        if members is not None:
            for data in members:
                found = self.found_in(data)
                if found:
                    return found
            return None
        tail = b""
        with open(path, "rb") as handle:
            while True:
                block = handle.read(chunk)
                if not block:
                    return None
                found = self.found_in(tail + block)
                if found:
                    return found
                tail = (tail + block)[-self.widest:]


def scan(paths: Iterable[PathLike], redactor: Redactor) -> List[Tuple[Path, str]]:
    """Every file under ``paths`` (or the file itself) that still holds their name or a
    run of their words, and which. Numeric files (vectors, offsets, index codes) and the
    tensor storages inside torch files are not read: they hold no text."""
    found = []
    for root in paths:
        root = Path(root)
        files = [root] if root.is_file() else (sorted(p for p in root.rglob("*") if p.is_file()
                                                       and not p.is_symlink()) if root.is_dir() else [])
        for path in files:
            if redactor.text(path.name) != path.name:
                found.append((path, "name, in the file's name"))
                continue
            try:
                kind = redactor.file_holds(path)
            except OSError:
                continue
            if kind:
                found.append((path, kind))
    return found


def redaction_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


@dataclass
class RedactionVerdict:
    ok: bool
    copies: int
    problem: str = ""

    def describe(self) -> str:
        return (f"ok: {self.copies} rows with redacted copies, each as its forget row committed"
                if self.ok else f"BROKEN: {self.problem}")


def verify_redactions(root: PathLike = DEFAULT_ROOT) -> RedactionVerdict:
    """Every redacted copy in the record matches the digest the latest ``forget`` row
    naming its row committed to, and every committed copy is there."""
    committed: Dict[int, str] = {}
    present: Dict[int, str] = {}
    for row in rows(root):
        if row.get("kind") == "forget":
            for seq, digest in ((row.get("data") or {}).get("redacted") or {}).items():
                committed[int(seq)] = digest
        if "redacted" in row:
            present[int(row["seq"])] = redaction_digest(row["redacted"])
    for seq, digest in present.items():
        if seq not in committed:
            return RedactionVerdict(False, len(present), f"row {seq} has a redacted copy no forget row made")
        if committed[seq] != digest:
            return RedactionVerdict(False, len(present), f"row {seq}'s redacted copy was changed")
    missing = sorted(set(committed) - set(present))
    if missing:
        return RedactionVerdict(False, len(present), f"row {missing[0]}'s redacted copy is gone")
    return RedactionVerdict(True, len(present))


# ------------------------------------------------------------------ where things are
@dataclass
class Stores:
    """Where a life keeps what it keeps. ``checkpoint``'s folder holds the mind states,
    episodic and entity stores, diary, and ``memory/`` (lifelog, people, moment vectors)."""

    record: Path = DEFAULT_ROOT
    checkpoint: Optional[Path] = Path("checkpoints/brain.pt")
    household: Optional[Path] = Path("world/.people")
    journal: Optional[Path] = Path("corpora/text/learned/journal.txt")
    sweep: Sequence[Path] = ()

    def __post_init__(self):
        self.record = Path(self.record)
        self.checkpoint = Path(self.checkpoint) if self.checkpoint else None
        self.household = Path(self.household) if self.household else None
        self.journal = Path(self.journal) if self.journal else None
        self.sweep = tuple(Path(p) for p in self.sweep)

    @property
    def folder(self) -> Optional[Path]:
        return self.checkpoint.parent if self.checkpoint is not None else None

    @property
    def memory(self) -> Optional[Path]:
        return self.folder / "memory" if self.folder is not None else None

    def scanned(self) -> List[Path]:
        """Every folder (and file) the end-of-forgetting scan reads."""
        out = [self.record, self.folder, self.household, self.journal, *self.sweep]
        return [p for p in out if p is not None and p.exists()]


def _held(lock: Path) -> bool:
    if not lock.exists():
        return False
    with open(lock, "a+") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    return False


def what_is_running(stores: Stores, household_quiet: float = HOUSEHOLD_QUIET) -> List[str]:
    """What is writing these stores now, in words; empty when everything is stopped."""
    reasons = []
    if _held(stores.record / ".writer"):
        reasons.append(f"a life is writing the research record ({stores.record}/.writer is locked)")
    if stores.memory is not None and _held(stores.memory / "lifelog" / ".writer"):
        reasons.append(f"a life or talk.py holds its memory ({stores.memory / 'lifelog'}/.writer "
                       f"is locked)")
    if stores.folder is not None and stores.folder.is_dir():
        from brain.runlock import active

        lock = active(stores.folder)
        if lock is not None and lock.pid != os.getpid():
            reasons.append(f"a {lock.stage or 'training'} run (pid {lock.pid}) is using {stores.folder}")
    if stores.household is not None and stores.household.is_dir() and household_quiet > 0:
        recent = [p for p in stores.household.glob("*.json")
                  if time.time() - p.stat().st_mtime < household_quiet]
        if recent:
            reasons.append(f"the people of the house saved their memories less than "
                           f"{household_quiet:.0f} s ago ({stores.household}): stop world.people_host "
                           f"and wait")
    return reasons


# ------------------------------------------------------------------ the person
@dataclass
class _Person:
    key: str
    pseudonym: str
    role: str
    names: Set[str]
    pids: Set[str]
    redactor: Optional[Redactor] = None

    def is_name(self, value: Any) -> bool:
        return isinstance(value, str) and value.strip().casefold() in {n.casefold() for n in self.names}


@dataclass
class Report:
    """What forgetting did (or, dry, would do), per store, as numbers; what it cannot
    do; what it checked; and any file that still holds them. Never their name."""

    pseudonym: str
    role: str
    dry_run: bool
    date: str
    stores: Dict[str, Dict[str, int]] = field(default_factory=dict)
    kept: List[str] = field(default_factory=lambda: list(KEPT))
    residue: List[str] = field(default_factory=list)
    checks: Dict[str, str] = field(default_factory=dict)

    @property
    def complete(self) -> bool:
        return (not self.dry_run and not self.residue
                and all(v.startswith("ok") for v in self.checks.values()))

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def describe(self) -> str:
        head = (f"What is kept about {self.pseudonym} ({self.role}) — nothing was changed:"
                if self.dry_run else f"{self.pseudonym} ({self.role}) was forgotten on {self.date}:")
        lines = [head]
        for store, counts in self.stores.items():
            shown = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in counts.items()) or "nothing"
            lines.append(f"  {store}: {shown}")
        if self.checks:
            lines.append("Checks:")
            lines += [f"  {name}: {verdict}" for name, verdict in self.checks.items()]
        if not self.dry_run:
            if self.residue:
                lines.append("Still found (not removed):")
                lines += [f"  {item}" for item in self.residue]
            else:
                lines.append("No file in the record, the checkpoint folder, the household's "
                             "memories or the journal holds their name or their words.")
        lines.append("What forgetting cannot reach:")
        lines += [f"  - {item}" for item in self.kept]
        return "\n".join(lines)


# ------------------------------------------------------------------ gathering
def _load_people(stores: Stores):
    from brain.memory.people import PeopleMemory

    root = stores.memory / "people" if stores.memory is not None else None
    if root is None or not (root / "people.json").exists():
        return None
    return PeopleMemory.load(root)


def _mind_states(stores: Stores) -> List[Path]:
    return sorted(stores.folder.glob("*.state")) if stores.folder and stores.folder.is_dir() else []


def _gather(person: _Person, stores: Stores, people) -> List[str]:
    """Everything they said, verbatim, from every store that keeps it by speaker."""
    said: List[str] = []
    if (stores.record / "days").is_dir():
        for row in rows(stores.record):
            data = row.get("data") or {}
            if person.is_name(row.get("who")) or person.is_name(data.get("speaker")):
                for key in ("text", "reply", "heard", "note"):
                    if isinstance(data.get(key), str):
                        said.append(data[key])
    lifelog = stores.memory / "lifelog" if stores.memory is not None else None
    if lifelog is not None and (lifelog / "meta.json").exists() and person.pids:
        from brain.memory.lifelog import LifeLog

        log = LifeLog(lifelog, writable=False)
        try:
            for pid in sorted(person.pids):
                for row in log.rows(log.postings(f"who:{pid.lower()}").tolist()):
                    if row.get("k") == "heard" and isinstance(row.get("text"), str):
                        said.append(row["text"])
        finally:
            log.close()
    if people is not None:
        for pid in person.pids:
            record = people.people.get(pid)
            if record is not None:
                said += [str(f.get("text", "")) for f in record.facts]
    if _mind_states(stores):
        from brain.memory.state import MindState

        for path in _mind_states(stores):
            said += [t.text for t in MindState.load(path).transcript if person.is_name(t.speaker)]
    if stores.household is not None and stores.household.is_dir():
        for path in sorted(stores.household.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            for line in data.get("talk", []) or []:
                match = _TALK.match(str(line))
                if match and person.is_name(match.group(2)):
                    said.append(match.group(3))
    return [s for s in said if s and s != FORGOTTEN]


# ------------------------------------------------------------------ the record
def _redact_field(key: str, value: Any, person: _Person) -> Any:
    if key == "participants" and isinstance(value, list):
        value = [({**p, "name": FORGOTTEN, "pseudonym": person.pseudonym}
                  if isinstance(p, dict) and person.is_name(p.get("name")) else p) for p in value]
    elif person.is_name(value):
        return FORGOTTEN
    return person.redactor.deep(value)


def _only_forgotten(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip() in ("", FORGOTTEN)
    if isinstance(value, dict):
        return all(_only_forgotten(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(_only_forgotten(v) for v in value)
    return False


def _forget_row(row: Dict[str, Any], person: _Person, counts: Dict[str, int]) -> bool:
    """Forget them in one record row, keeping its hash. Returns whether it changed."""
    data = row.get("data") or {}
    erased = row.get("erased") or {}
    sealed = personal_keys(row)
    if person.is_name(row.get("who")) or person.is_name(data.get("speaker")):
        keys = [k for k in sealed if k not in erased]
        if not keys and "redacted" not in row:
            return False
        erase(row, keys)
        row.pop("redacted", None)
        counts["rows_erased"] += 1
        return True
    changed = False
    copies = dict(row.get("redacted") or {})
    for key in sealed:
        if key in erased:
            if key in copies:
                new = _redact_field(key, copies[key], person)
                if new != copies[key]:
                    copies[key], changed = new, True
            continue
        value = row.get("who") if key == WHO else data.get(key)
        new = _redact_field(key, value, person)
        if new != value:
            erase(row, [key])
            counts["fields_erased"] += 1
            if not _only_forgotten(new):
                copies[key] = new
                counts["fields_with_redacted_copy"] += 1
            changed = True
    for key, value in data.items():
        if key not in sealed and person.redactor.mentions(value):
            counts["left_in_plain_fields"] += 1
    if changed:
        if copies:
            row["redacted"] = copies
        else:
            row.pop("redacted", None)
    return changed


def _owner_only(path: str, flags: int) -> int:
    """An ``open`` opener: a file readable by its owner only (0600), never written
    through a symbolic link (what governance rewrites holds people's words)."""
    return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0), 0o600)


def _write_json(path: Path, value: Any, indent: Optional[int] = 1, ensure_ascii: bool = False) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.unlink(missing_ok=True)
    with open(temporary, "w", encoding="utf-8", opener=_owner_only) as handle:
        handle.write(json.dumps(value, ensure_ascii=ensure_ascii, indent=indent))
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _write_text(path: Path, text: str) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.unlink(missing_ok=True)
    with open(temporary, "w", encoding="utf-8", opener=_owner_only) as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def _record(writer: Optional[ResearchRecord], stores: Stores, person: _Person,
            dry_run: bool) -> Tuple[Dict[str, int], Dict[str, str]]:
    counts = {"rows_erased": 0, "fields_erased": 0, "fields_with_redacted_copy": 0, "sessions": 0,
              "left_in_plain_fields": 0}
    digests: Dict[str, str] = {}
    if not (stores.record / "days").is_dir():
        return counts, digests

    def change(row: Dict[str, Any]) -> bool:
        changed = _forget_row(row, person, counts)
        if changed and row.get("redacted"):
            digests[str(row["seq"])] = redaction_digest(row["redacted"])
        return changed

    if dry_run or writer is None:
        for row in rows(stores.record):
            change(row)
    else:
        writer.rewrite_rows(change)
    for path in sorted((stores.record / "sessions").glob("*.json")):
        try:
            info = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        new = dict(info)
        for key in ("participants", "title", "notes", "meta", "end_reason", "protocol"):
            if key in info:
                new[key] = _redact_field(key, info[key], person)
        if new != info:
            counts["sessions"] += 1
            if not dry_run:
                new["forgotten"] = sorted(set(new.get("forgotten") or []) | {person.pseudonym})
                _write_json(path, new)
    return counts, digests


# ------------------------------------------------------------------ the lifelog
_KEEP = ("t", "k", "place", "ch", "gone")


def _lifelog_change(row: Dict[str, Any], person: _Person) -> Optional[Dict[str, Any]]:
    if row.get("who") in person.pids:                        # theirs: kind, time, place
        new: Dict[str, Any] = {}
        for key, value in row.items():
            if key in _KEEP or isinstance(value, (bool, int, float)) or value is None:
                new[key] = value
            elif key == "with":
                kept = [p for p in value if p not in person.pids]
                if kept:
                    new[key] = kept
            elif key != "who":
                new[key] = FORGOTTEN
        return new
    new = dict(row)
    if new.get("to") in person.pids:
        new["to"] = ""
    if isinstance(new.get("with"), list):
        new["with"] = [p for p in new["with"] if p not in person.pids]
    for key, value in row.items():
        if key in ("t", "k", "who", "to", "with", "id"):
            continue
        new[key] = _redact_field(key, value, person)
    return new if new != row else None


def _lifelog(writer, stores: Stores, person: _Person, dry_run: bool) -> Tuple[Dict[str, int], List[int]]:
    root = stores.memory / "lifelog" if stores.memory is not None else None
    if root is None or not (root / "meta.json").exists():
        return {}, []
    counts = {"rows_forgotten": 0, "rows_redacted": 0}

    def change(row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        new = _lifelog_change(row, person)
        if new is not None:
            counts["rows_forgotten" if row.get("who") in person.pids else "rows_redacted"] += 1
        return new

    if dry_run or writer is None:
        from brain.memory.lifelog import LifeLog

        log = LifeLog(root, writable=False)
        try:
            ids = [int(row["id"]) for row in log.iter_rows()
                   if change({k: v for k, v in row.items() if k != "id"}) is not None]
        finally:
            log.close()
    else:
        ids = writer.redact(change)
        counts["indexes_rebuilt"] = int(bool(ids))
        if writer.meta.get("embedder", "") != getattr(writer.embedder, "name", ""):
            counts["rows_needing_reembed"] = len(ids)
    return counts, ids


def _moment_vectors(stores: Stores, ids: Sequence[int], dry_run: bool) -> Dict[str, int]:
    from brain.memory.recollection import EpisodeVectors

    root = stores.memory / "episodes" if stores.memory is not None else None
    removed = 0
    if root is None or not root.is_dir() or not ids:
        return {"removed": 0}
    for sub in sorted(root.glob("d*")):
        if not sub.name[1:].isdigit():
            continue
        store = EpisodeVectors(root, int(sub.name[1:]))
        removed += (sum(1 for r in set(ids) if int(r) in store.slot) if dry_run else store.forget(ids))
    return {"removed": removed}


# ------------------------------------------------------------------ people
def _people(people, stores: Stores, person: _Person, dry_run: bool) -> Dict[str, int]:
    counts = {"people": 0, "voice_views": 0, "look_views": 0, "face_views": 0, "voice_prints": 0,
              "facts": 0, "others_facts_redacted": 0, "others_relationships_removed": 0}
    if people is None:
        return counts
    for pid in sorted(person.pids):
        record = people.people.get(pid)
        if record is None:
            continue
        bank = people.banks.get(pid, {})
        counts["people"] += 1
        counts["voice_views"] += len(bank.get("voice", []))
        counts["look_views"] += len(bank.get("world", []))
        counts["face_views"] += sum(len(v) for cue, v in bank.items() if cue.startswith("face"))
        counts["voice_prints"] += sum(1 for table in people.prints.prints.values() if pid in table)
        counts["facts"] += len(record.facts)
        if not dry_run:
            people.forget(pid)
    for other in list(people.people.values()):
        if other.pid in person.pids:
            continue
        for relation, name in list(other.relationships.items()):
            if person.is_name(name) or person.redactor.mentions(name):
                counts["others_relationships_removed"] += 1
                if not dry_run:
                    del other.relationships[relation]
        for fact in other.facts:
            text = person.redactor.text(str(fact.get("text", "")))
            if text != fact.get("text"):
                counts["others_facts_redacted"] += 1
                if not dry_run:
                    fact["text"] = text
        if not dry_run:
            other.aliases = [a for a in other.aliases if not person.is_name(a)]
    if not dry_run:
        people.save(stores.memory / "people")
    return counts


# ------------------------------------------------------------------ bonds
def _bonds(stores: Stores, person: _Person, dry_run: bool) -> Dict[str, int]:
    """Their bond (``brain/selfhood/bonds.py``: ``memory/people/bonds.json``, by the
    people memory's id — and by name, for one made before they were recognised)."""
    from brain.selfhood.bonds import BONDS_FILE, Bonds

    counts = {"bonds": 0}
    path = stores.memory / "people" / BONDS_FILE if stores.memory is not None else None
    if path is None or not path.exists():
        return counts
    bonds = Bonds.load(path)
    keys = [key for key, _ in bonds if key in person.pids or person.is_name(key)]
    counts["bonds"] = len(keys)
    if not dry_run and keys:
        for key in keys:
            bonds.forget(key)
        bonds.save(path)
    return counts


# ------------------------------------------------------------------ beside the checkpoint
def _diary(stores: Stores, person: _Person, dry_run: bool) -> Dict[str, int]:
    from brain.memory import diary

    counts = {"entries_redacted": 0, "files": 0}
    if stores.folder is None or not stores.folder.is_dir():
        return counts
    for path in sorted(stores.folder.glob("*.diary.jsonl")):
        lines, changed = [], 0
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            new = person.redactor.deep(entry)
            changed += new != entry
            lines.append(json.dumps(new, ensure_ascii=False))
        if changed:
            counts["entries_redacted"] += changed
            counts["files"] += 1
            if not dry_run:
                _write_text(path, "\n".join(lines) + "\n")
                diary._write_readable(str(path)[:-len(".diary.jsonl")])
    return counts


def _transcripts(stores: Stores, person: _Person, dry_run: bool) -> Dict[str, int]:
    counts = {"turns_removed": 0, "turns_redacted": 0, "files": 0}
    paths = _mind_states(stores)
    if not paths:
        return counts
    from brain.memory.state import MindState

    for path in paths:
        state = MindState.load(path)
        kept, removed, redacted = [], 0, 0
        for turn in state.transcript:
            if person.is_name(turn.speaker):
                removed += 1
                continue
            text = person.redactor.text(turn.text)
            if text != turn.text:
                redacted += 1
                turn.text = text
            kept.append(turn)
        carried = {name: person.redactor.deep(getattr(state, name)) for name in ("segmenter", "curiosity")}
        other = any(carried[name] != getattr(state, name) for name in carried)
        if removed or redacted or other:
            counts["files"] += 1
            counts["turns_removed"] += removed
            counts["turns_redacted"] += redacted
            if not dry_run:
                state.transcript = kept
                for name, value in carried.items():
                    setattr(state, name, value)
                state.save(path)
    return counts


def _episodic(stores: Stores, person: _Person, dry_run: bool) -> Dict[str, int]:
    counts = {"episodes_removed": 0, "files": 0}
    paths = sorted(stores.folder.glob("*.episodes")) if stores.folder and stores.folder.is_dir() else []
    if not paths:
        return counts
    from brain.memory.episodic import EpisodicStore

    def drop(episode) -> bool:
        return any(person.redactor.mentions(v) or person.is_name(v)
                   for v in (episode.text, episode.source, episode.metadata))

    for path in paths:
        store = EpisodicStore.load(path)
        if dry_run:
            removed = sum(1 for e in store.episodes if e is not None and drop(e))
        else:
            removed = store.forget(drop)
            if removed:
                store.save(path)
        if removed:
            counts["episodes_removed"] += removed
            counts["files"] += 1
    return counts


def _entities(stores: Stores, person: _Person, dry_run: bool) -> Dict[str, int]:
    counts = {"named_views_forgotten": 0, "contexts_redacted": 0}
    paths = sorted(stores.folder.glob("*.entities")) if stores.folder and stores.folder.is_dir() else []
    if not paths:
        return counts
    from brain.memory.entities import EntityStore

    for path in paths:
        store = EntityStore.load(path)
        named = sum(1 for e in store.entities if person.is_name(e.name))
        contexts = 0
        for entity in store.entities:
            new = [person.redactor.text(c) for c in entity.contexts]
            contexts += sum(a != b for a, b in zip(new, entity.contexts))
            if not dry_run:
                entity.contexts = new
        counts["named_views_forgotten"] += named
        counts["contexts_redacted"] += contexts
        if (named or contexts) and not dry_run:
            store.forget(person.names)
            store.save(path)
    return counts


def _household(stores: Stores, person: _Person, dry_run: bool) -> Dict[str, int]:
    counts = {"lines_removed": 0, "lines_redacted": 0, "people_entries": 0, "files": 0}
    if stores.household is None or not stores.household.is_dir():
        return counts
    for path in sorted(stores.household.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if person.is_name(data.get("name")):              # they were one of the household
            counts["files"] += 1
            if not dry_run:
                path.unlink()
            continue
        new = dict(data)
        talk = []
        for line in data.get("talk", []) or []:
            match = _TALK.match(str(line))
            if match and person.is_name(match.group(2)):
                counts["lines_removed"] += 1
                continue
            text = person.redactor.text(str(line))
            counts["lines_redacted"] += text != line
            talk.append(text)
        new["talk"] = talk
        people = data.get("people", {}) or {}
        new["people"] = {k: person.redactor.deep(v) for k, v in people.items() if not person.is_name(k)}
        counts["people_entries"] += len(people) - len(new["people"])
        for key in ("notes", "events", "sightings"):
            if key in data:
                new[key] = person.redactor.deep(data[key])
        if new != data:
            counts["files"] += 1
            if not dry_run:
                _write_json(path, new, indent=1, ensure_ascii=True)
    return counts


def _journal(stores: Stores, person: _Person, dry_run: bool) -> Dict[str, int]:
    counts = {"passages_redacted": 0}
    path = stores.journal
    if path is None or not path.is_file():
        return counts
    from brain.agency.sleep import consolidated_offset, marker_path

    raw = path.read_bytes()
    offset = min(consolidated_offset(path), len(raw))
    try:
        head, tail = raw[:offset].decode("utf-8"), raw[offset:].decode("utf-8")
    except UnicodeDecodeError:
        head, tail = "", raw.decode("utf-8", errors="replace")
    new_head, new_tail = person.redactor.text(head), person.redactor.text(tail)
    passages = (head + tail).split("\n\n")
    counts["passages_redacted"] = sum(person.redactor.text(p) != p for p in passages)
    if (new_head != head or new_tail != tail) and not dry_run:
        _write_text(path, new_head + new_tail)
        marker = marker_path(path)
        if marker.exists():
            try:
                info = json.loads(marker.read_text(encoding="utf-8"))
                info["offset"] = len(new_head.encode("utf-8"))
                _write_json(marker, info)
            except (OSError, ValueError):
                pass
    return counts


def _handled(stores: Stores) -> Tuple[List[Path], List[Path]]:
    """(folders, files) the stores above own: the sweep leaves them alone."""
    folders = [stores.record / "days", stores.record / "sessions"]
    files = [stores.record / "participants.json", stores.record / "head.json"]
    if stores.memory is not None:
        folders += [stores.memory / "lifelog", stores.memory / "people", stores.memory / "episodes"]
    if stores.household is not None:
        folders.append(stores.household)
    if stores.journal is not None:
        files += [stores.journal]
    if stores.folder is not None and stores.folder.is_dir():
        for pattern in ("*.diary.jsonl", "*.diary.md", "*.state", "*.episodes", "*.entities"):
            files += list(stores.folder.glob(pattern))
    return folders, files


def _torch_redact(value: Any, redactor: Redactor) -> Any:
    if isinstance(value, str):
        return redactor.text(value)
    if isinstance(value, dict):
        new = value.copy()                    # keeps its type (a defaultdict its factory)
        new.clear()
        for k, v in value.items():
            new[_torch_redact(k, redactor)] = _torch_redact(v, redactor)
        return new
    if isinstance(value, list):
        return [_torch_redact(v, redactor) for v in value]
    if isinstance(value, tuple) and not hasattr(value, "_fields"):
        return tuple(_torch_redact(v, redactor) for v in value)
    return value


def _same(a: Any, b: Any) -> bool:
    """Equality that does not ask tensors to compare themselves."""
    try:
        import torch
    except ImportError:                                                  # pragma: no cover
        torch = None
    if torch is not None and (torch.is_tensor(a) or torch.is_tensor(b)):
        return a is b
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001 — arrays and the like: unchanged objects are the same object
        return a is b


def _other_files(stores: Stores, person: _Person, dry_run: bool,
                 rewrite_limit: int = REWRITE_LIMIT) -> Dict[str, int]:
    """Every other file in the record's folder, beside the checkpoint and in ``sweep``
    that holds their name or words: text and JSON redacted, small torch files of tensors
    and plain containers redacted through ``torch.load(weights_only=True)`` (never a full
    unpickling: these files may have been written by the being's code); anything else is
    left, and the scan reports it."""
    counts = {"files_redacted": 0, "files_left": 0}
    folders, files = _handled(stores)
    skip_dirs = [f.resolve() for f in folders if f.exists()]
    skip_files = {f.resolve() for f in files if f.exists()}
    roots = [p for p in (stores.record, stores.folder, *stores.sweep) if p is not None and p.is_dir()]
    seen: Set[Path] = set()
    for root in roots:
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.is_symlink() or path.name in (".writer",):
                continue
            real = path.resolve()
            if real in seen or real in skip_files or any(d in real.parents for d in skip_dirs):
                continue
            seen.add(real)
            if not person.redactor.file_holds(path):
                continue
            done = False
            name = path.name.lower()
            if name.endswith(TEXT_SUFFIXES):
                text = path.read_text(encoding="utf-8", errors="replace")
                if name.endswith(".jsonl"):
                    lines = []
                    for line in text.splitlines():
                        try:
                            lines.append(json.dumps(person.redactor.deep(json.loads(line)),
                                                    ensure_ascii=False) if line.strip() else line)
                        except ValueError:
                            lines.append(person.redactor.text(line))
                    new = "\n".join(lines) + ("\n" if text.endswith("\n") else "")
                elif name.endswith(".json"):
                    try:
                        new = json.dumps(person.redactor.deep(json.loads(text)), ensure_ascii=False,
                                         indent=1 if "\n" in text.strip() else None)
                    except ValueError:
                        new = person.redactor.text(text)
                else:
                    new = person.redactor.text(text)
                if not dry_run:
                    _write_text(path, new)
                done = True
            elif path.stat().st_size <= rewrite_limit:
                try:
                    import torch

                    # Tensors and plain containers only, never arbitrary objects: a file
                    # in these folders may have been written by the being's own code, and
                    # unpickling it here would run that code as the owner.
                    payload = torch.load(path, map_location="cpu", weights_only=True)
                except Exception:  # noqa: BLE001 — not a plain torch file: left, and reported
                    payload = None
                if payload is not None:
                    new_payload = _torch_redact(payload, person.redactor)
                    if not _same(new_payload, payload):
                        if not dry_run:
                            temporary = path.with_name(path.name + ".tmp")
                            torch.save(new_payload, temporary)
                            os.replace(temporary, path)
                        done = True
            counts["files_redacted" if done else "files_left"] += 1
    return counts


# ------------------------------------------------------------------ checks
def _check_lifelog(stores: Stores, person: _Person) -> Optional[str]:
    root = stores.memory / "lifelog" if stores.memory is not None else None
    if root is None or not (root / "meta.json").exists():
        return None
    from brain.memory.lifelog import STOPWORDS, LifeLog, content_words, words

    log = LifeLog(root, writable=False)
    try:
        terms = {w for n in person.names for w in words(n)
                 if len(w) > 2 and w not in STOPWORDS and w not in COMMON_WORDS}
        terms |= {f"who:{p.lower()}" for p in person.pids}
        found = sorted(t for t in terms if len(log.postings(t)))
        if found:
            return f"BROKEN: its word index still finds {len(found)} of their names or ids"
        for phrase in person.redactor.phrases[:50]:
            for row_id, _ in log.keyword(content_words(phrase), k=5):
                if _norm(phrase) in _norm(str(log.row(row_id).get("text", ""))):
                    return "BROKEN: a word search still finds their words"
            for row_id, _ in log.nearest(log.embedder(phrase), k=5):
                if _norm(phrase) in _norm(str(log.row(row_id).get("text", ""))):
                    return "BROKEN: a meaning search still finds their words"
        return f"ok: {len(log)} rows; neither word nor meaning search finds them"
    finally:
        log.close()


# ------------------------------------------------------------------ forgetting
def forget_person(who: str, stores: Optional[Stores] = None, *, also: Sequence[str] = (),
                  case_sensitive: Optional[bool] = None, dry_run: bool = False,
                  today: Optional[str] = None, role: str = "guest",
                  clock: Callable[[], float] = time.time, rewrite_limit: int = REWRITE_LIMIT,
                  household_quiet: float = HOUSEHOLD_QUIET,
                  log: Callable[[str], None] = print) -> Report:
    """Forget ``who`` (a name or a pseudonym) everywhere, or with ``dry_run`` count what
    is kept about them and change nothing. Raises ``LifeIsRunning`` (nothing changed)
    while anything writes these stores, ``AlreadyWithdrawn`` for someone forgotten
    before. See the module docstring."""
    stores = stores or Stores()
    date = today or today_utc()
    registry = Registry.at(stores.record)
    try:
        key, entry = registry.find(who)
    except KeyError:
        key, entry = str(who).strip(), None
    if entry is not None and entry.get("withdrawn"):
        raise AlreadyWithdrawn(f"{entry['pseudonym']} withdrew on {entry['withdrawn']} and was "
                               f"forgotten then; there is nothing left to find by name.")
    if entry is None and key.startswith(FORGOTTEN):
        raise AlreadyWithdrawn(f"{key} was forgotten before")
    if not dry_run:
        running = what_is_running(stores, household_quiet)
        if running:
            raise LifeIsRunning("Nothing was changed: " + "; ".join(running)
                                + ". Stop it, then withdraw again.")
    role = entry["role"] if entry is not None else role
    pseudonym = entry["pseudonym"] if entry is not None else registry.next_pseudonym(role)
    person = _Person(key, pseudonym, role, {key, *[a for a in also if a]}, set())
    people = _load_people(stores)
    if people is not None:
        grown = True
        while grown:                          # every record called by any name of theirs
            grown = False
            for record in people:
                if record.pid not in person.pids and any(record.called(n) for n in person.names):
                    person.pids.add(record.pid)
                    before = len(person.names)
                    person.names |= {n for n in [record.name, *record.aliases] if n}
                    grown = True if len(person.names) > before else grown
    person.redactor = Redactor(person.names, _gather(person, stores, people), case_sensitive)
    report = Report(pseudonym, role, dry_run, date)

    if dry_run:
        report.stores["record"], _ = _record(None, stores, person, True)
        report.stores["lifelog"], ids = _lifelog(None, stores, person, True)
        report.stores["moment_vectors"] = _moment_vectors(stores, ids, True)
        report.stores["people_memory"] = _people(people, stores, person, True)
        for name, part in (("diary", _diary), ("transcripts", _transcripts),
                           ("episodic", _episodic), ("entities", _entities),
                           ("household_memories", _household), ("journal", _journal),
                           ("bonds", _bonds)):
            report.stores[name] = part(stores, person, True)
        report.stores["other_files"] = _other_files(stores, person, True, rewrite_limit)
        from .replay import forget as forget_in_replays            # the world snapshots (replay.py)
        report.stores["world_snapshots"] = forget_in_replays(stores.record, person.names, dry_run=True)
        _plain_fields(report)
        return report

    from brain.memory.lifelog import LifeLog

    lifelog_root = stores.memory / "lifelog" if stores.memory is not None else None
    lifelog = (LifeLog(lifelog_root, writable=True)
               if lifelog_root is not None and (lifelog_root / "meta.json").exists() else None)
    if lifelog is not None and not lifelog.writable:
        lifelog.close()
        raise LifeIsRunning(f"Nothing was changed: {lifelog_root} is held by another process.")
    try:
        writer = ResearchRecord(stores.record, clock=clock)
    except RecordLocked as error:
        if lifelog is not None:
            lifelog.close()
        raise LifeIsRunning(f"Nothing was changed: {error}") from error
    log(f"Forgetting {pseudonym}: the record...")
    try:
        try:
            counts, digests = _record(writer, stores, person, False)
            report.stores["record"] = counts
            log("  the lifelog (its indexes are rebuilt)...")
            report.stores["lifelog"], ids = _lifelog(lifelog, stores, person, False)
            report.stores["moment_vectors"] = _moment_vectors(stores, ids, False)
            log("  the people memory, diary, transcripts, episodic and entity stores...")
            report.stores["people_memory"] = _people(people, stores, person, False)
            for name, part in (("diary", _diary), ("transcripts", _transcripts),
                               ("episodic", _episodic), ("entities", _entities),
                               ("household_memories", _household), ("journal", _journal),
                           ("bonds", _bonds)):
                report.stores[name] = part(stores, person, False)
            report.stores["other_files"] = _other_files(stores, person, False, rewrite_limit)
            from .replay import forget as forget_in_replays        # the world snapshots (replay.py)
            report.stores["world_snapshots"] = forget_in_replays(stores.record, person.names, writer,
                                                                 redact=person.redactor.text)
            if entry is not None:
                registry.withdraw(key, date)
            else:
                registry.record_withdrawn(role, date, pseudonym)
            registry.save()
            report.stores["registry"] = {"withdrawn": 1}
            writer.event("forget", {
                "pseudonym": pseudonym, "rows": counts["rows_erased"],
                "fields": counts["fields_erased"], "sessions": counts["sessions"],
                "redacted": digests, "date": date,
                "stores": {name: c for name, c in report.stores.items() if name != "record"}})
        except BaseException as error:
            writer.note(f"forgetting {pseudonym} stopped part-way ({type(error).__name__}); "
                        f"run withdraw again to finish")
            raise
    finally:
        writer.close()
        if lifelog is not None:
            lifelog.close()

    chain = verify(stores.record)
    report.checks["chain"] = ("ok: " if chain.ok else "") + chain.describe()
    report.checks["redactions"] = verify_redactions(stores.record).describe()
    lifelog_check = _check_lifelog(stores, person)
    if lifelog_check:
        report.checks["lifelog"] = lifelog_check
    after = _load_people(stores)
    if after is not None:
        left = [p for p in after if p.pid in person.pids or any(p.called(n) for n in person.names)]
        report.checks["people_memory"] = ("ok: no record of them" if not left
                                          else f"BROKEN: {len(left)} records still name them")
    for path, kind in scan(stores.scanned(), person.redactor):
        report.residue.append(f"{person.redactor.text(str(path))} (their {kind})")
    _plain_fields(report)
    log(f"Done: {pseudonym}.")
    return report


def _plain_fields(report: Report) -> None:
    left = (report.stores.get("record") or {}).get("left_in_plain_fields", 0)
    if left:
        report.kept.append(f"{left} field(s) of record rows written before such fields were "
                           f"sealed (record.MAY_NAME) name them; the chain covers them as they "
                           f"are, so they stay (the scan lists the day files).")
