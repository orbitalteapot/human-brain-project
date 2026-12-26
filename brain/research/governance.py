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
  stores** (``*.episodes``: every episode that names or quotes them, vector and all, in the
  ring and in what it let go of to its archive),
  **the entity store** (``*.entities``: the named face views), **the household's
  memories** (``world/.people``), **the journal** its nights learn from, and any other
  text, JSON or small torch file beside the checkpoint or in the record's folder.
* **what it saw while they were there** (the day's frames it keeps for good,
  ``brain/embodiment/day_frames.py``): the stretches lived during their visits (from the
  lifelog's rows that are theirs, to them or with them, before it forgets them) are taken
  out of the archive, the rest encoded again.
* **its bond with them** (``memory/people/bonds.json``, ``brain/selfhood/bonds.py``):
  how warm it felt toward them, how far it trusted them, all of it, removed.
* **the registry**: ``withdrawn`` set, the entry re-keyed ``[forgotten] R01``, and a
  salted digest of their name kept apart from it (``withdrawn_names``), so a session or a
  join that names them later is refused (``participants.py``).

Then it checks: the chain and every redacted copy verify, the lifelog's indexes find
nothing of them, and no file under the record, the checkpoint folder (memory included),
the household's memories or the journal still holds their name or a distinctive phrase
of theirs (a scan of the bytes). The ``Report`` gives every number per store, and says
what cannot be forgotten (``KEPT``). It never contains their name.

**Two passes, one plan.** Forgetting is done in two passes, each by the account that owns
what it changes, sharing one ``Plan`` (who: their names and aliases, their ids in the
people memory, their pseudonym; and their words, gathered from both sides). The plan
holds their name and words, so it is never written to a file: it travels over the
writer's socket and on the life pass's standard input.

* **the life pass** (``life_pass``): the life's own stores (every store above but the
  record and the registry), their checks and their scan. It never touches the record's
  folder. It leaves a receipt without names (``<checkpoint folder>/forgetting/R01.json``:
  how many runs, the counts summed, whether it finished).
* **the record pass** (``record_pass``): the rows, their redacted copies, the session
  files, the world snapshots (``brain/research/replay.py``, when present), the other
  files in the record's folder, the ``forget`` row (with the life pass's counts) and then
  the registry (and the person's join token); the chain, the redactions, the scan of the
  record's folder.

The life pass runs first, so that the registry, which alone still knows their name,
changes last: a withdrawal that stops anywhere is finished by running it again (each
pass finds done what is done; the record's ``forget`` row commits to every redacted copy
no earlier ``forget`` row committed to). A rerun gathers their words again from what is
left; a phrase that only a finished pass's stores held is no longer looked for in the
other's.

Where they run (``withdraw``):

* **One account** (a single-user setup: no writer socket): ``forget_person`` runs both
  passes in one process, holding the record's and the lifelog's locks from the start.
* **Two accounts** (``deploy/accounts.sh``: the record written by ``hbp-record``'s writer
  process, the life as ``hbp-life``): ``withdraw_split``, run by the owner, asks the
  writer (``recorder.py``, the owner-only ``forget`` operation) to plan and later to do
  the record pass inside its own process, under the record's lock; between the two it
  runs the life pass as ``hbp-life`` (``python -m brain.research.governance life ...``,
  through ``deploy/as_life.py``: inside the life's service's sandbox, since it loads what the
  life wrote) while the life is stopped. From the plan to the end of
  the record pass the writer refuses new rows that name the person.

**Pickles are loaded only by the account that wrote them.** The Mind's state, the
episodic and the entity stores are torch pickles the living process wrote, and loading
one runs what its code put there. ``_loadable`` refuses to unpickle a file the current
account does not own: the life pass, as ``hbp-life``, loads the life's files; neither
the owner, nor the writer, nor root ever does (the writer cannot even see them). Every
other file is read as text, JSON, bytes, or with ``torch.load(weights_only=True)``.

No external services: the standard library, numpy and torch, and files (and, between two
accounts, the writer's Unix socket).
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import time
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

from world.join_tokens import fold_name

from .names import NameFinder
from .participants import Registry, forget_join_tokens, today_utc
from .record import (DEFAULT_ROOT, FORGOTTEN, WHO, RecordLocked, ResearchRecord, day_files, erase, file_mode,
                     personal_keys, row_hash, rows, verify)
from .verified import walk as walk_routinely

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
#: The life pass's receipts, beside the checkpoint: ``forgetting/<pseudonym>.json`` (counts,
#: runs, whether it finished; never a name).
RECEIPTS = "forgetting"
#: The life's account, between two accounts (``deploy/accounts.sh``).
LIFE_ACCOUNT = "hbp-life"
#: Where the life's forks are when nothing else says (``brain/research/fork.py``).
EXPERIMENTS_ENV = "HBP_EXPERIMENTS"
TEXT_SUFFIXES = (".json", ".jsonl", ".md", ".txt", ".csv", ".tsv", ".log", ".toml")
#: A piece of a file at most this long is also read as text for every spelling of their
#: name (``Redactor.found_in``); a longer one, for the spellings its bytes are looked for in.
TEXT_SCAN_BYTES = 16 << 20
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


class ForeignFile(PermissionError):
    """A pickle the current account does not own: it is loaded only by its own account."""


class LifePassFailed(RuntimeError):
    """The life pass could not be run, or did not answer as it should."""


def _loadable(path: PathLike) -> Path:
    """``path``, if the current account may unpickle it: only a file it owns. The life's
    stores are written by the living process — by code the being may have changed — and
    loading a torch pickle runs what that code put in it; so a more privileged account
    (root, the owner, the record's writer) never loads one: the life pass does, as the
    life's own account. Raises ``ForeignFile``."""
    path = Path(path)
    uid = os.geteuid() if hasattr(os, "geteuid") else None
    if uid is not None:
        owner = os.lstat(path).st_uid
        if owner != uid:
            raise ForeignFile(f"{path.name} belongs to uid {owner}, and is unpickled only by its own "
                              f"account (this is uid {uid}): run the life's pass as that account")
    return path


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
        # Every spelling of a name is theirs (world.join_tokens.fold_name, names.NameFinder).
        self.folded = {fold_name(n) for n in self.names}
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

        self._finder = NameFinder(self.names, keep_case=sensitive)
        # Their names in bytes, for scanning files: each spelling a file is likely to hold
        # (as given, in either case, folded, composed and decomposed), as UTF-8 and as JSON
        # escapes it; a file small enough is also read as text with the finder.
        byte_names = []
        for name in self.names:
            spellings = {name} if sensitive(name) else {name, name.lower(), name.upper(), name.casefold(),
                                                        fold_name(name)}
            spellings |= {unicodedata.normalize(form, s) for s in set(spellings) for form in ("NFC", "NFD")}
            for form in {f for s in spellings for f in (s, json.dumps(s)[1:-1])}:
                body = rb"\s+".join(re.escape(w.encode("utf-8")) for w in form.split())
                byte_names.append(body if sensitive(name) else b"(?i:" + body + b")")
        self._byte_names = (re.compile(rb"(?<![A-Za-z0-9])(?:" + b"|".join(byte_names) + rb")(?![A-Za-z0-9])")
                            if byte_names else None)
        self.widest = max([len(n.encode()) for n in self.names] + [4096])

    # -------------------------------------------------------------- text
    def is_name(self, value: Any) -> bool:
        """Whether ``value`` is one of their names in some spelling of it (case, folded
        letters, accents and whitespace aside), not merely holds one."""
        return isinstance(value, str) and fold_name(value) in self.folded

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
        """``text`` with every stretch of words that lies inside a run of theirs replaced by
        one ``[forgotten]``; the text between the words (spaces, punctuation) is kept."""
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
        if self._finder:
            out = self._finder.sub(out, lambda _name: FORGOTTEN)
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
        """Whether redacting ``value`` would change it: it holds their name, a run of their
        words, or a quote of them."""
        return self.deep(value) != value

    # -------------------------------------------------------------- bytes
    def found_in(self, data: bytes) -> Optional[str]:
        """``"name"`` or ``"words"`` if ``data`` holds their name or a run of their
        words (in text, JSON, a pickle's strings)."""
        if self._byte_names is not None and self._byte_names.search(data):
            return "name"
        if self._finder and len(data) <= TEXT_SCAN_BYTES and self._finder.holds(data.decode("utf-8", errors="ignore")):
            return "name"                     # a spelling the byte forms do not hold
        if self._runs:
            text = data.decode("utf-8", errors="ignore")
            if "\\u" in text:
                text = _JSON_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), text)
            if any(self._covered(tokens(text))):
                return "words"
        # A pickle (torch's data.pkl, a pickled file) holds a string as its bytes followed by
        # an opcode, often a letter ("Anna" then "r", a memo): read its strings apart, one a line.
        strings = _pickle_strings(data)
        if strings is not None:
            return self.found_in(strings)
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


def _pickle_strings(data: bytes) -> Optional[bytes]:
    """The strings and byte strings a pickle holds, one a line, read from its opcodes alone
    (``pickletools``: nothing is unpickled, no code runs); None when ``data`` does not begin
    as a pickle (protocol 2 or later). A pickle cut short gives the strings before the cut."""
    if not data.startswith(b"\x80"):
        return None
    import pickletools

    out: List[bytes] = []
    try:
        for _, arg, _ in pickletools.genops(data):
            if isinstance(arg, str):
                out.append(arg.encode("utf-8", "surrogatepass"))
            elif isinstance(arg, (bytes, bytearray)):
                out.append(bytes(arg))
    except Exception:  # noqa: BLE001 — a cut or damaged pickle: what was read so far
        pass
    return b"\n".join(out) if out else None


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
    """The SHA-256 of a redacted copy in canonical JSON (sorted keys, no spaces): what a
    ``forget`` row commits to, and ``verify_redactions`` checks."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


@dataclass
class RedactionVerdict:
    """What ``verify_redactions`` found: whether every redacted copy matches what its forget
    row committed to, how many copies there are, the first problem, and how the rows were
    read."""

    ok: bool
    copies: int
    problem: str = ""
    how: str = ""                      # how the rows were read (``verified.read_indexed``)

    def describe(self) -> str:
        """The verdict in one line."""
        return (f"ok: {self.copies} rows with redacted copies, each as its forget row committed"
                + (f" ({self.how})" if self.how else "") if self.ok else f"BROKEN: {self.problem}")


def verify_redactions(root: PathLike = DEFAULT_ROOT, walked=None) -> RedactionVerdict:
    """Every redacted copy in the record matches the digest the latest ``forget`` row
    naming its row committed to, and every committed copy is there.

    Only the forget rows and the rows holding a redacted copy are read, the routine way
    (``verified.read_indexed``): in each closed day the anchored verified prefix vouches for,
    where its entry says they are; elsewhere, as a routine check walks them. A redacted copy
    changed, added or removed in a closed day changes the day's digest, so that day is read
    row by row again; when the chain does not verify, every row is read, as before.
    ``walked``: a routine check of ``root`` already made (``verified.walk``), to read by."""
    from .verified import read_indexed

    found = read_indexed(root, walked)
    committed: Dict[int, str] = {}
    present: Dict[int, str] = {}
    for row in found.rows:
        if row.get("kind") == "forget":
            for seq, digest in ((row.get("data") or {}).get("redacted") or {}).items():
                committed[int(seq)] = digest
        if "redacted" in row:
            present[int(row["seq"])] = redaction_digest(row["redacted"])
    for seq, digest in present.items():
        if seq not in committed:
            return RedactionVerdict(False, len(present), f"row {seq} has a redacted copy no forget row made",
                                    found.how)
        if committed[seq] != digest:
            return RedactionVerdict(False, len(present), f"row {seq}'s redacted copy was changed", found.how)
    missing = sorted(set(committed) - set(present))
    if missing:
        return RedactionVerdict(False, len(present), f"row {missing[0]}'s redacted copy is gone", found.how)
    return RedactionVerdict(True, len(present), how=found.how)


# ------------------------------------------------------------------ where things are
@dataclass
class Stores:
    """Where a life keeps what it keeps. ``checkpoint``'s folder holds the mind states,
    episodic and entity stores, diary, and ``memory/`` (lifelog, people, moment vectors).
    ``experiments``: the folder of its forks (``brain/research/fork.py``), each a full copy
    of all that, with a record of its own; None for none."""

    record: Optional[Path] = DEFAULT_ROOT
    checkpoint: Optional[Path] = Path("checkpoints/brain.pt")
    household: Optional[Path] = Path("world/.people")
    journal: Optional[Path] = Path("corpora/text/learned/journal.txt")
    sweep: Sequence[Path] = ()
    experiments: Optional[Path] = None

    def __post_init__(self):
        self.record = Path(self.record) if self.record is not None else None
        self.checkpoint = Path(self.checkpoint) if self.checkpoint else None
        self.household = Path(self.household) if self.household else None
        self.journal = Path(self.journal) if self.journal else None
        self.sweep = tuple(Path(p) for p in self.sweep)
        self.experiments = Path(self.experiments) if self.experiments else None

    @property
    def folder(self) -> Optional[Path]:
        """The checkpoint's folder, which holds the life's stores (``None`` without a
        checkpoint)."""
        return self.checkpoint.parent if self.checkpoint is not None else None

    @property
    def memory(self) -> Optional[Path]:
        """The life's ``memory/`` folder beside the checkpoint (``None`` without a
        checkpoint)."""
        return self.folder / "memory" if self.folder is not None else None

    def life(self) -> "Stores":
        """The same stores without the record: what the life pass may touch."""
        return Stores(record=None, checkpoint=self.checkpoint, household=self.household,
                      journal=self.journal, sweep=self.sweep, experiments=self.experiments)

    def scanned_life(self) -> List[Path]:
        """What the life pass's scan reads: the checkpoint folder (memory included), the
        household's memories, the journal, every ``sweep`` folder and the forks."""
        out = [self.folder, self.household, self.journal, *self.sweep, self.experiments]
        return [p for p in out if p is not None and p.exists()]

    def scanned(self) -> List[Path]:
        """Every folder (and file) the end-of-forgetting scan reads."""
        out = [self.record] if self.record is not None and self.record.exists() else []
        return out + self.scanned_life()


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
    """What is writing these stores now, in words; empty when everything is stopped. With
    no record in ``stores`` (the life pass's), the record's lock is not looked at: between
    two accounts the record's writer holds it, as it should."""
    reasons = []
    if stores.record is not None and _held(stores.record / ".writer"):
        reasons.append(f"a life is writing the research record ({stores.record}/.writer is locked)")
    if stores.memory is not None and _held(stores.memory / "lifelog" / ".writer"):
        reasons.append(f"a life or talk.py holds its memory ({stores.memory / 'lifelog'}/.writer "
                       f"is locked)")
    if stores.folder is not None and stores.folder.is_dir():
        from brain.runlock import active

        lock = active(stores.folder)
        if lock is not None and lock.pid != os.getpid():
            reasons.append(f"a {lock.stage or 'training'} run (pid {lock.pid}) is using {stores.folder}")
    for experiment in experiments_in(stores.experiments):
        if _held(experiment / "research" / ".writer"):
            reasons.append(f"a protocol is running on the fork {experiment.name} (its record is being written)")
        for home, copy in fork_copies(experiment):
            if copy.memory is not None and _held(copy.memory / "lifelog" / ".writer"):
                reasons.append(f"a fork of the life is living in {home}")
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
    """The person being forgotten, as the passes use them: the registry's key, pseudonym and
    role, every name they were known by, their ids in the people memory, and the redactor
    built for their names and words."""

    key: str
    pseudonym: str
    role: str
    names: Set[str]
    pids: Set[str]
    redactor: Optional[Redactor] = None

    def is_name(self, value: Any) -> bool:
        """Whether ``value`` is one of their names in some spelling of it (case, folded
        letters, accents and whitespace aside: ``world.join_tokens.fold_name``)."""
        return isinstance(value, str) and fold_name(value) in {fold_name(n) for n in self.names}


def _strings(value: Any, what: str, limit: int = 1_000_000) -> List[str]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
        raise ValueError(f'"{what}" must be a list of text')
    if len(value) > limit:
        raise ValueError(f'"{what}" has more than {limit} items')
    return list(value)


@dataclass
class Plan:
    """Who is forgotten, shared by both passes: the registry's key for them (their name,
    or the name given for someone never registered), their pseudonym and role, every
    name and alias they were known by, their ids in the people memory, and what they
    said. It holds their name and their words: it is never written to a file (it goes to
    the record's writer over its socket and to the life pass on its standard input)."""

    key: str
    pseudonym: str
    role: str
    registered: bool
    date: str
    names: List[str] = field(default_factory=list)
    pids: List[str] = field(default_factory=list)
    said: List[str] = field(default_factory=list)
    case_sensitive: Optional[bool] = None

    def add(self, names: Iterable[str] = (), pids: Iterable[str] = (), said: Iterable[str] = ()) -> "Plan":
        """Add names, ids and words not already in the plan (first seen first, empty ones
        skipped); the plan itself, so calls can be chained."""
        for target, values in ((self.names, names), (self.pids, pids), (self.said, said)):
            known = set(target)
            for value in values:
                if isinstance(value, str) and value and value not in known:
                    target.append(value)
                    known.add(value)
        return self

    def person(self, words: bool = True) -> _Person:
        """The person to forget, with a redactor for their names (and, with ``words``,
        their words)."""
        person = _Person(self.key, self.pseudonym, self.role, set(self.names), set(self.pids))
        person.redactor = Redactor(self.names, self.said if words else (), self.case_sensitive)
        return person

    def as_dict(self) -> Dict[str, Any]:
        """The plan as a JSON object, as it travels to the writer and the life pass (never
        to a file)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> "Plan":
        """The plan in ``data``, checked: key, pseudonym, role and date given as text, the
        pseudonym a pseudonym, at most 1000 names and ids; the key is always among the
        names. ``ValueError`` otherwise."""
        if not isinstance(data, dict):
            raise ValueError("a plan is an object")
        for key in ("key", "pseudonym", "role", "date"):
            if not isinstance(data.get(key), str) or not data[key].strip():
                raise ValueError(f'a plan needs "{key}" (text)')
        if not _PSEUDONYM.fullmatch(data["pseudonym"]):
            raise ValueError(f'"pseudonym" {data["pseudonym"]!r} is not a pseudonym (R01)')
        sensitive = data.get("case_sensitive")
        if sensitive is not None and not isinstance(sensitive, bool):
            raise ValueError('"case_sensitive" must be true, false or null')
        plan = cls(data["key"], data["pseudonym"], data["role"], bool(data.get("registered")), data["date"],
                   case_sensitive=sensitive)
        plan.add(_strings(data.get("names"), "names", 1000), _strings(data.get("pids"), "pids", 1000),
                 _strings(data.get("said"), "said"))
        plan.add([plan.key])
        return plan


#: How a pass ended, in its ``status``.
DONE, PARTLY, NOT_RUN, COUNTED = "done", "stopped part-way", "not run", "counted"


@dataclass
class PassResult:
    """What one pass did (or, dry, would do): counts per store, its checks, what its scan
    still found, and how it ended (``status``: ``done``, ``stopped part-way`` with
    ``stopped`` saying where and why, ``not run``, or ``counted`` for a dry run). Never
    their name. ``account``: the uid it ran as. ``earlier``: for the life pass, its
    receipt from runs before this one, if any."""

    name: str
    status: str = NOT_RUN
    stores: Dict[str, Dict[str, int]] = field(default_factory=dict)
    checks: Dict[str, str] = field(default_factory=dict)
    residue: List[str] = field(default_factory=list)
    stopped: str = ""
    account: Optional[int] = None
    earlier: Optional[Dict[str, Any]] = None
    totals: Dict[str, Dict[str, int]] = field(default_factory=dict)
    elsewhere: List[str] = field(default_factory=list)

    @property
    def done(self) -> bool:
        """Whether the pass ran to its end."""
        return self.status == DONE

    def as_dict(self) -> Dict[str, Any]:
        """The result as a JSON object (it travels between the passes' processes)."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> "PassResult":
        """The result in ``data`` (fields it does not know are dropped); ``ValueError`` if
        it has no name."""
        if not isinstance(data, dict) or not isinstance(data.get("name"), str):
            raise ValueError("a pass's result is an object with a name")
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


def _merge_counts(into: Dict[str, Dict[str, int]], more: Dict[str, Dict[str, int]]) -> Dict[str, Dict[str, int]]:
    """Counts per store added together (a store both passes count, such as other files)."""
    for store, counts in more.items():
        mine = into.setdefault(store, {})
        for key, value in (counts or {}).items():
            mine[key] = mine.get(key, 0) + value if isinstance(value, (int, float)) else value
    return into


@dataclass
class Report:
    """What forgetting did (or, dry, would do), per store, as numbers; what it cannot
    do; what it checked; and any file that still holds them. Never their name.
    ``passes``: how each pass ended (``life``, ``record``); ``stopped``: where and why one
    stopped part-way, in words."""

    pseudonym: str
    role: str
    dry_run: bool
    date: str
    stores: Dict[str, Dict[str, int]] = field(default_factory=dict)
    kept: List[str] = field(default_factory=lambda: list(KEPT))
    residue: List[str] = field(default_factory=list)
    checks: Dict[str, str] = field(default_factory=dict)
    passes: Dict[str, str] = field(default_factory=dict)
    stopped: Dict[str, str] = field(default_factory=dict)
    #: The record's folder, as its writer named it (a path, never a name).
    record_root: str = ""
    #: What holds them on another machine and was not reached from here, with what to run there.
    elsewhere: List[str] = field(default_factory=list)

    @property
    def finished(self) -> bool:
        """Both passes ran to their end (whatever their checks found)."""
        return not self.dry_run and all(status == DONE for status in self.passes.values())

    @property
    def complete(self) -> bool:
        """Both passes finished, nothing still holds them, and every check is ok: the
        withdrawal is done."""
        return (self.finished and not self.residue
                and all(v.startswith("ok") for v in self.checks.values()))

    def as_dict(self) -> Dict[str, Any]:
        """The report as a JSON object."""
        return asdict(self)

    def describe(self) -> str:
        """The report in words for the owner: per store what was done, how each pass ended,
        the checks, what still holds them, what is kept, and what must be run elsewhere.
        Never their name."""
        if self.dry_run:
            head = f"What is kept about {self.pseudonym} ({self.role}) — nothing was changed:"
        elif self.finished:
            head = f"{self.pseudonym} ({self.role}) was forgotten on {self.date}:"
        else:
            head = f"{self.pseudonym} ({self.role}) is only PARTLY forgotten ({self.date}):"
        lines = [head]
        for store, counts in self.stores.items():
            shown = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in counts.items()) or "nothing"
            lines.append(f"  {store}: {shown}")
        if self.passes and not self.dry_run:
            lines.append("Passes:")
            for name, status in self.passes.items():
                where = PASS_NAMES.get(name, name)
                why = f" ({self.stopped[name]})" if self.stopped.get(name) else ""
                lines.append(f"  {where}: {status}{why}")
        if self.checks:
            lines.append("Checks:")
            lines += [f"  {name}: {verdict}" for name, verdict in self.checks.items()]
        if not self.dry_run:
            if self.residue:
                lines.append("Still found (not removed):")
                lines += [f"  {item}" for item in self.residue]
            elif self.finished:
                lines.append("No file it reached (the record, the life's checkpoint folder and memory, "
                             "its forks, its journal, and the household's memories if they are here) "
                             "holds their name or their words.")
            if not self.finished:
                lines.append(f"Run withdraw {self.pseudonym} again to finish: each pass finds done what "
                             f"is done and does the rest; the registry, which alone still knows their "
                             f"name, changes last.")
        if self.elsewhere:
            lines.append("Not reached from here:")
            lines += [f"  - {item}" for item in self.elsewhere]
        lines.append("What forgetting cannot reach:")
        lines += [f"  - {item}" for item in self.kept]
        return "\n".join(lines)


PASS_NAMES = {"life": "the life's stores (the life pass)", "record": "the record (the record pass)"}


def combine(plan: Plan, life: PassResult, record: PassResult, dry_run: bool) -> Report:
    """One report from the two passes: the record's numbers first, then the life's
    stores, other files counted by both added together, the registry last."""
    report = Report(plan.pseudonym, plan.role, dry_run, plan.date)
    stores: Dict[str, Dict[str, int]] = {}
    if "record" in record.stores:
        stores["record"] = dict(record.stores["record"])
    for name, counts in life.stores.items():
        stores[name] = dict(counts)
    for name, counts in record.stores.items():
        if name not in ("record", "registry"):
            _merge_counts(stores, {name: counts})
    if "registry" in record.stores:
        stores["registry"] = dict(record.stores["registry"])
    report.stores = stores
    report.checks = {**record.checks, **life.checks}
    report.residue = list(life.residue) + list(record.residue)
    report.elsewhere = list(life.elsewhere) + list(record.elsewhere)
    if not dry_run:
        report.passes = {"life": life.status, "record": record.status}
        report.stopped = {name: result.stopped for name, result in (("life", life), ("record", record))
                          if result.stopped}
    _plain_fields(report)
    return report


# ------------------------------------------------------------------ gathering
def _load_people(stores: Stores):
    from brain.memory.people import PeopleMemory

    root = stores.memory / "people" if stores.memory is not None else None
    if root is None or not (root / "people.json").exists():
        return None
    return PeopleMemory.load(root)


def _mind_states(stores: Stores) -> List[Path]:
    """Its mind states: ``*.state``, and the copy a night makes without the turns of sessions
    that asked not to be learned from (``*.state.learnable``, ``live_in_world._night_begins``),
    which holds everyone else's turns as the state does."""
    if not (stores.folder and stores.folder.is_dir()):
        return []
    return sorted(set(stores.folder.glob("*.state")) | set(stores.folder.glob("*.state.learnable")))


def resolve(who: str, root: PathLike, *, also: Sequence[str] = (), role: str = "guest",
            today: Optional[str] = None, case_sensitive: Optional[bool] = None) -> Plan:
    """The plan's start, from the registry in the record's folder: their key, pseudonym
    and role (a new pseudonym of ``role`` for someone never registered), and every name
    the registry knows them by (their key, the nicknames their entry lists in ``aliases``,
    which exports replace as theirs) with ``also``. Raises ``AlreadyWithdrawn`` for
    someone forgotten before."""
    registry = Registry.at(root)
    try:
        key, entry = registry.find(who)
    except KeyError:
        key, entry = str(who).strip(), None
    if entry is not None and entry.get("withdrawn"):
        raise AlreadyWithdrawn(f"{entry['pseudonym']} withdrew on {entry['withdrawn']} and was "
                               f"forgotten then; there is nothing left to find by name.")
    if entry is None and key.startswith(FORGOTTEN):
        raise AlreadyWithdrawn(f"{key} was forgotten before")
    if not key:
        raise ValueError("whom to forget: a name or a pseudonym")
    role = entry["role"] if entry is not None else role
    pseudonym = entry["pseudonym"] if entry is not None else registry.next_pseudonym(role)
    plan = Plan(key, pseudonym, role, entry is not None, today or today_utc(), case_sensitive=case_sensitive)
    nicknames = [str(a).strip() for a in (entry or {}).get("aliases") or [] if str(a).strip()]
    return plan.add([key, *nicknames, *[a for a in also if a]])


def expand(plan: Plan, people) -> Plan:
    """Every record in the people memory called by any name of theirs, and every name and
    alias those records have (repeated until nothing new is found)."""
    if people is None:
        return plan
    person = plan.person(words=False)
    grown = True
    while grown:
        grown = False
        for record in people:
            if record.pid not in person.pids and any(record.called(n) for n in person.names):
                person.pids.add(record.pid)
                person.names |= {n for n in [record.name, *record.aliases] if n}
                grown = True
    return plan.add(sorted(person.names), sorted(person.pids))


def gather_record(plan: Plan, root: PathLike) -> List[str]:
    """What they said, verbatim, in the record: the rows they spoke or acted in."""
    person = plan.person(words=False)
    said: List[str] = []
    if (Path(root) / "days").is_dir():
        for row in rows(root):
            data = row.get("data") or {}
            if person.is_name(row.get("who")) or person.is_name(data.get("speaker")):
                for key in ("text", "reply", "heard", "note"):
                    if isinstance(data.get(key), str):
                        said.append(data[key])
    return [s for s in said if s and s != FORGOTTEN]


def gather_life(plan: Plan, stores: Stores, people) -> List[str]:
    """What they said, verbatim, in the life's stores that keep it by speaker: the
    lifelog, what they told it about themselves, the Mind's transcripts, the household's
    memories. Loads the Mind's states: the life's own account only (``_loadable``)."""
    person = plan.person(words=False)
    said: List[str] = []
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
            said += [t.text for t in MindState.load(_loadable(path)).transcript if person.is_name(t.speaker)]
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
    through a symbolic link (what governance rewrites holds people's words) — or, in a
    record's folder shared with its readers' group (``record.shared_with_group``), 0640
    like every file its writer makes there."""
    return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0), file_mode(os.path.dirname(path) or "."))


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


def _record(writer: Optional[ResearchRecord], root: Path, person: _Person,
            dry_run: bool) -> Tuple[Dict[str, int], Dict[str, str]]:
    """Forget the person in one record: every row they wrote or that names or quotes them
    (through ``writer``'s ``rewrite_rows``, which keeps the chain; read only, with
    ``dry_run`` or no writer), and its session files. Returns the counts and the digest of
    every redacted copy made, for the ``forget`` row to commit to."""
    counts = {"rows_erased": 0, "fields_erased": 0, "fields_with_redacted_copy": 0, "sessions": 0,
              "left_in_plain_fields": 0}
    digests: Dict[str, str] = {}
    root = Path(root)
    if not (root / "days").is_dir():
        return counts, digests

    def change(row: Dict[str, Any]) -> bool:
        changed = _forget_row(row, person, counts)
        if changed and row.get("redacted"):
            digests[str(row["seq"])] = redaction_digest(row["redacted"])
        return changed

    if dry_run or writer is None:
        for row in rows(root):
            change(row)
    else:
        writer.rewrite_rows(change)
    _sessions(root, person, dry_run, counts)
    return counts, digests


def _sessions(root: Path, person: _Person, dry_run: bool, counts: Dict[str, int]) -> None:
    """A record's session files: their name in ``participants`` becomes ``[forgotten]``
    with their pseudonym; title, notes, meta, end reason and protocol are redacted."""
    for path in sorted((Path(root) / "sessions").glob("*.json")):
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


# ------------------------------------------------------------------ forks' records, deposited
def deposited_records(root: PathLike) -> List[Path]:
    """The forks' records the record's writer keeps (``fork.deposit``):
    ``<record>/experiments/<id>/research``."""
    folder = Path(root) / "experiments"
    if not folder.is_dir():
        return []
    return sorted(p / "research" for p in folder.iterdir()
                  if p.is_dir() and not p.name.startswith(".") and (p / "research" / "days").is_dir())


def _erased_only(row: Dict[str, Any], person: _Person, counts: Dict[str, int]) -> bool:
    """``_forget_row`` without a new redacted copy: in a fork's record kept on the research
    side no ``forget`` row is written (below), so a new copy would have none to commit to."""
    before = set(row.get("redacted") or {})
    changed = _forget_row(row, person, counts)
    copies = row.get("redacted")
    if changed and copies:
        for key in [k for k in copies if k not in before]:
            del copies[key]
        if not copies:
            row.pop("redacted", None)
    return changed


def _deposited(root: Path, person: _Person, dry_run: bool) -> Dict[str, int]:
    """Every fork's record kept on the research side (``deposited_records``), forgotten
    in place by the record pass: rows they acted in erased, others' fields that name or
    quote them erased (no new redacted copy), session files redacted. No row is added, so
    every hash, and the head, stay as they were: the chain verifies, and the life's side
    of the same record (forgotten by the life pass, with its own ``forget`` row and
    redacted copies) still continues it, so sending it again (``fork deposit``) replaces
    this copy with that one. Until then this copy holds nothing of them."""
    counts = {"experiments": 0, "rows_erased": 0, "fields_erased": 0, "sessions": 0}
    for research in deposited_records(root):
        mine = {"rows_erased": 0, "fields_erased": 0, "fields_with_redacted_copy": 0, "sessions": 0,
                "left_in_plain_fields": 0}
        for path in day_files(research):
            lines, touched = [], 0
            with path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line) if line.endswith("\n") else None
                    if row is not None and _erased_only(row, person, mine):
                        if row_hash(row) != row.get("hash"):
                            raise ValueError(f"forgetting in {research} would change row {row.get('seq')}'s "
                                             f"hash: refused")
                        line = json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                        touched += 1
                    lines.append(line)
            if touched and not dry_run:
                _write_text(path, "".join(lines))
        _sessions(research, person, dry_run, mine)
        if mine["rows_erased"] or mine["fields_erased"] or mine["sessions"]:
            counts["experiments"] += 1
            for key in ("rows_erased", "fields_erased", "sessions"):
                counts[key] += mine[key]
    return counts


# ------------------------------------------------------------------ the lifelog
_KEEP = ("t", "k", "place", "ch", "gone")


def _lifelog_change(row: Dict[str, Any], person: _Person) -> Optional[Dict[str, Any]]:
    """One lifelog row as it is after forgetting, or ``None`` when it does not change. Their
    own rows keep only their kind, time, place and numbers (every word becomes
    ``[forgotten]``); anyone else's lose their id where it says whom a row was to or with,
    and their name and words in every text field."""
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
    """Forget the person in the lifelog through ``writer`` (an open lifelog: its vectors and
    indexes are derived again), or only count with ``dry_run`` or no writer. Returns the
    counts and the ids of the rows that changed, whose moment vectors go next."""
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
    """Remove the moment vectors of the lifelog rows ``ids`` from every day's store (counted
    with ``dry_run``)."""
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
    """Forget the person in the people memory (``people``, loaded): their records with every
    voice, look and face view, voice print, voice clip and face crop (``memory/clips.py``) and
    fact, then others' relationships and facts that name or quote them, and aliases that are
    their names. Counts; saved unless ``dry_run``."""
    from ..memory.clips import Clips

    counts = {"people": 0, "voice_views": 0, "look_views": 0, "face_views": 0, "voice_prints": 0,
              "voice_clips": 0, "face_crops": 0,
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
        if people.root is not None:
            clips = Clips(people.root)
            counts["voice_clips"] += len(clips.voices(pid))
            counts["face_crops"] += len(clips.faces(pid))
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
    """Redact the diary (``*.diary.jsonl``) entry by entry and write its readable copy
    again; counts."""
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
                diary.write_readable(str(path)[:-len(".diary.jsonl")])
    return counts


def _transcripts(stores: Stores, person: _Person, dry_run: bool) -> Dict[str, int]:
    """Forget the person in every Mind state's transcript: their turns removed, their name
    and words taken out of the rest and of the segmenter's and curiosity's carried state.
    The state is unpickled, so only the account that wrote it may (``_loadable``). Counts."""
    counts = {"turns_removed": 0, "turns_redacted": 0, "files": 0}
    paths = _mind_states(stores)
    if not paths:
        return counts
    from brain.memory.state import MindState

    for path in paths:
        state = MindState.load(_loadable(path))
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
    """Remove every episode that names or quotes them, vector and all, from each episodic
    store beside the checkpoint (an unpickled file, ``_loadable``) and from the episodes it let
    go of to its archive; counts."""
    counts = {"episodes_removed": 0, "files": 0}
    paths = sorted(stores.folder.glob("*.episodes")) if stores.folder and stores.folder.is_dir() else []
    if not paths:
        return counts
    from brain.memory.episodic import EpisodicStore

    def drop(episode) -> bool:
        return any(person.redactor.mentions(v) or person.is_name(v)
                   for v in (episode.text, episode.source, episode.metadata))

    for path in paths:
        store = EpisodicStore.load(_loadable(path))
        # The ring, and the episodes it let go of to its archive (``<store>.archive/``).
        removed = store.forget(drop, dry_run=dry_run)
        if removed and not dry_run:
            store.save(path)
        if removed:
            counts["episodes_removed"] += removed
            counts["files"] += 1
    return counts


def _entities(stores: Stores, person: _Person, dry_run: bool) -> Dict[str, int]:
    """Forget the face views named as them in each entity store, and redact their name and
    words in every entity's contexts (an unpickled file, ``_loadable``); counts."""
    counts = {"named_views_forgotten": 0, "contexts_redacted": 0}
    paths = sorted(stores.folder.glob("*.entities")) if stores.folder and stores.folder.is_dir() else []
    if not paths:
        return counts
    from brain.memory.entities import EntityStore

    for path in paths:
        store = EntityStore.load(_loadable(path))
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
    """Forget the person in the household's memories (``world/.people``): a household
    member's own file is deleted; in the others, lines they said are removed, the rest of
    the talk and the notes, events and sightings redacted, and their entry among the people
    dropped. A rewritten file keeps its time (see the comment below). Counts."""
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
                saved = path.stat()
                _write_json(path, new, indent=1, ensure_ascii=True)
                # Its time stays as the household last saved it: what_is_running reads a
                # recent time as the household's host still running, and a rerun of this
                # withdrawal must not mistake its own change for that.
                os.utime(path, ns=(saved.st_atime_ns, saved.st_mtime_ns))
    return counts


def _journal(stores: Stores, person: _Person, dry_run: bool) -> Dict[str, int]:
    """Redact the journal its nights learn from. The consolidated part and the rest are
    redacted apart, so the night's marker of how far it has learned can be moved to where
    the consolidated part now ends. Counts the passages that changed."""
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


def _record_handled(root: Path) -> Tuple[List[Path], List[Path]]:
    """(folders, files) of the record's folder the record pass handles itself (or that
    hold no words: the join tokens): the sweep of other files leaves them alone."""
    from .participants import JOIN_FOLDER

    root = Path(root)
    # The forks' records the writer keeps (fork.deposit) are each a chain of its own, which
    # a text sweep would break: _deposited forgets them; their other files are swept. A
    # deposit still being sent (.incoming) is the writer's to finish or drop.
    deposited = deposited_records(root)
    return ([root / "days", root / "sessions", root / JOIN_FOLDER, root / "experiments" / ".incoming",
             *[r / "days" for r in deposited], *[r / "sessions" for r in deposited]],
            [root / "participants.json", root / "head.json", root / "verified.jsonl",   # digests, no words
             *[r / "head.json" for r in deposited]])


def _life_handled(stores: Stores) -> Tuple[List[Path], List[Path]]:
    """(folders, files) of the life's stores the life pass handles itself: the sweep of
    other files leaves them alone."""
    folders: List[Path] = []
    files: List[Path] = []
    if stores.memory is not None:
        folders += [stores.memory / "lifelog", stores.memory / "people", stores.memory / "episodes"]
    if stores.household is not None:
        folders.append(stores.household)
    if stores.journal is not None:
        files += [stores.journal]
    if stores.experiments is not None:
        folders.append(stores.experiments)
    if stores.folder is not None and stores.folder.is_dir():
        folders.append(stores.folder / RECEIPTS)
        for pattern in ("*.diary.jsonl", "*.diary.md", "*.state", "*.state.learnable", "*.episodes",
                        "*.entities"):
            files += list(stores.folder.glob(pattern))
        # An episodic store's archive is forgotten through the store (``_episodic``), vector and all.
        folders += list(stores.folder.glob("*.episodes.archive"))
    return folders, files


def _torch_redact(value: Any, redactor: Redactor) -> Any:
    """A value loaded from a torch file with every string redacted, keys included; dicts
    keep their type, named tuples and everything else (tensors) are left as they are."""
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


def _other_files(roots: Sequence[Optional[Path]], handled: Tuple[List[Path], List[Path]],
                 person: _Person, dry_run: bool, rewrite_limit: int = REWRITE_LIMIT) -> Dict[str, int]:
    """Every other file under ``roots`` (the record's folder, for the record pass; the
    checkpoint's folder and ``sweep``, for the life pass) that holds their name or words,
    but those ``handled`` by a store of its own: text and JSON redacted, small torch files
    of tensors and plain containers redacted through ``torch.load(weights_only=True)``
    (never a full unpickling: these files may have been written by the being's code);
    anything else is left, and the scan reports it."""
    counts = {"files_redacted": 0, "files_left": 0}
    folders, files = handled
    skip_dirs = [f.resolve() for f in folders if f.exists()]
    skip_files = {f.resolve() for f in files if f.exists()}
    roots = [p for p in roots if p is not None and p.is_dir()]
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
                            temporary.unlink(missing_ok=True)       # a leftover or a planted link
                            with open(temporary, "xb", opener=_owner_only) as out:
                                torch.save(new_payload, out)
                                out.flush()
                                os.fsync(out.fileno())
                            os.replace(temporary, path)
                        done = True
            counts["files_redacted" if done else "files_left"] += 1
    return counts


# ------------------------------------------------------------------ checks
def _check_lifelog(stores: Stores, person: _Person) -> Optional[str]:
    """The lifelog's check after forgetting: neither its word index (their names, their ids)
    nor a word search or a meaning search for their phrases finds them. ``None`` when there
    is no lifelog; otherwise ``ok: ...`` or ``BROKEN: ...``."""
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


# ------------------------------------------------------------------ the life's stores, in order
#: The life's stores forgotten one by one, each ``part(stores, person, dry_run) -> counts``,
#: in this order, after the lifelog, its moment vectors and the people memory (which share
#: the open lifelog and the loaded people memory). A new store of the life's is added here;
#: its folders or files go into ``_life_handled`` so the sweep of other files leaves them.
LIFE_STORES: List[Tuple[str, Callable[[Stores, _Person, bool], Dict[str, int]]]] = [
    ("diary", _diary), ("transcripts", _transcripts), ("episodic", _episodic), ("entities", _entities),
    ("household_memories", _household), ("journal", _journal), ("bonds", _bonds)]


#: Around each moment the lifelog says they were there (theirs, to them, with them): the frames of
#: the day kept within this many seconds of it are theirs too, and moments closer together than
#: ``PRESENCE_GAP`` are one visit (people.MEETING_GAP: the whole of it goes).
PRESENCE_MARGIN, PRESENCE_GAP = 60.0, 600.0


def _presence(stores: Stores, person: _Person, lifelog=None) -> List[Tuple[float, float]]:
    """When they were there, as ``(start, end)`` spans in Unix seconds: from the lifelog's rows that
    are theirs, said to them or lived with them (read before the lifelog forgets them), each widened
    by ``PRESENCE_MARGIN`` and joined where less than ``PRESENCE_GAP`` apart."""
    root = stores.memory / "lifelog" if stores.memory is not None else None
    if lifelog is None and (root is None or not (root / "meta.json").exists()):
        return []
    log = lifelog
    if log is None:
        from brain.memory.lifelog import LifeLog

        log = LifeLog(root, writable=False)
    try:
        times = sorted(float(row["t"]) for row in log.iter_rows()
                       if isinstance(row.get("t"), (int, float)) and (
                           row.get("who") in person.pids or row.get("to") in person.pids
                           or any(p in person.pids for p in (row.get("with") or []) if isinstance(p, str))))
    finally:
        if lifelog is None:
            log.close()
    spans: List[Tuple[float, float]] = []
    for t in times:
        if spans and t - PRESENCE_MARGIN - spans[-1][1] < PRESENCE_GAP:
            spans[-1] = (spans[-1][0], t + PRESENCE_MARGIN)
        else:
            spans.append((t - PRESENCE_MARGIN, t + PRESENCE_MARGIN))
    return spans


def _day_frames(spans: Sequence[Tuple[float, float]], dry_run: bool) -> Dict[str, int]:
    """Take what it saw while they were there (``spans``) out of the day's frames it keeps for good
    (``brain/embodiment/day_frames.py``: the archive of the account running the pass, the life's);
    counted only, with ``dry_run``."""
    from brain.embodiment import day_frames

    root = day_frames.archive_root()
    if root is None or not spans:
        return {"stretches": 0, "frames": 0, "segments": 0}
    return day_frames.forget(root, spans, dry_run=dry_run)


def _uid() -> Optional[int]:
    return os.geteuid() if hasattr(os, "geteuid") else None


def _said_plainly(error: BaseException, person: Optional[_Person]) -> str:
    """An error in words, without their name or words (it goes into reports)."""
    text = f"{type(error).__name__}: {error}"
    if person is not None and person.redactor is not None:
        text = person.redactor.text(text)
    return text[:400]


_PSEUDONYM = re.compile(r"[A-Za-z]{1,3}[0-9]{1,6}")


def _receipt_path(stores: Stores, pseudonym: str) -> Optional[Path]:
    if stores.folder is None or not _PSEUDONYM.fullmatch(pseudonym or ""):
        return None
    return stores.folder / RECEIPTS / f"{pseudonym}.json"


def read_receipt(stores: Stores, pseudonym: str) -> Optional[Dict[str, Any]]:
    """The life pass's receipt for ``pseudonym``: ``{"pseudonym", "runs", "first", "last",
    "status", "stopped", "stores"}`` (counts summed over its runs), or None."""
    path = _receipt_path(stores, pseudonym)
    if path is None or not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def receipts(stores: Stores) -> List[Dict[str, Any]]:
    """Every receipt beside the checkpoint (``system_check`` reads them)."""
    folder = stores.folder / RECEIPTS if stores.folder is not None else None
    if folder is None or not folder.is_dir():
        return []
    found = [read_receipt(stores, p.stem) for p in sorted(folder.glob("*.json"))]
    return [r for r in found if r]


def _write_receipt(stores: Stores, pseudonym: str, result: PassResult, date: str) -> Dict[str, Any]:
    path = _receipt_path(stores, pseudonym)
    if path is None or not stores.folder.is_dir():
        return {}
    earlier = read_receipt(stores, pseudonym) or {}
    totals = _merge_counts(json.loads(json.dumps(earlier.get("stores") or {})), result.stores)
    receipt = {"pseudonym": pseudonym, "runs": int(earlier.get("runs") or 0) + 1,
               "first": earlier.get("first") or date, "last": date, "status": result.status,
               "stopped": result.stopped, "stores": totals}
    path.parent.mkdir(mode=0o700, exist_ok=True)
    _write_json(path, receipt)
    return receipt


def _open_lifelog(stores: Stores):
    """The lifelog, opened to write (its ``.writer`` lock held), or None when there is
    none. Raises ``LifeIsRunning`` when another process holds it."""
    from brain.memory.lifelog import LifeLog

    root = stores.memory / "lifelog" if stores.memory is not None else None
    if root is None or not (root / "meta.json").exists():
        return None
    log = LifeLog(root, writable=True)
    if not log.writable:
        log.close()
        raise LifeIsRunning(f"Nothing was changed: {root} is held by another process.")
    return log


def _life_stores_pass(stores: Stores, person: _Person, dry_run: bool, lifelog, people,
                      roots: Sequence[Optional[Path]], rewrite_limit: int, out: Dict[str, Dict[str, int]],
                      at: List[str]) -> None:
    """Every store of one life (the life's, or a fork's copy of it), into ``out``; ``at[0]``
    says which store it is in, should one fail."""
    at[0] = "lifelog"
    out["lifelog"], ids = _lifelog(lifelog, stores, person, dry_run)
    at[0] = "moment_vectors"
    out["moment_vectors"] = _moment_vectors(stores, ids, dry_run)
    at[0] = "people_memory"
    out["people_memory"] = _people(people, stores, person, dry_run)
    for name, part in LIFE_STORES:
        at[0] = name
        out[name] = part(stores, person, dry_run)
    at[0] = "other_files"
    out["other_files"] = _other_files(roots, _life_handled(stores), person, dry_run, rewrite_limit)


# ------------------------------------------------------------------ forks of the life
#: What a fork's summary counts, from each copy's and each experiment record's numbers.
_FORK_SUMMARY = {("record", "rows_erased"): "record_rows_erased", ("record", "fields_erased"): "record_fields_erased",
                 ("record", "sessions"): "record_sessions",
                 ("lifelog", "rows_forgotten"): "lifelog_rows_forgotten",
                 ("lifelog", "rows_redacted"): "lifelog_rows_redacted", ("people_memory", "people"): "people",
                 ("people_memory", "voice_prints"): "voice_prints", ("people_memory", "face_views"): "face_views",
                 ("transcripts", "turns_removed"): "turns_removed", ("episodic", "episodes_removed"): "episodes_removed",
                 ("entities", "named_views_forgotten"): "named_views_forgotten", ("bonds", "bonds"): "bonds",
                 ("other_files", "files_redacted"): "files_redacted", ("other_files", "files_left"): "files_left"}


def experiments_in(folder: Optional[Path]) -> List[Path]:
    """The fork experiments under ``folder`` (``brain/research/fork.py``: ``<id>/experiment.json``)."""
    if folder is None or not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if (p / "experiment.json").is_file())


def _layout(experiment: Path) -> Dict[str, str]:
    try:
        layout = json.loads((experiment / "experiment.json").read_text(encoding="utf-8")).get("layout") or {}
    except (OSError, ValueError, AttributeError):
        layout = {}
    return layout if isinstance(layout, dict) else {}


def fork_copies(experiment: Path) -> List[Tuple[Path, Stores]]:
    """Each copy of the life in an experiment — ``fork/`` and every ``runs/<n>/`` — with
    its stores: its mind state, episodic and entity stores and memory in ``state/``, its
    journal in ``journal/`` (as ``experiment.json``'s layout names them)."""
    layout = _layout(experiment)
    state = str(layout.get("state") or "state/world.state")
    journal = str(layout.get("journal") or "journal/journal.txt")
    runs = experiment / "runs"
    homes = [experiment / "fork"] + (sorted(p for p in runs.iterdir() if p.is_dir()) if runs.is_dir() else [])
    return [(home, Stores(record=None, checkpoint=home / state, household=None, journal=home / journal))
            for home in homes if home.is_dir()]


#: What a copy keeps beside its checkpoint that has a store of its own (in the life these
#: sit with the mind state, in one folder; a fork's copy has them in ``checkpoints/``).
_BESIDE: Tuple[Tuple[str, Callable[[Stores, _Person, bool], Dict[str, int]]], ...] = (
    ("diary", _diary), ("transcripts", _transcripts), ("episodic", _episodic), ("entities", _entities))


def _checkpoint_side(experiment: Path, home: Path, copy: Stores) -> Optional[Stores]:
    """A copy's ``checkpoints/`` folder as stores of their own (its diary, an episodic
    ring or mind state kept beside the checkpoint), when it is not its state's folder."""
    weights = str(_layout(experiment).get("checkpoint") or "")
    if not weights:
        return None
    side = Stores(record=None, checkpoint=home / weights, household=None, journal=None)
    if side.folder is None or not side.folder.is_dir() or side.folder.resolve() == copy.folder.resolve():
        return None
    return side


def _fork_record(root: Path, plan: Plan, person: _Person, dry_run: bool) -> Dict[str, int]:
    """An experiment's own record (written by the life's account, as a fork's protocol
    runs): their rows erased, their name and words out of the rest (redacted copies), its
    sessions, and a ``forget`` row of its own committing to its copies."""
    if not (root / "days").is_dir():
        return {}
    counts, _ = _record(None, root, person, True)
    pending = uncommitted_redactions(root)
    if dry_run or not (counts["rows_erased"] or counts["fields_erased"] or counts["sessions"] or pending):
        return counts
    try:
        writer = ResearchRecord(root, provenance_of={"via": "forget"})
    except RecordLocked as error:
        raise LifeIsRunning(f"a protocol is writing the fork's record ({error})") from error
    try:
        counts, _ = _record(writer, root, person, False)
        writer.event("forget", {"pseudonym": plan.pseudonym, "rows": counts["rows_erased"],
                                "fields": counts["fields_erased"], "sessions": counts["sessions"],
                                "redacted": uncommitted_redactions(root), "date": plan.date, "stores": {},
                                "fork": True})
    finally:
        writer.close()
    return counts


def _forks(stores: Stores, plan: Plan, person: _Person, dry_run: bool, rewrite_limit: int,
           at: List[str]) -> Optional[Tuple[Dict[str, int], Dict[str, str]]]:
    """Every fork experiment of the life (``stores.experiments``): each copy forgotten as
    the life's own stores are, each experiment's record as the record is. Returns a
    summary (``experiments`` and ``copies`` that held them, and the main numbers, summed)
    and its check; None when there is no experiments folder."""
    experiments = experiments_in(stores.experiments)
    if stores.experiments is None:
        return None
    if not stores.experiments.is_dir():
        return {"experiments": 0, "copies": 0}, {
            "forks": f"ok: no fork experiments at {stores.experiments} (forks made in another folder are not "
                     f"reached: --experiments DIR, or {EXPERIMENTS_ENV})"}
    summary = {"experiments": 0, "copies": 0, **{key: 0 for key in _FORK_SUMMARY.values()}}
    broken = []

    def add(numbers: Dict[str, Dict[str, int]]) -> bool:
        found = False
        for (store, key), name in _FORK_SUMMARY.items():
            value = int((numbers.get(store) or {}).get(key, 0) or 0)
            summary[name] += value
            found = found or (value > 0 and name != "files_left")
        return found

    for experiment in experiments:
        held = False
        for home, copy in fork_copies(experiment):
            at[0] = f"forks ({experiment.name}/{home.relative_to(experiment)})"
            numbers: Dict[str, Dict[str, int]] = {}
            side = _checkpoint_side(experiment, home, copy)
            lifelog = None if dry_run else _open_lifelog(copy)
            try:
                _life_stores_pass(copy, person, dry_run, lifelog, _load_people(copy), [], rewrite_limit,
                                  numbers, [""])
                if side is not None:             # the diary and any store kept beside its checkpoint
                    for name, part in _BESIDE:
                        _merge_counts(numbers, {name: part(side, person, dry_run)})
                folders, files = _life_handled(copy)
                if side is not None:
                    more = _life_handled(side)
                    folders, files = folders + more[0], files + more[1]
                numbers["other_files"] = _other_files([home], (folders, files), person, dry_run, rewrite_limit)
            finally:
                if lifelog is not None:
                    lifelog.close()
            if add(numbers):
                summary["copies"] += 1
                held = True
        at[0] = f"forks ({experiment.name}: its record)"
        research = experiment / "research"
        held = add({"record": _fork_record(research, plan, person, dry_run)}) or held
        others = _other_files([experiment], ([experiment / "fork", experiment / "runs", research / "days",
                                              research / "sessions"], [research / "head.json"]),
                              person, dry_run, rewrite_limit)
        held = add({"other_files": others}) or held
        summary["experiments"] += held
        if not dry_run and (research / "days").is_dir():
            walked = walk_routinely(research)
            verdict = walked.as_verdict()
            redactions = verify_redactions(research, walked) if verdict.ok else None
            if not verdict.ok:
                broken.append(f"{experiment.name}: {verdict.describe()}")
            elif not redactions.ok:
                broken.append(f"{experiment.name}: {redactions.problem}")
    check = (f"BROKEN: {'; '.join(broken[:3])}" if broken else
             f"counted: {len(experiments)} experiment(s) in {stores.experiments}" if dry_run else
             f"ok: {len(experiments)} experiment(s) in {stores.experiments}; every fork record's chain and "
             f"redactions verify")
    return summary, {"forks": check}


# ------------------------------------------------------------------ where the life's stores are
#: Between two accounts: the life's settings (root:hbp-life 0640, readable by the life's
#: account and not the owner's) and its checkout, where its relative paths are.
LIFE_ENV = "/etc/hbp/life.env"
LIFE_DIR = "/srv/hbp/life/human-brain-project"
HOUSEHOLD_ELSEWHERE = ("The household's memories are not on this machine (they are on the world PC, beside "
                       "world.people_host): there, with world.people_host stopped, run "
                       "python -m brain.research.governance household NAME --pseudonym {pseudonym} "
                       "--household-memory world/.people (with --dry-run first; docs/operations.md, section 6).")


def read_env(path: Optional[PathLike]) -> Dict[str, str]:
    """``KEY=VALUE`` lines of an environment file (``/etc/hbp/life.env``); {} when it
    cannot be read."""
    out: Dict[str, str] = {}
    try:
        text = Path(path).read_text(encoding="utf-8") if path else ""
    except OSError:
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        out[key.strip()] = value
    return out


@dataclass
class LifePaths:
    """Where the life pass finds the life's stores. A field left None is taken from the
    life's own settings, as its unit runs it: ``CHECKPOINT`` and ``CORPORA`` in
    ``life_env`` (the journal is ``<CORPORA>/text/learned/journal.txt``; its forks are in
    ``HBP_EXPERIMENTS``), ``world/.people``, ``experiments/`` and ``workspace/`` in its
    checkout ``life_dir``, which every relative path is in. ``""`` means none. Resolved
    (``stores``) by the life pass itself: only the life's account reads its settings."""

    life_dir: Optional[str] = None
    life_env: Optional[str] = None
    checkpoint: Optional[str] = None
    household: Optional[str] = None
    journal: Optional[str] = None
    experiments: Optional[str] = None
    sweep: List[str] = field(default_factory=list)

    def arguments(self) -> List[str]:
        """The life pass's command-line arguments for these paths (relative ones made
        absolute here when no ``life_dir`` says where they are)."""
        out: List[str] = []
        for flag, value in (("--life-dir", self.life_dir), ("--life-env", self.life_env),
                            ("--checkpoint", self.checkpoint), ("--household-memory", self.household),
                            ("--journal", self.journal), ("--experiments", self.experiments)):
            if value is None:
                continue
            if value and self.life_dir is None and flag not in ("--life-dir", "--life-env"):
                value = str(Path(value).absolute())
            out += [flag, str(value)]
        for folder in self.sweep:
            out += ["--sweep", str(Path(folder).absolute()) if self.life_dir is None else str(folder)]
        return out

    def stores(self) -> Stores:
        """The life's stores these paths describe: relative paths taken under ``life_dir``,
        defaults read from the life's settings file (``CHECKPOINT``, ``CORPORA``,
        ``HBP_EXPERIMENTS``), the household's memories only when that folder is here, and
        the life's ``workspace/`` swept when no other sweep is given."""
        base = Path(self.life_dir) if self.life_dir else None
        env = read_env(self.life_env) if self.life_env else {}

        def at(value: Optional[str]) -> Optional[Path]:
            if not value:
                return None
            path = Path(value)
            return path if base is None or path.is_absolute() else base / path

        def given(value: Optional[str], default: str) -> Optional[Path]:
            return at(default) if value is None else at(value)

        corpora = env.get("CORPORA") or "corpora"
        household = given(self.household, "world/.people")
        if self.household is None and household is not None and not household.is_dir():
            household = None                         # not here: the world PC's (HOUSEHOLD_ELSEWHERE)
        sweep = [at(s) for s in self.sweep if s]
        if not self.sweep and base is not None and (base / "workspace").is_dir():
            sweep.append(base / "workspace")
        # Its forks are where its protocols and batteries make them: HBP_EXPERIMENTS in its
        # settings (their units read the same file), else experiments/ in its checkout.
        experiments = env.get(EXPERIMENTS_ENV) or (os.environ.get(EXPERIMENTS_ENV, "").strip()
                                                   if self.life_env is None else "") or "experiments"
        return Stores(record=None, checkpoint=given(self.checkpoint, env.get("CHECKPOINT") or "checkpoints/life.pt"),
                      household=household, journal=given(self.journal, f"{corpora}/text/learned/journal.txt"),
                      sweep=[s for s in sweep if s is not None],
                      experiments=given(self.experiments, experiments))


def life_places(stores: Stores) -> Dict[str, Any]:
    """Where the life pass looked, in paths (shown to the owner; never a name)."""
    return {"checkpoint folder": str(stores.folder) if stores.folder else None,
            "journal": str(stores.journal) if stores.journal else None,
            "household": str(stores.household) if stores.household else None,
            "experiments": str(stores.experiments) if stores.experiments else None,
            "sweep": [str(p) for p in stores.sweep]}


def life_pass(plan: Plan, stores: Stores, *, dry_run: bool = False, lifelog=None, people=None,
              household_quiet: float = HOUSEHOLD_QUIET, rewrite_limit: int = REWRITE_LIMIT,
              log: Callable[[str], None] = print) -> PassResult:
    """The life pass: forget ``plan``'s person in the life's own stores and in every fork
    of the life (``stores.experiments``: each copy, and each experiment's own record) —
    never the record's folder — then check them and scan them; with ``dry_run``, count
    and change nothing. Run by the life's own account (``_loadable``). Without an open
    ``lifelog`` it checks that nothing of the life runs (nor a fork) and takes the
    lifelog's lock itself (``LifeIsRunning``, nothing changed). A store that fails stops
    the pass: the result says where (``stopped``) and what was done; running it again
    finishes it. Leaves a receipt beside the checkpoint (``read_receipt``)."""
    stores = stores.life()
    person = plan.person()
    result = PassResult("life", account=_uid())
    result.earlier = read_receipt(stores, plan.pseudonym)
    if stores.household is None or not stores.household.is_dir():
        result.elsewhere.append(HOUSEHOLD_ELSEWHERE.format(pseudonym=plan.pseudonym))
    own = None
    if not dry_run and lifelog is None:
        running = what_is_running(stores, household_quiet)
        if running:
            raise LifeIsRunning("Nothing was changed: " + "; ".join(running) + ". Stop it, then withdraw again.")
        own = lifelog = _open_lifelog(stores)
    at = ["the people memory"]
    fork_checks: Dict[str, str] = {}
    try:
        try:
            if people is None:
                people = _load_people(stores)
            # What it saw while they were there: found from the lifelog before it forgets them.
            at[0] = "the day's frames"
            result.stores["day_frames"] = _day_frames(_presence(stores, person, lifelog), dry_run)
            at[0] = "the people memory"
            _life_stores_pass(stores, person, dry_run, lifelog, people, [stores.folder, *stores.sweep],
                              rewrite_limit, result.stores, at)
            at[0] = "forks"
            forks = _forks(stores, plan, person, dry_run, rewrite_limit, at)
            if forks is not None:
                result.stores["forks"], fork_checks = forks
                result.checks.update(fork_checks)          # where it looked for forks, said even counting
        except Exception as error:  # noqa: BLE001 — said plainly; the next run finishes it
            if dry_run:
                raise
            result.status, result.stopped = PARTLY, f"at {at[0]}: {_said_plainly(error, person)}"
            log(f"  the life pass stopped {result.stopped}")
        else:
            result.status = COUNTED if dry_run else DONE
    finally:
        if own is not None:
            own.close()
        if not dry_run:
            if result.status == NOT_RUN:                      # interrupted (a signal, exit)
                result.status, result.stopped = PARTLY, f"at {at[0]}: interrupted"
            result.totals = dict(_write_receipt(stores, plan.pseudonym, result, plan.date).get("stores") or {})
    if result.done:
        lifelog_check = _check_lifelog(stores, person)
        if lifelog_check:
            result.checks["lifelog"] = lifelog_check
        after = _load_people(stores)
        if after is not None:
            left = [p for p in after if p.pid in person.pids or any(p.called(n) for n in person.names)]
            result.checks["people_memory"] = ("ok: no record of them" if not left
                                              else f"BROKEN: {len(left)} records still name them")
        for path, kind in scan(stores.scanned_life(), person.redactor):
            result.residue.append(f"{person.redactor.text(str(path))} (their {kind})")
    return result


def household_pass(who: str, household: PathLike, *, also: Sequence[str] = (), pseudonym: str = "",
                   case_sensitive: Optional[bool] = None, dry_run: bool = False,
                   household_quiet: float = HOUSEHOLD_QUIET) -> PassResult:
    """The household's memories alone, where they are kept (the world PC, beside
    ``world.people_host``, which must be stopped): their lines and their entry removed,
    their name and their words (as these memories themselves attribute them) taken out
    of the rest; then a scan of the folder. Run by the account that runs the household's
    host. A phrase of theirs that only the Spark's record knows, quoted by a housemate,
    is not looked for here."""
    stores = Stores(record=None, checkpoint=None, household=Path(household), journal=None)
    if not stores.household.is_dir():
        raise FileNotFoundError(f"no household memories at {household}")
    if not dry_run:
        running = what_is_running(stores, household_quiet)
        if running:
            raise LifeIsRunning("Nothing was changed: " + "; ".join(running) + ".")
    plan = Plan(str(who).strip(), pseudonym or "X00", "guest", False, today_utc(), case_sensitive=case_sensitive)
    plan.add([plan.key, *[a for a in also if a]])
    plan.add(said=gather_life(plan, stores, None))
    person = plan.person()
    result = PassResult("household", account=_uid())
    result.stores["household_memories"] = _household(stores, person, dry_run)
    result.status = COUNTED if dry_run else DONE
    if not dry_run:
        for path, kind in scan([stores.household], person.redactor):
            result.residue.append(f"{person.redactor.text(str(path))} (their {kind})")
    return result


# ------------------------------------------------------------------ the record pass
def uncommitted_redactions(root: PathLike) -> Dict[str, str]:
    """``{seq: sha256}`` of every redacted copy in the record that no ``forget`` row
    committed to as it is now: what the next ``forget`` row commits to (copies a run
    that stopped part-way made are committed to by the run that finishes it)."""
    committed: Dict[int, str] = {}
    present: Dict[int, str] = {}
    for row in rows(root):
        if row.get("kind") == "forget":
            for seq, digest in ((row.get("data") or {}).get("redacted") or {}).items():
                committed[int(seq)] = digest
        if "redacted" in row:
            present[int(row["seq"])] = redaction_digest(row["redacted"])
    return {str(seq): digest for seq, digest in sorted(present.items()) if committed.get(seq) != digest}


def _world_snapshots(root: Path, person: _Person, writer: Optional[ResearchRecord],
                     dry_run: bool) -> Optional[Dict[str, int]]:
    """The world snapshots (``brain/research/replay.py``: their body and its track leave
    every frame; each rewritten file gets a ``replay`` row superseding its old hash), when
    this code has session replay; None when it does not."""
    if importlib.util.find_spec(f"{__package__}.replay") is None:
        return None
    from .replay import forget as forget_in_replays

    if dry_run or writer is None:
        return forget_in_replays(root, person.names, dry_run=True)
    return forget_in_replays(root, person.names, writer, redact=person.redactor.text)


def _check_plan(plan: Plan, registry: Registry) -> None:
    """The registry still matches the plan (nothing changed it since): else nothing is done."""
    try:
        _key, entry = registry.find(plan.key)
    except KeyError:
        entry = None
    if entry is not None and entry.get("withdrawn"):
        raise AlreadyWithdrawn(f"{entry['pseudonym']} withdrew on {entry['withdrawn']} and was forgotten then")
    if plan.registered:
        if entry is None:
            raise AlreadyWithdrawn(f"{plan.pseudonym} is no longer in the registry by name: forgotten before")
        if entry.get("pseudonym") != plan.pseudonym:
            raise ValueError("the registry changed since the plan was made: withdraw again")
    elif entry is not None or any(e.get("pseudonym") == plan.pseudonym for e in registry.people.values()):
        raise ValueError("the registry changed since the plan was made: withdraw again")


def record_pass(writer: Optional[ResearchRecord], plan: Plan, *, root: Optional[PathLike] = None,
                life: Optional[PassResult] = None, dry_run: bool = False,
                rewrite_limit: int = REWRITE_LIMIT, log: Callable[[str], None] = print) -> PassResult:
    """The record pass: forget ``plan``'s person in the record through its ``writer`` —
    rows, redacted copies, session files, world snapshots, other files in its folder —
    then write the ``forget`` row (with ``life``'s counts, summed over its runs, when
    known) and only then change the registry (withdrawn, their join token gone); check
    the chain and the redactions and scan the folder. With ``dry_run`` (``writer`` may be
    None, ``root`` given) it counts and changes nothing. Run where the record's writer
    is: in its own process between two accounts (``recorder.py``'s ``forget``). Raises
    ``AlreadyWithdrawn`` or ``ValueError`` (nothing done) when the registry no longer
    matches the plan; a step that fails stops the pass, with a ``note`` row saying so."""
    root = Path(writer.root if writer is not None else root)
    if not dry_run and writer is None:
        raise ValueError("the record pass changes the record only through its writer")
    person = plan.person()
    result = PassResult("record", account=_uid())
    registry = Registry.at(root)
    _check_plan(plan, registry)
    if writer is not None:
        writer._sync(force=True)
    where = "rows"
    try:
        counts, _ = _record(None if dry_run else writer, root, person, dry_run)
        result.stores["record"] = counts
        where = "deposited_forks"
        if deposited_records(root):
            result.stores["deposited_forks"] = _deposited(root, person, dry_run)
        where = "world_snapshots"
        snapshots = _world_snapshots(root, person, None if dry_run else writer, dry_run)
        if snapshots is not None:
            result.stores["world_snapshots"] = snapshots
        where = "other_files"
        result.stores["other_files"] = _other_files([root], _record_handled(root), person, dry_run,
                                                    rewrite_limit)
        if dry_run:
            result.status = COUNTED
            return result
        where = "the forget row"
        kept: Dict[str, Dict[str, int]] = {}
        if life is not None:
            for name, numbers in (life.totals or life.stores).items():
                kept[name] = dict(numbers)
        for name, numbers in result.stores.items():
            if name != "record":
                _merge_counts(kept, {name: numbers})
        kept["registry"] = {"withdrawn": 1}
        writer.event("forget", {
            "pseudonym": plan.pseudonym, "rows": counts["rows_erased"], "fields": counts["fields_erased"],
            "sessions": counts["sessions"], "redacted": uncommitted_redactions(root), "date": plan.date,
            "stores": kept, "passes": {"life": life.status if life is not None else NOT_RUN, "record": DONE}})
        where = "the registry"
        if plan.registered:
            registry.withdraw(plan.key, plan.date)
        else:
            registry.record_withdrawn(plan.role, plan.date, plan.pseudonym, name=plan.key)
        tokens = forget_join_tokens(registry, root)
        registry.save()
        result.stores["registry"] = {"withdrawn": 1, **({"join_tokens": tokens} if tokens else {})}
        result.status = DONE
    except BaseException as error:
        if dry_run:
            raise
        result.status, result.stopped = PARTLY, f"at {where}: {_said_plainly(error, person)}"
        log(f"  the record pass stopped {result.stopped}")
        try:
            writer.note(f"forgetting {plan.pseudonym} stopped part-way in the record ({type(error).__name__}); "
                        f"run withdraw again to finish")
        except Exception:  # noqa: BLE001 — the result says it all the same
            pass
        if not isinstance(error, Exception):
            raise
        return result
    writer._sync(force=True)
    walked = walk_routinely(root)                   # the days it rewrote are walked again
    chain = walked.as_verdict()
    result.checks["chain"] = ("ok: " if chain.ok else "") + chain.describe()
    result.checks["redactions"] = verify_redactions(root, walked).describe()
    deposited = deposited_records(root)
    if deposited:
        broken = [f"{r.parent.name}: {v.describe()}" for r in deposited for v in [verify(r)] if not v.ok]
        result.checks["deposited_forks"] = (
            f"BROKEN: {'; '.join(broken[:3])}" if broken else
            f"ok: {len(deposited)} fork record(s) on the research side, each chain verifies (forgotten in place; "
            f"python -m brain.research.fork deposit sends the life's forgotten copies, redacted copies included)")
    for path, kind in scan([root], person.redactor):
        result.residue.append(f"{person.redactor.text(str(path))} (their {kind})")
    return result


# ------------------------------------------------------------------ one account
def forget_person(who: str, stores: Optional[Stores] = None, *, also: Sequence[str] = (),
                  case_sensitive: Optional[bool] = None, dry_run: bool = False,
                  today: Optional[str] = None, role: str = "guest",
                  clock: Callable[[], float] = time.time, rewrite_limit: int = REWRITE_LIMIT,
                  household_quiet: float = HOUSEHOLD_QUIET,
                  log: Callable[[str], None] = print) -> Report:
    """Forget ``who`` (a name or a pseudonym) everywhere, or with ``dry_run`` count what
    is kept about them and change nothing: both passes in this process, under one
    account (a single-user setup; between two accounts, ``withdraw_split``). Raises
    ``LifeIsRunning`` (nothing changed) while anything writes these stores,
    ``AlreadyWithdrawn`` for someone forgotten before. See the module docstring."""
    stores = stores or Stores()
    plan = resolve(who, stores.record, also=also, role=role, today=today, case_sensitive=case_sensitive)
    if not dry_run:
        running = what_is_running(stores, household_quiet)
        if running:
            raise LifeIsRunning("Nothing was changed: " + "; ".join(running)
                                + ". Stop it, then withdraw again.")
    people = _load_people(stores)
    expand(plan, people)
    plan.add(said=gather_record(plan, stores.record))
    plan.add(said=gather_life(plan, stores, people))

    if dry_run:
        life = life_pass(plan, stores, dry_run=True, people=people, rewrite_limit=rewrite_limit, log=log)
        record = record_pass(None, plan, root=stores.record, dry_run=True, rewrite_limit=rewrite_limit, log=log)
        return combine(plan, life, record, True)

    lifelog = _open_lifelog(stores.life())
    try:
        writer = ResearchRecord(stores.record, clock=clock)
    except RecordLocked as error:
        if lifelog is not None:
            lifelog.close()
        raise LifeIsRunning(f"Nothing was changed: {error}") from error
    try:
        log(f"Forgetting {plan.pseudonym}: the life's stores (the lifelog's indexes are rebuilt)...")
        life = life_pass(plan, stores, lifelog=lifelog, people=people, rewrite_limit=rewrite_limit,
                         household_quiet=household_quiet, log=log)
        record = PassResult("record")
        if life.done:
            log("  the record, its redacted copies and sessions, then the registry...")
            record = record_pass(writer, plan, life=life, rewrite_limit=rewrite_limit, log=log)
        else:
            writer.note(f"forgetting {plan.pseudonym} stopped part-way in the life's stores; the record "
                        f"is not changed yet: run withdraw again to finish")
    finally:
        writer.close()
        if lifelog is not None:
            lifelog.close()
    report = combine(plan, life, record, False)
    report.record_root = str(stores.record)
    log(f"Done: {plan.pseudonym}." if report.finished else f"Stopped part-way: {plan.pseudonym}.")
    return report


def _plain_fields(report: Report) -> None:
    left = (report.stores.get("record") or {}).get("left_in_plain_fields", 0)
    if left:
        report.kept.append(f"{left} field(s) of record rows written before such fields were "
                           f"sealed (record.MAY_NAME) name them; the chain covers them as they "
                           f"are, so they stay (the scan lists the day files).")


# ------------------------------------------------------------------ two accounts
#: In containers, the command that runs the life pass in a life container instead of
#: ``deploy/as_life.py`` (./hbp sets it for the one withdrawal: deploy/container/bridge.py).
AS_LIFE_ENV = "HBP_AS_LIFE"
#: Seconds the owner's withdraw waits for one answer of the record's writer (a record
#: pass rewrites every day file and scans the folder) and the largest answer it reads.
WRITER_SECONDS = 6 * 3600.0
WRITER_REPLY = 512 << 20


class LifeRunner:
    """Runs the life pass as the life's account: ``python -m brain.research.governance
    life STEP`` from this code's checkout (which the life cannot change), with the plan on
    its standard input, through ``deploy/as_life.py`` unless this process is that account
    already: in a transient unit with the life's service's sandbox (it unpickles what the
    life's code wrote, so it gets no more than the life has: no internet, no home folders).
    ``sandbox=False`` (``withdraw --no-sandbox``, where systemd does not run): through
    ``sudo -u`` as before, which the wrapper says and logs. Its log lines go to this
    terminal (its standard error); its one answer, a JSON line, comes back on its standard
    output. ``paths``: where the life's stores are (``LifePaths``: by default, as the life's
    own settings name them)."""

    def __init__(self, paths: Optional["LifePaths"] = None, account: str = LIFE_ACCOUNT,
                 python: str = sys.executable, code: Optional[PathLike] = None, home: Optional[str] = None,
                 household_quiet: float = HOUSEHOLD_QUIET, sandbox: bool = True):
        self.paths = paths if paths is not None else LifePaths(life_dir=LIFE_DIR, life_env=LIFE_ENV)
        self.account = account
        self.python = python
        self.code = Path(code) if code is not None else Path(__file__).resolve().parents[2]
        self.home = home
        self.household_quiet = household_quiet
        self.sandbox = sandbox

    def _is_me(self) -> bool:
        import pwd

        try:
            entry = pwd.getpwnam(self.account)
        except KeyError:
            return str(self.account) == str(_uid())
        return entry.pw_uid == _uid()

    def command(self, step: str) -> List[str]:
        """The command line that runs life pass ``step``: this Python directly when this
        process is already the life's account, else through ``deploy/as_life.py`` (or the
        container bridge named by the environment) as that account, in this checkout."""
        args = [self.python, "-m", "brain.research.governance", "life", step,
                "--household-quiet", str(self.household_quiet), *self.paths.arguments()]
        if self._is_me():
            return args
        import pwd

        try:
            home = self.home or pwd.getpwnam(self.account).pw_dir
        except KeyError:
            raise LifePassFailed(f"there is no account {self.account} to run the life pass as "
                                 f"(--life-account)") from None
        # In this checkout (--cwd), so that -m imports this code, never the life's clone.
        via = os.environ.get(AS_LIFE_ENV, "").strip()
        if via:
            # In containers (./hbp participants withdraw): the way to a fresh life container
            # that ./hbp holds open for this one withdrawal (deploy/container/bridge.py).
            wrapper = [*shlex.split(via), "--account", self.account, "--cwd", str(self.code)]
        else:
            wrapper = [self.python, str(self.code / "deploy" / "as_life.py"), "--account", self.account,
                       "--cwd", str(self.code), *([] if self.sandbox else ["--no-sandbox"])]
        return [*wrapper, "--", "env", f"HOME={home}", "PYTHONDONTWRITEBYTECODE=1", *args]

    def execute(self, command: List[str], payload: str) -> Tuple[int, str]:
        """Run ``command`` with ``payload`` on its standard input: (exit code, its output)."""
        try:
            done = subprocess.run(command, input=payload, stdout=subprocess.PIPE, stderr=None, text=True,
                                  cwd=str(self.code))
        except OSError as error:
            raise LifePassFailed(f"the life pass could not be started ({error})") from None
        return done.returncode, done.stdout

    def __call__(self, step: str, plan: Plan) -> Dict[str, Any]:
        command = self.command(step)
        code, output = self.execute(command, json.dumps({"plan": plan.as_dict()}, ensure_ascii=False))
        lines = [line for line in output.splitlines() if line.startswith("{")]
        try:
            answer = json.loads(lines[-1])
        except (IndexError, ValueError):
            raise LifePassFailed(f"the life pass ended ({code}) without an answer"
                                 + (" (refused by deploy/as_life.py or sudo? its reason is above)"
                                    if "deploy/as_life.py" in " ".join(command[:2]) else "")) from None
        if answer.get("ok"):
            return answer.get("result") or {}
        error = answer.get("error") or {}
        kind, message = error.get("type"), str(error.get("message") or "the life pass failed")
        raise {"LifeIsRunning": LifeIsRunning, "AlreadyWithdrawn": AlreadyWithdrawn}.get(kind, LifePassFailed)(message)


def withdraw_split(who: str, socket_path: PathLike, run_life: Callable[[str, Plan], Dict[str, Any]], *,
                   also: Sequence[str] = (), role: str = "guest", case_sensitive: Optional[bool] = None,
                   dry_run: bool = False, today: Optional[str] = None,
                   log: Callable[[str], None] = print, writer_seconds: float = WRITER_SECONDS) -> Report:
    """Forget ``who`` between two accounts, as the owner (see the module docstring): the
    writer at ``socket_path`` plans (the registry, the record's words; from then on it
    refuses rows that name them), ``run_life`` (a ``LifeRunner``) gathers the life's
    names and words, the writer plans again with every name, the life pass runs as the
    life's account, then the record pass runs in the writer with the life pass's counts.
    With ``dry_run``, both count and nothing changes. Raises ``LifeIsRunning`` and
    ``AlreadyWithdrawn`` with nothing changed; a pass that stops part-way is in the
    report (``passes``), and running it again finishes it."""
    from .recorder import RECORDER_ERRORS, RemoteRecord

    def writer() -> "RemoteRecord":
        return RemoteRecord(socket_path, provenance_of={"via": "withdraw"}, timeout=writer_seconds,
                            max_reply=WRITER_REPLY)

    def release(remote, plan: Plan) -> None:
        try:
            remote.call("forget", step="release", pseudonym=plan.pseudonym)
        except (*RECORDER_ERRORS, RuntimeError):
            pass

    with writer() as remote:
        record_root = str(remote.record_root)
        asked = {"who": str(who), "also": [a for a in also if a], "role": role, "dry_run": bool(dry_run),
                 "case_sensitive": case_sensitive, "date": today}
        plan = Plan.from_dict(remote.call("forget", step="plan", **asked))
        try:
            log(f"{plan.pseudonym}: what the life's stores keep, read as the life's account...")
            gathered = run_life("gather", plan)
            places = gathered.get("where") or {}
            if places:
                log("  the life's stores: " + "; ".join(f"{k} {v if v else 'none here'}" for k, v in places.items()
                                                       if k != "sweep") + "".join(f"; {s}" for s in places.get("sweep") or []))
            before = set(plan.names)
            plan.add(gathered.get("names") or [], gathered.get("pids") or [], gathered.get("said") or [])
            if set(plan.names) - before:
                again = Plan.from_dict(remote.call("forget", step="plan", names=plan.names, **asked))
                plan.add(said=again.said)
            earlier = gathered.get("receipt")
            if earlier and not dry_run:
                log(f"  an earlier withdrawal of {plan.pseudonym} reached the life's stores {earlier.get('runs')} "
                    f"time(s), last on {earlier.get('last')} ({earlier.get('status')}); this run finishes it")
            if dry_run:
                life = PassResult.from_dict(run_life("count", plan))
                record = PassResult.from_dict(remote.call("forget", step="record", plan=plan.as_dict(),
                                                          dry_run=True))
                report = combine(plan, life, record, True)
                report.record_root = record_root
                return report
        except BaseException:
            if not dry_run:
                release(remote, plan)
            raise
    log(f"Forgetting {plan.pseudonym}: the life's stores, as the life's account (the lifelog's indexes "
        f"are rebuilt)...")
    try:
        life = PassResult.from_dict(run_life("forget", plan))
    except (LifeIsRunning, AlreadyWithdrawn):
        with writer() as remote:
            release(remote, plan)
        raise
    except LifePassFailed as error:
        life = PassResult("life", status=PARTLY, stopped=str(error))
    record = PassResult("record")
    if not life.done:
        record.stopped = "the record is not changed until the life's stores are done"
        try:
            with writer() as remote:
                release(remote, plan)
                remote.note(f"forgetting {plan.pseudonym} stopped part-way in the life's stores; the record "
                            f"is not changed yet: run withdraw again to finish")
                remote.flush()
        except (*RECORDER_ERRORS, RuntimeError):
            pass
        report = combine(plan, life, record, False)
        report.record_root = record_root
        return report
    log("  the record, by its writer: rows, redacted copies, sessions, then the registry...")
    try:
        with writer() as remote:
            record = PassResult.from_dict(remote.call("forget", step="record", plan=plan.as_dict(),
                                                      life=life.as_dict()))
    except (*RECORDER_ERRORS, LifeIsRunning, AlreadyWithdrawn, RuntimeError, ValueError) as error:
        record = PassResult("record", status=NOT_RUN,
                            stopped=f"the writer did not do it: {_said_plainly(error, plan.person(words=False))}")
    report = combine(plan, life, record, False)
    report.record_root = record_root
    log(f"Done: {plan.pseudonym}." if report.finished else f"Stopped part-way: {plan.pseudonym}.")
    return report


# ------------------------------------------------------------------ the life pass's command
def _life_main(args) -> Tuple[int, Dict[str, Any]]:
    """The life pass's command: read the plan from standard input, then gather (names, ids
    and words from the life's stores), count or forget. Returns the exit code and the one
    JSON answer; an error is answered in words without their name."""
    try:
        request = json.loads(sys.stdin.read() or "{}")
        plan = Plan.from_dict(request.get("plan"))
    except ValueError as error:
        return 1, {"ok": False, "error": {"type": "ValueError", "message": f"no plan on standard input: {error}"}}
    stores = LifePaths(life_dir=args.life_dir, life_env=args.life_env, checkpoint=args.checkpoint,
                       household=args.household_memory, journal=args.journal, experiments=args.experiments,
                       sweep=[p for p in args.sweep if p]).stores()

    def log(line: str) -> None:
        print(line, file=sys.stderr, flush=True)

    try:
        if args.step == "gather":
            people = _load_people(stores)
            expand(plan, people)
            said = gather_life(plan, stores, people)
            return 0, {"ok": True, "result": {"names": plan.names, "pids": plan.pids, "said": said,
                                              "receipt": read_receipt(stores, plan.pseudonym),
                                              "where": life_places(stores)}}
        result = life_pass(plan, stores, dry_run=args.step == "count", household_quiet=args.household_quiet,
                           log=log)
        return (0 if result.status in (DONE, COUNTED) else 4), {"ok": True, "result": result.as_dict()}
    except (LifeIsRunning, AlreadyWithdrawn) as error:
        return 3, {"ok": False, "error": {"type": type(error).__name__, "message": str(error)}}
    except Exception as error:  # noqa: BLE001 — answered, in words without their name
        return 1, {"ok": False, "error": {"type": type(error).__name__,
                                          "message": _said_plainly(error, plan.person(words=False))}}


def _household_main(args) -> int:
    """``household NAME``: forget them in the household's memories on the machine that keeps
    them, print what was done, and exit 0 (or 3 when the household's host is running, 4 when
    something still holds them)."""
    label = args.pseudonym or "this person"
    try:
        result = household_pass(args.who, args.household_memory, also=args.also, pseudonym=args.pseudonym,
                                case_sensitive=True if args.case_sensitive else None, dry_run=args.dry_run,
                                household_quiet=args.household_quiet)
    except (LifeIsRunning, FileNotFoundError) as error:
        print(str(error))
        return 3
    counts = result.stores["household_memories"]
    shown = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in counts.items())
    print(f"The household's memories of {label} — {'nothing was changed' if args.dry_run else 'forgotten'}: {shown}")
    for item in result.residue:
        print(f"  still found: {item}")
    if not args.dry_run and not result.residue:
        print("No file of the household's memories holds their name or their words. Start world.people_host again.")
    return 0 if args.dry_run or not result.residue else 4


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m brain.research.governance life gather|count|forget``: the life pass,
    run as the life's account by the owner's ``withdraw`` (``LifeRunner``). The plan comes
    on standard input; the answer is one JSON line on standard output; the rest goes to
    standard error. Not meant to be run by hand: use ``python -m
    brain.research.participants withdraw``. ``household NAME``: the household's memories,
    on the machine that keeps them (the world PC), by hand."""
    parser = argparse.ArgumentParser(prog="python -m brain.research.governance",
                                     description=main.__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    life = sub.add_parser("life", help="the life pass (the plan on standard input)")
    life.add_argument("step", choices=("gather", "count", "forget"))
    life.add_argument("--life-dir", default=None, help="the life's checkout: relative paths are there")
    life.add_argument("--life-env", default=None, help="the life's settings (CHECKPOINT, CORPORA)")
    life.add_argument("--checkpoint", default=None, help="the life's checkpoint (its folder holds the memory)")
    life.add_argument("--household-memory", default=None, help="the household's memories ('' for none)")
    life.add_argument("--journal", default=None, help="the journal its nights learn from ('' for none)")
    life.add_argument("--experiments", default=None, help="the life's fork experiments ('' for none)")
    life.add_argument("--sweep", action="append", default=[], help="another folder of the life's (repeatable)")
    life.add_argument("--household-quiet", type=float, default=HOUSEHOLD_QUIET)
    house = sub.add_parser("household", help="the household's memories, where they are (the world PC)")
    house.add_argument("who", help="their name as the household knew them (the registry has it until the "
                                   "Spark's withdrawal; you know it)")
    house.add_argument("--also", action="append", default=[], help="another name they went by (repeatable)")
    house.add_argument("--pseudonym", default="", help="their pseudonym, for the report (R01)")
    house.add_argument("--household-memory", default="world/.people", help="default %(default)s")
    house.add_argument("--case-sensitive", action="store_true")
    house.add_argument("--dry-run", action="store_true", help="count; change nothing")
    house.add_argument("--household-quiet", type=float, default=HOUSEHOLD_QUIET)
    args = parser.parse_args(argv)
    if args.command == "household":
        return _household_main(args)
    # The life's files are its own, as its units keep them (UMask=0077): sudo -u brings the
    # owner's umask (0002 for an account with its own group, on Ubuntu), which left the
    # lifelog and the transcripts it rewrote group- and world-readable.
    # Put back as it returns: called in a process that goes on (a test, a tool), it would
    # leave everything that process writes after it owner-only.
    umask_before = os.umask(0o077)
    answer_to = sys.stdout
    sys.stdout = sys.stderr                     # whatever else prints goes to the terminal, not the answer
    try:
        code, answer = _life_main(args)
    finally:
        sys.stdout = answer_to
        os.umask(umask_before)
    answer_to.write(json.dumps(answer, ensure_ascii=False) + "\n")
    answer_to.flush()
    return code


if __name__ == "__main__":
    sys.exit(main())
