"""Training trips: the whole life on a rented machine for a while, then home again.

    ./hbp trip out --host me@rented --hours 72      # the owner's command (docs/trips.md)
    ./hbp trip status
    ./hbp trip home

The owner decided that the life may be trained for a while on a rented machine with more
GPUs than the house has, everything it is going with it, unencrypted at rest (SSH encrypts
it on its way). ``./hbp`` does the moving; this module is what runs inside the containers on
either side, with the standard library alone at import (``./hbp`` and its tests load it as a
file too), and NumPy or torch only where a check needs them:

    python -m brain.trip plan    --life L --record R [--include-all-biometrics]
    python -m brain.trip pack    --life L --record R --out PACK [--held HELD] [--include-all-biometrics]
    python -m brain.trip land    --pack PACK --life L --record R
    python -m brain.trip verify  --pack PACK --life L --record R --before trip.json
    python -m brain.trip put-back --held HELD --life L
    python -m brain.trip swap    --from-life S --from-record SR --life L --record R
    python -m brain.trip stretch --host me@rented [--until 2027-01-10T08:00:00+00:00]

**What goes** (``pack``): the life's home (its own clone of the code, its checkpoint and every
sidecar beside it, every memory folder: people, life memory, episodes, diary, activities,
addressee, computer; its journal, its workspace and its forks) and the research record
(every day file of the chain, the sessions, the registry, the anchors' local copy, the
verified prefix). Two tars, ``life-home.tar`` and ``record.tar``, keep each file's owner and
mode by number, and ``trip.json`` says what was packed: every file's SHA-256, the record's
head (the row the chain must pass through when it comes home), who was held back and why.

**What stays home** (``stays_home``): the keys and tokens that open the house's other doors
(the world's being token, the enrolled devices' keys, the research and page tokens, the
visitors' join tokens; the rented machine is given tokens of its own), what it saw (the day's
frames, archived or still raw) and its checkpoints' history (nothing on a trip reads them),
and the books ``./hbp
fetch`` fetches again where the internet is (``corpora/``, but for its journal and the owner's
own books, ``corpora/text/learned`` and ``corpora/text/own``, which go). Coming home, what
stays home is never overwritten.

**What is held back, and why** (``plan``, ``strip_people``): the consent text says the life,
the data of those who agreed with it, may be trained on a rented machine outside the house; the
people it met who never registered consented to nothing at all. So everyone but the owner, the
household (the house's AI roles) and the researchers and guests who consented
(``brain.research.participants.trip_consent``) keeps their biometric data at home by default:
anyone registered without a consent record, by pseudonym, and the unregistered (a stranger, a
guest never registered, someone met before their name was known), as counts. Every view of their
voice (its signature), their voice prints and the scores kept for them, and every face view, in
each people memory the life keeps (its own and its forks'), are taken out of the copy that goes;
so are the other stores of what identifies them by sight (``identity_stores``): the face
exemplars each entity store keeps under their name (or under a name of no one registered, or
under no name: a stranger's face; an entity known to be a thing, ``Entity.kind``, goes), and
the visual signature of every episode in each episodic store, its ring and its archive, that
names them. What is taken out is kept at home (``--held``) and put back when it returns
(``put_back``: byte for byte when the store did not change on the trip, merged in when it did).
Their words go all the same: they run through the life memory, the episodes, the journal and the
record. With ``--include-all-biometrics`` the owner sends everyone's, and the record says so.

**How the record continues.** The writer at home writes ``trip.out`` (it pauses research for
as long as the life is away) and stops; the record goes as it is. On the rented machine the
same writer, in the same image, continues the chain from its last row (``record.open``,
``trip.arrived``, the stretch's ``night`` rows); coming home, ``verify`` checks the chain is
intact and still passes through the row it left with, and the writer at home writes
``trip.home``.

**The training stretch** (``stretch``): what the life does there is what its nights do (night.py:
the diary, consolidate, practice, connect, tune and grow, improve), on its journal, diary and
life memory, at the rented machine's size: each round measures its own memory budget on that
machine, as a night does, and may grow the core into it. Rounds run back to back by day, each
a night's length at most and recorded as ``accelerated`` (``night.py --stretch``: not a night
of the house, so the night's ledger is not touched); inside the house's night (01:00-05:00,
Europe/Oslo, whatever the rented machine's own zone) its real night runs under the usual rule,
one night a night, and the writer judges its report by its own clock as at home. A trip
changes no code (``--self-change off``): the gate's sandbox stays home.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

#: What the pack says of itself, and its two archives, one per volume.
TRIP_FILE = "trip.json"
TARS = {"life": "life-home.tar", "record": "record.tar"}
VERSION = 1
#: The life's own clone of the code, in its home (deploy/container/entry.sh).
CLONE = "human-brain-project"
#: What of the life's home stays home: its world's being token (.config), the enrolled devices'
#: keys (.brain), and the research and page tokens (the rented machine is given its own); and what
#: it saw, the day's frames (``brain/embodiment/day_frames.py``: the archive, and any frames not yet
#: archived), and its checkpoints' history (``brain/checkpoint.py``), which nothing on a trip reads
#: and which would otherwise travel by the hundred GB (and be wiped by what comes back).
LIFE_STAYS = (".config", ".brain", f"{CLONE}/research/.token", f"{CLONE}/research/.page-token",
              "day-frames", ".cache/hbp/day-frames", f"{CLONE}/checkpoints/history")
#: Its books stay home (./hbp fetch fetches them again there), but its journal and the owner's
#: own books, which nothing fetches.
BOOKS = f"{CLONE}/corpora"
BOOKS_GO = (f"{CLONE}/corpora/text/learned", f"{CLONE}/corpora/text/own")
#: What of the record's folder stays home: the research token, the visitors' join tokens, and
#: the writer's lock file.
RECORD_STAYS = (".token", ".page-token", "join", ".writer")
#: Files that come and go as a process runs: never "missing" when they are gone.
TRANSIENT = (".tmp", ".lock", ".pid")
#: The life's checkpoint, its mind state and its journal, in its clone (life.env, live_in_world.py).
CHECKPOINT = "checkpoints/life.pt"
STATE = "checkpoints/world.state"
JOURNAL = "corpora/text/learned/journal.txt"
#: In a people memory (``brain/memory/people.py``): the records, and every stored view.
PEOPLE_JSON, VIEWS = "people.json", "views.npz"
#: A people memory's views of a person that are biometric (``docs/research/consent.md``): their
#: voice's signature, their voice prints (``print=``, ``printn=``) and their face views (``face:``).
BIOMETRIC = ("voice", "face:", "print=", "printn=")
#: The other stores of what identifies someone by sight: an entity store (``brain/memory/entities.py``:
#: the face exemplars of whoever it was told the name of), and an episodic store's ring and the
#: segments of its archive (``brain/memory/episodic.py``: each episode's visual signature).
ENTITIES, EPISODES, ARCHIVE = ".entities", ".episodes", ".episodes.archive"
#: The training stretch: a round is a night's length at most, ends this many minutes before
#: the house's night opens, and is not started with less than ``ROUND_MIN`` minutes to go.
ROUND_HOURS, NIGHT_GAP, ROUND_MIN = 4.0, 5.0, 30.0
#: What a swap home leaves free on its disk at least (bytes): a copy that would not fit with it
#: is not begun (``room_for``).
SWAP_MARGIN = 1 << 30
#: The household's role cards (their names: AI roles, not people), beside this code.
HOUSEHOLD = Path(__file__).resolve().parents[1] / "world" / "household.json"


class TripError(RuntimeError):
    """A trip's step that cannot be done as asked (said in words)."""


# ------------------------------------------------------------------ what goes, what stays
def _under(rel: str, prefix: str) -> bool:
    """Whether ``rel`` is ``prefix`` or inside it (paths with ``/``)."""
    return rel == prefix or rel.startswith(prefix + "/")


def stays_home(volume: str, rel: str) -> bool:
    """Whether the file or folder ``rel`` (relative, with ``/``) of ``volume`` ("life" or
    "record") stays home: never packed, never overwritten when the life comes home."""
    rel = rel.strip("/")
    if not rel or rel == ".":
        return False
    if volume == "record":
        return rel.split("/", 1)[0] in RECORD_STAYS
    if any(_under(rel, kept) for kept in LIFE_STAYS):
        return True
    if _under(rel, BOOKS):
        return not any(_under(rel, going) or _under(going, rel) for going in BOOKS_GO)
    return False


def walk(volume: str, root: Path) -> Iterator[Tuple[str, Path]]:
    """Every file, link and folder of ``volume`` at ``root`` that goes, as ``(rel, path)``,
    parents before what is in them and in a fixed order; the root itself first as ``"."``."""
    root = Path(root)
    yield ".", root
    for here, folders, files in os.walk(root):
        base = Path(here)
        rel_here = base.relative_to(root).as_posix()
        rel_here = "" if rel_here == "." else rel_here
        kept = []
        for name in sorted(folders):
            rel = f"{rel_here}/{name}" if rel_here else name
            if stays_home(volume, rel):
                continue
            yield rel, base / name
            if not (base / name).is_symlink():
                kept.append(name)
        folders[:] = kept
        for name in sorted(files):
            rel = f"{rel_here}/{name}" if rel_here else name
            if not stays_home(volume, rel):
                yield rel, base / name


def sha256_of(path: Path) -> str:
    """The SHA-256 of a file's bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def manifest(volume: str, root: Path) -> Dict[str, str]:
    """What ``volume`` at ``root`` holds that goes: each file's SHA-256 by its relative path (a
    link as ``link:TARGET``)."""
    out: Dict[str, str] = {}
    for rel, path in walk(volume, root):
        if path.is_symlink():
            out[rel] = "link:" + os.readlink(path)
        elif path.is_file():
            out[rel] = sha256_of(path)
    return out


def transient(rel: str) -> bool:
    """Whether a file comes and goes as a process runs (a temporary file, a lock)."""
    return rel.endswith(TRANSIENT)


# ------------------------------------------------------------------ the record's head
def record_head(record: Path) -> Dict[str, Any]:
    """The record's newest complete row, as ``{"seq", "hash", "day"}`` ({} for an empty record):
    the row the chain must still pass through when the life comes home. Reads only."""
    for path in sorted((Path(record) / "days").glob("*.jsonl"), reverse=True):
        data = path.read_bytes()
        for line in reversed(data.split(b"\n")):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue                                # a line cut short: not part of the chain
            return {"seq": int(row["seq"]), "hash": str(row["hash"]), "day": path.stem}
    return {}


def anchors_of(record: Path) -> List[Dict[str, Any]]:
    """The anchors the record at ``record`` is held to as it leaves (the local copy of the daily
    anchors, ``brain/research/verified.py``): kept in ``trip.json`` at home, they are what the
    record that comes back is checked against, since the copy beside the record travels with it
    and the rented machine could rewrite it. Empty where there are none (or they cannot be read)."""
    try:
        from brain.research.verified import local_anchors
    except ImportError:                                 # loaded by path, without the package
        return []
    return [dict(a) for a in local_anchors(Path(record)) if isinstance(a, dict)]


def row_at(record: Path, seq: int, day: str = "") -> Optional[Dict[str, Any]]:
    """The record's row ``seq`` (looked for in ``day``'s file first), or None."""
    files = sorted((Path(record) / "days").glob("*.jsonl"))
    files.sort(key=lambda p: p.stem != day)
    for path in files:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if f'"seq":{int(seq)},' not in line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if int(row.get("seq", -1)) == int(seq):
                    return row
    return None


# ------------------------------------------------------------------ who is held back
def _registry(record: Path) -> Dict[str, Any]:
    """The participants registry in the record's folder ({} when there is none)."""
    path = Path(record) / "participants.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def people_folders(life: Path) -> List[str]:
    """Every people memory in the life's home that goes (its own, beside its checkpoint, and each
    fork's copy), as relative folder paths."""
    found = []
    for rel, path in walk("life", Path(life)):
        if path.name == PEOPLE_JSON and path.parent.name == "people" and path.parent.parent.name == "memory":
            found.append(rel.rsplit("/", 1)[0])
    return sorted(found)


def _biometric(member: str, pids: Sequence[str]) -> bool:
    """Whether a ``views.npz`` member (``<pid>__<cue>.npy``) is a biometric view of one of ``pids``."""
    pid, _, cue = member[:-4].partition("__") if member.endswith(".npy") else ("", "", "")
    return pid in pids and (cue == "voice" or cue.startswith(BIOMETRIC[1:]))


def _rows_of(npy: bytes) -> int:
    """How many views an ``.npy`` array holds (its first dimension), read from its header."""
    import ast

    try:
        if npy[:6] != b"\x93NUMPY":
            return 0
        if npy[6] == 1:
            size, start = int.from_bytes(npy[8:10], "little"), 10
        else:
            size, start = int.from_bytes(npy[8:12], "little"), 12
        shape = ast.literal_eval(npy[start:start + size].decode("latin1")).get("shape") or (1,)
        return int(shape[0]) if shape else 1
    except (ValueError, SyntaxError, IndexError, AttributeError):
        return 0


def strip_people(folder: Path, pids: Sequence[str]) -> Tuple[Optional[bytes], Optional[bytes], Dict[str, int]]:
    """A people memory at ``folder`` without the biometric data of ``pids``: the new
    ``people.json`` (their voice prints' scores taken out) and ``views.npz`` (their voice and
    face views and voice prints taken out), each None when nothing in it changes, and how many
    of each were taken: ``{"voice_views", "face_views", "voice_prints", "scores"}``."""
    counts = {"voice_views": 0, "face_views": 0, "voice_prints": 0, "scores": 0}
    pids = list(pids)
    new_json = new_views = None
    index = folder / PEOPLE_JSON
    if index.exists() and pids:
        records = json.loads(index.read_text(encoding="utf-8"))
        for table in (records.get("voice_prints") or {}).values():
            for name in ("mine", "against", "floor"):
                held = (table or {}).get(name) or {}
                for pid in pids:
                    if pid in held:
                        counts["scores"] += len(held.pop(pid) or [])
        if counts["scores"]:
            new_json = json.dumps(records, indent=1).encode("utf-8")
    views = folder / VIEWS
    if views.exists() and pids:
        out = io.BytesIO()
        taken = False
        with zipfile.ZipFile(views) as old, zipfile.ZipFile(out, "w", zipfile.ZIP_STORED, allowZip64=True) as new:
            for info in old.infolist():
                data = old.read(info)
                if _biometric(info.filename, pids):
                    taken = True
                    cue = info.filename[:-4].partition("__")[2]
                    if cue == "voice":
                        counts["voice_views"] += _rows_of(data)
                    elif cue.startswith("face:"):
                        counts["face_views"] += _rows_of(data)
                    elif cue.startswith("print="):
                        counts["voice_prints"] += 1
                    continue
                new.writestr(info, data)
        if taken:
            new_views = out.getvalue()
    return new_json, new_views, counts


# ------------------------------------------------------------------ the other stores of who someone is
def identity_stores(life: Path) -> List[Tuple[str, str, str]]:
    """Every entity store and episodic store in the life's home that goes (its own, beside its
    checkpoint, and each fork's copy), as ``(kind, rel, store)``: kind ``entities``, ``episodes``
    (an episodic store's ring) or ``segment`` (a segment of its archive), and ``store`` the ring
    the file belongs to (for an entity store, itself)."""
    found = []
    for rel, path in walk("life", Path(life)):
        if not path.is_file() or path.is_symlink():
            continue
        if path.name.endswith(ENTITIES):
            found.append(("entities", rel, rel))
        elif path.name.endswith(EPISODES):
            found.append(("episodes", rel, rel))
        elif path.parent.name.endswith(ARCHIVE) and path.suffix == ".npz" and path.stem.isdigit():
            found.append(("segment", rel, rel.rsplit("/", 1)[0][: -len(".archive")]))
    return sorted(found, key=lambda item: item[1])


def _torch_data(path: Path) -> Dict[str, Any]:
    """A store's file written by ``torch.save`` (an entity store, an episodic ring), read as data
    only (``weights_only``: tensors, numbers, text, lists and dicts; nothing in it is run: this
    runs as root on what the life, or the rented machine, wrote); mapped, not read whole.
    ``TripError`` when it cannot be read so."""
    import torch

    try:
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except Exception as error:  # noqa: BLE001 — a store that cannot be read as data is not packed as it is
        raise TripError(f"{path} cannot be read as data only ({type(error).__name__}: {error}): nothing of "
                        f"whose it holds could be held back from it") from None
    if not isinstance(payload, dict):
        raise TripError(f"{path} is not a store")
    return payload


def _torch_bytes(payload: Dict[str, Any], path: Path) -> None:
    """``payload`` written to ``path`` with ``torch.save``, through a temporary file synced and
    renamed (a store as it is written by its own code)."""
    import torch

    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    with open(temporary, "rb") as handle:
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def mentions(names: Sequence[str]) -> Callable[[Dict[str, Any]], Optional[str]]:
    """Which of ``names`` (any letter case, a whole word) an episode's record says: in its text,
    its source or its metadata; the first one, or None."""
    import re

    patterns = [(name, re.compile(r"(?<!\w)" + re.escape(name) + r"(?!\w)", re.IGNORECASE))
                for name in sorted({str(n).strip() for n in names if str(n).strip()}, key=len, reverse=True)]

    def said(record: Dict[str, Any]) -> Optional[str]:
        text = " ".join(str(record.get(k) or "") for k in ("text", "source")) + " " + json.dumps(
            record.get("metadata") or {}, default=str, ensure_ascii=False)
        return next((name for name, pattern in patterns if pattern.search(text)), None)

    return said


def _held_entities(payload: Dict[str, Any], holds: Callable[[str], bool]) -> List[Tuple[int, str, int]]:
    """The entities of an entity store's ``payload`` whose views stay home and that have some, as
    ``(identifier, name, exemplars)``: one with a name ``holds`` says stays home; one with no name
    unless it is known to be a thing (``Entity.kind``): a stranger's face, a visitor never named,
    or something it cannot tell from one. A thing's views go."""
    filled = payload.get("filled")
    out = []
    for record in payload.get("entities") or []:
        index, name = int(record.get("identifier", -1)), str(record.get("name") or "")
        if not 0 <= index < (len(filled) if filled is not None else 0) or int(filled[index]) <= 0:
            continue
        if (holds(name) if name else str(record.get("kind") or "") != "thing"):
            out.append((index, name, int(filled[index])))
    return out


def _episodes_of(kind: str, path: Path, every: bool = False) -> Tuple[Dict[str, Any], List[Tuple[int, Dict[str, Any]]]]:
    """An episodic ring's payload (``torch``) or an archive segment's arrays (``.npz``, no pickle),
    and its episodes that have a visual signature (``every``: all of them), as ``(row, record)``."""
    if kind == "episodes":
        payload = _torch_data(path)
        flags = payload.get("has_visual")
        rows = [(int(r.get("index", -1)), r) for r in payload.get("episodes") or [] if isinstance(r, dict)]
    else:
        import numpy as np

        with np.load(path, allow_pickle=False) as data:
            payload = {key: data[key] for key in data.files}
        flags = payload.get("has_visual")
        rows = list(enumerate(json.loads(bytes(payload["records"]).decode("utf-8"))))
    count = len(flags) if flags is not None else 0
    return payload, [(row, record) for row, record in rows if 0 <= row < count and (every or bool(flags[row]))]


def _episode_key(record: Dict[str, Any]) -> str:
    """Which episode a record is, across a ring and its archive: when, from where, what."""
    return json.dumps([record.get("timestamp"), record.get("source"), record.get("text")], default=str)


def strip_store(kind: str, path: Path, names: Sequence[str], scratch: Path) -> Tuple[Optional[Path], int]:
    """The store's file at ``path`` without the identifying views of the people ``names`` names:
    for an entity store, the face exemplars of the entities called so; for an episodic ring or an
    archive segment, the visual signature of every episode that names one of them (its words, its
    memory vector and its text go, as everyone's words go). Written to a file in ``scratch``; None
    when nothing in it changes. Returns it and how many views were taken."""
    import numpy as np

    scratch.mkdir(parents=True, exist_ok=True)
    target = scratch / (hashlib.sha256(str(path).encode()).hexdigest()[:16] + path.name)
    if kind == "entities":
        held = {n.casefold() for n in names}
        payload = _torch_data(path)
        taken = _held_entities(payload, lambda name: name.strip().casefold() in held)
        if not taken:
            return None, 0
        bank, filled = payload["bank"].clone(), payload["filled"].clone()
        for index, _, _ in taken:
            bank[index].zero_()
            filled[index] = 0
        _torch_bytes({**payload, "bank": bank, "filled": filled}, target)
        return target, sum(count for _, _, count in taken)
    said = mentions(names)
    payload, rows = _episodes_of(kind, path)
    taken = [row for row, record in rows if said(record)]
    if not taken:
        return None, 0
    if kind == "episodes":
        visual, flags = payload["visual"].clone(), payload["has_visual"].clone()
        for row in taken:
            visual[row].zero_()
            flags[row] = False
        _torch_bytes({**payload, "visual": visual, "has_visual": flags}, target)
    else:
        visual, flags = np.array(payload["visual"]), np.array(payload["has_visual"])
        visual[taken] = 0
        flags[taken] = False
        with open(target, "wb") as handle:
            np.savez(handle, **{**payload, "visual": visual, "has_visual": flags})
    return target, len(taken)


def household_names(registry: Dict[str, Any], path: Path = HOUSEHOLD) -> set:
    """The household's names, any letter case: the house's small models (AI roles, not people),
    from ``world/household.json`` and from the registry's ``household`` entries."""
    names = {key.casefold() for key, entry in (registry.get("people") or {}).items()
             if entry.get("role") == "household"}
    try:
        cards = json.loads(Path(path).read_text(encoding="utf-8")).get("household") or []
    except (OSError, ValueError):
        cards = []
    return names | {str(card.get("name") or "").casefold() for card in cards if card.get("name")}


def _views() -> Dict[str, int]:
    """Counts of what is held back of someone: views of their voice and face, prints, scores (in
    the people memories), the face exemplars an entity store keeps under their name, and the
    visual signatures of the episodes that name them."""
    return {"voice_views": 0, "face_views": 0, "voice_prints": 0, "scores": 0, "face_exemplars": 0,
            "visual_signatures": 0}


def plan(life: Path, record: Path, include_all: bool = False, household: Path = HOUSEHOLD) -> Dict[str, Any]:
    """Whose biometric data stays home on this trip: everyone in the life's people memories (its
    own and its forks') but the owner, the household (AI roles) and the researchers and guests
    who consented (``trip_consent``: the consent text includes trips). That is anyone registered
    without a consent record (``unconsented``, one entry each, by pseudonym, with their ids in
    each people memory and how much of them there is) and everyone it met who is not registered
    at all, or withdrew, or whose name it never learned (``unregistered``: how many records and
    how much of them; they never consented to anything). ``held_pids`` is what ``pack`` takes
    out: nothing when ``include_all`` (the owner sends everyone's). Names are kept only under
    ``"name"`` of ``unconsented``, for the copy at home: ``public`` leaves them out.

    The other stores of who someone is are held back the same way (``identity_stores``,
    ``held_stores``: what ``pack`` takes out of each, by name): in each entity store, the face
    exemplars of every entity called by the name of someone held back, or of no one registered
    at all (a name it was told of someone who never registered); in each episodic store, the
    visual signature of every episode that names someone held back. Their counts are in each
    group's ``views`` (``face_exemplars``, ``visual_signatures``)."""
    from brain.research.participants import trip_consent

    registry = _registry(record)
    entries = {key.casefold(): (key, entry) for key, entry in (registry.get("people") or {}).items()
               if not entry.get("withdrawn")}
    house = household_names(registry, household)
    owners = {name for name, (_, entry) in entries.items() if entry.get("role") == "owner"}
    unconsented: Dict[str, Dict[str, Any]] = {}
    for name, (key, entry) in sorted(entries.items(), key=lambda item: item[1][1].get("pseudonym", "")):
        if not trip_consent(entry):
            unconsented[name] = {"name": key, "pseudonym": entry.get("pseudonym", "?"), "role": entry.get("role"),
                                 "pids": {}, "views": _views()}
    unregistered: Dict[str, Any] = {"records": 0, "pids": {}, "views": _views()}
    named: Dict[str, Dict[str, Any]] = {n: group for n, group in unconsented.items()}   # a name -> its group
    going: set = set()                                    # names of the people-memory records that go
    for rel in people_folders(life):
        records = json.loads((Path(life) / rel / PEOPLE_JSON).read_text(encoding="utf-8")).get("people") or []
        for person in records:
            pid = str(person.get("pid") or "")
            names = {str(n).strip().casefold() for n in [person.get("name") or "", *(person.get("aliases") or [])]
                     if str(n).strip()}
            if not pid or person.get("owner") or names & owners or names & house:
                going |= names                                    # the owner's, and the house's models'
                continue
            known = [entries[n] for n in sorted(names) if n in entries]
            if known and all(trip_consent(entry) for _, entry in known):
                going |= names
                continue                                          # they consented
            group = next((unconsented[n] for n in sorted(names) if n in unconsented), None)
            if group is None:
                group = unregistered
                unregistered["records"] += 1
            group["pids"].setdefault(rel, []).append(pid)
            for n in names:
                named.setdefault(n, group)
    for group in [*unconsented.values(), unregistered]:
        for rel, pids in group["pids"].items():
            for name, value in strip_people(Path(life) / rel, pids)[2].items():
                group["views"][name] += value

    def holder(name: str) -> Optional[Dict[str, Any]]:
        """Whose group a name it knows someone by is in (None: theirs goes)."""
        n = str(name).strip().casefold()
        if not n or n in owners or n in house:
            return None
        if n in named:
            return named[n]
        if n in going or (n in entries and trip_consent(entries[n][1])):
            return None
        return unregistered                               # a name of no one registered (or one who withdrew)

    held_stores: Dict[str, Dict[str, Any]] = {}
    stores = identity_stores(life)
    for kind, rel, store in stores:                       # the entity stores first: their names count too
        if kind != "entities":
            continue
        taken = _held_entities(_torch_data(Path(life) / rel), lambda name: holder(name) is not None)
        for _, name, count in taken:
            (holder(name) if name else unregistered)["views"]["face_exemplars"] += count   # unnamed: no one registered
            if name:
                named.setdefault(name.strip().casefold(), holder(name))
        if taken:
            held_stores[rel] = {"kind": kind, "store": store, "names": sorted({n for _, n, _ in taken if n})}
    said = mentions(list(named))
    for kind, rel, store in stores:
        if kind == "entities":
            continue
        taken = [said(record) for _, record in _episodes_of(kind, Path(life) / rel)[1]]
        for name in filter(None, taken):
            named[name.casefold()]["views"]["visual_signatures"] += 1
        if any(taken):
            held_stores[rel] = {"kind": kind, "store": store, "names": sorted(named)}
    held_pids: Dict[str, List[str]] = {}
    if not include_all:
        for group in [*unconsented.values(), unregistered]:
            for rel, pids in group["pids"].items():
                held_pids[rel] = sorted(set(held_pids.get(rel, [])) | set(pids))
    return {"include_all_biometrics": bool(include_all),
            "unconsented": list(unconsented.values()), "unregistered": unregistered, "held_pids": held_pids,
            "held_stores": {} if include_all else held_stores,
            "held": [] if include_all else [p["pseudonym"] for p in unconsented.values()]}


def public(the_plan: Dict[str, Any]) -> Dict[str, Any]:
    """The plan without names or memory ids: what the record row and the pack may say (the
    registered by pseudonym, the unregistered as counts)."""
    unregistered = the_plan.get("unregistered") or {}
    include = bool(the_plan.get("include_all_biometrics"))
    return {"include_all_biometrics": include,
            "held": list(the_plan.get("held") or []),
            "unconsented": [{k: p.get(k) for k in ("pseudonym", "role", "views")}
                            for p in the_plan.get("unconsented") or []],
            "unregistered": {"records": int(unregistered.get("records") or 0),
                             "views": dict(unregistered.get("views") or _views())},
            "held_unregistered": (bool(unregistered.get("records"))
                                  or any((unregistered.get("views") or {}).values())) and not include}


# ------------------------------------------------------------------ packing
class _Hashing:
    """A file read through, its SHA-256 kept as it goes (what the tar takes is what is hashed)."""

    def __init__(self, handle):
        self.handle, self.digest = handle, hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        """The next ``size`` bytes, hashed."""
        data = self.handle.read(size)
        self.digest.update(data)
        return data


def _owned(path: Path, owner: Optional[Tuple[int, int]]) -> None:
    """``path`` given to ``owner`` (uid, gid) and made theirs alone, when this process may."""
    if owner is not None and hasattr(os, "geteuid") and os.geteuid() == 0:
        os.chown(path, owner[0], owner[1])
    os.chmod(path, 0o700 if path.is_dir() else 0o600)


def _held_pids(the_plan: Dict[str, Any]) -> Dict[str, List[str]]:
    """Each people memory's ids of the people held back, by its folder (``plan``'s ``held_pids``)."""
    return {rel: list(pids) for rel, pids in (the_plan.get("held_pids") or {}).items()}


def pack(life: Path, record: Path, out: Path, the_plan: Dict[str, Any], held: Optional[Path] = None,
         owner: Optional[Tuple[int, int]] = None, about: Optional[Dict[str, Any]] = None,
         volumes: Sequence[str] = ("life", "record")) -> Dict[str, Any]:
    """Pack ``volumes`` (the life's home at ``life``, the record at ``record``) into ``out``: a tar
    each (owners and modes by number), what stays home left out, the biometric data of those the
    plan holds back taken out (kept at ``held``, with the files as they were, to be put back) and
    ``trip.json``: every file's SHA-256 as packed, the record's head and the anchors it is held to
    (``anchors_of``), the plan by pseudonym and ``about`` (what ./hbp says of the trip). Every file
    it writes is ``owner``'s alone. Returns what ``trip.json`` holds."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    roots = {"life": Path(life), "record": Path(record)}
    stripped: Dict[str, Any] = {}                       # what goes in a file's place: bytes, or a file
    kept: Dict[str, Any] = {"folders": {}, "files": {}, "stores": {}, "clips": []}
    # Their voice clips and face crops (brain/memory/clips.py) stay home with the rest of them.
    clip_folders = [f"{rel}/clips/{pid}" for rel, pids in _held_pids(the_plan).items() for pid in pids]
    for rel, pids in _held_pids(the_plan).items():
        new_json, new_views, counts = strip_people(roots["life"] / rel, pids)
        for name, data in ((PEOPLE_JSON, new_json), (VIEWS, new_views)):
            if data is not None:
                stripped[f"{rel}/{name}"] = data
        kept["folders"][rel] = {"pids": pids, "views": counts}
    scratch = out / ".stripped"
    for rel, spec in sorted((the_plan.get("held_stores") or {}).items()):
        data, count = strip_store(spec["kind"], roots["life"] / rel, spec["names"], scratch)
        if data is not None:
            stripped[rel] = data
            kept["stores"][rel] = {"kind": spec["kind"], "store": spec["store"], "names": list(spec["names"]),
                                   "views": count}
    info: Dict[str, Any] = {"version": VERSION, "packed": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                            "manifest": {}, "plan": public(the_plan), **(about or {})}
    for volume in volumes:
        files: Dict[str, str] = {}
        target = out / TARS[volume]
        with tarfile.open(target, "w", format=tarfile.PAX_FORMAT) as tar:
            for rel, path in walk(volume, roots[volume]):
                if volume == "life" and any(rel == f or rel.startswith(f + "/") for f in clip_folders):
                    if path.is_file() and not path.is_symlink():
                        kept["clips"].append(rel)
                        if held is not None:
                            copy = Path(held) / "life" / rel
                            copy.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(path, copy)
                    continue
                member = tar.gettarinfo(str(path), arcname=rel)
                if member is None:                       # a socket: nothing to keep
                    continue
                key = rel if volume == "life" else None
                if key in stripped:
                    data = stripped[key]
                    with (open(data, "rb") if isinstance(data, Path) else io.BytesIO(data)) as handle:
                        member.size = data.stat().st_size if isinstance(data, Path) else len(data)
                        reader = _Hashing(handle)
                        tar.addfile(member, reader)
                    files[rel] = reader.digest.hexdigest()
                    kept["files"][rel] = {"original": sha256_of(path), "stripped": files[rel]}
                    if held is not None:
                        copy = Path(held) / "life" / rel
                        copy.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(path, copy)
                elif member.isreg():
                    with open(path, "rb") as handle:
                        reader = _Hashing(handle)
                        tar.addfile(member, reader)
                    files[rel] = reader.digest.hexdigest()
                else:
                    tar.addfile(member)
                    if member.issym():
                        files[rel] = "link:" + member.linkname
        _owned(target, owner)
        info["manifest"][volume] = files
    shutil.rmtree(scratch, ignore_errors=True)
    if "record" in volumes:
        info["head"] = record_head(roots["record"])
        info["anchors"] = anchors_of(roots["record"])
    (out / TRIP_FILE).write_text(json.dumps(info, indent=1, sort_keys=True), encoding="utf-8")
    _owned(out / TRIP_FILE, owner)
    _owned(out, owner)
    if held is not None:
        held = Path(held)
        held.mkdir(parents=True, exist_ok=True)
        (held / "held.json").write_text(json.dumps({**kept, "plan": public(the_plan)}, indent=1, sort_keys=True),
                                        encoding="utf-8")
        for path in [held, *held.rglob("*")]:
            _owned(path, owner)
    return info


# ------------------------------------------------------------------ landing
def _holds_kept(volume: str, rel: str) -> bool:
    """Whether the folder ``rel`` of ``volume`` may hold something that stays home (so a wipe
    walks into it instead of removing it): an ancestor of a kept key or token, the books' folder
    and its ancestors, and a folder of the books that leads to what of them goes."""
    if volume != "life":
        return False
    if any(_under(kept, rel) for kept in LIFE_STAYS) or _under(BOOKS, rel):
        return True
    return _under(rel, BOOKS) and any(_under(going, rel) and going != rel for going in BOOKS_GO)


def _wipe(volume: str, root: Path, rel: str = "") -> None:
    """Remove what ``volume`` holds at ``root`` but what stays home (folders that may hold some of
    that are walked into, never removed)."""
    base = root / rel if rel else root
    for child in sorted(base.iterdir()):
        name = f"{rel}/{child.name}" if rel else child.name
        if stays_home(volume, name):
            continue
        folder = child.is_dir() and not child.is_symlink()
        if folder and _holds_kept(volume, name):
            _wipe(volume, root, name)
        elif folder:
            shutil.rmtree(child)
        else:
            child.unlink()


def _members(tar: tarfile.TarFile, volume: str) -> Iterator[tarfile.TarInfo]:
    """The tar's members to unpack: none that stays home, none outside the folder (an absolute
    name, ``..``, a link out of it), no device: an archive from a rented machine is read as one
    from anywhere."""
    for member in tar.getmembers():
        name = member.name[2:] if member.name.startswith("./") else member.name
        if name.startswith("/") or ".." in Path(name).parts or member.isdev() or member.isfifo():
            raise TripError(f"the archive holds {member.name!r}: not a file or folder of its own")
        if (member.issym() or member.islnk()) and (member.linkname.startswith("/")
                                                   or ".." in Path(member.linkname).parts):
            raise TripError(f"the archive's link {member.name!r} points outside it ({member.linkname!r})")
        if name not in (".", "") and stays_home(volume, name):
            continue
        yield member


def land(pack_dir: Path, volume: str, root: Path, wipe: bool = True) -> int:
    """Unpack ``volume``'s tar from ``pack_dir`` into ``root``: what was there removed first but
    what stays home, owners and modes kept by number where this process may. Returns how many
    members it unpacked."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if wipe:
        _wipe(volume, root)
    count = 0
    with tarfile.open(Path(pack_dir) / TARS[volume]) as tar:
        members = list(_members(tar, volume))
        options: Dict[str, Any] = {"numeric_owner": True}
        if hasattr(tarfile, "tar_filter"):
            options["filter"] = "tar"
        tar.extractall(root, members=members, **options)
        count = len(members)
    return count


def _sizes(volume: str, root: Path, freed: bool = False) -> int:
    """The bytes of the files of ``volume`` at ``root`` that go (``walk``); with ``freed``, only
    those whose removal gives their space back: a file with another name, as the checkpoint has
    in its history (which stays home), keeps its space when this one goes."""
    total = 0
    for rel, path in walk(volume, root):
        info = path.lstat()
        if rel != "." and path.is_file() and not path.is_symlink() and (not freed or info.st_nlink == 1):
            total += info.st_size
    return total


def room_for(swaps: Sequence[Tuple[str, Path, Path]], margin: Optional[int] = None) -> List[str]:
    """Whether every swap of ``swaps`` (``(volume, staged, root)``) fits on the disks of their
    ``root``: what each copies in, less what wiping its root gives back (``_sizes``), within the
    disk's free space and ``margin`` (default ``SWAP_MARGIN``), summed over the swaps whose roots
    share a disk. The problems, in words (none: they fit)."""
    margin = SWAP_MARGIN if margin is None else int(margin)
    disks: Dict[int, List[Any]] = {}
    for volume, staged, root in swaps:
        found = disks.setdefault(os.stat(root).st_dev, [Path(root), 0, 0])
        found[1] += _sizes(volume, Path(staged))
        found[2] += _sizes(volume, Path(root), freed=True)
    problems = []
    for root, needed, given_back in disks.values():
        free = shutil.disk_usage(root).free
        if needed > free + given_back - margin:
            problems.append(f"the copy coming home needs {needed / 1e9:.1f} GB on the disk of {root}, which has "
                            f"{free / 1e9:.1f} GB free and gets {given_back / 1e9:.1f} GB back as home is cleared "
                            f"(and keeps {margin / 1e9:.1f} GB): nothing was swapped; make room, then try again")
    return problems


def swap_in(volume: str, staged: Path, root: Path) -> int:
    """Put the checked copy of ``volume`` at ``staged`` in place at ``root``: what ``root`` holds
    removed first but what stays home, then every file, link and folder of ``staged`` copied in
    with its owner (where this process may), mode and times. Refused (``TripError``), with
    ``root`` untouched, when the copy would not fit on its disk (``room_for``): a swap a full
    disk stopped half way would leave home half cleared. Returns how many it copied."""
    staged, root = Path(staged), Path(root)
    problems = room_for([(volume, staged, root)])
    if problems:
        raise TripError("; ".join(problems))
    _wipe(volume, root)
    folders: List[Tuple[Path, os.stat_result]] = []
    count = 0
    for rel, path in walk(volume, staged):
        target = root if rel == "." else root / rel
        info = path.lstat()
        if path.is_symlink():
            if target.is_symlink() or target.exists():
                target.unlink()
            os.symlink(os.readlink(path), target)
        elif path.is_dir():
            target.mkdir(exist_ok=True)
            folders.append((target, info))
        else:
            shutil.copyfile(path, target, follow_symlinks=False)
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            os.lchown(target, info.st_uid, info.st_gid)
        if not path.is_symlink() and not path.is_dir():
            os.chmod(target, info.st_mode & 0o7777)
            os.utime(target, ns=(info.st_atime_ns, info.st_mtime_ns))
        count += 1
    for target, info in reversed(folders):              # a folder's mode last: it may be read-only
        os.chmod(target, info.st_mode & 0o7777)
        os.utime(target, ns=(info.st_atime_ns, info.st_mtime_ns))
    return count


def put_back(held: Path, life: Path) -> Dict[str, int]:
    """Put the biometric data held at home back into the life's people memories, entity stores and
    episodic stores: a file the trip did not change gets its bytes from before the trip, byte for
    byte; one it changed gets the held views, prints and scores added back for every person still
    in it, the face exemplars for every entity still called so, and the visual signatures for
    every episode still there (in the ring, or in a segment its archive wrote on the trip). Counts
    of files ``restored`` whole and ``merged``, of people held back who are ``gone`` from a people
    memory since, and of the exemplars and signatures merged back (``identity_views``)."""
    held, life = Path(held), Path(life)
    index = held / "held.json"
    counts = {"restored": 0, "merged": 0, "gone": 0, "identity_views": 0}
    if not index.exists():
        return counts
    kept = json.loads(index.read_text(encoding="utf-8"))
    stores = kept.get("stores") or {}
    restored = set()
    for rel in kept.get("clips") or []:                # voice clips and face crops, as they were
        here, before = life / rel, held / "life" / rel
        if before.exists() and not here.exists():
            here.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(before, here)
            counts["restored"] += 1
    for rel, sums in sorted((kept.get("files") or {}).items()):
        here, before = life / rel, held / "life" / rel
        if not before.exists() or not here.parent.exists():
            continue
        if here.exists() and sha256_of(here) == sums.get("stripped"):
            shutil.copyfile(before, here)              # unchanged on the trip: as it was, byte for byte
            restored.add(rel)
            counts["restored"] += 1
            continue
        if rel in stores:                              # an entity store here; an episodic store's files below
            if stores[rel].get("kind") == "entities" and here.exists():
                views = _merge_entities(before, here, stores[rel].get("names") or [])
                counts["merged"] += bool(views)
                counts["identity_views"] += views
            continue
        folder = rel.rsplit("/", 1)[0]
        pids = (kept.get("folders") or {}).get(folder, {}).get("pids") or []
        index_now = here.parent / PEOPLE_JSON
        present = ({str(p.get("pid")) for p in json.loads(index_now.read_text(encoding="utf-8")).get("people") or []}
                   if index_now.exists() else set())
        alive = [p for p in pids if p in present]
        if rel.endswith(VIEWS):
            counts["gone"] += len(pids) - len(alive)
            _merge_views(before, here, alive)
        elif here.exists():
            _merge_scores(before, here, alive)
        counts["merged"] += 1
    # An episodic store's signatures, put back into every file of it that came back changed or new
    # (an episode the ring let go of on the trip is in a segment written there).
    by_store: Dict[str, List[str]] = {}
    for rel, spec in stores.items():
        if spec.get("kind") in ("episodes", "segment"):
            by_store.setdefault(str(spec.get("store") or rel), []).append(rel)
    for store, rels in sorted(by_store.items()):
        said = mentions(sorted({n for rel in rels for n in stores[rel].get("names") or []}))
        signatures: Dict[str, Any] = {}
        for rel in rels:
            if (held / "life" / rel).exists():
                payload, rows = _episodes_of(stores[rel]["kind"], held / "life" / rel)
                for row, record in rows:
                    if said(record):
                        signatures[_episode_key(record)] = _row_of(payload["visual"], row)
        targets = [("episodes", store)] + [("segment", p.relative_to(life).as_posix())
                                          for p in sorted((life / (store + ".archive")).glob("*.npz"))]
        for kind, rel in targets:
            if rel not in restored and (life / rel).is_file():
                views = _merge_signatures(kind, life / rel, signatures)
                counts["merged"] += bool(views)
                counts["identity_views"] += views
    return counts


def _row_of(visual: Any, row: int) -> Any:
    """One episode's visual signature, as a NumPy array of its own (from a tensor or an array)."""
    import numpy as np

    value = visual[row]
    return np.array(value.numpy() if hasattr(value, "numpy") else value)


def _merge_entities(before: Path, here: Path, names: Sequence[str]) -> int:
    """``here``'s entity store with the face exemplars held back put back from ``before``: those
    of the entities ``names`` names and of the unnamed ones not known to be things
    (``_held_entities``; an entity is the same by its identifier and its name, and gets them
    back only where it has none of its own now). Returns how many exemplars."""
    import torch

    held = {str(n).strip().casefold() for n in names}
    old, now = _torch_data(before), _torch_data(here)
    taken = {index for index, _, _ in _held_entities(old, lambda name: name.strip().casefold() in held)}
    old_names = {int(r.get("identifier", -1)): str(r.get("name") or "").strip().casefold()
                 for r in old.get("entities") or []}
    bank, filled, put = now["bank"].clone(), now["filled"].clone(), 0
    for record in now.get("entities") or []:
        index, name = int(record.get("identifier", -1)), str(record.get("name") or "").strip().casefold()
        if index not in taken or old_names.get(index) != name or not 0 <= index < min(len(filled), len(old["filled"])):
            continue
        if int(filled[index]) == 0 and int(old["filled"][index]) > 0 and bank.shape[1:] == old["bank"].shape[1:]:
            bank[index] = torch.as_tensor(old["bank"][index]).to(bank.dtype)
            filled[index] = int(old["filled"][index])
            put += int(filled[index])
    if put:
        _torch_bytes({**now, "bank": bank, "filled": filled}, here)
    return put


def _merge_signatures(kind: str, path: Path, signatures: Dict[str, Any]) -> int:
    """An episodic ring's or archive segment's file at ``path`` with the visual signatures held
    back put back (``signatures``: by ``_episode_key``) into each episode that has none now.
    Returns how many."""
    import numpy as np

    if not signatures:
        return 0
    payload, rows = _episodes_of(kind, path, every=True)
    flags = payload["has_visual"]
    found = [(row, signatures[_episode_key(record)]) for row, record in rows
             if not bool(flags[row]) and _episode_key(record) in signatures
             and tuple(np.shape(signatures[_episode_key(record)])) == tuple(payload["visual"].shape[1:])]
    if not found:
        return 0
    if kind == "episodes":
        import torch

        visual, flags = payload["visual"].clone(), payload["has_visual"].clone()
        for row, value in found:
            visual[row] = torch.from_numpy(np.asarray(value)).to(visual.dtype)
            flags[row] = True
        _torch_bytes({**payload, "visual": visual, "has_visual": flags}, path)
    else:
        visual, flags = np.array(payload["visual"]), np.array(payload["has_visual"])
        for row, value in found:
            visual[row] = value
            flags[row] = True
        temporary = path.with_name(path.name + ".tmp")
        with open(temporary, "wb") as handle:
            np.savez(handle, **{**payload, "visual": visual, "has_visual": flags})
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    return len(found)


def _merge_views(before: Path, here: Path, pids: Sequence[str]) -> None:
    """``here``'s views with the biometric members of ``pids`` from ``before`` added back (those
    it does not have)."""
    with zipfile.ZipFile(before) as old:
        extra = [(info, old.read(info)) for info in old.infolist() if _biometric(info.filename, pids)]
    names = set()
    if here.exists():
        with zipfile.ZipFile(here) as now:
            names = set(now.namelist())
    with zipfile.ZipFile(here, "a", zipfile.ZIP_STORED, allowZip64=True) as now:
        for info, data in extra:
            if info.filename not in names:
                now.writestr(info, data)


def _merge_scores(before: Path, here: Path, pids: Sequence[str]) -> None:
    """``here``'s people.json with the voice prints' scores of ``pids`` from ``before`` put back
    (where it has none of its own for them)."""
    old = json.loads(before.read_text(encoding="utf-8"))
    now = json.loads(here.read_text(encoding="utf-8"))
    for cue, table in (old.get("voice_prints") or {}).items():
        target = now.setdefault("voice_prints", {}).setdefault(cue, {})
        for name in ("mine", "against", "floor"):
            for pid in pids:
                if pid in ((table or {}).get(name) or {}):
                    target.setdefault(name, {}).setdefault(pid, table[name][pid])
    here.write_text(json.dumps(now, indent=1), encoding="utf-8")


# ------------------------------------------------------------------ coming home: checks
def chain_continues(record: Path, head: Dict[str, Any],
                    anchors: Optional[Sequence[Dict[str, Any]]] = None) -> Tuple[bool, str]:
    """Whether the record at ``record`` is intact and still passes through ``head``, the row it
    left with: its seq, with the same hash. Intact as the routine walk says it
    (``verify(incremental=True)``), held to ``anchors``, those it left with (``anchors_of``, from
    the ``trip.json`` kept at home): a closed day is confirmed by its digest only where they
    vouch for it, and the chain must pass through each. Never to the verified prefix and the
    local anchors that came back with it, which the rented machine could have rewritten together
    with a day; ``anchors`` None or empty: every row is walked."""
    from brain.research.record import verify

    verdict = verify(record, incremental=True, anchors=[dict(a) for a in anchors or () if isinstance(a, dict)])
    if not verdict.ok:
        return False, f"the record's chain is broken: {verdict.describe()}"
    if head:
        row = row_at(record, int(head["seq"]), str(head.get("day") or ""))
        if row is None:
            return False, f"the record no longer has row {head['seq']}, the one it left with"
        if row.get("hash") != head.get("hash"):
            return False, f"row {head['seq']} is not the row it left with (its hash differs)"
    return True, f"{verdict.describe()}; it still passes through row {head.get('seq')}, the one it left with"


def checkpoint_loads(path: Path) -> Tuple[bool, str]:
    """Whether the checkpoint at ``path`` loads (torch; mapped from the file, not read whole; as
    data only, ``load_payload``: a file that came back from a rented machine runs nothing) and
    holds a model."""
    path = Path(path)
    if not path.exists():
        return False, f"no checkpoint at {path}"
    try:
        from .checkpoint import load_payload    # any optimizer backend's brain

        payload = load_payload(path, map_location="cpu", mmap=True)
    except Exception as error:  # noqa: BLE001 — whatever stops it loading is the answer
        return False, f"the checkpoint does not load: {type(error).__name__}: {error}"
    if not isinstance(payload, dict) or "model" not in payload:
        return False, "the checkpoint loads but holds no model"
    return True, f"the checkpoint loads ({len(payload['model'])} tensors)"


def memories_load(life: Path) -> List[str]:
    """What of the life's memories does not load (empty when all do): every people memory
    (``PeopleMemory.load``), every life memory (``LifeLog``), and every JSON file in a memory
    folder or beside the checkpoint."""
    problems: List[str] = []
    life = Path(life)
    for rel in people_folders(life):
        try:
            from brain.memory.people import PeopleMemory

            PeopleMemory.load(life / rel)
        except Exception as error:  # noqa: BLE001
            problems.append(f"{rel}: the people memory does not load ({type(error).__name__}: {error})")
    for rel, path in walk("life", life):
        if path.name == "meta.json" and path.parent.name == "lifelog":
            try:
                from brain.memory.lifelog import LifeLog

                LifeLog(path.parent, writable=False).close()
            except Exception as error:  # noqa: BLE001
                problems.append(f"{rel.rsplit('/', 1)[0]}: the life memory does not open ({type(error).__name__})")
        elif path.suffix == ".json" and path.is_file() and ("/memory/" in f"/{rel}" or "/checkpoints/" in f"/{rel}"):
            try:
                json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as error:
                problems.append(f"{rel}: not readable JSON ({error})")
    return problems


def loads(life: Path, checkpoint: str = f"{CLONE}/{CHECKPOINT}") -> Dict[str, Any]:
    """Whether what came back loads (``checkpoint_loads``, ``memories_load``): every file read as
    data only. ``./hbp trip home`` runs this step on its own, as the life's account (never root's),
    with no network and the copy mounted read-only. ``{"ok", "problems", "checkpoint"}``."""
    ok, said = checkpoint_loads(Path(life) / checkpoint)
    problems = ([] if ok else [said]) + memories_load(Path(life))
    return {"ok": not problems, "problems": problems, "checkpoint": said}


def verify_return(life: Path, record: Path, before: Dict[str, Any], checkpoint: str = f"{CLONE}/{CHECKPOINT}",
                  load: bool = True) -> Dict[str, Any]:
    """What came home, checked against what left (``before``: the ``trip.json`` it left with):
    the record's chain intact, held to the anchors it left with, and still through the row it
    left with (``chain_continues``); nothing that left
    missing (a temporary file or lock aside); the checkpoint loads; the memories load
    (``load``: the last two need NumPy and torch). ``{"ok", "problems", "chain", "missing",
    "changed", "added", "same"}``."""
    problems: List[str] = []
    ok, chain = chain_continues(record, before.get("head") or {}, before.get("anchors"))
    if not ok:
        problems.append(chain)
    missing, changed, added, same = [], 0, 0, 0
    for volume, root in (("life", Path(life)), ("record", Path(record))):
        then = (before.get("manifest") or {}).get(volume) or {}
        now = manifest(volume, root)
        for rel, digest in then.items():
            if rel not in now:
                if not transient(rel):
                    missing.append(f"{volume}/{rel}")
            elif now[rel] == digest:
                same += 1
            else:
                changed += 1
        added += len(set(now) - set(then))
    if missing:
        problems.append(f"{len(missing)} file(s) that left did not come back: {', '.join(missing[:8])}"
                        + (" ..." if len(missing) > 8 else ""))
    if load:
        ok, said = checkpoint_loads(Path(life) / checkpoint)
        if not ok:
            problems.append(said)
        problems += memories_load(Path(life))
    return {"ok": not problems, "problems": problems, "chain": chain, "missing": missing,
            "changed": changed, "added": added, "same": same}


# ------------------------------------------------------------------ the training stretch
def _until(text: str) -> Optional[dt.datetime]:
    """The stretch's end from an ISO time with its offset ("" for none: until stopped)."""
    if not text:
        return None
    when = dt.datetime.fromisoformat(text)
    if when.tzinfo is None:
        raise TripError(f"--until {text!r} needs its offset (an ISO time such as 2027-01-10T08:00:00+00:00)")
    return when


def stretch(host: str, until: Optional[dt.datetime], command: Sequence[str], record=None,
            window=None, clock: Optional[Callable[[], dt.datetime]] = None,
            run: Callable[[List[str]], int] = lambda words: subprocess.run(words).returncode,
            sleep: Callable[[float], None] = time.sleep, log: Callable[[str], None] = print,
            round_hours: float = ROUND_HOURS) -> int:
    """The training stretch on the rented machine, until ``until`` (None: until stopped). By
    day, rounds of the night's phases back to back (``command`` with ``--stretch`` and the
    round's own window: a night's length at most, ending ``NIGHT_GAP`` minutes before the house's
    night); inside the house's night (``window``, 01:00-05:00 on the house's clock by default),
    its real night (``command`` with the window: one night a night), then rest until it closes.
    Each round and night is said to the record (``record``: the writer, as the life) as a
    ``night`` report row, a round's ``accelerated``. Returns how many rounds ran."""
    from brain.agency.night import Window, house_clock, later_by, minutes_between

    window = window or Window()
    clock = clock or house_clock
    rounds = 0
    failed = 0

    def said(data: Dict[str, Any]) -> None:
        log(f"[trip] {data.get('stretch')}: {data.get('window')} exited {data.get('exit')}")
        if record is not None:
            record.event("night", {"phase": "report", "trip": host, **data})

    while True:
        now = clock()
        if until is not None and now >= until:
            break
        if window.contains(now):
            code = run([*command, "--window", str(window)])
            said({"stretch": "night", "window": str(window), "exit": code})
            rest = window.closes(now)
            if until is not None:
                rest = min(rest, until.astimezone(rest.tzinfo))
            sleep(max(minutes_between(clock(), rest) * 60.0, 1.0))
            continue
        opens = window.opens(now)
        end = min(later_by(now, round_hours * 60.0), later_by(opens, -NIGHT_GAP))
        if until is not None:
            end = min(end, until.astimezone(end.tzinfo))
        if minutes_between(now, end) < ROUND_MIN:
            wake = opens if until is None else min(opens, until.astimezone(opens.tzinfo))
            sleep(max(minutes_between(now, wake) * 60.0, 1.0))
            continue
        rounds += 1
        round_window = Window(now.strftime("%H:%M"), end.strftime("%H:%M"))
        started = time.monotonic()
        code = run([*command, "--stretch", "--window", str(round_window)])
        said({"stretch": "round", "round": rounds, "accelerated": True, "window": str(round_window), "exit": code})
        failed = failed + 1 if code != 0 else 0
        if code != 0 and time.monotonic() - started < 60.0:
            sleep(min(600.0 * failed, 3600.0))         # a round that fails at once: not a busy loop
    if record is not None:
        record.event("night", {"phase": "stretch", "trip": host, "rounds": rounds, "ended": "its end came"})
    return rounds


# ------------------------------------------------------------------ an infancy there
def infancy_command(days: int, life_args: str = "", checkpoint: str = CHECKPOINT,
                    more: Sequence[str] = ()) -> List[str]:
    """run_life.py's command line for a newborn's infancy on the rented machine: its own options
    (the life's ``LIFE_ARGS``, as at home), then its accelerated days, ``days`` of them, now, in the
    reference house (four copies of it at once, the caregiver's hand fading: ``run_life.py``), and
    nothing after them: it comes home to live its life there."""
    return [sys.executable, "run_life.py", "--world", "inprocess", "--checkpoint", checkpoint,
            *shlex.split(life_args or ""), "--accelerated-days", str(int(days)), "--grow-when", "now",
            "--only-grow", *more]


def infancy(host: str, command: Sequence[str], record=None,
            run: Callable[[List[str]], int] = lambda words: subprocess.run(words).returncode,
            log: Callable[[str], None] = print) -> int:
    """A newborn's infancy on the rented machine (``./hbp trip out --infancy``): ``command``
    (``infancy_command``) run once, its start and its end said to the record (``record``: the
    writer, as the life) as ``night`` rows of the trip, as a training stretch's rounds are.
    Returns its exit status."""
    if record is not None:
        record.event("night", {"phase": "infancy", "trip": host, "started": True})
    log(f"[trip] infancy: {' '.join(command)}")
    code = run(list(command))
    log(f"[trip] infancy exited {code}")
    if record is not None:
        record.event("night", {"phase": "infancy", "trip": host, "exit": code})
    return code


#: The share of the rented machine's largest GPU a teacher of its own may take on a trip
#: (``--teacher auto``); the rest is the brain's, and ``teacher_max_gb`` holds the teacher to it
#: (one that would not fit is refused with a reason, never given the brain's memory). On a machine
#: of several cards the teacher has a card of its own (``trip_cards``), less ``CARD_HEADROOM`` and
#: what the senses take there.
TEACHER_SHARE = 0.3
CARD_HEADROOM = 0.10
#: The senses' frozen encoders in fp16 on a rented card, with their CUDA context, GB (DINOv2-B,
#: Whisper's encoder, the speaker model: ``brain/machines.py``'s 16 GB plan; an estimate).
SENSES_GB = 4.0


def trip_cards(count: int) -> Dict[int, List[str]]:
    """What each of a rented machine's ``count`` cards holds on a trip (one machine: its cards share
    its own fast link). **Every card gives the brain room**: it spans them all, a stage a card
    (``brain/regionparallel/cards.py``), card 0 the life's (``cuda`` as it names it). The teacher
    (``TEACHER_SHARE`` of a card at most) and the senses' encoders (their standby in the life:
    ``brain/regionparallel/launch.py``) share the last card with the brain's last stage, which is
    counted at what they leave free; on a machine of one card they share card 0. They take a card
    of their own only where the brain's stage beside them would hold less than one layer (then it
    is worth more to them: ``brain/growth/cards.py``, ``HELPER_MOVES``)."""
    count = max(int(count), 1)
    if count == 1:
        return {0: ["brain", "teacher", "senses"]}
    return {**{i: ["brain"] for i in range(count - 1)}, count - 1: ["brain", "teacher", "senses"]}


def card_sizes() -> List[float]:
    """This machine's cards' memory, GB, by index as torch numbers them; [] without torch or a GPU."""
    try:
        import torch

        return [torch.cuda.get_device_properties(i).total_memory / 1e9 for i in range(torch.cuda.device_count())]
    except Exception:  # noqa: BLE001 — no torch, no GPU: no cards
        return []


def trip_teacher(choice: str = "auto", share: float = TEACHER_SHARE,
                 gpu_gb: Optional[float] = None, cards: Optional[Sequence[float]] = None
                 ) -> Tuple[Dict[str, str], str]:
    """The environment that gives the life on the rented machine a teacher there
    (``HBP_TEACHER_HERE``: read by ``LifespanTrainer`` in every process the trip starts, never
    written into its config, so the teacher it has at home is the one it comes home with), and
    what was chosen in words. Its teacher at home is on a GPU PC of the house, out of reach on a
    trip, so without one its nights there would read without distillation. ``choice``: ``auto``
    (the largest of the family that fits its room: ``brain/teachers.py``, ``largest_teacher``; the
    family's chat models share the brain's vocabulary), ``home`` (none: its own setting), or a
    model of the family. Its room: on a machine of one card ``share`` of it (``gpu_gb``, else the
    largest measured there); of several (``cards``, GB each, else measured there), ``share`` of the
    last card, beside the brain's last stage and the senses (``trip_cards``), and it loads there
    (``brain/core/backend.py`` ``OPEN_CORE_DEVICE``): every card gives the brain room."""
    from brain import teachers
    from brain.core.backend import OPEN_CORE_DEVICE
    from brain.training import TEACHER_HERE, TEACHER_HERE_GB

    if choice in ("home", "none", ""):
        return {}, "its own setting (its teacher at home is out of reach)"
    sizes = [float(c) for c in (cards if cards is not None else ([gpu_gb] if gpu_gb is not None else card_sizes()))]
    own = len(sizes) >= 2
    if own:
        # The last card, beside the brain's last stage there (``trip_cards``): ``share`` of it at most.
        last = len(sizes) - 1
        room = sizes[last] * share
        where = f"card {last}, beside the brain's stage there ({sizes[last]:.0f} GB card, the senses beside it too)"
    else:
        room = max(sizes, default=0.0) * share
        where = f"at most {room:.1f} GB of its largest GPU"
    if choice == "auto":
        chosen = teachers.largest_teacher(room, headroom=0.0)
        if chosen is None:
            return {}, (f"none fits {room:.1f} GB" + (f" ({share:.0%} of its largest GPU, {max(sizes, default=0):.0f} GB)"
                                                       if not own else f" of {where}"))
        name = chosen.name
    else:
        if teachers.member(choice) is None:
            raise TripError(f"--teacher {choice}: not a chat model of the family "
                            f"({', '.join(m.name for m in teachers.FAMILY)})")
        name = choice
    env = {TEACHER_HERE: name}
    if room > 0:
        env[TEACHER_HERE_GB] = f"{room:.1f}"
    if own:
        env[OPEN_CORE_DEVICE] = f"cuda:{len(sizes) - 1}"
        return env, (f"{name} in 4-bit on {where}, at most {room:.1f} GB: every card gives the brain room, "
                     f"this one what the teacher leaves")
    return env, f"{name} in 4-bit beside it, {where}"


def trip_senses(cards: Optional[Sequence[float]] = None) -> Tuple[Dict[str, str], str]:
    """The environment that gives the life on the rented machine its senses there: its feature hosts
    are at home, out of reach, so the life encodes them itself (its standby,
    ``brain/regionparallel/launch.py`` ``STANDBY_ENV``), on the card ``trip_cards`` gives them (card 0,
    the brain's, on a machine of one card; the last card, on several), else its CPU; and what that is in
    words."""
    from brain.regionparallel.launch import STANDBY_ENV

    count = len(cards if cards is not None else card_sizes())
    if not count:
        return {STANDBY_ENV: "cpu"}, "the senses' encoders on its CPU (no GPU here)"
    index = next(i for i, parts in trip_cards(count).items() if "senses" in parts)
    return ({STANDBY_ENV: f"cuda:{index}"},
            f"the senses' encoders on card {index}" + (" beside the brain" if index == 0 else
                                                       ", beside the teacher and the brain's last stage"))


def said_cards(teacher: str = "auto", cards: Optional[Sequence[float]] = None,
               log: Callable[[str], None] = print) -> Dict[str, str]:
    """The rented machine's cards put to work for every process the trip starts (``trip_cards``): its
    teacher (``trip_teacher``) and its senses (``trip_senses``) in this process's environment, each
    said; returns what was set. ``cards``: each card's GB (measured here when not given)."""
    sizes = list(cards) if cards is not None else card_sizes()
    taught, said = trip_teacher(teacher, cards=sizes or None)
    sensed, felt = trip_senses(sizes)
    os.environ.update(taught)
    os.environ.update(sensed)
    log(f"[trip] {len(sizes)} card(s) here: " + "; ".join(
        f"card {i}: {', '.join(parts) or 'nothing'}" for i, parts in sorted(trip_cards(len(sizes) or 1).items())))
    log(f"[trip] its teacher there: {said}")
    log(f"[trip] its senses there: {felt}")
    return {**taught, **sensed}


def night_command(checkpoint: str = CHECKPOINT, state: str = STATE, journal: str = JOURNAL,
                  more: Sequence[str] = ()) -> List[str]:
    """night.py's command line for a round on the life's checkpoint, mind state and journal, its
    code left as it is (the gate's sandbox stays home)."""
    return [sys.executable, "night.py", "--checkpoint", checkpoint, "--state", state, "--corpora", "corpora",
            "--journal", journal, "--self-change", "off", "--self-approve-tools", "off", *more]


# ------------------------------------------------------------------ the command line
def _owner(text: str) -> Optional[Tuple[int, int]]:
    """``UID:GID`` as numbers (None for "")."""
    if not text:
        return None
    uid, _, gid = text.partition(":")
    return int(uid), int(gid or uid)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The steps ./hbp runs in the containers (the module docstring). Prints what each did as one
    JSON line; returns 0, or 1 when a check failed or a step could not be done."""
    parser = argparse.ArgumentParser(prog="python -m brain.trip", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)
    for name in ("plan", "pack", "land", "verify", "loads", "put-back", "swap"):
        step = sub.add_parser(name)
        step.add_argument("--life", type=Path, required=name != "land")
        step.add_argument("--record", type=Path, default=None)
        step.add_argument("--owner", default="", help="UID:GID: whose the files it writes are")
        if name in ("plan", "pack"):
            step.add_argument("--include-all-biometrics", dest="include_all",
                              action="store_true", help="hold nobody's voice and face back (the owner's word)")
        if name == "pack":
            step.add_argument("--coming-home", action="store_true",
                              help="the way home: nothing is held back (what was held back never left)")
            step.add_argument("--out", type=Path, required=True)
            step.add_argument("--held", type=Path, default=None)
            step.add_argument("--about", default="", help="what ./hbp says of the trip (JSON)")
            step.add_argument("--volumes", default="life,record")
        if name in ("land", "verify"):
            step.add_argument("--pack", type=Path, required=True)
        if name == "land":
            step.add_argument("--volumes", default="life,record")
        if name in ("verify", "loads"):
            step.add_argument("--checkpoint", default=f"{CLONE}/{CHECKPOINT}")
        if name == "verify":
            step.add_argument("--no-load", action="store_true",
                              help="leave the checkpoint and the memories to the loads step (as the life's account)")
        if name == "put-back":
            step.add_argument("--held", type=Path, required=True)
        if name == "swap":
            step.add_argument("--from-life", type=Path, required=True, help="the checked copy of the life's home")
            step.add_argument("--from-record", type=Path, required=True, help="the checked copy of the record")
    st = sub.add_parser("stretch")
    st.add_argument("--host", required=True)
    st.add_argument("--until", default="", help="an ISO time with its offset; default: until stopped")
    st.add_argument("--window", default=os.environ.get("HBP_NIGHT_WINDOW") or "01:00-05:00")
    st.add_argument("--socket", default=None, help="the record's writer (default $HBP_RECORD_SOCKET)")
    st.add_argument("--no-wait", action="store_true", help="exit when the stretch ends (default: wait, its "
                                                          "container kept, until ./hbp trip home stops it)")
    st.add_argument("--teacher", default="auto", help="its teacher there: auto (the largest of the family that "
                                                       "fits a share of its GPU), home (its own setting), or a model")
    st.add_argument("more", nargs="*", help="more for night.py (after --)")
    inf = sub.add_parser("infancy")
    inf.add_argument("--host", required=True)
    inf.add_argument("--days", type=int, default=2, help="its accelerated days there")
    inf.add_argument("--socket", default=None, help="the record's writer (default $HBP_RECORD_SOCKET)")
    inf.add_argument("--no-wait", action="store_true", help="exit when its infancy is over (default: wait, its "
                                                            "container kept, until ./hbp trip home stops it)")
    inf.add_argument("--teacher", default="auto", help="its teacher there (as stretch's)")
    inf.add_argument("more", nargs="*", help="more for run_life.py (after --)")
    args = parser.parse_args(argv)
    try:
        if args.step == "plan":
            print(json.dumps(public(plan(args.life, args.record, args.include_all))))
        elif args.step == "pack":
            the_plan = ({"held": [], "unconsented": []} if args.coming_home
                        else plan(args.life, args.record, args.include_all))
            info = pack(args.life, args.record, args.out, the_plan, held=args.held, owner=_owner(args.owner),
                        about=json.loads(args.about) if args.about else None,
                        volumes=[v for v in args.volumes.split(",") if v])
            print(json.dumps({"head": info.get("head"), "plan": info["plan"],
                              "files": {v: len(m) for v, m in info["manifest"].items()}}))
        elif args.step == "land":
            roots = {"life": args.life, "record": args.record}
            print(json.dumps({v: land(args.pack, v, roots[v]) for v in args.volumes.split(",") if v}))
        elif args.step == "verify":
            before = json.loads((args.pack / TRIP_FILE).read_text(encoding="utf-8"))
            verdict = verify_return(args.life, args.record, before, checkpoint=args.checkpoint,
                                    load=not args.no_load)
            print(json.dumps(verdict))
            return 0 if verdict["ok"] else 1
        elif args.step == "loads":
            verdict = loads(args.life, checkpoint=args.checkpoint)
            print(json.dumps(verdict))
            return 0 if verdict["ok"] else 1
        elif args.step == "put-back":
            print(json.dumps(put_back(args.held, args.life)))
        elif args.step == "swap":
            problems = room_for([("life", args.from_life, args.life), ("record", args.from_record, args.record)])
            if problems:                     # both or neither: never a life without its record
                raise TripError("; ".join(problems))
            print(json.dumps({"life": swap_in("life", args.from_life, args.life),
                              "record": swap_in("record", args.from_record, args.record)}))
        elif args.step == "stretch":
            from brain.agency.night import Window
            from brain.research.recorder import open_writer, writer_socket

            record = open_writer(socket_path=args.socket) if writer_socket(args.socket) else None
            said_cards(args.teacher, log=lambda line: print(line, flush=True))   # every night.py reads them
            try:
                rounds = stretch(args.host, _until(args.until), night_command(more=args.more), record=record,
                                 window=Window.parse(args.window))
            finally:
                if record is not None:
                    record.close()
            print(json.dumps({"rounds": rounds}), flush=True)
            while not args.no_wait:              # its stretch is over: it waits to be brought home
                time.sleep(3600)
        elif args.step == "infancy":
            from brain.research.recorder import open_writer, writer_socket

            record = open_writer(socket_path=args.socket) if writer_socket(args.socket) else None
            said_cards(args.teacher, log=lambda line: print(line, flush=True))     # run_life.py reads them
            try:
                code = infancy(args.host, infancy_command(args.days, os.environ.get("LIFE_ARGS", ""),
                                                          more=args.more), record=record)
            finally:
                if record is not None:
                    record.close()
            print(json.dumps({"infancy": code}), flush=True)
            while not args.no_wait:              # grown up: it waits to be brought home
                time.sleep(3600)
    except (TripError, OSError, ValueError) as error:
        print(json.dumps({"error": str(error)}))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
