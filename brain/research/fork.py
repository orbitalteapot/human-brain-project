"""A fork: a copy of the life, to experiment on without touching the life.

    experiment = Experiment.create(Source.of(checkpoint="checkpoints/life.pt"))
    run = experiment.new_run()             # the run lives in the copy (runs/<n>/)
    ... live it (``ForkLife``), measure it, write its record ...

``experiments/<id>/`` (never committed; the experiments' folder is ``--experiments``, else
``$HBP_EXPERIMENTS``, else ``experiments/`` where the runner runs: the life's clone, on the
Spark with its own accounts) holds::

    experiment.json     where it came from: every file copied, its size and fingerprint, when,
                        what was left out, and how current the copy is (``snapshot``)
    summary.json        each run: its protocol, when, its record's head, where it was deposited
    fork/               the copy (kept forks only, never written after it is made)
      checkpoints/      the checkpoint (without what only training reads) and what is kept
                        beside it (<name>.*: its config, autobiography, tuning, identity,
                        mind, diary; not its logs, not older generations)
      state/            the mind state, its episodes and entities, and memory/ (the life memory)
      journal/          what it learned by being told (the journal's folder)
      workspace/tools/  the tools it wrote and the owner approved
    runs/<n>/           the copy a run lives in (the same layout); deleted when the run ends
    research/           the experiment's own record (``brain/research/record.py``)

**A fork never writes to the life.** Every file is read from the life's paths once, by
copying, and nothing in a fork is opened there again: the copy is what the forked life
loads, saves and remembers into. The experiment's record is its own; its provenance names
the source checkpoint's fingerprint. Copies keep their modification times, so the copied
checkpoint is as old as its source (``Mind.load`` compares the Mind's file with it).

**Copied once, and only what a fork needs** (``Source.files``). A fork has no night and
never trains: the checkpoint is copied without its optimizer state and EMA target
(``TRAINING_STATE``: most of the file, 31-73 GB of a ~40-100 GB checkpoint on the Spark)
unless the protocol trains (``trains = true``); the logs beside it (``<name>.*.jsonl``
and their rotated days, read only by its nights) and the night trainer's episodic ring
(``<name>.episodes``) are left out. Where the disk can (btrfs, XFS) a file is a reflink:
its blocks are shared and copied on write, so neither side writes through to the other.
A fork is made for one run unless it is kept: that run lives in the copy itself
(``fork/`` becomes ``runs/1/``), so nothing is copied twice.

**Kept forks** (``keep``: ``keep = true`` in the protocol, or ``--keep``) are copies to run
on again (``--experiment``): each run starts from the same ``fork/``, so the same protocol
run twice on one fork starts twice from the same state (and, with its seeds fixed, in the
reference world, gives the same results). A run shares with ``fork/`` by a hard link only
what the forked life never writes in place (``SHARED``: the weights, which it never
writes, and the stores it replaces by renaming a new file over them); those are made
read-only in ``fork/``, so nothing writes through the link. What grows in place (the
lifelog, the moment vectors, the journal) is copied for each run.

**Nothing of the copy outlives what it is for.** When a run ends and its rows are safe
(its record verifies and, with a record's writer, reached the research side with that
head: ``ForkTarget``), the copy it lived in is deleted; its record, ``experiment.json``
and ``summary.json`` stay, and ``summary.json`` says what ran and what was freed. Of the
kept forks only the newest ``KEEP_FORKS`` keep ``fork/``; ``prune`` frees older ones, and
copies a run left behind (its rows were not safe, or it crashed). An experiment with a run
still going is never freed.

**Its record reaches the research side** (``deposit``): on the Spark with its own accounts
a fork runs as the life's account, so its record is in the life's folder, where neither
researchers nor the research page can read it. When a run ends its finished record — the
record only, never the copy of the memory — is sent through the record's writer
(``$HBP_RECORD_SOCKET``, ``brain/research/recorder.py``, ``deposit``), which checks its
chain, keeps it in ``<record>/experiments/<id>/`` (readable by the record's readers'
group, as the record is), refuses one that does not continue what it kept before, and
writes an ``experiment.deposit`` row in the life's record naming its head.
``python -m brain.research.fork deposit ID`` sends one again (one made before, or while
the writer was down).
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import shutil
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .record import fingerprint, provenance, write_atomically

#: Where experiments are kept unless told otherwise (relative to the repository; gitignored).
EXPERIMENTS = Path("experiments")
#: The environment variable that names the experiments' folder instead.
EXPERIMENTS_ENV = "HBP_EXPERIMENTS"
#: Kept experiments that keep their copy of the life (``fork/``), the newest first.
KEEP_FORKS = 2
#: What of an experiment's record is deposited (relative to its ``research/``).
RECORD_FILES = ("days/*.jsonl", "sessions/*.json", "head.json", "alerts.jsonl")
#: Bytes of a file sent to the record's writer in one request (base64 makes it 4/3).
CHUNK = 512 * 1024
#: What only training reads in a brain checkpoint (``LifespanTrainer.save``): the
#: optimizer's moments, its schedule and loss scale, and the EMA target. The forked life
#: loads ``model`` alone (``live_in_world.Living``) and has no night, so a fork's copy
#: leaves these out unless its protocol trains (``trains = true``).
TRAINING_STATE = ("optimizer", "scheduler", "scaler", "target")
#: What a run of a kept fork shares with ``fork/`` by a hard link, by the end of its name:
#: files the forked life never writes (the weights) or only replaces by renaming a new
#: file over them (``MindState.save``, ``EpisodicStore.save``, ``EntityStore.save``,
#: ``Mind.save``). Nothing else is linked: the lifelog and the moment vectors grow in place.
SHARED = (".state", ".episodes", ".entities", ".mind.pt")
#: Linux's ioctl that makes ``dst`` share ``src``'s blocks, copied on write (a reflink).
FICLONE = 0x40049409
#: Seconds a fork made for one run is left alone by ``prune`` before its run has begun.
FRESH = 3600.0
#: How current a fork's copy of the life is (``experiment.json``'s ``snapshot``): the
#: running life saved itself when asked, just before the copy; or the copy is of what it
#: saved last (at the night's end, or when it stopped), and ``why`` says why.
SAVED, LAST_SAVE = "saved on request", "last save"


def default_experiments() -> Path:
    """The experiments' folder: ``$HBP_EXPERIMENTS``, else ``experiments`` (here)."""
    return Path(os.environ.get(EXPERIMENTS_ENV, "").strip() or EXPERIMENTS)


@dataclass
class Source:
    """The life's files: the checkpoint, the mind state (its life memory beside it), the
    journal and the workspace — as ``live_in_world.py`` and ``night.py`` load them."""

    checkpoint: Path
    state: Path
    journal: Path
    workspace: Path

    @classmethod
    def of(cls, checkpoint="checkpoints/life.pt", state=None, journal=None, workspace=None) -> "Source":
        """The life's files from the command line's paths: the mind state defaults to
        ``world.state`` beside the checkpoint, the journal and workspace to the life's usual
        places."""
        checkpoint = Path(checkpoint)
        return cls(checkpoint=checkpoint,
                   state=Path(state) if state else checkpoint.parent / "world.state",
                   journal=Path(journal) if journal else Path("corpora/text/learned/journal.txt"),
                   workspace=Path(workspace) if workspace else Path("workspace"))

    def files(self) -> List[Tuple[Path, str]]:
        """Every file a fork needs, as (where it is, where it goes under ``fork/``): the
        checkpoint and what is kept beside it but its logs and the night's ring
        (``left_out``), the mind state with its stores and life memory, the journal's
        folder, the tools it wrote."""
        out: List[Tuple[Path, str]] = []
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"no checkpoint at {self.checkpoint}: nothing to fork")
        out.append((self.checkpoint, f"checkpoints/{self.checkpoint.name}"))
        for path in sorted(self.checkpoint.parent.glob(self.checkpoint.name + ".*")):
            if path.is_file() and _beside(self.checkpoint.name, path.name) \
                    and not _left_out(self.checkpoint.name, path.name):
                out.append((path, f"checkpoints/{path.name}"))
        state = self.state
        for path in (state, state.with_suffix(".episodes"), state.with_suffix(".entities")):
            if path.is_file():
                out.append((path, f"state/{path.name}"))
        out += _tree(state.parent / "memory", "state/memory")
        if self.journal.parent.is_dir():
            for path in sorted(self.journal.parent.iterdir()):
                if path.is_file() and not path.name.endswith((".tmp", ".partial")):
                    out.append((path, f"journal/{path.name}"))
        out += _tree(self.workspace / "tools", "workspace/tools")
        return out

    def left_out(self) -> List[Tuple[Path, str]]:
        """What is kept beside the checkpoint that a fork does not need, and why."""
        out = []
        for path in sorted(self.checkpoint.parent.glob(self.checkpoint.name + ".*")):
            if path.is_file() and _beside(self.checkpoint.name, path.name):
                why = _left_out(self.checkpoint.name, path.name)
                if why:
                    out.append((path, why))
        return out

    def describe(self) -> Dict[str, str]:
        """The four paths as text, for ``experiment.json``."""
        return {k: str(getattr(self, k)) for k in ("checkpoint", "state", "journal", "workspace")}


def _beside(name: str, other: str) -> bool:
    """A file kept beside the checkpoint, not an older generation of it (``.1``, ``.2``)
    nor a save in progress."""
    rest = other[len(name) + 1:]
    head = rest.split(".", 1)[0]
    return not head.isdigit() and not rest.endswith((".tmp", ".partial")) and rest != "lock"


def _left_out(name: str, other: str) -> str:
    """Why a file beside the checkpoint is not copied into a fork ("" when it is): its logs
    (``<name>.decisions.jsonl``, ``.thoughts.jsonl``, ... and their rotated days), which
    only its nights read, and the night trainer's episodic ring (``<name>.episodes``). The
    diary (``.diary.jsonl``) is its memory of its days, not a log: it is copied."""
    rest = other[len(name) + 1:]
    if rest == "episodes":
        return "the night trainer's episodic ring (a fork has no night)"
    if ".jsonl" in rest and not rest.startswith("diary."):
        return "a log (read only by its nights)"
    return ""


def _tree(root: Path, under: str) -> List[Tuple[Path, str]]:
    if not root.is_dir():
        return []
    return [(path, f"{under}/{path.relative_to(root).as_posix()}")
            for path in sorted(root.rglob("*")) if path.is_file()]


def _clone(source: Path, target: Path) -> str:
    """``source`` copied to ``target`` with its times: a reflink where the disk can make one
    (btrfs, XFS: the blocks are shared and copied on write, so neither side can write
    through to the other), else a copy of the bytes. Returns ``reflink`` or ``copy``."""
    import fcntl

    try:
        with open(source, "rb") as src, open(target, "wb") as dst:
            fcntl.ioctl(dst.fileno(), FICLONE, src.fileno())
        shutil.copystat(source, target)
        return "reflink"
    except OSError:
        pass
    shutil.copy2(source, target)
    return "copy"


def _slim_checkpoint(source: Path, target: Path) -> List[str]:
    """``source`` written to ``target`` without what only training reads
    (``TRAINING_STATE``), with its times (a fork's ``Mind.load`` compares the Mind's file
    with the checkpoint's time). Read memory-mapped: only what is kept is read. Returns
    what was left out; a checkpoint with none of it (or not of that kind) is cloned whole."""
    import torch

    try:
        from ..checkpoint import load_payload    # any optimizer backend's brain
        payload = load_payload(source, map_location="cpu", mmap=True)
    except Exception:  # noqa: BLE001 — not a checkpoint torch can map: copied whole
        payload = None
    left = [key for key in TRAINING_STATE if isinstance(payload, dict) and key in payload]
    if not left:
        del payload
        _clone(source, target)
        return []
    partial = target.with_name(target.name + ".partial")
    torch.save({k: v for k, v in payload.items() if k not in TRAINING_STATE}, partial)
    del payload
    os.replace(partial, target)
    shutil.copystat(source, target)
    return left


def _shared(relative: str, weights: str) -> bool:
    """Whether a run of a kept fork may share this file with ``fork/`` (``SHARED``)."""
    return relative == weights or relative.endswith(SHARED)


def _bytes(folder: Path) -> int:
    """Bytes on disk under ``folder``, each file once however many links it has."""
    seen, total = set(), 0
    if not folder.exists():
        return 0
    for path in folder.rglob("*"):
        try:
            info = path.lstat()
        except OSError:
            continue
        if path.is_symlink() or not path.is_file() or (info.st_dev, info.st_ino) in seen:
            continue
        seen.add((info.st_dev, info.st_ino))
        total += info.st_size
    return total


@dataclass
class Run:
    """One run's working copy (``runs/<n>/``) and the paths a life loads from it."""

    experiment: "Experiment"
    number: int
    root: Path

    def path(self, kind: str) -> Path:
        """Where file ``kind`` (``checkpoint``, ``state``, ``journal``) is in this run's
        copy, by the experiment's layout."""
        info = self.experiment.info["layout"]
        return self.root / info[kind]

    @property
    def checkpoint(self) -> Path:
        """The run's copy of the checkpoint."""
        return self.path("checkpoint")

    @property
    def state(self) -> Path:
        """The run's copy of the mind state."""
        return self.path("state")

    @property
    def journal(self) -> Path:
        """The run's copy of the journal."""
        return self.path("journal")

    @property
    def workspace(self) -> Path:
        """The run's workspace (its tools)."""
        return self.root / "workspace"

    @property
    def scratch(self) -> Path:
        """The run's folder for temporary files (made when first asked for)."""
        path = self.root / "tmp"
        path.mkdir(parents=True, exist_ok=True)
        return path


class Experiment:
    """``experiments/<id>/``: a fork of the life and its runs (see the module)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.info: Dict[str, Any] = json.loads((self.root / "experiment.json").read_text())

    @property
    def id(self) -> str:
        """The experiment's id."""
        return self.info["id"]

    @property
    def fork(self) -> Path:
        """The folder holding its copy of the life (``fork/``)."""
        return self.root / "fork"

    @property
    def research(self) -> Path:
        """The experiment's own record (``research/``)."""
        return self.root / "research"

    @property
    def source_fingerprint(self) -> Optional[str]:
        """The fingerprint of the checkpoint it was forked from."""
        return self.info["source"].get("checkpoint_fingerprint")

    def provenance(self) -> Dict[str, Any]:
        """What a row measured on this fork came from: the code now, the source, and how
        current the copy was (``snapshot``: ``saved on request`` or ``last save``)."""
        return {**provenance(), "fork": True, "experiment": self.id,
                "source_checkpoint": self.info["source"]["checkpoint"],
                "checkpoint_fingerprint": self.source_fingerprint,
                "forked": self.info["created"],
                "snapshot": (self.info.get("snapshot") or {}).get("how", LAST_SAVE)}

    # ------------------------------------------------------------ making one
    @classmethod
    def create(cls, source: Source, root: Optional[os.PathLike] = None, ident: Optional[str] = None,
               label: str = "", log=print, *, keep: bool = False, trains: bool = False,
               snapshot: Optional[Dict[str, Any]] = None) -> "Experiment":
        """Copy what a fork needs of the life into a new ``<root>/<id>/fork/`` (``root``:
        default ``default_experiments()``), once (``Source.files``; the checkpoint without
        ``TRAINING_STATE`` unless ``trains``). Reads the life's files, writes only under
        the experiment. ``keep``: a copy to run on again (else it serves one run and goes
        when that run's rows are safe). ``snapshot``: how current the life's files are
        (``targets.life_snapshot``: saved on request just before, or its last save, and
        why); kept in ``experiment.json`` and said in the experiment's rows."""
        root = default_experiments() if root is None else root
        files = source.files()
        when = dt.datetime.now(dt.timezone.utc)
        ident = ident or f"{_slug(label) or 'fork'}-{when.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
        home = Path(root) / ident
        if home.exists():
            raise FileExistsError(f"experiment {ident} exists already ({home})")
        live = {_real(source.checkpoint.parent), _real(source.state.parent)}
        if any(_real(home).is_relative_to(p) for p in live if p != Path("/")):
            raise ValueError(f"{home} is inside the life's own folder: experiments are kept apart")
        fork = home / "fork"
        fork.mkdir(parents=True)
        source_print = fingerprint(source.checkpoint)
        weights = f"checkpoints/{source.checkpoint.name}"
        copied, ways = [], {"reflink": 0, "copy": 0}
        total = life = 0
        without: List[str] = []
        for path, relative in files:
            target = fork / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                size = path.stat().st_size
                if relative == weights and not trains:
                    without = _slim_checkpoint(path, target)
                else:
                    ways[_clone(path, target)] += 1
            except FileNotFoundError:            # gone while copying (a save replaced it)
                continue
            life += size
            total += target.stat().st_size
            copied.append({"from": str(path), "to": relative, "bytes": target.stat().st_size})
        skipped = [{"from": str(path), "bytes": path.stat().st_size, "why": why}
                   for path, why in source.left_out() if path.exists()]
        life += sum(entry["bytes"] for entry in skipped)
        saved_at = source.state.stat().st_mtime if source.state.is_file() else None
        snapshot = {**(snapshot or {"how": LAST_SAVE, "why": "the running life was not asked to save"}),
                    "state_saved": (dt.datetime.fromtimestamp(saved_at, dt.timezone.utc)
                                    .isoformat(timespec="seconds") if saved_at else None)}
        log(f"[fork] copied {len(copied)} files, {total / 1e6:.1f} MB of the life's {life / 1e6:.1f} MB "
            f"({'the checkpoint without ' + ', '.join(without) + '; ' if without else ''}"
            f"{len(skipped)} file(s) a fork does not need left out"
            f"{'; ' + str(ways['reflink']) + ' reflinked' if ways['reflink'] else ''}), from "
            f"{source.checkpoint} into {fork}: the life "
            f"{'as it saved itself for the fork' if snapshot['how'] == SAVED else 'as of its last save'}")
        info = {
            "id": ident, "label": label, "created": when.isoformat(timespec="seconds"),
            "created_t": when.timestamp(),
            "source": {**source.describe(), "checkpoint_fingerprint": source_print,
                       "checkpoint_bytes": source.checkpoint.stat().st_size},
            "layout": {"checkpoint": weights,
                       "state": f"state/{source.state.name}",
                       "journal": f"journal/{source.journal.name}"},
            "files": copied, "bytes": total, "runs": 0, "keep": bool(keep), "trains": bool(trains),
            "copy": {"bytes": total, "life_bytes": life, "checkpoint_without": without,
                     "left_out": skipped, "reflinked": ways["reflink"]},
            "snapshot": snapshot,
        }
        _write_json(home / "experiment.json", info)
        (home / "research").mkdir()
        (home / "runs").mkdir()
        return cls(home)

    @classmethod
    def open(cls, ident: str, root: Optional[os.PathLike] = None) -> "Experiment":
        """The experiment ``ident`` in ``root`` (default the experiments' folder);
        ``FileNotFoundError`` if there is none."""
        root = default_experiments() if root is None else root
        home = Path(root) / ident
        if not (home / "experiment.json").exists():
            raise FileNotFoundError(f"no experiment {ident} in {root}")
        return cls(home)

    @property
    def keep(self) -> bool:
        """Whether its copy is kept to run on again (an experiment made before forks were
        made for one run counts as kept: ``prune`` frees it in its turn)."""
        return bool(self.info.get("keep", True))

    @property
    def kept(self) -> bool:
        """Whether it still has its copy of the life (``fork/``) to run on."""
        return self.fork.is_dir()

    def copies(self) -> List[Path]:
        """Every copy of the life it holds: ``fork/`` and each ``runs/<n>/``."""
        runs = self.root / "runs"
        found = [self.fork] if self.fork.is_dir() else []
        return found + (sorted(p for p in runs.iterdir() if p.is_dir()) if runs.is_dir() else [])

    def running(self) -> List[int]:
        """Runs whose process is still alive (``runs/<n>/.running`` names it; 0: one taking
        the copy made for it, ``fork/.running``)."""
        out = []
        for marker in [self.fork / ".running", *sorted((self.root / "runs").glob("*/.running"))]:
            if not marker.is_file():
                continue
            try:
                said = json.loads(marker.read_text())
                pid = int(said.get("pid") or 0)
            except (OSError, ValueError, AttributeError, TypeError):
                said, pid = {}, 0
            if pid and _alive(pid, said.get("boot"), said.get("started")):
                out.append(int(marker.parent.name) if marker.parent.name.isdigit() else 0)
        return out

    def new_run(self) -> Run:
        """The copy a run lives in: ``runs/<n>/``. A fork made for one run gives it its
        copy itself (``fork/`` renamed: nothing is copied again). A kept fork gives each
        run a fresh copy: what the forked life never writes in place (``SHARED``) shared
        by a hard link and made read-only in ``fork/``, so nothing writes through it; the
        rest reflinked where the disk can, else copied."""
        if not self.kept:
            raise FileNotFoundError(f"experiment {self.id} no longer has its copy of the life (it was made "
                                    f"for one run, or freed: only the newest {KEEP_FORKS} kept forks keep "
                                    f"one; its record stays): run the protocol on a new fork")
        runs = self.root / "runs"
        runs.mkdir(exist_ok=True)
        number = 1 + max([int(self.info.get("runs") or 0),        # numbers go on after a run's copy went
                          *(int(p.name) for p in runs.iterdir() if p.name.isdigit())])
        home = runs / str(number)
        # The process by its id, and by what a reused id cannot share: the machine's boot and
        # when the process started (``_alive``).
        marker = json.dumps({"pid": os.getpid(), "since": time.time(), "boot": _boot_id(),
                             "started": _started(os.getpid())})
        if not self.keep:
            (self.fork / ".running").write_text(marker)           # it goes with the copy
            os.rename(self.fork, home)
        else:
            home.mkdir(parents=True)
            (home / ".running").write_text(marker)
            weights = self.info["layout"]["checkpoint"]
            for path in sorted(self.fork.rglob("*")):
                if not path.is_file() or path.is_symlink():
                    continue
                relative = path.relative_to(self.fork).as_posix()
                target = home / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if _shared(relative, weights):
                    try:
                        os.chmod(path, path.stat().st_mode & ~0o222)
                        os.link(path, target)
                        continue
                    except OSError:
                        pass
                _clone(path, target)
        for folder in ("workspace/tools", "journal", "state", "checkpoints"):
            (home / folder).mkdir(parents=True, exist_ok=True)
        self.info["runs"] = number
        _write_json(self.root / "experiment.json", self.info)
        return Run(self, number, home)

    # ------------------------------------------------------------ after a run
    @property
    def summary_path(self) -> Path:
        """Its ``summary.json``: what each run was and where its record went."""
        return self.root / "summary.json"

    def summary(self) -> Dict[str, Any]:
        """Its ``summary.json`` as a dict (empty but for its id when there is none or it
        does not parse)."""
        try:
            out = json.loads(self.summary_path.read_text())
        except (OSError, ValueError):
            out = {}
        if not isinstance(out, dict):
            out = {}
        out.setdefault("id", self.id)
        out.setdefault("label", self.info.get("label", ""))
        out.setdefault("created", self.info.get("created", ""))
        out.setdefault("source", {k: self.info["source"].get(k) for k in
                                  ("checkpoint", "checkpoint_fingerprint", "checkpoint_bytes")})
        out.setdefault("runs", [])
        return out

    def note(self, **values: Any) -> Dict[str, Any]:
        """Set ``values`` in ``summary.json`` (top level)."""
        summary = self.summary()
        summary.update(values)
        _write_json(self.summary_path, summary)
        return summary

    def finish_run(self, run: Run, entry: Optional[Dict[str, Any]] = None, remove: bool = True) -> Dict[str, Any]:
        """A run has ended: its line in ``summary.json``, then (``remove``) the copy it
        lived in goes (the record is the experiment's, kept). Kept (``remove=False``), it
        is no longer marked running: ``prune`` may free it."""
        summary = self.summary()
        summary["runs"] = [r for r in summary["runs"] if r.get("run") != run.number]
        summary["runs"].append({"run": run.number, "ended": dt.datetime.now(dt.timezone.utc)
                                .isoformat(timespec="seconds"), **(entry or {})})
        _write_json(self.summary_path, summary)
        if remove:
            shutil.rmtree(run.root, ignore_errors=True)
        else:
            (run.root / ".running").unlink(missing_ok=True)
        return summary

    def free(self) -> int:
        """Delete every copy of the life it holds (``fork/`` and any run's), its record,
        ``experiment.json`` and ``summary.json`` kept; ``summary.json`` says when and how
        much. Returns the bytes freed."""
        freed = 0
        for folder in (self.fork, self.root / "runs"):
            if folder.is_dir():
                freed += _bytes(folder)
                shutil.rmtree(folder, ignore_errors=True)
        self.note(freed=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), freed_bytes=freed)
        return freed

    def record_files(self) -> List[Tuple[str, Path]]:
        """The finished record's files, as ``(research/<relative path>, path)``."""
        out = []
        for pattern in RECORD_FILES:
            for path in sorted(self.research.glob(pattern)):
                if path.is_file() and not path.is_symlink():
                    out.append((f"research/{path.relative_to(self.research).as_posix()}", path))
        return out

    def public_info(self) -> Dict[str, Any]:
        """What the research side keeps as ``experiment.json``: where it came from, not
        every file copied."""
        info = {k: self.info.get(k) for k in ("id", "label", "created", "created_t", "bytes", "runs", "layout")}
        info["source"] = {k: self.info["source"].get(k) for k in
                          ("checkpoint", "checkpoint_fingerprint", "checkpoint_bytes")}
        return info


def list_experiments(root: Optional[os.PathLike] = None) -> List[Dict[str, Any]]:
    """Every experiment's ``experiment.json`` in ``root``, in id order (unreadable ones
    skipped)."""
    root = default_experiments() if root is None else root
    out = []
    for path in sorted(Path(root).glob("*/experiment.json")):
        try:
            out.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            continue
    return out


def prune(root: Optional[os.PathLike] = None, keep: int = KEEP_FORKS, log=print, unsent: bool = False) -> List[str]:
    """Free the copies of the life no one needs: of the kept forks, all but the newest
    ``keep`` (by when they were made or last run on); and every copy a run left behind (a
    run that died, or a fork made for one run whose rows were not safe when it ended),
    once its record verifies — one whose record has not reached the research side since
    only once it has (``fork deposit``), or with ``unsent`` (its record stays here). Never
    one with a run still going. Records, summaries and ``experiment.json`` stay. Returns
    the ids freed."""
    from .record import verify

    root = Path(default_experiments() if root is None else root)
    found = []
    for path in root.glob("*/experiment.json"):
        try:
            experiment = Experiment(path.parent)
        except (OSError, ValueError):
            continue
        if experiment.copies():
            found.append(experiment)
    kept = sorted((e for e in found if e.keep and e.kept), key=lambda e: (_last_used(e), e.id), reverse=True)
    retained = {e.id for e in kept[:max(int(keep), 0)]}
    freed = []
    for experiment in sorted(found, key=lambda e: e.id):
        if experiment.running():
            continue
        if experiment.id in retained:          # its copy stays; a dead run's working copy goes
            for left in [p for p in experiment.copies() if p != experiment.fork]:
                size = _bytes(left)
                shutil.rmtree(left, ignore_errors=True)
                log(f"[fork] removed a run's working copy left in {left} ({size / 1e6:.1f} MB)")
            continue
        if not experiment.keep and experiment.kept and not int(experiment.info.get("runs") or 0) \
                and time.time() - float(experiment.info.get("created_t") or 0.0) < FRESH:
            continue                           # made moments ago for a run that has not begun yet
        if not experiment.keep and (experiment.research / "days").is_dir():
            verdict = verify(experiment.research)
            if not verdict.ok:
                log(f"[fork] {experiment.id}: its record does not verify ({verdict.problem}): its copy of "
                    f"the life is kept for the owner to look at")
                continue
            summary = experiment.summary()
            if summary.get("copy_kept") and (summary.get("deposited") or {}).get("head") != verdict.head \
                    and not unsent:
                continue                       # kept until its record is sent (fork deposit), or --unsent
        size = experiment.free()
        freed.append(experiment.id)
        log(f"[fork] freed the copy of the life in {experiment.root} ({size / 1e6:.1f} MB); its record stays")
    return freed


# ------------------------------------------------------------------ to the research side
def deposit(experiment: Experiment, socket_path: Optional[os.PathLike] = None, log=print,
            connect: Optional[Callable[..., Any]] = None) -> Dict[str, Any]:
    """Send the experiment's finished record (``RECORD_FILES``), its ``experiment.json``
    (``public_info``) and ``summary.json`` to the record's writer at ``socket_path``
    (default ``$HBP_RECORD_SOCKET``), which keeps them in ``<record>/experiments/<id>/``.
    Never the copy of the life. Returns what the writer answered (``rows``, ``head``,
    ``path``); ``deposited`` is noted in ``summary.json``. ``RecorderUnavailable`` /
    ``RecorderRefused`` / ``ValueError`` when it could not be."""
    from .recorder import RemoteRecord, writer_socket

    where = writer_socket(socket_path)
    if not where:
        raise ValueError("no record's writer to deposit through (--record-socket, or $HBP_RECORD_SOCKET)")
    files = experiment.record_files()
    if not any(name.startswith("research/days/") for name, _ in files):
        raise ValueError(f"experiment {experiment.id} has no record yet ({experiment.research})")
    opener = connect or RemoteRecord
    with opener(where, provenance_of=experiment.provenance()) as writer:
        writer.call("deposit", step="begin", experiment=experiment.id, info=experiment.public_info(),
                    summary=experiment.summary())
        try:
            for name, path in files:
                offset = 0
                with path.open("rb") as handle:
                    while True:
                        chunk = handle.read(CHUNK)
                        if not chunk and offset:
                            break
                        writer.call("deposit", step="file", path=name, offset=offset,
                                    data=base64.b64encode(chunk).decode("ascii"))
                        offset += len(chunk)
                        if len(chunk) < CHUNK:
                            break
            answer = writer.call("deposit", step="end") or {}
        except BaseException:
            try:
                writer.call("deposit", step="abort")
            except Exception:  # noqa: BLE001 — the first error is the one to raise
                pass
            raise
    experiment.note(deposited={"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                               "rows": answer.get("rows"), "head": answer.get("head"),
                               "path": answer.get("path")})
    log(f"[fork] its record ({answer.get('rows')} rows) is on the research side: {answer.get('path')}")
    return answer


def _changed_since_deposit(experiment: Experiment) -> bool:
    """Not deposited yet, or its record's head is not the one deposited (another run, or
    a withdrawal forgot someone in it: the research side's copy is replaced)."""
    from .record import verify

    if not (experiment.research / "days").is_dir():
        return False
    went = experiment.summary().get("deposited") or {}
    return not went.get("head") or went.get("head") != verify(experiment.research).head


def _last_used(experiment: Experiment) -> float:
    """When it was made or last run on (``summary.json`` is written as each run ends)."""
    try:
        ran = experiment.summary_path.stat().st_mtime
    except OSError:
        ran = 0.0
    return max(float(experiment.info.get("created_t") or 0.0), ran)


def _write_json(path: Path, value: Dict[str, Any]) -> None:
    """An experiment's JSON file (``experiment.json``, ``summary.json``), whole or not at
    all, never through a link, synced (``record.write_atomically``), readable as before."""
    write_atomically(path, json.dumps(value, indent=1, default=str), mode=0o644)


def _boot_id() -> Optional[str]:
    """This boot of the machine (``/proc/sys/kernel/random/boot_id``), or None where there
    is none to read."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip() or None
    except OSError:
        return None


def _started(pid: int) -> Optional[int]:
    """When process ``pid`` started, in clock ticks since the machine booted (``/proc/<pid>/stat``'s
    22nd field), or None where there is none to read."""
    try:
        stat = Path(f"/proc/{int(pid)}/stat").read_text()
        return int(stat[stat.rindex(")") + 2:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _alive(pid: int, boot: Optional[str] = None, started: Optional[int] = None) -> bool:
    """Whether the process a ``.running`` marker names is still the one running: a process
    of that id exists, and, where the marker says them, the machine has not booted again
    since (``boot``) and that process started when the marker's did (``started``). A process
    id is reused (a container started again numbers its processes afresh), so the id alone
    would keep a dead run's copy for ever."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass                                     # someone else's process: it exists
    if boot is not None and _boot_id() is not None and boot != _boot_id():
        return False
    if started is not None and _started(pid) is not None and int(started) != _started(pid):
        return False
    return True


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line: ``list``, ``deposit`` or ``prune`` the life's forks."""
    parser = argparse.ArgumentParser(prog="python -m brain.research.fork",
                                     description="The life's forks: list them, send a record to the "
                                                 "research side, free the copies of the life.")
    parser.add_argument("--experiments", type=Path, default=None,
                        help=f"the experiments' folder (default ${EXPERIMENTS_ENV}, else experiments)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="every experiment: whether it keeps its copy, its runs, where its record went")
    send = sub.add_parser("deposit", help="send experiments' finished records to the research side, "
                                          "through the record's writer")
    send.add_argument("ids", nargs="*", help="experiment ids (default: every one not deposited yet, or whose "
                                             "record changed since: another run, a withdrawal)")
    send.add_argument("--record-socket", default=None, help="the record's writer (default $HBP_RECORD_SOCKET)")
    free = sub.add_parser("prune", help="free the copies of the life of all but the newest kept forks, and "
                                        "any a run left behind; records stay")
    free.add_argument("--keep", type=int, default=KEEP_FORKS,
                      help="kept forks that keep their copy, the newest (default %(default)s)")
    free.add_argument("--unsent", action="store_true",
                      help="also free a copy kept because its record did not reach the research side (the "
                           "record stays here: send it with deposit)")
    args = parser.parse_args(argv)
    root = args.experiments or default_experiments()
    experiments = []
    for path in sorted(Path(root).glob("*/experiment.json")):
        try:
            experiments.append(Experiment(path.parent))
        except (OSError, ValueError):
            continue
    if args.command == "list":
        for experiment in experiments:
            summary = experiment.summary()
            went = (summary.get("deposited") or {}).get("path") or "not deposited"
            copies = experiment.copies()
            state = ("copy kept" if experiment.kept else "copy left" if copies else "freed")
            size = sum(_bytes(p) for p in copies)
            print(f"{experiment.id:48s} {state:10s} {size / 1e6:9.1f} MB  "
                  f"{len(summary.get('runs') or [])} run(s)  {went}")
        return 0
    if args.command == "prune":
        prune(root, keep=args.keep, unsent=args.unsent)
        return 0
    from .recorder import RECORDER_ERRORS

    wanted = [e for e in experiments if e.id in args.ids] if args.ids else \
        [e for e in experiments if _changed_since_deposit(e)]
    missing = sorted(set(args.ids) - {e.id for e in wanted})
    for ident in missing:
        print(f"no experiment {ident} in {root}")
    status = 1 if missing else 0
    for experiment in wanted:
        try:
            deposit(experiment, args.record_socket)
        except (ValueError, *RECORDER_ERRORS) as error:
            print(f"{experiment.id}: not deposited: {error}")
            status = 1
            continue
        if not experiment.keep and experiment.copies() and not experiment.running():
            freed = experiment.free()          # kept only until its rows were safe: they are now
            print(f"[fork] its rows are on the research side: the copy of the life it kept is deleted "
                  f"({freed / 1e6:.1f} MB)")
    return status


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "-" for c in str(text).lower()).strip("-")[:40]


def _real(path: Path) -> Path:
    return Path(os.path.realpath(path))


if __name__ == "__main__":
    sys.exit(main())
