"""A fork: a copy of the life, to experiment on without touching the life.

    experiment = Experiment.create(Source.of(checkpoint="checkpoints/life.pt"))
    run = experiment.new_run()             # a working copy: runs/<n>/, the fork left as it was
    ... live it (``ForkLife``), measure it, write its record ...

``experiments/<id>/`` (never committed) holds::

    experiment.json     where it came from: every file copied, its size and fingerprint, when
    fork/               the copy, never written after it is made
      checkpoints/      the checkpoint and everything kept beside it (<name>.*: its config,
                        autobiography, tuning, identity, mind, logs; not older generations)
      state/            the mind state, its episodes and entities, and memory/ (the life memory)
      journal/          what it learned by being told (the journal's folder)
      workspace/tools/  the tools it wrote and the owner approved
    runs/<n>/           one working copy per run (the same layout); the run lives here
    research/           the experiment's own record (``brain/research/record.py``)

**A fork never writes to the life.** Every file is read from the life's paths once, by
copying, and nothing in a fork is opened there again: the copy is what the forked life
loads, saves and remembers into. The experiment's record is its own; its provenance names
the source checkpoint's fingerprint. Copies keep their modification times (``copy2``), so
a copied checkpoint has the same fingerprint as its source.

**Runs start from the same fork.** Each run gets a fresh working copy of ``fork/``, so the
same protocol run twice on one fork starts twice from the same state (and, with its seeds
fixed, in the reference world, gives the same results). The checkpoint's weights, the
large file, are hard-linked from ``fork/`` into the run when they can be (a run never
writes them: a fork has no night); everything else is copied.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .record import fingerprint, provenance

#: Where experiments are kept unless told otherwise (relative to the repository; gitignored).
EXPERIMENTS = Path("experiments")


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
        checkpoint = Path(checkpoint)
        return cls(checkpoint=checkpoint,
                   state=Path(state) if state else checkpoint.parent / "world.state",
                   journal=Path(journal) if journal else Path("corpora/text/learned/journal.txt"),
                   workspace=Path(workspace) if workspace else Path("workspace"))

    def files(self) -> List[Tuple[Path, str]]:
        """Every file to copy, as (where it is, where it goes under ``fork/``)."""
        out: List[Tuple[Path, str]] = []
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"no checkpoint at {self.checkpoint}: nothing to fork")
        out.append((self.checkpoint, f"checkpoints/{self.checkpoint.name}"))
        for path in sorted(self.checkpoint.parent.glob(self.checkpoint.name + ".*")):
            if path.is_file() and _beside(self.checkpoint.name, path.name):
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

    def describe(self) -> Dict[str, str]:
        return {k: str(getattr(self, k)) for k in ("checkpoint", "state", "journal", "workspace")}


def _beside(name: str, other: str) -> bool:
    """A file kept beside the checkpoint, not an older generation of it (``.1``, ``.2``)
    nor a save in progress."""
    rest = other[len(name) + 1:]
    head = rest.split(".", 1)[0]
    return not head.isdigit() and not rest.endswith((".tmp", ".partial")) and rest != "lock"


def _tree(root: Path, under: str) -> List[Tuple[Path, str]]:
    if not root.is_dir():
        return []
    return [(path, f"{under}/{path.relative_to(root).as_posix()}")
            for path in sorted(root.rglob("*")) if path.is_file()]


@dataclass
class Run:
    """One run's working copy (``runs/<n>/``) and the paths a life loads from it."""

    experiment: "Experiment"
    number: int
    root: Path

    def path(self, kind: str) -> Path:
        info = self.experiment.info["layout"]
        return self.root / info[kind]

    @property
    def checkpoint(self) -> Path:
        return self.path("checkpoint")

    @property
    def state(self) -> Path:
        return self.path("state")

    @property
    def journal(self) -> Path:
        return self.path("journal")

    @property
    def workspace(self) -> Path:
        return self.root / "workspace"

    @property
    def scratch(self) -> Path:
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
        return self.info["id"]

    @property
    def fork(self) -> Path:
        return self.root / "fork"

    @property
    def research(self) -> Path:
        return self.root / "research"

    @property
    def source_fingerprint(self) -> Optional[str]:
        return self.info["source"].get("checkpoint_fingerprint")

    def provenance(self) -> Dict[str, Any]:
        """What a row measured on this fork came from: the code now, and the source."""
        return {**provenance(), "fork": True, "experiment": self.id,
                "source_checkpoint": self.info["source"]["checkpoint"],
                "checkpoint_fingerprint": self.source_fingerprint,
                "forked": self.info["created"]}

    # ------------------------------------------------------------ making one
    @classmethod
    def create(cls, source: Source, root: os.PathLike = EXPERIMENTS, ident: Optional[str] = None,
               label: str = "", log=print) -> "Experiment":
        """Copy the life into a new ``<root>/<id>/fork/``. Reads the life's files, writes
        only under the experiment."""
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
        copied = []
        total = 0
        for path, relative in files:
            target = fork / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(path, target)
            except FileNotFoundError:            # gone while copying (a save replaced it)
                continue
            size = target.stat().st_size
            total += size
            copied.append({"from": str(path), "to": relative, "bytes": size})
        log(f"[fork] copied {len(copied)} files ({total / 1e6:.1f} MB) from {source.checkpoint} "
            f"into {fork}")
        info = {
            "id": ident, "label": label, "created": when.isoformat(timespec="seconds"),
            "created_t": when.timestamp(),
            "source": {**source.describe(), "checkpoint_fingerprint": source_print,
                       "checkpoint_bytes": source.checkpoint.stat().st_size},
            "layout": {"checkpoint": f"checkpoints/{source.checkpoint.name}",
                       "state": f"state/{source.state.name}",
                       "journal": f"journal/{source.journal.name}"},
            "files": copied, "bytes": total, "runs": 0,
        }
        (home / "experiment.json").write_text(json.dumps(info, indent=1))
        (home / "research").mkdir()
        (home / "runs").mkdir()
        return cls(home)

    @classmethod
    def open(cls, ident: str, root: os.PathLike = EXPERIMENTS) -> "Experiment":
        home = Path(root) / ident
        if not (home / "experiment.json").exists():
            raise FileNotFoundError(f"no experiment {ident} in {root}")
        return cls(home)

    def new_run(self) -> Run:
        """A fresh working copy of the fork: ``runs/<n>/``."""
        runs = self.root / "runs"
        number = 1 + max((int(p.name) for p in runs.iterdir() if p.name.isdigit()), default=0)
        home = runs / str(number)
        weights = self.info["layout"]["checkpoint"]
        for path in sorted(self.fork.rglob("*")):
            if not path.is_file():
                continue
            relative = path.relative_to(self.fork).as_posix()
            target = home / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            if relative == weights:
                try:
                    os.link(path, target)          # the weights: read, never written in a run
                    continue
                except OSError:
                    pass
            shutil.copy2(path, target)
        for folder in ("workspace/tools", "journal", "state", "checkpoints"):
            (home / folder).mkdir(parents=True, exist_ok=True)
        self.info["runs"] = number
        (self.root / "experiment.json").write_text(json.dumps(self.info, indent=1))
        return Run(self, number, home)


def list_experiments(root: os.PathLike = EXPERIMENTS) -> List[Dict[str, Any]]:
    out = []
    for path in sorted(Path(root).glob("*/experiment.json")):
        try:
            out.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            continue
    return out


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "-" for c in str(text).lower()).strip("-")[:40]


def _real(path: Path) -> Path:
    return Path(os.path.realpath(path))
