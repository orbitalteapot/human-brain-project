"""A fork: a copy of the life, to experiment on without touching the life.

    experiment = Experiment.create(Source.of(checkpoint="checkpoints/life.pt"))
    run = experiment.new_run()             # a working copy: runs/<n>/, the fork left as it was
    ... live it (``ForkLife``), measure it, write its record ...

``experiments/<id>/`` (never committed; the experiments' folder is ``--experiments``, else
``$HBP_EXPERIMENTS``, else ``experiments/`` where the runner runs: the life's clone, on the
Spark with its own accounts) holds::

    experiment.json     where it came from: every file copied, its size and fingerprint, when
    summary.json        each run: its protocol, when, its record's head, where it was deposited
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

**Nothing of the copy outlives what it is for.** A fork is a copy of the life's memory
(about 40 GB with the weights). When a run ends its working copy (``runs/<n>/``) is
deleted (``finish_run``): its record stays, and a line in ``summary.json`` says what it
was. Only the newest ``KEEP_FORKS`` experiments keep their ``fork/`` (to run on again,
``--experiment``); older ones are freed (``prune``): their record, ``experiment.json`` and
``summary.json`` stay. An experiment with a run still going is never freed.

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

from .record import fingerprint, provenance

#: Where experiments are kept unless told otherwise (relative to the repository; gitignored).
EXPERIMENTS = Path("experiments")
#: The environment variable that names the experiments' folder instead.
EXPERIMENTS_ENV = "HBP_EXPERIMENTS"
#: Experiments that keep their copy of the life (``fork/``), the newest first.
KEEP_FORKS = 2
#: What of an experiment's record is deposited (relative to its ``research/``).
RECORD_FILES = ("days/*.jsonl", "sessions/*.json", "head.json", "alerts.jsonl")
#: Bytes of a file sent to the record's writer in one request (base64 makes it 4/3).
CHUNK = 512 * 1024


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
    def create(cls, source: Source, root: Optional[os.PathLike] = None, ident: Optional[str] = None,
               label: str = "", log=print) -> "Experiment":
        """Copy the life into a new ``<root>/<id>/fork/`` (``root``: default
        ``default_experiments()``). Reads the life's files, writes only under the
        experiment."""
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
    def open(cls, ident: str, root: Optional[os.PathLike] = None) -> "Experiment":
        root = default_experiments() if root is None else root
        home = Path(root) / ident
        if not (home / "experiment.json").exists():
            raise FileNotFoundError(f"no experiment {ident} in {root}")
        return cls(home)

    @property
    def kept(self) -> bool:
        """Whether it still has its copy of the life (``fork/``) to run on."""
        return self.fork.is_dir()

    def running(self) -> List[int]:
        """Runs whose process is still alive (``runs/<n>/.running`` names it)."""
        out = []
        for marker in sorted((self.root / "runs").glob("*/.running")):
            try:
                pid = int(json.loads(marker.read_text()).get("pid") or 0)
            except (OSError, ValueError, AttributeError):
                pid = 0
            if pid and _alive(pid):
                out.append(int(marker.parent.name))
        return out

    def new_run(self) -> Run:
        """A fresh working copy of the fork: ``runs/<n>/``."""
        if not self.kept:
            raise FileNotFoundError(f"experiment {self.id} no longer has its copy of the life (only the "
                                    f"newest {KEEP_FORKS} keep one; its record stays): run the protocol "
                                    f"on a new fork")
        runs = self.root / "runs"
        runs.mkdir(exist_ok=True)
        number = 1 + max([int(self.info.get("runs") or 0),        # numbers go on after a run's copy went
                          *(int(p.name) for p in runs.iterdir() if p.name.isdigit())])
        home = runs / str(number)
        home.mkdir(parents=True)
        (home / ".running").write_text(json.dumps({"pid": os.getpid(), "since": time.time()}))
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

    # ------------------------------------------------------------ after a run
    @property
    def summary_path(self) -> Path:
        return self.root / "summary.json"

    def summary(self) -> Dict[str, Any]:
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

    def finish_run(self, run: Run, entry: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """A run has ended: its line in ``summary.json``, then its working copy goes (the
        record is the experiment's, kept)."""
        summary = self.summary()
        summary["runs"] = [r for r in summary["runs"] if r.get("run") != run.number]
        summary["runs"].append({"run": run.number, "ended": dt.datetime.now(dt.timezone.utc)
                                .isoformat(timespec="seconds"), **(entry or {})})
        _write_json(self.summary_path, summary)
        shutil.rmtree(run.root, ignore_errors=True)
        return summary

    def free(self) -> int:
        """Delete the copy of the life (``fork/``) and any run's working copy; the record,
        ``experiment.json`` and ``summary.json`` stay. Returns the bytes freed."""
        freed = 0
        for folder in (self.fork, self.root / "runs"):
            if folder.is_dir():
                freed += sum(p.stat().st_size for p in folder.rglob("*") if p.is_file() and not p.is_symlink())
                shutil.rmtree(folder, ignore_errors=True)
        self.note(freed=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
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
    root = default_experiments() if root is None else root
    out = []
    for path in sorted(Path(root).glob("*/experiment.json")):
        try:
            out.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            continue
    return out


def prune(root: Optional[os.PathLike] = None, keep: int = KEEP_FORKS, log=print) -> List[str]:
    """Free every experiment's copy of the life but the newest ``keep`` (by when they were
    made or last run on); never one with a run still going. Returns the ids freed."""
    root = Path(default_experiments() if root is None else root)
    found = []
    for path in root.glob("*/experiment.json"):
        try:
            experiment = Experiment(path.parent)
        except (OSError, ValueError):
            continue
        if experiment.kept:
            found.append(experiment)
    found.sort(key=lambda e: (_last_used(e), e.id), reverse=True)
    freed = []
    for experiment in found[max(int(keep), 0):]:
        if experiment.running():
            continue
        size = experiment.free()
        freed.append(experiment.id)
        log(f"[fork] freed the copy of the life in {experiment.root} ({size / 1e9:.1f} GB); its record stays")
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
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=1, default=str))
    os.replace(temporary, path)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def main(argv: Optional[Sequence[str]] = None) -> int:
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
    free = sub.add_parser("prune", help="free the copies of the life of all but the newest experiments")
    free.add_argument("--keep", type=int, default=KEEP_FORKS, help="copies kept (default %(default)s)")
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
            print(f"{experiment.id:48s} {'copy kept' if experiment.kept else 'freed':10s} "
                  f"{len(summary.get('runs') or [])} run(s)  {went}")
        return 0
    if args.command == "prune":
        prune(root, keep=args.keep)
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
    return status


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "-" for c in str(text).lower()).strip("-")[:40]


def _real(path: Path) -> Path:
    return Path(os.path.realpath(path))


if __name__ == "__main__":
    sys.exit(main())
