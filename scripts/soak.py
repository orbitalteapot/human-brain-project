"""Soak: a tiny-brain life left running for simulated days with everything on.

    nice -n 19 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
        python scripts/soak.py --out SOAKDIR --hours 2.5            # the record in process
    python scripts/soak.py --out SOAKDIR --hours 1 --recorder       # through the writer process

What a week left on would do, compressed: a newborn tiny brain (``tests/test_embodiment.py``
``tiny()``) grows up for one accelerated day in the fast reference house (``run_life.grow_now``,
its research record already open), then lives (``live_in_world.Living``) in the in-process
reference world with its household, on a **simulated clock**: the waking day (05:00 to 01:00)
passes in ``--day-minutes`` of real time and the night (01:00 to 05:00) in ``--night-minutes``
(the night's phases compressed, ``--night-minutes`` of ``live_in_world.py``). The clock stops
while the soak does out-of-band work that the real life runs in other processes (the battery,
a protocol on a fork, the anchor, the measurements), so each simulated day keeps its shape.

Every simulated day:

* 07:00 the **daily battery** (``python -m brain.research.protocol battery``: a fork of the
  newest checkpoint, its measures delivered into the live record through the research API);
* 08:00 the **anchor**: the record's newest hash appended to an "other machine" folder, then
  checked (``brain/research/anchor.py``);
* 10:00-11:00 a **research session** through the research API (participants from the
  registry, a marker at its start, middle and end, a note, the state and alerts polled as a
  page would), the researchers visiting it in the world and talking to it; every other
  day it asks not to be learned from;
* 14:00 a **protocol on a fork** (the examples in ``protocols/`` in turn, smoke-length);
* 01:00 its **night** (diary, relive, consolidate, practice, connect, tune, improve) with,
  inside the improve phase's budget, **self-change attempts** through the gate
  (``brain/guard/selfchange.py``, ``auto``, contained) on a clone of this repository: one that
  passes and is committed, one that touches a protected file and is refused, one whose
  tests fail, and the previous night's applied change undone.

On day ``--withdraw-day`` one researcher **withdraws**: the life is stopped, they are forgotten
(``python -m brain.research.participants withdraw``), every store is scanned for their name and
their words, and the life starts again. On day 1 its owner names it.

**Measured** after each night (``<out>/days.jsonl``, ``<out>/table.md``): the process's RSS,
open file descriptors and threads (and the writer process's, with ``--recorder``), disk per
store, the checkpoint's size, ticks per second, each night phase against its budget and the
night against its window, the record's chain and the anchors, welfare rows and pauses, the
sessions begun and refused, tracebacks and failures in the log, rows and bytes per kind of
row, and the containers reachable from the life that grow (``census``).

Nothing here reaches the network: the research API is served on 127.0.0.1, the world is
in process, the anchors go to a folder.
"""

from __future__ import annotations

import argparse
import collections
import contextlib
import datetime as dt
import gc
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
for _path in (REPO, REPO / "tests"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

#: Who visits: one stays, one withdraws on ``--withdraw-day`` (names no protocol uses).
STAYS, LEAVES = "Birgit", "Quinlan"
#: Something only the one who withdraws says: the scan after forgetting looks for it.
LEAVER_LINES = ("the copper kettle hums beside the northern window",
                "my grandmother kept bees behind the orchard wall",
                "tell me what you remember about the blue lantern",
                "do you know where the lantern was hidden yesterday")
STAYER_LINES = ("hello, how are you today?", "what are you doing now?",
                "can you see me over here?", "do you remember what we did this morning?",
                "are you hungry or tired?", "what is in the kitchen?")
PROTOCOLS = ("mirror-mark", "false-belief", "stranger", "owner-returns", "introspection-injection",
             "film-together")
DAY_START = dt.datetime(2027, 1, 4, 6, 0)
WINDOW = "01:00-05:00"


# ------------------------------------------------------------------ the clock
class SimClock:
    """Simulated local time: ``ratio`` simulated seconds per real second, stopped while
    ``paused()``. The world's time of day and the night's window both read it."""

    def __init__(self, start: dt.datetime, ratio: float):
        self._sim, self._real, self.ratio = start, time.monotonic(), float(ratio)
        self._paused = 0
        self._lock = threading.Lock()

    def _current(self) -> dt.datetime:
        if self._paused:
            return self._sim
        return self._sim + dt.timedelta(seconds=(time.monotonic() - self._real) * self.ratio)

    def now(self) -> dt.datetime:
        """The simulated time now."""
        with self._lock:
            return self._current()

    def set_ratio(self, ratio: float) -> None:
        """Run simulated time at ``ratio`` simulated seconds a real second from now on, from the time it
        is now."""
        with self._lock:
            self._sim, self._real, self.ratio = self._current(), time.monotonic(), float(ratio)

    @contextlib.contextmanager
    def paused(self):
        """A context in which simulated time stands still (pauses nest); it runs on from where it
        stopped."""
        with self._lock:
            if not self._paused:
                self._sim = self._current()
            self._paused += 1
        try:
            yield
        finally:
            with self._lock:
                self._paused -= 1
                if not self._paused:
                    self._real = time.monotonic()


# ------------------------------------------------------------------ the log
class LogTap:
    """Everything printed, into ``<out>/soak.log`` as well, with what looks like trouble
    counted per simulated day (and the first lines of each kind kept)."""

    PATTERNS = {"traceback": re.compile(r"Traceback \(most recent call last\)"),
                "failed": re.compile(r"\bfailed\b|\bFAILED\b"),
                "error": re.compile(r"\b[A-Z][A-Za-z]*Error\b"),
                "not_written": re.compile(r"row was not written"),
                "warning": re.compile(r"WARNING|Warning")}

    def __init__(self, path: Path):
        self.file = open(path, "a", encoding="utf-8", buffering=1)
        self.counts: collections.Counter = collections.Counter()
        self.samples: Dict[str, List[str]] = collections.defaultdict(list)
        self._lock = threading.Lock()
        self.stdout, self.stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = _Stream(self, self.stdout), _Stream(self, self.stderr)
        self._excepthook = threading.excepthook
        threading.excepthook = self._thread_exception

    def line(self, text: str) -> None:
        """Write one complete line to the log and count it by the trouble it looks like (the soak's own
        progress lines are not counted)."""
        with self._lock:
            self.file.write(text)
            if text.startswith(("[soak] night", "[soak] day")):
                return                               # its own progress lines
            for kind, pattern in self.PATTERNS.items():
                if pattern.search(text):
                    self.counts[kind] += 1
                    if len(self.samples[kind]) < 6:
                        self.samples[kind].append(text.strip()[:300])

    def _thread_exception(self, info) -> None:
        self.counts["thread_exception"] += 1
        text = "".join(traceback.format_exception(info.exc_type, info.exc_value, info.exc_traceback))
        print(f"[soak] exception in thread {getattr(info.thread, 'name', '?')}:\n{text}", file=sys.stderr)

    def take(self) -> Dict[str, Any]:
        """The day's trouble counts and sample lines, cleared for the next day."""
        with self._lock:
            out = {"counts": dict(self.counts), "samples": {k: list(v) for k, v in self.samples.items()}}
            self.counts.clear()
            self.samples.clear()
        return out

    def close(self) -> None:
        """Give back the standard streams and the thread exception hook, and close the log."""
        sys.stdout, sys.stderr = self.stdout, self.stderr
        threading.excepthook = self._excepthook
        self.file.close()


class _Stream:
    """A standard stream that writes where it did and hands each complete line to the ``LogTap`` too."""
    def __init__(self, tap: LogTap, original):
        self.tap, self.original, self._pending = tap, original, ""

    def write(self, text: str) -> int:
        """Write ``text`` through, and pass on the complete lines among what has come so far."""
        self.original.write(text)
        self._pending += text
        if "\n" in self._pending:
            done, _, self._pending = self._pending.rpartition("\n")
            self.tap.line(done + "\n")
        return len(text)

    def flush(self) -> None:
        """Flush the stream underneath."""
        self.original.flush()

    def isatty(self) -> bool:
        """Never a terminal: what is written also goes into the log file."""
        return False

    def fileno(self) -> int:
        """The descriptor of the stream underneath (for code that writes to it directly)."""
        return self.original.fileno()


def say(text: str) -> None:
    """Print one of the soak's own lines (``[soak] ...``) at once."""
    print(f"[soak] {text}", flush=True)


# ------------------------------------------------------------------ the process
def proc_stats(pid: Optional[int] = None) -> Dict[str, Any]:
    """RSS and its peak (MB), open file descriptors and threads of a process."""
    base = Path("/proc") / (str(pid) if pid else "self")
    try:
        status = (base / "status").read_text()
    except OSError:
        return {}

    def field(name: str) -> int:
        found = re.search(rf"^{name}:\s+(\d+)", status, re.M)
        return int(found.group(1)) if found else 0
    try:
        fds = len(os.listdir(base / "fd"))
    except OSError:
        fds = -1
    return {"rss_mb": round(field("VmRSS") / 1024, 1), "hwm_mb": round(field("VmHWM") / 1024, 1),
            "fds": fds, "threads": field("Threads")}


def trimmed_rss() -> Optional[float]:
    """RSS (MB) after giving the C heap's free pages back (``malloc_trim``): what is still
    in use, rather than what a fork's brain and stores left behind in the heap."""
    try:
        import ctypes

        gc.collect()
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        return None
    return proc_stats().get("rss_mb")


def fd_kinds() -> Dict[str, int]:
    """Where this process's descriptors point, by kind (to see what leaks)."""
    kinds: collections.Counter = collections.Counter()
    for fd in os.listdir("/proc/self/fd"):
        try:
            target = os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            continue
        if target.startswith("socket:"):
            kinds["socket"] += 1
        elif target.startswith("pipe:"):
            kinds["pipe"] += 1
        elif target.startswith("anon_inode:"):
            kinds[target] += 1
        else:
            kinds[Path(target).name if Path(target).name in (".writer", "head.json") else
                  Path(target).suffix or Path(target).name] += 1
    return dict(kinds.most_common(12))


def size_of(path: Path) -> int:
    """Bytes under ``path`` (apparent sizes; a hard link counted once)."""
    path = Path(path)
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    seen, total = set(), 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                info = os.lstat(os.path.join(root, name))
            except OSError:
                continue
            if (info.st_dev, info.st_ino) in seen:
                continue
            seen.add((info.st_dev, info.st_ino))
            total += info.st_size
    return total


def checkpoint_files(folder: Path, name: str) -> Dict[str, int]:
    """The checkpoint folder's files, by what they are."""
    out: collections.Counter = collections.Counter()
    for path in folder.iterdir() if folder.exists() else []:
        if path.is_dir():
            if path.name == name + ".logs":          # the logs' earlier days (brain/agency/logs.py)
                out["logs_jsonl"] += size_of(path)
                out["logs_kept_days"] += size_of(path)
            continue
        n, size = path.name, path.stat().st_size
        if n == name or re.fullmatch(re.escape(name) + r"\.\d+", n) or n.endswith(".pt.tmp"):
            out["weights"] += size
        elif n.endswith(".episodes") or n.endswith(".episodes.tmp"):
            out["episodes"] += size
        elif ".state" in n:
            out["mind_state"] += size
        elif n.endswith(".mind.pt") or n.endswith(".mind.decisions.log"):
            out["mind"] += size
        elif n.endswith(".jsonl"):
            out["logs_jsonl"] += size
        else:
            out["other"] += size
    turns = folder / "memory" / "episodes" / "transcripts"       # the transcript, appended
    if turns.is_dir():
        out["mind_state"] += size_of(turns)
        out["transcript"] = size_of(turns)
    return dict(out)


# ------------------------------------------------------------------ what grows
def census(root: Any, name: str = "living", depth: int = 5, limit: int = 40000,
           min_len: int = 8) -> Dict[str, int]:
    """Lengths of the containers reachable from ``root`` through attributes (and, in
    containers, their first items): ``path -> len``. Tensors count their elements
    (``path#numel``). Modules are walked through their own attributes, not their
    parameters."""
    import torch

    out: Dict[str, int] = {}
    seen = set()
    queue = collections.deque([(name, root, 0)])
    skip_types = (str, bytes, int, float, bool, type(None), type, type(len), type(census))
    while queue and len(seen) < limit:
        path, obj, level = queue.popleft()
        if isinstance(obj, skip_types) or id(obj) in seen:
            continue
        seen.add(id(obj))
        if torch.is_tensor(obj):
            if obj.numel() >= 1024:
                out[path + "#numel"] = int(obj.numel())
            continue
        if isinstance(obj, (list, tuple, set, frozenset, collections.deque, dict)):
            if len(obj) >= min_len:
                out[path] = len(obj)
            if level >= depth:
                continue
            if isinstance(obj, dict):
                items = list(obj.items())[:12]
                for key, value in items:
                    queue.append((f"{path}[{str(key)[:24]}]", value, level + 1))
            else:
                for index, value in enumerate(list(obj)[:4]):
                    queue.append((f"{path}[{index}]", value, level + 1))
            continue
        if level >= depth or type(obj).__module__ in ("builtins",) or callable(obj) and not hasattr(obj, "__dict__"):
            continue
        attributes = getattr(obj, "__dict__", None)
        if not isinstance(attributes, dict):
            continue
        for key, value in list(attributes.items()):
            if key in ("_parameters", "_buffers", "_modules", "_forward_hooks", "_forward_pre_hooks",
                       "_backward_hooks", "_state_dict_hooks", "_load_state_dict_pre_hooks"):
                if key == "_modules" and isinstance(value, dict):
                    for child, module in value.items():
                        queue.append((f"{path}.{child}", module, level + 1))
                continue
            queue.append((f"{path}.{key}", value, level + 1))
    return out


def watched(living) -> Dict[str, Any]:
    """The lengths of what a life keeps adding to (known from reading the code)."""
    mind, session, world = living.mind, living.session, living.world
    life = getattr(session, "life", None)
    out = {"replies": len(living.replies), "nights": len(living.nights),
           "transcript": len(session.state.transcript), "episodic": len(session.episodic),
           "world_log": len(getattr(world, "log", ())), "world_agents": len(getattr(world, "agents", {})),
           "world_transcript": len(getattr(world, "transcript", ()))}
    out["replies_in_memory"] = len(living.replies.kept()) if hasattr(living.replies, "kept") else len(living.replies)
    if mind is not None:
        out["decisions"] = len(mind.decisions)          # every one it made
        out["decisions_in_memory"] = getattr(mind.decisions, "in_memory", len(mind.decisions))
        out["policy_queue"] = len(getattr(mind, "_pending_states", ()))
        out["policy_updates_by_day"] = getattr(living, "policy_updates", None)
        out["thoughts"] = len(getattr(mind, "thoughts", ()))
        out["autobiography"] = len(mind.self_model.autobiography)
    if life is not None:
        out["lifelog_rows"] = getattr(life.log, "count", None)
        episodes = getattr(life, "_episodes", None)
        out["moment_index"] = len(getattr(episodes, "slot", {}) or {}) if episodes is not None else None
    if living.research is not None and living.research.welfare is not None:
        out["welfare_alerts"] = len(living.research.welfare.alerts)
    return out


def object_types(top: int = 25) -> Dict[str, int]:
    """The ``top`` most numerous kinds of Python object alive (after a collection), with ``_all``: them
    all."""
    gc.collect()
    counts = collections.Counter(type(o).__name__ for o in gc.get_objects())
    counts["_all"] = sum(counts.values())
    return dict(counts.most_common(top))


# ------------------------------------------------------------------ the record, read
class RecordReader:
    """New rows of the record since the last look: their kinds and bytes, read from where
    each day file was last read to (the files are only appended to, except by forgetting)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.offsets: Dict[str, int] = {}

    def new_rows(self) -> List[Dict[str, Any]]:
        """The rows appended to the record's day files since the last call (complete lines only), each
        with its size in ``_bytes``; a file rewritten smaller (forgetting) is read again from its start."""
        rows = []
        for path in sorted((self.root / "days").glob("*.jsonl")):
            start = self.offsets.get(path.name, 0)
            size = path.stat().st_size
            if size < start:                 # rewritten smaller (forgetting): read it again
                start = 0
            with path.open("rb") as handle:
                handle.seek(start)
                data = handle.read(size - start)
            complete = data.rfind(b"\n") + 1
            self.offsets[path.name] = start + complete
            for line in data[:complete].splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                row["_bytes"] = len(line) + 1
                rows.append(row)
        return rows


# ------------------------------------------------------------------ the research API
class Served:
    """The life's page and research API on 127.0.0.1 (uvicorn in a thread, stoppable)."""

    def __init__(self, living, checkpoint: Path, research_root: Path):
        import uvicorn

        from brain.interface import create_app
        from brain.interface.server import page_token

        app = create_app(session=living.session, mode="live", mind=living.mind, checkpoint=checkpoint,
                         research=living.research, page_token=page_token(research_root))
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        config = uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="warning", lifespan="off")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True, name="soak-api")
        self.thread.start()
        deadline = time.monotonic() + 30
        while not self.server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        if not self.server.started:
            raise RuntimeError("the research API did not start")

    @property
    def url(self) -> str:
        """Where the API is served."""
        return f"http://127.0.0.1:{self.port}"

    def stop(self) -> None:
        """Ask the server to exit and wait for its thread (up to 15 s)."""
        self.server.should_exit = True
        self.thread.join(timeout=15)



def forget_served_apps() -> None:
    """FastAPI keeps every endpoint it has classified in module-level caches (4,096 each,
    ``fastapi.dependencies.models``), and the page's endpoints close over the session, the
    Mind and the record: a life stopped and started again in one process stays alive
    through them. A real restart is a new process; the soak's is not, so it lets go."""
    try:
        from fastapi.dependencies import models
    except ImportError:
        return
    for name in dir(models):
        cached = getattr(models, name)
        if callable(getattr(cached, "cache_clear", None)) and name.endswith("_cached"):
            cached.cache_clear()


# ------------------------------------------------------------------ the soak
class Soak:
    """The soak itself (the module docstring): its folders under ``--out``, the simulated clock, the
    life with its research API, and the results of the day being lived (``day``) until they are
    measured."""
    def __init__(self, opts):
        self.opts = opts
        self.out = Path(opts.out).resolve()
        self.home = self.out / "home"
        self.ck = self.home / "checkpoints" / "life.pt"
        self.state = self.home / "checkpoints" / "world.state"
        self.corpora = self.home / "corpora"
        self.journal = self.corpora / "text" / "learned" / "journal.txt"
        self.workspace = self.home / "workspace"
        self.research_root = self.home / "research"          # the life's (the record, in process)
        self.record_root = (self.home / "record") if opts.recorder else self.research_root
        self.experiments = self.home / "experiments"
        self.anchors_elsewhere = self.home / "other-machine"
        self.gate_repo = self.home / "gate-repo"
        self.library = self.home / "library"
        self.visitors_file = self.home / "visitors.json"
        self.socket = self.out / "rec.sock"
        self.day_ratio = (20 * 3600.0) / (opts.day_minutes * 60.0)
        self.night_ratio = (4 * 3600.0) / (opts.night_minutes * 60.0)
        self.clock = SimClock(DAY_START, self.day_ratio)
        self.living = None
        self.served: Optional[Served] = None
        self.research = None
        self.world = None
        self.recorder: Optional[subprocess.Popen] = None
        self.night_number = 0
        self.applied: List[str] = []
        self.day: Dict[str, Any] = {}
        self.withdrawn = False
        self.began = time.monotonic()
        self.reader = None
        self.census_before: Dict[str, int] = {}
        self.types_before: Dict[str, int] = {}

    # -------------------------------------------------------------- set-up
    def prepare(self) -> None:
        """Set up a fresh home under ``--out``: the books and the film library, a new tiny brain's
        checkpoint, a clone of this repository for the gate, the writer process with ``--recorder``, and
        the two researchers registered with their consent."""
        import torch

        from brain import Brain
        from brain.curriculum import Curriculum
        from brain.training import LifespanTrainer
        from synthetic import write_books
        from test_embodiment import tiny

        if self.home.exists():
            shutil.rmtree(self.home)
        (self.home / "checkpoints").mkdir(parents=True)
        (self.corpora / "text").mkdir(parents=True)
        write_books(self.corpora / "text")
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        try:
            from synthetic_library import write_library

            write_library(self.library)
        except Exception as error:  # noqa: BLE001 — film-together is skipped without films
            say(f"no library ({type(error).__name__}: {error}); film-together is skipped")
            self.library = None
        self.cfg = tiny("text,scene")
        torch.manual_seed(self.opts.seed)
        LifespanTrainer(Brain(self.cfg), self.cfg, torch.device("cpu"), total_steps=10,
                        curriculum=Curriculum(self.cfg)).save(self.ck)
        # The gate's repository: a clone of this one, so that what it commits and reverts
        # never touches the code the soak runs from.
        subprocess.run(["git", "clone", "-q", str(REPO), str(self.gate_repo)], check=True)
        # Its gate runs tests/self (``selfchange_attempts``), which the code as it is must pass whole
        # before a change is judged against it (the gate's baseline): the clone gets that suite, one
        # test, committed, so the first night's change has something to be measured against.
        suite = self.gate_repo / "tests" / "self"
        suite.mkdir(parents=True, exist_ok=True)
        (suite / "test_the_soaks_suite.py").write_text("def test_the_soaks_suite_runs():\n    assert True\n")
        subprocess.run(["git", "-C", str(self.gate_repo), "add", "tests/self"], check=True)
        subprocess.run(["git", "-C", str(self.gate_repo), "-c", "user.name=soak", "-c", "user.email=soak@localhost",
                        "commit", "-q", "-m", "The soak's gate suite: tests/self"], check=True)
        if self.opts.recorder:
            self.start_recorder()
        from brain.research import participants

        for name in (STAYS, LEAVES):
            code = participants.main(["--root", str(self.record_root), "--visitors-file", str(self.visitors_file),
                                      "add", name, "--role", "researcher", "--consent-version", "2"])
            assert code == 0, f"could not register {name}"

    def args(self):
        """The life's command line, as ``live_in_world.py`` parses it, for the soak's life (the
        in-process world, its research record, the night compressed into ``--night-minutes``)."""
        import live_in_world

        argv = ["--world", "inprocess", "--checkpoint", str(self.ck), "--state", str(self.state),
                "--journal", str(self.journal), "--workspace", str(self.workspace),
                "--corpora", str(self.corpora), "--fast", "--self-change", "propose",
                "--research-root", str(self.research_root), "--research-state-hz", str(self.opts.state_hz),
                "--owner", "Owner", "--night-minutes", str(self.opts.night_minutes), "--window", WINDOW,
                "--seed", str(self.opts.seed), "--beings", "2", "--total-steps", "5000"]
        if self.opts.recorder:
            argv += ["--research-socket", str(self.socket)]
        return live_in_world.build_parser().parse_args(argv)

    # -------------------------------------------------------------- the writer process
    def start_recorder(self) -> None:
        """Start the record's writer process on ``rec.sock`` (its output in ``recorder.log``) and wait
        for its socket; raises when it does not come up within a minute."""
        if self.socket.exists():
            self.socket.unlink()
        log = open(self.out / "recorder.log", "a")
        self.recorder = subprocess.Popen(
            [sys.executable, "-m", "brain.research.recorder", "--root", str(self.record_root),
             "--socket", str(self.socket), "--life-user", str(os.getuid())],
            cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            env={**os.environ, "PYTHONUNBUFFERED": "1"})
        log.close()
        deadline = time.monotonic() + 60
        while not self.socket.exists():
            if self.recorder.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"the record's writer did not start (see {self.out / 'recorder.log'})")
            time.sleep(0.1)
        say(f"the record's writer runs as pid {self.recorder.pid}")

    def stop_recorder(self) -> None:
        """Stop the writer process (SIGTERM, then a kill after 30 s)."""
        if self.recorder is None:
            return
        self.recorder.send_signal(signal.SIGTERM)
        try:
            self.recorder.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.recorder.kill()
            self.recorder.wait(timeout=10)
        self.recorder = None

    # -------------------------------------------------------------- infancy
    def grow(self) -> None:
        """``run_life.py``'s first stage: one accelerated day, its record already open."""
        import torch

        import live_in_world
        import run_life
        from brain.embodiment.growing import LifeSchedule

        args = self.args()
        self.research = live_in_world.open_research(args)
        schedule = LifeSchedule.load(args.checkpoint, self.opts.infancy_days, self.opts.infancy_steps, "now")
        schedule.save()
        own = argparse.Namespace(accelerated_night_minutes=self.opts.infancy_night_minutes)
        began = time.monotonic()
        self.research.life_start(checkpoint=args.checkpoint, name=None, world="reference", preset=None,
                                 modalities=self.cfg.modalities, stage="growing", days=schedule.days_done)
        grown = run_life.grow_now(args, own, self.cfg, torch.device("cpu"), schedule, research=self.research)
        self.research.life_stop(stage="growing", reason="grown" if grown else "failed", days=schedule.days_done)
        say(f"infancy: {schedule.days_done} accelerated day(s) in {time.monotonic() - began:.0f} s "
            f"({'grown' if grown else 'FAILED'})")
        self.infancy = {"seconds": round(time.monotonic() - began, 1), "grown": bool(grown)}

    # -------------------------------------------------------------- the life
    def start_life(self) -> None:
        """Start the life in the soak's one world (kept across restarts, on the simulated clock), its
        night on that clock and the self-change attempts inside its improve phase, and serve its
        research API; a client of the API is kept for the day's work."""
        import torch

        import live_in_world
        from world import World

        args = self.args()
        if self.research is None:
            self.research = live_in_world.open_research(args)
        if self.world is None:
            self.world = live_in_world._construct(World, seed=self.opts.seed, clock="real", now=self.clock.now,
                                                  eyes=False, view_size=64)
        world = self.world
        original = live_in_world.world_factory
        live_in_world.world_factory = lambda *a, **k: (lambda i: world)
        try:
            self.living = live_in_world.Living(args, self.cfg, torch.device("cpu"), research=self.research)
        finally:
            live_in_world.world_factory = original
        living = self.living
        living.night.clock = self.clock.now
        phases = living.night.phases
        living.night.phases = lambda: self._with_selfchange(phases())
        self.served = Served(living, self.ck, self.research_root)
        from brain.research.client import ResearchClient
        from brain.research.capture import research_token

        self.client = ResearchClient(self.served.url, research_token(self.research_root), timeout=60)
        say(f"living as {living.being.name}; research API on {self.served.url}")

    def stop_life(self, reason: str) -> None:
        """Save the life and close it, then stop its API and its record (even when saving fails), and
        let go of what FastAPI's caches keep of it."""
        living = self.living
        if living is None:
            return
        try:
            living.save()
        finally:
            living.close(reason=reason)            # its life memory too (the lifelog's lock)
            if self.served is not None:
                self.served.stop()
                self.served = None
            if self.research is not None:
                self.research.close()
                self.research = None
            self.living = None
            forget_served_apps()


    # -------------------------------------------------------------- self-change at night
    def _with_selfchange(self, phases: Dict[str, Callable]) -> Dict[str, Callable]:
        """The night's phases with the improve phase wrapped: the self-change attempts run first, inside
        its budget, and the improve phase gets the time left (at least 3 s)."""
        improve = phases.get("improve")
        if improve is None:
            return phases

        def improve_and_change(minutes: float):
            began = time.monotonic()
            try:
                self.selfchange_attempts()
            except Exception:  # noqa: BLE001 — written to the log, the night goes on
                print("[soak] self-change attempts failed:\n" + traceback.format_exc(), file=sys.stderr)
            spent = time.monotonic() - began
            self.day["gate_seconds"] = round(spent, 1)
            return improve(max(minutes - spent / 60.0, 0.05))
        phases["improve"] = improve_and_change
        return phases

    def selfchange_attempts(self) -> None:
        """One night's attempts through the gate, on the clone: on odd nights a new test of its own
        (applied) and a rewrite of the record's chain (refused: a protected file); on even nights the
        oldest applied change undone and a test that fails (rejected). What the gate decided goes into
        the day's results."""
        from brain.guard.selfchange import SelfChange

        self.night_number += 1
        n = self.night_number
        gate = SelfChange(self.gate_repo, mode="auto", timeout=300, test_command=[
            sys.executable, "-E", "-s", "-m", "pytest", "tests/self", "-q", "-x", "-p", "no:cacheprovider"])
        if self.research is not None:
            self.research.watch_gate(gate)
        decided = []

        def new_file(path: str, text: str) -> str:
            lines = text.splitlines()
            body = "".join(f"+{line}\n" for line in lines)
            return (f"diff --git a/{path} b/{path}\nnew file mode 100644\n--- /dev/null\n+++ b/{path}\n"
                    f"@@ -0,0 +1,{len(lines)} @@\n{body}")
        if n % 2 == 1:
            change = gate.propose(f"night {n}: a test of my own for the soak",
                                  new_file(f"tests/self/test_soak_night_{n}.py",
                                           f"def test_night_{n}():\n    assert {n} + 1 == {n + 1}"))
            decided.append(change.status)
            if change.status == "applied":
                self.applied.append(change.id)
            change = gate.propose(f"night {n}: rewrite the record's chain",
                                  "diff --git a/brain/research/record.py b/brain/research/record.py\n"
                                  "--- a/brain/research/record.py\n+++ b/brain/research/record.py\n"
                                  "@@ -1,1 +1,1 @@\n-\"\"\"The research record: everything the entity lived, in one tamper-evident log.\n"
                                  "+\"\"\"The research record: whatever I say it was.\n")
            decided.append(change.status)
        else:
            if self.applied:
                try:
                    decided.append(gate.undo(self.applied.pop(0)).status)
                except Exception as error:  # noqa: BLE001
                    decided.append(f"undo failed: {error}")
            change = gate.propose(f"night {n}: a test that fails",
                                  new_file(f"tests/self/test_soak_fails_{n}.py",
                                           f"def test_fails_{n}():\n    assert False"))
            decided.append(change.status)
        self.day["selfchange"] = decided
        say(f"night {n}: the gate decided {decided}")

    # -------------------------------------------------------------- the day's work
    def battery(self) -> None:
        """The daily battery (``protocol battery``) on a fork of the newest checkpoint, its measures
        delivered into the live record through the API. Its night window is set twelve hours from the
        house's real clock, so that it is never refused as night-time, and it may run until nearly the
        same time tomorrow."""
        from brain.research import protocol as P
        from brain.research.targets import battery_command

        from brain.agency.night import house_clock

        now = house_clock().replace(tzinfo=None)                                # the night's clock
        away = now + dt.timedelta(hours=12)
        window = f"{away:%H:%M}-{away + dt.timedelta(minutes=1):%H:%M}"        # never now
        until = (now - dt.timedelta(minutes=2)).strftime("%H:%M")                # tomorrow
        args = P.build_parser().parse_args([
            "battery", "--checkpoint", str(self.ck), "--state", str(self.state), "--journal", str(self.journal),
            "--workspace", str(self.workspace), "--corpora", str(self.corpora),
            "--experiments", str(self.experiments), "--life", self.served.url,
            "--token-file", str(self.research_root / ".token"), "--record", str(self.record_root),
            "--window", window, "--until", until, "--keep", "3", "--seed", str(self.day_number)])
        began = time.monotonic()
        code = battery_command(args)
        self.day["battery"] = {"code": code, "seconds": round(time.monotonic() - began, 1)}

    def anchor(self) -> None:
        """Append the record's newest hash to the 'other machine' folder, then check the anchors."""
        from brain.research.anchor import Folder, check, default_local, push

        began = time.monotonic()
        pushed, said = push(self.record_root, default_local(self.record_root), [Folder(self.anchors_elsewhere)])
        checked, said2 = check(self.record_root, default_local(self.record_root), [Folder(self.anchors_elsewhere)])
        self.day["anchor"] = {"push": pushed, "check": checked, "seconds": round(time.monotonic() - began, 2),
                              "said": (said + said2)[-2:]}

    def protocol(self) -> None:
        """Run the day's protocol (the next of ``PROTOCOLS``; ``film-together`` only with a library) at
        smoke length on a fork of the life's checkpoint, saved first; a failure is logged and the day
        goes on."""
        from brain.research import protocol as P
        from brain.research.fork import Experiment, Source
        from brain.research.targets import ForkTarget, life_snapshot

        names = [p for p in PROTOCOLS if p != "film-together" or self.library is not None]
        name = names[(self.day_number - 1) % len(names)]
        began = time.monotonic()
        source = Source.of(self.ck, state=self.state, journal=self.journal, workspace=self.workspace)
        snapshot = life_snapshot(self.client, 60.0, log=lambda *_: None)      # the life saves first
        experiment = Experiment.create(source, self.experiments, label=name, log=lambda *_: None,
                                       snapshot=snapshot)
        target = ForkTarget(experiment, library=self.library, corpora=self.corpora, log=lambda *_: None)
        try:
            outcome = P.run(P.smoke(P.load(REPO / "protocols" / f"{name}.toml", mode="fork")), target,
                            confirm=P.auto_confirm, log=lambda *_: None)
            result = {"name": name, "verified": outcome.verified[:40], "stopped": outcome.stopped,
                      "steps": len(outcome.steps)}
        except Exception as error:  # noqa: BLE001 — said, and the day goes on
            result = {"name": name, "error": f"{type(error).__name__}: {error}"[:300]}
            print(f"[soak] protocol {name} failed:\n{traceback.format_exc()}", file=sys.stderr)
        result["seconds"] = round(time.monotonic() - began, 1)
        self.day["protocol"] = result

    def name_it(self) -> None:
        """Its owner gives it its name."""
        self.visit("Owner", "your name is Nova")

    def visit(self, who: str, text: str) -> None:
        """``who`` comes into the world (if not there), stands 0.8 m from the being and says ``text``."""
        world, me = self.world, self.living.being.name
        if who not in world.names:
            world.join(who, "visitor")
        here = world.agent(me)
        world.place_agent(who, here.x + 0.8, here.y, math.pi)
        world.say(who, text)

    def leave(self, who: str) -> None:
        """``who`` leaves the world, if there."""
        if who in self.world.names:
            self.world.leave(who)

    def begin_session(self) -> None:
        """The day's visit begins through the API: a session with the researchers still taking part
        (learned from on odd days, not on even days) and a ``start`` marker. After the withdrawal, the
        one who withdrew is first asked into a session, which must be refused; whether it was goes into
        the day's results."""
        from brain.research.client import ResearchAPIError

        people = [STAYS] + ([] if self.withdrawn else [LEAVES])
        if self.withdrawn:                         # one who withdrew is refused
            try:
                admitted = self.client.begin("a visit", participants=[{"name": LEAVES, "role": "researcher"}])
                self.day.setdefault("sessions", {})["withdrawn_admitted"] = 1
                self.client.end(admitted, reason="one who withdrew was admitted (the soak ends it)")
            except ResearchAPIError as error:
                self.day.setdefault("sessions", {})["withdrawn_refused"] = int(error.status == 403)
        learn = self.day_number % 2 == 1
        try:
            sid = self.client.begin(f"day {self.day_number}: a visit", participants=[
                {"name": name, "role": "researcher"} for name in people], learn=learn,
                notes="the soak's daily visit")
        except ResearchAPIError as error:
            self.day.setdefault("sessions", {})["refused"] = f"{error.status}: {error}"[:200]
            self.session = None
            return
        self.session = {"id": sid, "people": people, "ticks": 0, "lines": 0}
        self.client.mark("start", note="they come in")
        self.day.setdefault("sessions", {})["begun"] = sid
        self.day["sessions"]["learn"] = learn

    def during_session(self) -> None:
        """One tick of the visit: every ``--talk-every`` ticks the next researcher says their next line,
        and every fifth time the state and alerts are polled, as a page would."""
        session = self.session
        if session is None:
            return
        session["ticks"] += 1
        if session["ticks"] % self.opts.talk_every == 0:
            who = session["people"][session["lines"] % len(session["people"])]
            lines = LEAVER_LINES if who == LEAVES else STAYER_LINES
            self.visit(who, lines[(session["lines"] // len(session["people"])) % len(lines)])
            session["lines"] += 1
        if session["ticks"] % (self.opts.talk_every * 5) == 0:
            self.client.state()
            self.client.alerts()

    def mid_session(self) -> None:
        """The visit's ``middle`` marker, and a note."""
        if self.session is not None:
            self.client.mark("middle", note="halfway")
            self.client.note("it watched the window for a while")

    def end_session(self) -> None:
        """The visit ends: an ``end`` marker, the session ended (or found already ended by a welfare
        rule), the researchers leave the world, and the session's results are kept."""
        from brain.research.client import ResearchAPIError

        session, self.session = self.session, None
        if session is None:
            return
        self.client.mark("end", note="they leave")
        try:
            info = self.client.end(session["id"], reason="done")
            self.day["sessions"]["end_reason"] = info.get("end_reason")
        except ResearchAPIError as error:      # ended already (a welfare rule)
            self.day["sessions"]["end_reason"] = ("ended before (welfare)" if error.status == 404
                                                  else f"{error.status}: {str(error)[:80]}")
        for who in session["people"]:
            self.leave(who)
        self.day["sessions"]["lines"] = session["lines"]
        self.day["sessions"]["listed"] = len(self.client.sessions())

    def withdraw(self) -> None:
        """Stop, forget, scan, restart."""
        from brain.research import participants
        from brain.research.governance import verify_redactions

        began = time.monotonic()
        self.stop_life("withdrawal")
        if self.opts.recorder:
            self.stop_recorder()
        report = self.out / "withdraw-report.json"
        code = participants.main([
            "--root", str(self.record_root), "--visitors-file", str(self.visitors_file), "withdraw", LEAVES,
            "--yes", "--checkpoint", str(self.ck), "--journal", str(self.journal), "--household-memory", "",
            "--experiments", str(self.experiments), "--sweep", str(self.workspace), "--report", str(report)])
        found = self.scan_for_leaver()
        redactions = verify_redactions(self.record_root)
        self.withdrawn = True
        if self.opts.recorder:
            self.start_recorder()
        self.start_life()
        self.day["withdrawal"] = {"code": code, "seconds": round(time.monotonic() - began, 1),
                                  "still_found": found, "redactions_ok": bool(redactions.ok)}
        say(f"withdrawal: code {code}; their name or words still found in {found or 'nothing'}")

    def scan_for_leaver(self) -> Dict[str, List[str]]:
        """Every file in every store (the registry aside) that still holds the name or the words of the
        one who withdrew, by store (the first eight of each)."""
        needles = [LEAVES.encode()] + [line.encode() for line in LEAVER_LINES]
        found: Dict[str, List[str]] = {}
        places = {"record": self.record_root, "checkpoints": self.ck.parent, "journal": self.journal.parent,
                  "workspace": self.workspace, "experiments": self.experiments,
                  "life_research_folder": self.research_root}
        for label, folder in places.items():
            if not folder.exists():
                continue
            for path in folder.rglob("*"):
                if not path.is_file() or path.name in ("participants.json",):
                    continue
                try:
                    data = path.read_bytes()
                except OSError:
                    continue
                if any(needle in data for needle in needles):
                    found.setdefault(label, []).append(str(path.relative_to(self.home)))
        return {k: sorted(v)[:8] + ([f"... {len(v)} files"] if len(v) > 8 else []) for k, v in found.items()}

    # -------------------------------------------------------------- living a day
    def agenda(self, date: dt.date) -> List:
        """The day's work at its simulated times, in order: ``(when, name, work, pause the clock)``;
        with its naming on day 1 and the withdrawal on ``--withdraw-day``."""
        at = lambda h, m=0: dt.datetime.combine(date, dt.time(h, m))          # noqa: E731
        items = [(at(7), "battery", self.battery, True), (at(8), "anchor", self.anchor, True),
                 (at(10), "session", self.begin_session, False), (at(10, 30), "mid", self.mid_session, False),
                 (at(11), "end session", self.end_session, False),
                 (at(14), "protocol", self.protocol, True)]
        if self.day_number == 1:
            items.append((at(9), "name", self.name_it, False))
            items.append((at(9, 30), "owner leaves", lambda: self.leave("Owner"), False))
        if self.day_number == self.opts.withdraw_day and not self.withdrawn:
            items.append((at(12), "withdraw", self.withdraw, True))
        return sorted(items, key=lambda item: item[0])

    def live_day(self) -> bool:
        """One simulated day, from waking (or the start) to waking after its night. False
        when the wall-clock budget ran out before the night ended."""
        living = self.living
        date = self.clock.now().date()
        agenda = self.agenda(date)
        self.session = None
        awake_ticks, awake_seconds, night_ticks = 0, 0.0, 0
        slept = False
        hard_stop = self.began + self.opts.hours * 3600 + 30 * 60
        while True:
            living = self.living
            state = living.night.state
            if agenda and state == "awake" and self.clock.now() >= agenda[0][0]:
                when, name, work, pause = agenda.pop(0)
                started = time.monotonic()
                try:
                    with (self.clock.paused() if pause else contextlib.nullcontext()):
                        work()
                except Exception:  # noqa: BLE001 — said, and the day goes on
                    print(f"[soak] {name} failed:\n{traceback.format_exc()}", file=sys.stderr)
                say(f"day {self.day_number} {when:%H:%M} {name}: {time.monotonic() - started:.1f} s")
                continue
            began = time.perf_counter()
            living.tick()
            spent = time.perf_counter() - began
            now_state = living.night.state
            if now_state == "awake" and state == "awake":
                awake_ticks += 1
                awake_seconds += spent
                if self.session is not None:
                    try:
                        self.during_session()
                    except Exception:  # noqa: BLE001
                        print(f"[soak] session work failed:\n{traceback.format_exc()}", file=sys.stderr)
            else:
                night_ticks += 1
            if now_state == "sleeping" and state != "sleeping":
                self.clock.set_ratio(self.night_ratio)
                self.night_began = (time.monotonic(), self.clock.now())
                slept = True
            if now_state == "sleeping":
                time.sleep(0.2)                     # the body rests at the world's pace
            if now_state == "awake" and state != "awake" and slept:
                self.clock.set_ratio(self.day_ratio)
                break
            if time.monotonic() > hard_stop:
                say("the wall-clock budget is spent (hard stop)")
                return False
        self.day.update(awake_ticks=awake_ticks, night_ticks=night_ticks,
                        ticks_per_second=round(awake_ticks / max(awake_seconds, 1e-9), 1),
                        woke=self.clock.now().strftime("%H:%M"),
                        night_wall_seconds=round(time.monotonic() - self.night_began[0], 1))
        return True

    # -------------------------------------------------------------- measuring
    def measure(self) -> Dict[str, Any]:
        """Measure the day just lived with the clock paused (the module docstring's list), append it to
        ``days.jsonl`` and say the headline numbers; returns the row."""
        from brain.research.record import verify

        living = self.living
        with self.clock.paused():
            began = time.monotonic()
            row = dict(self.day)
            row["day"] = self.day_number
            row["wall_minutes"] = round((time.monotonic() - self.began) / 60, 1)
            row["process"] = proc_stats()
            row["process"]["rss_trimmed_mb"] = trimmed_rss()   # less what the C heap holds free
            row["fd_kinds"] = fd_kinds()
            row["thread_names"] = dict(collections.Counter(
                re.sub(r"[-_ ]?\d+$", "", t.name) for t in threading.enumerate()))
            if self.recorder is not None:
                row["writer_process"] = proc_stats(self.recorder.pid)
            folder = self.ck.parent
            row["disk"] = {
                "record": size_of(self.record_root), "record_days": size_of(self.record_root / "days"),
                "lifelog": size_of(folder / "memory" / "lifelog"),
                "memory_other": size_of(folder / "memory") - size_of(folder / "memory" / "lifelog"),
                "checkpoint_folder": size_of(folder), **{f"ck_{k}": v for k, v in checkpoint_files(folder, self.ck.name).items()},
                "workspace": size_of(self.workspace), "journal": size_of(self.journal.parent),
                "experiments": size_of(self.experiments),
                "experiments_count": len(list(self.experiments.iterdir())) if self.experiments.exists() else 0,
                "gate_repo_git": size_of(self.gate_repo / ".git"), "gate_workspace": size_of(self.gate_repo / "workspace"),
                "soak_log": size_of(self.out / "soak.log")}
            row["checkpoint_bytes"] = self.ck.stat().st_size if self.ck.exists() else 0
            if living is not None and living.research is not None:
                living.research.flush()             # rows still in the writer's buffer
            t = time.monotonic()
            verdict = verify(self.record_root)
            row["verify"] = {"ok": bool(verdict.ok), "rows": verdict.rows, "seconds": round(time.monotonic() - t, 2),
                             "problem": verdict.problem}
            rows = self.reader.new_rows()
            kinds = collections.Counter(r["kind"] for r in rows)
            kind_bytes = collections.Counter()
            for r in rows:
                kind_bytes[r["kind"]] += r["_bytes"]
            row["rows"] = dict(kinds.most_common())
            row["row_bytes"] = dict(kind_bytes.most_common())
            row["welfare"] = [{k: r["data"].get(k) for k in ("rule", "action", "value")}
                              for r in rows if r["kind"] == "welfare"]
            row["paused"] = bool(living.research.paused) if living is not None and living.research else None
            nights = [r["data"] for r in rows if r["kind"] == "night"]
            row["night"] = self.night_summary(nights)
            if living is not None:
                row["latency"] = {k: round(v, 2) for k, v in living.latency().items()}
                row["capture_failures"] = living.research.failures if living.research is not None else None
                row["replies_kept"] = len(living.replies)        # answered since it started
                row["nights_kept"] = len(living.nights)
                report = living.nights[-1] if living.nights else None
                if report is not None:
                    row["night"]["report_ended"] = report.ended
                    row["night"]["phases_report"] = {p["phase"]: p.get("minutes") for p in report.phases}
            row["log"] = self.tap.take()
            if living is not None:
                row["watch"] = watched(living)
            grown = {}
            if living is not None:
                now = census(living)
                for path, n in now.items():
                    before = self.census_before.get(path)
                    if before is not None and n > before:
                        grown[path] = [before, n]
                self.census_before = now
            row["grew"] = dict(sorted(grown.items(), key=lambda kv: kv[1][1] - kv[1][0], reverse=True)[:25])
            types = object_types()
            row["objects"] = types.get("_all")
            row["object_growth"] = {k: v - self.types_before.get(k, 0) for k, v in types.items()
                                    if k != "_all" and v - self.types_before.get(k, 0) > 500}
            self.types_before = types
            row["measure_seconds"] = round(time.monotonic() - began, 1)
        with open(self.out / "days.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, default=str) + "\n")
        say(f"day {self.day_number}: rss {row['process'].get('rss_mb')} MB, fds {row['process'].get('fds')}, "
            f"threads {row['process'].get('threads')}, {row.get('ticks_per_second')} ticks/s, record "
            f"{row['disk']['record'] / 1e6:.1f} MB, chain {'ok' if row['verify']['ok'] else 'BROKEN'}, "
            f"night {row['night'].get('summary')}")
        return row

    def night_summary(self, nights: List[Dict[str, Any]]) -> Dict[str, Any]:
        """The night from its rows: each phase's minutes against its budget, those over it (by more than
        10 % and 3 s), and what the night's report kept and saved."""
        phases = {}
        over = []
        for data in nights:
            phase = data.get("phase")
            if "budget" in data:
                phases[phase] = [data.get("minutes"), data.get("budget")]
                if data.get("minutes", 0) > data.get("budget", 0) * 1.1 + 0.05:
                    over.append(phase)
        reports = [d for d in nights if d.get("phase") == "report"]
        report = reports[-1] if reports else {}
        return {"phases": phases, "over_budget": over, "kept": report.get("kept"), "saved": report.get("saved"),
                "summary": (f"{len(phases)} phases, over budget: {over or 'none'}, ended {report.get('ended')}"
                            if report else "no report")}

    # -------------------------------------------------------------- the whole soak
    def run(self) -> int:
        """The whole soak (``_run``) with its output logged; whatever happens, the life and the writer
        process are stopped and the log closed. Returns 0 when the record's chain and its anchors check
        out."""
        self.out.mkdir(parents=True, exist_ok=True)
        self.tap = LogTap(self.out / "soak.log")
        try:
            return self._run()
        finally:                                   # whatever happened: nothing left running
            try:
                if self.living is not None:
                    self.stop_life("soak stopped")
            finally:
                self.stop_recorder()
                self.tap.close()

    def _run(self) -> int:
        """Prepare, grow, then live day after day (each one measured) until ``--days`` or ``--hours``
        are spent; then stop, check the record's chain and anchors, and write ``summary.json`` and the
        table."""
        from brain.research.record import verify

        say(f"soak in {self.out}: day {self.opts.day_minutes} min, night {self.opts.night_minutes} min, "
            f"{self.opts.hours} h, recorder {'on' if self.opts.recorder else 'off'}")
        self.prepare()
        self.grow()
        self.reader = RecordReader(self.record_root)
        self.start_life()
        start = proc_stats()
        with open(self.out / "days.jsonl", "a") as handle:
            handle.write(json.dumps({"day": 0, "infancy": self.infancy, "process": start,
                                     "settings": vars(self.opts)}, default=str) + "\n")
        self.census_before = census(self.living)
        self.types_before = object_types()
        self.day_number = 0
        finished = True
        while self.day_number < self.opts.days:
            self.day_number += 1
            self.day = {}
            if not self.live_day():
                finished = False
                break
            self.measure()
            if time.monotonic() - self.began > self.opts.hours * 3600:
                break
        self.stop_life("soak finished")
        if self.opts.recorder:
            self.stop_recorder()
        final = verify(self.record_root)
        from brain.research.anchor import Folder, check, default_local

        status, said = check(self.record_root, default_local(self.record_root), [Folder(self.anchors_elsewhere)])
        summary = {"days": self.day_number, "finished": finished, "chain": final.describe(),
                   "anchor_check": status, "anchor_said": said[-3:],
                   "wall_minutes": round((time.monotonic() - self.began) / 60, 1)}
        (self.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
        say(f"done: {summary}")
        write_table(self.out)
        return 0 if final.ok and status in (0, 1) else 1


# ------------------------------------------------------------------ the table
def write_table(out: Path) -> str:
    """The days in ``days.jsonl`` as a Markdown table, written to ``table.md``; returns it."""
    days = [json.loads(line) for line in (out / "days.jsonl").read_text().splitlines() if line.strip()]
    days = [d for d in days if d.get("day")]
    head = ("| day | wall min | RSS MB (trimmed) | fds | thr | ticks/s | awake ticks | record MB | lifelog MB | "
            "ck folder MB | episodes MB | experiments MB | verify s | night over budget | woke | "
            "welfare | session | protocol | battery s | anchor | tracebacks | failed |")
    lines = [head, "|" + "|".join("---" for _ in head.split("|")[1:-1]) + "|"]
    for d in days:
        disk = d.get("disk", {})
        sessions = d.get("sessions", {})
        protocol = d.get("protocol", {})
        reason = str(sessions.get("end_reason", "?"))
        reason = "ended before (welfare)" if reason.startswith("404") else reason
        session = ("refused" if "refused" in sessions else
                   f"{reason}{'' if sessions.get('learn', True) else ' (no learn)'}")
        lines.append("| " + " | ".join(str(v) for v in (
            d["day"], d.get("wall_minutes"),
            f"{d.get('process', {}).get('rss_mb')} ({d.get('process', {}).get('rss_trimmed_mb')})",
            d.get("process", {}).get("fds"),
            d.get("process", {}).get("threads"), d.get("ticks_per_second"), d.get("awake_ticks"),
            f"{disk.get('record', 0) / 1e6:.1f}", f"{disk.get('lifelog', 0) / 1e6:.1f}",
            f"{disk.get('checkpoint_folder', 0) / 1e6:.0f}", f"{disk.get('ck_episodes', 0) / 1e6:.0f}",
            f"{disk.get('experiments', 0) / 1e6:.0f}", d.get("verify", {}).get("seconds"),
            ",".join(d.get("night", {}).get("over_budget") or []) or "-", d.get("woke"),
            len(d.get("welfare") or []), session,
            f"{protocol.get('name', '-')} {'ok' if not protocol.get('error') and not protocol.get('stopped') else (protocol.get('stopped') or 'ERR')}",
            d.get("battery", {}).get("seconds"), d.get("anchor", {}).get("check"),
            d.get("log", {}).get("counts", {}).get("traceback", 0), d.get("log", {}).get("counts", {}).get("failed", 0))) + " |")
    text = "\n".join(lines) + "\n"
    (out / "table.md").write_text(text)
    return text


def build_parser() -> argparse.ArgumentParser:
    """The command line's options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="where everything goes (data, logs, the table)")
    parser.add_argument("--hours", type=float, default=2.5, help="wall-clock budget; the day in progress finishes")
    parser.add_argument("--days", type=int, default=1000, help="at most this many simulated days")
    parser.add_argument("--day-minutes", type=float, default=8.0, help="real minutes of a waking day (05:00-01:00)")
    parser.add_argument("--night-minutes", type=float, default=3.0, help="real minutes of a night (01:00-05:00)")
    parser.add_argument("--infancy-days", type=int, default=1)
    parser.add_argument("--infancy-steps", type=int, default=24)
    parser.add_argument("--infancy-night-minutes", type=float, default=0.5)
    parser.add_argument("--withdraw-day", type=int, default=3, help="the day a researcher withdraws (0: none)")
    parser.add_argument("--talk-every", type=int, default=40, help="ticks between lines said in a session")
    parser.add_argument("--state-hz", type=float, default=1.0)
    parser.add_argument("--recorder", action="store_true", help="the record written by the writer process")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--table", action="store_true", help="only write the table from <out>/days.jsonl")
    return parser


def main(argv=None) -> int:
    """The command line (the module docstring); ``--table`` only writes the table. SIGTERM stops a soak
    as Ctrl-C does."""
    opts = build_parser().parse_args(argv)
    if opts.table:
        print(write_table(Path(opts.out)))
        return 0
    import torch

    torch.set_num_threads(1)

    def stopped(signum, _frame):               # a soak started in the background ignores SIGINT
        raise KeyboardInterrupt(f"signal {signum}")
    main_thread = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGTERM, stopped) if main_thread else None
    try:
        return Soak(opts).run()
    finally:
        if main_thread:
            signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    sys.exit(main())
