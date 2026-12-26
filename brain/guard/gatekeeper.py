"""The self-change gate's own process: the one place a change to its code is judged, kept or
undone (docs/self-change.md, "The gate's own process").

**Why a process of its own.** The gate (``selfchange.py``) used to run inside the life, with the
tree it guards open for writing. A change it kept then ran in the same process as the gate: it
could call the gate's apply itself, rewrite ``PROTECTED`` in memory, or simply open any file of
its code and write it. The protected set bound diffs, not what kept code does. Now:

* **The life cannot write its code.** Its code tree belongs to another account (the gate's)
  and, in the containers, is mounted read-only into the life's container. The folders it does
  write (``DATA_FOLDERS``: checkpoints, workspace, corpora, research, experiments) are its own,
  in its home beside the tree, reached through links in the tree that are the gate's too.
* **The gate is another process, as another account.** The deployment starts it (compose
  service ``selfchange``; ``hbp-selfchange.service`` in the accounts' way), never the life, as
  ``hbp-selfchange``, the account that owns the tree. Its own code is the deployment's (the
  image's, or the owner's checkout), run by path (``python -I .../brain/guard/gatekeeper.py``)
  and loaded from ``brain/guard/`` alone (``load_guard``): never the package ``brain``, whose
  ``__init__`` is the being's to change, and never the tree it guards. ``PROTECTED`` is what
  that code says, read in that process: nothing the life's process holds in memory is asked.
* **The life only asks.** A Unix socket (``/run/hbp-selfchange/selfchange.sock``) answers the
  life's account and the owner's, read from the socket itself (``SO_PEERCRED``) before a byte
  of the request is read; anyone else is refused. The life may ask for the gate's state and its
  changes, propose a change (a diff and its reason) and undo one that was kept; only the owner
  (or the gate's own account) may approve one that waits. What comes back is the verdict. The
  gate's own record (``changes.jsonl`` in its state folder) keeps every diff, its reason, who
  asked and what became of it; its log says each request and verdict.

The life's side is ``GateClient``: it answers as ``SelfChange`` did for everything the life uses
(``propose``, ``changes``, ``undo``, ``describe`` ...) and holds nothing that applies a change.
Where no gate process is set up for the life, or the code it runs is writable by its own
process, no change can be kept safely: ``connect`` gives ``Off``, which refuses every change and
says why, loudly, at the start. There is never a weaker gate in the life's own process.

    python -I brain/guard/gatekeeper.py serve --repo TREE --state DIR --socket S --life-uid 10001
    python -m brain.guard.gatekeeper status|list|show ID|approve ID|undo ID [--socket S]

**Protocol** (as the gate container's, ``sidecar.py``): one request per connection, each way a
4-byte big-endian length and JSON. ``{"op": "status", "mode"}``, ``{"op": "list", "limit"}``,
``{"op": "show", "id"}``, ``{"op": "propose", "reason", "diff", "mode", "timeout"}``,
``{"op": "undo", "id"}``, ``{"op": "approve", "id"}`` -> ``{"ok": true, ...}`` (a change as its
record's row), or ``{"ok": false, "error"}``.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import pwd
import socket
import stat
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union


def load_guard(folder: Optional[Path] = None) -> Tuple[ModuleType, ModuleType, ModuleType]:
    """``containment``, ``sidecar`` and ``selfchange`` from the folder this file is in (or
    ``folder``), as the package ``hbp_guard``: the gate's own code, read from ``brain/guard/``
    alone. Importing them as ``brain.guard...`` would run ``brain/__init__.py`` first, which is
    the being's to change; these four files are in the protected set."""
    folder = Path(folder or Path(__file__).resolve().parent)
    if "hbp_guard" not in sys.modules:
        spec = importlib.util.spec_from_file_location("hbp_guard", folder / "__init__.py",
                                                      submodule_search_locations=[str(folder)])
        package = importlib.util.module_from_spec(spec)
        sys.modules["hbp_guard"] = package
        spec.loader.exec_module(package)
    return (importlib.import_module("hbp_guard.containment"), importlib.import_module("hbp_guard.sidecar"),
            importlib.import_module("hbp_guard.selfchange"))


if __package__:
    from . import containment, selfchange, sidecar
else:                      # run by its path (python -I .../brain/guard/gatekeeper.py): brain/guard alone
    containment, sidecar, selfchange = load_guard()

Change = selfchange.Change
MODES = selfchange.MODES

SOCKET_ENV = "HBP_SELFCHANGE_SOCKET"
DEFAULT_SOCKET = "/run/hbp-selfchange/selfchange.sock"
#: The folders the life writes, in its home beside its code tree, reached through links of
#: the gate's in the tree (``checkpoints -> ../checkpoints``): its data, never code, and all of
#: them in the protected set, so no change reaches them.
DATA_FOLDERS: Tuple[str, ...] = ("checkpoints", "workspace", "corpora", "research", "experiments")
#: The most a request may be, and the most a diff (and its reason) in it.
REQUEST_LIMIT = 2 << 20
MAX_DIFF = 1 << 20
MAX_REASON = 4000
#: How long a request may take to arrive and a quick answer (status, list) to come back.
IO_SECONDS = 10.0
#: Beyond a change's own time limit: checking it, its copy, committing it.
CHANGE_SECONDS = 300.0
#: How often, by day, the gate looks whether the tree's commit has the count its suite passes
#: (``GateServer.watch_baselines``), and the house's night it leaves to the night's own changes
#: (``$HBP_NIGHT_WINDOW``, the life's: 01:00-05:00 on the house's clock by default).
BASELINE_EVERY = 300.0
NIGHT_ENV, NIGHT_DEFAULT = "HBP_NIGHT_WINDOW", "01:00-05:00"
#: The ops the life may ask for; the owner may also ``approve``.
LIFE_OPS = ("status", "list", "show", "propose", "undo")
OWNER_OPS = LIFE_OPS + ("approve",)


class GateError(RuntimeError):
    """The gate process did not do what was asked: it does not answer, or it refused."""


class GateUnavailable(GateError):
    """The gate process does not answer (not running, or the connection broke)."""


class GateRefused(GateError):
    """The gate process answered no (who asked, or what was asked)."""


def row(change: Change, diff: bool = True) -> Dict[str, Any]:
    """A change as its record keeps it (without its diff, for a list)."""
    out = asdict(change)
    if not diff:
        out["diff"] = ""
    return out


def change_of(data: Any) -> Change:
    """A change from a row the gate sent (fields this code does not know are left out);
    ``GateError`` for anything that is not one."""
    if not isinstance(data, dict) or not isinstance(data.get("id"), str):
        raise GateError(f"the gate sent something that is not a change: {str(data)[:120]}")
    known = set(Change.__dataclass_fields__)
    try:
        return Change(**{k: v for k, v in data.items() if k in known})
    except TypeError as error:
        raise GateError(f"the gate sent a change this code cannot read: {error}") from None


def uid_of(who: Union[str, int]) -> int:
    """An account's uid, from its number or its name."""
    text = str(who).strip()
    return int(text) if text.isdigit() else pwd.getpwnam(text).pw_uid


def writable_code(repo: Union[str, Path], skip: Sequence[str] = DATA_FOLDERS) -> str:
    """The first file or folder of the code tree ``repo`` this process could write (its path,
    relative), or "" when there is none: the tree itself, every folder and file in it, ``.git``
    included, links not followed. The life's own folders (``DATA_FOLDERS``, at the top of the
    tree: links to its home, or its folders there) are not code and are not looked in. Root can
    write everything that is not mounted read-only, so for root this is the first path."""
    top = Path(repo)
    if not top.is_dir():
        return ""
    if os.access(top, os.W_OK):
        return "."
    for folder, dirs, files in os.walk(top, followlinks=False):
        here = Path(folder)
        if here == top:
            dirs[:] = [d for d in dirs if d not in skip]
            files = [f for f in files if f not in skip]
        for name in sorted(dirs) + sorted(files):
            path = here / name
            try:
                if stat.S_ISLNK(os.lstat(path).st_mode):
                    continue
            except OSError:
                continue
            if os.access(path, os.W_OK):
                return str(path.relative_to(top))
    return ""


# ------------------------------------------------------------------ the gate's process
class GateServer:
    """The gate's own process: a ``SelfChange`` over the tree it guards, answering the life and
    the owner on its socket. ``life_uids`` may ask what ``LIFE_OPS`` names; ``owner_uids`` (and
    this process's own account, which only the owner can act as) all of ``OWNER_OPS``, unless
    it is also named as the life's; anyone else is refused before a byte is read. ``credentials(conn)`` gives the peer's uid (the
    kernel's, ``SO_PEERCRED``, unless a test injects its own). One change, undo or approval at a
    time; a status or a list is answered meanwhile."""

    def __init__(self, gate, socket_path: Union[str, Path], life_uids: Iterable[int],
                 owner_uids: Iterable[int] = (), credentials: Callable[[socket.socket], int] = sidecar.peer_uid,
                 log: Callable[[str], None] = print, connections: int = 8):
        self.gate = gate
        self.socket_path = Path(socket_path)
        self.life_uids = frozenset(int(u) for u in life_uids)
        # An account named as the life's is the life's, whatever else it is: it never approves.
        self.owner_uids = (frozenset(int(u) for u in owner_uids) | {os.getuid()}) - self.life_uids
        self.credentials = credentials
        self.log = log
        self._slots = threading.BoundedSemaphore(connections)
        self._work = threading.Lock()
        self._server: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._stopping = threading.Event()

    # ------------------------------------------------------------ serving
    def bind(self) -> "GateServer":
        """Bind the Unix socket (replacing a stale socket file, never anything else) and listen.
        Anyone who reaches the file may connect (the life mounts its folder read-only); who may
        ask is the peer's uid, read from the socket."""
        path = self.socket_path
        if path.is_symlink() or path.exists():
            if not stat.S_ISSOCK(os.lstat(path).st_mode):
                raise ValueError(f"{path} exists and is not a socket: not replaced")
            path.unlink()
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(path))
        os.chmod(path, 0o666)
        server.listen(16)
        self._server = server
        return self

    def serve_forever(self) -> None:
        """Accept connections until ``stop``: a peer that may not ask, or that comes when every
        slot is taken, is refused and closed before any of its request is read; anyone else gets
        a thread of its own (``_client``)."""
        if self._server is None:
            self.bind()
        server = self._server
        server.settimeout(0.5)
        while not self._stopping.is_set():
            try:
                conn, _ = server.accept()
            except socket.timeout:
                continue
            except OSError:
                if self._stopping.is_set():
                    break
                time.sleep(0.05)
                continue
            try:
                uid = self.credentials(conn)
            except OSError as error:
                self._refuse(conn, f"whose connection this is cannot be read: {error}")
                continue
            if uid not in self.life_uids and uid not in self.owner_uids:
                self.log(f"[gate] refused uid {uid}: only the life's account and the owner's may ask")
                self._refuse(conn, f"uid {uid} may not ask the self-change gate (only the life's account and the owner's)")
                continue
            if not self._slots.acquire(blocking=False):
                self._refuse(conn, "the gate is answering as many as it may; try again")
                continue
            threading.Thread(target=self._client, args=(conn, uid), daemon=True, name="gate-client").start()

    def start(self) -> "GateServer":
        """Bind and serve in a thread (tests, and the owner's one-machine trials)."""
        if self._server is None:
            self.bind()
        self._thread = threading.Thread(target=self.serve_forever, daemon=True, name="gate")
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop accepting; the serving loop ends before its socket is closed."""
        self._stopping.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)
        if self._server is not None:
            try:
                self._server.close()
            except OSError:
                pass

    def baseline_now(self, now: Optional[time.struct_time] = None) -> str:
        """By day, what the suite passes on the tree's commit, made now unless it is kept
        (``SelfChange.prepare_baseline``: at the lowest priority), so that after the owner's commit
        (``./hbp update``, or any) the night's first change is tested once, not twice. Not in the
        house's night (the night's changes make it then, as they need it), nor while the gate is
        deciding a change. Says what it did."""
        if in_night(os.environ.get(NIGHT_ENV) or NIGHT_DEFAULT, now):
            return "the house's night: left to the night's changes"
        if not self._work.acquire(blocking=False):
            return "busy with a change"
        try:
            prepare = getattr(self.gate, "prepare_baseline", None)
            said = prepare() if prepare is not None else "not needed"
        finally:
            self._work.release()
        if said.startswith(("made", "not made")):
            self.log(f"[gate] the suite's count on the tree as it is, by day: {said}")
        return said

    def watch_baselines(self, every: float = BASELINE_EVERY) -> "GateServer":
        """Look every ``every`` seconds, until ``stop``, whether the tree's commit has its count
        (``baseline_now``), on a thread of its own."""
        def watch() -> None:
            while not self._stopping.is_set():
                try:
                    self.baseline_now()
                except Exception as error:  # noqa: BLE001 — the gate answers on, and the night makes it
                    self.log(f"[gate] the suite's count by day did not run: {type(error).__name__}: {error}")
                self._stopping.wait(every)

        threading.Thread(target=watch, daemon=True, name="gate-baselines").start()
        return self

    def _refuse(self, conn: socket.socket, why: str) -> None:
        """Answer no, and close."""
        try:
            sidecar.send(conn, {"ok": False, "error": why}, timeout=2.0)
        except OSError:
            pass
        finally:
            conn.close()

    def _client(self, conn: socket.socket, uid: int) -> None:
        """One connection's thread: read the request, answer it (an invalid one with its error),
        and free the slot."""
        try:
            try:
                request = sidecar.receive(conn, REQUEST_LIMIT)
                answer = self.answer(request, uid)
            except (ValueError, TypeError, KeyError) as error:
                answer = {"ok": False, "error": str(error)[:500]}
            except OSError as error:
                self.log(f"[gate] a request did not arrive: {error}")
                return
            try:
                sidecar.send(conn, answer, timeout=60.0)
            except OSError as error:
                self.log(f"[gate] the answer could not be sent: {error}")
        finally:
            conn.close()
            self._slots.release()

    # ------------------------------------------------------------ answering
    def who(self, uid: int) -> str:
        """Who asked, as the record says it: the owner (or the gate's own account), or the life."""
        return "the owner" if uid in self.owner_uids else "the life"

    def answer(self, request: Any, uid: int) -> Dict[str, Any]:
        """The answer to one request from ``uid`` (the module docstring's protocol);
        ``ValueError`` for a request that is not one."""
        if not isinstance(request, dict):
            raise ValueError("a request is a JSON object")
        op = request.get("op")
        allowed = OWNER_OPS if uid in self.owner_uids else LIFE_OPS
        if op not in OWNER_OPS:
            raise ValueError(f"no such request: {str(op)[:40]!r}")
        if op not in allowed:
            self.log(f"[gate] refused {op} from {self.who(uid)} (uid {uid}): only the owner may")
            return {"ok": False, "error": f"only the owner may {op} a change"}
        if op == "status":
            return self.status(_mode(request))
        if op == "list":
            return self.listing(request)
        if op == "show":
            return {"ok": True, "change": row(self._change(request))}
        if op == "propose":
            return self.propose(request, uid)
        return self.decide(op, request, uid)

    def status(self, asked: Optional[str] = None) -> Dict[str, Any]:
        """The owner's mode, the mode it acts in for the one asking (``asked`` can only lower
        it) and why, where a change's tests run, the tree's commit and the gate's own code."""
        effective, why, where = self.gate._mode_and_where(asked)     # where: only when it is auto
        head = selfchange._git(self.gate.repo, "rev-parse", "HEAD", check=False).stdout.strip()
        changes = list(self.gate.changes.values())
        return {"ok": True, "mode": self.gate.mode, "effective": effective, "why": why,
                "where": where.place if where is not None else "", "where_why": where.why if where is not None else why,
                "tree": head, "code": own_code(), "changes": len(changes),
                "pending": sum(c.status == "new" for c in changes)}

    def listing(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Its last ``limit`` changes (at most 500), oldest first, without their diffs. The record
        is read again first when no change is being decided (the owner's command line may have
        written to it)."""
        limit = request.get("limit", 50)
        if not isinstance(limit, int) or not 0 < limit <= 500:
            raise ValueError("a limit is a whole number from 1 to 500")
        if self._work.acquire(blocking=False):
            try:
                self.gate.reload()
            finally:
                self._work.release()
        changes = sorted(self.gate.changes.values(), key=lambda c: c.created)[-limit:]
        return {"ok": True, "changes": [row(c, diff=False) for c in changes]}

    def _change(self, request: Dict[str, Any]) -> Change:
        """The change a request names; ``ValueError`` when there is none."""
        ident = request.get("id")
        if not isinstance(ident, str) or ident not in self.gate.changes:
            raise ValueError(f"no change {str(ident)[:40]!r}")
        return self.gate.changes[ident]

    def propose(self, request: Dict[str, Any], uid: int) -> Dict[str, Any]:
        """A change through the gate (``SelfChange.propose``), whatever the one asking says
        about it: the paths it touches are checked here against this process's own protected
        set, its tests run contained here, and it is committed here or not at all."""
        reason, diff = request.get("reason"), request.get("diff")
        if not isinstance(reason, str) or not isinstance(diff, str):
            raise ValueError("a change is a reason and a diff, both text")
        if len(diff) > MAX_DIFF or len(reason) > MAX_REASON:
            raise ValueError(f"a change is at most {MAX_DIFF} characters of diff and {MAX_REASON} of reason")
        timeout = request.get("timeout")
        if timeout is not None and (not isinstance(timeout, (int, float)) or timeout != timeout or timeout <= 0):
            raise ValueError("a time limit is a number of seconds")
        mode = _mode(request)
        who = self.who(uid)
        with self._work:
            self.gate.reload()
            change = self.gate.propose(reason, diff, mode=mode, timeout=timeout, by=who)
        self.log(f"[gate] {change.id} from {who}: {change.status} ({', '.join(change.files) or 'no files'}): "
                 f"{change.detail[:160]}")
        return {"ok": True, "change": row(change)}

    def decide(self, op: str, request: Dict[str, Any], uid: int) -> Dict[str, Any]:
        """``undo`` a kept change (a revert commit), or ``approve`` one that waits (the owner's
        alone): the gate's own engine decides; its refusal comes back as the error."""
        ident = request.get("id")
        if not isinstance(ident, str) or len(ident) > 64:
            raise ValueError("a change's id is text")
        with self._work:
            self.gate.reload()
            if ident not in self.gate.changes:
                return {"ok": False, "error": f"no change {ident!r}"}
            try:
                change = self.gate.undo(ident) if op == "undo" else self.gate.approve(ident)
            except (ValueError, RuntimeError) as error:
                return {"ok": False, "error": str(error)[:500]}
        self.log(f"[gate] {op} {ident} by {self.who(uid)}: {change.status}: {change.detail[:160]}")
        return {"ok": True, "change": row(change)}


def in_night(window: str, now: Optional[time.struct_time] = None) -> bool:
    """Whether ``now`` (default this moment, this process's local time: the house's in the
    containers) is inside the night ``window`` (``HH:MM-HH:MM``, perhaps over midnight); a window
    that does not read is the default one."""
    def minutes(text: str) -> int:
        hours, _, mins = text.strip().partition(":")
        return int(hours) * 60 + int(mins)

    try:
        start, end = (minutes(part) for part in str(window).split("-", 1))
    except ValueError:
        start, end = (minutes(part) for part in NIGHT_DEFAULT.split("-", 1))
    now = time.localtime() if now is None else now
    at = now.tm_hour * 60 + now.tm_min
    return start <= at < end if start <= end else (at >= start or at < end)


def _mode(request: Dict[str, Any]) -> Optional[str]:
    """The stricter mode a request asks for (None: the owner's); ``ValueError`` for another word."""
    mode = request.get("mode")
    if mode in (None, ""):
        return None
    if mode not in MODES:
        raise ValueError(f"a mode is one of {', '.join(MODES)}")
    return mode


def own_code() -> str:
    """Where the gate's own code is and which commit: the folder above ``brain/guard/`` and its
    git commit, or the image's (``/opt/hbp/source``) where it is not a checkout of its own."""
    folder = Path(__file__).resolve().parents[2]
    head = subprocess.run(["git", *selfchange.GIT_SAFE, "-C", str(folder), "-c", f"safe.directory={folder}",
                           "rev-parse", "HEAD"], capture_output=True, text=True, check=False).stdout.strip()
    if not head:
        try:
            head = Path("/opt/hbp/source").read_text().strip()
        except OSError:
            head = "unknown"
    return f"{folder} at {head[:12]}"


# ------------------------------------------------------------------ the life's side
class GateClient:
    """The life's side of the gate: it asks the gate process, and holds nothing that applies a
    change. It answers as ``SelfChange`` did for what the life uses: ``repo`` (its code tree as
    it sees it, read-only: the catalogue of what it may change and the files' text come from
    there), ``mode`` and ``timeout`` (what it asks for: they can only lower the owner's),
    ``propose``, ``changes``, ``undo``, ``approve`` (refused unless the owner asks), ``pending``,
    ``describe`` and ``effective_mode``. ``_save`` is called with every decision it hears of
    (the research record watches it, as it watched the gate's own)."""

    def __init__(self, socket_path: Union[str, Path], repo: Union[str, Path], mode: str = "auto",
                 timeout: float = 3600.0, answer_seconds: float = IO_SECONDS):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.socket_path = Path(socket_path)
        self.repo = Path(repo)
        self.asked = mode
        self.timeout = float(timeout)
        self.answer_seconds = float(answer_seconds)

    def ask(self, request: Dict[str, Any], seconds: Optional[float] = None) -> Dict[str, Any]:
        """One request, its answer; a fresh connection each time. ``GateUnavailable`` when the
        gate cannot be reached or does not answer in time, ``GateRefused`` when it says no."""
        seconds = self.answer_seconds if seconds is None else float(seconds)
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            conn.settimeout(min(seconds, self.answer_seconds))
            conn.connect(str(self.socket_path))
            try:
                sidecar.send(conn, request)
            except (BrokenPipeError, ConnectionResetError):
                pass                   # it refused before reading (who asked is read first): its answer is here
            answer = sidecar.receive(conn, sidecar.ANSWER_LIMIT, timeout=seconds)
        except (OSError, ValueError) as error:
            raise GateUnavailable(f"the self-change gate does not answer at {self.socket_path} ({error})") from None
        finally:
            conn.close()
        if not isinstance(answer, dict) or not answer.get("ok"):
            said = answer.get("error") if isinstance(answer, dict) else answer
            raise GateRefused(f"the self-change gate refused: {said}")
        return answer

    def _save(self, change: Change) -> None:
        """Every decision this side hears of (a proposal's, an undo's, an approval's), as the
        gate's own record keeper was called: the research record wraps it."""

    # ------------------------------------------------------------ what it may ask
    def status(self) -> Dict[str, Any]:
        """The gate's state, for the mode this side asks for (``GateError`` when it does not answer)."""
        return self.ask({"op": "status", "mode": self.asked})

    def unavailable(self) -> str:
        """Why no change can be made now ("" when the gate answers)."""
        try:
            self.status()
        except GateError as error:
            return str(error)
        return ""

    @property
    def mode(self) -> str:
        """The mode its changes are decided in: the stricter of the owner's and what it asks
        for; ``off`` when the gate does not answer."""
        try:
            return selfchange.stricter(str(self.status().get("mode") or "off"), self.asked)
        except (GateError, ValueError):
            return "off"

    def effective_mode(self) -> Tuple[str, str]:
        """The mode it acts in now and why, when that is not the owner's."""
        try:
            status = self.status()
        except GateError as error:
            return "off", str(error)
        return str(status.get("effective") or "off"), str(status.get("why") or "")

    @property
    def changes(self) -> Dict[str, Change]:
        """Its changes by id (the newest 500, without their diffs: ``show`` has a diff); empty
        when the gate does not answer (``unavailable`` says why)."""
        try:
            answer = self.ask({"op": "list", "limit": 500})
            return {c.id: c for c in (change_of(r) for r in answer.get("changes") or [])}
        except GateError:
            return {}

    def show(self, change_id: str) -> Change:
        """One change with its diff (``GateError`` when there is none, or no answer)."""
        return change_of(self.ask({"op": "show", "id": str(change_id)}).get("change"))

    def pending(self) -> List[Change]:
        """The changes waiting for the owner."""
        return [c for c in self.changes.values() if c.status == "new"]

    def propose(self, reason: str, diff: str) -> Change:
        """A change put to the gate: what became of it. When the gate does not answer or refuses
        the request itself, the change comes back ``refused``, saying why; nothing was changed."""
        request = {"op": "propose", "reason": str(reason), "diff": str(diff), "mode": self.asked,
                   "timeout": max(float(self.timeout), 1.0)}
        try:
            change = change_of(self.ask(request, self.timeout + CHANGE_SECONDS).get("change"))
        except GateError as error:
            change = Change(id=uuid.uuid4().hex[:10], reason=str(reason).strip()[:2000], diff=str(diff),
                            status="refused", detail=f"the gate did not take it: {error}", decided=time.time(),
                            by="the life")
        self._save(change)
        return change

    def _decision(self, op: str, change_id: str) -> Change:
        """``undo`` or ``approve`` asked of the gate; its refusal as ``ValueError``, no answer as
        ``GateUnavailable`` (a ``RuntimeError``)."""
        try:
            answer = self.ask({"op": op, "id": str(change_id)}, CHANGE_SECONDS)
        except GateRefused as error:
            raise ValueError(str(error)) from None
        change = change_of(answer.get("change"))
        self._save(change)
        return change

    def undo(self, change_id: str) -> Change:
        """Revert a kept change, through the gate (a revert commit, its record says so)."""
        return self._decision("undo", change_id)

    def approve(self, change_id: str) -> Change:
        """Apply a waiting change: the gate does it only when the owner asks."""
        return self._decision("approve", change_id)

    def describe(self, limit: int = 10) -> str:
        """The gate's mode and its last ``limit`` changes, one line each (and the detail of those
        refused, failed or waiting), for the owner."""
        try:
            status = self.status()
        except GateError as error:
            return f"Self-change: the gate does not answer ({error}); changes wait until it does"
        mode, why, where = status.get("effective"), status.get("why") or "", status.get("where") or ""
        if mode == "auto" and where == containment.GATE:
            why = "its changes are tested in the gate container"
        lines = [f"Self-change: {mode}" + (f" ({why})" if why else "") + " — decided by the gate's own process"]
        for change in sorted(self.changes.values(), key=lambda c: c.created)[-limit:]:
            lines.append(f"  {change.id}  {change.status:8s}  {', '.join(change.files)[:60]}  "
                         f"— {change.reason.splitlines()[0][:60] if change.reason else ''}")
            if change.status in ("refused", "failed", "new"):
                lines.append(f"              {change.detail[:110]}")
        return "\n".join(lines)


class Off:
    """Self-change off: no change to its code can be made here, and why. Where there is no gate
    process for the life, or the code the life runs is writable by its own process, a change it
    kept could rewrite any file of its code, the gate's included: no gate in the life's own
    process could stop that, so there is none. Every change is refused with the reason; the
    owner's ``--self-change off`` is said the same way."""

    def __init__(self, repo: Union[str, Path], why: str):
        self.repo = Path(repo)
        self.why = why
        self.mode = "off"
        self.asked = "off"
        self.timeout = 3600.0
        self.changes: Dict[str, Change] = {}

    def unavailable(self) -> str:
        """Why no change can be made."""
        return f"self-change is off: {self.why}"

    def _save(self, change: Change) -> None:
        """A refused change kept in memory (the research record wraps this, as the gate's own)."""
        self.changes[change.id] = change

    def status(self) -> Dict[str, Any]:
        """Its state, as the gate process's would say it."""
        return {"ok": True, "mode": "off", "effective": "off", "why": self.why, "where": "", "where_why": self.why}

    def effective_mode(self) -> Tuple[str, str]:
        """Off, and why."""
        return "off", self.why

    def propose(self, reason: str, diff: str) -> Change:
        """Refused, with the reason."""
        change = Change(id=uuid.uuid4().hex[:10], reason=str(reason).strip()[:2000], diff=str(diff),
                        status="refused", detail=self.unavailable(), decided=time.time(), by="the life")
        self._save(change)
        return change

    def undo(self, change_id: str) -> Change:
        """Refused: no change of its code is made here, an undo included."""
        raise ValueError(self.unavailable())

    approve = undo

    def pending(self) -> List[Change]:
        """None."""
        return []

    def describe(self, limit: int = 10) -> str:
        """Off, and why."""
        return f"Self-change: OFF — {self.why}"


def connect(repo: Union[str, Path], mode: str = "auto", socket_path: Optional[Union[str, Path]] = None,
            log: Callable[[str], None] = print, timeout: float = 3600.0) -> Union[GateClient, Off]:
    """The self-change gate as the life reaches it: a ``GateClient`` to the gate's own process
    (``socket_path``, else ``$HBP_SELFCHANGE_SOCKET``), or ``Off`` with the reason. Off, said
    loudly at the start, where there is no gate process for it or where ``repo``, the code this
    process runs, is writable by this process (root, a tree of its own account's, a read-write
    mount): there a change it kept could write any file of its code, and a gate beside it
    could not stop that. The owner's ``--self-change off`` (``mode``) is said plainly."""
    repo = Path(repo)
    if mode == "off":
        log("[self-change] off, as the owner set it (--self-change off)")
        return Off(repo, "the owner switched it off (--self-change off)")
    where = str(socket_path or os.environ.get(SOCKET_ENV) or "")
    why = ""
    if not (repo / ".git").exists():
        why = f"{repo} is not a git checkout, so there is nothing to keep a change in"
    elif not where:
        why = (f"no gate process is set up for this life (${SOCKET_ENV} names none): a gate in its own "
               "process would sit beside the code it changes, which could write any file")
    else:
        found = writable_code(repo)
        if found:
            why = (f"the code it runs is writable by this process ({repo / found}): a change it kept could "
                   "rewrite any file of its code, the gate's own included")
    if why:
        log(f"[self-change] OFF: {why}. Every change to its code is refused (docs/self-change.md, "
            "\"The gate's own process\")")
        return Off(repo, why)
    client = GateClient(where, repo, mode=mode, timeout=timeout)
    try:
        status = client.status()
    except GateError as error:
        log(f"[self-change] the gate's own process does not answer yet ({error}): its changes are refused "
            "until it does")
        return client
    log(f"[self-change] the gate's own process decides its changes ({status.get('effective')}"
        + (f": {status.get('why')}" if status.get("why") else "") + "); its code is not its to write")
    return client


# ------------------------------------------------------------------ command line
def serve(args) -> int:
    """The gate's own process (``serve``): the tree, its state folder, its socket, who may ask."""
    repo, state = Path(args.repo).resolve(), Path(args.state).resolve()
    if not (repo / ".git").exists():
        print(f"[gate] {repo} is not a git checkout: nothing to guard", flush=True)
        return 2
    state.mkdir(parents=True, exist_ok=True)
    gate = selfchange.SelfChange(repo, mode=args.mode, record=state / "changes.jsonl", timeout=args.max_seconds,
                                 work=state / "candidates")
    server = GateServer(gate, args.socket, [uid_of(u) for u in args.life_uid],
                        [uid_of(u) for u in args.owner_uid or []], log=lambda text: print(text, flush=True))
    if os.getuid() == 0:
        print("[gate] WARNING: running as root; the gate is meant to run as an account of its own", flush=True)
    if os.getuid() in server.life_uids:
        print("[gate] WARNING: the life's account is this one: the life could write its code itself, and the "
              "gate guards nothing (run it as an account of its own: hbp-selfchange)", flush=True)
    if not os.access(repo, os.W_OK):
        print(f"[gate] WARNING: {repo} is not this account's to write: a change that passes cannot be kept", flush=True)
    status = server.status()
    print(f"[gate] guarding {repo} (at {status['tree'][:12]}); its own code: {status['code']}", flush=True)
    print(f"[gate] mode {status['mode']}, acting {status['effective']}"
          + (f" ({status['why']})" if status["why"] else "")
          + f"; a change's tests run: {status['where'] or 'nowhere (it waits for the owner)'}", flush=True)
    server.bind()
    server.watch_baselines()                       # by day: the suite's count on each commit of yours
    print(f"[gate] answering the life (uid {', '.join(map(str, sorted(server.life_uids)))}) and the owner "
          f"(uid {', '.join(map(str, sorted(server.owner_uids)))}) at {args.socket}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0


def ask(args) -> int:
    """The owner's (or the life's) question to a running gate: ``status``, ``list``,
    ``show ID``, ``approve ID``, ``undo ID``. Exit status 1 when it is refused or not answered."""
    client = GateClient(args.socket, Path.cwd())
    try:
        if args.action == "status":
            status = client.status()
            print(json.dumps(status) if args.json else
                  f"Self-change: {status['effective']}" + (f" ({status['why']})" if status.get("why") else "")
                  + f"; tests run: {status.get('where') or 'nowhere'}; {status.get('pending', 0)} waiting for you")
        elif args.action == "list":
            print(client.describe(limit=50))
        elif not args.change:
            print(f"{args.action} needs a change's id", file=sys.stderr)
            return 2
        elif args.action == "show":
            change = client.show(args.change)
            print(f"{change.id} [{change.status}] by {change.by or 'the life'}: {change.reason}\n\n{change.diff}\n"
                  f"{change.detail}\n{change.tests[-1500:]}")
        else:
            change = client.approve(args.change) if args.action == "approve" else client.undo(args.change)
            print(f"{change.id}: {change.status}: {change.detail}")
    except (GateError, ValueError) as error:
        print(str(error), file=sys.stderr)
        return 1
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``serve`` (the gate's own process) or a question to it (``status``, ``list``, ``show``,
    ``approve``, ``undo``)."""
    import argparse

    parser = argparse.ArgumentParser(prog="gatekeeper", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("serve", help="the gate's own process (as its own account; the deployment starts it)")
    run.add_argument("--repo", required=True, help="the code tree it guards (its account's to write)")
    run.add_argument("--state", required=True, help="its own folder: its record, each candidate's copy")
    run.add_argument("--socket", default=DEFAULT_SOCKET)
    run.add_argument("--life-uid", action="append", required=True, help="the life's account (uid or name)")
    run.add_argument("--owner-uid", action="append", help="the owner's account (uid or name): may approve")
    run.add_argument("--mode", choices=MODES, default=os.environ.get("HBP_SELF_CHANGE") or "auto",
                     help="the owner's mode; the life can only ask for a stricter one")
    run.add_argument("--max-seconds", type=float, default=float(os.environ.get("HBP_SELFCHANGE_MAX_SECONDS") or 3600),
                     help="the most a change's whole test suite may take")
    for action in ("status", "list", "show", "approve", "undo"):
        one = sub.add_parser(action)
        if action in ("show", "approve", "undo"):
            one.add_argument("change", nargs="?")
        one.add_argument("--socket", default=os.environ.get(SOCKET_ENV) or DEFAULT_SOCKET)
        one.add_argument("--json", action="store_true", help="status as one line of JSON")
    args = parser.parse_args(argv)
    if args.action == "serve":
        return serve(args)
    args.change = getattr(args, "change", None)
    return ask(args)


if __name__ == "__main__":
    sys.exit(main())
