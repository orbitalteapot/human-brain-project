"""The gate container: the self-change gate's contained runs, where the life's own
containment does not hold (docs/self-change.md, deploy/container/README.md).

**Why.** On a GPU host NVIDIA's legacy container hook mounts a tmpfs at ``/proc/driver/nvidia``
in every container it gives the GPU, and the kernel lets a user namespace mount a fresh
``/proc`` only where nothing is mounted over the container's own: there the life's own
containment (``containment.py``) cannot make its box. And the self-change gate's own process
(``gatekeeper.py``, compose service ``selfchange``), which may write the life's code, is given
no exception for namespaces at all. The gate container (compose service ``gate``,
deploy/compose.selfchange.yaml) has no GPU, no network and nothing over its ``/proc``, and runs
under the same narrow seccomp and AppArmor profiles as the life, as an unprivileged account of
its own (hbp-gate): the same containment holds in it.

**What it does.** It listens on a Unix socket in a volume the asking side mounts read-only
(``/run/hbp-gate/gate.sock``) and answers that one account alone (``--allow-uid``: the
self-change gate's, hbp-selfchange), read from the socket itself (``SO_PEERCRED``) before
anything is read. A job is a folder the asking side staged (a copy of the box: for the gate, the
life's code with the change) in a volume the gate container mounts read-only
(``/srv/hbp/gate-stage``), and the command to run in it. The gate container copies
the folder into its own private, size-limited space without following a link, runs the
command there with ``containment.run`` — exactly what the life would run itself — and
answers with the exit status and the end of the output. It runs nothing uncontained: a job is
refused unless its own probe holds.

**What it is not given:** the GPU, a network, the record, any token, the life's home or its
code's history. Nothing of the life's or the gate's is writable to it; what a job writes is its own copy's,
and gone when the job ends. A request is bounded in size; only a few environment variables
pass (``ENV_ALLOWED``); each job has a time limit (``--max-seconds``) and the output kept is
capped; one job runs at a time; the container has memory, CPU and process limits
(deploy/compose.yaml).

    python -m brain.guard.sidecar serve --socket S --stage DIR --work DIR --allow-uid 10008
    python -m brain.guard.sidecar probe            # from the gate's process: does it answer, does it hold?

**Protocol**: one request per connection, each way a 4-byte big-endian length and JSON.
``{"op": "probe"}`` -> ``{"ok": true, "held", "why"}``; ``{"op": "run", "job", "argv", "env",
"timeout", "tmp_size"}`` -> ``{"ok": true, "returncode", "stdout", "stderr", "timed_out",
"seconds", "dropped_env"}``; a refusal is ``{"ok": false, "error"}``.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from . import containment

SOCKET_ENV = "HBP_GATE_SOCKET"
STAGE_ENV = containment.STAGE_ENV
#: The most a request may be; the most an answer may be (two capped outputs and a little).
REQUEST_LIMIT = 256 << 10
#: The end of each output stream the gate container keeps and sends back (characters), and the
#: most its answer may be (JSON spells a control character in six bytes).
OUTPUT_LIMIT = 256 << 10
ANSWER_LIMIT = 16 << 20
#: How long a request may take to arrive, and the gate container to answer a probe.
IO_SECONDS = 10.0
#: Beyond a job's own time limit: staging it and copying it in.
STAGING_SECONDS = 300.0
#: A job's folder in the stage, and what a staged box may hold.
JOB_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
MAX_BYTES = 2 << 30
MAX_FILES = 200_000
MAX_DEPTH = 64
#: The environment a job may give its command (the rest is dropped, and said): thread counts
#: and Python's own switches for the run, nothing that changes what starts the box.
ENV_ALLOWED = frozenset({"OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                         "PYTHONDONTWRITEBYTECODE", "PYTHONHASHSEED", "MALLOC_ARENA_MAX"})
_SIZE = re.compile(r"(\d{1,7})([kmg]?)", re.IGNORECASE)
_HEADER = struct.Struct(">I")


class SidecarError(RuntimeError):
    """The gate container did not take a job: it does not answer, or it refused."""


class Refused(SidecarError):
    """The gate container refused (who asked, or what was asked)."""


class Unanswered(SidecarError):
    """The gate container did not answer (not running, or the connection broke)."""


# ------------------------------------------------------------------ framing
def send(conn: socket.socket, value: Any, timeout: float = IO_SECONDS) -> None:
    """Send ``value`` as one message: a 4-byte big-endian length, then compact JSON (NaN and
    infinity are refused rather than sent as something the other side cannot parse)."""
    body = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    conn.settimeout(timeout)
    conn.sendall(_HEADER.pack(len(body)) + body)


def _exactly(conn: socket.socket, size: int, deadline: float) -> bytes:
    """Exactly ``size`` bytes from ``conn``, before the monotonic ``deadline``:
    ``socket.timeout`` past it, ``ConnectionError`` when the peer closes first."""
    chunks, got = [], 0
    while got < size:
        left = deadline - time.monotonic()
        if left <= 0:
            raise socket.timeout("the message did not arrive in time")
        conn.settimeout(left)
        chunk = conn.recv(min(size - got, 1 << 16))
        if not chunk:
            raise ConnectionError("the connection closed mid-message")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def receive(conn: socket.socket, limit: int, timeout: float = IO_SECONDS) -> Any:
    """One message, all of it within ``timeout`` seconds; larger than ``limit``: refused."""
    deadline = time.monotonic() + timeout
    (size,) = _HEADER.unpack(_exactly(conn, _HEADER.size, deadline))
    if size > limit:
        raise ValueError(f"a message of {size} bytes is over the limit of {limit}")
    return json.loads(_exactly(conn, size, deadline).decode("utf-8"))


def peer_uid(conn: socket.socket) -> int:
    """The uid of the process at the other end, from the kernel (``SO_PEERCRED``)."""
    _pid, uid, _gid = struct.unpack("3i", conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED,
                                                          struct.calcsize("3i")))
    return uid


# ------------------------------------------------------------------ copying a box
def copy_tree(source: Union[str, Path], target: Union[str, Path], max_bytes: int = MAX_BYTES,
              max_files: int = MAX_FILES, dir_mode: int = 0o750, file_mode: int = 0o640) -> Tuple[int, int]:
    """Copy the folder ``source`` to the new folder ``target`` without following a link
    anywhere (every name is opened relative to its folder's descriptor, with ``O_NOFOLLOW``):
    folders, regular files (an executable keeps its bits) and symbolic links (as links, never
    followed); anything else is left out. At most ``max_files`` entries and ``max_bytes``
    bytes, ``MAX_DEPTH`` folders deep (``ValueError`` past any of them). The modes asked for
    are masked by the umask. Returns (entries, bytes)."""
    counts = [0, 0]
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    top = os.open(str(source), flags | os.O_DIRECTORY)
    try:
        os.mkdir(str(target), dir_mode)
        _copy_folder(top, Path(target), counts, max_bytes, max_files, dir_mode, file_mode, flags, 0)
    finally:
        os.close(top)
    return counts[0], counts[1]


def _copy_folder(folder: int, target: Path, counts: List[int], max_bytes: int, max_files: int,
                 dir_mode: int, file_mode: int, flags: int, depth: int) -> None:
    """Copy the entries of the open folder ``folder`` into ``target`` (``copy_tree``'s
    recursion): every name is opened relative to its folder's descriptor without following
    links, a link is copied as a link, a file that stopped being regular since it was looked at
    is skipped, and ``counts`` (entries, bytes) is checked against the limits as it grows."""
    if depth >= MAX_DEPTH:
        raise ValueError(f"more than {MAX_DEPTH} folders deep")
    with os.scandir(folder) as entries:
        names = [entry.name for entry in entries]
    for name in names:
        counts[0] += 1
        if counts[0] > max_files:
            raise ValueError(f"more than {max_files} files and folders")
        try:
            info = os.stat(name, dir_fd=folder, follow_symlinks=False)
        except FileNotFoundError:
            continue
        where = target / name
        if stat.S_ISLNK(info.st_mode):
            os.symlink(os.readlink(name, dir_fd=folder), str(where))
        elif stat.S_ISDIR(info.st_mode):
            inner = os.open(name, flags | os.O_DIRECTORY, dir_fd=folder)
            try:
                os.mkdir(str(where), dir_mode)
                _copy_folder(inner, where, counts, max_bytes, max_files, dir_mode, file_mode, flags, depth + 1)
            finally:
                os.close(inner)
        elif stat.S_ISREG(info.st_mode):
            source = os.open(name, flags | getattr(os, "O_NONBLOCK", 0), dir_fd=folder)
            try:
                if not stat.S_ISREG(os.fstat(source).st_mode):         # changed since it was looked at
                    continue
                mode = file_mode | (0o111 & dir_mode if info.st_mode & 0o100 else 0)
                out = os.open(str(where), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
                              | getattr(os, "O_CLOEXEC", 0), mode)
                try:
                    while True:
                        chunk = os.read(source, 1 << 20)
                        if not chunk:
                            break
                        counts[1] += len(chunk)
                        if counts[1] > max_bytes:
                            raise ValueError(f"more than {max_bytes} bytes")
                        os.write(out, chunk)
                finally:
                    os.close(out)
            finally:
                os.close(source)


def _remove(path: Path) -> None:
    """A job's folder away, whatever modes the box left in it (its own files)."""
    def again(function, name, _error):
        try:
            os.chmod(os.path.dirname(name), 0o700)
            if not os.path.islink(name):
                os.chmod(name, 0o700)
            function(name)
        except OSError:
            pass

    if not os.path.lexists(path):
        return
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=again)
    else:                                                  # pragma: no cover — 3.9 to 3.11
        shutil.rmtree(path, onerror=again)


# ------------------------------------------------------------------ the asking side
#: Staging runs in a child of its own with umask 027: the stage is the gate's group's (its
#: folder is setgid), so what is put there is readable by the gate container and no one else's.
#: The child reads this file from brain/guard/ alone (as gatekeeper.load_guard does), never
#: through the package ``brain``, whose ``__init__`` is the being's to change.
_STAGE_CHILD = ("import sys, importlib.util as u; f = sys.argv[1]; "
                "s = u.spec_from_file_location('hbp_guard', f + '/__init__.py', submodule_search_locations=[f]); "
                "p = u.module_from_spec(s); sys.modules['hbp_guard'] = p; s.loader.exec_module(p); "
                "from hbp_guard.sidecar import copy_tree; "
                "copy_tree(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))")


class Sidecar:
    """The asking side (the self-change gate's own process): ask the gate container whether it
    holds, and give it a run."""

    def __init__(self, socket_path: Union[str, Path], stage: Union[str, Path], answer_seconds: float = IO_SECONDS):
        self.socket_path = Path(socket_path)
        self.stage = Path(stage)
        self.answer_seconds = answer_seconds

    @classmethod
    def from_environment(cls) -> Optional["Sidecar"]:
        """The gate container this process's settings name (``HBP_GATE_SOCKET``, ``HBP_GATE_STAGE``:
        deploy/compose.selfchange.yaml gives them to the gate's own process), or None where there is
        none."""
        path, stage = os.environ.get(SOCKET_ENV), os.environ.get(STAGE_ENV)
        return cls(path, stage) if path and stage else None

    def ask(self, request: Dict[str, Any], seconds: float) -> Dict[str, Any]:
        """Send one request and return the answer; a fresh connection each time. ``Unanswered``
        when the gate container cannot be reached or does not answer within ``seconds``,
        ``Refused`` when it answers no."""
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            conn.settimeout(min(seconds, self.answer_seconds))
            conn.connect(str(self.socket_path))
            try:
                send(conn, request)
            except (BrokenPipeError, ConnectionResetError):
                pass              # it refused before reading (who asked is read first): its answer is here
            answer = receive(conn, ANSWER_LIMIT, timeout=seconds)
        except (OSError, ValueError) as error:
            raise Unanswered(f"the gate container does not answer at {self.socket_path} ({error})") from None
        finally:
            conn.close()
        if not isinstance(answer, dict) or not answer.get("ok"):
            raise Refused(f"the gate container refused: {(answer or {}).get('error') if isinstance(answer, dict) else answer}")
        return answer

    def probe(self) -> Tuple[bool, str]:
        """(holds, why): the gate container's own probe of its containment, or why it was not
        asked (it does not answer)."""
        try:
            answer = self.ask({"op": "probe"}, self.answer_seconds)
        except SidecarError as error:
            return False, str(error)
        return bool(answer.get("held")), str(answer.get("why") or "")

    def stage_box(self, box: Path) -> str:
        """A copy of ``box`` in the stage, readable by the gate's group: the job's name."""
        job = uuid.uuid4().hex[:16]
        guard = Path(__file__).resolve().parent
        done = subprocess.run([sys.executable, "-I", "-c", _STAGE_CHILD, str(guard), str(box),
                               str(self.stage / job), str(MAX_BYTES), str(MAX_FILES)],
                              capture_output=True, text=True, umask=0o027, timeout=STAGING_SECONDS)
        if done.returncode != 0:
            _remove(self.stage / job)
            said = (done.stderr or done.stdout).strip().splitlines()
            raise SidecarError(f"could not stage the run for the gate container ({said[-1] if said else done.returncode})")
        return job

    def run(self, argv: Sequence[str], box: Union[str, Path], env: Optional[Dict[str, str]] = None,
            timeout: float = 600.0, tmp_size: str = "1g") -> containment.Contained:
        """``containment.run(argv, box, ...)`` in the gate container, on a copy of ``box``."""
        job = self.stage_box(Path(box))
        try:
            answer = self.ask({"op": "run", "job": job, "argv": [str(a) for a in argv], "env": dict(env or {}),
                               "timeout": float(timeout), "tmp_size": tmp_size}, float(timeout) + STAGING_SECONDS)
        finally:
            _remove(self.stage / job)
        return containment.Contained(int(answer.get("returncode", -1)), str(answer.get("stdout") or ""),
                                     str(answer.get("stderr") or ""), bool(answer.get("timed_out")))


# ------------------------------------------------------------------ the gate container's side
def _size_bytes(text: str) -> int:
    found = _SIZE.fullmatch(str(text).strip())
    if not found:
        raise ValueError(f"{text!r} is not a size (4g, 512m)")
    return int(found.group(1)) << (10 * " kmg".index((found.group(2) or " ").lower()))


class Server:
    """The gate container's server: ``allow_uids`` may ask; anyone else is refused before a
    byte is read. ``credentials(conn)`` gives the peer's uid (the kernel's, ``SO_PEERCRED``,
    unless a test injects its own); ``probe()`` is the containment it runs jobs in."""

    def __init__(self, socket_path: Union[str, Path], stage: Union[str, Path], work: Union[str, Path],
                 allow_uids: Iterable[int], max_seconds: float = 7200.0, max_tmp: str = "4g",
                 output_limit: int = OUTPUT_LIMIT, max_bytes: int = MAX_BYTES, max_files: int = MAX_FILES,
                 credentials: Callable[[socket.socket], int] = peer_uid,
                 probe: Callable[[], Tuple[bool, str]] = containment.available,
                 log: Callable[[str], None] = print, connections: int = 8):
        self.socket_path = Path(socket_path)
        self.stage = Path(stage)
        self.work = Path(work)
        self.allow_uids = frozenset(int(u) for u in allow_uids)
        self.max_seconds = float(max_seconds)
        self.max_tmp = _size_bytes(max_tmp)
        self.output_limit = int(output_limit)
        self.max_bytes, self.max_files = int(max_bytes), int(max_files)
        self.credentials = credentials
        self.probe = probe
        self.log = log
        self._slots = threading.BoundedSemaphore(connections)
        self._job = threading.Lock()
        self._server: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._stopping = threading.Event()

    # ------------------------------------------------------------ serving
    def bind(self) -> "Server":
        """Bind the Unix socket (replacing a stale socket file, never anything else) and listen;
        returns itself."""
        path = self.socket_path
        if path.is_symlink() or path.exists():
            if not stat.S_ISSOCK(os.lstat(path).st_mode):
                raise ValueError(f"{path} exists and is not a socket: not replaced")
            path.unlink()                                   # one gate container per volume
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(path))
        # Anyone who can reach the file may connect (the life's container mounts its folder
        # read-only): who may ask is the peer's uid, read from the socket.
        os.chmod(path, 0o666)
        server.listen(16)
        self._server = server
        return self

    def serve_forever(self) -> None:
        """Accept connections until ``stop``: a peer whose uid is not allowed, or that arrives
        when every connection slot is taken, is answered with a refusal and closed before any of
        its request is read; anyone else gets a thread of its own (``_client``)."""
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
            if uid not in self.allow_uids:
                self.log(f"[gate] refused uid {uid}: only the life's account may ask")
                self._refuse(conn, f"uid {uid} may not ask the gate container (only the life's account)")
                continue
            if not self._slots.acquire(blocking=False):
                self._refuse(conn, "the gate container is serving as many connections as it may; try again")
                continue
            threading.Thread(target=self._client, args=(conn,), daemon=True, name="gate-client").start()

    def start(self) -> "Server":
        """Bind and serve in a thread (tests)."""
        if self._server is None:
            self.bind()
        self._thread = threading.Thread(target=self.serve_forever, daemon=True, name="gate")
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop accepting. The serving loop ends before its socket is closed: a descriptor
        closed under a thread still in ``accept`` could be reused by the next socket, and that
        thread would answer for it."""
        self._stopping.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5)
        if self._server is not None:
            try:
                self._server.close()
            except OSError:
                pass

    def _refuse(self, conn: socket.socket, why: str) -> None:
        try:
            send(conn, {"ok": False, "error": why}, timeout=2.0)
        except OSError:
            pass
        finally:
            conn.close()

    def _client(self, conn: socket.socket) -> None:
        """One connection's thread: read the request, answer it (an invalid request is answered
        with its error), and free the connection slot."""
        try:
            try:
                request = receive(conn, REQUEST_LIMIT)
                answer = self.answer(request)
            except (ValueError, TypeError, KeyError) as error:
                answer = {"ok": False, "error": str(error)[:500]}
            except OSError as error:
                self.log(f"[gate] a request did not arrive: {error}")
                return
            try:
                send(conn, answer, timeout=60.0)
            except OSError as error:
                self.log(f"[gate] the answer could not be sent: {error}")
        finally:
            conn.close()
            self._slots.release()

    # ------------------------------------------------------------ answering
    def answer(self, request: Any) -> Dict[str, Any]:
        """The answer to one request: ``probe`` or ``run`` (the module docstring's protocol);
        ``ValueError`` for anything else."""
        if not isinstance(request, dict):
            raise ValueError("a request is a JSON object")
        op = request.get("op")
        if op == "probe":
            held, why = self.probe()
            return {"ok": True, "held": held, "why": why}
        if op == "run":
            return self.run(request)
        raise ValueError(f"no such request: {str(op)[:40]!r}")

    def checked(self, request: Dict[str, Any]) -> Tuple[Path, List[str], Dict[str, str], List[str], float, str]:
        """The job's staged folder, its command, the environment that may pass (and the names
        dropped), its time limit and its /tmp's size: or ``ValueError``."""
        job = request.get("job")
        if not isinstance(job, str) or not JOB_NAME.fullmatch(job):
            raise ValueError("a job is a folder's plain name in the stage")
        folder = self.stage / job
        try:
            info = os.lstat(folder)
        except OSError:
            raise ValueError(f"no job {job} in the stage") from None
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError(f"the job {job} is not a folder")
        argv = request.get("argv")
        if not isinstance(argv, list) or not argv or len(argv) > 1024 \
                or not all(isinstance(a, str) and "\0" not in a for a in argv) or sum(map(len, argv)) > 128 << 10:
            raise ValueError("a command is a list of up to 1024 words without NUL")
        env = request.get("env") or {}
        if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
            raise ValueError("the environment is an object of strings")
        passed = {k: v for k, v in env.items() if k in ENV_ALLOWED and len(v) <= 256 and "\0" not in v}
        dropped = sorted(k for k in env if k not in passed)
        timeout = request.get("timeout", 600.0)
        if not isinstance(timeout, (int, float)) or timeout != timeout or timeout <= 0:
            raise ValueError("a time limit is a number of seconds")
        timeout = min(float(timeout), self.max_seconds)
        tmp_size = str(request.get("tmp_size") or "1g")
        if _size_bytes(tmp_size) > self.max_tmp:
            raise ValueError(f"a /tmp of {tmp_size} is more than the gate container gives a job")
        return folder, argv, passed, dropped, timeout, tmp_size

    def run(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Run a staged job: only where its own containment holds, one job at a time. The staged
        folder is copied into a private space (without following links), the command runs there
        with ``containment.run`` with the stage, the work space and the socket's folder hidden,
        and the copy is removed. Returns the exit status, the end of each output, and the
        environment variables that were dropped."""
        held, why = self.probe()
        if not held:
            return {"ok": False, "error": f"its own containment does not hold here ({why}): it runs nothing"}
        folder, argv, env, dropped, timeout, tmp_size = self.checked(request)
        with self._job:                                 # one job at a time
            started = time.monotonic()
            place = Path(tempfile.mkdtemp(prefix="job-", dir=self.work))
            try:
                box = place / "box"
                try:
                    copy_tree(folder, box, self.max_bytes, self.max_files, dir_mode=0o700, file_mode=0o600)
                except (OSError, ValueError) as error:
                    return {"ok": False, "error": f"the staged job could not be copied in: {error}"}
                # Its own stage (every job staged), its work space, its socket's folder and its
                # home are hidden from the box, as well as containment's own (this image's code,
                # /root, /home; /run is covered anyway).
                result = containment.run(argv, box, hide=[self.stage, self.work, self.socket_path.parent],
                                         timeout=timeout, env=env, tmp_size=tmp_size, output_limit=self.output_limit)
            finally:
                _remove(place)
            seconds = time.monotonic() - started
        self.log(f"[gate] ran a job ({len(argv)} words) in {seconds:.0f} s: "
                 + ("timed out" if result.timed_out else f"exit {result.returncode}"))
        return {"ok": True, "returncode": result.returncode, "stdout": result.stdout[-self.output_limit:],
                "stderr": result.stderr[-self.output_limit:], "timed_out": result.timed_out,
                "seconds": round(seconds, 1), "dropped_env": dropped}


# ------------------------------------------------------------------ command line
def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m brain.guard.sidecar serve | probe``: run the gate container's server (it
    prints whether its containment holds, and serves either way: a server that does not hold
    answers probes and runs nothing), or, from the life, probe it (exit status 1 when it does
    not hold or answer)."""
    import argparse

    parser = argparse.ArgumentParser(prog="python -m brain.guard.sidecar", description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="action", required=True)
    serve = sub.add_parser("serve", help="the gate container's server")
    serve.add_argument("--socket", default="/run/hbp-gate/gate.sock")
    serve.add_argument("--stage", default="/srv/hbp/gate-stage", help="what the life stages (read-only here)")
    serve.add_argument("--work", default="/srv/hbp/gate/work", help="its own private space for each job's copy")
    serve.add_argument("--allow-uid", type=int, action="append", required=True,
                       help="the self-change gate's uid (10008), the one account it answers")
    serve.add_argument("--max-seconds", type=float, default=float(os.environ.get("HBP_GATE_MAX_SECONDS") or 7200))
    serve.add_argument("--max-tmp", default=os.environ.get("HBP_GATE_MAX_TMP") or "4g")
    serve.add_argument("--output-limit", type=int, default=OUTPUT_LIMIT)
    probe = sub.add_parser("probe", help="from the gate's process: does the gate container answer, and does it hold?")
    probe.add_argument("--socket", default=os.environ.get(SOCKET_ENV) or "/run/hbp-gate/gate.sock")
    args = parser.parse_args(argv)
    if args.action == "probe":
        held, why = Sidecar(args.socket, os.environ.get(STAGE_ENV) or "/nonexistent").probe()
        print(json.dumps({"held": held, "why": why}))
        return 0 if held else 1
    server = Server(args.socket, args.stage, args.work, args.allow_uid, max_seconds=args.max_seconds,
                    max_tmp=args.max_tmp, output_limit=args.output_limit,
                    log=lambda text: print(text, flush=True))
    held, why = server.probe()
    print(f"[gate] containment {'holds' if held else 'does NOT hold'} here: {why}"
          + ("" if held else " (it answers probes, and runs nothing)"), flush=True)
    server.bind()
    print(f"[gate] serving uid {', '.join(map(str, sorted(server.allow_uids)))} at {args.socket}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
