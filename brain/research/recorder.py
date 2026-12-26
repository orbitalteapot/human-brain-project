"""The record's writer: a small process, under its own account, that alone writes the research record.

    python -m brain.research.recorder --root research --socket /run/hbp-record/record.sock \\
        --life-user hbp-life --admin-user owner
    python -m brain.research.recorder status --socket /run/hbp-record/record.sock
    python -m brain.research.recorder resume --socket ... --reason "I checked on it; it is well"
    python -m brain.research.recorder trip out --host me@rented --why "a training trip to me@rented"

**Why** (``docs/security-review.md``, H1 and M8; the owner's decision). The entity may
change its own code, and a change that passes the gate runs in the living process. If that
process wrote the record itself, the changed code could rewrite the record's history and
recompute every hash after it: the chain has no key, and a key in that process would be
readable by the same code. So on the Spark the life runs as its own account
(``hbp-life``) and the record is written by this process, under another account
(``hbp-record``), which owns the record's folder. The life sends it rows over a Unix
socket: it can add rows (and lie in them, as before), but it cannot change a row already
written, read what others said, or forget anyone. Researchers and the research page read
the files directly (the folder is group-readable by ``hbp-research``:
``record.shared_with_group``). Each day the newest hash is copied to another machine
(``anchor.py``), so a rewrite by anyone who can write the folder is caught.

**Who may do what.** The peer's uid is read from the socket itself (``SO_PEERCRED``),
never from anything it says. The life's account (``--life-user``) may write: rows, sessions,
markers, notes, and its world snapshot files (``{"op": "replay", "file", "offset", "data",
"last", "info"}``, in pieces: the file is kept in the record's ``replay/`` folder, its hash
checked against what the life sealed, and its ``replay`` row written here;
``brain/research/replay.py``, ``send``/``receive``). The owner's account (``--admin-user``) may do that and the owner's own
operations: ``resume`` (lift the welfare pause before the entity's next night) and ``trip``
(a training trip's rows: leaving pauses research, coming home lifts it; ``docs/trips.md``). The code
relay's account (``--relay-user``; ``world/code_relay.py``) may say hello and write
``code_writer`` rows (``RELAY_KINDS``) and nothing else, and no one else may write those rows:
the record of every exchange with the writer of its code changes is the relay's, never the
life's. Anyone else is refused before a byte of theirs is read. Nobody may write the rows that are the
writer's own (``RESERVED``: ``record.open``, ``day.begin``, ``session.begin``/``end``
other than through ``begin``/``end``, ``welfare``, ``welfare.resume``, ``forget``,
``record.verified``, ``welfare.lifted``): welfare rows come from the rules running here, and a ``forget`` row
only from the record pass, which runs here too (below), as does the ``record.verified`` row
that says which closed days it rewrote and walked again (``verified.py``).

**As it starts** the writer checks the chain it continues, beside its serving, the routine
way (``verify(incremental=True)``: closed days the anchored verified prefix vouches for by
their digest, the rest row by row). It says the verdict in its log and in ``hello``
(``"chain"``); a broken chain is said in the record too, in a ``note`` row.

**Forgetting runs here** (the owner's ``forget``; ``governance.py``, "Two passes"): the
record pass is done inside this process, under the record's lock, so no account but this
one ever rewrites the record. ``{"op": "forget", "step": "plan", "who", "also", "role",
"names", "case_sensitive", "date", "dry_run"}`` finds the person in the registry and
answers the plan (``governance.Plan``: their names, pseudonym and the words they said in
the record); from then on, until the record pass ends, ``release`` or ``FORGET_HOLD``
seconds, any request that would write a row naming them is refused. ``{"step":
"record", "plan", "life", "dry_run"}`` does the record pass (``governance.record_pass``:
rows, redacted copies, sessions, world snapshots, other files, the ``forget`` row with
the life pass's counts ``life``, then the registry) and answers its result (counts,
checks, residue; never a name); with ``dry_run``, it counts. ``{"step": "release"}``
lifts the hold. Neither ``plan`` nor ``record`` is done (``LifeIsRunning``, nothing
changed) while the life's account has a connection open: the life must be stopped.

**Welfare runs here** (``welfare.py``): the rules are attached to the record in this
process (``--welfare-config``, default ``<root>/welfare.toml``), so they see every row
whoever wrote it, end sessions themselves, keep their alerts in ``<root>/alerts.jsonl``,
and the welfare pause is enforced here: a ``begin`` while it holds is refused with
``ResearchPaused``, whatever the life's code says.

**The pause is lifted here too, by this process's clock.** The life writes its night's
``report`` row; whether that row is the entity's next night is decided here, as it
arrives: only when this process's clock, on the house's wall clock (``world/locale.json``:
Europe/Oslo), says it came inside the night (``--night-window``, ``$HBP_NIGHT_WINDOW``,
default 01:00-05:00), after the ``welfare`` row that paused, and as the first report of
that night, does the writer write a ``welfare.lifted`` row, which lifts it. A report at any
other time is kept as the plain row it is, with a ``note`` saying it lifted nothing. Every
row's time is this process's clock: the life gives none (``event`` refuses a ``t``, and a
time in a row's data decides nothing). ``welfare.lifted`` is the writer's own row, and so
is ``record.open``, which says the pause as the writer held it, so a restart reads it back
from rows the life cannot write (``record.pause_of``).

**The protocol.** Each message is a 4-byte big-endian length, then that many bytes of
UTF-8 JSON (one object). A request is ``{"op": ..., <arguments>}``; a request larger than
``MAX_REQUEST`` is refused and the connection closed; a message must arrive whole within
``IO_SECONDS`` of its first byte, and a connection idle for ``IDLE_SECONDS`` is closed, so
a slow or dead client holds one thread of its own and never the record (the record's lock
is taken only between a request read whole and its reply; the owner's requests may be
up to ``ADMIN_MAX_REQUEST``: a plan carries everything a person said). An account that
may not write is refused as it connects (no thread, no place taken); the life's account has
``MAX_CLIENTS`` connections at once and the owner's ``ADMIN_CLIENTS`` of its own, so the
life cannot keep the owner out. The first request is ``hello``. A reply is::

    {"ok": true, "result": ..., "rows": [rows written by this request], "view": {...}}
    {"ok": false, "error": {"type": "ResearchPaused" | "ParticipantRefused" | "KeyError" |
                            "ValueError" | "Refused" | "Protocol" | "AlreadyWithdrawn" |
                            "LifeIsRunning" | "Error",
                            "message": ..., "pause": {...}}, "rows": [...], "view": {...}}

``rows`` are the rows the request wrote, the consequences included (a ``state`` row that
made a welfare rule fire brings back the ``welfare`` row and the ``session.end`` rows),
in order and without their salts (salts never leave the record). ``view`` is what the
life needs to stay current without a call of its own: ``{"seq"`` (the next row's),
``"prev"`` (the last row's hash), ``"day"``, ``"paused"`` (the welfare pause or null),
``"open"`` (the open sessions, id -> info), ``"learning"``, ``"lived_night"`` (the newest
night a real night's report arrived in, by the writer's clock: a life started again inside
its window does not sleep that night twice)``}``.

**Never a row twice.** The writer answers a request only after its rows are written (to
the day file, synced with the rest within ``sync_seconds``), so a connection that breaks
between the request and the answer leaves the client not knowing whether its row was
written. ``event``, ``mark`` and ``note`` therefore carry an id (``"request"``: 32
hexadecimal digits, random, one per request), which the writer keeps in the row it writes
(``record.py``: outside the hash, as the salts are) and checks: the same id again is
answered with the row already written (``"again": true``), never written a second time. It
remembers the last ``ANSWERED_KEPT`` answers, and as it starts reads the ids back from the
end of the record, so a retry after a writer died mid-request and was started again finds
its row too; a row lost with a writer killed before it reached the file is lost with its
id, and the retry writes it once. ``RemoteRecord`` sends a request again once, after
connecting again: always when the writer cannot have read it (the connection was already
closed as it was sent: EPIPE, ECONNRESET, or end of file before the request went, as when
the writer closed a connection idle for ``IDLE_SECONDS``), and after an answer that never
came only for a request with an id. Any other failure raises (``RecorderUnavailable``,
saying whether the row may have been written).

Operations: ``hello {"provenance"}``; ``event {"kind", "data", "who", "tick", "request"}``
(the writer's clock gives ``t``); ``begin {"title", "protocol", "participants", "learn",
"notes", "live", "who", "meta"}``; ``end {"id", "reason", "who"}``; ``mark {"label",
"note", "who", "request"}``; ``note {"text", "who", "request"}``; ``resume {"reason",
"who"}``, ``trip {"step", "data", "who"}`` and ``forget`` (above) are the owner's;
``learning``; ``sessions``; ``alerts {"n"}``; ``head``; ``flush``; ``view``. The first
write of each connection is preceded by a ``record.open`` row naming the peer (its pid and
uid from the socket, the provenance it reported, ``"via": "recorder"``).

**A fork's finished record** (``brain/research/fork.py``, ``deposit``): a fork runs as the
life's account, so its record is the life's to write and nobody else's to read. When a run
ends, the fork's process sends it here: ``{"op": "deposit", "step": "begin", "experiment":
id, "info", "summary"}``, then each file of the record (``"step": "file", "path":
"research/days/<day>.jsonl" | "research/sessions/<id>.json" | "research/head.json" |
"research/alerts.jsonl", "offset", "data"`` (base64)), then ``"step": "end"``. The writer
keeps it in ``<root>/experiments/<id>/`` (shared with the readers' group as the record is)
only if its chain is whole and continues what it kept there before, and only while all it
keeps of forks stays under a cap (``--deposits-max``, ``$HBP_DEPOSITS_MAX``: 32 GiB), and
writes an ``experiment.deposit`` row naming its head; ``"step": "abort"`` drops what was sent. A
deposit is not kept while someone is being forgotten (from the ``plan`` step until the hold
ends), nor one begun before a forgetting began: the copy it brings may still hold them, and
the record pass has already forgotten the copies it found; the fork sends its forgotten
copy again afterwards. The
life's account and the owner's may deposit; nothing else of the record is reachable so.

``RemoteRecord`` is the life's side: the same interface as ``ResearchRecord`` for what
capture, the research API and protocols use. ``open_writer`` gives a process the writer
it should use: the socket's when one is given (``--research-socket``, or
``$HBP_RECORD_SOCKET`` as the system units set it), else the record itself, in process
(tests and single-user setups, unchanged).

No external services: the standard library and files.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import os
import re
import secrets
import shutil
import signal
import socket
import stat
import struct
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .record import (DEFAULT_ROOT, GENESIS, LIFTED, NIGHT_ENV, NIGHT_WINDOW, RESUME, TRIP_STEPS, HouseNight,
                     ParticipantRefused, ResearchPaused, ResearchRecord, Verdict, _clean, file_mode,
                     list_sessions, private_folder, provenance, shared_with_group, verify)

PathLike = Union[str, Path]

#: The environment variable the system units set: where the life finds the writer.
SOCKET_ENV = "HBP_RECORD_SOCKET"
#: Where the system unit puts the socket (``RuntimeDirectory=hbp-record``).
DEFAULT_SOCKET = "/run/hbp-record/record.sock"
PROTOCOL = 1
#: The largest request the writer reads (a row's data is far smaller); the largest reply a
#: client accepts (the list of every session is the largest).
MAX_REQUEST = 1 << 20
MAX_REPLY = 32 << 20
#: The largest request from the owner's account (a forgetting plan carries their words).
ADMIN_MAX_REQUEST = 64 << 20
#: Seconds a forgetting's hold (rows naming the person refused) lasts at most, if the
#: owner's withdraw never comes back to finish or release it.
FORGET_HOLD = 6 * 3600.0
#: Seconds a message may take from its first byte to its last, either way.
IO_SECONDS = 10.0
#: Seconds a connection may sit with no request before the writer closes it.
IDLE_SECONDS = 3600.0
#: The life's connections served at once; one more is refused (busy) and closed. The
#: owner's account has ``ADMIN_CLIENTS`` places of its own.
MAX_CLIENTS = 16
ADMIN_CLIENTS = 4
#: Rows only the writer writes: welfare rows come from the rules running here, the pause is
#: lifted here (by its next night, judged by this process's clock, or the owner), sessions
#: open and close through ``begin``/``end``, forgetting runs with the writer stopped.
RESERVED = frozenset({"record.open", "day.begin", "session.begin", "session.end", "welfare",
                      RESUME, LIFTED, "forget", "record.verified", *TRIP_STEPS.values()})
WRITES = frozenset({"event", "begin", "end", "mark", "note", "resume", "replay", "trip"})
#: Writes that carry an id the writer checks (``"request"``), so one sent again after a
#: broken connection is answered with the row it wrote, never written twice.
ANSWERED_OPS = frozenset({"event", "mark", "note"})
#: The answers the writer remembers by id: the newest this many, within this many bytes of
#: rows; as it starts it reads back the ids of the newest this many rows of the record.
ANSWERED_KEPT = 1024
ANSWERED_BYTES = 16 << 20
_REQUEST_ID = re.compile(r"[0-9a-f]{32}")
ADMIN = frozenset({"resume", "forget", "trip"})
#: Rows only the code relay writes (``--relay-user``): its exchanges with the writer of the
#: entity's code changes (``world/code_relay.py``). The relay may write nothing else.
RELAY_KINDS = frozenset({"code_writer"})
RELAY_CLIENTS = 4
_HEADER = struct.Struct(">I")


# ------------------------------------------------------------------ errors
class RecorderUnavailable(ConnectionError):
    """The record's writer did not answer, or the connection broke mid-request."""


class RecorderRefused(PermissionError):
    """The record's writer refused: this account may not write, or may not do this."""


class RecorderProtocolError(RuntimeError):
    """A message that is not the protocol (too large, not JSON, out of order)."""


class _Unsent(RecorderUnavailable):
    """The connection was closed before the request went: the writer read none of it."""


class _Unanswered(RecorderUnavailable):
    """The request went and no answer came: the writer may or may not have written it."""


RECORDER_ERRORS = (RecorderUnavailable, RecorderRefused, RecorderProtocolError)

#: A fork's finished record, deposited (``deposit``): its row is the writer's own.
DEPOSIT_KIND = "experiment.deposit"
RESERVED = RESERVED | {DEPOSIT_KIND}
#: The most a deposit may bring, and how long an unfinished one is kept (seconds).
DEPOSIT_MAX_BYTES = 8 << 30
DEPOSIT_IDLE = 3600.0
#: The most every fork's record on the research side may hold together, kept and being
#: sent: the life's account may deposit as often as it likes, onto the record's own disk.
#: ``--deposits-max`` or ``$HBP_DEPOSITS_MAX`` (``/etc/hbp/record.env``): bytes, or 32G, 500M.
DEPOSITS_MAX_BYTES = 32 << 30
DEPOSITS_ENV = "HBP_DEPOSITS_MAX"
#: What a deposit may hold, and an experiment's id (``fork.Experiment.create``).
_DEPOSIT_PATH = re.compile(r"^research/(days/\d{4}-\d{2}-\d{2}\.jsonl|sessions/[A-Za-z0-9][A-Za-z0-9._-]{0,119}\.json"
                           r"|head\.json|alerts\.jsonl)$")
_EXPERIMENT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,119}$")


def parse_size(text: Union[str, int]) -> int:
    """``32G``, ``500M``, ``4096`` (bytes; K, M, G, T are powers of 1024): more than 0."""
    found = re.fullmatch(r"\s*(\d+)\s*([KMGT]?)i?B?\s*", str(text), re.IGNORECASE)
    if not found or int(found.group(1)) <= 0:
        raise ValueError(f"{text!r} is not a size (bytes, or with K, M, G or T: 32G)")
    return int(found.group(1)) << (10 * " KMGT".index((found.group(2) or " ").upper()))


def _size(count: int) -> str:
    for unit, shift in (("GiB", 30), ("MiB", 20), ("KiB", 10)):
        if count >= 1 << shift:
            return f"{count / (1 << shift):.1f} {unit}"
    return f"{count} bytes"


class _Refused(Exception):
    """A request the writer will not carry out (answered as a ``Refused`` error)."""

    pass


class _Typed(Exception):
    """A refusal of a kind of its own (``AlreadyWithdrawn``, ``LifeIsRunning``)."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


# ------------------------------------------------------------------ framing
def _exactly(conn: socket.socket, size: int, deadline: float) -> bytes:
    """``size`` bytes, all arriving before ``deadline`` (monotonic); fewer is an error."""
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


def send_message(conn: socket.socket, value: Any, timeout: float = IO_SECONDS) -> None:
    """Send ``value`` as one message: its length (4 bytes, big-endian), then its UTF-8 JSON."""
    body = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    conn.settimeout(timeout)
    conn.sendall(_HEADER.pack(len(body)) + body)


def receive_message(conn: socket.socket, limit: int, timeout: float = IO_SECONDS,
                    idle: Optional[float] = None) -> Optional[Any]:
    """One message, or None when the other side closed cleanly between messages (or sat
    idle for ``idle`` seconds). Larger than ``limit``: ``RecorderProtocolError``."""
    conn.settimeout(idle if idle is not None else timeout)
    try:
        first = conn.recv(1)
    except socket.timeout:
        if idle is not None:
            return None
        raise
    if not first:
        return None
    deadline = time.monotonic() + timeout
    header = first + _exactly(conn, _HEADER.size - 1, deadline)
    (size,) = _HEADER.unpack(header)
    if size > limit:
        raise RecorderProtocolError(f"a message of {size} bytes is over the limit of {limit}")
    try:
        return json.loads(_exactly(conn, size, deadline).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise RecorderProtocolError(f"a message that is not JSON: {error}") from None


def peer_credentials(conn: socket.socket) -> Tuple[int, int, int]:
    """(pid, uid, gid) of the process at the other end, from the kernel (``SO_PEERCRED``)."""
    data = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    return struct.unpack("3i", data)


def public(row: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """A row as it leaves the writer: without its salts."""
    if row is None:
        return None
    return {k: v for k, v in row.items() if k != "salt"}


def request_id(op: str, request: Dict[str, Any]) -> Optional[str]:
    """The id a request carries for the writer to check (``ANSWERED_OPS``), or None."""
    rid = request.get("request")
    if rid is None or op not in ANSWERED_OPS:
        return None
    if not isinstance(rid, str) or not _REQUEST_ID.fullmatch(rid):
        raise ValueError('"request" is an id of 32 hexadecimal digits')
    return rid


def last_rows(path: Path, count: int, budget: int = 8 << 20) -> List[Dict[str, Any]]:
    """At most ``count`` whole rows from the end of a day file, oldest first, reading at
    most ``budget`` bytes of it (a line being written, or cut by a crash, is not a row)."""
    if count <= 0:
        return []
    try:
        with path.open("rb") as handle:
            size = handle.seek(0, os.SEEK_END)
            start = max(size - budget, 0)
            handle.seek(start)
            data = handle.read()
    except OSError:
        return []
    lines = data.split(b"\n")[:-1]           # after the last newline: nothing, or a row unfinished
    if start > 0:
        lines = lines[1:]                     # begun mid-row
    found = []
    for raw in lines[-count:]:
        try:
            row = json.loads(raw)
        except ValueError:
            continue
        if isinstance(row, dict):
            found.append(row)
    return found


def _closed_by_writer(conn: socket.socket) -> bool:
    """Whether the writer has closed ``conn`` (or left something on it no request asked
    for): looked at without waiting, before a request is sent on it."""
    timeout = conn.gettimeout()
    try:
        conn.setblocking(False)
        conn.recv(1, socket.MSG_PEEK)
    except (BlockingIOError, InterruptedError):
        return False                          # open, and nothing waiting: as it should be
    except OSError:
        return True                           # reset
    finally:
        try:
            conn.settimeout(timeout)
        except OSError:
            pass
    return True                               # b"": closed; anything else: out of step


def account_ids(names: Iterable[Union[str, int]]) -> List[int]:
    """uids for account names or numbers (``hbp-life``, ``1001``)."""
    import pwd

    out = []
    for name in names:
        text = str(name).strip()
        if not text:
            continue
        out.append(int(text) if text.isdigit() else pwd.getpwnam(text).pw_uid)
    return out


# ------------------------------------------------------------------ the writer
@dataclass
class Peer:
    """One connection's peer, as the kernel says it is (pid, uid, gid) and the role its uid
    has here, with whether it has said hello and had its ``record.open`` row written, and
    the provenance it gave."""

    pid: int
    uid: int
    gid: int
    role: str
    hello: bool = False
    opened: bool = False
    provenance: Dict[str, Any] = field(default_factory=dict)


def _text(request: Dict[str, Any], key: str, limit: int = 100_000, required: bool = False) -> str:
    value = request.get(key, "")
    if value is None:
        value = ""
    if not isinstance(value, str):
        raise ValueError(f'"{key}" must be text')
    if len(value) > limit:
        raise ValueError(f'"{key}" is longer than {limit} characters')
    if required and not value.strip():
        raise ValueError(f'"{key}" is required')
    return value


def _flag(request: Dict[str, Any], key: str, default: bool) -> bool:
    value = request.get(key, default)
    if not isinstance(value, bool):
        raise ValueError(f'"{key}" must be true or false')
    return value


def _object(request: Dict[str, Any], key: str, allow_none: bool = True) -> Optional[Dict[str, Any]]:
    value = request.get(key)
    if value is None and allow_none:
        return None
    if not isinstance(value, dict):
        raise ValueError(f'"{key}" must be an object')
    return value


class Recorder:
    """The record at ``root``, written for the clients of ``socket_path``.

    ``life_uids`` may write; ``admin_uids`` may write and lift the welfare pause; anyone
    else is refused. ``credentials(conn)`` gives a connection's (pid, uid, gid) — the
    kernel's (``SO_PEERCRED``) unless a test injects its own. ``welfare``: attach the
    welfare rules (``welfare_config``, default ``<root>/welfare.toml``). ``check_chain``:
    check the chain it continues as it starts (``chain``: the verdict, None until then).
    ``night_window``: the entity's night on the house's wall clock (``HouseNight``:
    default ``$HBP_NIGHT_WINDOW``, else 01:00-05:00, in ``world/locale.json``'s zone): a
    night's report lifts the welfare pause only when this process's ``clock`` says it
    arrived inside it (``record.py``, "The night that lifts it")."""

    def __init__(self, root: PathLike, socket_path: PathLike, life_uids: Iterable[int],
                 admin_uids: Iterable[int] = (), welfare: bool = True,
                 welfare_config: Optional[PathLike] = None, log: Callable[[str], None] = print,
                 clock: Callable[[], float] = time.time, max_clients: int = MAX_CLIENTS,
                 idle_seconds: float = IDLE_SECONDS, io_seconds: float = IO_SECONDS,
                 max_request: int = MAX_REQUEST, socket_mode: int = 0o666,
                 credentials: Callable[[socket.socket], Tuple[int, int, int]] = peer_credentials,
                 check_chain: bool = True, deposits_max: int = DEPOSITS_MAX_BYTES,
                 night_window: Optional[str] = None, relay_uids: Iterable[int] = ()):
        self.root = Path(root)
        self.deposits_max = int(deposits_max)
        self.socket_path = Path(socket_path)
        if len(os.fsencode(str(self.socket_path))) > 107:
            raise ValueError(f"{self.socket_path} is too long for a Unix socket (107 bytes at most)")
        self.life_uids = frozenset(int(u) for u in life_uids)
        self.admin_uids = frozenset(int(u) for u in admin_uids)
        self.relay_uids = frozenset(int(u) for u in relay_uids) - self.life_uids - self.admin_uids
        if not self.life_uids and not self.admin_uids:
            raise ValueError("no account may write: give the life's account (--life-user)")
        self.log = log
        self.max_clients, self.max_request = int(max_clients), int(max_request)
        self.idle_seconds, self.io_seconds = float(idle_seconds), float(io_seconds)
        self.socket_mode = socket_mode
        self.credentials = credentials
        self.clock = clock
        self.night = HouseNight.configured(night_window)
        self.record = ResearchRecord(self.root, clock=clock, night=self.night)
        self.monitor = None
        try:
            if welfare:
                from .welfare import attach

                self.monitor = attach(self.record, config_path=welfare_config, log=log)
        except BaseException:
            self.record.close()
            raise
        self._op_rows: Optional[List[Dict[str, Any]]] = None
        #: Answers to requests that carried an id (``ANSWERED_OPS``): id -> {"result", "rows",
        #: "size"}, oldest first, so one sent again is answered and not written twice.
        self._answered: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
        self._answered_bytes = 0
        self._recall_answers()
        #: World snapshot files the life is sending (``_op_replay``): file -> bytes so far.
        self._uploads: Dict[str, int] = {}
        #: While a person is being forgotten: {"pseudonym", "redactor" (their names), "until"}.
        self._forgetting: Optional[Dict[str, Any]] = None
        self.forget_hold = FORGET_HOLD
        #: Counts the forgettings begun (a plan held, a record pass run): a fork's deposit
        #: begun before one may hold the person, and is not kept (``_deposit_end``).
        self._forget_epoch = 0
        self.record.listeners.append(self._seen)
        self._server: Optional[socket.socket] = None
        self._clients: Dict[int, Tuple[socket.socket, str]] = {}     # id -> (connection, role)
        self._clients_lock = threading.Lock()
        self._stopping = threading.Event()
        self._stop_lock = threading.Lock()
        self._stopped = False
        self._thread: Optional[threading.Thread] = None
        self.refused = 0
        #: Deposits being sent (``deposit``), by connection; one swap at a time.
        self._deposits: Dict[int, Dict[str, Any]] = {}
        self._deposit_lock = threading.Lock()
        shutil.rmtree(self.root / "experiments" / ".incoming", ignore_errors=True)   # left by a stop
        #: The chain it continues, as checked when it started (None while that runs).
        self.chain: Optional[Verdict] = None
        if check_chain:
            threading.Thread(target=self._check_chain, daemon=True, name="recorder-chain").start()

    def _check_chain(self) -> None:
        """Check the chain this writer continues, once, beside serving (it can take minutes
        on a long life): said in the log, and a broken chain in the record, in a ``note``."""
        try:
            verdict = verify(self.root, live=True, incremental=True)
        except Exception as error:  # noqa: BLE001 — a check that cannot run is said; the writer goes on
            self.log(f"[recorder] the chain it continues could not be checked: {type(error).__name__}: {error}")
            return
        self.chain = verdict
        if verdict.ok:
            self.log(f"[recorder] the chain it continues: {verdict.describe()}")
            return
        self.log(f"[recorder] the chain it continues is BROKEN: {verdict.problem}")
        with self.record._lock:
            if self.record.closed:
                return
            try:
                self.record.note(f"the record's writer found the chain it continues broken as it started: "
                                 f"{verdict.problem[:500]}")
            except Exception as error:  # noqa: BLE001 — the log has said it
                self.log(f"[recorder] that could not be said in the record: {error}")

    # -------------------------------------------------------------- never a row twice
    def _recall_answers(self, count: int = ANSWERED_KEPT) -> None:
        """The ids of the requests the newest rows answered, read back from the end of the
        record: a writer before this one may have written a row and stopped before its
        answer left, and the client sends that request again to this one."""
        found: List[Dict[str, Any]] = []
        for path in sorted((self.root / "days").glob("*.jsonl"), reverse=True)[:2]:
            tail = last_rows(path, count)
            count -= len(tail)
            found = [row for row in tail if isinstance(row.get("request"), str)] + found
            if count <= 0:
                break
        for row in found:
            self._remember(row["request"], public(row), [public(row)])

    def _remember(self, rid: str, result: Any, rows: List[Dict[str, Any]]) -> None:
        old = self._answered.pop(rid, None)
        if old is not None:
            self._answered_bytes -= old["size"]
        size = len(json.dumps([result, rows], default=str))
        self._answered[rid] = {"result": result, "rows": rows, "size": size}
        self._answered_bytes += size
        while self._answered and (len(self._answered) > ANSWERED_KEPT
                                  or self._answered_bytes > ANSWERED_BYTES):
            _, dropped = self._answered.popitem(last=False)
            self._answered_bytes -= dropped["size"]

    # -------------------------------------------------------------- serving
    def bind(self) -> "Recorder":
        """Bind the writer's socket, replacing one only when it is a socket no writer
        answers at (left by one that died), and listen; the socket's mode is
        ``socket_mode``."""
        path = self.socket_path
        if path.is_symlink() or path.exists():
            if not stat.S_ISSOCK(os.lstat(path).st_mode):
                raise ValueError(f"{path} exists and is not a socket: not replaced")
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            probe.settimeout(2.0)
            try:
                probe.connect(str(path))
            except OSError:
                path.unlink()                                    # left by a writer that died
            else:
                raise ValueError(f"another writer answers at {path}")
            finally:
                probe.close()
        path.parent.mkdir(parents=True, exist_ok=True)
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(path))
        os.chmod(path, self.socket_mode)
        server.listen(32)
        self._server = server
        return self

    def serve_forever(self) -> None:
        """Accept connections until ``interrupt``. Each peer's uid is read from the socket
        first: an account that may not write is refused at once, and each role has a bound
        on its connections at once; every accepted connection is served on a thread of its
        own."""
        if self._server is None:
            self.bind()
        server = self._server
        server.settimeout(0.5)                     # look at _stopping twice a second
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
            # Who it is, before anything else: an account that may not write is refused
            # at once, holds no thread and takes no place among the connections served.
            try:
                pid, uid, gid = self.credentials(conn)
            except OSError as error:
                self._refuse(conn, "Refused", f"whose connection this is cannot be read: {error}")
                continue
            role = ("admin" if uid in self.admin_uids else "life" if uid in self.life_uids
                    else "relay" if uid in self.relay_uids else None)
            if role is None:
                self.log(f"[recorder] refused uid {uid} (pid {pid}): not an account that may write")
                self._refuse(conn, "Refused", f"uid {uid} may not write this record (only the life's "
                                              f"account, and the owner's)")
                continue
            # The life's connections are bounded; the owner's have places of their own, so
            # the life cannot keep the owner out (of ``resume``).
            limit = self.max_clients if role == "life" else RELAY_CLIENTS if role == "relay" else ADMIN_CLIENTS
            with self._clients_lock:
                busy = sum(1 for _, r in self._clients.values() if r == role) >= limit
                if not busy:
                    self._clients[id(conn)] = (conn, role)
            if busy:
                self._refuse(conn, "Refused", f"the record's writer serves {limit} connections of "
                                              f"this account at once; try again")
                continue
            threading.Thread(target=self._client, args=(conn, Peer(pid, uid, gid, role)), daemon=True,
                             name="recorder-client").start()

    def start(self) -> "Recorder":
        """Bind and serve in a thread (tests, and a writer inside another program)."""
        if self._server is None:
            self.bind()
        self._thread = threading.Thread(target=self.serve_forever, daemon=True, name="recorder")
        self._thread.start()
        return self

    def interrupt(self) -> None:
        """Stop accepting (safe from a signal handler); ``stop`` finishes the rest."""
        self._stopping.set()
        if self._server is not None:
            try:
                self._server.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def stop(self) -> None:
        """Stop serving, close every connection, and close the record (synced)."""
        with self._stop_lock:
            if self._stopped:
                return
            self._stopped = True
        self.interrupt()
        if self._server is not None:
            self._server.close()
        with self._clients_lock:
            clients = [conn for conn, _ in self._clients.values()]
        for conn in clients:
            try:
                conn.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=5.0)
        with self.record._lock:
            self.record.close()
        try:
            if self._server is not None and self.socket_path.is_socket():
                self.socket_path.unlink()
        except OSError:
            pass

    def __enter__(self) -> "Recorder":
        return self

    def __exit__(self, *_) -> None:
        self.stop()

    def _refuse(self, conn: socket.socket, kind: str, message: str) -> None:
        self.refused += 1
        try:
            send_message(conn, {"ok": False, "error": {"type": kind, "message": message}},
                         timeout=min(self.io_seconds, 2.0))
        except OSError:
            pass
        finally:
            conn.close()

    def _client(self, conn: socket.socket, peer: Peer) -> None:
        """Serve one connection: requests read and answered one at a time until the peer
        closes, sits idle, breaks the protocol, or the writer stops."""
        key = id(conn)
        try:
            while not self._stopping.is_set():
                limit = self.max_request if peer.role != "admin" else max(self.max_request, ADMIN_MAX_REQUEST)
                try:
                    request = receive_message(conn, limit, self.io_seconds, idle=self.idle_seconds)
                except RecorderProtocolError as error:
                    self._refuse(conn, "Protocol", str(error))
                    return
                if request is None:
                    return
                reply = self.handle(peer, request)
                send_message(conn, reply, timeout=self.io_seconds)
                if not reply.get("ok") and (reply.get("error") or {}).get("type") == "Protocol":
                    return
        except (OSError, ValueError) as error:   # a client gone, too slow, or not sending JSON we can answer
            if not self._stopping.is_set():
                self.log(f"[recorder] a connection ended: {type(error).__name__}: {error}")
        finally:
            with self._clients_lock:
                self._clients.pop(key, None)
            try:
                conn.close()
            except OSError:
                pass

    # -------------------------------------------------------------- requests
    def _seen(self, row: Dict[str, Any]) -> None:
        if self._op_rows is not None:
            self._op_rows.append(row)

    def view(self) -> Dict[str, Any]:
        """What every reply carries of the record's state: the head, today's day file, the
        pause, whether learning is on, the open sessions and the newest night lived."""
        record = self.record
        with record._lock:
            return {"seq": record.seq, "prev": record.prev, "day": record._day,
                    "paused": record.paused, "learning": record.learning(),
                    "open": {sid: dict(info) for sid, info in record.open_sessions.items()},
                    "lived_night": record.lived_night,
                    # who may not have what recorded: the life keeps it out of its memories
                    "withheld": record.consents().as_table(),
                    # what may be kept as it is (voice clips, face crops), by consent only
                    "kept": record.consents().kept_table()}

    def handle(self, peer: Peer, request: Any) -> Dict[str, Any]:
        """One request from ``peer``, answered (never raises for what a client sent)."""
        if not isinstance(request, dict) or not isinstance(request.get("op"), str):
            return {"ok": False, "error": {"type": "Protocol", "message": 'a request is {"op": ...}'}}
        op = request["op"]
        handler = getattr(self, f"_op_{op}", None)
        if handler is None:
            return {"ok": False, "error": {"type": "Protocol", "message": f"no operation {op!r}"}}
        if not peer.hello and op != "hello":
            return {"ok": False, "error": {"type": "Protocol", "message": "say hello first"}}
        if peer.role == "relay" and op not in ("hello", "event"):
            return {"ok": False, "error": {"type": "Refused", "message": f"{op} is not the code relay's: it writes "
                                                                         f"{', '.join(sorted(RELAY_KINDS))} rows "
                                                                         f"and nothing else"}}
        if op == "deposit":                      # its files and checks never hold the record's lock
            return self._deposit(peer, request)
        record = self.record
        with record._lock:
            self._op_rows = []
            rid, again = None, None
            try:
                if op in ADMIN and peer.role != "admin":
                    how = ("python -m brain.research.participants withdraw" if op == "forget"
                           else f"python -m brain.research.recorder {op}")
                    raise _Refused(f"{op} is the owner's (uid {peer.uid} is the life's account): {how}, "
                                   f"as the owner")
                if record.closed:
                    raise _Refused("the record's writer is stopping")
                if op in WRITES:
                    self._refuse_forgotten(request)
                rid = request_id(op, request)
                again = self._answered.get(rid) if rid is not None else None
                if again is not None:
                    # Sent again (its connection broke before the answer): answered with the
                    # row it wrote, never written twice.
                    self._answered.move_to_end(rid)
                    reply: Dict[str, Any] = {"ok": True, "result": again["result"], "again": True}
                else:
                    writes = op in WRITES or (op == "forget" and request.get("step") == "record"
                                              and request.get("dry_run") is not True)
                    if writes and not peer.opened:
                        record.event("record.open", {"pid": peer.pid, "uid": peer.uid,
                                                     "host": socket.gethostname(), "via": "recorder",
                                                     "role": peer.role, "provenance": peer.provenance,
                                                     "paused": record.paused})
                        peer.opened = True
                    result = handler(peer, request)
                    reply = {"ok": True, "result": result}
            except ResearchPaused as error:
                reply = {"ok": False, "error": {"type": "ResearchPaused", "message": str(error),
                                                "pause": error.pause}}
            except ParticipantRefused as error:
                reply = {"ok": False, "error": {"type": "ParticipantRefused", "message": str(error)}}
            except KeyError as error:
                reply = {"ok": False, "error": {"type": "KeyError", "message": str(error).strip("'\"")}}
            except _Refused as error:
                reply = {"ok": False, "error": {"type": "Refused", "message": str(error)}}
            except _Typed as error:
                reply = {"ok": False, "error": {"type": error.kind, "message": str(error)}}
            except (ValueError, TypeError) as error:
                reply = {"ok": False, "error": {"type": "ValueError", "message": str(error)}}
            except Exception as error:  # noqa: BLE001 — answered, logged; the writer goes on
                self.log(f"[recorder] {op} failed: {type(error).__name__}: {error}")
                reply = {"ok": False, "error": {"type": "Error",
                                                "message": f"{type(error).__name__}: {error}"}}
            finally:
                rows, self._op_rows = self._op_rows or [], None
            if again is not None:
                reply["rows"] = list(again["rows"])
            else:
                reply["rows"] = [public(row) for row in sorted(rows, key=lambda r: r["seq"])]
                written = getattr(record, "answered", None)
                if rid is not None and reply["ok"]:
                    self._remember(rid, reply["result"], reply["rows"])
                elif rid is not None and isinstance(written, dict) and written.get("request") == rid:
                    # Its row was written and something after it failed: a retry is answered
                    # with that row, never written twice.
                    reply["written"] = public(written)
                    self._remember(rid, public(written), reply["rows"] or [public(written)])
            reply["view"] = self.view()
        return reply

    def _op_hello(self, peer: Peer, request: Dict[str, Any]) -> Dict[str, Any]:
        """``hello``: keep the provenance the peer gives (at most 4 KB), and answer what
        this writer is: its protocol, record, who may write, welfare, night window and the
        chain as it found it on starting."""
        given = request.get("provenance")
        if isinstance(given, dict) and len(json.dumps(given, default=str)) <= 4096:
            peer.provenance = _clean(given)
        peer.hello = True
        return {"protocol": PROTOCOL, "root": str(self.root.resolve()), "role": peer.role,
                "uid": peer.uid, "welfare": self.monitor is not None and self.monitor.enabled,
                "shared": shared_with_group(self.root),
                "writer": {"pid": os.getpid(), "uid": os.getuid() if hasattr(os, "getuid") else None},
                "allowed": {"life": sorted(self.life_uids), "admin": sorted(self.admin_uids),
                            **({"relay": sorted(self.relay_uids)} if self.relay_uids else {})},
                "night": str(self.night),
                "chain": self.chain.describe() if self.chain is not None else "being checked"}

    def _op_event(self, peer: Peer, request: Dict[str, Any]) -> Dict[str, Any]:
        """``event``: a row of the peer's, refused when its kind is the writer's own or
        belongs to another account's role (the code relay's rows are the relay's alone)."""
        kind = _text(request, "kind", limit=64, required=True)
        if kind in RESERVED:
            raise _Refused(f"a {kind} row is the writer's own to write")
        if (kind in RELAY_KINDS) != (peer.role == "relay"):
            raise _Refused(f"a {kind} row is not this account's to write (the code relay writes "
                           f"{', '.join(sorted(RELAY_KINDS))} rows, and only those)")
        data = _object(request, "data")
        tick = request.get("tick")
        if tick is not None and (isinstance(tick, bool) or not isinstance(tick, int)):
            raise ValueError('"tick" must be a whole number or null')
        return public(self.record.event(kind, data or {}, who=_text(request, "who", limit=200), tick=tick,
                                        request=request_id("event", request)))

    def _op_begin(self, peer: Peer, request: Dict[str, Any]) -> str:
        people = request.get("participants") or []
        if not isinstance(people, list) or not all(
                isinstance(p, dict) and isinstance(p.get("name", ""), str)
                and isinstance(p.get("role", ""), str) for p in people):
            raise ValueError('"participants" must be a list of {"name", "role"}')
        return self.record.begin(_text(request, "title", limit=500), protocol=_text(request, "protocol", 500),
                                 participants=[{"name": p.get("name", ""), "role": p.get("role", "")}
                                               for p in people],
                                 learn=_flag(request, "learn", True), notes=_text(request, "notes"),
                                 live=_flag(request, "live", True), who=_text(request, "who", 200),
                                 meta=_object(request, "meta"))

    def _op_end(self, peer: Peer, request: Dict[str, Any]) -> Dict[str, Any]:
        return self.record.end(_text(request, "id", limit=200, required=True),
                               reason=_text(request, "reason"), who=_text(request, "who", 200))

    def _op_mark(self, peer: Peer, request: Dict[str, Any]) -> Dict[str, Any]:
        return public(self.record.mark(_text(request, "label", required=True), note=_text(request, "note"),
                                       who=_text(request, "who", 200), request=request_id("mark", request)))

    def _op_note(self, peer: Peer, request: Dict[str, Any]) -> Dict[str, Any]:
        return public(self.record.note(_text(request, "text", required=True), who=_text(request, "who", 200),
                                       request=request_id("note", request)))

    def _op_resume(self, peer: Peer, request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        return public(self.record.resume(_text(request, "reason"), who=_text(request, "who", 200)))

    def _op_trip(self, peer: Peer, request: Dict[str, Any]) -> Dict[str, Any]:
        """``trip {"step": "out" | "arrived" | "home", "data", "who"}``: the owner's training
        trip, in the record (``ResearchRecord.trip``: leaving pauses research, coming home lifts
        it)."""
        data = _object(request, "data") or {}
        if len(json.dumps(data, default=str)) > 64_000:
            raise ValueError("a trip's row is at most 64 kB")
        return public(self.record.trip(_text(request, "step", limit=16, required=True), data,
                                       who=_text(request, "who", 200)))

    def _op_learning(self, peer: Peer, request: Dict[str, Any]) -> bool:
        return self.record.learning()

    def _op_replay(self, peer: Peer, request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """A world snapshot file from the life (session replay), in pieces: the life cannot
        write into the record's folder, so its sealed snapshot files come here, are kept in
        the record's ``replay/`` folder, their hash checked, and sealed into the chain (a
        ``replay`` row) — where a withdrawal's forget pass reaches them
        (``brain/research/replay.py``: ``receive``)."""
        from .replay import receive

        row = receive(self.record, request, self._uploads)
        return public(row) if row is not None else None

    # -------------------------------------------------------------- forgetting (the owner's)
    def life_connections(self) -> int:
        """How many connections the life's account has open now."""
        with self._clients_lock:
            return sum(1 for _, role in self._clients.values() if role == "life")

    def _refuse_forgotten(self, request: Dict[str, Any]) -> None:
        """While someone is being forgotten, a row that would name them is refused."""
        held = self._forgetting
        if held is None:
            return
        if time.monotonic() > held["until"]:
            self._forgetting = None
            return
        if held["redactor"].mentions({k: v for k, v in request.items() if k not in ("op", "request")}):
            raise _Refused(f"{held['pseudonym']} is being forgotten: rows that name them are refused "
                           f"until it is done")

    def _op_forget(self, peer: Peer, request: Dict[str, Any]) -> Any:
        """The owner's ``forget`` (see the module docstring): ``plan`` resolves the person
        and gathers their words in the record, then holds rows that name them; ``record``
        does the record pass; ``release`` lifts the hold. Refused, changing nothing, while
        the life's account has a connection open (except a dry run)."""
        from . import governance as gov
        from .participants import ROLES

        step = _text(request, "step", limit=16, required=True)
        dry = _flag(request, "dry_run", False)
        try:
            if step == "release":
                self._forgetting = None
                return None
            if not dry and self.life_connections():
                raise gov.LifeIsRunning(
                    f"Nothing was changed: the life's account has {self.life_connections()} connection(s) "
                    f"open to the record's writer (the life, talk.py, a battery). Stop them (sudo systemctl "
                    f"stop hbp-life hbp-battery.service hbp-battery.timer hbp-night.timer), then "
                    f"withdraw again.")
            self.record._sync(force=True)
            if step == "plan":
                role = _text(request, "role", limit=32) or "guest"
                if role not in ROLES:
                    raise ValueError(f'"role" is one of {", ".join(ROLES)}')
                sensitive = request.get("case_sensitive")
                if sensitive is not None and not isinstance(sensitive, bool):
                    raise ValueError('"case_sensitive" must be true, false or null')
                date = _text(request, "date", limit=10) or None
                if date is not None:
                    import datetime as dt

                    dt.date.fromisoformat(date)
                plan = gov.resolve(_text(request, "who", limit=500, required=True), self.root,
                                   also=gov._strings(request.get("also"), "also", 100), role=role,
                                   today=date, case_sensitive=sensitive)
                plan.add(gov._strings(request.get("names"), "names", 1000))
                plan.add(said=gov.gather_record(plan, self.root))
                if not dry:
                    with self._deposit_lock:
                        self._forget_epoch += 1
                        self._forgetting = {"pseudonym": plan.pseudonym, "until": time.monotonic() + self.forget_hold,
                                            "redactor": gov.Redactor(plan.names, (), plan.case_sensitive)}
                return plan.as_dict()
            if step == "record":
                plan = gov.Plan.from_dict(request.get("plan"))
                life = request.get("life")
                life = gov.PassResult.from_dict(life) if life is not None else None
                try:
                    # No fork's deposit is kept while the pass runs, nor one begun before it
                    # (``_deposit_end``): its copy may still hold the person being forgotten.
                    with self._deposit_lock:
                        if not dry:
                            self._forget_epoch += 1
                        result = gov.record_pass(None if dry else self.record, plan, root=self.root, life=life,
                                                 dry_run=dry, log=self.log)
                finally:
                    if not dry:
                        self._forgetting = None
                        # The answers it remembers hold rows as they were written: none of
                        # them may outlive the forgetting.
                        self._answered.clear()
                        self._answered_bytes = 0
                self.log(f"[recorder] forgetting {plan.pseudonym}: the record pass {result.status}")
                return result.as_dict()
        except gov.AlreadyWithdrawn as error:
            raise _Typed("AlreadyWithdrawn", str(error)) from None
        except gov.LifeIsRunning as error:
            raise _Typed("LifeIsRunning", str(error)) from None
        raise ValueError('"step" is plan, record or release')

    def _op_sessions(self, peer: Peer, request: Dict[str, Any]) -> List[Dict[str, Any]]:
        return list_sessions(self.root)

    def _op_alerts(self, peer: Peer, request: Dict[str, Any]) -> List[Dict[str, Any]]:
        count = request.get("n", 20)
        if isinstance(count, bool) or not isinstance(count, int):
            raise ValueError('"n" must be a whole number')
        count = min(max(count, 0), 500)
        if self.monitor is not None:
            return self.monitor.newest(count)
        from .welfare import read_alerts

        return read_alerts(self.root, count)

    def _op_head(self, peer: Peer, request: Dict[str, Any]) -> Dict[str, Any]:
        record = self.record
        return {"seq": record.seq - 1, "hash": record.prev, "day": record._day, "t": self.clock()}

    def _op_flush(self, peer: Peer, request: Dict[str, Any]) -> None:
        self.record._sync(force=True)

    def _op_view(self, peer: Peer, request: Dict[str, Any]) -> None:
        return None

    # -------------------------------------------------------------- a fork's record, deposited
    def _deposit(self, peer: Peer, request: Dict[str, Any]) -> Dict[str, Any]:
        """``deposit``, answered as ``handle`` answers, without the record's lock but to
        write its row: the files of a fork's record are written and its chain is walked
        while the life goes on writing."""
        rows: List[Dict[str, Any]] = []
        try:
            if self.record.closed:
                raise _Refused("the record's writer is stopping")
            reply: Dict[str, Any] = {"ok": True, "result": self._op_deposit(peer, request, rows)}
        except _Refused as error:
            reply = {"ok": False, "error": {"type": "Refused", "message": str(error)}}
        except (ValueError, TypeError) as error:
            reply = {"ok": False, "error": {"type": "ValueError", "message": str(error)}}
        except Exception as error:  # noqa: BLE001 — answered, logged; the writer goes on
            self.log(f"[recorder] deposit failed: {type(error).__name__}: {error}")
            reply = {"ok": False, "error": {"type": "Error", "message": f"{type(error).__name__}: {error}"}}
        reply["rows"] = [public(row) for row in sorted(rows, key=lambda r: r["seq"])]
        reply["view"] = self.view()
        return reply

    def _deposit_row(self, peer: Peer, data: Dict[str, Any], rows: List[Dict[str, Any]]) -> None:
        """The ``experiment.deposit`` row (after ``record.open`` for this connection's first
        write), under the record's lock; it and what it brought with it into ``rows``."""
        record = self.record
        with record._lock:
            self._op_rows = []
            try:
                if record.closed:
                    raise _Refused("the record's writer is stopping")
                if not peer.opened:
                    record.event("record.open", {"pid": peer.pid, "uid": peer.uid, "host": socket.gethostname(),
                                                 "via": "recorder", "role": peer.role,
                                                 "provenance": peer.provenance})
                    peer.opened = True
                record.event(DEPOSIT_KIND, data)
                record._sync(force=True)              # on disk at once: readers look for it
            finally:
                rows.extend(self._op_rows or [])
                self._op_rows = None

    def _op_deposit(self, peer: Peer, request: Dict[str, Any], rows: List[Dict[str, Any]]) -> Any:
        step = _text(request, "step", limit=16, required=True)
        if step == "begin":
            return self._deposit_begin(peer, request)
        if step == "file":
            return self._deposit_file(peer, request)
        if step == "end":
            return self._deposit_end(peer, rows)
        if step == "abort":
            self._deposit_drop(peer)
            return None
        raise ValueError('"step" is begin, file, end or abort')

    def _deposit_drop(self, peer: Optional[Peer] = None, key: Optional[int] = None) -> None:
        entry = self._deposits.pop(id(peer) if key is None else key, None)
        if entry is not None:
            shutil.rmtree(entry["staging"], ignore_errors=True)

    def _deposit_of(self, peer: Peer) -> Dict[str, Any]:
        entry = self._deposits.get(id(peer))
        if entry is None or entry["peer"] is not peer:
            raise ValueError('no deposit begun on this connection ({"op": "deposit", "step": "begin"} first)')
        entry["t"] = time.monotonic()
        return entry

    def _deposit_begin(self, peer: Peer, request: Dict[str, Any]) -> Dict[str, Any]:
        """Begin a fork's deposit: check its id, drop this connection's unfinished one and
        any left idle too long, and stage the experiment's ``experiment.json`` and
        ``summary.json`` in a private folder; refused when the forks' records kept would
        already exceed the cap."""
        ident = _text(request, "experiment", limit=120, required=True)
        if not _EXPERIMENT_ID.match(ident):
            raise ValueError(f"{ident!r} is not an experiment's id")
        parts = {}
        for name in ("info", "summary"):
            value = _object(request, name) or {}
            if len(json.dumps(value, default=str)) > 256 * 1024:
                raise ValueError(f'"{name}" is larger than 256 KB')
            parts[name] = _clean(value)
        self._deposit_drop(peer)
        now = time.monotonic()
        for key, entry in list(self._deposits.items()):       # a client that never came back
            if now - entry["t"] > DEPOSIT_IDLE:
                self._deposit_drop(key=key)
        incoming = private_folder(private_folder(self.root / "experiments") / ".incoming")
        staging = private_folder(incoming / f"{ident}.{secrets.token_hex(6)}")
        _write_file(staging / "experiment.json", json.dumps({**parts["info"], "id": ident}, indent=1))
        _write_file(staging / "summary.json", json.dumps({**parts["summary"], "id": ident}, indent=1))
        kept = self._deposits_kept(leaving_out=ident)
        if kept >= self.deposits_max:
            shutil.rmtree(staging, ignore_errors=True)
            raise ValueError(self._over_cap(kept))
        self._deposits[id(peer)] = {"peer": peer, "id": ident, "staging": staging, "bytes": 0, "files": {},
                                    "t": now, "kept": kept, "epoch": self._forget_epoch}
        return {"experiment": ident}

    def _deposits_kept(self, leaving_out: str = "") -> int:
        """The bytes of the forks' records kept on the research side, but the one a deposit
        of ``leaving_out`` replaces (a later run, or the redacted copy a withdrawal sends)."""
        total = 0
        for folder in (self.root / "experiments").glob("*"):
            if folder.name in (".incoming", leaving_out) or folder.is_symlink() or not folder.is_dir():
                continue
            for path in folder.rglob("*"):
                try:
                    info = path.lstat()
                except OSError:
                    continue
                if stat.S_ISREG(info.st_mode):
                    total += info.st_size
        return total

    def _over_cap(self, total: int) -> str:
        return (f"the forks' records on the research side would hold {_size(total)}, more than the "
                f"{_size(self.deposits_max)} they may ({DEPOSITS_ENV} in /etc/hbp/record.env, or "
                f"--deposits-max): not kept. The owner frees room (experiments it no longer needs in "
                f"{self.root / 'experiments'}) or raises the cap and restarts the writer")

    def _deposit_file(self, peer: Peer, request: Dict[str, Any]) -> Dict[str, Any]:
        """One piece of a file of the fork's record (base64), appended to it in the staging
        folder. Its offset must be what was sent of that file so far; a deposit past its own
        limit or the cap for all deposits is dropped."""
        entry = self._deposit_of(peer)
        name = _text(request, "path", limit=200, required=True)
        if not _DEPOSIT_PATH.match(name):
            raise ValueError(f"{name!r} is not a file of a record (days/, sessions/, head.json, alerts.jsonl)")
        offset = request.get("offset")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset != entry["files"].get(name, 0):
            raise ValueError(f'"offset" for {name} must be {entry["files"].get(name, 0)}, the bytes sent so far')
        try:
            data = base64.b64decode(_text(request, "data", limit=self.max_request), validate=True)
        except (binascii.Error, ValueError) as error:
            raise ValueError(f'"data" is not base64: {error}') from None
        entry["bytes"] += len(data)
        if entry["bytes"] > DEPOSIT_MAX_BYTES:
            self._deposit_drop(peer)
            raise ValueError(f"a deposit brings at most {DEPOSIT_MAX_BYTES >> 30} GiB: dropped")
        total = entry["kept"] + sum(e["bytes"] for e in list(self._deposits.values()))
        if total > self.deposits_max:
            self._deposit_drop(peer)
            raise ValueError(self._over_cap(total))
        target = entry["staging"] / name
        private_folder(target.parent)
        fd = os.open(target, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
                     file_mode(target.parent))
        try:
            os.write(fd, data)
        finally:
            os.close(fd)
        entry["files"][name] = offset + len(data)
        return {"offset": entry["files"][name]}

    def _deposit_end(self, peer: Peer, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Finish a deposit: the staged record must verify and, where a copy of it is kept
        already, continue that copy's chain from its head; then it replaces the kept copy,
        and the ``experiment.deposit`` row says so. Anything wrong drops the deposit."""
        entry = self._deposit_of(peer)
        research = entry["staging"] / "research"
        if not (research / "days").is_dir():
            self._deposit_drop(peer)
            raise ValueError("the deposit holds no record (no research/days/): dropped")
        verdict = verify(research)
        if not verdict.ok:
            self._deposit_drop(peer)
            raise ValueError(f"the fork's record is broken ({verdict.problem}): not kept")
        home = self.root / "experiments" / entry["id"]
        before_rows = 0
        with self._deposit_lock:
            held = self._forgetting
            if (held is not None and time.monotonic() <= held["until"]) or entry.get("epoch") != self._forget_epoch:
                self._deposit_drop(peer)
                raise _Refused("someone is being forgotten, or was since this deposit began: its copy may still hold "
                               "them, so it is not kept. Send it again (python -m brain.research.fork deposit) once "
                               "the forgetting is done, from the fork's forgotten copy")
            total = self._deposits_kept(leaving_out=entry["id"]) + entry["bytes"]
            if total > self.deposits_max:          # what others kept while this one was sent
                self._deposit_drop(peer)
                raise ValueError(self._over_cap(total))
            kept = home / "research"
            if (kept / "days").is_dir():
                before = verify(kept)
                if not before.ok:
                    self._deposit_drop(peer)
                    raise ValueError(f"the copy kept before in {home} is broken ({before.problem}): the "
                                     f"owner looks at it first; nothing was replaced")
                if before.rows and not verify(research, anchor=before.head).ok:
                    self._deposit_drop(peer)
                    raise ValueError(f"it does not continue the record kept before in {home} (rows were "
                                     f"changed or removed): not kept")
                before_rows = before.rows
            aside = None
            if home.exists() or home.is_symlink():
                aside = entry["staging"].parent / f"{entry['id']}.old.{secrets.token_hex(6)}"
                os.replace(home, aside)
            os.replace(entry["staging"], home)
            self._deposits.pop(id(peer), None)
            if aside is not None:
                shutil.rmtree(aside, ignore_errors=True)
        self._deposit_row(peer, {"id": entry["id"], "rows": verdict.rows, "head": verdict.head,
                                 "previous_rows": before_rows, "files": len(entry["files"]),
                                 "bytes": entry["bytes"], "path": f"experiments/{entry['id']}/research"},
                          rows)
        self.log(f"[recorder] experiment {entry['id']}'s record kept in {home} ({verdict.rows} rows)")
        return {"rows": verdict.rows, "head": verdict.head, "path": str(home)}


def _write_file(path: Path, text: str) -> None:
    """A file of the record's folder: never through a link, its mode the folder's."""
    if path.is_symlink():
        path.unlink()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0),
                 file_mode(path.parent))
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.write(text + "\n")


# ------------------------------------------------------------------ the life's side
_ERRORS = {"KeyError": KeyError, "ValueError": ValueError, "ParticipantRefused": ParticipantRefused,
           "Refused": RecorderRefused, "Protocol": RecorderProtocolError}


class RemoteRecord:
    """The record as a process that is not its writer writes it: through the writer's
    socket. The same interface as ``ResearchRecord`` for what capture, the research API
    and protocols use — ``event``, ``begin``, ``end``, ``mark``, ``note``, ``resume``,
    ``learning``, ``open_sessions``, ``paused``, ``listeners``, ``root``, ``closed`` —
    and ``sessions()`` and ``alerts(n)``, which a process that cannot read the record
    asks the writer for. Every reply brings the writer's view (the open sessions, the
    pause, whether learning is on, the head), so reading those costs no call.

    ``root``: what this process calls its research folder (the life keeps its API token
    there); default the record's folder as the writer names it. ``listeners`` run here on
    every row this process's requests wrote, the writer's consequences included (a
    welfare row, the sessions it ended).

    A connection the writer closed (it closes one idle for ``IDLE_SECONDS``) is opened
    again and the request sent on the new one, once, when the writer cannot have read it:
    the connection was found closed before the request went, or sending it failed (EPIPE,
    ECONNRESET). A request that went and got no answer is sent again only if it carries an
    id the writer checks (``event``, ``mark``, ``note``: ``ANSWERED_OPS``), so its row is
    never written twice. Anything else raises ``RecorderUnavailable``, saying whether the
    row may have been written, and the next request connects again."""

    remote = True

    def __init__(self, socket_path: PathLike, root: Optional[PathLike] = None,
                 timeout: float = 3 * IO_SECONDS, provenance_of: Optional[Dict[str, Any]] = None,
                 max_reply: int = MAX_REPLY):
        self.socket_path = str(socket_path)
        self.timeout = float(timeout)
        self.max_reply = int(max_reply)
        self._lock = threading.RLock()
        self.listeners: List[Callable[[Dict[str, Any]], None]] = []
        self.closed = False
        self.paused: Optional[Dict[str, Any]] = None
        #: The newest night a real night's report arrived in, as the writer last said.
        self.lived_night: Optional[str] = None
        self.open_sessions: Dict[str, Dict[str, Any]] = {}
        self.seq, self.prev, self._day, self._learning = 0, GENESIS, "", True
        #: Who may not have what recorded (``participants.Consents.as_table``), as the writer
        #: last said.
        self._withheld: Dict[str, Any] = {}
        self._provenance = provenance_of if provenance_of is not None else provenance()
        self._sock: Optional[socket.socket] = None
        self.hello: Dict[str, Any] = {}
        with self._lock:
            self._connect()
        self.record_root = Path(self.hello.get("root") or "")
        self.root = Path(root) if root is not None else self.record_root
        self.role = self.hello.get("role")
        self.welfare = bool(self.hello.get("welfare"))

    # -------------------------------------------------------------- the wire
    def _connect(self) -> None:
        """Open a connection to the writer and say hello (``RecorderUnavailable`` if it does
        not answer)."""
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            conn.settimeout(self.timeout)
            conn.connect(self.socket_path)
        except OSError as error:
            conn.close()
            raise RecorderUnavailable(f"the record's writer at {self.socket_path} did not answer "
                                      f"({error})") from None
        self._sock = conn
        try:
            self.hello = self._exchange({"op": "hello", "provenance": self._provenance}) or {}
        except BaseException:
            self._drop()
            raise

    def _drop(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        self._sock = None

    def _exchange(self, request: Dict[str, Any]) -> Any:
        """One request on the open connection, and its answer. A broken connection raises
        ``_Unsent`` (the writer read none of the request) or ``_Unanswered`` (it went, and
        no answer came), both ``RecorderUnavailable``."""
        conn = self._sock
        try:
            send_message(conn, request, timeout=self.timeout)
        except OSError as unsent:
            # The writer may refuse at the door (an account it does not serve, too many at
            # once, a busy machine) and close before our request is sent: its refusal is
            # already waiting to be read, so read it rather than report the writer as gone.
            try:
                reply = receive_message(conn, self.max_reply, timeout=min(self.timeout, 2.0))
            except (OSError, RecorderProtocolError):
                reply = None
            if not isinstance(reply, dict) or reply.get("ok", True):
                self._drop()
                # Not all of it went (EPIPE, ECONNRESET, a send that timed out): the writer
                # reads a request whole before it acts on it, so it did nothing with this one.
                raise _Unsent(f"the record's writer at {self.socket_path} had closed the connection "
                              f"({type(unsent).__name__}: {unsent})") from None
        else:
            try:
                reply = receive_message(conn, self.max_reply, timeout=self.timeout)
            except RecorderProtocolError:
                self._drop()
                raise
            except OSError as error:
                self._drop()
                raise _Unanswered(f"the record's writer at {self.socket_path} stopped answering "
                                  f"({type(error).__name__}: {error})") from None
            if reply is None:
                self._drop()
                raise _Unanswered(f"the record's writer at {self.socket_path} closed the connection "
                                  f"before it answered")
        if not isinstance(reply, dict):
            self._drop()
            raise RecorderProtocolError("the writer's reply is not an object")
        if isinstance(reply.get("view"), dict):
            self._take_view(reply["view"])
        for row in reply.get("rows") or []:
            self._tell(row)
        if reply.get("ok"):
            return reply.get("result")
        error = reply.get("error") or {}
        kind, message = error.get("type"), str(error.get("message") or "the writer refused")
        if kind in ("Refused", "Protocol") and reply.get("view") is None:
            self._drop()                           # refused at the door: the writer closed it
        if kind == "ResearchPaused":
            raise ResearchPaused(error.get("pause") or {"message": message})
        if kind in ("AlreadyWithdrawn", "LifeIsRunning"):
            from . import governance

            raise getattr(governance, kind)(message)
        raise _ERRORS.get(kind, RuntimeError)(message)

    def _take_view(self, view: Dict[str, Any]) -> None:
        """What the writer said of the record: where its chain is, whether it is paused, its open
        sessions, and whose consents withhold or keep what (``Consents``)."""
        self.seq = int(view.get("seq", self.seq))
        self.prev = str(view.get("prev", self.prev))
        self._day = str(view.get("day", self._day) or "")
        self.paused = view.get("paused")
        self.lived_night = view.get("lived_night", self.lived_night)
        if isinstance(view.get("withheld"), dict):
            self._withheld = view["withheld"]
        if isinstance(view.get("kept"), dict):
            self._kept = view["kept"]
        self._learning = bool(view.get("learning", True))
        if isinstance(view.get("open"), dict):
            self.open_sessions = {str(k): v for k, v in view["open"].items()}

    def _tell(self, row: Dict[str, Any]) -> None:
        """Give ``row`` to every listener. A listener that raises is dropped, and a ``note``
        row says so: a listener never costs a row."""
        for listener in list(self.listeners):
            if listener not in self.listeners:
                continue
            try:
                listener(row)
            except Exception as error:  # noqa: BLE001 — a listener never costs a row
                if listener not in self.listeners:
                    continue
                self.listeners.remove(listener)
                try:
                    self.call("event", kind="note", data={
                        "text": f"listener {getattr(listener, '__name__', listener)!s} dropped: "
                                f"{type(error).__name__}: {error}"})
                except Exception:  # noqa: BLE001
                    pass

    def call(self, op: str, **arguments) -> Any:
        """One request to the writer; its result, or the writer's refusal raised. A write
        the writer checks (``ANSWERED_OPS``) carries an id: the caller's (``request``: one
        request that may reach the writer by more than one road), else a new random one."""
        with self._lock:
            if self.closed:
                raise RuntimeError("the research record is closed")
            request = {"op": op, **arguments}
            if op in ANSWERED_OPS and not request.get("request"):
                request["request"] = secrets.token_hex(16)
            return self._send(request)

    def _send(self, request: Dict[str, Any]) -> Any:
        """``request`` on the connection, opened (again) if the writer closed it; sent a
        second time, on a new connection, only where that cannot write a row twice."""
        what = f"{request['op']}{' ' + str(request['kind']) if request.get('kind') else ''}"
        went = False                           # an earlier attempt went, and no answer came
        for attempt in (1, 2):
            if self._sock is not None and _closed_by_writer(self._sock):
                self._drop()                   # closed while idle: nothing of this request went
            if self._sock is None:
                try:
                    self._connect()
                except RecorderUnavailable as failure:
                    if went:
                        raise RecorderUnavailable(
                            f"{failure}; the {what} request went before and no answer came: it may "
                            f"or may not have been written (sent again it is written once)") from None
                    raise
            try:
                return self._exchange(request)
            except _Unsent as failure:
                if attempt == 2:
                    raise RecorderUnavailable(
                        f"{failure}; the {what} request did not go the second time" +
                        (": the first went and no answer came, so it may or may not have been written"
                         if went else ", nor the first: not written")) from None
            except _Unanswered as failure:
                if "request" not in request:
                    raise RecorderUnavailable(f"{failure}; the {what} request may or may not have been "
                                              f"carried out, so it is not sent again") from None
                if attempt == 2:
                    raise RecorderUnavailable(f"{failure}; the {what} request may or may not have been "
                                              f"written") from None
                went = True
        raise AssertionError("unreachable")

    # -------------------------------------------------------------- ResearchRecord's interface
    def event(self, kind: str, data: Optional[Dict[str, Any]] = None, who: str = "",
              tick: Optional[int] = None, t: Optional[float] = None,
              request: Optional[str] = None) -> Dict[str, Any]:
        """Write a row through the writer; the row. The writer gives each row its time, so
        ``t`` is refused. ``request``: the caller's id for it (32 hexadecimal digits), which
        the writer answers once only."""
        if t is not None:
            raise ValueError("the record's writer gives each row its time")
        extra = {"request": str(request)} if request else {}
        return self.call("event", kind=str(kind), data=_clean(data or {}), who=str(who or ""),
                         tick=None if tick is None else int(tick), **extra)

    def mark(self, label: str, note: str = "", who: str = "") -> Dict[str, Any]:
        """Write a marker through the writer; the row."""
        return self.call("mark", label=label, note=note, who=who)

    def note(self, text: str, who: str = "") -> Dict[str, Any]:
        """Write a note through the writer; the row."""
        return self.call("note", text=text, who=who)

    def begin(self, title: str, protocol: str = "", participants: Sequence[Dict[str, str]] = (),
              learn: bool = True, notes: str = "", live: bool = True, who: str = "",
              meta: Optional[Dict[str, Any]] = None) -> str:
        """Open a session through the writer; its id."""
        return str(self.call("begin", title=title, protocol=protocol,
                             participants=[dict(p) for p in participants], learn=bool(learn),
                             notes=notes, live=bool(live), who=who,
                             meta=None if meta is None else _clean(meta)))

    def end(self, sid: str, reason: str = "", who: str = "") -> Dict[str, Any]:
        """Close session ``sid`` through the writer; its end row."""
        return self.call("end", id=sid, reason=reason, who=who)

    def resume(self, reason: str, who: str = "") -> Optional[Dict[str, Any]]:
        """Lift the welfare pause (the owner's account only), with the reason in words; the
        row, or ``None`` when nothing was paused."""
        if not str(reason or "").strip():
            raise ValueError("lifting the welfare pause needs a reason, in words")
        return self.call("resume", reason=str(reason), who=who)

    def trip(self, step: str, data: Dict[str, Any], who: str = "") -> Dict[str, Any]:
        """A training trip's row (the owner's account only): ``step`` out, arrived or home,
        with ``data`` (``host``, and ``why`` in words); the row (``ResearchRecord.trip``)."""
        return self.call("trip", step=str(step), data=dict(data or {}), who=who)


    def consents(self):
        """What may not be recorded about whom (``participants.Consents``), as the writer
        last said in its view (it reads the registry the life cannot)."""
        from .participants import Consents

        return Consents(self._withheld, getattr(self, "_kept", {}))

    def learning(self) -> bool:
        """Whether what happens now may be learned from: as of the writer's last reply."""
        return self._learning

    def sessions(self) -> List[Dict[str, Any]]:
        """Every session file, as the writer reads them for a process that cannot."""
        return list(self.call("sessions") or [])

    def alerts(self, count: int = 20) -> List[Dict[str, Any]]:
        """The newest ``count`` welfare alerts, as the writer has them."""
        return list(self.call("alerts", n=int(count)) or [])

    def head(self) -> Dict[str, Any]:
        """The record's head as the writer has it now: seq, hash, day and its clock's time."""
        return self.call("head")

    def refresh(self) -> None:
        """Ask for the writer's view now (sessions another process opened, a pause)."""
        self.call("view")

    def _sync(self, force: bool = False) -> None:
        if force:
            self.call("flush")

    def flush(self) -> None:
        """Ask the writer to sync the record to disk now."""
        self._sync(force=True)

    def rewrite_rows(self, change) -> int:
        """Refused: rows already written change only inside the writer, by the owner's
        forget."""
        raise RecorderRefused("rows already written change only inside the record's writer, by the "
                              "owner's forget (python -m brain.research.participants withdraw)")

    def close(self) -> None:
        """Close the connection; the record is not usable from here afterwards."""
        with self._lock:
            if self.closed:
                return
            self.closed = True
            self._drop()

    def __enter__(self) -> "RemoteRecord":
        return self

    def __exit__(self, *_) -> None:
        self.close()


def writer_socket(given: Optional[PathLike] = None) -> Optional[str]:
    """The writer's socket this process should use: ``given``, else ``$HBP_RECORD_SOCKET``,
    else None (write the record in process)."""
    if given:
        return str(given)
    return os.environ.get(SOCKET_ENV, "").strip() or None


def open_writer(root: PathLike = DEFAULT_ROOT, socket_path: Optional[PathLike] = None,
                **options) -> Union[ResearchRecord, RemoteRecord]:
    """The record's writer for this process: the writer process's (``RemoteRecord``) when
    a socket is given or ``$HBP_RECORD_SOCKET`` names one, else ``ResearchRecord(root)``
    in process (``options``: its own, e.g. ``clock``)."""
    path = writer_socket(socket_path)
    if path:
        return RemoteRecord(path, provenance_of=options.get("provenance_of"))
    return ResearchRecord(root, **options)


# ------------------------------------------------------------------ the command line
def _serve(args) -> int:
    """``serve``: start the writer for ``--root`` on ``--socket``, the accounts it serves
    named by ``--life-user``, ``--admin-user`` and ``--relay-user``, and serve until SIGTERM
    or SIGINT."""
    life = account_ids(args.life_user)
    admin = account_ids(args.admin_user)
    from .record import RecordLocked

    try:
        recorder = Recorder(args.root, args.socket, life, admin, welfare=not args.no_welfare,
                            welfare_config=args.welfare_config, socket_mode=int(args.socket_mode, 8),
                            deposits_max=parse_size(args.deposits_max) if args.deposits_max else DEPOSITS_MAX_BYTES,
                            night_window=args.night_window, relay_uids=account_ids(args.relay_user))
    except (ValueError, OSError, RecordLocked) as error:     # a welfare.toml mistake is a ValueError
        print(f"The record's writer did not start: {error}", file=sys.stderr)
        return 1
    try:
        recorder.bind()
    except (ValueError, OSError) as error:
        recorder.stop()
        print(f"The record's writer did not start: {error}", file=sys.stderr)
        return 1
    def stopping(*_) -> None:
        recorder.interrupt()

    signal.signal(signal.SIGTERM, stopping)
    signal.signal(signal.SIGINT, stopping)
    shared = "shared with its readers' group" if shared_with_group(args.root) else "owner-only"
    print(f"[recorder] writing {args.root} ({shared}) for uid(s) {sorted(life)} (the life) and "
          f"{sorted(admin)} (the owner) on {args.socket}; welfare "
          f"{'watched here' if recorder.monitor is not None else 'NOT watched (--no-welfare)'}; "
          f"its night {recorder.night} by this process's clock", flush=True)
    try:
        recorder.serve_forever()
    finally:
        recorder.stop()
    return 0


def _status(args) -> int:
    """``status``: what the writer says about itself and the record, as JSON."""
    try:
        record = RemoteRecord(args.socket, provenance_of={})
    except RecorderRefused as error:
        print(f"refused: {error}")
        return 1
    except RECORDER_ERRORS as error:
        print(str(error))
        return 1
    with record:
        hello = record.hello
        print(json.dumps({"root": hello.get("root"), "you": {"uid": hello.get("uid"), "role": hello.get("role")},
                          "writer": hello.get("writer"), "allowed": hello.get("allowed"),
                          "welfare": hello.get("welfare"), "night": hello.get("night"),
                          "shared": hello.get("shared"),
                          # As the writer found it when it started (the rows since are not in it):
                          # "python -m brain.research --root ROOT verify" checks it now.
                          "chain when it started": hello.get("chain"),
                          "head": {"seq": record.seq - 1, "hash": record.prev, "day": record._day},
                          "open_sessions": sorted(record.open_sessions), "paused": record.paused},
                         indent=1))
    return 0


def _resume(args) -> int:
    """``resume``: lift the welfare pause through the writer, as the owner, with
    ``--reason``."""
    if not args.reason.strip():
        print("resume needs --reason: why the pause is lifted, in words")
        return 1
    try:
        with RemoteRecord(args.socket) as record:
            row = record.resume(args.reason, who=args.who)
    except RecorderRefused as error:
        print(f"refused: {error}")
        return 1
    except RECORDER_ERRORS as error:
        print(str(error))
        return 1
    if row is None:
        print("nothing to resume: research sessions are not paused")
        return 1
    print(f"resumed: research sessions may begin again (row {row['seq']})")
    return 0


def _trip(args) -> int:
    """``trip STEP``: a training trip's row through the writer, as the owner: ``out`` (with
    ``--why``; it pauses research), ``arrived``, ``home`` (with ``--why``; it lifts the trip's
    pause); ``--data`` adds what ./hbp trip says of it (JSON). Prints the row as JSON."""
    try:
        data = json.loads(args.data) if args.data else {}
    except ValueError as error:
        print(f"--data is not JSON: {error}")
        return 2
    if not isinstance(data, dict):
        print("--data is a JSON object")
        return 2
    data.update(host=args.host, **({"why": args.why} if args.why else {}))
    try:
        with RemoteRecord(args.socket) as record:
            row = record.trip(args.step, data, who=args.who)
    except RecorderRefused as error:
        print(f"refused: {error}")
        return 1
    except (ValueError, *RECORDER_ERRORS) as error:
        print(str(error))
        return 1
    print(json.dumps({"seq": row.get("seq"), "kind": row.get("kind"), "hash": row.get("hash"),
                      "paused": record.paused}))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line (the module docstring): ``serve`` (the default), ``status``,
    ``resume`` or ``trip``."""
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv.pop(0) if argv and argv[0] in ("serve", "status", "resume", "trip") else "serve"
    parser = argparse.ArgumentParser(prog=f"python -m brain.research.recorder {command}",
                                     description="The research record's writer process.")
    parser.add_argument("--socket", default=writer_socket() or DEFAULT_SOCKET,
                        help=f"the writer's Unix socket (default ${SOCKET_ENV}, else {DEFAULT_SOCKET})")
    if command == "serve":
        parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the record's folder")
        parser.add_argument("--life-user", action="append", default=[], metavar="ACCOUNT",
                            help="the account that may write (the life's: hbp-life); repeatable")
        parser.add_argument("--admin-user", action="append", default=[], metavar="ACCOUNT",
                            help="the account that may also lift the welfare pause (the owner's)")
        parser.add_argument("--relay-user", action="append", default=[], metavar="ACCOUNT",
                            help="the code relay's account: it writes code_writer rows and nothing else "
                                 "(world/code_relay.py)")
        parser.add_argument("--welfare-config", type=Path, default=None,
                            help="the welfare rules (default <root>/welfare.toml, else the defaults)")
        parser.add_argument("--no-welfare", action="store_true",
                            help="attach no welfare rules (a life refuses such a writer)")
        parser.add_argument("--deposits-max", default=os.environ.get(DEPOSITS_ENV) or None,
                            help="the most forks' records on the research side may hold together (32G, "
                                 f"500M; default ${DEPOSITS_ENV}, else {DEPOSITS_MAX_BYTES >> 30}G): a "
                                 "deposit past it is refused")
        parser.add_argument("--socket-mode", default="666",
                            help="the socket's mode, octal (default 666: anyone may connect; the "
                                 "peer's account decides)")
        parser.add_argument("--night-window", default=os.environ.get(NIGHT_ENV) or NIGHT_WINDOW,
                            help="the entity's night on the house's wall clock (world/locale.json's "
                                 f"zone), HH:MM-HH:MM (default ${NIGHT_ENV}, else {NIGHT_WINDOW}): a "
                                 "night's report lifts the welfare pause only when it arrives inside "
                                 "it by this process's clock; give the life's --window")
        return _serve(parser.parse_args(argv))
    if command == "resume":
        parser.add_argument("--reason", required=True, help="why, in words (kept in the record)")
        parser.add_argument("--who", default="", help="who lifts it (a name)")
        return _resume(parser.parse_args(argv))
    if command == "trip":
        parser.add_argument("step", choices=sorted(TRIP_STEPS), help="the trip's step")
        parser.add_argument("--host", required=True, help="the rented machine (USER@HOST)")
        parser.add_argument("--why", default="", help="why, in words (out and home)")
        parser.add_argument("--data", default="", help="more of the row, as a JSON object")
        parser.add_argument("--who", default="", help="who (a name)")
        return _trip(parser.parse_args(argv))
    return _status(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
