"""The coordinator: accepts enrolled workers, leases them tasks, and keeps the books.

    coordinator = Coordinator(Registry()).start()
    future = coordinator.submit("vocab_count", params, body)
    result = future.result()          # TaskResult: meta, body, sha256, device, verified

**Who connects.** Workers connect out to it; it listens on one TCP port and broadcasts
its beacon, and that is all it sends unprompted. Every connection must complete the
TLS-PSK handshake under an enrolled, unrevoked device's secret, then say ``hello`` as
that same device. ``revoke`` (here or from the CLI in another process — the registry
file is re-read when it changes) refuses new handshakes at once and drops a live
connection within one scheduler tick. It also rotates the beacon key: the beacon is
signed with the new one from the next tick, and every remaining connected device is sent
it (``beacon_key``) over its own session; each device that connects is sent the current
one, so a device that was off when the key changed has it from its next connection.

**Leases.** A task is leased to one worker that can run it — its kinds, capabilities and
owner's limits, its availability right now, and a free slot. The lease lives as long as
the worker heartbeats. When a worker vanishes (connection lost, or silent for
``lease_timeout``) its tasks go back in the queue and are offered to *other* devices
first; a task that has failed or vanished ``max_attempts`` times is failed for good, so
one poisoned input cannot crash every device in turn. Errors a handler marks permanent
(bad parameters, a path outside the shared folder) fail at once: any device would
refuse them the same way.

**Stragglers.** Once a kind has ``min_samples`` completed durations, a task running
longer than twice their 90th percentile is leased to a second device as well. The first
good result wins and the other lease is cancelled.

**Checks.** Every frame's body is checked against its sha256 on arrival (``transport``).
For deterministic kinds a sample (``verify_fraction``) is run again on a second device
and the two digests compared; a disagreement is recorded against both devices, shown in
``status()``, and reported on the result (``verified = False``). When no second capable
device is connected the result is returned unverified (``verified = None``) rather than
held hostage.

**Placement.** ``needs={"device": NAME}`` restricts a task to one enrolled device (by
name or id) — how ``remote:<device>:<model>`` pins a teacher to the card it was put
on. ``capable(kind, params, needs)`` names the connected devices that could take a task
right now, so a caller that must not wait (a training step) can tell "slow" from
"nobody is there". ``capacity(kind, params, needs)`` counts the task slots those
devices offer the kind, so a caller with many items (a corpus script) hands out only
as many as can start, and ``withdraw(task_id)`` takes back one no device has started.

**Model hosts are kept for their models.** A model task (``teacher_targets``,
``generate``: any kind that needs ``hosting``; and ``complete``, an aux brain the self
is waiting to hear from) is waited on — a training step stands
still for its targets — while every other kind is bulk work that can go anywhere. So a
device that can host models is *reserved* while

1. it is running a model task, or
2. it was leased one, or returned one, less than ``model_reserve`` seconds ago
   (default 300: longer than the gap between a run's text steps, so a teacher in use
   stays reserved for the whole run), or
3. a model task it could run is waiting.

A reserved device is leased model tasks only; other kinds go to other devices, or wait.
An idle host — no model task for ``model_reserve`` seconds — takes bulk work like any
device. And when a model task arrives for a host whose every slot is taken by bulk
work, one bulk task there is cancelled and queued again (``preempt`` in the events;
it is not counted as a failure) and the model task gets the slot as soon as the worker
confirms it stopped. Model tasks are also considered before any other kind.

**Aux brains.** ``aux_brains()`` lists the small models connected devices serve for
``complete`` (each device's owner declared them; ``auxbrain.py``): device, name, backend,
model, its parameter count where the server reports one, and health — what
``brain.remote`` offers the self as consultants.

**Status.** ``status()`` is a row per enrolled device: connection, capabilities,
limits, current tasks, throughput, link speed, failures, disagreements, revocation. The
coordinator also writes it to ``status.json`` beside the registry so ``python -m
brain.distributed status`` can show it from another terminal.
"""

from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import itertools
import json
import os
import random
import secrets
import socket
import ssl
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from . import DEFAULT_BEACON_PORT, DEFAULT_PORT, PROTOCOL_VERSION
from . import tasks as task_registry
from .devices import Device, Registry
from .discovery import BeaconBroadcaster
from .limits import Limits
from .transport import (
    DEFAULT_MAX_BODY, MAX_HEADER, REPAIR, Connection, ProtocolError, UnknownDevice, accept, require_psk,
)


def _waited_on(needs: dict) -> bool:
    """A model task: a hosted model, or an aux brain — something a caller waits for."""
    return bool(needs.get("hosting") or needs.get("aux"))


class RemoteTaskError(Exception):
    """A task that failed for good: on a permanent error, or after ``max_attempts``
    failures and vanishings. ``errors`` holds every ``(device, error)`` on the way."""

    def __init__(self, task_id: str, kind: str, errors: Sequence[Tuple[str, str]]):
        self.task_id = task_id
        self.kind = kind
        self.errors = list(errors)
        detail = "; ".join(f"{device}: {error}" for device, error in self.errors[-3:])
        super().__init__(f"{kind} {task_id} failed: {detail or 'no worker could run it'}")


@dataclass
class TaskResult:
    """A task's good result: its meta and body (with the body's sha256), the device that
    made it, how long it ran there, the leases it took, and for a cross-checked task
    whether a second device agreed (``verified``), which one, and the disagreement if
    they did not."""

    id: str
    kind: str
    meta: dict
    body: bytes
    sha256: str
    device: str                       # the device's name
    seconds: float
    attempts: int
    verified: Optional[bool] = None   # True agreed, False disagreed, None not checked
    checked_by: Optional[str] = None
    disagreement: Optional[dict] = None


@dataclass
class _Job:
    """A submitted task and everything the scheduler knows about it: its leases (device
    id to start time), the failures so far, the devices to avoid or that declined it and
    when, whether it was duplicated as a straggler, and for a cross-check the first
    result while the second device runs."""

    id: str
    kind: str
    params: dict
    body: bytes
    needs: dict
    deterministic: bool
    future: concurrent.futures.Future
    created: float
    verify: bool
    leases: Dict[str, float] = field(default_factory=dict)          # device id -> start
    failures: List[Tuple[str, str]] = field(default_factory=list)
    tried: Set[str] = field(default_factory=set)                    # failed there
    avoid: Dict[str, float] = field(default_factory=dict)           # vanished / declined
    declined: Dict[str, float] = field(default_factory=dict)
    attempts: int = 0
    speculated: bool = False
    model: bool = False                                             # needs a hosted model
    first: Optional[TaskResult] = None                              # awaiting a check
    first_device: Optional[str] = None
    done: bool = False

    @property
    def wanted(self) -> int:
        """How many leases the job wants now: two while a straggler is duplicated, one
        to run it or to check its first result, none once done."""
        if self.done:
            return 0
        if self.first is not None:
            return 1                     # one lease on a second device, to compare
        return 2 if self.speculated else 1


class _Session:
    """One connected worker as the coordinator sees it: its device and connection,
    what its ``hello`` and heartbeats said (capabilities, limits, kinds,
    availability, battery), the tasks it runs, and when it was last heard from and
    last leased a task."""

    def __init__(self, device: Device, connection: Connection, hello: dict):
        self.device = device
        self.connection = connection
        self.capabilities: dict = dict(hello.get("capabilities") or {})
        self.limits = Limits.from_json(hello.get("limits") or {})
        self.kinds: Dict[str, dict] = dict(hello.get("kinds") or {})
        self.available = bool(hello.get("available", True))
        self.reason: Optional[str] = hello.get("reason")
        self.battery = self.capabilities.get("battery")
        self.connected_at = time.time()
        self.last_seen = time.monotonic()
        self.last_assigned = 0.0
        self.running: Set[str] = set()
        #: Bulk tasks cancelled to make room for a model task: still in ``running``
        #: (the slot is the worker's until it says the task stopped), no longer leased.
        self.preempting: Set[str] = set()
        self.closing = False
        self.hosts_models = any(
            _waited_on((info or {}).get("needs") or {}) for info in self.kinds.values())


def _percentile(values: Sequence[float], q: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return float("inf")
    rank = q * (len(ordered) - 1)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


class Coordinator:
    """The coordinator (the module docstring has the rules). It listens on
    ``host:port`` and, unless ``beacon=False``, broadcasts the beacon.
    ``lease_timeout`` is the silence after which a worker is dropped and its tasks
    queued again; ``hello_timeout`` bounds the handshake and the ``hello``;
    ``max_handshakes`` bounds those in progress at once. ``heartbeat`` is how often it
    heartbeats each worker, and ``tick`` how often the scheduler runs when nothing
    wakes it. ``max_attempts``, ``verify_fraction``, ``straggler_factor``,
    ``min_samples`` and ``model_reserve`` are the numbers the module docstring names;
    ``seed`` fixes which tasks are cross-checked (tests).

    Threads: one accepts connections, one schedules, and one per worker reads its
    frames. Every shared table is guarded by ``_lock``; futures are resolved, and frames
    sent, after it is released.
    """

    def __init__(
        self,
        registry: Registry,
        *,
        host: str = "0.0.0.0",
        port: int = DEFAULT_PORT,
        beacon: bool = True,
        beacon_port: int = DEFAULT_BEACON_PORT,
        beacon_interval: float = 5.0,
        beacon_targets: Optional[Sequence[Tuple[str, int]]] = None,
        advertise_host: str = "",
        heartbeat: float = 2.0,
        lease_timeout: float = 10.0,
        hello_timeout: float = 10.0,
        max_attempts: int = 5,
        verify_fraction: float = 0.05,
        straggler_factor: float = 2.0,
        min_samples: int = 5,
        model_reserve: float = 300.0,
        max_body: int = DEFAULT_MAX_BODY,
        max_handshakes: int = 64,
        status_path: Optional[Path] = None,
        seed: Optional[int] = None,
        tick: float = 0.1,
    ):
        require_psk()
        self.registry = registry
        self.host = host
        self.port = port
        self.beacon_enabled = beacon
        self.beacon_port = beacon_port
        self.beacon_interval = beacon_interval
        self.beacon_targets = beacon_targets
        self.advertise_host = advertise_host
        self.heartbeat = heartbeat
        self.lease_timeout = lease_timeout
        self.hello_timeout = hello_timeout
        self.max_attempts = max_attempts
        self.verify_fraction = verify_fraction
        self.straggler_factor = straggler_factor
        self.min_samples = min_samples
        self.model_reserve = float(model_reserve)
        self.max_body = max_body
        self.status_path = (Path(status_path) if status_path is not None
                            else registry.path.with_name("status.json"))
        self.tick = tick
        self._rng = random.Random(seed)

        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._handshakes = threading.BoundedSemaphore(max_handshakes)
        self._threads: List[threading.Thread] = []
        self._server: Optional[socket.socket] = None
        self._beacon: Optional[BeaconBroadcaster] = None
        self.sessions: Dict[str, _Session] = {}
        self.jobs: Dict[str, _Job] = {}
        self.durations: Dict[str, List[float]] = {}
        self.stats: Dict[str, Dict[str, Any]] = {}
        self.disagreements: List[dict] = []
        self.refused = 0
        #: Devices refused at their handshake because this life does not know them (``transport.UnknownDevice``:
        #: paired with another life, a new or a restored one), by identity, with when last: what to do is said.
        self.not_paired: Dict[str, float] = {}
        self.errors: List[str] = []
        self._deferred: List[tuple] = []
        self._cancels: List[Tuple[str, List[str]]] = []      # sent after a scheduling pass
        #: When each device was last leased, or last returned, a model task.
        self._model_last: Dict[str, float] = {}
        #: The beacon key the beacon is signed with and the devices were last sent.
        self._beacon_key: Optional[bytes] = None
        #: The last few hundred scheduling events, for the owner and for debugging:
        #: (time, event, device, task, detail).
        self.events: "collections.deque" = collections.deque(maxlen=500)
        self._counter = itertools.count(1)

    # --------------------------------------------------------------- lifecycle
    @property
    def address(self) -> Tuple[str, int]:
        """The ``(host, port)`` it listens on: the bound port once started (port 0 picks
        a free one)."""
        if self._server is None:
            return (self.host, self.port)
        return self._server.getsockname()[:2]

    def start(self) -> "Coordinator":
        """Bind the port and start the accept and scheduler threads (and the beacon);
        returns itself. ``OSError`` when the port is taken."""
        self._server = socket.create_server((self.host, self.port), reuse_port=False)
        self._server.settimeout(0.5)
        self.port = self._server.getsockname()[1]
        for target, name in ((self._accept_loop, "coordinator-accept"),
                             (self._schedule_loop, "coordinator-schedule")):
            thread = threading.Thread(target=target, name=name, daemon=True)
            thread.start()
            self._threads.append(thread)
        self._beacon_key = self.registry.beacon_key
        if self.beacon_enabled:
            self._beacon = BeaconBroadcaster(
                self._beacon_key, self.port, port=self.beacon_port,
                interval=self.beacon_interval, host=self.advertise_host,
                targets=self.beacon_targets).start()
        return self

    def stop(self) -> None:
        """Stop for good: the beacon, the listening socket, and every connection; every
        unfinished task's future fails with ``RuntimeError``."""
        self._stop.set()
        self._wake.set()
        if self._beacon is not None:
            self._beacon.stop()
        if self._server is not None:
            try:
                self._server.close()
            except OSError:
                pass
        with self._lock:
            sessions = list(self.sessions.values())
            jobs = list(self.jobs.values())
        for session in sessions:
            session.connection.close()
        for job in jobs:
            if not job.future.done():
                job.future.set_exception(RuntimeError("coordinator stopped"))
        for thread in self._threads:
            thread.join(timeout=2)

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()

    # ------------------------------------------------------------------ submit
    def submit(self, kind: str, params: Optional[dict] = None, body: bytes = b"",
               needs: Optional[dict] = None, *, verify: Optional[bool] = None
               ) -> concurrent.futures.Future:
        """Queue a task. Unknown kinds are refused here, before anything is sent."""
        spec = task_registry.get(kind)       # raises Invalid for an unknown kind
        params = dict(params or {})
        if len(json.dumps(params)) > MAX_HEADER // 2:     # must travel in a frame header
            raise ValueError("params are too large for a frame header; ship data as body")
        body = bytes(body or b"")
        if len(body) > self.max_body:
            raise ValueError(f"body of {len(body):,} bytes exceeds {self.max_body:,}")
        job_needs = {**spec.needs_of(params), **(needs or {})}
        if params.get("path") is not None:
            job_needs["shared_folder"] = True
        if verify is None:
            verify = spec.deterministic and self._rng.random() < self.verify_fraction
        job = _Job(
            id=f"t{next(self._counter)}-{secrets.token_hex(4)}", kind=kind, params=params,
            body=body, needs=job_needs, deterministic=spec.deterministic,
            future=concurrent.futures.Future(), created=time.monotonic(),
            verify=bool(verify and spec.deterministic),
            model=_waited_on(job_needs),
        )
        job.future.task_id = job.id  # type: ignore[attr-defined]
        with self._lock:
            self.jobs[job.id] = job
        self._wake.set()
        return job.future

    def cancel(self, task_id: str) -> bool:
        """Cancel a task wherever it runs: the workers running it are told to stop and
        its future is cancelled. False when it is unknown or already finished."""
        with self._lock:
            job = self.jobs.get(task_id)
            if job is None or job.done:
                return False
            job.done = True
            leases = list(job.leases)
            for device_id in leases:
                self._release(device_id, task_id)
            self.jobs.pop(task_id, None)
        job.future.cancel()
        self._send_cancels(task_id, leases)
        return True

    def withdraw(self, task_id: str) -> bool:
        """Take back a task that no device is running, as if it had never been
        submitted: its future is cancelled and True is returned. False when a device is
        running it (or checking it), or it is finished — the caller then waits for it.
        """
        with self._lock:
            job = self.jobs.get(task_id)
            if job is None or job.done or job.leases or job.first is not None:
                return False
            job.done = True
            self.jobs.pop(task_id, None)
            self._event("withdrawn", "", task_id, "")
        job.future.cancel()
        return True

    def revoke(self, name_or_id: str) -> Device:
        """Revoke a device in the registry and drop its connection now (``bye`` with the
        reason first, so the worker stops instead of reconnecting)."""
        device = self.registry.revoke(name_or_id)
        self._drop_revoked()
        self._rotate_beacon()
        return device

    # ---------------------------------------------------------------- accepting
    def _accept_loop(self) -> None:
        """The accept thread: hand each new connection to its own thread for
        the handshake, and close it at once when ``max_handshakes`` are already
        in progress."""
        while not self._stop.is_set():
            try:
                raw, _ = self._server.accept()
            except (socket.timeout, TimeoutError):
                continue
            except OSError:
                if self._stop.is_set():
                    return
                time.sleep(0.1)
                continue
            if not self._handshakes.acquire(blocking=False):
                raw.close()              # too many half-open connections: shed load
                continue
            threading.Thread(target=self._handle, args=(raw,), daemon=True,
                             name="coordinator-session").start()

    def _handle(self, raw: socket.socket) -> None:
        """A connection's thread: complete the TLS-PSK handshake and the ``hello``
        within ``hello_timeout``, as an enrolled, unrevoked device that names itself the
        same in both and speaks this protocol version; anything else is closed without a
        word (a failed handshake is counted in ``refused``). A new connection from a
        device replaces its old one. Then this thread reads the worker's frames until
        the connection ends."""
        try:
            try:
                connection, identity = accept(raw, self.registry.key_for,
                                              timeout=self.hello_timeout,
                                              max_body=self.max_body)
            except (OSError, ssl.SSLError) as error:
                with self._lock:
                    self.refused += 1
                    if isinstance(error, UnknownDevice):
                        if error.identity not in self.not_paired:
                            self._event("not paired", error.identity, "", REPAIR)
                        self.not_paired[error.identity] = time.time()
                return
            try:
                header, _ = connection.recv(timeout=self.hello_timeout)
            except (OSError, ProtocolError, ValueError):
                connection.close()
                return
            device = self.registry.get(identity)
            if (header.get("type") != "hello" or header.get("device") != identity
                    or device is None or device.revoked
                    or header.get("version") != PROTOCOL_VERSION):
                connection.close()
                return
            try:
                session = _Session(device, connection, header)
            except (TypeError, ValueError, AttributeError) as error:
                with self._lock:
                    self._stats(device.id)["last_error"] = f"bad hello: {error}"[:300]
                connection.close()
                return
        finally:
            self._handshakes.release()
        with self._lock:
            self._event("hello", device.name, "", connection.peer)
            old = self.sessions.get(device.id)
            self.sessions[device.id] = session
            stats = self._stats(device.id)
            stats["connections"] += 1
            stats["address"] = connection.peer
        if old is not None:
            self._drop(old, "replaced by a new connection")
        self._send_beacon_key(session, self._beacon_key or self.registry.beacon_key)
        self._wake.set()
        self._read(session)

    def _stats(self, device_id: str) -> Dict[str, Any]:
        return self.stats.setdefault(device_id, {
            "done": 0, "failed": 0, "declined": 0, "vanished": 0, "disagreements": 0,
            "busy_seconds": 0.0, "bytes_in": 0, "bytes_out": 0, "connections": 0,
            "address": None, "link_bytes": 0, "link_seconds": 0.0, "last_error": None,
        })

    def _read(self, session: _Session) -> None:
        """Read a worker's heartbeats and results until the connection ends, then drop
        the session (its tasks go back in the queue). A worker silent for
        ``lease_timeout`` seconds is dropped here, as in ``_expire``."""
        connection = session.connection
        reason = "connection closed"
        try:
            while not self._stop.is_set() and not connection.closed:
                header, body = connection.recv(timeout=self.lease_timeout)
                session.last_seen = time.monotonic()
                kind = header.get("type")
                if kind == "heartbeat":
                    with self._lock:
                        was = session.available
                        session.available = bool(header.get("available", True))
                        session.reason = header.get("reason")
                        session.battery = header.get("battery", session.battery)
                        if isinstance(header.get("battery"), dict):
                            # What status() shows is what the device last measured.
                            session.capabilities["battery"] = header["battery"]
                        if isinstance(header.get("aux"), list):
                            session.capabilities["aux"] = header["aux"]
                    if session.available and not was:
                        self._wake.set()
                elif kind == "result":
                    timing = dict(connection.timing)
                    self._on_result(session, header, body, timing)
        except (socket.timeout, TimeoutError):
            reason = f"silent for {self.lease_timeout:.0f} s"
        except ProtocolError as error:
            reason = f"protocol error: {error}"
            with self._lock:
                self._stats(session.device.id)["last_error"] = reason
        except (OSError, ValueError) as error:
            reason = f"connection lost: {error}"
        finally:
            self._drop(session, reason)

    # ------------------------------------------------------------------ results
    def _on_result(self, session: _Session, header: dict, body: bytes,
                   timing: dict) -> None:
        """Handle one ``result`` frame. A good result finishes the task, or for a
        cross-checked task is kept while a second device runs it, or is compared with
        the first; a duplicate still running elsewhere is cancelled. A decline marks the
        device unavailable until its next heartbeat. A failure is recorded against the
        device and fails the task when it is permanent or ``max_attempts`` is reached; a
        failed check returns the first result as it is. A result for a task no longer
        leased to this device (cancelled, or won elsewhere) is ignored."""
        device_id = session.device.id
        task_id = str(header.get("id", ""))
        cancels: List[Tuple[str, List[str]]] = []
        with self._lock:
            self._event("result", session.device.name, task_id, ",".join(
                k for k in ("ok", "declined", "cancelled", "permanent") if header.get(k))
                + (f" {header.get('error')}"[:200] if header.get("error") else ""))
            stats = self._stats(device_id)
            job = self.jobs.get(task_id)
            session.preempting.discard(task_id)
            if job is None or task_id not in session.running:
                session.running.discard(task_id)
                return                   # late: cancelled, or another device won
            session.running.discard(task_id)
            if job.model:
                self._model_last[device_id] = time.monotonic()
            started = job.leases.pop(device_id, time.monotonic())
            seconds = time.monotonic() - started
            stats["busy_seconds"] += seconds
            if timing.get("bytes", 0) >= 64 * 1024 and timing.get("seconds", 0) > 0:
                stats["link_bytes"] += timing["bytes"]
                stats["link_seconds"] += timing["seconds"]
            if header.get("ok"):
                stats["done"] += 1
                stats["bytes_in"] += len(body)
                stats["bytes_out"] += len(job.body)
                self.durations.setdefault(job.kind, []).append(seconds)
                del self.durations[job.kind][:-1000]
                result = TaskResult(
                    id=job.id, kind=job.kind, meta=dict(header.get("meta") or {}),
                    body=body, sha256=hashlib.sha256(body).hexdigest(),
                    device=session.device.name, seconds=seconds, attempts=job.attempts)
                if job.first is not None:
                    # The second opinion on a deterministic task.
                    first = job.first
                    first.checked_by = session.device.name
                    first.verified = first.sha256 == result.sha256
                    if not first.verified:
                        self._disagree(job, first, result, job.first_device, device_id)
                    self._finish(job, first)
                elif job.verify:
                    # Keep the result and ask a second device. A duplicate already
                    # running elsewhere (a straggler re-run) is that second opinion.
                    job.first, job.first_device = result, device_id
                    job.speculated = False
                    if not job.leases and not self._could_check(job):
                        self._finish(job, result)
                else:
                    self._finish(job, result)
                    if job.leases:
                        cancels.append((job.id, list(job.leases)))
                        for other in job.leases:
                            self._release(other, job.id)
                        job.leases.clear()
            elif header.get("cancelled"):
                pass
            elif header.get("declined"):
                stats["declined"] += 1
                job.avoid[device_id] = job.declined[device_id] = time.monotonic()
                # Believe the refusal until the worker's next heartbeat says otherwise,
                # so a paused worker is not offered the same task every tick.
                session.available = False
                session.reason = str(header.get("error") or "declined")
            else:
                error = str(header.get("error") or "failed")[:1000]
                stats["failed"] += 1
                stats["last_error"] = error
                job.failures.append((session.device.name, error))
                job.tried.add(device_id)
                if job.first is not None:
                    # The checker failed, not the task: return the first result as is.
                    self._finish(job, job.first)
                elif header.get("permanent"):
                    self._fail(job)
                elif len(job.failures) >= self.max_attempts and not job.leases:
                    self._fail(job)
        self._flush()
        for task_id, devices in cancels:
            self._send_cancels(task_id, devices)
        self._wake.set()

    def _disagree(self, job: _Job, first: TaskResult, second: TaskResult,
                  first_device: Optional[str], second_device: str) -> None:
        record = {
            "task": job.id, "kind": job.kind, "time": time.time(),
            first.device: first.sha256, second.device: second.sha256,
        }
        first.disagreement = record
        self.disagreements.append(record)
        for device_id in (first_device, second_device):
            if device_id:
                self._stats(device_id)["disagreements"] += 1

    def _event(self, event: str, device: str = "", task: str = "", detail: str = "") -> None:
        self.events.append((round(time.time(), 3), event, device, task, detail))

    def _finish(self, job: _Job, result: TaskResult) -> None:
        """Mark done; the future is resolved by ``_flush`` once the lock is released, so
        a caller's done-callback never runs while the coordinator holds its lock."""
        self._event("done", result.device, job.id,
                    f"verified={result.verified} attempts={job.attempts}")
        job.done = True
        result.attempts = job.attempts
        self.jobs.pop(job.id, None)
        self._deferred.append((job.future, result, None))

    def _fail(self, job: _Job) -> None:
        self._event("failed", "", job.id, f"attempts={job.attempts}")
        job.done = True
        self.jobs.pop(job.id, None)
        self._deferred.append(
            (job.future, None, RemoteTaskError(job.id, job.kind, job.failures)))

    def _flush(self) -> None:
        """Resolve the futures ``_finish`` and ``_fail`` queued, outside the lock (see
        ``_finish``). A future the caller cancelled meanwhile is left as it is."""
        with self._lock:
            deferred, self._deferred = self._deferred, []
        for future, result, error in deferred:
            if future.done():
                continue
            try:
                if error is not None:
                    future.set_exception(error)
                else:
                    future.set_result(result)
            except concurrent.futures.InvalidStateError:
                pass       # cancelled by the caller in the meantime

    def _release(self, device_id: str, task_id: str) -> None:
        session = self.sessions.get(device_id)
        if session is not None:
            session.running.discard(task_id)

    def _send_cancels(self, task_id: str, devices: Sequence[str]) -> None:
        for device_id in devices:
            with self._lock:
                session = self.sessions.get(device_id)
            if session is not None:
                try:
                    session.connection.send("cancel", task_id)
                except (OSError, ValueError):
                    pass

    # ------------------------------------------------------------------ dropping
    def _drop(self, session: _Session, reason: str) -> None:
        """Close a session and forget it, and put its tasks back in the queue: each is
        avoided on this device for a while, counted as a vanishing, and failed for
        good after ``max_attempts``. A cross-check whose checker vanished returns the
        first result."""
        session.connection.close()
        with self._lock:
            self._event("drop", session.device.name, "", reason[:200])
            if self.sessions.get(session.device.id) is session:
                del self.sessions[session.device.id]
            stats = self._stats(session.device.id)
            now = time.monotonic()
            for task_id in list(session.running):
                job = self.jobs.get(task_id)
                if job is None or job.done:
                    continue
                if job.leases.pop(session.device.id, None) is not None:
                    stats["vanished"] += 1
                    job.avoid[session.device.id] = now
                    job.failures.append((session.device.name, f"vanished: {reason}"))
                    if job.first is not None and not job.leases:
                        self._finish(job, job.first)   # the checker vanished
                    elif len(job.failures) >= self.max_attempts and not job.leases:
                        self._fail(job)
            session.running.clear()
            session.preempting.clear()
        self._flush()
        self._wake.set()

    def _send_beacon_key(self, session: _Session, key: bytes) -> None:
        """Give one connected device the current beacon key, over its own session."""
        try:
            session.connection.send("beacon_key", key=key.hex())
        except (OSError, ValueError):
            pass                       # the connection is going; its next one gets it

    def _rotate_beacon(self) -> None:
        """When the registry's beacon key changed (a revocation rotates it, here or from
        the CLI in another process), sign the beacon with the new key and send it to
        every connected device that is not revoked."""
        key = self.registry.beacon_key
        if key == self._beacon_key:
            return
        self._beacon_key = key
        if self._beacon is not None:
            self._beacon.key = key
        with self._lock:
            sessions = [s for s in self.sessions.values()
                        if not self.registry.is_revoked(s.device.id)]
        for session in sessions:
            self._send_beacon_key(session, key)

    def _drop_revoked(self) -> None:
        with self._lock:
            revoked = [s for s in self.sessions.values()
                       if self.registry.is_revoked(s.device.id)]
        for session in revoked:
            try:
                session.connection.send("bye", reason="revoked")
            except (OSError, ValueError):
                pass
            self._drop(session, "revoked")

    # ---------------------------------------------------------------- scheduling
    def _schedule_loop(self) -> None:
        """The scheduler thread: every ``tick`` (or as soon as something wakes it) drop
        revoked and silent workers, take back cancelled tasks, mark stragglers, lease
        what can be leased, then send the cancels and tasks it decided on, outside the
        lock. It heartbeats every worker every ``heartbeat`` seconds and writes
        ``status.json`` every 2 s. An exception in one pass is recorded in ``errors``
        and the loop goes on."""
        last_beat = last_status = 0.0
        while not self._stop.is_set():
            self._wake.wait(self.tick)
            self._wake.clear()
            now = time.monotonic()
            try:
                self._drop_revoked()
                self._rotate_beacon()
                self._expire(now)
                self._prune_cancelled()
                self._stragglers(now)
                assigned = self._assign(now)
                self._flush()
                with self._lock:
                    cancels, self._cancels = self._cancels, []
                for task_id, devices in cancels:
                    self._send_cancels(task_id, devices)
                for session, job in assigned:
                    self._send_task(session, job)
                if now - last_beat >= self.heartbeat:
                    last_beat = now
                    self._beat()
                if now - last_status >= 2.0:
                    last_status = now
                    self.write_status()
            except Exception as error:   # the scheduler must outlive any one bug
                self.errors.append(f"{type(error).__name__}: {error}")
                del self.errors[:-100]

    def _expire(self, now: float) -> None:
        with self._lock:
            # A large result still arriving counts as alive: its sender cannot heartbeat
            # until the frame is through, but every chunk is progress.
            silent = [s for s in self.sessions.values()
                      if now - max(s.last_seen, s.connection.last_progress)
                      > self.lease_timeout]
        for session in silent:
            self._drop(session, f"silent for {self.lease_timeout:.0f} s")

    def _prune_cancelled(self) -> None:
        with self._lock:
            cancelled = [j for j in self.jobs.values() if j.future.cancelled()]
            for job in cancelled:
                job.done = True
                self.jobs.pop(job.id, None)
                for device_id in job.leases:
                    self._release(device_id, job.id)
            pending = [(j.id, list(j.leases)) for j in cancelled if j.leases]
        for task_id, devices in pending:
            self._send_cancels(task_id, devices)

    def _stragglers(self, now: float) -> None:
        with self._lock:
            for job in self.jobs.values():
                if job.done or job.speculated or job.first is not None or len(job.leases) != 1:
                    continue
                samples = self.durations.get(job.kind, [])
                if len(samples) < self.min_samples:
                    continue
                limit = self.straggler_factor * _percentile(samples, 0.9)
                started = next(iter(job.leases.values()))
                if now - started > limit:
                    job.speculated = True

    @staticmethod
    def _placed(session: _Session, needs: dict) -> bool:
        """Whether ``needs`` pins the task to a device other than this one."""
        wanted = needs.get("device")
        return not wanted or wanted in (session.device.name, session.device.id)

    def capable(self, kind: str, params: Optional[dict] = None,
                needs: Optional[dict] = None) -> List[str]:
        """Names of connected, available devices that could run this task now (busy or
        not): the kind is in their hello, their owner's limits admit its needs, and it
        is not pinned elsewhere."""
        try:
            spec = task_registry.get(kind)
        except task_registry.Invalid:
            return []
        wanted = {**spec.needs_of(dict(params or {})), **(needs or {})}
        with self._lock:
            return sorted(
                s.device.name for s in self.sessions.values()
                if not s.closing and s.available and kind in s.kinds
                and self._placed(s, wanted)
                and s.limits.admits(wanted, s.capabilities) is None)

    def aux_brains(self) -> List[dict]:
        """Every aux brain a connected device offers: ``device``, ``name``, ``backend``,
        ``model`` (as its server says), ``healthy`` and ``detail``. Only names the
        device's own limits declare, on a device that runs ``complete``."""
        out = []
        with self._lock:
            for session in self.sessions.values():
                if session.closing or "complete" not in session.kinds:
                    continue
                for entry in session.capabilities.get("aux") or []:
                    if not isinstance(entry, dict) or entry.get("name") not in \
                            session.limits.aux:
                        continue
                    out.append({"device": session.device.name,
                                **{key: entry.get(key) for key in
                                   ("name", "backend", "model", "healthy", "detail",
                                    "parameters")},
                                "available": session.available})
        return sorted(out, key=lambda e: (e["device"], str(e["name"])))

    def capacity(self, kind: str, params: Optional[dict] = None,
                 needs: Optional[dict] = None) -> int:
        """Task slots that connected, available devices offer this kind right now
        (busy or not): ``max_tasks`` of each capable device, not counting, for any kind
        but a model task, a device kept for model tasks."""
        try:
            spec = task_registry.get(kind)
        except task_registry.Invalid:
            return 0
        params = dict(params or {})
        wanted = {**spec.needs_of(params), **(needs or {})}
        if params.get("path") is not None:
            wanted["shared_folder"] = True
        model = _waited_on(wanted)
        now = time.monotonic()
        with self._lock:
            waiting = self._waiting_models()
            return sum(
                s.limits.max_tasks for s in self.sessions.values()
                if not s.closing and s.available and kind in s.kinds
                and self._placed(s, wanted)
                and s.limits.admits(wanted, s.capabilities) is None
                and (model or self._reservation(s, now, waiting) is None))

    # ------------------------------------------------------- model reservation
    def _fits(self, session: _Session, job: _Job) -> bool:
        """Whether this device could run this job at all (slots and timing aside)."""
        return (job.kind in session.kinds and self._placed(session, job.needs)
                and session.device.id != job.first_device
                and session.limits.admits(job.needs, session.capabilities) is None)

    def _waiting_models(self) -> List[_Job]:
        return [j for j in self.jobs.values()
                if j.model and not j.done and len(j.leases) < j.wanted]

    def _reservation(self, session: _Session, now: float,
                     waiting: Sequence[_Job]) -> Optional[str]:
        """Why this device is kept for model tasks right now, or None (the rule is in
        the module docstring)."""
        if not session.hosts_models:
            return None
        for task_id in session.running:
            job = self.jobs.get(task_id)
            if job is not None and job.model:
                return "serving a model task"
        last = self._model_last.get(session.device.id)
        if last is not None and now - last < self.model_reserve:
            return f"served a model task {now - last:.0f} s ago"
        for job in waiting:
            if self._fits(session, job):
                return "a model task is waiting for it"
        return None

    def _preempt_for(self, job: _Job, sessions: Sequence[_Session], now: float) -> None:
        """Make room for a waiting model task: cancel one bulk task on a full device
        that could serve it. Nothing is cancelled while room is already being made."""
        full = []
        for session in sessions:
            if (session.closing or not session.available or not self._fits(session, job)
                    or session.device.id in job.leases
                    or now - job.declined.get(session.device.id, float("-inf"))
                    < max(self.heartbeat, 1.0)):
                continue
            if session.preempting:
                return
            if len(session.running) < session.limits.max_tasks:
                continue          # a free slot it is not eligible for for another reason
            bulk = [t for t in session.running
                    if t in self.jobs and not self.jobs[t].model
                    and session.device.id in self.jobs[t].leases]
            if bulk:
                full.append((session, bulk))
        if not full:
            return
        session, bulk = min(full, key=lambda pair: (len(pair[0].running), pair[0].device.name))
        device_id = session.device.id
        # The most recently started: the least work thrown away.
        victim = self.jobs[max(bulk, key=lambda t: self.jobs[t].leases[device_id])]
        victim.leases.pop(device_id, None)
        session.preempting.add(victim.id)
        self._event("preempt", session.device.name, victim.id, f"for {job.kind} {job.id}")
        self._cancels.append((victim.id, [device_id]))

    def _eligible(self, session: _Session, job: _Job, now: float, strict: bool) -> bool:
        """Whether this device may be leased this job now: connected and available,
        with a free slot, the kind and the job's needs within its limits, not pinned
        elsewhere, not already running it, not the device whose result is being
        checked, and not having declined it in the last heartbeat. ``strict`` also
        excludes devices where it failed or vanished recently, so another device is
        tried first."""
        device_id = session.device.id
        if session.closing or not session.available:
            return False
        if not self._placed(session, job.needs):
            return False
        if len(session.running) >= session.limits.max_tasks:
            return False
        if job.kind not in session.kinds or device_id in job.leases:
            return False
        if device_id == job.first_device:
            return False
        # Where a task failed or vanished is avoided while any other device can take
        # it; with no other device it is tried again there, up to max_attempts.
        if strict and (device_id in job.tried or now - job.avoid.get(
                device_id, float("-inf")) < 2 * self.lease_timeout):
            return False
        if now - job.declined.get(device_id, float("-inf")) < max(self.heartbeat, 1.0):
            return False
        return session.limits.admits(job.needs, session.capabilities) is None

    def _could_check(self, job: _Job) -> bool:
        """Whether any connected device other than the first could run the check (a
        device kept for model tasks does not check bulk work)."""
        now = time.monotonic()
        waiting = None
        for session in self.sessions.values():
            if (session.device.id != job.first_device and job.kind in session.kinds
                    and self._placed(session, job.needs)
                    and session.limits.admits(job.needs, session.capabilities) is None):
                if job.model or not session.hosts_models:
                    return True
                waiting = self._waiting_models() if waiting is None else waiting
                if self._reservation(session, now, waiting) is None:
                    return True
        return False

    def _assign(self, now: float) -> List[Tuple[_Session, _Job]]:
        """One scheduling pass: lease each task that wants a lease to the eligible
        device with the fewest running tasks (then the one leased longest ago). Model
        tasks are placed first, and bulk tasks are kept off devices reserved for
        them; a model task no device can take makes room by preempting bulk work.
        Returns the ``(session, job)`` pairs whose frames the caller sends once the
        lock is released."""
        out = []
        with self._lock:
            sessions = list(self.sessions.values())
            if not sessions:
                return out
            reserved: Optional[Set[str]] = None
            # Model tasks first: a training step is waiting on them.
            for job in sorted(self.jobs.values(), key=lambda j: (not j.model, j.created)):
                if job.done or len(job.leases) >= job.wanted:
                    continue
                if job.first is not None and not self._could_check(job):
                    self._finish(job, job.first)
                    continue
                if not job.model and reserved is None:
                    # Every model task has been placed (or cannot be) by now.
                    waiting = self._waiting_models()
                    reserved = {s.device.id for s in sessions
                                if self._reservation(s, now, waiting) is not None}
                chosen = None
                for strict in (True, False):
                    if strict is False and job.leases:
                        break     # a duplicate goes only to a device not avoided
                    candidates = [s for s in sessions if self._eligible(s, job, now, strict)
                                  and (job.model or s.device.id not in reserved)]
                    if candidates:
                        chosen = min(candidates, key=lambda s: (
                            len(s.running), s.last_assigned, s.device.name))
                        break
                if chosen is None:
                    if job.model and not job.leases:
                        self._preempt_for(job, sessions, now)
                    continue
                chosen.running.add(job.id)
                chosen.last_assigned = now
                job.leases[chosen.device.id] = now
                job.attempts += 1
                if job.model:
                    self._model_last[chosen.device.id] = now
                self._event("lease", chosen.device.name, job.id,
                            "check" if job.first is not None else
                            ("speculative" if len(job.leases) > 1 else ""))
                out.append((chosen, job))
        return out

    def _send_task(self, session: _Session, job: _Job) -> None:
        try:
            session.connection.send("task", job.id, body=job.body, kind=job.kind,
                                    params=job.params, needs=job.needs)
        except (OSError, ValueError, ProtocolError) as error:
            self._drop(session, f"send failed: {error}")

    def _beat(self) -> None:
        with self._lock:
            sessions = list(self.sessions.values())
        for session in sessions:
            try:
                session.connection.send("heartbeat")
            except (OSError, ValueError):
                pass

    # -------------------------------------------------------------------- status
    def status(self) -> List[dict]:
        """A row per enrolled device: connection, availability, capabilities, limits,
        current tasks, counts, throughput, link speed, last error and why it is kept for
        model tasks (the module docstring's **Status**)."""
        rows = []
        now = time.monotonic()
        with self._lock:
            waiting = self._waiting_models()
            for device in self.registry.devices():
                session = self.sessions.get(device.id)
                stats = dict(self._stats(device.id))
                busy = stats["busy_seconds"]
                row = {
                    "name": device.name,
                    "id": device.id,
                    "revoked": device.revoked,
                    "connected": session is not None,
                    "address": stats["address"],
                    "available": session.available if session else None,
                    "reason": session.reason if session else None,
                    # A copy: a heartbeat replaces entries while a reader holds a row.
                    "capabilities": dict(session.capabilities) if session else None,
                    "limits": session.limits.to_json() if session else None,
                    "kinds": sorted(session.kinds) if session else [],
                    "current": sorted(
                        f"{self.jobs[t].kind}:{t}" for t in session.running
                        if t in self.jobs) if session else [],
                    "done": stats["done"],
                    "failed": stats["failed"],
                    "declined": stats["declined"],
                    "vanished": stats["vanished"],
                    "disagreements": stats["disagreements"],
                    "tasks_per_hour": round(stats["done"] / busy * 3600, 1) if busy else None,
                    "mb_per_second": (round(stats["bytes_out"] / busy / 1e6, 3)
                                      if busy else None),
                    "link_mbit": (round(stats["link_bytes"] * 8 / stats["link_seconds"] / 1e6,
                                        1) if stats["link_seconds"] else None),
                    "last_error": stats["last_error"],
                    "reserved": (self._reservation(session, now, waiting)
                                 if session else None),
                }
                rows.append(row)
        return rows

    def write_status(self) -> Optional[Path]:
        """Write ``status.json`` atomically (a temporary file renamed over it) for
        ``python -m brain.distributed status`` in another process; its path, or None
        when it could not be written."""
        with self._lock:
            data = {"time": time.time(), "address": "%s:%s" % self.address,
                    "queued": sum(1 for j in self.jobs.values() if not j.leases),
                    "running": sum(len(j.leases) for j in self.jobs.values()),
                    "refused_handshakes": self.refused,
                    "not_paired": {k: round(v, 3) for k, v in self.not_paired.items()},
                    "disagreements": list(self.disagreements[-20:]),
                    "events": list(self.events)[-50:],
                    "devices": self.status()}
        try:
            folder = self.status_path.parent
            folder.mkdir(parents=True, exist_ok=True)
            handle, temporary = tempfile.mkstemp(prefix=".status.", dir=folder)
            with os.fdopen(handle, "w", encoding="utf-8") as out:
                json.dump(data, out, indent=1, default=str)
            os.replace(temporary, self.status_path)
            return self.status_path
        except OSError:
            return None


def format_status(rows: Sequence[dict]) -> str:
    """The status table for a terminal."""
    def gib(value):
        return f"{value / (1 << 30):.0f}G" if value else "?"

    header = ("device", "state", "cores", "ram", "gpu", "ffmpeg", "battery", "current",
              "done", "fail", "tasks/h", "link", "note")
    lines = [header]
    for row in rows:
        caps = row.get("capabilities") or {}
        if row.get("revoked"):
            state = "revoked"
        elif not row.get("connected"):
            state = "offline"
        elif row.get("available"):
            state = "ready" if not row.get("current") else "busy"
        else:
            state = "paused"
        gpus = caps.get("gpus") or []
        gpu = ",".join(f"{g.get('name')}" for g in gpus) if gpus else ("-" if caps else "")
        power = caps.get("battery") or {}
        if not caps:
            battery = ""
        elif power.get("present") is False:
            battery = "mains"
        elif power.get("charging") is None:
            battery = "?"
        else:
            battery = f"{power.get('percent', '?')}%{'+' if power.get('charging') else ''}"
        note = row.get("reason") or row.get("last_error") or ""
        aux = [a for a in caps.get("aux") or [] if isinstance(a, dict)]
        if aux and row.get("connected"):
            health = {True: "ok", False: "down", None: "?"}
            note = "aux " + ",".join(f"{a.get('name')}({health.get(a.get('healthy'), '?')})"
                                     for a in aux) + " " + note
        if row.get("reserved") and row.get("connected"):
            note = f"kept for models ({row['reserved']}) " + note
        if row.get("disagreements"):
            note = f"{row['disagreements']} disagreement(s) " + note
        lines.append((
            row["name"], state, str(caps.get("cpu_cores", "")) if caps else "",
            gib((caps.get("memory") or {}).get("total")) if caps else "", gpu,
            ("yes" if caps.get("ffmpeg") else "no") if caps else "", battery,
            ",".join(row.get("current") or []) or "-", str(row.get("done", 0)),
            str(row.get("failed", 0)),
            "" if row.get("tasks_per_hour") is None else str(row["tasks_per_hour"]),
            "" if row.get("link_mbit") is None else f"{row['link_mbit']}Mb/s",
            note[:60],
        ))
    widths = [max(len(str(line[i])) for line in lines) for i in range(len(header))]
    return "\n".join("  ".join(str(cell).ljust(width) for cell, width in zip(line, widths))
                     .rstrip() for line in lines)
