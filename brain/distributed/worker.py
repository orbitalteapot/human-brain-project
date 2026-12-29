"""The process that runs on each enrolled device.

    python -m brain.distributed worker --join CODE [--coordinator host:port] [limits]

It finds the coordinator (``--coordinator``, else the authenticated beacon, else the
address in the join code), connects *out* over TLS-PSK, and says ``hello`` with what the
device has and what its owner allows. Then it runs the tasks it is sent, at most
``max_tasks`` at a time, each in a fresh work folder that is deleted afterwards whether
the task succeeded or not. It heartbeats; it stops a task the coordinator cancels; it
declines, with the reason, any task outside its owner's limits — including every task
that arrives while it is outside its hours or, if charging-only, unplugged — and when
the connection drops it reconnects with exponential backoff and jitter.

A worker never accepts connections and never runs anything that is not a registered
task kind (``tasks.py``).

**Aux brains.** ``aux`` lists the small models its owner runs on the device under
llama.cpp or Ollama (``--aux NAME=llamacpp:http://127.0.0.1:PORT``; ``auxbrain.py``). Each
is checked to be on this device's loopback address when the worker starts — anything
else stops it from starting — and their names become the only names a ``complete``
task may ask for. The ``hello`` advertises them (name, backend, the model the server
says it serves, and whether it answered), and heartbeats carry what the last request
to each found.
"""

from __future__ import annotations

import dataclasses
import random
import re
import shutil
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence, Tuple, Union

from . import DEFAULT_BEACON_PORT, PROTOCOL_VERSION
from . import tasks as task_registry
from .auxbrain import AuxBrains
from .capabilities import battery as read_battery, probe
from .devices import JoinCode, parse_address
from .discovery import BeaconListener
from .limits import Limits
from .transport import DEFAULT_MAX_BODY, Connection, ProtocolError, connect, require_psk

_TASK_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,80}$")


class Worker:
    """One device's worker (the module docstring has the whole story). ``join`` is its
    join code; ``limits`` what its owner allows; ``workdir`` where task folders are
    made; ``coordinator`` an address that skips discovery. ``heartbeat`` is the seconds
    between heartbeats; ``power`` reads the battery (``capabilities.battery`` unless a
    test gives another), at most every ``power_interval`` seconds; ``backoff`` is the
    shortest and longest wait before reconnecting. ``kinds``, ``models`` and ``aux``
    replace the task registry, the model cache and the aux brains (tests use them).
    Raises ``PSKUnavailable`` when this Python cannot do TLS-PSK, and ``ValueError`` for
    an aux brain that is not on this device."""

    def __init__(
        self,
        join: Union[JoinCode, str],
        *,
        limits: Optional[Limits] = None,
        workdir: Optional[Union[str, Path]] = None,
        coordinator: Optional[Union[str, Tuple[str, int]]] = None,
        beacon_port: int = DEFAULT_BEACON_PORT,
        discover_timeout: float = 12.0,
        heartbeat: float = 2.0,
        power: Optional[Callable[[], dict]] = None,
        power_interval: float = 30.0,
        gpu_probe: bool = True,
        kinds: Optional[Dict[str, task_registry.TaskKind]] = None,
        max_body: int = DEFAULT_MAX_BODY,
        backoff: Tuple[float, float] = (1.0, 30.0),
        log: Optional[Callable[[str], None]] = None,
        models: Optional[object] = None,
        aux: Optional[Sequence[object]] = None,
        aux_options: Optional[dict] = None,
    ):
        require_psk()
        self.join = JoinCode.decode(join) if isinstance(join, str) else join
        # The owner's aux brains, checked (loopback only) before anything else happens:
        # a bad one stops the worker here.
        self.aux = aux if isinstance(aux, AuxBrains) else AuxBrains(
            aux or (), **(aux_options or {}))
        self.limits = dataclasses.replace(limits or Limits(),
                                          aux=self.aux.names()).resolved()
        self.workdir = Path(workdir or Path.home() / ".brain" / "work").expanduser()
        (self.workdir / "tasks").mkdir(parents=True, exist_ok=True)
        if isinstance(coordinator, str):
            coordinator = parse_address(coordinator)
        self.coordinator = coordinator
        self.beacon_port = beacon_port
        self.discover_timeout = discover_timeout
        self.heartbeat = heartbeat
        self._power_source = power or read_battery
        self.power_interval = power_interval
        self._power_cache: Tuple[float, dict] = (float("-inf"), {})
        self.gpu_probe = gpu_probe
        self.kinds = kinds if kinds is not None else task_registry.KINDS
        self.max_body = max_body
        self.backoff = backoff
        self.log = log or (lambda message: None)
        # Models this worker hosts, loaded on first use and kept for the life of the
        # process — across reconnects, since a reload costs minutes.
        if models is None:
            from .models import ModelHost

            models = ModelHost()
        self.models = models

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._listener: Optional[BeaconListener] = None
        self._lock = threading.Lock()
        self.running: Dict[str, threading.Event] = {}
        self.connection: Optional[Connection] = None
        self.capabilities: dict = {}
        self.connected = threading.Event()
        self.revoked = False
        self.sessions = 0
        self.completed = 0
        self.declined = 0
        self.last_reason: Optional[str] = None
        self.last_error: Optional[str] = None

    # ----------------------------------------------------------- availability
    def power(self) -> dict:
        """The battery state, read again at most every ``power_interval`` seconds
        (Termux's command can take seconds). A reader that fails gives "unknown"."""
        stamp, value = self._power_cache
        now = time.monotonic()
        if now - stamp >= self.power_interval:
            try:
                value = dict(self._power_source() or {})
            except Exception:
                value = {"present": None, "charging": None}
            self._power_cache = (now, value)
        return value

    def unavailable(self) -> Optional[str]:
        """Why this worker is not taking work right now, or None."""
        return self.limits.available(self.power())

    def runnable_kinds(self, capabilities: dict) -> Dict[str, dict]:
        """The registered kinds this device can actually run, with their needs."""
        out = {}
        for name, kind in self.kinds.items():
            if self.limits.admits(kind.needs, capabilities) is None:
                out[name] = {"deterministic": kind.deterministic, "needs": kind.needs}
        return out

    # ----------------------------------------------------------------- running
    def start(self) -> "Worker":
        """Run ``run`` on a daemon thread; returns itself."""
        self._thread = threading.Thread(target=self.run, name="worker", daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float = 5.0) -> None:
        """Stop for good: close the connection, cancel the running tasks, and wait up to
        ``timeout`` seconds for the run thread (unless called from it). Unlike
        ``crash``, the tasks are told to stop."""
        self._stop.set()
        connection = self.connection
        if connection is not None:
            connection.close()
        with self._lock:
            events = list(self.running.values())
        for event in events:
            event.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout)
        if self._listener is not None:
            self._listener.close()

    def crash(self) -> None:
        """Drop the connection and stop at once, sending nothing — what the coordinator
        sees when the device loses power or the process is killed."""
        self._stop.set()
        connection = self.connection
        if connection is not None:
            connection.close()

    def run(self) -> None:
        """Find the coordinator, connect, and serve tasks until stopped; reconnect after
        a lost connection, with exponential backoff and jitter (the count of failures
        resets after a session that lasted more than 30 s). Returns when ``stop`` is
        called or the coordinator says this device is revoked. A task still running when
        the connection is lost is cancelled: the coordinator has already given it to
        another device."""
        failures = 0
        while not self._stop.is_set():
            address = self._find()
            if address is None:
                continue
            started = time.monotonic()
            try:
                connection = connect(address, self.join.device_id, self.join.secret,
                                     timeout=10.0, max_body=self.max_body)
            except OSError as error:   # ssl.SSLError is an OSError
                self.last_error = f"connect {address[0]}:{address[1]}: {error}"
                self.log(self.last_error)
                failures += 1
                self._wait_backoff(failures)
                continue
            try:
                self._session(connection)
            except Exception as error:
                self.last_error = f"{type(error).__name__}: {error}"
                self.log(f"connection lost: {self.last_error}")
            finally:
                connection.close()
                self.connected.clear()
                self.connection = None
                with self._lock:
                    events = list(self.running.values())
                for event in events:
                    event.set()    # the coordinator re-leases them elsewhere
            if self.revoked:
                self.log("this device was revoked by the coordinator's owner; stopping")
                break
            failures = 0 if time.monotonic() - started > 30 else failures + 1
            self._wait_backoff(failures)

    def _wait_backoff(self, failures: int) -> None:
        low, high = self.backoff
        delay = min(high, low * (2 ** max(0, failures - 1)))
        self._stop.wait(delay * random.uniform(0.5, 1.5))

    def _find(self) -> Optional[Tuple[str, int]]:
        """The coordinator's address: ``--coordinator`` when given, else a verified
        beacon heard within ``discover_timeout`` seconds, else the address in the join
        code. None (after a pause) when the join code's address does not parse either,
        so ``run`` tries again."""
        if self.coordinator is not None:
            return self.coordinator
        try:
            if self._listener is None:
                self._listener = BeaconListener(self.join.beacon_key, self.beacon_port)
            found = self._listener.wait(self.discover_timeout)
        except OSError as error:
            self.log(f"cannot listen for the beacon: {error}")
            found = None
        if found is not None:
            return found
        try:
            return parse_address(self.join.address)
        except ValueError:
            self._stop.wait(1.0)
            return None

    # ----------------------------------------------------------------- session
    def _session(self, connection: Connection) -> None:
        """One connection's life: say ``hello`` (capabilities, limits, the kinds this
        device can run, and whether it is available), start the heartbeat thread, then
        handle frames until the connection closes or the coordinator says ``bye``. The
        coordinator heartbeats too: silence for five heartbeat intervals (at least 5 s)
        raises ``TimeoutError``, which ends the session."""
        self.connection = connection
        self.capabilities = probe(self.workdir, gpu=self.gpu_probe, power=self.power)
        if len(self.aux):
            self.capabilities["aux"] = self.aux.probe()
        reason = self.unavailable()
        connection.send(
            "hello", self.join.device_id, device=self.join.device_id,
            version=PROTOCOL_VERSION, capabilities=self.capabilities,
            limits=self.limits.to_json(), kinds=self.runnable_kinds(self.capabilities),
            available=reason is None, reason=reason,
        )
        self.sessions += 1
        self.connected.set()
        self.log(f"connected to {connection.peer}")
        beat = threading.Thread(target=self._heartbeats, args=(connection,),
                                name="worker-heartbeat", daemon=True)
        beat.start()
        while not self._stop.is_set() and not connection.closed:
            # The coordinator sends its own heartbeat every few seconds, so this long a
            # silence means it or the link is gone.
            header, body = connection.recv(timeout=max(self.heartbeat * 5, 5.0))
            kind = header.get("type")
            if kind == "task":
                self._accept_task(connection, header, body)
            elif kind == "cancel":
                event = self.running.get(str(header.get("id")))
                if event is not None:
                    event.set()
            elif kind == "beacon_key":
                self._adopt_beacon_key(header.get("key"))
            elif kind == "bye":
                self.last_reason = str(header.get("reason") or "")
                if header.get("reason") == "revoked":
                    self.revoked = True
                    self._stop.set()
                return
            # heartbeats need no answer: receiving them is the point

    def _adopt_beacon_key(self, key) -> None:
        """Believe beacons signed with ``key`` (hex, from the coordinator over this
        authenticated session) from now on: the key is rotated when a device is revoked.
        The listener is made again with it the next time the coordinator is looked for.
        Anything that is not a 32-byte key is ignored."""
        try:
            raw = bytes.fromhex(str(key))
        except ValueError:
            return
        if len(raw) != len(self.join.beacon_key) or raw == self.join.beacon_key:
            return
        self.join = dataclasses.replace(self.join, beacon_key=raw)
        listener, self._listener = self._listener, None
        if listener is not None:
            listener.close()
        self.log("the coordinator gave this device a new beacon key")

    def _heartbeats(self, connection: Connection) -> None:
        """The heartbeat thread: every ``heartbeat`` seconds, tell the coordinator which
        tasks are running, whether this device is available (and why not), its battery,
        and what each aux brain last said. Ends when the connection does."""
        while not self._stop.is_set() and not connection.closed:
            reason = self.unavailable()
            if reason != self.last_reason:
                self.last_reason = reason
                if reason:
                    self.log(f"not taking tasks: {reason}")
            with self._lock:
                running = sorted(self.running)
            extra = {}
            if len(self.aux):
                # What the last request to each aux brain found (healthy or not).
                extra["aux"] = self.aux.describe()
                self.capabilities["aux"] = extra["aux"]
            released = getattr(self.models, "release_idle", lambda: [])()
            if released:
                self.log(f"let go of {', '.join(released)}: no task asked for it lately")
            try:
                connection.send("heartbeat", running=running,
                                available=reason is None, reason=reason,
                                battery=self.power(), **extra)
            except (OSError, ValueError):
                return
            self._stop.wait(self.heartbeat)

    def _accept_task(self, connection: Connection, header: dict, body: bytes) -> None:
        """Take a task or decline it with the reason: unavailable now, busy
        (``max_tasks`` running), a duplicate id, or needs that its owner's limits do not
        allow. The checks and the slot are taken under one lock, so two tasks cannot
        both take the last slot. An accepted task runs on its own thread."""
        task_id = str(header.get("id", ""))
        if not _TASK_ID.match(task_id):
            connection.send("result", "", ok=False, error="bad task id", permanent=True)
            return
        refusal = self.unavailable()
        with self._lock:
            if refusal is None and len(self.running) >= self.limits.max_tasks:
                refusal = f"busy: {len(self.running)} of {self.limits.max_tasks} running"
            if refusal is None and task_id in self.running:
                refusal = "already running this task"
            if refusal is None:
                kind = self.kinds.get(header.get("kind"))
                if kind is not None:
                    # Its own reading of what the task needs (which model, a GPU) over
                    # whatever the coordinator says it needs: never fewer checks.
                    refusal = self.limits.admits(
                        {**(header.get("needs") or {}), **kind.needs_of(header.get("params"))},
                        self.capabilities)
            if refusal is not None:
                self.declined += 1
                connection.send("result", task_id, ok=False, declined=True, error=refusal)
                return
            cancel = threading.Event()
            self.running[task_id] = cancel
        threading.Thread(
            target=self._run_task,
            args=(connection, task_id, header.get("kind"), header.get("params"), body,
                  cancel),
            name=f"task-{task_id}", daemon=True,
        ).start()

    def _run_task(self, connection: Connection, task_id: str, kind, params, body: bytes,
                  cancel: threading.Event) -> None:
        """A task's thread: run the handler in a fresh work folder (deleted
        afterwards whatever happened) and send the ``result``. A cancelled task, a
        ``TaskError`` (permanent or not) and any other exception each become a failed
        result; a result too large for one frame is a failure, not a dropped
        connection. If the connection is gone, nothing is sent: the coordinator has
        already re-leased the task."""
        task_registry.CANCEL.set(cancel)
        task_registry.CORES.set(int(self.capabilities.get("cpu_cores") or 1))
        task_registry.MODELS.set(self.models)
        task_registry.AUX.set(self.aux)
        workdir = Path(tempfile.mkdtemp(prefix="task-", dir=self.workdir / "tasks"))
        started = time.monotonic()
        reply: dict
        out = b""
        try:
            meta, out = task_registry.run(kind, params, body, workdir, self.limits,
                                          registry=self.kinds)
            if len(out) > connection.max_body:
                raise task_registry.TaskError(
                    f"result of {len(out):,} bytes exceeds the frame limit")
            reply = {"ok": True, "meta": meta}
        except task_registry.Cancelled:
            out = b""
            reply = {"ok": False, "cancelled": True, "error": "cancelled"}
        except task_registry.TaskError as error:
            out = b""
            reply = {"ok": False, "error": str(error), "permanent": error.permanent}
        except Exception as error:     # a bug in a handler is a failure, not a crash
            out = b""
            reply = {"ok": False, "error": f"{type(error).__name__}: {error}"[:1000]}
        finally:
            shutil.rmtree(workdir, ignore_errors=True)
            with self._lock:
                self.running.pop(task_id, None)
        reply["seconds"] = round(time.monotonic() - started, 4)
        if reply.get("ok"):
            self.completed += 1
        if cancel.is_set() and not reply.get("ok"):
            reply.update(cancelled=True)
        try:
            connection.send("result", task_id, body=out, **reply)
        except ProtocolError as error:       # e.g. meta too large for a header
            try:
                connection.send("result", task_id, ok=False, error=str(error)[:500])
            except (OSError, ValueError, ProtocolError):
                pass
        except (OSError, ValueError):
            pass   # connection gone: the coordinator has re-leased the task
