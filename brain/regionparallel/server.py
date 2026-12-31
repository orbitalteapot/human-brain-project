"""The coordinator's port for region hosts.

One TCP port (``DEFAULT_REGION_PORT``, 47476), and nothing reaches it but the device
layer's TLS 1.3 handshake under an enrolled, unrevoked device's pre-shared key
(``brain/distributed/transport.py`` — the same contexts, framing and checks the task
coordinator uses; there is no plaintext mode). After the handshake the host must say
``region_hello`` as that same device, with this protocol's version, within ten
seconds, or the connection is closed. A device revoked while connected is dropped
within a second, which a training run feels as the loss of that sense.

``session(name)`` is how a training run finds the host it placed a sense on;
``status()`` is the hosts as rows the body schema reads (``Body.update``): what each
device measured about itself — cores, memory, GPUs and its measured throughput — so
placement works from measurements, never from names.
"""

from __future__ import annotations

import socket
import ssl
import threading
import time
from typing import Callable, Dict, List, Optional

from ..distributed.transport import DEFAULT_MAX_BODY, ProtocolError, UnknownDevice, accept, require_psk
from .handles import PROTOCOL, HostSession

DEFAULT_REGION_PORT = 47476


class RegionServer:
    """The coordinator's region port (the module docstring): accepts region hosts,
    keeps one session per device, and drops a revoked one. ``silence`` is how long a
    host may say nothing before its session counts as lost; ``hello_timeout`` bounds
    the handshake and the ``region_hello``, and ``max_handshakes`` how many are in
    progress at once (a connection past it is closed at once, as the task coordinator
    sheds them). One thread accepts and one per new connection does the handshake;
    ``_cond`` guards ``sessions`` and wakes those waiting for a host."""

    def __init__(self, registry, *, host: str = "0.0.0.0", port: int = DEFAULT_REGION_PORT,
                 silence: float = 30.0, hello_timeout: float = 10.0,
                 max_body: int = DEFAULT_MAX_BODY, max_handshakes: int = 64,
                 log: Callable[[str], None] = print):
        require_psk()
        self.registry = registry
        self.host = host
        self.port = port
        self.silence = silence
        self.hello_timeout = hello_timeout
        self.max_body = max_body
        self.log = log
        self.sessions: Dict[str, HostSession] = {}
        self.refused = 0
        self._not_paired: set = set()           # devices refused as not this life's: said once each
        self._cond = threading.Condition()
        self._handshakes = threading.BoundedSemaphore(max_handshakes)
        self._stop = threading.Event()
        self._server: Optional[socket.socket] = None
        self._threads: List[threading.Thread] = []

    @property
    def address(self):
        """The ``(host, port)`` it listens on: the bound port once started."""
        return self._server.getsockname()[:2] if self._server else (self.host, self.port)

    def start(self) -> "RegionServer":
        """Bind the port and start accepting; returns itself. ``OSError`` when the port
        is taken."""
        self._server = socket.create_server((self.host, self.port), reuse_port=False)
        self._server.settimeout(0.5)
        self.port = self._server.getsockname()[1]
        thread = threading.Thread(target=self._accept_loop, name="region-accept", daemon=True)
        thread.start()
        self._threads.append(thread)
        return self

    def stop(self) -> None:
        """Stop accepting and close every session (each host is told the coordinator
        is stopping)."""
        self._stop.set()
        if self._server is not None:
            try:
                self._server.close()
            except OSError:
                pass
        with self._cond:
            sessions = list(self.sessions.values())
            self._cond.notify_all()
        for session in sessions:
            session.close("coordinator stopping")
        for thread in self._threads:
            thread.join(timeout=2)

    def __enter__(self):
        return self.start()

    def __exit__(self, *_):
        self.stop()

    # ----------------------------------------------------------------- accepting
    def _accept_loop(self) -> None:
        """The accept thread: hand each connection to a handshake thread (closing it at once
        when ``max_handshakes`` are already in progress), and between accepts (every half
        second at least) drop sessions whose device was revoked."""
        while not self._stop.is_set():
            self._drop_revoked()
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
                             name="region-handshake").start()

    def _handle(self, raw: socket.socket) -> None:
        """A connection's handshake thread: TLS-PSK as an enrolled, unrevoked device,
        then a ``region_hello`` from that same device in this protocol's version, within
        ``hello_timeout``; anything else is closed (and counted in ``refused``). A new
        session replaces the device's old one, whose connection is closed. Its handshake
        slot is given back however it ends."""
        try:
            try:
                connection, identity = accept(raw, self.registry.key_for,
                                              timeout=self.hello_timeout, max_body=self.max_body)
            except (OSError, ssl.SSLError) as error:
                with self._cond:
                    self.refused += 1
                    first = isinstance(error, UnknownDevice) and error.identity not in self._not_paired
                    if first:
                        self._not_paired.add(error.identity)
                if first:                       # a host paired with another life: say how to pair it again
                    self.log(f"!! A host was refused at its handshake: {error}")
                return
            try:
                header, _ = connection.recv(timeout=self.hello_timeout)
            except (OSError, ProtocolError, ValueError):
                connection.close()
                return
            device = self.registry.get(identity)
            if (header.get("type") != "region_hello" or header.get("device") != identity
                    or device is None or device.revoked or header.get("version") != PROTOCOL):
                connection.close()
                with self._cond:
                    self.refused += 1
                return
            session = HostSession(connection, device, header, silence=self.silence, log=self.log)
        finally:
            self._handshakes.release()
        with self._cond:
            old = self.sessions.get(device.name)
            self.sessions[device.name] = session
            self._cond.notify_all()
        if old is not None and old is not session:
            old.connection.close()

    def _drop_revoked(self) -> None:
        with self._cond:
            sessions = list(self.sessions.values())
        for session in sessions:
            if session.lost is None and self.registry.is_revoked(session.device.id):
                session.lost = "revoked by its owner"
                session.close("revoked")

    # -------------------------------------------------------------------- lookup
    def session(self, name: str, timeout: Optional[float] = None,
                newer_than: Optional[HostSession] = None) -> Optional[HostSession]:
        """The live session of device ``name`` (by its enrolled name or id), waiting
        up to ``timeout`` seconds (None: until it comes)."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while not self._stop.is_set():
                for key, session in self.sessions.items():
                    if (key == name or session.device.id == name) and session.lost is None \
                            and session is not newer_than:
                        return session
                remaining = None if deadline is None else deadline - time.monotonic()
                if remaining is not None and remaining <= 0:
                    return None
                self._cond.wait(0.5 if remaining is None else min(0.5, remaining))
        return None

    def wait_for(self, count: int, timeout: float) -> int:
        """Wait until ``count`` hosts are connected (or ``timeout``); how many are."""
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                live = sum(1 for s in self.sessions.values() if s.lost is None)
                remaining = deadline - time.monotonic()
                if live >= count or remaining <= 0 or self._stop.is_set():
                    return live
                self._cond.wait(min(0.5, remaining))

    def status(self) -> List[dict]:
        """Connected region hosts as body-schema rows."""
        rows = []
        with self._cond:
            sessions = list(self.sessions.values())
        for session in sessions:
            rows.append({
                "name": session.name,
                "connected": session.lost is None,
                "available": session.lost is None,
                "capabilities": session.capabilities,
                # Running a region host is the owner lending this device's GPU to
                # training; its own limits for bulk work do not apply here.
                "limits": {"gpu": True, "max_cpu": 1.0},
                "kinds": [],
                "current": [],
                "revoked": self.registry.is_revoked(session.device.id),
            })
        return rows
