"""How a worker finds the coordinator: an authenticated UDP beacon.

The coordinator broadcasts a small datagram every few seconds (port 47474 by default)::

    {"v": 1, "host": "", "port": 47475, "ts": 1734950000.0, "nonce": "<16 hex>",
     "mac": "<HMAC-SHA256 over the rest, under the beacon key>"}

An empty ``host`` means "the address this datagram came from", which is what keeps a
worker following a coordinator whose DHCP lease changed. A worker accepts a beacon only
if its MAC verifies under the beacon key from its join code (or the newer one the
coordinator gave it when a revocation rotated the key), it is no more than
``MAX_AGE`` seconds old (or from the future), and its nonce has not been seen before.
Anything else is dropped without an answer: a listener never sends.

The beacon is only a hint. A forged one that somehow passed would point a worker at a
host that cannot complete the PSK handshake, and the worker would go back to listening.
Broadcast is often blocked on Wi-Fi, which is what ``--coordinator host:port`` is for.

The coordinator only *announces*. It never probes, scans or connects to anything; a
worker connects out to it.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import socket
import threading
import time
from collections import OrderedDict
from typing import Iterable, Optional, Sequence, Tuple

from . import DEFAULT_BEACON_PORT

MAX_AGE = 30.0
MAX_PACKET = 1024
_SEEN_LIMIT = 4096


def _mac(key: bytes, fields: dict) -> str:
    message = json.dumps(fields, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hmac.new(key, message, hashlib.sha256).hexdigest()


def make_beacon(key: bytes, port: int, host: str = "", *, now: Optional[float] = None,
                nonce: Optional[str] = None) -> bytes:
    """One beacon datagram announcing the coordinator's TCP ``port`` (and ``host``,
    empty for "the address this came from"), stamped with the time and a fresh nonce and
    signed under ``key``. ``now`` and ``nonce`` are for tests."""
    fields = {
        "v": 1,
        "host": host,
        "port": int(port),
        "ts": float(time.time() if now is None else now),
        "nonce": nonce or secrets.token_hex(8),
    }
    fields["mac"] = _mac(key, fields)
    return json.dumps(fields, separators=(",", ":"), sort_keys=True).encode("utf-8")


class BeaconVerifier:
    """Checks beacons and remembers nonces. Returns the address, or None and why."""

    def __init__(self, key: bytes, max_age: float = MAX_AGE):
        if not key:
            raise ValueError("a beacon key is required")
        self.key = key
        self.max_age = max_age
        self._seen: "OrderedDict[str, float]" = OrderedDict()
        self.rejected = {"malformed": 0, "unauthenticated": 0, "stale": 0, "replayed": 0}

    def check(self, packet: bytes, sender: str, *, now: Optional[float] = None
              ) -> Optional[Tuple[str, int]]:
        """The coordinator's ``(host, port)`` if ``packet`` is a beacon to believe,
        else None with the reason counted in ``rejected``. ``sender`` is the address
        the datagram came from, used when the beacon names no host. The MAC is checked
        before the age and the nonce, so an unauthenticated packet cannot fill the
        nonce memory."""
        now = time.time() if now is None else now
        if len(packet) > MAX_PACKET:
            self.rejected["malformed"] += 1
            return None
        try:
            fields = json.loads(packet.decode("utf-8"))
            mac = fields.pop("mac")
            port = fields["port"]
            ts = float(fields["ts"])
            nonce = fields["nonce"]
            host = fields.get("host", "")
            if (fields.get("v") != 1 or not isinstance(port, int) or not 0 < port < 65536
                    or not isinstance(nonce, str) or not isinstance(host, str)
                    or not isinstance(mac, str)):
                raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError, UnicodeDecodeError):
            self.rejected["malformed"] += 1
            return None
        if not hmac.compare_digest(mac, _mac(self.key, fields)):
            self.rejected["unauthenticated"] += 1
            return None
        if not abs(now - ts) <= self.max_age:      # written so NaN counts as stale
            self.rejected["stale"] += 1
            return None
        self._forget(now)
        if nonce in self._seen:
            self.rejected["replayed"] += 1
            return None
        self._seen[nonce] = ts
        if len(self._seen) > _SEEN_LIMIT:
            self._seen.popitem(last=False)
        return (host or sender, port)

    def _forget(self, now: float) -> None:
        # A nonce older than MAX_AGE would be rejected as stale anyway.
        while self._seen:
            nonce, ts = next(iter(self._seen.items()))
            if now - ts <= 2 * self.max_age:
                break
            self._seen.popitem(last=False)


class BeaconListener:
    """Listens for the coordinator's beacon on a UDP port. Sends nothing."""

    def __init__(self, key: bytes, port: int = DEFAULT_BEACON_PORT, bind: str = ""):
        self.verifier = BeaconVerifier(key)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if hasattr(socket, "SO_REUSEPORT"):
            try:
                self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
            except OSError:
                pass
        self.sock.bind((bind, port))
        self.port = self.sock.getsockname()[1]

    def wait(self, timeout: float) -> Optional[Tuple[str, int]]:
        """Listen until a beacon verifies or ``timeout`` seconds pass; the coordinator's
        ``(host, port)``, or None. Packets that fail ``check`` are dropped silently, and
        a socket error ends the wait early with None."""
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            self.sock.settimeout(remaining)
            try:
                packet, (sender, _) = self.sock.recvfrom(MAX_PACKET + 1)
            except (socket.timeout, TimeoutError):
                return None
            except OSError:
                return None
            found = self.verifier.check(packet, sender)
            if found is not None:
                return found

    def close(self) -> None:
        """Close the socket; closing twice is harmless."""
        try:
            self.sock.close()
        except OSError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class BeaconBroadcaster:
    """Sends the beacon every ``interval`` seconds to ``targets`` until stopped.

    ``targets`` defaults to the limited broadcast address on ``port``; tests send to
    127.0.0.1 instead. These are the only datagrams the coordinator sends.
    """

    def __init__(self, key: bytes, tcp_port: int, *, port: int = DEFAULT_BEACON_PORT,
                 interval: float = 5.0, host: str = "",
                 targets: Optional[Sequence[Tuple[str, int]]] = None):
        self.key = key
        self.tcp_port = tcp_port
        self.interval = interval
        self.host = host
        self.targets = list(targets) if targets else [("255.255.255.255", port)]
        self.sent = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

    def send_once(self) -> None:
        """Send one fresh beacon to every target. A target with no route right now is
        skipped until the next round."""
        packet = make_beacon(self.key, self.tcp_port, self.host)
        for target in self.targets:
            try:
                self.sock.sendto(packet, target)
                self.sent += 1
            except OSError:
                pass  # no route on this interface right now; try again next time

    def start(self) -> "BeaconBroadcaster":
        """Start the daemon thread that sends a beacon every ``interval`` seconds;
        returns itself."""
        def loop():
            while not self._stop.is_set():
                self.send_once()
                self._stop.wait(self.interval)

        self._thread = threading.Thread(target=loop, name="beacon", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop sending (waiting up to 2 s for the thread) and close the socket."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        try:
            self.sock.close()
        except OSError:
            pass


def targets_from(text: Optional[str], port: int) -> Optional[Iterable[Tuple[str, int]]]:
    """``--beacon-to a,b`` as targets on the beacon port (e.g. subnet broadcasts)."""
    if not text:
        return None
    return [(part.strip(), port) for part in text.split(",") if part.strip()]
