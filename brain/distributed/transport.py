"""TLS with a pre-shared key, and the frames that travel over it.

**Encryption and mutual authentication** come from TLS 1.3 with an external pre-shared
key, entirely from the standard library (``SSLContext.set_psk_client_callback`` /
``set_psk_server_callback``, Python 3.13+). The PSK identity is the device id and the
key is that device's 32-byte secret. The coordinator's callback answers an unknown or
revoked identity with an empty key, and the handshake fails; a worker with the wrong
secret fails the binder check the same way. No certificates, no third-party packages —
which is what lets a phone with nothing but Python take part. TLS 1.3's PSK mode with
(EC)DHE gives forward secrecy as well. If this Python's ``ssl`` has no PSK support,
``require_psk`` raises; there is no unencrypted fallback anywhere in this package.

What the identity does not hide: it is sent in the clear in the ClientHello, so someone
on the network can see *which* enrolled device is connecting, though nothing it says.

**Frames**::

    4-byte big-endian header length | header (UTF-8 JSON) | body (header["size"] bytes)

The header always carries ``type``, ``id``, ``size`` and ``sha256`` (of the body, or of
the empty string). Sizes are checked *before* anything is read into memory — a header
over ``MAX_HEADER`` or a body over the connection's ``max_body`` ends the connection —
and the body's sha256 is checked after, so a corrupted or tampered body is never handed
to a caller.
"""

from __future__ import annotations

import hashlib
import json
import select
import socket
import ssl
import struct
import threading
import time
from typing import Callable, Optional, Tuple

MAX_HEADER = 64 * 1024
DEFAULT_MAX_BODY = 512 * 1024 * 1024
_LENGTH = struct.Struct(">I")
_EMPTY_SHA = hashlib.sha256(b"").hexdigest()


class ProtocolError(Exception):
    """The peer sent something that is not a valid frame. The connection is closed."""


class FrameTooLarge(ProtocolError):
    """A header longer than ``MAX_HEADER``, or a body larger than the connection allows."""


class ChecksumMismatch(ProtocolError):
    """A body whose sha256 is not the one its header carries: corrupted or tampered."""


class PSKUnavailable(RuntimeError):
    """This Python's ``ssl`` module cannot do TLS with a pre-shared key."""


def require_psk() -> None:
    """Raise ``PSKUnavailable`` unless this Python's ``ssl`` supports TLS-PSK. Called
    before any context is built, so nothing in this package can fall back to plaintext."""
    if not getattr(ssl, "HAS_PSK", False) or not hasattr(ssl.SSLContext,
                                                       "set_psk_client_callback"):
        raise PSKUnavailable(
            "this Python's ssl module has no TLS pre-shared-key support "
            "(ssl.HAS_PSK is false; it needs Python 3.13+ built against OpenSSL). "
            "The worker will not run without encryption — there is no plaintext mode.")


def _base(purpose: int) -> ssl.SSLContext:
    require_psk()
    context = ssl.SSLContext(purpose)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.maximum_version = ssl.TLSVersion.TLSv1_3
    if purpose == ssl.PROTOCOL_TLS_CLIENT:
        # There are no certificates in PSK mode: the key itself authenticates the
        # server, since a server without it cannot complete the handshake.
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE
    return context


def client_context(identity: str, key: bytes) -> ssl.SSLContext:
    """A TLS 1.3 client context that offers ``identity`` (the device id) with ``key`` (its
    secret) as the pre-shared key."""
    if not key:
        raise ValueError("an empty key is not a key")
    context = _base(ssl.PROTOCOL_TLS_CLIENT)
    context.set_psk_client_callback(lambda hint: (identity, key))
    return context


def server_context(lookup: Callable[[str], Optional[bytes]],
                   seen: Optional[dict] = None) -> ssl.SSLContext:
    """A server context whose key comes from ``lookup(identity)``.

    One context per connection: ``seen["identity"]`` records who the handshake was with,
    since the SSL socket itself does not say.
    """
    context = _base(ssl.PROTOCOL_TLS_SERVER)

    def callback(identity):
        if seen is not None:
            seen["identity"] = identity
        try:
            key = lookup(identity) if identity else None
        except Exception:
            key = None
        return key or b""       # empty: refuse the handshake

    context.set_psk_server_callback(callback)
    return context


# ------------------------------------------------------------------------ frames
def _read_exact(sock, size: int, progress: Optional[Callable[[], None]] = None) -> bytes:
    buffer = bytearray(size)
    view = memoryview(buffer)
    got = 0
    while got < size:
        count = sock.recv_into(view[got:], min(size - got, 1 << 20))
        if count == 0:
            raise ConnectionError("connection closed")
        got += count
        if progress is not None:
            progress()
    return bytes(buffer)


def encode_frame(header: dict, body: bytes = b"", *, sha256: Optional[str] = None) -> bytes:
    """A frame as bytes. ``sha256`` overrides the computed digest (tests forge with it)."""
    body = bytes(body or b"")
    header = dict(header)
    header.setdefault("id", "")
    header["size"] = len(body)
    header["sha256"] = sha256 if sha256 is not None else hashlib.sha256(body).hexdigest()
    raw = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    if len(raw) > MAX_HEADER:
        raise FrameTooLarge(f"header of {len(raw)} bytes exceeds {MAX_HEADER}")
    return _LENGTH.pack(len(raw)) + raw + body


def send_frame(sock, header: dict, body: bytes = b"", *,
               max_body: int = DEFAULT_MAX_BODY) -> None:
    """Send one frame on ``sock``; ``FrameTooLarge`` before anything is sent when the body
    is over ``max_body``."""
    if len(body or b"") > max_body:
        raise FrameTooLarge(f"body of {len(body)} bytes exceeds {max_body}")
    sock.sendall(encode_frame(header, body))


def recv_frame(sock, *, max_body: int = DEFAULT_MAX_BODY, timing: Optional[dict] = None,
               progress: Optional[Callable[[], None]] = None) -> Tuple[dict, bytes]:
    """Read one frame from ``sock``: ``(header, body)``. The header's length and the
    body's declared size are checked against the limits before either is read, and the
    body against its sha256 after. ``timing`` (when given) receives the body's bytes and
    arrival seconds, and ``progress`` is called after each chunk read. Raises
    ``ProtocolError`` (or a subclass) on a malformed frame and ``ConnectionError`` when
    the peer closes mid-frame."""
    (length,) = _LENGTH.unpack(_read_exact(sock, _LENGTH.size))
    if length == 0 or length > MAX_HEADER:
        raise FrameTooLarge(f"header of {length} bytes (limit {MAX_HEADER})")
    try:
        header = json.loads(_read_exact(sock, length).decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise ProtocolError(f"header is not JSON: {error}") from None
    if not isinstance(header, dict) or not isinstance(header.get("type"), str):
        raise ProtocolError("header has no type")
    size = header.get("size", 0)
    digest = header.get("sha256", _EMPTY_SHA)
    if not isinstance(size, int) or isinstance(size, bool) or size < 0:
        raise ProtocolError(f"bad body size {size!r}")
    if size > max_body:
        raise FrameTooLarge(f"body of {size} bytes exceeds {max_body}")
    if not isinstance(digest, str):
        raise ProtocolError("bad sha256")
    started = time.perf_counter()
    body = _read_exact(sock, size, progress) if size else b""
    if timing is not None:
        # How long the body took to arrive: the coordinator's measure of link speed.
        timing["bytes"] = size
        timing["seconds"] = time.perf_counter() - started
    if hashlib.sha256(body).hexdigest() != digest:
        raise ChecksumMismatch(f"{header.get('type')} {header.get('id')!r}: body sha256 "
                               f"does not match its header")
    return header, body


class Connection:
    """A framed TLS connection, safe to use from several threads (also a plain one: the agents' link's Unix
    socket to its relay, ``brain/console/link.py``, which holds the TLS).

    OpenSSL's ``SSL`` object is not thread-safe, and CPython releases the GIL inside
    ``SSL_read``/``SSL_write``: one thread blocked reading while another writes or
    closes the same socket can crash the process (it did, here, about once in a hundred
    runs). So the socket is non-blocking after the handshake, every SSL call is made
    holding ``_io`` and never blocks while holding it, and waiting for the network
    happens in ``select`` with the lock released. ``_send_lock`` keeps one frame's
    bytes together on the wire.
    """

    _CHUNK = 256 * 1024
    _POLL = 0.25            # how often a waiting thread notices a close

    def __init__(self, sock: socket.socket, *, peer: str = "",
                 max_body: int = DEFAULT_MAX_BODY, send_timeout: float = 120.0):
        self.sock = sock
        self.peer = peer
        self.max_body = max_body
        self.send_timeout = send_timeout
        self._io = threading.Lock()
        self._send_lock = threading.Lock()
        self._closed = threading.Event()
        self._recv_timeout: Optional[float] = None
        self.timing: dict = {}
        self.last_progress = time.monotonic()
        sock.setblocking(False)

    @property
    def closed(self) -> bool:
        """Whether ``close`` has been called (by this side or after an error)."""
        return self._closed.is_set()

    # ---------------------------------------------------------------- raw I/O
    def _wait(self, want_write: bool, deadline: Optional[float]) -> None:
        """Wait (without holding ``_io``) until the socket may be readable or writable, for
        at most ``_POLL`` seconds so a close is noticed. ``TimeoutError`` once ``deadline``
        has passed; ``ConnectionError`` when the connection is or becomes closed."""
        if self.closed:
            raise ConnectionError("connection closed")
        remaining = self._POLL if deadline is None else deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("timed out")
        try:
            if want_write:
                select.select([], [self.sock], [], min(remaining, self._POLL))
            else:
                select.select([self.sock], [], [], min(remaining, self._POLL))
        except (OSError, ValueError):
            raise ConnectionError("connection closed") from None

    def recv_into(self, view, nbytes: int) -> int:
        """Like ``socket.recv_into``; ``_recv_timeout`` is the longest silence allowed."""
        timeout = self._recv_timeout
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._io:
                if self.closed:
                    raise ConnectionError("connection closed")
                try:
                    return self.sock.recv_into(view, nbytes)
                except (ssl.SSLWantReadError, BlockingIOError):     # BlockingIOError: a plain socket's
                    want_write = False
                except ssl.SSLWantWriteError:
                    want_write = True
                except ssl.SSLZeroReturnError:
                    return 0
            self._wait(want_write, deadline)

    def sendall(self, data: bytes) -> None:
        """Like ``socket.sendall`` on the non-blocking socket: each SSL write is made
        holding ``_io`` and the waits between them are not. ``send_timeout`` bounds the
        time without progress, not the whole send, so a large body on a slow link is fine;
        past it, ``TimeoutError``."""
        view = memoryview(data)
        offset = 0
        deadline = time.monotonic() + self.send_timeout
        while offset < len(view):
            with self._io:
                if self.closed:
                    raise ConnectionError("connection closed")
                try:
                    offset += self.sock.send(view[offset:offset + self._CHUNK])
                    deadline = time.monotonic() + self.send_timeout
                    continue
                except ssl.SSLWantWriteError:
                    want_write = True
                except ssl.SSLWantReadError:
                    want_write = False
                except BlockingIOError:
                    want_write = True
            self._wait(want_write, deadline)

    # ----------------------------------------------------------------- frames
    def send(self, type_: str, id_: str = "", body: bytes = b"", **fields) -> None:
        """Send one frame with header ``type``, ``id`` and ``fields``. Frames from
        different threads never interleave. A failed send closes the connection (the peer
        would see half a frame) and re-raises."""
        header = {"type": type_, "id": id_, **fields}
        with self._send_lock:
            if self.closed:
                raise ConnectionError("connection closed")
            try:
                send_frame(self, header, body, max_body=self.max_body)
            except (OSError, ValueError):
                self.close()
                raise

    def recv(self, timeout: Optional[float] = None) -> Tuple[dict, bytes]:
        """The next frame. ``timeout`` bounds silence, not the whole frame, so a large
        body arriving slowly is fine. A timeout, like any error, closes the connection:
        a frame half-read cannot be resumed."""
        self._recv_timeout = timeout
        try:
            return recv_frame(self, max_body=self.max_body, timing=self.timing,
                              progress=self._progress)
        except BaseException:
            self.close()
            raise

    def _progress(self) -> None:
        self.last_progress = time.monotonic()

    def close(self) -> None:
        """Close the connection once: later calls do nothing. Threads waiting in ``recv``
        or ``sendall`` get ``ConnectionError`` within ``_POLL`` seconds."""
        if self._closed.is_set():
            return
        self._closed.set()
        # The lock is only ever held for one non-blocking call, so this is quick; a
        # thread waiting in select notices the close within _POLL seconds.
        with self._io:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except (OSError, ValueError):
                pass
            try:
                self.sock.close()
            except (OSError, ValueError):
                pass


#: What to do when a device's join code is not the life's it reaches (its handshake refused): a new life, or one
#: restored from a backup, keeps its own devices' keys, and a host still holding the old code is refused for
#: ever (docs/local-test-report.md, issue 26). Said by the device (``NotPaired``), the life (``UnknownDevice``)
#: and ./hbp check.
REPAIR = ("pair it again: on the main machine, ./hbp pair hosts where its feature and teacher hosts run beside "
          "the life (one machine), else ./hbp pair NAME there and ./hbp setup gpu --join CODE on that machine; "
          "then ./hbp up (docs/setup.md, \"A new life\")")


class NotPaired(ssl.SSLError):
    """The life refused this device's handshake: its join code is not one the life there knows (it was paired
    with another life, or revoked). Its words say what to do (``REPAIR``)."""

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else super().__str__()


class UnknownDevice(ssl.SSLError):
    """A device whose identity the life does not know (or revoked) was refused at its handshake: ``identity``."""

    def __init__(self, identity: str, *args):
        super().__init__(*args)
        self.identity = identity

    def __str__(self) -> str:
        return str(self.args[0]) if self.args else super().__str__()


def refused_handshake(error: BaseException) -> bool:
    """Whether a TLS error is the other side refusing the pre-shared key (an alert handshake failure)."""
    words = f"{getattr(error, 'reason', '') or ''} {error}".upper()
    return "HANDSHAKE_FAILURE" in words or "HANDSHAKE FAILURE" in words


def connect(address: Tuple[str, int], identity: str, key: bytes, *,
            timeout: float = 10.0, max_body: int = DEFAULT_MAX_BODY) -> Connection:
    """Connect out to the coordinator and complete the PSK handshake. ``NotPaired`` (an ``ssl.SSLError``) where
    the coordinator refuses this device's key, saying how to pair it again."""
    context = client_context(identity, key)
    raw = socket.create_connection(address, timeout=timeout)
    try:
        sock = context.wrap_socket(raw, server_hostname=None)
    except ssl.SSLError as error:
        raw.close()
        if refused_handshake(error):
            raise NotPaired(f"{error}: the life at {address[0]}:{address[1]} does not know this device's join code "
                            f"(device {identity}: paired with another life, a new one or one restored from a "
                            f"backup, or revoked): {REPAIR}") from error
        raise
    except BaseException:
        raw.close()
        raise
    return Connection(sock, peer=f"{address[0]}:{address[1]}", max_body=max_body)


def _known(lookup: Callable[[str], Optional[bytes]], identity: str) -> bool:
    """Whether ``lookup`` gives ``identity`` a key (a lookup that fails gives none)."""
    try:
        return bool(lookup(identity))
    except Exception:
        return False


def accept(raw: socket.socket, lookup: Callable[[str], Optional[bytes]], *,
           timeout: float = 10.0, max_body: int = DEFAULT_MAX_BODY
           ) -> Tuple[Connection, str]:
    """Server side of the handshake on an accepted socket: (connection, identity)."""
    seen: dict = {}
    context = server_context(lookup, seen)
    raw.settimeout(timeout)
    try:
        sock = context.wrap_socket(raw, server_side=True)
    except ssl.SSLError as error:
        raw.close()
        identity = seen.get("identity")
        if identity and not _known(lookup, identity):
            # A device this life does not know: paired with another life (a new one, a restored one), or revoked.
            raise UnknownDevice(str(identity), f"device {identity} is not paired with this life: {REPAIR}") from error
        raise
    except BaseException:
        raw.close()
        raise
    identity = seen.get("identity")
    if not identity or not lookup(identity):
        # Unreachable through the callback (it refused), but never trust a path that
        # ends with an unnamed peer.
        sock.close()
        raise ssl.SSLError("handshake completed without a known identity")
    try:
        peer = "%s:%s" % sock.getpeername()[:2]
    except OSError:
        peer = ""
    return Connection(sock, peer=peer, max_body=max_body), identity
