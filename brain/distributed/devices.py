"""The registry of enrolled devices, and the join code that enrolls one.

A device takes part only because its owner ran ``pair`` for it. The registry is one JSON
file (``~/.brain/devices.json`` by default) holding, for each device, a random id, the
owner's name for it, its own random 32-byte secret, and whether it has been revoked;
plus the beacon key every enrolled worker uses to authenticate the coordinator's
beacon. The file is written atomically (a temporary file in the same folder, fsynced,
then renamed over the old one) with mode 0600, in a folder with mode 0700: the secrets
in it are the keys to someone's whole life on the wire.

A join code carries everything a worker needs and nothing else::

    brain1.<base64url( version | device id | secret | beacon key | address | check )>

compact enough to copy from one terminal to another, with a 4-byte checksum so a
truncated paste is caught as a typo instead of failing later as a refused handshake.
Anyone holding the code can act as that device until it is revoked, so treat it like a
password; ``revoke NAME`` makes a leaked one worthless. Revoking also rotates the beacon
key, which every code carries: a revoked or leaked code could otherwise still sign
beacons every worker believes, and point them all somewhere that is not the coordinator.
The devices that remain are given the new key by the coordinator over their own
authenticated sessions (a device that was off, when it next connects).
"""

from __future__ import annotations

import base64
import contextlib
import hashlib
import json
import os
import re
import secrets
import tempfile
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Tuple, Union

from . import DEFAULT_PORT

SECRET_BYTES = 32
ID_BYTES = 8
CODE_PREFIX = "brain1."
_CODE_VERSION = 1
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def default_path() -> Path:
    """Where the registry lives: ``BRAIN_DEVICES`` when set, else
    ``~/.brain/devices.json``."""
    override = os.environ.get("BRAIN_DEVICES")
    if override:
        return Path(override)
    return Path.home() / ".brain" / "devices.json"


@dataclass
class Device:
    """One enrolled device as the registry records it: its random id, the owner's name
    for it, its 32-byte secret (hex), when it was enrolled, and whether and when it
    was revoked."""

    id: str
    name: str
    secret: str                      # hex, 32 bytes
    created: float
    revoked: bool = False
    revoked_at: Optional[float] = None

    @property
    def key(self) -> bytes:
        """The secret as bytes: the TLS pre-shared key this device connects with."""
        return bytes.fromhex(self.secret)

    def public(self) -> dict:
        """Everything but the secret, for listings."""
        out = asdict(self)
        out.pop("secret")
        return out


@dataclass
class JoinCode:
    """What a worker needs to join, and nothing else: its device id and secret,
    the beacon key, and the coordinator's address as a first guess (the beacon
    corrects it)."""

    device_id: str
    secret: bytes
    beacon_key: bytes
    address: str                     # "host:port" of the coordinator, a first guess

    def encode(self) -> str:
        """The code as text: ``brain1.`` and the base64url of the version, id, secret,
        beacon key and address, with a 4-byte sha256 checksum at the end."""
        address = self.address.encode("utf-8")
        if len(address) > 255:
            raise ValueError("coordinator address too long for a join code")
        payload = (
            bytes([_CODE_VERSION])
            + bytes.fromhex(self.device_id)
            + self.secret
            + self.beacon_key
            + bytes([len(address)])
            + address
        )
        check = hashlib.sha256(payload).digest()[:4]
        text = base64.urlsafe_b64encode(payload + check).decode("ascii").rstrip("=")
        return CODE_PREFIX + text

    @classmethod
    def decode(cls, code: str) -> "JoinCode":
        """A ``JoinCode`` from text a person pasted (whitespace inside it is ignored).
        ``ValueError``, with a hint, when it is not one, was cut short or altered (the
        checksum), or is from a version this one cannot read."""
        code = "".join(str(code).split())
        if not code.startswith(CODE_PREFIX):
            raise ValueError("not a join code: it should start with " + CODE_PREFIX)
        text = code[len(CODE_PREFIX):]
        try:
            raw = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
        except (ValueError, TypeError) as error:
            raise ValueError(f"join code is not valid base64: {error}") from None
        if len(raw) < 1 + ID_BYTES + 2 * SECRET_BYTES + 1 + 4:
            raise ValueError("join code is too short; was it copied whole?")
        payload, check = raw[:-4], raw[-4:]
        if hashlib.sha256(payload).digest()[:4] != check:
            raise ValueError("join code checksum does not match; was it copied whole?")
        if payload[0] != _CODE_VERSION:
            raise ValueError(f"join code version {payload[0]} is not supported")
        at = 1
        device_id = payload[at:at + ID_BYTES].hex()
        at += ID_BYTES
        secret = payload[at:at + SECRET_BYTES]
        at += SECRET_BYTES
        beacon_key = payload[at:at + SECRET_BYTES]
        at += SECRET_BYTES
        length = payload[at]
        at += 1
        address = payload[at:at + length].decode("utf-8")
        if at + length != len(payload):
            raise ValueError("join code has trailing bytes")
        return cls(device_id, secret, beacon_key, address)


def read_join(value: str) -> str:
    """A join code as a host's ``--join`` names it: ``-`` (read from standard input), ``file:PATH`` (read
    from that file: how ./hbp gives its containers theirs, never in an environment or on a command line,
    where ``ps`` and ``docker inspect`` show it), ``env:NAME`` (that environment variable), or the code
    itself. Its text, stripped."""
    import sys

    value = str(value or "")
    if value == "-":
        return sys.stdin.readline().strip()
    if value.startswith("file:"):
        return Path(value[len("file:"):]).read_text(encoding="utf-8").strip()
    if value.startswith("env:"):
        return os.environ.get(value[len("env:"):], "").strip()
    return value.strip()


def parse_address(text: str, default_port: int = DEFAULT_PORT) -> Tuple[str, int]:
    """``host:port`` (or ``[v6]:port``, or a bare host) to ``(host, port)``."""
    text = str(text).strip()
    if text.startswith("["):
        host, _, rest = text[1:].partition("]")
        port = rest[1:] if rest.startswith(":") else ""
    elif text.count(":") == 1:
        host, port = text.split(":")
    else:
        host, port = text, ""
    port_number = int(port) if port else default_port
    if not host or not 0 < port_number < 65536:
        raise ValueError(f"not an address: {text!r}")
    return host, port_number


class Registry:
    """The devices file. Every method re-reads it if it changed, so a ``revoke`` run
    from another process reaches a coordinator that is already running."""

    MAX_STALE = 1.0

    def __init__(self, path: Optional[Union[str, Path]] = None):
        self.path = Path(path) if path is not None else default_path()
        self._lock = threading.RLock()
        self._stamp: Optional[tuple] = None
        self._data: dict = {}
        self._read_at = float("-inf")

    # ------------------------------------------------------------ file handling
    def _fresh(self) -> dict:
        """The file's contents, re-read when it changed — and at least every
        ``MAX_STALE`` seconds regardless, because (inode, mtime, size) can repeat when
        a rename reuses an inode within the filesystem's timestamp granularity."""
        with self._lock:
            try:
                stat = self.path.stat()
                stamp = (stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
            except FileNotFoundError:
                stamp = None
            now = time.monotonic()
            if (stamp != self._stamp or not self._data
                    or now - self._read_at > self.MAX_STALE):
                self._data = self._read()
                self._stamp = stamp
                self._read_at = now
            return self._data

    def _read(self) -> dict:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            data = {}
        data.setdefault("version", 1)
        data.setdefault("devices", {})
        data.setdefault("beacon_key", None)
        data.setdefault("address", None)
        return data

    def _write(self, data: dict) -> None:
        """Replace the file atomically with ``data``: written to a 0600 temporary
        file in the same folder, fsynced, then renamed over the old one, so a reader
        sees the old file or the new one, never half of either. Callers hold the file
        lock (``_editing``)."""
        folder = self.path.parent
        folder.mkdir(parents=True, exist_ok=True)
        with contextlib.suppress(OSError):
            os.chmod(folder, 0o700)
        # mkstemp creates the file 0600 from the start, so the secrets are never
        # readable by anyone else, not even for the moment before the chmod below.
        handle, temporary = tempfile.mkstemp(prefix=".devices.", suffix=".tmp", dir=folder)
        try:
            with os.fdopen(handle, "w", encoding="utf-8") as out:
                json.dump(data, out, indent=2, sort_keys=True)
                out.write("\n")
                out.flush()
                os.fsync(out.fileno())
            os.chmod(temporary, 0o600)
            os.replace(temporary, self.path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(temporary)
            raise
        self._stamp = None  # force a re-read next time

    @contextlib.contextmanager
    def _editing(self) -> Iterator[dict]:
        """Read-modify-write under a file lock, so two ``pair`` runs cannot lose one."""
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self.path.with_name(self.path.name + ".lock")
            descriptor = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
            try:
                try:
                    import fcntl
                    fcntl.flock(descriptor, fcntl.LOCK_EX)
                except ImportError:  # Windows: the thread lock is all there is
                    pass
                data = self._read()
                yield data
                self._write(data)
            finally:
                os.close(descriptor)

    # --------------------------------------------------------------- the devices
    @property
    def beacon_key(self) -> bytes:
        """The key every enrolled worker checks the coordinator's beacon with, created
        (and saved) the first time it is asked for."""
        return self.ensure_beacon_key()

    def ensure_beacon_key(self) -> bytes:
        """The beacon key, created at random and saved first when the file has none."""
        key = self._fresh().get("beacon_key")
        if key:
            return bytes.fromhex(key)
        with self._editing() as data:
            if not data.get("beacon_key"):
                data["beacon_key"] = secrets.token_hex(SECRET_BYTES)
            key = data["beacon_key"]
        return bytes.fromhex(key)

    @property
    def address(self) -> Optional[str]:
        """The coordinator's address the owner set for join codes (``host:port``),
        or None."""
        return self._fresh().get("address")

    def set_address(self, address: str) -> None:
        """Set the address join codes carry; ``ValueError`` when it does not parse."""
        parse_address(address)
        with self._editing() as data:
            data["address"] = address

    def devices(self) -> List[Device]:
        """Every device in the file, revoked ones included."""
        return [Device(**record) for record in self._fresh()["devices"].values()]

    def get(self, name_or_id: str) -> Optional[Device]:
        """The device with this id, else the unrevoked one with this name, else the last
        one revoked under it; None when there is none."""
        for device in self.devices():
            if device.id == name_or_id:
                return device
        matches = [d for d in self.devices() if d.name == name_or_id]
        live = [d for d in matches if not d.revoked]
        if live:
            return live[0]
        return matches[-1] if matches else None

    def add(self, name: str) -> Device:
        """Enroll a new device under ``name`` with a fresh random id and secret, and
        return it. A name already used by an unrevoked device is refused, as is one that
        is not 1-64 letters, digits, ``.``, ``_`` or ``-``."""
        if not _NAME.match(name or ""):
            raise ValueError(
                f"device name {name!r}: use 1-64 letters, digits, '.', '_' or '-'")
        # Created now, so the join code can carry it, and before the edit below:
        # ``_editing`` does not nest (a second flock on the lock file would wait for
        # the first, in this same process).
        self.ensure_beacon_key()
        with self._editing() as data:
            for record in data["devices"].values():
                if record["name"] == name and not record.get("revoked"):
                    raise ValueError(f"a device named {name!r} is already enrolled; "
                                     f"revoke it first or choose another name")
            while True:
                device_id = secrets.token_hex(ID_BYTES)
                if device_id not in data["devices"]:
                    break
            device = Device(id=device_id, name=name,
                            secret=secrets.token_hex(SECRET_BYTES), created=time.time())
            data["devices"][device_id] = asdict(device)
        return device

    def revoke(self, name_or_id: str) -> Device:
        """Revoke a device by name or id, and return its record. A running coordinator
        reads the file again and refuses its next handshake; ``KeyError`` when there is
        no such device. The beacon key is rotated with it, since the revoked device's
        join code carries the old one (the coordinator gives the new one to the devices
        that remain). Revoking twice keeps the first time, and its key."""
        device = self.get(name_or_id)
        if device is None:
            raise KeyError(f"no device named {name_or_id!r}")
        with self._editing() as data:
            record = data["devices"][device.id]
            if not record.get("revoked"):
                record["revoked"] = True
                record["revoked_at"] = time.time()
                data["beacon_key"] = secrets.token_hex(SECRET_BYTES)
        return Device(**record)

    def key_for(self, identity: Optional[str]) -> Optional[bytes]:
        """The secret of an enrolled, unrevoked device; None for anything else."""
        if not identity:
            return None
        record = self._fresh()["devices"].get(str(identity))
        if record is None or record.get("revoked"):
            return None
        return bytes.fromhex(record["secret"])

    def is_revoked(self, device_id: str) -> bool:
        """Whether ``device_id`` is revoked or was never enrolled."""
        record = self._fresh()["devices"].get(device_id)
        return record is None or bool(record.get("revoked"))

    def join_code(self, device: Union[Device, str], address: Optional[str] = None) -> str:
        """The join code for ``device`` (a ``Device``, or a name or id). The address is
        ``address``, else the one set with ``set_address``, else this machine's hostname
        on the default port. A revoked device has no code: pair it again."""
        if isinstance(device, str):
            found = self.get(device)
            if found is None:
                raise KeyError(f"no device named {device!r}")
            device = found
        if device.revoked:
            raise ValueError(f"{device.name} is revoked; pair it again for a new code")
        address = address or self.address or f"{_hostname()}:{DEFAULT_PORT}"
        parse_address(address)
        return JoinCode(device.id, device.key, self.beacon_key, address).encode()


def _hostname() -> str:
    import socket

    return socket.gethostname() or "localhost"
