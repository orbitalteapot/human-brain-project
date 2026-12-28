"""Finding the main machine again: what the main machine announces, what an agent believes, and what it changes.

The main machine (the life, its device coordinator, the console's manager and its door) can change: the
owner makes another machine the main one from the console (``handover.py``), or restores the main
machine from a backup onto a new one (``./hbp restore``). Every other machine of the house keeps the
keys it was paired with, and finds the main machine again by itself, with no pairing again:

* **Told.** A machine whose agent is connected at the handover is told the new address over its own
  link (a ``main`` frame: ``agent.py``), by the main machine it trusted until then.
* **Heard.** A machine that was off, asleep or away then (or later, when the main machine was restored
  elsewhere) hears the main machine's **announcement**: every ``EVERY`` seconds the manager sends, for
  each machine paired with it (``agents/NAME.key``), a small UDP datagram on ``PORT``::

      {"v": 1, "kind": "hbp-main", "name": "laptop", "host": "", "port": 47477, "ts": 1734950000.0,
       "nonce": "<16 hex>", "mac": "<HMAC-SHA256 over the rest>"}

  to the home network's broadcast address and to the address each machine last reported. The MAC is
  under a key of that machine's own, derived from its agent's key (``announcement_key``: never the
  link's key itself), so a datagram for one machine says nothing to another, and only the holder of
  that machine's key (the main machine) can make one. ``Hearing`` accepts one only if its MAC verifies
  under its own key, it names this machine, it is no older than ``MAX_AGE`` seconds (nor from the
  future), and its nonce is new; anything else is dropped without an answer (a listener never sends).
  An empty ``host`` means the address it came from.

**Believed only after the handshake.** Neither a frame nor an announcement moves anything by itself:
the agent connects to the address it names with its own key (TLS 1.3 with the pre-shared key, as
always), and only when that handshake completes (the other side holds this machine's key: only the
main machine's manager does) does it keep the new address and change this machine (``follow``). A
forged or replayed announcement, or one under another key, redirects nothing; nothing joins on its
own: a machine never paired holds no key to hear with, and the main machine announces only to those
it holds a key for.

**What a machine changes** (``follow``), each a fixed edit of its own settings, then ``./hbp up``: its
agent's address (``agent/agent.json``); the device codes its GPU hosts reach the life's coordinator
with (``gpu.features_join``, ``gpu.teacher_join``: the same device, its address replaced, ``rejoin``);
on the gateway PC the one address its gateway answers (``gateway.from``); on the anchors' machine the
address its log takes appends from (``anchors.from``), where it was the old main machine's.

**The devices' own beacon.** Phones and small PCs that run a worker by hand find the life's coordinator by
its authenticated beacon (``brain/distributed/discovery.py``) under the registry's beacon key, which
they hold in their join code. The coordinator broadcasts inside the life's container, which the home
network does not hear, so the manager sends that beacon too (``Announcer``), with the key ``./hbp up``
keeps beside the settings (``device-beacon.key``, owner-only), naming this machine's address and the
door's port to the coordinator.

Only the standard library: ``./hbp``, the manager and the agents load it on the host.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import ipaddress
import json
import secrets
import socket
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

#: The announcements' UDP port; how often the main machine sends them; how old one may be.
PORT = 47483
EVERY = 10.0
MAX_AGE = 30.0
MAX_PACKET = 1024
KIND = "hbp-main"
#: The context an announcement's key is derived under (``announcement_key``).
CONTEXT = b"hbp agent announcement v1"
#: The device coordinator's port behind the door (``brain/distributed`` DEFAULT_PORT), and its beacon's.
DEVICE_PORT, DEVICE_BEACON_PORT = 47475, 47474
#: The owner's copy of the devices' beacon key (``./hbp up`` keeps it; the nightly backup leaves it out).
DEVICE_BEACON_KEY = "device-beacon.key"
_SEEN_LIMIT = 4096


def announcement_key(agent_key: bytes) -> bytes:
    """The key an announcement to one machine is signed with: derived from its agent's key, so the
    link's key itself never signs anything else."""
    if not agent_key:
        raise ValueError("an agent's key is needed")
    return hmac.new(agent_key, CONTEXT, hashlib.sha256).digest()


def _mac(key: bytes, fields: Dict[str, object]) -> str:
    """The MAC over ``fields`` (canonical JSON), under ``key``."""
    message = json.dumps(fields, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return hmac.new(key, message, hashlib.sha256).hexdigest()


def announcement(agent_key: bytes, name: str, port: int, host: str = "", now: Optional[float] = None,
                 nonce: Optional[str] = None) -> bytes:
    """One announcement to machine ``name``: the main machine's agents' port (and ``host``, empty for the
    address it comes from), stamped and signed under that machine's ``announcement_key``."""
    fields = {"v": 1, "kind": KIND, "name": str(name), "host": str(host), "port": int(port),
              "ts": float(time.time() if now is None else now), "nonce": nonce or secrets.token_hex(8)}
    fields["mac"] = _mac(announcement_key(agent_key), fields)
    return json.dumps(fields, separators=(",", ":"), sort_keys=True).encode("utf-8")


#: The shared address space (RFC 6598) some home networks use, which Python does not count as private.
SHARED = ipaddress.ip_network("100.64.0.0/10")


def home_address(text: object) -> bool:
    """Whether ``text`` is an address on a home network: a private one (or the shared space some use), never
    loopback, link-local, multicast or unspecified (what an announcement or a ``main`` frame may name)."""
    try:
        address = ipaddress.ip_address(str(text).strip("[]").split("%", 1)[0])
    except ValueError:
        return False
    shared = address.version == 4 and address in SHARED
    return (address.is_private or shared) and not (address.is_loopback or address.is_link_local
                                                   or address.is_multicast or address.is_unspecified)


class Hearing:
    """What one machine believes of announcements: its own name and key; ``check`` returns where the main
    machine says it is, or None, the reason counted in ``rejected``."""

    def __init__(self, name: str, agent_key: bytes, max_age: float = MAX_AGE):
        self.name = str(name)
        self.key = announcement_key(agent_key)
        self.max_age = float(max_age)
        self._seen: "OrderedDict[str, float]" = OrderedDict()
        self.rejected = {"malformed": 0, "unauthenticated": 0, "not ours": 0, "stale": 0, "replayed": 0,
                         "not home": 0}

    def check(self, packet: bytes, sender: str, now: Optional[float] = None) -> Optional[Tuple[str, int]]:
        """The main machine's ``(host, port)`` if ``packet`` is an announcement to believe (the module
        docstring), else None. The MAC is checked before the age and the nonce, so a datagram nobody
        signed cannot fill the nonce memory."""
        now = time.time() if now is None else float(now)
        if not isinstance(packet, (bytes, bytearray)) or len(packet) > MAX_PACKET:
            self.rejected["malformed"] += 1
            return None
        try:
            fields = json.loads(bytes(packet).decode("utf-8"))
            mac = fields.pop("mac")
            port, ts, nonce, host, name = fields["port"], float(fields["ts"]), fields["nonce"], fields["host"], \
                fields["name"]
            if (fields.get("v") != 1 or fields.get("kind") != KIND or not isinstance(port, int)
                    or isinstance(port, bool) or not 0 < port < 65536 or not isinstance(nonce, str)
                    or not isinstance(host, str) or not isinstance(name, str) or not isinstance(mac, str)
                    or set(fields) != {"v", "kind", "name", "host", "port", "ts", "nonce"}):
                raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError, UnicodeDecodeError):
            self.rejected["malformed"] += 1
            return None
        if not hmac.compare_digest(mac, _mac(self.key, fields)):
            self.rejected["unauthenticated"] += 1
            return None
        if name != self.name:
            self.rejected["not ours"] += 1
            return None
        if not abs(now - ts) <= self.max_age:              # written so that NaN counts as stale
            self.rejected["stale"] += 1
            return None
        while self._seen and now - next(iter(self._seen.values())) > 2 * self.max_age:
            self._seen.popitem(last=False)
        if nonce in self._seen:
            self.rejected["replayed"] += 1
            return None
        self._seen[nonce] = ts
        if len(self._seen) > _SEEN_LIMIT:
            self._seen.popitem(last=False)
        where = host or sender
        if not home_address(where):
            self.rejected["not home"] += 1
            return None
        return where, port


class Listener:
    """The announcements' port on this machine (``PORT``), for one machine's ``Hearing``. It sends nothing."""

    def __init__(self, hearing: Hearing, port: int = PORT, bind: str = ""):
        self.hearing = hearing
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
        """Listen until an announcement is believed (``Hearing.check``) or ``timeout`` seconds pass; where
        the main machine says it is, or None."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                return None
            self.sock.settimeout(left)
            try:
                packet, (sender, _) = self.sock.recvfrom(MAX_PACKET + 1)
            except (socket.timeout, TimeoutError, OSError):
                return None
            found = self.hearing.check(packet, sender)
            if found is not None:
                return found

    def close(self) -> None:
        """Close the port (twice is harmless)."""
        try:
            self.sock.close()
        except OSError:
            pass


# ------------------------------------------------------------------ the main machine's side
def agent_keys(home: Path) -> Dict[str, bytes]:
    """Every machine paired with this main machine's console, and its agent's key (``agents/NAME.key``)."""
    out: Dict[str, bytes] = {}
    folder = Path(home) / "agents"
    for file in sorted(folder.glob("*.key")) if folder.is_dir() else []:
        try:
            key = file.read_bytes()
        except OSError:
            continue
        if len(key) == 32:
            out[file.stem] = key
    return out


def known_addresses(home: Path, name: str) -> List[str]:
    """The address machine ``name`` last reported to the main machine (``agents/NAME.json``), when it is one
    on the home network: an announcement goes there too, where broadcast does not reach."""
    try:
        said = json.loads((Path(home) / "agents" / f"{name}.json").read_text())
    except (OSError, ValueError):
        return []
    address = str((said or {}).get("address") or "") if isinstance(said, dict) else ""
    return [address] if home_address(address) else []


class Announcer:
    """The main machine's announcements (the module docstring), every ``every`` seconds until stopped: one
    to each paired machine, to ``targets`` (the broadcast address on ``port``) and to its last address;
    and the devices' beacon where ``./hbp up`` kept its key. The only datagrams the manager sends."""

    def __init__(self, home: Path, door_port: int, port: int = PORT, every: float = EVERY,
                 targets: Optional[Sequence[Tuple[str, int]]] = None,
                 device_targets: Optional[Sequence[Tuple[str, int]]] = None):
        self.home, self.door_port, self.port, self.every = Path(home), int(door_port), int(port), float(every)
        self.targets = list(targets) if targets else [("255.255.255.255", self.port)]
        self.device_targets = list(device_targets) if device_targets else [("255.255.255.255", DEVICE_BEACON_PORT)]
        self.sent = 0
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

    def _send(self, packet: bytes, targets: Iterable[Tuple[str, int]]) -> None:
        """One datagram to each target; a target with no route now is tried again next round."""
        for target in targets:
            try:
                self.sock.sendto(packet, target)
                self.sent += 1
            except OSError:
                pass

    def send_once(self) -> int:
        """One round: an announcement to every paired machine, and the devices' beacon. How many were sent."""
        before = self.sent
        for name, key in agent_keys(self.home).items():
            packet = announcement(key, name, self.door_port)
            self._send(packet, [*self.targets, *[(a, self.port) for a in known_addresses(self.home, name)]])
        beacon = device_beacon_key(self.home)
        if beacon:
            from ..distributed.discovery import make_beacon

            self._send(make_beacon(beacon, DEVICE_PORT), self.device_targets)
        return self.sent - before

    def start(self) -> "Announcer":
        """Send a round every ``every`` seconds, in a daemon thread; returns itself."""
        def loop() -> None:
            while not self._stop.is_set():
                self.send_once()
                self._stop.wait(self.every)

        self._thread = threading.Thread(target=loop, name="announcer", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop sending and close the socket."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        try:
            self.sock.close()
        except OSError:
            pass


def device_beacon_key(home: Path) -> bytes:
    """The devices' beacon key ``./hbp up`` kept (``DEVICE_BEACON_KEY``), or b"" without one."""
    try:
        key = bytes.fromhex((Path(home) / DEVICE_BEACON_KEY).read_text().strip())
    except (OSError, ValueError):
        return b""
    return key if len(key) == 32 else b""


# ------------------------------------------------------------------ the machine's side: what it changes
def rejoin(code: str, address: str) -> str:
    """A device's join code with its coordinator's address replaced by ``address`` (``host:port``): the same
    device, secret and beacon key (``brain/distributed/devices.py``). ``ValueError`` for anything else."""
    from ..distributed.devices import JoinCode, parse_address

    parse_address(address)
    found = JoinCode.decode(code)
    return JoinCode(found.device_id, found.secret, found.beacon_key, address).encode()


def _write(path: Path, data: bytes) -> None:
    """``data`` into ``path``, the owner's alone (``agent._private``)."""
    from .agent import _private

    _private(Path(path), data)


def _json(path: Path) -> Dict[str, object]:
    """A JSON object from ``path``, {} without one."""
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _roles(cfg: Dict[str, object]) -> List[str]:
    """A machine's roles from its hbp.json, ``all`` spelled out (as ``./hbp`` reads them)."""
    out: List[str] = []
    for role in cfg.get("roles") or []:
        for one in (("spark", "world", "gpu", "gateway") if role == "all" else (role,)):
            if one not in out:
                out.append(one)
    return out


def follow_settings(cfg: Dict[str, object], address: str, old: str = "") -> List[str]:
    """``cfg`` (a machine's hbp.json, changed in place) following the main machine to ``address``: its GPU
    hosts' device codes (``rejoin``), its gateway's one address on the gateway PC, its anchors' ``from``
    where it was the old main machine's (``old``). What changed, in words."""
    changed: List[str] = []
    gpu = cfg.get("gpu") if isinstance(cfg.get("gpu"), dict) else {}
    for key in ("features_join", "teacher_join"):
        code = str(gpu.get(key) or "").strip()
        if not code:
            continue
        try:
            new = rejoin(code, f"{address}:{DEVICE_PORT}")
        except ValueError:
            continue
        if new != code:
            gpu[key] = new
            changed.append(f"gpu.{key}: the life's coordinator at {address}")
    roles = _roles(cfg)
    gateway = cfg.get("gateway") if isinstance(cfg.get("gateway"), dict) else {}
    if "gateway" in roles and "spark" not in roles and gateway.get("from") and gateway.get("from") != [address]:
        gateway["from"] = [address]
        changed.append(f"gateway.from: {address} (its gateway answers the main machine alone)")
    anchors = cfg.get("anchors") if isinstance(cfg.get("anchors"), dict) else {}
    if "anchors" in (cfg.get("roles") or []) and old and str(anchors.get("from") or "") == old:
        anchors["from"] = address
        changed.append(f"anchors.from: {address}")
    return changed


def follow(home: Path, address: str, port: int, name: str = "", ident: str = "") -> List[str]:
    """This machine follows the main machine to ``address``:``port`` (machine ``name``, handover ``ident``):
    its agent's settings, then its hbp.json (``follow_settings``) and its machines' list, each owner-only.
    Called once the handshake there has completed. What changed, in words (hbp.json's changes first)."""
    home = Path(home)
    folder = home / "agent"
    settings = _json(folder / "agent.json")
    old = str(settings.get("address") or "")
    settings.update(address=str(address), port=int(port))
    if name:
        settings["main"] = str(name)
    settings["followed"] = {"from": old, "to": str(address), "id": str(ident or ""),
                            "at": dt.datetime.now().isoformat(timespec="seconds"), "t": time.time()}
    _write(folder / "agent.json", json.dumps(settings, indent=1).encode())
    changed: List[str] = []
    file = home / "hbp.json"
    if file.exists():
        cfg = _json(file)
        changed = follow_settings(cfg, str(address), old)
        if changed:
            _write(file, (json.dumps(cfg, indent=1, sort_keys=True) + "\n").encode())
    listed = _json(home / "machines.json")
    this = listed.get("this") if isinstance(listed.get("this"), dict) else None
    if this is not None and this.get("spark") != f"{address}:{DEVICE_PORT}":
        this["spark"] = f"{address}:{DEVICE_PORT}"
        _write(home / "machines.json", (json.dumps(listed, indent=1, sort_keys=True) + "\n").encode())
    return changed + [f"its agent: the main machine at {address}:{port}"]


#: In each machine's settings: which machine is the main one, since when, and from which (``main_of``).
MAIN_FILE = "main.json"


def main_of(home: Path) -> Dict[str, object]:
    """What this machine knows of the main machine (``main.json`` in its settings: ``{"name", "address",
    "here", "since", "from", "id"}``), {} where nothing was ever handed over."""
    return _json(Path(home) / MAIN_FILE)


def set_main(home: Path, **fields) -> Dict[str, object]:
    """Keep what this machine knows of the main machine (``main_of``), owner-only; the whole, as written."""
    known = dict(main_of(home), **fields)
    _write(Path(home) / MAIN_FILE, json.dumps(known, indent=1, sort_keys=True).encode())
    return known


def sender_toward(host: str, port: int = 9) -> str:
    """The address this machine leaves from toward ``host`` (a datagram socket's connect only chooses the
    route; nothing is sent), "" when there is none: what an agent reports as its own address."""
    try:
        infos = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_DGRAM)
    except (OSError, UnicodeError):
        return ""
    for family, kind, proto, _, where in infos:
        probe = socket.socket(family, kind, proto)
        try:
            probe.connect(where)
            return probe.getsockname()[0]
        except OSError:
            continue
        finally:
            probe.close()
    return ""
