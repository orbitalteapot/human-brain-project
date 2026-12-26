"""The core's own link: who may join the pipeline, and where its tensors may travel.

``torch.distributed`` (NCCL between GPUs, gloo on CPUs) has no authentication and no
encryption, and it cannot sit behind the device layer's TLS with a pre-shared key: NCCL
opens its own sockets (or RDMA), gloo its own full mesh. So the core across machines is
built the other way round:

1. **Admission through the device layer.** A core shard is an enrolled device (``./hbp
   add``), named by the owner for this run (``--core-shard NAME``). It connects to the
   Spark's core port over TLS-PSK as that device (``brain/distributed/transport.py``:
   an unknown or revoked device fails the handshake), says where it is on the link,
   and is given its rank, the rendezvous address and a **one-time session token** —
   inside the encrypted channel, never on the link.
2. **Tensors only on the core's own link.** The rendezvous and every tensor bind only to
   an address the owner declared as the core link (``--core-link 192.168.100.0/30``: the
   direct cable between two Sparks, or a GPU PC on its own subnet): an IP literal, on
   this machine, private or link-local, never a wildcard (``0.0.0.0``), never a public
   address, and inside the declared network. ``GLOO_SOCKET_IFNAME`` /
   ``NCCL_SOCKET_IFNAME`` pin both backends to that interface. Loopback only for tests.
3. **Every process proves the token** (an HMAC of its rank under the session token)
   before a single weight moves; a process that cannot is refused and the group torn
   down. A stranger who reached the rendezvous could not.

What this does not give: confidentiality or integrity on the link itself. Anyone who
can tap or inject on the core's cable could read or alter activations — which is why it
must be a link nobody else is on. Say so to the owner: a home LAN is not that link.
"""

from __future__ import annotations

import fcntl
import hashlib
import hmac
import ipaddress
import secrets
import socket
import ssl
import struct
import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

CORE_PORT = 47478          # the Spark's TLS-PSK port where core shards are admitted
STORE_PORT = 47479         # the rendezvous on the core link (torch.distributed's store)
PROTOCOL = 1


class LinkRefused(RuntimeError):
    """Not the core's link, not an enrolled shard, or a token that does not prove."""


#: Why a shard's knock failed when the Spark's door refused its TLS-PSK handshake: the door
#: holds keys only for the enrolled, unrevoked devices named for this run.
REFUSED_AT_THE_DOOR = ("the Spark's door did not accept this device: it is not a core shard named "
                       "for tonight's run, it was revoked, or its join code is stale")


# ------------------------------------------------------------------ the link
def check_link(address: str, networks: Sequence[str], allow_loopback: bool = False,
               local: bool = True) -> str:
    """``address`` if tensors may travel there: an IP literal inside one of the owner's
    declared core-link ``networks``, private or link-local, and (``local``) one of this
    machine's own. Raises ``LinkRefused`` with the reason otherwise."""
    try:
        ip = ipaddress.ip_address(str(address).strip())
    except ValueError:
        raise LinkRefused(f"{address!r} is not an IP address (names can point anywhere)") from None
    if ip.is_unspecified or ip.is_multicast:
        raise LinkRefused(f"{ip} would listen everywhere: the core binds only to its own link")
    if ip.is_loopback:
        if not allow_loopback:
            raise LinkRefused(f"{ip} is this machine's loopback: a core shard is another machine")
        return str(ip)
    if not (ip.is_private or ip.is_link_local) or ip.is_global:
        raise LinkRefused(f"{ip} is a public address: the core's tensors are not encrypted and "
                          f"stay on a private link")
    declared = []
    for text in networks:
        try:
            declared.append(ipaddress.ip_network(str(text).strip(), strict=False))
        except ValueError:
            raise LinkRefused(f"{text!r} is not a network (CIDR, e.g. 192.168.100.0/30)") from None
    if not declared:
        raise LinkRefused("no core link declared: --core-link CIDR (the direct cable's own subnet)")
    if not any(ip in net for net in declared):
        raise LinkRefused(f"{ip} is not on the core link you declared ({', '.join(map(str, declared))})")
    if local:
        try:
            with socket.socket(socket.AF_INET6 if ip.version == 6 else socket.AF_INET) as probe:
                probe.bind((str(ip), 0))
        except OSError:
            raise LinkRefused(f"{ip} is not an address of this machine") from None
    return str(ip)


def interface_for(address: str) -> Optional[str]:
    """The name of the interface holding IPv4 ``address`` (Linux), or None."""
    SIOCGIFADDR = 0x8915
    for _, name in socket.if_nameindex():
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                packed = fcntl.ioctl(probe.fileno(), SIOCGIFADDR, struct.pack("256s", name.encode()[:15]))
            if socket.inet_ntoa(packed[20:24]) == address:
                return name
        except OSError:
            continue
    return None


def pin_backends(address: str, environ=None) -> Optional[str]:
    """Bind gloo and NCCL to the link's interface only."""
    import os

    environ = os.environ if environ is None else environ
    name = interface_for(address)
    if name:
        environ["GLOO_SOCKET_IFNAME"] = name
        environ["NCCL_SOCKET_IFNAME"] = name
    return name


# ------------------------------------------------------------------ the token
def proof(token: bytes, rank: int) -> bytes:
    """What rank ``rank`` shows to prove it holds the session's ``token``: an HMAC-SHA256
    of its rank (and this protocol's version) under it. Bound to the rank, so one
    process's proof cannot be replayed as another's."""
    return hmac.new(token, f"core-link {PROTOCOL} rank {int(rank)}".encode(), hashlib.sha256).digest()


def prove(token: bytes, group=None) -> None:
    """Every process shows it holds the session's token; any that does not ends the group."""
    import torch
    import torch.distributed as dist

    rank, world = dist.get_rank(group), dist.get_world_size(group)
    backend = dist.get_backend(group)
    device = torch.device("cuda", torch.cuda.current_device()) if backend == "nccl" else torch.device("cpu")
    mine = torch.tensor(list(proof(token, rank)), dtype=torch.uint8, device=device)
    every = [torch.zeros_like(mine) for _ in range(world)]
    dist.all_gather(every, mine, group=group)
    for other, shown in enumerate(every):
        if not hmac.compare_digest(bytes(shown.cpu().tolist()), proof(token, other)):
            dist.destroy_process_group()
            raise LinkRefused(f"rank {other} did not prove the session's token: refused")


def init(rank: int, world: int, store: str, token: bytes, link: str, networks: Sequence[str],
         backend: Optional[str] = None, allow_loopback: bool = False, timeout: float = 300.0):
    """Join the pipeline's process group on the core link (``store``: the Spark's
    ``address:port`` there; ``link``: this process's own address on it), and prove."""
    import datetime as dt

    import torch
    import torch.distributed as dist

    host, _, port = store.rpartition(":")
    check_link(host, networks, allow_loopback, local=(rank == 0))
    check_link(link, networks, allow_loopback, local=True)
    pin_backends(link)
    backend = backend or ("nccl" if torch.cuda.is_available() else "gloo")
    dist.init_process_group(backend, init_method=f"tcp://{host}:{int(port)}", rank=rank,
                            world_size=world, timeout=dt.timedelta(seconds=timeout))
    prove(token)
    return backend


# ------------------------------------------------------------------ admission
@dataclass
class Admitted:
    """A shard the Spark's door let in: its enrolled name and id, its address on the core
    link, what it reported of its device as it knocked, and the TLS-PSK connection it came
    on (kept open: its rank and token are sent on it)."""

    name: str
    device_id: str
    link: str
    memory: float = 0.0          # bytes the shard's device holds
    throughput: float = 0.0      # what it measured of itself (0: not measured)
    gpu: bool = False            # its device is a GPU
    unified: bool = False        # whose memory is the machine's (a second Spark)
    free: Optional[float] = None  # bytes free on it as it knocked (a card it shares, say)
    connection: object = field(default=None, repr=False)


class CoreDoor:
    """The Spark's core port: admits the named, enrolled shards over TLS-PSK."""

    def __init__(self, registry, names: Sequence[str], link: str, networks: Sequence[str], *,
                 host: str = "", port: int = CORE_PORT, store_port: int = STORE_PORT,
                 allow_loopback: bool = False, log: Callable[[str], None] = print):
        from ..distributed.transport import require_psk

        require_psk()
        self.registry = registry
        self.networks = list(networks)
        self.allow_loopback = allow_loopback
        self.link = check_link(link, self.networks, allow_loopback)
        wanted = {}
        for name in names:
            device = registry.get(name)
            if device is None or device.revoked:
                raise LinkRefused(f"{name} is not an enrolled device (./hbp add {name}; or it was revoked)")
            wanted[device.id] = device.name
        self.wanted = wanted
        self.host = host or self.link
        self.port = port
        self.store_port = store_port
        self.token = secrets.token_bytes(32)
        self.log = log
        self.admitted: Dict[str, Admitted] = {}
        self._server: Optional[socket.socket] = None

    def _lookup(self, identity: Optional[str]) -> Optional[bytes]:
        if identity not in self.wanted:
            return None                     # enrolled or not: not a shard of this run
        return self.registry.key_for(identity)

    def open(self) -> "CoreDoor":
        """Listen on the core port (TLS-PSK comes per connection, in ``admit``);
        returns itself."""
        self._server = socket.create_server((self.host, self.port))
        self._server.settimeout(1.0)
        self.port = self._server.getsockname()[1]
        return self

    def missing(self) -> List[str]:
        """The names of the shards named for this run that have not been admitted."""
        return [n for i, n in self.wanted.items() if i not in self.admitted]

    def admit(self, timeout: float = 600.0, partial: bool = False) -> List[Admitted]:
        """Wait for every named shard; each says where it is on the link and is checked.
        ``partial``: those here when the time is up (a night trains on what came, or not
        at all, ``lifecore.py``); otherwise a shard missing then is refused."""
        import time

        from ..distributed.transport import accept

        deadline = time.monotonic() + timeout
        while len(self.admitted) < len(self.wanted):
            if time.monotonic() > deadline:
                if partial:
                    break
                raise LinkRefused(f"core shards not here in time: {', '.join(self.missing())}")
            try:
                raw, _ = self._server.accept()
            except socket.timeout:
                continue
            try:
                connection, identity = accept(raw, self._lookup)
                hello, _ = connection.recv(timeout=30)
                if hello.get("type") != "core_hello" or int(hello.get("protocol", 0)) != PROTOCOL:
                    raise LinkRefused("not a core shard's hello")
                link = check_link(str(hello.get("link", "")), self.networks, self.allow_loopback, local=False)
                self.admitted[identity] = Admitted(self.wanted[identity], identity, link,
                                                   float(hello.get("memory", 0) or 0),
                                                   float(hello.get("throughput", 0) or 0),
                                                   bool(hello.get("gpu")), bool(hello.get("unified")),
                                                   connection=connection,
                                                   free=None if hello.get("free") is None else float(hello["free"]))
                self.log(f"[core] admitted {self.wanted[identity]} on the core link at {link}")
            except Exception as error:  # noqa: BLE001 — a refused peer never stops the door
                self.log(f"[core] refused a connection: {type(error).__name__}: {error}")
                try:
                    raw.close()
                except OSError:
                    pass
        return [self.admitted[i] for i in self.wanted if i in self.admitted]

    def assign(self, backend: str, only: Optional[Sequence[str]] = None) -> Tuple[str, bytes]:
        """Tell each admitted shard its rank, the rendezvous on the link and the token.
        ``only``: those shards (by name), in that order; the others are let go (they go
        back to waiting at the door)."""
        store = f"{self.link}:{self.store_port}"
        shards = [self.admitted[i] for i in self.wanted if i in self.admitted]
        if only is not None:
            order = {name: index for index, name in enumerate(only)}
            for shard in [s for s in shards if s.name not in order]:
                self.let_go(shard)
            shards = sorted([s for s in shards if s.name in order], key=lambda s: order[s.name])
        for rank, shard in enumerate(shards, start=1):
            shard.connection.send("core_assign", rank=rank, world=len(shards) + 1, store=store,
                                  token=self.token.hex(), backend=backend)
        return store, self.token

    def probe(self, megabytes: float = 64.0, timeout: float = 60.0) -> Dict[str, dict]:
        """``./hbp check``: each admitted shard (so: reachable, and authenticated as its
        enrolled device) is sent ``megabytes`` over a plain TCP stream on the core link —
        the kind of socket the tensors use, bound to this machine's link address — and
        the speed is what both ends measured. The shards go back to waiting."""
        import time

        out: Dict[str, dict] = {}
        size = int(max(megabytes, 1.0) * 2**20)
        for shard in list(self.admitted.values()):
            row = {"reachable": True, "authenticated": True, "link": shard.link,
                   "memory": shard.memory, "free": shard.free, "gpu": shard.gpu, "unified": shard.unified}
            server = socket.create_server((self.link, 0))
            server.settimeout(timeout)
            token = secrets.token_bytes(16)
            try:
                shard.connection.send("core_probe", port=server.getsockname()[1], token=token.hex(),
                                      bytes=size)
                peer, _ = server.accept()
                peer.settimeout(timeout)
                with peer:
                    shown = b""
                    while len(shown) < len(token):
                        piece = peer.recv(len(token) - len(shown))
                        if not piece:
                            break
                        shown += piece
                    if not hmac.compare_digest(shown, token):
                        raise LinkRefused("the speed probe's stream did not carry the token")
                    block = b"\0" * (1 << 20)
                    began = time.monotonic()
                    sent = 0
                    while sent < size:
                        peer.sendall(block[:min(len(block), size - sent)])
                        sent += min(len(block), size - sent)
                    reply, _ = shard.connection.recv(timeout=timeout)
                    seconds = max(time.monotonic() - began, 1e-6)
                row["speed_gbps"] = round(size * 8 / seconds / 1e9, 3)
                row["seconds"] = round(seconds, 4)
                row["shard_seconds"] = float(reply.get("seconds") or 0.0)
            except Exception as error:  # noqa: BLE001 — said, not raised: it is a check
                row["error"] = f"{type(error).__name__}: {error}"
            finally:
                server.close()
            out[shard.name] = row
        return out

    def let_go(self, shard: Admitted) -> None:
        """Close a shard's connection and forget it: it goes back to waiting at
        the door."""
        try:
            shard.connection.close()
        except Exception:  # noqa: BLE001
            pass
        self.admitted.pop(shard.device_id, None)

    def close(self) -> None:
        """Close every admitted shard's connection and the core port."""
        for shard in self.admitted.values():
            try:
                shard.connection.close()
            except Exception:  # noqa: BLE001
                pass
        if self._server is not None:
            self._server.close()


def knock(code: str, spark: str, link: str, *, port: int = CORE_PORT, memory: float = 0.0,
          throughput: float = 0.0, gpu: bool = False, unified: bool = False,
          free: Optional[float] = None, timeout: Optional[float] = 600.0) -> dict:
    """A core shard's side of admission: over TLS-PSK as its enrolled device, say where it
    is on the link; returns ``{"rank", "world", "store", "token", "backend"}`` — or
    ``{"probe": {...}}`` when the Spark only checked the link (``CoreDoor.probe``), after
    answering it. ``timeout`` None: wait for the Spark's door as long as it takes (the
    door opens for a night, or for ``./hbp check``), and for its answer. ``LinkRefused``
    when the door's TLS-PSK handshake turns this device away (not a shard named for this
    run, revoked, or a stale join code)."""
    import time

    from ..distributed.devices import JoinCode
    from ..distributed.transport import connect

    join = JoinCode.decode(code)
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:                       # the Spark's door may open after the shard starts
        try:
            connection = connect((spark, port), join.device_id, join.secret, timeout=30)
            break
        except ssl.SSLError as error:
            # The door answered and refused the handshake: it holds no key for this device
            # tonight (or another key). Waiting here would not change that, and the TLS
            # alert alone (SSLV3_ALERT_HANDSHAKE_FAILURE) tells the owner nothing.
            raise LinkRefused(REFUSED_AT_THE_DOOR) from error
        except (ConnectionRefusedError, socket.timeout, TimeoutError):
            if deadline is not None and time.monotonic() > deadline:
                raise
            time.sleep(0.5 if deadline is not None else 2.0)
    try:
        connection.send("core_hello", protocol=PROTOCOL, link=link, memory=memory,
                        throughput=throughput, gpu=bool(gpu), unified=bool(unified), free=free)
        while True:
            reply, _ = connection.recv(timeout=timeout)
            if reply.get("type") != "core_probe":
                break
            return {"probe": answer_probe(connection, reply, spark, link)}
    finally:
        connection.close()
    if reply.get("type") != "core_assign":
        raise LinkRefused(f"the Spark did not assign a rank ({reply.get('type')})")
    return {"rank": int(reply["rank"]), "world": int(reply["world"]), "store": str(reply["store"]),
            "token": bytes.fromhex(reply["token"]), "backend": str(reply["backend"])}


def answer_probe(connection, reply: dict, spark: str, link: str, timeout: float = 60.0) -> dict:
    """The shard's side of ``CoreDoor.probe``: a plain TCP stream from this machine's link
    address to the Spark's, the token first, then everything the Spark sends, timed."""
    import time

    size = int(reply.get("bytes") or 0)
    began = time.monotonic()
    received = 0
    with socket.create_connection((spark, int(reply["port"])), timeout=timeout,
                                  source_address=(link, 0)) as stream:
        stream.sendall(bytes.fromhex(str(reply["token"])))
        while received < size:
            piece = stream.recv(min(1 << 20, size - received))
            if not piece:
                break
            received += len(piece)
    seconds = max(time.monotonic() - began, 1e-6)
    connection.send("core_probe_done", seconds=seconds, bytes=received)
    return {"at": time.time(), "bytes": received, "seconds": round(seconds, 4),
            "speed_gbps": round(received * 8 / seconds / 1e9, 3)}


class ShardStatus:
    """What a core shard is doing, in a small JSON file (``./hbp check`` on its machine
    reads it): waiting, probed (with the speed it measured), serving, the last night."""

    def __init__(self, path, **fixed):
        from pathlib import Path

        self.path = Path(path)
        memory = dict(fixed.pop("memory", {}) or {})
        self.data = {**fixed, "memory_gb": round(float(memory.get("total") or 0) / 1e9, 1),
                     "gpu": bool(memory.get("gpu")), "unified": bool(memory.get("unified"))}

    def update(self, **fields) -> None:
        """Merge ``fields`` into the status and rewrite the file atomically (a
        temporary file renamed over it), stamped with the time; a probe's result is
        also kept as the last probe. A file that cannot be written is let be: the
        status is a convenience."""
        import json
        import os
        import time

        self.data.update(fields, updated=time.time())
        if "probe" in fields:
            self.data["last_probe"] = fields["probe"]
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(self.data, indent=1, default=str))
            os.replace(temporary, self.path)
        except OSError:
            pass


def run_in_thread(target, *args, **kwargs) -> threading.Thread:
    """Start ``target(*args, **kwargs)`` on a daemon thread; returns the thread."""
    thread = threading.Thread(target=target, args=args, kwargs=kwargs, daemon=True)
    thread.start()
    return thread
