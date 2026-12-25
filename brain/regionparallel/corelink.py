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
import struct
import threading
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

CORE_PORT = 47478          # the Spark's TLS-PSK port where core shards are admitted
STORE_PORT = 47479         # the rendezvous on the core link (torch.distributed's store)
PROTOCOL = 1


class LinkRefused(RuntimeError):
    """Not the core's link, not an enrolled shard, or a token that does not prove."""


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
    name: str
    device_id: str
    link: str
    memory: float = 0.0          # bytes the shard's device holds
    throughput: float = 0.0      # what it measured of itself (0: not measured)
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
        self._server = socket.create_server((self.host, self.port))
        self._server.settimeout(1.0)
        self.port = self._server.getsockname()[1]
        return self

    def admit(self, timeout: float = 600.0) -> List[Admitted]:
        """Wait for every named shard; each says where it is on the link and is checked."""
        import time

        from ..distributed.transport import accept

        deadline = time.monotonic() + timeout
        while len(self.admitted) < len(self.wanted):
            if time.monotonic() > deadline:
                missing = [n for i, n in self.wanted.items() if i not in self.admitted]
                raise LinkRefused(f"core shards not here in time: {', '.join(missing)}")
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
                                                   float(hello.get("throughput", 0) or 0), connection)
                self.log(f"[core] admitted {self.wanted[identity]} on the core link at {link}")
            except Exception as error:  # noqa: BLE001 — a refused peer never stops the door
                self.log(f"[core] refused a connection: {type(error).__name__}: {error}")
                try:
                    raw.close()
                except OSError:
                    pass
        return [self.admitted[i] for i in self.wanted if i in self.admitted]

    def assign(self, backend: str) -> Tuple[str, bytes]:
        """Tell each admitted shard its rank, the rendezvous on the link and the token."""
        store = f"{self.link}:{self.store_port}"
        shards = [self.admitted[i] for i in self.wanted if i in self.admitted]
        for rank, shard in enumerate(shards, start=1):
            shard.connection.send("core_assign", rank=rank, world=len(shards) + 1, store=store,
                                  token=self.token.hex(), backend=backend)
        return store, self.token

    def close(self) -> None:
        for shard in self.admitted.values():
            try:
                shard.connection.close()
            except Exception:  # noqa: BLE001
                pass
        if self._server is not None:
            self._server.close()


def knock(code: str, spark: str, link: str, *, port: int = CORE_PORT, memory: float = 0.0,
          throughput: float = 0.0, timeout: float = 600.0) -> dict:
    """A core shard's side of admission: over TLS-PSK as its enrolled device, say where it
    is on the link; returns ``{"rank", "world", "store", "token", "backend"}``."""
    from ..distributed.devices import JoinCode
    from ..distributed.transport import connect

    import time

    join = JoinCode.decode(code)
    deadline = time.monotonic() + timeout
    while True:                       # the Spark's door may open after the shard starts
        try:
            connection = connect((spark, port), join.device_id, join.secret, timeout=30)
            break
        except ConnectionRefusedError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)
    try:
        connection.send("core_hello", protocol=PROTOCOL, link=link, memory=memory,
                        throughput=throughput)
        reply, _ = connection.recv(timeout=timeout)
    finally:
        connection.close()
    if reply.get("type") != "core_assign":
        raise LinkRefused(f"the Spark did not assign a rank ({reply.get('type')})")
    return {"rank": int(reply["rank"]), "world": int(reply["world"]), "store": str(reply["store"]),
            "token": bytes.fromhex(reply["token"]), "backend": str(reply["backend"])}


def run_in_thread(target, *args, **kwargs) -> threading.Thread:
    thread = threading.Thread(target=target, args=args, kwargs=kwargs, daemon=True)
    thread.start()
    return thread
