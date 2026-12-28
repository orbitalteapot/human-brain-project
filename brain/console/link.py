"""The agents' link's TLS, for a machine whose own Python cannot do TLS with a pre-shared key.

    python -m brain.console.link door  --home /hbp --listen 127.0.0.1:47478    # on the main machine
    python -m brain.console.link agent --home /hbp                             # on every other machine

The machines' agents and the console's manager speak over the device link's transport
(``brain/distributed/transport.py``): TLS 1.3 with a pre-shared key, which ``ssl`` does from Python
3.13 on. A machine whose own Python is older (Ubuntu 24.04 has 3.12) runs the manager and its agent as
before, under the owner's account with that Python, and only the TLS in a small container of the
image this machine already has (``hbp:TAG``, whose Python is 3.13): the **relay**, which ``./hbp``
starts beside the manager or the agent (``start``) and stops with it (``stop``).

* **door** (the main machine): the relay listens where the manager's door listened (the host's
  loopback, ``agent.DOOR``: the door passes the home network's port to it), completes each agent's
  handshake with that agent's own key (``agents/NAME.key``: ``agent.lookup``, read at each handshake,
  so a removed machine's key opens nothing), and hands the connection, decrypted, to the manager over
  a Unix socket (``link/door.sock``), its first line saying who it is (``{"identity", "peer"}``).
* **agent** (every other machine): the relay listens on a Unix socket (``link/agent.sock``); the agent
  says where the main machine is (``{"host", "port"}``), the relay completes the handshake there with
  this machine's key (``agent/key``, read at each connection) and answers ``{"ok": true}`` or why not.

Then the frames go each way through the relay as they are (``relay``: every frame's size checked
before it is read and its body's SHA-256 after, on both sides), until either side ends. The Unix
sockets are in the owner's settings (``link/``, 0700), so only the owner's own processes reach them;
the container runs as the owner (the keys are the owner's, 0600, never in a container the life runs
in), with the host's network (the loopback and the home network: the link's own ports) and nothing
else of the settings but the keys' folder, read-only; no capability, a read-only root, no new
privileges. Its code is the owner's checkout's (mounted read-only), the same as the manager's and the
agent's: only the image's Python is used.

``connect_through`` and ``serve_through`` are the host's side (any Python 3.9 or newer).
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

#: In the owner's settings: the Unix sockets' folder, and each side's socket in it.
FOLDER = "link"
SOCKETS = {"door": "door.sock", "agent": "agent.sock"}
#: The longest first line either side sends (who, or where).
MAX_LINE = 4096
#: Where the relay's container finds the owner's settings it is given, and the owner's checkout.
INSIDE, CODE = "/hbp", "/opt/hbp/host-code"


def path(home: Path, side: str) -> Path:
    """The Unix socket of ``side`` (``door`` or ``agent``) in the owner's settings (its folder made 0700)."""
    folder = Path(home) / FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    os.chmod(folder, 0o700)
    return folder / SOCKETS[side]


def _line(sock: socket.socket) -> Dict[str, object]:
    """One line of JSON from ``sock``, read a byte at a time (never into what follows it); {} for none."""
    data = b""
    while not data.endswith(b"\n"):
        byte = sock.recv(1)
        if not byte or len(data) >= MAX_LINE:
            return {}
        data += byte
    try:
        value = json.loads(data)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _say(sock: socket.socket, value: Dict[str, object]) -> None:
    """``value`` as one line of JSON on ``sock``."""
    sock.sendall(json.dumps(value).encode("utf-8") + b"\n")


def relay(one, other) -> None:
    """Frames each way between two connections (``transport.Connection``), as they are, until either ends;
    both are closed then. Each hop checks every frame (its size before it is read, its body's digest after)."""
    from ..distributed.transport import ProtocolError

    def carry(source, target) -> None:
        try:
            while True:
                header, body = source.recv(timeout=None)
                fields = {k: v for k, v in header.items() if k not in ("type", "id", "size", "sha256")}
                target.send(str(header["type"]), str(header.get("id") or ""), body, **fields)
        except (OSError, ConnectionError, ValueError, TimeoutError, ProtocolError):
            pass
        finally:
            source.close()
            target.close()

    back = threading.Thread(target=carry, args=(other, one), daemon=True)
    back.start()
    carry(one, other)
    back.join(timeout=5)


# ------------------------------------------------------------------ in the image (Python 3.13)
def serve_door(home: Path, listen: Tuple[str, int], max_body: int, stopping: Optional[threading.Event] = None,
               ready: Optional[Callable[[int], None]] = None) -> None:
    """The main machine's relay: each agent's handshake on ``listen`` with its own key, then its frames to the
    manager over ``door.sock`` (the module docstring), until ``stopping``. ``ready``: told the port it listens on."""
    from ..distributed.transport import Connection, accept
    from .agent import lookup

    keys = lookup(Path(home))
    stopping = stopping or threading.Event()
    listener = socket.create_server(listen)
    listener.settimeout(1.0)
    if ready is not None:
        ready(listener.getsockname()[1])

    def one(raw: socket.socket) -> None:
        try:
            tls, identity = accept(raw, keys, max_body=max_body)
        except (OSError, ValueError):
            return
        plain = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            plain.connect(str(path(home, "door")))
            _say(plain, {"identity": identity, "peer": tls.peer})
        except OSError:
            plain.close()
            tls.close()
            return
        relay(tls, Connection(plain, peer="manager", max_body=max_body))

    try:
        while not stopping.is_set():
            try:
                raw, _ = listener.accept()
            except socket.timeout:
                continue
            threading.Thread(target=one, args=(raw,), daemon=True).start()
    finally:
        listener.close()


def serve_agent(home: Path, max_body: int, stopping: Optional[threading.Event] = None) -> None:
    """Another machine's relay: on ``agent.sock``, each of its agent's connections to where it says the main
    machine is, with this machine's key (the module docstring), until ``stopping``."""
    from ..distributed.transport import Connection, connect
    from .agent import IDENTITY

    stopping = stopping or threading.Event()
    where = path(home, "agent")
    where.unlink(missing_ok=True)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(where))
    os.chmod(where, 0o600)
    server.listen(8)
    server.settimeout(1.0)

    def one(plain: socket.socket) -> None:
        plain.settimeout(30)
        asked = _line(plain)
        host, port = asked.get("host"), asked.get("port")
        if not isinstance(host, str) or not 0 < len(host) <= 255 or not isinstance(port, int) or \
                isinstance(port, bool) or not 0 < port < 65536:
            _say(plain, {"ok": False, "why": "the relay takes a host and a port"})
            plain.close()
            return
        try:
            name = str(json.loads((Path(home) / "agent" / "agent.json").read_text())["name"])
            key = (Path(home) / "agent" / "key").read_bytes()
            tls = connect((host, port), IDENTITY + name, key, max_body=max_body)
        except (OSError, ValueError, KeyError) as error:
            _say(plain, {"ok": False, "why": f"{type(error).__name__}: {error}"})
            plain.close()
            return
        _say(plain, {"ok": True})
        plain.settimeout(None)
        relay(Connection(plain, peer="agent", max_body=max_body), tls)

    try:
        while not stopping.is_set():
            try:
                plain, _ = server.accept()
            except socket.timeout:
                continue
            threading.Thread(target=one, args=(plain,), daemon=True).start()
    finally:
        server.close()
        where.unlink(missing_ok=True)


# ------------------------------------------------------------------ on the host (any Python)
def connect_through(home: Path, target: Tuple[str, int], max_body: int, timeout: float = 30.0):
    """The agent's connection to the main machine at ``target`` through this machine's relay: a
    ``transport.Connection`` once the relay has completed the handshake there; ConnectionError (with the
    relay's reason) when it has not, OSError when the relay is not running."""
    from ..distributed.transport import Connection

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    try:
        sock.connect(str(path(home, "agent")))
        _say(sock, {"host": str(target[0]), "port": int(target[1])})
        answer = _line(sock)
    except OSError:
        sock.close()
        raise
    if not answer.get("ok"):
        sock.close()
        raise ConnectionError(str(answer.get("why") or "the link's relay did not connect"))
    sock.settimeout(None)
    return Connection(sock, peer=f"{target[0]}:{target[1]}", max_body=max_body)


def serve_through(home: Path, handle: Callable[[object, str], None], known: Callable[[str], Optional[bytes]],
                  max_body: int, stopping: threading.Event) -> threading.Thread:
    """The manager's side of the main machine's relay: ``door.sock``, each connection's first line saying who
    (the relay completed the handshake with that machine's key), handed to ``handle(connection, identity)``
    while ``known`` still holds a key for it (a machine removed since is closed at once)."""
    from ..distributed.transport import Connection

    where = path(home, "door")
    where.unlink(missing_ok=True)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(where))
    os.chmod(where, 0o600)
    server.listen(16)
    server.settimeout(1.0)

    def one(sock: socket.socket) -> None:
        sock.settimeout(30)
        said = _line(sock)
        identity = said.get("identity")
        if not isinstance(identity, str) or not known(identity):
            sock.close()
            return
        sock.settimeout(None)
        handle(Connection(sock, peer=str(said.get("peer") or "")[:80], max_body=max_body), identity)

    def loop() -> None:
        try:
            while not stopping.is_set():
                try:
                    sock, _ = server.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                threading.Thread(target=one, args=(sock,), daemon=True).start()
        finally:
            server.close()

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    return thread


def container(project: str, side: str) -> str:
    """The relay's container's name on this machine."""
    return f"{project}-link-{side}"


def words(cfg: Dict[str, object], home: Path, repo: Path, image: str, side: str, port: int = 0) -> List[str]:
    """``docker run``'s words for ``side``'s relay (the module docstring): the image's Python, the owner's
    checkout's code read-only, as the owner, with the host's network, the keys' folder read-only and the
    sockets' folder; no capability, a read-only root, no new privileges; started again with Docker."""
    owner = cfg.get("owner") or {}
    keys = "agents" if side == "door" else "agent"
    path(home, side)                                         # its folder, the owner's alone
    (Path(home) / keys).mkdir(mode=0o700, exist_ok=True)     # never one Docker would make, root's
    return ["docker", "run", "-d", "--name", container(str(cfg.get("project") or "hbp"), side),
            "--restart", "unless-stopped", "--network", "host", "--user", f"{int(owner['uid'])}:{int(owner['gid'])}",
            "--read-only", "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true",
            "--label", "org.hbp.link=" + side, "-v", f"{Path(repo).resolve()}:{CODE}:ro",
            "-v", f"{Path(home) / keys}:{INSIDE}/{keys}:ro", "-v", f"{Path(home) / FOLDER}:{INSIDE}/{FOLDER}",
            "-w", CODE, "--entrypoint", "python", image, "-m", "brain.console.link", side, "--home", INSIDE,
            *(["--listen", f"127.0.0.1:{int(port)}"] if side == "door" else [])]


def start(cfg: Dict[str, object], home: Path, repo: Path, images: Sequence[str], side: str, port: int = 0,
          run: Callable = subprocess.run) -> str:
    """``side``'s relay started (any earlier one of this machine's removed first), from the first of this
    machine's images that is here; "" when it runs, else why not."""
    run(["docker", "rm", "-f", container(str(cfg.get("project") or "hbp"), side)], capture_output=True)
    for image in images:
        if run(["docker", "image", "inspect", image], capture_output=True).returncode == 0:
            done = run(words(cfg, home, repo, image, side, port), capture_output=True, text=True)
            return "" if done.returncode == 0 else (done.stderr or "").strip()[-300:] or f"docker run ended {done.returncode}"
    return (f"none of this machine's images is here ({', '.join(images) or 'none'}): ./hbp build, then ./hbp up: the "
            f"link's TLS runs in one")


def stop(cfg: Dict[str, object], side: str, run: Callable = subprocess.run) -> None:
    """``side``'s relay stopped and removed."""
    run(["docker", "rm", "-f", container(str(cfg.get("project") or "hbp"), side)], capture_output=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The relay's process in its container (``door`` or ``agent``), until stopped."""
    from .agent import DOOR, MAX_BODY
    from ..distributed.transport import require_psk

    parser = argparse.ArgumentParser(prog="python -m brain.console.link", description=__doc__.splitlines()[0])
    parser.add_argument("side", choices=sorted(SOCKETS))
    parser.add_argument("--home", default=INSIDE)
    parser.add_argument("--listen", default=f"127.0.0.1:{DOOR}")
    args = parser.parse_args(argv)
    require_psk()
    if args.side == "door":
        host, _, port = args.listen.rpartition(":")
        print(f"[link] the agents' link's TLS on {host}:{port}, to the manager", flush=True)
        serve_door(Path(args.home), (host, int(port)), MAX_BODY)
    else:
        print("[link] the agent's link's TLS, for the agent", flush=True)
        serve_agent(Path(args.home), MAX_BODY)
    return 0


if __name__ == "__main__":
    sys.exit(main())
