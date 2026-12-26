"""The robot role: the bridge and its hard safety layer in a process of their own, beside
the life (``./hbp``'s ``robot`` profile, ``deploy/compose.robot.yaml``).

    python -m world.robot.serve --config /etc/hbp/robot/robot.toml --socket /run/hbp-robot/robot.sock \\
        --status /run/hbp-robot/status.json --allow-uid 10001

Before, the bridge and the safety layer ran inside the life's own process
(``--world robot:<config>``): if that process died, only the robot's own deadman stood
between the body and the room. Here they run in the owner's container, from the image's
code (which no self-change reaches), and the life is one client of them, over a Unix
socket only its account may use (``SO_PEERCRED``, ``--allow-uid``; without it, only the
serving account itself, the socket 0600)::

    python live_in_world.py --world robot:/run/hbp-robot/robot.sock ...     # world/robot/remote.py

**In this order, and only in this order:**

1. the driver configuration is read, and **refused without a configured emergency stop**
   (``[estop] source``: where the hardware e-stop is read — ``"sim"`` for the simulated
   body's button, ``"topic"`` for a ROS 2 robot's ``estop`` topic, or the name of the
   input a maker's driver reads; ``estop_problem``) — and, as the in-process bridge does,
   refused when a real body's configuration or its safety file is where the being could
   change it (``safety.check_protected``);
2. the body is connected and **the safety layer started**: the owner's limits sent to the
   driver, its watchdog running (the heartbeat and the e-stop, every 20 ms), the e-stop
   read once — a driver whose e-stop cannot be read (it fails, or ``estop_known`` is
   False: a silent ROS 2 estop topic) is not served;
3. only then is the socket opened and a being accepted. One body is one being: a second
   connection is refused while one is joined.

When the life goes quiet (it restarts, it crashes, its connection drops), nothing more is
needed: the heartbeat lapses and the safety layer stops the body, as it would in process.
A new join takes the body back.

The being speaks the worlds' being protocol (``world/server.py``): ``join`` (its name,
view size, depth) → ``observation`` with the view and depth beside it as binary frames;
``act`` → the next ``observation``; ``rename``; ``leave``. Every observation also carries
the body's name (``body``) and the safety layer's rows since the last (``rows``), which the
life writes into its research record (``RemoteRobot.attach_record``): one writer, as ever.

**Status** (``--status``, for ``./hbp check`` and the container's health check): the
bridge (``starting``, ``accepting``, ``connected``, ``refused``), the safety layer
(``running``), the e-stop (where it is read, whether it is pressed or latched), the driver,
the body, the being, the tick, and the order things started in (``started``).
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import struct
import sys
import threading
import time
import tomllib
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..api import MAX_VIEW, Action
from .bridge import RobotWorld

SOCKET = "/run/hbp-robot/robot.sock"
STATUS = "/run/hbp-robot/status.json"
#: Where a driver's hardware e-stop is read, by its kind: what ``[estop] source`` may say.
ESTOP_SOURCES = {"sim": ("sim",), "ros2": ("topic",)}
PLACEHOLDER = "robot"                    # the body's name in the simulator until a being joins


def estop_problem(config: Dict[str, Any]) -> str:
    """Why a driver configuration has no configured e-stop ("" when it has one)."""
    section = config.get("estop")
    if not isinstance(section, dict) or not str(section.get("source") or "").strip():
        return ("its configuration names no emergency stop: add [estop] source = \"sim\" (the simulated "
                "body's button), \"topic\" (a ROS 2 robot's estop topic) or the input a maker's driver "
                "reads (docs/robot.md) — the body is never served without one")
    kind = str((config.get("driver") or {}).get("kind", "sim"))
    source = str(section["source"]).strip()
    allowed = ESTOP_SOURCES.get(kind)
    if allowed is not None and source not in allowed:
        return f"a {kind} body's e-stop is read from {' or '.join(allowed)}, not {source!r}"
    if kind == "ros2":
        topics = ((config.get("driver") or {}).get("options") or {}).get("topics") or {}
        if "estop" in topics and not str(topics["estop"]).strip():
            return "its e-stop topic is empty ([driver.options.topics] estop)"
    return ""


def read_config(path: Path) -> Dict[str, Any]:
    """The driver configuration at ``path``, parsed."""
    with Path(path).open("rb") as handle:
        return tomllib.load(handle)


class RowRelay:
    """The safety layer's record while the life is away from it: its rows, held until the
    next observation carries them to the life, which writes them (one writer)."""

    def __init__(self, keep: int = 2000):
        self.keep = keep
        self.rows: List[Dict[str, Any]] = []
        self.lock = threading.Lock()

    def write(self, kind: str, data: Dict[str, Any], who: str = "", tick: Optional[int] = None) -> None:
        """Hold one row (the record writer's call), keeping only the newest ``keep``."""
        with self.lock:
            self.rows = (self.rows + [{"kind": kind, "data": data, "who": who, "tick": tick}])[-self.keep:]

    def take(self) -> List[Dict[str, Any]]:
        """The rows held since the last call, for the next observation to carry."""
        with self.lock:
            rows, self.rows = self.rows, []
        return rows


class RobotServer:
    """The bridge and its safety layer, served to one being at a time (module docstring)."""

    def __init__(self, config: Path, socket_path: Path = Path(SOCKET), status: Optional[Path] = Path(STATUS),
                 allow_uid: Optional[int] = None, view: int = 448, log=print, realtime: Optional[bool] = None):
        self.config_path = Path(config)
        self.socket_path = Path(socket_path)
        self.status_path = Path(status) if status else None
        # Without --allow-uid only this serving account may use the body (and the socket is
        # 0600): never anyone who can reach the socket's folder.
        self.open_to = allow_uid
        self.allow_uid = allow_uid if allow_uid is not None else os.getuid()
        self.view = int(view)
        self.log = log
        self.realtime = realtime
        self.started: List[str] = []
        self.state = "starting"
        self.being = ""
        self.refusal = ""
        self.bridge: Optional[RobotWorld] = None
        self.relay = RowRelay()
        self.config: Dict[str, Any] = {}
        self._busy = threading.Lock()
        self._server = None
        self._stop = threading.Event()
        self._status_thread: Optional[threading.Thread] = None

    # -------------------------------------------------------------- starting
    def start(self) -> "RobotServer":
        """Steps 1 and 2: refuse, or connect the body and start its safety layer. The
        socket is not open yet (``serve`` opens it)."""
        self.config = read_config(self.config_path)
        problem = estop_problem(self.config)
        if problem:
            self._refuse(problem)
        try:
            bridge = RobotWorld.from_config(self.config_path, view_size=self.view, record=self.relay,
                                            log=self.log, realtime=self.realtime)
        except (PermissionError, FileNotFoundError, ValueError) as error:
            self._refuse(str(error))
        self.bridge = bridge
        self.started.append("config")
        bridge.start(PLACEHOLDER)                             # the body, and its safety layer
        try:
            bridge.driver.estop()
            known = getattr(bridge.driver, "estop_known", lambda: True)()
        except Exception as error:  # noqa: BLE001 — an e-stop that cannot be read is no e-stop
            bridge.leave(PLACEHOLDER)
            self._refuse(f"its e-stop cannot be read ({type(error).__name__}: {error})")
        if not known:                 # a silent e-stop (no message, or none of late): no body
            bridge.leave(PLACEHOLDER)
            self._refuse("its e-stop cannot be read: the robot has not said whether it is pressed "
                         "(a ROS 2 robot's estop topic must publish at least once a second)")
        alive = bridge.safety._thread is not None and bridge.safety._thread.is_alive()
        if not alive:
            self._refuse("its safety layer did not start")
        self.started.append("safety")
        self.write_status()
        self._status_thread = threading.Thread(target=self._keep_status, name="robot-status", daemon=True)
        self._status_thread.start()
        return self

    def _refuse(self, why: str) -> None:
        self.state, self.refusal = "refused", why
        self.write_status()
        raise SystemExit(f"[robot] not serving the body: {why}")

    # -------------------------------------------------------------- serving
    def serve(self, ready: Optional[threading.Event] = None) -> None:
        """Step 3: open the socket (only now) and serve beings until stopped."""
        from websockets.sync.server import unix_serve

        if self.bridge is None or "safety" not in self.started:
            raise RuntimeError("the safety layer is not running: start() first")
        if self.socket_path.exists() or self.socket_path.is_symlink():
            self.socket_path.unlink()
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        with unix_serve(self._session, str(self.socket_path), max_size=None) as server:
            self._server = server
            # Who may use it: SO_PEERCRED decides; without --allow-uid, the socket is this account's alone.
            os.chmod(self.socket_path, 0o666 if self.open_to is not None else 0o600)
            self.state = "accepting"
            self.started.append("accepting")
            self.write_status()
            self.log(f"[robot] the body's bridge is served at {self.socket_path} (safety layer running, "
                     f"e-stop: {self.estop_source()})")
            if ready is not None:
                ready.set()
            server.serve_forever()

    def stop(self) -> None:
        """Stop serving: shut the socket's server, end the bridge's life in the body (stopping it) and
        write the status."""
        self._stop.set()
        if self._server is not None:
            self._server.shutdown()
        if self.bridge is not None:
            self.bridge.leave(self.bridge.name or PLACEHOLDER)
        self.state = "stopped"
        self.write_status()

    def _peer_uid(self, connection) -> Optional[int]:
        try:
            raw = connection.socket.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
            return struct.unpack("3i", raw)[1]                     # struct ucred: pid, uid, gid
        except (OSError, AttributeError):
            return None

    def _refuse_connection(self, connection, why: str) -> None:
        """Its first message answered with ``why``, and nothing more."""
        try:
            connection.recv(timeout=10)
            connection.send(json.dumps({"type": "error", "error": why}))
        except Exception:  # noqa: BLE001 — a peer that left: nothing to tell
            pass

    def _session(self, connection) -> None:
        """One connection: refused unless it comes from the allowed account and no other being is
        joined; otherwise served until it ends, and the body is free again."""
        if self._peer_uid(connection) != self.allow_uid:
            self._refuse_connection(connection, "only the life's account may use its body")
            return
        if not self._busy.acquire(blocking=False):
            self._refuse_connection(connection, "one body is one being: it is in use")
            return
        try:
            self._converse(connection)
        finally:
            self.being = ""
            self.state = "accepting" if not self._stop.is_set() else "stopped"
            self.write_status()
            self._busy.release()

    def _converse(self, connection) -> None:
        """Serve one being's messages until it leaves or its connection closes: ``join`` (answered with
        an error when it names a body other than the robot's), ``act`` and ``rename``; any other message
        is answered with an error."""
        bridge = self.bridge
        from websockets.exceptions import ConnectionClosed

        try:
            for raw in connection:
                message = json.loads(raw)
                kind = message.get("type")
                if kind == "join":
                    name = str(message.get("name") or "")
                    wanted = message.get("body")
                    if wanted and bridge.body_spec is not None and str(wanted) != bridge.body_spec.name:
                        connection.send(json.dumps({"type": "error", "error": (
                            f"this body is {bridge.body_spec.name}, not {wanted}: the life's --body must "
                            f"name the robot's body")}))
                        continue
                    try:
                        self._fit(message)
                    except ValueError as error:
                        connection.send(json.dumps({"type": "error", "error": str(error)}))
                        continue
                    obs = bridge.join(name, kind=str(message.get("kind") or "being"))
                    self.being, self.state = name, "connected"
                    self.write_status()
                    self._send(connection, obs)
                elif kind == "act":
                    obs = bridge.act(self.being, Action.from_dict(_known(Action, message.get("action") or {})))
                    self._send(connection, obs)
                elif kind == "rename":
                    new = str(message.get("name") or "")
                    bridge.rename(self.being, new)
                    self.being = new
                    connection.send(json.dumps({"type": "renamed", "name": new}))
                elif kind == "leave":
                    break                    # the body stays, stopped by the heartbeat's lapse
                else:
                    connection.send(json.dumps({"type": "error", "error": f"unknown message {kind!r}"}))
        except ConnectionClosed:
            pass

    def _fit(self, join: Dict[str, Any]) -> None:
        """The being's view and depth, as it asks for them; ValueError for a view that is not a
        whole number of pixels up to ``MAX_VIEW``."""
        bridge = self.bridge
        size = join.get("view") or 0
        if isinstance(size, bool) or not isinstance(size, int) or not 0 <= size <= MAX_VIEW:
            raise ValueError(f"view is a whole number of pixels up to {MAX_VIEW}, not {size!r}")
        if size != bridge.view_size:
            bridge.view_size = size
            driver = bridge.driver
            if getattr(driver, "simulated", False) and hasattr(driver, "view"):
                driver.view = size
                setter = getattr(getattr(driver, "world", None), "set_view", None)
                if setter is not None and getattr(driver, "agent_name", None):
                    setter(driver.agent_name, size)
        bridge.depth = bool(join.get("depth"))
        bridge.want_audio = bool(join.get("audio", bridge.want_audio))

    def _send(self, connection, obs) -> None:
        message = {"type": "observation", "observation": obs.to_dict(), "view": obs.view is not None,
                   "depth": obs.depth is not None, "frames": 0,
                   "body": self.bridge.body_spec.name if self.bridge.body_spec is not None else "",
                   "rows": self.relay.take()}
        connection.send(json.dumps(message))
        if obs.view is not None:
            connection.send(bytes(obs.view))
        if obs.depth is not None:
            connection.send(bytes(obs.depth))

    # -------------------------------------------------------------- status
    def estop_source(self) -> str:
        """Where the configuration says the hardware e-stop is read (``[estop] source``)."""
        return str((self.config.get("estop") or {}).get("source") or "")

    def status(self) -> Dict[str, Any]:
        """What the status file says (the module docstring's **Status**)."""
        safety = self.bridge.safety.status() if self.bridge is not None else {}
        thread = self.bridge.safety._thread if self.bridge is not None else None
        driver = (self.config.get("driver") or {}).get("kind", "")
        return {"bridge": self.state, "refused": self.refusal, "started": list(self.started),
                "safety": "running" if thread is not None and thread.is_alive() else "stopped",
                "estop": {"source": self.estop_source(), "pressed": bool(safety.get("estop_held")),
                          "latched": bool(safety.get("estop")), "configured": bool(self.estop_source())},
                "heartbeat_lost": bool(safety.get("heartbeat_lost")), "holds": safety.get("holds", {}),
                "driver": driver, "simulated": bool(getattr(getattr(self.bridge, "driver", None), "simulated", False)),
                "body": self.bridge.body_spec.name if self.bridge is not None and self.bridge.body_spec else "",
                "being": self.being, "tick": self.bridge.tick if self.bridge is not None else 0,
                "socket": str(self.socket_path), "updated": round(time.time(), 3)}

    def write_status(self) -> None:
        """Write the status file, all at once (a temporary file renamed over it); a failure is logged,
        not raised."""
        if self.status_path is None:
            return
        try:
            self.status_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.status_path.with_name(f".{self.status_path.name}.{os.getpid()}")
            temporary.write_text(json.dumps(self.status(), indent=1, default=str))
            os.chmod(temporary, 0o644)
            os.replace(temporary, self.status_path)
        except OSError as error:
            self.log(f"[robot] status not written: {error}")

    def _keep_status(self) -> None:
        while not self._stop.wait(1.0):
            self.write_status()


def _known(kind, data: Dict[str, Any]) -> Dict[str, Any]:
    """The fields ``kind`` takes (a newer life may send more)."""
    fields = kind.__dataclass_fields__
    return {k: v for k, v in data.items() if k in fields}


def build_parser() -> argparse.ArgumentParser:
    """The command line's options."""
    parser = argparse.ArgumentParser(prog="python -m world.robot.serve", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, required=True, help="the driver configuration (docs/robot.md)")
    parser.add_argument("--socket", type=Path, default=Path(SOCKET), help=f"where to serve it (default {SOCKET})")
    parser.add_argument("--status", type=Path, default=Path(STATUS), help=f"its status file (default {STATUS})")
    parser.add_argument("--allow-uid", type=int, default=None,
                        help="the only account that may use it (the life's; deploy passes it); without it, "
                             "only this serving account may, and the socket is 0600")
    parser.add_argument("--view", type=int, default=448,
                        help="the camera's view before a being asks (default 448, the presets' eye)")
    parser.add_argument("--check", action="store_true",
                        help="only say whether the configuration would be served (its e-stop, its safety file)")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Run the robot role. With ``--check``, only say whether the configuration would be served (exit 2
    when not); else start, serve until SIGTERM and stop. Exits 2 when the body is refused."""
    args = build_parser().parse_args(argv)
    if args.check:
        problem = estop_problem(read_config(args.config))
        print(problem or f"ok: its e-stop is read from {read_config(args.config)['estop']['source']}")
        return 2 if problem else 0
    server = RobotServer(args.config, args.socket, args.status, args.allow_uid, args.view)
    try:
        server.start()
    except SystemExit as refused:
        print(refused, file=sys.stderr)
        return 2
    signal.signal(signal.SIGTERM, lambda *_: threading.Thread(target=server.stop, daemon=True).start())
    try:
        server.serve()
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
