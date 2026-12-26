"""The life's side of the robot role: its body's bridge and safety layer served beside it.

    python live_in_world.py --world robot:/run/hbp-robot/robot.sock ...

``RemoteRobot`` is a ``WorldClient`` over the Unix socket the robot role serves
(``serve.py``): the worlds' being protocol, the view and depth as binary frames after each
observation. The body is the robot's (``body``: what the life's ``--body`` names, checked by
the bridge on joining); the safety layer's rows come with each observation and are written
into the life's research record here (``attach_record``), so the record keeps one writer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..api import Action, Observation, WorldClient


def is_served(spec: str) -> bool:
    """Whether ``robot:<spec>`` names the robot role's socket (rather than a driver
    configuration to run in this process): a ``.sock`` path, or a socket that is there."""
    path = Path(spec)
    if spec.endswith(".sock"):
        return True
    try:
        import stat

        return stat.S_ISSOCK(path.stat().st_mode)
    except OSError:
        return False


class RemoteRobot(WorldClient):
    """``path``: the robot role's socket; ``view_size``, ``depth``: what it asks of the
    camera; ``body``: the body it lives in (the robot's)."""

    def __init__(self, path: str, view_size: int = 0, depth: bool = False, audio: bool = False,
                 body: Optional[str] = None, timeout: float = 60.0, log=print):
        self.path = str(path)
        self.view_size = int(view_size)
        self.depth = bool(depth)
        self.audio = bool(audio)
        self.body = body
        self.timeout = float(timeout)
        self.log = log
        self.record = None
        self.rows_written = 0
        self._socket = None
        self.name: Optional[str] = None

    def attach_record(self, record) -> None:
        """The life's research record (or its capture): the safety layer's rows go there."""
        self.record = record

    def _write_rows(self, rows: List[Dict[str, Any]]) -> None:
        if not rows or self.record is None:
            return
        from .safety import write_row

        for row in rows:
            write_row(self.record, row.get("kind", "safety"), row.get("data") or {}, tick=row.get("tick"),
                      who=row.get("who", ""), log=self.log)
            self.rows_written += 1

    def _receive(self) -> Observation:
        while True:
            raw = self._socket.recv(timeout=self.timeout)
            message = json.loads(raw)
            if message.get("type") == "error":
                raise RuntimeError(f"the robot's bridge: {message.get('error')}")
            if message.get("type") != "observation":
                continue
            view = bytes(self._socket.recv(timeout=self.timeout)) if message.get("view") else None
            depth = bytes(self._socket.recv(timeout=self.timeout)) if message.get("depth") else None
            if message.get("body") and not self.body:
                self.body = str(message["body"])
            self._write_rows(message.get("rows") or [])
            return Observation.from_dict(message["observation"], view=view, depth=depth)

    def join(self, name: str, kind: str = "being", unnamed: bool = False) -> Observation:
        from websockets.sync.client import unix_connect

        if self._socket is not None:
            self.disconnect(name)
        self._socket = unix_connect(self.path, open_timeout=self.timeout, max_size=None).__enter__()
        message = {"type": "join", "name": name, "kind": kind, "view": self.view_size, "depth": self.depth,
                   "audio": self.audio}
        if self.body:
            message["body"] = self.body
        self._socket.send(json.dumps(message))
        self.name = name
        return self._receive()

    def act(self, name: str, action: Action) -> Observation:
        self._socket.send(json.dumps({"type": "act", "action": action.to_dict()}))
        return self._receive()

    def rename(self, name: str, new: str) -> None:
        self._socket.send(json.dumps({"type": "rename", "name": new}))
        while True:
            message = json.loads(self._socket.recv(timeout=self.timeout))
            if message.get("type") == "error":
                raise RuntimeError(f"the robot's bridge: {message.get('error')}")
            if message.get("type") == "renamed":
                self.name = new
                return

    def leave(self, name: str) -> None:
        if self._socket is None:
            return
        try:
            self._socket.send(json.dumps({"type": "leave"}))
        finally:
            self.disconnect(name)

    def disconnect(self, name: str) -> None:
        socket, self._socket = self._socket, None
        if socket is not None:
            socket.close()
