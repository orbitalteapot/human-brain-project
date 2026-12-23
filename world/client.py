"""``RemoteWorld``: the ``WorldClient`` contract over the world server's socket.

    from world.client import RemoteWorld
    world = RemoteWorld("ws://spark-or-pc:8800/ws", view_size=224)
    obs = world.join("Ada")
    obs = world.act("Ada", Action(forward=1.0))

Each body joined through it gets its own connection. ``act`` blocks until the server
has applied the action and stepped (real time: the next tick; lockstep: once every
connected being has acted). Needs the ``websockets`` package.
"""

from __future__ import annotations

import json
from typing import Dict, Optional

from .api import Action, Observation, WorldClient


class RemoteWorld(WorldClient):
    def __init__(self, url: str = "ws://127.0.0.1:8800/ws", view_size: int = 0, timeout: float = 30.0):
        self.url = url
        self.view_size = view_size
        self.timeout = timeout
        self._sockets: Dict[str, object] = {}

    def _receive(self, name: str) -> Observation:
        socket = self._sockets[name]
        while True:
            message = json.loads(socket.recv(timeout=self.timeout), strict=False)
            if message.get("type") == "error":
                raise RuntimeError(message.get("error"))
            if message.get("type") == "observation":
                view: Optional[bytes] = None
                if message.get("view"):
                    view = socket.recv(timeout=self.timeout)
                    if isinstance(view, str):
                        view = view.encode("latin-1")
                return Observation.from_dict(message["observation"], view=view)

    def join(self, name: str, kind: str = "being", unnamed: bool = False) -> Observation:
        from websockets.sync.client import connect

        if name in self._sockets:
            self.leave(name)
        # Entered as a context manager (newer websockets insist); closed in leave().
        socket = connect(self.url, open_timeout=self.timeout, max_size=None).__enter__()
        self._sockets[name] = socket
        message = {"type": "join", "name": name, "kind": kind, "view": self.view_size}
        if unnamed:
            message["unnamed"] = True        # a handle, not a name: no one calls it this
        socket.send(json.dumps(message))
        return self._receive(name)

    def rename(self, name: str, new: str) -> None:
        """It was given a name: the world calls it ``new`` from now on."""
        socket = self._sockets[name]
        socket.send(json.dumps({"type": "rename", "name": new}))
        while True:
            message = json.loads(socket.recv(timeout=self.timeout), strict=False)
            if message.get("type") == "error":
                raise RuntimeError(message.get("error"))
            if message.get("type") == "renamed":
                self._sockets[new] = self._sockets.pop(name)
                return

    def act(self, name: str, action: Action) -> Observation:
        self._sockets[name].send(json.dumps({"type": "act", "action": action.to_dict()}))
        return self._receive(name)

    def leave(self, name: str) -> None:
        socket = self._sockets.pop(name, None)
        if socket is None:
            return
        try:
            socket.send(json.dumps({"type": "leave"}))
        finally:
            socket.close()

    def disconnect(self, name: str) -> None:
        """Drop the connection but leave the body in the world (overnight, say)."""
        socket = self._sockets.pop(name, None)
        if socket is not None:
            socket.close()
