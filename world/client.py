"""``RemoteWorld``: the ``WorldClient`` contract over the world server's socket.

    from world.client import RemoteWorld
    world = RemoteWorld("ws://spark-or-pc:8800/ws", view_size=224)
    obs = world.join("Ada")
    obs = world.act("Ada", Action(forward=1.0))

Each body joined through it gets its own connection. ``act`` blocks until the server
has applied the action and stepped (real time: the next tick; lockstep: once every
connected being has acted). Needs the ``websockets`` package.

A being joins with the life's token (``world/join_tokens.py``): ``token``, else the file
``token_file`` (a copy of the world's ``world/.being-token``), else ``$WORLD_BEING_TOKEN``,
else this PC's own worlds' being tokens; each is tried in turn until one is taken.
"""

from __future__ import annotations

import json
from typing import Dict, Optional

from .api import Action, Observation, WorldClient
from .join_tokens import TokenRefused, being_tokens, refused_for_token


def attach_frames(obs: Observation, frames) -> None:
    """Give each ``Media`` that has a ``frame_size`` its frame bytes, in order (API 2)."""
    frames = [f.encode("latin-1") if isinstance(f, str) else bytes(f) for f in frames]
    for media in obs.media:
        if media.frame_size and frames:
            media.frame = frames.pop(0)


def join_extras(depth: bool, sensors) -> Dict[str, object]:
    """API 3 additions to a join: ask for depth beside the view, and say which body's
    sensors it has (a name from ``world/sensors.py`` or a sensors section). Nothing when
    neither is asked for, so an old world sees the join it always saw."""
    extra: Dict[str, object] = {}
    if depth:
        extra["depth"] = True
    if sensors:
        extra["sensors"] = sensors.to_dict() if hasattr(sensors, "to_dict") else sensors
    return extra


def receive_depth(message: Dict[str, object], recv) -> Optional[bytes]:
    """The depth bytes that follow the view when the observation says so (API 3)."""
    if not message.get("depth"):
        return None
    raw = recv()
    return raw.encode("latin-1") if isinstance(raw, str) else bytes(raw)


class RemoteWorld(WorldClient):
    """``media_size``: the size of the film frames it asks for while watching a screen
    (API 2; default: its view size, else 224; 0 for none). ``depth``: ask for a depth
    image aligned with the view (API 3); ``sensors``: the body's sensors (a name in
    ``world/sensors.py``, or a sensors section)."""

    def __init__(self, url: str = "ws://127.0.0.1:8800/ws", view_size: int = 0, timeout: float = 30.0,
                 media_size: Optional[int] = None, body: Optional[str] = None, token: str = "",
                 token_file=None, depth: bool = False, sensors=None):
        self.url = url
        self.token, self.token_file = token, token_file
        self.body = body                     # API 3: the body a being joins in (world/bodies/)
        self.view_size = view_size
        self.media_size = (view_size or 224) if media_size is None else int(media_size)
        self.timeout = timeout
        self.depth = bool(depth)
        self.sensors = sensors
        self._sockets: Dict[str, object] = {}

    def _receive(self, name: str) -> Observation:
        """Wait on ``name``'s connection for its next observation, with the binary messages
        that follow it (the view, the depth, any film frames); other messages are passed over.
        A refused token raises ``TokenRefused``, any other error from the world RuntimeError."""
        socket = self._sockets[name]
        while True:
            message = json.loads(socket.recv(timeout=self.timeout), strict=False)
            if message.get("type") == "error":
                raise (TokenRefused if refused_for_token(message) else RuntimeError)(message.get("error"))
            if message.get("type") == "observation":
                view: Optional[bytes] = None
                if message.get("view"):
                    view = socket.recv(timeout=self.timeout)
                    if isinstance(view, str):
                        view = view.encode("latin-1")
                depth = receive_depth(message, lambda: socket.recv(timeout=self.timeout))
                obs = Observation.from_dict(message["observation"], view=view, depth=depth)
                attach_frames(obs, [socket.recv(timeout=self.timeout) for _ in range(int(message.get("frames") or 0))])
                return obs

    def join(self, name: str, kind: str = "being", unnamed: bool = False) -> Observation:
        """Open a connection for ``name`` and join it as ``kind`` (``unnamed``: the name is
        only a handle), offering the life's tokens one at a time (see the module) until one is
        taken; returns its first observation. A connection already open for ``name`` is left
        first."""
        from websockets.sync.client import connect

        if name in self._sockets:
            self.leave(name)
        # Entered as a context manager (newer websockets insist); closed in leave().
        socket = connect(self.url, open_timeout=self.timeout, max_size=None).__enter__()
        self._sockets[name] = socket
        message = {"type": "join", "name": name, "kind": kind, "view": self.view_size,
                   "media": self.media_size, **join_extras(self.depth, self.sensors)}
        if unnamed:
            message["unnamed"] = True        # a handle, not a name: no one calls it this
        if self.body and kind == "being":
            message["body"] = self.body
        tokens = being_tokens(self.token, self.token_file) or [""]
        for i, token in enumerate(tokens):
            if token:
                message["token"] = token
            socket.send(json.dumps(message))
            try:
                return self._receive(name)
            except TokenRefused:
                if i == len(tokens) - 1:
                    raise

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
        """Send ``name``'s action and wait for the observation after the world has applied it."""
        self._sockets[name].send(json.dumps({"type": "act", "action": action.to_dict()}))
        return self._receive(name)

    def leave(self, name: str) -> None:
        """Take ``name``'s body out of the world and close its connection (nothing when it has
        none)."""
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
