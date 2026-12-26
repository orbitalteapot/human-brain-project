"""``RealisticWorld``: the ``WorldClient`` contract over the world server protocol.

The realistic world (``world/realistic/``, a Godot project on a separate PC) speaks the
reference world server's protocol (``world/server.py``), so a being's body uses it exactly
like any other world::

    from world.realistic_client import RealisticWorld
    world = RealisticWorld("ws://worldpc:8800/ws", view_size=224)
    obs = world.join("Ada")                    # Observation (with .view RGB bytes when rendered)
    obs = world.act("Ada", Action(forward=1.0))
    world.leave("Ada")

It works against the reference server too. On top of the plain protocol it keeps a body
connected: a dropped connection or a silent server is met by reconnecting and joining
again with the same name (the server keeps a being's body while it is away). An act is
applied once, never twice: the join names this client's ``run`` and each act carries a
number (``seq``), and a world that says which of them it applied last (``acted`` beside
``run`` in an observation: the reference server does) is sent an act again only when it
never applied it; with a world that does not say, an act that went out is not sent
again (the join's own observation answers it: at most once). A request that could not be
sent at all is sent once more. ``timeout`` bounds every wait.

The realistic world's extensions (ignored by the reference server, never sent to a being's
own connection) are reached through a separate admin connection: ``hello``, ``scenario``,
``scenario_result``, ``ask``, ``advance``, ``snapshot``, ``set_time``, ``log``, ``say_as``,
``mark``, ``cover_mirror``, ``place``, ``needs``, ``household`` (the household file as
the world loaded it), and (API 2) ``control`` (the television's and the radio's remote)
and ``catalogue``. A being with no name yet joins
with ``unnamed=True`` and is given one with ``rename``. ``audio=True`` asks for the
owner's voice as sound: PCM16
chunks heard by a body arrive in ``world.audio[name]`` as ``(meta, bytes)``.

Admin calls need the world's admin token (``hello`` excepted). The realistic world makes
one when it starts without ``--admin-token`` and writes it, readable only by the owner,
to ``world/realistic/.admin-token`` on the world PC (``--admin-token-file`` elsewhere).
``admin_token=None`` (the default) takes ``admin_token_file`` if given, else
``$WORLD_ADMIN_TOKEN``, else that file when this runs on the world PC; give it
explicitly from anywhere else (``admin_token_from``). A being does not need it.

Joining as the being needs the life's token (``world/join_tokens.py``): the world's being
token (``world/realistic/.being-token`` on the world PC; the life keeps a copy:
``being_token_file`` or ``$WORLD_BEING_TOKEN``) or the admin token. The tokens are tried
in that order, then this PC's own worlds' being tokens; the one the world takes is used
again when the body reconnects.

API 2: a being asks for film frames with ``media_size`` (default: its view size, else
224); they arrive as ``Media.frame`` (one binary frame per ``Media`` with a
``frame_size``, after the view; the message says how many in ``"frames"``).

API 3: ``depth=True`` asks for a depth image aligned with the view (``Observation.depth``:
uint16 millimetres, 0 = no reading; one binary frame right after the view, the message
saying ``"depth": true``); ``sensors`` names the body's sensors (``world/sensors.py``:
``ideal``, ``current``, ``optimus_like``, or a sensors section), sent with the join. A
world that knows neither ignores both; a client that asks for neither gets nothing new.

Protocol (JSON text frames; one binary frame with the view after an observation that has one)::

    -> {"type": "join", "name": "Ada", "kind": "being", "view": 224}
    <- {"type": "observation", "observation": {...}, "view": true}   then 224*224*3 RGB bytes
    -> {"type": "act", "action": {...}}
    <- {"type": "observation", ...}        after the tick that applied the action
    -> {"type": "leave"}
    <- {"type": "error", "error": "..."}   for a bad request

Needs the ``websockets`` package (``pip install websockets``).
"""

from __future__ import annotations

import itertools
import json
import os
import secrets
import time
from dataclasses import fields
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .api import VERBS, Action, Body, Contact, Heard, Media, Observation, Seen, Sound, WorldClient
from .client import attach_frames, join_extras, receive_depth
from .join_tokens import refused_for_token

DEFAULT_PORT = 8800
TOKEN_FILE = Path(__file__).resolve().parent / "realistic" / ".admin-token"


#: Where the brain's side may be given the world's admin token instead of a file.
TOKEN_ENV = "WORLD_ADMIN_TOKEN"
#: An older name for the same variable, still read.
_OLD_TOKEN_ENV = "HBP_WORLD_ADMIN_TOKEN"


def admin_token_from(path: Optional[os.PathLike] = None, token: str = "") -> str:
    """The admin token: ``token`` if given; else the file at ``path`` if one is named (an
    owner-only copy of the world's token, ``--admin-token-file``; it must be readable);
    else ``$WORLD_ADMIN_TOKEN``; else the world PC's own token file
    (``world/realistic/.admin-token``); "" if none of them has one."""
    if token:
        return token.strip()
    if path:
        return Path(path).expanduser().read_text(encoding="utf-8").strip()
    for name in (TOKEN_ENV, _OLD_TOKEN_ENV):
        if os.environ.get(name, "").strip():
            return os.environ[name].strip()
    try:
        return TOKEN_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def normalize_url(url: str) -> str:
    """``worldpc``, ``worldpc:8800`` or ``ws://worldpc:8800`` -> ``ws://worldpc:8800/ws``."""
    url = url.strip()
    if "://" not in url:
        url = "ws://" + url
    scheme, rest = url.split("://", 1)
    host, _, path = rest.partition("/")
    if ":" not in host.rsplit("]", 1)[-1]:
        host = f"{host}:{DEFAULT_PORT}"
    return f"{scheme}://{host}/{path or 'ws'}"


def _keep(cls, data: Dict[str, Any]) -> Dict[str, Any]:
    names = {f.name for f in fields(cls)}
    return {k: v for k, v in data.items() if k in names}


def observation_from(data: Dict[str, Any], view: Optional[bytes] = None,
                     depth: Optional[bytes] = None) -> Observation:
    """An Observation from the wire, tolerating fields a newer world may add."""
    data = _keep(Observation, data)
    data["seen"] = [_keep(Seen, s) for s in data.get("seen", [])]
    data["heard"] = [_keep(Heard, h) for h in data.get("heard", [])]
    data["sounds"] = [_keep(Sound, s) for s in data.get("sounds", [])]
    data["body"] = _keep(Body, data.get("body", {}))
    data["body"]["contacts"] = [_keep(Contact, c) for c in data["body"].get("contacts", [])]
    data["media"] = [_keep(Media, m) for m in data.get("media", [])]
    return Observation.from_dict(data, view=view, depth=depth)


class WorldError(RuntimeError):
    """The world refused a request (unknown verb, join first, ...)."""


class WorldTokenRefused(WorldError):
    """The world refused a join for its token (``world/join_tokens.py``)."""


class RealisticWorld(WorldClient):
    """The ``WorldClient`` contract over a world server's socket, kept connected (see the
    module): a connection for each body joined, and one admin connection for the world's
    extensions. ``reconnect``: join again after a dropped connection, up to ``retries`` times,
    waiting ``backoff`` seconds, doubled each time; ``audio``: ask for the owner's voice as
    sound. ``depth``, ``sensors``, ``media_size`` and ``body`` are as
    ``world.client.RemoteWorld``'s; the tokens are the module's."""

    def __init__(self, url: str = "ws://127.0.0.1:8800/ws", view_size: int = 0, timeout: float = 30.0,
                 reconnect: bool = True, retries: int = 5, backoff: float = 0.5, audio: bool = False,
                 admin_token: Optional[str] = None, media_size: Optional[int] = None,
                 admin_token_file: Optional[os.PathLike] = None, body: Optional[str] = None,
                 being_token: Optional[str] = None, being_token_file: Optional[os.PathLike] = None,
                 depth: bool = False, sensors=None):
        self.url = normalize_url(url)
        self.being_token = being_token or ""
        self.being_token_file = being_token_file
        self._joined_with: Optional[str] = None   # the token the world took for a being
        self.body = body                      # API 3: the body a being joins in (world/bodies/)
        self.view_size = int(view_size)
        self.timeout = float(timeout)
        self.reconnect = reconnect
        self.retries = int(retries)
        self.backoff = float(backoff)
        self.want_audio = audio
        self.depth = bool(depth)              # API 3: a depth image beside the view
        self.sensors = sensors                # API 3: the body's sensors (world/sensors.py)
        self.media_size = (self.view_size or 224) if media_size is None else int(media_size)
        self.admin_token = admin_token_from(admin_token_file) if admin_token is None else admin_token
        self._sockets: Dict[str, Any] = {}
        self._kinds: Dict[str, str] = {}
        self._unnamed: set = set()            # joined by a handle: it has no name yet
        self._admin = None
        self._ids = itertools.count(1)
        self._seq = itertools.count(1)        # each act's number (``seq``) in this client's run
        self._run = secrets.token_hex(8)
        self._acted: Dict[str, Optional[int]] = {}   # the last act the world says it applied
        self.audio: Dict[str, List[Tuple[Dict[str, Any], bytes]]] = {}
        self.reconnects = 0

    # ------------------------------------------------------------ connection --
    def _connect(self):
        try:
            from websockets.sync.client import connect
        except ImportError as error:                       # pragma: no cover - environment
            raise ImportError("the realistic world needs the 'websockets' package: pip install websockets") from error
        # Entered as a context manager (newer websockets insist); closed by _close().
        return connect(self.url, open_timeout=self.timeout, close_timeout=2.0, max_size=None).__enter__()

    @staticmethod
    def _close(socket) -> None:
        try:
            socket.close()
        except Exception:
            pass

    def _receive(self, name: str) -> Observation:
        """Wait on ``name``'s connection for its next observation, with the binary messages
        that follow it (the view, the depth, any film frames). Sound that comes first is kept
        in ``audio``; a stray binary message is passed over. An error from the world raises
        ``WorldTokenRefused`` when it is about the token, else ``WorldError``."""
        socket = self._sockets[name]
        while True:
            raw = socket.recv(timeout=self.timeout)
            if isinstance(raw, (bytes, bytearray)):
                continue                                   # a stray binary frame: not ours to read
            message = json.loads(raw, strict=False)
            kind = message.get("type")
            if kind == "error":
                raise (WorldTokenRefused if refused_for_token(message) else WorldError)(
                    message.get("error", "error"))
            if kind == "audio":
                pcm = socket.recv(timeout=self.timeout)
                if isinstance(pcm, str):
                    pcm = pcm.encode("latin-1")
                self.audio.setdefault(name, []).append((message, bytes(pcm)))
                continue
            if kind == "observation":
                acted = message.get("acted")
                ours = message.get("run") == self._run and isinstance(acted, int) and not isinstance(acted, bool)
                self._acted[name] = acted if ours else None
                view: Optional[bytes] = None
                if message.get("view"):
                    view = socket.recv(timeout=self.timeout)
                    if isinstance(view, str):
                        view = view.encode("latin-1")
                    view = bytes(view)
                depth = receive_depth(message, lambda: socket.recv(timeout=self.timeout))
                obs = observation_from(message["observation"], view=view, depth=depth)
                frames = []
                for _ in range(int(message.get("frames") or 0)):
                    raw = socket.recv(timeout=self.timeout)
                    frames.append(raw.encode("latin-1") if isinstance(raw, str) else bytes(raw))
                attach_frames(obs, frames)
                return obs

    def _join_message(self, name: str, kind: str, token: str = "") -> str:
        message = {"type": "join", "name": name, "kind": kind, "view": self.view_size, "media": self.media_size,
                   "run": self._run, **join_extras(self.depth, self.sensors)}
        if self.want_audio:
            message["audio"] = True
        if name in self._unnamed:
            message["unnamed"] = True
        if self.body and kind == "being":
            message["body"] = self.body
        if token:
            message["token"] = token
        return json.dumps(message)

    def _tokens(self, kind: str) -> List[str]:
        from .join_tokens import being_tokens, visitor_tokens

        if kind == "being":
            found = being_tokens(self.being_token, self.being_token_file, self.admin_token or "")
        else:
            found = visitor_tokens(admin_token=self.admin_token or "")
        if self._joined_with in found:
            found.remove(self._joined_with)
            found.insert(0, self._joined_with)
        return found or [""]

    def _join_on(self, socket, name: str, kind: str) -> Observation:
        """Join on ``socket``, trying each token the world might take (in order)."""
        tokens = self._tokens(kind)
        for i, token in enumerate(tokens):
            socket.send(self._join_message(name, kind, token))
            try:
                obs = self._receive(name)
            except WorldTokenRefused:
                if i == len(tokens) - 1:
                    raise
                continue
            self._joined_with = token or None
            return obs
        raise WorldTokenRefused("no token was taken")

    def _rejoin(self, name: str, again: bool = True) -> Observation:
        """Connect (again) and take the body back: the world keeps a being's body while away."""
        last: Optional[BaseException] = None
        for attempt in range(max(1, self.retries)):
            old = self._sockets.pop(name, None)
            if old is not None:
                self._close(old)
            try:
                socket = self._connect()
                self._sockets[name] = socket
                obs = self._join_on(socket, name, self._kinds.get(name, "being"))
                self.reconnects += int(again)
                return obs
            except WorldError:
                raise
            except Exception as error:                     # OSError, ConnectionClosed, TimeoutError
                last = error
                time.sleep(self.backoff * (2 ** attempt))
        raise ConnectionError(f"could not reach the world at {self.url}: {last}")

    def _request(self, name: str, payload: str, seq: Optional[int] = None) -> Observation:
        """Send ``payload`` (act number ``seq``) on ``name``'s connection and return the
        observation that answers it. When the connection fails, join again, and send it again
        only if the world cannot have applied it: never sent, or the world says the last act it
        applied is an earlier one. Otherwise the join's observation answers it (see the
        module: an act is never applied twice)."""
        sent = False
        try:
            self._sockets[name].send(payload)
            sent = True
            return self._receive(name)
        except WorldError:
            raise
        except Exception:
            if not self.reconnect:
                raise
            obs = self._rejoin(name)
            acted = self._acted.get(name)
            if sent and (seq is None or acted is None or acted >= seq):
                return obs                                 # applied, or it may have been: never twice
            self._sockets[name].send(payload)
            return self._receive(name)

    # --------------------------------------------------------- WorldClient --
    def join(self, name: str, kind: str = "being", unnamed: bool = False) -> Observation:
        """``unnamed``: a being with no name yet joins by a handle no one calls it by;
        ``rename`` gives it its name once it has one."""
        if name in self._sockets:
            self.disconnect(name)
        self._kinds[name] = kind
        if unnamed and kind == "being":
            self._unnamed.add(name)
        else:
            self._unnamed.discard(name)
        if not self.reconnect:
            socket = self._connect()
            self._sockets[name] = socket
            return self._join_on(socket, name, kind)
        return self._rejoin(name, again=False)

    def act(self, name: str, action: Action) -> Observation:
        """Send ``name``'s action and wait for the observation after the world applied it
        (joining again first when the connection dropped). Raises ValueError for a verb the
        API does not have."""
        if action.verb not in VERBS:
            raise ValueError(f"unknown verb {action.verb!r}; one of {VERBS}")
        if name not in self._sockets:
            raise WorldError(f"{name} has not joined")
        seq = next(self._seq)
        return self._request(name, json.dumps({"type": "act", "action": action.to_dict(), "seq": seq,
                                               "run": self._run}), seq)

    def rename(self, name: str, new: str) -> None:
        """It was given a name: the world calls it ``new`` from now on, the people use
        it, and a reconnection joins as ``new`` (the world re-keys the same body)."""
        socket = self._sockets.get(name)
        if socket is None:
            raise WorldError(f"{name} has not joined")
        socket.send(json.dumps({"type": "rename", "name": new}))
        deadline = time.monotonic() + self.timeout
        while True:
            raw = socket.recv(timeout=max(0.01, deadline - time.monotonic()))
            if isinstance(raw, (bytes, bytearray)):
                continue
            message = json.loads(raw, strict=False)
            if message.get("type") == "error":
                raise WorldError(message.get("error", "error"))
            if message.get("type") == "renamed":
                break
        self._sockets[new] = self._sockets.pop(name)
        self._kinds[new] = self._kinds.pop(name, "being")
        self._unnamed.discard(name)
        if name in self.audio:
            self.audio[new] = self.audio.pop(name)

    def leave(self, name: str) -> None:
        """Take ``name``'s body out of the world and close its connection, after giving the
        world up to two seconds to close it first (see below)."""
        socket = self._sockets.pop(name, None)
        self._kinds.pop(name, None)
        self._unnamed.discard(name)
        if socket is None:
            return
        try:
            socket.send(json.dumps({"type": "leave"}))
            # Let the world close the connection itself: a close sent at once can overtake
            # the "leave" (the Godot server then sees a dropped connection and keeps the body).
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                socket.recv(timeout=max(0.01, deadline - time.monotonic()))
        except Exception:
            pass
        finally:
            self._close(socket)

    def disconnect(self, name: str) -> None:
        """Drop the connection but leave the body in the world (overnight, say)."""
        socket = self._sockets.pop(name, None)
        if socket is not None:
            self._close(socket)

    def close(self) -> None:
        """Drop every connection, the admin one too; the bodies stay in the world."""
        for name in list(self._sockets):
            self.disconnect(name)
        if self._admin is not None:
            self._close(self._admin)
            self._admin = None

    # ------------------------------------------------- the world's extensions --
    def _call(self, kind: str, **payload) -> Dict[str, Any]:
        """One admin request on its own connection; returns the reply."""
        message = {"type": kind, "id": next(self._ids), **payload}
        if self.admin_token:
            message["token"] = self.admin_token
        else:
            from .join_tokens import BEING_MAY

            if kind in BEING_MAY:              # one the being's own token may send (the replay's)
                token = self._joined_with or next(iter(self._tokens("being")), "")
                if token:
                    message["token"] = token
        for attempt in range(2):
            try:
                if self._admin is None:
                    self._admin = self._connect()
                self._admin.send(json.dumps(message))
                deadline = time.monotonic() + self.timeout
                while True:
                    raw = self._admin.recv(timeout=max(0.01, deadline - time.monotonic()))
                    if isinstance(raw, (bytes, bytearray)):
                        continue
                    reply = json.loads(raw, strict=False)
                    if reply.get("type") == "error" and reply.get("id") in (None, message["id"]):
                        raise WorldError(reply.get("error", "error"))
                    if reply.get("id") == message["id"]:
                        return reply
            except WorldError:
                raise
            except Exception:
                if self._admin is not None:
                    self._close(self._admin)
                    self._admin = None
                if attempt == 1 or not self.reconnect:
                    raise
        raise ConnectionError("unreachable")              # pragma: no cover

    def hello(self) -> Dict[str, Any]:
        """What the world says of itself: its kind, the tick, the pace, its scenarios, the
        household's modes, its house and body. It needs no token."""
        return self._call("hello")

    def household(self) -> Dict[str, Any]:
        """The household file as this world loaded it, its people now, and lines it guarded."""
        return self._call("household")

    def scenario(self, name: str, **options) -> Dict[str, Any]:
        """Stage scenario ``name`` with ``options`` (``world/live_scenarios.py``); returns
        what the world answered: the result so far, or why it cannot be played."""
        return self._call("scenario", name=name, options=options)["result"]

    def scenario_result(self) -> Dict[str, Any]:
        """The scenario's result as it stands, with ``done`` and the counts ``so_far``."""
        reply = self._call("scenario_result")
        return {**reply.get("result", {}), "done": reply.get("done", True),
                "so_far": reply.get("so_far", {})}

    def ask(self, person: str, question: str, asker: str = "") -> str:
        """What ``person`` answers to ``question`` (from ``asker``): ``World.ask``, never
        paced."""
        return self._call("ask", person=person, question=question, asker=asker)["text"]

    def advance(self, seconds: float) -> int:
        """Step the world ``seconds`` of world time at once; returns the tick it reached."""
        return int(self._call("advance", seconds=seconds)["tick"])

    def snapshot(self) -> Dict[str, Any]:
        """The whole house's state now (as the snapshots record it)."""
        return self._call("snapshot")["state"]

    def set_time(self, hours: float, day: int = -1) -> float:
        """Set the clock to ``hours`` (on ``day``; below 1 keeps the day); returns the clock."""
        return float(self._call("set_time", hours=hours, day=day)["clock"])

    def log(self, since: int = 0) -> List[list]:
        """The world's log entries from tick ``since`` on."""
        return self._call("log", since=since)["entries"]

    def say_as(self, name: str, text: str) -> bool:
        """Make ``name`` say ``text`` aloud; whether it was said."""
        return bool(self._call("say_as", name=name, text=text)["ok"])

    def mark(self, name: str, text: str = "red spot", place: str = "forehead", visible: bool = True) -> bool:
        """Put a mark on ``name``'s skin (``world.body.Mark``); whether it was put."""
        return bool(self._call("mark", name=name, text=text, place=place, visible=visible)["ok"])

    def cover_mirror(self, covered: bool = True) -> bool:
        """Cover or uncover the mirror; whether it was done."""
        return bool(self._call("cover_mirror", covered=covered)["ok"])

    def place(self, name: str, x: float, y: float, heading: Optional[float] = None) -> bool:
        """Stand ``name`` at (``x``, ``y``), facing ``heading`` when given; whether it was
        done."""
        return bool(self._call("place", name=name, x=x, y=y, heading=heading)["ok"])

    def control(self, op: str, player: str = "tv", item: Optional[str] = None,
                seconds: Optional[float] = None) -> Dict[str, Any]:
        """The television's or the radio's remote (API 2): ``play`` [item], ``pause``,
        ``resume``, ``toggle``, ``seek``, ``skip``, ``stop``, ``next``."""
        reply = self._call("control", op=op, player=player, item=item, seconds=seconds)
        return {k: v for k, v in reply.items() if k not in ("type", "id")}

    def catalogue(self, kind: Optional[str] = None) -> List[Dict[str, Any]]:
        """The library's catalogue as the world serves it (of ``kind`` when given)."""
        return self._call("catalogue", of_kind=kind)["items"]

    def needs(self, name: str, **values: float) -> Dict[str, float]:
        """Set a being's needs (``energy``, ``rest``, ``health``, ``warmth``, ``pain``) —
        for tests and evaluation; returns them as they now are."""
        return dict(self._call("needs", name=name, values=values).get("needs", {}))


def open_world(url: str, **options) -> RealisticWorld:
    """A world at ``url`` (``--world ws://worldpc:8800``): the realistic or the reference one."""
    return RealisticWorld(url, **options)
