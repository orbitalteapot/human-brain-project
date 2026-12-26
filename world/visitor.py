"""A visitor from Python: the owner's side of a visit, without a window.

The owner normally visits with the Godot client (``--visit``) or the reference world's
page. This is the same visitor protocol from a script — what the life's end-to-end test,
``system_check.py`` and the screenshots use to walk in, say something and listen::

    from world.visitor import Visitor
    with Visitor("ws://worldpc:8800/ws", name="Owner") as owner:
        owner.say("hello, how are you?")
        line = owner.wait_for(lambda h: h["speaker"] == "Nova", timeout=30)

It speaks the visitor half of the world server protocol (``world/server.py``,
``world/realistic/scripts/net_server.gd``): ``join`` as ``visitor``, then ``say``,
``input``, ``verb`` and, on the realistic world, ``pose``; every tick the world sends
what this body heard, the events that touched it and the whole house's state.

A visitor joins under their own name with their join token (``world/join_tokens.py``):
``token``, else the file ``token_file`` (the one ``python -m brain.research.participants
add`` made for them), else ``$WORLD_JOIN_TOKEN``, else the world's admin token (the owner,
on the world PC: ``admin_token``, ``$WORLD_ADMIN_TOKEN`` or ``world/realistic/.admin-token``).
With none, it joins as a guest if the world lets guests in, and ``name`` becomes the name
the world gave ("guest 2").
"""

from __future__ import annotations

import json
import threading
import time
from typing import Callable, Dict, List, Optional

from .realistic_client import normalize_url


class Visitor:
    """One visitor in a world. It joins when it is made (with the first of its tokens the
    world takes: see the module); a listening thread then gathers what each tick brings into
    ``heard``, ``events`` and ``state``. Use it as a context manager, or ``close`` it."""

    def __init__(self, url: str, name: str = "Owner", timeout: float = 30.0, token: str = "",
                 token_file=None, admin_token: Optional[str] = None):
        from websockets.sync.client import connect

        from .join_tokens import refused_for_token, visitor_tokens
        from .realistic_client import admin_token_from

        self.url = normalize_url(url)
        self.name = name
        self.timeout = float(timeout)
        self.heard: List[Dict[str, object]] = []
        self.events: List[str] = []
        self.state: Dict[str, object] = {}
        self.ticks = 0
        self.id = ""
        self._lock = threading.Condition()
        self._socket = connect(self.url, open_timeout=self.timeout, max_size=None).__enter__()
        owner = admin_token_from() if admin_token is None else admin_token
        tokens = visitor_tokens(token, token_file, owner) or [""]
        deadline = time.monotonic() + self.timeout
        for i, key in enumerate(tokens):
            join = {"type": "join", "name": name, "kind": "visitor"}
            if key:
                join["token"] = key
            self._socket.send(json.dumps(join))
            while not self.id:
                message = self._next(deadline)
                if message.get("type") == "error":
                    if refused_for_token(message) and i < len(tokens) - 1:
                        break                                # try the next token
                    self._socket.close()
                    raise RuntimeError(message.get("error"))
                if message.get("type") == "joined":
                    self.id = str(message.get("id", ""))
                    self.name = str(message.get("name") or name)
            if self.id:
                break
        self._open = True
        self._thread = threading.Thread(target=self._listen, name=f"visitor-{name}", daemon=True)
        self._thread.start()

    def _next(self, deadline: float) -> Dict[str, object]:
        while True:
            raw = self._socket.recv(timeout=max(0.01, deadline - time.monotonic()))
            if isinstance(raw, (bytes, bytearray)):
                continue
            return json.loads(raw, strict=False)

    def _listen(self) -> None:
        """The listening thread: each tick's state, the lines heard (not its own) and the
        events, gathered under the lock, waking whoever waits in ``wait_for``, until the
        visitor is closed or the connection fails. Other messages and binary frames are passed
        over."""
        while self._open:
            try:
                raw = self._socket.recv(timeout=1.0)
            except TimeoutError:
                continue
            except Exception:
                break
            if isinstance(raw, (bytes, bytearray)):
                continue
            message = json.loads(raw, strict=False)
            if message.get("type") != "tick":
                continue
            with self._lock:
                self.ticks += 1
                self.state = message.get("state", {}) or {}
                self.heard.extend(h for h in message.get("heard", []) if not h.get("own"))
                self.events.extend(message.get("events", []))
                self._lock.notify_all()
        self._open = False

    # ------------------------------------------------------------------ acting
    def say(self, text: str) -> None:
        """Say ``text`` aloud in the house."""
        self._socket.send(json.dumps({"type": "say", "text": text}))

    def walk(self, forward: float = 0.0, strafe: float = 0.0, turn: float = 0.0) -> None:
        """Walk forward, sideways (``strafe``) and turning, as an ``Action`` does; the world
        holds it until it is changed."""
        self._socket.send(json.dumps({"type": "input", "forward": forward, "strafe": strafe,
                                      "turn": turn}))

    def pose(self, x: float, y: float, heading: float, pitch: float = 0.0) -> None:
        """Stand here (the realistic world's visit clients walk their avatar by pose)."""
        self._socket.send(json.dumps({"type": "pose", "x": x, "y": y, "heading": heading,
                                      "pitch": pitch}))

    def verb(self, verb: str, target: Optional[str] = None) -> None:
        """Do ``verb`` (one of ``world.api.VERBS``) to ``target`` in the next tick."""
        self._socket.send(json.dumps({"type": "verb", "verb": verb, "target": target}))

    # ---------------------------------------------------------------- listening
    def wait_for(self, predicate: Callable[[Dict[str, object]], bool],
                 timeout: Optional[float] = None) -> Optional[Dict[str, object]]:
        """The first line heard (since joining) that ``predicate`` accepts, waiting up to
        ``timeout`` seconds for it; None if none came."""
        deadline = time.monotonic() + (self.timeout if timeout is None else timeout)
        with self._lock:
            while True:
                for line in self.heard:
                    if predicate(line):
                        return line
                left = deadline - time.monotonic()
                if left <= 0 or not self._open:
                    return None
                self._lock.wait(min(left, 0.5))

    def agent(self, name: str) -> Optional[Dict[str, object]]:
        """An agent as the last tick's state has it (the owner's view of the house)."""
        with self._lock:
            for entry in self.state.get("agents", []) or []:
                if entry.get("name") == name:
                    return entry
        return None

    def close(self) -> None:
        """Leave the world and close the connection; the listening thread stops with it.
        Calling it again does no harm."""
        self._open = False
        try:
            self._socket.send(json.dumps({"type": "leave"}))
        except Exception:
            pass
        try:
            self._socket.close()
        except Exception:
            pass

    def __enter__(self) -> "Visitor":
        return self

    def __exit__(self, *_) -> None:
        self.close()
