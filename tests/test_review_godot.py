"""The realistic world's network server, reviewed against what it says it does.

Each test here proves one defect found by reading world/realistic/scripts/net_server.gd
against its own explanations and the reference world (world/server.py): who is taken over
by a join, who is released when a person-runner goes, and what becomes of a connection the
world has closed.
"""

from __future__ import annotations

import base64
import json
import os
import socket
import struct
import time

import pytest

from test_realistic_world import GODOT, GodotWorld

needs_godot = pytest.mark.skipif(GODOT is None, reason="no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")


def _ws(url, **options):
    """A WebSocket client of the world (the reference protocol, no size limit)."""
    from websockets.sync.client import connect

    return connect(url, open_timeout=10, max_size=None, **options)


def _answer(ws, message, kinds, timeout=30.0):
    """Sends ``message`` and returns the first reply of one of ``kinds`` (or an error)."""
    ws.send(json.dumps(message))
    deadline = time.monotonic() + timeout
    while True:
        raw = ws.recv(timeout=max(0.05, deadline - time.monotonic()))
        if isinstance(raw, str):
            reply = json.loads(raw)
            if reply.get("type") in (*kinds, "error"):
                return reply


def _hosted(world, name):
    """Whether the world says ``name`` is hosted by a person-runner now (admin "household")."""
    with _ws(world.url) as admin:
        reply = _answer(admin, {"type": "household", "id": 1, "token": world.token}, ("household",))
    return next(p["hosted"] for p in reply["people"] if p["name"] == name)


@pytest.fixture(scope="module")
def godot_people():
    """A lockstep world with its household (the people a runner may host)."""
    if GODOT is None:
        pytest.skip("no Godot 4.3+ binary")
    world = GodotWorld()
    world.being = world.being_token_file.read_text().strip()
    yield world
    out = world.output()
    world.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]


@pytest.fixture
def people_world(godot_people, request):
    yield godot_people
    godot_people.after(request.node)


@needs_godot
def test_a_refused_join_takes_no_one_over(people_world):
    """A join the world itself refuses (a person's name, a body that does not exist)
    changes nothing: the connection holding that name stays, and a person-runner keeps
    the person it hosts."""
    world = people_world
    with _ws(world.url) as runner:
        hosted = _answer(runner, {"type": "host", "name": "Marit", "token": world.token}, ("hosted",))
        assert hosted["type"] == "hosted"
        with _ws(world.url) as being:
            refused = _answer(being, {"type": "join", "name": "Marit", "kind": "being", "token": world.being},
                              ("observation",))
            assert refused["type"] == "error" and "people of the house" in refused["error"]
        said = _answer(runner, {"type": "say", "text": "Still here."}, ("said",))
        assert said["type"] == "said", said
        assert _hosted(world, "Marit")
        runner.send(json.dumps({"type": "release"}))
    with _ws(world.url) as ada, _ws(world.url) as again:
        assert _answer(ada, {"type": "join", "name": "Ada", "kind": "being", "token": world.being},
                       ("observation",))["type"] == "observation"
        refused = _answer(again, {"type": "join", "name": "Ada", "kind": "being", "token": world.being,
                                  "body": "no_such_body"}, ("observation",))
        assert refused["type"] == "error"
        ada.send(json.dumps({"type": "act", "action": {"verb": "none"}}))
        assert _answer(ada, {"type": "ping", "id": 2}, ("pong", "observation"))["type"] in ("pong", "observation")


@needs_godot
def test_a_runner_that_hosts_another_releases_the_first(people_world):
    """A connection hosts one person: a runner that takes another instead gives the first
    back to their routine (as a release would), or no one would ever release them."""
    world = people_world
    with _ws(world.url) as runner:
        assert _answer(runner, {"type": "host", "name": "Marit", "token": world.token}, ("hosted",))["type"] == "hosted"
        assert _hosted(world, "Marit")
        assert _answer(runner, {"type": "host", "name": "Nora", "token": world.token}, ("hosted",))["type"] == "hosted"
        assert _hosted(world, "Nora") and not _hosted(world, "Marit")
        runner.send(json.dumps({"type": "release"}))


@needs_godot
def test_a_runner_that_leaves_releases_its_person(people_world):
    """A person-runner that says "leave" (as any client does when it closes) gives its
    person back to the routine, as a dropped connection does; the reference world does."""
    world = people_world
    with _ws(world.url) as runner:
        assert _answer(runner, {"type": "host", "name": "Nora", "token": world.token}, ("hosted",))["type"] == "hosted"
        assert _hosted(world, "Nora")
        runner.send(json.dumps({"type": "leave"}))
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and _hosted(world, "Nora"):
            time.sleep(0.2)
    assert not _hosted(world, "Nora")


def _frame(text: bytes) -> bytes:
    """A masked WebSocket text frame, as a client sends it."""
    mask = os.urandom(4)
    head = bytes([0x81]) + (bytes([0x80 | len(text)]) if len(text) < 126 else bytes([0x80 | 126]) + struct.pack(">H", len(text)))
    return head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(text))


def _raw_ws(port: int):
    """A WebSocket opened by hand, so a test can be a client that never answers a close:
    (the socket, the handshake's status line)."""
    raw = socket.create_connection(("127.0.0.1", port), timeout=10)
    key = base64.b64encode(os.urandom(16)).decode()
    raw.sendall((f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                 f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
    got = b""
    while b"\r\n\r\n" not in got:
        piece = raw.recv(4096)
        if not piece:
            break
        got += piece
    return raw, got.split(b"\r\n")[0]


@needs_godot
def test_a_connection_the_world_closed_does_not_keep_its_place():
    """A connection the world closes (a flood here; a token guesser, one taken over) is
    gone even when its peer never answers the close: it does not keep one of the
    --max-sessions places. Godot's WebSocketPeer waits for the answer for ever."""
    world = GodotWorld(extra=["--no-people", "--max-sessions", "1"])
    try:
        flood, status = _raw_ws(world.port)
        assert status.endswith(b"101 Switching Protocols")
        flood.sendall(_frame(json.dumps({"type": "ping", "id": 0}).encode()) * 3000)
        let_in = b""
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            other, let_in = _raw_ws(world.port)
            other.close()
            if let_in.endswith(b"101 Switching Protocols"):
                break
            time.sleep(0.5)
        assert let_in.endswith(b"101 Switching Protocols"), let_in
        flood.settimeout(5)
        said = b""
        try:
            while True:
                piece = flood.recv(1 << 20)
                if not piece:
                    break
                said += piece
        except OSError:
            pass
        assert b"too many messages" in said
        flood.close()
    finally:
        out = world.output()
        world.close()
    assert "SCRIPT ERROR" not in out, out[-3000:]
