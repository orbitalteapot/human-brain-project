"""The realistic world's network server, reviewed against what it says it does.

Each test here proves one defect found by reading world/realistic/scripts/net_server.gd
against its own explanations and the reference world (world/server.py): who is taken over
by a join, who is released when a person-runner goes, and what becomes of a connection the
world has closed.
"""

from __future__ import annotations

import json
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
