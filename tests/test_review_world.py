"""Defects a review of ``world/`` found, each pinned by the test that showed it.

The reference world's server (``world/server.py``) is driven in process through Starlette's
test client, which runs its lifespan (and so the world's clock) on a thread of its own.
"""

from __future__ import annotations

import time

import pytest

from world import World

pytest.importorskip("websockets")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from world.server import create_app  # noqa: E402

ADMIN = "review-world-admin-" + "0" * 24
BEING = "review-world-being-" + "1" * 24


def _app(world: World, pace: str = "realtime", speed: float = 8.0, **options):
    return create_app(world, pace, speed, admin_token=ADMIN, being_token=BEING, **options)


def _wait(condition, seconds: float = 5.0) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.02)
    return condition()


# ------------------------------------------------------------------ the server's clock
def test_a_visitors_odd_target_does_not_stop_the_worlds_clock():
    """A visitor (a guest, when guests are let in) sent a verb whose target was not an id:
    the next tick raised inside the world, the clock's task died with it, and the world
    stood still for everyone, silently."""
    world = World(seed=0, start="12:00", people=False)
    app = _app(world, allow_guests=True)
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "join", "name": "x", "kind": "visitor"})
        assert ws.receive_json()["type"] == "joined"
        ws.send_json({"type": "verb", "verb": "point", "target": 7})
        ws.send_json({"type": "verb", "verb": "touch", "target": {"id": "cup"}})
        before = world.tick
        assert _wait(lambda: world.tick > before + 5), "the world's clock stopped"
        assert not app.state.hub.task.done()


def test_a_tick_that_fails_is_said_and_the_clock_goes_on(capsys):
    """Whatever goes wrong inside one tick, the realtime clock keeps ticking (and says what
    failed), rather than its task dying without a word."""
    world = World(seed=0, start="12:00", people=False)
    step, failed = world.step, []

    def flaky(ticks: int = 1) -> None:
        if not failed:
            failed.append(True)
            raise RuntimeError("a defect in one tick")
        step(ticks)

    world.step = flaky
    app = _app(world)
    with TestClient(app):
        assert _wait(lambda: failed and world.tick > 5), "the world's clock stopped"
        assert not app.state.hub.task.done()
    assert "a defect in one tick" in capsys.readouterr().err


# ------------------------------------------------------------------ reconnects
def test_a_being_that_joined_again_is_not_dropped_when_its_old_connection_ends():
    """A being's connection that went quiet (a Wi-Fi drop, a restarted life) is seen to end
    only when the server's keepalive gives up on it, after the life has joined again on a new
    one. The old connection's end took the new one out of the hub: its acts were then passed
    over without an answer, and the life waited for an observation that never came."""
    world = World(seed=0, start="12:00", people=False)
    app = _app(world)
    with TestClient(app) as client, client.websocket_connect("/ws") as new:
        old = client.websocket_connect("/ws").__enter__()
        old.send_json({"type": "join", "name": "Ada", "kind": "being", "token": BEING})
        assert old.receive_json()["type"] == "observation"
        new.send_json({"type": "join", "name": "Ada", "kind": "being", "token": BEING})
        assert new.receive_json()["type"] == "observation"
        old.__exit__(None, None, None)                 # the old connection's end is seen now
        assert _wait(lambda: app.state.connections == 1)
        assert "Ada" in app.state.hub.beings, "the new connection was dropped with the old"
        tick = world.tick
        new.send_json({"type": "act", "action": {"forward": 1.0}})
        message = new.receive_json()
        assert message["type"] == "observation" and message["observation"]["tick"] > tick


def test_a_visitor_on_two_pages_keeps_the_one_still_open():
    """The owner opened the page twice under one name: closing the older page took the newer
    one's avatar out of the world and left that page joined to nothing."""
    world = World(seed=0, start="12:00", people=False)
    app = _app(world)
    with TestClient(app) as client, client.websocket_connect("/ws") as new:
        old = client.websocket_connect("/ws").__enter__()
        for ws in (old, new):
            ws.send_json({"type": "join", "name": "Owner", "kind": "visitor", "token": ADMIN})
            assert ws.receive_json()["type"] == "joined"
        old.__exit__(None, None, None)
        assert _wait(lambda: app.state.connections == 1)
        assert "Owner" in world.names and "Owner" in app.state.hub.visitors


# ------------------------------------------------------------------ lockstep
def test_lockstep_goes_on_when_the_being_it_waited_for_leaves():
    """In lockstep, Ada acted and the world waited for Bo; Bo's connection then ended. Every
    being still joined had acted, but nothing ticked: the act that came last ticks, and none
    was coming. Ada waited for its observation for ever."""
    world = World(seed=0, start="12:00", people=False)
    app = _app(world, pace="lockstep")
    with TestClient(app) as client, client.websocket_connect("/ws") as ada:
        bo = client.websocket_connect("/ws").__enter__()
        for ws, name in ((ada, "Ada"), (bo, "Bo")):
            ws.send_json({"type": "join", "name": name, "kind": "being", "token": BEING})
            assert ws.receive_json()["type"] == "observation"
        tick = world.tick
        ada.send_json({"type": "act", "action": {"forward": 1.0}})
        time.sleep(0.2)
        assert world.tick == tick                      # waiting for Bo, as lockstep does
        bo.__exit__(None, None, None)                  # Bo's connection ends without acting
        assert _wait(lambda: world.tick > tick, 3.0), "lockstep waits for a being that has gone"
        assert ada.receive_json()["type"] == "observation"


# ------------------------------------------------------------------ the world's physics
def test_an_action_that_is_not_a_number_moves_nothing():
    """A brain that diverged sends NaN: the clamp to -1..1 let it through (``max`` and
    ``min`` keep NaN), the body's position and gaze became NaN for good, and every snapshot
    after carried NaN, which the owner's page cannot even parse."""
    import json
    import math

    from world import Action

    world = World(seed=0, start="12:00", people=False)
    start = world.join("Ada").body
    nan, inf = float("nan"), float("inf")
    obs = world.act("Ada", Action(forward=nan, strafe=nan, turn=nan, look=(nan, inf)))
    assert all(math.isfinite(v) for v in (*obs.body.position, obs.body.heading, *obs.body.gaze))
    assert obs.body.position == start.position and obs.body.heading == start.heading
    assert "NaN" not in json.dumps(world.snapshot())
    obs = world.act("Ada", Action(forward=inf))        # infinity is the most it may: a full step
    assert all(math.isfinite(v) for v in obs.body.position) and obs.body.position != start.position


# ------------------------------------------------------------------ a client's resources
def test_a_visitors_words_waiting_to_be_said_are_bounded():
    """A visitor's lines wait to be said one a tick, but up to 250 came a second (its message
    budget) against five ticks: a guest typing by script grew the server's memory without
    bound and its avatar spoke stale lines for hours."""
    world = World(seed=0, start="12:00", people=False)
    app = _app(world, speed=0.001, allow_guests=True)          # no tick while it types
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "join", "name": "x", "kind": "visitor"})
        joined = ws.receive_json()
        for i in range(200):
            ws.send_json({"type": "say", "text": f"line {i} " + "y" * 280})
        ws.send_json({"type": "catalogue"})                    # answered after every line before it
        while ws.receive_json()["type"] != "catalogue":
            pass
        waiting = app.state.hub.visitors[joined["name"]]["say"]
        assert 0 < len(waiting) <= 16
