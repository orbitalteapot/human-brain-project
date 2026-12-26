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
