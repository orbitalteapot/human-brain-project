"""Defects a review of ``world/`` found, each pinned by the test that showed it.

The reference world's server (``world/server.py``) is driven in process through Starlette's
test client, which runs its lifespan (and so the world's clock) on a thread of its own.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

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


def test_a_visitors_tick_that_fails_is_said_and_the_clock_goes_on(capsys):
    """The same for what is sent after the step: the world's state for the visitors."""
    world = World(seed=0, start="12:00", people=False)
    snapshot, failed = world.snapshot, []

    def flaky():
        if not failed:
            failed.append(True)
            raise RuntimeError("a defect in the visitors' state")
        return snapshot()

    world.snapshot = flaky
    app = _app(world, allow_guests=True)
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "join", "name": "x", "kind": "visitor"})
        assert ws.receive_json()["type"] == "joined"
        assert _wait(lambda: failed and world.tick > 5), "the world's clock stopped"
        assert not app.state.hub.task.done()
    assert "a defect in the visitors' state" in capsys.readouterr().err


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


# ------------------------------------------------------------------ the robot's safety layer
class _Body:
    """A robot driver that only remembers what it was told to start."""

    def __init__(self):
        self.started = []

    def limit(self, *_):
        pass

    def heartbeat(self, *_):
        pass

    def estop(self) -> bool:
        return False

    def start(self, skill) -> None:
        self.started.append(skill)

    def stop(self, *_):
        pass

    def cancel(self, *_):
        pass


def _numbers(skill):
    pose = skill.pose
    return [*skill.velocity, skill.angle, skill.force, skill.speed, skill.ttl, *(skill.head or ()),
            *((pose.x, pose.y, pose.heading) if pose is not None else ())]


@pytest.mark.parametrize("asked", [
    dict(name="walk", velocity=(float("nan"), 0.0, 0.0)),
    dict(name="walk", velocity=(0.0, 0.0, float("nan"))),
    dict(name="look_at", head=(float("nan"), 0.3)),
    dict(name="walk_to", speed=float("nan")),
    dict(name="grasp", force=float("nan")),
    dict(name="turn", angle=float("inf")),
])
def test_the_safety_layer_never_passes_a_command_that_is_not_a_number(asked):
    """Every limit is a ``min``/``max`` clamp, which keeps NaN: a walk's NaN velocity, a NaN
    grip force or speed went to the robot's driver past the speed and grip limits, and a NaN
    in the brain's ``look`` reached the head through the bridge (the bridge's dead band catches
    a NaN walk, nothing caught a NaN head). What a real controller does with NaN is not the
    owner's limit."""
    import math

    from world.robot import SafetyConfig, SafetyLayer, Skill

    body = _Body()
    safety = SafetyLayer(body, SafetyConfig.load(), log=lambda *_: None)
    told = safety.submit(Skill(**asked))
    assert all(math.isfinite(v) for skill in body.started for v in _numbers(skill))
    assert told and "not a number" in told


def test_a_nan_in_the_brains_look_does_not_reach_the_robots_head():
    import math

    from world.api import Action
    from world.robot import Perception, RobotWorld, SafetyConfig, SafetyLayer, StandInDetector
    from world.robot.sim_driver import SimDriver

    quiet = lambda *_args, **_kwargs: None                     # noqa: E731
    driver = SimDriver(world=World(seed=1, people=False, start="10:00", sensors="ideal"),
                       at=(8.5, 6.9, math.pi / 2), body="optimus_like")
    config = SafetyConfig.load()
    config.heartbeat = 5.0
    bridge = RobotWorld(driver, SafetyLayer(driver, config, log=quiet), Perception(StandInDetector()), log=quiet)
    bridge.join("kit")
    started, start = [], driver.start
    driver.start = lambda skill: (started.append(skill), start(skill))[1]
    try:
        bridge.act("kit", Action(look=(float("nan"), 0.5)))
    finally:
        bridge.leave("kit")
    assert all(math.isfinite(v) for skill in started for v in _numbers(skill))


# ------------------------------------------------------------------ what leaves the house
def test_a_norwegian_phone_number_does_not_leave_the_house():
    """The house is in Norway (``world/locale.json``), where every phone number has eight
    digits and none begins with 0: the rule (nine digits, or seven after ``+``, ``(`` or
    ``0``) let every one of them out in a search or an address, in each way they are
    written. Dates of eight digits, and other numbers, still stay."""
    from world.web_privacy import Sanitiser

    sanitiser = Sanitiser()
    for number in ("912 34 567", "22 33 44 55", "41234567", "4123 4567", "912.34.567"):
        cleaned = sanitiser.clean(f"who has the number {number} in Oslo")
        assert cleaned.text == "who has the number a phone number in Oslo", number
        assert cleaned.removed == {"phones": 1}
    url = sanitiser.clean_url("https://example.org/search?q=91234567")
    assert "91234567" not in url.text and url.removed == {"phones": 1}
    for kept in ("the 2024-12-24 weather", "on 24.12.2024", "on 24/12/2024", "the 20241224 edition",
                 "10 000 000 people", "in 1999"):
        assert not sanitiser.clean(kept).changed, kept


# ------------------------------------------------------------------ the library
def test_the_library_does_not_follow_a_link_out_of_its_folder(tmp_path):
    """``Library.scan`` says links are not followed, and a linked folder is not, but a linked
    file was: a link in the library folder (a NAS others can write to, say) to a file
    elsewhere on the world PC was listed as a book and served whole to the home network
    (``/library/file/<id>``)."""
    from world.library import Library, router

    root = tmp_path / "library"
    root.mkdir()
    (root / "a book.txt").write_text("Once upon a time.\n")
    secret = tmp_path / "secret.txt"
    secret.write_text("the owner's private notes\n")
    (root / "notes.txt").symlink_to(secret)
    library = Library(root)
    assert [item.title for item in library.items.values()] == ["a book"]

    from fastapi import FastAPI

    app = FastAPI()
    app.include_router(router(library))
    client = TestClient(app)
    for item_id in library.items:
        assert b"private" not in client.get(f"/file/{item_id}").content
    book = next(iter(library.items.values()))
    book.path.unlink()
    book.path.symlink_to(secret)                       # a file made a link after the scan
    answer = client.get(f"/file/{book.id}")
    assert answer.status_code == 404 and b"private" not in answer.content


# ------------------------------------------------------------------ the protocol
def test_an_action_with_a_field_from_a_newer_api_is_taken():
    """The API grows by addition (``world/api.py``: "each additive"), and an observation with
    fields a client does not know is read without them; but an action with a field this world
    did not know raised inside the server, which closed the being's connection on its first
    act. (The robot's bridge already drops such fields, ``world/robot/serve.py``.)"""
    from world.api import Action

    assert Action.from_dict({"forward": 1.0, "grip": 0.5}).forward == 1.0
    world = World(seed=0, start="12:00", people=False)
    app = _app(world, pace="lockstep")
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "join", "name": "Ada", "kind": "being", "token": BEING})
        tick = ws.receive_json()["observation"]["tick"]
        ws.send_json({"type": "act", "action": {"forward": 1.0, "grip": 0.5}})
        message = ws.receive_json()
        assert message["type"] == "observation" and message["observation"]["tick"] > tick


# ------------------------------------------------------------------ a being's body file
def test_a_body_asked_for_at_a_join_is_read_only_from_a_body_file(tmp_path):
    """A being names the body it joins in, and a name may be a path, read by the world as it
    is: a path to a pipe (or ``/dev/zero``) was read until it ended (for ever, or until
    memory ran out), inside the server's lock, so one join from the being's token stopped the
    world; and a file of JSON that is not an object raised a TypeError the server does not
    answer. A body file is now a regular JSON file of sane size, or a ValueError."""
    import os
    import threading

    from world.bodies import load_body

    fifo = tmp_path / "pipe.json"
    os.mkfifo(fifo)
    outcome = []

    def load() -> None:
        try:
            load_body(str(fifo))
        except ValueError as error:
            outcome.append(error)

    reader = threading.Thread(target=load, daemon=True)
    reader.start()
    reader.join(2.0)
    blocked = reader.is_alive()
    if blocked:                                        # still reading the pipe: let it go
        with open(fifo, "w"):
            pass
        reader.join(2.0)
    assert not blocked and outcome, "the body was read from a pipe"
    listed = tmp_path / "list.json"
    listed.write_text("[1, 2]")
    with pytest.raises(ValueError):
        load_body(str(listed))
    huge = tmp_path / "huge.json"
    huge.write_text("{" + " " * (2 << 20) + "}")
    with pytest.raises(ValueError):
        load_body(str(huge))
    assert load_body("optimus_like").name == "optimus_like"


# ------------------------------------------------------------------ the remote
def test_the_remote_takes_no_moment_or_volume_that_is_not_a_number(tmp_path):
    """Any visitor holds the remote (``{"type": "screen", "op": "seek", "seconds": NaN}``):
    the film's place and the volume became NaN, every visitor's tick then carried NaN, which
    a browser cannot parse (every owner's page stopped), and the snapshots, which refuse NaN,
    failed every tick after."""
    import json

    from synthetic_library import write_library

    from world.library import Library

    world = World(seed=0, start="12:00", people=False, library=Library(write_library(tmp_path / "lib")))
    app = _app(world, speed=0.001, allow_guests=True)
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "join", "name": "x", "kind": "visitor"})
        assert ws.receive_json()["type"] == "joined"
        ws.send_json({"type": "screen", "op": "play"})
        assert ws.receive_json()["ok"]
        for asked in ({"op": "seek", "seconds": float("nan")}, {"op": "skip", "seconds": float("inf")},
                      {"op": "volume", "volume": float("nan")}):
            ws.send_json({"type": "screen", **asked})
            assert not ws.receive_json()["ok"], asked
        json.dumps(world.snapshot(), allow_nan=False)


# ------------------------------------------------------------------ the ROS 2 body's e-stop
def _ros2(monkeypatch, **options):
    """A ROS 2 driver built where there is no ROS 2 (nothing of it is connected)."""
    from world.robot import ros2_driver

    monkeypatch.setattr(ros2_driver, "available", lambda: True)
    return ros2_driver.Ros2Driver(**options)


def test_a_ros2_e_stop_that_is_silent_or_stale_reads_pressed(monkeypatch):
    """The ROS 2 driver read its e-stop topic as "not pressed" before its first message and
    for ever after its publisher went quiet: a robot whose e-stop nobody could see was served
    and walked. Silent or stale now reads pressed."""
    from types import SimpleNamespace

    assert _ros2(monkeypatch).estop(), "an e-stop never heard from read as released"
    now = [100.0]
    driver = _ros2(monkeypatch, clock=lambda: now[0], estop_timeout=1.0)
    assert driver.estop() and not driver.estop_known()          # nothing heard yet: pressed
    driver._store("estop", SimpleNamespace(data=False))
    assert not driver.estop() and driver.estop_known()
    now[0] += 0.9
    assert not driver.estop()
    now[0] += 0.2                                               # silent for more than a second
    assert driver.estop() and not driver.estop_known()
    began = time.monotonic()
    assert not driver.wait_for_estop(0.2)                       # the start-up wait is bounded
    assert time.monotonic() - began < 2.0
    driver._store("estop", SimpleNamespace(data=True))
    assert driver.wait_for_estop(0.2) and driver.estop()


def test_the_robot_role_does_not_serve_a_body_whose_e_stop_it_cannot_read(tmp_path):
    from world.robot.serve import RobotServer

    safety = (Path(__file__).resolve().parents[1] / "world" / "robot" / "safety.toml").as_posix()
    config = tmp_path / "robot.toml"
    config.write_text(f"""
[driver]
kind = "test_review_world:SilentEstop"
[driver.options]
start = "08:00"
[perception]
detector = "standin"
[safety]
config = "{safety}"
[estop]
source = "sim"
""")
    server = RobotServer(config, tmp_path / "robot.sock", tmp_path / "status.json", view=32,
                         log=lambda *_: None)
    with pytest.raises(SystemExit, match="e-stop cannot be read"):
        server.start()
    assert not (tmp_path / "robot.sock").exists()


from world.robot.sim_driver import SimDriver  # noqa: E402


class SilentEstop(SimDriver):
    """A simulated body whose e-stop says nothing (as a silent ROS 2 estop topic)."""

    def estop_known(self) -> bool:
        return False


def test_a_ros2_walk_stops_when_its_time_is_up(monkeypatch):
    """A walk was published once as a velocity and kept by the robot's controller until the
    next command: only the safety layer's heartbeat watchdog stopped a body whose brain went
    quiet. The driver now stops a walk itself when its ``ttl`` passes without a newer one."""
    from world.robot.driver import Skill

    driver = _ros2(monkeypatch)
    driver.node = object()                                      # connected, as far as this is concerned
    sent = []
    driver._twist = lambda *velocity: sent.append(velocity)
    driver.start(Skill("walk", velocity=(0.3, 0.0, 0.0), ttl=0.1))
    assert _wait(lambda: sent[-1] == (0.0, 0.0, 0.0), 2.0), sent
    sent.clear()
    driver.start(Skill("walk", velocity=(0.3, 0.0, 0.0), ttl=0.4))
    time.sleep(0.2)
    driver.start(Skill("walk", velocity=(0.2, 0.0, 0.0), ttl=0.4))    # renewed in time
    time.sleep(0.3)
    assert sent[-1] == (0.2, 0.0, 0.0), "a renewed walk was stopped by the one before it"
    assert _wait(lambda: sent[-1] == (0.0, 0.0, 0.0), 2.0)


# ------------------------------------------------------------------ what a being may ask for
def test_a_being_may_not_ask_for_a_view_past_the_largest_any_use_needs():
    """A being's join named any view and film frame size, rendered every tick: a 30,000 px
    view alone is 2.7 GB a frame. A size is now a whole number of pixels up to ``MAX_VIEW``
    (twice the largest eye any tool asks for); anything else is refused, the connection kept."""
    world = World(seed=0, start="12:00", people=False)
    app = _app(world, pace="lockstep")
    with TestClient(app) as client, client.websocket_connect("/ws") as ws:
        for asked in ({"view": 1100}, {"media": 10 ** 6}, {"view": "large"}, {"view": -1}):
            ws.send_json({"type": "join", "name": "Ada", "kind": "being", "token": BEING, **asked})
            answer = ws.receive_json()
            assert answer["type"] == "error" and "pixels" in answer["error"], asked
        assert "Ada" not in world.names
        ws.send_json({"type": "join", "name": "Ada", "kind": "being", "token": BEING, "view": 16})
        assert ws.receive_json()["observation"]["view_size"] == 16


def test_a_malformed_message_is_answered_and_the_connection_kept():
    """Text that is not JSON, a binary message, a word where a number goes, an action that is
    not an object: each raised out of the socket's handler, which closed the connection with a
    traceback in the server's log. Each is now answered with an error, and the connection
    goes on."""
    world = World(seed=0, start="12:00", people=False)
    app = _app(world, pace="lockstep", allow_guests=True)
    with TestClient(app) as client, client.websocket_connect("/ws") as ws, \
            client.websocket_connect("/ws") as guest:
        guest.send_json({"type": "join", "name": "x", "kind": "visitor"})
        assert guest.receive_json()["type"] == "joined"
        for bad in ({"type": "input", "forward": "fast"}, {"type": "screen", "op": "seek", "seconds": "soon"}):
            guest.send_json(bad)
            while (answer := guest.receive_json())["type"] == "tick":
                pass
            assert answer["type"] == "error" or answer.get("ok") is False, bad
        ws.send_text("this is not JSON")
        assert ws.receive_json()["type"] == "error"
        ws.send_bytes(b"\x00\x01")
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"type": "join", "name": "Ada", "kind": "being", "token": BEING})
        tick = ws.receive_json()["observation"]["tick"]
        ws.send_json({"type": "act", "action": "forward"})
        assert ws.receive_json()["type"] == "error"
        ws.send_json({"type": "act", "action": {"forward": 1.0}})
        message = ws.receive_json()
        assert message["type"] == "observation" and message["observation"]["tick"] > tick


def test_the_world_believes_x_forwarded_for_from_the_door_only(monkeypatch, tmp_path):
    """``python -m world.server`` ran uvicorn with its default proxy headers, which take
    ``X-Forwarded-For`` from 127.0.0.1: a request made on this machine could name any client
    address. Servers here believe it from the door alone (``uvicorn_proxy_options``)."""
    import sys

    import uvicorn

    from world import server

    ran = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: ran.update(options))
    monkeypatch.delenv("HBP_TRUSTED_PROXY", raising=False)
    monkeypatch.setattr(sys, "argv", ["world.server", "--no-people", "--clock", "sim",
                                      "--admin-token", ADMIN, "--being-token-file", str(tmp_path / "being"),
                                      "--visitors-file", str(tmp_path / "visitors.json")])
    server.main()
    assert ran.get("proxy_headers") is False
    monkeypatch.setenv("HBP_TRUSTED_PROXY", "10.0.0.2")
    server.main()
    assert ran["proxy_headers"] is True and ran["forwarded_allow_ips"] == "10.0.0.2"


def test_without_allow_uid_the_robot_is_its_serving_accounts_alone(tmp_path):
    """``--allow-uid`` was optional and, without it, anyone who could reach the robot's 0666
    socket could drive the body. Without it now, the socket is 0600 and only the serving
    account itself may use the body."""
    import json as _json
    import os
    import stat
    import threading

    from world.robot.serve import RobotServer

    safety = (Path(__file__).resolve().parents[1] / "world" / "robot" / "safety.toml").as_posix()
    config = tmp_path / "robot.toml"
    config.write_text(f"""
[driver]
kind = "sim"
[driver.options]
start = "08:00"
[perception]
detector = "standin"
[safety]
config = "{safety}"
[estop]
source = "sim"
""")
    server = RobotServer(config, tmp_path / "robot.sock", tmp_path / "status.json", view=32, log=lambda *_: None)
    server.start()
    ready = threading.Event()
    threading.Thread(target=server.serve, kwargs={"ready": ready}, daemon=True).start()
    try:
        assert ready.wait(30)
        assert stat.S_IMODE(os.stat(tmp_path / "robot.sock").st_mode) == 0o600
        server._peer_uid = lambda connection: os.getuid() + 1          # someone else's process
        from websockets.sync.client import unix_connect

        with unix_connect(str(tmp_path / "robot.sock")) as connection:
            connection.send(_json.dumps({"type": "join", "name": "Kit"}))
            assert "only the life's account" in _json.loads(connection.recv(timeout=10))["error"]
    finally:
        server.stop()


def test_the_library_reads_no_subtitles_through_a_link_and_takes_no_other_sites_page(tmp_path):
    """A film's subtitle file that was a link (to anything shaped like subtitles elsewhere on
    the world PC) was read and its words served; and the standalone library (``python -m
    world.library serve``, for the realistic world) took requests from any site's page in a
    browser on the home network, which the world's own routes refuse."""
    from synthetic_library import write_library

    from world.library import Library, create_app

    root = write_library(tmp_path / "lib")
    film = next(root.glob("films/*.mp4"))
    secret = tmp_path / "elsewhere.srt"
    secret.write_text("1\n00:00:00,000 --> 00:00:30,000\nthe owner's private words\n")
    for side in film.parent.glob(film.stem + ".*"):
        if side.suffix in (".srt", ".vtt"):
            side.unlink()
    film.with_suffix(".srt").symlink_to(secret)
    film.with_name(film.stem + ".transcript.jsonl").symlink_to(secret)
    library = Library(root)
    item = next(i for i in library.items.values() if i.kind == "film")
    assert not any("private" in line[2] for line in library.dialogue(item.id))
    client = TestClient(create_app(library))
    assert client.get("/catalogue").status_code == 200
    assert client.get("/catalogue", headers={"Origin": "http://elsewhere.example"}).status_code == 403


def test_a_look_up_is_cleaned_whole_before_it_is_cut_or_split():
    """The gateway cut a search to 400 characters before cleaning it, so a phone number at the
    cut lost the digits that made it one and the rest left the house; and an address's path
    was cleaned segment by segment, so a number written across its slashes was never seen."""
    from world.web_gateway import MAX_QUERY, Gateway
    from world.web_privacy import Sanitiser

    gateway = Gateway({"searxng": "", "blocklist": []})
    query = "c" * (MAX_QUERY - 12) + " call 912 34 567 tonight"     # the cut falls after "912 34"
    result = gateway.search(query)
    assert "912" not in result["query"] and result["removed"].get("phones") == 1
    assert len(result["query"]) <= MAX_QUERY
    url = Sanitiser().clean_url("https://example.org/call/912/34/567/now?x=1")
    assert "912" not in url.text and "/now" in url.text and url.removed == {"phones": 1}
    kept = Sanitiser().clean_url("https://example.org/a%2Fb/c")
    assert kept.text == "https://example.org/a%2Fb/c"


def test_an_act_is_never_applied_twice_after_a_reconnect():
    """``RealisticWorld`` met a connection that dropped after an act had gone out by joining
    again and sending the act once more: the world, which had applied it already, applied it
    twice (a line said twice, a second grab). An act that was sent is now never sent again;
    the join's observation answers it."""
    from test_world_server import BEING as SERVED_BEING, serving

    from world.api import Action
    from world.realistic_client import RealisticWorld

    world = World(seed=0, start="12:00", people=False)
    said = []
    say = world._say
    world._say = lambda agent, text, source="": (said.append(text), say(agent, text, source))[1]
    with serving(world, pace="lockstep") as port:
        client = RealisticWorld(f"ws://127.0.0.1:{port}/ws", being_token=SERVED_BEING, timeout=10, backoff=0.05)
        client.join("Ada")
        receive, dropped = client._receive, []

        def drop_once(name):
            if not dropped:
                dropped.append(True)
                raise ConnectionError("the line dropped on the way back")
            return receive(name)

        client._receive = drop_once
        client.act("Ada", Action(say="only once"))
        time.sleep(0.3)
        client._receive = receive
        client.act("Ada", Action())
        client.leave("Ada")
    assert said.count("only once") == 1, said


def test_a_lost_act_the_world_never_applied_is_sent_again_and_one_it_cannot_vouch_for_is_not():
    """With the act numbers, a world that says which act it applied last gets an act again only
    when it never applied it (the line dropped on the way there); a world that does not say
    (the realistic world, as yet) never gets an act twice."""
    from test_realistic_world import FakeWorld

    from world.api import Action
    from world.realistic_client import RealisticWorld

    for says in (True, False):
        fake = FakeWorld()
        fake.says_acted = says
        client = RealisticWorld(fake.url, admin_token="", timeout=5, backoff=0.05)
        client.join("Ada")
        client.act("Ada", Action())                          # applied: the world knows act 1
        fake.drop_acts = 1                                   # act 2 is lost on the way there
        obs = client.act("Ada", Action(forward=0.5))
        assert len(fake.acts) == (2 if says else 1) and obs.tick == len(fake.acts), says
        client.close()
        fake.server.shutdown()


def test_a_fast_step_does_not_pass_through_a_wall():
    """Walking checked only where a step ends: a body whose step in one tick is longer than its
    width (a fast body file, a small body) ended on the far side of a thin wall as if it were
    not there. The whole way of the step is checked now."""
    from world.api import Action

    world = World(seed=0, start="12:00", people=False)
    world.join("Ada")
    agent = world.agent("Ada")
    world.place_agent("Ada", 4.6, 4.0, 0.0)                  # facing the hall's west wall (x = 5)
    assert world._body_blocked(5.8, 4.0, agent.radius, agent.id) is None   # free beyond it
    agent.walk_speed = 6.0                                   # 1.2 m a tick
    obs = world.act("Ada", Action(forward=1.0))
    assert agent.x < 5.0, f"walked through the wall to x = {agent.x:.2f}"
    assert any("bumped" in e for e in obs.events)


def test_the_snapshots_format_says_what_is_written(tmp_path):
    """The format promised a ``session`` line when a research session begins, which neither
    world writes: a session's beginning is a new segment whose head lists it. Every kind of
    line written is described, and the session line as it is."""
    import re

    from world import snapshots
    from world.snapshots import SnapshotWriter, lines

    world = World(seed=0, start="12:00", people=False)
    world.join("Ada")
    writer = SnapshotWriter(tmp_path, rate=5.0, mode="session", fsync=False).attach(world)
    writer.begin_session("s-1")
    world.step(3)
    sealed = writer.end_session("s-1")
    writer.close()
    written = [line for info in sealed for line in lines(tmp_path / info["file"])]
    doc = snapshots.__doc__
    for kind in {line["k"] for line in written}:
        assert f'"k": "{kind}"' in doc, kind
    session = [line for line in written if line["k"] == "session"]
    assert session and all(set(line) == {"k", "n", "t", "end"} for line in session)
    described = re.search(r'\{"k": "session"[^}]*\}', doc).group(0)
    assert '"begin"' not in described and '"end"' in described, described
    assert written[0]["k"] == "head" and written[0]["sessions"] == ["s-1"]


def test_a_fast_walk_to_something_does_not_pass_through_a_closed_door():
    """``go_to``'s own walking (``world/skills.py``) checked only where each step ends too: a
    fast body walked a planned path through a door closed after the plan was made."""
    import copy

    from world.api import Action
    from world.skills import Goal, Skill

    world = World(seed=0, start="12:00", people=False)
    world.join("Ada")
    agent = world.agent("Ada")
    world.place_agent("Ada", 4.6, 6.0, 0.0)                  # west of the closed bedroom door (x = 5)
    assert not world.doors["bedroom_door"].open
    agent.spec = copy.copy(agent.spec)
    agent.spec.walk_speed = 6.0                              # 1.2 m a tick
    assert world._body_blocked(5.8, agent.y, agent.radius, agent.id) is None
    agent.skill = Skill("go_to", None, path=[(5.8, agent.y)], goal=Goal("point", 6.5, agent.y), what="there")
    obs = world.act("Ada", Action())
    assert agent.x < 5.0, f"walked through the closed door to x = {agent.x:.2f}"
    assert any("door is closed" in e for e in obs.events)


def test_a_detection_off_the_axis_is_placed_at_its_true_elevation():
    """A real detector gives a box; ``locate`` took the elevation as the box's vertical angle
    in the image (``atan(ty)``), which is the true elevation only on the image's middle
    column. The worlds' elevation (and ``to_map``'s) is the angle above the plane through
    the eye: off to the side the robot put a thing too high or too low (6 degrees at 40
    degrees aside, 25 below), and the being met another geometry than in the worlds."""
    import math

    from world.robot.driver import CameraFrame, Detection
    from world.robot.perception import locate

    frame = CameraFrame(hfov=math.radians(90.0), vfov=math.radians(90.0))
    bearing, elevation = math.radians(40.0), math.radians(-25.0)
    tx, ty = math.tan(bearing), math.tan(elevation) / math.cos(bearing)     # where it is in the image
    cx, cy = (1.0 - tx / math.tan(frame.hfov / 2)) / 2.0, (1.0 - ty / math.tan(frame.vfov / 2)) / 2.0
    found = locate(Detection("cup", box=(cx - 0.01, cy - 0.01, cx + 0.01, cy + 0.01), distance=2.0), frame)
    assert found is not None
    assert abs(found[0] - bearing) < 1e-6
    assert abs(found[1] - elevation) < 1e-6, f"{math.degrees(found[1]):.2f} degrees, not -25"


def test_a_robot_body_that_shuts_down_walking_is_carried_to_its_charger_once_and_charges():
    """Falling asleep left a body's speed as it was: a robot body whose battery ran out while
    it walked kept "walking" for ever (footsteps, a walker's draw on the battery), so it was
    never still at its charger and never charged; and the rescue that carried it there was
    done again every tick after, each time said."""
    from world import sensing
    from world.api import Action

    world = World(seed=0, start="12:00", people=False, body="optimus_like")
    world.join("Ada")
    agent = world.agent("Ada")
    for _ in range(3):
        world.act("Ada", Action(forward=1.0))
    senses = sensing.of(agent)
    senses.robot.soc = 0.0
    world.act("Ada", Action(forward=1.0))
    assert agent.asleep and senses.shut_down
    world.act("Ada", Action())
    assert agent.speed == 0.0, "a body shut down still walks"
    told = []
    for _ in range(int(sensing.RESCUE_SECONDS / 0.2) + 100):
        told += [e for e in world.act("Ada", Action()).events if "carried you" in e]
    assert len(told) == 1, f"carried {len(told)} times"
    assert senses.robot.charging


def test_a_world_in_process_takes_no_view_past_the_largest_any_use_needs():
    """The size cap held on the socket only: code calling ``World.set_view``, ``set_media`` or
    ``set_depth`` in process (the life beside its world) could still ask for a 30,000 px view,
    a size that is no number, or depth "maybe". Each is refused there too."""
    world = World(seed=0, start="12:00", people=False)
    world.join("Ada")
    joined = world.agent("Ada").view_size
    for setter, value in ((world.set_view, 1100), (world.set_view, -1), (world.set_view, 64.5),
                          (world.set_view, "large"), (world.set_view, float("nan")), (world.set_view, True),
                          (world.set_media, 10 ** 6), (world.set_depth, "maybe")):
        with pytest.raises(ValueError):
            setter("Ada", value)
    assert world.agent("Ada").view_size == joined                  # what it joined with, unchanged
    world.set_view("Ada", 64)
    world.set_depth("Ada", False)
    assert world.observe("Ada").view_size == 64
    with pytest.raises(ValueError):
        World(seed=0, view_size=5000)


def test_a_rescued_robot_body_charges_in_a_home_whose_charger_is_hemmed_in(tmp_path):
    """The rescue put a shut-down body on the free floor nearest a spot half a metre from the
    charger; in a home where that is farther than the docking range (0.8 m), it was never
    docked and never charged. Now it is put where it docks: a free spot within the range, or,
    when there is none, where it is put is its dock while it stays there."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import home_scans

    from world import sensing
    from world.api import Action
    from world.homes import place_for
    from world.realistic.import_home import import_scan

    import_scan(home_scans.roomplan_json(tmp_path), tmp_path / "home", "synthetic", None, log=lambda *_: None)
    world = World(seed=0, place=place_for(str(tmp_path / "home")), people=False, body="optimus_like")
    world.join("Ada")
    agent = world.agent("Ada")
    x, y, _ = world.thing_position(sensing.charger(world))
    for x0, y0, x1, y1 in ((x - 1.6, y - 1.6, x + 1.6, y - 0.15), (x - 1.6, y + 0.15, x + 1.6, y + 1.6),
                           (x - 1.6, y - 0.15, x - 0.15, y + 0.15), (x + 0.15, y - 0.15, x + 1.6, y + 0.15)):
        world.blockers.rects.append(("crates", x0, y0, x1, y1))           # the charger hemmed in
    nearest = world.free_spot(x, y - 0.5, agent.id)
    assert math.hypot(nearest[0] - x, nearest[1] - y) > 0.8
    away = max(((px * 0.5, py * 0.5) for px in range(1, 16) for py in range(1, 8)
                if world._body_blocked(px * 0.5, py * 0.5, agent.radius, agent.id) is None),
               key=lambda p: math.hypot(p[0] - x, p[1] - y))
    world.place_agent("Ada", *away)                              # it runs flat far from the charger
    senses = sensing.of(agent)
    senses.robot.soc = 0.0
    world.act("Ada", Action())
    assert senses.shut_down
    for _ in range(int(sensing.RESCUE_SECONDS / 0.2) + 50):
        world.act("Ada", Action())
    assert senses.robot.charging, "rescued, and never charged"



def test_a_robot_bodys_charger_stands_inside_the_home(tmp_path):
    """``ensure_charger`` put the charger "in the house" at the designed house's spot, by its
    bedroom wall: in an imported home that spot is outside every wall (the importer's
    synthetic home spans y 0 to 4, the spot is at y 7.7), where a robot body can never walk
    to charge. In a home whose rooms do not hold that spot it stands on free floor where the
    being wakes."""
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import home_scans

    from world import sensing
    from world.homes import place_for
    from world.realistic.import_home import import_scan

    import_scan(home_scans.roomplan_json(tmp_path), tmp_path / "home", "synthetic", None, log=lambda *_: None)
    for place in (None, place_for(str(tmp_path / "home"))):
        world = World(seed=0, place=place, people=False, body="optimus_like")
        world.join("Ada")
        x, y, _ = world.thing_position(sensing.charger(world))
        zone = world.place.zone(world.place.zone_at(x, y))
        assert zone is not None and zone.indoor, f"the charger stands at ({x:.2f}, {y:.2f}), outside the home"
        if place is None:
            assert (x, y) == sensing.CHARGER_AT                # the designed house's, as it was
