"""The world over a socket, the owner's page, and how fast the world runs.

The server runs in-process on a free port (uvicorn in a thread); beings connect through
``RemoteWorld`` exactly as a brain on another machine would. The page test drives a
real headless Chromium through Playwright (node), skipped where that is not installed.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest

from world import Action, World
from world.api import TICK_SECONDS

pytest.importorskip("websockets")
uvicorn = pytest.importorskip("uvicorn")

from world.client import RemoteWorld  # noqa: E402
from world.server import create_app  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
#: The test worlds' tokens (world/join_tokens.py): the owner's, and what the being joins with.
ADMIN = "test-world-admin-" + "0" * 24
BEING = "test-world-being-" + "1" * 24


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def serving(world: World, pace: str = "realtime", speed: float = 4.0, **options):
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(world, pace, speed, admin_token=ADMIN, being_token=BEING,
                                                      **options),
                                           host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 15
    while not server.started:
        if time.time() > deadline:
            raise RuntimeError("the server did not start")
        time.sleep(0.02)
    try:
        yield port
    finally:
        server.should_exit = True
        thread.join(10)


def test_a_being_lives_over_the_socket():
    world = World(seed=0, start="12:00", people=False)
    with serving(world) as port:
        remote = RemoteWorld(f"ws://127.0.0.1:{port}/ws", view_size=48, token=BEING)
        obs = remote.join("Ada")
        assert obs.agent == "Ada" and obs.view_size == 48 and len(obs.view) == 48 * 48 * 3
        start = obs.body.position
        tick = obs.tick
        for _ in range(5):
            obs = remote.act("Ada", Action(forward=1.0))
        assert obs.tick > tick
        assert math.dist(obs.body.position, start) > 0.5
        obs = remote.act("Ada", Action(say="hello"))
        assert any(h.own and h.text == "hello" for h in obs.heard)
        remote.disconnect("Ada")                               # the body stays...
        time.sleep(0.3)
        assert "Ada" in world.names
        obs = remote.join("Ada")                               # ...and is taken back
        assert math.dist(obs.body.position, start) > 0.5
        remote.leave("Ada")
        time.sleep(0.3)
        assert "Ada" not in world.names


def test_lockstep_steps_when_every_being_has_acted():
    world = World(seed=0, start="12:00", people=True)
    with serving(world, pace="lockstep") as port:
        a = RemoteWorld(f"ws://127.0.0.1:{port}/ws", token=BEING)
        b = RemoteWorld(f"ws://127.0.0.1:{port}/ws", token=BEING)
        a.join("Ada")
        b.join("Bo")
        tick = world.tick
        results = {}
        threads = [threading.Thread(target=lambda: results.__setitem__("a", a.act("Ada", Action(turn=1.0)))),
                   threading.Thread(target=lambda: results.__setitem__("b", b.act("Bo", Action(turn=-1.0))))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(10)
        assert results["a"].tick == results["b"].tick == tick + 1
        assert results["a"].body.heading == pytest.approx(2.0 * TICK_SECONDS, abs=1e-4)
        t0 = time.time()
        n = 0
        while n < 50:                                           # one being alone: as fast as it acts
            n += 1
            threads = [threading.Thread(target=a.act, args=("Ada", Action())),
                       threading.Thread(target=b.act, args=("Bo", Action()))]
            [t.start() for t in threads]
            [t.join(10) for t in threads]
        assert world.tick == tick + 1 + 50
        assert time.time() - t0 < 50 * TICK_SECONDS             # faster than real time
        a.leave("Ada")
        b.leave("Bo")


def test_lockstep_goes_on_without_a_being_that_stopped_acting(capsys):
    """The Godot world's test (test_realistic_world.py) against the reference server: a
    connection left open but no longer acting holds lockstep only ``lockstep_patience``."""
    from lockstep_checks import lockstep_patience_checks

    with serving(World(seed=0, start="12:00", people=False), pace="lockstep", lockstep_patience=1.0) as port:
        silent = RemoteWorld(f"ws://127.0.0.1:{port}/ws", token=BEING, timeout=30)
        busy = RemoteWorld(f"ws://127.0.0.1:{port}/ws", token=BEING, timeout=30)
        lockstep_patience_checks(silent, busy, 1.0)
        silent.leave("Ada")
        busy.leave("Kit")
    said = capsys.readouterr().out
    assert "lockstep: Ada has not acted in 1 s" in said and "lockstep: Ada acts again" in said


def test_the_map_and_state_are_served():
    import httpx

    world = World(seed=0, start="12:00")
    with serving(world) as port:
        plan = httpx.get(f"http://127.0.0.1:{port}/api/map").json()
        state = httpx.get(f"http://127.0.0.1:{port}/api/state").json()
        page = httpx.get(f"http://127.0.0.1:{port}/").text
    assert {w["kind"] for w in plan["walls"]} == {"wall", "window", "fence"}
    assert plan["mirrors"][0]["id"] == "mirror"
    assert {a["name"] for a in state["agents"]} == {"Marit", "Tobias", "Ingrid", "Nora"}
    assert "<canvas" in page and "/ws" in page
    import re
    assert "<script src" not in page and "<link" not in page                          # works offline
    assert not re.search(r"https?://", page)


def _node() -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    roots = [os.environ.get("NODE_PATH", ""), "/opt/node22/lib/node_modules", "/usr/lib/node_modules",
             "/usr/local/lib/node_modules"]
    for root in filter(None, roots):
        if (Path(root) / "playwright").exists():
            return root
    pytest.skip("playwright for node is not installed")


def test_the_owner_visits_walks_and_is_heard(tmp_path):
    node_path = _node()
    world = World(seed=0, start="12:00", people=True)
    world.join("Ada")
    world.place_agent("Ada", 6.6, -1.0, -math.pi / 2)          # in the garden by the front door
    shot = os.environ.get("WORLD_SCREENSHOT")                  # docs/world.png is taken this way
    with serving(world, speed=2.0) as port:
        remote = RemoteWorld(f"ws://127.0.0.1:{port}/ws", token=BEING)
        remote.join("Ada")
        heard, stop = [], threading.Event()

        def live():
            while not stop.is_set():
                obs = remote.act("Ada", Action())
                heard.extend((h.speaker, h.text) for h in obs.heard)

        thread = threading.Thread(target=live, daemon=True)
        thread.start()
        args = ["node", str(ROOT / "tests" / "world_visit.js"), f"http://127.0.0.1:{port}", "Owner",
                "hello little one"] + ([shot] if shot else [])
        out = subprocess.run(args, capture_output=True, text=True, timeout=120,
                             env=dict(os.environ, NODE_PATH=node_path, WORLD_JOIN_TOKEN=ADMIN))
        time.sleep(1.0)
        stop.set()
        thread.join(10)
        remote.leave("Ada")
    assert out.returncode == 0, out.stderr[-2000:]
    report = json.loads(out.stdout.strip().splitlines()[-1])
    assert report["errors"] == []
    assert math.dist(report["start"][:2], report["end"][:2]) > 0.8        # the avatar walked
    assert report["end"][2] != pytest.approx(report["start"][2])           # and turned
    assert "hello little one" in report["log"]
    assert ("Owner", "hello little one") in heard                           # the being heard it


def cpu_seconds(work) -> float:
    """Seconds of this thread's CPU that ``work()`` took: what the work costs, whatever else
    the machine is doing. On a loaded machine the scheduler takes the CPU away for a while;
    the wall clock counts that time, this does not (a benchmark on the wall clock measured
    956 ticks a second, and 591, on a shared machine with a load average of 9 to 12)."""
    began = time.thread_time()
    work()
    return time.thread_time() - began


def test_the_benchmark_clock_counts_the_work_and_not_the_wait():
    """What the scheduler does to a loaded machine, as a sleep does it: the time off the
    CPU is not counted, the time on it is."""
    assert cpu_seconds(lambda: time.sleep(0.3)) < 0.05

    def spin(seconds: float = 0.05) -> None:
        began = time.thread_time()
        while time.thread_time() - began < seconds:
            pass
    assert cpu_seconds(spin) >= 0.05
    assert cpu_seconds(lambda: (spin(), time.sleep(0.3))) < 0.3


def test_the_world_runs_much_faster_than_real_time():
    """The reference world's cost in CPU time (``cpu_seconds``): a tick with one being and
    three people costs at most 1.5 ms in the old five-room house (the named house ``small``:
    130 times real time, a tick is 0.2 s of its life; about 1 ms on an idle machine,
    ``docs/houses.md``) and at most two and a half in the large designed house, with four times
    as much to see (80 times real time; about 1.6 ms idle); a 224x224 view with the mirror in it
    at most 150 ms. Each floor sits about a third below what an idle machine measures, the best
    of five runs: a shared machine's neighbours cost CPU time too (the same run measured 660 to
    1,000 ticks a CPU second in the small house beside the slow tests), and a real slowdown of
    half again still fails."""
    from world.place import load_place

    def speed(place) -> float:
        world = World(seed=0, start="16:35", place=place)      # Marit, Tobias and Ingrid all at home
        world.join("Ada")
        world.place_agent("Ada", 3.6, 2.0, math.pi)
        world.run(5)
        assert sum(p.agent.present for p in world.people.values()) == 3

        def ticks() -> None:
            for _ in range(1000):
                world.act("Ada", Action(turn=0.2))
        return max(1000 / max(cpu_seconds(ticks), 1e-9) for _ in range(5))

    for name, place, least in (("the small house", load_place("small"), 650), ("the large house", None, 400)):
        best = speed(place)
        print(f"\n  {best:.0f} ticks a CPU second with one being and three people in {name} "
              f"({best * TICK_SECONDS:.0f} times real time)")
        assert best >= least, name
    world = World(seed=0, start="16:35")
    world.join("Ada")
    world.set_view("Ada", 224)
    world.place_agent("Ada", 6.0, 6.5, math.pi / 2)            # the mirror: two passes

    def views() -> None:
        for _ in range(10):
            world.observe("Ada")
    ms = cpu_seconds(views) / 10 * 1000
    print(f"  {ms:.1f} CPU ms per 224x224 view with the mirror in it")
    assert ms < 150
