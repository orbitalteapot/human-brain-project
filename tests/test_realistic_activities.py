"""Activities (API 2) in the realistic world, end to end: a Godot world and the owner's
library service (``python -m world.library serve``) on this machine, a being on the
sofa. Skipped without a Godot 4.3+ binary (``GODOT_BIN``); the render test also needs
``xvfb-run``. The admin token the world now requires is tested here too.
"""

from __future__ import annotations

import math
import os
import shutil
import socket
import stat
import threading
import time

import pytest

from synthetic_library import LINES, write_library
from test_realistic_world import GODOT, GodotWorld, needs_godot
from world.api import Action
from world.realistic_client import RealisticWorld, WorldError

uvicorn = pytest.importorskip("uvicorn")


class LibraryService:
    def __init__(self, root):
        from world.library import Library, create_app

        self.library = Library(root)
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(create_app(self.library), host="127.0.0.1", port=self.port,
                                                    log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        deadline = time.time() + 15
        while not self.server.started:
            assert time.time() < deadline, "the library service did not start"
            time.sleep(0.02)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def close(self) -> None:
        self.server.should_exit = True
        self.thread.join(10)


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    service = LibraryService(write_library(tmp_path_factory.mktemp("library")))
    yield service
    service.close()


@pytest.fixture(scope="module")
def _house(library):
    if GODOT is None:
        pytest.skip("no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")
    world = GodotWorld(extra=["--library", library.url, "--no-people"])
    yield world
    out = world.output()
    world.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]


@pytest.fixture
def godot_house(_house, request):
    """The module's world, for one test: what the test connected is closed after it, and a
    test that failed leaves a fresh world to the next (GodotWorld.after)."""
    yield _house
    _house.after(request.node)


def _screen(obs):
    return next((m for m in obs.media if m.source == "screen"), None)


def _wait(world, name, test, ticks=60, action=None):
    for _ in range(ticks):
        obs = world.act(name, action or Action())
        if test(obs):
            return obs
        time.sleep(0.03)                       # the world fetches from the library between ticks
    raise AssertionError("waited in vain")


def _ready(world, library, timeout=20.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if len(world.catalogue()) == len(library.library.items):
            return
        time.sleep(0.2)
    raise AssertionError("the world did not load the library")


@needs_godot
def test_admin_calls_need_the_token(godot_house):
    mode = stat.S_IMODE(os.stat(godot_house.token_file).st_mode)
    assert mode == 0o600 and len(godot_house.token) >= 32               # the owner's alone
    stranger = RealisticWorld(godot_house.url, admin_token="", timeout=30)
    assert stranger.hello()["api"] >= 2                                   # hello stays open (API 3 now)
    for call in (stranger.snapshot, lambda: stranger.set_time(3.0), lambda: stranger.control("play")):
        with pytest.raises(WorldError, match="admin token"):
            call()
    wrong = RealisticWorld(godot_house.url, admin_token="0" * 48, timeout=30)
    with pytest.raises(WorldError, match="admin token"):
        wrong.place("Marit", 1.0, 1.0)
    assert "agents" in godot_house.client(timeout=30).snapshot()
    stranger.close(), wrong.close()


@needs_godot
def test_watching_together_in_the_realistic_world(godot_house, library):
    world = godot_house.client(timeout=60)
    _ready(world, library)
    film = library.library.of_kind("film")[0]
    world.join("Ada")
    world.place("Ada", 2.8, 2.2, math.pi / 2)
    assert world.act("Ada", Action(verb="sit", target="sofa")).events == ["you sat down on the sofa"]
    idle = _screen(world.act("Ada", Action()))
    assert idle is not None and idle.item == "" and f"[{film.id}]" in idle.text       # the library on the screen
    obs = world.act("Ada", Action(verb="watch", target="tv"))                         # alone: the TV picks
    assert obs.events == [f"you put on {film.title}"]
    assert [e[2:] for e in world.log() if e[2] == "watch"][-1] == ["watch", "tv", f"you put on {film.title}"]
    heard = []
    obs = _wait(world, "Ada", lambda o: heard.extend(h.text for h in o.heard if h.speaker == "film")
                or len(heard) >= 2, ticks=40)
    assert heard[:2] == [LINES[0][2], LINES[1][2]]
    obs = _wait(world, "Ada", lambda o: _screen(o) is not None and _screen(o).frame is not None)
    screen = _screen(obs)
    assert screen.frame_size == 224 and len(screen.frame) == 224 * 224 * 3 and screen.playing
    assert world.control("pause")["state"]["playing"] is False
    world.control("seek", seconds=7.0)
    obs = _wait(world, "Ada", lambda o: _screen(o).text == LINES[2][2]
                and _screen(o).frame == library.library.frame(film.id, 7.0, 224, "letterbox").tobytes())
    assert not _screen(obs).playing and _screen(obs).position == pytest.approx(7.0)
    obs = world.act("Ada", Action(look=(-1.4, 0.0)))                                  # it looks away
    assert _screen(obs) is None
    world.act("Ada", Action(look=(1.4, 0.0)))
    obs = world.act("Ada", Action(verb="watch", target=f"tv:{film.id}"))              # chosen by id
    assert obs.events == [f"you put on {film.title}"]
    history = world.snapshot()["activities"]["history"]
    assert [h[2] for h in history if h[1] == "Ada"][-1] == "play"
    world.control("stop")
    world.close()


@needs_godot
def test_reading_cooking_and_the_board_in_the_realistic_world(godot_house, library):
    world = godot_house.client(timeout=60)
    _ready(world, library)
    book = library.library.of_kind("book")[0]
    world.join("Kit")
    world.place("Kit", 10.9, 2.0, 0.0)                                                # at the study shelf
    obs = _wait(world, "Kit", lambda o: any(s.id == book.id for s in o.seen))
    obs = world.act("Kit", Action(verb="read", target=book.id))
    assert obs.events == [f"you took {book.title}", f"you opened {book.title} at page 1 of 5"]
    page = next(m for m in obs.media if m.source == "book")
    assert page.text == library.library.page(book.id, 1) and page.duration == 5
    assert world.act("Kit", Action(verb="read", target=book.id)).events == ["you turned the page: page 2 of 5"]
    world.act("Kit", Action(verb="drop"))
    world.place("Kit", 10.0, 2.5, math.pi / 2)                                         # at the desk: the board
    assert world.act("Kit", Action(verb="play", target="board:2")).events == [
        "you moved the token to stone 1", "you moved the token to stone 2"]
    world.place("Kit", 8.4, 6.8, math.pi / 2)                                          # the kitchen counter
    world.act("Kit", Action(verb="grab", target="eggs"))
    world.place("Kit", 10.9, 5.5, 0.0)                                                 # at the stove
    assert world.act("Kit", Action(verb="put", target="stove")).events == ["you put the eggs on the stove"]
    assert world.act("Kit", Action(verb="cook", target="stove")).events == ["you started cooking the eggs"]
    world.advance(31.0)
    assert "the meal is ready" in world.act("Kit", Action()).events
    meal = next(t for t in world.snapshot()["things"] if t["kind"] == "meal")
    assert meal["on"] == "stove"
    world.close()


@needs_godot
def test_ball_and_hide_and_find_with_the_owner_in_the_realistic_world(godot_house, library):
    """The owner (a visitor connection, as the visit client is) throws the ball; the
    being, hands out, catches it; then hides it from the owner and the owner finds it."""
    import json

    from websockets.sync.client import connect

    world = godot_house.client(timeout=60)
    world.join("Bo")
    with connect(godot_house.url) as owner:
        owner.send(json.dumps({"type": "join", "name": "Owner", "kind": "visitor", "token": godot_house.token}))
        while json.loads(owner.recv(timeout=30)).get("type") != "joined":
            pass
        bo = next(a["id"] for a in world.snapshot()["agents"] if a["name"] == "Bo")
        world.place("Bo", 2.0, 1.0, 0.0)
        world.place("Owner", 4.5, 1.0, math.pi)                                       # face to face, 2.5 m
        world.act("Bo", Action())
        owner.send(json.dumps({"type": "verb", "verb": "grab", "target": "ball"}))
        world.place("Owner", 4.1, 1.0, math.pi)
        world.act("Bo", Action())
        holding = lambda: next(a["holding"] for a in world.snapshot()["agents"] if a["name"] == "Owner")  # noqa: E731
        if holding() != "ball":                                                       # the ball rolled: hand it over
            owner.send(json.dumps({"type": "verb", "verb": "grab", "target": "ball"}))
            world.act("Bo", Action())
        assert holding() == "ball"
        world.act("Bo", Action(verb="play"))                                          # hands out
        owner.send(json.dumps({"type": "verb", "verb": "play", "target": bo}))
        events = []
        for _ in range(4):
            events += world.act("Bo", Action(verb="play")).events
        assert "Owner threw you the ball" in events and "you caught the ball" in events, events
        events = world.act("Bo", Action(verb="play", target="hide")).events
        assert events == ["you are hiding the ball from Owner"]
        world.place("Bo", 4.3, 2.9, math.pi / 2)                                      # by the basket
        events = world.act("Bo", Action(verb="put", target="basket")).events
        assert events == ["you put the ball in the basket", "you hid the ball in the basket"]
        world.place("Owner", 4.3, 1.7, math.pi / 2)                                   # the owner looks there
        for _ in range(4):
            events += world.act("Bo", Action()).events
        assert "Owner found the ball" in events
        score = world.snapshot()["activities"]["hide"]
        assert score["found"] and score["hidden"] == "basket"
    world.close()


# ------------------------------------------------------- a slow library, lockstep --
#: A film whose first line begins in its first tick: said in the tick it was put on.
EARLY = [(0.1, 0.4, "Wren: Hush, it is starting."), (0.5, 2.5, LINES[0][2]), (3.5, 5.5, LINES[1][2])]


@pytest.fixture(scope="module")
def _slow_house(tmp_path_factory):
    """A world of its own whose library answers late: a film's dialogue 0.4 s after it is
    asked for, each frame 0.05 s (a slow NAS, a loaded machine: CI run 51891329676)."""
    if GODOT is None:
        pytest.skip("no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")
    from synthetic_library import _clock, write_film

    root = tmp_path_factory.mktemp("slow_library")
    (root / "films").mkdir()
    film = write_film(root / "films" / "Early.Words.2022.mp4")
    film.with_suffix(".srt").write_text("".join(f"{n}\n{_clock(a)} --> {_clock(b)}\n{text}\n\n"
                                                for n, (a, b, text) in enumerate(EARLY, 1)))
    service = LibraryService(root)
    slow = service.library
    service.frame_now, dialogue = slow.frame, slow.dialogue        # the answers, at once (for the test)
    slow.dialogue = lambda item_id: (time.sleep(0.4), dialogue(item_id))[1]
    slow.frame = lambda *args, **kwargs: (time.sleep(0.05), service.frame_now(*args, **kwargs))[1]
    world = GodotWorld(extra=["--library", service.url, "--no-people"])
    world.service = service
    yield world
    out = world.output()
    world.close()
    service.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]


@pytest.fixture
def slow_house(_slow_house, request):
    yield _slow_house
    _slow_house.after(request.node)


@needs_godot
def test_a_slow_library_changes_nothing_the_being_perceives(slow_house):
    """Under lockstep the world waits for the library: each film line is heard in the tick it
    begins (the first one in the very tick the film was put on, its dialogue arriving after
    that tick ran), and each observation's frame is the film at that tick, never an older one."""
    service = slow_house.service
    world = slow_house.client(timeout=60)
    _ready(world, service)
    film = service.library.of_kind("film")[0]
    world.join("Ada")
    world.place("Ada", 2.8, 2.2, math.pi / 2)
    world.act("Ada", Action(verb="sit", target="sofa"))
    obs = world.act("Ada", Action(verb="watch", target="tv"))
    put_on = obs.tick
    seen = [obs]
    for _ in range(18):
        seen.append(world.act("Ada", Action()))
    heard = [(o.tick - put_on, h.text) for o in seen for h in o.heard if h.speaker == "film"]
    assert heard == [(0, EARLY[0][2]), (2, EARLY[1][2]), (17, EARLY[2][2])]
    for k, o in enumerate(seen):
        screen = _screen(o)
        assert o.tick == put_on + k and screen.position == pytest.approx(0.2 * (k + 1))
        assert screen.frame == service.frame_now(film.id, round(0.2 * (k + 1), 3), 224, "letterbox").tobytes(), k
    world.control("stop")


@needs_godot
def test_a_kicked_ball_rolls_in_its_tick_under_lockstep(slow_house):
    """As in the reference world: it rolls in the tick it is kicked (up to 1.6 m, stopped by
    what it meets) and then lies still, however many physics frames pass between ticks."""
    world = slow_house.client(timeout=60)
    world.join("Bo")
    ball = lambda: next(t for t in world.snapshot()["things"] if t["id"] == "ball")  # noqa: E731
    before = ball()
    world.place("Bo", before["x"] - 0.5, before["y"], 0.0)                           # behind it, facing +x
    assert "you kicked the ball" in world.act("Bo", Action(verb="play", target="ball")).events
    kicked = ball()
    rolled = kicked["x"] - before["x"]
    assert 0.15 < rolled <= 1.6 + 1e-6 and kicked["y"] == pytest.approx(before["y"], abs=0.02)
    for _ in range(10):
        world.act("Bo", Action())
        time.sleep(0.05)                                                             # physics frames go by
    still = ball()
    assert (still["x"], still["y"], still["z"]) == (kicked["x"], kicked["y"], kicked["z"])


renders = pytest.mark.skipif(GODOT is None or shutil.which("xvfb-run") is None,
                             reason="rendering needs a Godot binary and xvfb-run")


@renders
def test_the_film_is_on_the_screen_in_the_beings_eyes(library):
    np = pytest.importorskip("numpy")
    server = GodotWorld(render=True, extra=["--library", library.url, "--no-people", "--quality", "low"])
    try:
        world = server.client(view_size=224, timeout=120)
        _ready(world, library, timeout=60)
        world.join("Ada")
        world.place("Ada", 2.6, 2.6, -math.pi / 2)                                    # facing south, the TV ahead
        world.act("Ada", Action(look=(0.62, -0.25)))
        view = lambda o: np.frombuffer(o.view, dtype=np.uint8).reshape(224, 224, 3).astype(int)  # noqa: E731
        world.control("play")
        world.control("pause")
        world.control("seek", seconds=1.0)
        red = view(_wait(world, "Ada", lambda o: o.view is not None, ticks=3))
        for _ in range(8):
            red = view(world.act("Ada", Action()))
            time.sleep(0.2)
        world.control("seek", seconds=7.5)
        for _ in range(8):
            blue = view(world.act("Ada", Action()))
            time.sleep(0.2)
        screen = np.abs(red - blue).sum(-1) > 120                                     # where the picture changed
        assert screen.sum() > 150, screen.sum()
        assert red[screen].mean(0)[0] > red[screen].mean(0)[2] + 60                    # the red shot ...
        assert blue[screen].mean(0)[2] > blue[screen].mean(0)[0] + 60                  # ... then the blue one
        world.close()
    finally:
        out = server.output()
        server.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]
