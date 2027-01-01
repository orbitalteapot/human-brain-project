"""A video call through the house's tablet (``world/video_call.py``, ``docs/calls.md``): the owner
calls the being, and the being can ring the owner. The reference world, its socket and its page;
the being's senses; the rings and their bound; and that nothing of a call is kept (the day-frames
archive, the research record).
"""

from __future__ import annotations

import io
import json
import math
import time

import numpy as np
import pytest

from world import Action, World
from world import video_call
from world.api import Observation

BY_THE_TABLET = (9.78, 6.9, math.pi / 2)            # in the kitchen, facing the tablet on the counter


def _jpeg(color, size=(320, 240)) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def _pcm(seconds=0.2, rate=16000) -> bytes:
    t = np.arange(int(seconds * rate)) / rate
    return (np.sin(2 * math.pi * 220 * t) * 9000).astype("<i2").tobytes()


class Clock:
    """A wall clock the test moves on."""

    def __init__(self):
        self.now = 1_800_000_000.0

    def __call__(self):
        return self.now


def _house(people=False, clock=None, **options) -> World:
    world = World(people=people, start="10:00", **options)
    if clock is not None:
        world.activities.calls = video_call.Calls(world, clock=clock)
    world.join("Ada")
    world.place_agent("Ada", *BY_THE_TABLET)
    return world


def _call(obs):
    return next((m for m in obs.media if m.source == "call"), None)


# ------------------------------------------------------------------ the tablet --
def test_the_tablet_is_in_both_houses_in_the_kitchen_not_in_place_of_the_television():
    from world.place import default_place, load_place

    for place in (default_place(), load_place("small")):
        tablet = next(t for t in place.things if t.kind == "tablet")
        assert tablet.on == "counter" and not tablet.movable and place.zone_at(*tablet.at) == "kitchen"
    assert "tv" in World(people=False).activities.screens


def test_the_owner_calls_and_the_being_sees_and_hears_them_through_the_tablet():
    world = _house(people=True)
    calls = world.activities.calls
    assert calls.start("Owner") == {"ok": True, "calling": "Owner", "item": "call:Owner", "by": "owner"}
    assert calls.frame("Owner", _jpeg((220, 30, 30))) is None
    obs = world.act("Ada", Action())
    call = _call(obs)
    assert (call.item, call.title, call.duration, call.text) == ("call:Owner", "Owner", 0.0, "")
    assert call.frame_size == 224
    picture = np.frombuffer(call.frame, np.uint8).reshape(224, 224, 3)
    assert picture[112, 112, 0] > 180 and picture[112, 112, 2] < 60 and picture[3, 112].max() < 10   # letterboxed
    assert next(s for s in obs.seen if s.id == "tablet").state["call"] is True
    assert obs.call["state"] == "on" and obs.call["with"] == "Owner" and obs.call["by"] == "owner"
    # Its voice: in the being's ears, from the tablet, unnamed; never in the household's.
    world.audio.clear()
    assert calls.audio("Owner", _pcm()) is None
    meta, pcm = world.audio["Ada"][-1]
    assert meta["voice"] and meta["speaker"] == "" and 0.1 < meta["loudness"] < 1.0 and pcm == _pcm()
    people = {a.name for a in world.agents.values() if a.kind == "person"}
    assert people and not people & set(world.audio)
    # Looking away, the picture is gone (the voice is not).
    world.place_agent("Ada", 9.78, 6.9, -math.pi / 2)
    assert _call(world.act("Ada", Action())) is None
    # The being's senses: the caller's face is what its eyes see when it faces the tablet.
    from brain.embodiment import activities as minds

    assert minds.KINDS["call"] == "tablet" and minds.private_view(obs)
    assert minds.media_frame(call, 32)[0, 16, 16] > 0.7
    assert not minds.private_view(Observation(agent="Ada", tick=0, clock=10.0, day=1))
    state = json.dumps(world.snapshot()["activities"]["call"])
    assert '"with": "Owner"' in state and "picture" not in state
    ended = calls.stop("Owner")
    assert ended["with"] == "Owner" and ended["by"] == "owner" and ended["frames"] == 1 and calls.call is None
    assert world.act("Ada", Action()).call == {}


def test_what_the_being_says_goes_back_to_the_caller_when_the_tablet_hears_it():
    world = _house()
    calls = world.activities.calls
    calls.start("Owner")
    world.act("Ada", Action(say="hello"))
    assert list(calls.call.out) == [("said", "hello")]
    calls.call.out.clear()
    calls.voice_from(world.agent("Ada"), _pcm(), 16000, 1.0)
    what, (pcm, rate) = calls.call.out.pop()
    assert what == "voice" and rate == 16000 and 0 < np.abs(np.frombuffer(pcm, "<i2")).max() <= 9000
    world.place_agent("Ada", 1.0, 1.0, 0.0)                      # the living room: out of its hearing
    world.act("Ada", Action(say="far away"))
    calls.voice_from(world.agent("Ada"), _pcm(), 16000, 1.0)
    assert not calls.call.out
    assert video_call.voice_message(b"\1\0", 22050) == b"A" + (22050).to_bytes(4, "little") + b"\1\0"


# ------------------------------------------------------------------ the being rings --
def test_touching_the_tablet_rings_the_owner_at_most_so_often_an_hour():
    clock = Clock()
    world = _house(clock=clock)
    calls = world.activities.calls
    calls.configure(rings_per_hour=2)
    obs = world.act("Ada", Action(verb="touch", target="tablet"))
    assert obs.events == ["you touched the tablet"]                 # nothing says what it is for
    assert calls.ring.by == "Ada" and [n for n, _ in calls.take_notices()] == ["ring"]
    assert next(s for s in world.act("Ada", Action()).seen if s.id == "tablet").state["ringing"] is True
    assert "ring" in {s.kind for s in world.act("Ada", Action()).sounds}
    assert calls.decline("Owner") == {"ok": True, "declined": True} and calls.ring is None
    world.act("Ada", Action(verb="open", target="tablet"))         # opened, as touched
    assert calls.ring is not None
    clock.now += video_call.RING_SECONDS + 1
    world.act("Ada", Action())
    assert calls.ring is None and ("ring_end", "missed") in calls.take_notices()
    world.act("Ada", Action(verb="touch", target="tablet"))         # a third this hour: nothing happens
    assert calls.ring is None and calls.limit.left() == 0
    clock.now += 3601
    world.act("Ada", Action(verb="touch", target="tablet"))
    assert calls.ring is not None
    # Answered, it is a call the being began; the answer is the ring's end.
    assert calls.answer("Owner")["by"] == "being" and calls.ring is None
    assert world.act("Ada", Action()).call["by"] == "being"
    obs = world.act("Ada", Action(verb="touch", target="tablet"))   # during a call a touch hangs up, and no ring
    assert calls.call is None and calls.ring is None and obs.events == ["you touched the tablet"]


def test_it_rings_listed_visitors_only_when_the_owner_allows_it():
    calls = _house().activities.calls
    assert calls.may_ring("Owner", owner=True) and not calls.may_ring("Kari", owner=False)
    calls.configure(visitors=True)
    assert calls.may_ring("Kari", owner=False) and not calls.may_ring("", owner=False)


def test_a_call_ends_when_no_picture_comes_and_what_is_sent_is_bounded():
    world = _house()
    calls = world.activities.calls
    calls.start("Owner")
    assert calls.start("Kari")["error"] == "Owner is on a call through the tablet"
    assert calls.frame("Owner", b"not a picture") is not None
    assert calls.audio("Owner", b"\0" * 64000) is not None                # two seconds at once
    calls.call.seen_at -= video_call.IDLE_SECONDS + 1
    world.act("Ada", Action())
    assert calls.call is None and calls.take_notices()[-1][1]["why"] == "idle"
    assert calls.frame("Owner", _jpeg((1, 1, 1))) == "you are not on a call (start first)"
    assert calls.start("Owner", rate=96000)["ok"] is False
    assert World(people=False, place=_without_tablet()).activities.calls.start("Owner")["ok"] is False


def _without_tablet():
    from world.place import default_place

    place = default_place()
    place.things = [t for t in place.things if t.kind != "tablet"]
    return place


# ------------------------------------------------------------------ over the socket --
def _server(tmp_path, world=None, **options):
    from test_world_server import serving

    from world.join_tokens import digest, write_visitors

    visitors = write_visitors(tmp_path / "visitors.json", {"Kari": {"sha256": digest("kari-" + "7" * 40)}})
    return serving(world or _house(), visitors_file=visitors, **options)


def _connect(port):
    from websockets.sync.client import connect

    return connect(f"ws://127.0.0.1:{port}/ws", max_size=None)


def _reply(ws, wanted=lambda m: True, seconds=5.0):
    deadline = time.time() + seconds
    while time.time() < deadline:
        message = ws.recv(max(0.1, deadline - time.time()))
        if isinstance(message, str):
            data = json.loads(message)
            if data.get("type") in ("call", "error") and wanted(data):
                return data
    raise AssertionError("no reply")


def test_only_the_owner_and_join_token_holders_call_never_a_guest(tmp_path):
    pytest.importorskip("websockets")
    from test_world_server import ADMIN

    with _server(tmp_path, allow_guests=True) as port:
        for name, token in (("Owner", ""), ("Kari", "wrong-" + "0" * 40), ("guest 1", ""), ("Somebody", "x" * 40)):
            for op in ("start", "listen", "answer"):
                with _connect(port) as ws:
                    ws.send(json.dumps({"type": "call", "op": op, "name": name, "token": token}))
                    reply = _reply(ws)
                    assert reply["ok"] is False and reply.get("refused") == "token", reply
                    ws.send(b"F" + _jpeg((1, 1, 1)))                   # no call: a picture is refused
                    assert _reply(ws)["error"] == "messages here are JSON text"
        with _connect(port) as ws:                                   # a listed visitor may call ...
            ws.send(json.dumps({"type": "call", "op": "start", "name": "Kari", "token": "kari-" + "7" * 40}))
            assert _reply(ws)["calling"] == "Kari"
            ws.send(json.dumps({"type": "call", "op": "listen", "name": "Kari", "token": "kari-" + "7" * 40}))
            assert "ring visitors" in _reply(ws)["error"]                # ... but is not rung, unless allowed
            ws.send(json.dumps({"type": "call", "op": "stop"}))
            assert _reply(ws, lambda m: "ended" in m)["ended"]["with"] == "Kari"
        with _connect(port) as ws:
            ws.send(json.dumps({"type": "call", "op": "start", "name": "Owner", "token": ADMIN}))
            assert _reply(ws)["calling"] == "Owner"


def test_a_call_over_the_socket_both_ways_and_it_ends_with_its_connection(tmp_path):
    pytest.importorskip("websockets")
    from test_world_server import ADMIN, BEING

    from world.client import RemoteWorld

    world = _house()
    world.voices = None
    with _server(tmp_path, world) as port:
        remote = RemoteWorld(f"ws://127.0.0.1:{port}/ws", view_size=64, token=BEING)
        remote.join("Ada")
        with _connect(port) as ws:
            ws.send(json.dumps({"type": "call", "op": "start", "name": "Owner", "token": ADMIN}))
            assert _reply(ws)["item"] == "call:Owner"
            ws.send(b"F" + _jpeg((30, 200, 30)))
            ws.send(b"A" + _pcm())
            ws.send(b"X1")
            assert "b'F'" in _reply(ws)["error"]
            time.sleep(0.3)
            obs = remote.act("Ada", Action(say="hello"))
            for _ in range(10):
                obs = remote.act("Ada", Action())
                if _call(obs) is not None:
                    break
            assert _call(obs).title == "Owner" and obs.call["with"] == "Owner"
            from PIL import Image

            said, sizes = None, set()
            deadline = time.time() + 5
            while time.time() < deadline and (said is None or (64, 64) not in sizes):
                remote.act("Ada", Action())
                message = ws.recv(2)
                if isinstance(message, bytes) and message[:1] == b"V":
                    assert message[1:3] == b"\xff\xd8"                   # a JPEG of its eyes
                    sizes.add(Image.open(io.BytesIO(message[1:])).size)
                elif isinstance(message, str) and "said" in json.loads(message):
                    said = json.loads(message)["said"]
            assert said == "hello" and (64, 64) in sizes                   # its words, and its own view
            with _connect(port) as other:                               # one call at a time
                other.send(json.dumps({"type": "call", "op": "start", "name": "Kari", "token": "kari-" + "7" * 40}))
                assert "on a call" in _reply(other)["error"]
        deadline = time.time() + 5
        while time.time() < deadline:                                    # its connection closed: it ended
            obs = remote.act("Ada", Action())
            if not obs.call:
                break
        assert not obs.call and _call(obs) is None


def test_the_being_rings_the_owner_who_listens_and_answers(tmp_path):
    pytest.importorskip("websockets")
    from test_world_server import ADMIN, BEING

    from world.client import RemoteWorld

    with _server(tmp_path) as port:
        remote = RemoteWorld(f"ws://127.0.0.1:{port}/ws", view_size=0, token=BEING)
        remote.join("Ada")
        with _connect(port) as listener, _connect(port) as caller:
            listener.send(json.dumps({"type": "call", "op": "listen", "name": "Owner", "token": ADMIN}))
            assert _reply(listener)["listening"] == "Owner"
            remote.act("Ada", Action(verb="touch", target="tablet"))
            remote.act("Ada", Action())
            assert _reply(listener, lambda m: "ring" in m)["ring"]["by"] == "Ada"
            caller.send(json.dumps({"type": "call", "op": "answer", "name": "Owner", "token": ADMIN}))
            assert _reply(caller)["by"] == "being"
            remote.act("Ada", Action())
            assert _reply(listener, lambda m: "ring" in m) == {"type": "call", "ring": None, "why": "answered"}
            caller.send(json.dumps({"type": "call", "op": "stop"}))
            assert _reply(caller, lambda m: "ended" in m)["ended"]["by"] == "being"


def test_the_call_page_and_its_api_are_served_with_their_policy():
    from fastapi.testclient import TestClient

    from world.server import create_app

    world = World(people=False)
    client = TestClient(create_app(world))
    page = client.get("/call")
    assert page.status_code == 200 and "/call.js" in page.text and "getUserMedia" not in page.text
    policy = page.headers["content-security-policy"]
    assert "script-src 'self'" in policy and "frame-src 'none'" in policy and "frame-ancestors 'none'" in policy
    assert "camera=(self)" in page.headers["permissions-policy"] and "microphone=(self)" in page.headers["permissions-policy"]
    script = client.get("/call.js")
    assert script.status_code == 200 and "getUserMedia" in script.text and '"listen"' in script.text
    assert client.get("/api/call").json() == {"ringing": False, "on": False}
    world.join("Ada")
    world.activities.calls.touched(world.agent("Ada"))
    assert client.get("/api/call").json() == {"ringing": True, "on": False}    # whether it rings: no one's name
    # The console asks every world when it kept the house: this one keeps none, and says so.
    assert client.get("/api/house").json() == {"state": "off", "why": "the reference world keeps no house across "
                                                                      "restarts: it starts as designed"}


def _tick(ws, seconds=5.0):
    """The next ``tick`` message's state a visitor's connection is sent."""
    deadline = time.time() + seconds
    while time.time() < deadline:
        message = ws.recv(max(0.1, deadline - time.time()))
        if isinstance(message, str) and json.loads(message).get("type") == "tick":
            return json.loads(message)["state"]
    raise AssertionError("no tick")


def test_who_called_is_told_to_the_owner_and_the_one_on_the_call_alone(tmp_path):
    """A guest, a listed visitor and a page without the owner's token are told only whether the tablet
    rings and whether a call is on: never who is on it, who began it, or the calls before."""
    pytest.importorskip("websockets")
    import urllib.request

    from test_world_server import ADMIN

    world = _house()
    world.activities.calls.start("Kari")
    world.activities.calls.stop("Kari")                          # a call before: its history
    with _server(tmp_path, world, allow_guests=True) as port:
        with _connect(port) as caller, _connect(port) as guest, _connect(port) as kari, _connect(port) as owner:
            caller.send(json.dumps({"type": "call", "op": "start", "name": "Owner", "token": ADMIN}))
            assert _reply(caller)["calling"] == "Owner"
            guest.send(json.dumps({"type": "join", "kind": "visitor", "name": "someone"}))
            kari.send(json.dumps({"type": "join", "kind": "visitor", "name": "Kari", "token": "kari-" + "7" * 40}))
            owner.send(json.dumps({"type": "join", "kind": "visitor", "name": "Owner", "token": ADMIN}))
            for ws in (guest, kari):
                assert _tick(ws)["activities"]["call"] == {"ringing": False, "on": True}
            told = _tick(owner)["activities"]["call"]
            assert told["on"]["with"] == "Owner" and told["last"][-1]["with"] == "Kari"

        def ask(path, token=None):
            request = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                             headers={"Authorization": f"Bearer {token}"} if token else {})
            with urllib.request.urlopen(request, timeout=10) as said:
                return json.loads(said.read().decode())
        assert ask("/api/call") == {"ringing": False, "on": False}
        assert ask("/api/state")["activities"]["call"] == {"ringing": False, "on": False}
        assert ask("/api/call", "wrong") == {"ringing": False, "on": False}
        assert ask("/api/call", ADMIN)["last"][-1]["with"] == "Owner"            # the owner's own page: all of it
        assert ask("/api/state", ADMIN)["activities"]["call"]["last"][-1]["with"] == "Owner"
    calls = world.activities.calls
    calls.visitors = True
    with _server(tmp_path, world) as port, _connect(port) as kari:     # a listed visitor the being may ring
        kari.send(json.dumps({"type": "call", "op": "listen", "name": "Kari", "token": "kari-" + "7" * 40}))
        said = _reply(kari)
        assert said["listening"] == "Kari" and "last" not in said and said["on"] is False


# ------------------------------------------------------------------ never kept --
def test_its_frames_are_archived_black_and_the_record_says_who_when_how_long_and_who_began_it():
    from pathlib import Path

    from brain.embodiment.activities import private_view
    from brain.research.capture import Capture

    class Record:
        rows = []

        def event(self, kind, data=None, who="", tick=None):
            self.rows.append((kind, dict(data or {}), who))
            return {}

    clock = Clock()
    world = _house(clock=clock)
    calls = world.activities.calls
    capture = Capture(Record(), log=lambda text: None, owns_record=False)
    obs = world.act("Ada", Action(verb="touch", target="tablet"))
    capture.world(obs, tick=obs.tick)
    calls.answer("Owner")
    world.place_agent("Ada", 1.0, 1.0, 0.0)                         # out of the kitchen: its frames still private
    for _ in range(10):
        obs = world.act("Ada", Action())
        assert private_view(obs)
        capture.world(obs, tick=obs.tick)
    calls.stop("Owner")
    obs = world.act("Ada", Action())
    assert not private_view(obs)
    capture.world(obs, tick=obs.tick)
    rows = [data for kind, data, _ in Record.rows if data.get("kind") == "call"]
    assert [r["answered"] for r in rows] == [True, True] and rows[0]["by"] == "being" and rows[0]["with"] == ""
    call = rows[1]
    assert call["with"] == "Owner" and call["by"] == "being" and 1.5 <= call["seconds"] <= 2.5
    assert call["began"] == pytest.approx(clock.now, abs=1)
    assert set(call) == {"text", "kind", "with", "by", "began", "seconds", "answered"}
    assert "call" not in Observation(agent="Ada", tick=0, clock=1.0, day=1).to_dict()   # the old protocol
    life = (Path(__file__).resolve().parents[1] / "live_in_world.py").read_text()
    assert "private=private_view(obs)" in life                       # the life's recorder is told


def test_the_console_links_the_call_page_and_says_when_it_rings(tmp_path, monkeypatch):
    from pathlib import Path

    from brain.console import manager as M

    console = Path(__file__).resolve().parents[1] / "brain" / "console" / "static"
    page, script = (console / "index.html").read_text(), (console / "console.js").read_text()
    assert 'id="call-link"' in page and 'id="call-ring"' in page
    assert "/call`" in script and 'api("/api/call")' in script
    asked = []
    monkeypatch.setattr(M, "world_json", lambda url: asked.append(url) or {"ringing": {"by": "Ada", "since": 1.0},
                                                                         "on": None, "last": [{"with": "x"}]})
    backend = M.Backend(tmp_path)
    monkeypatch.setattr(M, "hbp_module", lambda: type("H", (), {"load": staticmethod(lambda home: {}),
                                                                "world_target": staticmethod(lambda cfg: "")}))
    assert backend.world_call() == {"ringing": {"by": "Ada", "since": 1.0}, "on": None}
    assert asked == ["http://127.0.0.1:8800/api/call"]
    manager = M.Manager(backend, "t" * 32, M.A.Log(tmp_path / "log.jsonl"))
    assert manager.get("/api/call", {})["ringing"]["by"] == "Ada"
    backend.forget()
    monkeypatch.setattr(M, "world_json", lambda url: (_ for _ in ()).throw(OSError("down")))
    assert backend.world_call()["error"].startswith("the world did not answer")


def test_a_call_ended_and_begun_again_before_the_next_tick_is_not_ended_by_the_first_ones_notice(tmp_path):
    """The owner hangs up and calls again before the world ticks (a lockstep world waits for the being):
    the first call's end, told at the next tick, is not the second call's: its socket still has the
    being's words and eyes."""
    pytest.importorskip("websockets")
    from test_world_server import ADMIN, BEING, serving

    from world.client import RemoteWorld

    world = _house()
    world.voices = None
    with serving(world, pace="lockstep") as port:
        remote = RemoteWorld(f"ws://127.0.0.1:{port}/ws", view_size=32, token=BEING)
        remote.join("Ada")
        with _connect(port) as first:
            first.send(json.dumps({"type": "call", "op": "start", "name": "Owner", "token": ADMIN}))
            assert _reply(first)["calling"] == "Owner"
            first.send(json.dumps({"type": "call", "op": "stop"}))
            assert _reply(first, lambda m: "ended" in m)["ended"]["with"] == "Owner"
        with _connect(port) as second:
            second.send(json.dumps({"type": "call", "op": "start", "name": "Owner", "token": ADMIN}))
            assert _reply(second)["calling"] == "Owner"
            second.send(b"F" + _jpeg((30, 200, 30)))
            said, ended = None, []
            deadline = time.time() + 5
            remote.act("Ada", Action(say="hello"))
            while time.time() < deadline and said is None:
                remote.act("Ada", Action())
                try:
                    message = second.recv(0.5)
                except TimeoutError:
                    continue
                if isinstance(message, str):
                    data = json.loads(message)
                    said = data.get("said", said)
                    ended += [data] if "ended" in data else []
            assert said == "hello" and not ended


def test_a_connection_that_neither_shares_nor_calls_pays_for_its_pictures_before_any_reply(tmp_path):
    """Binary messages from a connection with no share and no call are charged to its budget before
    anything is answered: past it, the connection is closed (as for any message), not answered forever."""
    pytest.importorskip("websockets")
    from websockets.exceptions import ConnectionClosed

    from world.join_tokens import VISITOR_BUDGET

    with _server(tmp_path) as port, _connect(port) as ws:
        closed = None
        try:
            for _ in range(int(VISITOR_BUDGET[1]) + 50):
                ws.send(b"F" + b"\0" * 64)
            while True:
                ws.recv(5)
        except ConnectionClosed as error:
            closed = error
        except TimeoutError:
            pass
        assert closed is not None and closed.rcvd is not None and closed.rcvd.code == 1008


def test_a_calls_frames_never_reach_the_disk_and_the_night_relives_them_black(tmp_path):
    """The frames of ticks with a call or a shared screen before its eyes (``private``) are black from the
    moment they are kept: in the raw stretches spilled to disk, in the frames that lead the next stretch,
    and in what the night relives. The others are as they were seen."""
    import numpy as np_
    import torch
    from test_world_sight import _cfg

    from brain.embodiment.life import Recorder

    class Tick:
        def __init__(self):
            self.change, self.change_mask, self.value = [[0.0]], [0.0], 0.0

    cfg = _cfg()
    recorder = Recorder(cfg, 0, "kit", limit=60, spill=tmp_path / "spill", archive=None)
    private = [False, True, True, False, False, True, False, False, False, False]
    for secret in private:
        recorder.add(Tick(), {"needs": torch.zeros(6)}, torch.zeros(4, dtype=torch.long),
                     frame=torch.full((3, 8, 8), 0.4 if secret else 0.8), private=secret)
    spilled = [np_.load(path) for path in sorted(recorder.spill.glob("*.npy"))]
    assert spilled and all(not (frames == 102).any() for frames in spilled)       # nothing of the call on disk
    assert any((frames == 0).all(axis=(1, 2, 3)).any() for frames in spilled)       # black in its place
    assert all(int(t.frame.max()) in (0, 204) for t in recorder.open if t.frame is not None)
    relived = 0
    for index, ticks, _ in recorder.stretches:                                   # the night relives it black
        recorder._windows(index, ticks)                                           # (``batches``: each tick's window)
        for tick in ticks:
            assert not torch.isclose(tick.video, torch.tensor(0.4)).any()
            relived += int((tick.video[-1] == 0).all())
    assert relived >= 1
    recorder.close()
