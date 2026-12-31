"""A screen shared to the house's television, live (``world/screen_share.py``): how YouTube is
watched together (``docs/films.md``). The reference world, its socket and its page; the being's
senses and memory of it; and that nothing of it is kept (the day-frames archive).
"""

from __future__ import annotations

import io
import json
import math
import time

import numpy as np
import pytest

from world import Action, World
from world import screen_share
from world.api import Observation

SOFA = (2.85, 2.2, math.pi / 2)


def _jpeg(color, size=(320, 180)) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


def _pcm(seconds=0.2, rate=16000) -> bytes:
    t = np.arange(int(seconds * rate)) / rate
    return (np.sin(2 * math.pi * 440 * t) * 9000).astype("<i2").tobytes()


def _house(**options) -> World:
    world = World(people=False, start="10:00", **options)
    world.join("Ada")
    world.place_agent("Ada", *SOFA)
    assert world.act("Ada", Action(verb="sit", target="sofa")).events[0] == "you sat down on the sofa"
    return world


def _screen(obs):
    return next((m for m in obs.media if m.source == "screen"), None)


# ------------------------------------------------------------------ the television --
def test_a_shared_screen_reaches_the_television_and_the_beings_senses():
    world = _house()
    shares = world.activities
    assert shares.share_start("Owner")["item"] == "shared:Owner"
    assert shares.share_frame("Owner", _jpeg((220, 20, 20))) is None
    obs = world.act("Ada", Action(verb="watch", target="tv"))
    assert obs.events == ["you are watching Shared screen: Owner"]
    screen = _screen(obs)
    assert (screen.item, screen.title, screen.duration, screen.text) == ("shared:Owner", "Shared screen: Owner", 0.0, "")
    assert screen.playing and screen.frame_size == 224
    picture = np.frombuffer(screen.frame, np.uint8).reshape(224, 224, 3)
    assert picture[112, 112, 0] > 180 and picture[112, 112, 2] < 60          # the shared picture ...
    assert picture[5, 112].max() < 10                                       # ... letterboxed: the whole of it
    assert shares.share_frame("Owner", _jpeg((20, 20, 220))) is None
    obs = world.act("Ada", Action())
    assert np.frombuffer(_screen(obs).frame, np.uint8).reshape(224, 224, 3)[112, 112, 2] > 180   # live
    assert _screen(obs).position > screen.position
    assert "film" in {s.kind for s in obs.sounds}                          # its sound, as a film's
    assert next(s for s in obs.seen if s.id == "tv").state == {"lit": True, "playing": True, "shared": True}
    assert shares.share_audio("Owner", _pcm()) is None                     # and in its ears, from the screen
    meta, pcm = world.audio["Ada"][-1]
    assert meta["speaker"] == "film" and not meta["voice"] and 0.05 < meta["loudness"] < 1.0 and pcm == _pcm()
    state = world.snapshot()["activities"]
    assert state["screens"]["tv"]["shared_by"] == "Owner" and state["shares"]["tv"]["by"] == "Owner"
    assert "picture" not in json.dumps(state, default=str)                  # who and how long, nothing of it

    # The being's senses: the shared picture is what its eyes see, and it is a film-like token.
    from brain.embodiment import activities as minds

    mind = minds.ActivityMind()
    extra, media = mind.senses(obs)
    assert extra == "" and minds.media_frame(media[0], 32)[2, 16, 16] > 0.7   # blue, as shared
    assert minds.shows_shared_screen(obs)
    assert not minds.shows_shared_screen(Observation(agent="Ada", tick=0, clock=10.0, day=1))


def test_the_remote_and_the_being_cannot_change_a_shared_screen(tmp_path):
    from synthetic_library import write_library
    from world.library import Library

    library = Library(write_library(tmp_path / "library"))
    world = _house(library=library)
    film = library.of_kind("film")[0]
    world.act("Ada", Action(verb="watch", target=f"tv:{film.id}"))
    assert world.activities.share_start("Owner")["ok"]
    assert not world.activities.screens["tv"].playing                     # the film paused under it
    world.activities.share_frame("Owner", _jpeg((0, 200, 0)))
    assert world.activities.control("next", "tv")["error"] == "Owner is sharing a screen on the television"
    assert world.activities.control("volume", "tv", volume=0.5)["ok"]
    obs = world.act("Ada", Action(verb="watch", target=f"tv:{film.id}"))
    assert obs.events == ["Owner is sharing a screen on the television"] and _screen(obs).item == "shared:Owner"
    assert world.activities.share_start("Kari")["error"] == "Owner is sharing a screen on the television"
    from brain.embodiment.activities import ActivityChooser

    chooser = ActivityChooser()
    chooser.menus["film"] = [(film.id, film.title)]
    chooser.flat["film:shared:Owner"] = 10_000                            # however bored
    assert chooser.fill(Action(verb="watch", target="tv"), obs).target == "tv"    # never changed for a film
    ended = world.activities.share_stop("Owner")
    assert ended["by"] == "Owner" and ended["frames"] == 1
    screen = _screen(world.act("Ada", Action()))
    assert screen.item == film.id and not screen.playing                    # back to the film, paused


def test_its_pictures_are_not_kept_by_the_diary_or_the_world():
    world = _house()
    world.activities.share_start("Owner")
    from brain.embodiment.activities import FilmDiary

    diary = FilmDiary(min_seconds=0.2)
    for n in range(12):
        world.activities.share_frame("Owner", _jpeg((250, 0, 0) if n < 6 else (0, 0, 250)))
        diary.observe(world.act("Ada", Action(verb="watch", target="tv") if n == 0 else Action()))
    viewing = diary.current
    assert viewing.thumbs and all(t.numel() == 2 for t in viewing.thumbs)   # how much it changed, not a picture
    from brain.perception.scenes import visual_novelty

    novelty = visual_novelty(torch_stack(viewing.thumbs))
    assert float(novelty.max()) > 0.2 and float(novelty[1:5].max()) < 1e-3   # the cut is still seen
    memory = diary.memory()
    assert viewing.glance is None and memory.title == "Shared screen: Owner"
    world.activities.share_stop("Owner")
    assert world.activities.shares == {}


def torch_stack(items):
    import torch

    return torch.stack(items)


def test_the_share_ends_cleanly_when_stopped_or_idle():
    world = _house()
    world.activities.share_start("Owner")
    world.activities.share_frame("Owner", _jpeg((10, 10, 10)))
    world.act("Ada", Action(verb="watch", target="tv"))
    world.activities.shares["tv"].seen_at -= screen_share.IDLE_SECONDS + 1    # no picture for too long
    obs = world.act("Ada", Action())
    assert "Owner stopped sharing a screen" in obs.events
    assert _screen(obs) is None or _screen(obs).item == ""
    assert world.activities.shares == {} and world.activities.history[-1][2].startswith("share ended (idle")
    assert world.activities.share_frame("Owner", _jpeg((1, 1, 1))) == "you are not sharing a screen (start first)"
    assert world.activities.share_stop("Owner") is None


def test_what_a_sharer_sends_is_bounded():
    with pytest.raises(ValueError):
        screen_share.decode_picture(b"not a picture")
    with pytest.raises(ValueError):
        screen_share.decode_picture(b"\xff\xd8" + b"0" * (screen_share.MAX_FRAME + 1))
    with pytest.raises(ValueError):
        screen_share.decode_picture(_jpeg((1, 2, 3), (2000, 10)))
    assert screen_share.decode_picture(_jpeg((1, 2, 3), (1280, 720))).shape == (360, 640, 3)
    with pytest.raises(ValueError):
        screen_share.check_audio(b"\0" * 64000, 16000)                       # two seconds at once
    world = _house()
    assert world.activities.share_start("Owner", rate=96000)["ok"] is False


# ------------------------------------------------------------------ over the socket --
def _server(tmp_path, **options):
    from test_world_server import serving

    from world.join_tokens import digest, write_visitors

    visitors = write_visitors(tmp_path / "visitors.json", {"Kari": {"sha256": digest("kari-" + "7" * 40)}})
    return serving(_house(), visitors_file=visitors, **options)


def _connect(port):
    from websockets.sync.client import connect

    return connect(f"ws://127.0.0.1:{port}/ws", max_size=None)


def test_only_the_owner_and_join_token_holders_can_share(tmp_path):
    pytest.importorskip("websockets")
    from test_world_server import ADMIN

    with _server(tmp_path, allow_guests=True) as port:
        for name, token in (("Owner", ""), ("Kari", "wrong-" + "0" * 40), ("guest 1", ""), ("Somebody", "x" * 40)):
            with _connect(port) as ws:
                ws.send(json.dumps({"type": "share", "op": "start", "name": name, "token": token}))
                reply = json.loads(ws.recv(5))
                assert reply["type"] == "share" and reply["ok"] is False and reply.get("refused") == "token", reply
                ws.send(b"F" + _jpeg((1, 1, 1)))                          # no share: a picture is refused
                assert json.loads(ws.recv(5))["error"] == "messages here are JSON text"
        with _connect(port) as ws:                                         # a guest who joined still may not
            ws.send(json.dumps({"type": "join", "name": "", "kind": "visitor"}))
            assert json.loads(ws.recv(5))["name"] == "guest 1"
            ws.send(json.dumps({"type": "share", "op": "start", "name": "guest 1"}))
            while (reply := json.loads(ws.recv(5)))["type"] != "share":
                pass
            assert reply["ok"] is False
        with _connect(port) as ws:
            ws.send(json.dumps({"type": "share", "op": "start", "name": "Kari", "token": "kari-" + "7" * 40}))
            assert json.loads(ws.recv(5))["sharing"] == "Kari"
            ws.send(json.dumps({"type": "share", "op": "stop"}))
            assert json.loads(ws.recv(5))["ended"]["by"] == "Kari"
        with _connect(port) as ws:
            ws.send(json.dumps({"type": "share", "op": "start", "name": "Owner", "token": ADMIN}))
            assert json.loads(ws.recv(5))["sharing"] == "Owner"


def test_a_shared_stream_over_the_socket_reaches_the_being_and_ends_with_its_connection(tmp_path):
    pytest.importorskip("websockets")
    from test_world_server import ADMIN, BEING

    from world.client import RemoteWorld

    with _server(tmp_path) as port:
        remote = RemoteWorld(f"ws://127.0.0.1:{port}/ws", view_size=0, token=BEING)
        remote.join("Ada")
        with _connect(port) as ws:
            ws.send(json.dumps({"type": "share", "op": "start", "name": "Owner", "token": ADMIN}))
            assert json.loads(ws.recv(5))["item"] == "shared:Owner"
            ws.send(b"F" + _jpeg((230, 230, 0)))
            ws.send(b"A" + _pcm())
            ws.send(b"X123")
            assert "b'F'" in json.loads(ws.recv(5))["error"]
            time.sleep(0.3)
            obs = remote.act("Ada", Action(verb="watch", target="tv"))
            obs = remote.act("Ada", Action())
            screen = _screen(obs)
            assert screen is not None and screen.item == "shared:Owner" and screen.title == "Shared screen: Owner"
        deadline = time.time() + 5
        while time.time() < deadline:                                        # its connection closed: it ended
            obs = remote.act("Ada", Action())
            if _screen(obs) is None or _screen(obs).item == "":
                break
        assert _screen(obs) is None or _screen(obs).item == ""


def test_the_share_page_is_served_with_its_policy():
    from fastapi.testclient import TestClient

    from world.server import create_app

    client = TestClient(create_app(World(people=False)))
    page = client.get("/share")
    assert page.status_code == 200 and "getDisplayMedia" not in page.text and "/share.js" in page.text
    policy = page.headers["content-security-policy"]
    assert "script-src 'self'" in policy and "frame-src https://www.youtube-nocookie.com" in policy
    assert "display-capture=(self)" in page.headers["permissions-policy"]
    script = client.get("/share.js")
    assert script.status_code == 200 and "getDisplayMedia" in script.text and "preferCurrentTab" in script.text
    assert "youtube-nocookie.com/embed/" in script.text


# ------------------------------------------------------------------ never archived --
def test_its_frames_are_never_put_in_the_day_frames_archive(tmp_path):
    pytest.importorskip("av")
    from brain.embodiment import day_frames
    from brain.embodiment.life import _private

    class Tick:
        def __init__(self, private):
            self.private = private

    assert _private([Tick(False), Tick(True), Tick(True), Tick(False)], lead=2) == [3, 4]
    spill, root = tmp_path / "spill" / "life-ab12", tmp_path / "archive"
    spill.mkdir(parents=True)
    frames = np.full((6, 3, 16, 16), 200, np.uint8)
    day_frames.write_stretch(spill, "0-0", 0, frames, lead=1, day="2027-01-05", sampled=False, unarchived=[3, 4])
    assert json.loads((spill / "0-0.json").read_text())["unarchived"] == [3, 4]
    counts = day_frames.archive(spill, root, everything=True, log=lambda text: None)
    assert counts["archived"] == 1 and counts["frames"] == 5
    day = day_frames.Day(root, "2027-01-05")
    entry = day.entries()[0]
    kept = list(day_frames.decode(day.folder / entry["segment"]))
    assert len(kept) == 5
    means = [float(np.asarray(f).mean()) for f in kept]
    assert means[0] > 150 and means[1] > 150 and means[2] < 20 and means[3] < 20 and means[4] > 150
    assert not any(spill.glob("*.npy"))                                     # the raw frames went too


def test_the_research_record_says_who_shared_and_for_how_long_never_what():
    from brain.research.capture import Capture

    class Record:
        rows = []

        def event(self, kind, data=None, who="", tick=None):
            self.rows.append((kind, dict(data or {}), who))
            return {}

    world = _house()
    world.activities.share_start("Owner")
    world.activities.share_frame("Owner", _jpeg((9, 9, 9)))
    capture = Capture(Record(), log=lambda text: None, owns_record=False)
    obs = world.act("Ada", Action(verb="watch", target="tv"))
    for _ in range(10):
        capture.world(obs, tick=obs.tick)
        obs = world.act("Ada", Action())
    world.activities.share_stop("Owner")
    obs = world.act("Ada", Action())
    capture.world(obs, tick=obs.tick)
    rows = [data for kind, data, _ in Record.rows if data.get("kind") == "shared_screen"]
    assert len(rows) == 1 and rows[0]["by"] == "Owner" and 1.5 <= rows[0]["seconds"] <= 2.5
    assert set(rows[0]) == {"text", "kind", "by", "seconds"}


# ------------------------------------------------------------------ the door and ./hbp --
def _hbp():
    import importlib.machinery
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "hbp"
    loader = importlib.machinery.SourceFileLoader("hbp_share", str(path))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader("hbp_share", loader))
    loader.exec_module(module)
    return module


def test_the_door_serves_the_worlds_share_page_over_tls_and_the_console_links_it(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    hbp = _hbp()
    cfg = hbp.defaults()
    cfg.update(roles=["spark"], variant="gpu", nets=hbp.choose_nets([]))
    cfg["owner"].update(name="Kari", uid=os.getuid(), gid=os.getgid())
    cfg["spark"].update(world="worldpc", address="spark")
    conf = hbp.door_conf(cfg, ["172.18.0.0/16"])
    server = conf[conf.index(f"listen 0.0.0.0:{hbp.WORLD_SHARE_PORT} ssl;"):]
    server = server[:server.index("  }")]
    assert "ssl_certificate /etc/hbp/tls/cert.pem;" in server and "proxy_pass http://worldpc:8800;" in server
    assert "deny 172.18.0.0/16;" in server and "proxy_set_header Upgrade $http_upgrade;" in server
    cfg["spark"]["world"] = ""
    cfg["roles"] = ["spark"]
    assert f":{hbp.WORLD_SHARE_PORT} ssl;" not in hbp.door_conf(cfg, [])    # no world it reaches: no relay
    cfg.update(roles=["all"], _home=str(tmp_path))                           # its world beside it, on one machine
    assert f"proxy_pass http://{hbp.world_life_ip(cfg)}:8800;" in hbp.door_conf(cfg, [])
    console = (Path(__file__).resolve().parents[1] / "brain" / "console" / "static")
    assert 'id="share-link"' in (console / "index.html").read_text()
    assert f"WORLD_SHARE_PORT = {hbp.WORLD_SHARE_PORT};" in (console / "console.js").read_text()

    ran = []
    monkeypatch.setattr(hbp.subprocess, "run", lambda command, check=False: ran.append(command) or
                        type("Done", (), {"returncode": 0})())
    assert hbp.fetch_videos({"world": {"library": str(tmp_path / "films")}}, small=True) == 0
    assert ran[0][1].endswith("scripts/fetch_videos.py") and ran[0][2:] == [
        "--dest", str(tmp_path / "films" / "free-videos"), "--small"]
    assert hbp.fetch_videos({"world": {"library": ""}}) == 1
