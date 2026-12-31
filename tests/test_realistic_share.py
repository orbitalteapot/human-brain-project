"""A screen shared to the television in the realistic (Godot) world, as in the reference world
(``world/screen_share.py``): the share page from the world's door, only token holders share,
the stream reaches the television and the being's senses, and it ends cleanly. Skipped without a
Godot 4.3+ binary (``GODOT_BIN``).
"""

from __future__ import annotations

import io
import json
import math
import time
import urllib.request

import numpy as np
import pytest

from test_realistic_world import GODOT, GodotWorld, needs_godot
from world.api import Action

pytest.importorskip("websockets")


def _jpeg(color, size=(320, 180)) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def godot_world():
    if GODOT is None:
        pytest.skip("no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")
    world = GodotWorld(extra=["--no-people"])
    yield world
    out = world.output()
    world.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]


def _screen(obs):
    return next((m for m in obs.media if m.source == "screen"), None)


def _connect(world):
    from websockets.sync.client import connect

    return connect(f"ws://127.0.0.1:{world.port}/ws", max_size=None)


def _share_reply(ws):
    while True:
        reply = json.loads(ws.recv(10))
        if reply.get("type") == "share":
            return reply


@needs_godot
def test_the_share_page_is_served_by_the_worlds_door(godot_world):
    with urllib.request.urlopen(f"http://127.0.0.1:{godot_world.port}/share", timeout=10) as page:
        text = page.read().decode()
        assert page.status == 200 and "/share.js" in text
        assert "frame-src https://www.youtube-nocookie.com" in page.headers["Content-Security-Policy"]
    with urllib.request.urlopen(f"http://127.0.0.1:{godot_world.port}/share.js", timeout=10) as script:
        assert "getDisplayMedia" in script.read().decode()


@needs_godot
def test_only_token_holders_share_and_the_stream_reaches_the_being(godot_world):
    world = godot_world.client(timeout=60)
    world.join("Ada")
    world.place("Ada", 2.8, 2.2, math.pi / 2)
    assert world.act("Ada", Action(verb="sit", target="sofa")).events == ["you sat down on the sofa"]
    with _connect(godot_world) as ws:
        for token in ("", "0" * 48):
            ws.send(json.dumps({"type": "share", "op": "start", "name": "Owner", "token": token}))
            reply = _share_reply(ws)
            assert reply["ok"] is False and reply["refused"] == "token"
    with _connect(godot_world) as ws:
        ws.send(json.dumps({"type": "share", "op": "start", "name": "Owner", "token": godot_world.token}))
        assert _share_reply(ws)["item"] == "shared:Owner"
        ws.send(b"F" + _jpeg((230, 20, 20)))
        time.sleep(0.3)
        obs = world.act("Ada", Action(verb="watch", target="tv"))
        assert obs.events == ["you are watching Shared screen: Owner"]
        for _ in range(20):
            obs = world.act("Ada", Action())
            if _screen(obs) is not None and _screen(obs).frame is not None:
                break
        screen = _screen(obs)
        assert (screen.item, screen.title, screen.duration, screen.text) == ("shared:Owner", "Shared screen: Owner",
                                                                             0.0, "")
        picture = np.frombuffer(screen.frame, np.uint8).reshape(screen.frame_size, screen.frame_size, 3)
        middle = screen.frame_size // 2
        assert picture[middle, middle, 0] > 180 and picture[2, middle].max() < 10      # letterboxed
        assert world.control("next")["ok"] is False                                   # the remote cannot change it
        assert world.snapshot()["activities"]["shares"]["tv"]["by"] == "Owner"
        ws.send(json.dumps({"type": "share", "op": "stop"}))
        ended = _share_reply(ws)["ended"]
        assert ended["by"] == "Owner" and ended["frames"] == 1
    obs = world.act("Ada", Action())
    assert _screen(obs) is None or _screen(obs).item != "shared:Owner"
    world.close()


@needs_godot
def test_the_share_ends_with_its_connection(godot_world):
    world = godot_world.client(timeout=60)
    with _connect(godot_world) as ws:
        ws.send(json.dumps({"type": "share", "op": "start", "name": "Owner", "token": godot_world.token}))
        assert _share_reply(ws)["ok"]
        ws.send(b"F" + _jpeg((0, 0, 200)))
        time.sleep(0.2)
        assert "tv" in world.snapshot()["activities"]["shares"]
    deadline = time.time() + 10
    while time.time() < deadline and world.snapshot()["activities"]["shares"]:
        time.sleep(0.2)
    assert world.snapshot()["activities"]["shares"] == {}
    assert any(str(h[2]).startswith("share ended (left") for h in world.snapshot()["activities"]["history"])
    world.close()
