"""A video call through the house's tablet in the realistic (Godot) world, as in the reference world
(``world/video_call.py``): the call page from the world's door, only token holders call, the
caller's picture on the tablet and before the being's eyes, the being's eyes and words back, the
being's ring and its answer. Skipped without a Godot 4.3+ binary (``GODOT_BIN``).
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


def _jpeg(color, size=(320, 240)) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "JPEG", quality=90)
    return buffer.getvalue()


@pytest.fixture(scope="module")
def godot_world():
    if GODOT is None:
        pytest.skip("no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")
    world = GodotWorld(extra=["--no-people", "--rings-per-hour", "2"], render=True)   # its eyes: a rendered world
    yield world
    out = world.output()
    world.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]


def _call(obs):
    return next((m for m in obs.media if m.source == "call"), None)


def _connect(world):
    from websockets.sync.client import connect

    return connect(f"ws://127.0.0.1:{world.port}/ws", max_size=None)


def _reply(ws, wanted=lambda m: True, seconds=10.0):
    deadline = time.time() + seconds
    while time.time() < deadline:
        message = ws.recv(max(0.1, deadline - time.time()))
        if isinstance(message, str):
            data = json.loads(message)
            if data.get("type") == "call" and wanted(data):
                return data
    raise AssertionError("no reply")


@needs_godot
def test_the_call_page_and_its_api_are_served_by_the_worlds_door(godot_world):
    with urllib.request.urlopen(f"http://127.0.0.1:{godot_world.port}/call", timeout=10) as page:
        assert page.status == 200 and "/call.js" in page.read().decode()
        assert "camera=(self)" in page.headers["Permissions-Policy"]
        assert "frame-ancestors 'none'" in page.headers["Content-Security-Policy"]
    with urllib.request.urlopen(f"http://127.0.0.1:{godot_world.port}/call.js", timeout=10) as script:
        assert "getUserMedia" in script.read().decode()
    with urllib.request.urlopen(f"http://127.0.0.1:{godot_world.port}/api/call", timeout=10) as said:
        state = json.loads(said.read().decode())
        assert state["ringing"] is None and state["on"] is None and state["rings_left"] == 2


@needs_godot
def test_a_call_both_ways_only_for_token_holders(godot_world):
    world = godot_world.client(timeout=60, view_size=64, audio=True)
    world.join("Ada")
    world.place("Ada", 9.78, 6.9, math.pi / 2)
    with _connect(godot_world) as ws:
        for token in ("", "0" * 48):
            ws.send(json.dumps({"type": "call", "op": "start", "name": "Owner", "token": token}))
            reply = _reply(ws)
            assert reply["ok"] is False and reply["refused"] == "token"
    with _connect(godot_world) as ws:
        ws.send(json.dumps({"type": "call", "op": "start", "name": "Owner", "token": godot_world.token}))
        assert _reply(ws)["item"] == "call:Owner"
        ws.send(b"F" + _jpeg((230, 20, 20)))
        voice = (np.sin(np.arange(3200) / 4.0) * 8000).astype("<i2").tobytes()
        ws.send(b"A" + voice)
        time.sleep(0.3)
        world.act("Ada", Action(say="hello"))
        for _ in range(20):
            obs = world.act("Ada", Action())
            if _call(obs) is not None and _call(obs).frame is not None:
                break
        call = _call(obs)
        assert (call.item, call.title, call.duration) == ("call:Owner", "Owner", 0.0)
        picture = np.frombuffer(call.frame, np.uint8).reshape(call.frame_size, call.frame_size, 3)
        middle = call.frame_size // 2
        assert picture[middle, middle, 0] > 180 and picture[2, middle].max() < 10        # letterboxed
        assert obs.call["with"] == "Owner" and obs.call["by"] == "owner"
        heard = [(meta, pcm) for meta, pcm in world.audio.get("Ada", []) if pcm == voice]
        assert heard and heard[0][0]["speaker"] == "" and 0.05 < heard[0][0]["loudness"] < 1.0   # its voice, unnamed
        state = world.snapshot()["activities"]["call"]
        assert state["on"]["with"] == "Owner" and state["showing"] is True              # on the tablet's screen
        said, eyes = None, None
        deadline = time.time() + 10
        while time.time() < deadline and (said is None or eyes is None):
            world.act("Ada", Action())
            message = ws.recv(5)
            if isinstance(message, bytes) and message[:1] == b"V":
                eyes = message[1:]
            elif isinstance(message, str) and "said" in json.loads(message):
                said = json.loads(message)["said"]
        assert said == "hello" and eyes[:2] == b"\xff\xd8"
        ws.send(json.dumps({"type": "call", "op": "stop"}))
        ended = _reply(ws, lambda m: "ended" in m)["ended"]
        assert ended["with"] == "Owner" and ended["by"] == "owner" and ended["frames"] == 1
    obs = world.act("Ada", Action())
    assert _call(obs) is None and not obs.call
    world.close()


@needs_godot
def test_the_being_rings_the_owner_who_answers(godot_world):
    world = godot_world.client(timeout=60)
    world.join("Ada")
    world.place("Ada", 9.78, 6.9, math.pi / 2)
    with _connect(godot_world) as listener, _connect(godot_world) as caller:
        listener.send(json.dumps({"type": "call", "op": "listen", "name": "Owner", "token": godot_world.token}))
        assert _reply(listener)["listening"] == "Owner"
        obs = world.act("Ada", Action(verb="touch", target="tablet"))
        assert "you touched the tablet" in obs.events
        world.act("Ada", Action())
        assert _reply(listener, lambda m: "ring" in m)["ring"]["by"] == "Ada"
        assert world.snapshot()["activities"]["call"]["ringing"]["by"] == "Ada"
        caller.send(json.dumps({"type": "call", "op": "answer", "name": "Owner", "token": godot_world.token}))
        assert _reply(caller)["by"] == "being"
        world.act("Ada", Action())
        assert _reply(listener, lambda m: "ring" in m) == {"type": "call", "ring": None, "why": "answered"}
        caller.send(json.dumps({"type": "call", "op": "stop"}))
        assert _reply(caller, lambda m: "ended" in m)["ended"]["by"] == "being"
    world.close()
