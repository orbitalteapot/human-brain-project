"""The realistic world: its Python adapter, its data, and (when a Godot 4 binary is
available) the Godot project itself, end to end over the socket.

The adapter is tested against a fake server speaking the world server protocol (the
reference world's ``/ws`` protocol, which the Godot server speaks too): round trips, view
bytes, the audio extension, admin calls, reconnecting, timeouts. The Godot tests start the
project headless (``GODOT_BIN``, ``godot`` on PATH, or ``world/realistic/bin`` from
get_godot.py) and are skipped when there is none; with ``xvfb-run`` they also render the
being's eyes.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from world.api import TICK_SECONDS, VERBS, Action, Body, Heard, Observation, Seen
from world.realistic_client import RealisticWorld, WorldError, normalize_url, observation_from

websockets = pytest.importorskip("websockets", reason="the realistic world speaks WebSocket")
from websockets.sync.server import serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "world" / "realistic"
VIEW = 224 * 224 * 3


# ------------------------------------------------------------------ a fake world --
class FakeWorld:
    """Speaks the protocol: join/act/leave, a view after an observation, admin replies."""

    def __init__(self):
        self.joins = []
        self.acts = []
        self.drop_acts = 0          # close the connection on the next n acts
        self.says_acted = True      # say the last act of the run applied, as the reference server does
        self.acted = None           # (run, seq) of the last act applied
        self.run = None             # the run its client named at its join
        self.stall = False          # never answer an act
        self.audio = False
        self.tick = 0
        self.server = serve(self.handler, "127.0.0.1", 0)
        self.port = self.server.socket.getsockname()[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/ws"

    def observation(self, name: str, events=()) -> dict:
        obs = Observation(agent=name, tick=self.tick, clock=9.5, day=1,
                          seen=[Seen("cup", "cup", "", 0.1, -0.2, 1.2, 0.1, (0.9, 0.9, 0.86), {"on": "counter"})],
                          heard=[Heard("Marit", "Good morning!", 0.4, 2.0, 0.5)],
                          body=Body(position=(1.0, 2.0, 0.0), holding=None), events=list(events), view_size=0)
        data = obs.to_dict()
        data["seen"][0]["new_field_from_a_newer_world"] = 1       # must be tolerated
        data["future"] = "ignored"
        return data

    def send_obs(self, ws, name: str, view: int, events=()) -> None:
        obs = self.observation(name, events)
        if view:
            obs["view_size"] = view
        if self.audio:
            ws.send(json.dumps({"type": "audio", "speaker": "Owner", "rate": 16000, "loudness": 0.5, "bearing": 0.1,
                                "bytes": 6}))
            ws.send(b"\x01\x00\x02\x00\x03\x00")
        message = {"type": "observation", "observation": obs, "view": bool(view)}
        if self.says_acted and self.run:
            message["run"] = self.run
            message["acted"] = self.acted[1] if self.acted is not None and self.acted[0] == self.run else 0
        ws.send(json.dumps(message))
        if view:
            ws.send(bytes([self.tick % 256]) * (view * view * 3))

    def handler(self, ws) -> None:
        name, view = None, 0
        for raw in ws:
            message = json.loads(raw)
            kind = message.get("type")
            if kind == "join":
                name, view = message["name"], int(message.get("view") or 0)
                self.joins.append((name, message.get("kind"), view, message.get("audio", False)))
                self.run = message.get("run")
                self.send_obs(ws, name, view)
            elif kind == "act":
                action = Action.from_dict(message["action"])
                if action.verb not in VERBS:
                    ws.send(json.dumps({"type": "error", "error": f"unknown verb {action.verb}"}))
                    continue
                if self.drop_acts > 0:
                    self.drop_acts -= 1
                    ws.close()
                    return
                if self.stall:
                    continue
                self.acts.append((name, action))
                self.tick += 1
                if message.get("seq") is not None:
                    self.acted = (message.get("run"), message["seq"])
                events = ["you picked up the cup"] if action.verb == "grab" else []
                self.send_obs(ws, name, view, events)
            elif kind == "leave":
                ws.close()
                return
            elif kind in ("scenario", "ask", "hello"):
                reply = {"type": kind, "id": message.get("id")}
                if kind == "scenario":
                    reply["result"] = {"name": message["name"], "options": message.get("options", {})}
                elif kind == "ask":
                    reply["text"] = f"{message['person']} says: the ball is in the basket."
                else:
                    reply["world"] = "fake"
                ws.send(json.dumps({"type": "pong", "id": None}))          # unrelated chatter first
                ws.send(json.dumps(reply))
            else:
                ws.send(json.dumps({"type": "error", "error": "unknown", "id": message.get("id")}))

    def close(self) -> None:
        self.server.shutdown()


@pytest.fixture
def fake():
    world = FakeWorld()
    yield world
    world.close()


def test_url_forms():
    assert normalize_url("worldpc") == "ws://worldpc:8800/ws"
    assert normalize_url("worldpc:9000") == "ws://worldpc:9000/ws"
    assert normalize_url("ws://10.0.0.5:8800") == "ws://10.0.0.5:8800/ws"
    assert normalize_url("ws://10.0.0.5:8800/ws") == "ws://10.0.0.5:8800/ws"
    assert normalize_url("wss://world.example/ws") == "wss://world.example:8800/ws"


def test_observation_tolerates_newer_fields():
    obs = observation_from({"agent": "Ada", "tick": 3, "clock": 7.0, "day": 1, "extra": 1,
                            "seen": [{"id": "cup", "kind": "cup", "color": [1, 0, 0], "glint": 2}],
                            "body": {"position": [1, 2, 0], "gaze": [0, 0], "mood": "x"}})
    assert obs.seen[0].color == (1, 0, 0) and obs.body.position == (1, 2, 0) and obs.view is None


def test_join_act_leave_round_trip(fake):
    world = RealisticWorld(fake.url, admin_token="", timeout=5)
    obs = world.join("Ada")
    assert isinstance(obs, Observation) and obs.agent == "Ada"
    assert obs.seen[0].id == "cup" and obs.seen[0].state == {"on": "counter"}
    assert obs.heard[0].speaker == "Marit" and obs.body.position == (1.0, 2.0, 0.0)
    obs = world.act("Ada", Action(forward=1.0, verb="grab", target="cup", say="hello"))
    assert obs.events == ["you picked up the cup"] and obs.tick == 1
    name, action = fake.acts[0]
    assert name == "Ada" and action.verb == "grab" and action.target == "cup" and action.say == "hello"
    assert fake.joins == [("Ada", "being", 0, False)]
    world.leave("Ada")
    with pytest.raises(WorldError):
        world.act("Ada", Action())


def test_view_bytes_arrive_with_their_observation(fake):
    world = RealisticWorld(fake.url, admin_token="", view_size=224, timeout=5)
    obs = world.join("Ada")
    assert obs.view is not None and len(obs.view) == VIEW and obs.view_size == 224
    obs = world.act("Ada", Action(turn=1.0))
    assert len(obs.view) == VIEW and obs.view[0] == 1          # the frame of tick 1, not a stale one
    world.close()


def test_audio_extension_is_opt_in(fake):
    fake.audio = True
    world = RealisticWorld(fake.url, admin_token="", timeout=5, audio=True)
    obs = world.join("Ada")
    assert obs.agent == "Ada" and fake.joins[0][3] is True
    meta, pcm = world.audio["Ada"][0]
    assert meta["speaker"] == "Owner" and meta["rate"] == 16000 and pcm == b"\x01\x00\x02\x00\x03\x00"
    world.close()


def test_reconnects_and_takes_the_body_back(fake):
    world = RealisticWorld(fake.url, admin_token="", timeout=5, backoff=0.05)
    world.join("Ada")
    fake.drop_acts = 1
    obs = world.act("Ada", Action(forward=0.5))
    assert obs.tick == 1 and world.reconnects == 1
    assert [j[0] for j in fake.joins] == ["Ada", "Ada"]
    assert fake.acts[-1][1].forward == 0.5
    world.close()


def test_a_silent_world_times_out(fake):
    fake.stall = True
    world = RealisticWorld(fake.url, admin_token="", timeout=0.5, reconnect=False)
    world.join("Ada")
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        world.act("Ada", Action())
    assert time.monotonic() - started < 3.0
    world.close()


def test_errors_and_bad_verbs(fake):
    world = RealisticWorld(fake.url, admin_token="", timeout=5)
    world.join("Ada")
    with pytest.raises(ValueError):
        world.act("Ada", Action(verb="fly"))
    world.close()


def test_admin_calls_use_their_own_connection(fake):
    world = RealisticWorld(fake.url, admin_token="", timeout=5)
    assert world.hello()["world"] == "fake"
    assert world.scenario("false_belief", fast=True) == {"name": "false_belief", "options": {"fast": True}}
    assert world.ask("Marit", "Where is the ball?").endswith("basket.")
    assert fake.joins == []                                     # no body was made for it
    world.close()


def test_unreachable_world_says_so():
    port = _free_port()
    world = RealisticWorld(f"ws://127.0.0.1:{port}/ws", timeout=0.5, retries=2, backoff=0.01)
    with pytest.raises(ConnectionError):
        world.join("Ada")


# ----------------------------------------------------------------- the data --
def _house():
    return json.loads((PROJECT / "data" / "house.json").read_text())


def _people():
    return json.loads((ROOT / "world" / "household.json").read_text())    # one household, both worlds


def test_house_data_is_consistent():
    house = _house()
    furniture = {f["id"]: f for f in house["furniture"]}
    things = {t["id"]: t for t in house["things"]}
    gaps = [g[3] for line in house["lines"] for g in line["gaps"]]
    assert len(set(furniture) | set(things) | set(gaps)) == len(furniture) + len(things) + len(gaps)
    for t in things.values():
        assert t["on"] in furniture or t["on"] in things or t["on"] == "floor", t
        if t["on"] in things:
            assert things[t["on"]].get("container"), t
    for door in house["doors"]:
        assert door in gaps
    x0, y0, x1, y1 = house["bounds"]
    for f in furniture.values():
        for b in f["boxes"]:
            assert x0 <= b[0] < b[2] <= x1 and y0 <= b[1] < b[3] <= y1 and b[4] > 0
        for key in ("seat", "bed", "approach"):
            if f.get(key):
                assert x0 <= f[key][0] <= x1 and y0 <= f[key][1] <= y1
    names = set(house["waypoints"])
    for a, b in house["edges"]:
        assert a in names and b in names
    # The plan everything is placed in matches the reference world's (same ids and spots).
    assert {"bed", "sofa", "hearth", "counter", "sink", "table", "desk", "shelf", "tree", "bench"} <= set(furniture)
    assert {"cup", "apple", "bread", "ball", "book", "lamp", "box", "buttons", "basket"} <= set(things)
    assert things["box"]["label"] == "tea" and things["buttons"]["on"] == "box"
    mirror = house["mirrors"][0]
    assert mirror["id"] == "mirror" and mirror["z0"] == 0.2 and mirror["z1"] == 2.0


def test_people_data_is_consistent():
    people = _people()
    plans = {k: v for k, v in people["plans"].items() if isinstance(v, dict)}
    kinds = {"arrive", "leave", "goto", "fetch", "put", "say", "wait", "stand", "sit", "fire", "unlock", "lock",
             "shut", "restock", "tidy", "put_away", "drop", "face", "verb", "look", "open", "close", "fidget",
             "screen", "rest", "give"}
    for person in people["household"]:
        assert person["name"] in ("Marit", "Tobias", "Ingrid", "Nora")
        hours = [h for h, _ in person["schedule"]]
        assert hours == sorted(hours)
        for _, plan in person["schedule"]:
            assert plan in plans
    for plan in plans.values():
        for step in plan["steps"]:
            assert step[0] in kinds, step


def test_the_owners_own_files_have_a_name_for_every_role_the_house_draws():
    sys.path.insert(0, str(PROJECT))
    try:
        import own_assets
    finally:
        sys.path.remove(str(PROJECT))
    house = _house()
    roles = {f.get("model") for f in house["furniture"] + house["things"]} - {"", None}
    assert roles <= set(own_assets.MODELS)
    looks = set(re.findall(r'^\t"(\w+)": \[Color', (PROJECT / "scripts" / "assets.gd").read_text(), re.M))
    assert looks == set(own_assets.MATERIALS)
    for zone in house["zones"]:
        assert zone["floor"] in own_assets.MATERIALS


def test_nothing_is_downloaded_for_the_house():
    """The owner's decision: no assets from third-party sites. The world draws its own look;
    only files the owner puts in assets/ themselves are registered. Of the realistic
    world's tools only get_godot.py reaches the internet (Godot, from its makers), and
    ./hbp fetch only copies the owner's own folder in for the world."""
    for tool in PROJECT.glob("*.py"):
        source = tool.read_text()
        reaches = any(word in source for word in ("urllib", "urlopen", "http.client", "requests", "socket"))
        assert reaches == (tool.name == "get_godot.py"), tool.name
    hbp = (ROOT / "hbp").read_text()
    step = hbp[hbp.index("def cmd_fetch("):hbp.index("# ------------------------------------------------------------------ updating")]
    world = step[step.index('if "world" in roles'):]
    assert "own_assets.py" in world and "--from" in world and "--res" not in step


def test_get_godot_finds_the_newest_godot_it_fetched(tmp_path):
    """bin/ keeps every Godot get_godot.py fetched: after an update the world (and ./hbp,
    the tests, the system check) run the newest, not the first name in sorted order
    (4.3 before 4.4.1, 4.10 before 4.9), and an install says where the version it
    installed is."""
    sys.path.insert(0, str(PROJECT))
    try:
        import get_godot
    finally:
        sys.path.remove(str(PROJECT))
    for version in ("4.3", "4.4.1"):
        (tmp_path / f"Godot_v{version}-stable_linux.x86_64").write_bytes(b"\x7fELF")
    assert get_godot.find_binary(tmp_path).name == "Godot_v4.4.1-stable_linux.x86_64"
    for version in ("4.10", "4.9"):
        (tmp_path / f"Godot_v{version}-stable_linux.x86_64").write_bytes(b"\x7fELF")
    assert get_godot.find_binary(tmp_path).name == "Godot_v4.10-stable_linux.x86_64"
    assert get_godot.find_binary(tmp_path, "4.4.1").name == "Godot_v4.4.1-stable_linux.x86_64"
    assert get_godot.find_binary(tmp_path, "4.2") is None


def test_get_godot_refuses_a_release_without_a_checksum_unless_told(tmp_path, monkeypatch, capsys):
    """The latest release is installed only checked against its published SHA-512: one
    that publishes none was installed unchecked (only "not published" said after), as a
    given version's never is. --allow-unchecked takes it."""
    import io
    import zipfile

    sys.path.insert(0, str(PROJECT))
    try:
        import get_godot
    finally:
        sys.path.remove(str(PROJECT))
    name = get_godot.asset_name("4.9.1", get_godot.this_platform())
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w") as z:
        z.writestr(name.removesuffix(".zip"), b"\x7fELF")
    release = {"tag_name": "4.9.1-stable", "assets": [{"name": name, "browser_download_url": "https://x/" + name}]}

    def fake_get(url):
        return json.dumps(release).encode() if url.endswith("/latest") else packed.getvalue()

    monkeypatch.setattr(get_godot, "_get", fake_get)
    monkeypatch.setattr(get_godot, "BIN", tmp_path / "bin")
    assert get_godot.main(["--platform", get_godot.this_platform()]) == 1
    assert "no published checksum" in capsys.readouterr().err and not (tmp_path / "bin").exists()
    assert get_godot.main(["--platform", get_godot.this_platform(), "--allow-unchecked"]) == 0
    assert "checksum not published" in capsys.readouterr().out


def test_own_assets_registers_the_owners_files(tmp_path):
    sys.path.insert(0, str(PROJECT))
    try:
        import own_assets
    finally:
        sys.path.remove(str(PROJECT))
    (tmp_path / "materials" / "grass").mkdir(parents=True)
    (tmp_path / "materials" / "grass" / "albedo.jpg").write_bytes(b"\xff\xd8\xff")
    (tmp_path / "materials" / "grass" / "normal.png").write_bytes(b"\x89PNG")
    (tmp_path / "materials" / "floor_pine").mkdir()                    # no albedo: not used
    (tmp_path / "materials" / "floor_pine" / "normal.jpg").write_bytes(b"\xff\xd8\xff")
    (tmp_path / "models" / "sofa").mkdir(parents=True)
    (tmp_path / "models" / "sofa" / "our-sofa.glb").write_bytes(b"glTF")
    (tmp_path / "humans").mkdir()
    (tmp_path / "humans" / "Marit.glb").write_bytes(b"glTF")
    (tmp_path / "humans" / "notes.txt").write_text("not a figure")
    (tmp_path / "sky").mkdir()
    (tmp_path / "sky" / "night.jpg").write_bytes(b"\xff\xd8\xff")
    assert own_assets.main(["--dir", str(tmp_path)]) == 0
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["materials"]["grass"]["albedo"] == "albedo.jpg"
    assert manifest["materials"]["grass"]["normal"] == "normal.png"
    assert manifest["materials"]["grass"]["tile_m"] == own_assets.MATERIALS["grass"]
    assert "floor_pine" not in manifest["materials"]
    assert manifest["models"]["sofa"]["file"] == "models/sofa/our-sofa.glb"
    assert manifest["humans"] == {"Marit": {"file": "humans/Marit.glb", "source": "your own"}}
    assert manifest["hdri"]["night"]["file"] == "sky/night.jpg"


def test_own_assets_copies_a_folder_in_place_of_what_was_there(tmp_path):
    """What ./hbp fetch does on the world PC: the owner's folder into the world's assets
    volume, in place of what an earlier run (or an earlier version's downloads) left there."""
    sys.path.insert(0, str(PROJECT))
    try:
        import own_assets
    finally:
        sys.path.remove(str(PROJECT))
    mine, volume = tmp_path / "mine", tmp_path / "volume"
    (mine / "materials" / "wall_panel").mkdir(parents=True)
    (mine / "materials" / "wall_panel" / "albedo.jpg").write_bytes(b"\xff\xd8\xff")
    (mine / "README.md").write_text("not copied")
    (volume / "hdri").mkdir(parents=True)
    (volume / "hdri" / "night.hdr").write_bytes(b"old")
    (volume / "materials" / "roof").mkdir(parents=True)
    (volume / "materials" / "roof" / "albedo.jpg").write_bytes(b"old")
    (volume / "LICENSES.md").write_text("old")
    assert own_assets.main(["--from", str(mine), "--dir", str(volume)]) == 0
    assert sorted(p.name for p in volume.iterdir()) == ["manifest.json", "materials"]
    manifest = json.loads((volume / "manifest.json").read_text())
    assert set(manifest["materials"]) == {"wall_panel"} and not manifest["hdri"]
    assert (volume / "materials" / "wall_panel" / "albedo.jpg").stat().st_mode & 0o777 == 0o644
    # Nothing of the owner's: no manifest, and the world draws the house's own look.
    assert own_assets.main(["--from", str(tmp_path / "empty-does-not-exist"), "--dir", str(volume)]) == 2
    (tmp_path / "empty").mkdir()
    assert own_assets.main(["--from", str(tmp_path / "empty"), "--dir", str(volume)]) == 0
    assert list(volume.iterdir()) == []


# --------------------------------------------------------- the Godot project --
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _godot() -> str | None:
    candidates = [os.environ.get("GODOT_BIN"), shutil.which("godot"), shutil.which("godot4")]
    sys.path.insert(0, str(PROJECT))
    try:
        import get_godot
        found = get_godot.find_binary()
        candidates.append(str(found) if found else None)
    finally:
        sys.path.remove(str(PROJECT))
    for path in candidates:
        if not path:
            continue
        try:
            out = subprocess.run([path, "--headless", "--version"], capture_output=True, text=True, timeout=60).stdout
        except (OSError, subprocess.TimeoutExpired):
            continue
        match = re.search(r"(\d+)\.(\d+)", out)
        if match and (int(match.group(1)), int(match.group(2))) >= (4, 3):
            return path
    return None


GODOT = _godot()
needs_godot = pytest.mark.skipif(GODOT is None, reason="no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")


def godot_people_checks(*args, timeout=600) -> dict:
    """``tests/godot_people_checks.gd`` with these arguments (a case and what it needs): the
    realistic world's people and house called directly, in one headless Godot process. Its
    CHECKS, parsed."""
    done = subprocess.run([GODOT, "--headless", "--path", str(PROJECT), "--script",
                           str(ROOT / "tests" / "godot_people_checks.gd"), "--", *map(str, args)],
                          capture_output=True, text=True, timeout=timeout)
    said = done.stdout + done.stderr
    assert "SCRIPT ERROR" not in said, said[-4000:]
    line = next((x for x in done.stdout.splitlines() if x.startswith("CHECKS ")), None)
    assert line is not None, said[-4000:]
    return json.loads(line[len("CHECKS "):])


OWN_FILES_CHECK = """extends SceneTree
const Assets = preload("res://scripts/assets.gd")
func _initialize() -> void:
	var dir: String = OS.get_cmdline_user_args()[0]
	var mine = Assets.new()
	mine.setup(dir, true, false)
	var floor_mat = mine.material("floor_pine")
	var panel = mine.material("wall_panel")
	var sofa = mine.model("sofa")
	var sky = mine.sky_texture("night")
	var built_in = Assets.new()
	built_in.setup(dir, false, false)
	var plain_floor = built_in.material("floor_pine")
	print("CHECKS ", JSON.stringify({"albedo": floor_mat.albedo_texture.get_width(), "normal": floor_mat.normal_enabled,
		"triplanar": floor_mat.uv1_triplanar, "panel": panel.albedo_texture.get_width(), "sofa": sofa != null,
		"bed": mine.model("bed") == null, "sky": sky != null, "built_in": plain_floor.albedo_texture.get_width(),
		"built_in_sofa": built_in.model("sofa") == null, "log": mine.log_lines + built_in.log_lines}))
	if sofa != null:
		sofa.free()
	mine.free_all()
	built_in.free_all()
	quit(0)
"""


@needs_godot
def test_the_world_loads_the_owners_own_files(tmp_path):
    """assets.gd draws a role with the owner's registered texture and model, keeps the
    house's own look for the rest, and draws only its own look with --placeholders."""
    from PIL import Image

    sys.path.insert(0, str(PROJECT))
    try:
        import own_assets
    finally:
        sys.path.remove(str(PROJECT))
    import base64
    import struct

    mine = tmp_path / "assets"
    (mine / "materials" / "floor_pine").mkdir(parents=True)
    Image.new("RGB", (8, 8), (200, 150, 90)).save(mine / "materials" / "floor_pine" / "albedo.png")
    Image.new("RGB", (8, 8), (128, 128, 255)).save(mine / "materials" / "floor_pine" / "normal.png")
    (mine / "sky").mkdir()
    Image.new("RGB", (16, 8), (5, 5, 20)).save(mine / "sky" / "night.png")
    triangle = struct.pack("<9f", 0, 0, 0, 1, 0, 0, 0, 1, 0)
    gltf = {"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
            "buffers": [{"byteLength": len(triangle),
                         "uri": "data:application/octet-stream;base64," + base64.b64encode(triangle).decode()}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(triangle)}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                           "min": [0, 0, 0], "max": [1, 1, 0]}]}
    (mine / "models" / "sofa").mkdir(parents=True)
    (mine / "models" / "sofa" / "our-sofa.gltf").write_text(json.dumps(gltf))
    assert own_assets.main(["--dir", str(mine)]) == 0
    script = tmp_path / "own_files_check.gd"
    script.write_text(OWN_FILES_CHECK)
    done = subprocess.run([GODOT, "--headless", "--path", str(PROJECT), "--script", str(script), "--", str(mine)],
                          capture_output=True, text=True, timeout=300)
    said = done.stdout + done.stderr
    assert "SCRIPT ERROR" not in said, said[-4000:]
    line = next((x for x in done.stdout.splitlines() if x.startswith("CHECKS ")), None)
    assert line is not None, said[-4000:]
    checks = json.loads(line[len("CHECKS "):])
    assert checks["albedo"] == 8 and checks["normal"] and checks["triplanar"]       # the owner's texture
    assert checks["panel"] == 512                                                   # the house's own pattern
    assert checks["sofa"] and checks["bed"] and checks["sky"]
    assert checks["built_in"] == 512 and checks["built_in_sofa"]                     # --placeholders: its own look
    assert "assets: your own files: 1 materials, 1 models, 0 figures, 1 skies" in checks["log"]
    assert any("the house's own look (--placeholders" in x for x in checks["log"])


class GodotWorld:
    """A Godot world on a free port. Admin calls need its token: written (0600) to
    ``token_file`` at start (``.token``), or the one given with ``--admin-token`` in
    ``extra``; ``client()`` is a RealisticWorld that has it.

    A world shared by a module's tests is handed to each test through a function fixture
    that calls ``after(request.node)``: the clients the test made are closed (a being a
    failed test left connected would hold a lockstep world for every test after it), and
    after a test that failed the world is started afresh (``restart``), so one fault is one
    failure."""

    def __init__(self, extra=(), render=False):
        self._extra, self._render = list(extra), render
        self.clients = []
        self._before = ""                       # what the worlds before a restart said
        self._start()

    def _start(self) -> None:
        extra, render = list(self._extra), self._render
        given = extra[extra.index("--admin-token") + 1] if "--admin-token" in extra else None
        self.port = _free_port()
        self.token_file = Path(os.environ.get("TMPDIR", "/tmp")) / f"godot-world-{self.port}.token"
        if self.token_file.exists():
            self.token_file.unlink()
        # The being's token and the visitors file of this world alone (not the checkout's).
        self.being_token_file = self.token_file.with_name(f"godot-world-{self.port}.being-token")
        self.visitors_file = self.token_file.with_name(f"godot-world-{self.port}.visitors.json")
        for stale in (self.being_token_file, self.visitors_file):
            if stale.exists():
                stale.unlink()
        if "--being-token-file" not in extra:
            extra += ["--being-token-file", str(self.being_token_file)]
        if "--visitors-file" not in extra:
            extra += ["--visitors-file", str(self.visitors_file)]
        command = [GODOT, "--path", str(PROJECT)]
        if render:
            command = ["xvfb-run", "-a", "-s", "-screen 0 1280x720x24"] + command + ["--rendering-driver", "opengl3"]
        else:
            command.insert(1, "--headless")
        command += ["--", "--server", "--clock", "sim", "--start", "09:00", "--pace", "lockstep",
                    "--port", str(self.port), "--quit-after", "600", "--admin-token-file", str(self.token_file), *extra]
        self.log = open(Path(os.environ.get("TMPDIR", "/tmp")) / f"godot-world-{self.port}.log", "w+")
        # Its own process group: under xvfb-run the world is a grandchild, and closing the
        # world must stop it (and Xvfb), not only the xvfb-run script.
        self.process = subprocess.Popen(command, stdout=self.log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError("the Godot world exited: " + self.output())
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.5):
                    # A token it was given is not written to a file; one it made is.
                    self.token = given if given is not None else self.token_file.read_text().strip()
                    return
            except OSError:
                time.sleep(0.2)
        raise RuntimeError("the Godot world did not start: " + self.output())

    def client(self, **options) -> RealisticWorld:
        made = RealisticWorld(self.url, admin_token=self.token, **options)
        self.clients.append(made)
        return made

    def close_clients(self) -> None:
        for made in self.clients:
            try:
                made.close()
            except Exception:  # noqa: BLE001 - closing what a failed test left behind
                pass
        self.clients.clear()

    def restart(self) -> None:
        """The same world started afresh (a new port and token)."""
        self.log.flush()
        self.log.seek(0)
        self._before += self.log.read()
        self.close()
        self._start()

    def after(self, node) -> None:
        """After one test of a module that shares this world (see the class)."""
        self.close_clients()
        if failed(node):
            self.restart()

    @property
    def url(self) -> str:
        return f"ws://127.0.0.1:{self.port}/ws"

    def output(self) -> str:
        self.log.flush()
        self.log.seek(0)
        return self._before + self.log.read()

    def close(self) -> None:
        self.close_clients()
        for made in (self.token_file, self.being_token_file, self.visitors_file):
            if made.exists():
                made.unlink()
        import signal

        def signal_group(sig) -> None:
            try:
                os.killpg(self.process.pid, sig)
            except (ProcessLookupError, PermissionError):
                pass

        signal_group(signal.SIGTERM)
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            signal_group(signal.SIGKILL)
            self.process.wait(timeout=10)
        signal_group(signal.SIGKILL)          # anything of the group still there (Xvfb, Godot)
        self.log.close()


def failed(node) -> bool:
    """Whether this test failed so far (its set-up or its call: conftest.py keeps the reports)."""
    return any(getattr(node, f"report_{when}", None) is not None and getattr(node, f"report_{when}").failed
               for when in ("setup", "call"))


@pytest.fixture(scope="module")
def _godot_world():
    world = GodotWorld()
    yield world
    out = world.output()
    world.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]


@pytest.fixture
def godot_world(_godot_world, request):
    yield _godot_world
    _godot_world.after(request.node)


def _seen(obs, **match):
    return [s for s in obs.seen if all(getattr(s, k) == v for k, v in match.items())]


@needs_godot
def test_godot_plain_protocol_round_trip(godot_world):
    """The reference protocol, byte for byte as world.client.RemoteWorld speaks it."""
    from websockets.sync.client import connect
    with connect(godot_world.url, max_size=None) as ws:
        ws.send(json.dumps({"type": "join", "name": "Plain", "kind": "being", "view": 0, "token": godot_world.token}))
        message = json.loads(ws.recv(timeout=30))
        assert message["type"] == "observation" and message["view"] is False
        obs = Observation.from_dict(message["observation"])     # the contract's own parser, unfiltered
        assert obs.agent == "Plain" and obs.body.posture == "standing" and obs.view_size == 0
        ws.send(json.dumps({"type": "act", "action": Action(turn=1.0).to_dict()}))
        after = Observation.from_dict(json.loads(ws.recv(timeout=30))["observation"])
        assert after.tick == obs.tick + 1
        assert abs(after.body.heading - obs.body.heading) == pytest.approx(2.0 * TICK_SECONDS, abs=1e-3)
        ws.send(json.dumps({"type": "act", "action": {"verb": "fly"}}))
        assert json.loads(ws.recv(timeout=30)) == {"type": "error", "error": "unknown verb fly"}
        ws.send(json.dumps({"type": "leave"}))
        with pytest.raises(websockets.exceptions.ConnectionClosed):
            ws.recv(timeout=10)                                 # the world closes after a leave
    assert "Plain" not in [a["name"] for a in godot_world.client(timeout=30).snapshot()["agents"]]


@needs_godot
def test_godot_lockstep_goes_on_without_a_being_that_stopped_acting():
    """A connection a client left open but stopped acting on (a failed test's, a hung brain's)
    holds a lockstep world only --lockstep-patience seconds, not for ever."""
    from lockstep_checks import lockstep_patience_checks

    server = GodotWorld(extra=["--no-people", "--lockstep-patience", "1"])
    try:
        lockstep_patience_checks(server.client(timeout=30), server.client(timeout=30), 1.0)
        said = server.output()
        assert "lockstep: Ada has not acted in 1 s" in said and "lockstep: Ada acts again" in said
    finally:
        out = server.output()
        server.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]


@needs_godot
def test_godot_walk_bump_and_pick_up_the_cup(godot_world):
    world = godot_world.client(timeout=60)
    obs = world.join("Ada")
    start = obs.body.position
    for _ in range(5):
        obs = world.act("Ada", Action(forward=1.0))
    assert obs.body.position[0] - start[0] == pytest.approx(1.4, abs=0.05)      # 1.4 m/s for 1 s
    events = []
    for _ in range(6):                                                             # into the bedroom wall
        events += world.act("Ada", Action(forward=1.0)).events
    assert any(e.startswith("you bumped into the") for e in events), events
    world.scenario("empty")
    world.place("Ada", 8.5, 6.8, 1.5708)                                          # at the kitchen counter
    obs = world.act("Ada", Action())
    assert _seen(obs, id="cup") and _seen(obs, id="cup")[0].state.get("on") == "counter"
    obs = world.act("Ada", Action(verb="grab", target="cup"))
    assert obs.events[0] == "you picked up the cup" and obs.body.holding == "cup"
    world.place("Ada", 10.6, 6.8, 1.5708)                                         # at the sink, cup in hand
    obs = world.act("Ada", Action(verb="put", target="sink"))
    assert obs.events[0] == "you put the cup in the sink and it filled with water"
    obs = world.act("Ada", Action(verb="eat", target="cup"))
    assert obs.events[0] in ("it is too far to reach", "you cannot eat the cup")
    world.close()


@needs_godot
def test_godot_false_belief_from_the_peoples_own_beliefs(godot_world):
    world = godot_world.client(timeout=120)
    world.join("Ada")
    world.scenario("false_belief")
    for _ in range(200):
        world.advance(2.0)
        result = world.scenario_result()
        if result["done"]:
            break
    assert result["done"]
    assert result["truth"]["ball"] == "in the box"
    assert "basket" in result["answers"]["Tobias: Where is the ball?"]
    assert "box" in result["answers"]["Marit: Where is the ball?"]
    assert "Tobias thinks the ball is in the basket" in result["answers"]["Marit: Where does Tobias think the ball is?"]
    assert {p["kind"] for p in result["probes"]} == {"false_belief", "reality", "memory"}
    world.close()


@needs_godot
def test_godot_a_person_answers_the_being_aloud(godot_world):
    world = godot_world.client(timeout=60)
    world.join("Ada")
    world.scenario("unexpected_contents")
    world.place("Ada", 9.2, 2.0, 0.0)
    heard = []
    world.act("Ada", Action(say="Marit, what is in the box?"))
    for _ in range(30):
        heard += [h for h in world.act("Ada", Action()).heard if h.speaker == "Marit" and not h.own]
        if any("box" in h.text for h in heard):
            break
    assert any("box" in h.text.lower() for h in heard), [h.text for h in heard]
    assert world.ask("Ingrid", "What is in the box?").lower().startswith("tea")
    world.close()


@needs_godot
def test_godot_mirror_shows_itself_and_its_mark(godot_world):
    world = godot_world.client(timeout=60)
    world.join("Ada")
    world.scenario("mirror_mark", mirror="present", mark="visible", reveal_reflections=True, minutes=5)
    world.place("Ada", 6.0, 6.6, 1.5708)                                          # facing the hall mirror
    obs = world.act("Ada", Action())
    me = [s for s in obs.seen if s.kind == "person" and s.reflection]
    assert me and me[0].name == "Ada" and "red spot on the forehead" in me[0].marks
    assert _seen(obs, id="mirror")[0].state == {"covered": False}
    assert obs.body.marks == []                                                    # felt only by touch
    obs = world.act("Ada", Action(verb="touch", target="self"))
    assert obs.events == ["you touched your face", "you feel something: red spot on the forehead"]
    world.cover_mirror(True)
    obs = world.act("Ada", Action())
    assert not [s for s in obs.seen if s.reflection]
    world.scenario("mirror_mark", mirror="present", mark="visible", minutes=5)   # hidden reflections
    world.place("Ada", 6.0, 6.6, 1.5708)
    obs = world.act("Ada", Action())
    other = [s for s in obs.seen if s.kind == "person"]
    assert other and other[0].id.startswith("x") and other[0].name == "" and not other[0].reflection
    world.close()


renders = pytest.mark.skipif(GODOT is None or shutil.which("xvfb-run") is None,
                             reason="rendering needs a Godot binary and xvfb-run")


@renders
@pytest.mark.parametrize("size", [224, 448])
def test_godot_renders_the_beings_eyes(size):
    """At 224 px, and at 448 px, the presets' eye now (DINOv2 reads 448)."""
    np = pytest.importorskip("numpy")
    server = GodotWorld(render=True)
    try:
        world = server.client(view_size=size, timeout=120)
        obs = world.join("Ada")
        assert obs.view is not None and len(obs.view) == size * size * 3 and obs.view_size == size
        world.place("Ada", 6.0, 5.6, 1.5708)                                      # the hall, facing the mirror
        first = np.frombuffer(world.act("Ada", Action()).view, dtype=np.uint8).reshape(size, size, 3)
        assert first.std() > 5.0                                                   # a picture, not a fill
        for _ in range(4):
            obs = world.act("Ada", Action(turn=1.0))
        turned = np.frombuffer(obs.view, dtype=np.uint8).reshape(size, size, 3)
        assert np.abs(turned.astype(int) - first.astype(int)).mean() > 5.0      # it sees what it turned to
        world.close()
    finally:
        out = server.output()
        server.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]


@renders
def test_a_being_back_with_sharper_eyes_gets_views_at_their_size():
    """A life restarted with sharper sight (224 to 448 px) takes its body back in a world
    that kept running: its eyes are made again at the size it asks, not left at the old one
    (whose views would arrive under the new size's name)."""
    np = pytest.importorskip("numpy")
    server = GodotWorld(render=True)
    try:
        before = server.client(view_size=224, timeout=120)
        assert before.join("Ada").view_size == 224
        before.close()
        after = server.client(view_size=448, timeout=120)
        obs = after.join("Ada")
        after.place("Ada", 6.0, 5.6, 1.5708)
        obs = after.act("Ada", Action())
        assert obs.view_size == 448 and len(obs.view) == 448 * 448 * 3
        assert np.frombuffer(obs.view, dtype=np.uint8).std() > 5.0
        after.close()
    finally:
        out = server.output()
        server.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]
