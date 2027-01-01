"""The house kept across restarts: the Godot world's ``--house-state PATH``
(``world/realistic/scripts/house_state.gd``).

The world writes what lasts in the house to a file about once a minute and when it quits, and
reads it back when it starts: the garden, where each thing was left, the doors and the lamps,
where the people and the being were. Each test here starts a world, changes the house, keeps
it, stops the world the way a crash does (a signal, nothing written then), and starts another
on the same file. A file that cannot be read falls back to the one before it, then to a fresh
house; a part the house no longer has is skipped and said; keeping the house costs a few
milliseconds, away from the tick; a stop or a fresh house can be asked for by a file beside it.
The deployment keeps it in the world's own volume.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest

from test_realistic_world import GodotWorld, needs_godot
from world.api import Action

ROOT = Path(__file__).resolve().parents[1]


def _act(client, verb: str, target=None) -> list:
    """What the world said of a verb, acted until it answers (a body's skill may take ticks)."""
    for _ in range(20):
        obs = client.act("Ada", Action(verb=verb, target=target))
        if obs.events:
            return obs.events
    return []


def _thing(snap: dict, id_: str) -> dict:
    return next(t for t in snap["things"] if t["id"] == id_)


def _agent(snap: dict, name: str):
    return next((a for a in snap["agents"] if a["name"] == name), None)


def _where(snap: dict) -> dict:
    """Every thing's place, as the snapshot says: on what, in whose hand, where, lid, lamp, water."""
    names = {a["id"]: a["name"] for a in snap["agents"]}
    return {t["id"]: (t["on"], names.get(t["held_by"]), round(t["x"], 2), round(t["y"], 2), t["open"], t["lit"], t["full"])
            for t in snap["things"]}


def _start(path: Path, *extra: str) -> GodotWorld:
    return GodotWorld(extra=["--house-state", str(path), *extra])


def _stop(server: GodotWorld) -> str:
    """Stops a world as a crash would (SIGTERM kills Godot: nothing is written then); what it said."""
    said = server.output()
    server.close()
    assert "SCRIPT ERROR" not in said, said[-4000:]
    return said


def _keep(client) -> dict:
    """The admin's "save now"; the status it answers with."""
    reply = client._call("house_state", op="save")
    assert reply["ok"] is True and "error" not in reply, reply
    return reply


@needs_godot
def test_the_garden_a_moved_thing_a_door_and_a_person_survive_a_restart(tmp_path):
    state = tmp_path / "house-state.json"
    server = _start(state)
    try:
        client = server.client(timeout=60)
        client.join("Ada")
        assert client.hello()["house_state"]["restored_from"] == "fresh"
        client.place("Ada", 8.5, 6.8, math.pi / 2)
        assert _act(client, "grab", "cup") == ["you picked up the cup"]
        client.place("Ada", 4.3, 2.7, math.pi / 2)
        assert _act(client, "put", "basket") == ["you put the cup in the basket"]          # in a container
        client.place("Ada", 6.4, 2.0, 0.0)
        assert _act(client, "open", "study_door") == ["you opened the door"]
        client.place("Ada", 1.8, 19.7, math.pi / 2)                                         # the garden
        assert _act(client, "grab", "carrots") == ["you picked up the carrots"]
        assert _act(client, "drop") == ["you dropped the carrots"]
        client.place("Ada", 10.6, 19.3, -math.pi / 2)
        assert _act(client, "grab", "watering_can") == ["you picked up the watering can"]
        client.place("Ada", 11.35, 19.3, -math.pi / 2)
        assert _act(client, "touch", "rain_barrel") == ["you filled the watering can at the rain barrel"]
        client.place("Ada", 2.5, 19.4, math.pi / 2)
        assert _act(client, "touch", "vegetable_patch") == ["you watered the vegetable patch"]
        client.place("Marit", 6.0, 3.0, 1.0)                                                 # a person's place
        status = _keep(client)
        assert status["path"] == str(state) and status["saves"] == 1 and status["saved"].endswith(" UTC")
        before = client.snapshot()
    finally:
        _stop(server)
    assert before["doors"]["study_door"]["open"] and _thing(before, "cup")["on"] == "basket"
    assert before["pastimes"]["watered"] == {"vegetable_patch": 1} and before["pastimes"]["crops"] == {"vegetable_patch": 1}
    kept = json.loads(state.read_text())
    assert kept["version"] == 1 and "speech" not in kept and "transcript" not in kept      # no one's words

    server = _start(state)
    try:
        client = server.client(timeout=60)
        after = client.snapshot()
        # The being's body is back where it was, the watering can in its hand, before the life joins.
        ada = _agent(after, "Ada")
        assert ada is not None and (ada["x"], ada["y"], ada["heading"]) == (2.5, 19.4, pytest.approx(math.pi / 2, abs=1e-3))
        assert ada["holding"] == "watering_can"
        said = client.hello()["house_state"]
        assert said["restored_from"] == "file" and said["same_house"] is True
        obs = client.join("Ada")                              # the life joins it again
        assert obs.body.position[:2] == pytest.approx((2.5, 19.4), abs=1e-3) and obs.body.holding == "watering_can"
    finally:
        said = _stop(server)
    assert _where(after) == _where(before)                    # every thing: on what, in whose hand, where
    assert _thing(after, "cup")["on"] == "basket" and _thing(after, "carrots")["on"] == "floor"
    assert after["doors"] == before["doors"] and after["lights"] == before["lights"]
    assert after["opened"] == before["opened"] and after["fires"] == before["fires"]
    for key in ("watered", "growth", "crops", "counts", "snowmen", "feeders", "visited"):
        assert after["pastimes"][key] == before["pastimes"][key], key
    marit, was = _agent(after, "Marit"), _agent(before, "Marit")
    assert (marit["x"], marit["y"], marit["heading"], marit["posture"]) == (was["x"], was["y"], was["heading"], was["posture"])
    assert (after["day"], after["clock"]) == (before["day"], before["clock"])      # a simulated clock goes on
    line = next(x for x in said.splitlines() if "restored from it" in x)
    assert f"kept in {state}" in line and "4 of 4 people where they were" in line and "the being Ada" in line
    assert "1 crop picked" in line


@needs_godot
def test_a_real_clocks_days_go_on_and_another_clock_moves_the_kept_days(tmp_path):
    """A real clock's day 1 stays the day the house was first kept (here three days ago), so the days
    the garden counts by go on; a simulated clock given a house kept by a real one moves them along."""
    state = tmp_path / "house-state.json"
    server = _start(state, "--clock", "real")
    try:
        _keep(server.client(timeout=60))
    finally:
        _stop(server)
    kept = json.loads(state.read_text())
    assert kept["clock"]["mode"] == "real" and kept["clock"]["day"] == 1
    kept["clock"]["real_start_day"] -= 3                          # first kept three days ago
    kept["pastimes"].update(watered={"flower_bed": 2}, grew_day=2, first_day=1)
    state.write_text(json.dumps(kept))
    server = _start(state, "--clock", "real")
    try:
        client = server.client(timeout=60)
        snap = client.snapshot()
        _keep(client)
    finally:
        said = _stop(server)
    assert snap["day"] in (4, 5)                                  # (5: a midnight passed while it ran)
    assert snap["pastimes"]["watered"] == {"flower_bed": 2}
    assert f"day {snap['day']})" in next(x for x in said.splitlines() if "restored from it" in x)
    server = _start(state)                                        # a simulated clock, from day 1
    try:
        again = server.client(timeout=60).snapshot()
    finally:
        said = _stop(server)
    shift = again["day"] - snap["day"]
    assert again["pastimes"]["watered"] == {"flower_bed": 2 + shift}    # as many days before today as it was
    assert f"the clock: kept as real, now sim: the kept days move by {shift}" in said


@needs_godot
def test_a_visitor_is_never_kept_nor_named(tmp_path):
    """A visitor's body, their name and what they held: none of it is written; the cup they held is
    kept where their hand was, and after a restart lies there on the floor."""
    from websockets.sync.client import connect

    state = tmp_path / "house-state.json"
    server = _start(state, "--allow-guests")
    try:
        client = server.client(timeout=60)
        client.join("Ada")
        with connect(server.url, max_size=None) as guest:
            guest.send(json.dumps({"type": "join", "name": "Sam", "kind": "visitor"}))
            joined = json.loads(guest.recv(timeout=30))
            assert joined["type"] == "joined" and joined["guest"]
            name = joined["name"]
            client.place(name, 8.5, 6.8, math.pi / 2)
            guest.send(json.dumps({"type": "verb", "verb": "grab", "target": "cup"}))
            for _ in range(5):
                client.act("Ada", Action())                      # the being's acts tick the world
            cup = _thing(client.snapshot(), "cup")
            assert cup["held_by"] is not None
            _keep(client)
    finally:
        _stop(server)
    text = state.read_text()
    assert name not in text and "Sam" not in text and "visitor" not in text
    kept = json.loads(text)["things"]["cup"]
    assert "held_by" not in kept and (kept["x"], kept["y"]) == (round(cup["x"], 4), round(cup["y"], 4))
    server = _start(state)
    try:
        after = _thing(server.client(timeout=60).snapshot(), "cup")
    finally:
        _stop(server)
    assert after["on"] == "floor" and after["held_by"] is None
    assert math.hypot(after["x"] - cup["x"], after["y"] - cup["y"]) < 0.5


@needs_godot
def test_a_corrupt_file_falls_back_to_the_one_before_then_to_a_fresh_house(tmp_path):
    state = tmp_path / "house-state.json"
    server = _start(state)
    try:
        client = server.client(timeout=60)
        client.join("Ada")
        _keep(client)                                         # the cup on the counter
        client.place("Ada", 8.5, 6.8, math.pi / 2)
        _act(client, "grab", "cup")
        client.place("Ada", 4.3, 2.7, math.pi / 2)
        assert _act(client, "put", "basket") == ["you put the cup in the basket"]
        _keep(client)                                         # the cup in the basket; the counter's the one before
    finally:
        _stop(server)
    assert json.loads(Path(f"{state}.prev").read_text())["things"]["cup"]["on"] == "counter"
    state.write_text('{"version": 1, "things": {"cup": ')     # cut off mid-write

    server = _start(state)
    try:
        client = server.client(timeout=60)
        snap = client.snapshot()
        assert client.hello()["house_state"]["restored_from"] == "prev"
    finally:
        said = _stop(server)
    assert _thing(snap, "cup")["on"] == "counter"            # the one before
    assert "house-state.json cannot be read (not JSON" in said and "the one before it (house-state.json.prev) is restored" in said
    aside = sorted(p.name for p in tmp_path.glob("house-state.json.unread-*"))
    assert len(aside) == 1 and Path(tmp_path / aside[0]).read_text().startswith('{"version": 1')   # never deleted
    assert not state.exists()

    Path(f"{state}.prev").write_text("not a house at all")
    server = _start(state)
    try:
        client = server.client(timeout=60)
        snap = client.snapshot()
        assert client.hello()["house_state"]["restored_from"] == "fresh"
    finally:
        said = _stop(server)
    assert "house-state.json.prev cannot be read (not JSON" in said and "a fresh house" in said
    assert _thing(snap, "cup")["on"] == "counter" and _agent(snap, "Ada") is None
    assert len(list(tmp_path.glob("house-state.json.prev.unread-*"))) == 1


@needs_godot
def test_a_whole_file_cut_before_its_move_is_taken_in_place(tmp_path):
    """Cut between moving the last file to .prev and the new one in place: the new one, whole in
    PATH.tmp, is read at the next start (a half-written .tmp beside a whole file is not)."""
    state = tmp_path / "house-state.json"
    server = _start(state)
    try:
        client = server.client(timeout=60)
        client.join("Ada")
        client.place("Ada", 6.0, 4.0, 0.5)
        ada = _agent(client.snapshot(), "Ada")
        _keep(client)
    finally:
        _stop(server)
    state.rename(f"{state}.tmp")
    server = _start(state)
    try:
        snap = server.client(timeout=60).snapshot()
    finally:
        said = _stop(server)
    assert "the one written last (house-state.json.tmp) taken in place" in said and "restored from it" in said
    assert (_agent(snap, "Ada")["x"], _agent(snap, "Ada")["y"]) == (ada["x"], ada["y"])
    assert state.exists() and not Path(f"{state}.tmp").exists()


@needs_godot
def test_what_no_longer_fits_the_house_is_skipped_and_said(tmp_path):
    state = tmp_path / "house-state.json"
    server = _start(state)
    try:
        client = server.client(timeout=60)
        client.join("Ada")
        _keep(client)
    finally:
        _stop(server)
    kept = json.loads(state.read_text())
    kept["things"]["cup"]["on"] = "old_table"                            # its table is gone
    kept["things"]["vase"] = {"kind": "vase", "on": "floor", "x": 1.0, "y": 1.0}   # a thing this house has not
    kept["doors"]["cellar_door"] = {"open": True, "locked": False}
    kept["lights"]["cellar_light"] = True
    kept["pastimes"]["watered"]["herb_bed"] = 1
    kept["pastimes"]["counts"]["blocks"] = ["not", "a", "number"]       # a slip of a hand that edited it
    kept["bodies"]["Grandpa"] = {"kind": "person", "x": 1.0, "y": 1.0}
    kept["bodies"]["Ada"]["body"] = "no_such_body"
    state.write_text(json.dumps(kept))

    server = _start(state)
    try:
        client = server.client(timeout=60)
        snap = client.snapshot()
        status = client._call("house_state")
        client.join("Ada")
    finally:
        said = _stop(server)
    skipped = [x for x in said.splitlines() if x.startswith("house state: skipped: ")]
    for words in ("the cup cup: it was on old_table, which this house has not", "the vase vase: not in this house",
                  "the door cellar_door: not in this house", "the lamp cellar_light: not in this house",
                  "watered of herb_bed: not in this house", "Grandpa: not of this household",
                  "the being Ada's body: no body called no_such_body"):
        assert any(words in x for x in skipped), (words, skipped)
    assert len(status["skipped"]) == len(skipped) and status["restored_from"] == "file"
    assert _thing(snap, "cup")["on"] == "counter"                       # where this house has it
    assert snap["pastimes"]["counts"].get("blocks", 0) == 0
    assert _agent(snap, "Ada") is not None and "Grandpa" not in [a["name"] for a in snap["agents"]]


@needs_godot
def test_what_was_eaten_stays_gone_and_what_the_house_made_is_made_again(tmp_path):
    """The apple eaten stays eaten; a meal the stove made is made again where it was; a book of the
    library's waits for the library to shelve it (none here: it waits)."""
    state = tmp_path / "house-state.json"
    server = _start(state)
    try:
        _keep(server.client(timeout=60))
    finally:
        _stop(server)
    kept = json.loads(state.read_text())
    kept["gone"].append("apple")
    kept["things"].pop("apple")
    kept["things"]["meal"] = {"kind": "meal", "on": "table", "x": 9.2, "y": 5.4, "open": True, "lit": False, "full": False,
                              "made": {"id": "meal", "kind": "meal", "size": 0.2, "color": [0.85, 0.6, 0.3], "food": 0.6,
                                       "home": "", "model": "", "movable": True}}
    kept["things"]["library_book_7"] = {"kind": "book", "on": "table", "x": 9.0, "y": 5.6,
                                        "made": {"id": "library_book_7", "kind": "book", "title": "A Book", "home": "shelf"}}
    state.write_text(json.dumps(kept))
    server = _start(state)
    try:
        client = server.client(timeout=60)
        snap = client.snapshot()
        status = client._call("house_state")
    finally:
        said = _stop(server)
    ids = {t["id"] for t in snap["things"]}
    assert "apple" not in ids and "library_book_7" not in ids
    meal = _thing(snap, "meal")
    assert meal["on"] == "table" and meal["kind"] == "meal"
    assert status["waiting"] == ["library_book_7"] and status["restored"]["made"] == 1
    assert "(1 eaten or used up, 1 made again, 1 waiting for the library)" in said


@needs_godot
def test_a_house_kept_in_another_house_puts_back_no_places(tmp_path):
    """--home changed: the kept places mean nothing in this house; the being comes back where a being
    appears, with its needs, and what is not a place (the clock, the garden by the ids it has) is kept."""
    state = tmp_path / "house-state.json"
    server = _start(state)
    try:
        client = server.client(timeout=60)
        client.join("Ada")
        client.place("Ada", 8.5, 6.8, math.pi / 2)
        _act(client, "grab", "cup")
        client.needs("Ada", energy=0.42)
        _keep(client)
    finally:
        _stop(server)
    kept = json.loads(state.read_text())
    kept["house"] = "an earlier home"
    kept["pastimes"]["crops"] = {"vegetable_patch": 2}
    state.write_text(json.dumps(kept))
    server = _start(state)
    try:
        client = server.client(timeout=60)
        snap = client.snapshot()
        assert client.hello()["house_state"]["same_house"] is False    # the console says so
        _keep(client)                        # this house's saves never write over the earlier home's
        _keep(client)
    finally:
        said = _stop(server)
    assert "the places: kept in the house an earlier home, and this is designed" in said
    assert "(the house kept there is set aside: house-state.json.house-an-earlier-home-" in said
    ada = _agent(snap, "Ada")
    assert ada["holding"] is None and ada["needs"]["energy"] == pytest.approx(0.42, abs=0.01)
    assert _thing(snap, "cup")["on"] == "counter" and snap["pastimes"]["crops"] == {"vegetable_patch": 2}
    # The earlier home's file is whole beside it, set aside under its name: going back is renaming it back.
    aside = list(tmp_path.glob("house-state.json.house-an-earlier-home-*"))
    assert len(aside) == 1 and json.loads(aside[0].read_text()) == kept
    assert json.loads(state.read_text())["house"] == "designed"
    assert json.loads(state.with_name(state.name + ".prev").read_text())["house"] == "designed"


@needs_godot
def test_keeping_the_house_is_cheap_and_comes_every_so_often(tmp_path):
    state = tmp_path / "house-state.json"
    server = _start(state, "--house-state-every", "1")
    try:
        client = server.client(timeout=60)
        client.join("Ada")
        for _ in range(10):
            client.act("Ada", Action(forward=0.5, turn=0.3))
        time.sleep(3.5)                                      # real time: the world saves every second here
        hello = client.hello()["house_state"]
        assert hello["saves"] >= 2 and hello["saved"].endswith(" UTC") and "path" not in hello
        costs = [_keep(client)["cost"] for _ in range(5)]
        # A tick took this long beside it (the plain step, as --timing measures).
        began = time.monotonic()
        for _ in range(20):
            client.act("Ada", Action())
        tick_ms = (time.monotonic() - began) * 1000.0 / 20
    finally:
        _stop(server)
    spent = [c["collect_ms"] + c["write_ms"] for c in costs]
    print(f"keeping the house: {costs[-1]['bytes']} bytes, {min(spent):.2f}-{max(spent):.2f} ms "
          f"(gathering {costs[-1]['collect_ms']:.2f} ms, writing {costs[-1]['write_ms']:.2f} ms); "
          f"a lockstep round trip {tick_ms:.1f} ms")
    assert all(c["bytes"] < 200_000 for c in costs)
    assert sorted(spent)[len(spent) // 2] < 25.0, costs    # a few ms, once a minute: never a tick's 200 ms


@needs_godot
def test_a_stop_and_a_fresh_house_are_asked_for_by_files_beside_it(tmp_path):
    state = tmp_path / "house-state.json"
    server = _start(state)
    try:
        client = server.client(timeout=60)
        client.join("Ada")
        client.place("Ada", 6.0, 4.0, 0.5)
        ada = _agent(client.snapshot(), "Ada")
        client.disconnect("Ada")
        Path(f"{state}.stop").touch()                        # what the container's stop makes
        assert server.process.wait(timeout=30) == 0
    finally:
        said = _stop(server)
    assert "asked to stop (house-state.json.stop)" in said and "kept as the world quits" in said
    kept = json.loads(state.read_text())["bodies"]["Ada"]
    assert (kept["x"], kept["y"]) == (ada["x"], ada["y"]) and not Path(f"{state}.stop").exists()

    server = _start(state)
    try:
        client = server.client(timeout=60)
        assert (_agent(client.snapshot(), "Ada")["x"], _agent(client.snapshot(), "Ada")["y"]) == (ada["x"], ada["y"])
        Path(f"{state}.fresh").touch()                       # ./hbp world fresh, the console
        assert server.process.wait(timeout=30) == 0
    finally:
        said = _stop(server)
    assert "a fresh house asked for (house-state.json.fresh)" in said
    assert not state.exists() and len(list(tmp_path.glob("house-state.json.fresh-*"))) == 1

    server = _start(state)
    try:
        client = server.client(timeout=60)
        assert _agent(client.snapshot(), "Ada") is None      # a fresh house: no one kept
        _keep(client)
    finally:
        said = _stop(server)
    assert "none kept yet: a fresh house" in said
    server = _start(state, "--fresh-house")
    try:
        assert server.client(timeout=60).hello()["house_state"]["restored_from"] == "fresh"
    finally:
        said = _stop(server)
    assert "a fresh house, as asked (the one kept before is set aside: house-state.json.fresh-" in said
    assert len(list(tmp_path.glob("house-state.json.fresh-*"))) == 2


# ------------------------------------------------------------------ the deployment --
def test_the_deployment_keeps_the_house_in_the_worlds_own_volume():
    """The world's container keeps it in its home, the world-home volume (which a rebuild keeps and
    the nightly backup copies); a stop asks the world to keep the house first; the unit does the same."""
    script = (ROOT / "deploy" / "container" / "world.sh").read_text()
    assert '--house-state "$STATE"' in script and 'STATE="$HOME/house-state.json"' in script
    compose = (ROOT / "deploy" / "compose.yaml").read_text()
    world = compose[compose.index("\n  world:\n"):compose.index("\n  voices:\n")]
    assert "HOME: /srv/hbp/world" in world and "- world-home:/srv/hbp/world" in world
    assert "stop_grace_period: 30s" in world
    backup = (ROOT / "deploy" / "compose.backup-world.yaml").read_text()
    assert "world-home:/srv/hbp/backup-sources/world-home:ro" in backup
    unit = (ROOT / "deploy" / "systemd" / "hbp-world.service").read_text()
    assert "--house-state %h/.local/state/hbp/house-state.json" in unit
    assert "ExecStop=" in unit and "house-state.json.stop" in unit


def test_a_stop_asks_the_world_to_keep_the_house_and_waits_for_it(tmp_path):
    """world.sh's keep_house: a TERM makes STATE.stop, and it waits for the world to quit (here a
    stand-in that keeps a file and quits when it sees it), with the world's own exit status."""
    script = (ROOT / "deploy" / "container" / "world.sh").read_text()
    body = re.search(r"^keep_house\(\) \{\n.*?^\}\n", script, re.S | re.M)
    assert body is not None
    stand_in = tmp_path / "world.py"
    stand_in.write_text(
        "import pathlib, sys, time\n"
        "state = pathlib.Path(sys.argv[1])\n"
        "while not pathlib.Path(str(state) + '.stop').exists():\n"
        "    time.sleep(0.05)\n"
        "state.write_text('kept')\n"
        "sys.exit(3)\n")
    runner = tmp_path / "run.sh"
    runner.write_text(f'STATE="{tmp_path}/house-state.json"\n{body.group(0)}\n'
                      f'keep_house "{sys.executable}" "{stand_in}" "$STATE"\n')
    process = subprocess.Popen(["sh", str(runner)])
    time.sleep(1.0)
    process.terminate()
    assert process.wait(timeout=30) == 3
    assert (tmp_path / "house-state.json").read_text() == "kept"


# ------------------------------------------------------------------ ./hbp and the owner's console --
def _hbp(tmp_path, monkeypatch):
    """./hbp as a module, its docker dry (every command recorded), its settings in ``tmp_path``: the world's
    machine set up. Returns (the module, the commands it ran)."""
    import importlib.machinery
    import importlib.util

    loader = importlib.machinery.SourceFileLoader("hbp_house_kept", str(ROOT / "hbp"))
    spec = importlib.util.spec_from_loader("hbp_house_kept", loader)
    hbp = importlib.util.module_from_spec(spec)
    sys.modules["hbp_house_kept"] = hbp
    loader.exec_module(hbp)
    monkeypatch.setenv("HBP_HOME", str(tmp_path / "hbp"))
    ran = []
    real = hbp.Docker.__init__

    def recording(self, dry=False, verbose=False):
        real(self, dry=True, verbose=False)
        ran.append(self)

    monkeypatch.setattr(hbp.Docker, "__init__", recording)
    assert hbp.main(["setup", "world", "--yes", "--owner-name", "Owner", "--no-build", "--cpu", "--owner-uid", "1000"]) == 0
    return hbp, ran


def test_hbp_world_says_when_the_house_was_kept_and_asks_the_world_for_a_fresh_one(tmp_path, monkeypatch, capsys):
    hbp, ran = _hbp(tmp_path, monkeypatch)
    capsys.readouterr()

    def execs():
        return [c[c.index("exec"):] for d in ran for c in d.ran if "exec" in c]

    assert hbp.main(["world", "fresh"]) == 1 and not execs()                        # not without --yes
    assert "--yes" in capsys.readouterr().err
    assert hbp.main(["world", "fresh", "--yes"]) == 0
    assert execs() == [["exec", "-T", "world", "sh", "-c", ': >"$1.fresh"', "sh", "/srv/hbp/world/house-state.json"]]
    assert "starts again with a fresh house" in capsys.readouterr().out
    # What it reads in the world's container, run here on a folder like its volume.
    volume = tmp_path / "volume"
    volume.mkdir()
    (volume / "house-state.json").write_text(json.dumps({"version": 1, "saved_at": 1798781106.5}))
    (volume / "house-state.json.prev").write_text("{}")
    (volume / "house-state.json.fresh-20270101-052300").write_text("{}")
    (volume / "house-state.json.prev.unread-20270101-052301").write_text("{")
    (volume / "house-state.json.house-an-earlier-home-20270101-052302").write_text("{}")
    said = json.loads(subprocess.run([sys.executable, "-c", hbp.HOUSE_PROBE, str(volume / "house-state.json")],
                                     capture_output=True, text=True, check=True).stdout)
    assert said["kept"] and said["saved_at"] == 1798781106.5 and not said["asked"]
    assert said["aside"] == ["house-state.json.fresh-20270101-052300", "house-state.json.house-an-earlier-home-20270101-052302",
                             "house-state.json.prev.unread-20270101-052301"]
    monkeypatch.setattr(hbp, "exec_in", lambda cfg, home, docker, service, command:
                        subprocess.CompletedProcess(command, 0, json.dumps(said) + "\n", ""))
    assert hbp.main(["world"]) == 0
    out = capsys.readouterr().out
    assert "The house was last kept " in out and "set aside before: house-state.json.fresh-20270101-052300" in out
    monkeypatch.setattr(hbp, "exec_in", lambda *a: subprocess.CompletedProcess(a[-1], 1, "", "not running"))
    assert hbp.main(["world"]) == 1 and "did not answer" in capsys.readouterr().err
    # The reference world keeps no house: it says so, and asks it nothing.
    cfg = hbp.load(tmp_path / "hbp")
    cfg["world"]["kind"] = "reference"
    monkeypatch.setattr(hbp, "load", lambda *a, **k: cfg)
    monkeypatch.setattr(hbp, "exec_in", lambda *a: pytest.fail("the reference world was asked of a kept house"))
    assert hbp.main(["world"]) == 0 and "keeps no house" in capsys.readouterr().out
    assert hbp.main(["world", "fresh", "--yes"]) == 1 and "keeps no house" in capsys.readouterr().err
    assert hbp.console_settings(cfg, tmp_path / "hbp")["world"]["kind"] == "reference"


def test_the_console_says_when_the_house_was_kept_and_starts_it_fresh_behind_a_typed_word(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT))
    from brain.console import actions as A
    from brain.console import manager as M

    action, args, words = A.command("world_fresh", {})
    assert words == ["world", "fresh", "--yes"] and action.typed(args) == "fresh house"
    assert "never deleted" in action.takes_back
    asked = []
    monkeypatch.setattr(M, "world_json", lambda url: asked.append(url) or {
        "state": "on", "saved_at": 1798781106.5, "saved": "2027-01-01 05:25:06 UTC", "every": 60.0,
        "restored_from": "file", "same_house": False, "path": "/srv/hbp/world/house-state.json"})
    monkeypatch.setattr(M, "hbp_module", lambda: type("H", (), {"load": staticmethod(lambda home: {}),
                                                                "world_target": staticmethod(lambda cfg: "")}))
    backend = M.Backend(tmp_path)
    house = backend.world_house()
    assert asked == ["http://127.0.0.1:8800/api/house"] and house["saved_at"] == 1798781106.5
    assert "path" not in house                                # never where it is kept
    manager = M.Manager(backend, "t" * 32, M.A.Log(tmp_path / "log.jsonl"))
    assert manager.get("/api/house", {})["restored_from"] == "file" and house["same_house"] is False
    backend.forget()
    monkeypatch.setattr(M, "world_json", lambda url: (_ for _ in ()).throw(OSError("down")))
    assert backend.world_house()["error"].startswith("the world did not answer")
    script = (ROOT / "brain" / "console" / "static" / "console.js").read_text()
    assert 'act("world_fresh"' in script and 'api("/api/house")' in script and "house.same_house === false" in script
    assert "house.why" in script                              # the reference world's "keeps none", in its words
    assert 'world.kind !== "reference"' in script             # and no fresh house to start there
    monkeypatch.setattr(M, "world_json", lambda url: {"state": "off", "why": "it starts as designed"})
    backend.forget()
    assert backend.world_house() == {"state": "off", "why": "it starts as designed"}


@needs_godot
def test_the_worlds_door_says_when_the_house_was_kept(tmp_path):
    """GET /api/house, as /api/call: on the home network, no token, never where the house is kept."""
    import urllib.request

    state = tmp_path / "house-state.json"
    server = _start(state)
    try:
        _keep(server.client(timeout=60))
        with urllib.request.urlopen(f"http://127.0.0.1:{server.port}/api/house", timeout=10) as answer:
            said = json.loads(answer.read())
    finally:
        _stop(server)
    assert said["state"] == "on" and said["saves"] == 1 and said["saved"].endswith(" UTC") and "path" not in said
