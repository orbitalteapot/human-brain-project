"""The house kept across restarts: the Godot world's ``--house-state PATH``
(``world/realistic/scripts/house_state.gd``).

The world writes what lasts in the house to a file about once a minute and when it quits, and
reads it back when it starts: the garden, where each thing was left, the doors and the lamps,
where the people and the being were. Each test here starts a world, changes the house, keeps
it, stops the world the way a crash does (a signal, nothing written then), and starts another
on the same file. A file that cannot be read falls back to the one before it, then to a fresh
house; a part the house no longer has is skipped and said; keeping the house costs a few
milliseconds, away from the tick; a stop or a fresh house can be asked for by a file beside it.
"""

from __future__ import annotations

import json
import math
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
        assert client.hello()["house_state"]["restored_from"] == "file"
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

