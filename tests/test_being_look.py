"""How the being looks: fair skin, blond hair, blue eyes, by the owner's choice
(``world/being.json``; ``world/being.py``, ``world/realistic/scripts/being.gd``).

Both worlds read the one file, and give the being that look wherever it is described or
drawn: in a seen person's state, in its own eyes and the mirror, in the owner's view and the
snapshots. The look-alike copies it. The people of the house keep their own looks, and in a
robot body the being keeps its look on the robot's head (the owner's choice: the robot is
its body in the house too). The realistic world is checked in one headless Godot
process (``tests/godot_look_checks.gd``) when a Godot 4.3+ binary is available
(``GODOT_BIN``), and compared with the reference world.
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest

from world import World
from world.being import BEING_FILE, Look, Looks, in_words, load_look, load_palette
from world.scenarios import SCENARIOS
from world.snapshots import state_of

ROOT = Path(__file__).resolve().parents[1]
ROBOT = {"shirt": [0.9, 0.9, 0.88], "trousers": [0.8, 0.8, 0.79], "limbs": [0.07, 0.07, 0.08]}   # humanoid.gd's robot
PLATE = {"skin": [0.07, 0.07, 0.08], "hair": [0.9, 0.9, 0.88], "eyes": [0.18, 0.13, 0.1]}   # its head with no look
LOOKS = json.loads((ROOT / "tests" / "looks.json").read_text(encoding="utf-8"))     # how people are drawn


def other_look(tmp_path: Path) -> Path:
    """A being file that chooses another look from the same colours."""
    data = json.loads(BEING_FILE.read_text())
    data["look"].update({"skin": "brown", "hair": "black", "eyes": "green"})
    path = tmp_path / "being.json"
    path.write_text(json.dumps(data))
    return path


def lookalike(**options):
    """The look-alike scenario set up, the being before the mirror and Lumen beside it."""
    scenario = SCENARIOS["lookalike"](minutes=0.2, marked="none", **options)
    world = scenario.build()
    world.step(3)
    return world, scenario.result.truth


def seen_people(world: World, name: str = "Ada"):
    return {s.id: s for s in world.observe(name).seen if s.kind == "person"}


# ------------------------------------------------------------------- the setting --
def test_the_owner_chose_fair_skin_blond_hair_and_blue_eyes():
    look = load_look()
    assert look.words() == {"skin": "fair", "hair": "blond", "eyes": "blue"}
    assert look == Look()                                   # the default is the file's
    data = json.loads(BEING_FILE.read_text())
    assert "owner" in data["about"] and "Norway" in data["about"]
    assert look.skin_color == tuple(data["colors"]["skin"]["fair"])
    # Fair is the lightest skin the file gives; blond is light and warm; blue is blue.
    assert sum(look.skin_color) == max(sum(rgb) for rgb in data["colors"]["skin"].values())
    r, g, b = look.hair_color
    assert r > g > b and r > 0.8
    r, g, b = look.eye_color
    assert b > g > r


def test_another_look_is_read_and_a_word_without_a_colour_is_refused(tmp_path):
    path = other_look(tmp_path)
    look = load_look(path)
    assert look.words() == {"skin": "brown", "hair": "black", "eyes": "green"}
    assert look.hair_color == (0.12, 0.1, 0.09)
    assert load_look(tmp_path / "missing.json") == Look()
    data = json.loads(path.read_text())
    data["look"]["hair"] = "purple"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="hair is 'purple'"):
        load_look(path)
    world = World(people=False, look=other_look(tmp_path))
    world.join("Ada")
    assert world.agent("Ada").look.words()["skin"] == "brown"


# --------------------------------------------------------- the reference world --
def test_the_being_is_seen_with_its_look_and_the_people_keep_theirs():
    world = World(start="10:00")
    world.join("Ada")
    world.place_agent("Ada", 6.0, 6.6, math.pi / 2)                     # before the hall mirror
    me = [s for s in world.observe("Ada").seen if s.kind == "person" and s.reflection]
    assert me and me[0].state["look"] == {"skin": "fair", "hair": "blond", "eyes": "blue"}
    assert me[0].color == (0.2, 0.45, 0.75)                             # its clothes, as before
    snap = {a["name"]: a for a in world.snapshot()["agents"]}
    assert snap["Ada"]["look"] == load_look().to_dict()
    for person in ("Marit", "Tobias", "Ingrid", "Nora"):
        assert "look" not in snap[person] and world.agent(person).look is None
    recorded = {b["name"]: b for b in state_of(world)["bodies"].values()}
    assert recorded["Ada"]["look"] == load_look().to_dict() and "look" not in recorded["Marit"]
    marit = world.agent("Marit")
    world.place_agent("Marit", 6.0, 5.4, math.pi / 2)
    world.place_agent("Ada", 6.0, 4.2, math.pi / 2)
    seen = seen_people(world)
    assert marit.id in seen and "look" not in seen[marit.id].state


def test_the_lookalike_copies_the_beings_look():
    world, truth = lookalike(reveal_reflections=True)
    me, twin = world.agent("Ada"), world.agent("Lumen")
    assert twin.look == me.look == load_look() and twin.color == me.color
    seen = seen_people(world)
    assert truth["reflection_id"] in seen and truth["lookalike_id"] in seen
    assert seen[truth["reflection_id"]].state["look"] == seen[truth["lookalike_id"]].state["look"] \
        == {"skin": "fair", "hair": "blond", "eyes": "blue"}
    snap = {a["name"]: a for a in world.snapshot()["agents"]}
    assert snap["Lumen"]["look"] == snap["Ada"]["look"]


def test_the_lookalike_copies_another_look_too(tmp_path):
    path = other_look(tmp_path)
    scenario = SCENARIOS["lookalike"](minutes=0.2, marked="none")
    scenario.make_world = lambda: World(seed=0, clock="sim", start="12:00", people=True, look=path,
                                        reveal_reflections=scenario.reveal)
    world = scenario.build()
    assert world.agent("Lumen").look == world.agent("Ada").look == load_look(path)


def _view(world: World, name: str = "Ada", n: int = 384) -> np.ndarray:
    return np.frombuffer(world.observe(name).view, dtype=np.uint8).reshape(n, n, 3).astype(int)


def test_the_mirror_shows_its_reflection_with_its_look():
    world = World(people=False, eyes=True, view_size=384, start="10:30")
    world.join("Ada")
    world.place_agent("Ada", 6.0, 6.75, math.pi / 2)                    # facing the hall mirror
    with_look = _view(world)
    me = world.agent("Ada")
    me.look = None                                                      # drawn as anyone else: by its name
    assert world.looks.drawn(me) == world.looks.named("Ada")
    me.look = in_words({"skin": "brown", "hair": "black", "eyes": "brown"}, load_palette(), "another")
    plain = _view(world)                                                # in a look unlike its own in every part
    changed = np.abs(with_look - plain).sum(axis=2) > 0
    assert 50 < changed.sum() < 2000                                    # its head, and only that
    rows = np.nonzero(changed.any(axis=1))[0]
    assert rows.max() - rows.min() < 40
    pixels = with_look[changed]
    assert (pixels[:, 2] > pixels[:, 0] + 20).any()                     # blue eyes
    assert ((pixels[:, 0] > pixels[:, 2] + 25) & (pixels[:, 1] > pixels[:, 2] + 15)).any()   # blond hair
    world.agent("Ada").look = load_look()
    assert (np.abs(_view(world) - with_look).sum() == 0)                # the same look, the same view


def test_the_robot_body_shows_its_look_on_the_robots_head():
    """The robot body is its body in the house too (the owner's choice): the robot's white shell,
    and on its head its own face, blond hair and blue eyes, as it is seen, in the mirror and in the
    owner's view; a robot with no look shown has the black face plate."""
    from world.eyes import Eyes

    world = World(people=False, start="10:30")
    world.join("Ada", body="optimus_like")
    world.place_agent("Ada", 6.0, 6.75, math.pi / 2)
    me = world.agent("Ada")
    assert me.look == load_look()
    seen = [s for s in world.observe("Ada").seen if s.kind == "person" and s.reflection]
    assert seen and seen[0].state["look"]["hair"] == "blond"            # in the mirror: its look
    assert world.snapshot()["agents"][0]["look"] == load_look().to_dict()
    eyes = Eyes(world)                                                  # as rendered, before its camera's noise
    robot = eyes.render(me, 256).astype(int)
    me.look = None
    plate = eyes.render(me, 256).astype(int)                            # no look: the face plate
    me.look = load_look()
    world.join("Ada", body="human_adult")                               # back in a human body
    human = eyes.render(world.agent("Ada"), 256).astype(int)
    # In the mirror the robot is what the realistic world draws (humanoid.gd): a white shell, not
    # the human's clothes; its head the same face and hair as in its human body.
    drawn = robot[np.abs(robot - human).sum(axis=2) > 0]
    assert len(drawn) > 200
    shell = (drawn.min(axis=1) > 95) & (drawn.max(axis=1) - drawn.min(axis=1) < 20)
    assert shell.sum() > 0.5 * len(drawn)
    assert not ((drawn[:, 2] > drawn[:, 0] + 40).any())                 # none of its blue clothes
    face = np.abs(robot - plate).sum(axis=2) > 0                        # where its look shows: its head
    assert face.sum() > 20
    assert (robot[face] > 60).all(axis=1).mean() > 0.9                  # fair skin and blond hair, not the plate
    assert (plate[face].max(axis=1) < 30).sum() > 10                    # the plate's black where its face is
    from world.being import ROBOT_FACE, ROBOT_SHELL
    assert list(ROBOT_SHELL) == ROBOT["shirt"] and list(ROBOT_FACE) == PLATE["skin"]   # Godot's colours


# ------------------------------------------------------------ the realistic world --
def godot_look_checks(being_file: str = "") -> dict:
    from test_realistic_world import GODOT, PROJECT

    if GODOT is None:
        pytest.skip("no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")
    done = subprocess.run([GODOT, "--headless", "--path", str(PROJECT), "--script",
                           str(Path(__file__).with_name("godot_look_checks.gd")), "--",
                           *([being_file] if being_file else [])], capture_output=True, text=True, timeout=300)
    said = done.stdout + done.stderr
    assert "SCRIPT ERROR" not in said and "Parse Error" not in said, said[-3000:]
    line = next((x for x in done.stdout.splitlines() if x.startswith("CHECKS ")), None)
    assert line is not None, said[-3000:]
    out = json.loads(line[len("CHECKS "):])
    assert "error" not in out, out.get("error")
    return out


def _colors(figure: dict, look: dict) -> None:
    for part, key in (("skin", "skin"), ("hair", "hair"), ("eyes", "eyes")):
        assert figure[key] == pytest.approx(look["colors"][part], abs=1e-6), part
    drawn = figure["drawn"]
    assert drawn["head"] == pytest.approx(look["colors"]["skin"], abs=1e-6)
    assert drawn["hair"] == pytest.approx(look["colors"]["hair"], abs=1e-6)
    assert drawn["iris"] == pytest.approx(look["colors"]["eyes"], abs=1e-6)


def _parity(out: dict, look: Look, being_file=None) -> None:
    """What the Godot checks found, against the reference world given the same file."""
    want = look.to_dict()
    assert out["look"] == want                                          # the same setting, read alike
    _colors(out["Ada"], want)
    _colors(out["Lumen"], want)                                         # the look-alike: its look
    assert out["Lumen_look"] == want and out["Lumen"]["shirt"] == out["Ada"]["shirt"]
    assert out["Marit"]["look"] == {}                                    # the household: their own,
    looks = Looks.load(being_file)                                      # drawn, not shown
    assert out["palette"] == {part: {w: list(rgb) for w, rgb in words.items()}
                              for part, words in load_palette(being_file).items()}
    for name, drawn in out["drawn"].items():                            # everyone, drawn alike
        assert drawn == looks.of(name).to_dict(), name
        if being_file is None:
            assert drawn == {**LOOKS["household"], **LOOKS["visitors"]}[name], name
    assert out["hash"] == LOOKS["hash"] and out["mixed"] == LOOKS["mixed"]
    for name, figure in out["figures"].items():                         # and so are their figures
        _colors(figure, looks.of(name).to_dict())
    _colors(out["Marit"], looks.person("Marit").to_dict())
    for robot in (out["Robo"], out["Ada_robot"]):                       # a robot body: its shell, its face
        for key, rgb in ROBOT.items():
            assert robot[key] == pytest.approx(rgb, abs=1e-6), key
        _colors(robot, want)
    _colors(out["Ada_back"], want)                                      # back in a human body
    # What the being sees of itself and of the look-alike, and the owner's view and the
    # snapshots: the same in both worlds.
    scenario = SCENARIOS["lookalike"](minutes=0.2, marked="none")
    scenario.make_world = lambda: World(seed=0, clock="sim", start="12:00", people=True, look=being_file,
                                        reveal_reflections=scenario.reveal)
    world = scenario.build()
    world.step(3)
    truth = scenario.result.truth
    here = seen_people(world)
    there = {s["id"]: s for s in out["seen"]}
    for key in ("reflection_id", "lookalike_id"):
        assert truth[key] in here and out["truth"][key] in there, key
        assert there[out["truth"][key]]["look"] == here[truth[key]].state["look"] == look.words(), key
    view = {a["name"]: a.get("look") for a in world.snapshot()["agents"]}
    recorded = {b["name"]: b.get("look") for b in state_of(world)["bodies"].values()}
    for name in ("Ada", "Lumen", "Marit", "Tobias", "Ingrid", "Nora"):
        assert out["looks"]["view"][name] == view[name], name
        assert out["looks"]["recorded"][name] == recorded[name], name
    world.join("Robo", body="optimus_like")
    view = {a["name"]: a.get("look") for a in world.snapshot()["agents"]}
    assert out["robot_looks"]["view"]["Robo"] == view["Robo"] == want          # a being's look, on a robot
    world.join("Ada", body="optimus_like")
    here = seen_people(world)
    there = {s["id"]: s for s in out["seen_robot"]}
    assert here[truth["reflection_id"]].state["look"] == there[out["truth"]["reflection_id"]]["look"] == look.words()
    assert here[truth["lookalike_id"]].state["look"] == there[out["truth"]["lookalike_id"]]["look"]


def test_godot_reads_the_same_look_and_draws_it_as_the_reference_world_does():
    _parity(godot_look_checks(), load_look())


def test_godot_reads_another_look_from_the_same_file_as_the_reference_world(tmp_path):
    path = other_look(tmp_path)
    _parity(godot_look_checks(str(path)), load_look(path), path)
