"""The large designed house (docs/houses.md, "The large house"): a one-storey Norwegian house
of fourteen rooms and an outbuilding in a garden all round, the old house kept by its name.

* both worlds read the same house, and the old one is the named house ``small``;
* every room is reachable on foot and every door opens;
* containers hold and reveal their contents, and what a being finds is logged with the rooms
  it explores (``world/pastimes.py``);
* the piano and the drum sound, heard through the walls as any sound is;
* the household uses the new rooms (Marit fetches the post, Tobias drums in the playroom);
* the old house still works: the scenarios play in it and the household lives a day there;
* the realistic world (Godot) does the same (``tests/godot_house_checks.gd``), and what
  drawing each house costs is measured.
"""

from __future__ import annotations

import json
import shutil
import subprocess

import pytest

from world import World, household_life
from world.api import Action
from world.place import default_place, load_place, place_from_house, read_house, small_place

from test_realistic_world import GODOT, PROJECT, ROOT, needs_godot

NEW_ROOMS = {"dining room", "pantry", "back hall", "playroom", "bathroom", "sauna", "Nora's room", "laundry",
             "library", "workshop", "shed"}
OLD_ROOMS = {"living room", "bedroom", "hall", "study", "kitchen", "garden"}


def _area(place, indoor=True):
    return sum((z.rect[2] - z.rect[0]) * (z.rect[3] - z.rect[1]) for z in place.zones if z.indoor == indoor)


def test_the_designed_house_is_large_and_keeps_the_old_one_inside_it():
    big, small = default_place(), load_place("small")
    rooms = {z.name for z in big.zones}
    assert rooms == OLD_ROOMS | NEW_ROOMS
    assert 200 <= _area(big) - 4 * 3.6 - 4 * 1.9 and _area(small) == 96.0        # the house alone, then the old
    assert big.name == "designed" and small.name == "small"
    # The old house's rooms, furniture, things and spots are where they were.
    old = {f.id: f.boxes for f in small.furniture}
    assert {fid: f.boxes for fid, f in big.furniture_by_id().items() if fid in old} == old
    assert {t.id: (t.on, t.at) for t in big.things if t.id in {s.id for s in small.things}} == \
        {t.id: (t.on, t.at) for t in small.things}
    assert {k: v for k, v in big.waypoints.items() if k in small.waypoints} == small.waypoints
    assert big.spawn == small.spawn and big.gate == small.gate
    # Every room has its lamp, and every room of the house a window or a door to the garden.
    assert {light.room for light in big.lights} == {z.name for z in big.zones if z.indoor}
    windows = [w for w in big.walls if w.kind == "window"]
    for room in rooms - {"garden", "hall", "back hall"}:
        assert any(big.zone_at(*_beside(w, 0.3)) == room or big.zone_at(*_beside(w, -0.3)) == room
                   for w in windows), room
    # The named small house is the old hand-drawn one.
    a, b = small_place(), small
    assert [(w.id, w.a, w.b, w.kind) for w in a.walls] == [(w.id, w.a, w.b, w.kind) for w in b.walls]
    assert a.things == b.things and a.waypoints == b.waypoints and a.edges == b.edges


def _beside(wall, d):
    (ax, ay), (bx, by) = wall.a, wall.b
    mx, my = (ax + bx) / 2, (ay + by) / 2
    length = ((bx - ax) ** 2 + (by - ay) ** 2) ** 0.5
    return mx - d * (by - ay) / length, my + d * (bx - ax) / length


def _reached(world, start, goal):
    """Whether a body walking from ``start`` reaches ``goal`` (the being's own planner)."""
    from world.skills import Goal

    plan = world.skills.floor_plan(world.agent("Ada"))
    route, met = plan.plan(start, Goal("point", goal[0], goal[1], stand_off=0.2), closed=set())
    return route is not None and met


def test_every_room_is_reached_on_foot_and_every_door_opens():
    world = World(people=False)
    world.join("Ada")
    start = world.place.spawn["being"][:2]
    for room, names in world.place.zone_waypoints.items():
        assert names, room
        for name in names:                           # every room's every waypoint, from its bed
            assert _reached(world, start, world.place.waypoints[name]), (room, name)
    for furn in world.place.furniture:               # and every piece of furniture's place to stand
        if furn.approach:
            assert _reached(world, start, furn.approach), furn.id
    assert {room for room in world.place.zone_waypoints} == {z.name for z in world.place.zones}
    # Every door opens for a body beside it, on the side it does not swing to.
    world = World(people=False)
    world.join("Ada")
    data = read_house()
    for door in world.doors.values():
        (ax, ay), (bx, by) = door.a, door.b
        mx, my = (ax + bx) / 2, (ay + by) / 2
        tx, ty = data["doors"][door.id]["opens_to"]
        dx, dy = mx - tx, my - ty
        n = (dx * dx + dy * dy) ** 0.5
        x, y = mx + 0.6 * dx / n, my + 0.6 * dy / n
        world.place_agent("Ada", x, y)
        world.agent("Ada").heading = __import__("math").atan2(my - y, mx - x)
        obs = world.act("Ada", Action(verb="open", target=door.id))
        for _ in range(20):
            if door.open:
                break
            obs = world.act("Ada", Action())
        assert door.open, (door.id, obs.events)


def test_containers_hold_and_reveal_what_is_in_them_and_the_exploring_is_logged():
    world = World(people=False)
    world.join("Ada")
    opened = {}
    for furn in world.place.furniture:
        if not furn.opens:
            continue
        inside = sorted(t.id for t in world.things.values() if t.on == furn.id)
        assert inside, furn.id                                      # each holds something
        assert all(world.shut_away(world.things[t]) for t in inside)
        world.place_agent("Ada", *furn.approach)
        world.agent("Ada").heading = __import__("math").atan2(furn.center[1] - furn.approach[1],
                                                              furn.center[0] - furn.approach[0])
        obs = world.act("Ada", Action(verb="open", target=furn.id))
        for _ in range(20):
            if furn.open:
                break
            obs = world.act("Ada", Action())
        assert furn.open, (furn.id, obs.events)
        assert not any(world.shut_away(world.things[t]) for t in inside)
        opened[furn.id] = inside
    assert {"toy_chest", "dresser", "wardrobe", "sideboard", "mailbox", "tool_cupboard"} <= set(opened)
    found = [e for e in household_life.summary(world)["events"] if e["kind"] == "found"]
    assert {e["container"] for e in found} == set(opened)
    chest = next(e for e in found if e["container"] == "toy_chest")
    assert chest["things"] == ["blocks", "doll", "toy car"] and chest["room"] == "playroom" and chest["first"]
    explored = {e["room"] for e in household_life.summary(world)["events"] if e["kind"] == "explored"}
    assert {"playroom", "garden", "workshop", "Nora's room"} <= explored
    # The cookie jar in the pantry: a lid, and cookies to find.
    jar = world.things["cookie_jar"]
    assert jar.lid and not jar.open and world.shut_away(world.things["cookies"])


def test_the_piano_and_the_drum_sound_through_the_house():
    world = World(people=False)
    world.join("Ada")
    world.join("Bo")
    world.place_agent("Ada", 8.15, 16.45, 1.5708)
    world.place_agent("Bo", 6.2, 13.5, 0.0)                     # in the back hall, behind a wall
    assert world.act("Ada", Action(verb="play", target="piano")).events == ["you played C4 on the piano"]
    assert world.act("Ada", Action(verb="play", target="piano:G4")).events == ["you played G4 on the piano"]
    obs = world.act("Ada", Action(verb="touch", target="piano"))
    assert obs.events == ["you played D4 on the piano"] and "piano" in [s.kind for s in obs.sounds]
    heard = [s for s in world.observe("Bo").sounds if s.kind == "piano"]
    assert heard and 0 < heard[0].loudness < 0.6
    world.place_agent("Ada", 8.15, 14.0, 1.5708)                # too far
    assert world.act("Ada", Action(verb="play", target="piano")).events == ["it is too far to reach"]
    world.place_agent("Ada", 4.65, 10.35, 1.5708)
    obs = world.act("Ada", Action(verb="play", target="drum"))
    assert obs.events == ["you beat the drum: boom"]
    snap = world.snapshot()["pastimes"]
    assert [p["note"] for p in snap["played"]] == ["C4", "G4", "D4", ""]


#: The toys, the drawing and the garden, played alike in both worlds: [who, verb, target, standing
#: at this furniture's place first ("" where it stands)].
TOYS = [
    ["Ada", "open", "toy_chest", "toy_chest"], ["Ada", "play", "blocks", ""], ["Ada", "play", "blocks", ""],
    ["Ada", "play", "puzzle", "toy_shelf"], ["Ada", "play", "cards", ""],
    ["Ada", "touch", "paper", "play_table"], ["Ada", "grab", "crayons", ""], ["Ada", "touch", "paper", ""],
    ["Ada", "play", "paper", ""], ["Ada", "drop", None, ""],
    ["Ada", "grab", "watering_can", "rain_barrel"], ["Ada", "touch", "vegetable_patch", "vegetable_patch"],
    ["Ada", "touch", "rain_barrel", "rain_barrel"], ["Ada", "touch", "vegetable_patch", "vegetable_patch"],
    ["Ada", "play", "swing", "swing"], ["Ada", "play", "sandbox", "sandbox"],
]


def _stand_at(world, who, fid):
    import math

    furn = world.furniture[fid]
    x, y = furn.approach
    world.place_agent(who, x, y, math.atan2(furn.center[1] - y, furn.center[0] - x))


def _act(world, who, action, tries=20):
    for _ in range(tries):
        obs = world.act(who, action)
        if obs.events:
            return obs.events
    return []


def _toys():
    world = World(people=False, date="2027-01-21", start="11:00")
    world.join("Ada")
    world.join("Bo")
    world.move_thing("watering_can", "floor", (11.3, 19.1))
    events = []
    for who, verb, target, at in TOYS:
        if at:
            _stand_at(world, who, at)
        events.append(_act(world, who, Action(verb=verb, target=target)))
    seen = {fid: world.pastimes.furniture_state(world.furniture[fid]) for fid in ("vegetable_patch", "sandbox", "swing")}
    seen["watering_can"] = world.pastimes.thing_state(world.things["watering_can"])
    world.set_time(9.5, 2)
    world.step()
    return {"events": events, "seen": seen, "counts": world.snapshot()["pastimes"]["counts"],
            "letter": world.things["letter"].on}


def test_toys_drawing_and_the_garden_with_the_beings_own_verbs():
    out = _toys()
    events = out["events"]
    assert events[0] == ["you opened the toy chest"]
    assert events[1:3] == [["you put a block on the tower: 1 high"], ["you put a block on the tower: 2 high"]]
    assert events[3] == ["you fitted a piece of the puzzle: 1 of 24"] and events[4][0].startswith("you laid out a card")
    assert events[5] == ["you touched the paper"] and events[7:9] == [["you drew on the paper: 1 mark"],
                                                                       ["you drew on the paper: 2 marks"]]
    assert events[11] == ["the watering can is empty"]
    assert events[12] == ["you filled the watering can at the rain barrel"]
    assert events[13] == ["you watered the vegetable patch"]
    assert events[14] == ["you swung on the swing"] and events[15] == ["you made a snowball in the snow"]
    assert out["counts"] == {"blocks": 2, "puzzle": 1, "cards": 1, "paper": 2}
    assert out["seen"]["vegetable_patch"]["season"] == "under snow" and out["seen"]["vegetable_patch"]["watered"]
    assert out["letter"] == "mailbox"                                # the post came back next morning
    # Tower and puzzle, played on: the tower topples, the puzzle is done and taken apart.
    world = World(people=False)
    world.join("Ada")
    _stand_at(world, "Ada", "toy_chest")
    _act(world, "Ada", Action(verb="open", target="toy_chest"))
    said = [_act(world, "Ada", Action(verb="play", target="blocks"))[0] for _ in range(8)]
    assert said[-1] == "the tower of blocks fell down"
    _stand_at(world, "Ada", "toy_shelf")
    said = [_act(world, "Ada", Action(verb="play", target="puzzle"))[0] for _ in range(25)]
    assert said[23].startswith("you fitted the last piece") and said[24] == "you took the puzzle apart"
    # The seasons: the beds in flower in July without snow; the bird feeder filled, then empty.
    from world.pastimes import season_of
    assert [season_of("flower bed", m, False) for m in (1, 4, 6, 10)] == ["bare", "growing", "in flower", "growing"]
    assert [season_of("vegetable patch", m, False) for m in (5, 8, 11)] == ["growing", "ripe", "bare"]
    world.move_thing("bird_seed", "floor", (13.4, -2.6))
    _stand_at(world, "Ada", "bird_feeder")
    _act(world, "Ada", Action(verb="grab", target="bird_seed"))
    assert _act(world, "Ada", Action(verb="touch", target="bird_feeder")) == ["you filled the bird feeder with seed"]
    assert world.pastimes.furniture_state(world.furniture["bird_feeder"])["birds"] == 2
    world.set_time(12.0, world.day + 5)
    assert world.pastimes.furniture_state(world.furniture["bird_feeder"]) == {"seed": 0.0, "birds": 0}


def test_the_librarys_bookcases_hold_the_owners_books_past_the_study_shelfs(tmp_path):
    from world.activities import SHELF_BOOKS
    from world.library import Library

    (tmp_path / "books").mkdir()
    for k in range(30):
        (tmp_path / "books" / f"Book {k:02d}.txt").write_text(f"Book {k}\n\nPage one of book {k}.")
    library = Library(tmp_path)
    world = World(people=False, library=library)
    on = {}
    for item in library.of_kind("book"):
        on.setdefault(world.things[item.id].on, []).append(item.id)
    assert len(on["shelf"]) == SHELF_BOOKS and len(on["bookcase"]) == 12 and len(on["bookcase_2"]) == 4
    world.join("Ada")
    _stand_at(world, "Ada", "bookcase")
    book = on["bookcase"][0]
    said = _act(world, "Ada", Action(verb="read", target=book))
    assert said[0] in (f"you took {world.things[book].title}",) or said[0].startswith("you opened")


def test_a_look_leaves_out_only_what_the_walls_hide(monkeypatch):
    """The early cull of what a wall of the eye's own room hides changes nothing that is seen:
    beings and people anywhere in the house and garden, near the hall mirror too."""
    import math
    import random

    import world.world as W

    rng = random.Random(7)
    world = World(seed=0, start="16:40")
    world.join("Ada")
    world.run(60)
    me = world.agent("Ada")

    def seen(observer, fov):
        return [(s.id, s.bearing, s.elevation, s.distance, s.reflection,
                 sorted((k, str(v)) for k, v in s.state.items() if k != "expression"))
                for s in world.perceive(observer, fov=fov)]

    compared = culled = 0
    for k in range(260):
        x, y = (rng.uniform(0, 12), rng.uniform(0, 18)) if k % 2 else (rng.uniform(-5, 21), rng.uniform(-8, 25))
        if world._body_blocked(x, y, 0.25, me.id) is not None:
            continue
        world.place_agent("Ada", x, y, rng.uniform(-math.pi, math.pi))
        me.gaze_pitch = rng.uniform(-0.6, 0.6)
        observers = [me] + [p.agent for p in world.people.values() if p.agent.present]
        for observer in observers[:2]:
            for fov in (W.FIELD_OF_VIEW, 2 * math.pi):
                room = world._sight_room(*observer.eye_point[:2])
                culled += room is not None and len(world._targets(observer, room, observer.eye_point)) < \
                    len(world._targets(observer))
                with_cull = seen(observer, fov)
                with monkeypatch.context() as m:
                    m.setattr(W, "_walled_off", lambda *args: False)
                    m.setattr(W, "_mirror_walled_off", lambda *args: False)
                    assert seen(observer, fov) == with_cull, (observer.name, x, y)
                compared += 1
    assert compared > 300 and culled > 100


def test_the_household_uses_the_new_rooms():
    world = World(seed=1, start="10:00")                    # Marit waters the vegetable patch
    world.join("Ada")
    world.run(60 * 60)
    assert ("touch", "vegetable_patch", "you watered the vegetable patch") in [e[2:] for e in world.log]
    world = World(seed=1, start="13:10")
    world.join("Ada")
    world.run(25 * 60)
    put = [entry for entry in world.log if entry[2] in ("open", "put") and entry[3] in ("mailbox", "dining_table")]
    assert [(e[2], e[3]) for e in put] == [("open", "mailbox"), ("put", "dining_table")]
    assert world.things["letter"].on == "dining_table"
    world = World(seed=1, start="16:20")
    world.join("Ada")
    rooms = set()
    for _ in range(600):
        world.step()
        tobias = world.person("Tobias").agent
        rooms.add(world.place.zone_at(tobias.x, tobias.y))
    assert rooms == {"playroom"}
    assert [e[4] for e in world.log if e[2] == "play" and e[3] == "drum"][:1] == ["you beat the drum: boom"]
    plans = json.loads((ROOT / "world" / "household.json").read_text())["plans"]
    assert plans["nora_late"]["steps"][3] == ["sit", "armchair"]


def test_the_old_house_still_works_by_its_name():
    from world.scenarios import SCENARIOS
    from test_houses import _in

    place = load_place("small")
    result = _in(SCENARIOS["false_belief"](), place)
    assert result.truth["ball"] == "in the box" and result.answers["Tobias looked first"] == "basket"
    # The household lives an afternoon there: no post to fetch, no drum, and nothing said of them.
    world = World(seed=1, start="13:10", place=load_place("small"))
    world.join("Ada")
    world.run(30 * 60)
    assert not [e for e in world.log if e[3] in ("mailbox", "drum", "dining_table")]
    assert all("post" not in line for _, _, line in world.transcript)
    assert place_from_house(read_house("small")).name == "small"


def _godot_checks(*args, timeout=600, render=False):
    command = [GODOT, "--path", str(PROJECT), "--script", str(ROOT / "tests" / "godot_house_checks.gd"), "--",
               *args]
    if render:
        command = ["xvfb-run", "-a", "-s", "-screen 0 1280x720x24", *command]
    else:
        command.insert(1, "--headless")
    done = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    said = done.stdout + done.stderr
    assert "SCRIPT ERROR" not in said, said[-4000:]
    line = next((x for x in done.stdout.splitlines() if x.startswith("CHECKS ")), None)
    assert line is not None, said[-4000:]
    return json.loads(line[len("CHECKS "):])


@needs_godot
def test_godot_loads_the_same_large_house_and_the_old_one_by_name():
    for home, place in (("", default_place()), ("small", load_place("small"))):
        out = _godot_checks("plan", home)
        assert out["name"] == place.name
        assert set(out["rooms"]) == {z.name for z in place.zones}
        assert sorted(out["doors"]) == sorted(d.id for d in place.doors)
        assert sorted(out["furniture"]) == sorted(f.id for f in place.furniture)
        assert sorted(out["things"]) == sorted(t.id for t in place.things)
        assert sorted(out["lights"]) == sorted(light.id for light in place.lights)
        assert out["zone_of"] == {k: place.zone_at(*v) for k, v in place.waypoints.items()}


@needs_godot
def test_godot_opens_every_door_and_finds_what_the_containers_hold():
    out = _godot_checks("doors")
    assert len(out) == len(default_place().doors)
    assert all(events == ["you opened the door"] and is_open for events, is_open in out.values()), out
    out = _godot_checks("things")
    assert out["blocks_hidden"] and out["blocks_shown"] and out["grab_blocks"] == ["you picked up the blocks"]
    assert out["play_piano"] == ["you played C4 on the piano"] and out["play_note"] == ["you played G4 on the piano"]
    assert out["touch_piano"] == ["you played D4 on the piano"] and "piano" in out["bo_heard"]
    assert out["drum"] == ["you beat the drum: boom"]
    assert ["found", "playroom", "toy_chest", ["blocks", "doll", "toy car"]] in out["events"]
    assert ["explored", "library", "", []] in out["events"]
    assert out["snapshot"]["visited"]["Ada"]["containers"] == ["toy_chest"]


@needs_godot
def test_godot_plays_the_toys_and_the_garden_as_the_reference_world():
    import os

    os.environ["HBP_TOYS"] = json.dumps(TOYS)
    try:
        out = _godot_checks("toys")
    finally:
        os.environ.pop("HBP_TOYS", None)
    ours = _toys()
    assert out["events"] == ours["events"]
    assert out["counts"] == ours["counts"] and out["letter"] == ours["letter"]
    assert out["seen"] == ours["seen"]


@needs_godot
def test_godot_the_household_uses_the_new_rooms():
    out = _godot_checks("household")
    assert ["open", "mailbox", "you opened the mailbox"] in out["verbs"]
    assert ["put", "dining_table", "you put the letter on the table"] in out["verbs"]
    assert "playroom" in out["rooms"]["Tobias"]
    assert ["play", "drum", "you beat the drum: boom"] in out["verbs"]
    assert ["touch", "rain_barrel", "you filled the watering can at the rain barrel"] in out["verbs"]
    assert ["touch", "vegetable_patch", "you watered the vegetable patch"] in out["verbs"]


renders = pytest.mark.skipif(GODOT is None or shutil.which("xvfb-run") is None,
                             reason="needs Godot and xvfb-run to draw")


@renders
def test_godot_measures_what_drawing_each_house_costs(capsys):
    costs = {home or "designed": _godot_checks("cost", home, render=True) for home in ("", "small")}
    with capsys.disabled():
        print("\nhouse cost:", json.dumps(costs))
    assert costs["designed"]["rooms"] > costs["small"]["rooms"] and "new" in costs["designed"]
    for cost in costs.values():
        assert cost["common"]["frame_ms_median"] > 0 and cost["static_mb"] > 0
