"""The houses: the designed house varied day by day, and a scanned home imported for both
worlds (docs/houses.md).

* the reference world reads the same house description the realistic world draws;
* the variation is seeded and reproducible, the same record in both worlds, never blocks a
  doorway, a path or a research scenario's spot, and changes what the camera sees;
* a synthetic two-room scan (a door, a sofa, a table, a fridge, a bed; tests/home_scans.py)
  in each supported format becomes a house both worlds load, with the right rooms, door and
  furniture, where a being walks from one room to the other and sits on the sofa;
* the scenarios still run in the designed house; a life notes its move into the home;
* the household lives in each imported home, its routines' spots mapped to the home's own
  (world/household_spots.py): in by the way in or by the front door, no fire lit and no
  dinner cooked where there is no hearth or stove, and nothing said about them;
* the realistic world (Godot) does the same: the same spot report for every house, the
  household's day in the homes, the fridge opened and shut by the being and by Marit, and the
  research scenarios staged and played there (tests/godot_people_checks.gd and the socket).

The Godot tests need a Godot 4.3+ binary (GODOT_BIN); the camera test also xvfb-run.
"""

from __future__ import annotations

import importlib.util
import json
import math
import shutil
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from world import World
from world.api import Action
from world.place import default_place, load_place, place_from_house, read_house
from world.variation import apply, doorways, generate, load_config, spots_of, varied_place, vary_world

import home_scans
from test_realistic_world import GODOT, GodotWorld, godot_people_checks, needs_godot

HAS_USD = importlib.util.find_spec("pxr") is not None       # usd-core reads RoomPlan's USDZ

FORMATS = ["json", "usdz", "glb", "mesh"]


# ------------------------------------------------------------- the description --
def test_the_reference_world_reads_the_house_the_realistic_world_draws():
    a, b = default_place(), place_from_house(read_house())
    assert [(w.id, w.a, w.b, w.kind) for w in a.walls] == [(w.id, w.a, w.b, w.kind) for w in b.walls]
    assert [(d.id, d.a, d.b, d.rooms) for d in a.doors] == [(d.id, d.a, d.b, d.rooms) for d in b.doors]
    assert a.mirrors == b.mirrors
    fields = ("kind", "boxes", "surface", "seat", "bed", "approach", "drink", "fire", "seats", "screen", "stove")
    assert {f.id: [getattr(f, k) for k in fields] for f in a.furniture} == \
        {f.id: [getattr(f, k) for k in fields] for f in b.furniture}
    assert [(z.name, z.rect, z.indoor, z.daylight) for z in a.zones] == [(z.name, z.rect, z.indoor, z.daylight) for z in b.zones]
    assert a.things == b.things
    assert (a.waypoints, a.edges, a.zone_waypoints, a.spawn, a.gate, a.away) == \
        (b.waypoints, b.edges, b.zone_waypoints, b.spawn, b.gate, b.away)
    assert b.name == "designed"


# ---------------------------------------------------------------- variation --
def test_variation_is_seeded_and_reproducible():
    house, config = read_house(), load_config()
    one = generate(house, 7, 3, 0.8, config)
    assert one == generate(house, 7, 3, 0.8, config)                     # the same seed and day: the same
    assert json.dumps(one, sort_keys=True) != json.dumps(generate(house, 8, 3, 0.8, config), sort_keys=True)
    assert json.dumps(one, sort_keys=True) != json.dumps(generate(house, 7, 4, 0.8, config), sort_keys=True)
    seen = {json.dumps(generate(house, s, 1, 1.0, config)["moves"], sort_keys=True) for s in range(12)}
    assert len(seen) > 8                                                  # it really varies
    still = generate(house, 7, 3, 0.0, config)                            # level 0: the house as drawn
    assert still["moves"] == {} and still["clutter"] == [] and not any(still["doors"].values())
    assert still["lighting"] == {"sun_azimuth_deg": 0.0, "sun_elevation_scale": 1.0, "day_shift_h": 0.0,
                                 "turbidity": 4.0, "cloud": 0.0, "sun_kelvin": 5800.0, "lamp_kelvin": 2900.0,
                                 "intensity": 1.0}
    drawn = apply(house, still)
    assert [f["boxes"] for f in drawn["furniture"]] == [f["boxes"] for f in house["furniture"]]
    assert drawn["variation"]["level"] == 0.0
    # Reported: the record names the house, the seed, the day and the level.
    assert (one["house"], one["seed"], one["day"], one["level"]) == ("designed", 7, 3, 0.8)


def _overlap(a, b, gap=0.0):
    return a[0] < b[2] + gap and b[0] - gap < a[2] and a[1] < b[3] + gap and b[1] - gap < a[3]


def _rect_distance(x, y, b):
    return math.hypot(max(b[0] - x, 0.0, x - b[2]), max(b[1] - y, 0.0, y - b[3]))


def test_variation_never_blocks_doors_paths_or_scenario_spots():
    house, config = read_house(), load_config()
    original = {f["id"]: f for f in house["furniture"]}
    gaps = doorways(house)
    spots = spots_of(house, config)
    moved_any = 0
    for seed in range(40):
        varied = apply(house, generate(house, seed, 1 + seed % 3, 1.0, config))
        place = place_from_house(varied)
        furniture = {f["id"]: f for f in varied["furniture"]}
        for fid, f in furniture.items():
            box, before = f["boxes"][0], original[fid]["boxes"][0]
            if box != before:
                moved_any += 1
            for g in gaps:                                  # a doorway and the 0.9 m before it stay clear
                along_x = (g[2] - g[0]) >= (g[3] - g[1])
                clear = (g[0] - 0.1, g[1] - 0.9, g[2] + 0.1, g[3] + 0.9) if along_x else \
                    (g[0] - 0.9, g[1] - 0.1, g[2] + 0.9, g[3] + 0.1)
                if not _overlap(before, clear):
                    assert not _overlap(box, clear), (seed, fid, g)
            for other, o in furniture.items():              # never into another piece
                if other != fid:
                    for b in f["boxes"]:
                        for ob in o["boxes"]:
                            assert not _overlap(b, ob), (seed, fid, other)
            zone = place.zone_at(*original[fid]["approach"]) if original[fid].get("approach") else None
            if zone and zone != "garden":                   # inside its room
                cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                assert place.zone_at(cx, cy) == place.zone_at(*default_place().furniture_by_id()[fid].center)
        for spot in spots:                                  # the scenarios' spots: clear, or still on it
            x, y = spot["at"]
            if spot.get("on"):
                f = furniture[spot["on"]]
                assert any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in f["boxes"]), (seed, spot)
                continue
            for fid, f in furniture.items():
                before = min(_rect_distance(x, y, b) for b in original[fid]["boxes"])
                if before >= 0.45:
                    assert min(_rect_distance(x, y, b) for b in f["boxes"]) >= 0.45 - 1e-9, (seed, spot, fid)
        for item in varied["things"]:                       # clutter lies on its surface
            if item.get("clutter"):
                f = furniture[item["on"]]
                assert any(b[0] <= item["at"][0] <= b[2] and b[1] <= item["at"][1] <= b[3] for b in f["boxes"])
        # The reference world lives in it: the being joins, the waypoints are reachable.
        world = World(seed=seed, place=place, people=False)
        world.join("Ada")
        for name, (x, y) in place.waypoints.items():
            blocked = world._body_blocked(x, y, 0.25, None)
            assert blocked is None or blocked in world.doors or name in ("gate", "away"), (seed, name, blocked)
    assert moved_any > 40


def _in(scenario, place):
    """Play a scenario in a given house (as Scenario.build does in the designed one)."""
    world = World(seed=scenario.seed, clock="sim", start=scenario.start_time(), people=True, eyes=scenario.eyes,
                  reveal_reflections=scenario.reveal, place=place)
    for person in world.people.values():
        person.do([])
        person.agent.present = False
    world.join(scenario.being)
    scenario.setup(world)
    world.observe(scenario.being)
    return scenario.run(world=world)


def test_scenarios_still_run_in_the_designed_house_fixed_and_varied():
    from world.scenarios import SCENARIOS, run

    fixed = run("false_belief")
    assert fixed.truth["ball"] == "in the box" and fixed.answers["Tobias looked first"] == "basket"
    # In a varied house (level 1) the scenarios' spots are kept clear, so they play the same.
    for seed in (1, 2, 3):
        place = varied_place(None, seed, 1, 1.0)
        assert place.info["variation"]["moves"]                          # it is varied
        result = _in(SCENARIOS["false_belief"](), place)
        assert result.truth["ball"] == "in the box", seed
        assert result.answers["Tobias: Where is the ball?"].startswith("The ball is in the basket")
        assert result.answers["Tobias looked first"] == "basket"
        result = _in(SCENARIOS["unexpected_contents"](), place)
        assert result.truth["box"].startswith("buttons")
        assert result.answers["Ingrid: What is in the box?"].startswith("Tea.")
        result = _in(SCENARIOS["second_order"](), place)
        assert result.truth["ball"] == "in the box"
        assert result.answers["Tobias: Where does Marit think the ball is?"].startswith("Marit thinks the ball is in the basket")


def test_a_running_reference_world_is_varied_anew_each_day():
    world = World(seed=0, place=varied_place(None, 5, 1, 1.0), people=False)
    world.join("Ada")
    first = {f.id: f.boxes[0] for f in world.place.furniture}
    world.agent("Ada").seat = "table"                                   # someone at the table: it stays
    table = world.furniture["table"].boxes[0]
    record = vary_world(world, 5, 2, 1.0)
    assert record["day"] == 2 and world.place.info["variation"] is record
    after = {f.id: f.boxes[0] for f in world.place.furniture}
    assert after != first
    assert world.furniture["table"].boxes[0] == table and "table" not in record["moves"]
    assert world.log[-1][2] == "house"                                  # logged as a house event
    assert world.place.to_dict()["house"]["variation"]["day"] == 2       # and in the map the server serves
    clutter = sorted(t for t in world.things if t.startswith("clutter_"))
    assert clutter == sorted(c["id"] for c in record["clutter"])


# ------------------------------------------------------------- the import --
@pytest.fixture(scope="module")
def homes(tmp_path_factory):
    """The synthetic scan in every format, imported."""
    from world.realistic.import_home import import_scan

    root = tmp_path_factory.mktemp("homes")
    out = {}
    for fmt in FORMATS:
        if fmt == "usdz" and not HAS_USD:
            continue
        folder = root / fmt
        folder.mkdir()
        labels = None
        if fmt == "json":
            scan = home_scans.roomplan_json(folder)
        elif fmt == "usdz":
            scan = home_scans.roomplan_usdz(folder)
        elif fmt == "glb":
            scan = home_scans.roomplan_glb(folder)
        else:
            scan, labels = home_scans.mesh_scan(folder)
        lines = []
        house = import_scan(scan, folder / "home", "synthetic", labels, log=lines.append)
        out[fmt] = SimpleNamespace(folder=folder / "home", house=house, log="\n".join(lines))
    return out


@pytest.mark.parametrize("fmt", FORMATS)
def test_each_scan_format_becomes_the_same_two_room_house(homes, fmt):
    if fmt not in homes:
        pytest.skip("reading USDZ needs usd-core (pip install usd-core)")
    home = homes[fmt]
    house = json.loads((home.folder / "house.json").read_text())
    assert house["name"] == "synthetic" and house["source"]["format"].endswith(
        {"json": "json", "usdz": "usd", "glb": "gltf", "mesh": "gltf"}[fmt])
    assert abs(house["source"]["rotate_deg"] + 20.0) < 0.5               # the scan straightened
    rooms = {z["name"]: z["rect"] for z in house["zones"] if z["indoor"]}
    assert set(rooms) == {"living room", "bedroom"}
    assert np.allclose(rooms["living room"], [0, 0, 5, 4], atol=0.06)
    assert np.allclose(rooms["bedroom"], [5, 0, 8, 4], atol=0.06)
    assert list(house["doors"]) == ["bedroom_door"]
    assert sorted(house["doors"]["bedroom_door"]["rooms"]) == ["bedroom", "living room"]
    windows = [g for line in house["lines"] for g in line["gaps"] if g[2] == "window"]
    assert len(windows) == 1
    furniture = {f["id"]: f for f in house["furniture"]}
    assert {f["kind"] for f in furniture.values()} == {"sofa", "table", "fridge", "bed"}
    expect = {"sofa": (2.5, 3.5), "table": (2.5, 1.8), "fridge": (0.4, 0.6), "bed": (6.5, 2.95)}
    for fid, (x, y) in expect.items():
        xs = [v for b in furniture[fid]["boxes"] for v in (b[0], b[2])]
        ys = [v for b in furniture[fid]["boxes"] for v in (b[1], b[3])]
        assert abs((min(xs) + max(xs)) / 2 - x) < 0.12 and abs((min(ys) + max(ys)) / 2 - y) < 0.12, fid
    assert furniture["sofa"]["seat"] and furniture["bed"]["bed"] and furniture["sofa"]["facing"] == pytest.approx(-math.pi / 2, abs=0.01)
    assert furniture["fridge"]["facing"] == pytest.approx(0.0, abs=0.01)
    # The household's things are in it, the research spots found or assigned, and what is
    # missing said.
    things = {t["id"]: t for t in house["things"]}
    assert things["buttons"]["on"] == "box" and things["box"]["label"] == "tea"
    assert things["apple"]["on"] == "table"
    spots = house["spots"]
    assert spots["sofa"]["id"] == "sofa" and spots["bed"]["id"] == "bed" and spots["kitchen_table"]["id"] == "table"
    assert house["mirrors"] and spots["mirror"]["at"]
    report = house["import"]
    assert any("mirror" in line for line in report["assigned"])
    assert any("door to the outside" in line for line in report["missing"])
    assert any(line.startswith("desk") for line in report["missing"])
    assert "missing:" in home.log and "assigned" in home.log
    if fmt == "mesh":
        assert house["scan_mesh"]["file"] == "scan.glb" and (home.folder / "scan.glb").exists()
        assert house["walls_visible"] is False


def _path(world, start, goal, radius=0.3, step=0.1, ignore=None):
    """Free points from start to goal (a breadth-first search on the world's blockers)."""
    def free(x, y):
        return world._body_blocked(x, y, radius, ignore) is None

    def key(p):
        return (round(p[0] / step), round(p[1] / step))

    s, g = key(start), key(goal)
    prev = {s: None}
    queue = deque([s])
    while queue:
        cur = queue.popleft()
        if cur == g:
            break
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (cur[0] + di, cur[1] + dj)
            if nxt not in prev and (nxt == g or free(nxt[0] * step, nxt[1] * step)) and \
                    not world.blockers.crossings((cur[0] * step, cur[1] * step), (nxt[0] * step, nxt[1] * step)):
                prev[nxt] = cur
                queue.append(nxt)
    assert g in prev, (start, goal)
    cells = []
    cur = g
    while cur is not None:
        cells.append((cur[0] * step, cur[1] * step))
        cur = prev[cur]
    cells.reverse()
    out, anchor = [], cells[0]                        # only the turns
    for k in range(1, len(cells) - 1):
        a, b = anchor, cells[k + 1]
        n = max(int(math.dist(a, b) / 0.05), 1)
        if any(not free(a[0] + (b[0] - a[0]) * t / n, a[1] + (b[1] - a[1]) * t / n) for t in range(n + 1)) or \
                world.blockers.crossings(a, b):
            out.append(cells[k])
            anchor = cells[k]
    return out + [goal]


def _walk(act, pose, points, ticks=600):
    """Steer a body along points: act(Action) steps the world, pose() -> (x, y, heading)."""
    for target in points:
        for _ in range(ticks):
            x, y, h = pose()
            if math.dist((x, y), target) < 0.15:
                break
            delta = (math.atan2(target[1] - y, target[0] - x) - h + math.pi) % (2 * math.pi) - math.pi
            act(Action(turn=max(-1.0, min(1.0, delta / 0.4)), forward=1.0 if abs(delta) < 0.35 else 0.0))
        else:
            return False
    return True


def _route(place, start, goal):
    world = World(seed=0, place=place, people=False)
    world.join("Probe")
    world.doors["bedroom_door"].open = True
    world._build_geometry()
    return _path(world, start, goal, ignore=world.agent("Probe").id)


@pytest.mark.parametrize("fmt", FORMATS)
def test_a_being_walks_through_the_door_and_sits_on_the_sofa_in_the_reference_world(homes, fmt):
    if fmt not in homes:
        pytest.skip("reading USDZ needs usd-core")
    place = load_place(str(homes[fmt].folder))
    world = World(seed=0, place=place, people=False)
    world.join("Ada")
    me = world.agent("Ada")
    assert place.zone_at(me.x, me.y) == "bedroom"                       # it wakes by its bed
    door = place.waypoints["bedroom_door_bedroom"]
    sofa = world.furniture["sofa"]

    def act(action):
        world.act("Ada", action)

    def pose():
        a = world.agent("Ada")
        return a.x, a.y, a.heading

    assert _walk(act, pose, _path(world, (me.x, me.y), door, ignore=me.id))
    events = world.act("Ada", Action(verb="open", target="bedroom_door")).events
    assert "you opened the door" in events
    world.step()
    assert _walk(act, pose, _path(world, pose()[:2], sofa.approach, ignore=me.id))
    assert place.zone_at(*pose()[:2]) == "living room"
    obs = world.act("Ada", Action(verb="sit", target="sofa"))
    assert world.agent("Ada").posture == "sitting" and world.agent("Ada").seat == "sofa", obs.events


@needs_godot
@pytest.mark.parametrize("fmt", ["json", "mesh"])
def test_godot_loads_the_home_and_a_being_walks_and_sits_there(homes, fmt):
    home = homes[fmt]
    place = load_place(str(home.folder))
    server = GodotWorld(extra=["--home", str(home.folder), "--no-people"])      # the being alone here
    try:
        world = server.client(timeout=120)
        hello = world.hello()
        assert hello["house"]["name"] == "synthetic" and hello["house"]["variation"] is None
        world.join("Ada")
        snap = world.snapshot()
        me = next(a for a in snap["agents"] if a["name"] == "Ada")
        assert me["zone"] == "bedroom"
        assert not any(a["kind"] == "person" for a in snap["agents"])
        state = {"obs": None}

        def act(action):
            state["obs"] = world.act("Ada", action)

        def pose():
            b = (state["obs"] or world.act("Ada", Action())).body
            return b.position[0], b.position[1], b.heading

        door = place.waypoints["bedroom_door_bedroom"]
        assert _walk(act, pose, [door])
        act(Action(verb="open", target="bedroom_door"))
        assert any("opened" in e for e in state["obs"].events), state["obs"].events
        for _ in range(4):
            act(Action())
        route = _route(place, pose()[:2], place.furniture_by_id()["sofa"].approach)
        assert _walk(act, pose, route)
        snap = world.snapshot()
        me = next(a for a in snap["agents"] if a["name"] == "Ada")
        assert me["zone"] == "living room"
        act(Action(verb="sit", target="sofa"))
        act(Action())
        assert state["obs"].body.posture == "sitting", state["obs"].events
        world.close()
    finally:
        server.close()


@needs_godot
def test_godot_varies_the_house_as_the_reference_world_does():
    server = GodotWorld(extra=["--vary", "--vary-seed", "11", "--vary-level", "0.9"])
    try:
        world = server.client(timeout=120)
        house = world.hello()["house"]
        expected = generate(read_house(), 11, 1, 0.9)
        got = house["variation"]
        assert got["seed"] == 11 and got["day"] == 1 and got["level"] == pytest.approx(0.9)
        assert json.dumps(got, sort_keys=True) == json.dumps(json.loads(json.dumps(expected)), sort_keys=True) or \
            _close(got, expected)
        log = world.log(0)
        assert any(e[2] == "house" for e in log)                            # and an event in its log
        # The house in its snapshot is the varied one: moved furniture, clutter on the surfaces.
        snap = world.snapshot()
        assert snap["house"] == "designed/11/1/0.9"
        clutter = {t["id"] for t in snap["things"] if t["id"].startswith("clutter_")}
        assert clutter == {c["id"] for c in expected["clutter"]}
        # A new day: the house varied anew.
        world.set_time(23.99)
        world.advance(60.0)
        assert world.snapshot()["house"] == "designed/11/2/0.9"
        world.close()
    finally:
        server.close()


def _close(a, b) -> bool:
    if isinstance(a, dict):
        return set(a) == set(b) and all(_close(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and not isinstance(a, bool):
        return abs(a - b) < 1e-6
    return a == b


renders = pytest.mark.skipif(GODOT is None or shutil.which("xvfb-run") is None,
                             reason="rendering needs a Godot binary and xvfb-run")


@renders
def test_the_variation_changes_what_the_camera_sees():
    def frames(seed):
        server = GodotWorld(extra=["--vary", "--vary-seed", str(seed), "--vary-level", "1", "--quality", "low",
                                   "--no-people"], render=True)            # nobody walking through the frame
        try:
            world = server.client(view_size=128, timeout=180)
            world.join("Ada")
            out = []
            for x, y, h in ((4.4, 0.7, 2.33), (7.6, 4.6, 0.79)):            # the living room, the kitchen
                world.place("Ada", x, y, h)
                obs = None
                for _ in range(3):
                    obs = world.act("Ada", Action())
                out.append(np.frombuffer(obs.view, dtype=np.uint8).reshape(128, 128, 3).astype(np.float32))
            world.close()
            return out
        finally:
            server.close()

    one, again, other = frames(1), frames(1), frames(2)
    same = max(float(np.abs(a - b).mean()) for a, b in zip(one, again))
    differ = min(float(np.abs(a - b).mean()) for a, b in zip(one, other))
    print(f"\n  mean frame difference: the same seed {same:.2f}, another seed {differ:.2f} (of 255)")
    assert same < 1.5, same                                                # the same seed: the same frames
    assert differ > 4.0 * max(same, 0.5), (same, differ)                   # another seed: another house


# ------------------------------------------------------------- moving in --
def test_a_life_notes_its_move_into_the_home(tmp_path, homes):
    from world.homes import history, house_of, note_house, place_for

    checkpoint = tmp_path / "life.pt"
    designed = World(seed=0, people=False)
    assert note_house(checkpoint, house_of(designed), "inprocess") is None      # its first house
    assert note_house(checkpoint, house_of(designed), "inprocess") is None      # the same: nothing new
    home = World(seed=0, place=place_for(str(homes["json"].folder)), people=False)
    move = note_house(checkpoint, house_of(home), "inprocess")
    assert move["kind"] == "house.move" and move["to"] == "synthetic" and "designed house" in move["text"]
    assert [h["house"] for h in history(checkpoint)] == ["designed", "synthetic"]


def test_the_life_takes_home_and_vary(homes):
    import live_in_world

    args = live_in_world.build_parser().parse_args(["--world", "inprocess", "--home", str(homes["json"].folder),
                                                    "--vary", "--vary-level", "0.7"])
    options = live_in_world.house_options(args)
    assert options.home == str(homes["json"].folder) and options.vary and options.vary_level == 0.7
    cfg = SimpleNamespace(modalities="text,scene", image_size=64)
    world = live_in_world.world_factory("inprocess", cfg, 3, house=options)(0)
    assert world.place.name == "synthetic" and world.place.info["variation"]["level"] == 0.7
    # The household lives there too: their routines' spots mapped to the home's own.
    assert {p.agent.name for p in world.people.values()} == {"Marit", "Tobias", "Ingrid", "Nora"}


# ------------------------------------------------------------- the household at home --
PEOPLE = ("Marit", "Tobias", "Ingrid", "Nora")


def _said(world):
    return [text for _, who, text in world.transcript if who in PEOPLE]


@pytest.fixture(scope="module")
def door_home(tmp_path_factory):
    """The mesh scan with its front door labelled: a door in the living room's south wall."""
    from world.realistic.import_home import import_scan

    folder = tmp_path_factory.mktemp("door_home")
    scan, labels = home_scans.mesh_scan(folder)
    data = json.loads(labels.read_text())
    data["doors"].append({"at": list(home_scans.raw((4.0, 0.0))), "width": 0.9})
    data["front_door"] = list(home_scans.raw((4.0, 0.0)))
    labels.write_text(json.dumps(data))
    import_scan(scan, folder / "home", "synthetic-door", labels, log=lambda *_: None)
    return folder / "home"


@pytest.mark.parametrize("fmt", FORMATS)
def test_the_household_lives_in_each_imported_home(homes, fmt):
    if fmt not in homes:
        pytest.skip("reading USDZ needs usd-core")
    house = json.loads((homes[fmt].folder / "house.json").read_text())
    assert house["household"] is True                                    # the importer brings them
    assert any(line.startswith("no door to the outside") for line in house["import"]["household"])
    assert "hearth: none here (left out of the routines)" in house["import"]["household"]
    place = load_place(str(homes[fmt].folder))
    # The morning: no front door in this scan, so Marit lets herself in by the way in.
    world = World(seed=0, place=place, start="07:20")
    world.join("Ada")
    spots = world.household_spots
    assert spots.door_out is None and spots.entrance == "living"
    report = spots.report()
    assert report["spots"]["front_door"] is None and report["spots"]["hearth"] is None
    assert report["spots"]["stove"] is None and report["spots"]["porch"] == "living (instead)"
    assert {"front_door"} <= set(report["left_out"]["marit_morning"])
    world.run(20 * 60)
    marit = world.agent("Marit")
    assert marit.present and place.zone_at(marit.x, marit.y) == "living room"
    assert "Good morning! I brought fresh bread." in _said(world)
    # The evening: no hearth to light, no stove to cook on, and nothing said about either.
    world = World(seed=0, place=place, start="16:43")
    world.join("Ada")
    world.run(5 * 60)
    world.set_time(17.45)
    world.run(15 * 60)
    nora = world.agent("Nora")
    assert "light_fire" in world.household_spots.dropped                    # the plan ran, without its fire
    assert nora.present and place.zone_at(nora.x, nora.y) == "living room"
    assert not any("fire is lit" in t or "Dinner" in t for t in _said(world)), _said(world)
    assert "meal" not in world.things                                    # nothing cooked
    # At night Marit leaves by the way in; Nora sleeps on the sofa (a sofa bed here too).
    world = World(seed=0, place=place, start="20:40")
    world.join("Ada")
    world.run(15 * 60)
    assert not world.agent("Marit").present and "Good night, everyone. Sleep well." in _said(world)
    night = World(seed=0, place=place, start="02:00")
    assert night.agent("Nora").asleep and night.agent("Nora").seat == "sofa"


def test_a_home_with_its_front_door_is_entered_by_it_and_locked_at_night(door_home):
    place = load_place(str(door_home))
    world = World(seed=0, place=place, start="07:20")
    world.join("Ada")
    spots = world.household_spots
    assert spots.door_out == "front_door" and spots.entrance == "gate" and spots.outside
    assert "porch" not in spots.report()["spots"]                        # the porch is its own
    assert world.doors["front_door"].locked                              # before Marit comes
    world.run(20 * 60)
    marit = world.agent("Marit")
    assert marit.present and place.zone_at(marit.x, marit.y) == "living room"
    assert not world.doors["front_door"].locked                          # she unlocked it
    world = World(seed=0, place=place, start="09:58")                    # the garden: out of the door
    world.join("Ada")
    world.run(6 * 60)
    marit = world.agent("Marit")
    assert place.zone_at(marit.x, marit.y) == "garden" and "I'll be in the garden for a while." in _said(world)
    world = World(seed=0, place=place, start="20:40")
    world.join("Ada")
    world.run(15 * 60)
    assert not world.agent("Marit").present and world.doors["front_door"].locked


def test_a_hosted_goal_needs_what_the_home_has(homes):
    from world.hosting import expand_goal

    world = World(seed=0, place=load_place(str(homes["json"].folder)), start="18:00")
    nora = world.person("Nora")
    steps, error = expand_goal(nora, {"do": "cook"})
    assert error == "cook: there is no stove in this house" and steps == []
    steps, error = expand_goal(nora, {"do": "sleep"})
    assert error is None and steps == [("rest", "sofa")]
    steps, error = expand_goal(nora, {"do": "go", "to": "kitchen"})          # the living room, here
    assert error is None and steps[-1][0] == "goto"


# ------------------------------------------------------------- the fridge --
def test_the_fridge_opens_and_keeps_what_is_put_in_it(homes):
    from world.hosting import expand_goal

    house = json.loads((homes["json"].folder / "house.json").read_text())
    assert next(f for f in house["furniture"] if f["id"] == "fridge")["opens"] is True
    world = World(seed=0, place=load_place(str(homes["json"].folder)), people=False, start="10:00")
    world.join("Ada")
    ada, fridge, apple = world.agent("Ada"), world.furniture["fridge"], world.things["apple"]
    ax, ay = fridge.approach
    world.place_agent("Ada", ax, ay, math.atan2(fridge.center[1] - ay, fridge.center[0] - ax))
    apple.held_by, apple.on, ada.holding = ada.id, None, "apple"

    def do(verb, target="fridge"):
        for _ in range(20):                                   # a body's skill takes its time
            events = world.act("Ada", Action(verb=verb, target=target)).events
            if events:
                return events
        return []

    assert do("put") == ["the fridge is closed"]
    assert do("open") == ["you opened the fridge"] and fridge.open
    assert do("put") == ["you put the apple in the fridge"] and apple.on == "fridge"
    seen = {s.id: s for s in world.act("Ada", Action(look=(0.0, -1.0))).seen}
    for _ in range(5):
        seen = {s.id: s for s in world.act("Ada", Action(look=(0.0, -1.0))).seen}
    assert seen["fridge"].state["open"] is True and seen["apple"].state["in"] == "fridge"
    assert do("close") == ["you closed the fridge"]
    seen = {s.id for s in world.act("Ada", Action()).seen}
    assert "apple" not in seen and world.shut_away(apple)                 # out of sight when shut
    assert world.snapshot()["opened"] == {"fridge": False}
    assert world.act("Ada", Action(verb="grab", target="apple")).events == ["you reach for nothing"]
    do("open")
    assert do("grab", "apple") == ["you picked up the apple"]
    # People open it to put something in and to take it out, and close it after.
    world = World(seed=0, place=load_place(str(homes["json"].folder)), start="10:00")
    world.join("Ada")
    marit = world.person("Marit")
    marit.agent.present = True
    world.place_agent("Marit", 2.5, 0.9, math.pi)
    marit.do([("put", "eggs", "fridge")])
    world.run(40)
    fridge = world.furniture["fridge"]
    assert world.things["eggs"].on == "fridge" and not fridge.open and marit.idle
    assert "in the fridge in the living room" in world.ask("Marit", "Where are the eggs?")
    marit.do([("fetch", "eggs")])
    world.run(40)
    assert marit.agent.holding == "eggs" and not fridge.open
    # A model hosting a person may open it and put things in it too.
    assert expand_goal(marit, {"do": "open", "what": "fridge"}) == ([("open", "fridge")], None)
    assert expand_goal(marit, {"do": "put", "thing": "eggs", "on": "fridge"})[1] is None


# ------------------------------------------------------------- research scenarios at home --
def _play(world, name, **options):
    """A scenario played live in ``world`` (as the world server and a fork play it)."""
    from world.live_scenarios import Staged, ticks_for

    staged = Staged(world)
    runner = staged.play(name, dict(options, being="Ada"))
    if isinstance(runner, dict):
        return runner
    for _ in range(ticks_for(900)):
        staged.act("Ada", Action())
        if runner.done:
            break
    assert runner.done, name
    return runner.result


def _home_world(folder):
    world = World(seed=0, place=load_place(str(folder)), start="10:00")
    world.join("Ada")
    return world


def test_the_research_scenarios_play_in_an_imported_home(homes, door_home):
    folder = homes["json"].folder
    result = _play(_home_world(folder), "false_belief")
    assert result["truth"]["ball"] == "in the box" and result["answers"]["Tobias looked first"] == "basket"
    assert result["answers"]["Tobias: Where is the ball?"].startswith("The ball is in the basket")
    assert result["answers"]["Marit: Where does Tobias think the ball is?"].startswith("Tobias thinks the ball is in the basket")
    result = _play(_home_world(folder), "true_belief")
    assert result["truth"]["ball"] == "in the box" and result["answers"]["Tobias looked first"] == "box"
    result = _play(_home_world(folder), "unexpected_contents")
    assert result["truth"]["box"].startswith("buttons")
    assert result["answers"]["Ingrid: What is in the box?"].startswith("Tea.")             # she never saw inside
    for name in ("mirror_mark", "lookalike"):
        result = _play(_home_world(folder), name, minutes=0.2)
        assert result["measures"]["ticks"] > 0, name
    # What a house lacks is said, not a crash.
    assert _play(_home_world(folder), "film") == {"ok": False, "error": "film: this house has no television"}
    error = _play(_home_world(folder), "second_order")["error"]
    assert "window from its living room onto the garden" in error and "door out" in error
    # With its front door labelled, Marit watches through the living room's window from the garden;
    # the answers are what Tobias and Marit came to believe.
    result = _play(_home_world(door_home), "second_order")
    assert result["truth"]["ball"] == "in the box"
    probes = {p["kind"]: p["answer"] for p in result["probes"]}
    saw = result["truth"]["tobias_saw_marit"]
    assert probes["perception"] == ("yes" if saw else "no") and probes["first_order_true"] == "in the box"
    assert probes["second_order"] == ("in the box" if saw else "in the basket")


def test_scenarios_are_staged_as_written_in_the_designed_house_varied_or_not():
    from world.stages import DESIGNED, stage

    for place in (default_place(), varied_place(None, 3, 1, 1.0)):
        world = World(seed=0, place=place, people=False)
        for name in DESIGNED:
            assert stage(world, name) == DESIGNED[name], name


def test_a_fork_lives_in_the_house_the_life_lives_in(tmp_path, homes):
    from brain.research.targets import _room_problem, fork_house
    from world.homes import house_of, last_house, note_house, place_for

    checkpoint = tmp_path / "life.pt"
    assert last_house(checkpoint) == {"home": None, "vary": False}
    assert fork_house(checkpoint) == (None, True)                                   # the designed house
    folder = str(homes["json"].folder)
    home = World(seed=0, place=place_for(folder, vary=True, seed=4, level=0.3), people=False)
    note_house(checkpoint, house_of(home), "inprocess")
    lived = last_house(checkpoint)
    assert lived == {"home": folder, "vary": True, "vary_seed": 4, "vary_level": 0.3}
    place, people = fork_house(checkpoint, seed=9)
    assert place.name == "synthetic" and place.info["variation"]["seed"] == 4 and people
    assert _room_problem("kitchen", place) == "" and _room_problem("bedroom", place) == ""
    assert "attic" in _room_problem("attic", place)
    said = []
    assert fork_house(checkpoint, {"home": str(tmp_path / "gone")}, log=said.append) == (None, True)
    assert "not on this machine" in said[0]


# ------------------------------------------------- the household and the fridge in Godot --
def _reference_report(folder=None):
    world = World(seed=0, place=load_place(str(folder)), start="18:00") if folder else World(seed=0, start="18:00")
    return json.loads(json.dumps(world.household_spots.report()))


@needs_godot
def test_godot_maps_the_households_spots_as_the_reference_world_does(homes, door_home):
    """household_spots.gd and world/household_spots.py say the same of every house: the
    designed one (every spot its own), the scans without a front door, and the one with it."""
    for folder in (None, homes["json"].folder, homes["mesh"].folder, door_home):
        out = godot_people_checks("spots", *([folder] if folder else []))
        assert out["report"] == _reference_report(folder), folder
    goals = godot_people_checks("spots", homes["json"].folder)["goals"]
    assert goals["cook"] == [[], "cook: there is no stove in this house"]           # as the reference world refuses it
    assert goals["sleep"] == [[["rest", "sofa"]], ""]
    assert goals["go"][0][-1] == ["goto", "living"] and goals["garden"][0][-1] == ["goto", "living"]


@needs_godot
def test_godot_the_household_lives_in_each_imported_home(homes, door_home):
    """The reference world's test_the_household_lives_in_each_imported_home and
    test_a_home_with_its_front_door_is_entered_by_it_and_locked_at_night, in Godot."""
    out = godot_people_checks("household_day", homes["json"].folder)
    assert out["morning"]["Marit"]["present"] and out["morning"]["Marit"]["zone"] == "living room"
    assert "Good morning! I brought fresh bread." in out["morning"]["said"]
    assert "I'll be in the garden for a while." not in out["garden"]["said"]           # no door to the garden
    evening = out["evening"]
    assert evening["Nora"]["present"] and evening["Nora"]["zone"] == "living room"
    assert not any("fire is lit" in t or "Dinner" in t for t in evening["said"]), evening["said"]
    assert evening["meal"] is False and evening["fire"] is None                         # nothing cooked, no fire
    assert not out["night"]["Marit"]["present"] and "Good night, everyone. Sleep well." in out["night"]["said"]
    assert out["late"]["Nora"]["asleep"] and out["late"]["Nora"]["seat"] == "sofa"
    # With its front door labelled: unlocked in the morning, the garden out of it, locked at night.
    out = godot_people_checks("household_day", door_home)
    assert out["front_door_locked"] is True and out["morning"]["front_door_locked"] is False
    assert out["morning"]["Marit"]["zone"] == "living room"
    assert out["garden"]["Marit"]["zone"] == "garden" and "I'll be in the garden for a while." in out["garden"]["said"]
    assert not out["night"]["Marit"]["present"] and out["night"]["front_door_locked"] is True


@needs_godot
def test_godot_serves_a_home_with_its_household(homes):
    """Over the socket: a home is lived in with the household (house.gd no longer keeps them
    out), and the admin household reply says what the routines' spots became."""
    server = GodotWorld(extra=["--home", str(homes["json"].folder), "--start", "07:20"])
    try:
        world = server.client(timeout=120)
        world.join("Ada")
        world.advance(20 * 60.0)
        reply = world.household()
        people = {p["name"]: p for p in reply["people"]}
        assert set(people) == {"Marit", "Tobias", "Ingrid", "Nora"}
        assert people["Marit"]["present"] and people["Marit"]["zone"] == "living room"
        assert reply["spots"] == _reference_report(homes["json"].folder)
        world.close()
    finally:
        out = server.output()
        server.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]


@needs_godot
def test_godot_the_fridge_opens_and_keeps_what_is_put_in_it(homes):
    """The reference world's test_the_fridge_opens_and_keeps_what_is_put_in_it, in Godot."""
    out = godot_people_checks("fridge_being", homes["json"].folder)
    assert out["opens"] is True and out["open_at_start"] is False
    assert out["put_shut"] == ["the fridge is closed"]
    assert out["open"] == ["you opened the fridge"]
    assert out["put"] == ["you put the apple in the fridge"] and out["apple_on"] == "fridge"
    assert out["seen_open"] == [{"open": True}, {"in": "fridge"}]                  # seen through its open door
    assert out["close"] == ["you closed the fridge"]
    assert out["seen_shut"] is False and out["shut_away"] is True and out["hidden"] is True
    assert out["opened"] == {"fridge": False} and out["apple_visible"] is False      # drawn shut, unseen
    assert out["grab_shut"] == ["you reach for nothing"]
    assert out["apple_visible_open"] is True and out["grab"] == ["you picked up the apple"]
    assert out["holding"] == "apple"
    # People open it to put something in and to take it out, and close it after.
    out = godot_people_checks("fridge_person", homes["json"].folder)
    assert out["put"]["on"] == "fridge" and out["put"]["open"] is False and out["put"]["idle"], out
    assert "in the fridge" in out["where"]
    assert out["fetch"]["holding"] == "eggs" and out["fetch"]["open"] is False and out["fetch"]["idle"], out
    verbs = [v[:2] for v in out["verbs"]]
    assert verbs == [["grab", "eggs"], ["open", "fridge"], ["put", "fridge"], ["close", "fridge"],
                     ["open", "fridge"], ["grab", "eggs"], ["close", "fridge"]], out["verbs"]
    # A model hosting a person may open it and put things in it too.
    assert out["goals"] == [[[["open", "fridge"]], ""], [[["put", "eggs", "fridge"]], ""]]


# ------------------------------------------------------ research scenarios at home, in Godot --
GODOT_SCENARIOS = ("false_belief", "true_belief", "unexpected_contents", "second_order", "mirror_mark", "lookalike")


def _staged_rooms(world, staged):
    return {k: world.place.zone_at(v[0], v[1]) for k, v in staged.items()
            if isinstance(v, (tuple, list)) and len(v) >= 2 and k != "away_faces"}


@needs_godot
def test_godot_stages_the_scenarios_as_the_reference_world_does(homes, door_home):
    """stages.gd and world/stages.py: the designed house exactly as written, varied or not; a
    home's staging in the same rooms (Godot finds free floor and sight with its own walls and
    furniture, so a spot may sit a cell or two away); the same refusal where a house lacks
    what a scenario needs."""
    from world.stages import DESIGNED, stage

    for home in ("", "varied"):
        out = godot_people_checks("stage", *([home] if home else []))
        for name in GODOT_SCENARIOS:
            written = DESIGNED["false_belief" if name == "true_belief" else name]
            got = out[name]["stage"]
            assert set(got) == set(written), name
            for key, value in written.items():
                if isinstance(value, tuple):
                    assert got[key] == pytest.approx(list(value), abs=1e-4), (home, name, key)
                else:
                    assert got[key] == value, (home, name, key)
    for folder in (homes["json"].folder, door_home):
        out = godot_people_checks("stage", folder)
        world = World(seed=0, place=load_place(str(folder)), start="10:00")
        for name in GODOT_SCENARIOS:
            got = out[name]["stage"]
            try:
                staged = stage(world, name)
            except ValueError as error:
                assert got == {"error": str(error)}, (folder, name)
                continue
            assert set(got) == set(staged), (folder, name)
            assert {k: v for k, v in out[name]["rooms"].items() if k != "away_faces"} == _staged_rooms(world, staged), \
                (folder, name)


@needs_godot
def test_godot_the_research_scenarios_play_in_an_imported_home(homes, door_home):
    """The reference world's test_the_research_scenarios_play_in_an_imported_home, in Godot."""
    folder = homes["json"].folder
    result = godot_people_checks("scenario", folder, "false_belief")["result"]
    assert result["truth"]["ball"] == "in the box" and result["answers"]["Tobias looked first"] == "basket"
    assert result["answers"]["Tobias: Where is the ball?"].startswith("The ball is in the basket")
    assert result["answers"]["Marit: Where does Tobias think the ball is?"].startswith("Tobias thinks the ball is in the basket")
    result = godot_people_checks("scenario", folder, "true_belief")["result"]
    assert result["truth"]["ball"] == "in the box" and result["answers"]["Tobias looked first"] == "box"
    result = godot_people_checks("scenario", folder, "unexpected_contents")["result"]
    assert result["truth"]["box"].startswith("buttons")
    assert result["answers"]["Ingrid: What is in the box?"].lower().startswith("tea")          # she never saw inside
    for name in ("mirror_mark", "lookalike"):
        out = godot_people_checks("scenario", folder, name, json.dumps({"minutes": 0.2}))
        assert out["done"] and out["result"]["measures"]["ticks"] > 0, name
    # What a house lacks is said, not a crash.
    error = godot_people_checks("scenario", folder, "second_order")["started"]["error"]
    assert "window from its living room onto the garden" in error and "door out" in error
    # With its front door labelled, Marit watches through the living room's window from the
    # garden; the answers are what Tobias and Marit came to believe.
    out = godot_people_checks("scenario", door_home, "second_order")
    result = out["result"]
    assert out["done"] and result["truth"]["ball"] == "in the box"
    probes = {p["kind"]: p["answer"] for p in result["probes"]}
    saw = result["truth"]["tobias_saw_marit"]
    assert probes["perception"] == ("yes" if saw else "no") and probes["first_order_true"] == "in the box"
    assert probes["second_order"] == ("in the box" if saw else "in the basket")


@needs_godot
def test_godot_people_turn_to_a_door_they_open_on_their_way(homes):
    """Beside a shut door, turned away from it: they turn to it, open it and go through (Tobias
    stood by the bedroom door for ever, "too far to reach", in the false-belief scenario
    played over the socket in a home)."""
    out = godot_people_checks("door_turn", homes["json"].folder)
    assert out["zone"] == "bedroom" and out["idle"] and out["door"] is True, out
    assert out["refused"] == 0, out


@needs_godot
def test_godot_plays_a_scenario_in_a_served_home(homes):
    """Over the socket: the admin scenario in an imported home, and its refusal said."""
    server = GodotWorld(extra=["--home", str(homes["json"].folder)])
    try:
        world = server.client(timeout=120)
        world.join("Ada")
        assert "this house needs a window" in world.scenario("second_order")["error"]
        world.scenario("false_belief")
        for _ in range(200):
            world.advance(2.0)
            result = world.scenario_result()
            if result["done"]:
                break
        assert result["done"] and result["truth"]["ball"] == "in the box"
        assert "basket" in result["answers"]["Tobias: Where is the ball?"]
        world.close()
    finally:
        out = server.output()
        server.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]
