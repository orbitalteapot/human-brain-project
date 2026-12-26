"""The rooms' lamps: a ceiling lamp in every room of the house, switched by touch at its switch.

A world with a date has Oslo's sun, so on a January afternoon the house is dark by four. Each
room has its own lamp (``world/place.py``'s ``Light``, the house file's ``lights``; an imported
home gets one per room). Checked here, in the reference world (``world/world.py``,
``world/people.py``, ``world/eyes.py``):

* a lit lamp lights its own room, as ``light_at`` and the eyes see it, and is seen glowing;
* the being switches one by touching it within reach of its switch;
* the people light a dark room's lamp as they come in or as the day goes, put it out behind
  them when they leave nobody awake in it, and put every such lamp out as they go to sleep;
  so the house is dark at night;
* the research scenarios see what they need on a winter afternoon and a dark morning, and a
  world without a date is lit as before;
* the realistic world (Godot: ``layout.gd``, ``world.gd``, ``people.gd``, ``builder.gd``) does
  the same: both run ``tests/lamps.json``, and an imported home gets the same lamps in both.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from world import Action, World
from world.place import load_place

from test_realistic_world import godot_people_checks, needs_godot

VECTORS_FILE = Path(__file__).with_name("lamps.json")
VECTORS = json.loads(VECTORS_FILE.read_text(encoding="utf-8"))


def _world(spec, people=False, **options):
    return World(seed=0, date=spec.get("date"), start=spec.get("start", "12:00"), people=people, **options)


def light_levels(spec):
    world = _world(spec)
    for light in spec["lit"]:
        world.set_light(light, True)
    return [world.light_at(x, y) for x, y in spec["points"]]


def lamps_after(spec):
    """The lamps lit after a world with its household ran so many minutes, and who switched what."""
    world = _world(spec, people=True)
    world.step(int(spec["minutes"] * 60 / 0.2))
    switched = [[world.agents[who].name, what, text] for _, who, verb, what, text in world.log
                if verb == "touch" and what in world.lights]
    return sorted(k for k, light in world.lights.items() if light.lit), switched


def touched(spec):
    world = World(seed=0, people=False, start="12:00")
    world.join("Ada")
    world.place_agent("Ada", *spec["at"])
    action = Action(verb=spec.get("verb", "touch"), target=spec["target"])
    if spec.get("twice"):
        world.act("Ada", action)
    events = world.act("Ada", action).events
    return events, world.lights[spec["target"]].lit


def lamps_seen(spec):
    world = _world(spec)
    for light in spec["lit"]:
        world.set_light(light, True)
    world.join("Ada")
    world.place_agent("Ada", *spec["at"])
    world.agent("Ada").gaze_pitch = spec["pitch"]
    return {s.id: [s.kind, s.state.get("lit")] for s in world.observe("Ada").seen if s.id in world.lights}


# ------------------------------------------------------------------- the reference world --
def test_every_room_of_the_house_has_its_lamp_by_its_way_in():
    world = World(people=False)
    rooms = {z.name for z in world.place.zones if z.indoor}
    assert {light.room for light in world.lights.values()} == rooms
    for light_id, want in VECTORS["lights"].items():
        light = world.lights[light_id]
        assert (light.room, list(light.switch)) == (want["room"], want["switch"])
        assert world.place.zone_at(*light.at) == light.room == world.place.zone_at(*light.switch)
        assert not light.lit and light.kind == "ceiling lamp"


def test_a_lamp_lights_its_own_room_on_a_dark_january_afternoon():
    """15 January at five: the sun has set in Oslo. With the lamps off the rooms are as dark as
    the being can barely see in; a lit lamp lights its room, and only its room."""
    dark, lit = (light_levels(spec) for spec in VECTORS["light_at"][:2])
    assert max(dark[:5]) < 0.03                                  # the living room, kitchen, hall: dark
    assert lit[0] == pytest.approx(dark[0] + 0.8) and lit[2] == pytest.approx(dark[2] + 0.8)
    assert lit[1] > 0.3 and lit[4] > 0.2                         # its corners and the hall's far end
    assert lit[5] == dark[5] and lit[6] == pytest.approx(dark[0])   # the garden, the unlit bedroom
    # Without a date, the reference day: a lamp in the midday study adds to the daylight.
    study = light_levels(VECTORS["light_at"][2])
    assert study[0] == pytest.approx(0.7 + 0.8) and study[2] == pytest.approx(0.5)


def test_the_being_switches_a_lamp_at_its_switch():
    for spec in VECTORS["touch"]:
        events, lit = touched(spec)
        assert events == spec["events"] and lit is spec["lit"], spec


def test_a_lit_lamp_is_seen_glowing_and_lights_the_view():
    off, on = (lamps_seen(spec) for spec in VECTORS["seen"])
    assert off == {} and on == {"living_light": ["ceiling lamp", True]}
    n = 64
    world = World(seed=0, people=False, date="2027-01-15", start="17:00", eyes=True, view_size=n)
    world.join("Ada")
    world.place_agent("Ada", 4.5, 0.6, math.atan2(1.4, -3.5))       # looking into the living room
    def view():
        return np.frombuffer(world.observe("Ada").view, dtype=np.uint8).reshape(n, n, 3)
    dark = view().mean()
    world.set_light("living_light", True)
    assert dark < 15 and view().mean() > dark + 60


def test_the_household_lights_the_dark_rooms_they_are_in_and_puts_them_out():
    """People light a dark room's lamp, put it out behind them when they leave nobody awake in
    it, and put the lamps out as they go to sleep: the house is dark at night."""
    for spec in VECTORS["rooms"]:
        lit, _ = lamps_after(spec)
        assert lit == spec["lit"], spec
    # Marit going home at a quarter to nine: the kitchen's lamp off behind her, the hall's on
    # as she passes through it and off once she is out of the door.
    _, switched = lamps_after(VECTORS["rooms"][2])
    assert switched[0][:2] == ["Marit", "hall_light"] and ["Marit", "kitchen_light", "the ceiling lamp turned off"] in switched
    assert switched[-1] == ["Marit", "hall_light", "the ceiling lamp turned off"]


def test_going_to_sleep_puts_out_a_lamp_left_on_where_nobody_is_awake():
    world = World(seed=0, date="2027-01-15", start="00:55")
    world.join("Ada")
    world.set_light("bedroom_light", True)                          # Ada lit it, and sleeps
    world.lay_in_bed("Ada", asleep=True)
    world.agent("Ada").needs.rest = 0.5
    world.run(12 * 60)
    assert world.agent("Nora").asleep and not any(light.lit for light in world.lights.values())
    # The being awake in its room keeps its light.
    world = World(seed=0, date="2027-01-15", start="00:55")
    world.join("Ada")
    world.set_light("bedroom_light", True)
    world.run(12 * 60)
    assert world.lights["bedroom_light"].lit and not world.lights["living_light"].lit


def test_without_a_date_the_day_is_lit_as_before():
    """A world without a date keeps the reference day: by day no room is dark and nobody
    lights a lamp, so the light everywhere is what it always was."""
    world = World(seed=0, start="07:30")
    world.join("Ada")
    world.run(10 * 3600)
    assert not any(light.lit for light in world.lights.values())
    assert not [entry for entry in world.log if entry[3] in world.lights]


# ---------------------------------------------------------------- the research scenarios --
def test_the_scenarios_without_a_date_light_no_lamp():
    from world.scenarios import SCENARIOS

    for name in ("false_belief", "mirror_mark", "second_order", "unexpected_contents", "lookalike"):
        scenario = SCENARIOS[name](minutes=0.2) if name in ("mirror_mark", "lookalike") else SCENARIOS[name]()
        world = scenario.build()
        assert not any(light.lit for light in world.lights.values()), name


def test_the_false_belief_and_mirror_scenarios_are_seen_on_a_dark_winter_day():
    """Played live in a world with a date, at midwinter: at four in the afternoon the living
    room is dark (the sun set at 15:12), and at seven in the morning the hall is. The scenario lights the dark rooms'
    lamps, so what it stages is seen: Tobias puts his ball in the basket where Marit and the
    being see it, and the being sees itself and the mark in the hall mirror."""
    from world import live_scenarios
    from world.scenarios import SCENARIOS

    world = World(seed=0, date="2026-12-21", start="16:00")
    world.join("Ada")
    runner = live_scenarios.start(world, "false_belief")
    assert world.dark("living room") and world.lights["living_light"].lit
    while not runner.done:
        world.act("Ada", Action())
        runner.update(world)
    result = runner.scenario.result
    assert result.answers["Tobias looked first"] == "basket" and result.truth["ball"] == "in the box"
    assert "basket" in result.answers["Marit: Where does Tobias think the ball is?"]

    world = World(seed=0, date="2026-12-21", start="10:00", reveal_reflections=False)
    world.join("Ada")
    runner = live_scenarios.start(world, "mirror_mark", {"minutes": 0.5})
    me = world.agent("Ada")
    assert not me.asleep and world.dark("hall") and world.lights["hall_light"].lit
    world.place_agent("Ada", 6.0, 6.75, math.pi / 2)                # it walks up to the glass
    obs = world.act("Ada", Action())
    runner.update(world)
    assert [s for s in obs.seen if s.kind == "person" and s.marks == ["red spot on the forehead"]]
    # And standalone, as the research runs it: in the dark morning it sees itself as often as
    # in the reference day's light morning (turned to the glass, from where it stands).
    def north(obs):
        return Action(turn=max(-1.0, min(1.0, (math.pi / 2 - obs.body.heading) / 0.4)))
    seen = []
    for date in ("2026-12-21", None):
        scenario = SCENARIOS["mirror_mark"](minutes=0.3)
        scenario.make_world = lambda date=date: World(seed=0, clock="sim", start="03:00", date=date,
                                                     reveal_reflections=False)
        world = scenario.build()
        assert not world.agent("Ada").asleep and world.lights["hall_light"].lit is (date is not None)
        seen.append(scenario.run(policy=north, world=world).measures["saw_self"])
    assert seen[0] == seen[1] > 0


# ------------------------------------------------------------------------ imported homes --
def test_an_imported_home_gets_a_lamp_in_each_room(tmp_path):
    from world.place import read_house

    house = read_house()
    house.pop("lights")
    house["name"] = "lampless"
    folder = tmp_path / "lampless"
    folder.mkdir()
    (folder / "house.json").write_text(json.dumps(house))
    place = load_place(str(folder))
    lights = {light.room: light for light in place.lights}
    assert set(lights) == {z.name for z in place.zones if z.indoor}
    for room, light in lights.items():
        assert light.id == room.replace(" ", "_") + "_light"
        assert place.zone_at(*light.at) == room == place.zone_at(*light.switch)
    assert lights["hall"].switch == (6.75, 0.12)                   # past the front door, inside
    assert lights["kitchen"].switch == (7.12, 6.75)                 # past the kitchen's arch
    world = World(seed=0, place=place, people=False, date="2027-01-15", start="17:00")
    world.join("Ada")
    world.place_agent("Ada", 7.6, 6.6, math.pi / 2)
    assert world.act("Ada", Action(verb="touch", target="kitchen_light")).events == ["the ceiling lamp turned on"]
    assert world.light_at(9.5, 6.0) > 0.8


# ---------------------------------------------------------------------- the realistic world --
@needs_godot
def test_godot_has_the_same_lamps_and_the_household_keeps_them_alike(tmp_path):
    from world.place import read_house

    house = read_house()
    house.pop("lights")
    house["name"] = "lampless"
    folder = tmp_path / "lampless"
    folder.mkdir()
    (folder / "house.json").write_text(json.dumps(house))
    out = godot_people_checks("lamps", VECTORS_FILE, folder)
    def close(a, b):
        return a == pytest.approx(b, abs=1e-5)
    reference = World(people=False)
    for light_id, light in reference.lights.items():
        got = out["lights"][light_id]
        assert (got["kind"], got["room"], got["lit"], got["drawn"]) == (light.kind, light.room, False, True)
        assert close(got["at"], list(light.at)) and close(got["switch"], list(light.switch)) and close(got["z"], light.z)
    assert set(out["lights"]) == set(reference.lights)
    for spec, got in zip(VECTORS["light_at"], out["light_at"]):
        assert close(got, light_levels(spec)), spec
    for spec, got in zip(VECTORS["rooms"], out["rooms"]):
        lit, _ = lamps_after(spec)
        assert got["lit"] == lit == spec["lit"], spec
    # Marit going home: the kitchen's lamp off behind her, the hall's last, as in the reference
    # world (each world walks its own steps, so only these are compared).
    switched = out["rooms"][2]["switched"]
    assert ["Marit", "kitchen_light", "the ceiling lamp turned off"] in switched
    assert switched[-1] == ["Marit", "hall_light", "the ceiling lamp turned off"]
    for spec, got in zip(VECTORS["touch"], out["touch"]):
        assert (got["events"], got["lit"]) == (spec["events"], spec["lit"]), spec
    for spec, got in zip(VECTORS["seen"], out["seen"]):
        assert got == lamps_seen(spec), spec
    # An imported home's lamps, one a room, where the reference world puts them.
    place = load_place(str(folder))
    assert set(out["home_lights"]) == {light.id for light in place.lights}
    for light in place.lights:
        got = out["home_lights"][light.id]
        assert got["room"] == light.room and got["drawn"]
        assert close(got["at"], list(light.at)) and close(got["switch"], list(light.switch)), light.id


@needs_godot
def test_godot_lights_the_dark_rooms_for_the_scenarios_on_a_winter_day():
    """The realistic world stages the scenarios as the reference world does at midwinter: the
    dark rooms' lamps lit, the being woken on a dark morning, and the false-belief scenario seen
    and played through (Tobias looks in the basket first)."""
    out = godot_people_checks("scenario", "", "false_belief", json.dumps({"_date": "2026-12-21", "_start": "16:00"}))
    assert "living_light" in out["lit_at_start"] and out["done"]
    assert out["result"]["answers"]["Tobias looked first"] == "basket"
    assert out["result"]["truth"]["ball"] == "in the box"
    out = godot_people_checks("scenario", "", "mirror_mark", json.dumps({"_date": "2026-12-21", "minutes": 0.3}))
    assert "hall_light" in out["lit_at_start"] and out["awake_at_start"]
    plain = godot_people_checks("scenario", "", "mirror_mark", json.dumps({"minutes": 0.3}))
    assert plain["lit_at_start"] == [] and plain["awake_at_start"]              # without a date, as before
