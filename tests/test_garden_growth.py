"""The large house's garden grows when it is watered, and the Godot world draws what changes.

The flower beds and the vegetable patch followed the calendar alone: watering them said "watered"
and changed nothing. Now, in the growing months, a bed grows each day it was watered and wilts
slowly when left dry (``world/pastimes.py``: ``GROW``, ``THIRSTY_DAYS``, ``WILT``); the patch's
carrots are picked when grown, and grow again, watered over days, after the harvest. The same
rules in both worlds (``scripts/pastimes.gd``). And the Godot world now draws the state the toys
and the garden already had: the block tower's height, the crayon marks on the paper, a snowman
made of the sandbox's snow, and the beds as grown and wilted (``house_props.gd``), in the house's
built-in look.
"""

from __future__ import annotations

import json
import math
import os

import pytest

from test_large_house import _godot_checks
from test_realistic_world import needs_godot
from world import Action, World
from world import pastimes as P

#: The garden over days, played alike in both worlds (tests/godot_house_checks.gd "garden"): the
#: grown carrots picked, the patch watered four days running, then left dry.
GARDEN = {"date": "2027-07-15", "steps": [
    ["state"],
    ["place", 1.8, 19.7, math.pi / 2], ["act", "grab", "carrots"], ["act", "drop", None], ["state"],
    ["move", "watering_can", "floor", 11.3, 19.1], ["stand", "rain_barrel"], ["act", "grab", "watering_can"],
    *[step for day in (2, 3, 4, 5) for step in (
        ["stand", "rain_barrel"], ["act", "touch", "rain_barrel"],
        ["stand", "vegetable_patch"], ["act", "touch", "vegetable_patch"], ["day", day], ["state"])],
    ["day", 9], ["state"],
]}


def _reference_garden():
    world = World(people=False, date=GARDEN["date"], start="11:00")
    world.join("Ada")
    out = []
    for step in GARDEN["steps"]:
        what = step[0]
        if what == "place":
            world.place_agent("Ada", *step[1:])
        elif what == "stand":
            furn = world.furniture[step[1]]
            x, y = furn.approach
            world.place_agent("Ada", x, y, math.atan2(furn.center[1] - y, furn.center[0] - x))
        elif what == "move":
            world.move_thing(step[1], step[2], (step[3], step[4]))
        elif what == "act":
            events = []
            for _ in range(20):
                events = world.act("Ada", Action(verb=step[1], target=step[2])).events
                if events:
                    break
            out.append(events)
        elif what == "day":
            world.set_time(11.0, step[1])
            world.step()
        else:
            crops = sorted([t.id, t.on or ""] for t in world.things.values() if t.kind == "carrots")
            out.append({"patch": world.pastimes.furniture_state(world.furniture["vegetable_patch"]),
                        "bed": world.pastimes.furniture_state(world.furniture["flower_bed"]), "crops": crops})
    return out


def test_the_beds_grow_when_watered_wilt_when_dry_and_the_carrots_are_picked_and_grow_again():
    out = _reference_garden()
    states = [s for s in out if isinstance(s, dict)]
    first, picked, *days, later = states
    assert first["patch"]["growth"] == 1.0 and first["patch"]["carrots"] == "ready"      # a tended garden
    assert first["crops"] == [["carrots", "vegetable_patch"]]
    assert out[1] == ["you picked up the carrots"]
    assert picked["patch"]["growth"] == 0.0 and picked["patch"]["carrots"] == "growing"  # harvested
    assert picked["crops"] == [["carrots", "floor"]]
    # Watered each day, it grows a quarter a day; grown, a new crop is on it.
    assert [d["patch"]["growth"] for d in days] == [0.25, 0.5, 0.75, 1.0]
    assert [d["patch"]["carrots"] for d in days] == ["growing"] * 3 + ["ready"]
    assert days[-1]["crops"] == [["carrots", "floor"], ["carrots_2", "vegetable_patch"]]
    assert not any(d["patch"]["wilting"] for d in days)
    # Left dry from day 5: wilting from day 7, a tenth a day; the bed never watered wilts too.
    assert later["patch"]["wilting"] and later["patch"]["growth"] == pytest.approx(0.7)
    assert later["bed"]["wilting"] and later["bed"]["growth"] == pytest.approx(0.4)
    assert later["bed"]["season"] == "in flower" and later["patch"]["carrots"] == "ready"


def test_outside_the_growing_months_the_beds_rest_and_the_snowman_melts_with_the_snow():
    world = World(people=False, date="2027-01-21", start="11:00")
    world.join("Ada")
    furn = world.furniture["sandbox"]
    x, y = furn.approach
    world.place_agent("Ada", x, y, math.atan2(furn.center[1] - y, furn.center[0] - x))
    said = [world.act("Ada", Action(verb="play", target="sandbox")).events for _ in range(4)]
    assert said == [["you made a snowball in the snow"], ["you put a snowball on the first one"],
                    ["you put a head on it: you built a snowman"], ["the snowman is finished"]]
    assert world.pastimes.furniture_state(furn) == {"castles": 0, "snowman": P.SNOWMAN}
    world.set_time(11.0, 20)
    world.step()
    patch = world.pastimes.furniture_state(world.furniture["vegetable_patch"])
    assert patch["growth"] == 1.0 and not patch["wilting"]                           # winter: it rests
    assert world.snapshot()["pastimes"]["snowmen"] == {"sandbox": P.SNOWMAN}
    world.snow_cm = lambda: 0.0                                                       # a thaw
    world.step()
    assert world.pastimes.furniture_state(furn)["snowman"] == 0


@needs_godot
def test_godot_grows_the_garden_by_the_same_rules_and_draws_it():
    os.environ["HBP_GARDEN"] = json.dumps(GARDEN)
    try:
        out = _godot_checks("garden", render=True)        # a drawn multimesh keeps its copies
    finally:
        os.environ.pop("HBP_GARDEN", None)
    assert out["steps"] == _reference_garden()
    # The patch was left dry: its plants are drawn lower than grown, and yellowed.
    assert 0.0 < out["drawn"]["plants_height"] < 0.18 and out["drawn"]["plants_green"] is False


@needs_godot
def test_godot_draws_the_tower_the_marks_and_the_snowman():
    out = _godot_checks("drawn")
    assert out["tower"] == 3 and out["tower_top"] == pytest.approx(0.03 + 2 * 0.061, abs=0.002)
    assert out["marks"] == 2
    assert out["sandbox"] == [["you made a snowball in the snow"], ["you put a snowball on the first one"],
                              ["you put a head on it: you built a snowman"], ["the snowman is finished"]]
    assert out["snowman"] == 3 + 2 + 1                  # three balls, two coal eyes and a carrot nose
    # The flowers along the house bloom from May to September, never in the snow.
    assert out["garden_flowers"] == [[False] * 3, [True] * 3, [False] * 3]
    assert out["bed_snow"] is True                      # the snow lies on the vegetable patch too
