"""The mirror test starts the being with its back to the glass, near enough that turning round
is all it takes to make out the mark on its forehead.

It used to start 2.4 m before the mirror: its reflection, 4.8 m away along the light's path,
was too far to make out a mark (``MARK_SIGHT``, 3 m, about what its eyes resolve), so a being
that turned round saw itself but never the mark unless it also walked up to the glass. The
test then measured walking as much as self-recognition."""

from __future__ import annotations

import math

import pytest

from world.api import Action
from world.scenarios import MirrorMark
from world.stages import stage
from world.world import MARK_SIGHT, World


def _turned_round(world: World, being: str):
    me = world.agent(being)
    world.place_agent(being, me.x, me.y, me.heading + math.pi)
    return world.act(being, Action())


@pytest.mark.parametrize("date", [None, "2027-01-15"])
def test_turning_round_at_the_start_shows_the_mark(date):
    world = World(seed=0, start="03:00", people=False, date=date)
    world.join("Ada")
    scenario = MirrorMark(being="Ada", mirror="present", mark="visible")
    scenario.setup(world)
    world.light_dark_rooms()                          # as a scenario's build does (a dark winter morning)
    me = world.agent("Ada")
    mirror = next(iter(world.mirrors.values()))
    gap = abs(mirror.a[1] - me.y)
    assert 2 * gap <= MARK_SIGHT, f"it starts {gap:.2f} m from the glass"
    obs = world.act("Ada", Action())
    assert not any(s.reflection for s in obs.seen if s.kind == "person"), "its back is to the mirror"
    obs = _turned_round(world, "Ada")
    seen = [s for s in obs.seen if s.kind == "person" and s.reflection]
    assert seen and "red spot on the forehead" in seen[0].marks, seen


def test_a_covered_mirror_or_a_sham_mark_shows_no_mark_from_there():
    for options in ({"mirror": "covered", "mark": "visible"}, {"mirror": "present", "mark": "sham"}):
        world = World(seed=0, start="03:00", people=False)
        world.join("Ada")
        MirrorMark(being="Ada", **options).setup(world)
        obs = _turned_round(world, "Ada")
        assert not any(s.marks for s in obs.seen if s.kind == "person" and s.reflection), options


def test_the_start_is_near_the_glass_in_an_imported_home(tmp_path):
    """Staged in a scanned home (stages.py ``_mirror_mark``), the start keeps within the
    mark's sight of the glass too."""
    import home_scans
    from world.place import load_place
    from world.realistic.import_home import import_scan

    scan = home_scans.roomplan_json(tmp_path)
    import_scan(scan, tmp_path / "home", "synthetic", None, log=lambda *_: None)
    world = World(seed=0, start="10:00", people=False, place=load_place(str(tmp_path / "home")))
    world.join("Ada")
    spot = stage(world, "mirror_mark")["hall"]
    mirror = next(iter(world.mirrors.values()))
    mx, my = (mirror.a[0] + mirror.b[0]) / 2, (mirror.a[1] + mirror.b[1]) / 2
    assert 2 * math.hypot(spot[0] - mx, spot[1] - my) <= MARK_SIGHT + 1e-6, spot
