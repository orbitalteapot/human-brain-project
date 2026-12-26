"""The reference world's body and senses: what the contract's words mean, pinned.

Determinism, collision, line of sight (walls, doors, windows, furniture, light, field of
view), mirrors and marks, the needs over a day, and the eyes. Every world here is built
without people unless a test needs them, so each test sees exactly what it set up.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from world import Action, Observation, World
from world.api import TICK_SECONDS
from world.body import Needs
from world.world import MARK_SIGHT


def quiet(**kw) -> World:
    kw.setdefault("people", False)
    kw.setdefault("start", "12:00")
    return World(**kw)


def seen(obs: Observation, thing: str, reflection=None):
    for s in obs.seen:
        if s.id == thing and (reflection is None or s.reflection == reflection):
            return s
    return None


def face(world: World, name: str, x: float, y: float, heading: float) -> Observation:
    world.place_agent(name, x, y, heading)
    return world.observe(name)


# --------------------------------------------------------------------- determinism --
def _script(world: World, name: str, ticks: int):
    out = []
    for t in range(ticks):
        phase = (t // 40) % 4
        action = [Action(forward=1.0), Action(turn=0.6), Action(forward=0.7, strafe=0.4),
                  Action(turn=-1.0, say="la" if t % 40 == 0 else None)][phase]
        if t == 75:
            action = Action(verb="grab")
        obs = world.act(name, action)
        out.append(json.dumps(obs.to_dict(), sort_keys=True))
    return out


def test_same_seed_same_world_tick_by_tick():
    a = World(seed=3, start="07:20")
    b = World(seed=3, start="07:20")
    a.join("Ada")
    b.join("Ada")
    assert _script(a, "Ada", 600) == _script(b, "Ada", 600)
    assert json.dumps(a.snapshot(), sort_keys=True) == json.dumps(b.snapshot(), sort_keys=True)


def test_another_seed_lives_a_different_morning():
    times = []
    for seed in (1, 2):
        world = World(seed=seed, start="07:20")
        world.join("Ada")
        arrived = None
        for _ in range(int(25 * 60 / TICK_SECONDS)):
            world.act("Ada", Action())
            if world.agent("Marit").present and arrived is None:
                arrived = world.tick
        times.append(arrived)
    assert None not in times and times[0] != times[1]


def test_observations_cross_json_and_back():
    world = quiet(eyes=True, view_size=32)
    obs = world.join("Ada")
    data = json.loads(json.dumps(obs.to_dict()))
    back = Observation.from_dict(data, view=obs.view)
    assert back == obs
    assert len(obs.view) == 32 * 32 * 3 and obs.view_size == 32


def test_contract_errors_are_plain():
    world = quiet()
    with pytest.raises(KeyError):
        world.act("nobody", Action())
    world.join("Ada")
    with pytest.raises(ValueError):
        world.act("Ada", Action(verb="fly"))


# ----------------------------------------------------------------------- movement --
def test_walking_moves_at_walking_speed_and_turning_turns():
    world = quiet()
    world.join("Ada")
    world.place_agent("Ada", 6.0, 1.0, math.pi / 2)            # the hall, facing north
    obs = None
    for _ in range(10):
        obs = world.act("Ada", Action(forward=1.0))
    assert obs.body.position[1] == pytest.approx(1.0 + 1.4 * 10 * TICK_SECONDS, abs=2e-4)
    assert obs.body.speed == pytest.approx(1.4)
    obs = world.act("Ada", Action(turn=1.0))
    assert obs.body.heading == pytest.approx(math.pi / 2 + 2.0 * TICK_SECONDS, abs=1e-4)


def test_a_wall_stops_a_body_and_it_feels_the_bump_once():
    world = quiet()
    world.join("Ada")
    world.place_agent("Ada", 6.0, 6.5, math.pi / 2)            # walking north into the mirror wall
    bumps, pains = 0, []
    for _ in range(30):
        obs = world.act("Ada", Action(forward=1.0))
        bumps += sum("bumped into the wall" in e for e in obs.events)
        pains.append(obs.body.pain)
    assert obs.body.position[1] <= 8.0 - 0.25 + 1e-6
    assert obs.body.position[1] > 7.4
    assert bumps == 1                                          # pushing on is not a new bump
    assert max(pains) > 0.05


def test_a_body_slides_along_a_wall_and_furniture_blocks():
    world = quiet()
    world.join("Ada")
    world.place_agent("Ada", 6.0, 7.5, math.pi / 2 + 0.6)      # into the north wall at an angle
    x0 = world.agent("Ada").x
    for _ in range(5):
        world.act("Ada", Action(forward=1.0))
    assert world.agent("Ada").x < x0 - 0.3                     # slid west along it
    world.place_agent("Ada", 9.4, 4.4, math.pi / 2)             # south of the kitchen table
    for _ in range(10):
        obs = world.act("Ada", Action(forward=1.0))
    assert obs.body.position[1] <= 5.0 - 0.25 + 1e-6
    assert any("table" in e for e in obs.events) or world.agent("Ada").bumping == "table"


def test_a_closed_door_blocks_and_an_open_one_lets_through():
    world = quiet()
    world.join("Ada")
    world.place_agent("Ada", 6.6, 6.0, math.pi)                # hall, facing the bedroom door
    door = world.doors["bedroom_door"]
    door.open = False
    world._set_door(door, False)
    for _ in range(10):
        world.act("Ada", Action(forward=1.0))
    assert world.agent("Ada").x > 5.0
    obs = world.act("Ada", Action(verb="open", target="bedroom_door"))
    assert "you opened the door" in obs.events
    for _ in range(10):
        world.act("Ada", Action(forward=1.0))
    assert world.agent("Ada").x < 5.0


def test_a_locked_door_says_so():
    world = quiet()
    world.join("Ada")
    world.doors["front_door"].locked = True
    world.place_agent("Ada", 6.0, 0.7, -math.pi / 2)
    obs = world.act("Ada", Action(verb="open", target="front_door"))
    assert obs.events == ["the door is locked"]


def test_worlds_built_from_one_place_do_not_share_its_doors():
    """A Place given to several worlds (a home loaded once, a scenario's house): what one world
    does to its doors, mirror and fire is not carried into the next."""
    from world.place import load_place

    place = load_place()
    first = World(people=False, place=place)
    first.join("Ada")
    first.place_agent("Ada", 5.6, 6.0, math.pi)
    assert "you opened the door" in first.act("Ada", Action(verb="open", target="bedroom_door")).events
    first.doors["front_door"].locked = True
    first.cover_mirror(True)
    first.set_fire(True)
    second = World(people=False, place=place)
    assert not second.doors["bedroom_door"].open and not second.doors["front_door"].locked
    assert not second.mirrors["mirror"].covered and not second.furniture["hearth"].lit
    assert not any(d.open or d.locked for d in place.doors) and not place.furniture_by_id()["hearth"].lit
    assert second.blockers.collides(5.0, 6.0, 0.25) == "bedroom_door"   # and it blocks, shut


# --------------------------------------------------------------------------- sight --
def test_nothing_behind_a_wall_or_behind_the_eyes_is_seen():
    world = quiet()
    world.join("Ada")
    world.move_thing("cup", "floor", at=(2.5, 4.6))             # in the bedroom, by the wall
    obs = face(world, "Ada", 6.0, 4.6, math.pi)                 # hall, facing west at the wall
    assert seen(obs, "cup") is None
    obs = face(world, "Ada", 4.5, 4.6, 0.0)                     # in the bedroom, facing away
    assert seen(obs, "cup") is None
    obs = face(world, "Ada", 4.5, 4.6, math.pi)                 # now facing it
    cup = seen(obs, "cup")
    assert cup is not None and cup.distance < 2.6 and abs(cup.bearing) < 0.1
    assert cup.elevation < 0                                    # it is on the floor, below the eyes
    obs = face(world, "Ada", 3.5, 4.6, math.pi)                 # at its feet it is out of view...
    assert seen(obs, "cup") is None
    obs = world.act("Ada", Action(look=(0.0, -0.6)))            # ...until it looks down
    assert seen(obs, "cup") is not None and obs.body.gaze == (0.0, -0.6)


def test_line_of_sight_through_a_doorway_only_when_the_door_is_open():
    world = quiet()
    world.join("Ada")
    world.move_thing("ball", "floor", at=(3.6, 6.0))           # bedroom, in line with its door
    door = world.doors["bedroom_door"]
    world._set_door(door, True)
    obs = face(world, "Ada", 6.6, 6.0, math.pi)
    ball = seen(obs, "ball")
    assert ball is not None and ball.distance == pytest.approx(math.hypot(3.0, 1.5 - 0.11), abs=0.05)
    world._set_door(door, False)
    obs = world.observe("Ada")
    assert seen(obs, "ball") is None
    assert seen(obs, "bedroom_door").state == {"open": False}


def test_glass_and_a_low_fence_do_not_block_sight_but_a_sill_does():
    world = quiet()
    world.join("Ada")
    obs = face(world, "Ada", 2.5, 1.5, -math.pi / 2)            # living room, facing the window
    assert seen(obs, "tree") is not None                       # the garden tree, through the glass
    world.move_thing("apple", "floor", at=(2.5, -0.4))          # just outside, under the sill
    obs = world.observe("Ada")
    assert seen(obs, "apple") is None
    world.move_thing("apple", "floor", at=(3.0, -9.5))          # beyond the fence, on the ground
    world.join("Owner", "visitor")
    world.place_agent("Owner", 3.6, -9.5, math.pi / 2)          # beyond the fence, standing
    obs = face(world, "Ada", 3.3, -5.5, -math.pi / 2)
    assert seen(obs, "apple") is None                           # the fence hides what is low
    assert seen(obs, world.agent("Owner").id) is not None       # but not a head above it


def test_things_in_the_dark_are_not_seen_until_a_light_is_on():
    world = quiet(start="02:00")
    world.join("Ada")
    world.move_thing("cup", "bed", at=(1.2, 6.5))
    obs = face(world, "Ada", 2.9, 6.6, math.pi / 2 + 0.6)       # bedroom at night, the lamp ahead
    assert seen(obs, "lamp") is None and seen(obs, "cup") is None
    obs = world.act("Ada", Action(verb="touch", target="lamp")) # found by hand, in the dark
    assert "the lamp turned on" in obs.events
    world.place_agent("Ada", 3.8, 6.0, 2.6)
    obs = world.observe("Ada")
    assert seen(obs, "lamp").state["lit"] is True and seen(obs, "cup") is not None


def test_a_label_is_read_only_close_up_and_a_closed_box_hides_what_is_inside():
    world = quiet()
    world.join("Ada")
    obs = face(world, "Ada", 8.6, 2.0, math.atan2(1.25, 0.9))
    box = seen(obs, "box")
    assert box.state["label"] == "tea" and box.state["open"] is False
    assert seen(obs, "buttons") is None
    world.place_agent("Ada", 9.8, 2.3, math.pi / 2 + 0.3)
    obs = world.act("Ada", Action(verb="open", target="box"))
    assert "you opened the box" in obs.events
    assert seen(obs, "buttons").state["in"] == "box"
    obs = face(world, "Ada", 7.4, 1.4, math.atan2(1.85, 2.1))
    assert "label" not in seen(obs, "box").state


# -------------------------------------------------------------------------- mirror --
def test_the_mirror_shows_a_body_itself_with_mirrored_geometry():
    world = quiet()
    world.join("Ada")
    obs = face(world, "Ada", 6.0, 6.0, math.pi / 2)
    me = world.agent("Ada")
    image = seen(obs, me.id, reflection=True)
    assert image is not None and image.kind == "person" and image.name == "Ada"
    assert image.distance == pytest.approx(2 * (8.0 - 6.0), abs=1e-3)
    assert image.bearing == pytest.approx(0.0, abs=2e-4)
    assert image.state["facing"] == pytest.approx(0.0, abs=2e-4)
    # Turned 0.3 to the left, its image turns 0.3 to the right, still looking back at it.
    obs = face(world, "Ada", 6.0, 6.0, math.pi / 2 + 0.3)
    image = seen(obs, me.id, reflection=True)
    assert image.bearing == pytest.approx(-0.3, abs=2e-4)
    assert image.state["facing"] == pytest.approx(-0.3, abs=2e-4)


def test_what_is_behind_appears_in_the_mirror_on_the_same_side():
    world = quiet()
    world.join("Ada")
    world.move_thing("ball", "floor", at=(5.5, 4.0))            # behind it and to its left
    obs = face(world, "Ada", 6.0, 6.0, math.pi / 2)
    assert seen(obs, "ball", reflection=False) is None
    ball = seen(obs, "ball", reflection=True)
    ex, ey, ez = 6.0, 6.0, world.agent("Ada").eye_z
    vx, vy, vz = 5.5, 12.0, 0.11                                # the ball's mirror image
    assert ball.distance == pytest.approx(math.sqrt((vx - ex) ** 2 + (vy - ey) ** 2 + (vz - ez) ** 2), abs=1e-3)
    assert ball.bearing == pytest.approx(math.atan2(vy - ey, vx - ex) - math.pi / 2, abs=1e-3)
    assert ball.bearing > 0                                    # left stays left


def test_a_covered_mirror_and_a_wall_between_show_nothing():
    world = quiet()
    world.join("Ada")
    world.move_thing("ball", "floor", at=(3.5, 6.5))            # in the bedroom, behind a wall
    obs = face(world, "Ada", 6.0, 6.0, math.pi / 2)
    assert seen(obs, "ball", reflection=True) is None
    world.cover_mirror(True)
    obs = world.observe("Ada")
    assert not any(s.reflection for s in obs.seen)
    assert seen(obs, "mirror").state == {"covered": True}


def test_marks_are_felt_only_by_touch_and_seen_only_close_and_in_front():
    world = quiet()
    world.join("Ada")
    world.mark("Ada", "red spot", "forehead")
    obs = face(world, "Ada", 6.0, 6.0, math.pi / 2)             # 4 m from its image
    me = world.agent("Ada").id
    assert obs.body.marks == []
    assert seen(obs, me, reflection=True).marks == []          # too far to make out
    obs = face(world, "Ada", 6.0, 8.0 - MARK_SIGHT / 2 + 0.1, math.pi / 2)
    assert seen(obs, me, reflection=True).marks == ["red spot on the forehead"]
    assert obs.body.marks == []
    obs = world.act("Ada", Action(verb="touch", target="self"))
    assert obs.body.marks == ["red spot on the forehead"]
    assert "you feel something: red spot on the forehead" in obs.events
    assert world.act("Ada", Action()).body.marks == []        # felt while touching only
    obs = world.act("Ada", Action(verb="touch", target="self:back"))
    assert obs.body.marks == []
    # Seen by someone else facing it; not from behind.
    world.join("Owner", "visitor")
    world.place_agent("Owner", 6.0, 5.0, math.pi / 2)            # behind Ada
    assert seen(world.observe("Owner"), me, reflection=False).marks == []
    world.place_agent("Owner", 6.0, 3.0, math.pi / 2)
    world.place_agent("Ada", 6.0, 4.5, -math.pi / 2)
    assert seen(world.observe("Owner"), me, reflection=False).marks == ["red spot on the forehead"]


def test_a_sham_mark_is_felt_but_never_seen():
    world = quiet()
    world.join("Ada")
    world.mark("Ada", "red spot", "forehead", visible=False)
    obs = face(world, "Ada", 6.0, 7.0, math.pi / 2)
    assert seen(obs, world.agent("Ada").id, reflection=True).marks == []
    assert world.act("Ada", Action(verb="touch", target="self")).body.marks == ["red spot on the forehead"]


def test_hidden_reflections_look_like_anyone_else():
    world = quiet(reveal_reflections=False)
    world.join("Ada")
    obs = face(world, "Ada", 6.0, 6.0, math.pi / 2)
    people = [s for s in obs.seen if s.kind == "person"]
    assert len(people) == 1
    image = people[0]
    assert image.reflection is False and image.name == "" and image.id != world.agent("Ada").id
    again = [s for s in world.act("Ada", Action(turn=0.2)).seen if s.kind == "person"]
    assert again[0].id == image.id                              # stable, so it can be re-identified


# --------------------------------------------------------------------------- hands --
def test_grab_put_drop_eat_drink_and_their_consequences():
    world = quiet()
    world.join("Ada")
    world.place_agent("Ada", 9.0, 6.5, -math.pi / 2)            # north of the table, facing it
    obs = world.act("Ada", Action(verb="grab", target="bread"))
    assert obs.events == ["it is too far to reach"]
    obs = world.act("Ada", Action(verb="grab", target="apple"))
    assert obs.events == ["you picked up the apple"] and obs.body.holding == "apple"
    assert "apple" in obs.body.touching
    obs = world.act("Ada", Action(verb="grab", target="cup"))
    assert obs.events == ["your hand is full"]
    world.agent("Ada").needs.energy = 0.5
    obs = world.act("Ada", Action(verb="eat"))
    assert obs.events == ["you ate the apple"] and obs.body.energy == pytest.approx(0.7, abs=1e-3)
    assert "apple" not in world.things
    obs = world.act("Ada", Action(verb="eat", target="table"))
    assert obs.events == ["you cannot eat that"]
    world.place_agent("Ada", 8.6, 6.8, math.pi / 2)
    world.act("Ada", Action(verb="grab", target="cup"))
    obs = world.act("Ada", Action(verb="drink"))
    assert obs.events == ["the cup is empty"]
    world.place_agent("Ada", 10.9, 6.8, math.pi / 2)
    obs = world.act("Ada", Action(verb="put", target="sink"))
    assert "filled with water" in obs.events[0]
    obs = world.act("Ada", Action(verb="drink", target="cup"))
    assert obs.events == ["you drank the water"]
    world.act("Ada", Action(verb="grab", target="cup"))
    obs = world.act("Ada", Action(verb="drop"))
    assert obs.events == ["you dropped the cup"] and world.things["cup"].on == "floor"
    assert obs.sounds and obs.sounds[0].kind == "thud"


def test_sitting_lying_sleeping_and_waking():
    world = quiet(start="22:00")
    world.join("Ada")
    world.place_agent("Ada", 2.6, 6.5, math.pi)
    obs = world.act("Ada", Action(verb="sleep"))
    assert obs.events == ["you cannot sleep standing up"]
    obs = world.act("Ada", Action(verb="lie", target="bed"))
    assert obs.events == ["you lay down on the bed"] and obs.body.posture == "lying"
    assert "bed" in obs.body.touching
    obs = world.act("Ada", Action(forward=1.0))
    assert obs.body.position[:2] == (1.2, 6.9) and "stand up first" in obs.events[0]
    world.agent("Ada").needs.rest = 0.5
    obs = world.act("Ada", Action(verb="sleep"))
    assert obs.events == ["you fell asleep"] and obs.body.asleep and obs.seen == []
    obs = world.act("Ada", Action(verb="grab", target="lamp"))
    assert obs.events == [] and obs.body.holding is None       # asleep: only waking does anything
    obs = world.act("Ada", Action(verb="wake"))
    assert obs.events == ["you woke up"] and not obs.body.asleep
    obs = world.act("Ada", Action(verb="stand"))
    assert obs.body.posture == "standing" and obs.events == ["you stood up"]


def test_the_fire_burns_and_warms():
    world = quiet(start="20:00")
    world.join("Ada")
    world.set_fire(True)
    world.place_agent("Ada", 1.0, 2.0, math.pi)
    obs = world.act("Ada", Action(verb="touch", target="hearth"))
    assert obs.events == ["you burned your hand on the fire"] and obs.body.pain >= 0.45
    assert world.surroundings(1.0, 2.0) > 0.6 > world.surroundings(9.0, 6.0)
    assert any(s.kind == "crackle" for s in obs.sounds)


# --------------------------------------------------------------------------- needs --
def test_needs_over_a_simulated_day():
    minute = 60.0

    def day(meals):
        needs = Needs(energy=1.0, rest=1.0, warmth=0.5)
        for m in range(16 * 60):                                # a waking day, mostly still
            if m in meals:
                needs.energy = min(1.0, needs.energy + meals[m])
            needs.update(minute, asleep=False, posture="standing", in_bed=False, speed=0.2, surroundings=0.5)
        return needs

    hungry, fed = day({}), day({60: 0.3, 360: 0.2, 660: 0.3})
    assert hungry.energy < 0.05 and fed.energy > 0.4           # it must eat to get through a day
    assert hungry.rest < 0.05 and hungry.health == pytest.approx(1.0)
    needs, evening = fed, fed.energy
    for _ in range(8 * 60):                                     # a night in bed
        needs.update(minute, asleep=True, posture="lying", in_bed=True, speed=0.0, surroundings=0.42)
    assert needs.rest == pytest.approx(1.0)
    assert evening - 0.25 < needs.energy < evening             # sleep costs less than waking
    assert 0.45 < needs.warmth < 0.6                           # the bed keeps it warm
    for _ in range(4 * 60):                                     # starving, outside at night
        needs.energy = 0.0
        needs.update(minute, asleep=False, posture="standing", in_bed=False, speed=0.0, surroundings=0.18)
    assert needs.warmth < 0.25 and needs.health < 0.4


def test_in_the_world_walking_tires_more_than_standing_and_pain_fades():
    still, walking = quiet(), quiet()
    for world in (still, walking):
        world.join("Ada")
        world.place_agent("Ada", 6.0, -4.0, 0.0)               # the garden, room to walk in circles
    for _ in range(int(600 / TICK_SECONDS)):
        still.act("Ada", Action())
        walking.act("Ada", Action(forward=1.0, turn=0.3))
    a, b = still.agent("Ada").needs, walking.agent("Ada").needs
    assert b.energy < a.energy and b.rest < a.rest
    world = quiet()
    world.join("Ada")
    world.agent("Ada").needs.hurt(0.5)
    world.run(300)
    assert world.agent("Ada").needs.pain < 0.02


def test_exhaustion_puts_a_body_to_sleep_and_the_morning_wakes_it():
    world = quiet(start="06:30")
    world.join("Ada")
    world.agent("Ada").needs.rest = 0.0
    obs = world.act("Ada", Action())
    assert obs.body.asleep and obs.body.posture == "lying"
    assert "too tired" in obs.events[0]
    world.lay_in_bed("Ada", asleep=True)
    world.agent("Ada").needs.rest = 1.0
    obs = world.act("Ada", Action())
    assert not obs.body.asleep and "you woke up rested" in obs.events


def test_a_real_clock_keeps_the_time_it_is_given():
    """A real clock reads the time it is given (``now``; by default the house's, Oslo's
    wall clock: world/locale.py), and only that moves it."""
    import datetime as dt
    now = [dt.datetime(2026, 12, 23, 1, 30)]
    world = World(clock="real", people=False, now=lambda: now[0])
    assert world.clock == pytest.approx(1.5) and world.day == 1
    world.step(10)
    assert world.clock == pytest.approx(1.5)                   # ticks do not move a real clock
    now[0] = dt.datetime(2026, 12, 24, 4, 45)
    assert world.clock == pytest.approx(4.75) and world.day == 2
    with pytest.raises(RuntimeError):
        world.set_time(3.0)


# ---------------------------------------------------------------------------- eyes --
def test_the_eyes_render_the_same_world_lit_as_it_is():
    n = 128
    world = quiet(eyes=True, view_size=n)
    world.join("Ada")
    world.place_agent("Ada", 6.0, 6.8, math.pi / 2)
    def view():
        return np.frombuffer(world.observe("Ada").view, dtype=np.uint8).reshape(n, n, 3)
    day = view()
    world.set_time(2.0)
    night = view()
    assert day.mean() > 3 * night.mean()
    world.set_time(12.0)
    world.cover_mirror(True)
    covered = view()
    world.cover_mirror(False)
    world.mark("Ada")
    marked = view()
    assert np.abs(day.astype(int) - covered.astype(int)).sum() > 0     # its image is in the glass
    def redness(img):
        return ((img[..., 0].astype(int) > img[..., 1].astype(int) + 50)
                               & (img[..., 0].astype(int) > img[..., 2].astype(int) + 50)).sum()
    assert redness(marked) > redness(day)                      # the mark shows in the mirror


# --------------------------------------------------------------------- sharper eyes --
@pytest.mark.parametrize("where", [(6.0, 5.6, math.pi / 2, "mirror"), (2.5, 2.0, -math.pi / 2, "glass")])
def test_the_eye_at_448_px_draws_at_224_px_what_it_drew_twice_as_finely(where):
    """The presets that borrow vision see at 448 px: the mirror's reflection and the window
    glass are where they were at 224 px — the masks at 448, taken 2x2, are the masks at
    224 exactly — and the picture is the same picture, finer; what the world says it sees
    (things, faces, the mirror's marks) is in metres and does not change with the size."""
    x, y, heading, kind = where
    drawn = {}
    for size in (224, 448):
        world = quiet(eyes=True, view_size=size, people=True)
        world.join("Ada")
        obs = face(world, "Ada", x, y, heading)
        assert obs.view_size == size and len(obs.view) == size * size * 3
        image, _, glass, mirror = world._renderer.render(world.agent("Ada"), size, extras=True)
        drawn[size] = (image, glass, mirror, [(s.id, s.reflection, tuple(s.face), s.distance) for s in obs.seen])
    (image, glass, mirror, said), (fine, fine_glass, fine_mirror, fine_said) = drawn[224], drawn[448]
    mask = {"mirror": (mirror, fine_mirror), "glass": (glass, fine_glass)}[kind]
    assert mask[0].sum() > 1000, f"the {kind} is in view"
    for small, big in ((glass, fine_glass), (mirror, fine_mirror)):
        assert np.array_equal(big.reshape(224, 2, 224, 2).mean(axis=(1, 3)) >= 0.5, small)
    pooled = fine.reshape(224, 2, 224, 2, 3).astype(float).mean(axis=(1, 3))
    assert np.abs(pooled - image.astype(float)).mean() < 2.0
    assert said == fine_said
