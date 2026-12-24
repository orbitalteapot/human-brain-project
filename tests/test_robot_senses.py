"""A robot's senses (API 3): what each sensor gives, with the noise a real one has.

``world/sensors.py`` is the spec and the models, ``world/sensing.py`` the reference
world's use of them, ``world/realistic/scripts/sensors.gd`` and ``eyes.gd`` the realistic
world's. These hold:

* depth is aligned with the colour frame (through the same lens), and its noise, holes
  and range are what the spec says;
* the camera's noise statistics follow its photon and read noise; auto-exposure lags;
  turning fast blurs; an ideal camera changes nothing;
* reverberation and walls make a voice behind a wall quieter and later;
* contacts carry forces; a hard bump or a crushed grip hurts, gentle touch does not;
* the battery drains and charges at the charger; actuators heat and cool; both are felt
  on the channels the brain already has;
* the depth encoder has no dead parameters, and things' distances come from depth;
* clients that never ask for depth see the protocol they always saw.
"""

from __future__ import annotations

import contextlib
import json
import math
import socket
import threading
import time

import numpy as np
import pytest
import torch

from world import sensing
from world.api import API_VERSION, Action, Body, Contact, Observation, Seen
from world.sensors import (CURRENT, GODOT_FILE, IDEAL, OPTIMUS_LIKE, SPECS, Arrival, CameraModel,
                           CameraSpec, DepthModel, DepthSpec, HearingSpec, Lens, RobotBody,
                           SensorSpec, arrivals, decode_depth, encode_depth, felt_as, godot_data,
                           grip_force, heard_sound, impact_force, pain_of, range_from_depth,
                           sensor_spec)
from world.world import World


# ------------------------------------------------------------------ the spec --
def test_specs_round_trip_and_the_realistic_worlds_copy_is_current():
    assert API_VERSION == 3
    for name, spec in SPECS.items():
        assert SensorSpec.from_dict(json.loads(json.dumps(spec.to_dict()))) == spec, name
    assert sensor_spec(None) == IDEAL and sensor_spec("optimus_like") == OPTIMUS_LIKE
    # A body spec's sensors section changes its base's numbers and keeps the rest.
    changed = sensor_spec({"name": "my_robot", "sensors": {"base": "optimus_like",
                                                           "battery": {"capacity_wh": 500.0}}})
    assert changed.name == "my_robot" and changed.battery.capacity_wh == 500.0
    assert changed.battery.voltage == OPTIMUS_LIKE.battery.voltage
    assert changed.camera == OPTIMUS_LIKE.camera
    with pytest.raises(ValueError):
        sensor_spec("a robot nobody made")
    on_disk = json.loads(GODOT_FILE.read_text(encoding="utf-8"))
    assert on_disk == json.loads(json.dumps(godot_data())), "run: python -m world.sensors --write-godot"
    assert OPTIMUS_LIKE.battery.capacity_wh == 2300.0 and OPTIMUS_LIKE.battery.voltage == 52.0
    assert OPTIMUS_LIKE.depth.mode == "stereo" and CURRENT.depth.mode == "active"


def test_observations_carry_contacts_and_depth_over_the_wire():
    obs = Observation("Ada", 3, 9.0, 1, body=Body(contacts=[Contact("right_hand", "cup", "grip", 3.0)],
                                                  battery=0.4, temperatures={"legs": 41.0}),
                      view=b"\0" * 12, view_size=2, depth=encode_depth(np.full((2, 2), 1.5)), depth_size=2,
                      camera={"fov": 1.4})
    data = json.loads(json.dumps(obs.to_dict()))
    assert "depth" not in data and "view" not in data
    back = Observation.from_dict(data, view=obs.view, depth=obs.depth)
    assert back.body.contacts == obs.body.contacts and back.body.battery == 0.4
    assert np.allclose(decode_depth(back.depth, 2), 1.5) and back.camera == {"fov": 1.4}
    old = Observation.from_dict(data)                    # a client that read no depth bytes
    assert old.depth is None and old.depth_size == 0


# --------------------------------------------------------------- the camera --
def test_an_ideal_camera_changes_nothing():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
    camera = CameraModel(IDEAL.camera, 32)
    assert camera.lens.identity and camera.lens.render_size == 32
    assert np.array_equal(camera.apply(image, yaw_rate=3.0), image)


def test_camera_noise_follows_photon_and_read_noise():
    spec = CameraSpec(width=64, height=64, hfov_deg=90.0, full_well_e=2000.0, read_noise_e=5.0)
    camera = CameraModel(spec, 64, seed=1)
    level = 0.4                                          # linear
    grey = np.full((64, 64, 3), round(255 * level ** (1 / 2.2)), dtype=np.uint8)
    out = camera.apply(grey).astype(float) / 255.0
    linear_in = (grey[0, 0, 0] / 255.0) ** 2.2
    measured = (out ** 2.2).std()
    expected = math.sqrt(linear_in * spec.full_well_e + spec.read_noise_e ** 2) / spec.full_well_e
    assert measured == pytest.approx(expected, rel=0.2)
    # Darker: the analog gain is up, and so is the noise relative to the signal.
    dark = CameraSpec(width=64, height=64, full_well_e=2000.0, read_noise_e=5.0, max_gain=16.0,
                      exposure_max_s=0.01, exposure_ref_s=0.01)
    lit = CameraModel(dark, 64, seed=2)
    lit.exposure = 8.0                                   # 8x gain past the longest exposure
    assert lit.exposure_split() == (pytest.approx(0.01), pytest.approx(8.0))
    noisy = lit.apply(np.full((64, 64, 3), 40, dtype=np.uint8)).astype(float) / 255.0
    assert (noisy ** 2.2).std() > 2.0 * measured * (noisy ** 2.2).mean() / (out ** 2.2).mean()


def test_auto_exposure_lags_and_turning_fast_blurs():
    spec = CameraSpec(width=48, height=48, ae_time_constant_s=0.6, ae_target=0.45, max_gain=8.0,
                      exposure_max_s=0.04, exposure_ref_s=0.01, motion_blur=True)
    camera = CameraModel(spec, 48)
    dark = np.full((48, 48, 3), 20, dtype=np.uint8)
    for _ in range(40):
        camera.apply(dark, dt=0.2)                       # a dark room: it opens up
    assert camera.exposure > 4.0
    bright = np.full((48, 48, 3), 200, dtype=np.uint8)
    first = camera.apply(bright, dt=0.2).mean()          # the lights come on: blinded at first
    for _ in range(30):
        last = camera.apply(bright, dt=0.2).mean()
    assert first > 245 and abs(last / 255.0 - 0.45) < 0.1
    stripes = np.zeros((48, 48, 3), dtype=np.uint8)
    stripes[:, ::4] = 200
    still, turning = CameraModel(spec, 48), CameraModel(spec, 48)
    still.exposure = turning.exposure = 4.0              # a dim room: a long exposure (40 ms)
    still = still.apply(stripes, yaw_rate=0.0)
    turning = turning.apply(stripes, yaw_rate=4.0)       # ~4 px smeared at 4 rad/s
    assert np.abs(np.diff(turning.astype(float), axis=1)).mean() < 0.5 * np.abs(np.diff(still.astype(float), axis=1)).mean()


def test_the_lens_projects_where_it_draws():
    lens = Lens(OPTIMUS_LIKE.camera, 224)
    assert lens.margin > 1.0 and lens.render_size > 224          # barrel: a wider render
    col, row = lens.project(0.0, 0.0)
    assert (col, row) == (pytest.approx(111.5), pytest.approx(111.5))
    left, up = lens.project(0.3, 0.2)
    assert left < 111.5 and up < 111.5
    # The warp map and the projection agree: a direction's render pixel lands where
    # project says, through the same lens.
    cols, rows, _ = lens.source()
    u, v = 40, 170
    xu = (cols[v, u] + 0.5 - lens.render_size / 2.0) / lens.render_focal
    yu = -(rows[v, u] + 0.5 - lens.render_size / 2.0) / lens.render_focal
    bearing = math.atan(-xu)
    elevation = math.atan(yu * math.cos(bearing))
    back = lens.project(bearing, elevation)
    assert back == (pytest.approx(u, abs=1e-6), pytest.approx(v, abs=1e-6))


# ------------------------------------------------------------------- depth --
def _facing_world(sensors: str, size: int = 64):
    world = World(seed=3, start="12:00", people=False, eyes=True, view_size=size, sensors=sensors)
    world.join("Ada")
    world.set_depth("Ada")
    world.place_agent("Ada", 6.0, 5.6, math.pi / 2)              # the hall, facing the mirror's wall
    return world


@pytest.mark.parametrize("sensors", ["ideal", "optimus_like"])
def test_depth_is_aligned_with_the_colour_frame(sensors):
    world = _facing_world(sensors)
    world.join("Owner", "visitor")
    world.place_agent("Owner", 6.3, 6.9, -math.pi / 2)            # a person between it and the wall
    obs = world.act("Ada", Action())
    assert obs.depth_size == obs.view_size == 64 and len(obs.depth) == 64 * 64 * 2
    depth = decode_depth(obs.depth, 64)
    person = next(s for s in obs.seen if s.kind == "person" and not s.reflection)
    lens = sensing.real(world.agent("Ada")).camera.lens if sensors != "ideal" else Lens(IDEAL.camera, 64)
    col, row = (int(round(float(v))) for v in lens.project(person.bearing, person.elevation))
    patch = depth[row - 1: row + 2, col - 1: col + 2]
    measured = range_from_depth(float(np.median(patch[patch > 0])), person.bearing, person.elevation)
    assert measured == pytest.approx(person.distance, abs=0.25)  # the person, not the wall behind
    if sensors == "ideal":
        # One render: the depth is the colour frame's own depth buffer, pixel for pixel.
        _, z, _, _ = world._renderer.render(world.agent("Ada"), 64, extras=True)
        known = np.isfinite(z) & (z < 25.0)
        assert np.abs(depth[known] - z[known]).max() < 0.001 and not depth[~known].any()


def test_depth_noise_holes_and_range_are_as_configured():
    camera = CameraSpec(width=128, height=128, hfov_deg=90.0)
    spec = DepthSpec(mode="active", min_m=0.3, max_m=6.0, sigma_m=0.002, sigma_rel=0.004, sigma_quad=0.003,
                     dark_threshold=0.1, dark_holes=0.5, transparent_holes=0.7, edge_threshold=0.05,
                     edge_holes=1.0, dropout=0.0)
    model = DepthModel(spec, camera, 128, seed=4)
    plane = np.full((128, 128), 3.0)
    bright = np.full((128, 128, 3), 180, dtype=np.uint8)
    out = model.apply(plane, bright)
    expected = 0.002 + 0.004 * 3.0 + 0.003 * 9.0
    assert out[out > 0].std() == pytest.approx(expected, rel=0.1)
    assert out[out > 0].mean() == pytest.approx(3.0, abs=0.01)
    assert (out > 0).mean() == 1.0
    # Out of range: nothing.
    assert not model.apply(np.full((128, 128), 0.2), bright).any()
    assert not model.apply(np.full((128, 128), 7.5), bright).any()
    assert not model.apply(np.full((128, 128), np.inf), bright).any()
    # Black surfaces lose half their readings; glass 70%; a depth edge all of its own.
    black = bright.copy()
    black[:, :64] = 0
    dark = model.apply(plane, black)
    assert (dark[:, 4:60] > 0).mean() == pytest.approx(0.5, abs=0.05)
    glass = np.zeros((128, 128), dtype=bool)
    glass[:64] = True
    seen = model.apply(plane, bright, glass=glass)
    assert (seen[4:60] > 0).mean() == pytest.approx(0.3, abs=0.05)
    step = plane.copy()
    step[:, 64:] = 1.0
    edged = model.apply(step, bright)
    assert not edged[:, 63:65].any() and (edged[:, 10:50] > 0).all()
    # Stereo: noise grows with the square of distance, at the sensor's own focal length.
    stereo = DepthSpec(mode="stereo", min_m=0.2, max_m=20.0, disparity_sigma_px=0.2)
    side = DepthModel(stereo, OPTIMUS_LIKE.camera, 96).lens.render_size
    near = DepthModel(stereo, OPTIMUS_LIKE.camera, 96, seed=5).apply(np.full((side, side), 2.0))
    far = DepthModel(stereo, OPTIMUS_LIKE.camera, 96, seed=5).apply(np.full((side, side), 6.0))
    ratio = far[far > 0].std() / near[near > 0].std()
    assert ratio == pytest.approx(9.0, rel=0.2)
    sigma = 4.0 * 0.2 / (OPTIMUS_LIKE.camera.native_focal_px * OPTIMUS_LIKE.camera.stereo_baseline_m)
    assert near[near > 0].std() == pytest.approx(sigma, rel=0.15)


def test_a_world_without_depth_or_sensors_is_as_it_was():
    plain = World(seed=1, start="12:00", people=False, eyes=True, view_size=32)
    obs = plain.join("Ada")
    assert obs.depth is None and obs.depth_size == 0 and obs.camera == {}
    assert obs.body.battery == 1.0 and obs.body.temperatures == {} and obs.body.contacts == []
    again = World(seed=1, start="12:00", people=False, eyes=True, view_size=32)
    again.join("Ada")
    again.set_depth("Ada")                       # ideal sensors, depth asked for
    seen = again.observe("Ada")
    assert seen.view == plain.observe("Ada").view and seen.depth is not None


# ------------------------------------------------------------------- hearing --
def test_reverberation_and_a_wall_make_a_voice_quieter_and_later():
    rate = 16000
    t = np.arange(int(0.3 * rate)) / rate
    voice = np.random.default_rng(7).normal(0.0, 0.3, len(t)) * np.hanning(len(t))   # broadband, like speech
    spec = OPTIMUS_LIKE.hearing
    room = (5.0, 0.0, 7.0, 8.0)
    from world.sensors import critical_distance, rt60, transmission_db

    reverb = rt60(room, spec)
    assert 0.3 < reverb < 1.2                                    # a furnished hall (Sabine)
    import dataclasses

    from world.sensors import coupling

    quiet = dataclasses.replace(spec, noise_floor_db=0.0, self_noise_db=0.0)   # the sound alone
    same = heard_sound(voice, rate, arrivals(3.0, 0.0), quiet, room_rt60=reverb,
                       critical_m=critical_distance(room, spec), seed=1)
    through = transmission_db(["wall"], spec)
    behind = heard_sound(voice, rate, arrivals(3.0, through, detour_m=6.5), quiet, room_rt60=reverb,
                         critical_m=critical_distance(room, spec),
                         coupling=coupling(through, True, room, spec), seed=1)
    shut = heard_sound(voice, rate, arrivals(3.0, through), quiet, room_rt60=reverb,
                       critical_m=critical_distance(room, spec), coupling=coupling(through, False, room, spec),
                       seed=1)
    assert np.sqrt((shut ** 2).mean()) < np.sqrt((behind ** 2).mean())   # a shut door: quieter still

    def arrival(x):
        """When the voice arrives: the lag at which it best matches what was said."""
        lags = np.correlate(x[: len(voice) + int(0.05 * rate)], voice, mode="valid")
        return int(np.argmax(np.abs(lags)))

    assert np.sqrt((behind ** 2).mean()) < 0.5 * np.sqrt((same ** 2).mean())
    assert arrival(same) == pytest.approx(3.0 / 343.0 * rate, abs=2)
    assert arrival(behind) == pytest.approx(6.5 / 343.0 * rate, abs=2)     # round by the door: later
    # In a room the sound outlasts the voice; outdoors it does not.
    tail = same[len(voice) + int(0.01 * rate):]
    assert np.sqrt((tail ** 2).mean()) > 0.05 * np.sqrt((voice ** 2).mean())
    outside = heard_sound(voice, rate, arrivals(3.0, 0.0), quiet, room_rt60=rt60(None, spec), critical_m=1e6)
    assert np.abs(outside[len(voice) + int(0.02 * rate):]).max() < 1e-9
    # The home's noise floor is under everything.
    with_floor = heard_sound(voice, rate, arrivals(3.0, 0.0), spec, room_rt60=reverb,
                             critical_m=critical_distance(room, spec), seed=1)
    assert with_floor[-int(0.05 * rate):].std() > 0.0
    # The world says it too: a voice from beyond a wall took the longer way round.
    world = World(seed=2, start="12:00", people=False, sensors="optimus_like")
    world.join("Ada")
    world.join("Owner", "visitor")
    world.place_agent("Ada", 6.0, 4.0, 0.0)                       # the hall
    world.place_agent("Owner", 6.0, 6.0, 0.0)                     # the hall: in sight
    world.say("Owner", "hello there")
    near = [h for h in world.act("Ada", Action()).heard if h.text == "hello there"][0]
    world._set_door(world.doors["bedroom_door"], True)
    world.place_agent("Ada", 6.0, 5.0, 0.0)
    world.place_agent("Owner", 4.0, 5.0, 0.0)                     # the bedroom, behind the wall
    world.say("Owner", "hello again!")
    far = [h for h in world.act("Ada", Action()).heard if h.text == "hello again!"][0]
    assert near.delay == pytest.approx(2.0 / 343.0, abs=1e-4)
    assert far.delay == pytest.approx(2.0 * math.sqrt(2.0) / 343.0, abs=1e-4)   # round by the door
    assert far.loudness / 2.0 < near.loudness


def test_its_own_voice_comes_from_its_head_and_back_through_its_microphones():
    world = World(seed=2, start="12:00", people=False, sensors="optimus_like")
    world.join("Ada")
    obs = world.act("Ada", Action(say="I am here"))
    own = [h for h in obs.heard if h.own][0]
    assert own.distance == pytest.approx(OPTIMUS_LIKE.speaker.mic_distance_m)
    assert own.delay > 0.0 and own.loudness > 0.9
    obs = world.act("Ada", Action(forward=1.0))
    assert [s.kind for s in obs.sounds if s.distance == 0.0] == ["motors"]   # its own motors
    plain = World(seed=2, start="12:00", people=False)
    plain.join("Ada")
    assert [h for h in plain.act("Ada", Action(say="hi")).heard if h.own][0].loudness == 1.0


# ------------------------------------------------------------------- touch --
def test_contact_forces_and_when_touch_turns_into_pain():
    touch = OPTIMUS_LIKE.touch
    slow, fast = impact_force(0.2, "torso", touch), impact_force(1.4, "torso", touch)
    assert felt_as(slow, "torso", touch) == "touch" and felt_as(fast, "torso", touch) == "pain"
    assert felt_as(0.1, "arm", touch) == "none"
    assert pain_of(5.0, "arm", touch, transient=False) == 0.0
    assert pain_of(400.0, "right_hand", touch, transient=False) > 0.2      # a crushed grip
    assert 2.0 < grip_force(0.3, touch) < touch.grip_max_n


def test_a_hard_bump_hurts_and_a_gentle_one_does_not():
    def walk_into_the_wall(speed: float):
        world = World(seed=11, start="12:00", people=False, sensors="optimus_like")
        world.join("Ada")
        world.place_agent("Ada", 4.6, 7.0, 0.0)                   # the bedroom's east wall ahead
        found, pain = [], 0.0
        for _ in range(12):
            obs = world.act("Ada", Action(forward=speed))
            found += [c for c in obs.body.contacts if c.kind == "bump"]
            pain = max(pain, obs.body.pain)
        return found, pain, obs

    gentle, gentle_pain, _ = walk_into_the_wall(0.18)
    hard, hard_pain, obs = walk_into_the_wall(1.0)
    assert gentle and gentle[0].part == "torso" and gentle[0].impact > 0
    assert gentle_pain == 0.0
    assert hard and hard[0].impact > gentle[0].impact and hard_pain > 0.1
    assert all(c.other in obs.body.touching or c.other == "floor" for c in obs.body.contacts)


def test_gentle_touch_is_touch_and_a_squeeze_is_pain():
    world = World(seed=1, start="12:00", people=False, sensors="optimus_like")
    world.join("Ada")
    assert world.press("Ada", "arm", 5.0, other="p9") == 0.0
    obs = world.act("Ada", Action())
    assert obs.body.pain == 0.0 and "something touched your arm" in obs.events
    assert [c for c in obs.body.contacts if c.kind == "press"][0].force == 5.0
    assert "p9" in obs.body.touching
    assert world.press("Ada", "right_hand", 400.0) > 0.0
    obs = world.act("Ada", Action())
    assert obs.body.pain > 0.15
    # Holding something, it feels the grip; bumping into a wall presses it into the hand.
    holder = World(seed=11, start="12:00", people=False, sensors="optimus_like")
    holder.join("Ada")
    holder.place_agent("Ada", 8.5, 6.8, math.pi / 2)
    obs = holder.act("Ada", Action(verb="grab", target="cup"))
    grip = [c for c in obs.body.contacts if c.kind == "grip"]
    assert obs.body.holding == "cup" and grip and grip[0].part == "right_hand" and grip[0].force > 0
    holder.place_agent("Ada", 4.6, 7.0, 0.0)
    pressed = []
    for _ in range(12):
        pressed += [c for c in holder.act("Ada", Action(forward=1.0)).body.contacts if c.kind == "press"]
    assert pressed and pressed[0].part == "right_hand" and pressed[0].other == "cup"


# ------------------------------------------------------------ battery, heat --
def test_the_battery_drains_with_activity_and_charges_at_the_charger():
    robot = RobotBody(OPTIMUS_LIKE, soc=0.9)
    idle = RobotBody(OPTIMUS_LIKE, soc=0.9)
    for _ in range(3600):
        robot.update(1.0, speed=1.4, carrying_kg=2.0)
        idle.update(1.0, speed=0.0)
    walked = (OPTIMUS_LIKE.battery.idle_w + OPTIMUS_LIKE.battery.walk_w + 2.0 * OPTIMUS_LIKE.battery.carry_w_per_kg) / 2300.0
    assert 0.9 - robot.soc == pytest.approx(walked, rel=0.01)
    assert 0.9 - idle.soc == pytest.approx(100.0 / 2300.0, rel=0.01)
    events = robot.update(1.0, speed=0.0, docked=True)
    assert robot.charging and events == ["you are charging"]
    before = robot.soc
    for _ in range(600):
        robot.update(1.0, speed=0.0, docked=True)
    assert robot.soc > before + 0.05
    assert robot.feel(0.1, 0.5, 0.0, 1.0, 1.0)["energy"] == robot.soc    # its battery is its energy
    # In the world: the charger is a thing it sees; at it, it charges.
    world = World(seed=1, start="12:00", people=False, sensors="optimus_like")
    world.join("Ada")
    assert world.things["charger"].kind == "charger" and not world.things["charger"].movable
    charger = world.things["charger"]
    world.place_agent("Ada", charger.x, charger.y - 2.5, math.pi / 2)
    obs = world.act("Ada", Action())
    assert any(s.kind == "charger" for s in obs.seen)            # seen from across the room
    world.place_agent("Ada", charger.x, charger.y - 0.55, math.pi / 2)
    events, start = [], obs.body.battery
    for _ in range(50):
        obs = world.act("Ada", Action())
        events += obs.events
    assert "you are charging" in events and obs.body.charging and obs.body.battery > start
    assert obs.body.energy == obs.body.battery
    assert "charger" not in World(seed=1, people=False).things             # only for a body that needs one


def test_actuators_heat_with_exertion_cool_with_rest_and_overheating_hurts():
    robot = RobotBody(OPTIMUS_LIKE)
    for _ in range(1800):
        robot.update(1.0, speed=1.4, carrying_kg=5.0, acting=True)
    hot = dict(robot.temperatures)
    assert hot["legs"] > 40.0 and hot["arms"] > 35.0
    felt = robot.feel(1.0, 0.5, 0.0, 1.0, 1.0)
    assert felt["warmth"] >= 0.5
    for _ in range(3600):
        robot.update(1.0, speed=0.0)
    assert robot.temperatures["legs"] < hot["legs"] - 10.0
    robot.temperatures["arms"] = 88.0
    events = robot.update(1.0, speed=0.0)
    assert "your arms overheated" in events and robot.derated("arms")
    felt = robot.feel(1.0, 0.5, 0.0, 1.0, 3600.0)
    assert felt["pain"] > 0.3 and felt["warmth"] > 0.85 and felt["health"] < 1.0
    robot.fault("fell")
    assert robot.feel(1.0, 0.5, 0.0, 1.0, 1.0)["health"] == pytest.approx(0.95, abs=1e-3)
    world = World(seed=1, start="12:00", people=False, sensors="optimus_like")
    world.join("Ada")
    obs = world.act("Ada", Action())
    assert set(obs.body.temperatures) == {"legs", "arms", "battery"} and obs.body.faults == []


# -------------------------------------------------------------- the brain --
def test_distances_come_from_depth_not_from_the_world():
    from brain.embodiment.senses import Perceiver

    world = _facing_world("optimus_like", size=96)
    world.join("Owner", "visitor")
    world.place_agent("Owner", 6.3, 6.9, -math.pi / 2)
    perceiver = Perceiver(8)
    obs = world.act("Ada", Action())
    moment = perceiver.moment(obs)
    person = next(s for s in obs.seen if s.kind == "person" and not s.reflection)
    token = next(t for t in moment.tokens if t.id == person.id)
    felt = 1.0 / token.features[3] - 1.0                          # nearness -> distance
    assert felt == pytest.approx(person.distance, abs=0.3)
    assert felt != pytest.approx(person.distance, abs=1e-4)     # measured, so not exact
    blind = Perceiver(8, use_depth=False).moment(obs)
    exact = next(t for t in blind.tokens if t.id == person.id)
    assert 1.0 / exact.features[3] - 1.0 == pytest.approx(person.distance, abs=1e-6)


def test_the_depth_encoder_has_no_dead_parameters():
    from brain import modalities
    from brain.brain import Brain
    from brain.embodiment.fake_world import FakeWorld
    from brain.embodiment.life import Life
    from test_embodiment import tiny, trainer_for

    cfg = tiny("text,scene,depth")
    assert modalities.has_depth(cfg) and not modalities.has_depth(tiny("text,scene"))
    assert not hasattr(Brain(tiny("text,scene")).scene_cortex, "depth")
    trainer = trainer_for(cfg)
    life = Life(trainer, [FakeWorld(seed=i, depth=True, chatter=0.3, person_moves=0.2) for i in range(2)],
                guidance=0.5)
    model = trainer.model
    names = [n for n, p in model.named_parameters() if n.startswith("scene_cortex.depth.")]
    assert len(names) >= 10
    reached = dict.fromkeys(names, False)
    for _ in range(2):
        model.zero_grad(set_to_none=True)
        metrics = life.step()
        assert all(v == v for v in metrics.values() if isinstance(v, float))
        for name, parameter in model.named_parameters():
            if name in reached and parameter.grad is not None and float(parameter.grad.abs().sum()) > 0:
                reached[name] = True
    assert all(reached.values()), [n for n, ok in reached.items() if not ok]


# --------------------------------------------------------------- old clients --
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def _serving(world):
    uvicorn = pytest.importorskip("uvicorn")
    pytest.importorskip("websockets")
    from world.server import create_app

    from test_world_server import ADMIN, BEING

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(world, "realtime", 4.0, admin_token=ADMIN, being_token=BEING),
                                           host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 15
    while not server.started:
        if time.time() > deadline:
            raise RuntimeError("the server did not start")
        time.sleep(0.02)
    try:
        yield port
    finally:
        server.should_exit = True
        thread.join(10)


def test_old_clients_without_depth_still_work():
    from websockets.sync.client import connect

    from test_world_server import BEING
    from world.client import RemoteWorld

    world = World(seed=0, start="12:00", people=False, eyes=True, view_size=32)
    with _serving(world) as port:
        url = f"ws://127.0.0.1:{port}/ws"
        with connect(url, max_size=None) as ws:                  # an API 1 client, byte for byte
            # (with the being's token, which every client now sends: world/join_tokens.py)
            ws.send(json.dumps({"type": "join", "name": "Old", "kind": "being", "view": 32, "token": BEING}))
            message = json.loads(ws.recv(timeout=10))
            assert message["type"] == "observation" and message["view"] is True and "depth" not in message
            assert len(ws.recv(timeout=10)) == 32 * 32 * 3       # the view, and nothing after it
            ws.send(json.dumps({"type": "act", "action": Action().to_dict()}))
            message = json.loads(ws.recv(timeout=10))
            assert message["type"] == "observation" and message["observation"]["depth_size"] == 0
            assert isinstance(ws.recv(timeout=10), bytes)
        new = RemoteWorld(url, view_size=32, depth=True, sensors="current", token=BEING)
        obs = new.join("New")
        obs = new.act("New", Action())
        assert obs.depth is not None and obs.depth_size == 32 and obs.camera["fov"] > 1.5
        assert (decode_depth(obs.depth, 32) > 0).mean() > 0.3
        assert world.things.get("charger") is not None          # its sensors came with the join
        new.leave("New")


# -------------------------------------------------------------- the realistic world --
try:
    from test_realistic_world import GODOT, GodotWorld, renders
except Exception:                                                 # pragma: no cover
    GODOT, renders = None, pytest.mark.skip(reason="no realistic world tests")


@renders
def test_godot_renders_depth_through_the_same_lens_and_old_clients_see_no_change():
    server = GodotWorld(render=True)
    try:
        old = server.client(view_size=64, timeout=120)
        obs = old.join("Old")
        assert obs.depth is None and obs.depth_size == 0 and len(obs.view) == 64 * 64 * 3
        assert obs.body.battery == 1.0 and obs.body.contacts == []
        old.leave("Old")
        world = server.client(view_size=96, timeout=120, depth=True)
        world.join("Ada")
        world.place("Ada", 6.0, 5.6, 1.5708)                     # the hall, facing the mirror's wall
        obs = world.act("Ada", Action())
        depth = decode_depth(obs.depth, 96)
        assert obs.depth_size == 96 and (depth > 0).mean() > 0.9
        assert depth[48, 1] == pytest.approx(0.94, abs=0.05)      # the hall's side wall, 0.925 m off
        assert depth[47:49, 47:49].mean() == pytest.approx(2.23, abs=0.06)   # the wall ahead
        assert depth[95, 48] == pytest.approx(1.6 / math.tan(math.radians(44.53)), abs=0.06)  # the floor
        world.leave("Ada")
        robot = server.client(view_size=96, timeout=120, depth=True, sensors="optimus_like")
        obs = robot.join("Bot")
        robot.place("Bot", 6.0, 5.6, 1.5708)
        obs = robot.act("Bot", Action())
        noisy = decode_depth(obs.depth, 96)
        assert 0.1 < (noisy > 0).mean() < 0.95 and obs.camera["k1"] < 0
        assert obs.body.battery == pytest.approx(0.8, abs=0.01)
        assert set(obs.body.temperatures) == {"legs", "arms", "battery"}
        assert robot._call("press", name="Bot", part="right_hand", force=400.0)["pain"] > 0.0
        obs = robot.act("Bot", Action())
        assert obs.body.pain > 0.15 and any(c["kind"] == "press" if isinstance(c, dict) else c.kind == "press"
                                            for c in obs.body.contacts)
        assert any(t["kind"] == "charger" for t in robot.snapshot()["things"])
        robot.close()
    finally:
        out = server.output()
        server.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]
    assert "shader compilation failed" not in out.lower(), out[-4000:]


# ------------------------------------------------------------ a real robot --
def test_a_real_robots_readings_are_felt_as_the_worlds_feel_them():
    """``Feeling`` is what a bridge to a body uses (``world/robot/``): the same channels,
    the same limits, as a simulated body with the same sensors."""
    from world.sensors import Feeling, depth_for_view, part_of

    assert part_of("right_hand_index") == "right_hand" and part_of("bumper") == "torso"
    assert part_of("left_foot") == "legs" and part_of("something odd") == "torso"
    feeling = Feeling(OPTIMUS_LIKE)
    calm = feeling.feel(battery=0.6, temperatures={"knee": 35.0}, contacts=[("right_hand", 3.0, "grip")])
    assert calm == {"energy": 0.6, "warmth": 0.5, "pain": 0.0, "health": 1.0}
    squeezed = feeling.feel(battery=0.6, contacts=[("right_hand_palm", 400.0, "press")])
    assert squeezed["pain"] == pytest.approx(pain_of(400.0, "right_hand", OPTIMUS_LIKE.touch, transient=False), abs=1e-3)
    robot = RobotBody(OPTIMUS_LIKE)
    robot.temperatures["arms"] = 78.0
    simulated = robot.feel(0.6, 0.5, 0.0, 1.0, 0.2)
    real = Feeling(OPTIMUS_LIKE).feel(battery=0.6, temperatures={"elbow": 78.0}, ambient_c=22.0)
    assert real["warmth"] == pytest.approx(simulated["warmth"], abs=1e-3)
    assert real["pain"] == pytest.approx(simulated["pain"], abs=1e-3)
    fell = Feeling(OPTIMUS_LIKE)
    assert fell.feel(faults=["fell"])["health"] == pytest.approx(0.95)
    assert fell.feel(faults=["fell"])["health"] == pytest.approx(0.95)   # once, not every tick
    frame = np.full((480, 640), 2.0)
    frame[:, :240] = np.nan                                            # no reading on the left
    depth = decode_depth(depth_for_view(frame, 64), 64)
    assert not depth[:, :10].any() and np.allclose(depth[:, 40:], 2.0)


@pytest.mark.skipif(GODOT is None, reason="no Godot binary")
def test_godot_robot_body_bumps_charges_and_hears_the_owner_in_its_room():
    from websockets.sync.client import connect

    server = GodotWorld()                                         # headless: no eyes needed
    try:
        world = server.client(timeout=60, audio=True, sensors="optimus_like")
        obs = world.join("Bot")
        assert obs.body.battery == pytest.approx(0.8, abs=0.01) and obs.body.energy == obs.body.battery
        world.place("Bot", 4.6, 7.0, 0.0)                         # the bedroom's east wall ahead
        bumps, pain = [], 0.0
        for _ in range(10):
            obs = world.act("Bot", Action(forward=1.0))
            bumps += [c for c in obs.body.contacts if c.kind == "bump"]
            pain = max(pain, obs.body.pain)
        assert bumps and bumps[0].part == "torso" and bumps[0].impact > 500.0 and pain > 0.1
        charger = next(t for t in world.snapshot()["things"] if t["kind"] == "charger")
        world.place("Bot", charger["x"], charger["y"] - 0.55, 1.5708)
        events, start = [], None
        for _ in range(8):
            obs = world.act("Bot", Action())
            start = obs.body.battery if start is None else start
            events += obs.events
        assert "you are charging" in events and obs.body.charging and obs.body.battery > start
        # The owner speaks half a metre away, in the bedroom: its ears hear the room too.
        world.place("Bot", 3.0, 6.0, 0.0)
        with connect(server.url, max_size=None) as owner:
            owner.send(json.dumps({"type": "join", "name": "Owner", "kind": "visitor", "token": server.token}))
            assert json.loads(owner.recv(timeout=30))["type"] == "joined"
            world.place("Owner", 3.6, 6.0, 0.0)
            where = {a["name"]: (a["x"], a["y"]) for a in world.snapshot()["agents"]}
            apart = math.dist(where["Owner"], where["Bot"])
            rng = np.random.default_rng(3)
            pcm = (rng.normal(0.0, 3000.0, 4000)).clip(-32000, 32000).astype("<i2").tobytes()
            owner.send(json.dumps({"type": "audio", "rate": 16000}))
            owner.send(pcm)
            for _ in range(3):
                world.act("Bot", Action())
        heard = world.audio.get("Bot", [])
        assert heard
        got = np.frombuffer(heard[0][1], dtype="<i2").astype(float)
        sent = np.frombuffer(pcm, dtype="<i2").astype(float)
        assert len(got) == len(sent) and not np.array_equal(got, sent)
        # Delayed by the path (~0.6 m: ~28 samples), still the owner's voice.
        lag = int(np.argmax(np.correlate(got, sent[:3000], mode="valid")))
        assert lag == pytest.approx(apart / 343.0 * 16000, abs=2)
        world.close()
    finally:
        out = server.output()
        server.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]


def test_a_life_with_depth_asks_its_worlds_for_it():
    from brain.embodiment.growing import reference_worlds
    from live_in_world import world_factory
    from test_embodiment import tiny

    cfg = tiny("text,scene,depth", body_sensors="current")
    world = world_factory("inprocess", cfg)(0)
    obs = world.join("Ada")
    assert world.depth and obs.depth is not None and obs.body.temperatures
    fake = world_factory("fake", cfg)(0)
    assert fake.join("kit").depth is not None
    for made in reference_worlds(cfg, 2):
        inner = getattr(made, "world", made)
        assert inner.depth and inner.sensors == "current"
