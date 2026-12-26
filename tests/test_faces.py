"""Knowing a face from its own eyes: the world says where a face is, the life crops it,
the borrowed vision encoder embeds it, and the people memory takes it as a face cue.

A tiny randomly initialised DINOv2 built from a ``transformers`` config stands in for
``facebook/dinov2-base`` (nothing is downloaded; Hugging Face is not reached): it carries
the real code path — the world's face box, the crop, the feature source, the people
memory, enrolment — not a verdict on how well DINOv2 knows faces (``scripts/measure_faces.py``
measures that, on the machine that holds it).
"""

from __future__ import annotations

import importlib.util
import itertools
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from brain.memory import faces
from brain.memory.people import PeopleMemory
from brain.memory.recollection import LifeMemory
from brain.regions import frozen
from brain.regions.sources import LocalFeatures

ROOT = Path(__file__).resolve().parent.parent
SPEC = frozen.stand_in_specs(image_size=28, width=32)[frozen.VISION]
CUE = faces.cue_for(frozen.build_encoder(SPEC).digest())


class Holder:
    """A ``Brain``, as far as looking goes: its feature source."""

    def __init__(self, source=None):
        self.feature_source = source


class Clock:
    def __init__(self, start: float = 1_000_000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now


def _world(view: int = 112):
    from world import World

    world = World(seed=0, clock="sim", start="12:00", people=True, eyes=True, view_size=view)
    world.join("Ada")
    return world


def _face_to_face(world, name: str = "Marit", distance: float = 1.2, towards: bool = True):
    """``name`` stands ``distance`` in front of the being, facing it (or turned away)."""
    me, other = world.agent("Ada"), next(a for a in world.agents.values() if a.name == name)
    other.present = True
    other.x = me.x + distance * math.cos(me.heading)
    other.y = me.y + distance * math.sin(me.heading)
    other.heading = me.heading + (math.pi if towards else 0.0)
    for someone in world.agents.values():         # nobody else in the way
        if someone is not me and someone is not other and someone.kind == "person":
            someone.present = False
    return world.observe("Ada")


def _life(tmp_path, clock=None, source="stand-in"):
    life = LifeMemory(tmp_path / "memory", clock=clock or Clock(), block=256, lists=16)
    holder = Holder(LocalFeatures({frozen.VISION: SPEC}, "cpu") if source == "stand-in" else source)
    said = []
    life.faces = faces.FaceListener(log=said.append, clock=life.now)
    life.faces.attach(holder)
    return life, holder, said


def _person(obs):
    return next(s for s in obs.seen if s.kind == "person")


def _face_views(life, pid):
    return {c: len(b) for c, b in life.people.banks.get(pid, {}).items() if faces.is_face(c)}


# ------------------------------------------------------------------ the world says where
def test_the_world_gives_the_box_of_a_face_turned_towards_it_and_none_from_behind():
    world = _world(view=224)
    obs = _face_to_face(world)
    seen = _person(obs)
    left, top, right, bottom = seen.face
    assert 0.0 < left < 0.5 < right < 1.0 and top < bottom
    image = np.frombuffer(obs.view, np.uint8).reshape(224, 224, 3)
    inside = image[int(top * 224) + 2:int(bottom * 224) - 2, int(left * 224) + 2:int(right * 224) - 2]
    skin = np.asarray(world.looks.person("Marit").skin_color)
    # Her face is what is in the box: mostly her skin (in the room's light), not the wall.
    tone = inside.reshape(-1, 3).astype(float) / 255.0
    lit = tone / np.maximum(tone.max(axis=1, keepdims=True), 1e-6)
    assert (np.abs(lit - skin / skin.max()).max(axis=1) < 0.12).mean() > 0.5
    behind = _person(_face_to_face(world, towards=False))
    assert behind.face == [], "seen from behind: no face"
    assert "face" not in obs.to_dict()["seen"][0] or obs.to_dict()["seen"][0]["face"]
    plain = world.observe("Ada").to_dict()
    from world.api import Observation

    assert Observation.from_dict(plain).seen[0].face == _person(world.observe("Ada")).face


LOOKS = json.loads((ROOT / "tests" / "looks.json").read_text(encoding="utf-8"))


def test_the_reference_world_draws_everyone_as_the_vectors_godot_is_held_to_say():
    from world.being import default_looks, mixed_hash, name_hash

    # Godot's String.hash (djb2): checked against Godot 4.4.1 (tests/godot_look_checks.gd).
    assert {n: name_hash(n) for n in LOOKS["hash"]} == LOOKS["hash"]
    assert {n: mixed_hash(n) for n in LOOKS["mixed"]} == LOOKS["mixed"]
    looks = default_looks()
    now = {"household": {n: looks.person(n).to_dict() for n in LOOKS["household"]},
           "visitors": {n: looks.named(n).to_dict() for n in LOOKS["visitors"]}}
    for part in ("household", "visitors"):
        assert json.loads(json.dumps(now[part])) == LOOKS[part], (
            f"tests/looks.json's {part} is not what the reference world draws now: {json.dumps(now[part])}")
    from world import World

    world = World(seed=0, clock="sim", start="12:00", people=True)
    for agent in world.agents.values():                 # the world draws the household in their own
        assert world.looks.drawn(agent) == looks.person(agent.name), agent.name


def test_no_two_people_of_the_house_and_not_the_being_look_alike():
    from world.being import Looks, default_looks, in_words, load_look

    household = json.loads((ROOT / "world" / "household.json").read_text(encoding="utf-8"))
    names = [card["name"] for card in household["household"]]
    looks = default_looks()
    assert sorted(looks.people) == sorted(names), "everyone in the house has a look of their own"
    being = load_look()
    faces = {n: looks.person(n) for n in names}
    for a, b in itertools.combinations(names, 2):
        assert faces[a].words() != faces[b].words(), (a, b)
        # Their faces (skin and hair: the eyes are a few pixels) differ too.
        assert (faces[a].skin, faces[a].hair) != (faces[b].skin, faces[b].hair), (a, b)
    for name, look in faces.items():
        assert (look.skin, look.hair) != (being.skin, being.hair), name
    # Each keeps the skin tone their name gave them before, and the household is not uniform.
    assert {n: faces[n].skin for n in names} == {"Marit": "brown", "Tobias": "light", "Ingrid": "brown",
                                                   "Nora": "olive"}
    assert len({f.eyes for f in faces.values()}) > 1 and len({f.hair for f in faces.values()}) > 1
    # Nobody without a look of their own has the face of the being or of one of the house,
    # and the faces by name are many: two thousand names draw most of them.
    drawn = [looks.named(f"visitor {i}") for i in range(2000)]
    assert not {(d.skin, d.hair) for d in drawn} & ({(f.skin, f.hair) for f in faces.values()}
                                                       | {(being.skin, being.hair)})
    assert len({d.skin for d in drawn}) == len(looks.palette["skin"])
    assert len({tuple(d.words().values()) for d in drawn}) >= 150
    # Another being file's look is not given to a visitor either.
    other = Looks(in_words({"skin": "brown", "hair": "black", "eyes": "green"}, looks.palette, "another"),
                  looks.palette, looks.people)
    assert all((d.skin, d.hair) != ("brown", "black") for d in (other.named(f"visitor {i}") for i in range(2000)))


def test_a_household_look_the_palette_does_not_give_is_refused(tmp_path):
    from world.being import Looks

    household = json.loads((ROOT / "world" / "household.json").read_text(encoding="utf-8"))
    household["household"][0]["look"] = {"skin": "brown", "hair": "purple", "eyes": "brown"}
    path = tmp_path / "household.json"
    path.write_text(json.dumps(household), encoding="utf-8")
    with pytest.raises(ValueError, match="Marit's hair is 'purple'"):
        Looks.load(None, path)
    del household["household"][0]["look"]                # without one: drawn by her name
    path.write_text(json.dumps(household), encoding="utf-8")
    looks = Looks.load(None, path)
    assert looks.person("Marit") is None and looks.of("Marit") == looks.named("Marit")


# ------------------------------------------------------------------ the cue reaches the memory
def test_a_face_in_view_reaches_the_people_memory_as_a_face_cue(tmp_path):
    clock = Clock()
    life, _, said = _life(tmp_path, clock)
    world = _world()
    obs = _face_to_face(world)
    life.observe(obs)
    marit = life.people.by_track(f"{life.run}:{_person(obs).id}")
    assert marit is not None
    assert _face_views(life, marit.pid) == {CUE: 1}, "her face, kept as one view"
    assert life.faces.looks == 1 and not said
    life.observe(obs)                                    # the next tick: not looked at again yet
    assert life.faces.looks == 1
    clock.now += faces.EVERY + 0.1
    life.observe(obs)                                    # every few seconds, while following her
    assert life.faces.looks == 2
    life.close()


def test_a_person_seen_from_behind_gives_no_face_cue(tmp_path):
    life, _, _ = _life(tmp_path)
    obs = _face_to_face(_world(), towards=False)
    life.observe(obs)
    person = life.people.by_track(f"{life.run}:{_person(obs).id}")
    assert person is not None and _face_views(life, person.pid) == {}
    assert life.faces.looks == 0, "no face, so nothing was asked of the encoder"
    life.close()


def test_without_an_encoder_served_it_says_so_once_and_knows_people_without_faces(tmp_path):
    life, holder, said = _life(tmp_path, source=None)
    obs = _face_to_face(_world())
    life.observe(obs)
    life.clock.now += faces.EVERY + 1
    life.observe(obs)
    assert len(said) == 1 and "vision encoder" in said[0], "said once, not at every look"
    holder.feature_source = LocalFeatures({frozen.VISION: SPEC}, "cpu")
    life.clock.now += faces.EVERY + 1
    life.observe(obs)
    assert len(said) == 2 and "served again" in said[1]
    life.close()


def test_a_tiny_or_cut_off_face_is_not_looked_at():
    image = np.zeros((64, 64, 3), np.uint8)
    assert faces.crop(image, [0.5, 0.5, 0.55, 0.55]) is None            # 3 pixels across
    assert faces.crop(image, [1.2, 0.2, 1.5, 0.5]) is None              # outside the view
    edge = faces.crop(image, [-0.1, 0.2, 0.25, 0.55])                    # half outside: kept, padded
    assert edge is not None and edge.shape[0] == edge.shape[1]


# ------------------------------------------------------------------ sharper sight
@pytest.mark.parametrize("distance", [1.0, 2.5, 4.0])
def test_a_face_at_448_px_is_at_least_twice_as_many_pixels_across_as_at_224(distance):
    """The presets' eyes render 448 px: the same face at the same distance is twice the
    pixels across (MIN_PIXELS stays a floor in pixels: at 4 m a face is made out at 448 px
    and not at 224)."""
    crops = {}
    for view in (224, 448):
        world = _world(view=view)
        me = world.agent("Ada")
        me.x, me.y, me.heading = 6.0, 1.0, 1.3962634                 # the hall, its length ahead
        obs = _face_to_face(world, distance=distance)
        left, top, right, bottom = _person(obs).face
        crops[view] = ((right - left) * view, faces.crop(obs.view, _person(obs).face, view))
    assert crops[448][0] >= 2.0 * crops[224][0] - 0.5
    assert crops[448][1] is not None and crops[448][1].shape[0] >= 2 * crops[224][0]
    if distance == 4.0:
        assert crops[224][1] is None and crops[448][0] > faces.MIN_PIXELS > crops[224][0]


def test_a_face_is_cropped_from_the_eyes_own_frame_and_resized_to_the_encoders_input():
    spec = frozen.stand_in_specs(image_size=56, width=32)[frozen.VISION]
    source = LocalFeatures({frozen.VISION: spec}, "cpu")
    assert faces.input_size(source) == 56
    asked = []
    real = source.encode
    source.encode = lambda modality, raw, **kw: asked.append(tuple(raw.shape)) or real(modality, raw, **kw)
    looker = faces.FaceListener(log=lambda *_: None)
    looker.attach(Holder(source))
    rng = np.random.default_rng(0)
    view = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    box = [0.4, 0.4, 0.6, 0.6]                                   # 12.8 pixels of the view
    found = looker.cues(view, box, 64)
    assert asked[-1] == (1, 1, 3, 56, 56), "resized to the encoder's input, not sent as cut"
    # The same face, as the encoder makes it from the crop itself: one function.
    alone = frozen.build_encoder(spec)
    assert np.allclose(next(iter(found.values())), faces.embed_with(alone, faces.crop(view, box))[1], atol=1e-3)
    # A camera sharper than its view: the face is cut from the camera's own square.
    full = np.repeat(np.repeat(view, 4, axis=0), 4, axis=1)       # 256 px, the same framing
    dark = np.zeros_like(view)                                     # the view says nothing
    took = looker.cues(dark, box, 64, full=full)
    sharp = faces.crop(full, box)
    assert sharp.shape[0] >= 3 * faces.crop(view, box).shape[0] and asked[-1] == (1, 1, 3, 56, 56)
    assert np.allclose(next(iter(took.values())), faces.embed_with(alone, sharp)[1], atol=1e-3)
    tiny = np.zeros((32, 32, 3), np.uint8)
    assert looker.cues(tiny, [0.45, 0.45, 0.55, 0.55], 32, full=None) == {}, "under MIN_PIXELS"


def test_the_robots_bridge_keeps_its_cameras_own_square_for_a_face():
    from world.robot.perception import square_frame, square_view
    from world.robot.driver import CameraFrame

    image = np.arange(120 * 160 * 3, dtype=np.uint32).astype(np.uint8).reshape(120, 160, 3)
    frame = CameraFrame(color=image.tobytes(), width=160, height=120)
    full = square_frame(frame)
    assert full.shape == (120, 120, 3) and np.array_equal(full, image[:, 20:140])
    view = np.frombuffer(square_view(frame, 60), np.uint8).reshape(60, 60, 3)
    assert np.array_equal(view, full[::2, ::2])


# ------------------------------------------------------------------ recognition
def _cluster(rng, centre, n, spread=0.08):
    return [faces.unit(centre + spread * rng.standard_normal(centre.size)) for _ in range(n)]


def test_a_known_face_raises_recognition_when_the_voice_is_absent():
    rng = np.random.default_rng(0)
    cue = CUE
    marit, tobias = faces.unit(rng.standard_normal(32)), faces.unit(rng.standard_normal(32))
    memory = PeopleMemory()
    when = 0.0
    for name, centre in (("Marit", marit), ("Tobias", tobias)):
        for view in _cluster(rng, centre, 3):
            when += 700.0
            memory.perceive({cue: view}, name=name, when=when)            # met by name, face seen
    # Later, silent (no voice), no name, no track: her face alone.
    unseen = {"world": np.array([0.5, 0.5, 0.5, 0.85, 0.0], np.float32)}
    without = memory.identify(unseen)
    assert without.person is None, "nothing to go on without her face"
    found = memory.identify({cue: _cluster(rng, marit, 1)[0]})
    assert found.person is not None and found.person.name == "Marit" and found.evidence > 0
    assert found.cues[cue] > 0.8
    other = memory.identify({cue: _cluster(rng, tobias, 1)[0]})
    assert other.person is not None and other.person.name == "Tobias"
    stranger = memory.identify({cue: faces.unit(rng.standard_normal(32))})
    assert stranger.person is None, "a face it never saw is someone it does not know"


def test_her_face_through_its_own_eyes_raises_its_evidence_for_her(tmp_path):
    """The same path end to end: met by name in the house, then seen again in another run
    (a new body id, no name said): her face adds to what her look alone gives."""
    clock = Clock()
    life, _, _ = _life(tmp_path, clock)
    world = _world()
    obs = _face_to_face(world)
    seen = _person(obs)
    life.people.perceive({"world": np.asarray([0.1, 0.9, 0.1, 0.1, 0.0], np.float32)}, name="Marit",
                         when=clock())
    marit = life.people.by_name("Marit")
    life.people._learn(marit, life.faces.cues(obs.view, seen.face, obs.view_size), "", True)
    cue = CUE
    assert cue in life.people.banks[marit.pid]
    life.faces._looked.clear()
    query = life.faces.cues(obs.view, seen.face, obs.view_size)
    look = {"world": np.asarray([0.1, 0.9, 0.1, 0.1, 0.0], np.float32)}
    alone = life.people.identify(look)
    both = life.people.identify({**look, **query})
    assert both.person is not None and both.person.pid == marit.pid
    assert both.evidence > alone.evidence and both.cues[cue] > 0.99
    life.close()


# ------------------------------------------------------------------ enrolment
def _enrol():
    spec = importlib.util.spec_from_file_location("enrol_owner", ROOT / "scripts" / "enrol_owner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


def test_enrolment_stores_the_owners_face_through_the_vision_encoder(tmp_path, capsys):
    from PIL import Image

    rng = np.random.default_rng(1)
    photo = tmp_path / "me.png"
    picture = np.zeros((120, 160, 3), np.uint8)
    picture[20:100, 40:120] = (rng.random((80, 80, 3)) * 255).astype(np.uint8)
    Image.fromarray(picture).save(photo)
    state = tmp_path / "checkpoints" / "mind.state"
    assert _enrol()(["--name", "Alex", "--face", str(photo), "--face", str(photo), "--state", str(state),
                     "--vision-model", "stand-in", "--encode-on-coordinator"]) == 0
    out = capsys.readouterr().out
    assert "face: 1 view of your face" in out and "this machine" in out      # the same photo twice: one view
    memory = PeopleMemory.load(state.parent / "memory" / "people")
    owner = memory.owner
    assert owner is not None and owner.name == "Alex"
    assert [c for c in memory.banks[owner.pid] if faces.is_face(c)]
    # It is the crop the life's own listener makes of that face: a match, by face alone.
    import dataclasses

    from brain.config import Config

    enrolled = frozen.specs_for(dataclasses.replace(Config(), vision_encoder="stand-in",
                                                    modalities="text,vision"))[frozen.VISION]
    listener = faces.FaceListener(log=lambda _: None)
    listener.attach(LocalFeatures({frozen.VISION: enrolled}, "cpu"))
    cue = faces.cue_for(frozen.build_encoder(enrolled).digest())
    image = np.asarray(Image.open(photo).convert("RGB"))
    _, embedding = listener.embed(faces.crop(image, [0.125, 0.0, 0.875, 1.0], margin=0.0))
    found = memory.identify({cue: embedding})
    assert found.person is not None and found.person.owner
    # Without a host and without the flag: no face kept, and it says why.
    other = tmp_path / "other" / "mind.state"
    os.environ.setdefault("BRAIN_DEVICES", str(tmp_path / "devices.json"))
    assert _enrol()(["--name", "Alex", "--face", str(photo), "--state", str(other), "--vision-model",
                     "stand-in"]) == 0
    assert "face: none" in capsys.readouterr().out
    assert not [c for c in PeopleMemory.load(other.parent / "memory" / "people").banks.get(
        PeopleMemory.load(other.parent / "memory" / "people").owner.pid, {}) if faces.is_face(c)]


# ------------------------------------------------------------------ the robot's camera
def test_the_robots_detector_gives_a_face_and_its_depth_says_when_it_is_hidden():
    from world.robot.driver import CameraFrame, Detection, Pose, Sensing
    from world.robot.perception import Perception, face_in_view

    frame = CameraFrame(color=bytes(80 * 40 * 3), width=80, height=40, depth=np.full((40, 80), 2.0, np.float32))
    person = Detection(kind="person", box=(0.4, 0.1, 0.6, 0.9), distance=2.0, face=(0.45, 0.1, 0.55, 0.3),
                       bearing=0.0, elevation=0.0)
    assert face_in_view(person, frame, 2.0) == [0.4, 0.1, 0.6, 0.3]          # the 40x40 centre crop
    frame.depth[0:20, 30:50] = 0.6                                             # a hand before her face
    assert face_in_view(person, frame, 2.0) == []
    back = Detection(kind="person", box=(0.4, 0.1, 0.6, 0.9), distance=2.5, bearing=0.5,
                     elevation=0.0)                                          # from behind: no face found
    seen = Perception(detector=None).seen(Sensing(pose=Pose(), detections=[back, person], camera=None))
    assert sorted(len(s.face) for s in seen) == [0, 4]


def test_the_simulated_robot_passes_the_worlds_face_through_its_stand_in_detector():
    from world.robot.driver import CameraFrame
    from world.robot.perception import StandInDetector

    world = _world(view=112)
    obs = _face_to_face(world)
    frame = CameraFrame(color=obs.view, width=112, height=112, truth=list(obs.seen))
    found = [d for d in StandInDetector().detect(frame) if d.kind == "person"]
    assert found and tuple(found[0].face) == tuple(_person(obs).face)


# ------------------------------------------------------------------ the realistic world
GODOT = next((c for c in (os.environ.get("GODOT_BIN"), shutil.which("godot"), shutil.which("godot4")) if c), None)


@pytest.mark.skipif(GODOT is None, reason="no Godot binary (set GODOT_BIN)")
@pytest.mark.parametrize("view", [64, 448])
def test_godot_gives_a_face_box_for_a_face_towards_it_and_none_from_behind(view):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_realistic_world import GodotWorld

    from world.api import Action

    server = GodotWorld()
    try:
        world = server.client(timeout=60, view_size=view)
        world.join("Ada")
        world.scenario("unexpected_contents")             # Marit in the kitchen, the lights on
        world.place("Ada", 9.2, 2.0, 0.0)
        marit = [s for s in world.act("Ada", Action()).seen if s.kind == "person"]
        assert marit and len(marit[0].face) == 4 and abs(float(marit[0].state["facing"])) < math.pi / 2
        left, top, right, bottom = marit[0].face
        column = 0.5 - 0.5 * math.tan(marit[0].bearing) / math.tan(math.radians(45.0))
        assert left < column < right and top < bottom
        snapshot = {a["name"]: a for a in world.snapshot()["agents"]}
        world.place("Marit", snapshot["Marit"]["x"], snapshot["Marit"]["y"], 0.0)   # her back to it
        behind = [s for s in world.act("Ada", Action()).seen if s.kind == "person"]
        assert behind and behind[0].face == []
        world.close()
    finally:
        out = server.output()
        server.close()
    assert "SCRIPT ERROR" not in out, out[-3000:]
