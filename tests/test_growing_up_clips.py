"""Voice clips and face crops, kept by consent (``brain/memory/clips.py``, docs/research/consent.md).

* version 2 of the consent text adds them as boxes ticked apart: never a default, refused under
  version 1; someone who agreed to version 1 agrees again first, and nothing of this is kept
  under a version 1 consent;
* the owner's are kept by the owner's decision; a stranger's never;
* the store keeps a few seconds a clip, the newest few; a withdrawal deletes them; a trip holds
  them back for anyone held back and puts them back home;
* a new speaker model's prints are made again from them, and the life keeps them only by consent.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from brain.memory.clips import FACE_SIDE, VOICE_KEPT, VOICE_RATE, VOICE_SECONDS, Clips
from brain.memory.people import PeopleMemory
from brain.research.participants import (AGREEABLE, CONSENT_VERSION, KEPT_RAW, RECORDED, Consents, Registry,
                                         RegistryError, keeps)


def tone(seconds=6.0, rate=22_050, hz=220.0):
    t = np.arange(int(seconds * rate)) / rate
    return (0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32), rate


# ------------------------------------------------------------------ consent
def test_clips_are_ticked_apart_under_version_2_and_never_widen_version_1(tmp_path):
    assert CONSENT_VERSION == "2" and AGREEABLE == ("2",)        # version 1 agrees again first
    assert not set(KEPT_RAW) & set(RECORDED)                    # never a default
    registry = Registry.at(tmp_path)
    registry.add("Kari", "owner")
    old = registry.add("Anna", "researcher", text_version="2", recorded=[*RECORDED, "voice_clips"])
    old["consent"]["text_version"] = "1"                        # a version 1 consent, as made before
    plain = registry.add("Bo", "researcher", text_version="2")
    ticked = registry.add("Cleo", "guest", text_version="2", recorded=[*RECORDED, "voice_clips"])
    with pytest.raises(RegistryError):
        registry.add("Dag", "guest", text_version="1", recorded=["words", "voice_clips"])
    assert keeps(registry.people["Kari"], "voice_clips") and keeps(registry.people["Kari"], "face_crops")
    assert not keeps(old, "voice_clips") and not keeps(plain, "voice_clips")
    assert keeps(ticked, "voice_clips") and not keeps(ticked, "face_crops")
    assert not keeps(None, "voice_clips")                       # a stranger
    consents = Consents.of(registry.people)
    assert consents.keeps("cleo", "voice_clips") and not consents.keeps("Anna", "voice_clips")
    assert not consents.keeps("Someone", "voice_clips") and json.dumps(consents.kept_table())
    text = (pytest.importorskip("pathlib").Path(__file__).resolve().parents[1] / "docs" / "research"
            / "consent.md").read_text()
    assert "Version 2," in text and "What changed in version 2" in text and "| 2 |" in text


# ------------------------------------------------------------------ the store
def test_the_store_keeps_a_few_seconds_the_newest_few_and_forgets_them(tmp_path):
    clips = Clips(tmp_path)
    waveform, rate = tone()
    for when in range(VOICE_KEPT + 3):
        assert clips.add_voice("P0001", waveform, rate, when=float(when)) is not None
    kept = clips.voices("P0001")
    assert len(kept) == VOICE_KEPT and all(r == VOICE_RATE for _, r in kept)
    assert all(len(w) == int(VOICE_SECONDS * VOICE_RATE) for w, _ in kept)
    assert clips.add_voice("P0001", np.zeros(1000, np.float32), rate) is None    # silence: nothing
    path = clips.add_face("P0002", np.full((400, 400, 3), 200, np.uint8), view="abc")
    clips.add_face("P0002", np.full((40, 40, 3), 90, np.uint8), view="def", when=time.time() + 1)
    (image, view), (small, _) = clips.faces("P0002")
    assert path.exists() and image.shape == (FACE_SIDE, FACE_SIDE, 3) and view == "abc"
    assert small.shape == (40, 40, 3)                           # kept as it is
    assert clips.people() == ["P0001", "P0002"] and clips.forget("P0001") == VOICE_KEPT
    assert clips.people() == ["P0002"]


def test_a_withdrawal_deletes_their_clips_with_the_rest_of_them(tmp_path):
    memory = PeopleMemory(tmp_path)
    person = memory._new(when=0.0, name="Anna")
    Clips(tmp_path).add_voice(person.pid, *tone())
    memory.forget(person.pid)
    assert Clips(tmp_path).people() == []


def test_the_life_keeps_a_clip_only_by_consent(tmp_path):
    from types import SimpleNamespace

    from brain.memory.recollection import LifeMemory

    life = LifeMemory(tmp_path / "memory")
    owner = life.people._new(when=0.0, name="Kari")
    owner.owner = True
    guest = life.people._new(when=0.0, name="Bo")
    heard = life._sound_of(SimpleNamespace(audio=tone()[0], rate=22_050))
    life._keep_clip(owner, "voice_clips", heard, 100.0)
    life._keep_clip(guest, "voice_clips", heard, 100.0)                       # no consent
    clips = Clips(life.people.root)
    assert clips.people() == [owner.pid]
    life._keep_clip(owner, "voice_clips", heard, 200.0)                       # too soon again
    assert len(clips.voices(owner.pid)) == 1
    life.keeps = lambda person, kind: person.name == "Bo" and kind == "voice_clips"
    life._keep_clip(guest, "voice_clips", heard, 300.0)
    assert guest.pid in clips.people()


def test_voice_prints_are_made_again_from_the_clips(tmp_path):
    from brain.growth.senses import reembed_voices

    memory = PeopleMemory(tmp_path)
    kept = memory._new(when=0.0, name="Kari")
    other = memory._new(when=0.0, name="Bo")
    for when, hz in ((1.0, 200.0), (2.0, 210.0)):
        Clips(tmp_path).add_voice(kept.pid, *tone(hz=hz), when=when)

    def embed(waveform, rate):                         # a new speaker model, made up
        spectrum = np.abs(np.fft.rfft(waveform[:4096]))[:16]
        return "speaker:new", spectrum / max(np.linalg.norm(spectrum), 1e-9)
    used = reembed_voices(memory, tmp_path, embed)
    assert used == {kept.pid: 2} and memory.prints.has("speaker:new", kept.pid)
    assert not memory.prints.has("speaker:new", other.pid)


def test_a_trip_holds_back_the_clips_of_those_held_back_and_puts_them_back(tmp_path):
    from brain import trip

    life = tmp_path / "life"
    people = life / "checkpoints" / "memory" / "people"
    PeopleMemory(people).save()
    Clips(people).add_voice("P0002", *tone())
    Clips(people).add_voice("P0001", *tone())
    rel = people.relative_to(life).as_posix()
    the_plan = {"held": ["R01"], "unconsented": [], "folders": {rel: ["P0002"]}}
    original = trip._held_pids
    trip._held_pids = lambda plan: {rel: ["P0002"]}
    try:
        info = trip.pack(life, tmp_path / "record", tmp_path / "out", the_plan, held=tmp_path / "held",
                         volumes=("life",))
    finally:
        trip._held_pids = original
    names = list(info["manifest"]["life"])
    assert any("/clips/P0001/" in n for n in names) and not any("/clips/P0002" in n for n in names)
    trip.land(tmp_path / "out", "life", tmp_path / "there")
    assert not (tmp_path / "there" / rel / "clips" / "P0002").exists()
    assert trip.put_back(tmp_path / "held", tmp_path / "there")["restored"] >= 1
    assert Clips(tmp_path / "there" / rel).voices("P0002")


def test_the_nightly_backup_keeps_them():
    """The backup copies the life's home but its secrets: the people memory, clips with it."""
    import fnmatch

    from brain.backup import SECRETS

    clip = "/life-home/human-brain-project/checkpoints/memory/people/clips/P0001/voice/1.npz"
    assert not any(fnmatch.fnmatch(clip, p) or fnmatch.fnmatch(clip, p.rstrip("/") + "/*") or clip.startswith(p)
                   for p in SECRETS)


def test_a_robot_cameras_kept_crop_gives_its_face_view_back_through_new_eyes(tmp_path):
    """A face seen only through a robot's sharper camera is not in the day's archive: its view is
    made again from the crop kept by consent, and without one it is counted as not made."""
    pytest.importorskip("av")
    from brain.growth import senses
    from brain.memory.faces import Sightings, digest, embed_with
    from brain.regions import frozen

    def encoder(width, seed):
        return frozen.VisionEncoder.build(frozen.stand_in_specs(image_size=28, width=width, seed=seed)[frozen.VISION])
    old, new = encoder(32, 0), encoder(48, 1)
    people = PeopleMemory(tmp_path / "people")
    kept, other = people._new(when=0.0, name="Ada"), people._new(when=0.0, name="Bo")
    log = Sightings(tmp_path / "people")
    for person, colour in ((kept, (230, 40, 40)), (other, (40, 60, 230))):
        face = np.zeros((64, 64, 3), np.uint8)
        face[8:56, 8:56] = colour
        cue, view = embed_with(old, face)
        people.banks[person.pid][cue] = view[None]
        person.faces_met = [cue]
        log.add(10.0, [0.2, 0.2, 0.6, 0.6], 448, cue, view, full=True)       # a robot's frame
        if person is kept:
            Clips(tmp_path / "people").add_face(person.pid, face, when=10.0, view=digest(view))
    (tmp_path / "frames").mkdir()
    remade = senses.reembed_faces(people, tmp_path / "frames", lambda image: embed_with(old, image),
                                  lambda image: embed_with(new, image), folder=tmp_path / "people")
    assert remade.made == 1 and remade.sharper == 1 and remade.people == {kept.pid: 1}, remade.words()
    assert remade.space in people.banks[kept.pid] and remade.space not in people.banks[other.pid]


def test_the_life_keeps_a_robot_cameras_crop_of_the_owner_and_of_no_one_else(tmp_path):
    """Seeing the owner through a robot camera sharper than its view, the life keeps a crop of
    their face (the owner's decision); a guest without consent: none."""
    from test_faces import Clock, _face_to_face, _life, _person, _world

    for owner in (True, False):
        clock = Clock()
        life, _, _ = _life(tmp_path / str(owner), clock)
        world = _world(view=112)
        obs = _face_to_face(world)
        sharp = np.frombuffer(obs.view, np.uint8).reshape(112, 112, 3).repeat(2, 0).repeat(2, 1)
        obs.full_view = np.ascontiguousarray(sharp)                 # what a robot's bridge sets
        life.observe(obs)
        marit = life.people.by_track(f"{life.run}:{_person(obs).id}")
        assert marit is not None
        marit.owner = owner
        clock.now += 30.0
        life.observe(obs)
        kept = Clips(life.people.root).faces(marit.pid)
        assert bool(kept) == owner, (owner, len(kept))
        if owner:
            image, view = kept[0]
            from brain.memory.faces import crop

            plain = crop(np.frombuffer(obs.view, np.uint8).reshape(112, 112, 3), _person(obs).face)
            assert image.shape[0] > 1.5 * plain.shape[0] and view        # the sharper frame's
        life.close()


def test_a_microphone_clip_is_kept_only_of_a_voice_surely_theirs(tmp_path):
    from brain.memory.recollection import LifeMemory

    now = [1_000_000.0]
    life = LifeMemory(tmp_path / "memory", clock=lambda: now[0])
    owner = life.people._new(when=0.0, name="Kari")
    owner.owner = True
    waveform, rate = tone(hz=180.0)
    life.heard("", "who is this", waveform=waveform, rate=rate)        # nobody sure: no clip
    assert Clips(life.people.root).people() == []
    now[0] += 10.0
    life.heard("Kari", "it is me", waveform=waveform, rate=rate)       # she says who she is
    assert len(Clips(life.people.root).voices(owner.pid)) == 1
    life.close()


def test_a_withdrawal_through_governance_removes_their_clips_and_says_how_many(tmp_path):
    from test_research_governance import NAME, Clock, build_life

    from brain.research import governance as gov

    stores = build_life(tmp_path, Clock())
    folder = stores.memory / "people"
    pid = PeopleMemory.load(folder).by_name(NAME).pid
    Clips(folder).add_voice(pid, *tone())
    Clips(folder).add_face(pid, np.full((50, 50, 3), 120, np.uint8), view="v")
    report = gov.forget_person(NAME, stores, today="2027-01-06", log=lambda line: None)
    assert report.complete, report.describe()
    assert report.stores["people_memory"]["voice_clips"] == 1 and report.stores["people_memory"]["face_crops"] == 1
    assert Clips(folder).people() == []


def test_a_new_speaker_model_takes_its_prints_from_the_clips_and_can_be_taken_back(tmp_path):
    from brain.config import Config
    from brain.growth import senses
    from brain.regions import frozen

    memory = PeopleMemory(tmp_path)
    kept, without = memory._new(when=0.0, name="Kari"), memory._new(when=0.0, name="Bo")
    memory.prints.add("speaker:old", without.pid, np.ones(8, np.float32) / np.sqrt(8), 1.0)
    for when, hz in ((1.0, 200.0), (2.0, 230.0)):
        Clips(tmp_path).add_voice(kept.pid, *tone(hz=hz), when=when)
    cfg = Config()
    speaker = frozen.SpeakerEncoder.build(frozen.speaker_spec("stand-in:16:3"))
    switched = senses.switch_voices(cfg, "stand-in:16:3", memory, tmp_path, speaker)
    cue = next(c for c in memory.prints.prints if c != "speaker:old")
    assert switched.used == {kept.pid: 2} and memory.prints.has(cue, kept.pid)
    assert cfg.speaker_encoder == "stand-in:16:3" and "1 without clips" in switched.detail
    switched.take_back()
    assert cue not in memory.prints.prints and cfg.speaker_encoder == Config().speaker_encoder
    assert memory.prints.has("speaker:old", without.pid)
