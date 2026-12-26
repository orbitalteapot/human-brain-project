"""Upgraded senses without forgetting faces (``brain/growth/senses.py``, docs/growing-up.md).

* where each kept face view was seen is kept beside the people memory, and only for views it
  still keeps;
* when its eyes' encoder changes, every face view is made again from the archived frame it was
  seen in, checked by the old encoder first, and its people are recognised in the new space;
  the old views stay;
* a bridge fitted on paired features carries the new encoder's features to the old space, its
  error measured on held-out pairs; a brain with one sees through it, and a brain without is
  exactly as it was;
* voice prints are made again from clips kept by consent: the plan says so.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import torch

pytest.importorskip("av")

from brain.growth import senses  # noqa: E402
from brain.memory.faces import Sightings, crop, digest, embed_with  # noqa: E402
from brain.memory.people import PeopleMemory  # noqa: E402
from brain.regions import frozen  # noqa: E402

FACES = {"Ada": (230, 40, 40), "Bo": (40, 60, 230)}
BOXES = [[0.2, 0.2, 0.6, 0.6], [0.3, 0.25, 0.75, 0.7], [0.15, 0.3, 0.55, 0.7]]


def picture(colour, box, side=128):
    """A smooth frame with a coloured square where a face would be."""
    y, x = np.mgrid[0:side, 0:side]
    frame = np.stack([x, y, (x + y) // 2], axis=-1).astype(np.uint8)
    left, top, right, bottom = (int(round(v * side)) for v in box)
    frame[top:bottom, left:right] = colour
    return frame


def encoders():
    old = frozen.VisionEncoder.build(frozen.stand_in_specs(image_size=28, width=32, seed=0)[frozen.VISION])
    new = frozen.VisionEncoder.build(frozen.stand_in_specs(image_size=28, width=48, seed=1)[frozen.VISION])
    return old, new


@pytest.fixture
def lived(tmp_path):
    """A day archived (one stretch, a person's face in each third frame) and the people memory that
    kept those faces, with where each was seen."""
    from brain.embodiment.day_frames import FPS, Day

    old, _ = encoders()
    frames, seen = [], []
    t1, count = 1_000_000.0, 18
    t0 = t1 - count / FPS
    for j in range(count):                     # a person a half, in three places, three frames each
        name = list(FACES)[j // 9]
        box = BOXES[(j // 3) % len(BOXES)]
        frames.append(picture(FACES[name], box))
        if j % 3 == 1:
            seen.append((name, box, t0 + (j + 1) / FPS, j))
    stack = np.stack([f.transpose(2, 0, 1) for f in frames])
    assert Day(tmp_path / "frames", "2027-01-05").write_segment(
        [({"source": "spill/1", "index": 1, "lead": 0, "t0": t0, "t1": t1, "sampled": True, "open": False},
          stack)], log=lambda line: None)
    people = PeopleMemory(tmp_path / "people")
    for name in FACES:
        people._new(when=0.0, name=name)
    log = Sightings(tmp_path / "people")
    for name, box, t, j in seen:
        cue, view = embed_with(old, crop(frames[j], box))
        person = people.by_name(name)
        bank = people.banks[person.pid]
        bank[cue] = view[None] if cue not in bank else np.concatenate([bank[cue], view[None]])
        person.faces_met = list(dict.fromkeys(person.faces_met + [cue]))
        log.add(t, box, 128, cue, view)
    return people, tmp_path, frames


def test_where_a_kept_view_was_seen_is_kept_and_nothing_else(lived):
    people, root, _ = lived
    log = Sightings(root / "people")
    extra = np.ones(32, np.float32) / np.sqrt(32)
    log.add(5.0, [0, 0, 1, 1], 64, "face:x", extra)
    assert log.of(extra) is not None
    people.save()
    assert log.of(extra) is None
    for bank in people.banks.values():
        for rows in bank.values():
            assert all(log.of(row) is not None for row in rows)
    assert digest(extra) not in {r["view"] for r in log.rows()}


def test_its_faces_are_made_again_through_new_eyes_and_it_still_knows_them(lived):
    people, root, _ = lived
    old, new = encoders()
    old_cue = next(iter(next(iter(people.banks.values()))))
    remade = senses.reembed_faces(people, root / "frames", lambda image: embed_with(old, image),
                                  lambda image: embed_with(new, image), folder=root / "people")
    assert remade.made == 6 and not remade.not_same and not remade.not_found, remade.words()
    assert remade.space.startswith("face:") and remade.space != old_cue
    for person in people:
        bank = people.banks[person.pid]
        assert old_cue in bank and len(bank[remade.space]) == len(bank[old_cue])
        assert remade.space in person.faces_met
        for row in range(len(bank[remade.space])):
            view = bank[remade.space][row]
            rest = np.delete(bank[remade.space], row, axis=0)
            bank[remade.space] = rest
            try:
                assert people.identify(cues={remade.space: view}).person.pid == person.pid
            finally:
                bank[remade.space] = np.insert(rest, row, view, axis=0)


def test_a_frame_that_does_not_give_back_the_view_is_not_used(lived):
    import json

    people, root, _ = lived
    old, new = encoders()
    log = Sightings(root / "people")
    rows = log.rows()
    by_view = {r["view"]: r for r in rows}
    kept = []
    for bank in people.banks.values():                 # views no frame of the archive gives back
        for cue in bank:
            for row in bank[cue]:
                kept.append(dict(by_view[digest(row)], view=digest(-row)))
            bank[cue] = -bank[cue]
    log.path.write_text("".join(json.dumps(r) + "\n" for r in kept))
    remade = senses.reembed_faces(people, root / "frames", lambda image: embed_with(old, image),
                                  lambda image: embed_with(new, image), folder=root / "people")
    assert remade.made == 0 and remade.not_same == 6


def test_a_bridge_carries_new_features_to_the_old_space_and_says_how_well(lived):
    _, _, frames = lived
    old, new = encoders()
    news, olds = senses.paired_features(iter(frames * 3), old, new)
    bridge = senses.fit_bridge(news, olds)
    assert bridge.linear.in_features == 48 and bridge.linear.out_features == 32
    assert 0.0 <= float(bridge.error) < 1.0
    exact = senses.fit_bridge(olds, olds)               # the same encoder: carried as it was
    assert float(exact.error) < 0.05


def test_a_brain_sees_through_its_bridge_and_one_without_is_as_it_was():
    from brain.brain import Brain
    from brain.config import Config

    cfg = dataclasses.replace(Config(), model_dim=64, transformer_heads=4, memory_dim=96, transformer_layers=1,
                              temporal_encoder_layers=1, text_encoder_layers=1, language_production_layers=1,
                              narrative_layers=1, video_frames=2, num_object_slots=3, workspace_audio_tokens=4,
                              workspace_text_tokens=4, workspace_memory_tokens=2, text_tokens=32,
                              param_dtype="fp32", senses="pretrained", vision_encoder="stand-in:32",
                              hearing_encoder="stand-in:32", image_size=28, patch_size=7,
                              modalities=("text", "vision"))
    torch.manual_seed(0)
    plain = Brain(cfg)
    assert plain.vision_bridge is None
    assert not any(k.startswith("vision_bridge") for k in plain.state_dict())
    bridged = Brain(dataclasses.replace(cfg, vision_bridge="48>32"))
    assert set(bridged.state_dict()) - set(plain.state_dict()) == {
        "vision_bridge.linear.weight", "vision_bridge.linear.bias", "vision_bridge.error"}
    assert not any(p.requires_grad for p in bridged.vision_bridge.parameters())
    seen = bridged.vision_bridge.bridge({"patches": torch.randn(1, 2, 16, 48), "cls": torch.randn(1, 2, 48)})
    assert seen["patches"].shape[-1] == 32 and seen["cls"].shape[-1] == 32


def test_the_plan_says_what_is_kept_and_how_voice_prints_are_made_again():
    from brain.config import PRESETS, Config, apply_preset

    cfg = apply_preset(Config(), "small-donor")
    planned = senses.plan(dataclasses.replace(cfg, speaker_encoder="microsoft/wavlm-base-plus-sv"), "spark-max")
    assert planned["changes"] == {"vision_encoder": "facebook/dinov2-large"}
    assert any("made again" in line for line in planned["lines"])
    voice = senses.plan(cfg, "small-donor")
    assert not voice["changes"]
    other = dataclasses.replace(cfg)
    other.speaker_encoder = "microsoft/wavlm-large"
    lines = senses.plan(other, "small-donor")["lines"]
    assert any("made again from the short clips" in line for line in lines)
    assert "spark-max" in PRESETS
