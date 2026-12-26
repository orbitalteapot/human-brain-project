"""Sight from a rendered world, with borrowed senses: frames go to the feature hosts.

A being living in a world with eyes sees its rendered view. With borrowed senses
(``senses=pretrained``: DINOv2 and Whisper frozen on feature hosts) the frames are a
camera's: they go to a serving host **as raw frames** and come back as features — in
real time (``live_in_world.Living``: the session's perception), in accelerated life
(``Life``: perceived with them, and the step trains on the same features), and at night
(the day relived: the recorder keeps each tick's newest frame as bytes, the windows are
rebuilt, and the stretch's frames go to the host as raw input). This process never builds
a frozen encoder unless the owner said ``--encode-on-coordinator``; with no host, live
sight is unavailable (and it is told), never encoded here.

Hosts are second processes (``python -m brain.regionparallel host``) with small randomly
initialised stand-in encoders; nothing is downloaded.
"""

from __future__ import annotations

import ssl
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from brain.embodiment.fake_world import FakeWorld
from brain.embodiment.life import Life, Recorder
from brain.regions import frozen
from brain.regions.sources import HostFeatures, LocalFeatures

from test_borrowed_senses import borrowed, trainer_for

EMBODIED = "text,hearing,vision,scene"


def _cfg():
    return borrowed(modalities=EMBODIED, scene_objects=8)


def _args(tmp_path: Path, features) -> SimpleNamespace:
    return SimpleNamespace(
        world="fake", checkpoint=tmp_path / "brain.pt", state=tmp_path / "world.state",
        name="Nova", owner="Owner", kind="being", window="01:00-05:00",
        corpora=tmp_path / "corpora", journal=tmp_path / "journal.txt",
        workspace=tmp_path / "workspace", voice="", consult=[], no_mind=True, fast=True,
        total_steps=50, seed=0, features=features)


def _living(tmp_path, features, monkeypatch):
    import live_in_world

    monkeypatch.setattr(live_in_world, "world_factory",
                        lambda spec, cfg, seed=0, realtime=False:
                        (lambda i: FakeWorld(seed=5, render=True, chatter=0.0)))
    return live_in_world.Living(_args(tmp_path, features), _cfg(), torch.device("cpu"))


def test_recorded_frames_are_bytes_and_rebuild_each_ticks_window():
    cfg = _cfg()
    recorder = Recorder(cfg, 0, "kit")
    frames = [torch.full((3, 8, 8), i / 10.0) for i in range(1, 8)]

    class Tick:                                    # the fields Recorder touches
        def __init__(self):
            self.change, self.change_mask, self.value = [[0.0]], [0.0], 0.0

    for frame in frames:
        tick = Tick()
        recorder.add(tick, {"needs": torch.zeros(6)}, torch.zeros(4, dtype=torch.long),
                     frame=frame)
        assert tick.frame.dtype == torch.uint8 and tick.video is None
    stretch = recorder.stretches[1][1]             # ticks 4..6 (sequence_length 3)
    recorder._windows(1, stretch)
    window = stretch[0].video                      # tick 4: frames 3 and 4
    assert window.shape == (cfg.video_frames, 3, 8, 8)
    assert torch.allclose(window[:, 0, 0, 0], torch.tensor([0.3, 0.4]), atol=0.01)


def test_without_a_host_live_sight_is_unavailable_and_nothing_is_built_here(tmp_path, monkeypatch):
    class NoHost(HostFeatures):
        def __init__(self):
            self.log, self.paused, self.pauses = (lambda _: None), None, 0

        def available(self, modality):
            return False

        def encode(self, modality, raw, long=False, wait=False):
            return None                              # no host serves it now

    before = frozen.constructed()
    living = _living(tmp_path, NoHost(), monkeypatch)
    living.run(3)
    assert living.session.last_outputs.get("unavailable") == ("vision", "hearing")
    assert frozen.constructed() == before
    living.close()


@pytest.fixture
def hosts(tmp_path, video_file):
    if not getattr(ssl, "HAS_PSK", False):
        pytest.skip("TLS-PSK needs Python 3.13+")
    from test_feature_servers import Hosts

    made = Hosts(tmp_path, video_file)
    yield made
    made.close()


def test_frames_from_the_world_go_to_the_feature_hosts_live_accelerated_and_at_night(
        hosts, tmp_path, monkeypatch):
    from brain.embodiment.night import relive_phase
    from brain.regionparallel.features import FeaturePool

    cfg = _cfg()
    said = []
    pool = FeaturePool(hosts.server, frozen.specs_for(cfg), hosts.video, cfg,
                       log=said.append).start()
    try:
        hosts.spawn("a")
        assert hosts.serving(pool, 1), said
        source = HostFeatures(pool, log=said.append, pause_after=30.0)
        before = frozen.constructed()

        # ---- live: what it sees in the world, as the session perceives it
        living = _living(tmp_path, source, monkeypatch)
        living.run(4)
        outputs = living.session.last_outputs
        assert "unavailable" not in outputs and outputs["object_slots"].shape[-2] == 3
        served = pool.metrics()["hosts"]["a"]["shards"]
        assert served >= 4 and pool.metrics()["local_shards"] == 0
        assert len(living.recorder) == 4 and living.recorder.open[-1].frame.dtype == torch.uint8

        # ---- the night: the day it lived, its frames sent raw to the host
        living.run(2 * cfg.sequence_length)
        trainer = trainer_for(cfg, source)
        trainer.model.load_state_dict(living.model.state_dict(), strict=False)
        at = pool.metrics()["hosts"]["a"]["shards"]
        report = relive_phase(trainer, living.recorder, rows=1)(1.0)
        assert report["kept"] and report["summary"].startswith("relived")
        assert pool.metrics()["hosts"]["a"]["shards"] > at
        living.close()

        # ---- accelerated life: perceived with the host's features, trained on the same
        trainer = trainer_for(cfg, source)
        life = Life(trainer, [FakeWorld(seed=i, render=True) for i in range(2)], guidance=0.5)
        at = pool.metrics()["hosts"]["a"]["shards"]
        batch = life.rollout()
        assert set(batch["features"]) == {"vision", "hearing"}
        assert batch["features"]["vision"]["patches"].shape[:3] == (2, cfg.sequence_length,
                                                                     cfg.video_frames)
        metrics = trainer.step("world", batch)
        assert metrics["loss"] == metrics["loss"]
        assert pool.metrics()["hosts"]["a"]["shards"] > at
        assert pool.metrics()["local_shards"] == 0
        assert frozen.constructed() == before, "this machine built a frozen encoder"
    finally:
        pool.stop()


def test_with_the_owners_flag_this_machine_encodes_the_worlds_frames(tmp_path, monkeypatch):
    cfg = _cfg()
    here = LocalFeatures(frozen.specs_for(cfg), "cpu")
    living = _living(tmp_path, here, monkeypatch)
    living.run(2)
    assert "unavailable" not in living.session.last_outputs
    assert set(here.encoders) == {"vision", "hearing"}
    living.close()


def test_a_frame_goes_to_the_encoder_once_however_many_windows_hold_it():
    """A tick's window holds the newest frame and the ones before it, which the last tick's
    window held too: only the new frame is encoded (at 448 px, 1.2 MB and one forward a
    tick rather than eight), and the window's features are the ones encoding it whole gives."""
    from brain.regions.sources import FrameMemo

    spec = frozen.stand_in_specs(image_size=28)[frozen.VISION]
    encoder = frozen.build_encoder(spec)
    asked = []

    def ask(part):
        asked.append(part.shape[1])
        return encoder.features(part)

    memo = FrameMemo(capacity=16)
    frames = torch.rand(12, 3, 28, 28)
    for tick in range(5):
        window = frames[tick:tick + 8].unsqueeze(0)                 # [1, 8, 3, H, W]
        got = memo.encode(window, ask)
        whole = encoder.features(window)
        for name in ("patches", "cls"):
            assert got[name].shape == whole[name].shape
            assert torch.allclose(got[name].float(), whole[name].float(), atol=1e-3)
    assert asked == [8, 1, 1, 1, 1] and (memo.hits, memo.misses) == (28, 12)
    rows = memo.encode(torch.stack([frames[0:8], frames[1:9]]), ask)  # two rows, all seen
    assert rows["patches"].shape[:2] == (2, 8) and asked[-1] == 1     # nothing asked again
    assert memo.encode(frames[11:12].unsqueeze(0) * 0 + 0.5, lambda part: None) is None   # no host now


def test_the_days_frames_can_wait_for_the_night_on_disk(tmp_path, monkeypatch):
    """At 448 px a day's frames are 12 GB: the life keeps each closed stretch's frames in a
    file (its leading frames with it) and the night rebuilds the very windows it would have
    rebuilt from memory. A stretch let go from the night's sample keeps its file until the
    archive holds it (``day_frames``), and so does the night's: once the night lets the day
    go, every frame it saw is in the archive and the raw files are gone."""
    from brain.embodiment import day_frames

    archive = tmp_path / "archive"
    monkeypatch.setenv(day_frames.ARCHIVE_ENV, str(archive))
    cfg = _cfg()

    class Tick:
        def __init__(self):
            self.change, self.change_mask, self.value = [[0.0]], [0.0], 0.0

    kept, spilled = Recorder(cfg, 0, "kit", limit=6), Recorder(cfg, 0, "kit", limit=6, spill=tmp_path / "spill")
    for i in range(1, 14):
        frame = torch.full((3, 8, 8), (i % 10) / 10.0)
        for recorder in (kept, spilled):
            recorder.add(Tick(), {"needs": torch.zeros(6)}, torch.zeros(4, dtype=torch.long), frame=frame)
    assert [i for i, _, _ in kept.stretches] == [i for i, _, _ in spilled.stretches]
    spilled.archiver.wait(30)
    files = sorted(spilled.spill.glob("*.npy"))
    assert len(spilled.stretches) == 2 and len(files) == 4, "the two let go wait for a segment's worth"
    assert all(t.frame is None for _, ticks, _ in spilled.stretches for t in ticks)
    for (index, mine, _), (_, theirs, _) in zip(kept.stretches, spilled.stretches):
        kept._windows(index, mine)
        spilled._windows(index, theirs)
        for a, b in zip(mine, theirs):
            assert torch.equal(a.video, b.video)
    sampled = sorted(i for i, _, _ in spilled.stretches)
    spilled.clear()
    assert spilled.archiver.wait(60)
    assert not list(spilled.spill.glob("*.npy"))
    (day,) = day_frames.days(archive)
    held = [s for e in day.entries() for s in e["stretches"]]
    assert sorted(s["index"] for s in held) == [0, 1, 2, 3] and sum(s["frames"] for s in held) == 12
    assert sorted(s["index"] for s in held if s["sampled"]) == sampled, "it says which the night relived"
    assert day.check() == []
    spilled.close()
    assert not spilled.spill.exists()


def test_a_crashed_lifes_day_frames_are_archived_when_the_next_one_starts(tmp_path, monkeypatch):
    """A life killed before its night never lets its day go, and its day's frames (up to ~17
    GB at 448 px) would stay raw on disk for ever. The next life's recorder archives every
    day-frame folder whose process has ended and then removes it, leaves alone one whose
    process still runs and one with no owner file (not ours to judge), and never deletes a
    frames file it cannot archive."""
    import os
    import subprocess
    import sys

    import numpy as np

    from brain.embodiment import day_frames
    from brain.embodiment.life import OWNER_FILE, sweep_day_frames

    archive = tmp_path / "archive"
    monkeypatch.setenv(day_frames.ARCHIVE_ENV, str(archive))
    gone = subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"],
                          capture_output=True, text=True, check=True)
    dead_pid = int(gone.stdout)                       # a process that has certainly ended
    spill = tmp_path / "spill"
    crashed = spill / "kit-crashed"
    crashed.mkdir(parents=True)
    (crashed / OWNER_FILE).write_text(f"{dead_pid}\n")
    day_frames.write_stretch(crashed, "0-0", 0, np.full((5, 3, 8, 8), 90, np.uint8), lead=1, day="2027-01-05")
    broken = spill / "kit-broken"
    broken.mkdir()
    (broken / OWNER_FILE).write_text(f"{dead_pid}\n")
    (broken / "0-0.npy").write_bytes(b"\0" * 1024)   # cut short: cannot be read, so cannot be kept
    running = spill / "kit-running"
    running.mkdir()
    (running / OWNER_FILE).write_text(f"{os.getppid()}\n")
    unowned = spill / "something-else"
    unowned.mkdir()

    recorder = Recorder(_cfg(), 0, "kit", limit=6, spill=spill)
    assert recorder.archiver.wait(60)
    assert not crashed.exists(), "a dead life's frames are archived, then its folder goes"
    (day,) = day_frames.days(archive)
    assert day.day == "2027-01-05" and [e["frames"] for e in day.entries()] == [4]   # its lead is the stretch before's
    assert (broken / "0-0.npy").exists(), "frames it could not archive are never deleted"
    assert running.exists() and unowned.exists()
    assert (recorder.spill / OWNER_FILE).read_text().split()[0] == str(os.getpid())
    assert sweep_day_frames(spill) == [], "its own folder is never swept, nor what cannot be archived"
    recorder.close()
