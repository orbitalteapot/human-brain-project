"""Synthetic corpora, built once per session.

Real media is too large to check in, so every fixture here is generated: a short video
with a moving bar and a tone, a transcript beside it, a couple of text files, and an
LJSpeech-shaped speech folder. Small enough to build in about a second, structured
exactly like the real corpora so the loaders are tested against real container formats
rather than mocks.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

# No test may reach the network: a model or tokenizer named by the hub must come from
# the local cache or not at all, so a test never downloads, never calls out, and never
# depends on a host being reachable — here or on the owner's machines.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import numpy as np
import pytest
import torch

# One intra-op thread per test process. These models are tiny, so extra threads add
# scheduling overhead rather than speed — and when several suites run at once (parallel
# agents, CI shards) per-process thread pools oversubscribe the cores. Measured here:
# tests/test_agency.py took 5 s single-threaded and stalled past 10 minutes with the
# default pool while other suites were running.
torch.set_num_threads(1)

from brain.config import Config  # noqa: E402  (after the thread count is set)

pytest.importorskip("av", reason="PyAV is needed to build media fixtures")
import av  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from synthetic import write_books, write_film  # noqa: E402


@pytest.fixture(scope="session")
def cfg() -> Config:
    return Config()


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """Each phase's report kept on the test (``report_setup``, ``report_call``): a fixture
    shared by a module's tests reads in its teardown whether the test failed
    (test_realistic_world.py's ``failed``, ``GodotWorld.after``)."""
    report = yield
    setattr(item, f"report_{report.when}", report)
    return report


@pytest.fixture(autouse=True)
def _a_life_is_awake_whatever_the_hour(monkeypatch):
    """A life's night follows the machine's clock (01:00-05:00 local by default), so a
    test that runs a life would put it to bed when the suite runs at night. Unless a test
    gives a life's night its own clock (``Night(clock=...)``, ``living.night.clock``), the
    night sees midday today: the suite passes at any hour."""
    import datetime as dt

    from brain.embodiment import night as embodied_night

    original = embodied_night.Night.__init__

    def init(self, window, phases, clock=None, *args, **kwargs):
        if clock is None:
            clock = lambda: dt.datetime.combine(dt.date.today(), dt.time(12, 0))  # noqa: E731
        original(self, window, phases, clock, *args, **kwargs)

    monkeypatch.setattr(embodied_night.Night, "__init__", init)


@pytest.fixture(autouse=True, scope="session")
def _the_systems_folders_are_left_as_they_were():
    """No test may change a system folder's mode: one put a registry under ``/dev`` (beside ``os.devnull``),
    whose folder is made private (0700), and as root that shut every other account out of ``/dev``. The
    modes of ``/``, ``/dev`` and ``/tmp`` are noted at the start, and a change is an error at the end."""
    folders = [Path(p) for p in ("/", "/dev", "/tmp") if Path(p).is_dir()]
    before = {folder: folder.stat().st_mode for folder in folders}
    yield
    changed = [f"{folder}: {oct(mode & 0o7777)} -> {oct(folder.stat().st_mode & 0o7777)}"
               for folder, mode in before.items() if folder.stat().st_mode != mode]
    assert not changed, f"a test changed a system folder's mode: {'; '.join(changed)}"


@pytest.fixture(autouse=True, scope="session")
def _what_a_life_keeps_stays_in_the_suite(tmp_path_factory):
    """For the whole session, before any module's life is made: what a life saw is archived in a
    folder of the suite's (never ``~/day-frames`` of whoever runs it), and no life pauses for the
    disk of the machine running the suite (it may well have less free than a life's floor)."""
    names = ("HBP_DAY_ARCHIVE_DIR", "HBP_DISK_FLOOR_GB")
    saved = {name: os.environ.get(name) for name in names}
    os.environ["HBP_DAY_ARCHIVE_DIR"] = str(tmp_path_factory.mktemp("day-frames-archive-session"))
    os.environ["HBP_DISK_FLOOR_GB"] = "0"
    yield
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


@pytest.fixture(autouse=True)
def _what_it_saw_is_kept_in_the_test(monkeypatch, tmp_path_factory):
    """A life keeps the frames it saw in ``~/day-frames`` (``brain/embodiment/day_frames.py``);
    a test's life keeps them in a folder of the test's own, never in the home of whoever runs
    the suite. And it never pauses for the suite's machine's disk."""
    monkeypatch.setenv("HBP_DAY_ARCHIVE_DIR", str(tmp_path_factory.mktemp("day-frames-archive")))
    # A life pauses when its disk is nearly full (brain/diskspace.py); the machine running the
    # suite may well have less free than a life needs, and a test's life writes little.
    monkeypatch.setenv("HBP_DISK_FLOOR_GB", "0")


@pytest.fixture(scope="session")
def video_file(tmp_path_factory, cfg) -> Path:
    """7 s of 16:9 video: a bar sliding left to right over a static stripe, plus a tone."""
    return write_film(tmp_path_factory.mktemp("media") / "sample.mp4")


@pytest.fixture(scope="session")
def text_dir(tmp_path_factory) -> Path:
    return write_books(tmp_path_factory.mktemp("text"))


@pytest.fixture(scope="session")
def speech_dir(tmp_path_factory) -> Path:
    """LJSpeech layout: metadata.csv beside wavs/, with utterances of differing length."""
    root = tmp_path_factory.mktemp("speech")
    (root / "wavs").mkdir()
    rate = 22_050
    rows = []
    for index, transcript in enumerate(
        ["hello world", "the fox jumps", "she sells sea shells", "a b c"]
    ):
        samples = int(rate * (1.0 + 0.5 * index))
        moment = np.arange(samples) / rate
        wave = (0.3 * np.sin(2 * math.pi * (150 + 30 * index) * moment)).astype(np.float32)

        container = av.open(str(root / "wavs" / f"utt{index}.wav"), mode="w")
        stream = container.add_stream("pcm_s16le", rate=rate)
        stream.layout = "mono"
        frame = av.AudioFrame.from_ndarray(wave.reshape(1, -1), format="fltp", layout="mono")
        frame.rate = rate
        for packet in stream.encode(frame):
            container.mux(packet)
        container.mux(stream.encode())
        container.close()
        rows.append(f"utt{index}|{transcript}|{transcript}")

    (root / "metadata.csv").write_text("\n".join(rows))
    return root
