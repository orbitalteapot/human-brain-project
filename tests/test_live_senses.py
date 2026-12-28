"""Live senses within a moment's time (``brain/regionparallel/features.py``, ``brain/regions/sources.py``).

A live moment is 0.2 s; a sense served by another machine is inside it. So:

* frames go to a host as 8-bit pixels where that is exact (a world's render, a camera's frame), a
  quarter of float32's bytes and half of the fp16 they went as, to a host that says it takes them,
  and the host gets back the very float32 values (its features are the same);
* a live request has a deadline: past half of it the next host that serves the sense is also asked
  (the first answer wins), and past all of it the moment is perceived with what it had just before
  (the newest frame it remembers, the sound of the moment before), never a being frozen on a slow
  or busy host for up to 30 s; the late answer still lands (a frame stays in the next windows);
* each host's live round trips are measured (median, 95th percentile, late answers), and a live
  request goes to the host with the shortest.

The hosts here are stand-ins inside the pool (a session that answers after a chosen delay); the
real link is tests/test_world_sight.py's and tests/test_feature_servers.py's.
"""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest
import torch

from brain.regionparallel import features as F
from brain.regionparallel import wire
from brain.regions import frozen
from brain.regions.sources import FrameMemo, HostFeatures, live_deadline


class _Server:
    """What the pool asks of a region server: no sessions to take on (the stand-ins are put in)."""

    def __init__(self):
        self._cond = threading.Condition()
        self.sessions = {}
        self.registry = None


class _Host:
    """A stand-in host's session: it answers each raw request after ``delay`` seconds with features
    made from the frames it got (each frame's mean, so they can be told apart), and keeps the dtype
    of what it was sent."""

    def __init__(self, pool, name: str, delay: float, takes=(F.UINT8_FRAMES,)):
        self.pool, self.name, self.delay, self.lost = pool, name, delay, None
        self.got_dtypes, self.got_bytes = [], []
        self.worker = F._Worker(self, 10.0)
        self.worker.encoders = {frozen.VISION: "digest", frozen.HEARING: "digest"}
        self.worker.ready = True
        self.worker.takes = set(takes)
        pool.workers[name] = self.worker

    def send(self, kind, body=b"", **header):
        given = wire.unpack(header.get("tensors") or [], body)["input"]
        self.got_dtypes.append(given.dtype)
        self.got_bytes.append(len(body))

        def answer():
            time.sleep(self.delay)
            frames = given.to(torch.float32) / (255.0 if given.dtype == torch.uint8 else 1.0)
            if frames.dim() == 5:                         # [1, n, 3, H, W]: one feature row a frame
                means = frames.mean(dim=(2, 3, 4))
                out = {"patches": means[..., None, None].expand(*means.shape, 4, 8).to(torch.float16).contiguous(),
                       "cls": means[..., None].expand(*means.shape, 8).to(torch.float16).contiguous()}
            else:
                out = {"frames": frames.mean().reshape(1, 1, 1).expand(1, 4, 8).to(torch.float16).contiguous()}
            meta, data = wire.pack(out)
            self.pool._heard(self.worker, {"type": "features", "key": header["key"], "tensors": meta}, data)

        threading.Thread(target=answer, daemon=True).start()


@pytest.fixture
def pool():
    made = F.FeaturePool(_Server(), frozen.stand_in_specs(image_size=56), "/nonexistent", None,
                         log=lambda line: None, tick=0.002, raw_only=True)
    made.start()
    yield made
    made._stop.set()
    made._wake.set()


def _frames(count: int, seed: int = 0) -> torch.Tensor:
    """A window of rendered frames as the life makes them: 8-bit pixels divided by 255 in float32."""
    pixels = torch.randint(0, 256, (1, count, 3, 8, 8), generator=torch.Generator().manual_seed(seed))
    return pixels.to(torch.float32) / 255.0


# ------------------------------------------------------------------ 8-bit frames
def test_frames_go_as_8_bit_pixels_only_where_that_is_exact():
    pixels = np.random.default_rng(1).integers(0, 256, (2, 3, 8, 8), dtype=np.uint8)
    for made in (torch.from_numpy(pixels.astype(np.float32) / 255.0),           # the session's way
                 torch.from_numpy(pixels).float().div(255.0)):                   # the senses' way
        eight = F.eight_bit(made)
        assert eight is not None and eight.dtype == torch.uint8 and torch.equal(eight, torch.from_numpy(pixels))
        assert torch.equal(eight.to(torch.float32) / 255.0, made)              # the very values back
    assert F.eight_bit(torch.rand(2, 3, 8, 8)) is None                          # not 8-bit: as before
    assert F.eight_bit(torch.from_numpy(pixels)) is not None                    # already 8-bit
    # The host's vision encoder takes them and sees the same frames: the same features.
    encoder = frozen.build_encoder(frozen.stand_in_specs(image_size=56)[frozen.VISION])
    frames = torch.from_numpy(np.random.default_rng(2).integers(0, 256, (1, 2, 3, 56, 56), dtype=np.uint8))
    as_float = encoder.raw(frames.to(torch.float32) / 255.0)
    as_bytes = encoder.raw(frames)
    assert all(torch.equal(as_float[k], as_bytes[k]) for k in as_float)


def test_a_host_that_takes_8_bit_frames_gets_them_and_one_that_does_not_gets_fp16(pool):
    new = _Host(pool, "new", 0.0)
    out = pool.live(frozen.VISION, F.eight_bit(_frames(1)[0]).unsqueeze(0), deadline=1.0)
    assert out is not None and new.got_dtypes == [torch.uint8]
    del pool.workers["new"]
    old = _Host(pool, "old", 0.0, takes=())
    assert pool.live(frozen.VISION, F.eight_bit(_frames(1)[0]).unsqueeze(0), deadline=1.0) is not None
    assert old.got_dtypes == [torch.float16]
    assert old.got_bytes[0] > 1.8 * new.got_bytes[0]                           # half the bytes, near enough


# ------------------------------------------------------------------ the deadline
def test_a_slow_host_never_freezes_a_moment_and_its_late_answer_still_lands(pool):
    slow = _Host(pool, "slow", 0.4)
    source = HostFeatures(pool, log=lambda line: None, deadline=0.08)
    window = _frames(2)
    began = time.monotonic()
    assert source.encode(frozen.VISION, window) is None                         # nothing seen yet: unavailable
    assert time.monotonic() - began < 0.3
    time.sleep(0.5)                                                             # its late answer lands
    assert source.memo.stood_in == 0 and len(source.memo.kept) == 2
    # The next moment brings one new frame: the host is slow, so the moment uses the newest frame it
    # had for it, within the deadline, and counts it.
    later = torch.cat([window[:, 1:], _frames(1, seed=9)], dim=1)
    began = time.monotonic()
    seen = source.encode(frozen.VISION, later)
    took = time.monotonic() - began
    assert seen is not None and took < 0.3 and source.memo.stood_in == 1 and source.late == {"vision": 1}
    assert torch.equal(seen["cls"][0, 1], seen["cls"][0, 0])                    # the stand-in: the newest it had
    time.sleep(0.5)
    again = source.encode(frozen.VISION, later)                                 # landed: its own features now
    assert source.memo.stood_in == 1 and not torch.equal(again["cls"][0, 1], again["cls"][0, 0])
    assert pool.latency()["slow"]["late"] >= 1 and slow.got_dtypes[0] == torch.uint8


def test_past_half_the_deadline_another_host_is_asked_and_the_first_answer_wins(pool):
    _Host(pool, "busy", 1.0)
    pool.workers["busy"].live_times.extend([0.001] * 3)                         # measured fast, now busy
    quick = _Host(pool, "quick", 0.0)
    quick.worker.live_times.extend([0.5] * 3)
    began = time.monotonic()
    out = pool.live(frozen.VISION, F.eight_bit(_frames(1)[0]).unsqueeze(0), deadline=0.2)
    assert out is not None and time.monotonic() - began < 0.3
    assert len(quick.got_dtypes) == 1 and pool.duplicated >= 1


def test_sound_that_comes_late_is_the_sound_of_the_moment_before(pool):
    _Host(pool, "ears", 0.0)
    source = HostFeatures(pool, log=lambda line: None, deadline=0.08)
    first = source.encode(frozen.HEARING, torch.full((1, 3200), 0.25))
    assert first is not None
    pool.workers["ears"].session.delay = 0.4
    began = time.monotonic()
    late = source.encode(frozen.HEARING, torch.full((1, 3200), -0.5))
    assert time.monotonic() - began < 0.3 and torch.equal(late["frames"], first["frames"])
    assert source.late == {"hearing": 1}


def test_round_trips_are_measured_and_a_live_request_goes_to_the_quickest(pool):
    far = _Host(pool, "wifi", 0.05)
    near = _Host(pool, "wired", 0.0)
    for _ in range(6):
        pool.live(frozen.VISION, F.eight_bit(_frames(1)[0]).unsqueeze(0), deadline=1.0)
    seen = pool.latency()
    assert seen["wired"]["measured"] >= 1 and seen["wifi"]["measured"] >= 1        # each measured once at least
    assert seen["wired"]["median_ms"] < seen["wifi"]["median_ms"]
    assert len(near.got_dtypes) > len(far.got_dtypes)                             # then the quickest is asked
    assert {"median_ms", "p95_ms", "measured", "late", "takes_uint8", "connected"} <= set(seen["wired"])


def test_the_deadline_is_the_owners_to_set(monkeypatch):
    monkeypatch.delenv("HBP_LIVE_SENSE_DEADLINE_MS", raising=False)
    assert live_deadline() == 0.1
    monkeypatch.setenv("HBP_LIVE_SENSE_DEADLINE_MS", "150")
    assert live_deadline() == 0.15
    monkeypatch.setenv("HBP_LIVE_SENSE_DEADLINE_MS", "0")
    assert live_deadline() == 0.0                                                # off: as before
    # And a memo given nothing, with no stand-in asked for, still says so (training's way).
    assert FrameMemo().encode(_frames(1), lambda part: None) is None
