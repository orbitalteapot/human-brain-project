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


# ------------------------------------------------------------------ where the live senses go
def _gaming_house():
    """A Spark, a 32 GB PC (the teacher, and the senses beside it by default) and a 16 GB PC."""
    from brain.growth import fit

    spark = fit.parse_spec("spark=spark")
    big = fit.parse_spec("big=gpu:32gb:8.9")
    small = fit.parse_spec("small=gpu:16gb:8.9")
    return fit, [spark, big, small]


def test_the_senses_go_where_a_live_moment_is_answered_in_time():
    """Measured, a machine too slow for a live moment (its 95th percentile past the 100 ms deadline)
    gives the senses to the quickest that can run them (within half of it), and says why; never
    measured, the cards decide as before."""
    fit, machines = _gaming_house()
    before = fit.place(machines).as_dict()
    first = next(name for name, roles in before["roles"].items() if "senses" in roles)
    other = "small" if first == "big" else "big"
    by_name = {m.name: m for m in machines}
    by_name[first].live_ms = 140.0                                              # Wi-Fi, a game running
    by_name[other].live_ms = 12.0                                               # wired
    after = fit.place(machines).as_dict()
    assert "senses" in after["roles"][other] and "senses" not in after["roles"].get(first, [])
    assert any("12 ms" in note and "140 ms" in note for note in after["notes"])
    by_name[other].live_ms = 80.0                                               # no quicker one: said, kept
    kept = fit.place(machines).as_dict()
    assert "senses" in kept["roles"][first] and any("past its 100 ms deadline" in n for n in kept["notes"])
    by_name[first].live_ms = by_name[other].live_ms = None                     # never measured: as before
    assert fit.place(machines).as_dict()["roles"] == before["roles"]


def test_a_machines_card_says_how_its_live_senses_are_answered_and_a_slow_move_is_warned():
    from brain.console import preview as V
    from brain.console import views

    assert views.latency_view({}) == {}
    assert views.latency_view({"median_ms": 9.0, "p95_ms": 14.0, "measured": 40, "late": 0})["verdict"] == "good"
    assert views.latency_view({"median_ms": 40.0, "p95_ms": 72.0, "measured": 40, "late": 3})["verdict"] == "slow"
    late = views.latency_view({"median_ms": 90.0, "p95_ms": 140.0, "measured": 40, "late": 31})
    assert late["verdict"] == "late" and late["late"] == 31
    from brain.console.demo import DemoBackend

    shown = {m["name"]: m for m in views.machines_view(DemoBackend("owner").status())["machines"]}
    assert shown["laptop"]["latency"]["verdict"] == "slow" and shown["xeon"]["latency"] == {}
    # Moving the senses onto a machine measured too slow is the owner's to do, and said.
    fit, machines = _gaming_house()
    slow = next(m for m in machines if m.name == "small")
    slow.live_ms = 140.0
    result = {"machines": [m.as_dict() for m in machines]}
    plan = {"version": 1, "roles": {}}
    said = V.preview(result, plan, "senses", "small", 0)
    assert said["allowed"] and "140 ms" in said["warning"]
    slow.live_ms = 20.0
    result = {"machines": [m.as_dict() for m in machines]}
    assert "warning" not in V.preview(result, plan, "senses", "small", 0)
    page = (__import__("pathlib").Path(__file__).resolve().parents[1] / "brain" / "console" / "static" /
            "console.js").read_text()
    assert "live senses: " in page and "if (p.warning) out.append(notice(p.warning, \"warn\"))" in page


def test_the_life_s_measured_round_trips_reach_status_and_fit(tmp_path, monkeypatch):
    """The pool writes each host's round trips beside the coordinator's status; ./hbp status keeps
    them for each machine (machines.json), and fit's machines carry them."""
    import importlib.machinery
    import importlib.util
    import json
    import sys
    from pathlib import Path

    from brain.distributed import cli
    from brain.distributed.devices import Registry

    registry = Registry(tmp_path / "devices.json")
    registry.add("gamer")
    server = _Server()
    server.registry = registry
    made = F.FeaturePool(server, frozen.stand_in_specs(image_size=56), "/nonexistent", None, log=lambda line: None)
    host = _Host(made, "gamer", 0.0)
    host.worker.live_times.extend([0.010, 0.012, 0.030])
    assert made.write_status() is not None
    written = json.loads((tmp_path / "features.json").read_text())
    assert written["hosts"]["gamer"]["latency"]["measured"] == 3
    out = []
    monkeypatch.setattr("builtins.print", lambda *a, **k: out.append(" ".join(str(x) for x in a)))
    cli.main(["--devices", str(tmp_path / "devices.json"), "status", "--json"])
    rows = json.loads("\n".join(out))
    assert rows[0]["sense_latency"]["p95_ms"] == 30.0
    root = Path(__file__).resolve().parents[1]
    loader = importlib.machinery.SourceFileLoader("hbp_latency", str(root / "hbp"))
    spec = importlib.util.spec_from_loader("hbp_latency", loader)
    hbp = importlib.util.module_from_spec(spec)
    sys.modules["hbp_latency"] = hbp
    loader.exec_module(hbp)
    home = tmp_path / "hbp"
    home.mkdir()
    (home / "machines.json").write_text(json.dumps({"gamer": {"roles": ["encoders"]}}))
    kept = hbp.remember_reports(home, rows)
    assert kept["gamer"]["latency"]["p95_ms"] == 30.0 and kept["gamer"]["latency"]["measured"] == 3


# ------------------------------------------------------------------ the life's standby
def test_where_a_life_keeps_its_standby_senses(monkeypatch):
    """On where the brain is held in RAM (the owner's PC: its senses' host may be a laptop that leaves),
    its day card tried first, then the CPU; off on a card or a Spark that trains the brain; a trip's
    and the owner's word win. A card without room, or none, leaves the CPU."""
    import types

    from brain.regionparallel.launch import STANDBY_ENV, standby_device, standby_devices

    monkeypatch.delenv(STANDBY_ENV, raising=False)

    def args(**given):
        return types.SimpleNamespace(**{"standby_senses": "auto", "compute": "auto", **given})

    assert standby_devices(args()) == [] and standby_devices(types.SimpleNamespace()) == []
    assert standby_devices(args(compute="cpu")) == ["cpu"]
    assert standby_devices(args(compute="offload:cuda:0,cuda:1")) == ["cuda:0", "cpu"]
    assert standby_devices(args(compute="offload", standby_senses="off")) == []
    assert standby_devices(args(standby_senses="cuda:2")) == ["cuda:2", "cpu"]
    monkeypatch.setenv(STANDBY_ENV, "cuda:1")                       # a trip's: its senses' card
    assert standby_devices(args()) == ["cuda:1", "cpu"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (0.5e9, 8e9))
    spec = frozen.pretrained_specs()[frozen.VISION]
    assert standby_device(["cuda:0", "cpu"], spec) == "cpu"           # half a GB free: not enough
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (3e9, 8e9))
    monkeypatch.setattr("brain.machines.host_dtype", lambda device: torch.float32)
    assert standby_device(["cuda:0", "cpu"], spec) == "cuda:0"         # DINOv2-B in fp32 and a margin
    assert standby_device(["cuda:0", "cpu"], frozen.pretrained_specs()[frozen.HEARING]) == "cpu"   # Whisper: not


def test_when_its_host_leaves_the_life_encodes_its_senses_itself_and_lets_them_go_at_rest():
    """With a host serving, the standby builds nothing; when the host leaves, a live moment's frame is
    encoded here at once (each encoder on the device the standby chose for it), never blind; when the
    senses rest, what was built here goes, and is built again when next needed."""
    chosen = []

    def device(name, spec):
        chosen.append(name)
        return "cpu"

    made = F.FeaturePool(_Server(), frozen.stand_in_specs(image_size=56), "/nonexistent", None,
                         log=lambda line: None, tick=0.002, raw_only=True, local_device=device, fallback_after=0.0)
    made.start()
    try:
        host = _Host(made, "laptop", 0.0)
        before = frozen.constructed()
        assert made.live(frozen.VISION, _frames(1), 2.0) is not None
        assert made.local_shards == 0 and frozen.constructed() == before and not chosen
        made._lost(host.worker, "taken away")
        assert made.serving(frozen.VISION) and made.missing() == []
        got = made.live(frozen.VISION, _frames(1, seed=3), 20.0)
        assert got is not None and got["patches"].shape[1] == 1 and made.local_shards == 1
        assert chosen == [frozen.VISION] and frozen.constructed() == before + 1
        heard = made.live(frozen.HEARING, torch.randn(1, 32000) * 0.1, 20.0)
        assert heard is not None and chosen == [frozen.VISION, frozen.HEARING]
        made.respecify({})                                            # the senses rest for the night
        assert not made._local["encoders"]
        made.respecify(frozen.stand_in_specs(image_size=56))          # awake: built again when needed
        assert made.live(frozen.VISION, _frames(1, seed=4), 20.0) is not None
        assert chosen.count(frozen.VISION) == 2
    finally:
        made._stop.set()
        made._wake.set()
