"""Frozen sense encoders served by many hosts: the forward-only, sharded path.

Hosts are second processes on 127.0.0.1, started as their owners start them, each with
its own copy of the corpus, serving small randomly initialised ``transformers`` DINOv2
and Whisper encoders built from configs (nothing is downloaded). The pool shards each
batch's windows over them in proportion to measured throughput, prefetches ahead,
re-shards when a host leaves, takes a host that joins, and refuses a host whose encoder
is a different function — and every feature that arrives is exactly what encoding the
same window here gives.
"""

from __future__ import annotations

import dataclasses
import os
import shutil
import signal
import ssl
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader

from brain.config import Config
from brain.data import MediaWindowDataset
from brain.distributed.devices import Registry
from brain.regionparallel.corpus import MediaReader
from brain.regionparallel.encoders import (
    HearingEncoder, VisionEncoder, build_encoder, feature_bytes, pretrained_specs,
    stand_in_specs,
)
from brain.regionparallel.features import FeaturePool, WindowId, window_ids
from brain.regionparallel.server import RegionServer

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = 3
CFG = dataclasses.replace(Config(), sequence_length=WINDOWS, video_frames=2, image_size=56)
SPECS = stand_in_specs(image_size=28)


def wait_for(predicate, timeout: float = 60.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.05)
    return bool(predicate())


# ------------------------------------------------------------------- encoders
def test_stand_ins_have_the_pretrained_shapes_and_are_one_function_everywhere():
    video = torch.rand(2, 3, 3, 56, 56)            # [N, T, 3, H, W]
    audio = torch.randn(2, 32_000) * 0.1           # 2 s at 16 kHz
    vision, hearing = build_encoder(SPECS["vision"]), build_encoder(SPECS["hearing"])
    assert isinstance(vision, VisionEncoder) and isinstance(hearing, HearingEncoder)
    seen = vision(video)
    # 28 px at patch 7 is 4x4 patches, pooled 2x2 to 2x2: the stand-in's 64 per frame.
    assert seen["patches"].shape == (2, 3, 4, 32) and seen["cls"].shape == (2, 3, 32)
    assert seen["patches"].dtype == torch.float16
    heard = hearing(audio)
    # 2 s: 200 mel frames, 100 encoder positions, pooled 4x to 25.
    assert heard["frames"].shape == (2, 25, 32) and heard["frames"].dtype == torch.float16
    assert not any(p.requires_grad for p in vision.model.parameters())

    again = build_encoder(SPECS["vision"])
    assert again.digest() == vision.digest() and torch.equal(again(video)["patches"], seen["patches"])
    other = build_encoder({**SPECS["vision"], "seed": 1})
    assert other.digest() != vision.digest()

    # The owner's encoders, on the wire: DINOv2-B at 448 px pooled 4x4 (as at 224 px pooled
    # 2x2) is 64+1 tokens of 768 per frame, Whisper large-v3-turbo 25 frames of 1280 per
    # 2 s window, in fp16.
    real = pretrained_specs()
    assert feature_bytes(real["vision"], Config()) == 2 * 8 * 65 * 768
    assert feature_bytes(real["hearing"], Config()) == 2 * 25 * 1280


# ------------------------------------------------------- proportional dispatch
class FakeSession:
    def __init__(self, name: str, tflops: float):
        self.name = name
        self.device = SimpleNamespace(id=name)
        self.capabilities = {"throughput": {"tflops": tflops}, "gpus": []}
        self.lost = None
        self.claimed = None
        self.listener = None
        self.listening = ()
        self.sent = []

    def send(self, kind, body=b"", **fields):
        self.sent.append((kind, fields))


def test_shards_in_flight_follow_measured_throughput(tmp_path):
    video = tmp_path / "film.mp4"
    video.write_bytes(b"x" * 10)
    fast, slow = FakeSession("fast", 3.0), FakeSession("slow", 1.0)
    server = SimpleNamespace(_cond=__import__("threading").Condition(),
                             sessions={"fast": fast, "slow": slow})
    pool = FeaturePool(server, {"vision": SPECS["vision"]}, video, CFG, slots_per_host=4,
                       log=lambda _: None)
    pool._discover()
    for session in (fast, slow):
        assert session.sent[0][0] == "serve"
        session.listener({"type": "serving", "encoders": {"vision": "same"}}, b"")
    ids = [[WindowId("film.mp4", 10, row * WINDOWS + i) for i in range(WINDOWS)]
           for row in range(12)]
    pool.submit_ids(ids)
    pool._dispatch()
    sent = {s.name: sum(1 for kind, _ in s.sent if kind == "encode") for s in (fast, slow)}
    # Eight slots between them, three to one: six and two.
    assert sent == {"fast": 6, "slow": 2}
    # A host whose encoder differs is not used.
    odd = FakeSession("odd", 10.0)
    server.sessions["odd"] = odd
    pool._discover()
    odd.listener({"type": "serving", "encoders": {"vision": "different"}}, b"")
    pool._dispatch()
    assert not any(kind == "encode" for kind, _ in odd.sent)
    assert "differ" in pool.refused["odd/vision"]


def test_a_host_reading_frames_at_another_size_is_never_one_sense_with_the_others(tmp_path):
    """A 224 px host beside a 448 px one would be one sense seeing two worlds: the size and
    the pool are in the fingerprint, and a host that says it reads frames otherwise than it
    was asked is refused even before its fingerprint is compared."""
    big = {**SPECS["vision"], "image_size": 56, "pool": 4}          # 8x8 patches pooled to 2x2
    small = {**SPECS["vision"], "image_size": 28, "pool": 2}        # 4x4 pooled to 2x2
    a, b = build_encoder(big), build_encoder(small)
    assert (a.side, b.side) == (2, 2), "the same scene grid"
    assert a.digest() != b.digest(), "the same weights, another function"
    assert build_encoder(dict(big)).digest() == a.digest()
    video = tmp_path / "film.mp4"
    video.write_bytes(b"x" * 10)
    first, second, third = FakeSession("first", 1.0), FakeSession("second", 1.0), FakeSession("third", 1.0)
    server = SimpleNamespace(_cond=__import__("threading").Condition(),
                             sessions={"first": first, "second": second, "third": third})
    pool = FeaturePool(server, {"vision": big}, video, CFG, log=lambda _: None)
    pool._discover()
    first.listener({"type": "serving", "encoders": {"vision": a.digest()},
                    "geometry": {"vision": {"image_size": 56, "pool": 4, "side": 2}}}, b"")
    second.listener({"type": "serving", "encoders": {"vision": a.digest()},
                     "geometry": {"vision": {"image_size": 28, "pool": 2, "side": 2}}}, b"")
    third.listener({"type": "serving", "encoders": {"vision": b.digest()}}, b"")
    assert pool.serving("vision") and "first/vision" not in pool.refused
    assert "28 px" in pool.refused["second/vision"] and "56 px" in pool.refused["second/vision"]
    assert "size it reads frames at" in pool.refused["third/vision"]


# --------------------------------------------------------------- real hosts
class Hosts:
    def __init__(self, folder: Path, video: Path):
        self.folder, self.video = folder, video
        self.registry = Registry(folder / "devices.json")
        self.server = RegionServer(self.registry, host="127.0.0.1", port=0, silence=5.0,
                                   log=lambda _: None).start()
        self.copy = folder / "copy"
        self.copy.mkdir()
        for path in video.parent.iterdir():
            shutil.copy(path, self.copy / path.name)
        self.processes = {}
        self.said = []

    def spawn(self, name: str, media: Path = None):
        code = self.registry.join_code(self.registry.add(name),
                                       f"127.0.0.1:{self.server.port}")
        env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   PYTHONPATH=str(ROOT))
        self.processes[name] = subprocess.Popen(
            [sys.executable, "-m", "brain.regionparallel", "host", "--join", code,
             "--coordinator", f"127.0.0.1:{self.server.port}",
             "--media", str(media or self.copy), "--device", "cpu",
             "--workdir", str(self.folder / f"work-{name}")],
            env=env, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def kill(self, name: str):
        self.processes[name].send_signal(signal.SIGKILL)
        self.processes[name].wait(10)

    def pool(self, **options) -> FeaturePool:
        options.setdefault("log", self.said.append)
        return FeaturePool(self.server, SPECS, self.video, CFG, **options).start()

    def serving(self, pool, count: int) -> bool:
        return wait_for(lambda: sum(1 for w in pool.workers.values()
                                    if w.ready and not w.gone) >= count, 90)

    def close(self):
        for process in self.processes.values():
            if process.poll() is None:
                process.kill()
                process.wait(10)
        self.server.stop()


@pytest.fixture
def hosts(tmp_path, video_file):
    if not getattr(ssl, "HAS_PSK", False):
        pytest.skip("TLS-PSK needs Python 3.13+")
    made = Hosts(tmp_path, video_file)
    yield made
    made.close()


def batches(video, count: int, rows: int = 2):
    loader = iter(DataLoader(MediaWindowDataset(video, CFG, sequence_length=WINDOWS),
                             batch_size=rows))
    return [next(loader) for _ in range(count)]


def local_features(video: Path, batch: dict) -> dict:
    """What encoding the batch's windows on this machine gives."""
    reader = MediaReader(video, CFG)
    out = {}
    for name, spec in SPECS.items():
        encoder = build_encoder(spec)
        rows = []
        for row in window_ids(batch, video, WINDOWS):
            windows = reader.read(row[0].path, row[0].bytes, row[0].index, len(row),
                                  encoder.modality)
            rows.append(encoder(windows))
        out[name] = {k: torch.stack([r[k] for r in rows]) for k in rows[0]}
    return out


def assert_features_equal(got: dict, want: dict):
    assert set(got) == set(want)
    for name in want:
        for key, value in want[name].items():
            assert torch.equal(got[name][key], value), (name, key)


def test_several_hosts_serve_a_batch_exactly_as_this_machine_would(hosts):
    for name in ("a", "b", "c"):
        hosts.spawn(name)
    pool = hosts.pool()
    try:
        assert hosts.serving(pool, 3)
        work = batches(hosts.video, 3, rows=3)
        reports = []
        for batch, features, report in pool.stream(work, depth=2):
            assert_features_equal(features, local_features(hosts.video, batch))
            reports.append(report)
        used = set()
        for report in reports:
            used |= set(report["feature_hosts"])
            # Every byte that arrived is a feature: 3 rows x 3 windows, both encoders.
            per_window = sum(feature_bytes(spec, CFG) for spec in SPECS.values())
            assert report["feature_bytes_in"] == 3 * WINDOWS * per_window
        assert len(used) >= 2, "the shards were spread over the hosts"
        lines = "\n".join(pool.describe())
        assert "proportional to measured throughput" in lines and "a:" in lines
    finally:
        pool.stop()


def test_a_host_leaving_mid_run_only_costs_throughput(hosts):
    hosts.spawn("a")
    hosts.spawn("b")
    pool = hosts.pool(slots_per_host=3)
    try:
        assert hosts.serving(pool, 2)
        work = batches(hosts.video, 8)
        tickets = [pool.submit(batch) for batch in work]          # all of it in flight
        assert wait_for(lambda: pool.workers["b"].in_flight and pool.workers["b"].shards, 60)
        hosts.kill("b")                                           # loses power
        for batch, ticket in zip(work, tickets):
            assert_features_equal(pool.collect(ticket, timeout=120),
                                  local_features(hosts.video, batch))
        assert pool.resharded >= 1
        assert any("b left" in line for line in hosts.said)

        hosts.spawn("c")                                          # one joins
        assert wait_for(lambda: "c" in pool.workers and pool.workers["c"].ready, 90)
        later = [pool.submit(batch) for batch in batches(hosts.video, 6)]
        served = set()
        for ticket in later:
            pool.collect(ticket, timeout=120)
            served |= set(ticket.hosts)
        assert "c" in served
    finally:
        pool.stop()


def test_prefetch_hides_the_hosts_latency(hosts):
    hosts.spawn("a")
    hosts.spawn("b")
    pool = hosts.pool()
    try:
        assert hosts.serving(pool, 2)
        list(pool.stream(batches(hosts.video, 2), depth=0))          # warm both up
        waits = {}
        for depth in (0, 3):
            seen = []
            for _, _, report in pool.stream(batches(hosts.video, 6), depth=depth):
                seen.append(report["feature_wait"])
                time.sleep(0.6)                                       # "training"
            waits[depth] = sum(seen[1:]) / len(seen[1:])
        # Without prefetch every step waits for its features; with it, after the first,
        # they are already here.
        assert waits[0] > 0.02
        assert waits[3] < 0.25 * waits[0]
    finally:
        pool.stop()


def test_a_host_without_the_file_hands_its_shard_to_another(hosts, tmp_path):
    empty = tmp_path / "empty-copy"
    empty.mkdir()
    hosts.spawn("bare", media=empty)
    hosts.spawn("full")
    pool = hosts.pool(slots_per_host=4)
    try:
        assert hosts.serving(pool, 2)
        for batch, features, report in pool.stream(batches(hosts.video, 3), depth=1):
            assert_features_equal(features, local_features(hosts.video, batch))
            assert set(report["feature_hosts"]) == {"full"}
        assert any("cannot encode" in line for line in hosts.said)
    finally:
        pool.stop()


def test_a_host_with_other_weights_is_refused_and_this_machine_fills_in(hosts):
    hosts.spawn("a")
    pool = hosts.pool(reference_digests={"vision": "not-these-weights"},
                      local_device="cpu", fallback_after=0.0)
    try:
        assert hosts.serving(pool, 1)
        batch = batches(hosts.video, 1)[0]
        ticket = pool.submit(batch)
        features = pool.collect(ticket, timeout=120)
        assert_features_equal(features, local_features(hosts.video, batch))
        assert ticket.hosts.get("this machine", 0) >= 1 and ticket.hosts.get("a", 0) >= 1
        assert "differ" in pool.refused["a/vision"]
        assert any("No connected host serves the vision encoder" in line for line in hosts.said)
    finally:
        pool.stop()


def _spawn_without_corpus(hosts, name: str) -> None:
    """A feature host as ./hbp starts it on a GPU PC set up without --media: no corpus."""
    code = hosts.registry.join_code(hosts.registry.add(name), f"127.0.0.1:{hosts.server.port}")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONPATH=str(ROOT))
    hosts.processes[name] = subprocess.Popen(
        [sys.executable, "-m", "brain.regionparallel", "host", "--join", code,
         "--coordinator", f"127.0.0.1:{hosts.server.port}", "--device", "cpu",
         "--workdir", str(hosts.folder / f"work-{name}")],
        env=env, cwd=str(ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def test_a_host_without_a_corpus_gives_a_life_its_sight_and_hearing(hosts):
    """A life sends its world's frames and sound itself (raw input, never a corpus window):
    a feature host started without --media (the GPU PC as ./hbp sets it up) serves it every
    sense. Found in the two-machine rehearsal: such a host served the speaker model alone,
    and the life's infancy paused for ever, "no connected host serves vision, hearing"."""
    _spawn_without_corpus(hosts, "bare")
    life = FeaturePool(hosts.server, SPECS, Path("."), CFG, log=hosts.said.append, raw_only=True).start()
    try:
        assert hosts.serving(life, 1)
        assert wait_for(lambda: not life.missing(), 60), life.refused
        frames = torch.rand(2, 1, 3, 28, 28)
        served = life.raw("vision", frames, timeout=60)
        local = build_encoder(SPECS["vision"])(frames)
        assert set(served) == set(local)
        for name in local:
            assert torch.allclose(served[name].float(), local[name].float(), atol=1e-3)
        # ./hbp status: the host serves the life on the feature port, not the coordinator's;
        # the pool says so beside the registry, and the device status reads it.
        import json as _json

        from brain.distributed.cli import main as devices

        written = life.write_status()
        assert written == hosts.registry.path.with_name("features.json")
        assert _json.loads(written.read_text())["hosts"]["bare"]["serves"] == ["hearing", "vision"]
        import contextlib
        import io

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert devices(["--devices", str(hosts.registry.path), "status", "--json"]) == 0
        row, = [r for r in _json.loads(out.getvalue()) if r["name"] == "bare"]
        assert row["connected"] and row["feature_host"] == ["hearing", "vision"]
    finally:
        life.stop()
    # A training run's pool (corpus windows) is still refused by such a host, as before:
    # it would ask it for windows it cannot read.
    training = hosts.pool()
    try:
        assert wait_for(lambda: "no media corpus" in training.refused.get("bare/vision", ""), 60), training.refused
        assert set(training.missing()) == {"vision", "hearing"}
    finally:
        training.stop()
