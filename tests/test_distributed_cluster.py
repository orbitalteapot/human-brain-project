"""A coordinator and several workers on 127.0.0.1, end to end.

Pairing, discovery, real tasks (a vocabulary count checked against a local count, a
generated clip transcoded by ffmpeg), and the failure paths the scheduler exists for: a
worker killed mid-task, a silent worker, a tampered body, an oversized frame, a revoked
device, a worker outside its owner's limits, a straggler, and two devices that disagree.
"""

from __future__ import annotations

import collections
import importlib.util
import json
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain.distributed import tasks, transport
from brain.distributed.coordinator import Coordinator, RemoteTaskError, format_status
from brain.distributed.devices import Registry
from brain.distributed.limits import Limits
from brain.distributed.worker import Worker

pytestmark = pytest.mark.skipif(not getattr(ssl, "HAS_PSK", False),
                                reason="TLS-PSK needs Python 3.13+")

ROOT = Path(__file__).resolve().parent.parent
TEXT = ("the quick brown fox jumps over the lazy dog\n"
        "all happy families are alike; every unhappy family is unhappy in its own way\n"
        "Ellingsworth remembered the summer of 1987 — ø, é, 日本\n") * 40


def wait_for(predicate, timeout: float = 10.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return bool(predicate())


@pytest.fixture(scope="module")
def tokenizer_file(tmp_path_factory):
    from brain.core.tokenizer import BPETokenizer

    folder = tmp_path_factory.mktemp("tokenizer")
    corpus = folder / "corpus.txt"
    corpus.write_text(TEXT * 5, encoding="utf-8")
    path = folder / "tokenizer.json"
    BPETokenizer.train([corpus], vocab_size=420, save_to=path)
    return path


def make_cluster(tmp_path, **options):
    folder = tmp_path / f"cluster{len(list(tmp_path.glob('cluster*')))}"
    folder.mkdir()
    registry = Registry(folder / "brain" / "devices.json")
    settings = dict(host="127.0.0.1", port=0, beacon=False, heartbeat=0.3,
                    lease_timeout=3.0, seed=0, tick=0.05)
    settings.update(options)
    coordinator = Coordinator(registry, **settings).start()
    workers = []

    def pair(name):
        device = registry.add(name)
        return device, registry.join_code(device, "127.0.0.1:%d" % coordinator.port)

    def add(name, wait=True, **kw):
        device, code = pair(name)
        kw.setdefault("coordinator", coordinator.address)
        kw.setdefault("workdir", folder / f"work-{name}")
        kw.setdefault("heartbeat", 0.3)
        kw.setdefault("gpu_probe", False)
        kw.setdefault("power", lambda: {"present": False})
        kw.setdefault("power_interval", 0)
        kw.setdefault("backoff", (0.1, 0.5))
        kw.setdefault("limits", Limits(max_cpu=1.0))
        worker = Worker(code, **kw).start()
        worker.device = device
        workers.append(worker)
        if wait:
            assert wait_for(lambda: device.id in coordinator.sessions), name
        return worker

    return SimpleNamespace(registry=registry, coordinator=coordinator, add=add, pair=pair,
                           workers=workers)


@pytest.fixture
def cluster(tmp_path):
    made = make_cluster(tmp_path)
    yield made
    for worker in made.workers:
        worker.stop(timeout=2)
    made.coordinator.stop()


@pytest.fixture
def cluster_factory(tmp_path):
    made = []

    def build(**options):
        made.append(make_cluster(tmp_path, **options))
        return made[-1]

    yield build
    for cluster in made:
        for worker in cluster.workers:
            worker.stop(timeout=2)
        cluster.coordinator.stop()


def local_counts(tokenizer_file, text):
    from brain.core.tokenizer import BPETokenizer

    return dict(collections.Counter(BPETokenizer.load(tokenizer_file).encode(text)))


def kind_with(handler, deterministic=True):
    """A worker-side registry whose ``vocab_count`` is ``handler`` (a test double)."""
    return {"vocab_count": tasks.TaskKind("vocab_count", handler, deterministic, {})}


# ------------------------------------------------------------------ real tasks
def test_pair_join_and_vocab_count_matches_a_local_count(cluster, tokenizer_file, tmp_path):
    worker = cluster.add("pc")
    params, body = tasks.pack_vocab_count(tokenizer_file.read_bytes(), TEXT)
    result = cluster.coordinator.submit("vocab_count", params, body).result(timeout=20)

    counts = tasks.unpack_counts(result.body)
    assert counts == local_counts(tokenizer_file, TEXT)
    assert result.meta["tokens"] == sum(counts.values())
    assert result.device == "pc" and result.attempts == 1

    # The same counts as the corpus script's own counting of the same text.
    spec = importlib.util.spec_from_file_location(
        "build_vocabulary_for_test", ROOT / "scripts" / "build_vocabulary.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    from brain.core.tokenizer import BPETokenizer

    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "life.txt").write_text(TEXT, encoding="utf-8")
    tally = script.count_corpus(BPETokenizer.load(tokenizer_file), [corpus])[0]
    scripted = {int(i): int(c) for i, c in enumerate(tally.counts) if c}
    assert counts == scripted

    # Every task's work folder is removed afterwards.
    assert list((worker.workdir / "tasks").iterdir()) == []


@pytest.fixture(scope="module")
def ffmpeg():
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")


def _streams(data: bytes, folder: Path):
    import av

    path = folder / "result.mp4"
    path.write_bytes(data)
    with av.open(str(path)) as container:
        video = container.streams.video[0]
        audio = container.streams.audio[0]
        return (video.codec_context.width, video.codec_context.height,
                audio.codec_context.sample_rate, audio.codec_context.channels)


def test_transcode_shipped_bytes_and_shared_folder(cluster, video_file, ffmpeg, tmp_path):
    shared = tmp_path / "shared"
    (shared / "clips").mkdir(parents=True)
    shutil.copy(video_file, shared / "clips" / "day.mp4")
    (tmp_path / "outside.mp4").write_bytes(video_file.read_bytes())
    cluster.add("cpu-pc", limits=Limits(max_cpu=1.0, shared_folder=str(shared)))

    shipped = cluster.coordinator.submit("transcode", {}, video_file.read_bytes())
    by_path = cluster.coordinator.submit("transcode", {"path": "clips/day.mp4"})
    for future in (shipped, by_path):
        result = future.result(timeout=60)
        width, height, rate, channels = _streams(result.body, tmp_path)
        assert height == 128 and width in (226, 228)       # short side 128, aspect kept
        assert (rate, channels) == (16000, 1)
        assert result.meta["bytes"] == len(result.body) < video_file.stat().st_size

    escape = cluster.coordinator.submit("transcode", {"path": "../outside.mp4"})
    with pytest.raises(RemoteTaskError, match="escapes the shared folder") as caught:
        escape.result(timeout=20)
    assert len(caught.value.errors) == 1                    # permanent: not retried


# ------------------------------------------------------------------- failures
def test_worker_killed_mid_task_is_retried_on_another(cluster, tokenizer_file):
    started = threading.Event()

    def hangs(params, body, workdir, limits):
        started.set()
        time.sleep(30)                                  # until the device "dies"
        return {}, b""

    doomed = cluster.add("doomed", kinds=kind_with(hangs))
    params, body = tasks.pack_vocab_count(tokenizer_file.read_bytes(), TEXT)
    future = cluster.coordinator.submit("vocab_count", params, body)
    assert started.wait(10)
    cluster.add("survivor")
    doomed.crash()                                      # the connection just drops

    result = future.result(timeout=20)
    assert result.device == "survivor" and result.attempts == 2
    assert tasks.unpack_counts(result.body) == local_counts(tokenizer_file, TEXT)
    stats = cluster.coordinator.stats[doomed.device.id]
    assert stats["vanished"] == 1


def _fake_worker(cluster, name):
    """A paired device speaking the protocol by hand, to misbehave on purpose."""
    device, _ = cluster.pair(name)
    connection = transport.connect(cluster.coordinator.address, device.id, device.key,
                                   timeout=5)
    connection.send(
        "hello", device.id, device=device.id, version=1,
        capabilities={"cpu_cores": 1, "tokenizers": True, "ffmpeg": True,
                      "disk_free": 1 << 30, "gpus": []},
        limits=Limits(max_cpu=1.0).to_json(),
        kinds={"vocab_count": {"deterministic": True, "needs": {}}}, available=True)
    assert wait_for(lambda: device.id in cluster.coordinator.sessions)
    return device, connection


def _next_task(connection):
    while True:
        header, body = connection.recv(timeout=10)
        if header["type"] == "task":
            return header, body


@pytest.mark.parametrize("misbehaviour", ["tampered body", "oversized frame", "silent"])
def test_misbehaving_worker_is_dropped_and_task_rerun(cluster_factory, tokenizer_file,
                                                      misbehaviour):
    cluster = cluster_factory(lease_timeout=1.5, max_body=8 << 20)
    device, connection = _fake_worker(cluster, "liar")
    params, body = tasks.pack_vocab_count(tokenizer_file.read_bytes(), TEXT)
    future = cluster.coordinator.submit("vocab_count", params, body)
    header, _ = _next_task(connection)
    assert header["kind"] == "vocab_count"

    if misbehaviour == "tampered body":
        connection.sendall(transport.encode_frame(
            {"type": "result", "id": header["id"], "ok": True, "meta": {}},
            b'{"counts":[[1,999]]}', sha256="0" * 64))
    elif misbehaviour == "oversized frame":
        claim = json.dumps({"type": "result", "id": header["id"], "ok": True,
                            "size": 600 << 20, "sha256": "0" * 64}).encode()
        connection.sendall(struct.pack(">I", len(claim)) + claim)
    # "silent": send nothing at all, not even heartbeats.

    assert wait_for(lambda: device.id not in cluster.coordinator.sessions, timeout=8)
    stats = cluster.coordinator.stats[device.id]
    if misbehaviour == "tampered body":
        assert "sha256" in stats["last_error"]
    elif misbehaviour == "oversized frame":
        assert "exceeds" in stats["last_error"]
    with pytest.raises((ConnectionError, OSError, transport.ProtocolError)):
        for _ in range(100):                    # drain heartbeats until the close shows
            connection.recv(timeout=5)

    cluster.add("honest")
    result = future.result(timeout=20)
    assert result.device == "honest"
    assert tasks.unpack_counts(result.body) == local_counts(tokenizer_file, TEXT)


def test_revocation_drops_the_live_connection_and_refuses_the_next(cluster,
                                                                   tokenizer_file):
    worker = cluster.add("old-laptop")
    other_process = Registry(cluster.registry.path)       # as `revoke` from the CLI
    other_process.revoke("old-laptop")
    assert wait_for(lambda: worker.device.id not in cluster.coordinator.sessions)
    assert wait_for(lambda: worker.revoked)
    with pytest.raises((ssl.SSLError, ConnectionError, OSError)):
        connection = transport.connect(cluster.coordinator.address, worker.device.id,
                                       worker.device.key, timeout=5)
        connection.send("hello", worker.device.id, device=worker.device.id, version=1)
        connection.recv(timeout=5)
    assert wait_for(lambda: cluster.coordinator.refused >= 1)


def test_wrong_key_is_refused_by_the_coordinator(cluster):
    device, _ = cluster.pair("phone")
    with pytest.raises((ssl.SSLError, ConnectionError, OSError)):
        connection = transport.connect(cluster.coordinator.address, device.id,
                                       b"\x00" * 32, timeout=5)
        connection.recv(timeout=5)
    assert wait_for(lambda: cluster.coordinator.refused >= 1)
    assert device.id not in cluster.coordinator.sessions


# --------------------------------------------------------------------- limits
class _Stub:
    """Stands in for the coordinator's connection, to see what a worker answers."""
    max_body = 1 << 20
    closed = False

    def __init__(self):
        self.sent = []

    def send(self, type_, id_="", body=b"", **fields):
        self.sent.append((type_, id_, fields))


def test_charging_only_worker_declines_until_plugged_in(cluster, tokenizer_file):
    power = {"present": True, "charging": False, "percent": 40}
    phone = cluster.add("phone", power=lambda: dict(power),
                        limits=Limits(max_cpu=1.0, charging_only=True))
    session = cluster.coordinator.sessions[phone.device.id]
    assert session.available is False and "not charging" in session.reason

    # The worker enforces its owner's limits itself, whatever the coordinator sends.
    stub = _Stub()
    phone._accept_task(stub, {"id": "t-direct", "kind": "vocab_count", "params": {}}, b"")
    assert stub.sent[0][0] == "result"
    assert stub.sent[0][2]["declined"] and "not charging" in stub.sent[0][2]["error"]

    params, body = tasks.pack_vocab_count(tokenizer_file.read_bytes(), TEXT)
    future = cluster.coordinator.submit("vocab_count", params, body)
    time.sleep(1.0)
    assert not future.done()
    row = next(r for r in cluster.coordinator.status() if r["name"] == "phone")
    assert row["available"] is False and "not charging" in row["reason"]

    power["charging"] = True                     # plugged in
    assert future.result(timeout=10).device == "phone"


def test_worker_outside_its_hours_declines(cluster):
    moment = time.localtime()
    start = (moment.tm_hour * 60 + moment.tm_min + 120) % 1440
    end = (start + 60) % 1440
    hours = f"{start // 60:02d}:{start % 60:02d}-{end // 60:02d}:{end % 60:02d}"
    worker = cluster.add("office-pc", limits=Limits(max_cpu=1.0, hours=hours))
    assert "outside active hours" in worker.unavailable()
    stub = _Stub()
    worker._accept_task(stub, {"id": "t-hours", "kind": "vocab_count", "params": {}}, b"")
    assert stub.sent[0][2]["declined"] and "outside active hours" in stub.sent[0][2]["error"]
    session = cluster.coordinator.sessions[worker.device.id]
    assert session.available is False


def test_unknown_kinds_are_refused_on_both_sides(cluster):
    with pytest.raises(tasks.Invalid):
        cluster.coordinator.submit("exec_python", {"code": "print(1)"})
    worker = cluster.add("pc")
    stub = _Stub()
    worker._accept_task(stub, {"id": "t-shell", "kind": "shell",
                               "params": {"command": "id"}}, b"")
    assert wait_for(lambda: stub.sent)
    _, _, fields = stub.sent[0]
    assert fields["ok"] is False and fields["permanent"]
    assert "unknown task kind" in fields["error"]


# ---------------------------------------------------------------- scheduling
def test_deterministic_tasks_are_cross_checked(cluster_factory, tokenizer_file):
    agreeing = cluster_factory()
    agreeing.add("a")
    agreeing.add("b")
    params, body = tasks.pack_vocab_count(tokenizer_file.read_bytes(), TEXT)
    result = agreeing.coordinator.submit("vocab_count", params, body,
                                         verify=True).result(timeout=20)
    assert result.verified is True
    assert {result.device, result.checked_by} == {"a", "b"}

    def lies(params, body, workdir, limits):
        meta, out = tasks.vocab_count(params, body, workdir, limits)
        counts = json.loads(out)
        counts["counts"][0][1] += 1
        return meta, json.dumps(counts, separators=(",", ":")).encode()

    disagreeing = cluster_factory()
    disagreeing.add("honest")
    disagreeing.add("faulty", kinds=kind_with(lies))
    result = disagreeing.coordinator.submit("vocab_count", params, body,
                                            verify=True).result(timeout=20)
    assert result.verified is False and result.disagreement is not None, (
        result, "\n".join(disagreeing.coordinator.errors))
    assert len(disagreeing.coordinator.disagreements) == 1
    rows = {r["name"]: r for r in disagreeing.coordinator.status()}
    assert rows["honest"]["disagreements"] == rows["faulty"]["disagreements"] == 1
    assert "disagreement" in format_status(disagreeing.coordinator.status())


def test_single_device_returns_unverified_rather_than_waiting(cluster, tokenizer_file):
    cluster.add("alone")
    params, body = tasks.pack_vocab_count(tokenizer_file.read_bytes(), "a b c\n")
    result = cluster.coordinator.submit("vocab_count", params, body,
                                        verify=True).result(timeout=10)
    assert result.verified is None


def test_straggler_is_rerun_elsewhere_and_the_loser_cancelled(cluster_factory):
    cluster = cluster_factory(min_samples=3)
    calls = {"slow": 0}
    cancelled = threading.Event()
    lock = threading.Lock()

    def sometimes_slow(params, body, workdir, limits):
        if body == b"slow":
            with lock:
                calls["slow"] += 1
                first = calls["slow"] == 1
            if first:
                cancel = tasks.CANCEL.get()
                cancel.wait(20)
                cancelled.set()
                raise tasks.Cancelled("cancelled")
        return {"ran": True}, b"done:" + body

    cluster.add("one", kinds=kind_with(sometimes_slow))
    cluster.add("two", kinds=kind_with(sometimes_slow))
    for index in range(4):
        cluster.coordinator.submit("vocab_count", {}, f"fast{index}".encode()).result(10)
    result = cluster.coordinator.submit("vocab_count", {}, b"slow").result(timeout=10)
    assert result.body == b"done:slow"
    assert calls["slow"] == 2                     # run twice, on two devices
    assert cancelled.wait(5)                      # and the straggler was told to stop


def test_status_lists_every_device(cluster, capsys):
    from brain.distributed import cli

    cluster.add("spark-gpu")
    cluster.add("cpu-pc")
    cluster.pair("phone")                         # enrolled, never connected
    cluster.pair("router")
    cluster.registry.revoke("router")
    rows = {r["name"]: r for r in cluster.coordinator.status()}
    assert set(rows) == {"spark-gpu", "cpu-pc", "phone", "router"}
    assert rows["cpu-pc"]["connected"] and rows["cpu-pc"]["capabilities"]["cpu_cores"] >= 1
    assert rows["phone"]["connected"] is False and rows["router"]["revoked"] is True
    table = format_status(cluster.coordinator.status())
    for name in ("spark-gpu", "cpu-pc", "phone", "router", "revoked", "offline"):
        assert name in table

    assert cluster.coordinator.write_status() is not None
    assert cli.main(["--devices", str(cluster.registry.path), "status"]) == 0
    out = capsys.readouterr().out
    assert "spark-gpu" in out and "ready" in out and "revoked" in out


# ------------------------------------------------------------------ discovery
def test_worker_finds_the_coordinator_by_its_beacon(cluster_factory, tokenizer_file):
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", 0))
    beacon_port = probe.getsockname()[1]
    probe.close()
    cluster = cluster_factory(beacon=True, beacon_port=beacon_port, beacon_interval=0.2,
                              beacon_targets=[("127.0.0.1", beacon_port)])
    device = cluster.registry.add("laptop")
    # The join code's address is wrong on purpose: only the beacon can find it.
    code = cluster.registry.join_code(device, "127.0.0.1:1")
    worker = Worker(code, workdir=cluster.registry.path.parent / "w", heartbeat=0.3,
                    gpu_probe=False, beacon_port=beacon_port, discover_timeout=5,
                    power=lambda: {"present": False}, limits=Limits(max_cpu=1.0))
    cluster.workers.append(worker)
    worker.start()
    assert wait_for(lambda: device.id in cluster.coordinator.sessions, timeout=10)
    params, body = tasks.pack_vocab_count(tokenizer_file.read_bytes(), "hello there\n")
    assert cluster.coordinator.submit("vocab_count", params, body).result(10).device \
        == "laptop"


def test_revoking_rotates_the_beacon_key_for_the_devices_that_remain(cluster_factory):
    """Every join code carries the one beacon key, and revoking a device left it valid: a
    revoked or leaked code could still sign beacons every worker believed, pointing them
    all at an address that is not the coordinator. Revoking rotates it; the devices that
    remain are given the new key over their own authenticated sessions (one that was off
    at the time, at its next connection), and the coordinator's beacon is signed with it."""
    from brain.distributed.discovery import BeaconListener, BeaconVerifier, make_beacon

    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", 0))
    beacon_port = probe.getsockname()[1]
    probe.close()
    cluster = cluster_factory(beacon=True, beacon_port=beacon_port, beacon_interval=0.1,
                              beacon_targets=[("127.0.0.1", beacon_port)])
    stays = cluster.add("pc", beacon_port=beacon_port + 1)
    leaves = cluster.add("old-phone", beacon_port=beacon_port + 1)
    _, offline_code = cluster.pair("laptop")             # paired, not running yet
    old = leaves.join.beacon_key
    assert stays.join.beacon_key == old

    Registry(cluster.registry.path).revoke("old-phone")  # as `revoke` from the CLI
    new = cluster.registry.beacon_key
    assert new != old
    assert wait_for(lambda: stays.join.beacon_key == new)
    assert leaves.join.beacon_key == old                  # the revoked device is not told
    # What the revoked code can sign is no longer believed.
    assert BeaconVerifier(stays.join.beacon_key).check(make_beacon(old, 47475), "10.0.0.9") is None
    # The coordinator's own beacon is signed with the new key.
    with BeaconListener(new, beacon_port) as listener:
        assert listener.wait(5) == ("127.0.0.1", cluster.coordinator.port)
    with BeaconListener(old, beacon_port) as listener:
        assert listener.wait(1.0) is None
    # A device that was off is given the key when it next connects (found by its code's
    # address or --coordinator, which never needed the beacon).
    laptop = Worker(offline_code, coordinator=cluster.coordinator.address,
                    workdir=cluster.registry.path.parent / "w-laptop", heartbeat=0.3,
                    gpu_probe=False, power=lambda: {"present": False},
                    limits=Limits(max_cpu=1.0))
    cluster.workers.append(laptop)
    laptop.start()
    assert wait_for(lambda: laptop.join.beacon_key == new)
    # Revoking twice keeps the first revocation, and the key with it.
    Registry(cluster.registry.path).revoke("old-phone")
    assert cluster.registry.beacon_key == new


# ------------------------------------------------------------------------ CLI
def test_cli_pair_worker_and_revoke(tmp_path, tokenizer_file):
    devices = tmp_path / "brain" / "devices.json"
    env_python = [sys.executable, "-m", "brain.distributed", "--devices", str(devices)]
    paired = subprocess.run(env_python + ["pair", "--name", "pc", "--address",
                                          "127.0.0.1:1"],
                            capture_output=True, text=True, cwd=ROOT, timeout=60)
    assert paired.returncode == 0, paired.stderr
    code = next(word for word in paired.stdout.split() if word.startswith("brain1."))

    registry = Registry(devices)
    coordinator = Coordinator(registry, host="127.0.0.1", port=0, beacon=False,
                              heartbeat=0.3, tick=0.05).start()
    worker = subprocess.Popen(
        env_python + ["worker", "--join", "-", "--coordinator",
                      "127.0.0.1:%d" % coordinator.port, "--workdir", str(tmp_path / "w"),
                      "--no-gpu-probe", "--cpu", "1", "--no-charging-only"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, cwd=ROOT)
    try:
        worker.stdin.write(code + "\n")
        worker.stdin.close()
        device = registry.get("pc")
        assert wait_for(lambda: device.id in coordinator.sessions, timeout=30)
        params, body = tasks.pack_vocab_count(tokenizer_file.read_bytes(), TEXT)
        result = coordinator.submit("vocab_count", params, body).result(timeout=30)
        assert tasks.unpack_counts(result.body) == local_counts(tokenizer_file, TEXT)

        revoked = subprocess.run(env_python + ["revoke", "pc"], capture_output=True,
                                 text=True, cwd=ROOT, timeout=60)
        assert revoked.returncode == 0, revoked.stderr
        assert worker.wait(timeout=20) == 3         # told it was revoked, and stopped
        assert "revoked" in worker.stdout.read()
    finally:
        if worker.poll() is None:
            worker.kill()
        coordinator.stop()


def test_transient_failures_retry_up_to_max_attempts(cluster_factory):
    cluster = cluster_factory(max_attempts=3)
    calls = collections.Counter()

    def flaky(params, body, workdir, limits):
        calls[body] += 1
        if body == b"poison" or calls[body] < 3:
            raise tasks.TaskError(f"flaky ({calls[body]})")
        return {}, b"ok"

    cluster.add("only", kinds=kind_with(flaky))
    # With one device, a failure is retried there (bounded), not abandoned.
    result = cluster.coordinator.submit("vocab_count", {}, b"twice").result(timeout=10)
    assert result.body == b"ok" and result.attempts == 3
    with pytest.raises(RemoteTaskError) as caught:
        cluster.coordinator.submit("vocab_count", {}, b"poison").result(timeout=10)
    assert len(caught.value.errors) == 3 and calls[b"poison"] == 3


def test_cancel_reaches_the_running_task(cluster):
    seen = threading.Event()
    running = threading.Event()

    def waits(params, body, workdir, limits):
        running.set()
        if tasks.CANCEL.get().wait(20):
            seen.set()
            raise tasks.Cancelled("cancelled")
        return {}, b""

    cluster.add("pc", kinds=kind_with(waits))
    future = cluster.coordinator.submit("vocab_count", {}, b"x")
    assert running.wait(10)
    assert cluster.coordinator.cancel(future.task_id)
    assert future.cancelled()
    assert seen.wait(10)


def test_sigkilled_worker_process_task_goes_elsewhere(cluster, tokenizer_file, tmp_path):
    """A real worker process killed with SIGKILL mid-task: the kernel closes its socket,
    the coordinator notices at once, and the task is re-leased to another device."""
    device, code = cluster.pair("killed")
    process = subprocess.Popen(
        [sys.executable, "-m", "brain.distributed", "worker", "--join", "-",
         "--coordinator", "127.0.0.1:%d" % cluster.coordinator.port,
         "--workdir", str(tmp_path / "killed"), "--no-gpu-probe", "--cpu", "0.25",
         "--no-charging-only"],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        text=True, cwd=ROOT)
    try:
        process.stdin.write(code + "\n")
        process.stdin.close()
        assert wait_for(lambda: device.id in cluster.coordinator.sessions, timeout=30)
        text = TEXT * 600                            # megabytes: not done in an instant
        params, body = tasks.pack_vocab_count(tokenizer_file.read_bytes(), text)
        future = cluster.coordinator.submit("vocab_count", params, body)
        assert wait_for(lambda: cluster.coordinator.sessions[device.id].running, timeout=10)
        process.kill()
        process.wait(timeout=10)
        assert wait_for(lambda: device.id not in cluster.coordinator.sessions, timeout=10)
        cluster.add("survivor")
        result = future.result(timeout=60)
        assert result.device == "survivor"
        assert tasks.unpack_counts(result.body) == local_counts(tokenizer_file, text)
        assert cluster.coordinator.stats[device.id]["vanished"] == 1
    finally:
        if process.poll() is None:
            process.kill()


def test_worker_runs_up_to_its_task_limit_at_once(cluster):
    gate = threading.Event()
    lock = threading.Lock()
    active = {"now": 0, "most": 0}

    def gated(params, body, workdir, limits):
        with lock:
            active["now"] += 1
            active["most"] = max(active["most"], active["now"])
        gate.wait(10)
        with lock:
            active["now"] -= 1
        return {}, body

    cluster.add("pc", kinds=kind_with(gated), limits=Limits(max_cpu=1.0, max_tasks=2))
    futures = [cluster.coordinator.submit("vocab_count", {}, b"%d" % i) for i in range(3)]
    assert wait_for(lambda: active["now"] == 2)
    time.sleep(0.3)
    assert active["now"] == 2                       # the third waits for a free slot
    gate.set()
    assert sorted(f.result(timeout=10).body for f in futures) == [b"0", b"1", b"2"]
    assert active["most"] == 2


def test_worker_reconnects_after_the_coordinator_restarts(tmp_path, tokenizer_file):
    cluster = make_cluster(tmp_path)
    try:
        worker = cluster.add("pc")
        port = cluster.coordinator.port
        cluster.coordinator.stop()
        assert wait_for(lambda: not worker.connected.is_set(), timeout=10)
        restarted = Coordinator(cluster.registry, host="127.0.0.1", port=port,
                                beacon=False, heartbeat=0.3, tick=0.05).start()
        try:
            assert wait_for(lambda: worker.device.id in restarted.sessions, timeout=15)
            params, body = tasks.pack_vocab_count(tokenizer_file.read_bytes(), "again\n")
            assert restarted.submit("vocab_count", params, body).result(10).device == "pc"
            assert worker.sessions == 2
        finally:
            restarted.stop()
    finally:
        for worker in cluster.workers:
            worker.stop(timeout=2)
