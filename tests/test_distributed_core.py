"""The distributed layer's parts, one at a time: registry, join codes, TLS-PSK, frames,
beacons, capabilities, limits and task validation. Everything runs on localhost."""

from __future__ import annotations

import json
import os
import socket
import ssl
import stat
import threading
import time
from pathlib import Path

import pytest

from brain.distributed import capabilities, discovery, tasks, transport
from brain.distributed.devices import JoinCode, Registry, parse_address
from brain.distributed.limits import Limits, parse_hours, parse_size, within

pytestmark = pytest.mark.skipif(not getattr(ssl, "HAS_PSK", False),
                                reason="TLS-PSK needs Python 3.13+")


# ------------------------------------------------------------------- registry
def test_registry_adds_lists_revokes_and_writes_0600(tmp_path):
    registry = Registry(tmp_path / "brain" / "devices.json")
    phone = registry.add("phone")
    pc = registry.add("pc-32gb")
    assert len(bytes.fromhex(phone.secret)) == 32
    assert phone.secret != pc.secret and phone.id != pc.id
    assert {d.name for d in registry.devices()} == {"phone", "pc-32gb"}

    mode = stat.S_IMODE(registry.path.stat().st_mode)
    assert mode == 0o600
    assert stat.S_IMODE(registry.path.parent.stat().st_mode) == 0o700
    assert not list(registry.path.parent.glob(".devices.*"))       # no temp left behind

    with pytest.raises(ValueError):
        registry.add("phone")                     # names are unique among live devices
    with pytest.raises(ValueError):
        registry.add("../etc")

    assert registry.key_for(phone.id) == phone.key
    # Another process's view (a second Registry on the same file) sees the revocation.
    Registry(registry.path).revoke("phone")
    assert registry.key_for(phone.id) is None
    assert registry.key_for("0" * 16) is None
    assert registry.get("phone").revoked
    assert registry.key_for(pc.id) == pc.key
    with pytest.raises(ValueError):
        registry.join_code("phone")
    again = registry.add("phone")                 # a revoked name can be re-enrolled
    assert again.id != phone.id


def test_join_code_round_trips_and_catches_typos(tmp_path):
    registry = Registry(tmp_path / "devices.json")
    device = registry.add("phone")
    code = registry.join_code(device, "192.168.1.20:47475")
    assert code.startswith("brain1.") and len(code) < 200 and " " not in code
    join = JoinCode.decode(code)
    assert join.device_id == device.id
    assert join.secret == device.key
    assert join.beacon_key == registry.beacon_key
    assert join.address == "192.168.1.20:47475"
    assert JoinCode.decode(code[:40] + "\n" + code[40:]).secret == device.key  # wrapped
    broken = code[:-3] + ("A" if code[-3] != "A" else "B") + code[-2:]
    with pytest.raises(ValueError):
        JoinCode.decode(broken)
    with pytest.raises(ValueError):
        JoinCode.decode(code[:-10])
    with pytest.raises(ValueError):
        JoinCode.decode("not-a-code")


def test_parse_address():
    assert parse_address("10.0.0.2:5000") == ("10.0.0.2", 5000)
    assert parse_address("spark") == ("spark", 47475)
    assert parse_address("[::1]:9") == ("::1", 9)
    with pytest.raises(ValueError):
        parse_address(":80")


# -------------------------------------------------------------------- frames
def test_frames_round_trip_and_reject_tampering_and_oversize():
    left, right = socket.socketpair()
    try:
        transport.send_frame(left, {"type": "task", "id": "t1", "kind": "x"}, b"payload")
        header, body = transport.recv_frame(right)
        assert header["type"] == "task" and header["kind"] == "x" and body == b"payload"
        assert header["size"] == 7

        # A body whose sha256 does not match its header is never handed over.
        forged = transport.encode_frame({"type": "result", "id": "t1"}, b"tampered",
                                        sha256="0" * 64)
        left.sendall(forged)
        with pytest.raises(transport.ChecksumMismatch):
            transport.recv_frame(right)
    finally:
        left.close()
        right.close()

    left, right = socket.socketpair()
    try:
        # A body over the limit is refused from the header alone, before it is read.
        left.sendall(transport.encode_frame({"type": "result", "id": "t"}, b"x" * 2048))
        with pytest.raises(transport.FrameTooLarge):
            transport.recv_frame(right, max_body=1024)
    finally:
        left.close()
        right.close()

    left, right = socket.socketpair()
    try:
        left.sendall((transport.MAX_HEADER + 1).to_bytes(4, "big"))
        with pytest.raises(transport.FrameTooLarge):
            transport.recv_frame(right)
        with pytest.raises(transport.FrameTooLarge):
            transport.send_frame(left, {"type": "x"}, b"y" * 10, max_body=5)
    finally:
        left.close()
        right.close()


# ----------------------------------------------------------------- TLS-PSK
def _psk_server(lookup):
    """Accept one connection; report the identity or the failure."""
    server = socket.create_server(("127.0.0.1", 0))
    outcome = {}

    def serve():
        raw, _ = server.accept()
        try:
            connection, identity = transport.accept(raw, lookup, timeout=5)
            outcome["identity"] = identity
            header, body = connection.recv(timeout=5)
            connection.send("echo", header["id"], body=body)
            connection.close()
        except Exception as error:      # noqa: BLE001 - the test inspects it
            outcome["error"] = error
        finally:
            server.close()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return server.getsockname()[:2], thread, outcome


def test_psk_handshake_authenticates_both_ways(tmp_path):
    registry = Registry(tmp_path / "devices.json")
    device = registry.add("pc")
    address, thread, outcome = _psk_server(registry.key_for)
    connection = transport.connect(address, device.id, device.key, timeout=5)
    assert connection.sock.version() == "TLSv1.3"
    connection.send("ping", "p1", body=b"hello")
    header, body = connection.recv(timeout=5)
    assert (header["type"], body) == ("echo", b"hello")
    thread.join(5)
    assert outcome == {"identity": device.id}


@pytest.mark.parametrize("case", ["wrong key", "unknown device", "revoked"])
def test_handshake_refuses_wrong_key_unknown_and_revoked(tmp_path, case):
    registry = Registry(tmp_path / "devices.json")
    device = registry.add("pc")
    identity, key = device.id, device.key
    if case == "wrong key":
        key = os.urandom(32)
    elif case == "unknown device":
        identity = "ab" * 8
    else:
        registry.revoke("pc")
    address, thread, outcome = _psk_server(registry.key_for)
    with pytest.raises((ssl.SSLError, ConnectionError, OSError)):
        connection = transport.connect(address, identity, key, timeout=5)
        connection.send("ping", "p1", body=b"secret")
        connection.recv(timeout=5)
    thread.join(5)
    assert "identity" not in outcome
    assert isinstance(outcome.get("error"), (ssl.SSLError, OSError))


def test_no_plaintext_fallback(monkeypatch):
    monkeypatch.setattr(ssl, "HAS_PSK", False)
    with pytest.raises(transport.PSKUnavailable):
        transport.client_context("id", b"k" * 32)
    with pytest.raises(transport.PSKUnavailable):
        transport.server_context(lambda identity: None)


# ------------------------------------------------------------------ beacons
def test_beacon_accepts_fresh_and_ignores_forged_stale_replayed():
    key = os.urandom(32)
    verifier = discovery.BeaconVerifier(key)
    now = time.time()
    packet = discovery.make_beacon(key, 47475, now=now)
    assert verifier.check(packet, "10.0.0.5", now=now) == ("10.0.0.5", 47475)
    assert verifier.check(packet, "10.0.0.5", now=now) is None             # replayed
    assert verifier.rejected["replayed"] == 1

    forged = discovery.make_beacon(os.urandom(32), 6666, now=now)
    assert verifier.check(forged, "10.0.0.66", now=now) is None             # wrong key
    fields = json.loads(discovery.make_beacon(key, 47475, now=now))
    fields["port"] = 6666                                                   # tampered
    assert verifier.check(json.dumps(fields).encode(), "10.0.0.66", now=now) is None
    assert verifier.rejected["unauthenticated"] == 2

    stale = discovery.make_beacon(key, 47475, now=now - 31)
    assert verifier.check(stale, "10.0.0.5", now=now) is None
    future = discovery.make_beacon(key, 47475, now=now + 31)
    assert verifier.check(future, "10.0.0.5", now=now) is None
    assert verifier.rejected["stale"] == 2
    assert verifier.check(b"\xff garbage", "x", now=now) is None
    assert verifier.check(b"{" * 5000, "x", now=now) is None

    named = discovery.make_beacon(key, 5000, host="spark.lan", now=now)
    assert verifier.check(named, "10.0.0.5", now=now) == ("spark.lan", 5000)


def _free_udp_port() -> int:
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    return port


def test_beacon_listener_over_udp_ignores_forgeries_and_replays():
    key = os.urandom(32)
    port = _free_udp_port()
    with discovery.BeaconListener(key, port, bind="127.0.0.1") as listener:
        sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        good = discovery.make_beacon(key, 47475)
        sender.sendto(good, ("127.0.0.1", port))
        assert listener.wait(2) == ("127.0.0.1", 47475)
        sender.sendto(good, ("127.0.0.1", port))                            # replay
        sender.sendto(discovery.make_beacon(os.urandom(32), 1), ("127.0.0.1", port))
        assert listener.wait(0.5) is None
        sender.close()

    broadcaster = discovery.BeaconBroadcaster(key, 5555, port=port, interval=0.1,
                                              targets=[("127.0.0.1", port)])
    with discovery.BeaconListener(key, port, bind="127.0.0.1") as listener:
        broadcaster.start()
        try:
            assert listener.wait(3) == ("127.0.0.1", 5555)
        finally:
            broadcaster.stop()


# ------------------------------------------------------------- capabilities
def test_capabilities_probe_has_the_fields(tmp_path):
    caps = capabilities.probe(tmp_path, gpu=False, power=lambda: {"present": False})
    for key in ("cpu_cores", "memory", "gpus", "ffmpeg", "tokenizers", "disk_free",
                "platform", "machine", "python", "battery", "android"):
        assert key in caps
    assert caps["cpu_cores"] >= 1 and caps["disk_free"] > 0
    assert caps["gpus"] == []
    json.dumps(caps)


def _supply(root: Path, name: str, **files):
    folder = root / name
    folder.mkdir(parents=True)
    for key, value in files.items():
        (folder / key).write_text(value + "\n")


def test_battery_from_sysfs(tmp_path, monkeypatch):
    monkeypatch.delenv("ANDROID_ROOT", raising=False)
    monkeypatch.delenv("ANDROID_DATA", raising=False)
    monkeypatch.setenv("PREFIX", "/usr")
    charging = tmp_path / "a"
    _supply(charging, "battery", type="Battery", status="Charging", capacity="81")
    assert capabilities.battery(charging) == {
        "present": True, "charging": True, "percent": 81, "status": "Charging",
        "source": "sysfs"}
    unplugged = tmp_path / "b"
    _supply(unplugged, "BAT0", type="Battery", status="Discharging", capacity="40")
    _supply(unplugged, "AC", type="Mains", online="0")
    assert capabilities.battery(unplugged)["charging"] is False
    desktop = tmp_path / "c"
    desktop.mkdir()
    assert capabilities.battery(desktop)["present"] is False


def test_battery_from_termux_when_sysfs_is_hidden(tmp_path, monkeypatch):
    tool = tmp_path / "bin" / "termux-battery-status"
    tool.parent.mkdir()
    tool.write_text("#!/bin/sh\necho '{\"plugged\": \"UNPLUGGED\", \"status\": "
                    "\"DISCHARGING\", \"percentage\": 55}'\n")
    tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tool.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("ANDROID_ROOT", "/system")
    hidden = tmp_path / "power_supply"
    hidden.mkdir()                       # readable but empty: SELinux on Android
    state = capabilities.battery(hidden)
    assert state["source"] == "termux"
    assert state["charging"] is False and state["percent"] == 55
    assert capabilities.battery(tmp_path / "missing", termux="no-such-tool")["charging"] \
        in (None, False)


def test_battery_unknown_without_any_source(tmp_path, monkeypatch):
    monkeypatch.setenv("ANDROID_ROOT", "/system")
    state = capabilities.battery(tmp_path / "missing", termux="no-such-tool-here")
    assert state == {"present": None, "charging": None, "percent": None, "source": None}


# -------------------------------------------------------------------- limits
def _at(hour: int, minute: int = 0) -> float:
    moment = time.localtime()
    return time.mktime((moment.tm_year, moment.tm_mon, moment.tm_mday, hour, minute, 0,
                        0, 0, -1))


def test_hours_and_charging_limits():
    assert parse_hours("22:00-07:00") == [(1320, 420)]
    assert within([(1320, 420)], 23 * 60) and within([(1320, 420)], 6 * 60 + 59)
    assert not within([(1320, 420)], 12 * 60)
    with pytest.raises(ValueError):
        parse_hours("25:00-07:00")
    with pytest.raises(ValueError):
        Limits(max_cpu=1.5)
    assert parse_size("1.5G") == int(1.5 * (1 << 30)) and parse_size("512M") == 512 << 20

    night = Limits(hours="22:00-07:00")
    assert night.available({}, now=_at(23, 30)) is None
    assert "outside active hours" in night.available({}, now=_at(12))

    plugged = Limits(charging_only=True)
    assert plugged.available({"present": True, "charging": True}) is None
    assert "not charging" in plugged.available({"present": True, "charging": False})
    assert "unknown" in plugged.available({"present": None, "charging": None})
    assert plugged.available({"present": False, "charging": None}) is None   # desktop

    assert Limits(max_cpu=0.5).threads(8) == 4 and Limits(max_cpu=0.1).threads(4) == 1
    caps = {"gpus": [], "disk_free": 10 << 30, "ffmpeg": True, "tokenizers": False}
    assert "GPU" in Limits().admits({"gpu": True}, caps)
    assert "tokenizers" in Limits().admits({"tokenizers": True}, caps)
    assert "disk" in Limits(max_disk=1 << 20).admits({"disk": 2 << 20}, caps)
    assert "hosting" in Limits().admits({"model": "qwen"}, caps)
    assert Limits(models=["qwen"]).admits({"model": "qwen", "ffmpeg": True}, caps) is None


# --------------------------------------------------------------------- tasks
def test_shared_folder_paths_cannot_escape(tmp_path):
    shared = tmp_path / "shared"
    (shared / "clips").mkdir(parents=True)
    (shared / "clips" / "a.mp4").write_bytes(b"x")
    (tmp_path / "secret.txt").write_text("private")
    (shared / "link").symlink_to(tmp_path / "secret.txt")
    (shared / "dirlink").symlink_to(tmp_path)
    limits = Limits(shared_folder=str(shared)).resolved()

    assert tasks.shared_path(limits, "clips/a.mp4") == (shared / "clips" / "a.mp4").resolve()
    for bad in ["../secret.txt", "clips/../../secret.txt", str(tmp_path / "secret.txt"),
                "/etc/passwd", "link", "dirlink/secret.txt", "clips",
                "C:\\Windows\\win.ini", "clips/a.mp4\x00", "", "../missing.mp4"]:
        with pytest.raises(tasks.Invalid):
            tasks.shared_path(limits, bad)
    # A file that is simply not there may be in another device's shared folder: an
    # error, but not a permanent one, so the coordinator tries elsewhere.
    with pytest.raises(tasks.TaskError) as missing:
        tasks.shared_path(limits, "clips/missing.mp4")
    assert not missing.value.permanent
    with pytest.raises(tasks.Invalid):
        tasks.shared_path(Limits(), "clips/a.mp4")             # no shared folder at all


def test_task_parameters_are_validated(tmp_path, monkeypatch):
    # Refused for what they ask, on a worker without ffmpeg as on one with it.
    monkeypatch.setattr(tasks.shutil, "which", lambda name, *a, **k: None)
    limits = Limits()
    with pytest.raises(tasks.Invalid, match="unknown task kind"):
        tasks.run("shell", {}, b"", tmp_path, limits)
    with pytest.raises(tasks.Invalid, match="unknown parameter"):
        tasks.run("transcode", {"height": 128, "extra_args": "-f lavfi"}, b"x", tmp_path,
                  limits)
    for bad in ({"height": 64}, {"height": "128; rm -rf /"}, {"crf": 99},
                {"rate": 12345}, {"preset": "placebo"}, {"height": True}):
        with pytest.raises(tasks.Invalid):
            tasks.run("transcode", bad, b"x", tmp_path, limits)
    with pytest.raises(tasks.Invalid, match="nothing to transcode"):
        tasks.run("transcode", {}, b"", tmp_path, limits)
    with pytest.raises(tasks.Invalid, match="not both"):
        tasks.run("transcode", {"path": "film.mp4"}, b"x", tmp_path, limits)
    # A good request on a worker without ffmpeg: this worker's failure, another may run it.
    with pytest.raises(tasks.TaskError, match="ffmpeg is not installed") as missing:
        tasks.run("transcode", {}, b"x", tmp_path, limits)
    assert not isinstance(missing.value, tasks.Invalid) and not missing.value.permanent
    with pytest.raises(tasks.Invalid):
        tasks.run("transcode", [], b"x", tmp_path, limits)
    with pytest.raises(tasks.Invalid):
        tasks.run("vocab_count", {"tokenizer_bytes": 10}, b"", tmp_path, limits)


def test_ffmpeg_command_is_a_fixed_template(tmp_path):
    argv = tasks.transcode_command("ffmpeg", tmp_path / "in.bin", tmp_path / "out.mp4",
                                   height=128, crf=28, rate=16000, audio_kbps=64,
                                   preset="veryfast", threads=2, max_bytes=1000)
    assert argv[0] == "ffmpeg" and "-protocol_whitelist" in argv
    assert argv[argv.index("-i") + 1] == f"file:{tmp_path / 'in.bin'}"
    assert argv[-1] == f"file:{tmp_path / 'out.mp4'}"
    assert argv[argv.index("-ar") + 1] == "16000" and argv[argv.index("-ac") + 1] == "1"
    assert "scale='if(gt(iw,ih),-2,128)':'if(gt(iw,ih),128,-2)'" in argv
    with pytest.raises(tasks.Invalid):
        tasks.transcode_command("ffmpeg", tmp_path, tmp_path, height="128,format=gray",
                                crf=28, rate=16000, audio_kbps=64, preset="veryfast",
                                threads=1, max_bytes=None)


def test_a_shipped_manifest_cannot_make_ffmpeg_read_outside_the_shared_folder(tmp_path,
                                                                             video_file):
    """A body that is a DASH manifest naming a local file: ffmpeg's dash demuxer opened
    it under the ``file`` protocol the template allows, transcoded it, and the worker
    sent the owner's file (any path ffmpeg could read) back to the coordinator. Only
    single-file media demuxers may open the input, so the manifest is refused."""
    import shutil

    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    private = tmp_path / "private" / "home-video.mp4"          # outside any shared folder
    private.parent.mkdir()
    shutil.copy(video_file, private)
    manifest = f"""<?xml version="1.0" encoding="UTF-8"?>
<MPD xmlns="urn:mpeg:dash:schema:mpd:2011" type="static" mediaPresentationDuration="PT1S"
 minBufferTime="PT1S" profiles="urn:mpeg:dash:profile:isoff-on-demand:2011">
 <Period><AdaptationSet mimeType="video/mp4">
  <Representation id="1" bandwidth="100000" codecs="avc1.64000c" width="320" height="180">
   <BaseURL>file:{private}</BaseURL>
  </Representation>
 </AdaptationSet></Period>
</MPD>
""".encode()
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(tasks.TaskError, match="ffmpeg failed"):
        tasks.run("transcode", {"timeout": 60}, manifest, work, Limits())
    # A media file still transcodes.
    work2 = tmp_path / "work2"
    work2.mkdir()
    meta, out = tasks.run("transcode", {"timeout": 60}, video_file.read_bytes(), work2, Limits())
    assert out and meta["height"] == 128


def test_registry_refuses_code_execution_kinds():
    table = {}
    for name in ("exec", "run_python", "shell", "eval_code", "system"):
        with pytest.raises(ValueError):
            tasks.register(name, registry=table)
    tasks.register("harmless_count", registry=table)(lambda params, body, workdir, limits: ({}, b""))
    with pytest.raises(ValueError):
        tasks.register("harmless_count", registry=table)
