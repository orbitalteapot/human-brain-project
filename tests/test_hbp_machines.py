"""One way to add a machine (``./hbp add``) and every machine in ``./hbp status``.

* on the Spark, ``./hbp add NAME`` enrols it the device layer's way (``pair``, as the
  life, with the image's code) and says what to run on it;
* on the machine, ``./hbp add --join CODE`` reads what it has, suggests the roles it
  can run, and sets up only what its owner confirms — never the internet gateway or a
  core shard unless named;
* ``./hbp status`` on the Spark lists every machine, its roles and what it gives;
* the boundary holds: nothing here scans the network or reaches a machine on its own.
"""

from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_hbp import _run, hbp  # noqa: E402

SPARK = {"host": "spark", "cores": 20, "memory_gib": 119.7,
         "gpus": [{"name": "NVIDIA GB10", "memory_gib": 119.7, "unified": True}]}
PC32 = {"host": "pc32", "cores": 16, "memory_gib": 64.0,
        "gpus": [{"name": "NVIDIA GeForce RTX 5090", "memory_gib": 31.8, "unified": False}]}
PC16 = {"host": "pc16", "cores": 12, "memory_gib": 32.0,
        "gpus": [{"name": "NVIDIA GeForce RTX 4080", "memory_gib": 16.0, "unified": False}]}
CPU = {"host": "office", "cores": 8, "memory_gib": 16.0, "gpus": []}


def roles(resources):
    return [role for role, _ in hbp.suggest_roles(resources)]


def test_it_suggests_what_each_machine_can_run():
    assert roles(PC32) == ["teacher", "encoders", "gateway"]
    assert roles(PC16) == ["encoders", "gateway"]
    assert roles(CPU) == ["aux", "gateway"]
    assert roles(SPARK) == ["teacher", "encoders", "core", "gateway"]
    big = dict(PC32, gpus=[{"name": "H100", "memory_gib": 80.0, "unified": False}])
    assert "core" in roles(big)
    for role, why in hbp.suggest_roles(PC32):
        assert why and role in hbp.MACHINE_ROLES


def test_the_owner_confirms_and_the_gateway_and_a_core_shard_are_never_assumed(monkeypatch):
    assert hbp.choose_roles(PC32, [], yes=True) == ["teacher", "encoders"]
    assert hbp.choose_roles(SPARK, [], yes=True) == ["teacher", "encoders"]
    assert hbp.choose_roles(CPU, ["gateway"], yes=True) == ["gateway"]
    with pytest.raises(SystemExit, match="cannot run teacher"):
        hbp.choose_roles(CPU, ["teacher"], yes=True)
    with pytest.raises(SystemExit, match="no such role"):
        hbp.choose_roles(CPU, ["miner"], yes=True)
    # Asked one by one at a terminal.
    answers = iter(["n", "", "y"])
    monkeypatch.setattr(hbp, "tty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    assert hbp.choose_roles(PC32, [], yes=False) == ["encoders", "gateway"]


def test_a_join_code_is_read_as_the_device_layer_writes_it(tmp_path):
    from brain.distributed.devices import Registry

    registry = Registry(tmp_path / "devices.json")
    device = registry.add("pc32")
    code = registry.join_code(device, "spark.lan:47475")
    assert hbp._join_parts(code) == (device.id, "spark.lan:47475")
    with pytest.raises(SystemExit, match="damaged"):
        hbp._join_parts(code[:-9])


def test_add_on_the_spark_pairs_it_as_the_life(tmp_path, monkeypatch, capsys):
    _run(tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--world", "w",
         "--no-build", "--cpu", "--owner-uid", "1000")
    code, ran = _run(tmp_path, monkeypatch, "--dry-run", "add", "pc32", "--roles", "teacher,encoders")
    assert code == 0
    words = ran[-1]
    at = words.index("python")
    assert words[at:at + 6] == ["python", "-m", "brain.distributed", "pair", "--name", "pc32"]
    assert "/opt/hbp/code" in words
    out = capsys.readouterr().out
    assert "./hbp add --join" in out and "--roles teacher,encoders" in out
    machines = json.loads((tmp_path / "hbp" / "machines.json").read_text())
    assert machines["pc32"]["roles"] == ["teacher", "encoders"]


def test_add_on_the_machine_sets_up_only_what_was_confirmed(tmp_path, monkeypatch, capsys):
    from brain.distributed.devices import Registry

    registry = Registry(tmp_path / "devices.json")
    join = registry.join_code(registry.add("pc32"), "spark.lan:47475")
    monkeypatch.setattr(hbp, "machine_resources", lambda: dict(PC32))
    code, ran = _run(tmp_path, monkeypatch, "--dry-run", "add", "--join", join, "--yes", "--no-build")
    assert code == 0
    cfg = hbp.load(tmp_path / "hbp")
    assert cfg["roles"] == ["gpu"]
    assert cfg["gpu"]["features_join"] == join and cfg["gpu"]["teacher_join"] == join
    assert hbp.role_profiles(cfg) == ["gpu", "features", "teacher"]
    mine = json.loads((tmp_path / "hbp" / "machines.json").read_text())["this"]
    assert mine["roles"] == ["teacher", "encoders"] and mine["spark"] == "spark.lan:47475"
    out = capsys.readouterr().out
    assert "gateway" not in mine["roles"] and "Done here" in out
    # Only what it has: --detect changes nothing.
    other = tmp_path / "other"
    code, _ = _run(other, monkeypatch, "add", "--detect")
    assert code == 0 and not (other / "hbp").exists()


def test_status_on_the_spark_lists_every_machine_and_what_it_gives(tmp_path, monkeypatch, capsys):
    _run(tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--world", "w",
         "--no-build", "--cpu", "--owner-uid", "1000")
    hbp.save_machines(tmp_path / "hbp", {"pc32": {"roles": ["teacher", "encoders"]},
                                         "pc-new": {"roles": ["aux"]}})
    rows = [{"name": "pc32", "connected": True, "revoked": False, "link_mbit": 940.0,
             "capabilities": {"cpu_cores": 16, "memory": {"total": 64 * 2**30},
                              "gpus": [{"name": "RTX 5090", "memory_bytes": 32 * 2**30}]}},
            {"name": "phone", "connected": True, "revoked": False,
             "capabilities": {"cpu_cores": 8, "aux": [{"name": "small", "model": "qwen2.5:1.5b"}]}}]
    monkeypatch.setattr(hbp, "devices_status", lambda cfg, home, docker: rows)
    code, _ = _run(tmp_path, monkeypatch, "status")
    out = capsys.readouterr().out
    assert code == 0
    assert "this Spark" in out and "the core" in out
    line = next(l for l in out.splitlines() if l.strip().startswith("pc32"))
    assert "connected" in line and "teacher" in line and "RTX 5090 32 GB" in line and "940.0 Mb/s" in line
    assert "aux brain small (qwen2.5:1.5b)" in out
    assert "pc-new" in out and "paired, not seen yet" in out


def test_nothing_here_scans_the_network_or_reaches_a_machine_by_itself():
    source = "\n".join(inspect.getsource(f) for f in (
        hbp.cmd_add, hbp.add_here, hbp.machine_resources, hbp.suggest_roles, hbp.devices_status,
        hbp.machines_lines, hbp._nvidia_gpus))
    for word in ("nmap", "arp", "ping", "connect(", "ssh", "scp", "broadcast", "ip_network(",
                 "subprocess.Popen", "curl", "wget"):
        assert word not in source, word
