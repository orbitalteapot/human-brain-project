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
import subprocess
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
    assert roles(PC32) == ["teacher", "encoders", "core", "gateway"]
    assert roles(PC16) == ["encoders", "gateway"]
    assert roles(CPU) == ["aux", "gateway"]
    assert roles(SPARK) == ["teacher", "encoders", "core", "gateway"]
    big = dict(PC32, gpus=[{"name": "H100", "memory_gib": 80.0, "unified": False}])
    assert "core" in roles(big)
    for role, why in hbp.suggest_roles(PC32):
        assert why and role in hbp.MACHINE_ROLES


def test_the_owner_confirms_and_the_gateway_and_a_core_shard_are_never_assumed(monkeypatch):
    assert hbp.choose_roles(PC32, [], yes=True) == ["teacher", "encoders"]
    assert hbp.choose_roles(PC32, ["core"], yes=True) == ["core"]
    assert hbp.choose_roles(SPARK, [], yes=True) == ["teacher", "encoders"]
    assert hbp.choose_roles(CPU, ["gateway"], yes=True) == ["gateway"]
    with pytest.raises(SystemExit, match="cannot run teacher"):
        hbp.choose_roles(CPU, ["teacher"], yes=True)
    with pytest.raises(SystemExit, match="no such role"):
        hbp.choose_roles(CPU, ["miner"], yes=True)
    # Asked one by one at a terminal (a core shard and the gateway only when answered yes).
    answers = iter(["n", "", "", "y"])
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



def test_add_on_the_spark_prints_one_line_that_joins_sets_up_and_starts_it(tmp_path, monkeypatch, capsys):
    """What the console's Pair it shows: one line for the new machine, holding the brain's join code and
    its agent's code, taking what it can run without asking (--yes), not two lines to type there."""
    _run(tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--world", "w",
         "--no-build", "--cpu", "--owner-uid", "1000")
    capsys.readouterr()
    code, _ = _run(tmp_path, monkeypatch, "--dry-run", "add", "gamer-a", "--roles", "encoders")
    assert code == 0
    out = capsys.readouterr().out
    lines = [row.strip() for row in out.splitlines() if row.strip().startswith("./hbp")]
    assert len(lines) == 1, lines
    assert lines[0].startswith("./hbp add --join ") and " --agent hbpagent1." in lines[0]
    assert lines[0].endswith(" --yes --roles encoders")


def test_the_one_line_keeps_its_agent_fetches_what_is_missing_and_starts(tmp_path, monkeypatch, capsys):
    """On the new machine the one line does everything the console then needs: its roles set up, the
    console's agent kept, the models its hosts serve fetched where missing, ./hbp up (which starts the
    agent). With --no-build only the settings are written, the agent's among them."""
    from brain.console import agent as AG
    from brain.distributed.devices import Registry

    registry = Registry(tmp_path / "devices.json")
    join = registry.join_code(registry.add("pc32"), "spark.lan:47475")
    agent = AG.pair(tmp_path / "spark", "pc32", "spark.lan")
    monkeypatch.setattr(hbp, "machine_resources", lambda: dict(PC32))
    monkeypatch.setattr(hbp, "owner_problem", lambda cfg: "")      # the suite may run as root; a build is dry here
    code, ran = _run(tmp_path / "pc", monkeypatch, "--dry-run", "add", "--join", join, "--agent", agent, "--yes")
    assert code == 0
    kept = json.loads((tmp_path / "pc" / "hbp" / "agent" / "agent.json").read_text())
    assert kept["name"] == "pc32" and kept["address"] == "spark.lan"
    words = [" ".join(c) for c in ran]
    fetch = [i for i, w in enumerate(words) if "scripts/fetch_models.py" in w]
    up = [i for i, w in enumerate(words) if " up -d " in w + " "]
    assert fetch and up and fetch[-1] < up[0]
    assert words[fetch[-1]].endswith("--missing") and "--role features --role teacher" in words[fetch[-1]]
    out = capsys.readouterr().out
    assert "its machine agent would start" in out and "this machine is pc32" in out
    # Only the settings, the agent's too, with --no-build: nothing fetched, nothing started.
    code, ran = _run(tmp_path / "pc2", monkeypatch, "--dry-run", "add", "--join", join, "--agent", agent, "--yes",
                     "--no-build")
    assert code == 0 and (tmp_path / "pc2" / "hbp" / "agent" / "agent.json").exists()
    assert not any("--missing" in " ".join(c) for c in ran) and not any(" up -d " in " ".join(c) + " " for c in ran)
    with pytest.raises(SystemExit, match="the agent's code"):
        _run(tmp_path / "pc3", monkeypatch, "--dry-run", "add", "--join", join, "--agent", "not-a-code", "--yes",
             "--no-build")


def test_fetch_missing_asks_only_for_the_models_it_serves_and_nothing_else(tmp_path, monkeypatch):
    """./hbp fetch --missing (what an agent runs before it starts a part): the models of its hosts and the
    world's voices, only those not here yet, and no books, assets or images, so a machine with everything
    needs no network."""
    _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--owner-name", "Kari", "--no-build", "--cpu",
         "--owner-uid", "1000")
    code, ran = _run(tmp_path, monkeypatch, "fetch", "--missing")
    assert code == 0
    said = [" ".join(words) for words in ran]
    models = [line for line in said if "scripts/fetch_models.py" in line]
    assert len(models) == 2 and all(line.endswith("--missing") for line in models)
    assert not any(token in line for line in said for token in ("fetch_corpora.py", "own_assets.py", " pull "))
    assert [line for line in said if "world.voices" in line], "the world runs here: its voices, where missing"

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
    # Set up for its own card (32 GB: the teacher and the senses; the speech recogniser is the
    # world PC's), never the 12 GB plan by default.
    assert cfg["gpu"]["card"] == "32gb" and hbp.role_profiles(cfg) == ["features", "teacher"]
    mine = json.loads((tmp_path / "hbp" / "machines.json").read_text())["this"]
    assert mine["roles"] == ["teacher", "encoders"] and mine["spark"] == "spark.lan:47475"
    out = capsys.readouterr().out
    assert "gateway" not in mine["roles"] and "Done here" in out
    # Only what it has: --detect changes nothing.
    other = tmp_path / "other"
    code, _ = _run(other, monkeypatch, "add", "--detect")
    assert code == 0 and not (other / "hbp").exists()


def test_a_machine_given_the_gateway_is_told_how_to_pair_it(tmp_path, monkeypatch, capsys):
    from brain.distributed.devices import Registry

    registry = Registry(tmp_path / "devices.json")
    join = registry.join_code(registry.add("office"), "spark.lan:47475")
    monkeypatch.setattr(hbp, "machine_resources", lambda: dict(CPU))
    code, _ = _run(tmp_path, monkeypatch, "--dry-run", "add", "--join", join, "--roles", "gateway", "--yes",
                   "--no-build")
    out = capsys.readouterr().out
    assert code == 0
    # The gateway is a role of its own: paired with a key of its own, never "on the Spark".
    assert "./hbp pair gateway" in out and "./hbp setup gateway --join THAT_CODE" in out
    assert "runs on the Spark" not in out and join not in out


def test_a_teachers_card_is_named_with_the_preset_it_serves_and_nothing_secret(tmp_path, monkeypatch, capsys):
    from brain.distributed.devices import Registry

    hbp.say_card("32gb")                       # the card alone: its join code is not its to say
    said = capsys.readouterr().out
    assert "Its card is 32gb" in said and "--card 32gb" in said
    # Said on a PC the Spark has enrolled already, where pairing it again is refused: the
    # preset is set on its own.
    assert "./hbp setup spark --preset spark-max" in said and "./hbp pair" not in said
    registry = Registry(tmp_path / "devices.json")
    join = registry.join_code(registry.add("pc32"), "spark.lan:47475")
    monkeypatch.setattr(hbp, "machine_resources", lambda: dict(PC32))
    code, _ = _run(tmp_path, monkeypatch, "--dry-run", "add", "--join", join, "--roles", "teacher", "--yes",
                   "--no-build")
    out = capsys.readouterr().out
    assert code == 0 and "Its card is 32gb" in out and join not in out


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
    line = next(row for row in out.splitlines() if row.strip().startswith("pc32"))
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


# ------------------------------------------------------------------ a core shard
CORE = ["--core-link", "192.168.100.0/24", "--core-iface", "enP2p1s0f1np1", "--core-address", "192.168.100.11"]


def test_adding_a_core_shard_on_the_spark_gives_the_life_the_core_link(tmp_path, monkeypatch, capsys):
    _run(tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--world", "w",
         "--no-build", "--cpu", "--owner-uid", "1000")
    code, _ = _run(tmp_path, monkeypatch, "--dry-run", "add", "spark2", "--roles", "core", *CORE)
    assert code == 0
    cfg = hbp.load(tmp_path / "hbp")
    assert cfg["spark"]["core_shards"] == ["spark2"] and cfg["spark"]["core_address"] == "192.168.100.11"
    assert "compose.core-life.yaml" in [p.name for p in hbp.compose_files(cfg)]
    life = (tmp_path / "hbp" / "life.env").read_text()
    assert "--core-shard spark2 --core-link 192.168.100.0/24 --core-address 192.168.100.11" in life
    env = (tmp_path / "hbp" / "compose.env").read_text()
    assert "HBP_CORE_IFACE=enP2p1s0f1np1" in env and "HBP_CORE_ADDRESS=192.168.100.11" in env
    out = capsys.readouterr().out
    shard_line = next(row for row in out.splitlines() if "--roles core --core-spark" in row)
    assert "--core-spark 192.168.100.11" in shard_line
    # One line to run on it, the one with the core link's options (the rehearsal printed a
    # first one without them, which fails there).
    assert out.count("./hbp add --join") == 1
    assert "--core-address 192.168.100.12" in out            # a free address on the link, suggested
    machines = json.loads((tmp_path / "hbp" / "machines.json").read_text())
    assert machines["spark2"]["core_address"] == "192.168.100.12"
    # ./hbp grow --plan counts it (asked over the core link, in the life's container).
    code, ran = _run(tmp_path, monkeypatch, "--dry-run", "grow", "--plan")
    words = ran[-1]
    assert code == 0 and words[words.index("brain.growth"):][:3] == ["brain.growth", "grow", "--plan"]
    assert words[words.index("--core-shard") + 1] == "spark2" and "192.168.100.0/24" in words
    # A second shard joins the same link; the first keeps its address. With other roles too,
    # still one line, every role in it.
    capsys.readouterr()
    _run(tmp_path, monkeypatch, "--dry-run", "add", "pc32", "--roles", "core,encoders")
    out = capsys.readouterr().out
    assert out.count("./hbp add --join") == 1 and "--roles core,encoders --core-spark 192.168.100.11" in out
    cfg = hbp.load(tmp_path / "hbp")
    assert cfg["spark"]["core_shards"] == ["spark2", "pc32"]
    assert json.loads((tmp_path / "hbp" / "machines.json").read_text())["pc32"]["core_address"] == "192.168.100.13"


def test_the_core_link_is_a_private_cable_with_room_for_the_containers(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--world", "w",
         "--no-build", "--cpu", "--owner-uid", "1000")
    for link, address, why in (("192.168.100.0/30", "192.168.100.1", "holds only the two machines"),
                               ("8.8.8.0/24", "8.8.8.8", "not a private network"),
                               ("10.231.0.0/16", "10.231.0.5", "not a private network of the core's own"),
                               ("192.168.100.0/24", "192.168.7.1", "not an address on")):
        with pytest.raises(SystemExit, match=why):
            _run(tmp_path, monkeypatch, "--dry-run", "add", "x", "--roles", "core", "--core-link", link,
                 "--core-iface", "eth1", "--core-address", address)
    with pytest.raises(SystemExit, match="needs the core link"):
        _run(tmp_path, monkeypatch, "--dry-run", "add", "x", "--roles", "core")


def test_add_on_a_shard_sets_up_the_core_shard_service_alone(tmp_path, monkeypatch, capsys):
    from brain.distributed.devices import Registry

    registry = Registry(tmp_path / "devices.json")
    join = registry.join_code(registry.add("spark2"), "spark.lan:47475")
    monkeypatch.setattr(hbp, "machine_resources", lambda: dict(SPARK, host="spark2"))
    code, _ = _run(tmp_path, monkeypatch, "--dry-run", "add", "--join", join, "--roles", "core", "--yes",
                   "--no-build", "--core-spark", "192.168.100.11", "--core-link", "192.168.100.0/24",
                   "--core-iface", "enP2p1s0f1np1", "--core-address", "192.168.100.12")
    assert code == 0
    cfg = hbp.load(tmp_path / "hbp")
    assert cfg["roles"] == ["gpu"] and cfg["gpu"]["core_join"] == join and cfg["gpu"]["hosts"] == "none"
    assert hbp.role_profiles(cfg) == ["core"] and hbp.gpu_hosts(cfg) == []
    assert "compose.core-shard.yaml" in [p.name for p in hbp.compose_files(cfg)]
    env = (tmp_path / "hbp" / "compose.env").read_text()
    assert "HBP_CORE_SPARK=192.168.100.11" in env and "HBP_CORE_ADDRESS=192.168.100.12" in env
    with pytest.raises(SystemExit, match="--core-spark"):
        _run(tmp_path / "again", monkeypatch, "--dry-run", "add", "--join", join, "--roles", "core", "--yes",
             "--no-build")


def test_add_on_a_shard_passes_the_build_options_on_and_cpu_images_ask_for_no_gpu(tmp_path, monkeypatch, capsys):
    """Found in the two-machine rehearsal: ./hbp add --join builds the images (it runs ./hbp
    setup gpu), and a failed build says to give --ca-file, which ./hbp add did not take; and a
    shard with CPU images asked Docker for an NVIDIA device all the same ("could not select
    device driver nvidia")."""
    from brain.distributed.devices import Registry

    registry = Registry(tmp_path / "devices.json")
    join = registry.join_code(registry.add("shard1"), "spark.lan:47475")
    monkeypatch.setattr(hbp, "machine_resources", lambda: dict(SPARK, host="shard1"))
    seen = []
    real = hbp.main

    def main(argv=None):
        seen.append(list(argv or []))
        return real([*argv, "--cpu"] if argv and argv[0] == "setup" else argv)

    monkeypatch.setattr(hbp, "main", main)
    code, _ = _run(tmp_path, monkeypatch, "--dry-run", "add", "--join", join, "--roles", "core", "--yes",
                   "--no-build", "--core-spark", "192.168.100.11", "--core-link", "192.168.100.0/24",
                   "--core-iface", "cable0", "--core-address", "192.168.100.12",
                   "--ca-file", "/home/kari/proxy-ca.pem", "--torch-index", "pypi", "--base", "my-base:1")
    assert code == 0
    setup = next(argv for argv in seen if argv and argv[0] == "setup")
    for flag, value in (("--ca-file", "/home/kari/proxy-ca.pem"), ("--torch-index", "pypi"), ("--base", "my-base:1")):
        assert setup[setup.index(flag) + 1] == value
    cfg = hbp.load(tmp_path / "hbp")
    assert cfg["variant"] == "cpu" and cfg["torch_index"] == "pypi" and cfg["base"] == "my-base:1"
    names = [p.name for p in hbp.compose_files(cfg)]
    assert "compose.core-shard.yaml" in names and "compose.core-shard-gpu.yaml" not in names
    cfg["variant"] = "gpu"
    assert "compose.core-shard-gpu.yaml" in [p.name for p in hbp.compose_files(cfg)]


def test_check_counts_the_core_link_as_the_life_s_own_internal_network():
    """Found in the two-machine rehearsal: with a core shard the life is on the core link
    too, and ./hbp check said its networks were NOT internal (the macvlan had a gateway)."""
    cfg = hbp.defaults()
    cfg["roles"] = ["spark"]
    assert hbp.life_network_row(cfg, ["hbp_life"], True)[0]
    assert not hbp.life_network_row(cfg, ["hbp_core", "hbp_life"], True)[0]      # no shard: not its own
    cfg["spark"].update(core_shards=["shard1"], core_link="192.168.100.0/24", core_iface="eth1",
                        core_address="192.168.100.11")
    ok, words = hbp.life_network_row(cfg, ["hbp_core", "hbp_life"], True)
    assert ok and "the core link" in words
    assert not hbp.life_network_row(cfg, ["hbp_core", "hbp_life"], False)[0]     # one with a way out
    assert not hbp.life_network_row(cfg, ["hbp_core", "hbp_life", "hbp_web"], True)[0]


def test_enrolling_the_gpu_pc_offers_the_spark_the_preset_its_card_serves(tmp_path, monkeypatch, capsys):
    """The 32 GB card serves the 27B teacher and DINOv2-L, which spark-max expects; with
    spark-donor the life would ask for the 9B, which no device would host. Set with the
    owner's confirmation; otherwise said, and not changed."""
    _run(tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--world", "w",
         "--no-build", "--cpu", "--owner-uid", "1000")
    assert hbp.load(tmp_path / "hbp")["spark"]["preset"] == "spark-donor"
    monkeypatch.setattr(hbp, "tty", lambda: False)
    code, _ = _run(tmp_path, monkeypatch, "--dry-run", "add", "pc32", "--roles", "teacher,encoders", "--card", "32gb")
    assert code == 0 and hbp.load(tmp_path / "hbp")["spark"]["preset"] == "spark-donor"     # not asked: not changed
    out = capsys.readouterr().out
    assert "Qwen/Qwen3.5-27B" in out and "./hbp setup spark --preset spark-max" in out
    _run(tmp_path, monkeypatch, "--dry-run", "pair", "pc32", "--card", "32gb", "--yes")
    cfg = hbp.load(tmp_path / "hbp")
    assert cfg["spark"]["preset"] == "spark-max"
    assert "--preset spark-max" in (tmp_path / "hbp" / "life.env").read_text()
    # Asked at a terminal: the owner says no.
    _run(tmp_path, monkeypatch, "setup", "spark", "--preset", "spark-donor", "--no-build")
    monkeypatch.setattr(hbp, "tty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "n")
    _run(tmp_path, monkeypatch, "--dry-run", "pair", "pc32", "--card", "32gb")
    assert hbp.load(tmp_path / "hbp")["spark"]["preset"] == "spark-donor"
    monkeypatch.setattr("builtins.input", lambda prompt: "")          # Enter: yes
    _run(tmp_path, monkeypatch, "--dry-run", "pair", "pc32", "--card", "32gb")
    assert hbp.load(tmp_path / "hbp")["spark"]["preset"] == "spark-max"
    # The 16 GB world PC serves no teacher: the preset does not follow it.
    capsys.readouterr()
    _run(tmp_path, monkeypatch, "--dry-run", "pair", "pc16", "--card", "16gb", "--yes")
    assert "not the teacher" in capsys.readouterr().out
    # And on the GPU PC, ./hbp add --join sets its hosts up for its own card, and says what the Spark wants.
    from brain.distributed.devices import Registry

    registry = Registry(tmp_path / "devices.json")
    join = registry.join_code(registry.add("pc32"), "spark.lan:47475")
    monkeypatch.setattr(hbp, "machine_resources", lambda: dict(PC32))
    _run(tmp_path / "pc", monkeypatch, "--dry-run", "add", "--join", join, "--roles", "teacher,encoders", "--yes",
         "--no-build")
    assert hbp.load(tmp_path / "pc" / "hbp")["gpu"]["card"] == "32gb"
    # (pc32 is enrolled already: pairing it again would be refused, so the preset is named)
    assert "./hbp setup spark --preset spark-max" in capsys.readouterr().out


def test_check_says_reachable_authenticated_and_speed_and_warns_when_slow(tmp_path, monkeypatch):
    cfg = hbp.defaults()
    cfg.update(roles=["spark"], variant="cpu")
    cfg["owner"].update(uid=1000, gid=1000)
    cfg["nets"] = hbp.choose_nets([])
    cfg["spark"].update(core_shards=["spark2", "pc32", "gone"], core_link="192.168.100.0/24",
                        core_iface="eth1", core_address="192.168.100.11")
    rows = [{"name": "spark2", "reachable": True, "authenticated": True, "speed_gbps": 92.4,
             "verdict": "a step at the Spark preset would spend ~0.03 s on it per stage boundary (0% of a ~24 s step)"},
            {"name": "pc32", "reachable": True, "authenticated": True, "speed_gbps": 0.94,
             "verdict": "too slow to pay: a step at the Spark preset would spend ~3.18 s on it per stage boundary"},
            {"name": "gone", "reachable": False, "authenticated": False, "detail": "it did not knock within 20 s"}]
    monkeypatch.setattr(hbp, "core_check_rows", lambda cfg, home, docker: rows)
    report = hbp.Report()
    hbp.check_core(cfg, tmp_path, hbp.Docker(dry=True), report)
    seen = {name: (state, detail) for name, state, detail in report.rows}
    assert seen["core link to spark2"][0] == "ok"
    assert seen["core link to spark2"][1].startswith("reachable / authenticated / speed 92.40 Gb/s")
    assert seen["core link to pc32"][0] == "note" and "WARNING" in seen["core link to pc32"][1]
    assert "too slow to pay" in seen["core link to pc32"][1]
    assert seen["core link to gone"][0] == "FAIL" and "not reachable" in seen["core link to gone"][1]


def test_a_shard_not_admitted_yet_is_not_red_on_its_own_side(tmp_path, monkeypatch):
    """Found in the two-machine rehearsal: ./hbp check on the shard before the Spark's said
    FAIL "reachable / not authenticated": it is waiting at the Spark's door, and only the
    Spark's check (or a night) admits it."""
    cfg = hbp.defaults()
    cfg.update(roles=["gpu"], variant="cpu")
    cfg["gpu"].update(hosts="none", core_join="brain1.x", core_spark="192.168.100.11",
                      core_link="192.168.100.0/24", core_iface="cable0", core_address="192.168.100.12")
    waiting = {"spark": "192.168.100.11", "link": "192.168.100.12", "reachable": True, "authenticated": False,
               "door": "closed (it opens at night, or for ./hbp check there)", "state": "waiting at the Spark's door"}
    monkeypatch.setattr(hbp, "core_check_rows", lambda cfg, home, docker: [waiting])
    report = hbp.Report()
    hbp.check_core(cfg, tmp_path, hbp.Docker(dry=True), report)
    (_, state, detail), = report.rows
    assert state == "note" and "./hbp check on the Spark admits it" in detail
    # Unreachable is red still.
    monkeypatch.setattr(hbp, "core_check_rows", lambda cfg, home, docker: [
        dict(waiting, reachable=False, detail="OSError: No route to host")])
    report = hbp.Report()
    hbp.check_core(cfg, tmp_path, hbp.Docker(dry=True), report)
    assert report.rows[0][1] == "FAIL"


def test_status_shows_each_core_shards_stage_and_memory(tmp_path, monkeypatch, capsys):
    cfg = hbp.defaults()
    cfg.update(roles=["spark"], variant="cpu")
    cfg["owner"].update(uid=1000, gid=1000)
    cfg["nets"] = hbp.choose_nets([])
    cfg["spark"].update(core_shards=["spark2"], core_link="192.168.100.0/24", core_iface="eth1",
                        core_address="192.168.100.11")
    night = {"night": {"decision": "pipeline", "why": "across this Spark and spark2",
                       "stages": [{"where": "this Spark", "layers": "0-3"}, {"where": "spark2", "layers": "4-27"}],
                       "shards": [{"name": "spark2", "memory_gb": 128.0, "gpu": True, "unified": True,
                                   "link": "192.168.100.12"}], "missing": []}}
    docker = hbp.Docker(dry=True)
    monkeypatch.setattr(docker, "output", lambda command, check=True: json.dumps(night))
    lines = hbp.core_status_lines(cfg, tmp_path, docker)
    text = "\n".join(lines)
    assert "this Spark          workspace layers 0-3" in text
    assert "spark2             workspace layers 4-27, 128.0 GB unified GPU" in text


def test_a_machine_without_the_life_is_not_told_of_the_life_s_clone(monkeypatch):
    """Found in the two-machine rehearsal: on a core shard ./hbp up and ./hbp update spoke of
    "the life's clone", which only the Spark has."""
    cfg = hbp.defaults()
    cfg.update(roles=["gpu"], variant="cpu")
    docker = hbp.Docker()
    monkeypatch.setattr(docker, "output", lambda command, check=True: "0123456789abcdef0123\n")
    note = hbp.images_behind(cfg, docker)
    assert note.startswith("NOTE: the images hold commit 0123456789ab") and "life" not in note
    cfg["roles"] = ["spark"]
    assert "and the life's clone" in hbp.images_behind(cfg, docker)


def test_down_on_a_machine_without_the_life_does_not_speak_of_it(tmp_path, monkeypatch, capsys):
    cfg = hbp.defaults()
    cfg.update(roles=["gpu"], variant="cpu")
    cfg["nets"] = hbp.choose_nets([])
    hbp.save(cfg, tmp_path / "hbp")
    monkeypatch.setenv("HBP_HOME", str(tmp_path / "hbp"))
    assert hbp.main(["--dry-run", "down"]) == 0
    out = capsys.readouterr().out
    assert "Stopped." in out and "the life" not in out.split("Stopped.")[1]


def test_status_shows_a_feature_host_that_serves_the_life_as_connected():
    """Found in the two-machine rehearsal: the GPU PC's feature host served the life's every
    sense on the feature port, and ./hbp status said "gpu-pc  not connected  nothing yet"."""
    row = {"name": "gpu-pc", "connected": True, "revoked": False, "feature_host": ["hearing", "speaker", "vision"]}
    line, = [shown for shown in hbp.machines_lines([row], {}) if "gpu-pc" in shown]
    assert "connected" in line and "not connected" not in line
    assert "feature host: serves hearing, speaker, vision" in line



def test_pairing_in_the_life_s_container_names_the_owner_s_commands(tmp_path, monkeypatch, capsys):
    """Found in the two-machine rehearsal: ./hbp pair gpu-pc printed "python -m
    brain.distributed worker --join CODE" and a bare `revoke`, which a containers owner does
    not run; the GPU PC joins with ./hbp setup gpu --join CODE."""
    from brain.distributed.cli import main as devices

    monkeypatch.setenv("HBP_CONTAINER", "1")
    assert devices(["--devices", str(tmp_path / "devices.json"), "pair", "--name", "gpu-pc",
                    "--address", "spark:47475"]) == 0
    out = capsys.readouterr().out
    assert "./hbp setup gpu --join brain1." in out and "./hbp as-life python -m brain.distributed revoke gpu-pc" in out
    monkeypatch.delenv("HBP_CONTAINER")
    assert devices(["--devices", str(tmp_path / "devices.json"), "pair", "--name", "phone"]) == 0
    assert "python -m brain.distributed worker --join brain1." in capsys.readouterr().out



def test_check_says_plainly_that_the_code_writer_is_off():
    """With the code writer off (no key, no model) ./hbp check on one machine said nothing of
    it: found when the two-machine rehearsal took the code writer's merge."""
    cfg = hbp.defaults()
    cfg["roles"] = ["all"]
    assert hbp.code_writer_off(cfg).startswith("off: its nights change no code")
    assert "./hbp setup all --code-writer-key-file" in hbp.code_writer_off(cfg)
    cfg["roles"] = ["gpu", "gateway"]
    assert "./hbp setup gateway --code-writer-key-file" in hbp.code_writer_off(cfg)
    cfg["gateway"]["code_writer"].update(enabled=True, model="a-model")
    assert hbp.code_writer_off(cfg) == ""                       # on: its own rows say the rest
    cfg = hbp.defaults()
    cfg["roles"] = ["spark"]
    cfg["spark"]["gateway"] = "gpupc"
    assert hbp.code_writer_off(cfg) == ""                       # the relay's rows say it, from the gateway PC



def test_a_core_shard_alone_has_no_gpu_plan_row(monkeypatch):
    """On the rehearsal's shard (--hosts none) ./hbp check said "GPU plan (32gb): : ~0 GB
    estimated": a plan of no hosts. Its night measures its card itself."""
    cfg = hbp.defaults()
    cfg["roles"] = ["gpu"]
    cfg["gpu"].update(card="32gb", hosts="none")
    report = hbp.Report()
    hbp.check_card(cfg, report)
    assert report.rows == []



def test_status_does_not_call_a_core_shard_not_connected():
    """A core shard waits at the Spark's core door, never at the coordinator: ./hbp status said
    "shard1  not connected" above the core section that showed its stage."""
    line, = [shown for shown in hbp.machines_lines([{"name": "shard1", "connected": False, "revoked": False}],
                                            {"shard1": {"roles": ["core"]}}) if "shard1" in shown]
    assert "not connected" not in line and "on the core link" in line


# ------------------------------------------------------------------ a phone, on one machine
def _paired_address(ran) -> str:
    words = next(c for c in reversed(ran) if "brain.distributed" in c and "pair" in c)
    return words[words.index("--address") + 1]


def test_a_phone_paired_on_one_machine_gets_an_address_it_can_reach(tmp_path, monkeypatch, capsys):
    """The two-machine rehearsal: ./hbp pair phone on one machine put the life's own address
    (inside Docker) into the join code, which a phone on the home network cannot reach. Now
    the GPU role's hosts beside the life keep that address; a phone (any other device) gets
    this machine's address on the home network — setup's, else the one its default route
    leaves from — or is refused, with the reason and the --address to give."""
    _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--owner-name", "Kari", "--no-build", "--cpu",
         "--owner-uid", "1000", "--address", "hbp-box")
    cfg = hbp.load(tmp_path / "hbp")
    inside = hbp.net_hosts(cfg["nets"]["life"])[1]
    resolves = {"hbp-box": ["127.0.1.1"]}                     # Debian's /etc/hosts: the hostname is loopback
    monkeypatch.setattr(hbp, "addresses_of_quietly", lambda text: [
        a for a in resolves.get(text, [text]) if not a.startswith("127.")] if text else [])
    monkeypatch.setattr(hbp, "source_address", lambda host, port=0: "192.168.77.10")
    _, ran = _run(tmp_path, monkeypatch, "--dry-run", "pair", "phone")
    assert _paired_address(ran) == "192.168.77.10:47475"
    out = capsys.readouterr().out
    assert "phone's join code carries 192.168.77.10" in out and "default route" in out
    _, ran = _run(tmp_path, monkeypatch, "--dry-run", "pair", "gpu-pc")     # the GPU role, beside the life
    assert _paired_address(ran) == f"{inside}:47475"
    _, ran = _run(tmp_path, monkeypatch, "--dry-run", "pair", "phone", "--address", "10.0.0.5")
    assert _paired_address(ran) == "10.0.0.5:47475"
    # Setup's address, when it is one, is the one it gives.
    resolves["hbp-box"] = ["192.168.77.23"]
    _, ran = _run(tmp_path, monkeypatch, "--dry-run", "pair", "phone")
    assert _paired_address(ran) == "192.168.77.23:47475"
    # Nothing usable: no default route, and setup's name is loopback (or Docker's) here.
    resolves["hbp-box"] = ["127.0.1.1"]
    monkeypatch.setattr(hbp, "source_address", lambda host, port=0: inside)
    with pytest.raises(SystemExit, match=r"inside Docker, where phone cannot reach it.*--address"):
        _run(tmp_path, monkeypatch, "--dry-run", "pair", "phone")
    # Another machine added on a one-machine Spark is elsewhere too.
    monkeypatch.setattr(hbp, "source_address", lambda host, port=0: "192.168.77.10")
    _, ran = _run(tmp_path, monkeypatch, "--dry-run", "add", "gpu-pc", "--roles", "teacher")
    assert _paired_address(ran) == "192.168.77.10:47475"


def test_a_new_life_pairs_its_hosts_again_with_one_command_and_check_says_so(tmp_path, monkeypatch, capsys):
    """docs/local-test-report.md, issue 26: a new life on kept settings lost its sight and hearing: its feature
    host kept the old join code and the new life refused it for ever, with no hint. ./hbp pair hosts pairs the
    hosts beside the life again (the old device revoked), keeps their new code, and says ./hbp up; ./hbp check
    is red, with that command, while the life does not know the hosts' code."""
    from brain.distributed.devices import Registry

    _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--owner-name", "Kari", "--no-build", "--cpu",
         "--owner-uid", "1000", "--address", "hbp-box")
    old = Registry(tmp_path / "old.json")
    old_code = old.join_code(old.add("gpu-pc"), "10.231.1.10:47475")
    _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--no-build", "--cpu", "--join", old_code)
    home = tmp_path / "hbp"
    cfg = hbp.load(home)
    assert cfg["gpu"]["features_join"] == old_code
    life = Registry(tmp_path / "life.json")                    # the new life's own registry: empty
    ran = []

    class LifeDocker(hbp.Docker):
        def __init__(self):
            super().__init__(dry=False)
            self.dry = False                    # _run's recording Docker makes every new one dry

        def output(self, command, check=True):
            if "status" in command:
                return json.dumps([{"id": d.id, "name": d.name, "revoked": d.revoked} for d in life.devices()])
            return ""

        def run(self, command, check=True, input=None, capture=False, cwd=None):
            command = list(command)
            ran.append(command)
            if "revoke" in command:
                return subprocess.CompletedProcess(command, 1, "", "no such device")
            if "pair" in command:
                code = life.join_code(life.add(command[command.index("--name") + 1]), "10.231.1.10:47475")
                return subprocess.CompletedProcess(command, 0, f"Enrolled gpu-pc\n  ./hbp setup gpu --join {code}\n", "")
            return subprocess.CompletedProcess(command, 0, "", "")

    docker = LifeDocker()
    assert hbp.hosts_paired(cfg, home, docker) is False
    report = hbp.Report()
    hbp.check_hosts_paired(cfg, home, docker, report)
    assert report.rows[0][:2] == ("feature hosts: paired", "FAIL") and "./hbp pair hosts" in report.rows[0][2]
    monkeypatch.setattr(hbp, "prepared", lambda args: (cfg, home, docker))
    capsys.readouterr()
    assert hbp.main(["pair", "hosts"]) == 0
    assert any("revoke" in c for c in ran) and any("pair" in c and "gpu-pc" in c for c in ran)
    out = capsys.readouterr().out
    assert "paired with this life anew" in out and "Next: ./hbp up" in out
    again = hbp.load(home)
    assert again["gpu"]["features_join"] == again["gpu"]["teacher_join"] != old_code
    assert hbp.hosts_paired(again, home, docker) is True
    # A host refused by the life says so in its last words, which ./hbp check reads on a GPU PC too.
    gpu = hbp.defaults()
    gpu.update(roles=["gpu"], nets=hbp.choose_nets([]))
    gpu["gpu"]["features_join"] = old_code
    monkeypatch.setattr(hbp, "inspect", lambda docker, cfg, home, service: {"Id": f"c-{service}"})
    monkeypatch.setattr(hbp, "last_words", lambda docker, container, lines=3: [
        "region host: cannot reach 10.0.0.2:47476 (... the life at 10.0.0.2:47476 does not know this device's join "
        "code (device ab12: paired with another life ...)"])
    report = hbp.Report()
    real = hbp.Docker(dry=False)
    real.dry = False
    hbp.check_hosts_paired(gpu, home, real, report)
    assert report.rows and report.rows[0][1] == "FAIL" and "./hbp setup gpu --join CODE" in report.rows[0][2]
