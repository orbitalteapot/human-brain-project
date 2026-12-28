"""Any machine of the house can become the main one, and every other machine finds it again by itself.

The main role (the life, its device coordinator, the console's manager, the plan, the machines' list
and every machine's key) goes to another machine by a full backup sent over that machine's own agent
link and restored there (brain/console/handover.py); any failure before the life runs there leaves
everything as it was. The machines that did not move follow it: told over their link at the handover,
or, off then, by the main machine's announcements, signed under their own keys, believed only once the
handshake there completes (brain/console/rediscover.py). Here: one handover end to end over the real
links between stand-in machines (an old main machine, a new one, one told, one that was off), a failure
at every step, the settings' bundle, the announcements, a part set up on a machine that was not, a
machine removed, backups and restores from the page.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import socket
import ssl
import stat
import sys
import tarfile
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_hbp import _run, hbp  # noqa: E402
from test_moves import FakeDestination, FakeSource, Stand, _life, _machines  # noqa: E402
from test_moves import Here as CountingHere  # noqa: E402

from brain import placement as P  # noqa: E402
from brain.console import actions as A  # noqa: E402
from brain.console import agent as AG  # noqa: E402
from brain.console import handover as HO  # noqa: E402
from brain.console import manager as M  # noqa: E402
from brain.console import move as MV  # noqa: E402
from brain.console import rediscover as R  # noqa: E402
from brain.console import volumes as VO  # noqa: E402
from brain.distributed.devices import JoinCode, Registry  # noqa: E402
from brain.trip import chain_continues, record_head  # noqa: E402

PSK = pytest.mark.skipif(not getattr(ssl, "HAS_PSK", False), reason="this Python's ssl has no TLS-PSK")


def _loopback_is_home(monkeypatch):
    """The stand-in machines all live on this machine's loopback address: taken as the home network here."""
    real = R.home_address
    monkeypatch.setattr(R, "home_address", lambda text: str(text).startswith("127.") or real(text))


def _free_udp() -> int:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def _refused(port: int) -> bool:
    """Whether nothing listens on ``port`` here any more."""
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) != 0


def _wait(check, seconds=20.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.05)
    return check()


def _tree(folder: Path) -> dict:
    """Every file under ``folder`` with its digest and mode (what "as it was" means for a settings folder)."""
    out = {}
    for path in sorted(Path(folder).rglob("*")):
        if path.is_file():
            out[path.relative_to(folder).as_posix()] = (hashlib.sha256(path.read_bytes()).hexdigest(),
                                                       stat.S_IMODE(path.stat().st_mode))
    return out


def _code(registry: Registry, name: str, address: str) -> str:
    return registry.join_code(registry.add(name), address)


def _settings(home: Path, roles, **sections) -> None:
    home.mkdir(parents=True, exist_ok=True)
    os.chmod(home, 0o700)
    cfg = hbp.defaults()
    cfg["roles"] = list(roles)
    cfg["owner"].update(name="Kari", uid=1000, gid=1000)
    cfg["nets"] = hbp.choose_nets([])
    for key, value in sections.items():
        cfg[key] = hbp.merge(cfg[key], value) if isinstance(value, dict) else value
    hbp.save(cfg, home)


def _old_main(home: Path, plan: dict) -> None:
    """The main machine's settings: the console token, the agents' keys, the backup's key, the console's log,
    the machines' list, the plan; its world and its gateway beside the life (one machine for everything)."""
    _settings(home, ["all"], spark={"address": "127.0.0.1", "preset": "spark-donor", "anchors": "nas.lan"},
              backup={"to": "me@nas.lan:/volume1/hbp"})
    for name, data in (("console-token", "c" * 32 + "\n"), ("page-token", "p" * 32 + "\n"),
                       ("world-being-token", "b" * 48 + "\n"), ("backup/key", "-----BEGIN OPENSSH-----\n"),
                       ("console/actions.jsonl", '{"step": "proposed"}\n')):
        (home / name).parent.mkdir(parents=True, exist_ok=True)
        (home / name).write_text(data)
        os.chmod(home / name, 0o600)
    (home / "welfare.toml").write_text("# the welfare rules\n")
    os.chmod(home / "welfare.toml", 0o644)
    (home / "joins" / "features").mkdir(parents=True)
    (home / "move").mkdir()
    (home / "move" / "moved.json").write_text("{}")
    os.symlink("/etc/passwd", home / "a-link")                        # never followed, never sent
    hbp.save_machines(home, {"gamer": {"roles": ["encoders"], "paired": "2026-12-01T10:00:00"},
                             "pc": {"roles": ["teacher"], "paired": "2026-12-02T10:00:00"},
                             "laptop": {"roles": ["encoders"], "paired": "2026-12-03T10:00:00"}})
    P.save(home, plan, by="a test")


class StandMain(VO.DockerMain):
    """The main machine handing over, as the real one (its settings packed, its machines told, its step down)
    but its volumes and containers a stand-in's (``Stand``)."""

    def __init__(self, home: Path, machine: Stand, door, night: bool = False):
        super().__init__(hbp, hbp.load(home), home, lambda step, data: "", door, "xeon")
        self.fake = FakeSource(machine, night=night)
        self.rows = self.fake.rows
        self.fail = ""

    def quiet(self, role):
        return self.fake.quiet(role)

    def stop(self, role):
        self.fake.stop(role)

    def start(self, role):
        self.fake.start(role)

    def pack(self, volume, folder):
        if self.fail == "pack":
            raise MV.MoveError("the disk here is full (a stand-in's)")
        return self.fake.pack(volume, folder)

    def head(self):
        return self.fake.head()

    def record(self, step, data):
        return self.fake.record(step, data)

    def mark_moved(self, role, machine, ident):
        (self.fake.machine.root / "moved-note.json").write_text(json.dumps({"to": machine, "id": ident}))


class Landing(FakeDestination):
    """The machine that takes the main role, over its agent: its volumes folders (``FakeDestination``), its
    settings for real (``handover.SettingsLanding``); its start brings up its console's manager from the settings
    it took (a ``Door`` on the agents' keys there, and its announcements)."""

    def __init__(self, machine: Stand, home: Path, announce_to=(), fail: str = ""):
        super().__init__(machine, damage="life-home" if fail == "send" else "", fail_start=fail == "start")
        self.home, self.fail, self.announce_to = Path(home), fail, list(announce_to)
        self.settings = HO.SettingsLanding(self.home)
        self.door = self.announcer = None
        self.retiring = self.retired = False

    def step(self, step, data, body=b""):
        return self.ask(step, data, body)

    def ask(self, step, data, body=b""):
        self.asked.append(step)
        if self.fail == step and step != "verify":           # verify fails on what changed after it landed
            return {"ok": False, "why": f"{step} failed there (a stand-in's)"}
        if step.startswith("settings_"):
            name = step[len("settings_"):]
            return self.settings.receive(data, body) if name == "receive" else getattr(self.settings, name)(data)
        return getattr(self, f"do_{step}")(data, body)

    def do_check(self, data, body):
        answer = super().do_check(data, body)
        return dict(answer, address="127.0.0.1", variant="gpu", roles=["gpu"]) if answer.get("ok") else answer

    def do_prepare(self, data, body):
        return {"ok": True, "built": False}

    def do_land(self, data, body):
        if self.fail == "verify":
            answer = super().do_land(data, body)
            (self.staging / "record" / "head.json").write_text('{"seq": 999}')        # changed after it left
            return answer
        return super().do_land(data, body)

    def do_start(self, data, body):
        answer = super().do_start(data, body)
        if answer.get("ok") and data.get("main"):
            # ./hbp up there: the console's manager starts from the settings it took, its door and announcements.
            self.door = AG.Door(self.home, record=lambda step, data: "", log=lambda text: None)
            self.door.serve(port=0)
            self.announcer = R.Announcer(self.home, self.door.port, every=0.2, targets=self.announce_to,
                                         device_targets=[("127.0.0.1", _free_udp())]).start()
        return answer

    def do_discard(self, data, body):
        answer = super().do_discard(data, body)
        if data.get("main") and data.get("staging_only"):
            self.settings.settle(data)
            self.retiring = True
        elif data.get("main"):
            self.settings.put_back(data)
            if self.door is not None:
                self.door.stopping.set()
                self.announcer.stop()
                self.door = None
        return answer

    def retire(self):
        self.retired = True


def _agent(home: Path, name: str, roles, landing=None, listen_port=None, log=None, backoff=(2.0, 60.0)):
    """A stand-in machine's agent (its ./hbp up counted), listening for announcements on its own port; its
    settings as they were (the counting stand-in writes its own)."""
    kept = (home / "hbp.json").read_text() if (home / "hbp.json").exists() else None
    here = CountingHere(home, roles)
    if kept is not None:
        (home / "hbp.json").write_text(kept)
    machines, _ = _machines()
    machine = dict(machines.get(name) or machines["laptop"], name=name)
    listen = (lambda hearing: R.Listener(hearing, port=listen_port)) if listen_port else None
    agent = AG.Agent(home, here, lambda: machine, lambda: {"cpu": 0.1}, landing=landing, listen=listen,
                     log=log if log is not None else (lambda text: None), backoff=backoff)
    return agent, here


def _start(agent):
    thread = threading.Thread(target=agent.run, daemon=True)
    thread.start()
    return thread


def _joined(home: Path, code: str, roles, **gpu) -> None:
    """A machine of the house: its settings with its GPU hosts' device code (the old main machine's address)."""
    (home).mkdir(parents=True, exist_ok=True)
    cfg = {"roles": list(roles), "gpu": {"features_join": code, "teacher_join": code, **gpu}, "owner": {"uid": 1000}}
    (home / "hbp.json").write_text(json.dumps(cfg))
    hbp.save_machines(home, {"this": {"roles": ["encoders"], "spark": "127.0.0.1:47475"}})


# ------------------------------------------------------------------ one handover, end to end
@PSK
def test_the_main_role_goes_to_another_machine_and_every_machine_finds_it_by_itself(tmp_path, monkeypatch):
    """xeon (the main machine, everything on one machine) hands the main role to gamer, over gamer's own agent
    link: the life with everything it keeps, the console token and every machine's key. pc's agent is connected
    and is told; laptop is off and, started later, finds gamer by its announcement, with the key it already had.
    xeon becomes an ordinary machine whose agent finds gamer the same way. Nothing is paired again."""
    _loopback_is_home(monkeypatch)
    monkeypatch.setattr(hbp, "home_address", lambda cfg, docker=None: ("127.0.0.1", "a test"))
    monkeypatch.setattr(hbp, "machine_resources", lambda: {"host": "xeon", "cores": 12, "memory_gib": 128.0,
                                                           "gpus": [{"name": "GTX 1080", "memory_gib": 8.0,
                                                                     "capability": "6.1"}]})
    machines, plan = _machines()
    registry = Registry(tmp_path / "devices.json")
    xeon_home, gamer_home, pc_home, laptop_home = (tmp_path / n / "hbp" for n in ("xeon", "gamer", "pc", "laptop"))
    _old_main(xeon_home, plan)
    xeon_before = _tree(xeon_home)
    door = AG.Door(xeon_home, record=lambda step, data: "", log=lambda text: None)
    door.serve(port=0)
    codes = {name: _code(registry, name, "127.0.0.1:47475") for name in ("gamer", "pc", "laptop")}
    for name, home in (("gamer", gamer_home), ("pc", pc_home), ("laptop", laptop_home)):
        _joined(home, codes[name], ["gpu"])
        AG.join(home, AG.pair(xeon_home, name, "127.0.0.1", door.port))
    ports = {"laptop": _free_udp(), "xeon": _free_udp()}
    a, b = Stand(tmp_path / "xeon"), Stand(tmp_path / "gamer")
    _life(a.volumes)
    volumes_before = {v: MV.files_of(a.volumes / v) for v in MV.VOLUMES["brain"]}
    landing = Landing(b, gamer_home, announce_to=[("127.0.0.1", p) for p in ports.values()])
    gamer, _ = _agent(gamer_home, "gamer", ["gpu"], landing=landing)
    pc, pc_here = _agent(pc_home, "pc", ["gpu"])
    threads = [_start(gamer), _start(pc)]
    agents = [gamer, pc]
    try:
        assert _wait(lambda: {"gamer", "pc"} <= set(door.connections))
        source = StandMain(xeon_home, a, door)
        target = next(m for m in _machines()[0].values() if m["name"] == "gamer")
        planned, notes = HO.plan_for(plan, target, 0, "", "xeon")
        handover = HO.Handover("h1", "gamer", 0, plan=planned, notes=notes)
        lines = []
        source.agents_port = 0                                              # told below, once gamer's door runs

        real_tell = source.tell

        def tell(h):
            source.agents_port = landing.door.port
            return real_tell(h)

        source.tell = tell
        gamer_before = _tree(gamer_home)
        HO.run(handover, source, M.AgentDestination(door, "gamer"), tmp_path / "pack", say=lines.append,
               sleep=lambda s: None)
        assert handover.state == "done", lines
        assert "NOT done" not in lines[-1], lines[-1]
        assert [s["step"] for s in handover.steps] == list(HO.STEPS)
        assert handover.told == {"pc": "told"}
        # The life is on gamer, whole: its chain continues there; xeon's volumes untouched, its life stopped.
        ok, said = chain_continues(b.volumes / "record", handover.head)
        assert ok, said
        assert record_head(b.volumes / "record")["seq"] > handover.head["seq"]
        assert {v: MV.files_of(a.volumes / v) for v in MV.VOLUMES["brain"]} == volumes_before
        assert a.running["brain"] is False and b.running["brain"] is True
        assert [d["step"] for _, d in source.rows] == ["begins", "done"]
        # gamer holds the main role: the same console token, every machine's key, the plan, the machines' list.
        assert (gamer_home / "console-token").read_text() == "c" * 32 + "\n"
        assert stat.S_IMODE((gamer_home / "console-token").stat().st_mode) == 0o600
        assert (gamer_home / "welfare.toml").read_text() == "# the welfare rules\n"
        for name in ("pc", "laptop"):
            assert (gamer_home / "agents" / f"{name}.key").read_bytes() == (xeon_home / "handover" / "h1" / "before" /
                                                                            "agents" / f"{name}.key").read_bytes()
        assert (gamer_home / "agents" / "xeon.key").read_bytes() == (xeon_home / "agent" / "key").read_bytes()
        assert not (gamer_home / "a-link").exists() and not (gamer_home / "move" / "moved.json").exists()
        cfg = json.loads((gamer_home / "hbp.json").read_text())
        assert cfg["roles"] == ["gpu", "spark"] and cfg["spark"]["address"] == "127.0.0.1"
        assert cfg["spark"]["world"] == "127.0.0.1" and cfg["spark"]["gateway"] == "127.0.0.1"   # they stay on xeon
        assert cfg["owner"]["name"] == "Kari" and cfg["backup"]["to"] == "me@nas.lan:/volume1/hbp"
        assert (gamer_home / "gateway.key").exists()
        listed = json.loads((gamer_home / "machines.json").read_text())
        assert set(listed) == {"this", "pc", "laptop", "xeon"} and listed["xeon"]["was_main"]
        assert P.load(gamer_home)["brain"]["machine"] == "gamer"
        assert R.main_of(gamer_home)["here"] is True and R.main_of(gamer_home)["from"] == "xeon"
        assert not (gamer_home / "agent" / "agent.json").exists()               # its agent retired: the manager runs
        assert _wait(lambda: gamer.stopping.is_set()) and landing.retired
        # xeon is an ordinary machine of the house now: no main role, its agent paired with gamer.
        cfg = json.loads((xeon_home / "hbp.json").read_text())
        assert "spark" not in cfg["roles"] and set(cfg["roles"]) == {"world", "gpu", "gateway"}
        assert cfg["gateway"]["from"] == ["127.0.0.1"] and (xeon_home / "gateway.key").read_text() == \
            (gamer_home / "gateway.key").read_text()
        assert not (xeon_home / "console-token").exists() and not (xeon_home / "agents").exists()
        assert (xeon_home / "handover" / "h1" / "before" / "console-token").exists()    # set aside, never deleted
        assert R.main_of(xeon_home)["here"] is False and R.main_of(xeon_home)["name"] == "gamer"
        assert json.loads((xeon_home / "agent" / "agent.json").read_text())["address"] == "127.0.0.1"
        # pc was told over its link: it is on gamer's door now, its hosts' device code naming gamer.
        assert _wait(lambda: "pc" in landing.door.connections)
        assert json.loads((pc_home / "agent" / "agent.json").read_text())["port"] == landing.door.port
        code = JoinCode.decode(json.loads((pc_home / "hbp.json").read_text())["gpu"]["teacher_join"])
        assert code.address == "127.0.0.1:47475" and code.secret == JoinCode.decode(codes["pc"]).secret
        assert pc_here.ups >= 1
        # The old main machine's manager steps down; laptop, off all along, starts now: it finds gamer by itself.
        door.stopping.set()
        assert _wait(lambda: _refused(door.port))
        laptop, laptop_here = _agent(laptop_home, "laptop", ["gpu"], listen_port=ports["laptop"])
        xeon_agent, _ = _agent(xeon_home, "xeon", ["world", "gpu", "gateway"], listen_port=ports["xeon"])
        agents += [laptop, xeon_agent]
        threads += [_start(laptop), _start(xeon_agent)]
        assert _wait(lambda: {"laptop", "xeon"} <= set(landing.door.connections), 30)
        said = json.loads((laptop_home / "agent" / "agent.json").read_text())
        assert said["port"] == landing.door.port and said["followed"]["from"] == "127.0.0.1"
        code = JoinCode.decode(json.loads((laptop_home / "hbp.json").read_text())["gpu"]["features_join"])
        assert code.device_id == JoinCode.decode(codes["laptop"]).device_id and code.address == "127.0.0.1:47475"
        assert laptop_here.ups >= 1
        assert json.loads((gamer_home / "agents" / "laptop.json").read_text())["followed"]["to"] == "127.0.0.1"
        # Nothing of gamer's own was lost: what it had is set aside, its own files where they were.
        kept = _tree(gamer_home / "handover" / "h1" / "files")
        assert kept["hbp.json"] == gamer_before["hbp.json"]
        assert set(xeon_before) - {"console-token", "machines.json"} - {k for k in xeon_before if k.startswith("agents/")} \
            <= set(_tree(xeon_home)) | {"a-link"}
    finally:
        for agent in agents:
            agent.stopping.set()
        door.stopping.set()
        if landing.door is not None:
            landing.door.stopping.set()
            landing.announcer.stop()


# ------------------------------------------------------------------ any failure before the life runs there
def _pair_of_mains(tmp_path, monkeypatch, fail=""):
    _loopback_is_home(monkeypatch)
    monkeypatch.setattr(hbp, "home_address", lambda cfg, docker=None: ("192.168.1.10", "a test"))
    monkeypatch.setattr(hbp, "machine_resources", lambda: {"host": "xeon", "cores": 12, "memory_gib": 128.0, "gpus": []})
    _, plan = _machines()
    xeon_home, gamer_home = tmp_path / "xeon" / "hbp", tmp_path / "gamer" / "hbp"
    _old_main(xeon_home, plan)
    registry = Registry(tmp_path / "devices.json")
    _joined(gamer_home, _code(registry, "gamer", "192.168.1.10:47475"), ["gpu"])
    AG.join(gamer_home, AG.pair(xeon_home, "gamer", "192.168.1.10"))
    a, b = Stand(tmp_path / "xeon"), Stand(tmp_path / "gamer")
    _life(a.volumes)

    class Door:                                     # gamer's agent connected, and able to take the main role
        connections = {"gamer": object()}
        hellos = {"gamer": {"can": list(AG.CAN)}}

        def tell(self, name, main):
            return {"ok": True}

    source = StandMain(xeon_home, a, Door(), night=fail == "night")
    source.fail = fail
    landing = Landing(b, gamer_home, fail=fail)
    target = _machines()[0]["gamer"]
    planned, notes = HO.plan_for(plan, target, 0, "", "xeon")
    return source, landing, HO.Handover("h2", "gamer", 0, plan=planned), (xeon_home, gamer_home, a, b)


#: Each step a handover can fail at, the step it reached before, and what its failure says.
FAILURES = {"night": ("", "inside its night"), "check": ("", "check failed there"),
            "prepare": ("", "prepare failed there"), "pack": ("pause", "disk here is full"),
            "send": ("pack", "another digest"), "land": ("send", "land failed there"),
            "verify": ("land", "arrived different"), "settings_verify": ("land", "settings_verify failed there"),
            "swap": ("verify", "swap failed there"), "settings_take": ("verify", "settings_take failed there"),
            "start": ("swap", "start failed there"), "running": ("swap", "did not run there")}


@pytest.mark.parametrize("fail", list(FAILURES))
def test_any_failure_before_the_life_runs_there_leaves_everything_as_it_was(tmp_path, monkeypatch, fail):
    source, landing, handover, (xeon_home, gamer_home, a, b) = _pair_of_mains(tmp_path, monkeypatch, fail)
    xeon_before, gamer_before = _tree(xeon_home), _tree(gamer_home)
    volumes_before = {v: MV.files_of(a.volumes / v) for v in MV.VOLUMES["brain"]}
    HO.run(handover, source, landing, tmp_path / "pack", say=lambda text: None, wait=0.0, sleep=lambda s: None)
    assert handover.state == "failed" and handover.steps[-1]["step"] == "failed", handover.steps
    reached, words = FAILURES[fail]
    assert words in handover.steps[-1]["words"], handover.steps[-1]
    assert [s["step"] for s in handover.steps if s["ok"]][-1:] == ([reached] if reached else []), handover.steps
    assert a.running["brain"] is True                                        # it runs here again, as it was
    assert {v: MV.files_of(a.volumes / v) for v in MV.VOLUMES["brain"]} == volumes_before
    assert _tree(xeon_home) == xeon_before                                  # this machine's settings untouched
    assert {k: v for k, v in _tree(gamer_home).items() if not k.startswith("handover/")} == gamer_before
    assert (gamer_home / "agent" / "agent.json").exists() and not (gamer_home / "main.json").exists()
    assert not (tmp_path / "pack").exists() and not (gamer_home / "handover" / "incoming").exists()
    assert not landing.retiring and source.rows[-1][1]["step"] == "failed"
    if fail in ("night", "check", "prepare"):
        assert "receive" not in landing.asked and len(source.rows) == 1     # nothing stopped, nothing sent


def test_once_the_life_runs_there_a_step_down_that_fails_is_said_and_nothing_is_taken_back(tmp_path, monkeypatch):
    source, landing, handover, (xeon_home, gamer_home, a, b) = _pair_of_mains(tmp_path, monkeypatch)

    def broken(h):
        raise OSError("the disk here went read-only (a stand-in's)")

    source.step_down = broken
    HO.run(handover, source, landing, tmp_path / "pack", say=lambda text: None, sleep=lambda s: None)
    assert handover.state == "done" and b.running["brain"] and not a.running["brain"], handover.steps
    assert "./hbp main --step-down" in handover.steps[-1]["words"]
    assert VO.moved_away(xeon_home)["brain"]["to"] == "gamer"              # never started here again
    assert R.main_of(xeon_home)["name"] == "gamer"


# ------------------------------------------------------------------ the settings: packed, checked, taken, put back
def test_the_settings_go_whole_and_checked_never_a_link_nor_what_each_machine_keeps(tmp_path):
    _, plan = _machines()
    home = tmp_path / "hbp"
    _old_main(home, plan)
    sections = {"v": 1, "spark": {"address": "192.168.1.20"}, "machines": {}, "plan": plan, "name": "gamer",
                "address": "192.168.1.20", "from": "xeon", "from_address": "192.168.1.10"}
    manifest = HO.pack_settings(home, tmp_path / "out" / "settings.tar", {HO.HANDOVER: json.dumps(sections).encode()})
    assert stat.S_IMODE((tmp_path / "out" / "settings.tar").stat().st_mode) == 0o600
    files = set(manifest["files"])
    assert {"console-token", "page-token", "backup/key", "console/actions.jsonl", "welfare.toml", HO.HANDOVER} <= files
    assert not files & {"hbp.json", "machines.json", "placement.json", "a-link", "move/moved.json", "compose.env"}
    assert manifest["modes"]["welfare.toml"] == 0o644 and manifest["modes"]["console-token"] == 0o600
    got, problems = HO.read_settings(tmp_path / "out" / "settings.tar", manifest)
    assert problems == [] and got["console-token"][0] == b"c" * 32 + b"\n"
    # A tar that changed on the way, or that names a path outside, a link or a file that stays: refused.
    for bad in ("../../.ssh/authorized_keys", "/etc/cron.d/x", "hbp.json", "agent/key"):
        tar_path = tmp_path / f"bad-{len(bad)}.tar"
        with tarfile.open(tar_path, "w") as tar:
            info = tarfile.TarInfo(bad)
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
        manifest_bad = {"files": {bad: hashlib.sha256(b"x").hexdigest()}, "tar": MV.digest(tar_path)}
        assert any("not a settings file" in p for p in HO.read_settings(tar_path, manifest_bad)[1]), bad
    with tarfile.open(tmp_path / "link.tar", "w") as tar:
        info = tarfile.TarInfo("agents/x.key")
        info.type, info.linkname = tarfile.SYMTYPE, "/etc/shadow"
        tar.addfile(info)
    assert HO.read_settings(tmp_path / "link.tar", {"files": {}, "tar": MV.digest(tmp_path / "link.tar")})[1]
    tampered = dict(manifest, tar="0" * 64)
    assert "another digest" in HO.read_settings(tmp_path / "out" / "settings.tar", tampered)[1][0]
    with pytest.raises(HO.HandoverError):
        HO.pack_settings(home, tmp_path / "x.tar", {"../escape": b"x"})


def test_a_machine_takes_the_main_role_into_its_own_settings_and_can_put_them_back_exactly(tmp_path):
    _, plan = _machines()
    main, mine = tmp_path / "main", tmp_path / "gamer"
    _old_main(main, plan)
    registry = Registry(tmp_path / "devices.json")
    _joined(mine, _code(registry, "gamer", "192.168.1.10:47475"), ["gpu"])
    AG.join(mine, AG.pair(main, "gamer", "192.168.1.10"))
    (mine / "page-token").write_text("its own\n")                             # one it had: set aside, put back
    before = _tree(mine)
    sections = HO.main_sections(hbp.load(main), {"name": "gamer", "address": "192.168.1.20", "roles": ["gpu"]},
                                "xeon", "192.168.1.10", hbp.load_machines(main),
                                HO.old_entry(["gateway"], {"cores": 12}, "192.168.1.10"), P.assign(
                                    plan, "brain", _machines()[0]["gamer"], 0))
    manifest = HO.pack_settings(main, tmp_path / "s.tar", {HO.HANDOVER: json.dumps(sections).encode()})
    landing = HO.SettingsLanding(mine)
    data = manifest_data = {"manifest": manifest, "id": "h3"}
    with open(tmp_path / "s.tar", "rb") as handle:
        assert landing.receive({"offset": 0, "last": False}, handle.read())["ok"]
    assert landing.receive({"offset": (tmp_path / "s.tar").stat().st_size, "last": True}, b"")["tar"] == manifest["tar"]
    assert landing.verify(manifest_data)["ok"]
    assert landing.take(data)["ok"] and landing.take(data).get("again")        # asked again: taken once
    cfg = json.loads((mine / "hbp.json").read_text())
    assert cfg["roles"] == ["gpu", "spark"] and cfg["spark"]["address"] == "192.168.1.20"
    assert JoinCode.decode(cfg["gpu"]["features_join"]).address == "192.168.1.20:47475"   # its own hosts: here now
    assert (mine / "page-token").read_text() == "p" * 32 + "\n" and not (mine / "agent").exists()
    assert P.names_here("", mine) >= {"gamer"}                                  # the plan's name for it, kept
    assert landing.put_back(data)["ok"]
    assert {k: v for k, v in _tree(mine).items() if not k.startswith("handover/")} == before


def test_the_settings_of_each_side_follow_where_each_part_stays(tmp_path):
    """One machine for everything hands over: the world and the gateway stay with it, reached at its address; it
    keeps them, its gateway answering the new main machine alone; both machines' GPU hosts reach the life there."""
    # The registry in the test's own folder: it makes its folder private (0700), which must never be a system one.
    code = _code(Registry(tmp_path / "devices.json"), "gpu-pc", "10.231.1.10:47475")
    main = hbp.defaults()
    main.update(roles=["all", "anchors"])
    main["spark"].update(address="192.168.1.10", world="", gateway="")
    main["gpu"].update(features_join=code)
    sections = HO.main_sections(main, {"name": "gamer", "address": "192.168.1.20", "roles": ["gpu"]}, "xeon",
                                "192.168.1.10", {"gamer": {}, "laptop": {"roles": []}}, {"was_main": True}, {})
    assert sections["spark"]["world"] == "192.168.1.10" and sections["spark"]["gateway"] == "192.168.1.10"
    assert set(sections["machines"]) == {"laptop", "xeon"}
    stepped = HO.step_down(main, "192.168.1.20", gateway_paired=True)
    assert stepped["roles"] == ["world", "gpu", "gateway", "anchors"] and stepped["gateway"]["from"] == ["192.168.1.20"]
    assert JoinCode.decode(stepped["gpu"]["features_join"]).address == "192.168.1.20:47475"
    # The new machine that runs the gateway itself: beside the life now, no relay.
    sections = HO.main_sections(main, {"name": "gw", "address": "192.168.1.30", "roles": ["gpu", "gateway"]}, "xeon",
                                "192.168.1.10", {}, {}, {})
    assert sections["spark"]["gateway"] == ""
    taken = HO.take_main({"roles": ["gpu", "gateway"], "gateway": {"from": ["192.168.1.10"]}, "spark": {}}, sections)
    assert taken["roles"] == ["gpu", "gateway", "spark"] and taken["gateway"]["from"] == []


def test_the_plan_takes_the_advisor_along_and_a_cable_or_a_robot_keeps_the_main_role_here(tmp_path, monkeypatch):
    machines, plan = _machines()
    planned, notes = HO.plan_for(plan, machines["laptop"], None, "", "xeon")
    assert planned["brain"]["machine"] == "laptop" and P.entries(planned)["advisor"]["machine"] == "laptop"
    assert notes and "advisor" in notes[0]
    assert HO.image_needed(planned, "gpu") == "cpu"
    source, _, handover, (xeon_home, *_rest) = _pair_of_mains(tmp_path, monkeypatch)
    source.cfg["spark"]["core_shards"] = ["spark2"]
    assert any("cable" in p for p in source.problems(handover))
    source.cfg["spark"]["core_shards"] = []
    source.door.hellos["gamer"]["can"] = []
    assert any("older" in p for p in source.problems(handover))
    assert source.problems(HO.Handover("h", "xeon")) and "main machine already" in " ".join(source.problems(
        HO.Handover("h", "xeon")))


# ------------------------------------------------------------------ the announcements: believed only when they should be
def test_an_announcement_is_believed_only_under_this_machines_own_key_fresh_and_once(monkeypatch):
    key, other = os.urandom(32), os.urandom(32)
    hearing = R.Hearing("laptop", key)
    now = 1_800_000_000.0
    good = R.announcement(key, "laptop", 47477, now=now, nonce="a" * 16)
    assert hearing.check(good, "192.168.1.20", now=now) == ("192.168.1.20", 47477)
    assert hearing.check(good, "192.168.1.20", now=now) is None and hearing.rejected["replayed"] == 1
    assert hearing.check(R.announcement(other, "laptop", 47477, now=now), "192.168.1.20", now=now) is None
    assert hearing.rejected["unauthenticated"] == 1                          # another key: nothing redirected
    assert hearing.check(R.announcement(key, "pc", 47477, now=now), "192.168.1.20", now=now) is None
    assert hearing.rejected["not ours"] == 1                                 # signed for another machine
    assert hearing.check(R.announcement(key, "laptop", 47477, now=now - 120), "192.168.1.20", now=now) is None
    assert hearing.check(R.announcement(key, "laptop", 47477, now=now + 120), "192.168.1.20", now=now) is None
    assert hearing.rejected["stale"] == 2
    assert hearing.check(R.announcement(key, "laptop", 47477, now=now, host="100.64.3.4"), "x", now=now)[0] == \
        "100.64.3.4"                                                          # the shared space some homes use
    for where in ("8.8.8.8", "127.0.0.1", "169.254.1.1"):                   # never off the home network, nor loopback
        assert hearing.check(R.announcement(key, "laptop", 47477, now=now, host=where), "192.168.1.20", now=now) is None
    # A datagram changed on the way, or with a field more, or too long: dropped.
    forged = json.loads(R.announcement(key, "laptop", 47477, now=now))
    forged["port"] = 22
    assert hearing.check(json.dumps(forged).encode(), "192.168.1.20", now=now) is None
    forged = json.loads(R.announcement(key, "laptop", 47477, now=now))
    forged["extra"] = 1
    assert hearing.check(json.dumps(forged).encode(), "192.168.1.20", now=now) is None
    assert hearing.check(b"x" * 2000, "192.168.1.20", now=now) is None and hearing.rejected["malformed"] >= 2
    assert R.announcement_key(key) != key                                     # the link's key never signs one


def test_the_main_machine_announces_to_each_paired_machine_and_the_devices_hear_the_coordinators_beacon(tmp_path, monkeypatch):
    from brain.distributed.discovery import BeaconVerifier

    _loopback_is_home(monkeypatch)
    home = tmp_path / "hbp"
    keys = {name: os.urandom(32) for name in ("laptop", "pc")}
    for name, key in keys.items():
        AG._private(AG.key_path(home, name), key)
    (home / "agents" / "pc.json").write_text(json.dumps({"address": "192.168.1.31"}))
    beacon = os.urandom(32)
    (home / R.DEVICE_BEACON_KEY).write_text(beacon.hex() + "\n")
    listener = R.Listener(R.Hearing("laptop", keys["laptop"]), port=0, bind="127.0.0.1")
    devices = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    devices.bind(("127.0.0.1", 0))
    devices.settimeout(5)
    announcer = R.Announcer(home, 47477, every=0.1, targets=[("127.0.0.1", listener.port)],
                            device_targets=[devices.getsockname()])
    try:
        assert R.known_addresses(home, "pc") == ["192.168.1.31"] and R.known_addresses(home, "laptop") == []
        announcer.start()
        assert listener.wait(5) == ("127.0.0.1", 47477)
        packet, (sender, _) = devices.recvfrom(2048)
        assert BeaconVerifier(beacon).check(packet, sender) == ("127.0.0.1", R.DEVICE_PORT)
        assert listener.hearing.rejected["not ours"] >= 0                     # pc's own announcement says nothing here
    finally:
        announcer.stop()
        listener.close()
        devices.close()


@PSK
def test_a_main_frame_or_an_announcement_to_an_impostor_redirects_nothing(tmp_path, monkeypatch):
    """The main machine says (over the link) that it is now at an address where something holds another key: the
    handshake there fails, the agent keeps the address it had and goes back there. A main frame of another
    shape is refused as it comes."""
    from brain.distributed.transport import accept

    _loopback_is_home(monkeypatch)
    machines, plan = _machines()
    main, laptop_home = tmp_path / "main", tmp_path / "laptop"
    laptop_home.mkdir()
    P.save(main, plan, by="a test")
    door = AG.Door(main, record=lambda step, data: "", log=lambda text: None)
    door.serve(port=0)
    AG.join(laptop_home, AG.pair(main, "laptop", "127.0.0.1", door.port))
    impostor = socket.create_server(("127.0.0.1", 0))
    impostor.settimeout(0.5)
    stop = threading.Event()

    def pretend():                                   # a TLS-PSK server with another key for agent:laptop
        while not stop.is_set():
            try:
                raw, _ = impostor.accept()
            except (socket.timeout, OSError):
                continue
            try:
                accept(raw, lambda identity: b"\x01" * 32)
            except (OSError, ssl.SSLError, ValueError):
                pass

    threading.Thread(target=pretend, daemon=True).start()
    agent, here = _agent(laptop_home, "laptop", ["gpu"], listen_port=_free_udp(), backoff=(0.1, 0.5))
    before = json.loads((laptop_home / "agent" / "agent.json").read_text())
    _start(agent)
    try:
        assert _wait(lambda: "laptop" in door.connections)
        for bad in ({"name": "x", "address": "8.8.8.8", "port": 1}, {"name": "../x", "address": "127.0.0.1", "port": 1},
                    {"name": "x", "address": "127.0.0.1", "port": "22"}, {"name": "x", "address": "127.0.0.1", "port": 0}):
            assert door.tell("laptop", bad)["ok"] is False                   # refused as it comes; the link stays
        assert "a main frame holds" in AG.main_problem({"name": "x", "address": "127.0.0.1", "port": 1, "run": "sh"})
        assert AG.main_problem(["not", "an", "object"]) and AG.main_problem({"name": "x", "address": "127.0.0.1",
                                                                              "port": 1, "id": "y" * 81})
        said = door.tell("laptop", {"name": "evil", "address": "127.0.0.1", "port": impostor.getsockname()[1], "id": "x"})
        assert said["ok"] is True                                             # noted: tried, not yet believed
        assert _wait(lambda: "laptop" in door.connections and agent.pending is None, 30)
        assert json.loads((laptop_home / "agent" / "agent.json").read_text()) == before
        assert here.ups == 0 or "followed" not in json.loads((laptop_home / "agent" / "agent.json").read_text())
        log = [json.loads(line) for line in (laptop_home / "agent" / "applied.jsonl").read_text().splitlines()]
        assert [e["ok"] for e in log if e["step"] == "told"] == [False, False, False, False, True]
        assert not any(e["step"] == "followed" for e in log)
    finally:
        stop.set()
        agent.stopping.set()
        door.stopping.set()
        impostor.close()


def test_a_device_code_is_readdressed_and_nothing_else_of_it_changes(tmp_path):
    registry = Registry(tmp_path / "devices.json")
    code = _code(registry, "pc", "spark.lan:47475")
    moved = R.rejoin(code, "192.168.1.20:47475")
    old, new = JoinCode.decode(code), JoinCode.decode(moved)
    assert (new.device_id, new.secret, new.beacon_key) == (old.device_id, old.secret, old.beacon_key)
    assert new.address == "192.168.1.20:47475"
    with pytest.raises(ValueError):
        R.rejoin("brain1.not-a-code", "192.168.1.20:47475")
    cfg = {"roles": ["gpu", "gateway", "anchors"], "gpu": {"features_join": code}, "gateway": {"from": ["192.168.1.10"]},
           "anchors": {"from": "192.168.1.10"}}
    changed = R.follow_settings(cfg, "192.168.1.20", old="192.168.1.10")
    assert len(changed) == 3 and cfg["gateway"]["from"] == ["192.168.1.20"] and cfg["anchors"]["from"] == "192.168.1.20"
    cfg["anchors"]["from"] = "192.168.1.0/24"                                 # the owner's own rule: left as it is
    R.follow_settings(cfg, "192.168.1.30", old="192.168.1.20")
    assert cfg["anchors"]["from"] == "192.168.1.0/24"


# ------------------------------------------------------------------ a part on a machine not set up for it
class SetUpHere(CountingHere):
    """A machine joined for no GPU host: ./hbp setup gpu counted (it adds the role, as the real one does)."""

    def __init__(self, home, roles, setup_ok=True):
        super().__init__(home, roles)
        self.setups, self.setup_ok = [], setup_ok

    def setup_gpu(self, hosts):
        self.setups.append(list(hosts))
        if self.setup_ok:
            self._roles.append("gpu")
            return 0, ["set up"]
        return 1, ["this card cannot"]

    def joins(self):
        return AG.Here.joins(self)


def test_a_part_goes_to_a_machine_whose_card_can_run_it_though_it_was_not_set_up_for_it(tmp_path):
    machines, plan = _machines()
    registry = Registry(tmp_path / "devices.json")
    code = _code(registry, "laptop", "192.168.1.10:47475")
    (tmp_path / "laptop").mkdir()
    here = SetUpHere(tmp_path / "laptop", ["world"])
    (here.home / "hbp.json").write_text(json.dumps({"roles": ["world"]}))
    moved = P.assign(plan, "senses", machines["laptop"], 0)
    out = AG.apply(P.assignment(moved, "laptop"), moved, machines["laptop"], here, join=code)
    assert out["ok"] and here.setups == [["features"]] and here.order == ["fetch", "up"], out
    assert out["changed"][:2] == ["set up for features (./hbp setup gpu)", "its device code for features (from the main machine)"]
    gpu = json.loads((here.home / "hbp.json").read_text())["gpu"]
    assert gpu["features_join"] == code and "teacher_join" not in gpu
    assert code not in (here.home / "agent" / "applied.jsonl").read_text()           # never logged
    # Without a code sent or kept: it applies, and says the host waits for it.
    (tmp_path / "pc").mkdir()
    bare = SetUpHere(tmp_path / "pc", ["gpu"])
    out = AG.apply(P.assignment(moved, "laptop"), moved, machines["laptop"], bare)
    assert out["ok"] and "no device code" in out["waiting"][0]
    # What the card cannot run is still refused, with why, and nothing is set up for it.
    (tmp_path / "xeon").mkdir()
    old_card = SetUpHere(tmp_path / "xeon", [])
    teacher = P.assign(plan, "teacher", machines["laptop"], 0)
    refused = {"machine": "xeon", "roles": {"teacher": {"card": "0"}}, "shard": False}
    out = AG.apply(refused, teacher, machines["xeon"], old_card, join=code)
    assert not out["ok"] and "Turing" in out["problems"][0] and old_card.setups == []
    # A setup that fails: refused whole, nothing started.
    (tmp_path / "other").mkdir()
    failing = SetUpHere(tmp_path / "other", [], setup_ok=False)
    out = AG.apply(P.assignment(moved, "laptop"), moved, machines["laptop"], failing, join=code)
    assert not out["ok"] and failing.ups == 0 and "could not be set up" in out["problems"][0]


def test_the_main_machine_sends_a_device_code_only_where_a_part_needs_one_the_machine_lacks(tmp_path):
    machines, plan = _machines()
    asked = []
    door = AG.Door(tmp_path, record=lambda s, d: "", log=lambda t: None, codes=lambda name: asked.append(name) or "brain1.x")
    P.save(tmp_path, P.assign(plan, "senses", machines["laptop"], 0), by="a test")
    door.hellos["laptop"] = {"joins": []}
    assert door.assignment_for("laptop")["join"] == "brain1.x" and asked == ["laptop"]
    door.hellos["laptop"] = {"joins": ["features"]}
    assert "join" not in door.assignment_for("laptop") and asked == ["laptop"]
    door.hellos["xeon"] = {"joins": []}
    assert "join" not in door.assignment_for("xeon")                         # nothing there that needs one
    door.hellos["laptop"] = {}                                                # an older agent says nothing: none sent
    assert "join" not in door.assignment_for("laptop")


# ------------------------------------------------------------------ the page: the main role, a machine removed, restores
def _manager(tmp_path, backend=None):
    from brain.console.demo import DemoBackend

    backend = backend or DemoBackend("owner", pace=0.0)
    return M.Manager(backend, "t" * 32, A.Log(tmp_path / "console")), backend


def test_the_page_proposes_the_main_role_with_what_moves_what_stays_and_who_follows(tmp_path):
    manager, backend = _manager(tmp_path)
    proposal = manager.propose({"action": "main", "args": {"machine": "gamer", "card": 0}})
    assert proposal["command"] == "./hbp main gamer:0 --yes" and proposal["typed"] == "gamer"
    main = proposal["preview"]["main"]
    assert main["from"] == "xeon" and main["follow"] == ["laptop"] and "the world (Godot)" in main["stays"]
    assert "advisor" not in " ".join(main["stays"]) and "advisor" in main["notes"][0]
    assert proposal["preview"]["to"] == {"machine": "gamer", "card": 0, "mode": "offload"}
    for refused, why in (({"machine": "xeon"}, "already"), ({"machine": "laptop", "card": 0}, "needs"),
                         ({"machine": "nope"}, "no machine"), ({"machine": "gamer;reboot"}, "name")):
        with pytest.raises(A.Refused, match=why):
            manager.propose({"action": "main", "args": refused})
    backend.data["status"]["reports"][1]["connected"] = False
    with pytest.raises(A.Refused, match="not connected"):
        manager.propose({"action": "main", "args": {"machine": "gamer", "card": 0}})


def test_after_the_handover_the_page_shows_each_machine_as_it_finds_the_main_one(tmp_path):
    manager, backend = _manager(tmp_path)
    proposal = manager.propose({"action": "main", "args": {"machine": "gamer", "card": 0}})
    with pytest.raises(A.Refused, match="type 'gamer'"):
        manager.confirm({"id": proposal["id"], "typed": "xeon"})
    proposal = manager.propose({"action": "main", "args": {"machine": "gamer", "card": 0}})
    manager.confirm({"id": proposal["id"], "typed": "gamer"})
    assert _wait(lambda: manager.job.ended is not None)
    assert any("console is http://gamer:8070/" in line for line in manager.job.lines)
    view = manager.machines()
    assert next(m for m in view["machines"] if m["here"])["name"] == "gamer"
    assert view["main"]["from"] == "xeon" and view["main"]["waiting"] == ["xeon", "laptop"]
    backend.returning = {name: time.time() - 1 for name in backend.returning}
    view = manager.machines()
    assert view["main"]["waiting"] == [] and all(r["followed"] for r in view["main"]["machines"])
    assert manager.info()["main"]["here"] is True


def test_a_console_whose_machine_handed_the_main_role_over_takes_no_action_and_says_where_it_is(tmp_path):
    manager, backend = _manager(tmp_path)
    backend.main = {"here": False, "name": "gamer", "address": "192.168.1.20", "since": "2026-12-28T10:00:00"}
    assert manager.info()["main"]["console"] == "https://192.168.1.20:8070/"
    with pytest.raises(A.Refused, match="no longer the main one.*192.168.1.20:8070"):
        manager.propose({"action": "grow", "args": {}})


def test_removing_a_machine_is_refused_while_it_holds_the_life_or_the_world_and_says_what_moves(tmp_path):
    manager, backend = _manager(tmp_path)
    with pytest.raises(A.Refused, match="main machine"):
        manager.propose({"action": "remove_machine", "args": {"name": "xeon"}})
    world = P.assign(backend.data["status"]["plan"], "world", backend.data["fit"]["machines"][1], 0)
    backend.data["status"]["plan"] = world
    with pytest.raises(A.Refused, match="holds the world.*move it"):
        manager.propose({"action": "remove_machine", "args": {"name": "laptop"}})
    backend.data["status"]["plan"] = P.assign(world, "world", backend.data["fit"]["machines"][0], 1)
    proposal = manager.propose({"action": "remove_machine", "args": {"name": "laptop", "parts": "none"}})
    assert proposal["typed"] == "laptop" and proposal["command"] == "./hbp remove laptop --parts none --yes"
    assert proposal["preview"]["remove"]["parts"] == ["the senses' frozen encoders"]
    manager.confirm({"id": proposal["id"], "typed": "laptop"})
    assert _wait(lambda: manager.job.ended is not None)
    assert "laptop" not in {m["name"] for m in manager.machines()["machines"]}


def test_a_restore_from_the_page_says_what_it_keeps_aside_and_over_a_life_asks_for_the_stronger_word(tmp_path):
    manager, backend = _manager(tmp_path)
    plain = manager.propose({"action": "restore", "args": {"backup": "hbp-2026-12-20"}})
    assert plain["typed"] == "hbp-2026-12-20" and plain["command"] == "./hbp restore --backup hbp-2026-12-20"
    assert "kept aside, not lost" in plain["words"] and "is lost" not in plain["words"].replace("not lost", "")
    over = manager.propose({"action": "restore", "args": {"night": "2026-12-24", "replace": True}})
    assert over["typed"] == "replace the life" and over["command"] == "./hbp restore --night 2026-12-24 --force"
    for bad in ({}, {"backup": "hbp-2026-12-20", "night": "2026-12-24"}, {"backup": "../../etc"}, {"night": "yesterday"}):
        with pytest.raises(A.Refused):
            manager.propose({"action": "restore", "args": bad})
    with pytest.raises(A.Refused, match="type 'replace the life'"):
        manager.confirm({"id": over["id"], "typed": "2026-12-24"})
    over = manager.propose({"action": "restore", "args": {"night": "2026-12-24", "replace": True}})
    manager.confirm({"id": over["id"], "typed": "replace the life"})
    assert _wait(lambda: manager.job.ended is not None)
    data = manager.data()
    assert data["backup"]["restored"]["from"] == "the night of 2026-12-24"
    started = manager.propose({"action": "start", "args": {}})
    manager.confirm({"id": started["id"]})
    assert _wait(lambda: manager.job.ended is not None) and manager.data()["backup"]["restored"] is None
    listed = manager.get("/api/backups", {})
    assert listed["folder"]["keys"] is True and listed["nightly"]["keys"] is False
    assert [b["name"] for b in listed["folder"]["backups"]][-1] == "hbp-2026-12-20"


def test_where_backups_go_is_changed_from_the_page_and_nothing_else_reaches_the_command(tmp_path):
    assert A.command("backup_nightly", {"to": "me@nas.lan:/volume1/hbp"})[2] == \
        ["backup", "--schedule", "nightly", "--to", "me@nas.lan:/volume1/hbp", "--yes"]
    assert A.command("backup_nightly", {"off": True})[2] == ["backup", "--off"]
    assert A.command("backup_folder", {"folder": "/mnt/usb/hbp"})[2] == ["backup", "--set-folder", "/mnt/usb/hbp"]
    assert A.command("backup_folder_now", {})[2] == ["backup", "--folder"]
    for name, bad in (("backup_nightly", {"to": "-oProxyCommand=x:/a"}), ("backup_nightly", {"to": "me@nas:/a/../b"}),
                      ("backup_nightly", {}), ("backup_nightly", {"to": "me@nas:/a", "off": True}),
                      ("backup_folder", {"folder": "relative/path"}), ("backup_folder", {"folder": "/a/../etc"}),
                      ("backup_folder", {"folder": "/a b"}), ("backup_folder_now", {"dir": "/tmp"})):
        with pytest.raises(A.Refused):
            A.command(name, bad)


# ------------------------------------------------------------------ ./hbp: backups, restores, removal, the handover
def _spark(tmp_path, monkeypatch, role="all"):
    _run(tmp_path, monkeypatch, "setup", role, "--yes", "--owner-name", "Kari", "--no-build", "--cpu",
         "--owner-uid", "1000:1000", *(["--world", "w"] if role == "spark" else []))
    return tmp_path / "hbp"


def test_a_full_backup_brings_every_machines_key_back_on_a_new_machine(tmp_path, monkeypatch, capsys):
    """Gap: a restore on a new machine took only the settings folder's top files. Now the agents' keys, the
    backup's key, the console's log and the trip's folder come back too; never a link, a path outside, or what
    each machine writes for itself."""
    home = _spark(tmp_path, monkeypatch)
    for name, data in (("agents/laptop.key", "k" * 32), ("backup/key", "-----BEGIN-----"), ("console-token", "c" * 32),
                       ("console/actions.jsonl", "{}\n"), ("trip/trip.json", "{}"), ("move/moved.json", "{}"),
                       ("agent/agent.json", "{}")):
        (home / name).parent.mkdir(parents=True, exist_ok=True)
        (home / name).write_text(data)
        os.chmod(home / name, 0o600)
    monkeypatch.setattr(hbp, "in_night", lambda cfg, now: False)
    _run(tmp_path, monkeypatch, "backup", "--set-folder", str(tmp_path / "usb"))
    _, ran = _run(tmp_path, monkeypatch, "backup", "--folder")
    words = [" ".join(c) for c in ran]
    stop = next(i for i, w in enumerate(words) if w.endswith(" stop"))
    assert words[stop + 1].endswith(" start door")                          # the console follows it meanwhile
    made = next((tmp_path / "usb").iterdir())
    (made / "record.tar").write_bytes(b"")
    with tarfile.open(made / "settings.tar", "a") as tar:                    # a hostile archive's extra members
        for bad, kind in (("hbp/../../escaped", tarfile.REGTYPE), ("/abs", tarfile.REGTYPE),
                          ("hbp/agents/evil.key", tarfile.SYMTYPE)):
            info = tarfile.TarInfo(bad)
            info.type = kind
            if kind == tarfile.SYMTYPE:
                info.linkname = "/etc/shadow"
                tar.addfile(info)
            else:
                info.size = 1
                tar.addfile(info, io.BytesIO(b"x"))
    shutil.rmtree(home)
    capsys.readouterr()
    monkeypatch.setattr(hbp, "restored_here", lambda cfg, home: ["(this machine's address kept)"])
    _run(tmp_path, monkeypatch, "restore", str(made))
    out = capsys.readouterr().out
    assert "every machine's key with them" in out and "none is paired again" in out
    assert (home / "agents" / "laptop.key").read_text() == "k" * 32
    assert stat.S_IMODE((home / "agents" / "laptop.key").stat().st_mode) == 0o600
    assert stat.S_IMODE((home / "agents").stat().st_mode) == 0o700
    assert (home / "backup" / "key").exists() and (home / "console" / "actions.jsonl").exists()
    assert (home / "trip" / "trip.json").exists() and (home / "console-token").read_text() == "c" * 32
    assert not (home / "move" / "moved.json").exists() and not (home / "agent").exists()
    assert not (tmp_path / "escaped").exists() and not (home / "agents" / "evil.key").exists()
    assert json.loads((home / hbp.RESTORED).read_text())["from"] == made.name


def test_backups_are_listed_and_restored_by_name_and_a_restore_keeps_the_door(tmp_path, monkeypatch):
    home = _spark(tmp_path, monkeypatch)
    with pytest.raises(SystemExit, match="absolute folder"):
        _run(tmp_path, monkeypatch, "backup", "--set-folder", "relative")
    _run(tmp_path, monkeypatch, "backup", "--set-folder", str(tmp_path / "usb"))
    monkeypatch.setattr(hbp, "in_night", lambda cfg, now: True)
    with pytest.raises(SystemExit, match="inside the life's night"):
        _run(tmp_path, monkeypatch, "backup", "--folder")
    for name in ("hbp-2026-12-20", "hbp-2026-12-27", "not-a-backup"):
        (tmp_path / "usb" / name).mkdir(parents=True)
        (tmp_path / "usb" / name / "life-home.tar").write_bytes(b"x" * 10)
    (tmp_path / "usb" / "hbp-2026-12-27" / "settings.tar").write_bytes(b"")
    listed = hbp.backup_list(hbp.load(home), home)
    assert [b["name"] for b in listed["folder"]["backups"]] == ["hbp-2026-12-20", "hbp-2026-12-27"]
    assert listed["folder"]["backups"][1]["settings"] and not listed["folder"]["backups"][0]["settings"]
    with pytest.raises(SystemExit, match="a full backup's name"):
        _run(tmp_path, monkeypatch, "restore", "--backup", "../../etc")
    monkeypatch.setattr(hbp, "missing_images", lambda cfg, d: [])
    code, ran = _run(tmp_path, monkeypatch, "restore", "--backup", "hbp-2026-12-27")
    words = [" ".join(c) for c in ran]
    stop = next(i for i, w in enumerate(words) if w.endswith(" stop"))
    assert words[stop + 1].endswith(" start door")                          # the page's way in stays open
    assert any(str(tmp_path / "usb" / "hbp-2026-12-27") in w for w in words)
    assert json.loads((home / hbp.RESTORED).read_text())["from"] == "hbp-2026-12-27"


def test_removing_a_machine_places_its_parts_again_and_revokes_its_keys(tmp_path, monkeypatch, capsys):
    home = _spark(tmp_path, monkeypatch)
    machines, plan = _machines()
    here = hbp.fit_here(hbp.fit_module()).name
    plan = json.loads(json.dumps(plan).replace('"xeon"', json.dumps(here)))
    P.save(home, P.assign(plan, "senses", machines["laptop"], 0), by="a test")
    hbp.save_machines(home, {"laptop": {"roles": ["encoders"], "card": "12gb"}})
    AG.pair(home, "laptop", "192.168.1.10")
    (home / "agents" / "laptop.json").write_text("{}")
    with pytest.raises(SystemExit, match="is the main machine"):
        _run(tmp_path, monkeypatch, "remove", here, "--yes")
    with pytest.raises(SystemExit, match="No machine called nope"):
        _run(tmp_path, monkeypatch, "remove", "nope", "--yes")
    P.save(home, P.assign(P.load(home), "world", machines["laptop"], 0), by="a test")
    with pytest.raises(SystemExit, match="holds the world"):
        _run(tmp_path, monkeypatch, "remove", "laptop", "--yes")
    P.save(home, P.assign(P.load(home), "world", dict(machines["xeon"], name=here), 1), by="a test")
    capsys.readouterr()
    code, ran = _run(tmp_path, monkeypatch, "remove", "laptop", "--parts", "none", "--yes")
    assert code == 0
    assert "laptop" not in json.dumps(P.entries(P.load(home))) and P.load(home)["roles"]["senses"] is None
    assert not (home / "agents" / "laptop.key").exists() and not (home / "agents" / "laptop.json").exists()
    assert "laptop" not in hbp.load_machines(home)
    words = [" ".join(c) for c in ran]
    assert any("brain.distributed revoke laptop" in w for w in words)
    assert "Removed laptop" in capsys.readouterr().out


def test_the_handover_command_asks_the_manager_and_its_old_containers_go_after_it(tmp_path, monkeypatch):
    home = _spark(tmp_path, monkeypatch)
    asked = []
    monkeypatch.setattr(M, "ask_move", lambda h, role, machine, card, mode, say=print, op="move":
                        asked.append((op, machine, card, mode)) or 0)
    assert hbp.main(["main", "gamer:0", "--mode", "offload", "--yes"]) == 0
    assert asked == [("main", "gamer", 0, "offload")]
    assert hbp.main(["main", "gamer"]) == 1 and len(asked) == 1               # not without --yes (no terminal)
    with pytest.raises(SystemExit, match="Nothing to finish"):
        hbp.main(["main", "--step-down"])
    # After a handover from here (no main role, the life moved away): its containers and the door are removed.
    cfg = hbp.load(home)
    cfg["roles"] = ["world", "gpu", "gateway"]
    hbp.save(cfg, home)
    VO.mark_moved(home, "brain", "gamer", "h9")
    seen = []

    class Docker(hbp.Docker):
        def output(self, command, check=True):
            seen.append(command)
            return "abc\n" if "label=com.docker.compose.service=door" in command else ""

    docker = Docker(dry=True)
    cfg = hbp.load(home)
    cfg["_home"] = str(home)
    gone = hbp.remove_moved_away(cfg, docker)
    assert "door" in gone and "life" not in gone
    assert any(c[:3] == ["docker", "rm", "-f"] and "abc" in c for c in docker.ran)
    assert not any("-v" in c for c in docker.ran if c[:2] == ["docker", "rm"])   # never a volume


def test_the_distributed_command_gives_an_enrolled_devices_code_again_and_its_beacon_key(tmp_path, capsys):
    from brain.distributed import cli

    devices = tmp_path / "devices.json"
    assert cli.main(["--devices", str(devices), "pair", "--name", "pc"]) == 0
    capsys.readouterr()
    assert cli.main(["--devices", str(devices), "code", "pc", "--address", "192.168.1.20:47475"]) == 0
    code = json.loads(capsys.readouterr().out)["join"]
    assert JoinCode.decode(code).address == "192.168.1.20:47475"
    assert JoinCode.decode(code).device_id == Registry(devices).get("pc").id
    assert cli.main(["--devices", str(devices), "beacon-key"]) == 0
    assert json.loads(capsys.readouterr().out)["beacon_key"] == Registry(devices).beacon_key.hex()
    Registry(devices).revoke("pc")
    assert cli.main(["--devices", str(devices), "code", "pc"]) == 1 and "revoked" in capsys.readouterr().out


def test_the_record_that_came_with_the_life_gets_the_owners_row_once_its_writer_answers(tmp_path):
    from brain.console.demo import DemoBackend

    class Backend(DemoBackend):
        def __init__(self):
            super().__init__("owner", pace=0.0)
            self.rows, self.answers = [], ["the writer does not answer yet", ""]

        def record_row(self, step, data):
            self.rows.append((step, data))
            return self.answers.pop(0) if self.answers else ""

    backend = Backend()
    backend.home = tmp_path
    log = A.Log(tmp_path / "console")
    assert M.record_arrival(backend, log, sleep=lambda s: None) is False          # never handed over here: nothing
    R.set_main(tmp_path, here=True, name="gamer", self="gamer", id="h5", since="2026-12-28T10:00:00", **{"from": "xeon"})
    backend.main = R.main_of(tmp_path)
    assert M.record_arrival(backend, log, sleep=lambda s: None) is True
    assert [s for s, _ in backend.rows] == ["main", "main"] and backend.rows[-1][1]["from"] == "xeon"
    backend.main = R.main_of(tmp_path)
    assert backend.main["recorded"] is True and M.record_arrival(backend, log, sleep=lambda s: None) is False
    assert len(backend.rows) == 2                                                  # once


@PSK
def test_a_removed_machines_link_is_closed_once_its_key_is_gone(tmp_path):
    machines, plan = _machines()
    main, laptop_home = tmp_path / "main", tmp_path / "laptop"
    laptop_home.mkdir()
    P.save(main, plan, by="a test")
    door = AG.Door(main, record=lambda step, data: "", log=lambda text: None)
    door.serve(port=0)
    AG.join(laptop_home, AG.pair(main, "laptop", "127.0.0.1", door.port))
    agent, _ = _agent(laptop_home, "laptop", ["gpu"], listen_port=_free_udp(), backoff=(0.1, 0.5))
    _start(agent)
    try:
        assert _wait(lambda: "laptop" in door.connections)
        AG.key_path(main, "laptop").unlink()
        assert _wait(lambda: "laptop" not in door.connections, 10)
        time.sleep(0.5)
        assert "laptop" not in door.connections                                   # and it cannot come back
        assert not (main / "agents" / "laptop.json").exists() or \
            json.loads((main / "agents" / "laptop.json").read_text()).get("connected") is not True
    finally:
        agent.stopping.set()
        door.stopping.set()


def test_the_houses_clock_is_read_on_this_python(monkeypatch):
    """A handover, a move and a trip wait for a quiet moment by the house's clock (world/locale.py): read under
    Python 3.12 and newer too, whose dataclasses look their module up while it loads."""
    monkeypatch.delitem(sys.modules, "hbp_locale", raising=False)
    now = hbp.house_now()
    assert now.tzinfo is not None and abs(now.timestamp() - time.time()) < 5


def test_a_machine_whose_agent_is_too_old_to_follow_is_not_told_and_is_said_so(tmp_path, monkeypatch):
    source, landing, handover, _ = _pair_of_mains(tmp_path, monkeypatch)
    told = []

    class Door:
        connections = {"gamer": object(), "old": object(), "new": object()}
        hellos = {"gamer": {"can": list(AG.CAN)}, "old": {"can": []}, "new": {"can": list(AG.CAN)}}

        def tell(self, name, main):
            told.append((name, main))
            return {"ok": True}

    source.door = Door()
    handover.there = {"address": "192.168.1.20", "name": "gamer"}
    said = source.tell(handover)
    assert said["new"] == "told" and "git pull and ./hbp up" in said["old"] and "gamer" not in said
    assert told == [("new", {"name": "gamer", "address": "192.168.1.20", "port": AG.PORT, "id": handover.id})]


def test_after_a_handover_up_names_no_service_no_profile_here_enables(tmp_path):
    """Compose refuses ``--scale`` for a service no active profile enables ("no such service: life: disabled"):
    once the main role is gone from here, the life's services are not named, and where the life moved away
    from a machine that keeps its role, only the services its profiles enable are."""
    VO.mark_moved(tmp_path, "brain", "gamer", "h1")
    assert VO.scale_away(tmp_path, ["world", "voices", "asr"]) == []          # the main role's profile is off here
    named = VO.scale_away(tmp_path, ["life", "writer", "selfchange", "page", "door", "record-jobs", "world"])
    assert "gate=0" not in named and "web-relay=0" not in named and "life=0" in named and "selfchange=0" in named
    assert "gate=0" in VO.scale_away(tmp_path)                                 # not known: every one, as before
