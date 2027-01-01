"""The robot role (``./hbp``'s ``robot`` profile, ``world/robot/serve.py``): the bridge and its
hard safety layer served beside the life, the life in a robot body through them.

* the role refuses to start without a configured emergency stop (the server, and ``./hbp``);
* the safety layer starts before the bridge accepts anything;
* with the existing simulated robot, a short life runs through the bridge;
* ``./hbp setup spark --world robot`` and ``./hbp body robot|house``: the life's command line
  carries the robot world, and the move is recorded as the body change it is;
* ``./hbp check`` shows the bridge, the safety layer and the e-stop.

The compose rendering of the role is in ``tests/test_wiring.py``'s walk ("spark, in the robot
body"), not here.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from world.robot.serve import RobotServer, estop_problem, main as serve_main  # noqa: E402


def _load(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
    loader.exec_module(module)
    return module


hbp = _load("hbp_robot_role", REPO / "hbp")
SAFETY = (REPO / "world" / "robot" / "safety.toml").as_posix()


def _config(folder: Path, estop: str = 'source = "sim"', heartbeat: float = 5.0) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "robot.toml"
    path.write_text(f"""
[driver]
kind = "sim"
[driver.options]
people = true
start = "08:00"
at = [8.0, 6.0, 1.5708]
[perception]
detector = "standin"
[safety]
config = "{SAFETY}"
[safety.overrides.heartbeat]
deadline = {heartbeat}
""" + (f"[estop]\n{estop}\n" if estop else ""))
    return path


def _server(tmp_path, **options) -> RobotServer:
    folder = tmp_path / "run"
    return RobotServer(_config(tmp_path / "config", **{k: v for k, v in options.items() if k in ("estop", "heartbeat")}),
                       folder / "robot.sock", folder / "status.json", view=64, log=lambda *_: None,
                       allow_uid=options.get("allow_uid"))


def _serving(server: RobotServer) -> threading.Thread:
    ready = threading.Event()
    thread = threading.Thread(target=server.serve, kwargs={"ready": ready}, daemon=True)
    thread.start()
    assert ready.wait(30), "the bridge did not open its socket"
    return thread


def _status(server: RobotServer) -> dict:
    return json.loads(server.status_path.read_text())


# ------------------------------------------------------------------ no e-stop, no body
def test_the_role_refuses_without_a_configured_emergency_stop(tmp_path, capsys):
    server = _server(tmp_path, estop="")
    with pytest.raises(SystemExit, match="no emergency stop"):
        server.start()
    assert server.bridge is None, "the body was never connected"
    assert not server.socket_path.exists(), "and nothing was served"
    status = _status(server)
    assert status["bridge"] == "refused" and "emergency stop" in status["refused"]
    assert status["safety"] == "stopped" and not status["estop"]["configured"]
    # As the container runs it: it exits, and says why.
    config = _config(tmp_path / "again", estop="")
    assert serve_main(["--config", str(config), "--socket", str(tmp_path / "x.sock"),
                       "--status", str(tmp_path / "x.json")]) == 2
    assert "emergency stop" in capsys.readouterr().err
    assert serve_main(["--config", str(config), "--check"]) == 2
    assert serve_main(["--config", str(_config(tmp_path / "ok")), "--check"]) == 0
    # The sources a body's e-stop can be read from.
    assert estop_problem({"driver": {"kind": "sim"}, "estop": {"source": "sim"}}) == ""
    assert "topic" in estop_problem({"driver": {"kind": "ros2"}, "estop": {"source": "sim"}})
    assert estop_problem({"driver": {"kind": "ros2"}, "estop": {"source": "topic"}}) == ""
    assert estop_problem({"driver": {"kind": "pkg.mod:Maker"}, "estop": {"source": "gpio 17"}}) == ""
    for shipped in ("sim.toml", "ros2.example.toml"):              # the shipped configurations name theirs
        assert estop_problem(hbp._toml(REPO / "world" / "robot" / shipped)) == "", shipped


# ------------------------------------------------------------------ the safety layer first
def test_the_safety_layer_starts_before_the_bridge_accepts_anything(tmp_path):
    server = _server(tmp_path)
    with pytest.raises(RuntimeError, match="safety layer"):
        server.serve()                                                 # never before start()
    assert not server.socket_path.exists()
    server.start()
    try:
        assert server.started == ["config", "safety"] and not server.socket_path.exists()
        watchdog = server.bridge.safety._thread
        assert watchdog is not None and watchdog.is_alive(), "the watchdog runs before anything is accepted"
        assert server.bridge.driver.limits_set if hasattr(server.bridge.driver, "limits_set") else True
        status = _status(server)
        assert status["bridge"] == "starting" and status["safety"] == "running" and status["estop"]["source"] == "sim"
        _serving(server)
        assert server.started == ["config", "safety", "accepting"]
        status = _status(server)
        assert status["bridge"] == "accepting" and status["safety"] == "running"
        # No --allow-uid: the serving account's alone (with it, 0666 and SO_PEERCRED decides who).
        assert oct(os.stat(server.socket_path).st_mode & 0o777) == "0o600"
    finally:
        server.stop()


def test_only_the_lifes_account_may_use_the_body_and_one_being_at_a_time(tmp_path):
    from world.robot.remote import RemoteRobot

    server = _server(tmp_path, allow_uid=os.getuid() + 1)
    server.start()
    try:
        _serving(server)
        with pytest.raises(RuntimeError, match="only the life's account"):
            RemoteRobot(str(server.socket_path), view_size=64).join("Kit")
    finally:
        server.stop()
    server = _server(tmp_path / "two", allow_uid=os.getuid())
    server.start()
    try:
        _serving(server)
        first = RemoteRobot(str(server.socket_path), view_size=64)
        assert first.join("Kit").agent == "Kit"
        with pytest.raises(RuntimeError, match="one body is one being"):
            RemoteRobot(str(server.socket_path), view_size=64).join("Other")
        assert _status(server)["being"] == "Kit" and _status(server)["bridge"] == "connected"
        first.leave("Kit")
    finally:
        server.stop()


# ------------------------------------------------------------------ a short life through it
def test_a_short_life_runs_through_the_bridge_and_its_safety_layer(tmp_path):
    import time

    import torch

    import live_in_world
    from test_embodiment import tiny
    from world.robot.remote import RemoteRobot

    server = _server(tmp_path, heartbeat=1.0)
    server.start()
    try:
        _serving(server)
        rows = []

        class Record:
            def write(self, kind, data, who="", tick=None):
                rows.append((kind, data))

        args = SimpleNamespace(
            world=f"robot:{server.socket_path}", checkpoint=tmp_path / "brain.pt", state=tmp_path / "world.state",
            name="Kit", kind="being", window="01:00-05:00", corpora=tmp_path / "corpora",
            journal=tmp_path / "journal.txt", workspace=tmp_path / "workspace", voice="", consult=[],
            no_mind=True, fast=True, total_steps=100, seed=0, body="optimus_like")
        living = live_in_world.Living(args, tiny("text,scene"), torch.device("cpu"))
        try:
            assert isinstance(living.world, RemoteRobot) and living.paced
            assert living.form == "a humanoid robot body like Tesla's Optimus"      # the robot's body
            assert live_in_world.self_change_mode(args) == "propose"
            living.world.attach_record(Record())
            server.bridge.safety._report("test", "refused", "a refusal, to see it carried")   # a safety row
            living.run(ticks=8)
            assert len(living.recorder) == 8 and living.being.observation.tick == 8
            assert living.being.observation.agent == "Kit" and server.bridge.driver.agent_name == "Kit"
            assert server.bridge.driver.commands, "its actions became skills on the body"
            assert ("safety", {"rule": "test", "action": "refused", "skill": "", "target": "",
                               "text": "a refusal, to see it carried", "repeats": 0, "values": {}}) in rows
            assert _status(server)["being"] == "Kit"
        finally:
            living.close()
        # The life gone quiet: the heartbeat lapses and the safety layer stops the body.
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not server.bridge.safety.status()["heartbeat_lost"]:
            time.sleep(0.1)
        assert server.bridge.safety.status()["heartbeat_lost"]
        assert _status(server)["bridge"] == "accepting" and _status(server)["being"] == ""
    finally:
        server.stop()


# ------------------------------------------------------------------ ./hbp
def _run(tmp_path, monkeypatch, *argv):
    monkeypatch.setenv("HBP_HOME", str(tmp_path / "hbp"))
    ran = []
    real = hbp.Docker.__init__

    def recording(self, dry=False, verbose=False):
        real(self, dry=True, verbose=False)
        ran.append(self)

    monkeypatch.setattr(hbp.Docker, "__init__", recording)
    code = hbp.main(list(argv))
    return code, [command for docker in ran for command in docker.ran]


def _env(path: Path) -> dict:
    pairs = (line.split("=", 1) for line in path.read_text().splitlines() if "=" in line and not line.startswith("#"))
    return {k: v[1:-1] if len(v) > 1 and v[0] == v[-1] == "'" else v for k, v in pairs}


def test_setup_moves_the_life_into_the_robot_and_back_recording_each_change_of_body(tmp_path, monkeypatch, capsys):
    _run(tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--world", "worldpc",
         "--anchors", "", "--no-build", "--cpu", "--owner-uid", "1000:1000")
    home = tmp_path / "hbp"
    assert hbp.load(home)["spark"]["lives_in"] == "house"
    code, ran = _run(tmp_path, monkeypatch, "setup", "spark", "--world", "robot", "--no-build", "--yes")
    assert code == 0
    cfg = hbp.load(home)
    assert cfg["spark"]["lives_in"] == "robot" and cfg["spark"]["world"] == "worldpc"   # the world PC kept
    assert cfg["spark"]["robot_body"] == "optimus_like"
    config = home / "robot" / "robot.toml"
    assert config.is_file() and (home / "robot" / "safety.toml").is_file()             # the owner's copies
    assert oct(config.stat().st_mode & 0o777) == "0o600" and hbp.robot_problem(config) == ""
    env = _env(home / "life.env")
    assert env["WORLD"] == f"robot:{hbp.ROBOT_SOCKET}"
    assert env["LIFE_ARGS"].split()[-2:] == ["--body", "optimus_like"]
    assert "robot" in hbp.role_profiles(cfg) and hbp.DEPLOY / "compose.robot.yaml" in hbp.compose_files(cfg)
    change = next(c for c in ran if any("brain.embodiment.change_body" in w for w in c))
    assert change[-1] == "optimus_like" and "--memory checkpoints/memory" in change[-2]
    assert "Then: ./hbp up" in capsys.readouterr().out
    # The switch command: back to the house, in the same robot body (the house's is the robot's too):
    # no change of body for its brain.
    code, ran = _run(tmp_path, monkeypatch, "body", "house")
    assert code == 0 and hbp.load(home)["spark"]["lives_in"] == "house"
    env = _env(home / "life.env")
    assert env["WORLD"] == "ws://world:8800" and env["LIFE_ARGS"].split()[-2:] == ["--body", "optimus_like"]
    assert not any("brain.embodiment.change_body" in w for c in ran for w in c)
    assert "no change of body for its brain" in capsys.readouterr().out
    assert "robot" not in hbp.role_profiles(hbp.load(home))
    # An owner who keeps the human body in the house: that move is a change of body, recorded.
    cfg = hbp.load(home)
    cfg["spark"]["house_body"] = "human_adult"
    hbp.save(cfg, home)
    code, ran = _run(tmp_path, monkeypatch, "body", "house")
    change = next(c for c in ran if any("brain.embodiment.change_body" in w for w in c))
    assert code == 0 and change[-1] == "human_adult" and hbp.load(home)["spark"]["body"] == "human_adult"
    assert "--body" not in _env(home / "life.env")["LIFE_ARGS"]


def test_up_moves_a_life_born_human_into_the_robot_body_of_the_house_recorded_first(tmp_path, monkeypatch, capsys):
    """The house's body is the robot's (hbp.HOUSE_BODY): a machine whose life was born in the human body
    (no ``spark.body`` kept: every life before) has its change of body recorded and checked by ./hbp up,
    before the life starts, and then lives in the robot body in the house; a second up changes nothing."""
    monkeypatch.setitem(sys.modules, hbp.__name__, hbp)       # up hands itself to the console's commands
    _run(tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--world", "worldpc",
         "--anchors", "", "--no-build", "--cpu", "--owner-uid", "1000:1000")
    home = tmp_path / "hbp"
    cfg = hbp.load(home)
    assert "body" not in cfg["spark"] and hbp.body_now(cfg) == "human_adult" and hbp.wanted_body(cfg) == "optimus_like"
    code, ran = _run(tmp_path, monkeypatch, "up")
    words = [" ".join(c) for c in ran]
    change = [i for i, w in enumerate(words) if "brain.embodiment.change_body" in w]
    up = [i for i, w in enumerate(words) if " up -d " in w + " "]
    assert change and up and change[0] < up[0] and ran[change[0]][-1] == "optimus_like"
    assert "human_adult to optimus_like" in capsys.readouterr().out
    assert hbp.load(home)["spark"]["body"] == "optimus_like"
    assert _env(home / "life.env")["LIFE_ARGS"].split()[-2:] == ["--body", "optimus_like"]
    _, ran = _run(tmp_path, monkeypatch, "up")
    assert not any("brain.embodiment.change_body" in w for c in ran for w in c)
    # The owner's --body in the house wins over the house's default.
    cfg = hbp.load(home)
    cfg["spark"]["life_args"] = "--body human_adult"
    assert hbp.house_body(cfg) == "human_adult" and hbp.wanted_body(cfg) == "human_adult"


def test_hbp_refuses_a_robot_configuration_without_an_e_stop(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--world", "worldpc",
         "--anchors", "", "--no-build", "--cpu", "--owner-uid", "1000:1000")
    bare = _config(tmp_path / "mine", estop="")
    (tmp_path / "mine" / "safety.toml").write_text((REPO / "world" / "robot" / "safety.toml").read_text())
    with pytest.raises(SystemExit, match="no emergency stop"):
        _run(tmp_path, monkeypatch, "body", "robot", "--robot-config", str(bare))
    assert hbp.load(tmp_path / "hbp")["spark"]["lives_in"] == "house"
    # A configuration whose e-stop was taken out after setup: ./hbp up does not start it.
    _run(tmp_path, monkeypatch, "body", "robot")                                  # the simulated humanoid
    copied = tmp_path / "hbp" / "robot" / "robot.toml"
    copied.write_text(copied.read_text().replace("[estop]", "[not-estop]"))
    with pytest.raises(SystemExit, match="Not starting: .*emergency stop"):
        _run(tmp_path, monkeypatch, "up")


def test_a_configuration_naming_its_safety_file_elsewhere_is_copied_beside_it(tmp_path):
    folder = tmp_path / "etc"
    folder.mkdir()
    (folder / "limits-home.toml").write_text((REPO / "world" / "robot" / "safety.toml").read_text())
    source = tmp_path / "mine.toml"
    source.write_text(f'[driver]\nkind = "ros2"\n[safety]\nconfig = "{folder}/limits-home.toml"\n'
                      f'[estop]\nsource = "topic"\n[body]\nname = "optimus_like"\n')
    home = tmp_path / "hbp"
    written = hbp.install_robot_config(source, home)
    assert hbp._toml(written)["safety"]["config"] == "limits-home.toml"
    assert (home / "robot" / "limits-home.toml").is_file() and hbp.robot_problem(written) == ""
    assert hbp.robot_body_of(written) == "optimus_like"


def test_check_shows_the_bridge_the_safety_layer_and_the_e_stop(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--world", "worldpc",
         "--anchors", "", "--no-build", "--cpu", "--owner-uid", "1000:1000")
    _run(tmp_path, monkeypatch, "body", "robot")
    home = tmp_path / "hbp"
    cfg = hbp.load(home)
    statuses = {"bridge": "connected", "being": "Kit", "safety": "running", "driver": "sim", "body": "optimus_like",
                "estop": {"source": "sim", "pressed": False, "latched": False, "configured": True}}
    monkeypatch.setattr(hbp, "exec_in", lambda cfg, home, docker, service, command: SimpleNamespace(
        returncode=0, stdout=json.dumps(statuses), stderr="") if service == "robot" else None)
    report = hbp.Report()
    docker = SimpleNamespace(dry=False)                   # (_run made every Docker a dry one)
    hbp.check_robot(cfg, home, docker, report)
    rows = {name: (state, detail) for name, state, detail in report.rows}
    assert rows["robot bridge"][0] == "ok" and "Kit" in rows["robot bridge"][1], rows
    assert rows["robot safety layer"][0] == "ok" and rows["robot e-stop"] == ("ok", "read from sim: released")
    statuses["estop"]["latched"] = True
    report = hbp.Report()
    hbp.check_robot(cfg, home, docker, report)
    assert dict((n, (s, d)) for n, s, d in report.rows)["robot e-stop"][0] == "FAIL"
    assert "waiting for a person" in dict((n, d) for n, _, d in report.rows)["robot e-stop"]
    (home / "robot" / "robot.toml").unlink()
    report = hbp.Report()
    hbp.check_robot(cfg, home, docker, report)
    assert report.rows[0][:2] == ("robot configuration", "FAIL")
