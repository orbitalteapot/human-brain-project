"""``system_check.py``: every piece reachable and right, green or red with the fix.

Checked against real pieces where they run here: the reference world server (in
process, on a free port), a Godot world when a binary is available, a fake
OpenAI-compatible model for a person's mind; and against what is absent (a port nothing
listens on, a public endpoint, no cron entry), each of which must be red with its fix.
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path
from types import SimpleNamespace

import pytest

import system_check
from system_check import (FAIL, OK, SKIP, WARN, Checklist, check_containment, check_disk,
                          check_memory, check_minds, check_python, check_schedule, check_world)
from world import World


def _dead_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _states(checklist: Checklist) -> dict:
    return {c.name: c.state for c in checklist.checks}


def test_the_world_server_is_checked_by_its_protocol():
    from test_world_server import ADMIN, serving

    with serving(World(seed=0, start="09:00"), pace="lockstep") as port:
        checklist = Checklist()
        check_world(checklist, f"127.0.0.1:{port}", admin_token=ADMIN)
        keyless = Checklist()
        check_world(keyless, f"127.0.0.1:{port}", admin_token="not-the-token")
    check = checklist.checks[-1]
    assert check.state == OK and "joined, acted one tick and left" in check.detail
    # Without the life's token it cannot join, and the fix says which token to copy.
    assert keyless.checks[-1].state == FAIL and "being token" in keyless.checks[-1].fix
    dead = Checklist()
    check_world(dead, f"ws://127.0.0.1:{_dead_port()}", timeout=2.0)
    assert dead.checks[-1].state == FAIL and "godot --path world/realistic" in dead.checks[-1].fix
    public = Checklist()
    check_world(public, f"ws://8.8.8.8:{_dead_port()}", timeout=1.0)
    assert public.checks[0].name == "world network" and public.checks[0].state == FAIL


@pytest.mark.parametrize("printed, state", [
    ("4.4.1.stable.official.49a5bc7b6", OK), ("4.3.stable.official.77dcf97d8", OK),
    ("4.10.stable.official.0123abcd", OK),          # a minor of two digits: after 4.9, not "4.1"
    ("4.2.2.stable.official.15073afe3", FAIL), ("3.6.stable", FAIL), ("not a version", FAIL),
])
def test_godot_is_held_to_4_3_or_newer_by_its_whole_version(printed, state, tmp_path, monkeypatch):
    godot = tmp_path / "godot"
    godot.write_text(f"#!/bin/sh\necho '{printed}'\n")
    godot.chmod(0o755)
    monkeypatch.setenv("GODOT_BIN", str(godot))
    checklist = Checklist()
    system_check.check_godot(checklist)
    assert checklist.checks[-1].state == state and printed in checklist.checks[-1].detail


def test_the_godot_world_and_its_view():
    from test_realistic_world import GODOT, GodotWorld

    if GODOT is None:
        pytest.skip("no Godot 4.3+ binary (GODOT_BIN)")
    server = GodotWorld(extra=["--admin-token", "secret-token"])
    try:
        checklist = Checklist()
        check_world(checklist, server.url, sees=True, admin_token="secret-token")
        system_check.check_admin(checklist, server.url, "secret-token")
        wrong = Checklist()
        system_check.check_admin(wrong, server.url, "not-it")
    finally:
        server.close()
    states = _states(checklist)
    assert states["world server"] == OK and "realistic world" in checklist.checks[0].detail
    assert states["world view"] == FAIL           # headless: it runs without eyes, and says so
    assert "display" in checklist.checks[1].fix
    assert states["admin token"] == OK
    assert wrong.checks[-1].state == FAIL and "refused" in wrong.checks[-1].detail
    made = GodotWorld()                           # started as the owner starts it: it makes its token
    try:
        bare = Checklist()
        system_check.check_admin(bare, made.url, "")
        keyed = Checklist()
        system_check.check_admin(keyed, made.url, made.token)
    finally:
        made.close()
    assert bare.checks[-1].state == WARN and "given none" in bare.checks[-1].detail
    assert keyed.checks[-1].state == OK


def test_a_world_open_to_admin_messages_without_a_token_is_red(monkeypatch):
    """An older world, or one changed to start without its token: the check says so."""
    import world.realistic_client as realistic_client

    class OpenWorld:
        def __init__(self, *args, **options):
            pass

        def hello(self):
            return {"world": "realistic"}

        def snapshot(self):
            return {}

        def close(self):
            pass

    monkeypatch.setattr(realistic_client, "RealisticWorld", OpenWorld)
    checklist = Checklist()
    system_check.check_admin(checklist, "ws://127.0.0.1:8800/ws", "")
    assert checklist.checks[-1].state == FAIL and "without a token" in checklist.checks[-1].detail


def test_the_admin_token_file_must_be_owner_only(tmp_path):
    path = tmp_path / "admin-token"
    checklist = Checklist()
    system_check.check_token_file(checklist, path)
    assert checklist.checks[-1].state == FAIL                 # missing
    path.write_text("abc\n")
    path.chmod(0o644)
    system_check.check_token_file(checklist, path)
    assert checklist.checks[-1].state == FAIL and "chmod 600" in checklist.checks[-1].fix
    path.chmod(0o600)
    system_check.check_token_file(checklist, path)
    assert checklist.checks[-1].state == OK


def test_the_peoples_minds_are_green_only_on_the_home_network(tmp_path):
    from test_people_minds import FakeModel

    from test_people_minds import _household

    model = FakeModel()
    try:
        path = _household(tmp_path, {
            "Marit": {"url": model.base, "model": "tiny-chat"},
            "Tobias": {"url": f"http://127.0.0.1:{_dead_port()}/v1"},
            "Ingrid": {"url": "http://8.8.8.8:8080/v1"}})
        checklist = Checklist()
        check_minds(checklist, path)
    finally:
        model.close()
    states = _states(checklist)
    assert states == {"mind: Marit": OK, "mind: Tobias": WARN, "mind: Ingrid": FAIL, "mind: Nora": OK}
    assert "never a public endpoint" in [c for c in checklist.checks if c.name == "mind: Ingrid"][0].fix
    shipped = Checklist()
    check_minds(shipped, None)                        # world/household.json: no model named yet
    assert shipped.checks[0].state == OK and "templates" in shipped.checks[0].detail
    none = Checklist()
    check_minds(none, tmp_path / "absent.json")       # both worlds need the household file
    assert none.checks[0].state == FAIL and "household" in none.checks[0].detail


def test_in_the_containers_a_full_disk_is_dockers_to_free(tmp_path, monkeypatch):
    """The life's volumes are on Docker's disk: --checkpoint, the accounts' fix, moves nothing there."""
    monkeypatch.setenv("HBP_CONTAINER", "1")
    checklist = Checklist()
    check_disk(checklist, tmp_path, needed_gb=1e9)
    assert checklist.checks[-1].state == FAIL
    assert "docker system df" in checklist.checks[-1].fix and "--checkpoint" not in checklist.checks[-1].fix


def test_the_night_schedule_disk_memory_python_and_containment(tmp_path):
    from test_embodiment import tiny

    checklist = Checklist()
    check_schedule(checklist, crontab="# nothing\n", systemctl=lambda unit: "disabled")
    assert checklist.checks[-1].state == FAIL and "deploy/systemd" in checklist.checks[-1].fix
    check_schedule(checklist, crontab="55 0 * * * cd /x && python night.py --wait\n",
                   systemctl=lambda unit: "")
    assert checklist.checks[-1].state == OK
    check_schedule(checklist, crontab="", systemctl=lambda unit: "enabled" if unit ==
                   "hbp-life.service" else "")
    assert checklist.checks[-1].state == OK and "hbp-life" in checklist.checks[-1].detail
    check_disk(checklist, tmp_path, needed_gb=0.001)
    assert checklist.checks[-1].state == OK
    check_disk(checklist, tmp_path, needed_gb=1e9)
    assert checklist.checks[-1].state == FAIL
    assert "--checkpoint" in checklist.checks[-1].fix or os.environ.get("HBP_CONTAINER")
    check_memory(checklist, tiny("text,scene"), batch=2)
    assert checklist.checks[-1].state == OK
    check_python(checklist)
    assert checklist.checks[-1].state in (OK, FAIL)
    check_containment(checklist)
    assert checklist.checks[-1].state in (OK, FAIL) and checklist.checks[-1].detail


def test_it_prints_a_green_red_list_and_fails_on_red(tmp_path, capsys):
    from test_world_server import BEING, serving

    being = tmp_path / "being-token"
    being.write_text(BEING + "\n")
    being.chmod(0o600)
    with serving(World(seed=0, start="09:00"), pace="lockstep") as port:
        code = system_check.main(["--role", "world", "--world", f"127.0.0.1:{port}",
                                  "--being-token-file", str(being), "--visitors-file", str(tmp_path / "none.json"),
                                  "--no-color"])
    out = capsys.readouterr().out
    assert "[ OK ] world server" in out and "System check — world" in out
    assert "[ OK ] world joins" in out and "a being without the life's token" in out
    assert "[ OK ] being token file" in out
    assert code in (0, 1)                       # Godot/assets may be absent on this machine
    if "[FAIL]" in out:
        assert code == 1 and "fix:" in out


def test_the_units_and_cron_run_what_exists_with_options_it_takes():
    import shlex

    import run_life

    root = Path(__file__).resolve().parents[1]
    env = {}
    for line in (root / "deploy" / "life.env.example").read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            key, _, value = line.partition("=")
            env[key] = value
    argv = ["--world", env["WORLD"], "--checkpoint", env["CHECKPOINT"]] + shlex.split(env["LIFE_ARGS"])
    own, rest = run_life.growing_parser().parse_known_args(argv)
    import live_in_world

    args = live_in_world.build_parser().parse_args(rest)
    assert args.owner == "Owner" and args.port == 8080 and args.name is None
    for unit in (root / "deploy" / "systemd").glob("*.service"):
        text = unit.read_text()
        for script in ("run_life.py", "night.py"):
            if script in text:
                assert (root / script).exists()
        assert "ExecStart=" in text
    cron = (root / "deploy" / "cron" / "hbp.cron").read_text()
    assert "run_life.py" in cron and "night.py" in cron
