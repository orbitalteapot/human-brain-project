"""`./hbp visit` against the realistic world under Godot, end to end on the reference path:
the owner registered as `./hbp up` does it (the participants command itself, on a record
folder of the test's, through test_hbp's LocalDocker: the registry, the owner's join token in
~/.config/hbp/owner.token, the visitors file into the world's place, as on one machine), then
`./hbp visit`'s own command line, headless with a short --quit-after, from a PC with only the
repository and the token copied there (no settings, no Docker). The owner is let in under their
name with their own join token (the world's admin token is nowhere the visit can read it); a
visit with another token is refused. Skipped without a Godot 4.3+ binary (GODOT_BIN).
The containers themselves: tests/test_containers.py (HBP_DOCKER_TESTS=1)."""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from test_hbp import REPO, LocalDocker, _cfg, hbp
from test_realistic_world import GODOT, GodotWorld

needs_godot = pytest.mark.skipif(GODOT is None, reason="no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")


class Visit:
    """`./hbp visit ...` as the owner runs it, its output in a file, in a process group of its own."""

    def __init__(self, home: Path, argv, log: Path):
        env = dict(os.environ, HBP_HOME=str(home), GODOT_BIN=GODOT)
        env.pop("WORLD_JOIN_TOKEN", None)
        self.log_path = log
        self.log = open(log, "w+")
        self.process = subprocess.Popen([sys.executable, str(REPO / "hbp"), "visit", *argv], env=env, cwd=REPO,
                                        stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)

    def output(self) -> str:
        self.log.flush()
        return self.log_path.read_text(errors="replace")

    def wait_for(self, text: str, seconds: float) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if text in self.output():
                return
            if self.process.poll() is not None:
                break
            time.sleep(0.3)
        raise AssertionError(f"no {text!r} from ./hbp visit:\n" + self.output()[-4000:])

    def close(self) -> None:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(self.process.pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
            try:
                self.process.wait(timeout=10)
                break
            except subprocess.TimeoutExpired:
                continue
        self.log.close()


@needs_godot
def test_hbp_visit_joins_the_godot_world_with_the_owners_own_join_token(tmp_path):
    spark, record, visitors = tmp_path / "spark-hbp", tmp_path / "research", tmp_path / "world-visitors.json"
    cfg = _cfg("all")
    hbp.save(cfg, spark)
    assert hbp.ensure_owner(cfg, spark, LocalDocker(spark, record, visitors)) == "registered"
    token = (spark / "owner.token").read_text().strip()
    # The owner's PC: the repository and the token, copied as scp copies it; nothing else.
    home = tmp_path / "pc-hbp"
    home.mkdir()
    shutil.copy2(spark / "owner.token", home / "owner.token")
    wrong = tmp_path / "wrong.token"
    wrong.write_text("w" * 43 + "\n")
    wrong.chmod(0o600)
    world = GodotWorld(extra=["--visitors-file", str(visitors), "--no-people"])
    client = ["--", "--quit-after", "90", "--quality", "low", "--placeholders"]
    owner = impostor = None
    try:
        address = f"127.0.0.1:{world.port}"
        printed = subprocess.run([sys.executable, str(REPO / "hbp"), "visit", address, "--headless", "--dry-run",
                                  *client], env=dict(os.environ, HBP_HOME=str(home), GODOT_BIN=GODOT),
                                 capture_output=True, text=True, timeout=60)
        assert printed.returncode == 0, printed.stdout + printed.stderr
        line = printed.stdout.strip().splitlines()[-1]
        # Headless: only the join, no microphone and no voices.
        assert f"--visit {address} --name Owner --join-token-file {home / 'owner.token'} --quit-after" in line, line
        owner = Visit(home, [address, "--headless", *client], tmp_path / "owner.log")
        impostor = Visit(home, [address, "--headless", "--token", str(wrong), *client], tmp_path / "impostor.log")
        owner.wait_for("you are in the world as Owner", 180)
        impostor.wait_for("Owner joins only with their own join token", 180)
        assert "you are in the world as" not in impostor.output()
        assert f"Visiting {address} as Owner, with the join token in {home / 'owner.token'}" in owner.output()
        assert token not in owner.output() and token not in world.output()      # the token is never printed
        # The world has the owner in it, under their name, as a person among the others.
        admin = world.client()
        try:
            agents = admin.snapshot().get("agents") or []
        finally:
            admin.close()
        assert any(a.get("name") == "Owner" for a in agents), agents
    finally:
        for visit in (owner, impostor):
            if visit is not None:
                visit.close()
        out = world.output()
        world.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]
