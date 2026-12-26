"""The gate container (brain/guard/sidecar.py) without Docker: its server and the life's
client on this machine, and how the self-change gate chooses where its contained runs go.

* the server answers the life's account alone, read from the socket (SO_PEERCRED: a real
  second account where these tests run as root), before it reads a byte;
* a job runs contained on a private copy of what the life staged, and comes back with its exit
  status and the end of its output; nothing it writes reaches the stage or the life's box;
* what it is asked is bounded: a job's name, its command, the environment that passes, its
  /tmp, its time limit, its output; nothing runs where its own containment does not hold;
* a staged copy follows no link and is the gate's group's to read;
* the box in the gate container cannot unmount what hides things, mount, reach the network,
  the stage or the gate's own socket (H3, docs/security-review.md);
* the gate chooses: its own containment where it holds; else the gate container, where it
  answers and holds; else it asks (propose). A change tested in the gate container is kept by
  itself, and says where it was tested.

The same in real containers: tests/test_selfchange_container.py (HBP_DOCKER_TESTS=1)."""

from __future__ import annotations

import json
import os
import shutil
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain.guard import containment, sidecar
from brain.guard.selfchange import SelfChange

HELD, WHY = containment.available()
needs_containment = pytest.mark.skipif(not HELD, reason=f"containment unavailable: {WHY}")
ROOT = os.geteuid() == 0


@pytest.fixture
def place():
    """A socket, a stage and a work space other accounts can reach (the real-SO_PEERCRED test
    connects as another account), removed afterwards."""
    base = Path(tempfile.mkdtemp(prefix="hbp-gate-", dir=containment._probe_root()))
    base.chmod(0o755)
    (base / "run").mkdir(mode=0o755)
    (base / "stage").mkdir(mode=0o2750)
    (base / "work").mkdir(mode=0o700)
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


def _server(place: Path, **options) -> sidecar.Server:
    options.setdefault("allow_uids", [os.getuid()])
    options.setdefault("log", lambda text: None)
    return sidecar.Server(place / "run" / "gate.sock", place / "stage", place / "work", **options).start()


def _client(place: Path) -> sidecar.Sidecar:
    return sidecar.Sidecar(place / "run" / "gate.sock", place / "stage")


def _ask(place: Path, request) -> dict:
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.connect(str(place / "run" / "gate.sock"))
    try:
        sidecar.send(conn, request)
        return sidecar.receive(conn, sidecar.ANSWER_LIMIT)
    finally:
        conn.close()


# ------------------------------------------------------------------ who may ask
def test_the_socket_answers_the_lifes_account_and_refuses_any_other(place):
    server = _server(place, probe=lambda: (True, "held: test"))
    try:
        assert _client(place).probe() == (True, "held: test")
        if ROOT:
            # A real second account (nobody), read by the kernel from the socket itself.
            code = textwrap.dedent(f"""
                import sys
                sys.path.insert(0, {str(Path(sidecar.__file__).resolve().parents[2])!r})
                from brain.guard import sidecar
                print(sidecar.Sidecar({str(place / 'run' / 'gate.sock')!r}, "/nonexistent").probe())
            """)
            done = subprocess.run([sys.executable, "-I", "-c", code], user=65534, group=65534, capture_output=True,
                                  text=True, timeout=60, cwd="/")
            assert "uid 65534 may not ask the gate container" in done.stdout, done.stdout + done.stderr
    finally:
        server.stop()
    # The same refusal, whatever the kernel says, with the peer's uid injected.
    seen = []
    server = _server(place, probe=lambda: (True, "held"), credentials=lambda conn: 10004, log=seen.append)
    try:
        held, why = _client(place).probe()
        assert held is False and "uid 10004 may not ask" in why
        assert seen and "refused uid 10004" in seen[-1]
    finally:
        server.stop()


def test_a_refusal_is_read_even_when_the_request_could_not_be_sent(place):
    """The server refuses another account at once and closes: a client whose request then meets
    a closed socket still reads the refusal (and does not report that no one answered)."""
    server = _server(place, probe=lambda: (True, "held"), credentials=lambda conn: 4242)
    try:
        client = _client(place)
        for _ in range(20):
            held, why = client.probe()
            assert held is False and "uid 4242 may not ask" in why, why
        real_send = sidecar.send

        def refuse_now(conn, why):                      # the server's side keeps its own pace
            try:
                real_send(conn, {"ok": False, "error": why}, timeout=2.0)
            finally:
                conn.close()

        server._refuse = refuse_now

        def late(conn, value, timeout=sidecar.IO_SECONDS):
            import time as _time
            _time.sleep(0.2)                            # the server has answered and closed by now
            real_send(conn, value, timeout)

        sidecar.send = late
        try:
            held, why = client.probe()
        finally:
            sidecar.send = real_send
        assert held is False and "uid 4242 may not ask" in why, why
    finally:
        server.stop()


def test_a_request_is_read_only_after_who_asked_is_known(place):
    """A refused account's request is never read: the server answers and closes first."""
    server = _server(place, probe=lambda: (True, "held"), credentials=lambda conn: 4242)
    try:
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.connect(str(place / "run" / "gate.sock"))
        answer = sidecar.receive(conn, sidecar.ANSWER_LIMIT)
        conn.close()
        assert answer == {"ok": False, "error": "uid 4242 may not ask the gate container (only the life's account)"}
    finally:
        server.stop()
    assert stat.S_IMODE(os.stat(place / "run" / "gate.sock").st_mode) == 0o666   # who may ask is the uid


# ------------------------------------------------------------------ what it runs
@needs_containment
def test_a_job_runs_contained_on_a_private_copy_and_answers(place, tmp_path):
    box = tmp_path / "box"
    (box / "pkg").mkdir(parents=True)
    (box / "pkg" / "data.txt").write_text("staged by the life\n")
    script = textwrap.dedent("""
        import os
        print(open("pkg/data.txt").read().strip())
        open("written-in-the-box.txt", "w").write("x")
        print("cwd", os.getcwd())
    """)
    server = _server(place)
    try:
        result = _client(place).run([sys.executable, "-I", "-c", script], box, env={"OMP_NUM_THREADS": "1"},
                                    timeout=120, tmp_size="16m")
    finally:
        server.stop()
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == ["staged by the life", "cwd /mnt/box"]
    assert not (box / "written-in-the-box.txt").exists()          # a copy: nothing comes back
    assert list((place / "stage").iterdir()) == []                # the staged copy is gone
    assert list((place / "work").iterdir()) == []                 # and the gate's own


@needs_containment
def test_what_a_request_may_ask_is_bounded(place, tmp_path):
    (place / "stage" / "job1").mkdir()
    (place / "stage" / "job1" / "x.py").write_text("print('ok')\n")
    os.symlink("/etc", place / "stage" / "linked")
    server = _server(place, max_seconds=2, max_tmp="64m", output_limit=4096)
    run = {"op": "run", "job": "job1", "argv": [sys.executable, "-I", "x.py"], "timeout": 60, "tmp_size": "16m"}
    try:
        assert _ask(place, run)["stdout"].strip() == "ok"
        for change, said in (({"job": "../stage/job1"}, "plain name"), ({"job": "linked"}, "not a folder"),
                             ({"job": "nothing"}, "no job"), ({"argv": "python x.py"}, "list of up to"),
                             ({"argv": ["a\0b"]}, "without NUL"), ({"tmp_size": "8g"}, "more than the gate"),
                             ({"tmp_size": "lots"}, "not a size"), ({"timeout": "soon"}, "number of seconds"),
                             ({"env": {"A": 1}}, "object of strings"), ({"op": "shell"}, "no such request")):
            answer = _ask(place, {**run, **change})
            assert answer["ok"] is False and said in answer["error"], (change, answer)
        # Only thread counts and Python's own switches pass; what would change how the box
        # starts (LD_PRELOAD, PATH) is dropped and said.
        env = {"OMP_NUM_THREADS": "1", "LD_PRELOAD": "/mnt/box/evil.so", "PATH": "/mnt/box", "PYTHONHASHSEED": "0"}
        printing = [sys.executable, "-I", "-c", "import json, os; print(json.dumps(dict(os.environ)))"]
        answer = _ask(place, {**run, "argv": printing, "env": env})
        assert answer["dropped_env"] == ["LD_PRELOAD", "PATH"], answer
        seen = json.loads(answer["stdout"])
        assert "LD_PRELOAD" not in seen and seen["PATH"] == os.environ.get("PATH", "/usr/bin:/bin"), seen
        assert seen["OMP_NUM_THREADS"] == "1" and seen["PYTHONHASHSEED"] == "0" and seen["HOME"] == "/mnt/box"
        # A job's time limit is the gate container's at most, and its output's end is all that is kept.
        answer = _ask(place, {**run, "argv": ["sh", "-c", "sleep 30"], "timeout": 600})
        assert answer["timed_out"] is True and answer["seconds"] < 30, answer
        answer = _ask(place, {**run, "argv": [sys.executable, "-I", "-c", "print('x' * 3_000_000); print('end')"]})
        assert len(answer["stdout"]) <= 4096 and answer["stdout"].rstrip().endswith("end"), len(answer["stdout"])
        # A request larger than the limit is not read.
        conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        conn.connect(str(place / "run" / "gate.sock"))
        conn.sendall(struct.pack(">I", sidecar.REQUEST_LIMIT + 1))
        answer = sidecar.receive(conn, sidecar.ANSWER_LIMIT)
        conn.close()
        assert answer["ok"] is False and "over the limit" in answer["error"], answer
    finally:
        server.stop()


def test_it_runs_nothing_where_its_own_containment_does_not_hold(place):
    (place / "stage" / "job1").mkdir()
    server = _server(place, probe=lambda: (False, "it cannot mount a /proc of its own here"))
    try:
        assert _client(place).probe() == (False, "it cannot mount a /proc of its own here")
        answer = _ask(place, {"op": "run", "job": "job1", "argv": ["touch", "/tmp/ran"]})
        assert answer["ok"] is False and "it runs nothing" in answer["error"]
    finally:
        server.stop()


# ------------------------------------------------------------------ staging
def test_a_staged_copy_follows_no_link_and_is_the_gates_groups(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret").write_text("not for the box")
    box = tmp_path / "box"
    (box / "sub").mkdir(parents=True)
    (box / "sub" / "code.py").write_text("print(1)\n")
    (box / "run.sh").write_text("#!/bin/sh\n")
    (box / "run.sh").chmod(0o700)
    os.symlink(outside, box / "link-to-outside")
    os.symlink(outside / "secret", box / "sub" / "secret-link")
    os.mkfifo(box / "fifo")
    stage = tmp_path / "stage"
    stage.mkdir()
    gid = 10005 if ROOT else os.getgid()
    if ROOT:
        os.chown(stage, os.getuid(), gid)
    stage.chmod(0o2750)
    job = sidecar.Sidecar(tmp_path / "none.sock", stage).stage_box(box)
    copy = stage / job
    assert (copy / "sub" / "code.py").read_text() == "print(1)\n"
    assert os.readlink(copy / "link-to-outside") == str(outside)               # a link, not what it points at
    assert (copy / "link-to-outside").is_symlink() and (copy / "sub" / "secret-link").is_symlink()
    assert not (copy / "fifo").exists()
    for path in (copy, copy / "sub"):
        info = os.stat(path)
        assert stat.S_IMODE(info.st_mode) == 0o2750 and info.st_gid == gid, (path, oct(info.st_mode))
    assert stat.S_IMODE(os.stat(copy / "sub" / "code.py").st_mode) == 0o640
    assert stat.S_IMODE(os.stat(copy / "run.sh").st_mode) == 0o750
    assert os.stat(copy / "sub" / "code.py").st_gid == gid
    with pytest.raises(ValueError, match="more than 3 files"):
        sidecar.copy_tree(box, tmp_path / "small", max_files=3)
    with pytest.raises(ValueError, match="more than 5 bytes"):
        sidecar.copy_tree(box, tmp_path / "smaller", max_bytes=5)


# ------------------------------------------------------------------ H3, in the gate container
@needs_containment
def test_the_box_in_the_gate_container_cannot_unmount_or_reach_anything(place, tmp_path):
    """The gate container's box (docs/security-review.md, H3): no capabilities, so it cannot
    unmount what hides things or mount anything; no network; the stage (every job the life
    staged) and the gate container's own socket are not there to reach."""
    other = place / "stage" / "another-job"
    other.mkdir()
    (other / "secret.txt").write_text("another job's")
    sock = place / "run" / "gate.sock"
    script = textwrap.dedent(f"""
        import ctypes, os, socket
        libc = ctypes.CDLL(None, use_errno=True)
        out = []
        for cover in ({str(place / 'stage')!r}, {str(place / 'work')!r}, "/proc", "/tmp", "/run", "/mnt"):
            out.append(cover.rsplit("/", 1)[-1] + ":" + ("unmounted" if libc.umount2(cover.encode(), 2) == 0 else "refused"))
        out.append("mount:" + ("made" if libc.mount(b"none", b"/mnt", b"tmpfs", 0, None) == 0 else "refused"))
        try:
            out.append("stage:" + open({str(other / 'secret.txt')!r}).read().replace(" ", "-"))
        except OSError:
            out.append("stage:hidden")
        try:
            s = socket.socket(socket.AF_UNIX); s.connect({str(sock)!r}); out.append("gate-socket:reached")
        except OSError:
            out.append("gate-socket:unreachable")
        try:
            socket.create_connection(("1.1.1.1", 53), 1); out.append("net:reached")
        except OSError:
            out.append("net:none")
        caps = [line.split()[1] for line in open("/proc/self/status") if line.startswith("CapEff")]
        out.append("caps:" + caps[0])
        print(" ".join(out))
    """)
    box = tmp_path / "box"
    box.mkdir()
    server = _server(place)
    try:
        result = _client(place).run([sys.executable, "-I", "-c", script], box, timeout=120, tmp_size="16m")
    finally:
        server.stop()
    assert result.returncode == 0, result.stderr
    words = result.stdout.split()
    assert not [w for w in words if w.endswith(":unmounted")], words
    assert {"mount:refused", "stage:hidden", "gate-socket:unreachable", "net:none", "caps:0000000000000000"} <= set(words), words


# ------------------------------------------------------------------ where the gate's runs go
def test_the_gate_chooses_its_own_containment_then_the_gate_container_then_asks(place, monkeypatch):
    monkeypatch.delenv(sidecar.SOCKET_ENV, raising=False)
    monkeypatch.delenv(sidecar.STAGE_ENV, raising=False)
    monkeypatch.setattr(containment, "available", lambda: (True, "held: here"))
    assert containment.choose() == containment.Where(containment.HERE, "held: here")
    covered = "it cannot mount a /proc of its own here: ... /proc/driver/nvidia is mounted over it"
    monkeypatch.setattr(containment, "available", lambda: (False, covered))
    assert containment.choose() == containment.Where("", covered)          # no gate container here
    monkeypatch.setenv(sidecar.SOCKET_ENV, str(place / "run" / "gate.sock"))
    monkeypatch.setenv(sidecar.STAGE_ENV, str(place / "stage"))
    where = containment.choose()                                           # it does not answer
    assert not where and "the gate container does not answer" in where.why and covered in where.why
    server = _server(place, probe=lambda: (True, "held: there"))
    try:
        where = containment.choose()
        assert where.place == containment.GATE and covered in where.why and "held: there" in where.why
        found = containment.report()
        assert found["held"] is False and found["where"] == containment.GATE
        assert found["gate"] == {"held": True, "why": "held: there"}
    finally:
        server.stop()
    server = _server(place, probe=lambda: (False, "namespaces are not allowed here"))
    try:
        where = containment.choose()
        assert not where and "the gate container: namespaces are not allowed here" in where.why
    finally:
        server.stop()
    with pytest.raises(containment.Unavailable):
        containment.run_in(containment.Where("", "nowhere"), ["true"], place)


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=Owner", "-c", "user.email=owner@localhost", *args],
                          check=True, capture_output=True, text=True).stdout


@needs_containment
def test_a_change_tested_in_the_gate_container_is_kept_by_itself(place, tmp_path, monkeypatch):
    """The life's own containment does not hold (a GPU driver's mount over its /proc, here
    said by a stand-in probe); the gate container's does: the change is tested there, kept,
    and the record says where it was tested. The life's own files are not in the run."""
    repo = tmp_path / "being"
    (repo / "brain").mkdir(parents=True)
    (repo / "brain" / "__init__.py").write_text("")
    (repo / "brain" / "helpers.py").write_text("def double(x):\n    return 2 * x\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "start")
    diff = ("--- a/brain/helpers.py\n+++ b/brain/helpers.py\n@@ -1,2 +1,5 @@\n def double(x):\n     return 2 * x\n"
            "+\n+def triple(x):\n+    return 3 * x\n")
    marker = tmp_path / "the-lifes-own.txt"
    marker.write_text("x")
    check = (f"import os\nassert not os.path.exists({str(marker)!r})\nassert os.getcwd() == '/mnt/box'\n"
             "from brain.helpers import triple\nassert triple(2) == 6\n")
    real_probe = containment.available
    server = _server(place, probe=real_probe)
    monkeypatch.setattr(containment, "available",
                        lambda: (False, "it cannot mount a /proc of its own here: /proc/meminfo is mounted over it"))
    monkeypatch.setenv(sidecar.SOCKET_ENV, str(place / "run" / "gate.sock"))
    monkeypatch.setenv(sidecar.STAGE_ENV, str(place / "stage"))
    try:
        gate = SelfChange(repo, mode="auto", record=tmp_path / "changes.jsonl", timeout=300,
                          test_command=[sys.executable, "-E", "-s", "-c", check])
        assert gate.effective_mode() == ("auto", "")
        change = gate.propose("A triple of my own.", diff)
        assert change.status == "applied", (change.detail, change.tests)
        assert "passed the whole test suite, contained in the gate container" in change.detail
        assert "tested in the gate container" in gate.describe()
        assert _git(repo, "log", "-1", "--format=%an").strip() == "Self-change"
        # A change that fails its tests there is not kept.
        bad = diff.replace("3 * x", "4 * x").replace("triple", "triple")
        _git(repo, "reset", "-q", "--hard", "HEAD~1")
        change = gate.propose("A wrong triple.", bad)
        assert change.status == "failed" and "the tests failed" in change.detail
    finally:
        server.stop()
    # The gate container gone: the change waits for the owner, with the reason.
    change = gate.propose("Again, with no one to test it.", diff)
    assert change.status == "new" and "containment is not available" in change.detail
    assert "the gate container does not answer" in change.detail


def test_the_life_says_at_its_start_where_its_changes_are_tested(monkeypatch, place, tmp_path):
    """The gate's own process (brain/guard/gatekeeper.py) says where a change's tests run; the life
    says it at its start, and what becomes of a helper it writes (its own containment)."""
    import live_in_world

    from brain.guard import gatekeeper

    repo = tmp_path / "being"
    (repo / "brain").mkdir(parents=True)
    (repo / "brain" / "__init__.py").write_text("")
    for args in (["init", "-q"], ["add", "-A"], ["-c", "user.name=O", "-c", "user.email=o@x", "commit", "-qm", "s"]):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
    engine = SelfChange(repo, mode="auto", record=tmp_path / "changes.jsonl", work=tmp_path / "candidates")
    (place / "run" / "sc").mkdir()
    server = gatekeeper.GateServer(engine, place / "run" / "sc" / "s.sock", life_uids=[os.getuid()],
                                   log=lambda text: None).start()
    monkeypatch.setenv(gatekeeper.SOCKET_ENV, str(place / "run" / "sc" / "s.sock"))
    monkeypatch.setattr(gatekeeper, "writable_code", lambda repo, skip=(): "")    # read-only to it, as in its container
    said = []
    args = SimpleNamespace(self_change=None, world="ws://world:8800", self_approve_tools="on")
    covered = "it cannot mount a /proc of its own here: ... /proc/driver/nvidia is mounted over it"
    monkeypatch.setattr(containment, "available", lambda: (False, covered))
    try:
        monkeypatch.setattr(containment, "choose", lambda: containment.Where(
            containment.GATE, f"its own containment does not hold here ({covered}); the gate container's does"))
        assert live_in_world.say_self_change(args, log=said.append) == "auto"
        assert "run contained in the gate container, is kept by the gate (auto)" in said[-2]
        assert covered in said[-1] and "a helper it writes waits for the owner" in said[-1]
        monkeypatch.setattr(containment, "choose", lambda: containment.Where("", covered + "; and the gate container: ..."))
        assert live_in_world.say_self_change(args, log=said.append) == "propose"
        assert said[-2].startswith("[self-change] a change to its code waits for the owner (propose: containment is "
                                   "not available")
    finally:
        server.stop()


def test_system_check_counts_the_gate_containers_containment(monkeypatch):
    import system_check

    covered = "it cannot mount a /proc of its own here: ... /proc/driver/nvidia is mounted over it"
    monkeypatch.setattr(system_check, "in_containers", lambda: True)
    monkeypatch.setattr(system_check.os, "getuid", lambda: 10001)
    monkeypatch.setattr(containment, "available", lambda: (False, covered))
    monkeypatch.setattr(system_check, "gate_where", lambda: (containment.GATE, "held there"))   # the gate's own answer
    checklist = system_check.Checklist()
    system_check.check_containment(checklist)
    assert checklist.checks[-1].state == system_check.OK and "in the gate container" in checklist.checks[-1].detail
    monkeypatch.setattr(system_check, "gate_where", lambda: ("", covered + "; and the gate container: no"))
    system_check.check_containment(checklist)
    assert checklist.checks[-1].state == system_check.FAIL and "and the gate container: no" in checklist.checks[-1].detail
