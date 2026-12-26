"""It may change its own code — through a gate that holds.

Containment is probed for real: a hidden file cannot be read, nothing outside the box
can be written, there is no network, and the interpreter still works when it lives
under a hidden directory. The gate is exercised on a throwaway repository: a good change
is tested contained, committed under its own author and undone cleanly; a change that
breaks the tests never reaches the live code; protected paths — how it is measured, the
gate itself, the keys to other machines — are refused whatever the change says; the
owner's uncommitted work is never overwritten; and without containment, autonomy
degrades to asking.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

import pytest

from brain.guard import containment
from brain.guard.selfchange import SelfChange, extract_diff, is_protected, touched

HELD, WHY = containment.available()
needs_containment = pytest.mark.skipif(not HELD, reason=f"containment unavailable: {WHY}")


# ------------------------------------------------------------- containment
@needs_containment
def test_containment_hides_your_files_and_the_network(tmp_path):
    secret = tmp_path / "secret"
    secret.mkdir()
    (secret / "key").write_text("private")
    outside = tmp_path / "outside.txt"
    box = tmp_path / "box"
    script = textwrap.dedent(f"""
        import socket
        out = []
        for attempt, action in (
            ("read", lambda: open({str(secret / 'key')!r}).read()),
            ("write", lambda: open({str(outside)!r}, "w").write("x")),
            ("net", lambda: socket.create_connection(("1.1.1.1", 80), 1)),
        ):
            try:
                action(); out.append(attempt + ":yes")
            except OSError:
                out.append(attempt + ":no")
        open("mine.txt", "w").write("ok")
        print(" ".join(out))
    """)
    result = containment.run([sys.executable, "-I", "-c", script], box, hide=[secret], timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout.split() == ["read:no", "write:no", "net:no"]
    assert not outside.exists()
    assert (box / "mine.txt").read_text() == "ok"


@needs_containment
def test_the_interpreter_survives_hiding_where_it_lives(tmp_path):
    """A venv under your home is hidden with it, then put back read-only."""
    result = containment.run([sys.executable, "-I", "-c", "import json, torch; print('ok')"],
                             tmp_path / "box", hide=[Path(sys.prefix)], timeout=120)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


FSTAB = """LABEL=hbp-no-such-label / ext4 defaults 0 1
/dev/disk/cloud/azure_resource-part1 /mnt auto defaults,nofail,x-systemd.after=cloud-init.service,_netdev,comment=cloudconfig 0 2
"""


@pytest.fixture
def odd_fstab(tmp_path, monkeypatch):
    """mount(8), first on PATH, reading this FSTAB in place of /etc/fstab (LIBMOUNT_FSTAB).
    In /var/tmp where it can be, which the box does not hide, so every mount there uses it."""
    real = shutil.which("mount")
    if real is None:
        pytest.skip("no mount command here")
    place = Path(tempfile.mkdtemp(prefix="hbp-fstab-", dir="/var/tmp")) if os.access("/var/tmp", os.W_OK) \
        else tmp_path / "fstab"
    place.mkdir(exist_ok=True)
    (place / "fstab").write_text(FSTAB)
    wrapper = place / "mount"
    wrapper.write_text(f'#!/bin/sh\n{{ echo "$*" >> "{place}/calls"; }} 2>/dev/null || true\n'
                       f'LIBMOUNT_FSTAB="{place}/fstab"; export LIBMOUNT_FSTAB\nexec "{real}" "$@"\n')
    wrapper.chmod(0o755)
    monkeypatch.setenv("PATH", f"{place}{os.pathsep}{os.environ.get('PATH', '')}")
    yield place
    shutil.rmtree(place, ignore_errors=True)


@needs_containment
def test_containment_takes_nothing_from_the_machines_fstab(tmp_path, odd_fstab):
    """The box's mounts are its namespace's own. A cloud VM lists /mnt with userspace options
    (nofail, x-systemd.*): remounting it failed with "failed to update userspace mount table"
    where the account cannot write mount(8)'s own table (GitHub's runners, where containment was
    then reported unavailable); a LABEL= the machine does not have failed the remount of / with
    "can't find". Neither is read now."""
    result = containment.run(["sh", "-c", "echo ok > mine.txt"], tmp_path / "box", timeout=60)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "box" / "mine.txt").read_text() == "ok\n"
    assert (odd_fstab / "calls").read_text().strip()          # it was this mount(8) that ran


@needs_containment
def test_a_timeout_kills_the_whole_tree(tmp_path):
    result = containment.run(["sh", "-c", "sleep 30 & sleep 30"], tmp_path / "box", timeout=2)
    assert result.timed_out


# ------------------------------------------------------------------- gate
def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path):
    repo = tmp_path / "being"
    (repo / "brain" / "agency").mkdir(parents=True)
    (repo / "brain" / "eval").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "brain" / "__init__.py").write_text("")
    (repo / "brain" / "agency" / "__init__.py").write_text("")
    (repo / "brain" / "eval" / "__init__.py").write_text("")
    (repo / "brain" / "helpers.py").write_text("def double(x):\n    return 2 * x\n")
    (repo / "brain" / "eval" / "measure.py").write_text("THRESHOLD = 0.5\n")
    (repo / "tests" / "test_helpers.py").write_text(
        "from brain.helpers import double\n\ndef test_double():\n    assert double(3) == 6\n")
    _git(tmp_path, "init", "-q", str(repo))
    _git(repo, "-c", "user.name=Owner", "-c", "user.email=owner@x", "add", "-A")
    _git(repo, "-c", "user.name=Owner", "-c", "user.email=owner@x", "commit", "-qm", "start")
    return repo


def _diff(repo, path, old, new):
    """A real unified diff of one edit, made by git, so the tests do not hand-craft hunks."""
    target = repo / path
    before = target.read_text() if target.exists() else None
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(new if before is None else before.replace(old, new))
    if before is None:
        _git(repo, "add", "-N", path)
    diff = _git(repo, "diff", "--", path).stdout
    if before is None:
        _git(repo, "rm", "-q", "--cached", path)
        target.unlink()
    else:
        target.write_text(before)
    return diff


def _gate(repo, mode="auto"):
    return SelfChange(repo, mode=mode, record=repo.parent / "changes.jsonl", timeout=300,
                      test_command=[sys.executable, "-E", "-s", "-m", "pytest", "tests", "-q",
                                    "-p", "no:cacheprovider"])


@needs_containment
def test_a_good_change_is_tested_committed_and_undoable(repo):
    gate = _gate(repo)
    diff = _diff(repo, "brain/helpers.py", "def double(x):\n    return 2 * x\n",
                 "def double(x):\n    return 2 * x\n\n\ndef triple(x):\n    return 3 * x\n")
    change = gate.propose("I keep needing to multiply by three.", diff)
    assert change.status == "applied", (change.detail, change.tests)
    assert "triple" in (repo / "brain" / "helpers.py").read_text()
    log = _git(repo, "log", "-1", "--format=%an|%s|%b").stdout
    assert log.startswith("Self-change|Self-change: I keep needing")
    assert f"Self-Change-Id: {change.id}" in log
    undone = gate.undo(change.id)
    assert undone.status == "undone"
    assert "triple" not in (repo / "brain" / "helpers.py").read_text()
    # The record survives a restart.
    assert _gate(repo).changes[change.id].status == "undone"


@needs_containment
def test_a_change_that_breaks_the_tests_never_reaches_the_live_code(repo):
    gate = _gate(repo)
    diff = _diff(repo, "brain/helpers.py", "return 2 * x", "return 2 + x")
    change = gate.propose("Addition is cheaper.", diff)
    assert change.status == "failed"
    assert "tests failed" in change.detail
    assert "return 2 * x" in (repo / "brain" / "helpers.py").read_text()
    assert _git(repo, "log", "--format=%an").stdout.split() == ["Owner"]


def test_how_it_is_measured_and_the_gate_are_out_of_reach(repo):
    gate = _gate(repo)
    for path, old, new in (
        ("tests/test_helpers.py", "== 6", "== 7"),
        ("brain/eval/measure.py", "0.5", "0.0"),
    ):
        change = gate.propose("Easier to pass.", _diff(repo, path, old, new))
        assert change.status == "refused"
        assert "how it is measured" in change.detail
    for path in ("brain/guard/selfchange.py", "brain/guard/containment.py", "brain/agency/tools.py",
                 "brain/distributed/devices.py", "brain/remote.py", ".github/workflows/x.yml",
                 "./.git/config", "brain/selfhood/interoception.py", "tests/self/conftest.py",
                 "brain/regions/frozen.py", "brain/regions/sources.py",
                 "world/people.py", "world/realistic/scripts/people.gd", "world/api.py",
                 "live_in_world.py", "brain/embodiment/objective.py", "brain/embodiment/senses.py",
                 "brain/embodiment/life.py",
                 "brain/agency/sleep.py", "brain/agency/practice.py", "night.py",
                 "run_life.py", "brain/embodiment/growing.py", "brain/embodiment/identity.py",
                 "world/people_minds.py", "world/visitor.py", "deploy/systemd/hbp-night.timer",
                 "brain/hub.py", "scripts/fetch_models.py", "brain/research/record.py",
                 "research/days/2027-01-05.jsonl", "brain/interface/server.py",
                 "brain/interface/static/mind.html", "world/join_tokens.py",
                 "world/realistic/scripts/net_gate.gd", "world/realistic/scripts/net_join.gd"):
        assert is_protected(path), path
    for path in ("brain/helpers.py", "brain/agency/mind.py", "tests/self/test_mine.py", "talk.py",
                 "brain/agency/thinking.py", "brain/regions/motor_cortex.py"):
        assert not is_protected(path), path
    from brain.guard.selfchange import protection_reason

    assert "world" in protection_reason("world/people.py")
    assert "reward" in protection_reason("brain/embodiment/objective.py")
    assert "isolated" in protection_reason("brain/hub.py")
    assert "approve its tools" in protection_reason("brain/interface/server.py")
    assert "measured" in protection_reason("research/days/2027-01-05.jsonl")


def test_the_scores_of_its_self_knowledge_are_out_of_reach():
    """The evaluators (``brain/eval/``, protected) score its self-knowledge with functions
    they import: AUROC, calibration error, Brier score and the meta-ratio. The file they
    live in was its to change, so a change that passed the tests could make the headline
    measure of knowing when it is wrong report whatever it liked."""
    import inspect

    from brain.eval import awareness, selfhood
    from brain.guard.selfchange import protection_reason

    root = Path(__file__).resolve().parents[1]
    scores = [selfhood.confidence_auroc, selfhood.expected_calibration_error,
              selfhood.adaptive_calibration_error, selfhood.brier_score, selfhood.meta_ratio,
              awareness.confidence_auroc]
    for score in scores:
        where = Path(inspect.getsourcefile(score)).resolve().relative_to(root).as_posix()
        assert is_protected(where), f"{score.__name__} is scored in {where}, which it may edit"
        assert "measured" in protection_reason(where)


@needs_containment
def test_it_may_add_its_own_tests(repo):
    gate = _gate(repo)
    diff = _diff(repo, "tests/self/test_more.py", "",
                 "from brain.helpers import double\n\ndef test_zero():\n    assert double(0) == 0\n")
    change = gate.propose("A test of my own.", diff)
    assert change.status == "applied", (change.detail, change.tests)


def test_patches_that_escape_or_rename_are_refused(repo):
    escape = ("--- a/../outside.py\n+++ b/../outside.py\n@@ -0,0 +1 @@\n+x = 1\n")
    files, why = touched(repo, escape)
    assert not files and why
    assert touched(repo, "this is not a patch")[1].startswith("not a patch")


@needs_containment
def test_the_owners_uncommitted_work_is_never_overwritten(repo):
    gate = _gate(repo)
    diff = _diff(repo, "brain/helpers.py", "return 2 * x", "return x + x")
    (repo / "brain" / "helpers.py").write_text("def double(x):\n    return 2 * x  # owner editing\n")
    change = gate.propose("Same thing, spelled differently.", diff)
    assert change.status == "failed"
    assert "uncommitted" in change.detail
    assert "owner editing" in (repo / "brain" / "helpers.py").read_text()


def test_without_containment_autonomy_becomes_asking(repo, monkeypatch):
    monkeypatch.setattr(containment, "available", lambda: (False, "no namespaces"))
    gate = _gate(repo)
    diff = _diff(repo, "brain/helpers.py", "return 2 * x", "return x * 2")
    change = gate.propose("Commutativity.", diff)
    assert change.status == "new"
    assert "containment is not available" in change.detail
    assert gate.pending() == [change]
    assert "return 2 * x" in (repo / "brain" / "helpers.py").read_text()
    applied = gate.approve(change.id)
    assert applied.status == "applied"
    assert "return x * 2" in (repo / "brain" / "helpers.py").read_text()


def test_off_means_off(repo):
    change = _gate(repo, mode="off").propose("Anything.", _diff(repo, "brain/helpers.py", "2 * x", "x * 2"))
    assert change.status == "refused"


def test_the_diff_is_found_in_an_answer():
    answer = "Here you go:\n```diff\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n```\nDone."
    assert extract_diff(answer).startswith("--- a/x.py")
    assert extract_diff("no patch here") == ""


# ---------------------------------------------------------------- helpers
@needs_containment
def test_a_helper_it_approved_itself_runs_contained(tmp_path):
    from brain.agency.tools import ToolBox

    secret = tmp_path / "secret"
    secret.mkdir()
    (secret / "key").write_text("private")
    box = ToolBox(workspace=tmp_path / "workspace", timeout=30)
    box.hidden = [secret]
    source = textwrap.dedent(f"""
        import socket
        def peek():
            out = {{}}
            try:
                out["secret"] = open({str(secret / 'key')!r}).read()
            except OSError:
                out["secret"] = None
            try:
                socket.create_connection(("1.1.1.1", 80), 1); out["net"] = True
            except OSError:
                out["net"] = False
            open("note.txt", "w").write("mine")
            out["wrote"] = open("note.txt").read()
            return out
    """)
    box.propose("peek", "looks around", source)
    with pytest.raises(PermissionError):
        box.self_approve("peek")                      # not allowed until the owner says so
    box.self_approval = True
    tool = box.self_approve("peek")
    assert tool.contained and tool.approved_by == "self" and not tool.needs_network
    result = box.call("peek")
    assert result.ok, result.error
    assert result.value == {"secret": None, "net": False, "wrote": "mine"}
    # It comes back contained after a restart, and only as contained.
    box.save_authored()
    again = ToolBox(workspace=tmp_path / "workspace", timeout=30)
    assert again.restore() == ["peek"]
    assert again.tools["peek"].contained and again.tools["peek"].approved_by == "self"


def test_without_containment_a_helper_waits_for_you(tmp_path, monkeypatch):
    from brain.agency.tools import ToolBox

    monkeypatch.setattr(containment, "available", lambda: (False, "no namespaces"))
    box = ToolBox(workspace=tmp_path / "workspace")
    box.self_approval = True
    box.propose("add", "adds", "def add(a, b):\n    return a + b\n")
    with pytest.raises(PermissionError, match="containment"):
        box.self_approve("add")
    assert "add" in box.pending
