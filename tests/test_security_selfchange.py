"""Security: the self-change gate and containment, against code written to get out.

The gate reads the paths a change touches from git. git quotes a path with any unusual
character in its plain listing (``"world/\\303\\251.py"``), and a quoted path matched
nothing in the protected set: a change could add files under ``world/``, ``tests/``,
``.github/`` or ``research/``. A ``conftest.py`` below ``tests/self/`` was allowed and is
loaded with the tests that judge the change. The owner's toolchain (dependency lists,
git's own files, instructions to the owner's coding assistants) was not protected.

Containment: the host's ``/dev/shm`` was writable from inside (a channel out of the box
that outlives it), ``/run`` (the session bus, the user's systemd: a command started there
runs outside the box) and the machine's processes were visible, and only ``/`` was made
read-only. The code inside ran as root in its own namespaces, with every capability there:
it could unmount the empty filesystems that hide your files (its namespace's own mounts) and
read what they hid. Here, all of that is closed, and checked by running code inside.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import uuid
from pathlib import Path

import pytest

from brain.guard import containment
from brain.guard.selfchange import is_protected, touched

HELD, WHY = containment.available()
needs_containment = pytest.mark.skipif(not HELD, reason=f"containment unavailable: {WHY}")


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)


@pytest.fixture
def repo(tmp_path):
    repo = tmp_path / "being"
    (repo / "brain").mkdir(parents=True)
    (repo / "world").mkdir()
    (repo / "brain" / "helpers.py").write_text("x = 1\n")
    (repo / "world" / "people.py").write_text("y = 1\n")
    _git(tmp_path, "init", "-q", str(repo))
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=O", "-c", "user.email=o@x", "commit", "-qm", "start")
    return repo


def _new_file(repo: Path, path: str, text: str = "z = 1\n") -> str:
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text)
    _git(repo, "add", "-N", "--", path)
    diff = _git(repo, "diff", "--", path).stdout
    _git(repo, "rm", "-q", "--cached", "--", path)
    target.unlink()
    return diff


@pytest.mark.parametrize("path", [
    "world/\u00e9.py", "tests/\u00e9/conftest.py", ".github/workflows/\u00e9.yml", ".vscode/\u00e9.json",
    "research/days/2027-01-05\u00e9.jsonl", 'brain/q"uote.py', "brain/back\\slash.py", "brain/tab\tname.py",
    "brain/space name.py"])
def test_a_quoted_path_is_never_waved_through(repo, path):
    files, why = touched(repo, _new_file(repo, path))
    assert files == [] and why, (path, files)


@pytest.mark.parametrize("path", [
    "tests/self/deeper/conftest.py", "tests/self/conftest.py", "brain/conftest.py",
    "requirements.txt", "requirements-dev.txt", "constraints.txt", "setup.py", "brain/x.pth",
    ".gitattributes", ".gitmodules", ".envrc", "Makefile", "AGENTS.md", "brain/AGENTS.md", "README.md",
    ".vscode/settings.json", ".devcontainer/devcontainer.json", "brain/sitecustomize.py",
    "scripts/enrol_owner.py"])
def test_the_owners_toolchain_and_test_collection_are_protected(repo, path):
    assert is_protected(path)
    files, why = touched(repo, _new_file(repo, path))
    assert files == [] and ("protected" in why or "plain path" in why), why


@pytest.mark.parametrize("path, reason", [
    ("brain/eval/selfstate.py", "it is how it is measured"),
    ("studies/self-state/plan.toml", "it is how it is measured"),
    ("protocols/self-state.toml", "it is how it is measured"),
    ("scripts/measure_faces.py", "it is how it is measured"),
    ("scripts/lesion_study.py", "it is how it is measured"),
    ("brain/eval/lesions.py", "it is how it is measured"),
    ("brain/eval/lesion_probes.py", "it is how it is measured"),
    ("selfcheck.py", "it is how it is measured"),
    ("world/robot/serve.py", "it keeps people safe"),
    ("world/robot/safety.py", "it keeps people safe"),
    ("deploy/compose.robot.yaml", "it keeps people safe"),
    ("deploy/container/robot_health.py", "it keeps people safe"),
])
def test_its_new_measures_and_the_robot_roles_safety_are_out_of_its_reach(repo, path, reason):
    from brain.guard.selfchange import protection_reason

    assert is_protected(path) and protection_reason(path) == reason
    files, why = touched(repo, _new_file(repo, path))
    assert files == [] and "protected" in why, why


def test_its_own_code_and_tests_still_pass_the_gate(repo):
    for path in ("brain/helpers2.py", "tests/self/test_mine.py", "brain/agency/new_skill.py"):
        files, why = touched(repo, _new_file(repo, path))
        assert files == [path] and not why


def test_a_submodule_is_refused(repo):
    diff = textwrap.dedent("""\
        diff --git a/brain/sub b/brain/sub
        new file mode 160000
        index 0000000..1234567
        --- /dev/null
        +++ b/brain/sub
        @@ -0,0 +1 @@
        +Subproject commit 1234567890123456789012345678901234567890
        """)
    files, why = touched(repo, diff)
    assert files == [] and why


# ------------------------------------------------------------ containment --
@needs_containment
def test_nothing_leaves_the_box_through_shared_memory_run_or_proc(tmp_path):
    shared = Path("/dev/shm") / f"hbp-security-{uuid.uuid4().hex[:8]}"
    runtime = os.environ.get("XDG_RUNTIME_DIR") or "/run"
    secret_pid = os.getpid()
    script = textwrap.dedent(f"""
        import os
        out = []
        try:
            open({str(shared)!r}, "w").write("x"); out.append("shm-written-inside")
        except OSError:
            out.append("shm-refused")
        try:
            seen = set(os.listdir({runtime!r})) - {{"mount"}}
            out.append("run:" + ("seen" if seen else "empty"))
        except OSError:
            out.append("run:hidden")
        processes = [p for p in os.listdir("/proc") if p.isdigit()]
        out.append("procs:" + ("few" if len(processes) <= 16 else "many"))
        out.append("pid1:" + str(os.getpid() == 1))
        out.append("outside-pid:" + str(os.path.exists("/proc/{secret_pid}/cmdline") and {secret_pid} > 16))
        try:
            open({str(Path(__file__).resolve())!r}).read(); out.append("repo:read")
        except OSError:
            out.append("repo:hidden")
        print(" ".join(out))
    """)
    try:
        result = containment.run([sys.executable, "-I", "-c", script], tmp_path / "box", timeout=60, tmp_size="16m")
        leaked = shared.exists()
    finally:
        shared.unlink(missing_ok=True)
    assert result.returncode == 0, result.stderr
    words = result.stdout.split()
    assert not leaked                                       # whatever it wrote stayed in its own /dev/shm
    assert "run:seen" not in words and "procs:few" in words and "outside-pid:False" in words, words
    assert "repo:hidden" in words, words


@needs_containment
def test_the_box_cannot_unmount_what_hides_your_files():
    """No capabilities inside, even in its own namespaces: unmounting the cover over a hidden
    folder (or over its own /proc, /tmp, /run), or mounting anything, is refused."""
    import shutil
    import tempfile

    secret = Path(tempfile.mkdtemp(prefix="hbp-hidden-", dir=containment._probe_root()))
    try:
        (secret / "key").write_text("not for the box")
        script = textwrap.dedent(f"""
            import ctypes, os
            libc = ctypes.CDLL(None, use_errno=True)
            out = []
            for cover in ({str(secret)!r}, "/proc", "/tmp", "/run", "/mnt"):
                out.append(cover + ":" + ("unmounted" if libc.umount2(cover.encode(), 2) == 0 else "refused"))
            out.append("mount:" + ("made" if libc.mount(b"none", b"/mnt", b"tmpfs", 0, None) == 0 else "refused"))
            try:
                out.append("key:" + open({str(secret / "key")!r}).read().replace(" ", "-"))
            except OSError:
                out.append("key:hidden")
            caps = [line.split()[1] for line in open("/proc/self/status") if line.startswith("CapEff")]
            out.append("caps:" + caps[0])
            print(" ".join(out))
        """)
        box = Path(tempfile.mkdtemp(prefix="hbp-box-", dir=containment._probe_root()))
        try:
            result = containment.run([sys.executable, "-I", "-c", script], box, hide=[secret], timeout=60,
                                     tmp_size="16m")
        finally:
            shutil.rmtree(box, ignore_errors=True)
    finally:
        shutil.rmtree(secret, ignore_errors=True)
    assert result.returncode == 0, result.stderr
    words = result.stdout.split()
    assert "key:hidden" in words and "mount:refused" in words, words
    assert not [w for w in words if w.endswith(":unmounted")], words
    assert "caps:0000000000000000" in words, words


@needs_containment
def test_the_repository_is_hidden_wherever_it_lives():
    assert containment.REPOSITORY in containment.default_hidden()
    assert "--ipc" in containment.command(["true"], Path("box"))
