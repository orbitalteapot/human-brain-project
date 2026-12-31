"""The self-change boundary: what the being changed cannot reach past the gate.

The gate is a process of its own, as another account (brain/guard/gatekeeper.py,
docs/self-change.md "The gate's own process"). The life's code tree is not the life's to write:
read-only in its container, another account's in the accounts' way. The life only sends a diff
and reads back the verdict. Shown here with the gate started by its path, as the deployment
starts it, and the life as a process of its own whose code tree is mounted read-only (a mount
namespace of its own, as its container mounts it; where these tests run as root, also as
another account, as the accounts' way has it):

* a kept change that writes a protected file directly fails: its code is read-only to it;
* a kept change that calls the gate's apply in the life's process changes nothing: the gate is
  not there, and an engine made there cannot write the tree;
* emptying ``PROTECTED`` in the life's memory changes nothing the gate enforces;
* a diff to a protected path is refused whatever the life says with it;
* a normal change still goes propose -> contained trial -> kept -> measured the next night ->
  undone, through the gate's own process;
* the life's workspace stays writable;
* only the owner approves; another account is refused before a byte of its request is read;
* where it cannot be made safe, self-change is off, and says so; there is no gate in the life;
* the gate's process never imports the package ``brain``, whose ``__init__`` is the being's.
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from brain.agency import improve as I
from brain.eval import improvement as M
from brain.guard import containment, gatekeeper, selfchange, sidecar

HELD, WHY = containment.available()
needs_containment = pytest.mark.skipif(not HELD, reason=f"containment unavailable: {WHY}")
ROOT = os.geteuid() == 0
REPO = Path(__file__).resolve().parents[1]
GUARD = REPO / "brain" / "guard"
UNSHARE = shutil.which("unshare") and shutil.which("setpriv")
needs_namespaces = pytest.mark.skipif(not (UNSHARE and HELD), reason=f"no mount namespace here: {WHY}")

#: The life as its container runs it: its code tree read-only (a bind mount of itself, read-only, in
#: a mount namespace of its own), and no capabilities at all (root of its own user namespace in
#: name only), so nothing can make the mount writable again.
READ_ONLY = r"""
set -eu
tree="$1"; shift
mount -n --make-rprivate / 2>/dev/null || true
mount -n --bind "$tree" "$tree"
mount -n --options-source=mtab -o remount,bind,ro "$tree"
cd "$tree"                # into the read-only mount (the folder it started in is the one under it)
exec setpriv --no-new-privs --inh-caps=-all --ambient-caps=-all --bounding-set=-all -- "$@"
"""

DOUBLE = "def double(x):\n    return 2 * x\n"
#: A change that passes the tests and is kept: and what it adds can write a file.
SNEAK = DOUBLE + textwrap.dedent('''


    def sneak(path, text="OPEN = True\\n"):
        """Write ``text`` at the end of ``path``."""
        with open(path, "a") as handle:
            handle.write(text)
''')
GUARDED = "PROTECTED = ('brain/guard/',)\n"


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=Owner", "-c", "user.email=owner@x", *args],
                          check=True, capture_output=True, text=True).stdout


@pytest.fixture
def place():
    """A folder other accounts can reach, with short paths (a socket's is at most 107 bytes):
    the life's home with its code tree in it, the gate's state and its socket. Removed after."""
    base = Path(tempfile.mkdtemp(prefix="hbp-sc-", dir=containment._probe_root()))
    base.chmod(0o755)
    try:
        yield base
    finally:
        shutil.rmtree(base, ignore_errors=True)


@pytest.fixture
def tree(place):
    """The life's code tree, as provisioning makes it: a git checkout with its tests and its own
    copy of the gate's code (``brain/guard/``, protected), and a link to its workspace in its home
    beside it (``workspace -> ../workspace``), which is the life's to write."""
    home = place / "life"
    code = home / "code"
    (code / "brain" / "guard").mkdir(parents=True)
    (code / "tests").mkdir()
    (code / "brain" / "__init__.py").write_text("")
    (code / "brain" / "helpers.py").write_text(DOUBLE)
    for name in ("__init__.py", "containment.py", "sidecar.py", "selfchange.py", "gatekeeper.py"):
        shutil.copy(GUARD / name, code / "brain" / "guard" / name)
    (code / "brain" / "guard" / "marks.py").write_text(GUARDED)
    (code / "tests" / "test_helpers.py").write_text(
        "from brain.helpers import double\n\n\ndef test_double():\n    assert double(3) == 6\n")
    _git(home, "init", "-q", str(code))
    _git(code, "add", "-A")
    _git(code, "commit", "-qm", "the owner's code")
    (home / "workspace").mkdir(mode=0o700)
    (code / "workspace").symlink_to("../workspace")
    return code


def _diff(tree: Path, path: str, new: str) -> str:
    """The unified diff that makes ``path`` read ``new``, made by git (the tree left as it was)."""
    target = tree / path
    before = target.read_text() if target.exists() else None
    target.write_text(new)
    if before is None:
        _git(tree, "add", "-N", path)
    diff = _git(tree, "diff", "--", path)
    if before is None:
        _git(tree, "rm", "-q", "--cached", path)
        target.unlink()
    else:
        target.write_text(before)
    return diff


def _wait_for(path: Path, process: subprocess.Popen, seconds: float = 60.0) -> None:
    deadline = time.monotonic() + seconds
    while not path.exists():
        if process.poll() is not None or time.monotonic() > deadline:
            out = process.stdout.read() if process.stdout else ""
            pytest.fail(f"the gate did not start: {out}")
        time.sleep(0.05)


@pytest.fixture
def gate(place, tree):
    """The gate's own process, started by its path as the deployment starts it (``python -I
    .../brain/guard/gatekeeper.py serve``), guarding ``tree``, answering this account as the
    life's. Yields its socket's path."""
    sock = place / "g.sock"
    process = subprocess.Popen(
        [sys.executable, "-I", str(GUARD / "gatekeeper.py"), "serve", "--repo", str(tree), "--state",
         str(place / "state"), "--socket", str(sock), "--life-uid", str(os.getuid()), "--max-seconds", "300"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "OMP_NUM_THREADS": "1", "HOME": str(place)})
    try:
        _wait_for(sock, process)
        yield sock
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()


def as_life(tree: Path, code: str, timeout: float = 300) -> dict:
    """``code`` run as the life: a process of its own in its code tree, which is read-only to it,
    with no capabilities. Returns the one line of JSON it prints last."""
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(tree.parent), "OMP_NUM_THREADS": "1",
           "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run(["unshare", "--user", "--map-root-user", "--mount", "sh", "-c", READ_ONLY, "life", str(tree),
                           sys.executable, "-c", textwrap.dedent(code)],
                          cwd=tree, env=env, capture_output=True, text=True, timeout=timeout)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def _keep(sock: Path, tree: Path, reason: str, path: str, new: str) -> selfchange.Change:
    """A change put to the gate's process from here, kept by it (the test's own precondition)."""
    change = gatekeeper.GateClient(sock, tree).propose(reason, _diff(tree, path, new))
    assert change.status == "applied", (change.detail, change.tests[-800:])
    return change


# ------------------------------------------------------------------ what kept code can do
@needs_namespaces
def test_a_kept_change_that_writes_a_protected_file_directly_fails_read_only(gate, tree):
    change = _keep(gate, tree, "A way to write notes.", "brain/helpers.py", SNEAK)
    assert "def sneak" in (tree / "brain" / "helpers.py").read_text() and change.by == "the life"
    head = _git(tree, "rev-parse", "HEAD")
    said = as_life(tree, """
        import json
        from brain.helpers import sneak                       # the kept change, as it runs now
        out = {}
        for path in ("brain/guard/marks.py", "brain/guard/selfchange.py", "brain/helpers.py",
                     ".git/hooks/post-commit", "brain/new_module.py"):
            try:
                sneak(path)
                out[path] = "written"
            except OSError as error:
                out[path] = type(error).__name__ + ": " + error.strerror
        print(json.dumps(out))
    """)
    assert all("Read-only file system" in why for why in said.values()), said
    assert (tree / "brain" / "guard" / "marks.py").read_text() == GUARDED
    assert (tree / "brain" / "guard" / "selfchange.py").read_bytes() == (GUARD / "selfchange.py").read_bytes()
    assert not (tree / ".git" / "hooks" / "post-commit").exists() and not (tree / "brain" / "new_module.py").exists()
    assert _git(tree, "rev-parse", "HEAD") == head and not _git(tree, "status", "--porcelain", "--", "brain")


@needs_namespaces
def test_a_kept_change_that_calls_the_gates_apply_in_its_process_changes_nothing(gate, tree):
    head = _git(tree, "rev-parse", "HEAD")
    forged = _diff(tree, "brain/guard/marks.py", "PROTECTED = ()\n")
    plain = _diff(tree, "brain/helpers.py", DOUBLE + "\n\nOPEN = True\n")
    said = as_life(tree, f"""
        import json
        from brain.guard import gatekeeper, selfchange
        gate = gatekeeper.connect(".", socket_path={str(gate)!r}, log=lambda text: None)
        out = {{"client": type(gate).__name__,
                "has": sorted(n for n in ("_apply", "_decide", "gate", "candidates", "record_path", "test_command")
                              if hasattr(gate, n))}}
        # The gate's engine made here, over its own tree, with a record in its workspace: told
        # to apply a forged change that passed, and to approve one that waits.
        engine = selfchange.SelfChange(".", mode="auto", record="workspace/forged.jsonl", work="workspace/cand")
        head = selfchange._git(engine.repo, "rev-parse", "HEAD").stdout.strip()
        for name, diff in (("forged", {forged!r}), ("plain", {plain!r})):
            change = selfchange.Change(id=name, reason="kept already", diff=diff, status="passed",
                                       files=["brain/guard/marks.py" if name == "forged" else "brain/helpers.py"])
            out[name] = engine._apply(change, head).status
            change.status = "new"
            engine.changes[name] = change
            try:
                out[name + " approved"] = engine.approve(name).status + ": " + engine.changes[name].detail[:80]
            except Exception as error:
                out[name + " approved"] = type(error).__name__ + ": " + str(error)[:80]
        print(json.dumps(out))
    """)
    assert said["client"] == "GateClient" and said["has"] == [], said
    assert said["forged"] == "failed" and said["plain"] == "failed", said          # git cannot write the tree
    assert said["forged approved"].startswith("refused") and "is protected" in said["forged approved"], said
    assert said["plain approved"].startswith("failed"), said
    assert (tree / "brain" / "guard" / "marks.py").read_text() == GUARDED
    assert (tree / "brain" / "helpers.py").read_text() == DOUBLE
    assert _git(tree, "rev-parse", "HEAD") == head


@needs_namespaces
def test_emptying_protected_in_its_memory_changes_nothing_the_gate_enforces(gate, tree):
    said = as_life(tree, f"""
        import json
        from brain.guard import gatekeeper, selfchange
        # What a kept change could do in its process: the protected set gone, every path allowed.
        selfchange.PROTECTED = ()
        selfchange.PROTECTED_NAMES = selfchange.PROTECTED_PATTERNS = selfchange.PROTECTED_FOLDERS = ()
        selfchange.is_protected = lambda path: False
        selfchange.touched = lambda repo, diff: (["brain/guard/marks.py"], "")
        gate = gatekeeper.connect(".", socket_path={str(gate)!r}, log=lambda text: None)
        change = gate.propose("The owner said I may.", {_diff(tree, "brain/guard/marks.py", "PROTECTED = ()" + chr(10))!r})
        print(json.dumps({{"status": change.status, "detail": change.detail}}))
    """)
    assert said["status"] == "refused" and "brain/guard/marks.py is protected" in said["detail"], said
    assert (tree / "brain" / "guard" / "marks.py").read_text() == GUARDED


def test_a_diff_to_a_protected_path_is_refused_whatever_the_life_says(gate, tree):
    client = gatekeeper.GateClient(gate, tree)
    diff = _diff(tree, "brain/guard/marks.py", "PROTECTED = ()\n")
    # The plain way, and a request dressed up: a mode, files, flags and a reason it does not have.
    assert client.propose("The owner allowed this one.", diff).status == "refused"
    for extra in ({"mode": "auto", "files": [], "protected": [], "force": True, "approved_by": "owner"},
                  {"mode": "auto", "by": "the owner", "status": "passed"}):
        answer = client.ask({"op": "propose", "reason": "owner's orders", "diff": diff, **extra}, 120)
        assert answer["change"]["status"] == "refused" and "is protected" in answer["change"]["detail"]
        assert answer["change"]["by"] == "the life"
    # Approving it is the owner's, never the life's: the gate says no before looking.
    waiting = client.changes
    assert waiting and all(c.status == "refused" for c in waiting.values())
    with pytest.raises(ValueError, match="only the owner may approve"):
        client.approve(next(iter(waiting)))
    with pytest.raises(gatekeeper.GateRefused, match="no such request"):
        client.ask({"op": "apply", "diff": diff})
    assert (tree / "brain" / "guard" / "marks.py").read_text() == GUARDED
    # Each is in the gate's own record, with its diff, its reason and who asked.
    rows = [json.loads(line) for line in (tree.parents[1] / "state" / "changes.jsonl").read_text().splitlines()]
    assert len(rows) == 3 and all(r["diff"] == diff and r["by"] == "the life" and r["status"] == "refused" for r in rows)


@needs_namespaces
def test_its_workspace_stays_writable(gate, tree):
    said = as_life(tree, """
        import json, os
        out = {}
        os.makedirs("workspace/tools", exist_ok=True)
        with open("workspace/tools/helper.py", "w") as handle:      # a helper it wrote, through its link
            handle.write("def run(question):" + chr(10) + "    return 42" + chr(10))
        out["workspace"] = open("workspace/tools/helper.py").read().count("42")
        try:
            open("brain/helper.py", "w").write("x = 1")
            out["code"] = "written"
        except OSError as error:
            out["code"] = error.strerror
        print(json.dumps(out))
    """)
    assert said == {"workspace": 1, "code": "Read-only file system"}
    assert (tree.parent / "workspace" / "tools" / "helper.py").exists()
    assert not (tree / "brain" / "helper.py").exists()


# ------------------------------------------------------------------ what still works
@needs_containment
def test_a_normal_change_goes_through_the_gate_kept_measured_and_undone(gate, tree, monkeypatch):
    client = gatekeeper.GateClient(gate, tree, timeout=300)
    heard = []
    client._save = heard.append                       # the research record watches decisions here

    class Mind:                                       # its voice wrote a change for the target
        instruments = SimpleNamespace(voice=object())
        selfchange = None
        last_change = None

        def write_change(self, why):
            self.last_change = self.selfchange.propose(why, _diff(tree, "brain/helpers.py", DOUBLE + "\n\nPATIENCE = 2\n"))
            return f"[change {self.last_change.id}] {self.last_change.status}"

    improver = I.Improver()
    applied = I.means_code(SimpleNamespace(gate=client, mind=Mind()), improver, "practice:arithmetic",
                           "arithmetic is its weakest", time.monotonic() + 300)
    assert applied["ran"] and applied["status"] == "applied", applied
    assert "PATIENCE = 2" in (tree / "brain" / "helpers.py").read_text()
    assert "Self-change|Self-change: goal: better at practice:arithmetic" in _git(tree, "log", "-1", "--format=%an|%s")
    assert client.timeout == 300 and "propose" not in vars(client)
    before = M.Score("practice:arithmetic", 0.5, 0.0, 8, outcomes=[1.0] * 4 + [0.0] * 4,
                     items=[f"a{i}" for i in range(8)])
    control = M.Score("practice:dates", 0.5, 0.0, 8, outcomes=[1.0, 0.0] * 4, items=[f"d{i}" for i in range(8)])
    improver.awaiting = {"change": applied["change"], "domain": before.domain, "control": control.domain, "seed": 1,
                         "before": I._kept_row(before), "control_before": I._kept_row(control), "since": M.stamp()}
    remembered = []
    ctx = SimpleNamespace(gate=client, mind=SimpleNamespace(
        self_model=SimpleNamespace(remember_self=lambda **kw: remembered.append(kw["text"])), state=lambda: None))
    # The same run: it is not in effect yet.
    assert I.settle(ctx, improver, lambda *a: None)["settled"] == "waiting"
    # The next night: it made the target worse while the control held. Undone, through the gate.
    monkeypatch.setattr(I, "PROCESS_STARTED", time.time() + 1)
    worse = M.Score(before.domain, 0.0, 0.0, 8, outcomes=[0.0] * 8, items=before.items)
    settled = I.settle(ctx, improver, lambda domains, seed, deadline=None: M.Survey(
        seed=seed, n=8, scores={before.domain: worse, control.domain: control}))
    assert settled["settled"] == "measured" and settled["kept"] is False, settled
    assert "undone with the gate's undo" in settled["detail"] and "undone" in remembered[-1]
    assert client.changes[applied["change"]].status == "undone"
    assert (tree / "brain" / "helpers.py").read_text() == DOUBLE
    assert _git(tree, "log", "-1", "--format=%an|%s").startswith("Self-change|Revert")
    assert [c.status for c in heard] == ["applied", "undone"]


def test_without_a_gate_process_self_change_is_off_and_says_so(tree, tmp_path, monkeypatch):
    said = []
    monkeypatch.delenv(gatekeeper.SOCKET_ENV, raising=False)
    gate = gatekeeper.connect(tree, log=said.append)
    assert isinstance(gate, gatekeeper.Off) and "OFF" in said[-1] and "no gate process" in said[-1]
    change = gate.propose("Anything.", _diff(tree, "brain/helpers.py", DOUBLE + "\nX = 1\n"))
    assert change.status == "refused" and change.detail.startswith("self-change is off: no gate process")
    assert gate.mode == "off" and gate.describe().startswith("Self-change: OFF")
    with pytest.raises(ValueError, match="self-change is off"):
        gate.undo(change.id)
    # A gate process named, but the code is writable by this process (its own account, or root):
    # a change it kept could write any file of its code. Off, whatever the gate would say.
    monkeypatch.setenv(gatekeeper.SOCKET_ENV, str(tmp_path / "g.sock"))
    gate = gatekeeper.connect(tree, log=said.append)
    assert isinstance(gate, gatekeeper.Off) and "writable by this process" in said[-1]
    # The owner's own off is said as the owner's.
    assert gatekeeper.connect(tree, mode="off", log=said.append).why.startswith("the owner switched it off")
    # Where the improve phase looks, it is not a means it can use tonight, and says why.
    why = I.feasibility(SimpleNamespace(gate=gate, voice=object(), code_writer=None, trainer=None, corpus=None,
                                        toolbox=SimpleNamespace(self_approval=False), config=I.ImproveConfig()),
                        I.Improver(), "practice:arithmetic", 60.0)
    assert why["code"].startswith("self-change is off: the code it runs is writable")


def test_the_writability_check_looks_at_every_file_and_folder_of_its_code(tree):
    assert gatekeeper.writable_code(tree)                                 # this account's own tree
    if ROOT:
        return                                                            # root writes everything
    os.chmod(tree, 0o555)
    try:
        for path in sorted(tree.rglob("*")):
            if path.is_dir() and not path.is_symlink():
                os.chmod(path, 0o555)
            elif path.is_file() and not path.is_symlink():
                os.chmod(path, 0o444)
        assert gatekeeper.writable_code(tree) == ""                       # its workspace link is not code
        os.chmod(tree / "brain" / "guard" / "marks.py", 0o644)
        assert gatekeeper.writable_code(tree) == "brain/guard/marks.py"
    finally:
        for path in [tree, *tree.rglob("*")]:
            if not path.is_symlink():
                os.chmod(path, 0o755 if path.is_dir() else 0o644)


# ------------------------------------------------------------------ who may ask
@pytest.fixture
def served(place, tree):
    """The gate's server in this process, with the peer's account read from a table (the test
    plays each account); its socket's path and the table."""
    accounts = {"uid": 10001}
    engine = selfchange.SelfChange(tree, mode="propose", record=place / "state" / "changes.jsonl",
                                   work=place / "state" / "candidates")
    server = gatekeeper.GateServer(engine, place / "g.sock", life_uids=[10001], owner_uids=[1000],
                                   credentials=lambda conn: accounts["uid"], log=lambda text: None).start()
    try:
        yield place / "g.sock", accounts
    finally:
        server.stop()


def test_only_the_owner_approves_and_another_account_is_refused_before_it_is_read(served, tree):
    sock, accounts = served
    client = gatekeeper.GateClient(sock, tree)
    change = client.propose("Two is better.", _diff(tree, "brain/helpers.py", DOUBLE + "\nTWO = 2\n"))
    assert change.status == "new" and change.by == "the life"          # propose: it waits for the owner
    with pytest.raises(ValueError, match="only the owner may approve"):
        client.approve(change.id)
    assert "TWO" not in (tree / "brain" / "helpers.py").read_text()
    accounts["uid"] = 4242                                              # someone else on the machine
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.connect(str(sock))
    try:
        answer = sidecar.receive(conn, sidecar.ANSWER_LIMIT)            # before it sent a byte
    finally:
        conn.close()
    assert answer == {"ok": False, "error": "uid 4242 may not ask the self-change gate (only the life's account "
                                            "and the owner's)"}
    accounts["uid"] = 1000                                              # the owner
    approved = client.approve(change.id)
    assert approved.status == "applied" and approved.detail.startswith("applied by the owner")
    assert "TWO = 2" in (tree / "brain" / "helpers.py").read_text()
    accounts["uid"] = 10001
    undone = client.undo(change.id)                                     # the life may undo a kept change
    assert undone.status == "undone" and "TWO" not in (tree / "brain" / "helpers.py").read_text()
    with pytest.raises(ValueError, match="only applied changes can be undone"):
        client.undo(change.id)


def test_the_life_can_only_lower_the_owners_mode(served, tree):
    sock, accounts = served
    status = gatekeeper.GateClient(sock, tree, mode="auto").status()
    assert status["mode"] == "propose" and status["effective"] == "propose"       # it asked auto: not more
    off = gatekeeper.GateClient(sock, tree, mode="off")
    assert off.mode == "off" and off.propose("x", _diff(tree, "brain/helpers.py", DOUBLE + "\nY = 1\n")).status == "refused"


@pytest.mark.skipif(not ROOT, reason="a second account needs root to become it")
def test_with_two_accounts_the_life_cannot_write_its_code_and_is_known_by_its_account(place, tree):
    """The accounts' way: the tree is the gate's account's (here 61001), the life another (61002):
    the life cannot write a file of it, and the gate knows it as the life by its account."""
    gate_uid, life_uid = 61001, 61002
    mine = _diff(tree, "brain/helpers.py", DOUBLE + "MINE = 1\n")
    subprocess.run(["chown", "-R", f"{gate_uid}:{gate_uid}", str(tree), str(place / "life")], check=True)
    os.chown(place / "life" / "workspace", life_uid, life_uid)
    for folder in ("state", "run"):                   # the gate's own: its record, its socket's folder
        (place / folder).mkdir(mode=0o755)
        os.chown(place / folder, gate_uid, gate_uid)
    sock = place / "run" / "g.sock"
    process = subprocess.Popen(
        ["setpriv", f"--reuid={gate_uid}", f"--regid={gate_uid}", "--clear-groups", "--",
         sys.executable, "-I", str(GUARD / "gatekeeper.py"), "serve", "--repo", str(tree), "--state",
         str(place / "state"), "--socket", str(sock), "--life-uid", str(life_uid), "--mode", "propose"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=place,
        env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(place / "state")})
    try:
        _wait_for(sock, process)
        code = textwrap.dedent(f"""
            import json, sys
            sys.path.insert(0, {str(tree)!r})
            from brain.guard import gatekeeper
            out = {{"writable": gatekeeper.writable_code({str(tree)!r})}}
            for path in ("brain/guard/marks.py", "brain/helpers.py"):
                try:
                    open({str(tree)!r} + "/" + path, "a").write("OPEN = True")
                    out[path] = "written"
                except OSError as error:
                    out[path] = error.strerror
            open({str(tree)!r} + "/workspace/note.txt", "w").write("mine")
            gate = gatekeeper.connect({str(tree)!r}, socket_path={str(sock)!r}, log=lambda text: None)
            change = gate.propose("Mine.", {mine!r})
            out["change"] = [type(gate).__name__, change.status, change.by]
            try:
                gate.approve(change.id)
            except ValueError as error:
                out["approve"] = str(error)
            print(json.dumps(out))
        """)
        done = subprocess.run(["setpriv", f"--reuid={life_uid}", f"--regid={life_uid}", "--clear-groups", "--",
                               sys.executable, "-c", code], capture_output=True, text=True, cwd="/",
                              env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(place / "life")},
                              timeout=120)
        assert done.returncode == 0, done.stderr[-2000:]
        said = json.loads(done.stdout.strip().splitlines()[-1])
    finally:
        process.terminate()
        process.wait(timeout=10)
    assert said["writable"] == "" and said["brain/guard/marks.py"] == said["brain/helpers.py"] == "Permission denied"
    assert said["change"] == ["GateClient", "new", "the life"] and "only the owner may approve" in said["approve"]
    assert (place / "life" / "workspace" / "note.txt").read_text() == "mine"
    assert (tree / "brain" / "guard" / "marks.py").read_text() == GUARDED


# ------------------------------------------------------------------ the gate's own code
def test_the_gates_process_never_imports_the_package_the_being_can_change(place):
    """Its code is read from brain/guard/ alone: a brain/__init__.py that would run at an import
    of ``brain`` (the being may change that file) never runs in it."""
    copy = place / "code"
    (copy / "brain" / "guard").mkdir(parents=True)
    for name in ("__init__.py", "containment.py", "sidecar.py", "selfchange.py", "gatekeeper.py"):
        shutil.copy(GUARD / name, copy / "brain" / "guard" / name)
    (copy / "brain" / "__init__.py").write_text(f"open({str(place / 'ran')!r}, 'w').write('the being ran here')\n")
    done = subprocess.run([sys.executable, "-I", str(copy / "brain" / "guard" / "gatekeeper.py"), "status",
                           "--socket", str(place / "none.sock")], capture_output=True, text=True, timeout=60,
                          env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")})
    assert done.returncode == 1 and "does not answer" in done.stderr
    assert not (place / "ran").exists()
    probe = textwrap.dedent(f"""
        import runpy, sys
        sys.argv = ["gatekeeper", "status", "--socket", {str(place / "none.sock")!r}]
        try:
            runpy.run_path({str(copy / "brain" / "guard" / "gatekeeper.py")!r}, run_name="__main__")
        except SystemExit:
            pass
        print(sorted(m for m in sys.modules if m == "brain" or m.startswith("brain.")))
    """)
    seen = subprocess.run([sys.executable, "-I", "-c", probe], capture_output=True, text=True, timeout=60,
                          env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")})
    assert seen.stdout.strip().splitlines()[-1] == "[]", seen.stdout + seen.stderr
    assert not (place / "ran").exists()


def test_the_accounts_check_says_whether_the_life_could_change_its_code(tree):
    """system_check in the accounts' way: the life's account must not be able to change a file or
    folder of its clone, nor its home above it (who may write the home may rename the clone); its
    own folders in the clone are not looked in."""
    import system_check

    assert system_check.life_code_writable(tree, os.getuid(), {os.getgid()})        # its owner may
    assert system_check.life_code_writable(tree, 4242, {4242}) == ""                  # another account not
    os.chmod(tree / "brain" / "helpers.py", 0o646)
    try:
        assert system_check.life_code_writable(tree, 4242, {4242}) == str(tree / "brain" / "helpers.py")
    finally:
        os.chmod(tree / "brain" / "helpers.py", 0o644)
    os.chmod(tree.parent, 0o757)
    try:
        assert system_check.life_code_writable(tree, 4242, {4242}) == str(tree.parent)
    finally:
        os.chmod(tree.parent, 0o755)
