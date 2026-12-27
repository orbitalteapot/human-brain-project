"""Self-change: it may rewrite its own code — through a gate it cannot rewrite.

The owner's decision is that the being may change its own code and helpers. This is how
that is done so that every change is tested, recorded and reversible, and so that the
things that make its self-knowledge *mean* something stay out of its reach.

**Where it runs.** In a process of its own, as an account of its own (``gatekeeper.py``):
the one account that may write the life's code, which the life reads and cannot write. The
life only sends it a change and reads back the verdict; nothing in the life's process applies
a change, and a change it kept cannot write its code itself (docs/self-change.md, "The gate's
own process").

**The path of a change.** A change is a unified diff, written by an instrument it
consults (as its replies are) for a reason it states — normally a goal it is failing
to make progress on. The gate then:

1. **Checks what it touches.** Only text files inside the repository; no renames onto
   protected paths, no symlinks, no mode changes, nothing in the protected set below.
2. **Applies it to a fresh copy** of the code (a git worktree at the current commit),
   never to the running code.
3. **Runs the whole test suite on the copy, contained** (``containment.py``): your
   files hidden, no network, nothing writable outside the copy, a time limit. The tests
   it is judged by are the existing ones, which it cannot edit; it may add its own
   under ``tests/self/``. The run is started by the gate's own code (``RUNNER``: isolated,
   so nothing the change adds shadows pytest or a library), which counts what was collected
   and how each test ended: a run that a test or the changed code ended early (``pytest.exit``,
   ``os._exit``), or that passed fewer tests than the code it changes passes (``_baseline``),
   is not a pass (``suite_verdict``). It runs in the change's own process, so it bounds a
   change that is careless, not one written to forge its own verdict: the protected set is
   what no change crosses.
4. **Keeps it or not.** In ``auto`` mode a change that passed is committed to the
   current branch under its own author (``Self-change``) with its reason and the gate's
   record, and runs from the next start. In ``propose`` mode it waits for you.
   Nothing is ever pushed.

**Autonomy needs containment.** ``auto`` only takes effect where containment holds
(``containment.choose()``): here (in the gate's own process), where its probe holds; else, in the
containers, in the gate container (``sidecar.py``), where that one answers and its own probe holds.
Elsewhere the gate would have to run code nobody read with your permissions, so the change
waits for you instead and says why.

**What it cannot change** (``PROTECTED``) — not because it might be clumsy, but
because a self that can edit these can make any claim about itself true:

* this gate and the containment it relies on, and the tool sandbox and its approval
  rules (``tools.py``) — or the gate is advisory;
* how it is measured — ``brain/eval/``, ``selfcheck.py``, the existing tests, the
  interoceptive monitor that turns its state into numbers, and the scores of its
  self-knowledge the evaluators import (AUROC, calibration, Brier: ``metacognition.py``)
  — or it could pass its own tests by changing them, and report feelings by fiat;
* the device layer — enrolment, keys, the distributed and region-parallel code — which
  holds the keys to your other machines;
* how much it may grow (``brain/growth/``): the measured memory budget, the growth
  operations that refuse past it, and the owner's growth plan;
* its isolation — ``brain/hub.py``, which reads every borrowed model from the cache
  with the hub offline, and ``scripts/fetch_models.py``, the one download;
* what keeps people safe when it lives in a robot — the hard safety layer
  (``world/robot/safety.py``) and the owner's limits (``world/robot/safety.toml``);
* what keeps it safe online — its computer's read-only web gateway, the sanitiser that
  strips names before a look-up leaves the house, the blocklist and their units
  (``ONLINE``); its own look-up tool (``brain/agency/computer.py``) is its to change;
* checkpoint saving, the version control directory, and data.

**Undo** is ``undo(change_id)``: a revert commit, also under ``Self-change``, so the
history shows both; the life's night asks the gate's process for it, as the owner does
(``python -m brain.guard.gatekeeper undo ID``, ``./hbp changes undo ID``). The gate's process
does not run the being's code, so it answers even when a change broke the life's next start;
where it is not running, the gate's own account can undo one straight on its record
(``python -m brain.guard.selfchange undo ID --repo TREE --state DIR``).
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from . import containment

#: Its computer's door to the internet and what guards it (``protection_reason``: "it
#: keeps it safe online").
ONLINE: Tuple[str, ...] = (
    "world/web_gateway.py",
    "world/web_privacy.py",
    "world/web_remote.py",
    "world/web-blocklist.txt",
    "deploy/web-gateway.toml.example",
    "deploy/searxng/",
    "deploy/systemd/system/hbp-web-gateway.service",
    "deploy/systemd/system/hbp-web-names.service",
    "deploy/systemd/system/hbp-web-names.path",
)

PROTECTED: Tuple[str, ...] = (
    "brain/guard/",
    "brain/agency/tools.py",
    "brain/eval/",
    "brain/research/",            # the research record and the researchers' tools
    "research/",                  # the record itself
    "protocols/",                 # what researchers do with it, and the daily battery
    "studies/",                   # the preregistered plans its measures are judged by
    "experiments/",               # forks of it and their records
    "scripts/enrol_owner.py",     # enrols researchers' voices and faces, under their consent
    "scripts/measure_faces.py",   # decides whether its eyes' encoder knows the household's faces
    "scripts/lesion_study.py",    # which part of its brain does which job (brain/eval/lesions.py)
    "scripts/objective_audit.py",  # what each training objective asks of each part (brain/eval/objectives.py)
    # Whether it is still itself after it grew, moved or changed its senses: the continuity
    # battery (brain/eval/continuity_of_self.py, under brain/eval/ with the other measures of the
    # self), the script that measures what an ordinary night changes, and its nights' record
    # beside its checkpoint (checkpoints/). A self that could edit these could pass its own
    # growth past what an ordinary night changes, or set the bar its growth is judged by.
    "brain/eval/continuity_of_self.py",
    "scripts/measure_continuity.py",
    # Who may reach its page and approve its tools: the owner's page token, the home-network
    # and origin checks (docs/security-review.md M10). A self that could edit these could
    # open the page that approves its own tools.
    "brain/interface/server.py",
    "brain/interface/static/",
    "selfcheck.py",
    "tests/",
    "conftest.py",
    "pytest.ini",
    "pyproject.toml",
    "setup.cfg",
    "brain/selfhood/interoception.py",
    # The scores the evaluators (brain/eval/) judge its self-knowledge by — AUROC, calibration
    # error, Brier score, the meta-ratio — live here with the confidence head they score.
    "brain/selfhood/metacognition.py",
    "brain/distributed/",
    "brain/regionparallel/",
    # How much it may grow, and growing: the measured memory budget, the growth operations
    # that refuse past it, and the owner's growth plan (brain/growth/). A self that could
    # edit these could grow itself past its machine.
    "brain/growth/",
    "brain/remote.py",
    "brain/regions/frozen.py",
    "brain/regions/sources.py",
    "brain/checkpoint.py",
    # Its isolation: the one door to the hub, and the one script that downloads.
    "brain/hub.py",
    "scripts/fetch_models.py",
    # Its reality: the world, the people in it, and the contract between them and it.
    "world/",
    # What keeps people safe when it has a robot body: the hard safety layer between the
    # bridge and the robot, and the owner's limits for it (inside world/ as well; named
    # so that the reason given is the plain one).
    "world/robot/safety.py",
    "world/robot/safety.toml",
    "world/robot/serve.py",       # the robot role: the bridge and its safety layer, refused without an e-stop
    "deploy/compose.robot.yaml",
    "deploy/container/robot_health.py",
    # What keeps it safe online (docs/computer.md): its computer's read-only web gateway, the
    # sanitiser that strips names before a look-up leaves the house, the blocklist, and the
    # units and settings that run them (inside world/ and deploy/ as well; named so that the
    # reason given is the plain one). Its own look-up tool (brain/agency/computer.py) stays
    # its to change: what it can reach is the gateway's to decide.
    *ONLINE,
    # What it perceives and what counts as reward: the relay of its senses and acts, how
    # its senses are encoded, what it is rewarded for, and the caregiver of its infancy.
    # A self that could edit these could make food appear, forge what it sees, or pay
    # itself for nothing.
    "live_in_world.py",
    "run_life.py",
    "brain/embodiment/",          # the body's interface to the world, its rewards, its caregiver
    # Friendship (docs/friendship.md): what its bonds are learned from, and the empathic
    # reward — a self that edited these could decide whom it likes, or pay itself for a
    # friend's smile it never saw.
    "brain/selfhood/bonds.py",
    "brain/selfhood/empathy.py",
    # The guards of its nights: what was forgotten, when the night ends, what practice
    # counts as right.
    "brain/agency/sleep.py",
    "brain/agency/night.py",
    "brain/agency/practice.py",
    "night.py",
    # Its training trips (docs/trips.md): what of it leaves the house, whose voice and face stay
    # home by their consent, the checks that it came back whole, and its stretch's clock.
    "brain/trip.py",
    # How it is managed (docs/setup.md, "The owner's console"): the console's manager and the
    # machines' agents run as the owner, and the placement plan says where every part of it runs.
    "brain/console/",
    "brain/placement.py",
    "system_check.py",
    "deploy/",                    # what starts its life and when its night runs
    "hbp",                        # the owner's one command for the containers (deploy/compose.yaml)
    ".dockerignore",
    ".git",
    ".github/",
    ".claude/",
    "workspace/",
    "checkpoints/",
    "corpora/",
    "data/",
)
#: The owner's toolchain, wherever it is in the tree: what installs packages, configures
#: git, runs in the owner's shell or editor, decides how the tests are collected (a
#: ``conftest.py`` anywhere under ``tests/`` is loaded with the tests that judge it), or
#: instructs the owner's coding assistants (their instruction files are upper-case
#: ``*.md``, like ``AGENTS.md``; the owner's ``README.md`` is the owner's too). None of it
#: is its own code, and a change to it reaches past the gate.
PROTECTED_NAMES: Tuple[str, ...] = (
    "conftest.py", "pytest.ini", "tox.ini", "noxfile.py", "setup.py", "setup.cfg", "pyproject.toml",
    "Makefile", "makefile", "GNUmakefile", "sitecustomize.py", "usercustomize.py",
    ".gitattributes", ".gitmodules", ".gitignore", ".envrc", ".pre-commit-config.yaml")
PROTECTED_PATTERNS: Tuple[str, ...] = ("requirements*.txt", "constraints*.txt", "*.pth", "[A-Z]*.md")
PROTECTED_FOLDERS: Tuple[str, ...] = (".git", ".github", ".vscode", ".idea", ".devcontainer")
#: A path it may name: plain ASCII, no quotes, backslashes, spaces or control characters
#: (git quotes any other name in its listings, and a quoted name would not match the
#: protected set).
PLAIN_PATH = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._+@=-]*(/[A-Za-z0-9_.][A-Za-z0-9._+@=-]*)*")
OWN_TESTS = "tests/self/"           # the one place under tests/ it may add files
AUTHOR = "Self-change <self-change@brain.local>"
MODES = ("auto", "propose", "off")


@dataclass
class Change:
    """One proposed change and what became of it: its reason and diff, the files it touches,
    its status (``new`` waiting for the owner, ``refused``, ``failed``, ``passed``,
    ``applied`` or ``undone``), the gate's detail, the tail of the contained test run, the
    commit it became, and who asked for it."""

    id: str
    reason: str
    diff: str
    files: List[str] = field(default_factory=list)
    status: str = "new"               # new | refused | failed | passed | applied | undone
    detail: str = ""
    tests: str = ""                   # the tail of the contained test run
    commit: str = ""
    created: float = field(default_factory=time.time)
    decided: float = 0.0
    by: str = ""                      # who asked: "the life", "the owner" (the gate process says)


#: The suite's run as the gate starts it, from its own code, never the tree's (``suite_argv``):
#: ``python -I -B -c RUNNER NONCE ARGS...``. Isolated (``-I``): no path the change wrote is searched
#: before pytest and every installed library are imported and found (the box's own packages are
#: searched after them, so a ``pytest.py`` or ``numpy.py`` it adds shadows nothing). Its own
#: plugin counts what the run collected and how each test ended, and says so in one line tagged
#: with this run's nonce, on the output the run began with, at the session's end: a run a test or
#: the changed code ended early (``pytest.exit``, ``os._exit``) says no such line, or says fewer
#: tests ended than were collected (``suite_verdict``).
RUNNER = r"""
import json, os, sys
nonce = sys.argv.pop(1)
out = os.dup(1)
import pytest
sys.path.append(os.getcwd())


class GatePlugin:
    def __init__(self):
        self.collected, self.ended = [], {}

    def pytest_collection_finish(self, session):
        self.collected = [item.nodeid for item in session.items]

    def pytest_runtest_logreport(self, report):
        if report.failed:
            self.ended[report.nodeid] = "failed"
        elif report.skipped and self.ended.get(report.nodeid) != "failed":
            self.ended[report.nodeid] = "skipped"
        elif report.when == "call" and report.passed and report.nodeid not in self.ended:
            self.ended[report.nodeid] = "passed"

    def pytest_sessionfinish(self, session, exitstatus):
        ended = [self.ended[n] for n in self.collected if n in self.ended]
        said = {"collected": len(self.collected), "ended": len(ended), "exitstatus": int(exitstatus),
                **{k: ended.count(k) for k in ("passed", "failed", "skipped")}}
        os.write(out, ("\nGATE-SUITE " + nonce + " " + json.dumps(said) + "\n").encode())


sys.exit(int(pytest.main(sys.argv[1:], plugins=[GatePlugin()])))
"""
SUITE_LINE = "GATE-SUITE "
#: A run the gate makes by day, beside the life: at the lowest priority.
LOW_PRIORITY = ("nice", "-n", "19")
#: Where the gate keeps, by commit, what the unchanged tree's suite passed (``_baseline``).
BASELINES = "baselines.json"


#: What the gate's git never does, whatever the repository's own settings say: run a hook
#: (``post-checkout`` runs on ``worktree add``, ``post-commit`` even with ``--no-verify``) or
#: a file-system monitor command. Both are programs named by files in the tree it guards.
GIT_SAFE = ("-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false")


def _git(repo: Path, *args: str, input: Optional[str] = None, check: bool = True,
         env: Optional[Dict[str, str]] = None) -> subprocess.CompletedProcess:
    """``git -C repo ARGS`` with ``GIT_SAFE``, its output as text."""
    full_env = dict(os.environ)
    full_env.update(env or {})
    return subprocess.run(["git", *GIT_SAFE, "-C", str(repo), *args], input=input, text=True,
                          capture_output=True, check=check, env=full_env)


def stricter(mode: str, other: Optional[str]) -> str:
    """The stricter of two modes (``off`` before ``propose`` before ``auto``); ``other`` None or
    empty: ``mode``. What the life asks for can only lower what the owner set."""
    if not other:
        return mode
    if other not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    return max(mode, other, key=MODES.index)


def is_protected(path: str) -> bool:
    """Whether the change may not touch ``path`` (relative to the repository): a
    protected name, pattern or folder anywhere in it, or a path under ``PROTECTED``. Its
    own tests under ``tests/self/`` are the one exception inside ``tests/`` (their
    ``conftest`` is not)."""
    while path.startswith("./"):
        path = path[2:]
    parts = path.split("/")
    name = parts[-1]
    if name in PROTECTED_NAMES or any(fnmatch.fnmatchcase(name, pattern) for pattern in PROTECTED_PATTERNS) \
            or any(part in PROTECTED_FOLDERS for part in parts):
        return True
    if path.startswith(OWN_TESTS) and not path.startswith(OWN_TESTS + "conftest"):
        return False
    return any(path == p.rstrip("/") or path.startswith(p if p.endswith("/") else p + "/")
               or path == p for p in PROTECTED)


def touched(repo: Path, diff: str) -> Tuple[List[str], str]:
    """The paths a diff touches, or a reason to refuse it outright.

    The paths are read from ``git apply --numstat -z``, which lists them as they are: the
    plain listing quotes a name with any unusual character (``"world/\\303\\251.py"``),
    and a quoted name would not match the protected set. A name that is not plain ASCII
    (``PLAIN_PATH``) is refused outright."""
    try:
        check = _git(repo, "apply", "--numstat", "-z", "-", input=diff, check=False)
        summary = _git(repo, "apply", "--summary", "-", input=diff, check=False)
    except UnicodeDecodeError:
        return [], "a path in the patch is not UTF-8 text"
    if check.returncode != 0 or summary.returncode != 0:
        return [], f"not a patch git can read: {(check.stderr or summary.stderr).strip()[:200]}"
    paths: List[str] = []
    records = check.stdout.split("\0")
    at = 0
    while at < len(records):
        record = records[at]
        at += 1
        if not record.strip():
            continue
        parts = record.split("\t")
        if len(parts) != 3:
            return [], f"an unexpected listing from git ({record[:80]!r})"
        added, removed, name = parts
        if name == "":                                   # -z: a rename or copy, src and dst follow
            return [], f"renames are not allowed ({' => '.join(records[at:at + 2])})"
        if added == "-" or removed == "-":
            return [], f"binary change to {name}"
        paths.append(name)
    for line in summary.stdout.splitlines():
        if line.strip().startswith(("mode change", "rename", "copy")):
            return [], f"mode changes, renames and copies are not allowed ({line.strip()})"
        if "mode 120000" in line:
            return [], "symlinks are not allowed"
        if "mode 160000" in line:
            return [], "submodules are not allowed"
    if not paths:
        return [], "the patch changes nothing"
    for name in paths:
        if name.startswith("/") or ".." in Path(name).parts:
            return [], f"{name} is outside its code"
        if not PLAIN_PATH.fullmatch(name):
            return [], f"{name!r} is not a plain path (ASCII letters, digits, . _ - + @ = and /)"
        if is_protected(name):
            return [], f"{name} is protected: {protection_reason(name)}"
    return paths, ""


def protection_reason(path: str) -> str:
    """Why ``path`` is protected, in words for the refusal it is given."""
    if path.startswith(("world/robot/safety", "world/robot/serve", "deploy/compose.robot",
                        "deploy/container/robot_health")):
        return "it keeps people safe"
    if any(path == p.rstrip("/") or path.startswith(p) for p in ONLINE):
        return "it keeps it safe online"
    name = path.split("/")[-1]
    if name in PROTECTED_NAMES or any(fnmatch.fnmatchcase(name, pattern) for pattern in PROTECTED_PATTERNS) \
            or any(part in PROTECTED_FOLDERS for part in path.split("/")):
        if name == "conftest.py" or path.startswith("tests/"):
            return "it is how it is measured"
        return "it is the owner's toolchain (packages, git, the owner's shell, editor and assistants)"
    if path.startswith("world/"):
        return "it is the world and the people in it, not itself"
    if path.startswith(("live_in_world", "run_life", "brain/embodiment/")):
        return "it decides what it perceives and what counts as reward"
    if path.startswith(("brain/agency/sleep", "brain/agency/night", "night.py",
                        "brain/agency/practice", "system_check", "deploy/")):
        return "it guards its nights and scores its practice"
    if path.startswith(("brain/eval/", "tests/", "selfcheck.py", "brain/selfhood/interoception",
                        "brain/selfhood/metacognition", "brain/research/", "research/", "protocols/", "studies/", "experiments/",
                        "scripts/measure_faces", "scripts/lesion_study", "scripts/measure_continuity")):
        return "it is how it is measured"
    if path.startswith(("brain/guard/", "brain/agency/tools")):
        return "it is the gate and the sandbox"
    if path.startswith("scripts/enrol_owner"):
        return "it enrols people's voices and faces, under their consent"
    if path.startswith(("brain/interface/server", "brain/interface/static/")):
        return "it decides who may reach its page and approve its tools"
    if path.startswith(("brain/hub", "scripts/fetch_models")):
        return "it keeps it isolated from the internet"
    if path.startswith(("brain/distributed", "brain/regionparallel", "brain/remote",
                        "brain/regions/frozen", "brain/regions/sources")):
        return "it holds the keys to your other machines"
    return "it is the owner's"


def pytest_args(command: Sequence[str]) -> Optional[List[str]]:
    """The arguments to pytest of a test command that runs it as a module (``python ... -m pytest
    ARGS``), or None for any other command (a trial's own check: judged by its exit status)."""
    words = list(command)
    for at in range(len(words) - 1):
        if words[at] == "-m" and words[at + 1] == "pytest":
            return words[at + 2:]
    return None


def suite_argv(args: Sequence[str], nonce: str, python: str = sys.executable) -> List[str]:
    """The suite's run with pytest's ``args``, as the gate starts it (``RUNNER``)."""
    return [python, "-I", "-B", "-c", RUNNER, nonce, *args]


def suite_summary(output: str, nonce: str) -> Optional[Dict[str, int]]:
    """What the runner said of its session in ``output`` (its last line tagged with ``nonce``), or
    None when it said nothing (the run was ended before its session's end)."""
    tag = f"{SUITE_LINE}{nonce} "
    for line in reversed((output or "").splitlines()):
        if line.startswith(tag):
            try:
                said = json.loads(line[len(tag):])
            except ValueError:
                return None
            if isinstance(said, dict) and all(isinstance(said.get(k), int) for k in
                                              ("collected", "ended", "exitstatus", "passed", "failed", "skipped")):
                return said
            return None
    return None


def suite_verdict(returncode: int, output: str, nonce: str, baseline: Optional[int] = None) -> str:
    """Why a run of the suite does not count as passed ("" when it does): it said nothing of its
    session (ended early: ``os._exit``, a crash); it ended fewer tests than it collected (ended
    early: ``pytest.exit``); a test failed or pytest did not end well; or it passed fewer tests
    than ``baseline``, what the unchanged tree's suite passed (tests made to skip, or gone)."""
    said = suite_summary(output, nonce)
    if said is None:
        return "the test run ended before its session did (it said nothing of it): it is not a pass"
    if said["ended"] < said["collected"]:
        return (f"the test run ended after {said['ended']} of the {said['collected']} tests it collected "
                f"(something ended it early): it is not a pass")
    if said["failed"] or said["exitstatus"] != 0 or returncode != 0:
        return f"the tests failed on the changed code ({said['failed']} failed, exit {said['exitstatus']})"
    if baseline is not None and said["passed"] < baseline:
        return (f"the changed code passed {said['passed']} tests, fewer than the {baseline} the code it "
                f"changes passes (tests skipped, or gone): it is not a pass")
    return ""


class SelfChange:
    """The gate's engine, with a record of every change it has seen.

    It runs in the gate's own process (``gatekeeper.py``), as an account of its own that may
    write the tree it guards: the life only sends it a diff and reads back the verdict. Made
    in any other process it judges a tree that process can write, so it guards nothing; the
    tests and the owner's tools use it directly on trees of their own. ``record`` and
    ``work`` (where each candidate is tested) are the gate's own folders there, never in the
    tree it guards."""

    def __init__(self, repo: Union[str, Path], mode: str = "auto",
                 record: Optional[Union[str, Path]] = None, timeout: float = 3600.0,
                 test_command: Optional[Sequence[str]] = None, work: Optional[Union[str, Path]] = None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.repo = Path(repo).resolve()
        self.mode = mode
        self.timeout = timeout
        self.record_path = Path(record) if record else self.repo / "workspace" / "self" / "changes.jsonl"
        self.candidates = Path(work) if work else self.repo / "workspace" / "self" / "candidates"
        self.test_command = list(test_command) if test_command else [
            sys.executable, "-E", "-s", "-m", "pytest", "tests", "-q", "-x", "-p", "no:cacheprovider"]
        self.changes: Dict[str, Change] = {}
        self._load()

    # ------------------------------------------------------------- record
    def _load(self) -> None:
        """Every change in the record, the newest row of each (a row a newer version of this
        code wrote with fields it does not know keeps the ones it does). A row a power cut left
        cut short is not one: it is skipped, never a gate that cannot start."""
        if self.record_path.exists():
            known = set(Change.__dataclass_fields__)
            for line in self.record_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    change = Change(**{k: v for k, v in row.items() if k in known})
                except (ValueError, TypeError, AttributeError):
                    continue
                if isinstance(change.id, str):
                    self.changes[change.id] = change

    def reload(self) -> None:
        """The record read again: what the owner's command line decided meanwhile is seen."""
        self.changes = {}
        self._load()

    def _save(self, change: Change) -> None:
        """One row more in the record, on a line of its own (after a row a power cut left cut
        short, a new line first: never glued to it), flushed to disk."""
        self.changes[change.id] = change
        self.record_path.parent.mkdir(parents=True, exist_ok=True)
        with self.record_path.open("a+b") as handle:
            size, cut = handle.seek(0, os.SEEK_END), False
            if size:
                handle.seek(size - 1)
                cut = handle.read(1) != b"\n"
            handle.write((b"\n" if cut else b"") + (json.dumps(asdict(change)) + "\n").encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())

    def effective_mode(self, asked: Optional[str] = None) -> Tuple[str, str]:
        """The mode the gate acts in right now and why, when that is not the owner's:
        ``auto`` falls back to ``propose`` where containment does not hold. ``asked``: a
        stricter mode the one asking wants (it can only lower the owner's)."""
        mode, why, _where = self._mode_and_where(asked)
        return mode, why

    def _mode_and_where(self, asked: Optional[str] = None) -> Tuple[str, str, Optional[containment.Where]]:
        """The mode it acts in, why when that is not the owner's, and where a test run goes."""
        mode = stricter(self.mode, asked)
        if mode != "auto":
            return mode, "", None
        where = containment.choose()
        if not where:
            return "propose", f"containment is not available on this machine ({where.why}), so changes wait for you", None
        return "auto", "", where

    # --------------------------------------------------------------- gate
    def propose(self, reason: str, diff: str, mode: Optional[str] = None, timeout: Optional[float] = None,
                by: str = "") -> Change:
        """Run a change through the gate. Returns it with its status and the evidence.
        ``mode``: a stricter mode than the owner's for this change (``propose``: it waits);
        ``timeout``: less time for its tests than the gate's own limit; ``by``: who asked."""
        if not diff.endswith("\n"):
            diff += "\n"
        change = Change(id=uuid.uuid4().hex[:10], reason=reason.strip()[:2000], diff=diff, by=by)
        limit = self.timeout if timeout is None else max(min(float(timeout), self.timeout), 1.0)
        if stricter(self.mode, mode) == "off":
            return self._decide(change, "refused", "self-change is switched off by the owner"
                                if self.mode == "off" else "self-change is switched off for this change")
        files, refusal = touched(self.repo, diff)
        change.files = files
        if refusal:
            return self._decide(change, "refused", refusal)

        head = _git(self.repo, "rev-parse", "HEAD").stdout.strip()
        where = self.candidates / change.id
        where.parent.mkdir(parents=True, exist_ok=True)
        _git(self.repo, "worktree", "add", "--detach", str(where), head)
        try:
            applied = _git(where, "apply", "--whitespace=nowarn", "-", input=diff, check=False)
            if applied.returncode != 0:
                return self._decide(change, "refused", f"does not apply: {applied.stderr.strip()[:300]}")
            mode, why, contained = self._mode_and_where(mode)
            if mode == "auto" and contained is not None:
                suite = pytest_args(self.test_command)
                baseline: Optional[int] = None
                try:
                    if suite is not None:
                        # What the code it changes passes, as it is: the changed code must pass as many.
                        baseline, problem = self._baseline(head, contained, suite, limit)
                        if baseline is None:
                            change.detail = f"{problem}, so it waits for you"
                            return self._decide(change, "new", change.detail)
                    result, nonce = self._run_suite(contained, where, suite, limit)
                except containment.Unavailable as error:
                    change.detail = f"the {contained.place} could not take the test run ({error}), so it waits for you"
                    return self._decide(change, "new", change.detail)
                change.tests = (result.stdout + "\n" + result.stderr)[-3000:]
                if result.timed_out:
                    return self._decide(change, "failed", f"the tests did not finish in {limit:.0f} s")
                if suite is not None:
                    problem = suite_verdict(result.returncode, result.stdout, nonce, baseline)
                    if problem:
                        return self._decide(change, "failed", problem)
                elif result.returncode != 0:
                    return self._decide(change, "failed", "the tests failed on the changed code")
                change.detail = ("passed the whole test suite, contained"
                                 + (" in the gate container" if contained.place == containment.GATE else "")
                                 + f" (against {head[:10]})")
                change.status = "passed"
                applied = self._apply(change, head)
                said = suite_summary(result.stdout, nonce) if suite is not None else None
                if applied.status == "applied" and said is not None:
                    self._keep_baseline(applied.commit, said["passed"])     # the tree it is now: as tested
                return applied
            change.detail = why or "waiting for the owner"
            return self._decide(change, "new", change.detail)
        finally:
            _git(self.repo, "worktree", "remove", "--force", str(where), check=False)
            shutil.rmtree(where, ignore_errors=True)

    def _run_suite(self, contained: "containment.Where", box: Path, suite: Optional[List[str]],
                   limit: float, low: bool = False) -> Tuple["containment.Contained", str]:
        """The test run on ``box``, contained where ``contained`` says: the suite with pytest's
        ``suite`` arguments as the gate starts it (``suite_argv``, a fresh nonce), or the test
        command as it is (a trial's own check); ``low``: at the lowest priority (``nice``, by day,
        beside the life). The tree it guards and the gate's own record are hidden from it.
        Returns the run and its nonce."""
        nonce = uuid.uuid4().hex
        argv = suite_argv(suite, nonce, self.test_command[0]) if suite is not None else self.test_command
        argv = [*LOW_PRIORITY, *argv] if low else argv
        result = containment.run_in(
            contained, argv, box, hide=[self.repo, self.record_path.parent], timeout=limit,
            env={"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"},
            tmp_size="4g")
        return result, nonce

    def _baselines(self) -> Dict[str, Any]:
        """What the suite passed on each commit the gate knows (its state folder's ``BASELINES``)."""
        try:
            found = json.loads((self.record_path.parent / BASELINES).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return found if isinstance(found, dict) else {}

    def _keep_baseline(self, commit: str, passed: int) -> None:
        """Keep that the suite passed ``passed`` tests on ``commit`` (written whole, then renamed)."""
        kept = self._baselines()
        kept[commit] = {"passed": int(passed), "command": list(self.test_command)}
        path = self.record_path.parent / BASELINES
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_text(json.dumps(dict(list(kept.items())[-200:]), indent=1), encoding="utf-8")
        os.replace(temporary, path)

    def has_baseline(self, head: str) -> bool:
        """Whether what the suite passes on ``head`` is kept already (for this test command)."""
        known = self._baselines().get(head)
        return isinstance(known, dict) and known.get("command") == list(self.test_command) \
            and isinstance(known.get("passed"), int)

    def prepare_baseline(self, head: Optional[str] = None) -> str:
        """What the suite passes on ``head`` (default the tree's commit), run now at the lowest
        priority unless it is kept already: by day, after the owner's commit (``./hbp update``), so
        the night's first change is not tested twice (``gatekeeper.GateServer.baseline_now``).
        Says what it did ("kept", "made: N passed", or why not)."""
        head = head or _git(self.repo, "rev-parse", "HEAD").stdout.strip()
        if self.has_baseline(head):
            return "kept"
        suite = pytest_args(self.test_command)
        mode, why, contained = self._mode_and_where()
        if suite is None or mode != "auto" or contained is None:
            return f"not needed: {why or 'its changes are not tested by the suite here'}"
        try:
            passed, problem = self._baseline(head, contained, suite, self.timeout, low=True)
        except containment.Unavailable as error:
            return f"not made: {error}"
        return f"made: {passed} passed" if passed is not None else f"not made: {problem}"

    def _baseline(self, head: str, contained: "containment.Where", suite: List[str],
                  limit: float, low: bool = False) -> Tuple[Optional[int], str]:
        """How many tests the suite passes on ``head`` as it is: kept from an earlier run of the
        same command on it (a change the gate applied is that run; ``prepare_baseline``, by day),
        else run now on a fresh copy of it (``low``: at the lowest priority). ``(None, why)`` when
        it does not pass whole there (then no change can be judged against it)."""
        if self.has_baseline(head):
            return int(self._baselines()[head]["passed"]), ""
        where = self.candidates / f"baseline-{head[:12]}-{uuid.uuid4().hex[:6]}"
        where.parent.mkdir(parents=True, exist_ok=True)
        _git(self.repo, "worktree", "add", "--detach", str(where), head)
        try:
            result, nonce = self._run_suite(contained, where, suite, limit, low=low)
        finally:
            _git(self.repo, "worktree", "remove", "--force", str(where), check=False)
            shutil.rmtree(where, ignore_errors=True)
        problem = "" if not result.timed_out else "it did not finish"
        problem = problem or suite_verdict(result.returncode, result.stdout, nonce)
        if problem:
            return None, f"the code as it is does not pass its own tests here ({problem})"
        passed = suite_summary(result.stdout, nonce)["passed"]
        self._keep_baseline(head, passed)
        return passed, ""

    def _decide(self, change: Change, status: str, detail: str) -> Change:
        change.status, change.detail, change.decided = status, detail, time.time()
        self._save(change)
        return change

    def _apply(self, change: Change, gated_head: str) -> Change:
        """Commit a change that passed (or that the owner approved) to the live repository
        under the self-change author. Refused when the code moved since it was tested, or
        when the owner has uncommitted edits in its files; the change is applied to the index
        and committed with only its own files, never pushed."""
        head = _git(self.repo, "rev-parse", "HEAD").stdout.strip()
        if head != gated_head:
            return self._decide(change, "failed",
                                "the code moved while it was being tested; propose it again")
        dirty = _git(self.repo, "status", "--porcelain", "--", *change.files).stdout.strip()
        if dirty:
            return self._decide(change, "failed",
                                "the owner has uncommitted edits in those files; not overwriting them")
        applied = _git(self.repo, "apply", "--index", "--whitespace=nowarn", "-", input=change.diff, check=False)
        if applied.returncode != 0:
            return self._decide(change, "failed", f"did not apply to the live code: {applied.stderr[:200]}")
        message = (f"Self-change: {change.reason.splitlines()[0][:72] if change.reason else change.id}\n\n"
                   f"{change.reason}\n\nGate: {change.detail}\nSelf-Change-Id: {change.id}\n")
        name, email = AUTHOR[:-1].split(" <")
        _git(self.repo, "commit", "-q", "--no-verify", "-m", message, "--", *change.files,
             env={"GIT_AUTHOR_NAME": name, "GIT_AUTHOR_EMAIL": email,
                  "GIT_COMMITTER_NAME": name, "GIT_COMMITTER_EMAIL": email})
        change.commit = _git(self.repo, "rev-parse", "HEAD").stdout.strip()
        return self._decide(change, "applied", change.detail + "; committed, runs from the next start")

    # ------------------------------------------------------------- owner
    def pending(self) -> List[Change]:
        """The changes waiting for the owner."""
        return [c for c in self.changes.values() if c.status == "new"]

    def approve(self, change_id: str) -> Change:
        """The owner applies a waiting change (after reading it with ``show``). Its paths are
        checked again as when it was proposed: the record is a file, and a diff in it that
        touches the protected set is refused whoever approves it."""
        change = self.changes[change_id]
        if change.status != "new":
            raise ValueError(f"change {change_id} is {change.status}, not waiting")
        files, refusal = touched(self.repo, change.diff)
        if refusal:
            return self._decide(change, "refused", refusal)
        change.files = files
        head = _git(self.repo, "rev-parse", "HEAD").stdout.strip()
        change.detail = "applied by the owner"
        return self._apply(change, head)

    def undo(self, change_id: str) -> Change:
        """Revert an applied change with a new commit (``git revert``); ``ValueError`` for a
        change that was never applied, or whose commit is not one this gate made for it (its
        author, ``Self-Change-Id``: a record is a file, and one that names another commit, the
        owner's say, never gets it reverted), ``RuntimeError`` (with the revert aborted) when it
        does not revert cleanly."""
        change = self.changes[change_id]
        if change.status != "applied" or not change.commit:
            raise ValueError(f"change {change_id} is {change.status}; only applied changes can be undone")
        made = None
        if re.fullmatch(r"[0-9a-f]{7,64}", str(change.commit)):
            made = _git(self.repo, "show", "-s", "--format=%an <%ae>%n%B", str(change.commit), "--", check=False)
        if made is None or made.returncode != 0 or not made.stdout.startswith(AUTHOR + "\n") \
                or f"Self-Change-Id: {change.id}" not in made.stdout.splitlines():
            raise ValueError(f"change {change_id}'s commit {str(change.commit)[:12]!r} is not one the gate made "
                             f"for it: not reverted")
        name, email = AUTHOR[:-1].split(" <")
        env = {"GIT_AUTHOR_NAME": name, "GIT_AUTHOR_EMAIL": email,
               "GIT_COMMITTER_NAME": name, "GIT_COMMITTER_EMAIL": email}
        reverted = _git(self.repo, "revert", "--no-edit", change.commit, check=False, env=env)
        if reverted.returncode != 0:
            _git(self.repo, "revert", "--abort", check=False)
            raise RuntimeError(f"could not undo {change_id} cleanly: {reverted.stderr[:300]}")
        return self._decide(change, "undone", f"reverted {change.commit[:10]}")

    def describe(self, limit: int = 10) -> str:
        """The gate's mode and its last ``limit`` changes, one line each (and the detail of
        those refused, failed or waiting), for the owner."""
        mode, why, where = self._mode_and_where()
        if where is not None and where.place == containment.GATE:
            why = "its changes are tested in the gate container"
        lines = [f"Self-change: {mode}" + (f" ({why})" if why else "")]
        for change in sorted(self.changes.values(), key=lambda c: c.created)[-limit:]:
            lines.append(f"  {change.id}  {change.status:8s}  {', '.join(change.files)[:60]}  "
                         f"— {change.reason.splitlines()[0][:60] if change.reason else ''}")
            if change.status in ("refused", "failed", "new"):
                lines.append(f"              {change.detail[:110]}")
        return "\n".join(lines)


def editable_files(repo: Union[str, Path], limit: int = 200) -> List[Tuple[str, str]]:
    """The Python files it may change, each with the first line of its docstring. The life
    reads its code here, where it is another account's (the gate's) and read-only to it: git
    is told to trust the tree for this one listing (``safe.directory``)."""
    repo = Path(repo)
    trusted = str(repo.resolve())
    listed = _git(repo, "-c", f"safe.directory={trusted}", "ls-files", "*.py", check=False).stdout.splitlines()
    out: List[Tuple[str, str]] = []
    for path in sorted(listed):
        if is_protected(path):
            continue
        try:
            text = (repo / path).read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        summary = ""
        match = re.match(r'\s*(?:"""|\'\'\')\s*(.*)', text)
        if match:
            summary = match.group(1).strip().rstrip('"').rstrip("'")[:100]
        out.append((path, summary))
    return out[:limit]


DIFF = re.compile(r"```(?:diff|patch)?\s*\n(.*?)```", re.DOTALL)


def extract_diff(text: str) -> str:
    """The unified diff in an instrument's answer (fenced or bare)."""
    for block in DIFF.findall(text or ""):
        if "--- " in block and "+++ " in block:
            return block
    index = (text or "").find("--- ")
    return text[index:] if index >= 0 and "+++ " in text else ""


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m brain.guard.selfchange list | show ID | approve ID | undo ID``: the
    owner's review of the being's changes, straight on the gate's record (``--state``, required:
    the gate's own folder, never the life's workspace beside the tree) and the tree it guards, as the gate's own account (the one that may write the
    tree), for when the gate's process is not running; with it running, ``python -m
    brain.guard.gatekeeper`` (``./hbp changes``) asks it. Approving applies a waiting change as
    it is, its paths checked again."""
    import argparse

    parser = argparse.ArgumentParser(description="Review or undo the being's changes to its code.")
    parser.add_argument("action", choices=["list", "show", "approve", "undo"])
    parser.add_argument("change", nargs="?")
    parser.add_argument("--repo", default=".")
    # Never the default beside the tree: that is the life's workspace, which the life writes.
    parser.add_argument("--state", required=True,
                        help="the gate's own folder, its record in it (/var/lib/hbp-selfchange where it runs)")
    args = parser.parse_args(argv)
    state = Path(args.state)
    gate = SelfChange(args.repo, mode="propose", record=state / "changes.jsonl", work=state / "candidates")
    if args.action == "list":
        print(gate.describe(limit=50))
    elif args.action == "show":
        change = gate.changes[args.change]
        print(f"{change.id} [{change.status}] {change.reason}\n\n{change.diff}\n{change.detail}\n{change.tests[-1500:]}")
    elif args.action == "approve":
        print(gate.approve(args.change).detail)
    else:
        print(gate.undo(args.change).detail)
    return 0


if __name__ == "__main__":
    sys.exit(main())
