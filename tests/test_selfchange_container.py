"""The self-change gate's sandbox in the life's container, for real: run only with
HBP_DOCKER_TESTS=1 and a Docker daemon (DOCKER_HOST, or the default socket).

The life's service as ./hbp composes it for the Spark (deploy/compose.selfchange.yaml on, the
default), in a fresh container of its own (`./hbp as-life`), the CPU image:

* the gate finds its sandbox there (brain/guard/containment.py's probe holds), and a change to
  its code is tested contained (where the life's home is hidden) and kept by itself (auto:
  deploy/container/selfchange_trial.py, the rehearsal's check on the Spark);
* what Docker's default seccomp profile refuses stays refused (deploy/container/refused.py:
  keyctl, bpf, kexec_load, init_module, mounting outside a user namespace, ...);
* ./hbp check reads the profiles the life's container runs under;
* with the sandbox off (--no-self-change-sandbox, Docker's defaults), the probe fails and the
  same change waits for the owner (propose), with the reason.

AppArmor is tested where the machine has it (hbp-life must be loaded: ./hbp setup spark does
it as root); elsewhere Docker ignores the option and the seccomp profile is what is tested.

The image is built when it is missing (or HBP_DOCKER_BUILD=1), and again from the working tree
(--dirty) when its sandbox's code is not this checkout's: HBP_DOCKER_CA and
HBP_DOCKER_TORCH_INDEX as in tests/test_containers.py. Everything the test makes it removes
(project ``hbpsc``)."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(os.environ.get("HBP_DOCKER_TESTS") != "1" or shutil.which("docker") is None,
                                reason="the containers are tested with HBP_DOCKER_TESTS=1 and Docker")
PROJECT = "hbpsc"
#: Files of the image the sandbox runs from: the image must hold this checkout's.
SANDBOX_FILES = ("brain/guard/containment.py", "brain/guard/selfchange.py", "deploy/container/refused.py",
                 "deploy/container/selfchange_trial.py")
TRIAL = "/opt/hbp/code/deploy/container/selfchange_trial.py"



def _load_hbp():
    loader = importlib.machinery.SourceFileLoader("hbp_cli_selfchange", str(REPO / "hbp"))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def _docker(*argv, check=True, timeout=600):
    done = subprocess.run(["docker", *argv], capture_output=True, text=True, timeout=timeout)
    if check and done.returncode != 0:
        raise AssertionError(f"docker {' '.join(argv[:4])}: {done.stderr[-2000:]}")
    return done


class Life:
    def __init__(self, home: Path):
        self.home = home
        self.env = dict(os.environ, HBP_HOME=str(home))

    def hbp(self, *argv, check=True, timeout=1800) -> subprocess.CompletedProcess:
        done = subprocess.run([sys.executable, str(REPO / "hbp"), *argv], env=self.env, capture_output=True,
                              text=True, timeout=timeout)
        if check and done.returncode != 0:
            raise AssertionError(f"./hbp {' '.join(argv)}: {done.returncode}\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
        return done

    def setup(self, *extra):
        uid = os.getuid() or 1000
        torch_index = os.environ.get("HBP_DOCKER_TORCH_INDEX", "")
        self.hbp("setup", "spark", "--yes", "--no-build", "--cpu", "--project", PROJECT, "--owner-name",
                 "Kari Nordmann", "--owner-uid", f"{uid}:{uid}", "--world", "127.0.0.1", "--anchors", "",
                 "--address", "localhost", "--preset", "cpu", "--modalities", "text",
                 *(["--torch-index", torch_index] if torch_index else []), *extra)

    def as_life(self, *command, check=False) -> subprocess.CompletedProcess:
        return self.hbp("as-life", "--cwd", "/opt/hbp/code", "--", *command, check=check)

    def last_json(self, done: subprocess.CompletedProcess) -> dict:
        lines = [line for line in done.stdout.splitlines() if line.startswith("{")]
        assert lines, done.stdout[-2000:] + done.stderr[-2000:]
        return json.loads(lines[-1])


def _image(life: Life) -> None:
    extra = ["--ca-file", os.environ["HBP_DOCKER_CA"]] if os.environ.get("HBP_DOCKER_CA") else []
    if _docker("image", "inspect", "hbp:cpu", check=False).returncode or os.environ.get("HBP_DOCKER_BUILD") == "1":
        life.hbp("build", "--cpu", "--role", "spark", *extra, timeout=7200)
    stale = [path for path in SANDBOX_FILES
             if _docker("run", "--rm", "--entrypoint", "cat", "hbp:cpu", f"/opt/hbp/code/{path}", check=False).stdout
             != (REPO / path).read_text()]
    if stale:
        life.hbp("build", "--cpu", "--role", "spark", "--dirty", *extra, timeout=7200)


@pytest.fixture(scope="module")
def life(tmp_path_factory):
    life = Life(tmp_path_factory.mktemp("hbp-selfchange"))
    life.setup()
    _image(life)
    try:
        yield life
    finally:
        life.hbp("down", check=False, timeout=600)
        for container in _docker("ps", "-aq", "--filter", f"label=com.docker.compose.project={PROJECT}",
                                 check=False).stdout.split():
            _docker("rm", "-f", container, check=False)
        volumes = _docker("volume", "ls", "-q", "--filter", f"label=com.docker.compose.project={PROJECT}",
                          check=False).stdout.split()
        if volumes:
            _docker("volume", "rm", "-f", *volumes, check=False)


def test_the_gate_finds_its_sandbox_in_the_lifes_container_and_keeps_a_passing_change(life):
    verdict = life.last_json(life.as_life("python", "-m", "brain.guard.containment", "--json"))
    assert verdict["held"] is True, verdict
    done = life.as_life("python", TRIAL)
    result = life.last_json(done)
    assert done.returncode == 0 and result["mode"] == "auto", result
    assert result["status"] == "applied", result
    assert "passed the whole test suite, contained" in result["detail"], result
    assert result["log"].startswith("Self-change|Self-change: A triple of my own."), result


def test_what_dockers_default_refuses_stays_refused(life):
    done = life.as_life("python", "/opt/hbp/code/deploy/container/refused.py", "--json")
    refused = life.last_json(done)
    assert refused["refused_all"] is True, refused["results"]
    for name in ("keyctl", "bpf", "kexec_load", "init_module", "mount (outside a user namespace)",
                 "unshare (a UTS namespace in a user namespace)", "clone (a new user namespace)"):
        assert refused["results"][name].startswith("refused"), (name, refused["results"][name])
    status = life.as_life("sh", "-c", "grep '^Seccomp:' /proc/self/status").stdout.split()
    assert status[-1] == "2", status                       # a seccomp filter, not unconfined


def test_check_reads_the_profiles_the_life_runs_under(life):
    hbp = _load_hbp()
    name = f"{PROJECT}-life-profiles"
    _docker("rm", "-f", name, check=False)
    started = life.hbp("compose", "run", "-d", "--no-deps", "--name", name, "life", "as-life", "sleep", "300",
                       check=False)
    assert started.returncode == 0, started.stdout + started.stderr
    try:
        info = json.loads(_docker("inspect", name).stdout)[0]
        report = hbp.Report()
        hbp.check_life_profiles(hbp.load(life.home), info, report)
        states = {row[0]: row[1] for row in report.rows}
        assert states["life's seccomp"] == "ok", report.rows
        assert states["life's AppArmor"] == ("ok" if hbp.apparmor_enabled() else "skip"), report.rows
        assert states["life's /proc"] in ("ok", "skip"), report.rows
    finally:
        _docker("rm", "-f", name, check=False)


def test_a_mount_over_its_proc_is_named_and_the_gate_asks(life, tmp_path):
    """A GPU driver's hook (NVIDIA's mounts a tmpfs at /proc/driver/nvidia) or lxcfs covers part
    of the container's /proc: the kernel then refuses the sandbox a /proc of its own. Here a
    file over /proc/meminfo (a path Docker lets one cover) stands in for it."""
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:        1024 kB\n")
    meminfo.chmod(0o644)
    tmp_path.chmod(0o755)
    done = life.hbp("compose", "run", "--rm", "--no-deps", "-T", "-v", f"{meminfo}:/proc/meminfo:ro", "life",
                    "as-life", "--cwd", "/opt/hbp/code", "python", "-m", "brain.guard.containment", "--json",
                    check=False)
    verdict = life.last_json(done)
    assert verdict["held"] is False, verdict
    assert "/proc/meminfo is mounted over it" in verdict["why"], verdict


def test_without_the_sandbox_dockers_defaults_refuse_it_and_the_gate_asks(life):
    life.setup("--no-self-change-sandbox")
    try:
        verdict = life.last_json(life.as_life("python", "-m", "brain.guard.containment", "--json"))
        assert verdict["held"] is False and "not allowed" in verdict["why"], verdict
        done = life.as_life("python", TRIAL)
        result = life.last_json(done)
        assert done.returncode == 1 and result["mode"] == "propose" and result["status"] == "new", result
        assert "containment is not available" in result["detail"], result
        refused = life.last_json(life.as_life("python", "/opt/hbp/code/deploy/container/refused.py", "--json"))
        assert refused["refused_all"] is True, refused["results"]
    finally:
        life.setup("--self-change-sandbox")
