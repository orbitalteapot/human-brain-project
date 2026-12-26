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
  same change waits for the owner (propose), with the reason;
* the gate container: with a file over the life's /proc/meminfo standing in for NVIDIA's
  mount over /proc/driver/nvidia, the life's own sandbox does not hold (its helpers wait); a
  change put to the self-change gate's own process (service selfchange, brain/guard/gatekeeper.py:
  its own account, no sandbox exception of its own) is tested in the gate container and kept by
  itself; what Docker's default refuses stays refused in both; the box in the gate container
  cannot unmount or reach anything; it answers the gate's own account alone (not the life, which
  does not even reach its socket); ./hbp check reads its boundaries; without it the change waits
  for the owner;
* the life's GPU through CDI (only with HBP_DOCKER_CDI_DIR, the daemon's own CDI folder, which
  the test writes specs into): a stand-in for NVIDIA's spec (shaped like `nvidia-ctk cdi
  generate`'s, a file over /proc/meminfo standing in for its /proc/driver/nvidia mounts, and
  its disable-device-node-modification hook) keeps the sandbox from a /proc of its own; the
  life's copy (./hbp's) gives it the device and the libraries, and its own sandbox holds.

AppArmor is tested where the machine has it (hbp-life must be loaded: ./hbp setup spark does
it as root); elsewhere Docker ignores the option and the seccomp profile is what is tested.

The image is built when it is missing (or HBP_DOCKER_BUILD=1), and again from the working tree
(--dirty) when its sandbox's code is not this checkout's: HBP_DOCKER_CA and
HBP_DOCKER_TORCH_INDEX as in tests/test_containers.py, and HBP_DOCKER_BASE for another base
image (one with a stand-in for PyTorch where its index cannot be reached: the gate needs none). Everything the test makes it removes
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
SANDBOX_FILES = ("brain/guard/containment.py", "brain/guard/selfchange.py", "brain/guard/sidecar.py",
                 "deploy/container/refused.py", "deploy/container/selfchange_trial.py", "deploy/container/entry.sh",
                 "deploy/container/Dockerfile")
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
                 *(["--torch-index", torch_index] if torch_index else []),
                 *(["--base", os.environ["HBP_DOCKER_BASE"]] if os.environ.get("HBP_DOCKER_BASE") else []), *extra)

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


# ------------------------------------------------------------------ the gate container
def _covered(tmp_path: Path) -> Path:
    """A file to mount over the life's /proc/meminfo: it stands in for NVIDIA's mount over
    /proc/driver/nvidia (a path the kernel would not let a container create here)."""
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:        1024 kB\n")
    meminfo.chmod(0o644)
    tmp_path.chmod(0o755)
    return meminfo


@pytest.fixture
def gate(life):
    hbp = _load_hbp()
    hbp.provision(hbp.load(life.home), life.home, hbp.Docker())       # the life's home and code, the gate's state
    life.hbp("compose", "up", "-d", "--no-deps", "--wait", "gate", "selfchange", timeout=600)
    yield life
    life.hbp("compose", "up", "-d", "--no-deps", "gate", check=False, timeout=600)


def _life_covered(life: Life, meminfo: Path, *command, extra=()) -> subprocess.CompletedProcess:
    return life.hbp("compose", "run", "--rm", "--no-deps", "-T", "-v", f"{meminfo}:/proc/meminfo:ro", *extra, "life",
                    "as-life", "--cwd", "/opt/hbp/code", *command, check=False)


def _as_gate(life: Life, *command, extra=()) -> subprocess.CompletedProcess:
    """``command`` as the self-change gate's own account, in a fresh container of its service (its
    volumes, the gate container's stage and socket, no network), from this image's code."""
    return life.hbp("compose", "run", "--rm", "--no-deps", "-T", *extra, "selfchange", "run", *command, check=False)


def test_where_the_lifes_own_sandbox_does_not_hold_the_gate_container_tests_the_change(gate, tmp_path):
    meminfo = _covered(tmp_path)
    verdict = gate.last_json(_life_covered(gate, meminfo, "python", "-m", "brain.guard.containment", "--json"))
    assert verdict["held"] is False and "/proc/meminfo is mounted over it" in verdict["why"], verdict
    assert verdict["over_proc"] == ["/proc/meminfo"], verdict
    assert verdict["where"] == "", verdict          # the life has no gate container: it asks the gate's own process
    verdict = gate.last_json(_as_gate(gate, "python", "-m", "brain.guard.containment", "--json"))
    assert verdict["where"] == "gate container" and verdict["gate"]["held"] is True, verdict
    done = _as_gate(gate, "python", TRIAL)
    result = gate.last_json(done)
    assert done.returncode == 0 and result["mode"] == "auto" and result["status"] == "applied", result
    assert "passed the whole test suite, contained in the gate container" in result["detail"], result
    assert result["log"].startswith("Self-change|Self-change: A triple of my own."), result
    for refused in (gate.last_json(_life_covered(gate, meminfo, "python", "deploy/container/refused.py", "--json")),
                    gate.last_json(gate.hbp("compose", "exec", "-T", "gate", "python",
                                            "/opt/hbp/code/deploy/container/refused.py", "--json", check=False))):
        assert refused["refused_all"] is True, refused["results"]
    logs = gate.hbp("logs", "gate", check=False).stdout
    assert "[gate] containment holds here" in logs and "ran a job" in logs, logs[-2000:]


#: Run from the life (its gate's own choice of where): the box in the gate container tries to
#: unmount what hides things, mount, read the stage and this image's code, reach the gate's
#: socket and the network, and says what devices and capabilities it has.
BOX = r'''
import ctypes, json, os, socket
libc = ctypes.CDLL(None, use_errno=True)
out = {}
for cover in ("/srv/hbp/gate-stage", "/srv/hbp/gate/work", "/opt/hbp/code", "/proc", "/tmp", "/run", "/mnt"):
    out["umount " + cover] = "unmounted" if libc.umount2(cover.encode(), 2) == 0 else "refused"
out["mount"] = "made" if libc.mount(b"none", b"/mnt", b"tmpfs", 0, None) == 0 else "refused"
out["stage"] = sorted(os.listdir("/srv/hbp/gate-stage")) if os.path.isdir("/srv/hbp/gate-stage") else "absent"
out["code"] = "readable" if os.path.exists("/opt/hbp/code/hbp") else "hidden"
try:
    s = socket.socket(socket.AF_UNIX); s.connect("/run/hbp-gate/gate.sock"); out["gate socket"] = "reached"
except OSError:
    out["gate socket"] = "unreachable"
try:
    socket.create_connection(("1.1.1.1", 53), 1); out["network"] = "reached"
except OSError:
    out["network"] = "none"
out["gpu"] = [d for d in os.listdir("/dev") if d.startswith(("nvidia", "dri"))]
out["caps"] = [l.split()[1] for l in open("/proc/self/status") if l.startswith("CapEff")][0]
print(json.dumps(out))
'''
H3_IN_THE_GATE = (
    "import json, sys, tempfile\nfrom pathlib import Path\nsys.path.insert(0, '/opt/hbp/code')\n"
    "from brain.guard import containment\n"
    f"BOX = {BOX!r}\n"
    "where = containment.choose()\n"
    "result = containment.run_in(where, [sys.executable, '-I', '-c', BOX], Path(tempfile.mkdtemp()), timeout=120,\n"
    "                            tmp_size='16m')\n"
    "lines = result.stdout.strip().splitlines()\n"
    "print(json.dumps({'where': where.place, 'returncode': result.returncode, 'stderr': result.stderr[-500:],\n"
    "                  'box': json.loads(lines[-1]) if lines else None}))\n")


def test_the_box_in_the_gate_container_cannot_unmount_or_reach_anything(gate, tmp_path):
    """H3 (docs/security-review.md), in the gate container: no capabilities in the box, so
    nothing that hides things can be unmounted and nothing mounted; the stage (every job the
    life staged), this image's code and the gate's own socket are not there; no network, no GPU."""
    script = tmp_path / "h3.py"
    script.write_text(H3_IN_THE_GATE)
    script.chmod(0o644)
    found = gate.last_json(_as_gate(gate, "python", "/tmp/h3.py", extra=["-v", f"{script}:/tmp/h3.py:ro"]))
    assert found["where"] == "gate container" and found["returncode"] == 0, found
    box = found["box"]
    assert not [k for k, v in box.items() if k.startswith("umount") and v != "refused"], box
    assert box["mount"] == "refused" and box["stage"] == [] and box["code"] == "hidden", box
    assert box["gate socket"] == "unreachable" and box["network"] == "none" and box["gpu"] == [], box
    assert box["caps"] == "0000000000000000", box


def test_the_gate_container_answers_the_gates_own_process_alone_and_keeps_its_boundaries(gate):
    hbp = _load_hbp()
    ask = ["python", "-m", "brain.guard.sidecar", "probe"]
    gate_said = gate.last_json(_as_gate(gate, *ask))
    assert gate_said["held"] is True, gate_said
    life_said = gate.last_json(gate.as_life(*ask))                # the life does not even reach its socket
    assert life_said["held"] is False and "does not answer" in life_said["why"], life_said
    for user in ("10005:10005", "10002:10100", "10001:10001", "0:0"):   # its own account, the record's, the life's, root
        other = gate.last_json(gate.hbp("compose", "exec", "-T", "-u", user, "gate", *ask, check=False))
        uid = user.split(":")[0]
        assert other["held"] is False and f"uid {uid} may not ask the gate container" in other["why"], (user, other)
    report = hbp.Report()
    hbp.check_gate(hbp.load(gate.home), gate.home, hbp.Docker(), report)
    states = {name: (state, detail) for name, state, detail in report.rows}
    for name in ("gate container", "gate: its sandbox", "gate: what Docker's default refuses", "gate: who may ask"):
        assert states[name][0] == "ok", states
    info = json.loads(_docker("inspect", f"{PROJECT}-gate-1").stdout)[0]
    assert info["HostConfig"]["NetworkMode"] == "none" and not info["HostConfig"].get("DeviceRequests")
    assert info["HostConfig"]["Memory"] > 0 and info["HostConfig"]["PidsLimit"] > 0


def test_without_the_gate_container_the_change_waits_for_the_owner(gate, tmp_path):
    gate.hbp("compose", "stop", "gate", timeout=300)
    done = _as_gate(gate, "python", TRIAL)
    result = gate.last_json(done)
    assert done.returncode == 1 and result["mode"] == "propose" and result["status"] == "new", result
    assert "the gate container does not answer" in result["detail"], result


# ------------------------------------------------------------------ the life's GPU through CDI
def _standin_nvidia(root: Path) -> dict:
    """A spec shaped like `nvidia-ctk cdi generate --format=json`'s (tests/cdi_nvidia_sample.json)
    for a machine with no GPU: its device nodes are /dev/null, its libraries files of this test,
    its hooks /bin/true, and its mounts over the driver's /proc a file over /proc/meminfo (the
    container's /proc has no driver/ here to mount over)."""
    sample = json.loads((Path(__file__).resolve().parent / "cdi_nvidia_sample.json").read_text())
    lib = root / "usr-lib"
    lib.mkdir(parents=True, exist_ok=True)
    (root / "meminfo").write_text("MemTotal:        1024 kB\n")
    edits = [sample["containerEdits"]] + [d["containerEdits"] for d in sample["devices"]]
    for edit in edits:
        for node in edit.get("deviceNodes", []):
            node["path"] = "/dev/hbp-standin-" + node["path"].rsplit("/", 1)[-1]
            node["hostPath"] = "/dev/null"
        mounts = []
        for mount in edit.get("mounts", []):
            if mount["containerPath"].startswith("/proc"):
                if not [m for m in mounts if m["containerPath"] == "/proc/meminfo"]:
                    mounts.append({"hostPath": str(root / "meminfo"), "containerPath": "/proc/meminfo",
                                   "options": ["ro", "nosuid", "nodev", "bind"]})
                continue
            name = mount["hostPath"].rsplit("/", 1)[-1]
            (lib / name).write_text("stand-in for " + mount["hostPath"])
            mounts.append({**mount, "hostPath": str(lib / name), "containerPath": "/usr/lib/hbp-standin/" + name})
        edit["mounts"] = mounts
        for hook in edit.get("hooks", []):
            hook["path"] = "/bin/true"
    for path in [root, lib, *root.iterdir(), *lib.iterdir()]:
        path.chmod(0o755 if path.is_dir() else 0o644)
    return sample


CDI_DIR = os.environ.get("HBP_DOCKER_CDI_DIR", "")


@pytest.mark.skipif(not CDI_DIR, reason="HBP_DOCKER_CDI_DIR: the test daemon's own CDI folder (it writes specs there)")
def test_through_cdi_the_lifes_own_sandbox_holds_with_the_gpu(life, tmp_path, monkeypatch):
    hbp = _load_hbp()
    dirs = json.loads(_docker("info", "--format", "{{json .CDISpecDirs}}").stdout)
    assert CDI_DIR in dirs, f"{CDI_DIR} is not one of the daemon's CDI folders {dirs}"
    tmp_path.chmod(0o755)
    spec = _standin_nvidia(tmp_path / "standin")
    ctk = tmp_path / "bin" / "nvidia-ctk"
    ctk.parent.mkdir()
    (tmp_path / "bin" / "spec.json").write_text(json.dumps(spec))
    ctk.write_text(f"""#!/bin/sh
[ "$1 $2" = "cdi generate" ] || exit 2
[ "${{3:-}}" = "--help" ] && exit 0
for a in "$@"; do case "$a" in --output=*) cp {tmp_path / 'bin' / 'spec.json'} "${{a#--output=}}" ;; esac; done
""")
    ctk.chmod(0o755)
    tagged = _docker("image", "inspect", "hbp:gpu", check=False).returncode != 0
    if tagged:
        _docker("tag", "hbp:cpu", "hbp:gpu")
    home = tmp_path / "hbp"
    cdi = Life(home)
    written = [Path(CDI_DIR) / "nvidia.yaml", Path(CDI_DIR) / "hbp-life.json"]
    name = f"{PROJECT}-life-gpu"
    try:
        cdi.hbp("setup", "spark", "--yes", "--no-build", "--gpu", "--no-gpu-cdi", "--project", PROJECT,
                "--owner-name", "Kari Nordmann", "--owner-uid", f"{os.getuid() or 1000}:{os.getuid() or 1000}",
                "--world", "127.0.0.1", "--anchors", "", "--address", "localhost", "--preset", "cpu",
                "--modalities", "text")
        # NVIDIA's spec as it is: its mounts over the driver's /proc (here over /proc/meminfo) keep
        # the sandbox from a /proc of its own, as NVIDIA's runtime hook does.
        subprocess.run([str(ctk), "cdi", "generate", f"--output={written[0]}"], check=True)
        plain = _docker("run", "--rm", "--device", "nvidia.com/gpu=all", "--user", "10001:10001", "--cap-drop", "ALL",
                        "--read-only", "--tmpfs", "/tmp", "--security-opt", "no-new-privileges",
                        "--security-opt", f"seccomp={REPO / 'deploy/container/seccomp-life.json'}",
                        "--security-opt", "systempaths=unconfined", "--entrypoint", "python", "hbp:gpu",
                        "-m", "brain.guard.containment", "--json", check=False)
        verdict = json.loads(plain.stdout.strip().splitlines()[-1])
        assert verdict["held"] is False and "/proc/meminfo is mounted over it" in verdict["why"], verdict
        # ./hbp's: the life's own copy, nothing under /proc (its root steps aimed at this test's folders).
        monkeypatch.setenv("PATH", f"{ctk.parent}{os.pathsep}{os.environ['PATH']}")
        monkeypatch.setenv("HBP_HOME", str(home))
        monkeypatch.setattr(hbp, "CDI_LIB", tmp_path / "usr-local-lib-hbp" / "cdi.py")
        monkeypatch.setattr(hbp, "CDI_UNIT", tmp_path / "etc-systemd-system" / "hbp-cdi.service")
        monkeypatch.setattr(hbp, "SYSTEMD", tmp_path / "no-systemd")
        cfg = hbp.load(home)
        cfg["spark"]["gpu_cdi"] = True
        assert hbp.ensure_cdi(cfg, hbp.Docker(), interactive=False) is None
        assert hbp.load(home)["spark"]["life_gpu"] == "cdi" and written[1].exists()
        seen = cdi.hbp("as-life", "--cwd", "/opt/hbp/code", "--", "sh", "-c",
                       "ls /dev/hbp-standin-nvidia0 /usr/lib/hbp-standin/libcuda.so.580.95.05; "
                       "python -m brain.guard.containment --json", check=False)
        assert "/dev/hbp-standin-nvidia0" in seen.stdout and "libcuda.so.580.95.05" in seen.stdout, seen.stdout
        verdict = cdi.last_json(seen)
        assert verdict["held"] is True and verdict["where"] == "here" and verdict["over_proc"] == [], verdict
        done = cdi.hbp("as-life", "--cwd", "/opt/hbp/code", "--", "python", TRIAL, check=False)
        result = cdi.last_json(done)
        assert result["status"] == "applied", result
        assert "passed the whole test suite, contained (against" in result["detail"], result
        # ./hbp check reads it from a life container of its own.
        _docker("rm", "-f", name, check=False)
        cdi.hbp("compose", "run", "-d", "--no-deps", "--name", name, "life", "as-life", "sleep", "300")
        info = json.loads(_docker("inspect", name).stdout)[0]
        report = hbp.Report()
        hbp.check_life_gpu(hbp.load(home), info, report)
        assert report.rows[0][:2] == ("life's GPU", "ok"), report.rows
        assert info["HostConfig"]["Runtime"] == "runc"
    finally:
        _docker("rm", "-f", name, check=False)
        for path in written:
            path.unlink(missing_ok=True)
        if tagged:
            _docker("rmi", "hbp:gpu", check=False)
