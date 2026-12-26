"""The life's GPU through CDI, with nothing under its /proc, and the gate container, as ./hbp
composes and checks them, without Docker or a GPU (docs/setup.md, deploy/container/README.md).

* the life's spec is NVIDIA's (tests/cdi_nvidia_sample.json, shaped like `nvidia-ctk cdi
  generate --format=json` on an arm64 machine with the driver's /proc mounts and NVIDIA's
  `disable-device-node-modification` hook) with the same device nodes, libraries, environment
  and hooks, under a kind of its own, without anything it mounts under /proc;
* `cdi.py write` uses nvidia-ctk, keeps an old copy when that fails, and leaves a folder with
  another nvidia.com/gpu spec as it is; `check` names the host files a spec lost;
* ./hbp gives the life its GPU through CDI where Docker and the toolkit have it (root writes
  the spec, and the unit that writes it again at boot where systemd runs), else NVIDIA's
  runtime hook, and says why; it does not ask for root again while the spec is current;
* `docker compose config` takes both, and the gate container's boundaries are as composed;
* ./hbp check says how the life has its GPU, where the gate's changes are tested, and reads
  the gate container's boundaries and who may ask it.

The same with Docker: tests/test_selfchange_container.py (HBP_DOCKER_TESTS=1)."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
CONTAINER = REPO / "deploy" / "container"
SAMPLE = Path(__file__).resolve().parent / "cdi_nvidia_sample.json"


def _load(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module


hbp = _load("hbp_cli_gpu", REPO / "hbp")
cdi = _load("hbp_cdi_tool", CONTAINER / "cdi.py")


def _cfg(*roles, **spark) -> dict:
    cfg = hbp.defaults()
    cfg["roles"] = list(roles)
    cfg["owner"].update(name="Kari Nordmann", uid=1000, gid=1000)
    cfg["variant"] = "gpu"
    cfg["spark"].update(world="worldpc", anchors="", address="spark")
    cfg["spark"].update(spark)
    cfg["nets"] = hbp.choose_nets([])
    return cfg


def _mounts(spec):
    edits = [spec.get("containerEdits") or {}] + [d.get("containerEdits") or {} for d in spec["devices"]]
    return [m for e in edits for m in e.get("mounts") or []]


def _hooks(spec):
    edits = [spec.get("containerEdits") or {}] + [d.get("containerEdits") or {} for d in spec["devices"]]
    return [h for e in edits for h in e.get("hooks") or []]


# ------------------------------------------------------------------ the spec
def test_the_lifes_spec_is_nvidias_without_what_it_mounts_under_proc():
    nvidia = json.loads(SAMPLE.read_text())
    original = json.dumps(nvidia, sort_keys=True)
    life, removed = cdi.life_spec(nvidia)
    assert json.dumps(nvidia, sort_keys=True) == original                       # NVIDIA's own is untouched
    assert life["kind"] == "hbp.local/gpu" and cdi.DEVICE == hbp.CDI_DEVICE == "hbp.local/gpu=all"
    assert life["cdiVersion"] == nvidia["cdiVersion"]
    assert [d["name"] for d in life["devices"]] == [d["name"] for d in nvidia["devices"]]
    # Nothing under /proc, by mount or by hook.
    assert not [m for m in _mounts(life) if m["containerPath"].startswith("/proc")]
    assert [m for m in _mounts(nvidia) if m["containerPath"].startswith("/proc")]
    assert "disable-device-node-modification" not in json.dumps(life)
    # Everything else as NVIDIA's: device nodes, the driver's libraries and programs, the
    # environment, the other hooks.
    kept = [m for m in _mounts(nvidia) if not m["containerPath"].startswith("/proc")]
    assert _mounts(life) == kept and len(kept) == 25
    assert [h for h in _hooks(life)] == [h for h in _hooks(nvidia) if "disable-device-node-modification" not in h["args"]]
    assert {h["args"][1] for h in _hooks(life)} == {"create-symlinks", "chmod", "enable-cuda-compat", "update-ldcache"}
    assert life["containerEdits"]["deviceNodes"] == nvidia["containerEdits"]["deviceNodes"]
    assert life["containerEdits"]["env"] == ["NVIDIA_VISIBLE_DEVICES=void"]
    for mine, theirs in zip(life["devices"], nvidia["devices"]):
        assert mine["containerEdits"]["deviceNodes"] == theirs["containerEdits"]["deviceNodes"]
    assert removed == ["mount /proc/driver/nvidia (tmpfs of tmpfs)",
                       "mount /proc/driver/nvidia/params (bind of /proc/driver/nvidia/params)",
                       "mount /proc/driver/nvidia/version (bind of /proc/driver/nvidia/version)",
                       "mount /proc/driver/nvidia/registry (bind of /proc/driver/nvidia/registry)",
                       "hook disable-device-node-modification (it mounts under /proc)",
                       "device 0: mount /proc/driver/nvidia/gpus/0000:01:00.0 (bind of "
                       "/proc/driver/nvidia/gpus/0000:01:00.0)"]
    # A spec that mounts nothing under /proc comes through whole, under the life's kind.
    clean, none = cdi.life_spec(life)
    assert none == [] and clean == life


def test_what_counts_as_under_proc():
    assert cdi.under_proc("/proc") and cdi.under_proc("/proc/") and cdi.under_proc("/proc/driver/nvidia")
    assert cdi.under_proc("/usr/../proc/x") and cdi.under_proc("proc/x") and cdi.under_proc("//proc//keys")
    assert not cdi.under_proc("/procfs") and not cdi.under_proc("/usr/proc") and not cdi.under_proc("")
    assert cdi.hook_reason({"args": ["nvidia-ctk", "hook", "disable-device-node-modification"]})
    assert "names /proc/driver/nvidia/params" in cdi.hook_reason(
        {"path": "/usr/bin/nvidia-cdi-hook", "args": ["nvidia-cdi-hook", "bind", "--target=/proc/driver/nvidia/params"]})
    assert cdi.hook_reason({"args": ["nvidia-cdi-hook", "create-symlinks", "--link", "a::/proc/x"]})
    assert cdi.hook_reason({"args": ["nvidia-cdi-hook", "update-ldcache", "--folder", "/usr/lib"]}) == ""
    for broken in ({}, {"cdiVersion": "0.5.0", "devices": []}, {"cdiVersion": "0.5.0", "devices": [{"name": "0"}]}):
        with pytest.raises(ValueError):
            cdi.life_spec(broken)


def _here(spec: dict, root: Path) -> dict:
    """``spec`` with every host file it names made under ``root`` (and the hooks' program a real
    one), as a spec NVIDIA's tool writes names files that are there."""
    spec = json.loads(json.dumps(spec))
    edits = [spec["containerEdits"]] + [d["containerEdits"] for d in spec["devices"]]
    for edit in edits:
        for item in edit.get("mounts", []) + edit.get("deviceNodes", []):
            key = "hostPath" if "containerPath" in item else "path"
            if item.get(key, "").startswith("/") and (item.get("type") or "bind") == "bind":
                host = root / item[key].lstrip("/")
                host.parent.mkdir(parents=True, exist_ok=True)
                host.write_text("stand-in")
                item["hostPath"] = str(host)
        for hook in edit.get("hooks", []):
            hook["path"] = "/bin/true"
    return spec


def _ctk(tmp_path: Path, spec: dict, fail: bool = False, where: str = "bin") -> Path:
    """A stand-in nvidia-ctk: `cdi generate [--format=json] --output=FILE` writes ``spec``."""
    script = tmp_path / where / "nvidia-ctk"
    script.parent.mkdir(exist_ok=True)
    data = tmp_path / where / "spec.json"
    data.write_text(json.dumps(spec))
    script.write_text(f"""#!/bin/sh
[ "$1 $2" = "cdi generate" ] || exit 2
[ "${{3:-}}" = "--help" ] && exit 0
{'echo "ERRO[0000] failed to initialize NVML: Driver Not Loaded" >&2; exit 1' if fail else ''}
for a in "$@"; do case "$a" in --output=*) cp {data} "${{a#--output=}}" ;; esac; done
""")
    script.chmod(0o755)
    return script


def test_write_uses_nvidia_ctk_and_keeps_an_old_copy_when_it_fails(tmp_path):
    folder = tmp_path / "cdi"
    ctk = _ctk(tmp_path, json.loads(SAMPLE.read_text()))
    said = cdi.write(folder / "hbp-life.json", folder / "nvidia.yaml", str(ctk))
    life = json.loads((folder / "hbp-life.json").read_text())
    assert life["kind"] == "hbp.local/gpu" and said["device"] == "hbp.local/gpu=all" and len(said["removed"]) == 6
    assert json.loads((folder / "nvidia.yaml").read_text())["kind"] == "nvidia.com/gpu"     # JSON is YAML
    assert oct((folder / "hbp-life.json").stat().st_mode & 0o777) == "0o644"
    before = (folder / "hbp-life.json").read_text()
    broken = _ctk(tmp_path, {}, fail=True, where="broken")
    with pytest.raises(RuntimeError, match="Driver Not Loaded"):
        cdi.write(folder / "hbp-life.json", None, str(broken))
    assert (folder / "hbp-life.json").read_text() == before
    # Another nvidia.com/gpu spec in the folder already: NVIDIA's own is left alone (two would conflict).
    (folder / "nvidia.json").write_text("{}")
    said = cdi.write(folder / "hbp-life.json", folder / "nvidia.yaml", str(ctk))
    assert "left as it is" in said["nvidia"]
    # The command line, as root runs it at boot.
    done = subprocess.run([sys.executable, str(CONTAINER / "cdi.py"), "write", "--out", str(folder / "again.json"),
                           "--nvidia", "", "--ctk", str(ctk)], capture_output=True, text=True)
    assert done.returncode == 0 and json.loads(done.stdout)["out"] == str(folder / "again.json"), done.stdout
    done = subprocess.run([sys.executable, str(CONTAINER / "cdi.py"), "write", "--out", str(folder / "x.json"),
                           "--nvidia", "", "--ctk", str(broken)], capture_output=True, text=True)
    assert done.returncode == 1 and "Driver Not Loaded" in json.loads(done.stdout)["error"]


def test_check_names_the_host_files_a_spec_lost(tmp_path):
    lib = tmp_path / "libcuda.so.580.95.05"
    lib.write_text("x")
    spec = {"cdiVersion": "0.5.0", "kind": "hbp.local/gpu", "devices": [{"name": "all", "containerEdits": {
        "deviceNodes": [{"path": "/dev/null"}]}}], "containerEdits": {"mounts": [
            {"hostPath": str(lib), "containerPath": "/usr/lib/libcuda.so.1", "options": ["ro", "bind"]},
            {"hostPath": str(tmp_path / "libcuda.so.570.0"), "containerPath": "/usr/lib/x", "options": ["ro", "bind"]},
            {"hostPath": "tmpfs", "containerPath": "/run/x", "type": "tmpfs"}],
            "hooks": [{"hookName": "createContainer", "path": "/bin/sh", "args": ["sh"]}]}}
    assert cdi.missing(spec) == [str(tmp_path / "libcuda.so.570.0")]
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(spec))
    done = subprocess.run([sys.executable, str(CONTAINER / "cdi.py"), "check", str(path)], capture_output=True, text=True)
    assert done.returncode == 1 and json.loads(done.stdout)["missing"] == [str(tmp_path / "libcuda.so.570.0")]


# ------------------------------------------------------------------ ./hbp chooses
class FakeDocker(hbp.Docker):
    """Runs what is not docker (the root script, here as this user); answers `docker info`."""

    def __init__(self, cdi_dirs: str = '["/etc/cdi","/var/run/cdi"]'):
        super().__init__(dry=False)
        self.cdi_dirs = cdi_dirs

    def output(self, command, check=True):
        self.ran.append(list(command))
        if command[:2] == ["docker", "info"]:
            return self.cdi_dirs
        return ""

    def run(self, command, check=True, input=None, capture=False, cwd=None):
        if command[0] == "docker":
            self.ran.append(list(command))
            return subprocess.CompletedProcess(command, 0, "", "")
        return super().run(command, check=check, input=input, capture=capture, cwd=cwd)


def test_cdi_support_reads_docker_and_the_toolkit(tmp_path, monkeypatch):
    ctk = _ctk(tmp_path, json.loads(SAMPLE.read_text()))
    monkeypatch.setattr(hbp.shutil, "which", lambda name: str(ctk) if name == "nvidia-ctk" else shutil.which(name))
    assert hbp.cdi_support(FakeDocker()) == (Path("/etc/cdi"), "")
    assert hbp.cdi_support(FakeDocker('["/srv/cdi"]')) == (Path("/srv/cdi"), "")
    folder, why = hbp.cdi_support(FakeDocker("[]"))
    assert folder is None and '"features": {"cdi": true}' in why
    folder, why = hbp.cdi_support(FakeDocker('template: :1:8: executing "" at <.CDISpecDirs>: can\'t evaluate field'))
    assert folder is None and "Docker 25 and newer" in why
    monkeypatch.setattr(hbp.shutil, "which", lambda name: None if name == "nvidia-ctk" else shutil.which(name))
    folder, why = hbp.cdi_support(FakeDocker())
    assert folder is None and "nvidia-ctk is not installed" in why


@pytest.fixture
def rooted(tmp_path, monkeypatch):
    """./hbp's root steps aimed at this test's folders (never the machine's), run as this user."""
    monkeypatch.setenv("HBP_HOME", str(tmp_path / "hbp"))
    monkeypatch.setattr(hbp, "CDI_LIB", tmp_path / "usr-local-lib-hbp" / "cdi.py")
    monkeypatch.setattr(hbp, "CDI_UNIT", tmp_path / "etc-systemd-system" / "hbp-cdi.service")
    monkeypatch.setattr(hbp, "SYSTEMD", tmp_path / "no-systemd-here")
    monkeypatch.setattr(hbp.os, "geteuid", lambda: 0)
    ctk = _ctk(tmp_path, _here(json.loads(SAMPLE.read_text()), tmp_path / "host"))
    folder = tmp_path / "etc-cdi"
    monkeypatch.setenv("PATH", f"{ctk.parent}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(hbp, "cdi_support", lambda docker: (folder, ""))
    return SimpleNamespace(folder=folder, ctk=ctk, tmp=tmp_path)


def test_the_life_gets_its_gpu_through_cdi_where_docker_and_the_toolkit_have_it(rooted, monkeypatch, capsys):
    cfg = _cfg("spark")
    assert hbp.life_gpu(cfg) == "runtime"                       # not yet found out: NVIDIA's hook
    assert hbp.ensure_cdi(cfg, FakeDocker(), interactive=False) is None
    assert cfg["spark"]["life_gpu"] == "cdi" and hbp.life_gpu(cfg) == "cdi"
    assert "without mount /proc/driver/nvidia" in cfg["spark"]["life_gpu_why"]
    assert json.loads((rooted.folder / "hbp-life.json").read_text())["kind"] == "hbp.local/gpu"
    assert (rooted.folder / "nvidia.yaml").exists()            # NVIDIA's own, as NVIDIA documents it
    assert hbp.CDI_LIB.read_bytes() == hbp.CDI_SOURCE.read_bytes()
    assert not hbp.CDI_UNIT.exists()                            # no systemd here
    names = [f.name for f in hbp.compose_files(cfg)]
    assert "compose.life-cdi.yaml" in names and "compose.life-gpu.yaml" not in names
    assert json.loads((Path(os.environ["HBP_HOME"]) / "hbp.json").read_text())["spark"]["life_gpu"] == "cdi"
    # Current: no root step again.
    calls = []
    monkeypatch.setattr(hbp, "install_cdi", lambda *a: calls.append(a) or (True, "", []))
    assert hbp.ensure_cdi(cfg, FakeDocker(), interactive=False) is None and calls == []
    # A driver update took a library the spec names: written again.
    spec = json.loads((rooted.folder / "hbp-life.json").read_text())
    spec["containerEdits"]["mounts"].append({"hostPath": "/usr/lib/libcuda.so.570.0", "containerPath": "/x",
                                             "options": ["ro", "bind"]})
    (rooted.folder / "hbp-life.json").write_text(json.dumps(spec))
    hbp.ensure_cdi(cfg, FakeDocker(), interactive=False)
    assert len(calls) == 1


def test_where_systemd_runs_the_unit_writes_the_spec_again_at_boot(rooted, monkeypatch):
    systemd = rooted.tmp / "run-systemd-system"
    systemd.mkdir()
    monkeypatch.setattr(hbp, "SYSTEMD", systemd)
    bin_dir = rooted.ctk.parent
    for tool in ("systemctl",):
        (bin_dir / tool).write_text(f"#!/bin/sh\necho \"$@\" >> {rooted.tmp / 'systemctl.log'}\n")
        (bin_dir / tool).chmod(0o755)
    cfg = _cfg("spark")
    assert hbp.ensure_cdi(cfg, FakeDocker(), interactive=False) is None
    unit = hbp.CDI_UNIT.read_text()
    assert f"--out {rooted.folder}/hbp-life.json --nvidia {rooted.folder}/nvidia.yaml" in unit
    assert "Before=docker.service" in unit and "ExecStart=/usr/bin/python3 -I /usr/local/lib/hbp/cdi.py write" in unit
    assert (rooted.tmp / "systemctl.log").read_text().split("\n")[:2] == ["daemon-reload", "enable hbp-cdi.service"]


def test_without_cdi_the_life_keeps_nvidias_hook_and_hbp_says_why(rooted, monkeypatch):
    cfg = _cfg("spark")
    off = "Docker's CDI is off: add \"features\": {\"cdi\": true} to /etc/docker/daemon.json and restart Docker"
    monkeypatch.setattr(hbp, "cdi_support", lambda docker: (None, off))
    note = hbp.ensure_cdi(cfg, FakeDocker("[]"), interactive=False)
    assert "NVIDIA's runtime hook, not CDI" in note and "gate container" in note and off in note
    assert cfg["spark"]["life_gpu"] == "runtime" and off in cfg["spark"]["life_gpu_why"]
    assert "compose.life-gpu.yaml" in [f.name for f in hbp.compose_files(cfg)]
    # The toolkit cannot write the spec (no driver loaded, say): the same, with its reason.
    monkeypatch.setattr(hbp, "cdi_support", lambda docker: (rooted.folder, ""))
    _ctk(rooted.tmp, {}, fail=True)                            # the same place on PATH, failing now
    note = hbp.ensure_cdi(cfg, FakeDocker(), interactive=False)
    assert "Driver Not Loaded" in note and hbp.life_gpu(cfg) == "runtime"
    # The owner's choice.
    cfg = _cfg("spark", gpu_cdi=False)
    hbp.ensure_cdi(cfg, FakeDocker(), interactive=False)
    assert hbp.life_gpu(cfg) == "runtime" and "--no-gpu-cdi" in cfg["spark"]["life_gpu_why"]
    # Nothing to do without a GPU, or without the life.
    for cfg in (_cfg("spark"), _cfg("world"), _cfg("gpu")):
        if cfg["roles"] == ["spark"]:
            cfg["variant"] = "cpu"
        assert hbp.ensure_cdi(cfg, FakeDocker(), interactive=False) is None and hbp.life_gpu(cfg) == ""


def test_setup_asks_for_root_once_and_says_how_the_life_has_its_gpu(rooted, monkeypatch, capsys):
    monkeypatch.setattr(hbp, "Docker", lambda dry=False, verbose=False: FakeDocker())
    monkeypatch.setattr(hbp, "docker_subnets", lambda docker: [])
    monkeypatch.setattr(hbp, "apparmor_enabled", lambda *a: False)
    setup = ["setup", "spark", "--yes", "--owner-name", "Kari", "--world", "worldpc", "--anchors", "", "--no-build",
             "--gpu", "--owner-uid", "1000:1000"]
    assert hbp.main(setup) == 0
    out = capsys.readouterr().out
    assert "The life's GPU: CDI (hbp.local/gpu=all" in out
    assert hbp.load()["spark"]["life_gpu"] == "cdi"
    assert hbp.main([*setup, "--no-gpu-cdi"]) == 0
    assert hbp.load()["spark"]["life_gpu"] == "runtime"
    assert "compose.life-gpu.yaml" in [f.name for f in hbp.compose_files(hbp.load())]


# ------------------------------------------------------------------ composed
DOCKER = shutil.which("docker")


def _config(tmp_path: Path, cfg: dict) -> dict:
    home = tmp_path / "hbp"
    hbp.render(cfg, home)
    profiles = hbp.role_profiles(cfg) + ["tools", "provision-spark"]
    env = {k: v for k, v in os.environ.items() if k != "DOCKER_HOST"}
    done = subprocess.run(hbp.compose(cfg, home, profiles) + ["config", "--format", "json"], capture_output=True,
                          text=True, env=env, timeout=60)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


needs_compose = pytest.mark.skipif(DOCKER is None or subprocess.run(["docker", "compose", "version"],
                                                                    capture_output=True).returncode,
                                   reason="no docker compose CLI here")


@needs_compose
def test_compose_gives_the_life_its_gpu_by_cdi_or_by_nvidias_hook_and_the_others_keep_theirs(tmp_path):
    data = _config(tmp_path / "cdi", _cfg("all", life_gpu="cdi"))
    life = data["services"]["life"]
    assert life["devices"] == [{"source": "hbp.local/gpu=all", "target": "hbp.local/gpu=all", "permissions": "rwm"}]
    assert life["runtime"] == "runc" and life["environment"]["NVIDIA_VISIBLE_DEVICES"] == "void"
    assert not life.get("deploy")                                       # no reservation: NVIDIA's hook stays out
    for name in ("features", "teacher", "asr", "world"):                # the others keep the reservation
        if name in data["services"]:
            assert data["services"][name]["deploy"]["resources"]["reservations"]["devices"][0]["driver"] == "nvidia"
    data = _config(tmp_path / "runtime", _cfg("spark", life_gpu="runtime"))
    life = data["services"]["life"]
    assert life["deploy"]["resources"]["reservations"]["devices"][0]["driver"] == "nvidia"
    assert not life.get("devices") and not life.get("runtime")
    data = _config(tmp_path / "cpu", {**_cfg("spark"), "variant": "cpu"})
    assert not data["services"]["life"].get("deploy") and not data["services"]["life"].get("devices")


@needs_compose
def test_the_gate_container_is_composed_with_nothing_of_the_lifes_but_its_stage_and_socket(tmp_path):
    data = _config(tmp_path / "on", _cfg("spark", life_gpu="runtime"))
    services = data["services"]
    gate, life, selfchange = services["gate"], services["life"], services["selfchange"]
    assert gate["user"] == "10005:10005" and gate["network_mode"] == "none" and gate["read_only"]
    assert gate["cap_drop"] == ["ALL"] and gate["security_opt"] == life["security_opt"]
    assert "apparmor=hbp-life" in gate["security_opt"] and "no-new-privileges:true" in gate["security_opt"]
    assert not gate.get("deploy") and not gate.get("devices") and not gate.get("runtime")      # no GPU
    assert {(v["source"], v["target"], bool(v.get("read_only"))) for v in gate["volumes"]} == {
        ("gate-stage", "/srv/hbp/gate-stage", True), ("gate-sock", "/run/hbp-gate", False)}
    assert int(gate["mem_limit"]) == 16 << 30 and float(gate["cpus"]) == 4 and gate["pids_limit"] == 2048
    assert "core" in gate["ulimits"]                                     # no core dumps (0, which compose prints as {})
    # It answers the self-change gate's own process (its account, 10008), never the life.
    assert gate["command"] == ["gate"] and gate["environment"]["HBP_GATE_CLIENT_UID"] == "10008"
    asking = {v["target"]: (v["source"], bool(v.get("read_only"))) for v in selfchange["volumes"]}
    assert asking["/run/hbp-gate"] == ("gate-sock", True) and asking["/srv/hbp/gate-stage"] == ("gate-stage", False)
    assert selfchange["environment"]["HBP_GATE_SOCKET"] == "/run/hbp-gate/gate.sock"
    assert "HBP_GATE_SOCKET" not in life["environment"]
    # Who mounts what of the gate's: the gate's own process, the gate container, and provisioning;
    # not the life.
    mounting = lambda volume: {n for n, s in services.items()                       # noqa: E731
                               for m in s.get("volumes") or [] if m.get("source") == volume}
    assert mounting("gate-stage") == mounting("gate-sock") == {"selfchange", "gate", "provision-spark"}
    # The gate container mounts no record, no token, no home of the life's.
    assert not {m["source"] for m in gate["volumes"]} & {"life-home", "record", "record-home", "record-sock", "web-sock"}
    # The limits follow the settings.
    data = _config(tmp_path / "limits", _cfg("spark", gate_memory="24g", gate_cpus="6"))
    assert int(data["services"]["gate"]["mem_limit"]) == 24 << 30 and float(data["services"]["gate"]["cpus"]) == 6
    # The gate's sandbox off: no gate container, and the gate's process has none of its mounts.
    data = _config(tmp_path / "off", _cfg("spark", self_change_sandbox=False))
    assert "gate" not in data["services"] and "selfchange" in data["services"]
    assert "/run/hbp-gate" not in {v["target"] for v in data["services"]["selfchange"]["volumes"]}


@needs_compose
def test_the_gates_own_process_alone_may_write_the_lifes_code(tmp_path):
    """The self-change gate's own process (brain/guard/gatekeeper.py): its own account, no network,
    of the life's its home (its clone of the code there is the gate's account's) and its socket;
    the life asks it there, read-only, and has no stage or socket of the gate container's."""
    services = _config(tmp_path / "on", _cfg("spark"))["services"]
    gate, life = services["selfchange"], services["life"]
    assert gate["user"] == "10008:10008" and gate["network_mode"] == "none" and gate["read_only"]
    assert gate["cap_drop"] == ["ALL"] and gate["security_opt"] == ["no-new-privileges:true"]   # no sandbox exception
    assert not gate.get("deploy") and not gate.get("devices")
    assert gate["command"] == ["selfchange"] and gate["environment"]["HBP_SELFCHANGE_LIFE_UID"] == "10001"
    assert gate["environment"]["HBP_SELF_CHANGE"] == "auto"
    volumes = {v["target"]: (v["source"], bool(v.get("read_only"))) for v in gate["volumes"]}
    assert volumes == {"/srv/hbp/life": ("life-home", False), "/var/lib/hbp-selfchange": ("selfchange-state", False),
                       "/run/hbp-selfchange": ("selfchange-sock", False), "/srv/hbp/gate-stage": ("gate-stage", False),
                       "/run/hbp-gate": ("gate-sock", True)}
    lives = {v["target"]: (v["source"], bool(v.get("read_only"))) for v in life["volumes"]}
    assert lives["/run/hbp-selfchange"] == ("selfchange-sock", True)
    assert life["environment"]["HBP_SELFCHANGE_SOCKET"] == "/run/hbp-selfchange/selfchange.sock"
    assert life["environment"]["PYTHONNOUSERSITE"] == "1"
    mounting = lambda volume: {n for n, s in services.items()                       # noqa: E731
                               for m in s.get("volumes") or [] if m.get("source") == volume}
    assert mounting("selfchange-state") == {"selfchange", "provision-spark"}
    assert mounting("selfchange-sock") == {"selfchange", "life", "provision-spark"}
    # In a robot body, the gate's own mode is propose: the life's own --self-change cannot raise it.
    robot = _config(tmp_path / "robot", {**_cfg("spark"), "spark": {**_cfg("spark")["spark"], "lives_in": "robot"}})
    assert robot["services"]["selfchange"]["environment"]["HBP_SELF_CHANGE"] == "propose"


# ------------------------------------------------------------------ ./hbp check
SECCOMP = json.loads((CONTAINER / "seccomp-life.json").read_text())


def _gate_info(**changes) -> dict:
    info = {"State": {"Running": True}, "Config": {"User": "10005:10005"}, "AppArmorProfile": "hbp-life",
            "HostConfig": {"NetworkMode": "none", "CapDrop": ["ALL"], "ReadonlyRootfs": True,
                           "SecurityOpt": ["no-new-privileges:true", "seccomp=" + json.dumps(SECCOMP),
                                           "apparmor=hbp-life", "systempaths=unconfined"],
                           "Memory": 16 << 30, "NanoCpus": 4_000_000_000, "PidsLimit": 2048,
                           "DeviceRequests": None, "Devices": []},
            "Mounts": [{"Destination": "/srv/hbp/gate-stage", "Name": "hbp_gate-stage", "RW": False},
                       {"Destination": "/run/hbp-gate", "Name": "hbp_gate-sock", "RW": True}]}
    for key, value in changes.items():
        if key in info["HostConfig"]:
            info["HostConfig"][key] = value
        else:
            info[key] = value
    return info


def _exec_answers(life_said: dict, other_said: dict, gate_probe: dict, stage: str = "2750 10008:10005"):
    def exec_in(cfg, home, docker, service, command):
        text = ""
        if "brain.guard.sidecar" in command:
            text = json.dumps(life_said if service == "selfchange" else other_said)
        elif "brain.guard.containment" in " ".join(command):
            text = json.dumps(gate_probe)
        elif "refused.py" in " ".join(command):
            text = json.dumps({"refused_all": True, "results": {"keyctl": "refused (EPERM)"}})
        elif command[0] == "stat":
            return subprocess.CompletedProcess(command, 0, stage + "\n", "")
        return subprocess.CompletedProcess(command, 0, text + "\n", "")
    return exec_in


def test_check_reads_the_gate_containers_boundaries_and_who_may_ask_it(monkeypatch):
    monkeypatch.setattr(hbp, "apparmor_enabled", lambda *a: True)
    monkeypatch.setattr(hbp, "running", lambda *a: True)
    good = _exec_answers({"held": True, "why": "held: ..."},
                         {"held": False, "why": "the gate container refused: uid 10005 may not ask the gate container"},
                         {"held": True, "why": "held: ..."})
    monkeypatch.setattr(hbp, "exec_in", good)

    def rows(info):
        monkeypatch.setattr(hbp, "inspect", lambda docker, cfg, home, service: info)
        report = hbp.Report()
        hbp.check_gate(_cfg("spark"), Path("/x"), None, report)
        return {name: (state, detail) for name, state, detail in report.rows}

    found = rows(_gate_info())
    assert {k: v[0] for k, v in found.items()} == {"gate container": "ok", "gate: its sandbox": "ok",
                                                  "gate: what Docker's default refuses": "ok",
                                                  "gate: who may ask": "ok"}, found
    assert "16 GiB, 4 CPUs" in found["gate container"][1]
    for change, said in (({"NetworkMode": "bridge"}, "network bridge"),
                         ({"DeviceRequests": [{"Driver": "nvidia", "Count": -1}]}, "devices"),
                         ({"Config": {"User": "10001:10001"}}, "runs as 10001:10001"),
                         ({"Memory": 0}, "no memory, CPU or process limit"),
                         ({"AppArmorProfile": "docker-default"}, "AppArmor docker-default"),
                         ({"SecurityOpt": ["no-new-privileges:true"]}, "not the life's seccomp profile"),
                         ({"Mounts": _gate_info()["Mounts"] + [{"Destination": "/srv/hbp/life", "Name": "hbp_life-home",
                                                                "RW": False}]}, "mounts")):
        state, detail = rows(_gate_info(**change))["gate container"]
        assert state == "FAIL" and said in detail, (change, detail)
    assert rows(_gate_info(State={"Running": False})) == {"gate container": ("FAIL", "not running: ./hbp up")}
    # The stage without its setgid bit: what the gate's process stages would not be the gate's to read;
    # and the stage the life's, as it was before the gate had a process of its own.
    for stage in ("750 10008:10005", "2750 10001:10005"):
        monkeypatch.setattr(hbp, "exec_in", _exec_answers({"held": True, "why": "held"},
                                                          {"held": False, "why": "uid 10005 may not ask the gate container"},
                                                          {"held": True, "why": "held"}, stage=stage))
        state, detail = rows(_gate_info())["gate container"]
        assert state == "FAIL" and f"the stage is {stage}, not 2750 10008:10005" in detail
    monkeypatch.setattr(hbp, "exec_in", good)
    # Another account answered: red.
    monkeypatch.setattr(hbp, "exec_in", _exec_answers({"held": True, "why": "held"}, {"held": True, "why": "held"},
                                                      {"held": True, "why": "held"}))
    assert rows(_gate_info())["gate: who may ask"][0] == "FAIL"
    report = hbp.Report()
    hbp.check_gate(_cfg("spark", self_change_sandbox=False), Path("/x"), None, report)
    assert report.rows == []


def test_check_reads_the_gates_own_process_and_who_owns_the_lifes_code(monkeypatch):
    """./hbp check: the self-change gate's process runs as its own account, without network, with the
    life's home, its state and its socket (and, with the sandbox, the gate container's stage and
    socket); the life's home is root's and its code the gate's; the life has none of the gate
    container's mounts."""
    owners = ["0 751", "10008 755", "10008 755", "10008 755"]

    def info(service, **changes):
        mounts = {"selfchange": [("/srv/hbp/life", "life-home", True), ("/var/lib/hbp-selfchange", "selfchange-state", True),
                                 ("/run/hbp-selfchange", "selfchange-sock", True), ("/srv/hbp/gate-stage", "gate-stage", True),
                                 ("/run/hbp-gate", "gate-sock", False)],
                  "life": [("/srv/hbp/life", "life-home", True), ("/run/hbp-selfchange", "selfchange-sock", False)]}[service]
        out = {"State": {"Running": True}, "Config": {"User": "10008:10008" if service == "selfchange" else "10001:10001"},
               "HostConfig": {"NetworkMode": "none", "CapDrop": ["ALL"], "ReadonlyRootfs": True,
                              "SecurityOpt": ["no-new-privileges:true"]},
               "Mounts": [{"Destination": d, "Name": f"hbp_{n}", "RW": rw} for d, n, rw in mounts]}
        out.update(changes.get(service, {}))
        return out

    def rows(**changes):
        monkeypatch.setattr(hbp, "inspect", lambda docker, cfg, home, service: info(service, **changes))
        monkeypatch.setattr(hbp, "exec_in", lambda cfg, home, docker, service, command: subprocess.CompletedProcess(
            command, 0, "\n".join(changes.get("owners", owners)) + "\n", ""))
        report = hbp.Report()
        hbp.check_selfchange(_cfg("spark"), Path("/x"), None, report)
        return {name: (state, detail) for name, state, detail in report.rows}

    assert rows()["self-change gate"][0] == "ok"
    state, detail = rows(owners=["10001 750", "10001 755", "10001 755", "10001 755"])["self-change gate"]
    assert state == "FAIL" and "not root's 751 and the gate's (10008) 755" in detail       # the life's own, as before
    state, detail = rows(life={"Mounts": [{"Destination": "/run/hbp-gate", "Name": "hbp_gate-sock", "RW": False}]})[
        "self-change gate"]
    assert state == "FAIL" and "the life's container mounts the gate container's socket or stage" in detail
    state, detail = rows(selfchange={"Config": {"User": "10001:10001"}})["self-change gate"]
    assert state == "FAIL" and "runs as 10001:10001" in detail
    monkeypatch.setattr(hbp, "inspect", lambda docker, cfg, home, service: None)
    report = hbp.Report()
    hbp.check_selfchange(_cfg("spark"), Path("/x"), None, report)
    assert report.rows == [("self-change gate", "FAIL", "not running: ./hbp up")]


def test_check_says_where_the_gates_changes_are_tested(monkeypatch):
    """The life's own sandbox is for its helpers; where a change to its code is tested is the self-change
    gate's own process's to say, asked as the life through its socket (which also shows it reaches it)."""
    def rows(probe, status, cfg=None):
        def exec_in(cfg, home, docker, service, command):
            assert service == "life"
            if "refused.py" in " ".join(command):
                return subprocess.CompletedProcess(command, 0, json.dumps({"refused_all": True, "results": {}}), "")
            if command == hbp.GATE_STATUS:
                return subprocess.CompletedProcess(command, 0 if status else 1, json.dumps(status) if status else "",
                                                   "" if status else "the self-change gate does not answer")
            return subprocess.CompletedProcess(command, 0, json.dumps(probe), "")
        monkeypatch.setattr(hbp, "exec_in", exec_in)
        report = hbp.Report()
        hbp.check_life_sandbox(cfg or _cfg("spark"), Path("/x"), None, report)
        return {name: (state, detail) for name, state, detail in report.rows}

    covered = "it cannot mount a /proc of its own here: ... /proc/driver/nvidia is mounted over it"
    gate = {"ok": True, "mode": "auto", "effective": "auto", "where": "gate container", "where_why": "held there"}
    found = rows({"held": True, "why": "held: ..."}, gate)
    assert found["life: its helpers' sandbox"] == ("ok", "holds in the life's own container")
    assert found["self-change: where it is tested"][0] == "ok"
    assert "in the gate container, decided by the gate's own process" in found["self-change: where it is tested"][1]
    found = rows({"held": False, "why": covered}, gate)
    assert found["life: its helpers' sandbox"][0] == "skip" and "a helper it writes waits for you" in \
        found["life: its helpers' sandbox"][1]
    assert found["self-change: where it is tested"][0] == "ok"
    nowhere = rows({"held": True, "why": "held"}, {**gate, "effective": "propose", "where": "",
                                                    "where_why": "the gate container does not answer"})
    assert nowhere["self-change: where it is tested"][0] == "FAIL" and "propose" in nowhere["self-change: where it is tested"][1]
    assert "the gate container does not answer" in nowhere["self-change: where it is tested"][1]
    yours = rows({"held": True, "why": "held"}, {**gate, "mode": "propose", "effective": "propose", "where": ""})
    assert yours["self-change: where it is tested"] == ("skip", "propose, as you set it: every change waits for you")
    silent = rows({"held": True, "why": "held"}, {})
    assert silent["self-change: where it is tested"][0] == "FAIL" and "does not answer" in \
        silent["self-change: where it is tested"][1]


def test_check_says_how_the_life_has_its_gpu(tmp_path, monkeypatch):
    folder = tmp_path / "cdi"
    folder.mkdir()
    lib = tmp_path / "libcuda.so.1"
    lib.write_text("x")
    spec = {"cdiVersion": "0.5.0", "kind": "hbp.local/gpu", "devices": [{"name": "all", "containerEdits": {}}],
            "containerEdits": {"mounts": [{"hostPath": str(lib), "containerPath": "/usr/lib/libcuda.so.1",
                                           "options": ["ro", "bind"]}]}}
    (folder / "hbp-life.json").write_text(json.dumps(spec))
    cfg = _cfg("spark", life_gpu="cdi", cdi_dir=str(folder), life_gpu_why="CDI (hbp.local/gpu=all, ...)")
    asking = {"HostConfig": {"DeviceRequests": [{"Driver": "cdi", "DeviceIDs": ["hbp.local/gpu=all"]}]}}

    def row(cfg, life):
        report = hbp.Report()
        hbp.check_life_gpu(cfg, life, report)
        return report.rows[0][1:] if report.rows else None

    assert row(cfg, asking) == ("ok", "CDI (hbp.local/gpu=all, ...)")
    state, detail = row(cfg, {"HostConfig": {"DeviceRequests": [{"Driver": "nvidia", "Count": -1}]}})
    assert state == "FAIL" and "does not ask for hbp.local/gpu=all" in detail
    lib.unlink()
    state, detail = row(cfg, asking)
    assert state == "FAIL" and "gone" in detail and "hbp-cdi" in detail
    state, detail = row(_cfg("spark", life_gpu="runtime", life_gpu_why="NVIDIA's runtime hook, not CDI: off"),
                        {"HostConfig": {}})
    assert state == "skip" and "gate container" in detail and "not CDI: off" in detail
    assert row({**_cfg("spark"), "variant": "cpu"}, {"HostConfig": {}}) is None


@pytest.mark.skipif(shutil.which("systemd-analyze") is None, reason="systemd-analyze is not here")
def test_the_boot_unit_writes_the_spec_before_docker_and_passes_systemd_analyze():
    unit = (CONTAINER / "hbp-cdi.service").read_text()
    assert "Before=docker.service" in unit and "WantedBy=multi-user.target" in unit and "Type=oneshot" in unit
    assert "ExecStart=/usr/bin/python3 -I /usr/local/lib/hbp/cdi.py write --out /etc/cdi/hbp-life.json" in unit
    done = subprocess.run(["systemd-analyze", "verify", "--man=no", str(CONTAINER / "hbp-cdi.service")],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
