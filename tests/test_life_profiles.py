"""The life's container profiles for the self-change gate's sandbox (deploy/container/README.md),
without Docker: the seccomp profile is Docker's own default plus exactly the additions (so it
can be refreshed from upstream), refuses what the default refuses, and lets unshare make only
the namespaces the sandbox makes; the AppArmor profile is docker-default with `userns,` and
the sandbox's mounts; the life's service uses both, and ./hbp sets them up by default on the
Spark, loads hbp-life as root where the machine has AppArmor, and says so.

In the containers: tests/test_selfchange_container.py (HBP_DOCKER_TESTS=1)."""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
CONTAINER = REPO / "deploy" / "container"


def _load(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module


seccomp_life = _load("hbp_seccomp_life", CONTAINER / "seccomp_life.py")
refused = _load("hbp_refused", CONTAINER / "refused.py")
hbp = _load("hbp_cli_profiles", REPO / "hbp")

UPSTREAM = json.loads((CONTAINER / "seccomp-default.json").read_text())
LIFE = json.loads((CONTAINER / "seccomp-life.json").read_text())
ADDED = {"unshare", "mount", "fsopen", "fsconfig", "fsmount", "move_mount", "open_tree", "mount_setattr"}
#: What Docker's default refuses a container without capabilities, and the life's must too.
STILL_REFUSED = ("keyctl", "add_key", "request_key", "bpf", "kexec_load", "kexec_file_load", "init_module",
                 "finit_module", "delete_module", "perf_event_open", "io_uring_setup", "io_uring_enter",
                 "io_uring_register", "setns", "pivot_root", "umount2", "umount", "fspick", "open_by_handle_at",
                 "swapon", "swapoff", "reboot", "acct", "quotactl", "lookup_dcookie", "syslog", "iopl",
                 "ioperm", "settimeofday", "clock_settime", "sethostname", "setdomainname", "fanotify_init",
                 "userfaultfd", "nfsservctl", "vm86")
CLONE_NEWNS, CLONE_NEWIPC, CLONE_NEWPID, CLONE_NEWNET = 0x00020000, 0x08000000, 0x20000000, 0x40000000
CLONE_NEWTIME, CLONE_NEWCGROUP, CLONE_NEWUTS, CLONE_NEWUSER = 0x80, 0x02000000, 0x04000000, 0x10000000


def _applies(rule: dict, arch: str) -> bool:
    """Whether a rule applies to a container with no capabilities on ``arch`` (Docker's names)."""
    includes, excludes = rule.get("includes") or {}, rule.get("excludes") or {}
    if includes.get("caps"):
        return False
    if includes.get("arches") and arch not in includes["arches"]:
        return False
    if arch in (excludes.get("arches") or []):
        return False
    return True


def _allowed(profile: dict, arch: str) -> dict:
    """syscall -> the conditions under which it is allowed (None: always) for ``arch``."""
    out: dict = {}
    for rule in profile["syscalls"]:
        if rule["action"] != "SCMP_ACT_ALLOW" or not _applies(rule, arch):
            continue
        for name in rule["names"]:
            if rule.get("args"):
                if out.get(name, ()) is not None:
                    out.setdefault(name, []).append(json.dumps(rule["args"], sort_keys=True))
            else:
                out[name] = None
    return out


# ------------------------------------------------------------------ seccomp
def test_the_life_profile_is_dockers_default_plus_the_additions_and_can_be_refreshed():
    assert seccomp_life.check() == ""
    assert seccomp_life.upstream_problem() == ""
    # Upstream itself, unchanged: every key, every rule in its order; the additions at the end.
    assert {k: v for k, v in LIFE.items() if k != "syscalls"} == {k: v for k, v in UPSTREAM.items() if k != "syscalls"}
    count = len(UPSTREAM["syscalls"])
    assert LIFE["syscalls"][:count] == UPSTREAM["syscalls"]
    assert LIFE["syscalls"][count:] == seccomp_life.ADDITIONS
    assert LIFE["defaultAction"] == "SCMP_ACT_ERRNO"
    for rule in seccomp_life.ADDITIONS:                        # each says it was added, and by whom
        assert rule["comment"].startswith("Added for the life's container")
        assert rule["action"] == "SCMP_ACT_ALLOW" and not rule.get("includes") and not rule.get("excludes")


def test_it_allows_exactly_the_sandboxs_calls_beyond_the_default(monkeypatch):
    for arch in ("amd64", "arm64"):
        before, after = _allowed(UPSTREAM, arch), _allowed(LIFE, arch)
        changed = {name for name in set(before) | set(after) if before.get(name, "no") != after.get(name, "no")}
        assert changed == ADDED, (arch, changed)
        for name in STILL_REFUSED:
            assert name not in after, (arch, name)
        # clone keeps upstream's rule (no namespace flags), clone3 still answers ENOSYS.
        assert after["clone"] == before["clone"]
        clone3 = [r for r in LIFE["syscalls"] if "clone3" in r["names"] and _applies(r, arch)]
        assert [(r["action"], r.get("errnoRet")) for r in clone3] == [("SCMP_ACT_ERRNO", 38)]


@pytest.mark.parametrize("flags,allowed", [
    (CLONE_NEWUSER | CLONE_NEWNS | CLONE_NEWNET | CLONE_NEWIPC | CLONE_NEWPID, True),    # the sandbox's
    (CLONE_NEWUSER | CLONE_NEWNET, True),                     # the tool sandbox's (brain/agency/tools.py)
    (CLONE_NEWUSER, True),
    (CLONE_NEWNS, False),                                     # never without a user namespace
    (CLONE_NEWNET, False),
    (CLONE_NEWUSER | CLONE_NEWUTS, False),                    # nor the namespaces it does not make
    (CLONE_NEWUSER | CLONE_NEWCGROUP, False),
    (CLONE_NEWUSER | CLONE_NEWTIME, False),
])
def test_unshare_makes_a_user_namespace_and_only_the_sandboxs_others(flags, allowed):
    (rule,) = [r for r in LIFE["syscalls"] if r["names"] == ["unshare"]]
    (arg,) = rule["args"]
    assert arg["op"] == "SCMP_CMP_MASKED_EQ" and arg["index"] == 0
    assert ((flags & arg["value"]) == arg["valueTwo"]) is allowed


def test_the_refusal_probe_knows_every_call_on_both_machines():
    names = {"keyctl", "add_key", "request_key", "bpf", "kexec_load", "init_module", "finit_module", "delete_module",
             "setns", "pivot_root", "umount2", "clone", "clone3", "unshare", "mount", "fsopen"}
    for arch, numbers in refused.NUMBERS.items():
        assert names <= set(numbers), arch
        assert set(numbers) == set(refused.NUMBERS["x86_64"])
        assert len(set(numbers.values())) == len(numbers), arch       # no number twice
    for name in ("keyctl", "bpf", "kexec_load", "init_module", "mount (outside a user namespace)"):
        assert name in refused.attempts(refused.NUMBERS["x86_64"])


# ------------------------------------------------------------------ AppArmor
PROFILE = (CONTAINER / "apparmor-hbp-life").read_text()
RULES = [line.split("#")[0].strip() for line in PROFILE.splitlines() if line.split("#")[0].strip()]
#: docker-default's own rules (moby/profiles apparmor/template.go at apparmor/v0.3.1, as Docker
#: renders it for a daemon that runs unconfined), the name hbp-life; all kept but `deny mount,`.
DOCKER_DEFAULT = [
    "network,", "deny network ax25,", "deny network ipx,", "deny network appletalk,", "deny network netrom,",
    "deny network rose,", "deny network econet,", "deny network atmsvc,", "deny network irda,",
    "deny network wanpipe,", "deny network isdn,", "deny network caif,", "deny network alg,",
    "deny network vsock,", "capability,", "file,", "umount,", "deny @{PROC}/* w,",
    "deny @{PROC}/{[^1-9/],[^1-9/][^0-9/],[^1-9s/][^0-9y/][^0-9s/],[^1-9/][^0-9/][^0-9/][^0-9/]*}/** w,",
    "deny @{PROC}/sys/[^k]** w,", "deny @{PROC}/sys/kernel/{?,??,[^s][^h][^m]**} w,",
    "deny @{PROC}/sysrq-trigger rwklx,", "deny @{PROC}/kcore rwklx,",
    "deny /sys/[^f]*/** wklx,", "deny /sys/f[^s]*/** wklx,", "deny /sys/fs/[^c]*/** wklx,",
    "deny /sys/fs/c[^g]*/** wklx,", "deny /sys/fs/cg[^r]*/** wklx,", "deny /sys/firmware/** rwklx,",
    "deny /sys/devices/virtual/powercap/** rwklx,", "deny /sys/kernel/security/** rwklx,",
    "signal (receive) peer=unconfined,", "signal (receive) peer=runc,", "signal (receive) peer=crun,",
    'signal (send,receive) peer="hbp-life",', 'signal (send,receive) peer="hbp-life//&unconfined",',
    'ptrace (trace,tracedby,read,readby) peer="hbp-life",',
    'ptrace (trace,tracedby,read,readby) peer="hbp-life//&unconfined",',
]


def test_the_apparmor_profile_is_docker_default_with_userns_and_the_sandboxs_mounts():
    assert "abi <abi/4.0>," in RULES and "include <tunables/global>" in RULES
    assert "profile hbp-life flags=(attach_disconnected,mediate_deleted) {" in RULES
    assert "include <abstractions/base>" in RULES
    for rule in DOCKER_DEFAULT:
        assert rule in RULES, rule
    assert "deny mount," not in RULES
    assert {"userns,", "unix,", "mqueue,"} <= set(RULES)                   # ABI 4.0: named
    assert "io_uring," not in RULES and "pivot_root," not in RULES and "change_profile," not in RULES
    mounts = [r for r in RULES if r.startswith(("mount", "remount"))]
    assert mounts and all(" -> " in r or r.startswith("remount") for r in mounts)
    # New mounts only of the two kinds the sandbox makes, proc only on /proc.
    assert {m.group(1) for r in mounts for m in [re.search(r"fstype=(\S+)", r)] if m} == {"tmpfs", "proc"}
    assert "mount fstype=proc options=(rw, nosuid, nodev, noexec) proc -> /proc/," in mounts
    assert "mount options=(rw, make-rprivate) -> /," in mounts
    remounts = [r for r in mounts if r.startswith("remount")]
    assert remounts and all("ro," in r and " rw" not in r for r in remounts)


def test_what_docker_masks_is_refused_by_the_profile_instead():
    """systempaths=unconfined lifts Docker's masks (moby daemon/pkg/oci/defaults.go) for the
    sandbox's own /proc; hbp-life refuses each of those paths instead."""
    text = PROFILE
    for masked in ("acpi", "asound", "scsi"):
        assert re.search(r"deny @\{PROC\}/\{[a-z,]*" + masked, text), masked
    for masked in ("interrupts", "keys", "latency_stats", "sched_debug", "timer_list", "timer_stats"):
        assert re.search(r"deny @\{PROC\}/\{[a-z_,]*" + masked + r"[a-z_,]*\} rwklx", text), masked
    assert "deny @{PROC}/kcore rwklx," in RULES and "deny /sys/firmware/** rwklx," in RULES
    assert "deny /sys/devices/virtual/powercap/** rwklx," in RULES
    assert "deny /sys/devices/system/cpu/cpu[0-9]*/thermal_throttle/{,**} rwklx," in RULES
    assert "deny @{PROC}/{bus,fs,irq,sys}/** w," in RULES and "deny @{PROC}/sysrq-trigger rwklx," in RULES


# ------------------------------------------------------------------ the life's service, and ./hbp
def test_the_lifes_service_uses_both_profiles_and_keeps_everything_else():
    yaml = pytest.importorskip("yaml")
    data = yaml.safe_load((REPO / "deploy" / "compose.selfchange.yaml").read_text())
    assert list(data["services"]) == ["life", "selfchange", "gate", "provision-spark"]
    life = data["services"]["life"]
    # Of the life, only its profiles change (its helpers' sandbox); the gate container's stage and
    # socket are the self-change gate's own process's, never the life's.
    assert list(life) == ["security_opt"]
    options = life["security_opt"]
    assert options == ["seccomp=./container/seccomp-life.json", "apparmor=hbp-life", "systempaths=unconfined"]
    assert not any("unconfined" in o for o in options if o.startswith(("seccomp", "apparmor")))
    # no-new-privileges stays, from compose.yaml (Compose adds these to it; repeated here, it
    # was refused by a Compose that keeps the repeat: tests/test_compose_files.py).
    base = yaml.safe_load((REPO / "deploy" / "compose.yaml").read_text())
    assert base["services"]["life"]["security_opt"] == base["services"]["gate"]["security_opt"] \
        == ["no-new-privileges:true"]
    # compose reads the profile relative to the first file's folder (deploy/).
    assert (REPO / "deploy" / options[0].split("=", 1)[1]).resolve() == (CONTAINER / "seccomp-life.json")
    keeper = data["services"]["selfchange"]
    assert keeper["environment"] == {"HBP_GATE_SOCKET": "/run/hbp-gate/gate.sock", "HBP_GATE_STAGE": "/srv/hbp/gate-stage"}
    assert keeper["volumes"] == ["gate-stage:/srv/hbp/gate-stage", "gate-sock:/run/hbp-gate:ro"]   # its socket: read-only
    assert "security_opt" not in keeper           # it may write the life's code: no exception of its own
    # The gate container runs under exactly the life's profiles, and nothing else of it is changed here.
    assert data["services"]["gate"] == {"security_opt": options}
    assert data["services"]["provision-spark"] == {"volumes": ["gate-stage:/srv/hbp/gate-stage",
                                                               "gate-sock:/run/hbp-gate"]}


def _cfg(*roles, **spark):
    cfg = hbp.defaults()
    cfg["roles"] = list(roles)
    cfg["spark"].update(spark)
    return cfg


def test_the_sandbox_is_on_by_default_on_the_spark_and_an_older_off_was_only_the_old_default(tmp_path):
    overlay = hbp.DEPLOY / "compose.selfchange.yaml"
    assert overlay in hbp.compose_files(_cfg("spark")) and overlay in hbp.compose_files(_cfg("all"))
    assert overlay not in hbp.compose_files(_cfg("world")) and overlay not in hbp.compose_files(_cfg("gpu"))
    assert overlay not in hbp.compose_files(_cfg("spark", self_change_sandbox=False))
    home = tmp_path / "hbp"
    home.mkdir()
    old = hbp.defaults()
    old.update(version=1, roles=["spark"])
    old["spark"]["self_change_sandbox"] = False                    # what version 1 saved by default
    (home / "hbp.json").write_text(json.dumps(old))
    assert hbp.load(home)["spark"]["self_change_sandbox"] is True
    old.update(version=2)                                          # an owner's own "off" stays off
    (home / "hbp.json").write_text(json.dumps(old))
    assert hbp.load(home)["spark"]["self_change_sandbox"] is False


def test_setup_loads_hbp_life_as_root_where_there_is_apparmor_and_up_will_not_start_without_it(tmp_path,
                                                                                               monkeypatch):
    monkeypatch.setenv("HBP_HOME", str(tmp_path / "hbp"))
    ran = []
    real = hbp.Docker.__init__

    def recording(self, dry=False, verbose=False):
        real(self, dry=True, verbose=False)
        ran.append(self)

    monkeypatch.setattr(hbp.Docker, "__init__", recording)
    monkeypatch.setattr(hbp, "APPARMOR_TARGET", tmp_path / "etc-apparmor.d" / "hbp-life")
    monkeypatch.setattr(hbp, "apparmor_enabled", lambda *a: True)
    monkeypatch.setattr(hbp.os, "geteuid", lambda: 1000)
    monkeypatch.setattr(hbp.shutil, "which", lambda name: f"/usr/bin/{name}")
    setup = ["setup", "spark", "--yes", "--owner-name", "Kari", "--world", "worldpc", "--anchors", "", "--no-build",
             "--cpu", "--owner-uid", "1000:1000"]
    assert hbp.main(setup) == 0
    words = [" ".join(c) for d in ran for c in d.ran]
    loads = [w for w in words if "apparmor_parser -r" in w]
    assert loads and loads[0].startswith("sudo -n sh -c install -D -m 0644 ")       # --yes: no password prompt
    assert f"{hbp.APPARMOR_SOURCE} {hbp.APPARMOR_TARGET} && apparmor_parser -r {hbp.APPARMOR_TARGET}" in loads[0]
    # The machine has no AppArmor: nothing to load, and the life's container has its seccomp profile only.
    ran.clear()
    monkeypatch.setattr(hbp, "apparmor_enabled", lambda *a: False)
    assert hbp.main(setup) == 0
    assert not [c for d in ran for c in d.ran if "apparmor_parser" in " ".join(c)]
    # Up, where hbp-life cannot be loaded: it says why and what to do, and starts nothing.
    monkeypatch.setattr(hbp, "apparmor_enabled", lambda *a: True)
    monkeypatch.setattr(hbp, "load_apparmor", lambda *a: (False, "sudo -n sh ... failed"))
    with pytest.raises(SystemExit, match="(?s)hbp-life is not loaded.*apparmor_parser -r.*--no-self-change-sandbox"):
        hbp.main(["up"])
    # Turned off by the owner: no profile is needed, and none is loaded.
    ran.clear()
    assert hbp.main([*setup, "--no-self-change-sandbox"]) == 0
    assert hbp.compose_files(hbp.load()) == [hbp.COMPOSE]
    assert not [c for d in ran for c in d.ran if "apparmor_parser" in " ".join(c)]


def test_check_reads_the_profiles_the_life_runs_under(monkeypatch):
    ours = json.loads((CONTAINER / "seccomp-life.json").read_text())
    life = {"AppArmorProfile": "hbp-life",
            "HostConfig": {"SecurityOpt": ["no-new-privileges:true", "seccomp=" + json.dumps(ours, separators=(",", ":")),
                                           "apparmor=hbp-life"], "MaskedPaths": [], "ReadonlyPaths": []}}
    monkeypatch.setattr(hbp, "apparmor_enabled", lambda *a: True)
    report = hbp.Report()
    hbp.check_life_profiles(_cfg("spark"), life, report)
    assert [state for _, state, _ in report.rows] == ["ok", "ok", "ok"], report.rows
    # Docker's defaults where the sandbox is on: red, with the reason.
    plain = {"AppArmorProfile": "docker-default", "HostConfig": {"SecurityOpt": ["no-new-privileges:true"]}}
    report = hbp.Report()
    hbp.check_life_profiles(_cfg("spark"), plain, report)
    assert [state for _, state, _ in report.rows] == ["FAIL", "FAIL", "FAIL"], report.rows
    # A machine without AppArmor: hbp-life is skipped, and the lifted masks are said plainly.
    monkeypatch.setattr(hbp, "apparmor_enabled", lambda *a: False)
    life["AppArmorProfile"] = ""
    report = hbp.Report()
    hbp.check_life_profiles(_cfg("spark"), life, report)
    assert [state for _, state, _ in report.rows] == ["ok", "skip", "skip"], report.rows


def test_the_probe_names_what_covers_proc(tmp_path):
    sys.path.insert(0, str(REPO))
    from brain.guard import containment

    info = tmp_path / "mountinfo"
    info.write_text(
        "22 1 0:21 / / ro,relatime - overlay overlay rw\n"
        "23 22 0:22 / /proc rw,nosuid,nodev,noexec,relatime - proc proc rw\n"
        "24 23 0:23 / /proc/driver/nvidia ro,nosuid,nodev,noexec,relatime - tmpfs tmpfs ro,mode=555\n"
        "25 23 0:24 /null /proc/keys rw,nosuid - devtmpfs udev rw\n"
        "26 22 0:25 / /srv/hbp/life rw,relatime - ext4 /dev/sda1 rw\n")
    assert containment.mounts_over_proc(str(info)) == ["/proc/driver/nvidia", "/proc/keys"]
    assert containment.mounts_over_proc(str(tmp_path / "none")) == []


# ------------------------------------------------------------------ the life says it at its start
def test_the_life_says_at_its_start_whether_its_changes_are_its_own(monkeypatch):
    """Its code changes are the gate's own process's to decide (brain/guard/gatekeeper.py): with none
    for it, self-change is off, and it says so loudly; its helpers run in its own containment."""
    sys.path.insert(0, str(REPO))
    import live_in_world
    from brain.guard import containment, gatekeeper

    from types import SimpleNamespace

    said = []
    monkeypatch.delenv(gatekeeper.SOCKET_ENV, raising=False)
    monkeypatch.setattr(containment, "available", lambda: (True, "held: ..."))
    args = SimpleNamespace(self_change=None, world="ws://world:8800", self_approve_tools="on")
    assert live_in_world.say_self_change(args, log=said.append) == "off"
    assert said[0].startswith("[self-change] OFF: no gate process is set up for this life")
    assert "a helper it approves itself runs contained" in said[-1]
    monkeypatch.setattr(containment, "available", lambda: (False, "namespaces are not allowed here (unshare: ...)"))
    assert live_in_world.say_self_change(args, log=said.append) == "off"
    assert "does NOT hold here (namespaces are not allowed here" in said[-1] and "waits for the owner" in said[-1]
    args = SimpleNamespace(self_change="off", world="ws://world:8800", self_approve_tools="off")
    assert live_in_world.say_self_change(args, log=said.append) == "off"
    assert said[-1] == "[self-change] off, as the owner set it (--self-change off)"
