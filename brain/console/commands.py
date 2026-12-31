"""The console's ``./hbp`` commands: ``status --json``, ``place``, ``console``, and the door's rule.

``./hbp`` (on the host, standard library only) loads this module and calls it with itself
(``H``: its settings, its Docker, its fit), so the console's commands live beside the console
and ``./hbp`` keeps only a line for each:

* ``status_json``: ``./hbp status --json`` (schema ``hbp-status/1``): this machine (its roles, its
  load now), its containers, every machine as ``./hbp fit`` lists them and where fit places each
  part, what each enrolled machine last reported (and when it last found the main machine again),
  the placement plan, the trip, the nightly backup's outcome, the folder for full backups, a restore
  waiting for the life to start, which machine is the main one, and the disk the volumes are on.
* ``place``: ``./hbp place [PART MACHINE[:CARD] [--mode M] | --auto]``: the placement plan
  (``brain/placement.py``) changed one part at a time (or as fit places it), checked by
  ``brain/machines.py``'s rules, saved, and applied: on this machine by ``./hbp up`` (its GPU hosts
  and each container's card: compose.cards.yaml); on another, by its machine agent (``agent.py``).
* ``console``: ``./hbp console serve | install | token | url``: the manager (``manager.py``), its
  systemd user unit, its token, where the page is.
* ``door_rule``: the door's server for the console (port ``manager.PORT`` on the home network,
  to the manager on loopback).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from . import manager as M
from .. import placement as P
from . import views

UNIT = "hbp-console.service"
AGENT_UNIT = "hbp-agent.service"


# ------------------------------------------------------------------ ./hbp status --json
def _services(H, cfg: dict, home: Path, docker) -> List[Dict[str, object]]:
    """This machine's containers as ``docker compose ps`` says them: service, state, health."""
    if docker.dry:
        return []
    text = docker.output([*H.compose(cfg, home, H.role_profiles(cfg)), "ps", "-a", "--format", "json"], check=False)
    rows: List[dict] = []
    text = text.strip()
    if text.startswith("["):
        try:
            rows = json.loads(text)
        except ValueError:
            rows = []
    else:
        for line in text.splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
    return [{"service": r.get("Service"), "state": r.get("State"), "health": r.get("Health") or "",
             "status": r.get("Status") or ""} for r in rows if isinstance(r, dict)]


def _disk(H, home: Path, docker) -> Dict[str, object]:
    """The disk the volumes are on (Docker's root): its size, use and free bytes, and how fast it
    fills, from the owner's samples of it (``disk.jsonl``, one a line, kept by the nightly backup's
    job) where there are any spanning a day or more."""
    root = ""
    if not docker.dry:
        root = docker.output(["docker", "info", "--format", "{{.DockerRootDir}}"], check=False).strip()
    path = Path(root) if root and Path(root).exists() else Path.home()
    try:
        usage = shutil.disk_usage(path)
    except OSError:
        return {}
    out: Dict[str, object] = {"path": str(path), "total": usage.total, "used": usage.used, "free": usage.free,
                              "rate_per_day": None}
    samples = []
    for name in ("disk.jsonl", "backup/disk.jsonl"):
        try:
            for line in (home / name).read_text().splitlines():
                row = json.loads(line)
                if isinstance(row, dict) and "t" in row and "used" in row:
                    samples.append(row)
        except (OSError, ValueError):
            continue
    samples.sort(key=lambda r: float(r["t"]))
    if len(samples) >= 2 and float(samples[-1]["t"]) - float(samples[0]["t"]) >= 86400:
        first, last = samples[0], samples[-1]
        out["rate_per_day"] = (float(last["used"]) - float(first["used"])) / (float(last["t"]) - float(first["t"])) * 86400
    return out


def _json_file(path: Path) -> Dict[str, object]:
    """A JSON object from ``path``, or {}."""
    try:
        value = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def status_json(H, cfg: dict, home: Path, docker) -> Dict[str, object]:
    """``./hbp status --json`` (the module docstring), JSON-ready."""
    fit = H.fit_module()
    here = H.fit_here(fit)
    enrolled = H.fit_enrolled(cfg, home, docker, fit) if not docker.dry else []
    listed = fit.inventory(here, enrolled)
    placement = fit.place(listed)
    machines = H.load_machines(home)
    reports = []
    for name, entry in sorted(machines.items()):
        if name == "this" or not isinstance(entry, dict):
            continue
        agent = _json_file(home / "agents" / f"{name}.json")
        reported = (entry.get("reported") or {}).get("at") or ""
        when = agent.get("t") or 0.0
        if not when and reported:
            try:
                import datetime as dt

                when = dt.datetime.fromisoformat(reported).timestamp()
            except ValueError:
                when = 0.0
        reports.append({"name": name, "connected": bool(agent.get("connected")), "t": when,
                        "load": agent.get("load") or {}, "applied": agent.get("applied") or {},
                        "followed": agent.get("followed") or {}, "can": agent.get("can") or [],
                        "latency": entry.get("latency") or {},
                        "paired": (home / "agents" / f"{name}.key").exists()})
    try:
        plan = P.load(home, strict=True) or None
        plan_error = ""
    except P.PlanError as error:
        plan, plan_error = None, str(error)
    return {"schema": "hbp-status/1", "t": time.time(), "life": _life(H, cfg, home, docker),
            "this": {"name": here.name, "roles": H.roles_of(cfg), "load": views.live_load()},
            "services": _services(H, cfg, home, docker),
            "fit_machines": [_with_cpu(m) for m in listed], "fit_placement": placement.as_dict(),
            "reports": reports, "plan": plan, "plan_error": plan_error,
            "trip": H.trip_state(home), "backup": _json_file(home / "backup" / "status.json"),
            "backup_target": (cfg.get("backup") or {}).get("to") if isinstance(cfg.get("backup"), dict) else None,
            "backup_folder": H.backup_folder(cfg), "restored": _json_file(home / H.RESTORED) or None,
            "main": _json_file(home / "main.json"),
            "disk": _disk(H, home, docker), "images_behind": H.images_behind(cfg, docker),
            "settings": H.console_settings(cfg, home)}


def _life(H, cfg: dict, home: Path, docker) -> Dict[str, object]:
    """On the main machine: whether the life is a newborn (no brain yet: its infancy, here or on a rented
    card with ``./hbp trip out --infancy``, is ahead of it) and where it is in its infancy now."""
    if docker.dry or "spark" not in H.roles_of(cfg) or H.away(home):
        return {}
    done = docker.run(H.as_life_command(cfg, home, docker, ["test", "-e", H.LIFE_CHECKPOINT], interactive=False),
                      check=False, capture=True)
    # What its terminal's typed lines say, from its page: its tick, how it is, its name, the embodied measures.
    return {"newborn": done.returncode == 1, "growing": H.life_growing(cfg, home, docker), **H.life_now(cfg, home, docker)}


def _with_cpu(machine) -> Dict[str, object]:
    """A machine as fit lists it, with this machine's CPU where fit did not say it (``_cpu_of``)."""
    out = machine.as_dict()
    if machine.source == "here" and not out.get("cpu"):
        try:
            out["cpu"] = _cpu_of()
        except (OSError, ValueError):
            out["cpu"] = {}
    return out


def _cpu_of() -> Dict[str, object]:
    """This machine's CPU: its model, cores and clock as ``/proc/cpuinfo`` says them, and its widest
    vector (AVX-512, AVX2 with FMA, AVX) as floating-point operations a cycle a core."""
    text = Path("/proc/cpuinfo").read_text()
    model, ghz, flags = "", 0.0, set()
    for line in text.splitlines():
        key, _, value = line.partition(":")
        key = key.strip()
        if key == "model name" and not model:
            model = value.strip()
        elif key == "cpu MHz" and not ghz:
            ghz = round(float(value) / 1000, 1)
        elif key == "flags" and not flags:
            flags = set(value.split())
    per = 64 if "avx512f" in flags else 32 if {"avx2", "fma"} <= flags else 16 if "avx" in flags else 8
    return {"model": model, "cores": os.cpu_count() or 0, "ghz": ghz, "flops_per_cycle": per,
            "bf16": "avx512_bf16" in flags or "amx_bf16" in flags}


# ------------------------------------------------------------------ ./hbp place
def _inventory(H, args) -> Tuple[Optional[dict], Path, object, list, object]:
    """The settings (None on a machine not set up), the settings folder, Docker (or None), every
    machine as fit lists them, and fit's placement of them."""
    fit = H.fit_module()
    home = H.hbp_home()
    cfg, docker = None, None
    if (home / "hbp.json").exists():
        cfg, home, docker = H.prepared(args)
    enrolled = H.fit_enrolled(cfg, home, docker, fit) if cfg is not None else []
    listed = fit.inventory(H.fit_here(fit), enrolled)
    return cfg, home, docker, listed, fit.place(listed)


def place_settings(H, cfg: dict, plan: Dict[str, object], here: str) -> List[Dict[str, str]]:
    """What the plan changes in this machine's own settings: on a machine with the gpu role, its GPU
    hosts (``gpu.hosts``) left to the plan ("": ``./hbp`` takes the plan's parts here), or ``none``
    when the plan gives it no GPU host. Each ``{"setting", "from", "to"}``."""
    if cfg is None or "gpu" not in H.roles_of(cfg):
        return []
    mine = P.assignment(plan, here)["roles"]
    want = "" if any(r in mine for r in P.HOSTS) else "none"
    now = (cfg.get("gpu") or {}).get("hosts") or ""
    return [] if now == want else [{"setting": "gpu.hosts", "from": now or "(the plan's)", "to": want or "(the plan's)",
                                    "value": want}]


def place(H, args) -> int:
    """``./hbp place``: show the plan, or change one part (``ROLE MACHINE[:CARD]``, ``--mode``) or
    all of them (``--auto``), save it and apply it (the module docstring). The life and the world
    move to another machine only with their data (``./hbp move``): refused here, saying so."""
    cfg, home, docker, listed, fitted = _inventory(H, args)
    by_name = {m.name: m.as_dict() for m in listed}
    here = next((m.name for m in listed if m.source == "here"), "")
    try:
        saved = P.load(home, strict=True) or None
    except P.PlanError as error:
        raise SystemExit(str(error)) from None
    auto = P.from_fit({"machines": list(by_name.values()), "placement": fitted.as_dict()},
                      (cfg or {}).get("spark", {}).get("preset") or "")
    plan = saved or auto
    if args.auto:
        new = auto
    elif args.role == "night-teacher":
        # Its teacher by night (brain/night_teacher.py): the owner's choice over fit's, or off.
        if not args.target:
            raise SystemExit("./hbp place night-teacher MACHINE[:CARD] (beside the advisor), or off")
        try:
            if args.target == "off":
                new = P.set_night_teacher(plan, None, None)
            else:
                machine, card = P.parse_target(args.target)
                if machine not in by_name:
                    raise P.PlanError(f"no machine called {machine} here ({', '.join(by_name) or 'none'})")
                advisor = (P.entries(plan).get("advisor") or {}).get("machine") or ""
                new = P.set_night_teacher(plan, by_name[machine], card, advisor)
        except P.PlanError as error:
            raise SystemExit(str(error)) from None
    elif args.role:
        if not args.target:
            raise SystemExit("./hbp place ROLE MACHINE[:CARD]: say where (xeon:1, laptop:0, xeon:cpu)")
        try:
            machine, card = P.parse_target(args.target)
            if machine not in by_name:
                raise P.PlanError(f"no machine called {machine} here ({', '.join(by_name) or 'none'})")
            before = P.entries(plan).get(args.role) or {}
            if args.role in P.STATEFUL and before.get("machine") and before.get("machine") != machine:
                raise P.PlanError(f"{P.WORDS[args.role]} moves to another machine with everything it keeps: "
                                  f"./hbp move {args.role} {args.target} (it pauses, packs, sends, checks, then starts "
                                  f"there; the old machine keeps its copy)")
            new = P.assign(plan, args.role, by_name[machine], card, args.mode or "")
        except P.PlanError as error:
            raise SystemExit(str(error)) from None
    else:
        shown = {"saved": saved is not None, "plan": plan, "here": here}
        if args.json:
            print(json.dumps(shown, indent=1, sort_keys=True))
            return 0
        print(f"The placement plan ({P.path(home)}{'' if saved else ': not saved yet, what ./hbp fit places'}):")
        for role in P.PARTS:
            where = P.entries(plan).get(role)
            mode = f", {where.get('mode')}" if where and where.get("mode") else ""
            print(f"  {role:8s} {P.target_words(where)}{mode}")
        if plan.get("shards"):
            print(f"  shards   {', '.join(plan['shards'])}")
        if plan.get("night_teacher"):
            print(f"  {H.night_teacher_module().words(plan['night_teacher'])}")
        return 0
    # The life and the world go to another machine only with their data (./hbp move), never by a plan
    # written over them: fit's placement (--auto) may prefer another machine for either.
    elsewhere = P.stateful_moves(saved, new)
    if elsewhere:
        raise SystemExit(f"Nothing placed: {P.move_words(elsewhere)}.")
    moved = P.changes(saved, new)
    night_before, night_after = (saved or {}).get("night_teacher"), new.get("night_teacher")
    if night_after != night_before:
        print(f"  {H.night_teacher_module().words(night_before or {})} -> {H.night_teacher_module().words(night_after)}")
    if not moved and night_after == night_before:
        print("Nothing changes: the plan is already so." if saved else "")
        if saved:
            return 0
    for change in moved:
        if change["part"] == "shard":
            print(f"  core shards: {', '.join(change['from']) or 'none'} -> {', '.join(change['to']) or 'none'}")
            continue
        print(f"  {P.WORDS[change['part']]}: {P.target_words(change['from'])} -> {P.target_words(change['to'])}"
              + (f" ({change['to'].get('mode')})" if change["to"] and change["to"].get("mode") else ""))
    settings = place_settings(H, cfg, new, here)
    for change in settings:
        print(f"  this machine's {change['setting']}: {change['from']} -> {change['to']}")
    if not ((args.yes or H.tty()) and H.confirm("Save this placement and apply it?", True, args.yes)):
        print("Nothing changed (--yes saves and applies it without asking).")
        return 1
    P.save(home, new, by=args.by or "./hbp place" + (" --auto" if args.auto else ""))
    if cfg is not None:
        for change in settings:
            section, key = change["setting"].split(".", 1)
            cfg[section][key] = change["value"]
        if settings:
            H.save(cfg, home)
        cfg["placement"] = P.load(home)
        H.render(cfg, home)                        # compose.cards.yaml: each container on its card
    print(f"Saved: {P.path(home)}.")
    touched = P.machines_touched(moved) or ([here] if not saved else [])
    code = 0
    if here in touched and cfg is not None and not args.no_apply:
        print("Applying it here (./hbp up):")
        up = H.parser().parse_args(["up"] + (["--dry-run"] if getattr(args, "dry_run", False) else []))
        code = H.cmd_up(up)
    for name in touched:
        if name == here:
            continue
        print(f"On {name}: its machine agent applies its part of the plan ({_agent_words(home, name)}).")
    return code


def _agent_words(home: Path, name: str) -> str:
    """Whether ``name``'s machine agent is connected, in words, with what to run there when not."""
    agent = _json_file(Path(home) / "agents" / f"{name}.json")
    if agent.get("connected"):
        return "connected"
    return (f"not connected now: on {name}, ./hbp up starts it, or ./hbp agent serve; until then, ./hbp place there "
            f"after copying {P.FILE}")


# ------------------------------------------------------------------ ./hbp console
def unit_text(H, cfg: dict, home: Path, docker, agent: bool = False) -> str:
    """The systemd user unit that keeps the manager (``UNIT``), or on another machine its agent
    (``AGENT_UNIT``), running as the owner, with a Python that does TLS with a pre-shared key where there is
    one, else this one (the link's relay then runs beside it, and is removed as it stops: ``link.py``)."""
    from .agent import psk_python

    from .link import container

    not_home = ",".join(H.not_home(cfg, H.docker_subnets(docker)))
    names = (cfg.get("spark") or {}).get("home_names") or ""
    # The pages' ports (hbp.json ports): in the unit, so a change of them starts the manager again with them.
    ports = ",".join(str(v) for v in page_ports(H, cfg).values())
    python = psk_python() or sys.executable
    what = "its machine agent" if agent else "its manager"
    # Without TLS-PSK in this Python, the link's relay runs beside it (link.py): stopped with it, however it stops.
    relay = "" if psk_python() else (f"ExecStopPost=-/usr/bin/env docker rm -f "
                                     f"{container(str(cfg.get('project') or 'hbp'), 'agent' if agent else 'door')}\n")
    return f"""[Unit]
Description=The owner's console: {what} (Human Brain Project, brain/console)
After=default.target

[Service]
Type=simple
ExecStart={python} {H.REPO / 'hbp'} {'agent' if agent else 'console'} serve
{relay}Environment=HBP_HOME={home}
Environment=HBP_NOT_HOME={not_home}
Environment=HBP_HOME_NAMES={names}
Environment=HBP_PAGE_PORTS={ports}
Restart=on-failure
RestartSec=5
NoNewPrivileges=yes
UMask=0077

[Install]
WantedBy=default.target
"""


def _systemctl(*words: str) -> subprocess.CompletedProcess:
    """``systemctl --user WORDS`` (never raises: a machine without a user manager says so)."""
    try:
        return subprocess.run(["systemctl", "--user", *words], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as error:
        return subprocess.CompletedProcess(["systemctl"], 1, "", str(error))


def install(H, cfg: dict, home: Path, docker, quiet: bool = False, agent: bool = False) -> bool:
    """The manager's unit (or the agent's, ``agent``) written (``~/.config/systemd/user``), enabled and
    (re)started; the console token made. Says how to run it by hand where there is no user manager,
    and turns lingering on so it starts at boot and runs after you log out (``ensure_linger``). Whether it runs."""
    from .agent import psk_python

    name = AGENT_UNIT if agent else UNIT
    if not agent:
        M.ensure_token(home)
    if not psk_python() and not quiet:
        print("This machine's Python cannot do TLS with a pre-shared key (it needs 3.13): the agents' link's TLS runs "
              "in a small container of this machine's image (its Python), started and stopped with "
              f"{'its agent' if agent else 'the manager'}; the rest runs as you, with this Python.")
    folder = Path.home() / ".config" / "systemd" / "user"
    folder.mkdir(parents=True, exist_ok=True)
    unit = folder / name
    text = unit_text(H, cfg, home, docker, agent=agent)
    changed = not unit.exists() or unit.read_text() != text
    unit.write_text(text)
    if docker.dry:
        print(f"(dry run) would start {UNIT}")
        return False
    if shutil.which("systemctl") is None or _systemctl("daemon-reload").returncode != 0:
        print(f"No systemd user manager here. Run it yourself: ./hbp {'agent' if agent else 'console'} serve "
              f"(the unit is written: {unit}).")
        return False
    _systemctl("enable", name)
    done = _systemctl("restart" if changed else "start", name)
    if done.returncode != 0:
        print(f"{name} did not start: {(done.stderr or done.stdout).strip()} (journalctl --user -u {name})")
        return False
    ensure_linger(quiet=True)
    if not quiet:
        print(f"{name} runs, as you.")
    return True


def ensure_linger(quiet: bool = False, run=subprocess.run) -> bool:
    """The owner's systemd user units (the console's manager, a machine's agent) started at boot, without anyone
    logging in, and kept after the owner logs out: ``loginctl enable-linger`` for the owner, once (allowed for
    oneself where polkit lets a local session; else it says the one command to run with sudo). Whether it is on;
    said plainly either way (``quiet``: only when it is not, or was just turned on)."""
    import getpass

    user = os.environ.get("USER") or getpass.getuser()
    if shutil.which("loginctl") is None:
        print("NOTE: no loginctl here (no systemd): start the console's manager or this machine's agent yourself "
              "after a reboot (./hbp up).")
        return False
    said = run(["loginctl", "show-user", user, "-p", "Linger"], capture_output=True, text=True).stdout.strip()
    if said.endswith("=yes"):
        if not quiet:
            print(f"Lingering is on for {user}: the console's manager and this machine's agent start at boot, "
                  f"before anyone logs in.")
        return True
    done = run(["loginctl", "enable-linger", user], capture_output=True, text=True)
    if done.returncode == 0:
        print(f"Lingering is now on for {user} (loginctl enable-linger): the console's manager and this machine's "
              f"agent start at boot and keep running after you log out.")
        return True
    print(f"NOTE: the console's manager and this machine's agent are your own systemd user units: without "
          f"lingering they stop when you log out and do not start at boot until you log in. Turn it on once: "
          f"sudo loginctl enable-linger {user}")
    return False


def console_up(H, cfg: dict, home: Path, docker) -> None:
    """``./hbp up`` on the main machine: the console's manager started (``install``) and where the page is; on
    any other machine its agent. A machine that handed the main role over (no life here any more, an agent
    paired with the new main machine) has its manager's unit stopped and disabled, unless the manager itself
    asked for this ``./hbp up`` (``HBP_KEEP_CONSOLE``: it stops itself after)."""
    agent = "spark" not in H.roles_of(cfg) and (Path(home) / "agent" / "agent.json").exists()
    if not cfg.get("console", True) or ("spark" not in H.roles_of(cfg) and not agent):
        return
    if docker.dry:
        print(f"(dry run) {'its machine agent' if agent else 'the console' + chr(39) + 's manager'} would start "
              f"({AGENT_UNIT if agent else UNIT}, as you)")
        return
    install(H, cfg, home, docker, quiet=True, agent=agent)
    if not agent:
        print(f"The console: {url(H, cfg)} (your console token: {M.token_path(home)})")
    elif not os.environ.get("HBP_KEEP_CONSOLE"):
        retire_console(agent=False)


def retire_console(agent: bool = False) -> bool:
    """The console's manager's unit (or, with ``agent``, the machine agent's) stopped and disabled, where it
    is installed: after a handover, the old main machine's manager, and the new main machine's agent.
    Whether systemd did it (False where there is no user manager, or no such unit)."""
    name = AGENT_UNIT if agent else UNIT
    if not (Path.home() / ".config" / "systemd" / "user" / name).exists() or shutil.which("systemctl") is None:
        return False
    return _systemctl("disable", "--now", name).returncode == 0


def page_ports(H, cfg: dict) -> Dict[str, int]:
    """The pages' ports this machine's door listens on (``./hbp``'s ``page_ports``: hbp.json ``ports``, else the
    console's 8070, the life's 8080, the research page's 8090)."""
    return H.page_ports(cfg) if hasattr(H, "page_ports") else {"console": M.PORT, "life": M.LIFE_PORT,
                                                                "research": M.RESEARCH_PORT}


def url(H, cfg: dict) -> str:
    """Where the console's page is on the home network (over TLS: the door's certificate), at its port here."""
    import socket

    name = (cfg.get("spark") or {}).get("address") or socket.gethostname()
    return f"https://{name}:{page_ports(H, cfg)['console']}/"


def console(H, args) -> int:
    """``./hbp console serve | install | token | url``."""
    home = H.hbp_home()
    if args.action == "serve":
        ports = {"console": M.PORT, "life": M.LIFE_PORT, "research": M.RESEARCH_PORT}
        if (home / "hbp.json").exists():
            cfg = H.load(home)
            os.environ.setdefault("HBP_HOME_NAMES", (cfg.get("spark") or {}).get("home_names") or "")
            ports = page_ports(H, cfg)
        return M.main(["--home", str(home), "--console-port", str(ports["console"]), "--life-port", str(ports["life"]),
                       "--research-port", str(ports["research"])])
    cfg, home, docker = H.prepared(args)
    if args.action == "install":
        return 0 if install(H, cfg, home, docker) else 1
    if args.action == "token":
        M.ensure_token(home)
        print(f"Your console token is in {M.token_path(home)} (yours alone). The page asks for it once a tab.")
        return 0
    print(url(H, cfg))
    cert = Path(home) / H.DOOR_TLS / "cert.pem"
    if cert.is_file():
        print(f"Its certificate's SHA-256 fingerprint (your browser shows it): {H.door_fingerprint(cert)}")
    return 0


# ------------------------------------------------------------------ ./hbp agent, ./hbp move
def agent(H, args) -> int:
    """``./hbp agent pair NAME`` (the main machine: its code, once), ``join CODE`` (the machine: kept,
    and its unit started), ``serve`` (the agent itself), ``status`` (what it last did)."""
    from . import agent as AG

    home = H.hbp_home()
    if args.action == "pair":
        if not args.value:
            raise SystemExit("./hbp agent pair NAME: the machine's name")
        cfg, home, docker = H.prepared(args)
        address, _ = H.home_address(cfg, docker)
        code = AG.pair(home, args.value, address or url(H, cfg).split("//")[1].split(":")[0])
        print(f"On {args.value}, in its copy of this repository, as you:\n\n  ./hbp agent join {code}\n\n"
              f"The code is a key for {args.value}'s agent alone: shown once; ./hbp agent pair {args.value} again makes "
              f"a new one (the old stops working).")
        return 0
    if args.action == "join":
        try:
            settings = AG.join(home, args.value)
        except ValueError as error:
            raise SystemExit(str(error)) from None
        print(f"This machine is {settings['name']} to the main machine at {settings['address']}:{settings['port']}.")
        if (home / "hbp.json").exists():
            cfg, home, docker = H.prepared(args)
            install(H, cfg, home, docker, agent=True)
        else:
            print("Set it up (./hbp add --join CODE), then ./hbp up starts its agent.")
        return 0
    if args.action == "serve":
        return serve_agent(H, home)
    if args.action == "code":
        return device_code(H, args)
    print(json.dumps({"agent": _json_file(home / "agent" / "agent.json"),
                      "last": (home / "agent" / "applied.jsonl").read_text().splitlines()[-1:]
                      if (home / "agent" / "applied.jsonl").exists() else []}, indent=1))
    return 0


def device_code(H, args) -> int:
    """``./hbp agent code NAME`` on the main machine: the device code of machine ``NAME`` (enrolled by ``./hbp
    add``), for a GPU host placed on it that reaches the life's coordinator, as JSON on standard output
    (``{"join": CODE}``) for the console's manager to send over that machine's own link (never printed
    elsewhere). Read from the life's registry as the life, with the image's code (``brain.distributed code``),
    addressed to this machine's address for the devices (``device_address``)."""
    if not P.NAME.match(args.value or ""):
        raise SystemExit("./hbp agent code NAME: the machine's name")
    cfg, home, docker = H.prepared(args)
    if "spark" not in H.roles_of(cfg):
        raise SystemExit("./hbp agent code runs on the main machine, where the life's registry is")
    address = H.device_address(cfg, args.value, "", docker, here=())
    done = docker.run(H.as_life_command(cfg, home, docker, ["python", "-m", "brain.distributed", "code", args.value,
                                                            "--address", f"{address}:47475"],
                                        cwd="/opt/hbp/code", interactive=False), check=False, capture=True)
    for line in reversed((done.stdout or "").splitlines()):
        if line.startswith("{"):
            print(line)
            return 0
    print(json.dumps({"join": "", "why": (done.stderr or "").strip()[-300:] or f"no code ({done.returncode})"}))
    return 1


def serve_agent(H, home: Path) -> int:
    """The agent's process (``agent.Agent``): this machine probed as fit sees it, its load, ``./hbp up``
    to apply, the move steps' landing (``volumes.DockerLanding``); whatever this machine's Python is (without
    TLS with a pre-shared key, its link's relay in a container of the image: ``link.py``, stopped after)."""
    from . import agent as AG
    from .volumes import DockerLanding

    from . import link

    relayed = None
    if not AG.psk_here():
        # This Python has no TLS with a pre-shared key: the link's relay holds it, in the image's Python (link.py).
        cfg = H.load(home)
        why = link.start(cfg, home, H.REPO, H.images_for(cfg), "agent")
        if why:
            raise SystemExit(f"the agent's link did not start: this Python has no TLS with a pre-shared key, and its "
                             f"relay (the image's Python) did not run: {why}")
        relayed = cfg
    fit = H.fit_module()

    def machine() -> Dict[str, object]:
        out = H.fit_here(fit).as_dict()
        name = _json_file(home / "agent" / "agent.json").get("name")
        if name:
            out["name"] = name
        return out

    agent = AG.Agent(home, AG.Here(home, H.REPO / "hbp"), machine, views.live_load, landing=DockerLanding(H, home))
    try:
        agent.run()
    finally:
        if relayed is not None:
            link.stop(relayed, "agent")
    return 0


def main(H, args) -> int:
    """``./hbp main MACHINE[:CARD] [--mode M]``: the main role, with the life and all it keeps and the whole
    management, handed over to another machine of the house (``handover.py``), by the console's manager here;
    each step said as it happens. ``--step-down``: finish making this machine an ordinary one after a
    handover whose last step did not end here."""
    home = H.hbp_home()
    if args.step_down:
        return step_down_again(H, home)
    if not args.target:
        raise SystemExit("./hbp main MACHINE[:CARD]: the machine that becomes the main one")
    try:
        machine, card = P.parse_target(args.target)
    except P.PlanError as error:
        raise SystemExit(str(error)) from None
    print(f"Making {machine} the main machine: the life with everything it keeps, and the console with its keys, "
          f"go there at a quiet moment; every other machine follows. If anything fails before the life runs "
          f"there, everything stays here, as it was.")
    if not (args.yes or (H.tty() and H.confirm(f"Make {machine} the main machine?", False, False))):
        print("Nothing handed over (--yes hands it over without asking).")
        return 1
    return M.ask_move(home, "main", machine, card, args.mode or "", op="main")


def step_down_again(H, home: Path) -> int:
    """``./hbp main --step-down``: the newest handover from here whose life runs elsewhere now, and this
    machine still without its agent: its step down done again (``volumes.DockerMain.step_down``)."""
    from . import rediscover as R
    from .handover import Handover
    from .volumes import DockerMain

    known = R.main_of(home)
    if known.get("here") is not False or (Path(home) / "agent" / "agent.json").exists():
        raise SystemExit("Nothing to finish: this machine did not hand the main role over, or it stepped down already.")
    said = _json_file(Path(home) / "handover" / str(known.get("id")) / "handover.json")
    if not said:
        raise SystemExit(f"The handover {known.get('id')}'s own files are not here: pair this machine again from the "
                         f"new main machine (Add a machine).")
    cfg = H.load(home)
    handover = Handover(str(said["id"]), str(said["machine"]), there=dict(said.get("there") or {}))
    source = DockerMain(H, cfg, home, lambda step, data: "", None, str(said.get("from") or ""))
    for line in source.step_down(handover):
        print(f"  {line}")
    print("Done: ./hbp up starts this machine's agent; it connects to the new main machine.")
    return 0


def move(H, args) -> int:
    """``./hbp move ROLE MACHINE[:CARD] [--mode M]``: a part that keeps what the life lived, moved with
    it (``move.py``), by the console's manager here; each step said as it happens."""
    if args.role not in P.STATEFUL:
        raise SystemExit(f"{args.role} keeps nothing of a life: ./hbp place {args.role} {args.target} moves it")
    try:
        machine, card = P.parse_target(args.target)
    except P.PlanError as error:
        raise SystemExit(str(error)) from None
    home = H.hbp_home()
    print(f"Moving {P.WORDS[args.role]} to {P.target_words({'machine': machine, 'card': card})}, with "
          f"everything it keeps. If anything fails it runs here again, as it was.")
    if not (args.yes or (H.tty() and H.confirm("Move it?", False, False))):
        print("Not moved (--yes moves it without asking).")
        return 1
    return M.ask_move(home, args.role, machine, card, args.mode or "")


# ------------------------------------------------------------------ the door
def door_stream(listen: str, rules: str) -> str:
    """The door's stream server for the machines' agents' link (TLS with their own keys, end to end:
    the door never holds them) on the home network, to the manager on the host's loopback."""
    from .agent import DOOR, PORT

    return f"""
  # The machines' agents (brain/console/agent.py) to the console's manager on the host's loopback.
  server {{ listen {listen}:{PORT};
{rules}
    proxy_pass 127.0.0.1:{DOOR}; }}"""


def door_rule(listen: str, rules: str, tls: str = "", port: int = M.PORT) -> str:
    """The door's server for the console: ``port`` (``manager.PORT`` unless hbp.json's ``ports`` names another)
    on the home network (``rules``: the
    door's allow and deny lines), over TLS (``tls``: the door's certificate lines, ``./hbp``'s
    ``tls_lines``; the console token never crosses the home network in the clear), to the manager on
    the host's loopback (the door is on the host's network), the client's own address in
    ``X-Forwarded-For`` and ``X-Forwarded-Proto`` https (the page's policy names the life's page so)."""
    return f"""
  # The owner's console (brain/console): its page and its manager's JSON, as the owner, behind the
  # console token, over TLS; the manager listens on the host's loopback only.
  server {{
    listen {listen}:{int(port)}{' ssl' if tls else ''};
{tls}
{rules}
    location / {{
      proxy_pass http://127.0.0.1:{M.UPSTREAM};
      proxy_http_version 1.1;
      proxy_set_header Host $http_host;
      proxy_set_header X-Forwarded-For $remote_addr;
      proxy_set_header X-Forwarded-Proto {'https' if tls else '""'};
      proxy_set_header X-Forwarded-Host "";
      proxy_set_header Forwarded "";
      proxy_buffering off;
      client_max_body_size 64k;
      proxy_read_timeout 10m;
    }}
  }}"""
