"""Each capability reached on the path a deployment really takes (docs/wiring.md).

Unit tests can pass while a feature is never switched on in production. These walk the
deployed path itself, for every machine ``./hbp`` sets up: ``./hbp setup ROLE`` writes the
settings (``hbp.render``), ``./hbp up`` chooses the compose files and profiles
(``hbp.compose_files``, ``hbp.role_profiles``), compose gives each container its command,
environment, mounts and networks, ``deploy/container/entry.sh`` turns the command into a
process, and the process parses its options. The compose files are rendered here the way
Compose renders them (files merged, ``${...}`` from ``compose.env``, profiles chosen), with
no Docker, and every check reads the result:

* the life's own command line, parsed by ``run_life.py``'s own parser: its world, its
  senses (sight included), its page, its being token, its night;
* every socket the life is given points into a volume the serving container mounts at the
  same place, and that container's entry starts its server there (the record's writer, its
  computer's gateway or relay, the gate container);
* every name and port the life and the other machines reach each other by: its world, the
  door's relays and the device ports, the ASR host, the library, the people's world;
* nothing else listens in the life's network namespace on its device port (two
  coordinators cannot; the one that lost was the life's, and its teacher with it);
* the writer judges the life's night by the life's own window;
* the writer of its code changes: the life's night asks the code relay's socket, the relay
  reaches the code writer (through the door to the gateway PC's port, or on one machine its
  socket), writes its rows as the account the record's writer lets write them, keeps the
  life's own night, and the owner's API key is only ever in the code writer's own volume.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import re
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import pytest

yaml = pytest.importorskip("yaml", reason="PyYAML reads the compose files (pip install pyyaml)")

ROOT = Path(__file__).resolve().parents[1]
ENTRY = (ROOT / "deploy" / "container" / "entry.sh").read_text(encoding="utf-8")


def _load(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(name, loader))
    sys.modules[name] = module
    loader.exec_module(module)
    return module


hbp = _load("hbp_wiring", ROOT / "hbp")
provision = _load("hbp_wiring_provision", ROOT / "deploy" / "container" / "provision.py")


# ------------------------------------------------------------------ compose, rendered here
_VAR = re.compile(r"\$\$|\$\{([A-Za-z_][A-Za-z0-9_]*)(?:(:?[-?])([^}]*))?\}")


def interpolate(value, env: Dict[str, str]):
    """``${VAR}``, ``${VAR:-default}``, ``${VAR:?error}`` and ``$$`` as Compose reads them."""
    if isinstance(value, dict):
        return {k: interpolate(v, env) for k, v in value.items()}
    if isinstance(value, list):
        return [interpolate(v, env) for v in value]
    if not isinstance(value, str):
        return value

    def one(match):
        if match.group(0) == "$$":
            return "$"
        name, how, rest = match.group(1), match.group(2), match.group(3)
        given = env.get(name)
        if how in (":-", "-"):
            return given if given not in (None, "") or (how == "-" and given is not None) else rest
        if how in (":?", "?"):
            if given in (None, "") if how == ":?" else given is None:
                raise AssertionError(f"compose would refuse: ${{{name}}} is unset ({rest})")
            return given
        return given or ""
    return _VAR.sub(one, value)


def env_file(path: Path) -> Dict[str, str]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.lstrip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        out[key.strip()] = value
    return out


def _environment(service: dict) -> Dict[str, str]:
    given = service.get("environment") or {}
    if isinstance(given, list):
        given = dict(item.split("=", 1) if "=" in item else (item, "") for item in given)
    return {k: "" if v is None else str(v) for k, v in given.items()}


def _volumes(service: dict) -> Dict[str, dict]:
    """target -> {"source", "read_only"}."""
    out = {}
    for item in service.get("volumes") or []:
        if isinstance(item, dict):
            out[item["target"]] = {"source": item.get("source"), "read_only": bool(item.get("read_only"))}
            continue
        parts = item.split(":")
        source = parts[0]
        if source.startswith(("./", "../")):                 # beside the compose files, as Compose reads it
            source = str((ROOT / "deploy" / source).resolve())
        out[parts[1]] = {"source": source, "read_only": len(parts) > 2 and "ro" in parts[2].split(",")}
    return out


def _networks(service: dict) -> Dict[str, dict]:
    given = service.get("networks") or {}
    return {name: dict(conf or {}) for name, conf in given.items()} if isinstance(given, dict) \
        else {name: {} for name in given}


def merge_service(base: dict, over: dict) -> dict:
    """``over`` (a later file's) onto ``base`` as Compose merges a service."""
    out = dict(base)
    for key, value in over.items():
        if key == "environment":
            out[key] = {**_environment(base), **_environment(over)}
        elif key == "volumes":
            merged = {**_volumes(base), **_volumes(over)}
            out[key] = [{"target": t, **v} for t, v in merged.items()]
        elif key == "networks":
            nets = _networks(base)
            for name, conf in _networks(over).items():
                nets[name] = {**nets.get(name, {}), **conf}
            out[key] = nets
        elif key in ("security_opt", "cap_add", "extra_hosts", "ports", "devices") and key in base:
            out[key] = list(base[key]) + [v for v in value if v not in base[key]]
        elif isinstance(value, dict) and isinstance(base.get(key), dict):
            out[key] = {**base[key], **value}
        else:
            out[key] = value
    return out


def render(cfg: dict, home: Path) -> dict:
    """The services ``./hbp up`` starts on this machine, as Compose would run them, plus
    what each reads: ``{"services": ..., "env": compose.env, "door": door.conf, ...}``."""
    hbp.render(cfg, home)
    env = env_file(home / "compose.env")
    profiles = set(hbp.role_profiles(cfg))
    services: Dict[str, dict] = {}
    for path in hbp.compose_files(cfg):
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        for name, service in (data.get("services") or {}).items():
            services[name] = merge_service(services[name], service) if name in services else service
    running = {}
    for name, service in services.items():
        if "image" not in service and name not in ("life",):          # an override of a service not here
            pass
        wanted = service.get("profiles")
        if wanted is not None and not profiles & set(wanted):
            continue
        service = interpolate(service, env)
        environment = {}
        for item in service.get("env_file") or []:
            environment.update(env_file(Path(item)))
        environment.update(_environment(service))
        service["environment"] = environment
        service["volumes"] = _volumes(service)
        service["networks"] = _networks(service)
        running[name] = service
    door = (home / "door.conf").read_text() if (home / "door.conf").exists() else ""
    toml = (home / "web-gateway.toml").read_text() if (home / "web-gateway.toml").exists() else ""
    return {"services": running, "env": env, "door": door, "gateway": toml, "profiles": profiles}


def entry_block(role: str) -> str:
    """The lines ``entry.sh`` runs for ``role``."""
    match = re.search(rf"^{re.escape(role)}\)\n(.*?)^    ;;", ENTRY, re.M | re.S)
    assert match, f"entry.sh has no role {role}"
    return match.group(1)


def entry_command(role: str, marker: str) -> str:
    """The command of ``entry.sh``'s ``role`` that contains ``marker``, its continued lines
    joined, without its ``exec``."""
    joined = re.sub(r"\\\n\s*", " ", entry_block(role))
    line = next(row.strip() for row in joined.splitlines() if marker in row)
    return line[len("exec "):] if line.startswith("exec ") else line


def shell_words(line: str, env: Dict[str, str]) -> List[str]:
    """A command line of ``entry.sh`` with its parameters expanded from ``env`` (as sh would,
    for the forms it uses: "${X:?..}", "${X:-d}", $X)."""
    def one(match):
        name, how, rest = match.group(1) or match.group(4), match.group(2), match.group(3)
        value = env.get(name, "")
        if how == ":-" and not value:
            value = rest
        if how == ":?":
            assert value, f"entry.sh would stop: ${name} is unset ({rest})"
        return value
    expanded = re.sub(r"\$\{([A-Za-z_]+)(?:(:[-?])([^}]*))?\}|\$([A-Za-z_]+)", one, line)
    return shlex.split(expanded)


def life_args(life: dict):
    """The life's process, as entry.sh starts it, parsed by run_life.py's own parsers."""
    words = shell_words(entry_command("life", "run_life.py"), life["environment"])
    assert words[:3] == ["--name", "life", "--"], words          # under the log keeper ($keep)
    words = words[3:]
    assert words[:2] == ["python", "run_life.py"], words
    import live_in_world
    import run_life

    own, rest = run_life.growing_parser().parse_known_args(words[2:])
    return live_in_world.build_parser().parse_args(rest)


def _flag(block: str, flag: str) -> str:
    match = re.search(rf"{re.escape(flag)} (\S+)", block)
    assert match, f"no {flag} in {block!r}"
    return match.group(1).strip('"')


def _cfg(*roles, **changes) -> dict:
    cfg = hbp.defaults()
    cfg["roles"] = list(roles)
    cfg["owner"].update(name="Kari Nordmann", uid=1000, gid=1000)
    cfg["variant"] = "gpu"
    cfg["spark"].update(world="worldpc", anchors="nas.lan", address="spark")
    cfg["nets"] = hbp.choose_nets([])
    for key, value in changes.items():
        cfg[key] = hbp.merge(cfg[key], value) if isinstance(value, dict) else value
    return cfg


JOINS = {"features_join": "hbp1.features", "teacher_join": "hbp1.teacher"}
#: The core link: the direct cable's own subnet, the life at .11 on it, a shard at .12.
CORE_SPARK = {"core_shards": ["spark2"], "core_link": "192.168.100.0/24", "core_iface": "enP2p1s0f1np1",
              "core_address": "192.168.100.11"}
CORE_SHARD = {"core_join": "hbp1.core", "core_spark": "192.168.100.11", "core_link": "192.168.100.0/24",
              "core_iface": "enp5s0", "core_address": "192.168.100.12"}

#: Every machine ./hbp sets up (docs/setup.md), and the settings that change its wiring.
MACHINES = {
    "spark": _cfg("spark", spark={"gateway": "gpupc"}),
    "spark, gateway here": _cfg("spark", "gateway"),
    "spark, no gateway yet": _cfg("spark"),
    "spark, no gate sandbox": _cfg("spark", spark={"self_change_sandbox": False, "gateway": "gpupc"}),
    "spark, its night moved": _cfg("spark", spark={"gateway": "gpupc", "life_args": "--window 23:30-04:00"}),
    "spark, cpu": _cfg("spark", variant="cpu", spark={"gateway": "gpupc", "preset": "cpu"}),
    "spark, cdi": _cfg("spark", spark={"gateway": "gpupc", "life_gpu": "cdi"}),
    # The robot role: it lives in a robot body (./hbp setup spark --world robot, ./hbp body robot).
    "spark, in the robot body": _cfg("spark", spark={"gateway": "gpupc", "lives_in": "robot",
                                                    "robot_body": "optimus_like"}),
    "world PC (16 GB, the speech recogniser)": _cfg("world", "gpu", gpu={"card": "16gb"},
                                                    world={"people": True, "library": "/srv/library"}),
    "world PC, its own desktop": _cfg("world", world={"display": ":0", "asr": "gpupc"}),
    "world PC, the reference world": _cfg("world", variant="cpu", world={"kind": "reference", "asr": "gpupc"}),
    "GPU PC (32 GB) and gateway": _cfg("gpu", "gateway", gpu={"card": "32gb", **JOINS},
                                       gateway={"from": ["192.168.1.10"]}),
    "GPU PC (32 GB), gateway and its code writer": _cfg(
        "gpu", "gateway", gpu={"card": "32gb", **JOINS},
        gateway={"from": ["192.168.1.10"], "code_writer": {"enabled": True, "model": "test-model"}}),
    "GPU PC (12 GB)": _cfg("gpu", gpu={"card": "12gb", **JOINS}),
    # The GTX 1080s: helpers older than Turing, from the Pascal helpers' image (brain/machines.py).
    "GTX 1080 helper, the senses": _cfg("gpu", gpu={"card": "8gb-pascal", **JOINS}),
    "GTX 1080 helper, the speech recogniser": _cfg("gpu", gpu={"card": "8gb-pascal", "hosts": "asr"}),
    "anchors": _cfg("anchors", anchors={"key": "ssh-ed25519 AAAA test"}),
    # The core across machines (brain/regionparallel/lifecore.py): the life's way to its core
    # shards, and a shard on a GPU PC beside its hosts, or on a second Spark alone.
    "spark, with a core shard": _cfg("spark", spark={"gateway": "gpupc", "preset": "spark-max", **CORE_SPARK}),
    "GPU PC (32 GB), hosts and a core shard": _cfg("gpu", gpu={"card": "32gb", **JOINS, **CORE_SHARD}),
    "second Spark, a core shard alone": _cfg("gpu", gpu={"hosts": "none", **CORE_SHARD}),
    # The two-machine rehearsal's shard: CPU images (Docker without the NVIDIA runtime).
    "a core shard on CPU images": _cfg("gpu", variant="cpu", gpu={"hosts": "none", **CORE_SHARD}),
    "all": _cfg("all", gpu=dict(JOINS), world={"library": "/srv/library", "people": True}),
    "all, with a code writer": _cfg("all", gpu=dict(JOINS),
                                    gateway={"code_writer": {"enabled": True, "model": "test-model"}}),
    "all, cpu, tiny": _cfg("all", "anchors", variant="cpu", spark={"preset": "cpu", "modalities": "text,scene"},
                           anchors={"key": "ssh-ed25519 AAAA test"}),
    # The nightly backup on one machine: the world's volumes beside the life's (compose.backup-world.yaml).
    "all, with the nightly backup": _cfg("all", gpu=dict(JOINS), backup={"to": "kari@nas.lan:/backups/hbp"}),
    # A world on a machine of its own backs it up itself (compose.backup-machine.yaml), the setting its agent took.
    "world PC, its own nightly backup": _cfg("world", world={"asr": "gpupc"},
                                             backup={"to": "kari@nas.lan:/backups/hbp/machine-worldpc"}),
    # Its advisor beside the life, on this machine's CPU (docs/advisor.md: the placement plan's role).
    "all, with its advisor": dict(_cfg("all", gpu=dict(JOINS)), placement={"roles": {"advisor": {
        "machine": "this", "card": "cpu", "threads": 6}}}),
}


def _ids(name):
    return name.replace(" ", "-").replace(",", "").replace("(", "").replace(")", "")


# ------------------------------------------------------------------ every machine, its whole path
@pytest.mark.parametrize("machine", list(MACHINES), ids=_ids)
def test_every_machine_is_wired_as_its_capabilities_need(machine, tmp_path, monkeypatch):
    cfg = MACHINES[machine]
    roles = hbp.roles_of(cfg)
    deployed = render(cfg, tmp_path / "hbp")
    services, env = deployed["services"], deployed["env"]
    life_ip = hbp.net_hosts(cfg["nets"]["life"])[1]
    life_gw = hbp.net_hosts(cfg["nets"]["life"])[0]
    assert ("life" in services) == ("spark" in roles)

    # Only the life (and the owner's tools while it lives) may be in the life's network
    # namespace: the life is its own device coordinator on 47475.
    assert not [n for n, s in services.items() if s.get("network_mode") == "service:life"], machine
    assert not [n for n, s in services.items() if "coordinator" in (s.get("command") or [])]

    if "spark" in roles:
        life = services["life"]
        assert life["command"] == ["life"] and life["user"] == f"{hbp.LIFE_UID}:{hbp.LIFE_UID}"
        lenv = life["environment"]
        for name in ("HBP_RECORD_SOCKET", "HBP_WEB_SOCKET", "HBP_GATE_SOCKET", "HBP_GATE_STAGE",
                     "HBP_SELFCHANGE_SOCKET"):
            if lenv.get(name):
                monkeypatch.setenv(name, lenv[name])
            else:
                monkeypatch.delenv(name, raising=False)
        args = life_args(life)
        mounts = life["volumes"]

        # Its world: the world PC through the door, or on one machine the world itself; or its
        # robot body, through the robot role beside it.
        if hbp.lives_in_robot(cfg):
            _robot_body_is_wired(cfg, deployed, life, args, tmp_path / "hbp")
        else:
            assert "robot" not in services and not args.world.startswith("robot:")
            host = args.world.split("://", 1)[1].split(":", 1)[0].split("/", 1)[0]
            extra = dict(h.split(":", 1) for h in life.get("extra_hosts") or [])
            if hbp.single(cfg):
                assert host not in extra
                assert host in services["world"]["networks"]["life"].get("aliases", [])
            else:
                assert extra[host] == life_gw
                assert f"listen {life_gw}:8800;" in deployed["door"] and f"proxy_pass {hbp.world_target(cfg)};" \
                    in deployed["door"]
        # Its key to its world: the being token, where provisioning puts it, in its own volume.
        assert str(args.being_token_file) == str(provision.LIFE_HOME / ".config/hbp/world-being-token")
        assert mounts["/srv/hbp/life"]["source"] == "life-home" and not mounts["/srv/hbp/life"]["read_only"]
        assert not args.admin_token and args.admin_token_file is None
        # Its owner, by the visitor name it listens for (the one who may name it), and no
        # name of its own until then.
        assert args.owner == (cfg["owner"].get("avatar") or "Owner") and args.name is None

        # Its senses: sight with hearing and a body by default, the frames to the feature
        # hosts through the door's device port, which leads to its own feature port.
        wanted = (cfg["spark"].get("modalities") or hbp.LIFE_MODALITIES).split(",")
        made = [s.split("=", 1)[1] for s in args.set or [] if s.startswith("modalities=")][-1].split(",")
        assert made == wanted
        if not machine.endswith("tiny"):
            assert {"vision", "hearing", "scene"} <= set(made), "it sees, hears and has a body by default"
        assert args.feature_port == 47476 and life["networks"]["life"]["ipv4_address"] == life_ip
        _sight_is_wired(args, monkeypatch)
        for port in (47475, 47476):
            assert re.search(rf"listen \S+:{port};.*?proxy_pass {re.escape(life_ip)}:{port};", deployed["door"], re.S)
        assert mounts["/srv/hbp/models"]["source"] == "models" and mounts["/srv/hbp/models"]["read_only"]

        # Its page: where the door and its health check look for it.
        assert (args.host, args.port) == ("0.0.0.0", 8080)
        assert f"proxy_pass http://{life_ip}:8080;" in deployed["door"]
        assert lenv["HBP_TRUSTED_PROXY"] == life_gw

        # Its record: the writer's socket, in the volume the writer serves it from.
        record = Path(args.research_socket)
        assert str(record) == lenv["HBP_RECORD_SOCKET"]
        assert mounts[str(record.parent)] == {"source": "record-sock", "read_only": True}
        writer = services["writer"]
        assert writer["volumes"][str(record.parent)]["source"] == "record-sock"
        assert _flag(entry_block("writer"), "--socket") == str(record)
        assert "/srv/hbp/research" not in mounts                          # the record itself is not its

        # Its night, as the writer judges a night's report.
        night = hbp.life_option(cfg, "--window")
        assert args.window == (night or "01:00-05:00")
        assert writer["environment"].get("HBP_NIGHT_WINDOW", "") in ((night or ""),)

        # Its computer's one way out: the gateway beside it, or the relay to the gateway PC.
        web = Path(lenv["HBP_WEB_SOCKET"])
        assert mounts[str(web.parent)] == {"source": "web-sock", "read_only": True}
        mode = hbp.gateway_mode(cfg)
        server = {"local": "gateway", "relay": "web-relay"}.get(mode)
        if server is None:
            assert "gateway" not in services and "web-relay" not in services
        else:
            assert services[server]["volumes"][str(web.parent)]["source"] == "web-sock"
            assert f'socket = "{web}"' in deployed["gateway"] and f'life_user = ["{hbp.LIFE_UID}"]' in deployed["gateway"]
        if mode == "relay":
            port = hbp.GATEWAY_PORT
            relay_gw = hbp.net_hosts(cfg["nets"]["relay"])[0]
            assert f'remote = "web-gateway:{port}"' in deployed["gateway"]
            assert f"web-gateway:{relay_gw}" in services["web-relay"]["extra_hosts"]
            assert f"listen {relay_gw}:{port};" in deployed["door"]

        # Its code changes: asked of the self-change gate's own process, at the socket that process
        # serves (its account's, which alone may write the life's code, in the life's home it mounts).
        keeper = services["selfchange"]
        asked = Path(lenv["HBP_SELFCHANGE_SOCKET"])
        assert mounts[str(asked.parent)] == {"source": "selfchange-sock", "read_only": True}
        assert keeper["volumes"][str(asked.parent)] == {"source": "selfchange-sock", "read_only": False}
        block = entry_block("selfchange")
        assert _flag(block, "--socket") == str(asked) and _flag(block, "--repo") == str(provision.LIFE_REPO)
        assert keeper["volumes"]["/srv/hbp/life"] == {"source": "life-home", "read_only": False}
        assert keeper["user"] == f"{provision.SELFCHANGE}:{provision.SELFCHANGE}"
        assert keeper["environment"]["HBP_SELFCHANGE_LIFE_UID"] == str(hbp.LIFE_UID)
        assert keeper["environment"]["HBP_SELF_CHANGE"] == hbp.self_change_mode(cfg)
        assert "HBP_GATE_SOCKET" not in lenv and "/run/hbp-gate" not in mounts        # the life asks the gate alone
        # The self-change gate's sandbox, and the gate container its process stages a change's run for.
        if hbp.sandbox_on(cfg):
            gate = services["gate"]
            kenv = keeper["environment"]
            sock, stage = Path(kenv["HBP_GATE_SOCKET"]), kenv["HBP_GATE_STAGE"]
            assert keeper["volumes"][str(sock.parent)] == {"source": "gate-sock", "read_only": True}
            assert gate["volumes"][str(sock.parent)] == {"source": "gate-sock", "read_only": False}
            assert keeper["volumes"][stage] == {"source": "gate-stage", "read_only": False}
            assert gate["volumes"][stage] == {"source": "gate-stage", "read_only": True}
            block = entry_block("gate")
            assert _flag(block, "--socket") == str(sock) and _flag(block, "--stage") == stage
            assert gate["environment"]["HBP_GATE_CLIENT_UID"] == str(provision.SELFCHANGE)
            assert any("seccomp=" in o for o in life["security_opt"]) and "apparmor=hbp-life" in life["security_opt"]
        else:
            assert "gate" not in services and "HBP_GATE_SOCKET" not in keeper.get("environment", {})

        # The daily anchor leaves through the door's relay to the anchors' machine's port.
        relay = int(env["HBP_ANCHOR_RELAY"])
        assert relay == hbp.ANCHOR_RELAY
        if hbp.anchors_target(cfg):
            record_gw = hbp.net_hosts(cfg["nets"]["record"])[0]
            assert f"listen {record_gw}:{relay};" in deployed["door"]
            assert services["record-jobs"]["environment"]["ANCHOR_TARGETS"] == "--ssh hbp-anchor@anchors"

    if "world" in roles:
        world = services["world"]
        assert world["command"] == [env["HBP_WORLD_ROLE"]]
        words = world["environment"]["WORLD_ARGS"].split()
        asr_here = "gpu" in roles and "asr" in hbp.gpu_hosts(cfg)
        if asr_here and cfg["world"].get("kind") != "reference":
            assert words[words.index("--asr") + 1] == "http://asr:8300/v1"
            assert "asr" in services["asr"]["networks"]["world"].get("aliases", [])
            assert _flag(entry_block("asr"), "--port") == "8300"
        elif cfg["world"].get("asr") and cfg["world"].get("kind") != "reference":
            assert words[words.index("--asr") + 1] == "http://gpupc:8300/v1"
        if cfg["world"].get("library"):
            assert words[words.index("--library") + 1] == "http://library:8810"
            assert "library" in services["library"]["networks"]["world"].get("aliases", [])
            assert _flag(entry_block("library"), "--port") == "8810"
            assert services["library"]["volumes"]["/srv/hbp/library"]["read_only"]
        if cfg["world"].get("people"):
            people = services["people"]
            url = people["environment"]["HBP_PEOPLE_WORLD"]
            assert url == "ws://world:8800/ws" and "world" in people["networks"]
            assert "world" in world["networks"]["world"].get("aliases", [])
        assert world["environment"]["TZ"] == "Europe/Oslo"                 # the house keeps Oslo's time

    if "gpu" in roles:
        hosts = hbp.gpu_hosts(cfg)
        for host in ("features", "teacher"):
            if host in hosts and cfg["gpu"].get(f"{host}_join"):
                # Its join code: a file of its own, read-only, never in its environment.
                mount = services[host]["volumes"]["/run/hbp-join"]
                assert mount["read_only"] and Path(mount["source"]) == tmp_path / "hbp" / "joins" / host
                assert (Path(mount["source"]) / "join").read_text().strip() == cfg["gpu"][f"{host}_join"]
                assert cfg["gpu"][f"{host}_join"] not in json.dumps(services[host]["environment"])
            else:
                assert host not in services
        if "teacher" in services:                 # the teacher its card serves, as entry.sh starts it
            plan = hbp.machines().GPU_PCS[hbp.gpu_card(cfg)]
            words = shell_words(entry_command("teacher", "brain.distributed worker"),
                                dict(services["teacher"]["environment"], JOIN="/run/hbp-join/join"))
            assert words[words.index("--models") + 1] == plan["teacher"]
            assert words[words.index("--join") + 1] == "file:/run/hbp-join/join"

    # The core across machines: on the core link, and only there.
    if hbp.core_on_spark(cfg):
        spark = cfg["spark"]
        life = services["life"]
        assert set(life["networks"]) == {"life", "core"}                 # the core link is all that is new
        assert life["networks"]["core"] == {"ipv4_address": spark["core_address"]}
        args = life_args(life)
        assert args.core_shard == spark["core_shards"] and args.core_link == [spark["core_link"]]
        assert args.core_address == spark["core_address"]
        core = _core_network(cfg, "compose.core-life.yaml", env)
        assert core == {"driver": "macvlan", "parent": spark["core_iface"], "subnet": spark["core_link"]}
        assert not any(f":{port}" in p for s in services.values() for p in s.get("ports") or []
                       for port in hbp.CORE_PORTS)                     # nothing of the core is published
    elif "spark" in roles:
        args = life_args(services["life"])
        assert not args.core_shard and "core" not in services["life"]["networks"]
    if hbp.core_shard_here(cfg):
        gpu = cfg["gpu"]
        shard = services["core-shard"]
        # The shard service and the core-link binding only: its one network, no port, no namespace
        # of anyone else's, the GPU reserved.
        assert shard["networks"] == {"core": {"ipv4_address": gpu["core_address"]}}
        assert not shard.get("ports") and "network_mode" not in shard
        assert _core_network(cfg, "compose.core-shard.yaml", env) == {
            "driver": "macvlan", "parent": gpu["core_iface"], "subnet": gpu["core_link"]}
        if hbp.variant(cfg) == "gpu":
            devices = shard["deploy"]["resources"]["reservations"]["devices"]
            assert devices[0]["driver"] == "nvidia" and "gpu" in devices[0]["capabilities"]
        else:                         # CPU images: no NVIDIA device asked of a daemon without one
            assert "deploy" not in shard
        assert shard["command"] == ["core-shard"] and shard["user"] == f"{provision.HOST}:{provision.HOST}"
        assert shard["volumes"]["/srv/hbp/host"]["source"] == "host-home"
        # Its join code: a file of its own, read-only, never in its environment.
        assert shard["volumes"]["/run/hbp-join"]["read_only"]
        assert (Path(shard["volumes"]["/run/hbp-join"]["source"]) / "join").read_text().strip() == gpu["core_join"]
        assert gpu["core_join"] not in json.dumps(shard["environment"])
        # Its process, as entry.sh starts it, parsed by the shard's own parser.
        join = Path(shard["volumes"]["/run/hbp-join"]["source"]) / "join"
        words = [w for w in shell_words(entry_command("core-shard", "brain.regionparallel shard"),
                                        dict(shard["environment"], JOIN=str(join))) if w != "$@"]
        assert words[:4] == ["python", "-m", "brain.regionparallel", "shard"]
        parsed = _shard_args(words[4:])
        assert parsed.join == gpu["core_join"] and parsed.forever
        assert parsed.spark == gpu["core_spark"] and parsed.link == gpu["core_address"]
        assert parsed.core_link == [gpu["core_link"]]
        assert str(parsed.status).startswith("/srv/hbp/host/") and str(parsed.spool).startswith("/srv/hbp/host/")
        if hbp.gpu_hosts(cfg) == []:
            assert set(services) == {"core-shard"}                       # a second Spark: the shard alone
    else:
        assert "core-shard" not in services

    if hbp.gateway_mode(cfg) == "remote":
        net = services["web-net"]
        assert net["environment"]["HBP_FENCE_FROM"] == ",".join(cfg["gateway"]["from"])
        assert any(p.endswith(f":{hbp.GATEWAY_PORT}:{hbp.GATEWAY_PORT}") for p in net["ports"])
        assert f'listen = "0.0.0.0:{hbp.GATEWAY_PORT}"' in deployed["gateway"]

    _code_writer_wired(cfg, deployed, tmp_path / "hbp", monkeypatch)

    if "anchors" in roles:
        port = cfg["anchors"].get("port") or 2222
        assert any(p.endswith(f":{port}:2222") for p in services["anchors"]["ports"])
        assert services["anchors"]["environment"]["HBP_ANCHOR_KEY"] == cfg["anchors"]["key"]


def _sight_is_wired(args, monkeypatch) -> None:
    """Its sight's size, from the life's own command line (its preset and ``--set``, read as
    ``run_life.py`` reads them), reaches both ends: the feature hosts are asked to read
    frames at it (pooled to the brain's scene grid), and its world to render its eye at it."""
    import dataclasses

    import live_in_world
    from brain.config import BORROWED
    from brain.regionparallel import features as pool_module
    from brain.regionparallel import launch
    from brain.regions import frozen

    from brain.regions import donor

    with monkeypatch.context() as patch:
        # The donor's width is read from its cached config at a new life's start; the sight
        # does not depend on it, and this machine has no cache.
        patch.setattr(donor, "resolve", lambda cfg: cfg)
        cfg = live_in_world.embodied_config(args)
        sees = "vision" in cfg.modalities
        if cfg.senses == "pretrained" and sees:
            assert cfg.image_size == BORROWED["image_size"] == 448, "the presets' sharper sight"
            asked = {}

            class Pool:                                       # the coordinator's, as it is built
                def __init__(self, server, specs, root, config, **_):
                    asked.update(specs)

                def start(self):
                    return self

            patch.setattr(pool_module, "FeaturePool", Pool)
            launch.start_features(args, cfg, "cpu", None, raw_only=True, server=object(),
                                  log=lambda *_: None)
            spec = asked[frozen.VISION]
            assert spec["image_size"] == cfg.image_size and spec["pool"] == 4
            assert frozen.grid_side(spec) == cfg.vision_grid == 8, "the same scene grid, the same brain"
            # A host builds what it is asked: a stand-in of the same geometry reads frames so.
            stand_in = frozen.stand_in_specs(image_size=cfg.image_size)[frozen.VISION]
            stand_in["stand_in"]["patch_size"] = 14
            host = frozen.build_encoder(dict(stand_in, pool=spec["pool"]))
            assert (host.image_size, host.side) == (448, 8)
        built = {}

        def construct(kind, **options):
            built.update(options)
            return SimpleNamespace()

        patch.setattr(live_in_world, "_construct", construct)
        from world.robot import remote

        patch.setattr(remote, "is_served", lambda path: True)
        patch.setattr(remote, "RemoteRobot", lambda path, **options: construct(None, **options))
        live_in_world.world_factory(args.world, dataclasses.replace(cfg), body=args.body)(0)
        if sees:
            assert built["view_size"] == max(cfg.image_size, 64), "its eye renders at its sight's size"


def _robot_body_is_wired(cfg: dict, deployed: dict, life: dict, args, home: Path) -> None:
    """The robot role beside the life (deploy/compose.robot.yaml): the life's world is its socket,
    in the volume the robot role serves it from; the robot role's process is the bridge and its
    safety layer, with the owner's configuration, answering the life's account alone; the life
    starts once it is healthy; and the life's own process reaches it as a robot body."""
    import live_in_world
    from test_embodiment import tiny
    from world.robot import serve
    from world.robot.remote import RemoteRobot

    services = deployed["services"]
    robot = services["robot"]
    sock = Path(hbp.ROBOT_SOCKET)
    assert args.world == f"robot:{sock}" and args.body == cfg["spark"]["robot_body"]
    assert life["volumes"][str(sock.parent)] == {"source": "robot-sock", "read_only": True}
    assert robot["volumes"][str(sock.parent)] == {"source": "robot-sock", "read_only": False}
    assert robot["volumes"]["/etc/hbp/robot"] == {"source": str(home / hbp.ROBOT_DIR), "read_only": True}
    assert robot["command"] == ["robot"] and robot["network_mode"] == "host" and robot["read_only"]
    assert robot["user"] == f"{cfg['owner']['uid']}:{cfg['owner']['gid']}"            # the owner's, not the life's
    assert life["depends_on"]["robot"] == {"condition": "service_healthy"}              # the safety layer first
    assert robot["healthcheck"]["test"][-2].endswith("deploy/container/robot_health.py")
    overlay = yaml.safe_load((ROOT / "deploy" / "compose.robot.yaml").read_text(encoding="utf-8"))
    assert f"robot-sock:{sock.parent}" in overlay["services"]["provision-spark"]["volumes"]   # made the owner's
    assert "/run/hbp-robot" in (ROOT / "deploy" / "container" / "provision.py").read_text()
    # Its process, as entry.sh starts it, parsed by the robot server's own parser.
    words = shell_words(entry_command("robot", "world.robot.serve"), robot["environment"])
    assert words[:3] == ["python", "-m", "world.robot.serve"]
    parsed = serve.build_parser().parse_args([w for w in words[3:] if w != "$@"])
    assert parsed.socket == sock and parsed.allow_uid == hbp.LIFE_UID
    assert str(parsed.config) == "/etc/hbp/robot/robot.toml" and parsed.status == Path(hbp.ROBOT_STATUS)
    # The life's own process makes its world from that command line: a robot body, served.
    cfg_brain = tiny("text,vision,scene")
    world = live_in_world.world_factory(args.world, cfg_brain, body=args.body)(0)
    assert isinstance(world, RemoteRobot) and world.path == str(sock) and world.body == cfg["spark"]["robot_body"]
    assert live_in_world.self_change_mode(args) == "propose"                      # in a robot: it waits for you


def _code_writer_wired(cfg: dict, deployed: dict, home: Path, monkeypatch) -> None:
    """The writer of its code changes, from the life's night to the API key (docs/self-change.md)."""
    from world import code_relay, code_writer

    services, roles = deployed["services"], hbp.roles_of(cfg)
    relay_on, writer_on = hbp.code_relay_on(cfg), hbp.code_writer_on(cfg)
    assert ("code-relay" in services) == relay_on and ("code-writer" in services) == writer_on
    # The owner's API key is in the code writer's own volume and nowhere else: no other service
    # mounts it, and the life has no way to it (no mount, no variable).
    for name, service in services.items():
        sources = {m["source"] for m in service["volumes"].values()}
        if name != "code-writer":
            assert "code-writer-config" not in sources and "code-writer-state" not in sources, name
        assert not any("ANTHROPIC" in k or "code-writer.key" in str(v) for k, v in service["environment"].items()), name
    if "spark" in roles:
        life = services["life"]
        args = life_args(life)
        assert {m["source"] for m in life["volumes"].values()}.isdisjoint({"code-link", "code-relay-config"})
        assert args.code_writer == (hbp.CODE_SOCKET if relay_on else None)
    if relay_on:
        relay, life = services["code-relay"], services["life"]
        sock = Path(hbp.CODE_SOCKET)
        assert life["volumes"][str(sock.parent)] == {"source": "code-sock", "read_only": True}
        assert relay["volumes"][str(sock.parent)] == {"source": "code-sock", "read_only": False}
        assert relay["user"] == f"{hbp.CODE_RELAY_UID}:{hbp.CODE_RELAY_UID}" and set(relay["networks"]) == {"relay"}
        assert relay["volumes"]["/etc/hbp"] == {"source": "code-relay-config", "read_only": True}
        assert {m["source"] for m in relay["volumes"].values()}.isdisjoint({"record", "life-home", "web-config"})
        words = shell_words(entry_command("code-relay", "world.code_relay serve"), relay["environment"])
        settings = code_relay.load_config(home / "code-relay.toml")
        assert words[words.index("--config") + 1] == "/etc/hbp/code-relay.toml"
        assert settings["socket"] == hbp.CODE_SOCKET and settings["life_user"] == [str(hbp.LIFE_UID)]
        # Its rows: through the record's writer, which lets its account (and only it) write them.
        record = Path(settings["record_socket"])
        assert relay["volumes"][str(record.parent)] == {"source": "record-sock", "read_only": True}
        assert _flag(entry_block("writer"), "--relay-user") == f"${{HBP_CODE_RELAY_UID:-{hbp.CODE_RELAY_UID}}}"
        # Its night is the life's (the window by its own clock).
        night = hbp.life_option(cfg, "--window") or ""
        assert relay["environment"]["HBP_NIGHT_WINDOW"] == night
        # The names: the web relay's, and the registry's alone, which refuse a request.
        assert relay["volumes"]["/run/hbp-web-names"] == {"source": "web-names", "read_only": True}
        names_group = services["web-names"]["user"].split(":")[1]          # the names files' group (0640)
        assert names_group in [str(g) for g in relay.get("group_add") or []]
        assert "/run/hbp-web-names/participants.txt" in settings["participants"]
        assert "world.code_relay people --from /srv/hbp/research/participants.json --out " \
            "/run/hbp-web-names/participants.txt" in entry_block("web-names")
        if hbp.gateway_mode(cfg) == "relay":
            relay_gw = hbp.net_hosts(cfg["nets"]["relay"])[0]
            assert settings["remote"] == f"code-writer:{hbp.CODE_WRITER_PORT}"
            assert settings["remote_key"] == "/etc/hbp/gateway.key"
            assert f"code-writer:{relay_gw}" in relay["extra_hosts"]
            assert re.search(rf"listen {re.escape(relay_gw)}:{hbp.CODE_WRITER_PORT};.*?proxy_pass "
                             rf"{re.escape(hbp.code_writer_target(cfg))};", deployed["door"], re.S)
            assert hbp.code_writer_target(cfg) == f"gpupc:{hbp.CODE_WRITER_PORT}"
        else:
            link = settings["remote"].split(":", 1)[1]
            assert settings["remote"].startswith("unix:") and relay["volumes"][str(Path(link).parent)]["source"] == \
                "code-link"
            assert services["code-writer"]["volumes"][str(Path(link).parent)] == {"source": "code-link",
                                                                                   "read_only": False}
            assert code_writer.load_config(home / "code-writer.toml")["socket"] == link
    if writer_on:
        writer = services["code-writer"]
        assert writer["network_mode"] == "service:web-net" and writer["user"] == \
            f"{hbp.CODE_WRITER_UID}:{hbp.CODE_WRITER_UID}"
        assert writer["volumes"]["/etc/hbp"] == {"source": "code-writer-config", "read_only": True}
        words = shell_words(entry_command("code-writer", "world.code_writer serve"), writer["environment"])
        settings = code_writer.load_config(home / "code-writer.toml")
        assert words[words.index("--config") + 1] == "/etc/hbp/code-writer.toml"
        assert "fence.py\" --check" in entry_block("code-writer")              # behind the wall, or not at all
        assert settings["key_file"] == "/etc/hbp/code-writer.key" and settings["model"] == "test-model"
        assert settings["relay_user"] == [str(hbp.CODE_RELAY_UID)]
        # Where provisioning puts the key (its volume, as provision-gateway mounts it) is where the
        # code writer reads it (the same volume, at /etc/hbp).
        base = yaml.safe_load((ROOT / "deploy" / "compose.yaml").read_text(encoding="utf-8"))["services"]
        mounted = _volumes(base["provision-gateway"])
        assert mounted["/etc/hbp-code-writer"]["source"] == "code-writer-config"
        source = Path(provision.__file__).read_text(encoding="utf-8")
        assert '_owned(folder, "code-writer.key", CODE_WRITER, CODE_WRITER, 0o600' in source
        assert provision.CODE_WRITER == hbp.CODE_WRITER_UID and provision.CODE_RELAY == hbp.CODE_RELAY_UID
        if hbp.gateway_mode(cfg) == "remote":
            net = services["web-net"]
            port = hbp.CODE_WRITER_PORT
            assert any(p.endswith(f":{port}:{port}") for p in net["ports"])
            assert settings["listen"] == f"0.0.0.0:{port}" and settings["listen_key"] == "/etc/hbp/gateway.key"
            assert settings["listen_from"] == cfg["gateway"]["from"]
            fence = _load("hbp_wiring_fence", ROOT / "deploy" / "container" / "fence.py")
            monkeypatch.setenv("HBP_FENCE_PORT", net["environment"]["HBP_FENCE_PORT"])
            monkeypatch.setenv("HBP_FENCE_FROM", net["environment"]["HBP_FENCE_FROM"])
            rules = fence.configured()
            for one in (hbp.GATEWAY_PORT, port):
                assert f"ip saddr {{ 192.168.1.10 }} tcp dport {one} accept" in rules
            assert hbp.fence_lets_in(rules) == cfg["gateway"]["from"]
        else:
            assert not settings["listen"]


def _core_network(cfg: dict, name: str, env: Dict[str, str]) -> dict:
    """The core link's network as Compose would make it from ``name``."""
    data = interpolate(yaml.safe_load((ROOT / "deploy" / name).read_text(encoding="utf-8")), env)
    net = data["networks"]["core"]
    assert net.get("internal") is True, "the core link gives no route out (no gateway)"
    return {"driver": net["driver"], "parent": net["driver_opts"]["parent"],
            "subnet": net["ipam"]["config"][0]["subnet"]}


def _shard_args(words: List[str]):
    """``python -m brain.regionparallel shard``'s options, by its own parser."""
    import argparse
    from unittest import mock

    from brain.regionparallel import __main__ as shard_main

    seen = {}

    def run_shard(code, spark, link, networks, **kw):
        seen.update(code=code, spark=spark, link=link, networks=networks, **kw)

    with mock.patch("brain.regionparallel.pipeline.run_shard", run_shard):
        shard_main.shard(words)
    return argparse.Namespace(join=seen["code"],
                              spark=seen["spark"], link=seen["link"], core_link=list(seen["networks"]),
                              forever=seen["forever"], status=seen["status"], spool=seen["spool"])


def test_the_machines_cover_every_compose_file_and_profile():
    """The walk above meets every file ./hbp composes with, and every profile it starts."""
    files, profiles = set(), set()
    for cfg in MACHINES.values():
        files |= {p.name for p in hbp.compose_files(cfg)}
        profiles |= set(hbp.role_profiles(cfg))
    assert files == {p.name for p in (ROOT / "deploy").glob("compose*.yaml")}
    assert profiles >= {"spark", "gate", "gateway", "web-relay", "world", "people", "library", "gpu", "features",
                        "teacher", "anchors", "core", "code-writer", "code-relay", "robot", "advisor", "backup",
                        "backup-machine"}


def test_each_cards_plan_serves_the_spark_preset_it_is_for():
    """The GPU PC's teacher and senses follow its card; the Spark's preset must ask for the
    same teacher, or the life learns without it (./hbp check's teacher host says so)."""
    machines = hbp.machines()
    for card, preset in machines.PRESET_FOR_CARD.items():
        if "teacher" not in machines.GPU_PCS[card]["hosts"]:
            continue
        from brain.teachers import RECOMMENDED, model_id

        assert model_id(RECOMMENDED[preset].name) in machines.teacher_args(card), (card, preset)


def test_the_life_s_device_checks_run_where_its_devices_are():
    """./hbp check runs system_check.py's device checks in the life's own container, where
    its registry and its coordinator's status are: anywhere else they read nothing."""
    command = hbp.life_device_check(_cfg("spark"))
    assert command[command.index("--only") + 1] == hbp.DEVICE_CHECKS
    # The life's own --set (borrowed senses, say) reach them too: found in the two-machine
    # rehearsal, where they said "senses are grown here" of a life whose senses were borrowed.
    life = _cfg("spark", spark={"life_args": "--window 23:30-04:00 --set senses=pretrained --set=image_size=56"})
    command = hbp.life_device_check(life)
    assert [command[i + 1] for i, w in enumerate(command) if w == "--set"] == ["senses=pretrained", "image_size=56"]
    names = set(hbp.DEVICE_CHECKS.split(","))
    source = (ROOT / "system_check.py").read_text()
    assert all(f'_guard(checklist, "{n}"' in source for n in names)
    import system_check

    ran = system_check.run_checks(SimpleNamespace(
        role="spark", world=None, life=None, only="aux brains", admin_token_file=None, being_token_file=None,
        checkpoint=Path("/nonexistent/life.pt"), feature_wait=0.0, encode_on_coordinator=False), cfg=None)
    assert [c.name for c in ran.checks] == ["aux brains"]


# ------------------------------------------------------------------ in the life's process
def test_the_feature_port_is_opened_once_for_a_whole_life(monkeypatch):
    """run_life.py opens the feature port for its infancy's trainer, then its real time asked
    for it again: the second found the port taken and lived without senses until a restart."""
    import dataclasses

    import live_in_world
    from brain.config import Config
    from brain.regionparallel import launch

    opened = []

    def start_features(args, cfg, device, media_root, raw_only=False, **_):
        opened.append(raw_only)
        return object(), SimpleNamespace(stop=lambda: None)

    monkeypatch.setattr(launch, "start_features", start_features)
    cfg = dataclasses.replace(Config(), senses="pretrained", modalities="text,hearing,vision,scene")
    args = SimpleNamespace()
    first = live_in_world.feature_source(args, cfg, "cpu")
    assert live_in_world.feature_source(args, cfg, "cpu") is first and opened == [True]


def test_the_life_s_body_is_its_enrolled_devices_and_their_models_are_its_consultants(tmp_path, monkeypatch):
    """The life built its Mind on a bare body: no enrolled device was part of it, so an aux
    brain on a phone, or the teacher's model on the GPU PC, was never a consultant of the
    deployed life (talk.py's was). Its body is now the device coordinator's, as talk.py's."""
    import torch

    import live_in_world
    from brain import remote
    from brain.selfhood.body import Body
    from test_embodiment import tiny

    class Coordinator:
        def status(self):
            return [{"name": "phone", "connected": True, "available": True, "kinds": ["complete"],
                     "capabilities": {"cpu_cores": 8, "aux": [{"name": "qwen", "healthy": True}]},
                     "limits": {"aux": ["qwen"]}},
                    {"name": "gpu-pc", "connected": True, "available": True, "kinds": ["generate", "teacher_targets"],
                     "capabilities": {"cpu_cores": 16}, "limits": {"models": ["Qwen/Qwen3.5-27B"]}}]

    def embody(*_, **__):
        nerves = remote.Nerves(Body(local={"cpu_cores": 4}), coordinator=Coordinator())
        nerves.refresh()
        return nerves

    loaded = []
    monkeypatch.setattr(remote, "embody", embody)
    from brain.agency import build

    real = build.build_mind              # the life's own Mind, with no model loaded here
    monkeypatch.setattr(build, "build_mind", lambda session, **kw: real(
        session, **{**kw, "loader": lambda spec, device: loaded.append(spec) or object()}))
    args = SimpleNamespace(
        world="fake", checkpoint=tmp_path / "brain.pt", state=tmp_path / "world.state", name="Kit", kind="being",
        window="01:00-05:00", corpora=tmp_path / "corpora", journal=tmp_path / "journal.txt",
        workspace=tmp_path / "workspace", voice="", consult=[], no_mind=False, fast=True, total_steps=100,
        seed=0, owner="Owner", research_root=None, no_research=True)
    living = live_in_world.Living(args, tiny("text,scene"), torch.device("cpu"))
    try:
        assert living.body is living.nerves.body and living.body.part("phone") is not None
        living.mind.embody()
        assert set(living.mind.carried) == {"phone/qwen", "remote:gpu-pc:Qwen/Qwen3.5-27B"}
        assert set(loaded) == {"remote:phone:aux:qwen", "remote:gpu-pc:Qwen/Qwen3.5-27B"}
        assert living.session.senses_reporter == living.body.sense
    finally:
        living.close()


def test_the_life_knows_a_face_from_its_own_eyes_through_its_hosts_vision_encoder(tmp_path):
    """Knowing a face from its camera, on the life's own path: the world's observation says
    where a face turned towards it is (``Seen.face``), the life's tick gives it to its life
    memory, which crops its view there and asks the brain's feature source (the hosts'
    DINOv2; here a stand-in on this machine) for the crop's features, and the people memory
    keeps them as a face cue. From behind, nothing is asked."""
    import math

    import torch

    import live_in_world
    from brain.memory import faces
    from brain.regions import frozen
    from brain.regions.sources import LocalFeatures
    from test_embodiment import tiny

    cfg = tiny("text,vision,scene", senses="pretrained", vision_encoder="stand-in:32",
               hearing_encoder="stand-in:32", image_size=112, cerebellum_layers=1)
    source = LocalFeatures(frozen.specs_for(cfg), "cpu")
    args = live_in_world.build_parser().parse_args(
        ["--world", "inprocess", "--checkpoint", str(tmp_path / "brain.pt"), "--state", str(tmp_path / "world.state"),
         "--no-research", "--no-mind", "--fast", "--name", "Kit", "--corpora", str(tmp_path / "corpora"),
         "--journal", str(tmp_path / "journal.txt"), "--workspace", str(tmp_path / "workspace")])
    args.features = source
    living = live_in_world.Living(args, cfg, torch.device("cpu"))
    try:
        assert living.model.feature_source is source
        life = living.session.life
        assert life.faces.source() is source, "the life memory looks through the brain's own hosts"
        world, me = living.world, living.world.agent(living.identity.world_name)
        marit = next(a for a in world.agents.values() if a.name == "Marit")
        for other in world.agents.values():
            other.present = other is me or other is marit
        marit.x, marit.y = me.x + 1.0 * math.cos(me.heading), me.y + 1.0 * math.sin(me.heading)
        marit.heading = me.heading + math.pi + 0.3
        living.being.observation = world.observe(me.name)
        assert [s.face for s in living.being.observation.seen if s.kind == "person"][0]
        living.tick()
        person = life.people.by_track(f"{life.run}:{marit.id}")
        assert person is not None
        cue = faces.cue_for(source.digests()[frozen.VISION])
        assert len(life.people.banks[person.pid].get(cue, [])) == 1, "her face, from its own eyes"
        looks = life.faces.looks
        marit.heading = me.heading                                          # her back to it
        living.being.observation = world.observe(me.name)
        life.clock = lambda: 1e12                                           # long after: due again
        living.tick()
        assert life.faces.looks == looks, "from behind: no face, nothing asked"
    finally:
        living.close()


def test_the_life_s_page_trains_its_policy_as_often_as_its_world_turns_do(monkeypatch):
    import run_life

    seen = {}

    def create_app(**kwargs):
        seen.update(kwargs)
        return object()

    import brain.interface as interface

    monkeypatch.setattr(interface, "create_app", create_app)
    monkeypatch.setattr(interface, "serve", lambda *a, **k: None)
    living = SimpleNamespace(session=None, mind=None, research=None, run=lambda ticks: None, save=lambda: None,
                             close=lambda: None, command=lambda line: None, running=False)
    import live_in_world

    monkeypatch.setattr(live_in_world, "Living", lambda *a, **k: living)
    args = SimpleNamespace(port=8080, host="127.0.0.1", checkpoint=Path("x.pt"), learn_every=7, ticks=0)
    assert run_life.live(args, None, "cpu") == 0
    assert seen["learn_every"] == 7


def test_every_client_and_the_server_ask_one_function_whether_a_token_was_refused():
    from world.join_tokens import REFUSED, refused_for_token, token_refusal

    assert refused_for_token(token_refusal("no", id=3)) and token_refusal("no", id=3)["id"] == 3
    assert not refused_for_token({"type": "error", "error": "x"}) and not refused_for_token({"refused": REFUSED})
    for name in ("client.py", "realistic_client.py", "visitor.py", "server.py"):
        text = (ROOT / "world" / name).read_text(encoding="utf-8")
        assert "refused_for_token(" in text, name
        assert not re.search(r"""\.get\("refused"\)\s*==|"refused":\s*"token"|== REFUSED""", text), name


DOCKER = __import__("shutil").which("docker")


@pytest.mark.skipif(DOCKER is None or __import__("subprocess").run(
    ["docker", "compose", "version"], capture_output=True).returncode != 0, reason="no docker compose CLI here")
@pytest.mark.parametrize("machine", ["spark", "all", "world PC (16 GB, the speech recogniser)",
                                     "GPU PC (32 GB) and gateway", "GPU PC (32 GB), gateway and its code writer",
                                     "all, with a code writer"], ids=_ids)
def test_compose_itself_renders_what_the_walk_reads(machine, tmp_path):
    """The rendering above, against ``docker compose config`` where Compose is installed: the
    same services, and for each its command, environment and mounts."""
    import json
    import os
    import subprocess

    cfg = MACHINES[machine]
    home = tmp_path / "hbp"
    ours = render(cfg, home)["services"]
    command = hbp.compose(cfg, home, hbp.role_profiles(cfg)) + ["config", "--format", "json"]
    env = {k: v for k, v in os.environ.items() if k != "DOCKER_HOST"}
    theirs = json.loads(subprocess.run(command, capture_output=True, text=True, env=env, check=True).stdout)["services"]
    assert set(ours) == set(theirs)
    for name, service in theirs.items():
        # (Compose prints a literal $ as $$ again, so its output can be read back.)
        assert [w.replace("$$", "$") for w in service.get("command") or []] == (ours[name].get("command") or []), name
        assert {k: str(v) for k, v in (service.get("environment") or {}).items()} == ours[name]["environment"], name
        mounts = {m["target"]: {"source": m.get("source"), "read_only": bool(m.get("read_only"))}
                  for m in service.get("volumes") or []}
        assert mounts == ours[name]["volumes"], name
