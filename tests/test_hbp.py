"""./hbp, the owner's one command for the containers (docs/setup.md), without Docker: its
settings, the owner's secrets on the host, what it writes for compose (the life's settings,
the door's rules, the gateway's settings), the commands it runs, and that `docker compose
config` takes the result (when the docker CLI is here; it needs no daemon). The pieces the
containers run (deploy/container/: the schedules, the firewall's list, the bridge for a
withdrawal's life pass) and the pages' client checks behind the door are tested here too.
The containers themselves: tests/test_containers.py (HBP_DOCKER_TESTS=1)."""

from __future__ import annotations

import datetime as dt
import importlib.machinery
import importlib.util
import ipaddress
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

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


hbp = _load("hbp_cli", REPO / "hbp")
clock = _load("hbp_clock", CONTAINER / "clock.py")
fence = _load("hbp_fence", CONTAINER / "fence.py")
bridge = _load("hbp_bridge", CONTAINER / "bridge.py")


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


# ------------------------------------------------------------------ settings and secrets
def test_settings_are_the_owners_alone_and_come_back_as_written(tmp_path):
    home = tmp_path / "hbp"
    cfg = _cfg("spark")
    hbp.save(cfg, home)
    assert stat.S_IMODE(home.stat().st_mode) == 0o700
    assert stat.S_IMODE((home / "hbp.json").stat().st_mode) == 0o600
    again = hbp.load(home)
    assert again["owner"]["name"] == "Kari Nordmann" and again["spark"]["world"] == "worldpc"
    # A key added in a later version is there with its default.
    data = json.loads((home / "hbp.json").read_text())
    del data["spark"]["battery"]
    (home / "hbp.json").write_text(json.dumps(data))
    assert hbp.load(home)["spark"]["battery"] is True
    with pytest.raises(SystemExit, match="./hbp setup"):
        hbp.load(tmp_path / "nowhere")


def test_a_private_file_is_never_written_through_a_link(tmp_path):
    secret = tmp_path / "elsewhere"
    secret.write_text("theirs")
    link = tmp_path / "page-token"
    link.symlink_to(secret)
    hbp.write_private(link, "mine\n")
    assert secret.read_text() == "theirs"                  # the link was replaced, not followed
    assert not link.is_symlink() and link.read_text() == "mine\n"
    assert stat.S_IMODE(link.stat().st_mode) == 0o600


def test_a_token_copied_in_is_checked_and_owner_only(tmp_path):
    good = tmp_path / "from-worldpc"
    good.write_text("b" * 48 + "\n")
    os.chmod(good, 0o644)
    hbp.copy_token(good, tmp_path / "hbp" / "world-being-token")
    copied = tmp_path / "hbp" / "world-being-token"
    assert copied.read_text() == "b" * 48 + "\n" and stat.S_IMODE(copied.stat().st_mode) == 0o600
    short = tmp_path / "short"
    short.write_text("abc")
    with pytest.raises(SystemExit, match="no token"):
        hbp.copy_token(short, tmp_path / "hbp" / "x")


def test_render_writes_what_compose_reads_with_modes_that_keep_secrets(tmp_path):
    home = tmp_path / "hbp"
    cfg = _cfg("spark")
    written = hbp.render(cfg, home, ["172.18.0.0/16"])
    names = {p.name for p in written}
    assert {"compose.env", "life.env", "door.conf", "web-gateway.toml", "welfare.toml", "web-names.txt",
            "web-blocklist.txt"} <= names
    mode = lambda name: stat.S_IMODE((home / name).stat().st_mode)          # noqa: E731
    assert mode("compose.env") == 0o600 and mode("web-names.txt") == 0o600 and mode("web-gateway.toml") == 0o600
    # The containers that mount these read them: they hold no secret.
    assert mode("life.env") == 0o644 and mode("door.conf") == 0o644 and mode("welfare.toml") == 0o644
    # The owner's own lists are written once and then left alone.
    (home / "web-names.txt").write_text("Kari\n")
    hbp.render(cfg, home)
    assert (home / "web-names.txt").read_text() == "Kari\n"
    # No token's value is ever in what compose reads (the life's settings name its token's file).
    (home / "page-token").write_text("p" * 48 + "\n")
    hbp.render(cfg, home)
    for name in ("compose.env", "life.env", "door.conf", "web-gateway.toml"):
        assert "p" * 48 not in (home / name).read_text()


def test_env_values_are_quoted_for_compose_and_a_newline_or_quote_is_refused():
    text = hbp.env_file({"A": "plain", "B": "two words", "C": "$HOME", "D": ""})
    assert "A=plain\n" in text and "B='two words'\n" in text and "C='$HOME'\n" in text and "D=\n" in text
    for bad in ("a\nb", "it's"):
        with pytest.raises(SystemExit):
            hbp.env_file({"X": bad})


# ------------------------------------------------------------------ networks
def test_the_networks_are_free_24s_that_overlap_nothing_of_the_machine():
    taken = [ipaddress.ip_network("10.231.1.0/24"), ipaddress.ip_network("10.231.2.0/23"),
             ipaddress.ip_network("192.168.1.0/24")]
    nets = hbp.choose_nets(taken)
    assert set(nets) == set(hbp.NETS)
    chosen = [ipaddress.ip_network(n) for n in nets.values()]
    assert all(n.prefixlen == 24 and n.subnet_of(hbp.POOL) for n in chosen)
    assert not any(a.overlaps(b) for a in chosen for b in taken)
    assert len(set(chosen)) == len(chosen)
    assert hbp.net_hosts("10.231.7.0/24") == ("10.231.7.1", "10.231.7.10")


def test_dockers_own_ranges_are_never_home():
    cfg = _cfg("spark")
    ranges = hbp.not_home(cfg, ["172.18.0.0/16", "192.168.240.0/20", "nonsense"])
    assert "172.17.0.0/16" in ranges                       # docker0
    assert all(n in ranges for n in cfg["nets"].values())
    assert "172.18.0.0/16" in ranges and "192.168.240.0/20" in ranges
    assert "nonsense" not in ranges


# ------------------------------------------------------------------ what compose reads
def test_the_lifes_settings_name_its_being_token_and_no_admin_token(tmp_path):
    env = hbp.life_env(_cfg("spark", spark={"life_args": "--accelerated-days 0"}))
    args = env["LIFE_ARGS"]
    assert "--being-token-file /srv/hbp/life/.config/hbp/world-being-token" in args
    assert "--admin-token" not in args
    assert "--host 0.0.0.0 --port 8080" in args and "--owner Owner" in args
    assert args.endswith("--accelerated-days 0")
    assert env["WORLD"] == "ws://world:8800"
    assert env["HBP_EXPERIMENTS"] == "/srv/hbp/life/human-brain-project/experiments"


def test_the_door_lets_in_the_home_network_but_never_dockers_ranges(tmp_path):
    cfg = _cfg("spark")
    conf = hbp.door_conf(cfg, ["172.18.0.0/16"])
    life_gw, life_ip = hbp.net_hosts(cfg["nets"]["life"])
    _, page_ip = hbp.net_hosts(cfg["nets"]["page"])
    record_gw, _ = hbp.net_hosts(cfg["nets"]["record"])
    # Every server's rules deny Docker's ranges before they allow the home ranges.
    block = conf.split("listen 0.0.0.0:8080;")[1].split("location")[0]
    lines = [line.strip() for line in block.splitlines() if line.strip().startswith(("allow", "deny"))]
    first_allow = next(i for i, line in enumerate(lines) if line.startswith("allow"))
    assert {"deny 172.17.0.0/16;", "deny 172.18.0.0/16;", f"deny {cfg['nets']['life']};"} <= set(lines[:first_allow])
    assert "allow 192.168.0.0/16;" in lines and "allow 10.0.0.0/8;" in lines and lines[-1] == "deny all;"
    assert not any(line.startswith("allow") and ("0.0.0.0/0" in line or "::/0" in line) for line in lines)
    # The page sees each client's own address: the door's, never one the client sent.
    assert "proxy_set_header X-Forwarded-For $remote_addr;" in conf
    assert f"proxy_pass http://{life_ip}:8080;" in conf and f"proxy_pass http://{page_ip}:8090;" in conf
    assert f"proxy_pass {life_ip}:47475;" in conf and f"proxy_pass {life_ip}:47476;" in conf
    # The life's one way out, and the record's to the anchors, each from its own network only.
    assert f"listen {life_gw}:8800; allow {cfg['nets']['life']}; deny all; proxy_pass worldpc:8800;" in conf
    assert f"listen {record_gw}:47422; allow {cfg['nets']['record']}; deny all; proxy_pass nas.lan:2222;" in conf


def test_on_one_machine_the_door_relays_no_world_and_the_life_finds_it_on_its_network():
    cfg = _cfg("all")
    cfg["spark"]["anchors"] = ""
    conf = hbp.door_conf(cfg)
    assert ":8800;" not in conf and ":47422;" not in conf
    env = hbp.compose_env(cfg, Path("/home/kari/.config/hbp"))
    assert env["HBP_WORLD_ALIAS"] == "world-relay"         # "world" is the world container itself
    assert "--asr http://asr:8300/v1" in env["HBP_WORLD_ARGS"]
    assert [f.name for f in hbp.compose_files(cfg)][-2:] == ["compose.all.yaml", "compose.selfchange.yaml"]
    # The gate container comes with the gate's sandbox (it runs the gate's contained work where the
    # life's own sandbox does not hold).
    assert hbp.role_profiles(cfg) == ["spark", "gate", "world", "gpu"]
    cfg["spark"]["self_change_sandbox"] = False
    assert hbp.role_profiles(cfg) == ["spark", "world", "gpu"]


def test_the_gateways_settings_let_the_life_and_the_owner_ask():
    toml = hbp.gateway_toml(_cfg("spark"))
    import tomllib

    data = tomllib.loads(toml)
    assert data["life_user"] == ["10001"] and data["admin_user"] == ["1000"]
    assert data["searxng"] == "unix:/run/hbp-searxng/searxng.sock" and data["safe_search"] == "strict"
    sys.path.insert(0, str(REPO))
    from world.web_gateway import DEFAULTS

    assert set(data) <= set(DEFAULTS)                       # the gateway refuses unknown settings


def test_compose_env_names_images_ids_and_the_anchors():
    cfg = _cfg("spark", spark={"anchors": "hbp-anchor@nas.lan:2200"})
    env = hbp.compose_env(cfg, Path("/home/kari/.config/hbp"))
    assert env["HBP_IMAGE"] == "hbp:gpu" and env["HBP_WORLD_IMAGE"] == "hbp-world:gpu"
    assert env["HBP_OWNER_UID"] == 1000 and env["HBP_LIFE_IP"].endswith(".10")
    assert env["HBP_ANCHOR_TARGETS"] == "--ssh hbp-anchor@anchors"
    assert hbp.anchors_target(cfg) == "nas.lan:2200"
    cfg["variant"] = "cpu"
    assert hbp.compose_env(cfg, Path("/x"))["HBP_DEVICE"] == "cpu"
    assert hbp.compose_files(cfg) == [hbp.COMPOSE, hbp.DEPLOY / "compose.selfchange.yaml"]   # the gate's sandbox: default


def test_profiles_follow_the_roles_and_what_setup_was_given():
    cfg = _cfg("world", "gpu", world={"people": True, "library": "/srv/films"},
               gpu={"features_join": "CODE1"})
    assert hbp.role_profiles(cfg) == ["world", "people", "library", "gpu", "features"]
    cfg = _cfg("anchors")
    assert hbp.role_profiles(cfg) == ["anchors"]
    assert hbp.images_for(cfg) == ["hbp-anchors:local"]


# ------------------------------------------------------------------ the commands it runs
def _run(tmp_path, monkeypatch, *argv):
    monkeypatch.setenv("HBP_HOME", str(tmp_path / "hbp"))
    ran = []
    real = hbp.Docker.__init__

    def recording(self, dry=False, verbose=False):
        real(self, dry=True, verbose=False)
        ran.append(self)

    monkeypatch.setattr(hbp.Docker, "__init__", recording)
    code = hbp.main(list(argv))
    return code, [command for docker in ran for command in docker.ran]


def test_setup_asks_only_what_it_must_and_up_provisions_before_it_starts(tmp_path, monkeypatch):
    code, ran = _run(tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--world", "worldpc",
                     "--anchors", "", "--no-build", "--cpu", "--owner-uid", "1000:1000")
    assert code == 0
    cfg = hbp.load(tmp_path / "hbp")
    assert cfg["roles"] == ["spark"] and cfg["owner"]["uid"] == 1000 and cfg["variant"] == "cpu"
    with pytest.raises(SystemExit, match="world PC"):
        _run(tmp_path / "other", monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--no-build")
    code, ran = _run(tmp_path, monkeypatch, "up")
    words = [" ".join(c) for c in ran]
    provision = [i for i, w in enumerate(words) if "run --rm --no-deps provision-spark" in w]
    up = [i for i, w in enumerate(words) if " up -d " in w + " "]
    assert provision and up and provision[0] < up[0]
    assert "--profile spark" in words[up[0]] and "--profile tools" not in words[up[0]]


def test_as_life_runs_in_its_own_container_and_owner_commands_in_the_owners(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--owner-name", "Kari", "--no-build", "--cpu",
         "--owner-uid", "1000")
    _, ran = _run(tmp_path, monkeypatch, "as-life", "git", "log", "-1")
    words = ran[-1]
    # Stopped (dry run): a fresh container of the life's own service, as the life.
    assert words[words.index("run"):words.index("run") + 3] == ["run", "--rm", "--no-deps"]
    assert words[-5:] == ["life", "as-life", "git", "log", "-1"]
    _, ran = _run(tmp_path, monkeypatch, "resume", "--reason", "calm for an hour")
    words = ran[-1]
    assert "owner" in words and "owner-live" not in words
    assert words[words.index("owner") + 1:] == ["run", "python", "-m", "brain.research.recorder", "resume",
                                                "--reason", "calm for an hour"]
    _, ran = _run(tmp_path, monkeypatch, "participants", "add", "Anna", "--role", "researcher")
    words = ran[-1]
    assert "record-tool" in words and words[-4:] == ["add", "Anna", "--role", "researcher"]


def test_withdraw_refuses_while_the_life_runs(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--world", "w", "--no-build",
         "--cpu", "--owner-uid", "1000")
    monkeypatch.setattr(hbp, "running", lambda *a: True)
    code, _ = _run(tmp_path, monkeypatch, "participants", "withdraw", "R01")
    assert code == 1


DOCKER = shutil.which("docker")


def _compose_config(home: Path, cfg: dict) -> subprocess.CompletedProcess:
    hbp.render(cfg, home)
    profiles = hbp.role_profiles(cfg) + ["tools"] + (["live"] if "spark" in hbp.roles_of(cfg) else [])
    command = hbp.compose(cfg, home, profiles) + ["config", "--quiet"]
    env = {k: v for k, v in os.environ.items() if k != "DOCKER_HOST"}
    return subprocess.run(command, capture_output=True, text=True, env=env, timeout=60)


@pytest.mark.skipif(DOCKER is None or subprocess.run(["docker", "compose", "version"], capture_output=True).returncode,
                    reason="no docker compose CLI here")
@pytest.mark.parametrize("roles,changes", [
    (("spark",), {}),
    (("spark",), {"spark": {"self_change_sandbox": False}}),
    (("world",), {"world": {"people": True, "library": "/tmp", "display": ":0"}}),
    (("gpu",), {"gpu": {"features_join": "x", "teacher_join": "y"}}),
    (("anchors",), {"anchors": {"key": "ssh-ed25519 AAAA test"}}),
    (("all",), {}),
    (("all", "anchors"), {"variant": "cpu"}),
])
def test_docker_compose_takes_every_machines_configuration(tmp_path, roles, changes):
    cfg = _cfg(*roles, **changes)
    done = _compose_config(tmp_path / "hbp", cfg)
    assert done.returncode == 0, done.stderr


@pytest.mark.skipif(DOCKER is None or subprocess.run(["docker", "compose", "version"], capture_output=True).returncode,
                    reason="no docker compose CLI here")
def test_the_composed_services_keep_their_boundaries(tmp_path):
    cfg = _cfg("all", variant="gpu")
    home = tmp_path / "hbp"
    hbp.render(cfg, home)
    profiles = hbp.role_profiles(cfg) + ["tools", "live", "anchors", "provision-spark", "provision-world", "provision-gpu"]
    command = hbp.compose(cfg, home, profiles) + ["config", "--format", "json"]
    env = {k: v for k, v in os.environ.items() if k != "DOCKER_HOST"}
    data = json.loads(subprocess.run(command, capture_output=True, text=True, env=env, check=True).stdout)
    services, networks = data["services"], data["networks"]
    project = cfg["project"]
    life = services["life"]
    assert life["user"] == "10001:10001" and life["read_only"] and life["cap_drop"] == ["ALL"]
    assert "no-new-privileges:true" in life["security_opt"]
    assert set(life["networks"]) == {"life"} and networks["life"]["internal"] is True
    targets = {m["target"]: m for m in life["volumes"]}
    assert targets["/run/hbp-record"]["read_only"] and targets["/run/hbp-web"]["read_only"]
    assert "/srv/hbp/research" not in targets and "/srv/hbp/record" not in targets
    assert targets["/etc/hbp/life.env"]["read_only"]
    assert life["deploy"]["resources"]["reservations"]["devices"][0]["driver"] == "nvidia"
    writer = services["writer"]
    assert writer["network_mode"] == "none" and writer["user"] == "10002:10100"
    assert {m["target"] for m in writer["volumes"]} >= {"/srv/hbp/research", "/run/hbp-record"}
    for name in ("gateway", "searxng"):
        assert services[name]["network_mode"] == "service:web-net"
        assert "NET_ADMIN" not in (services[name].get("cap_add") or [])
    assert services["web-net"]["cap_add"] == ["NET_ADMIN"]
    assert services["page"]["user"] == "10004:10100" and networks["page"]["internal"] is True
    assert {m["target"]: m["read_only"] for m in services["page"]["volumes"]}["/srv/hbp/research"]
    assert services["door"]["network_mode"] == "host" and services["door"]["user"] == "101:101"
    assert networks["record"]["internal"] is True and set(services["record-jobs"]["networks"]) == {"record"}
    assert services["coordinator"]["network_mode"] == "service:life"
    # Each container its own tokens: only the life mounts the life's home; only the writer,
    # the record's jobs and its tools the record; only the owner's tools the owner's folder.
    mounting = lambda volume: {n for n, s in services.items()                       # noqa: E731
                               for m in s.get("volumes") or [] if m.get("source") == volume}
    assert mounting("life-home") == {"life", "coordinator", "fetch", "provision-spark"}
    assert mounting("record") == {"writer", "page", "web-names", "record-jobs", "owner", "owner-live", "record-tool",
                                  "record-net", "provision-spark"}
    assert mounting("record-home") == {"record-jobs", "record-tool", "record-net", "provision-spark"}
    assert mounting(str(home)) == {"owner", "owner-live", "provision-spark", "provision-world", "provision-gpu"}
    # Ports go to IPv4 only (Docker's proxy, which hides a client's address, is not used for IPv6).
    for name in ("world", "asr", "anchors"):
        for port in services[name].get("ports") or []:
            assert port["host_ip"] == "0.0.0.0"
    # Logs are capped.
    for name, service in services.items():
        if service.get("logging"):
            assert service["logging"]["options"]["max-size"] and service["logging"]["options"]["max-file"]
    assert project


# ------------------------------------------------------------------ the containers' pieces
def test_the_web_firewall_denies_what_the_gateways_unit_denied():
    from world.web_gateway import UNIT_DENIED

    listed = {str(n) for n in UNIT_DENIED}
    assert set(fence.DENIED_V4) | set(fence.DENIED_V6) == listed
    rules = fence.ruleset()
    assert 'oif "lo" accept' in rules and rules.count("reject with icmpx admin-prohibited") == 2
    for cidr in listed:
        assert cidr in rules


def test_the_clock_keeps_the_houses_time_through_summer_time():
    from zoneinfo import ZoneInfo

    oslo = ZoneInfo("Europe/Oslo")
    jobs = clock.parse(["--at", "05:30", "--nice", "19", "--", "battery", ";;", "--at", "sun 07:20", "--spread",
                        "600", "--", "walk"])
    battery, walk = jobs
    assert battery.hour == 5 and battery.minute == 30 and battery.nice == 19 and battery.command == ["battery"]
    assert walk.weekday == 6 and walk.spread == 600.0
    # The night the clocks go forward (29 March 2026): 05:30 is still 05:30 in Oslo.
    before = dt.datetime(2026, 3, 29, 0, 30, tzinfo=oslo)
    due = clock.next_time(battery, before)
    assert (due.hour, due.minute, due.date()) == (5, 30, dt.date(2026, 3, 29))
    assert due.utcoffset() == dt.timedelta(hours=2)
    due = clock.next_time(battery, dt.datetime(2026, 3, 29, 6, 0, tzinfo=oslo))
    assert due.date() == dt.date(2026, 3, 30)
    sunday = clock.next_time(walk, dt.datetime(2026, 12, 25, 9, 0, tzinfo=oslo))       # a Friday
    assert sunday.date() == dt.date(2026, 12, 27) and sunday.hour == 7
    for bad in (["--at", "25:00", "--", "x"], ["--at", "05:30"], ["--at", "fri 5", "--", "x"], ["--", "x"]):
        with pytest.raises(ValueError):
            clock.parse(bad)


def test_the_clock_runs_a_watched_job_again_when_its_file_changes(tmp_path):
    watched = tmp_path / "participants.json"
    watched.write_text("{}")
    marker = tmp_path / "ran"
    job = clock.parse(["--watch", str(watched), "--every", "0.01", "--", sys.executable, "-c",
                       f"open({str(marker)!r}, 'a').write('x')"])
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 2:
            watched.write_text('{"changed": 1}')

    clock.serve(job, sleep=sleep, log=lambda _: None, rounds=4)
    assert marker.read_text() == "xx"                     # at start, and once after the change


def test_the_bridge_runs_the_life_pass_and_nothing_else():
    good = ["env", "HOME=/srv/hbp/life", "PYTHONDONTWRITEBYTECODE=1", "/opt/hbp/venv/bin/python", "-m",
            "brain.research.governance", "life", "gather", "--life-dir", "/srv/hbp/life/human-brain-project"]
    assert bridge.allowed(good) == (True, "")
    assert bridge.life_command(good)[:5] == ["as-life", "--cwd", "/opt/hbp/code", "env", "HOME=/srv/hbp/life"]
    assert bridge.life_command(good)[6:10] == ["python", "-m", "brain.research.governance", "life"]
    for bad in (["sh", "-c", "id"],
                ["env", "HOME=/root", *good[2:]],
                [*good[:4], "-m", "brain.research.recorder", "life", "x"],
                [*good[:7], "--evil"],
                [*good, "a\nb"]):
        assert bridge.allowed(bad)[0] is False


def test_the_bridge_answers_over_its_socket(tmp_path):
    import socket
    import threading

    path = str(tmp_path / "b.sock")
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen(1)
    seen = []

    def run(command, payload):
        seen.append((command, payload))
        return 0, '{"ok": true, "result": {"done": 1}}\n'

    thread = threading.Thread(target=bridge.serve_one, args=(server, run), daemon=True)
    thread.start()
    argv = ["env", "HOME=/srv/hbp/life", "PYTHONDONTWRITEBYTECODE=1", "python", "-m", "brain.research.governance",
            "life", "plan"]
    code, out, refused = bridge.ask(path, argv, '{"plan": {}}')
    thread.join(5)
    server.close()
    assert code == 0 and '"done": 1' in out and not refused
    assert seen[0][1] == '{"plan": {}}' and seen[0][0][0] == "as-life"


def test_the_life_pass_goes_through_the_bridge_in_containers(tmp_path, monkeypatch):
    sys.path.insert(0, str(REPO))
    import brain.research.governance as gov

    monkeypatch.setenv("HBP_AS_LIFE", "python /opt/hbp/code/deploy/container/bridge.py ask /run/hbp-bridge/bridge.sock")
    runner = gov.LifeRunner(account="nobody-here-42", python="/opt/hbp/venv/bin/python", code=tmp_path,
                            home="/srv/hbp/life")
    command = runner.command("gather")
    assert command[:4] == ["python", "/opt/hbp/code/deploy/container/bridge.py", "ask", "/run/hbp-bridge/bridge.sock"]
    tail = command[command.index("--") + 1:]
    assert bridge.allowed(tail)[0], tail


def test_the_entry_point_is_the_owners_and_out_of_self_changes_reach():
    sys.path.insert(0, str(REPO))
    from brain.guard.selfchange import is_protected

    for path in ("hbp", "deploy/compose.yaml", "deploy/container/entry.sh", "deploy/container/fence.py",
                 ".dockerignore"):
        assert is_protected(path), path


def test_every_container_script_parses():
    for script in ("entry.sh", "world.sh", "anchors-entry.sh"):
        assert subprocess.run(["sh", "-n", str(CONTAINER / script)]).returncode == 0, script
        assert os.access(CONTAINER / script, os.X_OK), script


# ------------------------------------------------------------------ the pages behind the door
def test_a_client_in_dockers_ranges_is_not_home_for_the_pages(monkeypatch):
    sys.path.insert(0, str(REPO))
    from world.home_network import home_peer, not_home_ranges, trusted_proxy, uvicorn_proxy_options

    monkeypatch.setenv("HBP_NOT_HOME", "10.231.1.0/24,172.17.0.0/16")
    assert home_peer("192.168.1.20") and home_peer("10.0.0.5") and home_peer("127.0.0.1")
    assert not home_peer("10.231.1.1")                      # the bridge's gateway: Docker's proxy, a host process
    assert not home_peer("172.17.0.1") and not home_peer("::ffff:172.17.0.3")
    assert not home_peer("192.0.2.2") and not home_peer("8.8.8.8") and not home_peer("testclient")
    monkeypatch.setenv("HBP_NOT_HOME", "")
    assert home_peer("10.231.1.1")                          # outside containers: as before
    monkeypatch.setenv("HBP_NOT_HOME", "10.231.1.0/24,bad")
    with pytest.raises(ValueError):
        not_home_ranges()
    # X-Forwarded-For only from the door's address, never by default.
    monkeypatch.delenv("HBP_TRUSTED_PROXY", raising=False)
    assert trusted_proxy() is None and uvicorn_proxy_options() == {"proxy_headers": False}
    monkeypatch.setenv("HBP_TRUSTED_PROXY", "10.231.1.1")
    assert uvicorn_proxy_options() == {"proxy_headers": True, "forwarded_allow_ips": "10.231.1.1"}
    monkeypatch.setenv("HBP_TRUSTED_PROXY", "*")
    with pytest.raises(ValueError):
        trusted_proxy()


def test_the_lifes_page_sees_the_real_client_behind_the_door_and_refuses_dockers(monkeypatch):
    """The life's page as uvicorn serves it in its container: X-Forwarded-For believed from the
    door's address only; Docker's ranges refused whatever comes in."""
    sys.path.insert(0, str(REPO))
    from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

    from brain.interface.server import _client_refusal

    monkeypatch.setenv("HBP_NOT_HOME", "10.231.1.0/24,172.17.0.0/16")
    seen = {}

    async def app(scope, receive, send):
        seen["client"] = scope["client"][0]

    async def call(peer, forwarded=None):
        headers = [(b"host", b"spark:8080")]
        if forwarded:
            headers.append((b"x-forwarded-for", forwarded.encode()))
        scope = {"type": "http", "client": (peer, 5000), "headers": headers, "scheme": "http"}
        await ProxyHeadersMiddleware(app, trusted_hosts="10.231.1.1")(scope, None, None)
        return _client_refusal(seen["client"], {"host": "spark:8080"})

    import asyncio

    assert asyncio.run(call("10.231.1.1", "192.168.1.20")) is None                  # a PC at home, via the door
    assert "home network only" in asyncio.run(call("10.231.1.1", "203.0.113.9"))    # the internet, via the door
    assert "home network only" in asyncio.run(call("10.231.1.1"))                   # the bridge, no door
    assert "home network only" in asyncio.run(call("10.231.1.7", "192.168.1.20"))   # not the door: header ignored
