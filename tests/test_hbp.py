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
    cfg = _cfg("spark", spark={"gateway": "gpupc"})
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
    # Its computer's gateway stays beside the life on one machine (its socket, no port, no relay).
    assert hbp.role_profiles(cfg) == ["spark", "gate", "gateway", "world", "gpu"]
    assert hbp.gateway_mode(cfg) == "local" and "compose.gateway.yaml" not in [f.name for f in hbp.compose_files(cfg)]
    assert ":47480" not in conf
    cfg["spark"]["self_change_sandbox"] = False
    assert hbp.role_profiles(cfg) == ["spark", "gateway", "world", "gpu"]


def test_the_gateways_settings_let_the_life_and_the_owner_ask():
    toml = hbp.gateway_toml(_cfg("spark", "gateway"))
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


# ------------------------------------------------------------------ the owner's join token, and the visit
class LocalDocker(hbp.Docker):
    """What ./hbp runs in the record's and the owner's containers, run here on a record folder
    of the test's (the participants command itself, for real: its registry, join tokens and
    visitors file); the world's provisioning copies the visitors file to the world's place.
    Nothing else is expected."""

    def __init__(self, home: Path, record: Path, world_visitors: Path):
        super().__init__(dry=False)
        self.home, self.record, self.world_visitors = home, record, world_visitors

    @staticmethod
    def service(command):
        i = command.index("--no-deps") + 1
        while command[i].startswith("-"):
            i += 2 if command[i] in ("-v", "-w", "--user") else 1
        return command[i], command[i + 1:]

    def run(self, command, check=True, input=None, capture=False, cwd=None):
        command = list(command)
        self.ran.append(command)
        service, rest = self.service(command)
        if service == "provision-world":
            shutil.copyfile(self.home / "visitors.json", self.world_visitors)
            os.chmod(self.world_visitors, 0o600)
            return subprocess.CompletedProcess(command, 0, "", "")
        assert service in ("owner", "record-tool") and rest[:1] == ["run"], command
        inner = [sys.executable if word == "python" else word.replace("/srv/hbp/research", str(self.record))
                 for word in rest[1:]]
        done = subprocess.run(inner, capture_output=True, text=True, cwd=REPO, input=input)
        if check and done.returncode:
            raise SystemExit(done.stdout + done.stderr)
        return done

    def output(self, command, check=True):
        return self.run(command, check=check, capture=True).stdout

    def asked(self, since: int = 0):
        """The participants subcommands run since ``since`` (show, add, token, ...)."""
        out = []
        for command in self.ran[since:]:
            _, rest = self.service(command)
            if "brain.research.participants" in rest:
                words = rest[rest.index("--visitors-file") + 2:]
                out.append(words[0])
        return out


def _owner_world(tmp_path, *roles, **changes):
    home, record, world = tmp_path / "hbp", tmp_path / "research", tmp_path / "world-visitors.json"
    cfg = _cfg(*roles, **changes)
    hbp.save(cfg, home)
    return cfg, home, record, world, LocalDocker(home, record, world)


def _admits(world_visitors: Path, name: str, token: str) -> bool:
    sys.path.insert(0, str(REPO))
    from world.join_tokens import JoinRules

    return JoinRules("a" * 48, "b" * 48, world_visitors).admit("visitor", name, token).ok


def test_up_registers_the_owner_once_with_a_join_token_of_their_own(tmp_path, capsys):
    cfg, home, record, world, docker = _owner_world(tmp_path, "all")
    assert hbp.ensure_owner(cfg, home, docker) == "registered"
    token_file = home / "owner.token"
    assert stat.S_IMODE(token_file.stat().st_mode) == 0o600
    token = token_file.read_text().strip()
    assert token == (record / "join" / "O01.token").read_text().strip()
    people = json.loads((record / "participants.json").read_text())["people"]
    assert people["Owner"]["role"] == "owner" and people["Owner"]["pseudonym"] == "O01"
    assert people["Owner"]["consent"] is None                   # the owner's role takes part without one
    out = capsys.readouterr().out
    assert "registered as the owner, Owner (O01)" in out and token not in out
    # One machine: the visitors file went straight to the world, which lets the owner in with
    # this token only.
    assert _admits(world, "Owner", token) and not _admits(world, "Owner", "") and not _admits(world, "Owner", "x" * 40)
    assert "Owner" in (home / "visitors.json").read_text() and token not in (home / "visitors.json").read_text()
    # Again (every ./hbp up): it only looks.
    since = len(docker.ran)
    assert hbp.ensure_owner(cfg, home, docker) == ""
    assert docker.asked(since) == ["show"] and token_file.read_text().strip() == token
    assert [k for k, e in json.loads((record / "participants.json").read_text())["people"].items()
            if e["role"] == "owner"] == ["Owner"]


def test_a_missing_owner_token_is_issued_anew_and_the_old_one_stops(tmp_path, capsys):
    cfg, home, record, world, docker = _owner_world(tmp_path, "all")
    hbp.ensure_owner(cfg, home, docker)
    token_file = home / "owner.token"
    old = token_file.read_text().strip()
    token_file.unlink()
    capsys.readouterr()
    since = len(docker.ran)
    assert hbp.ensure_owner(cfg, home, docker) == "reissued"
    assert "token" in docker.asked(since) and "add" not in docker.asked(since)
    new = token_file.read_text().strip()
    assert new != old and stat.S_IMODE(token_file.stat().st_mode) == 0o600
    assert "a new one is issued (participants token O01)" in capsys.readouterr().out
    assert _admits(world, "Owner", new) and not _admits(world, "Owner", old)
    # Renewed in the record since (./hbp participants token O01): the record's is copied, no
    # new one is issued.
    docker.run(hbp.record_command(cfg, home, [*hbp.participants_base(), "token", "O01"], interactive=False))
    since = len(docker.ran)
    assert hbp.ensure_owner(cfg, home, docker) == "copied"
    assert "token" not in docker.asked(since)
    assert token_file.read_text().strip() == (record / "join" / "O01.token").read_text().strip() != new
    # A token file the world does not know, and none in the record to copy: a new one.
    token_file.write_text("z" * 43 + "\n")
    (record / "join" / "O01.token").unlink()
    capsys.readouterr()
    assert hbp.ensure_owner(cfg, home, docker) == "reissued"
    assert "was not the one the world knows" in capsys.readouterr().out
    assert _admits(world, "Owner", token_file.read_text().strip())


def test_on_the_spark_alone_the_owner_is_told_to_copy_the_token_and_the_visitors_file(tmp_path, capsys):
    cfg, home, record, world, docker = _owner_world(tmp_path, "spark", owner={"avatar": "Kari"})
    assert hbp.ensure_owner(cfg, home, docker) == "registered"
    assert not world.exists()                                    # no world here: the file waits in ~/.config/hbp
    assert "Kari" in (home / "visitors.json").read_text()
    out = capsys.readouterr().out
    assert "registered as the owner, Kari (O01)" in out and "Copy it to the world PC" in out
    hbp.say_visit(cfg, home)
    said = capsys.readouterr().out
    assert "scp spark:.config/hbp/owner.token ~/.config/hbp/" in said and "./hbp visit worldpc --name Kari" in said
    # The life's own --owner is the name it listens for: that is the one registered.
    cfg["spark"]["life_args"] = "--accelerated-days 0 --owner Ingvild"
    assert hbp.owner_name(cfg) == "Ingvild"


def test_a_visitor_name_registered_to_someone_else_is_left_alone(tmp_path, capsys):
    cfg, home, record, world, docker = _owner_world(tmp_path, "all")
    docker.run(hbp.record_command(cfg, home, [*hbp.participants_base(), "add", "Owner", "--role", "researcher",
                                              "--consent-version", "2"], interactive=False))
    assert hbp.ensure_owner(cfg, home, docker) == ""
    assert not (home / "owner.token").exists()
    assert "as R01 (researcher), not as you" in capsys.readouterr().err


def test_up_registers_the_owner_after_provisioning_and_before_starting(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--world", "worldpc",
         "--anchors", "", "--no-build", "--cpu", "--owner-uid", "1000:1000")
    order = []
    monkeypatch.setattr(hbp, "provision", lambda *a, **k: order.append("provision"))
    monkeypatch.setattr(hbp, "ensure_owner", lambda *a, **k: order.append("owner"))
    _, ran = _run(tmp_path, monkeypatch, "up")
    assert order == ["provision", "owner"] and " up -d " in " ".join(ran[-1]) + " "


def _fake_godot(tmp_path, monkeypatch) -> Path:
    godot = tmp_path / "bin" / "godot"
    godot.parent.mkdir(parents=True, exist_ok=True)
    godot.write_text('#!/bin/sh\nfor a in "$@"; do printf "%s\\n" "$a"; done > "$0.args"\n')
    godot.chmod(0o755)
    monkeypatch.setenv("GODOT_BIN", str(godot))
    return godot


def _visit(tmp_path, monkeypatch, capsys, *argv) -> list:
    monkeypatch.setenv("HBP_HOME", str(tmp_path / "hbp"))
    assert hbp.main(["visit", *argv, "--dry-run"] if "--" not in argv else
                    ["visit", *argv[:argv.index("--")], "--dry-run", *argv[argv.index("--"):]]) == 0
    import shlex

    return shlex.split(capsys.readouterr().out.strip().splitlines()[-1])


def _token(path: Path, value: str = "") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text((value or "t" * 43) + "\n")
    path.chmod(0o600)
    return path


def test_the_visit_command_line_for_each_place_you_visit_from(tmp_path, monkeypatch, capsys):
    godot = _fake_godot(tmp_path, monkeypatch)
    home = tmp_path / "hbp"
    project = str(REPO / "world" / "realistic")
    # One machine: the world here, as the owner, with the owner's join token; voice both ways.
    hbp.save(_cfg("all"), home)
    mine = _token(home / "owner.token")
    words = _visit(tmp_path, monkeypatch, capsys)
    assert words == [str(godot), "--path", project, "--", "--visit", "127.0.0.1:8800", "--name", "Owner",
                     "--join-token-file", str(mine), "--mic", "--tts"]
    assert "--admin-token-file" not in words
    # The Spark's settings: its world PC. Another visitor name, no microphone, a headset.
    hbp.save(_cfg("spark", owner={"avatar": "Kari"}), home)
    words = _visit(tmp_path, monkeypatch, capsys, "--no-mic", "--vr")
    assert words[:4] == [str(godot), "--xr-mode", "on", "--path"]
    assert words[words.index("--") + 1:] == ["--visit", "worldpc:8800", "--name", "Kari", "--join-token-file",
                                              str(mine), "--tts", "--vr"]
    # The world PC: its own world.
    hbp.save(_cfg("world"), home)
    assert _visit(tmp_path, monkeypatch, capsys)[5] == "127.0.0.1:8800"
    # A PC with only the repository: the world and a researcher's handed-over files, a check
    # without a window, and the client's own options after --.
    (home / "hbp.json").unlink()
    theirs = _token(tmp_path / "handover" / "R01.token")
    _token(tmp_path / "handover" / "research.token", "r" * 43)
    words = _visit(tmp_path, monkeypatch, capsys, "192.168.1.20", "--name", "Anna", "--token", str(theirs),
                   "--research", "http://spark:8080", "--no-tts", "--headless", "--", "--quit-after", "30")
    assert words[:2] == [str(godot), "--headless"]
    assert words[words.index("--") + 1:] == [
        "--visit", "192.168.1.20:8800", "--name", "Anna", "--join-token-file", str(theirs), "--mic",
        "--research", "http://spark:8080", "--research-token-file", str(tmp_path / "handover" / "research.token"),
        "--quit-after", "30"]
    for given, address in (("worldpc:9000", "worldpc:9000"), ("fd00::5", "[fd00::5]:8800"),
                           ("[fd00::5]", "[fd00::5]:8800"), ("[fd00::5]:8801", "[fd00::5]:8801"),
                           ("ws://wsbox:8800/ws", "ws://wsbox:8800/ws")):
        assert hbp.visit_address(given) == address


def test_the_visit_says_where_the_token_is_when_it_is_missing(tmp_path, monkeypatch, capsys):
    _fake_godot(tmp_path, monkeypatch)
    home = tmp_path / "hbp"
    monkeypatch.setenv("HBP_HOME", str(home))
    with pytest.raises(SystemExit) as said:
        hbp.main(["visit", "worldpc"])
    text = str(said.value)
    assert f"No join token at {home / 'owner.token'}" in text
    assert f"scp spark:.config/hbp/owner.token {home / 'owner.token'}" in text and "run ./hbp up there first" in text
    with pytest.raises(SystemExit, match="Which world"):
        hbp.main(["visit"])
    hbp.save(_cfg("spark"), home)
    with pytest.raises(SystemExit, match=r"\./hbp up here registers you as the owner \(Owner\)"):
        hbp.main(["visit"])
    with pytest.raises(SystemExit, match="handover"):
        hbp.main(["visit", "--token", str(tmp_path / "nowhere.token")])
    # Never the world's admin token.
    _token(home / "world-admin-token", "a" * 43)
    _token(home / "owner.token", "a" * 43)
    with pytest.raises(SystemExit, match="the world's admin token"):
        hbp.main(["visit"])
    # A token others could read is made the owner's alone.
    _token(home / "owner.token").chmod(0o644)
    _visit(tmp_path, monkeypatch, capsys)
    assert stat.S_IMODE((home / "owner.token").stat().st_mode) == 0o600


def test_the_visit_runs_godot_here_without_docker(tmp_path, monkeypatch, capsys):
    godot = _fake_godot(tmp_path, monkeypatch)
    monkeypatch.setenv("HBP_HOME", str(tmp_path / "hbp"))
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))              # no docker on this PC
    token = _token(tmp_path / "hbp" / "owner.token")
    assert hbp.main(["visit", "worldpc", "--", "--say", "hello"]) == 0
    args = (tmp_path / "bin" / "godot.args").read_text().splitlines()
    assert args[args.index("--") + 1:] == ["--visit", "worldpc:8800", "--name", "Owner", "--join-token-file",
                                           str(token), "--mic", "--tts", "--say", "hello"]
    assert godot.exists()


def test_the_visit_fetches_godot_once_if_it_is_not_here(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GODOT_BIN", raising=False)
    fetched = tmp_path / "bin" / "Godot_v4.4.1-stable_linux.x86_64"
    script = tmp_path / "get_godot.py"
    script.write_text("import sys, pathlib\n"
                      f"exe = pathlib.Path({str(fetched)!r})\n"
                      f"log = pathlib.Path({str(tmp_path / 'calls')!r})\n"
                      "log.open('a').write(' '.join(sys.argv[1:]) + '\\n')\n"
                      "if sys.argv[1:] == ['--print']:\n"
                      "    print(exe if exe.exists() else 'not installed (run without --print)')\n"
                      "    sys.exit(0 if exe.exists() else 1)\n"
                      "exe.parent.mkdir(parents=True, exist_ok=True); exe.write_text('')\n")
    monkeypatch.setattr(hbp, "GET_GODOT", script)
    assert hbp.find_godot(fetch=False) == ""
    assert hbp.find_godot() == str(fetched)
    assert hbp.find_godot() == str(fetched)
    calls = (tmp_path / "calls").read_text().splitlines()
    assert calls == ["--print", "--print", f"--version {hbp.godot_version()}", "--print", "--print"]
    assert hbp.godot_version() == "4.4.1"                         # the world's image's (Dockerfile.world)
    with pytest.raises(SystemExit, match="No Godot at"):
        hbp.find_godot(str(tmp_path / "nowhere"))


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
    (("spark",), {"spark": {"gateway": "gpupc"}}),
    (("gpu", "gateway"), {"gateway": {"from": ["192.168.1.10"]}}),
    (("world", "gateway"), {"variant": "cpu", "gateway": {"from": ["192.168.1.10", "fd00::5"]}}),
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
    profiles = hbp.role_profiles(cfg) + ["tools", "live", "anchors", "provision-spark", "provision-world", "provision-gpu",
                                         "provision-gateway"]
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
    assert mounting(str(home)) == {"owner", "owner-live", "provision-spark", "provision-world", "provision-gpu",
                                   "provision-gateway"}
    # Ports go to IPv4 only (Docker's proxy, which hides a client's address, is not used for IPv6).
    for name in ("world", "asr", "anchors"):
        for port in services[name].get("ports") or []:
            assert port["host_ip"] == "0.0.0.0"
    # Logs are capped; SearXNG's Docker keeps none (an engine's error names the address it asked).
    for name, service in services.items():
        if service.get("logging", {}).get("driver") == "none":
            assert name == "searxng"
        elif service.get("logging"):
            assert service["logging"]["options"]["max-size"] and service["logging"]["options"]["max-file"]
    assert services["searxng"]["logging"]["driver"] == "none"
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


def test_fetch_downloads_models_but_nothing_for_the_house(tmp_path, monkeypatch, capsys):
    """By the owner's decision nothing is downloaded for the world: ./hbp fetch copies the
    owner's own folder (world/realistic/assets/) into the world's assets volume and
    registers it there; the models come from their makers as before."""
    _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--owner-name", "Kari", "--no-build", "--cpu",
         "--owner-uid", "1000")
    code, ran = _run(tmp_path, monkeypatch, "fetch")
    assert code == 0
    said = [" ".join(words) for words in ran]
    world = [line for line in said if "world/realistic/" in line]
    assert len(world) == 1, world
    own = hbp.REPO / "world" / "realistic" / "assets"
    assert f"-v {own}:/hbp-own-assets:ro fetch run python world/realistic/own_assets.py --from /hbp-own-assets " \
           f"--dir /srv/hbp/world-assets" in world[0]
    assert any("scripts/fetch_models.py --role spark" in line for line in said)
    assert any("scripts/fetch_models.py --role gpu-pc" in line for line in said)
    assert "./hbp compose restart world" in capsys.readouterr().out


# ------------------------------------------------------------------ its computer's gateway on another PC
def test_where_its_computers_gateway_runs_follows_the_roles():
    """docs/computer.md, "Where it runs": on one machine beside the life; on the gateway PC for a
    Spark that asks it through its web relay; nowhere until the owner says where."""
    relay = _cfg("spark", spark={"gateway": "gpupc"})
    remote = _cfg("gpu", "gateway", gateway={"from": ["192.168.1.10"]})
    assert [hbp.gateway_mode(c) for c in (_cfg("all"), _cfg("spark", "gateway"), relay, remote, _cfg("spark"),
                                          _cfg("gpu"), _cfg("world", "gateway"))] == \
        ["local", "local", "relay", "remote", "", "", "remote"]
    assert hbp.role_profiles(relay) == ["spark", "gate", "web-relay"]
    assert hbp.role_profiles(remote) == ["gateway", "gpu"]
    assert hbp.role_profiles(_cfg("spark")) == ["spark", "gate"]                  # the Spark no longer runs it
    assert hbp.role_profiles(_cfg("gateway", gateway={"from": ["192.168.1.10"]})) == ["gateway"]
    assert hbp.images_for(_cfg("gateway")) == ["hbp:gpu"]
    assert hbp.backup_volumes(_cfg("all")) == ["life-home", "record", "record-home", "web-state", "web-config",
                                               "world-home", "people-home", "host-home", "search-config"]
    assert hbp.backup_volumes(remote) == ["host-home", "web-state", "web-config", "search-config"]
    assert hbp.compose_files(remote)[-1].name == "compose.gateway.yaml"
    assert "compose.gateway.yaml" not in [f.name for f in hbp.compose_files(relay)]
    assert "gateway" in hbp.SERVICES_BY_PROFILE["gateway"] and "gateway" not in hbp.SERVICES_BY_PROFILE["spark"]
    assert [hbp.machine_name(c) for c in (relay, remote, _cfg("gateway"), _cfg("world"), _cfg("all"))] == \
        ["the Spark", "the GPU PC", "the gateway PC", "the world PC", "this machine"]


def test_the_life_reaches_the_gateway_pc_through_the_relay_and_the_door_alone():
    import re
    import tomllib

    cfg = _cfg("spark", spark={"gateway": "gpupc"})
    nets = cfg["nets"]
    life_gw, life_ip = hbp.net_hosts(nets["life"])
    _, page_ip = hbp.net_hosts(nets["page"])
    relay_gw, _ = hbp.net_hosts(nets["relay"])
    conf = hbp.door_conf(cfg)
    # One more upstream: the gateway PC's one port, from the web relay's network alone.
    assert f"listen {relay_gw}:47480; allow {nets['relay']}; deny all; proxy_pass gpupc:47480;" in conf
    assert f"listen {life_gw}:47480" not in conf                         # never from the life's network
    upstreams = set(re.findall(r"proxy_pass (?:http://)?([^;]+);", conf))
    assert upstreams == {f"{life_ip}:8080", f"{page_ip}:8090", f"{life_ip}:47475", f"{life_ip}:47476",
                         "worldpc:8800", "nas.lan:2222", "gpupc:47480"}  # the world PC, the anchors, the gateway PC
    assert hbp.gateway_target(_cfg("spark", spark={"gateway": "gpupc:5000"})) == "gpupc:5000"
    assert hbp.gateway_target(_cfg("spark", spark={"gateway": "fd00::5"})) == "[fd00::5]:47480"
    assert hbp.gateway_target(_cfg("spark", spark={"gateway": "[fd00::5]"})) == "[fd00::5]:47480"
    assert hbp.gateway_target(_cfg("spark", "gateway", spark={"gateway": "gpupc"})) == ""
    # The relay's settings: the names stripped here (the registry's among them), the gateway PC there.
    data = tomllib.loads(hbp.gateway_toml(cfg))
    sys.path.insert(0, str(REPO))
    from world.web_gateway import DEFAULTS

    assert set(data) <= set(DEFAULTS)
    assert data["remote"] == "web-gateway:47480" and data["remote_key"] == "/etc/hbp/gateway.key"
    assert data["life_user"] == ["10001"] and data["admin_user"] == ["1000"]
    assert "/run/hbp-web-names/names.txt" in data["names"] and "listen" not in data
    env = hbp.compose_env(cfg, Path("/x"))
    assert env["HBP_NET_RELAY"] == nets["relay"] and env["HBP_RELAY_GW"] == relay_gw and env["HBP_GATEWAY_FROM"] == ""


def test_the_gateway_pc_answers_the_spark_alone_and_keeps_no_query(tmp_path):
    import tomllib

    cfg = _cfg("gpu", "gateway", gateway={"from": ["192.168.1.10"]})
    home = tmp_path / "hbp"
    written = {p.name for p in hbp.render(cfg, home)}
    assert written == {"compose.env", "web-gateway.toml", "web-blocklist.txt"}   # nothing of the being's
    data = tomllib.loads((home / "web-gateway.toml").read_text())
    from world.web_gateway import DEFAULTS

    assert set(data) <= set(DEFAULTS)
    assert data["listen"] == "0.0.0.0:47480" and data["listen_from"] == ["192.168.1.10"]
    assert data["listen_key"] == "/etc/hbp/gateway.key" and data["audit_detail"] == "minimal"
    assert data["life_user"] == [] and data["admin_user"] == ["1000"]
    assert "/run/hbp-web-names/names.txt" not in data["names"]                 # the registry's names stay on the Spark
    assert "remote" not in data
    env = hbp.compose_env(cfg, home)
    assert env["HBP_GATEWAY_FROM"] == "192.168.1.10" and env["HBP_GATEWAY_PORT"] == 47480
    rules = fence.ruleset(fence.spark_from("192.168.1.10"), 47480)
    assert "ip saddr { 192.168.1.10 } tcp dport 47480 accept" in rules and "tcp dport 47480 counter drop" in rules
    assert "ip daddr { 192.168.1.10 } tcp sport 47480 ct state established accept" in rules
    assert rules.index("tcp sport 47480 ct state established accept") < rules.index("ip daddr { 0.0.0.0/8")
    with pytest.raises(ValueError):
        fence.spark_from("192.168.1.0/24")                                     # an address, never a range
    assert "47480" not in fence.ruleset()                                       # beside the life: no way in at all


def test_the_gateway_join_code_carries_the_key_and_the_sparks_address():
    key = bytes(range(32))
    code = hbp.encode_gateway_code("hbp-spark-1234abcd", key, ["192.168.1.10", "fd00::5"])
    assert code.startswith("hbpgw1.") and not code.startswith("brain1.")
    assert hbp.decode_gateway_code(code[:20] + " \n" + code[20:]) == ("hbp-spark-1234abcd", key,
                                                                      ["192.168.1.10", "fd00::5"])
    broken = code[:-3] + ("A" if code[-3] != "A" else "B") + code[-2:]
    with pytest.raises(SystemExit, match="does not read"):
        hbp.decode_gateway_code(broken)
    with pytest.raises(SystemExit, match="Not a gateway join code"):
        hbp.decode_gateway_code("brain1.AAAA")
    with pytest.raises(ValueError):
        hbp.encode_gateway_code("x", key, ["spark.lan"])                        # addresses, not names


def test_pairing_the_spark_and_the_gateway_pc(tmp_path, monkeypatch, capsys):
    spark, pc = tmp_path / "spark", tmp_path / "pc"
    common = ["--yes", "--no-build", "--cpu", "--owner-uid", "1000"]
    code, _ = _run(spark, monkeypatch, "setup", "spark", "--owner-name", "Kari", "--world", "worldpc", "--anchors", "",
                   "--gateway", "gpupc", *common)
    assert code == 0 and hbp.gateway_mode(hbp.load(spark / "hbp")) == "relay"
    assert "Pair them: ./hbp pair gateway" in capsys.readouterr().out
    _run(spark, monkeypatch, "pair", "gateway", "--address", "192.168.1.10")
    said = capsys.readouterr().out
    join = next(w for w in said.split() if w.startswith("hbpgw1."))
    key = spark / "hbp" / "gateway.key"
    assert stat.S_IMODE(key.stat().st_mode) == 0o600 and "It will answer this Spark (192.168.1.10) alone" in said
    _run(spark, monkeypatch, "pair", "gateway", "--address", "192.168.1.10")
    assert join in capsys.readouterr().out                                      # the key is kept
    # The gateway PC (the 32 GB GPU PC): the code is told apart from a device's by itself.
    with pytest.raises(SystemExit, match="give this machine the role too"):
        _run(pc, monkeypatch, "setup", "gpu", "--join", join, *common)
    code, _ = _run(pc, monkeypatch, "setup", "gpu", "gateway", "--join", join, *common)
    cfg = hbp.load(pc / "hbp")
    assert code == 0 and cfg["roles"] == ["gpu", "gateway"] and cfg["gateway"]["from"] == ["192.168.1.10"]
    assert cfg["gpu"]["features_join"] == ""                                    # not taken for the hosts' code
    assert (pc / "hbp" / "gateway.key").read_text() == key.read_text()
    assert "answers the Spark (192.168.1.10) on port 47480" in capsys.readouterr().out
    code, _ = _run(pc, monkeypatch, "setup", "gpu", "gateway", "--join", "brain1.DEVICE", "--gateway-join", join,
                   "--spark-address", "192.168.1.11", *common)
    cfg = hbp.load(pc / "hbp")
    assert cfg["gpu"]["features_join"] == "brain1.DEVICE" and cfg["gateway"]["from"] == ["192.168.1.11"]
    # With its card (brain/machines.py): the 32 GB PC runs the senses, the teacher and the
    # gateway, and leaves the speech recogniser to the 16 GB world PC.
    code, _ = _run(pc, monkeypatch, "setup", "gpu", "gateway", "--card", "32gb", "--join", "brain1.DEVICE",
                   "--gateway-join", join, "--spark-address", "192.168.1.11", *common)
    cfg = hbp.load(pc / "hbp")
    assert code == 0 and cfg["gpu"]["card"] == "32gb" and cfg["roles"] == ["gpu", "gateway"]
    assert hbp.role_profiles(cfg) == ["gateway", "features", "teacher"]
    assert "Qwen/Qwen3.5-27B" in hbp.compose_env(cfg, pc / "hbp")["HBP_TEACHER_ARGS"]
    # ./hbp up there: its folders and key first, then its containers, its one port open.
    _, ran = _run(pc, monkeypatch, "up")
    words = [" ".join(c) for c in ran]
    first = next(i for i, w in enumerate(words) if "run --rm --no-deps provision-gateway" in w)
    up = next(i for i, w in enumerate(words) if " up -d " in w + " ")
    assert first < up and "--profile gateway" in words[up] and "compose.gateway.yaml" in words[up]
    assert "--profile spark" not in words[up] and "provision-spark" not in " ".join(words)
    # ./hbp up on the Spark: the relay, not the gateway.
    _, ran = _run(spark, monkeypatch, "up")
    up = next(w for w in (" ".join(c) for c in ran) if " up -d " in w + " ")
    assert "--profile web-relay" in up and "--profile gateway" not in up
    # A new key on the Spark: another code.
    _run(spark, monkeypatch, "pair", "gateway", "--new", "--address", "192.168.1.10")
    assert join not in capsys.readouterr().out


def test_an_older_spark_keeps_its_gateway_until_the_owner_moves_it(tmp_path, monkeypatch, capsys):
    home = tmp_path / "hbp"
    cfg = _cfg("spark")
    cfg["version"] = 2
    del cfg["nets"]["relay"]
    hbp.save(cfg, home)
    again = hbp.load(home)
    assert again["roles"] == ["spark", "gateway"] and hbp.gateway_mode(again) == "local"
    # The web relay's network, added beside the others, overlapping none.
    assert hbp.ensure_nets(again, hbp.Docker(dry=True)) and not hbp.ensure_nets(again, hbp.Docker(dry=True))
    assert {k: v for k, v in again["nets"].items() if k != "relay"} == {k: v for k, v in cfg["nets"].items()}
    chosen = [ipaddress.ip_network(n) for n in again["nets"].values()]
    assert not any(a.overlaps(b) for i, a in enumerate(chosen) for b in chosen[i + 1:])
    hbp.save(again, home)
    common = ["--yes", "--no-build", "--cpu", "--owner-uid", "1000"]
    _run(tmp_path, monkeypatch, "setup", "spark", "--gateway", "gpupc", *common)
    moved = hbp.load(home)
    assert moved["roles"] == ["spark"] and hbp.gateway_mode(moved) == "relay"
    assert "moves to gpupc" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="not both"):
        _run(tmp_path, monkeypatch, "setup", "spark", "gateway", "--gateway", "gpupc", *common)
    _run(tmp_path, monkeypatch, "setup", "spark", "gateway", *common)                 # back on the Spark
    back = hbp.load(home)
    assert hbp.gateway_mode(back) == "local" and back["spark"]["gateway"] == ""
    _, _ = _run(tmp_path, monkeypatch, "pair", "gateway")
    assert "nothing to pair" in capsys.readouterr().out


class _Checked:
    """What ./hbp check sees of the containers, given: inspect and exec answered from tables."""

    def __init__(self, monkeypatch, inspected, said):
        self.ran = []
        monkeypatch.setattr(hbp, "inspect", lambda docker, cfg, home, service: inspected.get(service))
        monkeypatch.setattr(hbp, "exec_in", lambda cfg, home, docker, service, command: self.exec(service, command,
                                                                                                  said))

    def exec(self, service, command, said):
        self.ran.append((service, command))
        for (who, word), answer in said.items():
            if who == service and any(word in str(part) for part in command):
                text = answer() if callable(answer) else answer
                return subprocess.CompletedProcess(command, 0 if "FAIL" not in text else 1, text, "")
        return subprocess.CompletedProcess(command, 1, "", "no answer")


def _running(**extra):
    return {"State": {"Running": True}, "HostConfig": {}, "Config": {}, "NetworkSettings": {"Networks": {}}, **extra}


def _rows(report):
    return {name: (state, detail) for name, state, detail in report.rows}


def test_check_on_the_spark_shows_the_gateway_pc_reachable_and_authenticated(tmp_path, monkeypatch):
    cfg = _cfg("spark", spark={"gateway": "gpupc"})
    home = tmp_path / "hbp"
    hbp.render(cfg, home)
    docker = hbp.Docker(dry=True)
    relay = _running(Config={"User": "10003:10003"}, NetworkSettings={"Networks": {"hbp_relay": {}}},
                     Mounts=[{"Destination": "/run/hbp-web", "Name": "hbp_web-sock", "RW": True}])
    monkeypatch.setattr(docker, "output", lambda command, check=True: json.dumps([{"Internal": True}]))
    verdict = {"remote": "web-gateway:47480", "reachable": True, "authenticated": True, "wrong_key_refused": True,
               "status": {"safe_search": "strict", "blocklist": 45}}
    _Checked(monkeypatch, {"web-relay": relay, "life": _running()},
             {("web-relay", "world.web_remote"): json.dumps(verdict),
              ("life", "create_connection"): "refused 10.231.6.1\nrefused gpupc\n"})
    report = hbp.Report()
    hbp.check_relay(cfg, home, docker, report)
    assert _rows(report)["gateway PC"][0] == "FAIL"                           # not paired yet
    hbp.write_gateway_key(home, "hbp-spark-1", bytes(32))
    report = hbp.Report()
    hbp.check_relay(cfg, home, docker, report)
    rows = _rows(report)
    assert rows["web relay"][0] == "ok" and rows["gateway PC: reachable"][0] == "ok"
    assert rows["gateway PC: authenticated"] == ("ok", "TLS 1.3 with the pre-shared key; a wrong key is refused; "
                                                       "safe search strict, 45 blocklist entries there")
    assert rows["life: the gateway PC"][0] == "ok"
    # A gateway PC that let a wrong key in, or the life with a way of its own there: red.
    verdict["wrong_key_refused"] = False
    _Checked(monkeypatch, {"web-relay": relay, "life": _running()},
             {("web-relay", "world.web_remote"): json.dumps(verdict),
              ("life", "create_connection"): "reached 10.231.6.1\nrefused gpupc\n"})
    report = hbp.Report()
    hbp.check_relay(cfg, home, docker, report)
    rows = _rows(report)
    assert rows["gateway PC: authenticated"][0] == "FAIL" and rows["life: the gateway PC"][0] == "FAIL"


def test_check_on_the_gateway_pc_shows_its_wall_searxng_and_that_it_refuses_the_house(tmp_path, monkeypatch):
    cfg = _cfg("gpu", "gateway", gateway={"from": ["192.168.1.10"]})
    home = tmp_path / "hbp"
    hbp.render(cfg, home)
    drops = [3]
    rules = lambda: ("table inet hbp_fence {\n chain input {\n  ip saddr 192.168.1.10 tcp dport 47480 accept\n"   # noqa: E731
                     f"  tcp dport 47480 counter packets {drops[0]} bytes 180 drop\n }}\n}}\n")
    inspected = {"gateway": _running(HostConfig={"NetworkMode": "container:abc"}),
                 "searxng": _running(HostConfig={"NetworkMode": "container:abc", "LogConfig": {"Type": "none"}}),
                 "web-net": _running(HostConfig={"PortBindings": {"47480/tcp": [{"HostIp": "0.0.0.0",
                                                                                 "HostPort": "47480"}]}})}
    said = {("gateway", "fence.py"): "", ("gateway", "_UnixHTTP"): "/healthz 200",
            ("gateway", "g.open"): json.dumps({"http://192.168.1.1/": "private",
                                                                           "http://192.168.1.10:8080/": "private"}),
            ("gateway", "create_connection"): "reached", ("web-net", "nft"): rules}
    _Checked(monkeypatch, inspected, said)
    monkeypatch.setattr(hbp, "source_address", lambda host, port=47480: "192.168.1.20")

    def dropped(host, port, wait=4.0):
        drops[0] += 1                                       # its firewall counts the try and drops it
        return "no answer"

    monkeypatch.setattr(hbp, "probe_port", dropped)
    report = hbp.Report()
    hbp.check_gateway(cfg, home, hbp.Docker(dry=True), report)
    rows = _rows(report)
    for name in ("gateway's network", "searxng's network", "gateway's wall", "searxng", "gateway: the house",
                 "gateway: the internet", "searxng's log", "gateway: its port", "gateway: who it answers",
                 "gateway: what it keeps"):
        assert rows[name][0] == "ok", (name, rows[name])
    assert "the Spark (192.168.1.10) alone" in rows["gateway: who it answers"][1]
    assert "dropped by its firewall" in rows["gateway: who it answers"][1]
    # Its firewall letting in someone else, or a connection from here waited on: red.
    monkeypatch.setattr(hbp, "probe_port", lambda host, port, wait=4.0: "waited")
    report = hbp.Report()
    hbp.check_gateway(cfg, home, hbp.Docker(dry=True), report)
    assert _rows(report)["gateway: who it answers"][0] == "FAIL"


def test_check_says_when_a_machine_can_still_reach_the_internet(tmp_path, monkeypatch):
    home = tmp_path / "hbp"
    docker = hbp.Docker(dry=True)
    _Checked(monkeypatch, {}, {})
    for cfg, name in ((_cfg("spark", spark={"gateway": "gpupc"}), "the Spark"), (_cfg("world"), "the world PC")):
        report = hbp.Report()
        hbp.check_offline(cfg, home, docker, report, reached=lambda: ["1.1.1.1:443"])
        state, detail = _rows(report)[f"{name}: the internet"]
        assert state == "note" and detail.startswith(f"{name} can still reach the internet (1.1.1.1:443): you can "
                                                     "close it now")
        assert "./hbp offline" in detail
        report = hbp.Report()
        hbp.check_offline(cfg, home, docker, report, reached=lambda: [])
        assert _rows(report)[f"{name}: the internet"][0] == "ok"
    report = hbp.Report()
    hbp.check_offline(_cfg("gpu", "gateway"), home, docker, report, reached=lambda: ["9.9.9.9:443"])
    assert "its computer's gateway keeps its own way out" in _rows(report)["the GPU PC: the internet"][1]
    assert report.show() == 0                                                  # a note is not a fault


def test_check_runs_with_the_gateway_rows_on_each_machine(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hbp, "internet_reached", lambda: ["1.1.1.1:443"])
    common = ["--yes", "--no-build", "--cpu", "--owner-uid", "1000"]
    _run(tmp_path, monkeypatch, "setup", "spark", "--owner-name", "Kari", "--world", "worldpc", "--anchors", "",
         "--gateway", "gpupc", *common)
    capsys.readouterr()
    _run(tmp_path, monkeypatch, "check", "--no-system-check")
    out = capsys.readouterr().out
    assert "[FAIL] web relay: not running" in out
    assert "[note] the Spark: the internet: the Spark can still reach the internet (1.1.1.1:443): you can close it now" in out


def test_offline_closes_everything_but_the_house_and_the_gateways_own_way_out(tmp_path, monkeypatch, capsys):
    spark = hbp.offline_rules(_cfg("spark", spark={"gateway": "gpupc"}))
    for chain in ("chain output", "chain forward"):
        assert chain in spark
    assert spark.count("counter reject with icmpx admin-prohibited") == 2
    assert "192.168.0.0/16" in spark and "fc00::/7" in spark and "saddr" not in spark and "dport 53" not in spark
    cfg = _cfg("gpu", "gateway", gateway={"from": ["192.168.1.10"]})
    pc = hbp.offline_rules(cfg, dns=["192.168.1.1", "1.1.1.1"], ntp=True)
    assert f"ip saddr {cfg['nets']['web']} accept" in pc                     # the gateway's namespace keeps its way
    assert "ip daddr { 1.1.1.1 } meta l4proto { udp, tcp } th dport 53 accept" in pc
    assert "192.168.1.1 }" not in pc.split("dport 53")[0].rsplit("\n", 1)[-1]  # the router is home already
    assert "udp dport 123 accept" in pc
    if shutil.which("nft") and shutil.which("unshare") and os.geteuid() == 0:
        for rules in (spark, pc, fence.ruleset(fence.spark_from("192.168.1.10,fd00::5"), 47480)):
            path = tmp_path / "rules.nft"
            path.write_text(rules)
            done = subprocess.run(["unshare", "-n", "nft", "-c", "-f", str(path)], capture_output=True, text=True)
            assert done.returncode == 0, done.stderr
    assert hbp.upstream_dns([str(tmp_path / "none")]) == []
    (tmp_path / "resolv.conf").write_text("nameserver 127.0.0.53\nnameserver 9.9.9.9 # public\nsearch lan\n")
    assert hbp.upstream_dns([str(tmp_path / "resolv.conf")]) == ["9.9.9.9"]
    # ./hbp offline: the help, then --apply (as root, through sudo where ./hbp is not).
    common = ["--yes", "--no-build", "--cpu", "--owner-uid", "1000"]
    _run(tmp_path, monkeypatch, "setup", "world", "--asr", "", *common)
    capsys.readouterr()
    code, _ = _run(tmp_path, monkeypatch, "offline")
    out = capsys.readouterr().out
    assert code == 0 and "How to cut the world PC off the internet" in out and "./hbp offline --apply" in out
    assert "router" in out and (tmp_path / "hbp" / "offline.nft").exists()
    code, ran = _run(tmp_path, monkeypatch, "offline", "--apply")
    script = ran[-1][-1]
    assert code == 0 and "nft -f /etc/hbp/offline.nft" in script and "/etc/hbp/offline.nft" in script
    code, ran = _run(tmp_path, monkeypatch, "offline", "--undo")
    assert "delete table inet hbp_offline" in ran[-1][-1]
