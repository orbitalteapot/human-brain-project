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
import re
import shutil
import stat
import subprocess
import sys
import tarfile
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


def test_a_new_life_is_born_with_the_introspection_settings_chosen_and_the_owners_set_wins():
    """hbp composes what a new life is born with (``BORN_WITH``, condition C of
    studies/introspection-settings/plan.toml) before the owner's --life-args, as run_life.py's
    --born-with: the owner's --set comes after it, so it wins."""
    import shlex

    import live_in_world

    sys.path.insert(0, str(REPO / "scripts"))
    import measure_awareness_at_scale as pilots

    chosen = pilots.CONDITIONS[pilots.BORN_WITH]["life"].split()
    assert list(hbp.BORN_WITH) == [chosen[i + 1] for i in range(0, len(chosen), 2)]
    args = hbp.life_env(_cfg("spark", spark={"life_args": "--set introspection_rate=0.2"}))["LIFE_ARGS"]
    assert args.index("--born-with") < args.index("--set introspection_rate=0.2")
    parsed, _ = live_in_world.build_parser().parse_known_args(
        ["--world", "ws://world:8800", "--checkpoint", "x.pt"] + shlex.split(args))
    assert parsed.born_with == list(hbp.BORN_WITH) and parsed.set[-1] == "introspection_rate=0.2"


def test_the_door_lets_in_the_home_network_but_never_dockers_ranges(tmp_path):
    cfg = _cfg("spark")
    conf = hbp.door_conf(cfg, ["172.18.0.0/16"])
    life_gw, life_ip = hbp.net_hosts(cfg["nets"]["life"])
    _, page_ip = hbp.net_hosts(cfg["nets"]["page"])
    record_gw, _ = hbp.net_hosts(cfg["nets"]["record"])
    # Every server's rules deny Docker's ranges before they allow the home ranges.
    block = conf.split("listen 0.0.0.0:8080 ssl;")[1].split("location")[0]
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


def test_a_world_drawn_on_the_cpu_rests_while_no_being_watches():
    """docs/local-test-report.md, issue 25: the realistic world drawn in software used five cores for an empty
    house; --rest-render was passed only for a world on a card the brain takes by night. Now for a world on the
    CPU too: the CPU images, --render cpu, or the plan putting it on this machine's CPU (then it draws there)."""
    cpu = _cfg("all", variant="cpu")
    assert "--rest-render" in hbp.world_args(cpu)
    gpu = _cfg("all")
    assert "--rest-render" not in hbp.world_args(gpu)                 # on a card of its own: as before
    assert hbp.compose_env(gpu, Path("/h"))["HBP_RENDER"] == "gpu"
    gpu["world"]["render"] = "cpu"
    assert "--rest-render" in hbp.world_args(gpu)
    planned = _cfg("all")
    planned["placement"] = {"brain": {"machine": "this", "mode": "resident", "card": "0"},
                            "roles": {"world": {"machine": "this", "card": "cpu"}}}
    assert "--rest-render" in hbp.world_args(planned)
    assert hbp.compose_env(planned, Path("/h"))["HBP_RENDER"] == "cpu"
    reference = _cfg("all", variant="cpu", world={"kind": "reference"})
    assert "--rest-render" not in hbp.world_args(reference)          # the reference world draws nothing


def test_on_one_machine_the_door_relays_no_world_and_the_life_finds_it_on_its_network():
    cfg = _cfg("all")
    cfg["spark"]["anchors"] = ""
    conf = hbp.door_conf(cfg)
    # No relay for the life to its world; the one upstream on the world's port is its share and call
    # pages' (over TLS on 8801), at the world's own address on the life's network.
    assert re.findall(r"[^ ]*:8800;", conf) == [f"http://{hbp.world_life_ip(cfg)}:8800;"] and ":47422;" not in conf
    env = hbp.compose_env(cfg, Path("/home/kari/.config/hbp"))
    assert env["HBP_WORLD_ALIAS"] == "world-relay"         # "world" is the world container itself
    assert "--asr http://asr:8300/v1" in env["HBP_WORLD_ARGS"]
    assert [f.name for f in hbp.compose_files(cfg)][-2:] == ["compose.all.yaml", "compose.selfchange.yaml"]
    # The gate container comes with the gate's sandbox (it runs the gate's contained work where the
    # life's own sandbox does not hold).
    # Its computer's gateway stays beside the life on one machine (its socket, no port, no relay); the
    # household acting on their own (the person-runner) is on where the world runs beside the life.
    assert hbp.role_profiles(cfg) == ["spark", "gate", "gateway", "world", "people", "gpu"]
    assert hbp.gateway_mode(cfg) == "local" and "compose.gateway.yaml" not in [f.name for f in hbp.compose_files(cfg)]
    assert ":47480" not in conf
    cfg["spark"]["self_change_sandbox"] = False
    cfg["world"]["people"] = False                                     # the owner's --no-people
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


def test_the_doors_upstreams_keep_their_port_for_an_ipv6_address():
    # nginx reads an upstream's last colon as its port: an IPv6 address goes in brackets,
    # and one given without a port gets the default (the world's 8800, the anchors' 2222).
    for given, world in (("fd00::5", "[fd00::5]:8800"), ("[fd00::5]", "[fd00::5]:8800"),
                         ("[fd00::5]:9000", "[fd00::5]:9000"), ("ws://[fd00::5]:8800/ws", "[fd00::5]:8800"),
                         ("worldpc", "worldpc:8800"), ("192.168.1.20:9000", "192.168.1.20:9000")):
        assert hbp.world_target(_cfg("spark", spark={"world": given})) == world, given
    for given, anchors in (("hbp-anchor@fd00::7", "[fd00::7]:2222"), ("[fd00::7]", "[fd00::7]:2222"),
                           ("hbp-anchor@[fd00::7]:2200", "[fd00::7]:2200"), ("nas.lan", "nas.lan:2222")):
        assert hbp.anchors_target(_cfg("spark", spark={"anchors": given})) == anchors, given
    conf = hbp.door_conf(_cfg("spark", spark={"world": "fd00::5", "anchors": "fd00::7"}))
    assert "proxy_pass [fd00::5]:8800;" in conf and "proxy_pass [fd00::7]:2222;" in conf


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


def test_provisioning_runs_each_roles_service_and_nothing_else(tmp_path):
    import inspect

    # What it runs is fixed: one provision-ROLE service per role, the Spark's last, with no
    # options of a caller's added (there is no caller that adds any).
    assert list(inspect.signature(hbp.provision).parameters) == ["cfg", "home", "docker"]
    docker = hbp.Docker(dry=True)
    hbp.provision(_cfg("all", "anchors"), tmp_path, docker)
    tails = [command[command.index("run"):] for command in docker.ran]
    assert tails == [["run", "--rm", "--no-deps", f"provision-{role}"]
                     for role in ("world", "gpu", "gateway", "spark")]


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


def test_the_lifes_code_is_written_only_as_the_self_change_gates_account(tmp_path, monkeypatch):
    """The life's clone of the code is the self-change gate's account's to write (docs/self-change.md):
    ./hbp update merges your commit into it as that account, with the life and the gate's process
    stopped; ./hbp changes asks the gate's own process (approve, undo), never the life."""
    _run(tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--world", "worldpc",
         "--anchors", "", "--no-build", "--cpu", "--owner-uid", "1000:1000")
    monkeypatch.setattr(hbp, "build", lambda *a, **k: None)
    monkeypatch.setattr(hbp, "ensure_apparmor", lambda *a, **k: None)
    monkeypatch.setattr(hbp, "ensure_cdi", lambda *a, **k: None)
    code, ran = _run(tmp_path, monkeypatch, "update")
    assert code == 0
    words = [" ".join(c) for c in ran]
    stop = next(i for i, w in enumerate(words) if w.endswith(" stop life selfchange"))
    merge = next(i for i, w in enumerate(words) if " pull --no-rebase --no-edit /opt/hbp/code main" in w)
    assert stop < merge
    assert f" selfchange run git -C {hbp.LIFE_REPO} -c user.name=Owner" in words[merge]
    assert not any(" life as-life git" in w or " exec -T -w" in w for w in words)          # never as the life
    _, ran = _run(tmp_path, monkeypatch, "changes", "undo", "abc123")
    assert ran[-1][ran[-1].index("selfchange"):] == ["selfchange", "run", "python", "-I",
                                                     "/opt/hbp/code/brain/guard/gatekeeper.py", "undo", "abc123"]
    # The gate's own mode is the owner's: the life's --self-change, propose in a robot body.
    cfg = _cfg("spark")
    assert hbp.self_change_mode(cfg) == "auto"
    cfg["spark"]["life_args"] = "--self-change propose"
    assert hbp.self_change_mode(cfg) == "propose"
    assert hbp.self_change_mode(_cfg("spark", spark={"lives_in": "robot"})) == "propose"


def test_provisioning_makes_the_lifes_code_the_gates_and_its_home_roots(tmp_path, monkeypatch):
    """deploy/container/provision.py: the life's home is root's (0751: the life cannot rename its clone,
    the gate's account may pass through); its clone of the code is made as the self-change gate's
    account with umask 022 (the life reads it, only the gate writes it); the folders it writes in it,
    and .config, .brain and .cache in its home, are the life's own (0700); a link is never followed."""
    provision = _load("hbp_provision_life", CONTAINER / "provision.py")
    code = tmp_path / "code"
    subprocess.run(["git", "init", "-q", str(code)], check=True)
    (code / "README.md").write_text("the owner's code\n")
    subprocess.run(["git", "-C", str(code), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(code), "-c", "user.name=O", "-c", "user.email=o@x", "commit", "-qm", "s"], check=True)
    home = tmp_path / "life"
    monkeypatch.setattr(provision, "CODE", code)
    monkeypatch.setattr(provision, "LIFE_HOME", home)
    monkeypatch.setattr(provision, "LIFE_REPO", home / "human-brain-project")
    owners, users = {}, []

    def root_dir(path, uid, gid, mode):                   # as provision's, without changing owners here
        assert not path.is_symlink()
        path.mkdir(parents=True, exist_ok=True)
        owners[str(path.relative_to(tmp_path))] = (uid, gid, oct(mode))

    def as_user(uid, gid, argv, data=None, groups=(), umask="077"):
        users.append((uid, umask, argv[0], argv[1] if len(argv) > 1 else ""))
        return subprocess.run(["sh", "-c", f'umask {umask}; exec "$@"', "sh", *argv], check=True, capture_output=True)

    monkeypatch.setattr(provision, "root_dir", root_dir)
    monkeypatch.setattr(provision, "as_user", as_user)
    provision.life_home()
    life, gate = provision.LIFE, provision.SELFCHANGE
    assert owners["life"] == (0, life, "0o751")
    assert owners["life/human-brain-project"] == (gate, gate, "0o755")
    for own in (".config", ".brain", ".cache", "day-frames", "logs"):
        assert owners[f"life/{own}"] == (life, life, "0o700")
    for part in ("checkpoints", "workspace", "corpora", "research", "experiments"):
        assert owners[f"life/human-brain-project/{part}"] == (life, life, "0o700")
    assert (gate, "022", "git", "clone") in users and not [u for u in users if u[2] == "git" and u[0] != gate]
    assert (home / "human-brain-project" / "README.md").read_text() == "the owner's code\n"
    # Again (every ./hbp up): the clone is kept as it is, never made again.
    users.clear()
    provision.life_home()
    assert not [u for u in users if u[2] == "git"]
    # A link where a folder of the life's goes is refused, not followed (the real root_dir).
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "elsewhere")
    monkeypatch.undo()
    with pytest.raises(SystemExit, match="is a link, not a folder"):
        provision.root_dir(tmp_path / "link", os.getuid(), os.getgid(), 0o700)


def test_withdraw_refuses_while_the_life_runs(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--world", "w", "--no-build",
         "--cpu", "--owner-uid", "1000")
    monkeypatch.setattr(hbp, "running", lambda *a: True)
    code, _ = _run(tmp_path, monkeypatch, "participants", "withdraw", "R01")
    assert code == 1


# ------------------------------------------------------------------ a fresh owner's first day (docs/rehearsal.md)
def _asking(monkeypatch, answers=None):
    """Every question setup asks, answered as a person would (Enter: the default)."""
    asked = []

    def ask(question, default="", yes=False, required=False):
        asked.append(question)
        for start, answer in (answers or {}).items():
            if question.startswith(start):
                return answer
        return default

    monkeypatch.setattr(hbp, "ask", ask)
    return asked


def test_setup_again_asks_nothing_it_has_asked_before(tmp_path, monkeypatch):
    asked = _asking(monkeypatch, {"Your name": "Kari Nordmann"})
    _run(tmp_path, monkeypatch, "setup", "all", "--no-build", "--cpu", "--owner-uid", "1000")
    assert [q.split(":")[0].split(" (")[0] for q in asked] == [
        "Your name, as you will tell it to the life", "The anchors' other machine",
        "This machine's name or address on the home network"]
    assert "NAS" in asked[1] and "Enter for none yet" in asked[1]        # what it is, for a newcomer
    # Setup again (to change the life's options, as docs/operations.md says): nothing is asked,
    # an anchors' machine left for later included.
    asked.clear()
    _run(tmp_path, monkeypatch, "setup", "all", "--no-build", "--life-args", "--accelerated-days 1")
    assert asked == []
    cfg = hbp.load(tmp_path / "hbp")
    assert cfg["spark"]["anchors"] == "" and cfg["spark"]["life_args"] == "--accelerated-days 1"
    # The option gives it later, and takes it away again.
    _run(tmp_path, monkeypatch, "setup", "all", "--no-build", "--anchors", "nas.lan")
    assert hbp.load(tmp_path / "hbp")["spark"]["anchors"] == "nas.lan" and asked == []
    _run(tmp_path, monkeypatch, "setup", "all", "--no-build", "--anchors", "")
    assert hbp.load(tmp_path / "hbp")["spark"]["anchors"] == "" and asked == []
    # A Spark of its own: the gateway PC left for later is not asked again either.
    asked.clear()
    _run(tmp_path / "s", monkeypatch, "setup", "spark", "--no-build", "--cpu", "--owner-uid", "1000",
         "--world", "worldpc")
    assert any(q.startswith("The PC that runs its computer's gateway") for q in asked)
    asked.clear()
    _run(tmp_path / "s", monkeypatch, "setup", "spark", "--no-build", "--life-args=--fast")
    assert asked == []
    # A world PC set up again is not asked for the GPU PC's ASR host either.
    asked.clear()
    _run(tmp_path / "w", monkeypatch, "setup", "world", "--no-build", "--cpu", "--owner-uid", "1000")
    assert len(asked) == 1 and "ASR" in asked[0]
    _run(tmp_path / "w", monkeypatch, "setup", "world", "--no-build", "--people")
    assert len(asked) == 1


def test_setup_again_builds_nothing_when_the_images_are_there(tmp_path, monkeypatch, capsys):
    built, ran = [], []

    class Quiet(hbp.Docker):                      # a Docker that runs nothing, and is not a dry run
        def run(self, command, check=True, input=None, capture=False, cwd=None):
            ran.append(list(command))
            return subprocess.CompletedProcess(command, 0, "", "")

        def output(self, command, check=True):
            return ""

    monkeypatch.setenv("HBP_HOME", str(tmp_path / "hbp"))
    monkeypatch.setattr(hbp, "Docker", Quiet)
    monkeypatch.setattr(hbp, "build", lambda *a, **k: built.append(k))
    monkeypatch.setattr(hbp, "missing_images", lambda cfg, docker: ["hbp:cpu"])
    assert hbp.main(["setup", "all", "--yes", "--owner-name", "Kari", "--cpu", "--owner-uid", "1000"]) == 0
    assert len(built) == 1
    monkeypatch.setattr(hbp, "missing_images", lambda cfg, docker: [])
    assert hbp.main(["setup", "all", "--life-args", "--accelerated-days 1"]) == 0
    assert len(built) == 1 and "not built again" in capsys.readouterr().out
    assert any("provision-spark" in c for c in ran)          # provisioned all the same
    assert hbp.main(["setup", "all", "--torch-index", "pypi"]) == 0      # what goes into them: built
    assert len(built) == 2


def test_enrol_says_what_comes_next_whether_the_life_ran_or_not(tmp_path, monkeypatch, capsys):
    _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--owner-name", "Kari", "--no-build", "--cpu",
         "--owner-uid", "1000")
    voice = tmp_path / "me.wav"
    voice.write_bytes(b"RIFF")
    capsys.readouterr()
    _, ran = _run(tmp_path, monkeypatch, "enrol", "--voice", str(voice))          # before its first up
    assert "Then: ./hbp up (it knows you from its first moment)" in capsys.readouterr().out
    assert not any(" stop " in " ".join(c) + " " for c in ran)
    assert any("scripts/enrol_owner.py" in c and "--avatar" in c for c in ran)
    # The door first: the GPU PC's feature host reaches the enrolment's speaker model only through it.
    door = next(i for i, c in enumerate(ran) if c[-4:] == ["up", "-d", "--no-deps", "door"])
    assert door < next(i for i, c in enumerate(ran) if "scripts/enrol_owner.py" in c)
    monkeypatch.setattr(hbp, "running", lambda *a: True)
    _, ran = _run(tmp_path, monkeypatch, "enrol", "--voice", str(voice))
    out = capsys.readouterr().out
    assert "Stopping the life" in out and "Start it again: ./hbp up" in out
    assert any(c[-2:] == ["stop", "life"] for c in ran)


def test_enrol_takes_a_photo_of_the_face_into_the_lifes_place(tmp_path, monkeypatch, capsys):
    """./hbp enrol --face PHOTO: the photo goes in beside the voice (read-only, in the life's own
    container), and its views are made by the life's own preset's vision encoder."""
    _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--owner-name", "Kari", "--no-build", "--cpu",
         "--owner-uid", "1000", "--preset", "spark-max")
    face = tmp_path / "me.JPG"
    face.write_bytes(b"\xff\xd8")
    with pytest.raises(SystemExit, match="--face PHOTO"):
        _run(tmp_path, monkeypatch, "enrol")
    with pytest.raises(SystemExit, match="no photo"):
        _run(tmp_path, monkeypatch, "enrol", "--face", str(tmp_path / "missing.jpg"))
    _, ran = _run(tmp_path, monkeypatch, "enrol", "--face", str(face), "--face-box", "0.2,0.1,0.8,0.9")
    enrol = next(c for c in ran if "scripts/enrol_owner.py" in c)
    assert enrol[enrol.index("--face") + 1] == "/in/face-0.jpg" and "--voice" not in enrol
    assert enrol[enrol.index("--preset") + 1] == "spark-max"
    assert enrol[enrol.index("--face-box") + 1] == "0.2,0.1,0.8,0.9"
    assert any(word.endswith(":/in:ro") for word in enrol)


def test_in_the_containers_the_registry_says_the_owners_next_command_not_a_path(tmp_path, monkeypatch, capsys):
    """participants add, token and withdraw run in the record's container, where the join
    token's path and the visitors file are inside a volume: they say ./hbp's commands."""
    sys.path.insert(0, str(REPO))
    from brain.research.participants import main as participants

    common = ["--root", str(tmp_path / "research"), "--visitors-file", str(tmp_path / "visitors.json")]
    monkeypatch.setenv("HBP_CONTAINER", "1")
    assert participants(common + ["add", "Anna", "--role", "researcher", "--consent-version", "2"]) == 0
    out = capsys.readouterr().out
    assert "`./hbp participants handover R01 DIR`" in out and "copy that to the world PC" not in out
    assert participants(common + ["token", "R01"]) == 0
    out = capsys.readouterr().out
    assert "`./hbp participants handover R01 DIR`" in out and "join/R01.token" not in out
    assert participants(common + ["visitors"]) == 0
    assert "Copy it to the world PC" not in capsys.readouterr().out             # ./hbp says where it went
    monkeypatch.delenv("HBP_CONTAINER")
    assert participants(common + ["add", "Bo", "--role", "researcher", "--consent-version", "2"]) == 0
    assert "copy that to the world PC" in capsys.readouterr().out          # the accounts' way, as before


def test_handover_says_how_the_researcher_visits(tmp_path, capsys):
    cfg, home, record, world, docker = _owner_world(tmp_path, "spark")
    docker.run(hbp.record_command(cfg, home, [*hbp.participants_base(), "add", "Anna Berg", "--role", "researcher",
                                              "--consent-version", "2"], interactive=False))
    (record / ".token").write_text("r" * 48 + "\n")             # the research token (provisioning's)
    capsys.readouterr()
    assert hbp.handover(cfg, home, docker, ["R01", str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "./hbp visit worldpc --name 'Anna Berg' --token DIR/R01.token --research https://spark:8080" in out
    assert (tmp_path / "out" / "R01.token").read_text().strip() == (record / "join" / "R01.token").read_text().strip()
    cfg["roles"] = ["all"]                                    # the world is here: they visit this machine
    hbp.handover(cfg, home, docker, ["R01", str(tmp_path / "out")])
    assert "./hbp visit spark --name 'Anna Berg'" in capsys.readouterr().out


def test_setup_says_what_comes_next_the_first_time_and_after(tmp_path, monkeypatch, capsys):
    _asking(monkeypatch, {"Your name": "Kari"})
    _run(tmp_path, monkeypatch, "setup", "all", "--no-build", "--cpu", "--owner-uid", "1000")
    out = capsys.readouterr().out
    assert "./hbp fetch" in out and "./hbp enrol --voice me.wav" in out and out.index("enrol") < out.index("./hbp up")
    _run(tmp_path, monkeypatch, "setup", "all", "--no-build", "--life-args", "--accelerated-days 1")
    out = capsys.readouterr().out
    assert "Next: ./hbp up" in out and "./hbp fetch" not in out
    # A world PC has no one to enrol.
    _run(tmp_path / "w", monkeypatch, "setup", "world", "--no-build", "--cpu", "--owner-uid", "1000", "--asr", "")
    assert "enrol" not in capsys.readouterr().out


def test_after_up_the_anchors_key_comes_with_what_to_do_with_it(tmp_path, capsys):
    home = tmp_path / "hbp"
    home.mkdir()
    (home / "anchor-key.pub").write_text("ssh-ed25519 AAAAkey hbp-record@spark anchors\n")
    (home / "world-being-token").write_text("b" * 48)
    cfg = _cfg("all", spark={"anchors": ""})
    hbp.say_after_up(cfg, home)
    out = capsys.readouterr().out
    assert "No anchors' machine yet" in out and "./hbp setup anchors --key 'ssh-ed25519 AAAAkey" in out
    assert "./hbp setup all --anchors HOST" in out
    cfg["spark"]["anchors"] = "nas.lan"
    hbp.say_after_up(cfg, home)
    assert "No anchors' machine yet" not in capsys.readouterr().out


def test_a_second_backup_the_same_day_goes_beside_the_first_and_is_the_owners(tmp_path, monkeypatch, capsys):
    _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--owner-name", "Kari", "--no-build", "--cpu",
         "--owner-uid", "1000:1000")
    _, ran = _run(tmp_path, monkeypatch, "backup", str(tmp_path / "backups"))
    _run(tmp_path, monkeypatch, "backup", str(tmp_path / "backups"))
    made = sorted(p.name for p in (tmp_path / "backups").iterdir())
    assert len(made) == 2 and made[0] == f"hbp-{dt.date.today().isoformat()}" and made[1].startswith(made[0] + "-")
    assert all(stat.S_IMODE((tmp_path / "backups" / m).stat().st_mode) == 0o700 for m in made)
    tars = [c for c in ran if c[:3] == ["docker", "run", "--rm"] and "/backup" in " ".join(c)]
    assert tars and all("chown 1000:1000 /backup/" in c[-1] and "chmod 0600" in c[-1] for c in tars)
    with tarfile.open(tmp_path / "backups" / made[0] / "settings.tar") as tar:
        assert "hbp/hbp.json" in tar.getnames()


def test_restore_on_a_new_machine_brings_the_settings_back_first(tmp_path, monkeypatch, capsys):
    home = tmp_path / "hbp"
    _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--owner-name", "Kari", "--no-build", "--cpu",
         "--owner-uid", "1000:1000")
    (home / "owner.token").write_text("o" * 43 + "\n")
    os.chmod(home / "owner.token", 0o600)
    _run(tmp_path, monkeypatch, "backup", str(tmp_path / "backups"))
    backup = next((tmp_path / "backups").iterdir())
    (backup / "record.tar").write_bytes(b"")                     # the volumes' archives (a dry run writes none)
    shutil.rmtree(home)                                          # the disk was lost: no settings here
    capsys.readouterr()
    _, ran = _run(tmp_path, monkeypatch, "restore", str(backup))
    out = capsys.readouterr().out
    assert "Your settings and tokens are back" in out and hbp.load(home)["owner"]["name"] == "Kari"
    assert (home / "owner.token").read_text() == "o" * 43 + "\n"
    assert stat.S_IMODE((home / "owner.token").stat().st_mode) == 0o600
    assert stat.S_IMODE(home.stat().st_mode) == 0o700
    assert "re-baseline" not in out and "Then ./hbp up." in out    # no anchors' machine: nothing to re-baseline
    assert any("record.tar" in " ".join(c) for c in ran)
    # Settings here are kept as they are; a folder that is no backup is said plainly.
    hbp.save(hbp.merge(hbp.load(home), {"owner": {"name": "Kari N."}}), home)
    _run(tmp_path, monkeypatch, "restore", str(backup))
    assert hbp.load(home)["owner"]["name"] == "Kari N."
    with pytest.raises(SystemExit, match="No backup at"):
        _run(tmp_path, monkeypatch, "restore", str(tmp_path / "nothing"))


def test_a_withdrawal_writes_the_visitors_file_again_as_the_records_account(tmp_path, monkeypatch, capsys):
    _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--owner-name", "Kari", "--no-build", "--cpu",
         "--owner-uid", "1000")
    capsys.readouterr()
    _, ran = _run(tmp_path, monkeypatch, "participants", "withdraw", "R01", "--yes")
    words = [" ".join(c) for c in ran]
    at = next(i for i, w in enumerate(words) if " withdraw R01 " in w + " ")
    assert " owner run python -m brain.research.participants" in words[at]          # the owner's container
    after = [w for w in words[at + 1:] if "record-tool run" in w]
    assert after and after[0].endswith(" visitors")                                # then the record's account
    out = capsys.readouterr().out
    assert "./hbp visitors" not in out and "Then: ./hbp up" in out
    # The registry's own words, in the owner's container where the record is read-only.
    sys.path.insert(0, str(REPO))
    import errno as errno_
    from brain.research import participants as P

    common = ["--root", str(tmp_path / "research"), "--visitors-file", str(tmp_path / "visitors.json")]
    assert P.main(common + ["add", "Anna", "--role", "researcher", "--consent-version", "2"]) == 0
    capsys.readouterr()

    real = P.write_visitors_file

    def read_only(*a, **k):                  # the record pass writes it (in the writer); main's own write fails
        if sys._getframe(1).f_code.co_name == "main":
            raise OSError(errno_.EROFS, "Read-only file system", "/srv/hbp/research/visitors.json.tmp")
        return real(*a, **k)

    monkeypatch.setattr(P, "write_visitors_file", read_only)
    monkeypatch.setenv("HBP_CONTAINER", "1")
    monkeypatch.chdir(tmp_path)                                    # the life's stores' defaults: here
    monkeypatch.delenv("HBP_EXPERIMENTS", raising=False)
    P.main(common + ["withdraw", "R01", "--yes"])
    out = capsys.readouterr().out
    assert "./hbp writes it again without them" in out and "Errno 30" not in out


class TakenVolumes(hbp.Docker):
    """Every volume exists and holds something: a running deployment."""

    def __init__(self):
        super().__init__(dry=False)

    def run(self, command, check=True, input=None, capture=False, cwd=None):
        self.ran.append(list(command))
        return subprocess.CompletedProcess(command, 0, "", "")

    def output(self, command, check=True):
        self.ran.append(list(command))
        if "du -sb /v" in command[-1]:
            return "4096\n500000000000\n"            # its bytes, and the free bytes of its disk
        return "checkpoints\n" if "ls -A /v | head -1" in command else ""


def test_restore_refuses_a_living_deployment_before_it_stops_anything(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--owner-name", "Kari", "--no-build", "--cpu",
         "--owner-uid", "1000:1000")
    backup = tmp_path / "hbp-2026-12-25"
    backup.mkdir()
    for volume in ("life-home", "record"):
        (backup / f"{volume}.tar").write_bytes(b"")
    docker = TakenVolumes()
    monkeypatch.setattr(hbp, "Docker", lambda dry=False, verbose=False: docker)
    monkeypatch.setattr(hbp, "missing_images", lambda cfg, d: [])
    with pytest.raises(SystemExit, match="nothing stopped: hbp_life-home, hbp_record hold a life already"):
        hbp.main(["restore", str(backup)])
    assert not any(c[-1:] == ["stop"] for c in docker.ran)
    docker.ran.clear()
    assert hbp.main(["restore", str(backup), "--force"]) == 0
    words = [" ".join(c) for c in docker.ran]
    stop = next(i for i, w in enumerate(words) if w.endswith(" stop"))
    created = [i for i, w in enumerate(words) if w.startswith("docker volume create --label com.docker.compose")]
    assert created and stop < created[0]
    assert "--label com.docker.compose.project=hbp --label com.docker.compose.volume=life-home hbp_life-home" \
        in words[created[0]]
    aside = [i for i, w in enumerate(words) if "--label org.hbp.replaced=" in w]
    assert aside and stop < aside[0] < created[0], "what it replaces copied aside first, never lost"


class FailingBuild(hbp.Docker):
    """A docker whose builds fail, as a build that could not fetch torch does (``fail``: the
    image whose build fails; every build by default)."""

    def __init__(self, fail=""):
        super().__init__(dry=True)
        self.fail = fail

    def run(self, command, check=True, input=None, capture=False, cwd=None):
        self.ran.append(list(command))
        code = 1 if command[:2] == ["docker", "build"] and self.fail in command[-1] else 0
        if check and code:
            raise AssertionError("build() must look at the code itself")
        return subprocess.CompletedProcess(command, code, "", "")


def test_the_worlds_image_is_built_on_the_code_free_stage(monkeypatch):
    """A new commit changes only the code: the world's X, VirtualGL and Godot are on the hbp
    image's deps stage (hbp-deps:VARIANT), so ./hbp update does not fetch them again."""
    monkeypatch.setattr(hbp, "bundle", lambda repo, dest, dirty=False: "c0ffee")
    docker = hbp.Docker(dry=True)
    hbp.build(_cfg("all", variant="cpu"), docker, ["spark", "world", "gpu"])
    builds = [c for c in docker.ran if c[:2] == ["docker", "build"]]
    tags = [c[c.index("-t") + 1] for c in builds]
    assert tags == ["hbp:cpu-next", "hbp-deps:cpu-next", "hbp-world:cpu-next"]
    assert builds[1][builds[1].index("--target") + 1] == "deps"
    assert "HBP_DEPS_IMAGE=hbp-deps:cpu-next" in builds[2] and "HBP_IMAGE=hbp:cpu-next" in builds[2]
    # Only when all are built does each take its name.
    assert [c[2:] for c in docker.ran if c[:2] == ["docker", "tag"]] == [
        ["hbp:cpu-next", "hbp:cpu"], ["hbp-deps:cpu-next", "hbp-deps:cpu"], ["hbp-world:cpu-next", "hbp-world:cpu"]]
    docker = hbp.Docker(dry=True)
    hbp.build(_cfg("spark", variant="gpu"), docker, ["spark"])          # no world here: no deps image
    assert [c[c.index("-t") + 1] for c in docker.ran if c[:2] == ["docker", "build"]] == ["hbp:gpu-next"]
    world = (REPO / "deploy" / "container" / "Dockerfile.world").read_text()
    stages = [line.split()[1] for line in world.splitlines() if line.startswith("FROM ")]
    assert stages == ["${HBP_IMAGE}", "${HBP_DEPS_IMAGE}", "system"]
    assert world.index("apt-get") < world.index("FROM system") and "COPY --from=code /opt/hbp/code " in world
    assert "AS deps" in (REPO / "deploy" / "container" / "Dockerfile").read_text()


class LabelDocker(hbp.Docker):
    def __init__(self, label):
        super().__init__(dry=False)
        self.label = label

    def output(self, command, check=True):
        return self.label + "\n" if command[:3] == ["docker", "image", "inspect"] else ""


def test_images_older_than_the_checkout_are_said_with_the_command_that_takes_it_in():
    head = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    cfg = _cfg("all", variant="cpu")
    assert hbp.images_behind(cfg, LabelDocker(head)) == ""
    said = hbp.images_behind(cfg, LabelDocker("0123456789abcdef" * 2 + "01234567"))
    assert "0123456789ab" in said and head[:12] in said and "./hbp update" in said
    for quiet in ("", "<no value>", f"{'a' * 40} (working tree)"):          # older images, --dirty builds
        assert hbp.images_behind(cfg, LabelDocker(quiet)) == ""
    assert hbp.images_behind(_cfg("anchors"), LabelDocker("x" * 40)) == ""   # no hbp image there
    assert 'LABEL org.hbp.source="${HBP_SOURCE}"' in (REPO / "deploy" / "container" / "Dockerfile").read_text()


def test_a_build_that_fails_says_what_to_do(monkeypatch):
    monkeypatch.setattr(hbp, "bundle", lambda repo, dest, dirty=False: "c0ffee")
    cfg = _cfg("all", variant="cpu")
    with pytest.raises(SystemExit) as stopped:
        hbp.build(cfg, FailingBuild(), ["spark"])
    said = str(stopped.value)
    assert "hbp:cpu did not build" in said and "asks nothing it has" in said
    assert "--torch-index pypi" in said and "--ca-file" in said and "20 GB" in said
    # With torch already from PyPI (a GPU image, or --torch-index pypi), that hint is left out.
    for changes in ({"variant": "gpu"}, {"variant": "cpu", "torch_index": "pypi"}):
        with pytest.raises(SystemExit) as stopped:
            hbp.build(_cfg("all", **changes), FailingBuild(), ["spark"])
        assert "--torch-index pypi" not in str(stopped.value) and "--ca-file" in str(stopped.value)
    with pytest.raises(SystemExit, match="hbp-anchors:local did not build"):
        hbp.build(cfg, FailingBuild(), ["anchors"])
    # The world's image stops (Debian's mirror out of reach): nothing takes its name, the
    # ones built before it are let go, and what runs stays as it was.
    docker = FailingBuild(fail="hbp-world")
    with pytest.raises(SystemExit, match="hbp-world:cpu did not build"):
        hbp.build(cfg, docker, ["spark", "world"])
    assert not [c for c in docker.ran if c[:2] == ["docker", "tag"]]
    assert [c[-1] for c in docker.ran if c[:3] == ["docker", "image", "rm"]] == ["hbp:cpu-next", "hbp-deps:cpu-next"]


def test_root_as_the_owner_is_refused_before_a_build_not_after(tmp_path, monkeypatch):
    monkeypatch.setattr(hbp, "owner_ids", lambda: (0, 0))
    monkeypatch.setattr(hbp, "build", lambda *a, **k: pytest.fail("built for an owner provisioning refuses"))
    with pytest.raises(SystemExit, match="runs as root here.*--owner-uid"):
        _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--owner-name", "Kari", "--cpu")
    # Only the settings (--no-build): said, and up refuses before provisioning anything.
    code, _ = _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--owner-name", "Kari", "--cpu", "--no-build")
    assert code == 0
    with pytest.raises(SystemExit, match="usermod -aG docker"):
        _run(tmp_path, monkeypatch, "up")
    # Under sudo the owner is the one who ran it; --owner-uid names the account.
    code, ran = _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--no-build", "--owner-uid", "1000:1000")
    assert code == 0 and hbp.load(tmp_path / "hbp")["owner"]["uid"] == 1000


def test_a_checkout_git_will_not_read_is_said_plainly(tmp_path):
    with pytest.raises(SystemExit, match="git clone it"):
        hbp.git_out(tmp_path, "rev-parse", "HEAD")
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "git").write_text("#!/bin/sh\necho \"fatal: detected dubious ownership in repository at '$2'\" >&2\nexit 128\n")
    (fake / "git").chmod(0o755)
    old = os.environ["PATH"]
    os.environ["PATH"] = f"{fake}:{old}"
    try:
        with pytest.raises(SystemExit, match="not through sudo or as root"):
            hbp.bundle(repo, tmp_path / "code.bundle")
    finally:
        os.environ["PATH"] = old


def _git(repo, *words, check=True):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=T", "-c", "user.email=t@localhost", *words],
                          capture_output=True, text=True, check=check)


def _image_code(bundle: Path, where: Path) -> Path:
    """/opt/hbp/code as deploy/container/Dockerfile makes it from a bundle: branch main at its commit."""
    subprocess.run(["git", "init", "-q", "-b", "main", str(where)], check=True)
    commit = _git(where, "bundle", "unbundle", str(bundle)).stdout.split()[0]
    _git(where, "checkout", "-q", "-B", "main", commit)
    return where


def test_dirty_builds_follow_each_other_so_the_lifes_clone_takes_each_without_a_conflict(tmp_path):
    """docs/local-test-report.md, issue 23: every --dirty build was a new commit on the same base, so the second
    that changed the same lines conflicted with the first in the life's clone. Each now follows from the last."""
    owner = tmp_path / "owner"
    subprocess.run(["git", "init", "-q", "-b", "master", str(owner)], check=True)
    (owner / "brain.py").write_text("one\n")
    _git(owner, "add", "-A")
    _git(owner, "commit", "-q", "-m", "first")
    head = _git(owner, "rev-parse", "HEAD").stdout.strip()
    (owner / "brain.py").write_text("two\n")
    (tmp_path / "b1").mkdir()
    hbp.bundle(owner, tmp_path / "b1" / "code.bundle", dirty=True)
    first = _image_code(tmp_path / "b1" / "code.bundle", tmp_path / "image1")
    life = tmp_path / "life"
    subprocess.run(["git", "clone", "-q", str(first), str(life)], check=True)
    (owner / "brain.py").write_text("three\n")
    (tmp_path / "b2").mkdir()
    hbp.bundle(owner, tmp_path / "b2" / "code.bundle", dirty=True)
    second = _image_code(tmp_path / "b2" / "code.bundle", tmp_path / "image2")
    pulled = _git(life, "pull", "--no-rebase", "--no-edit", str(second), "main", check=False)
    assert pulled.returncode == 0, pulled.stdout + pulled.stderr
    assert (life / "brain.py").read_text() == "three\n"
    # The owner's checkout is as it was: their commit, their edits, their branches.
    assert _git(owner, "rev-parse", "HEAD").stdout.strip() == head
    assert (owner / "brain.py").read_text() == "three\n" and _git(owner, "status", "--porcelain").stdout.strip()
    assert _git(owner, "branch", "--format=%(refname)").stdout.split() == ["refs/heads/master"]
    # A clean build after a commit holding the change follows from that commit alone.
    _git(owner, "commit", "-q", "-am", "three")
    (tmp_path / "b3").mkdir()
    assert hbp.bundle(owner, tmp_path / "b3" / "code.bundle", dirty=True) == _git(owner, "rev-parse",
                                                                                   "HEAD").stdout.strip()


def test_a_merge_that_fails_names_its_real_cause():
    """The update's message names what stands in the way: the life's own change (by its id), your own earlier
    --dirty build (which ./hbp update then overrides with your working tree), or no conflict at all."""
    sep, field = "\x1e", "\x1f"
    selfchange = f"{sep}abc123def4567{field}Self-change: tidy a loop{field}why\n\nSelf-Change-Id: sc-0042\n"
    dirty = f"{sep}0011223344556677{field}" + hbp.DIRTY_SUBJECT.format(head="89abcdef0123") + f"{field}\n"
    said = hbp.merge_words(["brain/agency/talk.py"], selfchange + dirty)
    assert said["self_changes"] == ["sc-0042"] and said["dirty"] == ["001122334455"]
    assert "the life's own change to brain/agency/talk.py (sc-0042)" in said["words"] and "undo" in said["words"]
    only_mine = hbp.merge_words(["brain/agency/talk.py"], dirty)
    assert not only_mine["self_changes"] and only_mine["dirty"]
    assert "earlier ./hbp update --dirty of yours" in only_mine["words"] and "self-change" not in only_mine["words"]
    none = hbp.merge_words([], "", "fatal: couldn't find remote ref main")
    assert "not for a conflicting change" in none["words"] and "couldn't find remote ref main" in none["words"]
    assert "undo" not in none["words"]


class StatusDocker(hbp.Docker):
    """A running stack where the life starts again and again (a model not fetched), the ASR
    host is unhealthy and the rest is well."""

    def __init__(self):
        super().__init__(dry=False)

    def run(self, command, check=True, input=None, capture=False, cwd=None):
        command = list(command)
        self.ran.append(command)
        if command[:2] == ["docker", "logs"]:
            said = {"c-tool": ("", "usage: ...\n"), "c-life": ("[clock] battery: next at 05:30\n",
                               "Preset spark-donor: ...\n--language-init donor:Qwen/Qwen3.5-2B-Base: not in the "
                               "local Hugging Face cache; fetch it once with `./hbp fetch` on the host\n"),
                    "c-asr": ("", "x" * 400 + "\n")}[command[-1]]
            return subprocess.CompletedProcess(command, 0, said[0], said[1])
        return subprocess.CompletedProcess(command, 0, "", "")

    def output(self, command, check=True):
        command = list(command)
        self.ran.append(command)
        if "ps" in command and "-q" in command:
            return "c-life\nc-asr\nc-writer\n"
        if command[:2] == ["docker", "inspect"]:
            def one(cid, service, restarts=0, health=None, status="running", code=0, policy="unless-stopped"):
                return {"Id": cid, "Config": {"Labels": {"com.docker.compose.service": service}},
                        "RestartCount": restarts, "HostConfig": {"RestartPolicy": {"Name": policy}},
                        "State": {"Status": status, "ExitCode": code, "Restarting": False,
                                  "Running": status == "running",
                                  **({"Health": {"Status": health}} if health else {})}}
            return json.dumps([one("c-life", "life", 5, "healthy"), one("c-asr", "asr", 0, "unhealthy"),
                               one("c-writer", "writer", 0, "healthy"),
                               one("c-page", "page", 0, "unhealthy", "exited", 143),       # stopped by hand
                               one("c-tool", "owner", 0, None, "exited", 2, "no")])
        return ""


def test_status_names_what_keeps_failing_with_its_last_words(tmp_path):
    cfg = _cfg("all", variant="cpu")
    stopped = []
    lines = hbp.troubles(cfg, tmp_path, StatusDocker(), stopped)
    text = "\n".join(lines)
    assert stopped == ["page"] and "page" not in text                 # stopped on purpose: not a trouble
    assert "owner: stopped (exit 2)" in text                         # a one-shot that failed is
    assert "life: started again 5 times; it said last:" in text and "`./hbp fetch` on the host" in text
    assert "[clock]" not in text                                   # its schedule's lines are not its trouble
    assert "asr: unhealthy" in text and "x" * 237 + "..." in text   # a long line is cut
    assert "writer" not in text


class GrowingDocker(hbp.Docker):
    """A life running, its schedule as given (None: no schedule file yet)."""

    def __init__(self, schedule):
        super().__init__(dry=False)
        self.schedule = schedule

    def output(self, command, check=True):
        return "c-life\n" if "ps" in command else ""

    def run(self, command, check=True, input=None, capture=False, cwd=None):
        assert f"cd {hbp.LIFE_REPO} &&" in command[-1]           # exec starts in the image's folder
        if self.schedule is None:
            return subprocess.CompletedProcess(command, 1, "", "cat: no such file")
        return subprocess.CompletedProcess(command, 0, json.dumps(self.schedule), "")


def test_check_knows_the_life_is_growing_up_and_its_page_is_not_there_yet(tmp_path):
    cfg = _cfg("all", variant="cpu")
    growing = {"stage": "accelerated", "accelerated_days": 2, "days_done": 0, "steps_today": 4, "day_steps": 10}
    assert hbp.life_growing(cfg, tmp_path, GrowingDocker(growing)) == \
        "growing up: accelerated day 1 of 2 (4/10 steps)"
    assert hbp.life_growing(cfg, tmp_path, GrowingDocker(None)) == "starting: no schedule yet"
    real = {"stage": "realtime", "accelerated_days": 2, "days_done": 2}
    assert hbp.life_growing(cfg, tmp_path, GrowingDocker(real)) == ""


def test_the_checks_verdict_is_said_once_and_in_order(capsys):
    report = hbp.Report()
    report.add("door", True, "nginx")
    report.add("life's page", None, "not yet: it is growing up")
    assert report.show("From the host: ") == 0
    out = capsys.readouterr().out
    assert out.rstrip().endswith("From the host: all green.") and "[skip] life's page" in out
    report.add("writer", False, "not running")
    assert report.show() == 1 and capsys.readouterr().out.rstrip().endswith("1 red.")


def test_the_lifes_health_is_not_healthy_before_it_has_begun(tmp_path, monkeypatch):
    health = _load("hbp_health", CONTAINER / "health.py")
    monkeypatch.setattr(health.urllib.request, "build_opener",
                        lambda *a: SimpleNamespace(open=lambda *a, **k: (_ for _ in ()).throw(OSError("refused"))))
    repo = tmp_path / "life"
    monkeypatch.setattr(health, "Path", lambda p: repo if p == "/srv/hbp/life/human-brain-project" else Path(p))
    assert health.life() is False                                  # no schedule yet: not "healthy"
    (repo / "checkpoints").mkdir(parents=True)
    (repo / "checkpoints" / "life.pt.life.json").write_text(json.dumps(
        {"stage": "accelerated", "accelerated_days": 2, "days_done": 1}))
    assert health.life() is True                                   # growing up: its page is not there yet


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
    assert words[words.index("--") + 1:] == [                    # headless: no microphone, no voices
        "--visit", "192.168.1.20:8800", "--name", "Anna", "--join-token-file", str(theirs),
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


def _fake_get_godot(tmp_path) -> Path:
    """A stand-in get_godot.py: ``--print`` (with ``--version V``: that version's) says which
    of tmp_path/bin's Godot_v<version> files is there, as the real one does (the newest
    without a version); ``--version V`` alone fetches V's. Each call is logged."""
    script = tmp_path / "get_godot.py"
    script.write_text("import sys, pathlib\n"
                      "print('Run the world:  godot --path world/realistic -- --server')\n"
                      f"bin = pathlib.Path({str(tmp_path / 'bin')!r})\n"
                      f"log = pathlib.Path({str(tmp_path / 'calls')!r})\n"
                      "log.open('a').write(' '.join(sys.argv[1:]) + '\\n')\n"
                      "argv = sys.argv[1:]\n"
                      "version = argv[argv.index('--version') + 1] if '--version' in argv else None\n"
                      "def exe(v): return bin / f'Godot_v{v}-stable_linux.x86_64'\n"
                      "if '--print' in argv:\n"
                      "    have = sorted(bin.glob('Godot_v*'), key=lambda p: [int(x) for x in p.name[7:].split('-')[0].split('.')])"
                      " if bin.exists() else []\n"
                      "    found = (exe(version) if exe(version).exists() else None) if version else (have[-1] if have else None)\n"
                      "    print(found or 'not installed (run without --print)')\n"
                      "    sys.exit(0 if found else 1)\n"
                      "bin.mkdir(parents=True, exist_ok=True); exe(version).write_text('')\n")
    return script


def test_the_visit_fetches_godot_once_if_it_is_not_here(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GODOT_BIN", raising=False)
    fetched = tmp_path / "bin" / f"Godot_v{hbp.godot_version()}-stable_linux.x86_64"
    monkeypatch.setattr(hbp, "GET_GODOT", _fake_get_godot(tmp_path))
    assert hbp.find_godot(fetch=False) == ""
    assert hbp.find_godot() == str(fetched)
    out = capsys.readouterr().out
    assert "Fetching Godot" in out and "Run the world" not in out        # the world's command is not the visit's
    assert hbp.find_godot() == str(fetched)
    calls = (tmp_path / "calls").read_text().splitlines()
    pinned = f"--version {hbp.godot_version()}"
    assert calls == [f"--print {pinned}", f"--print {pinned}", pinned, f"--print {pinned}", f"--print {pinned}"]
    assert hbp.godot_version() == "4.4.1"                         # the world's image's (Dockerfile.world)
    with pytest.raises(SystemExit, match="No Godot at"):
        hbp.find_godot(str(tmp_path / "nowhere"))


def test_the_visit_fetches_the_godot_the_world_runs_when_an_older_one_is_here(tmp_path, monkeypatch):
    """The world's image moved on to another Godot (Dockerfile.world's GODOT_VERSION): the
    visit fetches that one, and does not go on with the older one fetched before (any
    Godot there was taken, so a new pin was never fetched)."""
    monkeypatch.delenv("GODOT_BIN", raising=False)
    older = tmp_path / "bin" / "Godot_v4.3-stable_linux.x86_64"
    older.parent.mkdir(parents=True)
    older.write_text("")
    monkeypatch.setattr(hbp, "GET_GODOT", _fake_get_godot(tmp_path))
    pinned = tmp_path / "bin" / f"Godot_v{hbp.godot_version()}-stable_linux.x86_64"
    assert hbp.find_godot(fetch=False) == ""
    assert hbp.find_godot() == str(pinned) and pinned.exists()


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
    # The life is its own device coordinator (brain/remote.py): nothing else listens on 47475 in its
    # network namespace, where the life would lose the port, and its teacher with it.
    assert "coordinator" not in services
    assert not [n for n, s in services.items() if s.get("network_mode") == "service:life" and n != "owner-live"]
    # Each container its own tokens: only the life mounts the life's home; only the writer,
    # the record's jobs and its tools the record; only the owner's tools the owner's folder.
    mounting = lambda volume: {n for n, s in services.items()                       # noqa: E731
                               for m in s.get("volumes") or [] if m.get("source") == volume}
    # The life's home with its clone of the code: the self-change gate's own process mounts it too (it
    # alone may write the clone, as its own account); the life's code is not the life's to write. The page
    # shown while it grows up reads its log, read-only, as the life's own account.
    assert mounting("life-home") == {"life", "selfchange", "fetch", "provision-spark", "progress"}
    progress = services["progress"]
    assert progress["user"] == "10001:10001" and [m.get("read_only") for m in progress["volumes"]] == [True]
    assert services["selfchange"]["user"] == "10008:10008" and services["selfchange"]["network_mode"] == "none"
    assert mounting("selfchange-state") == {"selfchange", "provision-spark"}
    assert mounting("record") == {"writer", "page", "web-names", "record-jobs", "owner", "owner-live", "record-tool",
                                  "record-net", "provision-spark"}
    assert mounting("record-home") == {"record-jobs", "record-tool", "record-net", "provision-spark"}
    assert mounting(str(home)) == {"owner", "provision-spark", "provision-world", "provision-gpu",
                                   "provision-gateway"}
    assert mounting(str(home / "live")) == {"owner-live"}         # in the life's network: its tokens alone
    # Ports go to IPv4 only (Docker's proxy, which hides a client's address, is not used for IPv6); the
    # speech recogniser's to the loopback address where its one user is the world beside it.
    for name in ("world", "asr", "anchors"):
        for port in services[name].get("ports") or []:
            assert port["host_ip"] == ("127.0.0.1" if name == "asr" and hbp.asr_local_only(cfg) else "0.0.0.0")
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
    # The books its nights replay come with the models (consolidation stops without ordinary
    # text, brain/agency/sleep.py), as the life's account into its own clone; --corpora adds
    # the speech, --no-corpora fetches neither.
    books = [line for line in said if "scripts/fetch_corpora.py" in line and "--books" not in line]
    assert books == [line for line in books if f"--user {hbp.LIFE_UID}:{hbp.LIFE_UID}" in line] and len(books) == 1
    assert books[0].endswith(f"--root {hbp.LIFE_REPO}/corpora --text")
    for flag, wanted in (("--corpora", ["--all"]), ("--no-corpora", [])):
        _, ran = _run(tmp_path, monkeypatch, "fetch", flag)
        assert [line.rsplit(" ", 1)[-1:] for line in (" ".join(w) for w in ran)
                if "scripts/fetch_corpora.py" in line and "--books" not in line] == ([wanted] if wanted else [])
        # And then, whatever was fetched, whether its nights have books (said in words).
        assert sum("--books" in " ".join(w) for w in ran) == 1


def test_fetch_and_check_say_plainly_when_its_nights_have_no_books(tmp_path, monkeypatch, capsys):
    """The two-machine rehearsal: Gutenberg did not answer ("Failed: text"), and nothing said
    that without books (the --text corpus) its nights cannot consolidate. ./hbp fetch and
    ./hbp check on the Spark now look in the life's corpora (fetch_corpora.py --books, as the
    life, with the image's code) and say what it means and how to fix it."""
    fetch_corpora = _load("fetch_corpora_books", REPO / "scripts" / "fetch_corpora.py")
    corpora = tmp_path / "corpora"
    (corpora / "text" / "learned").mkdir(parents=True)
    (corpora / "text" / "learned" / "journal.txt").write_text("What it was told.\n")
    assert fetch_corpora.books(corpora) == {"root": str(corpora / "text"), "files": 0, "bytes": 0}
    assert fetch_corpora.main(["--root", str(corpora), "--books"]) == 3
    said = capsys.readouterr().out
    assert "NO BOOKS" in said and "cannot consolidate" in said and "--text" in said
    (corpora / "text" / "book.txt").write_text("the quick brown fox. " * 100)
    assert fetch_corpora.main(["--root", str(corpora), "--books", "--json"]) == 0
    found = json.loads(capsys.readouterr().out)
    assert found["files"] == 1 and found["bytes"] == 2100

    _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--owner-name", "Kari", "--no-build", "--cpu",
         "--owner-uid", "1000")
    dry, answers, asked = hbp.Docker.run, {"files": 0, "bytes": 0}, []

    def run(self, command, check=True, **kwargs):              # the books, as the life's corpora hold them
        command = list(command)
        if "--books" not in command:
            return dry(self, command, check=check, **kwargs)
        asked.append(command)
        return subprocess.CompletedProcess(command, 0, json.dumps({"root": "x", **answers}), "")

    monkeypatch.setattr(hbp.Docker, "run", run)
    capsys.readouterr()
    code, _ = _run(tmp_path, monkeypatch, "fetch")
    out = capsys.readouterr().out
    assert code == 0 and "WARNING: its nights have no books" in out and "cannot consolidate" in out
    assert "./hbp fetch again" in out and "./hbp as-life sh -c" in out
    words = asked[-1]
    assert f"{hbp.LIFE_UID}:{hbp.LIFE_UID}" in words and words[-5:] == [
        "scripts/fetch_corpora.py", "--root", f"{hbp.LIFE_REPO}/corpora", "--books", "--json"]
    answers.update(files=74213, bytes=14_900_000_000)
    _run(tmp_path, monkeypatch, "fetch", "--no-corpora")
    out = capsys.readouterr().out
    assert "Its nights' books: 74,213 files of ordinary text (14.90 GB)" in out and "WARNING" not in out

    # ./hbp check on the Spark: a red line with the same words, its fix under it.
    cfg, home = hbp.load(tmp_path / "hbp"), tmp_path / "hbp"
    answers.update(files=0, bytes=0)
    monkeypatch.setattr(hbp, "inspect", lambda docker, cfg, home, service: None)
    report = hbp.Report()
    hbp.check_spark(cfg, home, hbp.Docker(dry=True), report)
    state, detail = _rows(report)["its nights' books"]
    assert state == "FAIL" and "cannot consolidate" in detail and "./hbp fetch again" in detail
    assert "/opt/hbp/code/scripts/fetch_corpora.py" in asked[-1]           # the image's code, not its clone's
    answers.update(files=3, bytes=1_000_000)
    report = hbp.Report()
    hbp.check_spark(cfg, home, hbp.Docker(dry=True), report)
    assert _rows(report)["its nights' books"][0] == "ok"


def test_fetch_books_small_gives_a_small_machines_nights_a_few_books(tmp_path, monkeypatch, capsys):
    """docs/local-test-report.md, issue 14: the only text corpus was all of Project Gutenberg (~15 GB), and the
    documented no-GPU recipe skipped ./hbp fetch, so its nights stopped with "no ordinary text under corpora".
    --books small fetches a few of its books, one file each from its own site (a stand-in answers here), into
    corpora/text/small, where the nights find them; --only-books fetches nothing else."""
    from io import BytesIO

    fetch_corpora = _load("fetch_corpora_small", REPO / "scripts" / "fetch_corpora.py")
    asked = []

    def opener(url, offset=0):
        asked.append(url)
        body = (f"The Project Gutenberg eBook {url}\n" + "Once upon a time there was a house. " * 9000).encode()
        return SimpleNamespace(status=200, headers={"Content-Length": str(len(body))}, read=BytesIO(body).read,
                               close=lambda: None)

    corpora = tmp_path / "corpora"
    assert fetch_corpora.run_fetch(["small_text"], corpora, opener=opener, sleep=lambda s: None) == 0
    assert asked == [fetch_corpora.GUTENBERG_BOOK.format(number=n) for n, _ in fetch_corpora.SMALL_BOOKS]
    assert all(url.startswith("https://www.gutenberg.org/cache/epub/") for url in asked)     # its own site
    found = fetch_corpora.books(corpora)
    assert found["files"] == len(fetch_corpora.SMALL_BOOKS) and 1e6 < found["bytes"] < 2e7
    assert (corpora / "text" / "small" / ".complete").exists() and not list((corpora / "_archives").glob("*.txt"))
    assert fetch_corpora.main(["--root", str(corpora), "--books"]) == 0
    assert "small_text" not in fetch_corpora.chosen(fetch_corpora.build_parser().parse_args(["--all"]))
    # Without books, what to do says the small choice first.
    assert "--small-text" in fetch_corpora.books_line({"root": str(tmp_path / "x" / "text"), "files": 0, "bytes": 0})
    _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--owner-name", "Kari", "--no-build", "--cpu",
         "--owner-uid", "1000", "--preset", "cpu")
    _, ran = _run(tmp_path, monkeypatch, "fetch", "--books", "small")
    said = [" ".join(w) for w in ran]
    books = [line for line in said if "scripts/fetch_corpora.py" in line and "--books" not in line]
    assert len(books) == 1 and books[0].endswith(f"--root {hbp.LIFE_REPO}/corpora --small-text")
    _, ran = _run(tmp_path, monkeypatch, "fetch", "--books", "small", "--only-books")
    said = [" ".join(w) for w in ran]
    assert not any("fetch_models.py" in line or "world.voices" in line or "own_assets" in line for line in said)
    assert sum(line.endswith("--small-text") for line in said) == 1 and any("--books --json" in line for line in said)
    _, ran = _run(tmp_path, monkeypatch, "fetch", "--books", "small", "--corpora")
    assert any(" ".join(w).endswith("--speech --small-text") for w in ran)
    # The documented no-GPU recipe fetches the small books, so its nights have something to read.
    setup = (REPO / "docs" / "setup.md").read_text()
    recipe = setup[setup.index("**Without a GPU: the first day rehearsed on one machine.**"):]
    recipe = recipe[:recipe.index("```", recipe.index("```bash") + 7)]
    assert "./hbp fetch --books small --only-books" in recipe


def test_fetch_with_the_cpu_preset_has_nothing_to_fetch_and_says_so(tmp_path, monkeypatch, capsys):
    """A Spark on the cpu preset needs no model (no teacher, no donor): fetch_models.py says
    there is nothing to fetch and succeeds, so ./hbp fetch succeeds too. It stopped with
    "give --role, model names, or --tokenizer NAME" (exit 2) before."""
    fetch_models = _load("fetch_models_cpu", REPO / "scripts" / "fetch_models.py")
    assert fetch_models.plan("spark", "cpu") == []
    assert fetch_models.main(["--role", "spark", "--preset", "cpu"]) == 0
    assert "Nothing to fetch for --role spark --preset cpu" in capsys.readouterr().out
    assert fetch_models.main(["--role", "spark", "--preset", "cpu", "--list"]) == 0
    assert "Nothing to fetch" in capsys.readouterr().out
    with pytest.raises(SystemExit) as nothing_asked:                 # no role, no name: still a mistake
        fetch_models.main([])
    assert nothing_asked.value.code == 2
    capsys.readouterr()

    _run(tmp_path, monkeypatch, "setup", "spark", "--yes", "--owner-name", "Kari", "--world", "worldpc",
         "--anchors", "", "--no-build", "--cpu", "--preset", "cpu", "--owner-uid", "1000:1000")
    dry = hbp.Docker.run
    scripts = []

    def run(self, command, check=True, **kwargs):            # the fetch script runs here, for real
        command = list(command)
        if "scripts/fetch_models.py" not in command:
            return dry(self, command, check=check, **kwargs)
        words = command[command.index("scripts/fetch_models.py") + 1:]
        scripts.append(words)
        try:
            code = fetch_models.main(words)
        except SystemExit as stopped:
            code = stopped.code
        return subprocess.CompletedProcess(command, code, "", "")

    monkeypatch.setattr(hbp.Docker, "run", run)
    code, _ = _run(tmp_path, monkeypatch, "fetch")
    out = capsys.readouterr().out
    assert scripts == [["--role", "spark", "--preset", "cpu"]]
    assert code == 0 and "Nothing to fetch" in out and "Fetched." in out


# ------------------------------------------------------------------ its computer's gateway on another PC
def test_where_its_computers_gateway_runs_follows_the_roles():
    """docs/computer.md, "Where it runs": on one machine beside the life; on the gateway PC for a
    Spark that asks it through its web relay; nowhere until the owner says where."""
    relay = _cfg("spark", spark={"gateway": "gpupc"})
    remote = _cfg("gpu", "gateway", gateway={"from": ["192.168.1.10"]})
    assert [hbp.gateway_mode(c) for c in (_cfg("all"), _cfg("spark", "gateway"), relay, remote, _cfg("spark"),
                                          _cfg("gpu"), _cfg("world", "gateway"))] == \
        ["local", "local", "relay", "remote", "", "", "remote"]
    assert hbp.role_profiles(relay) == ["spark", "gate", "web-relay", "code-relay"]     # code: docs/self-change.md
    assert hbp.role_profiles(remote) == ["gateway", "gpu"]
    assert hbp.role_profiles(_cfg("spark")) == ["spark", "gate"]                  # the Spark no longer runs it
    assert hbp.role_profiles(_cfg("gateway", gateway={"from": ["192.168.1.10"]})) == ["gateway"]
    assert hbp.images_for(_cfg("gateway")) == ["hbp:gpu"]
    assert hbp.backup_volumes(_cfg("all")) == ["life-home", "selfchange-state", "record", "record-home", "web-state",
                                               "web-config", "world-home", "people-home", "host-home", "search-config"]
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
    assert upstreams == {f"{hbp.progress_ip(cfg)}:{hbp.PROGRESS_PORT}", f"{life_ip}:8080", f"{page_ip}:8090", f"{life_ip}:47475", f"{life_ip}:47476",
                         "worldpc:8800", "nas.lan:2222", "gpupc:47480",  # the world PC, the anchors, the gateway PC
                         "gpupc:47481",                                  # and its code writer (docs/self-change.md)
                         "127.0.0.1:47470", "127.0.0.1:47478"}           # the owner's console and its agents, on loopback
    assert f"listen {relay_gw}:47481; allow {nets['relay']}; deny all;" in conf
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
    # Nothing of the being's: where its GPU hosts keep their libraries' caches (deploy/caches.env), no more.
    assert written == {"compose.env", "web-gateway.toml", "web-blocklist.txt", "caches-host.env", "caches-asr.env"}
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


def test_a_spark_that_runs_its_gateway_keeps_it_until_the_owner_moves_it(tmp_path, monkeypatch, capsys):
    home = tmp_path / "hbp"
    cfg = _cfg("spark", "gateway")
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


def test_check_calls_a_service_that_keeps_restarting_red_as_status_does(tmp_path, monkeypatch, capsys):
    """docs/local-test-report.md, issue 9: "[ ok ] people: running" after 11 restarts. Its restart count and the
    Restarting state are read, as ./hbp status reads them."""
    monkeypatch.setattr(hbp, "internet_reached", lambda: [])
    _run(tmp_path, monkeypatch, "setup", "world", "--yes", "--no-build", "--cpu", "--owner-uid", "1000", "--asr", "",
         "--people", "--library", str(tmp_path))
    _Checked(monkeypatch, {"world": _running(RestartCount=0, State={"Running": True, "Health": {"Status": "healthy"}}),
                           "people": _running(RestartCount=11),
                           "library": {"State": {"Running": False, "Restarting": True}, "RestartCount": 3}}, {})
    capsys.readouterr()
    code, _ = _run(tmp_path, monkeypatch, "check", "--no-system-check")
    out = capsys.readouterr().out
    assert code == 1
    assert "[ ok ] world: running, healthy" in out
    assert "[FAIL] people: running, started again 11 times: it keeps failing (./hbp logs people" in out
    assert "[FAIL] library: restarting, started again 3 times" in out
    assert hbp.service_health(_running(), "x") == (True, "running")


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
