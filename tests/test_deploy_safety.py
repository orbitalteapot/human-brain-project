"""The deployment's data safety and its ways in, without Docker: a restore over a living life keeps what it
replaces (copied aside, checked, the record's rows lived since sealed, removed by the owner alone), the door
serves the console and the life's page over TLS with a certificate of the owner's, a handover makes sure the
new main machine has the models the life needs before anything stops, the agents' link runs whatever the
host's Python is, and a machine with the world backs it up itself. Stand-ins for Docker and the machines, as
tests/test_hbp.py and tests/test_main_machine.py use."""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module


hbp = _load("hbp_deploy_safety", REPO / "hbp")


def _run(tmp_path, monkeypatch, *argv):
    """``./hbp ARGV`` with this test's settings folder, every docker command recorded and none run."""
    monkeypatch.setenv("HBP_HOME", str(tmp_path / "hbp"))
    ran = []
    real = hbp.Docker.__init__

    def recording(self, dry=False, verbose=False):
        real(self, dry=True, verbose=False)
        ran.append(self)

    monkeypatch.setattr(hbp.Docker, "__init__", recording)
    code = hbp.main(list(argv))
    return code, [command for docker in ran for command in docker.ran]


class Living(hbp.Docker):
    """A running deployment: every volume is here and holds something (``held``), ``size`` bytes each on a disk
    with ``free`` bytes free; a volume aside answers its label."""

    def __init__(self, size=4096, free=500 << 30):
        super().__init__(dry=False)
        self.dry = False                    # not a dry run, even where a test's ./hbp made every Docker one
        self.size, self.free = size, free
        self.labels = {}

    def run(self, command, check=True, input=None, capture=False, cwd=None):
        self.ran.append(list(command))
        if command[:3] == ["docker", "volume", "create"] and "--label" in command:
            label = command[command.index("--label") + 1]
            if label.startswith("org.hbp.replaced="):
                self.labels[command[-1]] = label.split("=", 1)[1]
        return subprocess.CompletedProcess(command, 0, "", "")

    def output(self, command, check=True):
        self.ran.append(list(command))
        if "du -sb /v" in command[-1]:
            return f"{self.size}\n{self.free}\n"
        if command[:3] == ["docker", "volume", "inspect"] and "--format" in command:
            return self.labels.get(command[-1], "")
        return "checkpoints\n" if "ls -A /v | head -1" in command else ""


def _setup_all(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--owner-name", "Kari", "--no-build", "--cpu",
         "--owner-uid", "1000:1000")
    backup = tmp_path / "hbp-2026-12-25"
    backup.mkdir()
    for volume in ("life-home", "record"):
        (backup / f"{volume}.tar").write_bytes(b"")
    return backup


# ------------------------------------------------------------------ I7: a restore keeps what it replaces
def test_a_restore_over_a_living_life_copies_it_aside_checked_before_anything_is_replaced(tmp_path, monkeypatch,
                                                                                          capsys):
    backup = _setup_all(tmp_path, monkeypatch)
    docker = Living()
    monkeypatch.setattr(hbp, "Docker", lambda dry=False, verbose=False: docker)
    monkeypatch.setattr(hbp, "missing_images", lambda cfg, d: [])
    assert hbp.main(["restore", str(backup), "--force"]) == 0
    words = [" ".join(c) for c in docker.ran]
    stop = next(i for i, w in enumerate(words) if w.endswith(" stop"))
    copies = [i for i, w in enumerate(words) if "cp -a /from/. /to/ && diff -r --no-dereference /from /to" in w]
    emptied = [i for i, w in enumerate(words) if "find /v -mindepth 1 -delete" in w]
    assert len(copies) == 2 and len(emptied) == 2
    assert stop < copies[0] and copies[-1] < emptied[0], "copied aside, checked, only then replaced"
    kept = hbp.replaced_copies(tmp_path / "hbp")
    assert len(kept) == 1 and kept[0]["kept"] == "volume" and kept[0]["from"] == backup.name
    names = {v["name"] for v in kept[0]["volumes"].values()}
    assert names == {f"hbp_life-home_replaced-{kept[0]['id']}", f"hbp_record_replaced-{kept[0]['id']}"}
    assert all(docker.labels.get(n) == kept[0]["id"] for n in names), "each copy labelled as this restore's"
    seal = next(c for c in docker.ran if "--entrypoint" in c and c[c.index("--entrypoint") + 1] == "python")
    assert f"hbp_record_replaced-{kept[0]['id']}:/a:ro" in seal and "hbp_record:/v:ro" in seal
    out = capsys.readouterr().out
    assert "What it replaced is kept" in out and f"--remove-replaced {kept[0]['id']}" in out
    # Listed where the owner looks: ./hbp moved, and the console's Data (./hbp backup --list --json).
    code, _ = _run(tmp_path, monkeypatch, "moved")
    assert code == 0 and f"Kept by a restore: {kept[0]['id']}" in capsys.readouterr().out
    _run(tmp_path, monkeypatch, "backup", "--list", "--json")
    listed = json.loads(capsys.readouterr().out)
    assert [e["id"] for e in listed["replaced"]] == [kept[0]["id"]]


def test_a_restore_with_no_room_for_the_copy_refuses_before_anything_stops(tmp_path, monkeypatch):
    backup = _setup_all(tmp_path, monkeypatch)
    docker = Living(size=40 << 30, free=10 << 30)
    monkeypatch.setattr(hbp, "Docker", lambda dry=False, verbose=False: docker)
    monkeypatch.setattr(hbp, "missing_images", lambda cfg, d: [])
    with pytest.raises(SystemExit, match="no room for the copy"):
        hbp.main(["restore", str(backup), "--force"])
    assert not any(c[-1:] == ["stop"] for c in docker.ran) and not any("-delete" in " ".join(c) for c in docker.ran)
    # A folder for full backups with room takes the copy instead, as tars the owner's alone.
    folder = tmp_path / "disk"
    cfg = hbp.load(tmp_path / "hbp")
    cfg["backup"]["folder"] = str(folder)
    folder.mkdir()
    hbp.save(cfg, tmp_path / "hbp")
    monkeypatch.setattr(hbp.shutil, "disk_usage", lambda path: SimpleNamespace(free=1 << 50, total=1 << 51, used=0))
    docker.ran.clear()
    assert hbp.main(["restore", str(backup), "--force"]) == 0
    kept = hbp.replaced_copies(tmp_path / "hbp")[-1]
    assert kept["kept"] == "folder" and kept["folder"] == str(folder / f"hbp-replaced-{kept['id']}")
    tars = [" ".join(c) for c in docker.ran if "tar -C /from --numeric-owner --xattrs -cpf" in " ".join(c)]
    assert len(tars) == 2 and all("tar -C /from --numeric-owner -df" in t and "chmod 0400" in t for t in tars)
    assert not hbp.FULL_BACKUP.match(Path(kept["folder"]).name), "never taken for a full backup to restore"


def test_the_copy_aside_and_its_check_do_what_they_say(tmp_path):
    source, copy = tmp_path / "from", tmp_path / "to"
    (source / "checkpoints").mkdir(parents=True)
    (source / "checkpoints" / "life.pt").write_bytes(b"the brain")
    (source / "link").symlink_to("checkpoints/life.pt")
    copy.mkdir()
    here = hbp.ASIDE_COPY.replace("/from", str(source)).replace("/to", str(copy))
    assert subprocess.run(["sh", "-c", here]).returncode == 0
    assert (copy / "checkpoints" / "life.pt").read_bytes() == b"the brain" and os.readlink(copy / "link")
    # A copy that is not whole is caught by the same check.
    (copy / "checkpoints" / "life.pt").write_bytes(b"something else")
    check = hbp.ASIDE_COPY.split(" && ", 1)[1].replace("/from", str(source)).replace("/to", str(copy))
    assert subprocess.run(["sh", "-c", check]).returncode != 0


def _record(root: Path, rows) -> None:
    """A record's day files: each row ``(day, seq)``, its hash made up."""
    (root / "days").mkdir(parents=True, exist_ok=True)
    for day, seq in rows:
        with open(root / "days" / f"{day}.jsonl", "a") as handle:
            handle.write(json.dumps({"seq": seq, "hash": f"h{seq}", "kind": "row"}) + "\n")


@pytest.mark.parametrize("as_tar", [False, True])
def test_the_rows_lived_since_the_backup_are_sealed_exactly_as_written(tmp_path, as_tar):
    restored, aside, out = tmp_path / "v", tmp_path / "a", tmp_path / "out"
    _record(restored, [("2026-12-24", 1), ("2026-12-25", 2), ("2026-12-25", 3)])
    _record(aside, [("2026-12-24", 1), ("2026-12-25", 2), ("2026-12-25", 3), ("2026-12-25", 4), ("2026-12-26", 5)])
    out.mkdir()
    where = str(aside)
    if as_tar:
        where = str(tmp_path / "record.tar")
        with tarfile.open(where, "w") as tar:
            tar.add(str(aside), arcname=".")
    script = hbp.ROWS_SINCE.replace("'/v'", repr(str(restored))).replace("'/out/record-since.jsonl'",
                                                                         repr(str(out / "record-since.jsonl")))
    done = subprocess.run([sys.executable, "-I", "-c", script, where, str(os.getuid()), str(os.getgid())],
                          capture_output=True, text=True)
    said = json.loads(done.stdout.strip().splitlines()[-1])
    sealed = out / "record-since.jsonl"
    assert said["after"] == 3 and said["rows"] == 2 and (said["first"], said["last"], said["hash"]) == (4, 5, "h5")
    assert [json.loads(line)["seq"] for line in sealed.read_text().splitlines()] == [4, 5]
    assert said["sha256"] == hashlib.sha256(sealed.read_bytes()).hexdigest()
    assert stat.S_IMODE(sealed.stat().st_mode) == 0o400


def test_only_the_owner_removes_a_copy_a_restore_kept(tmp_path, monkeypatch, capsys):
    backup = _setup_all(tmp_path, monkeypatch)
    docker = Living()
    monkeypatch.setattr(hbp, "Docker", lambda dry=False, verbose=False: docker)
    monkeypatch.setattr(hbp, "missing_images", lambda cfg, d: [])
    hbp.main(["restore", str(backup), "--force"])
    kept = hbp.replaced_copies(tmp_path / "hbp")[0]
    (tmp_path / "hbp" / hbp.REPLACED_FOLDER / kept["id"]).mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(hbp, "tty", lambda: False)
    assert hbp.main(["moved", "--remove-replaced", kept["id"]]) == 1, "not without the owner's word"
    assert hbp.replaced_copies(tmp_path / "hbp")
    # A volume of that name that is not this restore's copy is never removed.
    name = next(iter(kept["volumes"].values()))["name"]
    docker.labels[name] = "another"
    with pytest.raises(SystemExit, match="not this restore's copy"):
        hbp.main(["moved", "--remove-replaced", kept["id"], "--yes"])
    docker.labels[name] = kept["id"]
    docker.ran.clear()
    assert hbp.main(["moved", "--remove-replaced", kept["id"], "--yes"]) == 0
    removed = [c[-1] for c in docker.ran if c[:3] == ["docker", "volume", "rm"]]
    assert sorted(removed) == sorted(v["name"] for v in kept["volumes"].values())
    assert not hbp.replaced_copies(tmp_path / "hbp") and not (tmp_path / "hbp" / hbp.REPLACED_FOLDER / kept["id"]).exists()


# ------------------------------------------------------------------ I6: the console and the pages over TLS
def _spark_cfg():
    cfg = hbp.defaults()
    cfg.update(roles=["spark"], variant="gpu", nets=hbp.choose_nets([]))
    cfg["owner"].update(name="Kari", uid=os.getuid(), gid=os.getgid())
    cfg["spark"].update(world="worldpc", anchors="nas.lan", address="spark", home_names="spark.home.example")
    return cfg


def test_the_door_serves_every_page_with_a_token_over_tls_and_sends_plain_http_there(tmp_path):
    from brain.console import manager as M

    conf = hbp.door_conf(_spark_cfg(), ["172.18.0.0/16"])
    for port in (8080, 8090, M.PORT, hbp.WORLD_SHARE_PORT):     # the world's share and call pages too
        server = conf[conf.index(f"listen 0.0.0.0:{port} ssl;"):]
        server = server[:server.index("location")]
        assert "ssl_certificate /etc/hbp/tls/cert.pem;" in server and "ssl_certificate_key /etc/hbp/tls/key.pem;" in server
        assert "error_page 497 =307 https://$http_host$request_uri;" in server
    assert "listen 0.0.0.0:8080;" not in conf and f"listen 0.0.0.0:{M.PORT};" not in conf
    assert conf.count("proxy_set_header X-Forwarded-Proto https;") == 4
    # On one machine too: the world beside the life, at its own address on the life's network.
    alone = _spark_cfg()
    alone.update(roles=["all"], _home=str(tmp_path))
    alone["spark"]["world"] = ""
    conf_alone = hbp.door_conf(alone, ["172.18.0.0/16"])
    server = conf_alone[conf_alone.index(f"listen 0.0.0.0:{hbp.WORLD_SHARE_PORT} ssl;"):]
    assert "ssl_certificate /etc/hbp/tls/cert.pem;" in server[:server.index("location")]
    assert f"proxy_pass http://{hbp.world_life_ip(alone)}:8800;" in server[:server.index("\n  }")]
    assert conf_alone.count("proxy_set_header X-Forwarded-Proto https;") == 4
    # The agents' link and the device links are TLS with their own keys end to end: as they were.
    assert "listen 0.0.0.0:47477;" in conf and "listen 0.0.0.0:47475;" in conf
    compose = (REPO / "deploy" / "compose.yaml").read_text()
    door = compose[compose.index("\n  door:"):compose.index("\n  # ----", compose.index("\n  door:"))]
    assert "${HBP_CONFIG}/door-tls:/etc/hbp/tls:ro" in door and 'group_add: ["${HBP_OWNER_GID' in door
    assert 'user: "101:101"' in door, "the door's own account, in the owner's group only to read the key"


def test_the_pages_ports_are_settings_carried_to_every_link(tmp_path, monkeypatch, capsys):
    """docs/local-test-report.md, issue 12: the door always listened on 8070, 8080 and 8090 and could not start
    where another program had one. ./hbp setup --console-port, --life-port and --research-port set them in
    hbp.json; the door, its http-to-https redirect (the request's own host and port), the life's frame policy,
    the console's manager and its links, ./hbp console url and ./hbp visit follow them."""
    from brain.console import commands as C
    from brain.console import manager as M

    monkeypatch.setenv("HBP_HOME", str(tmp_path / "hbp"))
    monkeypatch.setattr(hbp, "has_nvidia", lambda docker: False)
    common = ["setup", "all", "--yes", "--no-build", "--cpu", "--owner-uid", "1000", "--owner-name", "Kari",
              "--anchors", "", "--address", "pc"]
    with pytest.raises(SystemExit, match="8800: that port is the world's"):
        hbp.main([*common, "--life-port", "8800"])
    with pytest.raises(SystemExit, match="must differ"):
        hbp.main([*common, "--life-port", "18080", "--research-port", "18080"])
    assert not (tmp_path / "hbp" / "hbp.json").exists()                       # nothing saved
    assert hbp.main([*common, "--console-port", "18070", "--life-port", "18080", "--research-port", "18090"]) == 0
    cfg = hbp.load(tmp_path / "hbp")
    assert cfg["ports"] == {"console": 18070, "life": 18080, "research": 18090}
    conf = hbp.door_conf(cfg)
    for port in (18070, 18080, 18090):
        server = conf[conf.index(f"listen 0.0.0.0:{port} ssl;"):]
        assert "error_page 497 =307 https://$http_host$request_uri;" in server[:server.index("location")]
    assert not any(f":{port} ssl;" in conf for port in (8070, 8080, 8090))
    assert "proxy_pass http://" in conf and ":8080;" in conf                    # the life's own port inside: as it was
    assert hbp.life_env(cfg)["HBP_CONSOLE_PORT"] == "18070"                   # its pages may be framed by it
    assert C.url(hbp, cfg) == "https://pc:18070/"
    assert "Environment=HBP_PAGE_PORTS=18070,18080,18090" in C.unit_text(hbp, cfg, tmp_path, hbp.Docker(dry=True))
    served = []
    monkeypatch.setattr(M, "main", lambda argv: served.append(argv) or 0)
    assert C.console(hbp, SimpleNamespace(action="serve")) == 0
    assert served[-1][2:] == ["--console-port", "18070", "--life-port", "18080", "--research-port", "18090"]
    manager = M.Manager(SimpleNamespace(main_info=lambda: {"here": False, "address": "spark2"}), "t",
                        SimpleNamespace(folder=tmp_path / "log"), 18080, 18090, 18070)
    assert manager.main()["console"] == "https://spark2:18070/"
    hbp.say_after_up(cfg, tmp_path / "hbp")
    said = capsys.readouterr().out
    assert "https://pc:18080/mind" in said and "https://pc:18090" in said
    assert hbp.research_address(cfg, "spark") == "https://spark:18080"
    assert hbp.research_address(cfg, "https://spark:8080") == "https://spark:8080"     # as given
    assert hbp.research_address(hbp.defaults(), "spark") == "https://spark:8080"


def test_up_makes_the_doors_certificate_once_the_owners_and_says_its_fingerprint(tmp_path, monkeypatch, capsys):
    cfg = _spark_cfg()
    home = tmp_path / "hbp"
    home.mkdir()
    fingerprint, new = hbp.ensure_door_tls(cfg, home)
    folder = home / hbp.DOOR_TLS
    assert new and stat.S_IMODE(folder.stat().st_mode) == 0o750
    assert stat.S_IMODE((folder / "key.pem").stat().st_mode) == 0o640
    assert stat.S_IMODE((folder / "cert.pem").stat().st_mode) == 0o644
    said = subprocess.run(["openssl", "x509", "-in", str(folder / "cert.pem"), "-noout", "-fingerprint", "-sha256",
                           "-ext", "subjectAltName"], capture_output=True, text=True).stdout
    assert fingerprint in said and "DNS:spark" in said and "DNS:spark.home.example" in said and "IP Address:127.0.0.1" in said
    assert hbp.ensure_door_tls(cfg, home) == (fingerprint, False), "kept while this machine's names are the same"
    cfg["spark"]["address"] = "gamer"                         # this machine took the main role under another name
    again, new = hbp.ensure_door_tls(cfg, home)
    assert new and again != fingerprint
    assert "check that the certificate it shows has the" in hbp.door_tls_words(again, True) and again in \
        hbp.door_tls_words(again, True)
    # It never leaves this machine: not in a handover's settings, a restore's, nor a night's backup.
    from brain.console import handover as HO

    (home / "hbp.json").write_text("{}")
    assert not any(rel.startswith(hbp.DOOR_TLS) for rel in HO.settings_files(home))
    assert hbp.DOOR_TLS in hbp.RESTORE_SKIPS and "/settings/door-tls/" in hbp.backup_module().SECRETS


def test_the_pages_policies_name_the_https_console_and_life_page_behind_the_door():
    from brain.console import manager as M
    from brain.interface.server import frame_policy

    assert "frame-src https://spark:8080;" in M._security_headers("spark:8070", 8080, "https")["Content-Security-Policy"]
    assert "frame-src http://127.0.0.1:18080;" in M._security_headers("127.0.0.1:18070", 18080)["Content-Security-Policy"]
    assert frame_policy("spark:8080", "https") == "frame-ancestors 'self' https://spark:8070"
    assert frame_policy("spark:8080") == "frame-ancestors 'self' http://spark:8070", "the demo, served plainly"


def test_a_client_on_the_home_network_trusts_the_doors_own_certificate_and_no_other(tmp_path, monkeypatch):
    import http.server
    import ssl
    import threading

    from world.home_network import opener

    home = tmp_path / "hbp"
    home.mkdir()
    hbp.ensure_door_tls(_spark_cfg(), home)

    class Page(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"ok": true}')

        def log_message(self, *a):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Page)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(str(home / hbp.DOOR_TLS / "cert.pem"), str(home / hbp.DOOR_TLS / "key.pem"))
    server.socket = context.wrap_socket(server.socket, server_side=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"https://127.0.0.1:{server.server_address[1]}/api/state"
    try:
        monkeypatch.setenv("HBP_HOME", str(tmp_path / "elsewhere"))
        monkeypatch.delenv("HBP_DOOR_CERT", raising=False)
        with pytest.raises(Exception, match="CERTIFICATE_VERIFY_FAILED|certificate verify failed"):
            opener().open(url, timeout=10)
        monkeypatch.setenv("HBP_DOOR_CERT", str(home / hbp.DOOR_TLS / "cert.pem"))
        with opener().open(url, timeout=10) as answer:
            assert json.loads(answer.read()) == {"ok": True}
        # ./hbp check asks the page through the door the same way: its own certificate trusted, no other.
        assert hbp.http_status(url, cafile=home / hbp.DOOR_TLS / "cert.pem") == 200
        assert hbp.http_status(url) is None
    finally:
        server.shutdown()
        server.server_close()


def test_check_sees_a_plain_request_to_the_page_only_sent_to_its_https_address(tmp_path):
    import http.server
    import threading

    class Door(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(307)
            self.send_header("Location", "https://127.0.0.1:1/api/state")
            self.end_headers()

        def log_message(self, *a):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Door)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        assert hbp.http_status(f"http://127.0.0.1:{server.server_address[1]}/api/state", follow=False) == 307
    finally:
        server.shutdown()
        server.server_close()
    text = (REPO / "hbp").read_text()
    assert 'report.add("page: never in plain HTTP"' in text


def test_a_researchers_visit_trusts_the_doors_certificate_beside_their_tokens(tmp_path):
    command = hbp.visit_command("godot", "worldpc", "Anna", tmp_path / "R01.token", research="https://spark:8080",
                                research_token=tmp_path / "research.token", research_cert=tmp_path / "door-cert.pem")
    assert command[command.index("--research-cert") + 1] == str(tmp_path / "door-cert.pem")
    gd = (REPO / "world" / "realistic" / "scripts" / "visit_research.gd").read_text()
    assert "TLSOptions.client(cert)" in gd and "h.set_tls_options(_tls)" in gd


# ------------------------------------------------------------------ B1: the new main machine has what the life needs
def test_fetch_missing_takes_the_advisors_model_and_the_voices_where_they_run_here(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--owner-name", "Kari", "--no-build", "--cpu",
         "--owner-uid", "1000:1000", "--preset", "small-donor")
    hbp.save_placement(tmp_path / "hbp", {"roles": {"advisor": {"machine": "this", "card": "cpu", "threads": 6}}})
    code, ran = _run(tmp_path, monkeypatch, "fetch", "--missing")
    words = [" ".join(c) for c in ran]
    assert code == 0
    assert any("scripts/fetch_models.py --role spark --preset small-donor --missing" in w for w in words)
    assert any("-m world.voices fetch --root /srv/hbp/models/voices" in w for w in words), "the household's voices"
    assert any("scripts/advisor_model.py download" in w for w in words), "the advisor's model, made where missing"
    assert not any("fetch_corpora" in w for w in words), "nothing else: no books"


class Taker(object):
    """A stand-in machine that takes the main role: it answers the check, and its ``prepare`` says what it could
    not have (``why``), recording what it was sent."""

    def __init__(self, why=""):
        self.asked, self.why = [], why

    def ask(self, step, data, body=b""):
        self.asked.append((step, data))
        if step == "check":
            return {"ok": True, "address": "192.168.1.20", "variant": "gpu", "roles": ["gpu"], "free_gb": 900}
        if step == "prepare":
            return {"ok": False, "why": self.why} if self.why else {"ok": True, "built": False, "fetched": True}
        return {"ok": False, "why": "a stand-in stops here"}


def test_a_handover_refuses_before_anything_stops_when_the_new_machine_cannot_have_the_lifes_models(tmp_path):
    from brain.console import handover as HO

    class Main(HO.Source):
        def __init__(self):
            self.stopped, self.rows = False, []

        def quiet(self, role):
            return ""

        def problems(self, handover):
            return []

        def needs(self, handover):
            return {"preset": "small-donor"}

        def stop(self, role):
            self.stopped = True

        def start(self, role):
            pass

        def record(self, step, data):
            self.rows.append(data)
            return ""

        def abandon(self, handover):
            pass

    main, there = Main(), Taker("the models the life needs are not all here (no internet)")
    handover = HO.run(HO.Handover("h-1", "gamer", plan={"brain": {"machine": "gamer", "mode": "cpu"}}), main, there,
                      tmp_path / "work", say=lambda text: None)
    assert handover.state == "failed" and not main.stopped, "nothing stopped on the main machine"
    assert "does not have what the life needs there" in handover.steps[-1]["words"]
    assert "no internet" in handover.steps[-1]["words"]
    prepare = dict(there.asked)["prepare"]
    assert prepare["needs"] == {"preset": "small-donor"}, "the main role's preset, for its donor and tokenizer"


def test_the_machine_that_takes_the_main_role_fetches_the_lifes_models_with_the_main_roles_settings(tmp_path,
                                                                                                    monkeypatch):
    from brain.console import volumes as VO

    home = tmp_path / "gamer"
    home.mkdir()
    (home / "hbp.json").write_text(json.dumps({"roles": ["gpu"], "spark": {"preset": ""}, "project": "hbp"}))
    (home / "agent").mkdir()
    (home / "agent" / "agent.json").write_text(json.dumps({"name": "gamer"}))
    (home / "agent" / "key").write_bytes(b"k" * 32)
    seen = []

    def run(command, **kwargs):
        if command[:3] == ["docker", "image", "inspect"]:
            return subprocess.CompletedProcess(command, 0, "", "")
        scratch = Path(kwargs["env"]["HBP_HOME"])
        seen.append({"words": command[2:], "cfg": json.loads((scratch / "hbp.json").read_text()),
                     "plan": json.loads((scratch / "placement.json").read_text()),
                     "key": (scratch / "agent" / "key").exists(), "name": (scratch / "agent" / "agent.json").exists()})
        return subprocess.CompletedProcess(command, fetched, "a model could not be fetched", "")

    monkeypatch.setattr(VO.subprocess, "run", run)
    landing = VO.DockerLanding(SimpleNamespace(REPO=REPO), home)
    plan = {"brain": {"machine": "gamer", "mode": "cpu"},
            "roles": {"advisor": {"machine": "gamer", "card": "cpu", "threads": 6}}}
    fetched = 0
    answer = landing.prepare({"image": "gpu", "plan": plan, "needs": {"preset": "small-donor"}})
    assert answer["ok"] and answer["fetched"], answer
    assert [s["words"] for s in seen] == [["fetch", "--missing"]]
    assert "spark" in seen[0]["cfg"]["roles"] and seen[0]["cfg"]["spark"]["preset"] == "small-donor"
    assert seen[0]["plan"]["roles"]["advisor"]["machine"] == "gamer" and seen[0]["name"] and not seen[0]["key"]
    assert json.loads((home / "hbp.json").read_text())["roles"] == ["gpu"], "its own settings unchanged"
    assert not (home / "handover" / "prepare").exists(), "the scratch settings removed"
    fetched = 1
    answer = landing.prepare({"image": "gpu", "plan": plan, "needs": {"preset": "small-donor"}})
    assert not answer["ok"] and "could not fetch them" in answer["why"] and "internet" in answer["why"]
    assert not landing.prepare({"image": "gpu", "plan": plan, "needs": {"preset": "--all"}})["ok"]


# ------------------------------------------------------------------ B2: the agents' link whatever the host's Python
PYTHON312 = Path("/usr/bin/python3.12")


def _paired(tmp_path, key=b"k" * 32):
    """The main machine's settings with laptop paired (its key), and laptop's own (its agent's settings)."""
    main, laptop = tmp_path / "main", tmp_path / "laptop"
    (main / "agents").mkdir(parents=True)
    (main / "agents" / "laptop.key").write_bytes(b"k" * 32)
    (laptop / "agent").mkdir(parents=True)
    (laptop / "agent" / "key").write_bytes(key)
    return main, laptop


def _relays(main, laptop, stopping):
    """Both relays as the image's Python runs them (this test's Python does TLS with a pre-shared key); the door's
    port."""
    import threading

    from brain.console import link
    from brain.console.agent import MAX_BODY

    ports = []
    threading.Thread(target=link.serve_door, args=(main, ("127.0.0.1", 0), MAX_BODY, stopping, ports.append),
                     daemon=True).start()
    threading.Thread(target=link.serve_agent, args=(laptop, MAX_BODY, stopping), daemon=True).start()
    for _ in range(100):
        if ports and (laptop / "link" / "agent.sock").exists():
            break
        import time
        time.sleep(0.05)
    return ports[0]


HOST_SIDE = r"""
import json, sys, threading, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from brain.console import agent as AG
main, laptop = Path(sys.argv[2]), Path(sys.argv[3])
door = AG.Door(main, record=lambda step, data: "", log=lambda text: None)
door.serve_relayed()
here = AG.Here(laptop, Path(sys.argv[1]) / "hbp")
agent = AG.Agent(laptop, here, lambda: {"name": "laptop"}, lambda: {"cpu": 0.1}, log=lambda text: None,
                 backoff=(0.2, 0.5))
threading.Thread(target=agent.run, daemon=True).start()
for _ in range(150):
    if "laptop" in door.connections:
        break
    time.sleep(0.1)
said = {"psk_here": AG.psk_here(), "python": list(sys.version_info[:2]), "connected": sorted(door.connections),
        "hello": sorted((door.hellos.get("laptop") or {}).get("can") or [])}
(main / "agents" / "laptop.key").unlink()                     # removed from the house: its link closes
for _ in range(60):
    if "laptop" not in door.connections:
        break
    time.sleep(0.1)
said["after_removal"] = sorted(door.connections)
agent.stopping.set()
door.close()
print(json.dumps(said), flush=True)
"""


@pytest.mark.skipif(not hasattr(__import__("ssl"), "HAS_PSK") or not __import__("ssl").HAS_PSK,
                    reason="the relays need a Python whose ssl does TLS with a pre-shared key")
@pytest.mark.parametrize("host_python", ["this", "3.12"])
def test_the_agents_link_runs_whatever_the_hosts_python_its_tls_in_the_relay(tmp_path, host_python):
    import threading

    if host_python == "3.12" and not PYTHON312.exists():
        pytest.skip("no Python 3.12 here to be the host's")
    main, laptop = _paired(tmp_path)
    stopping = threading.Event()
    port = _relays(main, laptop, stopping)
    (laptop / "agent" / "agent.json").write_text(json.dumps({"name": "laptop", "address": "127.0.0.1", "port": port}))
    try:
        if host_python == "3.12":
            done = subprocess.run([str(PYTHON312), "-S", "-c", HOST_SIDE, str(REPO), str(main), str(laptop)],
                                  capture_output=True, text=True, timeout=120)
        else:
            # The host's side forced through the relays, in this Python: as on a host without TLS-PSK.
            import brain.console.agent as AG

            done = subprocess.run([sys.executable, "-c", HOST_SIDE.replace(
                "from brain.console import agent as AG", "from brain.console import agent as AG\nAG.psk_here = lambda: False"),
                str(REPO), str(main), str(laptop)], capture_output=True, text=True, timeout=120)
            assert AG.psk_here()
        said = json.loads(done.stdout.strip().splitlines()[-1])
    finally:
        stopping.set()
    assert said["psk_here"] is False, "the host's own Python has no TLS with a pre-shared key"
    if host_python == "3.12":
        assert said["python"] == [3, 12]
    assert said["connected"] == ["laptop"] and "handover" in said["hello"], done.stderr[-2000:]
    assert said["after_removal"] == [], "a machine removed from the house: its link closed"
    assert stat.S_IMODE((main / "link").stat().st_mode) == 0o700, "the sockets reach the owner's processes alone"


@pytest.mark.skipif(not getattr(__import__("ssl"), "HAS_PSK", False), reason="the relays need TLS-PSK")
def test_an_agent_with_the_wrong_key_never_reaches_the_manager_through_the_relays(tmp_path):
    import threading

    from brain.console import agent as AG
    from brain.console import link

    main, laptop = _paired(tmp_path, key=b"x" * 32)
    stopping = threading.Event()
    port = _relays(main, laptop, stopping)
    door = AG.Door(main, record=lambda step, data: "", log=lambda text: None)
    door.serve_relayed()
    try:
        (laptop / "agent" / "agent.json").write_text(json.dumps({"name": "laptop", "address": "127.0.0.1", "port": port}))
        with pytest.raises((ConnectionError, OSError)):
            link.connect_through(laptop, ("127.0.0.1", port), AG.MAX_BODY)
        assert not door.connections
    finally:
        stopping.set()
        door.close()


def test_the_relay_runs_as_the_owner_with_the_keys_folder_alone_and_nothing_more(tmp_path):
    from brain.console import link

    cfg = {"project": "hbp", "owner": {"uid": 1000, "gid": 1000}}
    words = link.words(cfg, tmp_path, REPO, "hbp:gpu", "door", 47478)
    mounts = [words[i + 1] for i, w in enumerate(words) if w == "-v"]
    assert mounts == [f"{REPO}:/opt/hbp/host-code:ro", f"{tmp_path / 'agents'}:/hbp/agents:ro",
                      f"{tmp_path / 'link'}:/hbp/link"], "the keys' folder read-only, never the settings whole"
    for flag in (["--user", "1000:1000"], ["--network", "host"], ["--cap-drop", "ALL"],
                 ["--security-opt", "no-new-privileges:true"], ["--read-only"], ["--entrypoint", "python"]):
        assert any(words[i:i + len(flag)] == flag for i in range(len(words)))
    assert words[-4:] == ["--home", "/hbp", "--listen", "127.0.0.1:47478"]
    agent = link.words(cfg, tmp_path, REPO, "hbp:gpu", "agent")
    assert f"{tmp_path / 'agent'}:/hbp/agent:ro" in agent and "--listen" not in agent
    ran = []

    def run(command, **kwargs):
        ran.append(command)
        return subprocess.CompletedProcess(command, 0 if command[:3] != ["docker", "image", "inspect"]
                                           or command[-1] == "hbp:cpu" else 1, "", "")

    assert link.start(cfg, tmp_path, REPO, ["hbp:gpu", "hbp:cpu"], "agent", run=run) == ""
    assert ran[0] == ["docker", "rm", "-f", "hbp-link-agent"] and "hbp:cpu" in ran[-1]
    assert "./hbp build" in link.start(cfg, tmp_path, REPO, [], "agent", run=run)


def test_setup_turns_lingering_on_so_the_units_start_at_boot_without_a_login(monkeypatch, capsys):
    from brain.console import commands as C

    monkeypatch.setattr(C.shutil, "which", lambda name: "/usr/bin/" + name)
    asked = []

    def run(command, **kwargs):
        asked.append(command)
        if command[1] == "show-user":
            return subprocess.CompletedProcess(command, 0, "Linger=no\n", "")
        return subprocess.CompletedProcess(command, 0 if allowed else 1, "", "")

    allowed = True
    assert C.ensure_linger(run=run) is True
    assert asked[-1][:2] == ["loginctl", "enable-linger"] and "start at boot" in capsys.readouterr().out
    allowed = False
    assert C.ensure_linger(run=run) is False
    assert "sudo loginctl enable-linger" in capsys.readouterr().out
    hbp_text = (REPO / "hbp").read_text()
    setup = hbp_text[hbp_text.index("def cmd_setup"):hbp_text.index("def first_placement")]
    assert "ensure_linger()" in setup


# ------------------------------------------------------------------ M1: a world on a machine of its own, backed up
kept_module = _load("test_data_kept_for_safety", REPO / "tests" / "test_data_kept.py")


@pytest.fixture()
def ssh_standins(tmp_path, monkeypatch):
    """ssh and rsync stand-ins first on PATH (tests/test_data_kept.py's): the backup machine is a folder here."""
    folder = tmp_path / "bin"
    folder.mkdir()
    for name, text in (("ssh", kept_module.SSH), ("rsync", kept_module.RSYNC)):
        (folder / name).write_text(text.replace("{python}", sys.executable))
        (folder / name).chmod(0o755)
    (tmp_path / "standins.jsonl").write_text("")
    monkeypatch.setenv("PATH", f"{folder}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "standins.jsonl"))
    for name in ("FAKE_CORRUPT", "FAKE_GROW", "FAKE_CHMOD"):
        monkeypatch.delenv(name, raising=False)


def _world_pc(tmp_path, monkeypatch, to="me@192.168.1.20:/backups/hbp/machine-worldpc"):
    """A world PC of its own, its settings holding the backup setting its agent took from the main machine."""
    _run(tmp_path, monkeypatch, "setup", "world", "--yes", "--no-build", "--cpu", "--owner-uid", "1000:1000")
    cfg = hbp.load(tmp_path / "hbp")
    cfg["backup"].update(to=to, at="05:20", keep=30, port=22)
    hbp.save(cfg, tmp_path / "hbp")
    return hbp.load(tmp_path / "hbp")


def test_a_machine_that_keeps_the_world_backs_it_up_itself_every_night(tmp_path, monkeypatch, capsys):
    cfg = _world_pc(tmp_path, monkeypatch)
    home = tmp_path / "hbp"
    assert hbp.machine_backup(cfg) == "me@192.168.1.20:/backups/hbp/machine-worldpc"
    assert "backup-machine" in hbp.role_profiles(cfg) and "backup" not in hbp.role_profiles(cfg)
    files = [p.name for p in hbp.compose_files(cfg)]
    assert "compose.backup-machine.yaml" in files and "compose.backup-world.yaml" not in files
    overlay = (REPO / "deploy" / "compose.backup-machine.yaml").read_text()
    for line in ("world-home:/srv/hbp/backup-sources/world-home:ro", "people-home:/srv/hbp/backup-sources/people-home:ro",
                 "--home-only", 'HBP_BACKUP_VIA: ""'):
        assert line in overlay
    assert "life-home" not in overlay and "record" not in overlay, "only its own: the world's volumes"
    code, ran = _run(tmp_path, monkeypatch, "up")
    out = capsys.readouterr().out
    assert code == 0 and "This machine's world is backed up every night at 05:20" in out and "authorized_keys" in out
    up = next(" ".join(c) for c in ran if " up -d " in " ".join(c) + " ")
    assert "--profile backup-machine" in up
    lines, warn = hbp.data_lines(cfg, home, hbp.Docker(dry=True))
    assert warn and lines[0].startswith("nightly backup of its world: last good backup: none yet")
    if shutil.which("docker") and not subprocess.run(["docker", "compose", "version"], capture_output=True).returncode:
        hbp.render(cfg, home)
        env = {k: v for k, v in os.environ.items() if k != "DOCKER_HOST"}
        done = subprocess.run(hbp.compose(cfg, home, hbp.role_profiles(cfg)) + ["config", "--quiet"],
                              capture_output=True, text=True, env=env, timeout=60)
        assert done.returncode == 0, done.stderr
    # The main machine and a machine without the world back up nothing of their own here.
    assert not hbp.machine_backup(dict(cfg, roles=["all"])) and not hbp.machine_backup(dict(cfg, roles=["gpu"]))


def test_the_world_machines_backup_goes_to_the_house_only_checked_like_the_main_ones(tmp_path, ssh_standins):
    from brain import backup

    sources = tmp_path / "sources"
    (sources / "world-home" / "house").mkdir(parents=True)
    (sources / "world-home" / "house" / "state.json").write_text('{"lamps": "on"}')
    (sources / "people-home").mkdir()
    (sources / "people-home" / "memories.jsonl").write_text('{"Marit": "coffee"}\n')
    (sources / "settings").mkdir()
    (sources / "settings" / "hbp.json").write_text("{}")
    target = backup.Target("", "nas.lan", str(tmp_path / "nas" / "hbp" / "machine-worldpc"))
    outcome = backup.Job(sources, target, tmp_path / "state", log=lambda line: None).run()
    assert outcome["ok"], outcome.get("problem")
    night = tmp_path / "nas" / "hbp" / "machine-worldpc" / outcome["name"]
    assert (night / "people-home" / "memories.jsonl").read_text() == '{"Marit": "coffee"}\n'
    assert outcome["checks"]["record"] == "none here"
    # Never over the internet: a backup machine whose name is off the home network is refused, said as a failed night.
    state = tmp_path / "state2"
    code = backup.main(["nightly", "--sources", str(sources), "--state", str(state), "--to",
                        "me@93.184.216.34:/backups", "--home-only"])
    said = backup.read_status(state)
    assert code == 1 and not said["last_try"]["ok"] and "off the home network" in said["last_try"]["problem"]
    assert backup.off_home("192.168.1.20") == "" and backup.off_home("fd00::1") == ""


def test_the_main_machine_gives_each_machine_its_worlds_backup_and_shows_how_it_went(tmp_path):
    from brain.console import agent as AG

    main, worldpc = tmp_path / "main", tmp_path / "worldpc"
    main.mkdir()
    (main / "hbp.json").write_text(json.dumps({"roles": ["spark"], "backup": {"to": "me@nas.lan:/volume1/hbp/",
                                                                             "at": "05:20", "keep": 30}}))
    assert AG.backup_for(main, "worldpc") == {"to": "me@nas.lan:/volume1/hbp/machine-worldpc", "port": 22,
                                              "at": "05:20", "keep": 30}
    worldpc.mkdir()
    (worldpc / "hbp.json").write_text(json.dumps({"roles": ["world"], "backup": {"to": "", "folder": "/mnt/x"}}))
    here = AG.Here(worldpc, REPO / "hbp")
    assert here.keep_backup(AG.backup_for(main, "worldpc")) is True
    kept = json.loads((worldpc / "hbp.json").read_text())["backup"]
    assert kept["to"] == "me@nas.lan:/volume1/hbp/machine-worldpc" and kept["folder"] == "/mnt/x"
    assert stat.S_IMODE((worldpc / "hbp.json").stat().st_mode) == 0o600
    assert here.keep_backup(AG.backup_for(main, "worldpc")) is False, "unchanged: nothing to apply"
    assert here.keep_backup({"to": "me@nas.lan:/x", "port": 22, "at": "25:99", "keep": 30}) is False, "checked"
    assert here.keep_backup({"to": "--rsh=evil:/x", "port": 22, "at": "05:20", "keep": 30}) is False
    # What it says of it, and what the main machine keeps of that for the console's Data.
    (worldpc / "backup").mkdir()
    (worldpc / "backup" / "key.pub").write_text("ssh-ed25519 AAAA hbp-backup@worldpc\n")
    (worldpc / "backup" / "status.json").write_text(json.dumps({"last_try": {"t": 1.0, "ok": False,
                                                                             "problem": "not let in"}}))
    said = AG.backup_report(worldpc)
    assert said["to"].endswith("machine-worldpc") and said["public"].startswith("ssh-ed25519") and \
        said["last_try"]["ok"] is False
    (main / "agents").mkdir()
    (main / "agents" / "worldpc.key").write_bytes(b"k" * 32)
    door = AG.Door(main, record=lambda step, data: "", log=lambda text: None)
    door._status("worldpc", connected=True, backup=AG._backup_of({"backup": said}), address="192.168.1.30")
    listed = hbp.machine_backups(main)
    assert listed["worldpc"]["public"].startswith("ssh-ed25519") and listed["worldpc"]["address"] == "192.168.1.30"
    assert listed["worldpc"]["last_try"]["problem"] == "not let in"
    # An assignment carries it, and a change of it alone is sent again.
    P = __import__("brain.placement", fromlist=["save"])
    P.save(main, {"brain": {"machine": "main", "mode": "cpu"}, "roles": {}}, by="a test")
    body = door.assignment_for("worldpc")
    assert body["backup"]["to"].endswith("machine-worldpc")


# ------------------------------------------------------------------ M3: a Windows PC, in WSL2
def test_add_on_wsl_says_what_a_windows_pc_still_needs_and_nothing_on_linux(tmp_path, monkeypatch):
    release = tmp_path / "osrelease"
    release.write_text("6.6.87.2-microsoft-standard-WSL2\n")
    systemd = tmp_path / "systemd"
    monkeypatch.setattr(hbp.shutil, "which", lambda name: "/usr/bin/wslinfo" if name == "wslinfo" else None)
    mode = {"value": "nat"}

    def run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, mode["value"] + "\n", "")

    class Desktop(hbp.Docker):
        def __init__(self):
            super().__init__(dry=False)
            self.dry = False

        def output(self, command, check=True):
            return "Docker Desktop\n" if "{{.OperatingSystem}}" in command else ""

    notes = hbp.wsl_notes(Desktop(), release, systemd, run=run)
    text = "\n".join(notes)
    assert "systemd=true" in text and "networkingMode=mirrored" in text and "Docker Engine inside WSL" in text
    assert "Task Scheduler" in text
    systemd.mkdir()
    mode["value"] = "mirrored"
    notes = hbp.wsl_notes(hbp.Docker(dry=True), release, systemd, run=run)
    assert len(notes) == 1 and "Task Scheduler" in notes[0], "all set but WSL's own start with Windows"
    release.write_text("6.8.0-51-generic\n")
    assert hbp.wsl_notes(None, release, systemd, run=run) == [], "on Linux: nothing"
    docs = (REPO / "docs" / "setup.md").read_text()
    assert "**A Windows PC (WSL2).**" in docs and "Set-NetFirewallHyperVVMSetting" in docs


# ------------------------------------------------------------------ I9: the first deployment's guide
def _guide_commands(text: str):
    """Every ``./hbp`` command in a guide: each line of its code blocks (continuations joined, ``&&`` split,
    comments dropped, a ``<placeholder>`` one word) and each in backticks in its prose with an option or more
    (a bare ``./hbp setup`` there names the command, and is only checked to be one)."""
    import re
    import shlex

    found, named = [], []
    for block in re.findall(r"```bash\n(.*?)```", text, re.S):
        for line in block.replace("\\\n", " ").splitlines():
            for part in re.sub(r"<[^<>]*>", "PLACEHOLDER", line).split("&&"):
                words = shlex.split(part, comments=True)
                if words[:1] == ["./hbp"]:
                    found.append(words[1:])
    for inline in re.findall(r"`(\./hbp [^`]+)`", text):
        for part in re.sub(r"<[^<>]*>", "PLACEHOLDER", inline).split("&&"):
            words = shlex.split(part.replace("…", "x"), comments=True)
            if words[:1] == ["./hbp"] and not any(w in ("...", "…") for w in words):
                (found if len(words) > 2 else named).append(words[1:])
    return found, named


def test_every_command_in_the_first_deployment_guide_is_one_hbp_takes():
    text = (REPO / "docs" / "first-deployment.md").read_text()
    commands, named = _guide_commands(text)
    assert len(commands) > 40
    choices = hbp.parser()._subparsers._group_actions[0].choices
    assert all(words[0] in choices for words in named), [w for w in named if w[0] not in choices]
    wrong, parser = [], hbp.parser()
    for words in commands:
        try:
            parser.parse_args(words)
        except SystemExit:
            wrong.append(" ".join(words))
    assert not wrong, f"not ./hbp's options: {wrong}"
    # The goals it must reach: backups, the owner's library, the daily anchor, the laptop with its agent.
    said = [" ".join(w) for w in commands]
    assert any(w.startswith("backup --set-folder") for w in said) and any("--schedule nightly" in w for w in said)
    assert any("--library" in w for w in said) and any(w.startswith("setup anchors --key") for w in said)
    assert any(w.startswith("add laptop") for w in said) and any(w.startswith("add --join") and "--agent" in w
                                                                 for w in said)
    assert not any(w.startswith("pair laptop") for w in said), "pair + setup gpu install no console agent"


def test_the_units_remove_the_link_relay_as_they_stop_where_the_host_python_needs_one(tmp_path, monkeypatch):
    from brain.console import agent as AG
    from brain.console import commands as C

    cfg = _spark_cfg()
    monkeypatch.setattr(AG, "psk_python", lambda: "")
    unit = C.unit_text(hbp, cfg, tmp_path, hbp.Docker(dry=True))
    assert "ExecStopPost=-/usr/bin/env docker rm -f hbp-link-door" in unit
    assert "hbp-link-agent" in C.unit_text(hbp, cfg, tmp_path, hbp.Docker(dry=True), agent=True)
    monkeypatch.setattr(AG, "psk_python", lambda: "/usr/bin/python3.13")
    assert "ExecStopPost" not in C.unit_text(hbp, cfg, tmp_path, hbp.Docker(dry=True)), "no relay to stop"


def test_the_worlds_shader_cache_is_never_kept_in_its_volume():
    """Mesa's CPU renderer compiles shaders for the CPU it runs on: a cache kept in the world's
    volume (its HOME) and read on another CPU, after a move or a host change, crashes Godot with
    "Illegal instruction". The container keeps it in its own /tmp, new at every start, and
    clears one an older world left; the systemd unit keeps it in the runtime folder."""
    script = (REPO / "deploy" / "container" / "world.sh").read_text()
    assert "MESA_SHADER_CACHE_DIR=/tmp/mesa-shader-cache" in script and "export MESA_SHADER_CACHE_DIR" in script
    assert 'rm -rf "$HOME/.cache/mesa_shader_cache"' in script
    assert script.index("MESA_SHADER_CACHE_DIR") < script.index('GODOT="$(')
    unit = (REPO / "deploy" / "systemd" / "hbp-world.service").read_text()
    assert "Environment=MESA_SHADER_CACHE_DIR=%t/hbp-world-mesa" in unit
