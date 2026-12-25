"""Its computer's gateway on another PC (docs/computer.md, "Where it runs";
``world/web_remote.py``): the life's computer client asks the Spark's web relay on the
gateway's own socket, the relay strips the names and asks the gateway PC over TLS 1.3 with a
pre-shared key, and the gateway PC answers the Spark's address alone. Everything on loopback:
the "Spark" and anyone else are 127.0.0.x addresses of this machine, the web and SearXNG are
the fakes of tests/test_computer.py."""

from __future__ import annotations

import json
import os
import socket
import ssl
import subprocess
import sys
import time
from pathlib import Path

import pytest

from test_computer import (RESOLVE, Capture, FakeSearx, FakeWeb, _name_files, _resolver, _url,  # noqa: F401
                           servers)
from world.web_gateway import Gateway, GatewayServer, WebClient, answer, load_config
from world.web_remote import (GATEWAY_PORT, RemoteGateway, RemoteServer, key_text, load_key, new_key, probe,
                              split_address)

pytest.importorskip("ssl")
if not getattr(ssl, "HAS_PSK", False) or not hasattr(ssl.SSLContext, "set_psk_server_callback"):
    pytest.skip("this Python has no TLS pre-shared keys (3.13+ with OpenSSL)", allow_module_level=True)

REPO = Path(__file__).resolve().parents[1]
ME = os.getuid()
SPARK = "127.0.0.2"                      # the Spark, as the gateway PC sees it
STRANGER = "127.0.0.3"                   # anyone else in the house


def _key(folder: Path, identity: str = "", key: bytes = b"") -> Path:
    made = new_key()
    path = folder / "gateway.key"
    path.write_text(key_text(identity or made[0], key or made[1]))
    os.chmod(path, 0o600)
    return path


def _from(source: str):
    """Connections made from ``source`` (a loopback address standing for a machine of the house)."""
    def connect(where, timeout):
        conn = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        conn.settimeout(timeout)
        conn.bind((source, 0))
        conn.connect(where)
        return conn
    return connect


def _gateway_pc(servers, tmp_path: Path, key: Path, allow=(SPARK,), **config) -> RemoteServer:
    """The gateway PC: the gateway's rules (the fake web reached through the test's resolver),
    its minimal log, listening for the Spark alone."""
    settings = {"searxng": f"http://127.0.0.1:{servers.searx}", "ports": None, "timeout": 5.0,
                "blocklist": [str(REPO / "world" / "web-blocklist.txt")], "audit_detail": "minimal",
                "audit_log": str(tmp_path / "gatewaypc.jsonl"), **config}
    gateway = Gateway(settings, resolver=_resolver(RESOLVE), allow=["127.0.0.1/32"], log=lambda text: None)
    logged = []
    server = RemoteServer(gateway, "127.0.0.1:0", key, allow, log=logged.append)
    server.logged = logged
    return server.start()


def _relay(tmp_path: Path, port: int, key: Path, source: str = SPARK, **config) -> RemoteGateway:
    """The Spark's web relay: the names here, the look-ups on the gateway PC."""
    settings = {"remote": f"127.0.0.1:{port}", "remote_key": str(key), "audit_log": str(tmp_path / "spark.jsonl"),
                "blocklist": [str(REPO / "world" / "web-blocklist.txt")], "ports": None, **config}
    return RemoteGateway(settings, connect=_from(source), log=lambda text: None)


def _until(condition, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition() and time.monotonic() < deadline:
        time.sleep(0.02)


def _socket(tmp_path: Path) -> Path:
    path = tmp_path / "w.sock"
    if len(os.fsencode(str(path))) > 100:
        pytest.skip("the temporary folder's path is too long for a Unix socket")
    return path


def test_the_lifes_computer_looks_things_up_on_the_gateway_pc(servers, tmp_path):
    """The life's own client (brain/agency/computer.py, unchanged) on the gateway's socket: the
    look-up asked on a thread of its own, the names stripped on the Spark before anything leaves
    it, the answer from the gateway PC, the web row sealed as ever; the gateway PC's log keeps
    no query, no address and no host."""
    from brain.agency.computer import Computer
    from brain.research.record import ResearchRecord, rows, verify

    registry, household, extra = _name_files(tmp_path)
    key = _key(tmp_path)
    pc = _gateway_pc(servers, tmp_path, key)
    asked_there = []
    real_search, real_open = pc.gateway.search, pc.gateway.open
    pc.gateway.search = lambda query, page=1, who="": (asked_there.append(query), real_search(query, page, who))[1]
    pc.gateway.open = lambda url, who="": (asked_there.append(url), real_open(url, who))[1]
    relay = _relay(tmp_path, pc.port, key, names=[str(registry), str(household), str(extra)])
    server = GatewayServer(relay, _socket(tmp_path), life_uids=[ME], log=lambda text: None).start()
    record = ResearchRecord(tmp_path / "research")
    try:
        computer = Computer(WebClient(_socket(tmp_path), timeout=30.0), research=Capture(record),
                            log=lambda text: None)
        computer.at = True
        FakeSearx.asked.clear()
        began = time.monotonic()
        said = computer.look_up("what does Anna Berg like, ask her at anna@example.org")
        assert time.monotonic() - began < 1.0 and "is looking up" in said       # asynchronous, as ever
        computer.wait(20.0)
        page = computer.take_page()
        assert page and page["title"].startswith("Search: what does someone like")
        # What left the Spark, what the gateway PC was asked and what SearXNG was asked: no name, no email.
        assert asked_there == ["what does someone like, ask her at an email address"]
        assert FakeSearx.asked[-1]["q"] == asked_there[0] and FakeSearx.asked[-1]["safesearch"] == "2"
        said = computer.open_page(_url(servers, "/page?who=Marit"))
        computer.wait(20.0)
        page = computer.take_page()
        assert page["title"] == "Clouds & Rain" and "Marit" not in asked_there[-1]
        assert not any("Marit" in path for path, _ in FakeWeb.seen)
        # Two look-ups and one status (the client's hello; the relay keeps it a while): nothing refused.
        assert pc.refused == 0 and pc.failed == 0 and pc.answered == 3
    finally:
        server.stop()
        pc.stop()
        record.close()
    assert verify(tmp_path / "research").ok
    web = [r for r in rows(tmp_path / "research") if r["kind"] == "web"]
    assert [r["data"]["op"] for r in web] == ["search", "open"]
    assert web[0]["data"]["sanitised"] is True and web[0]["data"]["removed"] == {"names": 1, "emails": 1}
    assert "query" in web[0]["salt"] and "url" in web[1]["salt"]                    # sealed, as ever
    assert web[0]["data"]["results"] == 2 and web[1]["data"]["sanitised"] is True
    # The Spark's audit log, as before: what left the house.
    spark = [json.loads(line) for line in (tmp_path / "spark.jsonl").read_text().splitlines()]
    assert spark[0]["query"] == asked_there[0] and spark[0]["who"] == f"life:{ME}"
    # The gateway PC's: when and what kind, never what.
    text = (tmp_path / "gatewaypc.jsonl").read_text()
    kept = [json.loads(line) for line in text.splitlines()]
    assert [(k["op"], k["who"]) for k in kept] == [("search", "spark-life"), ("open", "spark-life")]
    for word in ("someone", "email", "clouds", "web.test", "/page", "Clouds", "Anna", "Marit"):
        assert word not in text
    assert all(set(k) <= {"t", "who", "op", "refused", "code", "chars", "count", "sanitised", "removed"} for k in kept)
    assert not any("web.test" in line or "someone" in line for line in pc.logged)


def test_the_gateway_pc_answers_the_spark_alone_before_reading_a_byte(servers, tmp_path):
    key = _key(tmp_path)
    pc = _gateway_pc(servers, tmp_path, key)
    try:
        # Anyone else in the house, with the right key: closed before the handshake.
        stranger = _relay(tmp_path, pc.port, key, source=STRANGER)
        result = stranger.search("clouds")
        assert result["refused"] is True and result["code"] == "unauthenticated"
        assert pc.refused == 1 and pc.failed == 0 and pc.answered == 0       # nothing read, no handshake tried
        assert any(f"refused a connection from {STRANGER}" in line for line in pc.logged)
        # A raw connection from another address: what it sends is never read.
        raw = _from("127.0.0.1")(("127.0.0.1", pc.port), 5.0)
        try:
            raw.sendall(b'\x00\x00\x00\x0f{"op":"status"}')
            assert raw.recv(64) == b""
        except (ConnectionResetError, BrokenPipeError):
            pass                                                         # closed with our bytes unread
        finally:
            raw.close()
        assert pc.refused == 2 and pc.answered == 0
        # The Spark itself, with the key: answered.
        assert _relay(tmp_path, pc.port, key).search("clouds")["count"] == 2
        assert pc.answered == 1
    finally:
        pc.stop()


def test_without_the_key_nothing_is_answered_and_a_new_pairing_needs_no_restart(servers, tmp_path):
    there, here = tmp_path / "gatewaypc", tmp_path / "spark"
    there.mkdir()
    here.mkdir()
    identity, secret = new_key()
    pc = _gateway_pc(servers, tmp_path, _key(there, identity, secret))
    try:
        for wrong in (_key(here, identity, os.urandom(32)), _key(here, "hbp-spark-other", secret)):
            result = _relay(tmp_path, pc.port, wrong).search("clouds")
            assert result["refused"] is True and result["code"] == "unauthenticated"
            assert "did not let this house in" in result["reason"]
        _until(lambda: pc.failed == 2)
        assert pc.failed == 2 and pc.answered == 0 and pc.refused == 0
        assert _relay(tmp_path, pc.port, _key(here, identity, secret)).search("clouds")["refused"] is False
        # ./hbp pair gateway --new on the Spark, then --join on the gateway PC: both files change,
        # neither process restarts.
        identity2, secret2 = new_key()
        _key(there, identity2, secret2)
        old = _relay(tmp_path, pc.port, here / "gateway.key").search("clouds")
        assert old["refused"] is True and old["code"] == "unauthenticated"
        _key(here, identity2, secret2)
        assert _relay(tmp_path, pc.port, here / "gateway.key").search("clouds")["refused"] is False
    finally:
        pc.stop()
    # A gateway PC without its key does not start.
    (there / "gateway.key").write_text("")
    with pytest.raises(ValueError, match="no gateway key"):
        RemoteServer(Gateway({}), "127.0.0.1:0", there / "gateway.key", [SPARK])
    with pytest.raises(ValueError, match="no address may ask"):
        RemoteServer(Gateway({}), "127.0.0.1:0", here / "gateway.key", [])


def test_the_relay_refuses_the_house_and_the_owners_blocklist_before_anything_leaves(servers, tmp_path):
    key = _key(tmp_path)
    pc = _gateway_pc(servers, tmp_path, key)
    calls = []
    blocklist = tmp_path / "web-blocklist.txt"
    blocklist.write_text("other.test\n")
    relay = _relay(tmp_path, pc.port, key, blocklist=[str(REPO / "world" / "web-blocklist.txt"), str(blocklist)])
    real = relay.connect
    relay.connect = lambda where, timeout: (calls.append(where), real(where, timeout))[1]
    try:
        for address, code in (("http://192.168.1.1/", "private"), ("http://[::1]:8080/", "private"),
                              ("https://other.test/rain", "blocked"), ("ftp://example.org/", "scheme"),
                              ("http://user:pw@example.org/", "credentials")):
            result = relay.open(address)
            assert result["refused"] is True and result["code"] == code, (address, result)
        assert calls == []                                             # none of these left the Spark
        relay.ports = {80, 443, 8080, 8443}                            # the web ports, as by default
        assert relay.open("http://example.org:22/")["code"] == "port" and calls == []
        relay.ports = None
        # The owner's blocklist here drops search results too (the gateway PC has its own).
        FakeSearx.asked.clear()
        found = relay.search("rain")
        assert found["count"] == 2 and calls and [r["n"] for r in found["results"]] == [1, 2]
        blocklist.write_text("web.test\n")
        assert relay.search("rain")["count"] == 0
    finally:
        pc.stop()
    # A page the gateway PC reached by a redirect onto a site blocked here: refused, its text dropped.
    blocklist.write_text("other.test\n")
    relay._ask = lambda op, who="life", key=None, **asked: {
        "op": "open", "url": "https://other.test/landing", "title": "Landing", "text": "words", "chars": 5,
        "sha256": "0" * 64, "links": [], "refused": False, "sanitised": False}
    landed = relay.open("https://example.org/go")
    assert landed["refused"] is True and landed["code"] == "blocked" and "text" not in landed


def test_a_gateway_pc_that_does_not_answer_is_a_refusal_the_life_reads(tmp_path):
    from brain.agency.computer import Computer

    key = _key(tmp_path)
    closed = socket.socket()
    closed.bind(("127.0.0.1", 0))
    port = closed.getsockname()[1]
    closed.close()                                                     # nothing listens there
    relay = _relay(tmp_path, port, key)
    result = relay.search("clouds")
    assert result["refused"] is True and result["code"] == "connection"
    assert result["reason"].startswith("its computer's connection is down: the gateway PC")
    status = relay.status()
    assert status["reachable"] is False and status["safe_search"] is None and status["names"] == 0
    server = GatewayServer(relay, _socket(tmp_path), life_uids=[ME], log=lambda text: None).start()
    try:
        computer = Computer(WebClient(_socket(tmp_path), timeout=20.0), log=lambda text: None)
        computer.at = True
        computer.look_up("clouds")
        said = computer.wait(20.0)
        assert said and said[0].startswith("your computer could not search: its computer's connection is down")
    finally:
        server.stop()


def test_the_gateway_pcs_log_keeps_no_query_even_when_a_look_up_fails(tmp_path):
    class Broken:
        minimal = True

        def status(self):
            return {}

        def search(self, query, page=1, who=""):
            raise RuntimeError(f"could not reach https://search.example/?q={query}")

    logged = []
    reply = answer(Broken(), {"op": "search", "query": "Anna Berg's address"}, "spark-life", {}, logged.append)
    assert reply["ok"] is False and logged == ["[web] search failed: RuntimeError"]
    Broken.minimal = False
    answer(Broken(), {"op": "search", "query": "clouds"}, "life:1", {}, logged.append)
    assert "q=clouds" in logged[-1]                                       # the Spark's own log, as before
    gateway = Gateway({"audit_log": str(tmp_path / "a.jsonl"), "audit_detail": "minimal"}, log=lambda t: None)
    gateway._done({"op": "open", "url": "https://example.org/secret", "refused": True, "code": "private",
                   "reason": "example.org leads to 10.0.0.1", "sha256": "0" * 64}, "spark-life")
    entry = json.loads((tmp_path / "a.jsonl").read_text())
    assert entry == {"t": entry["t"], "who": "spark-life", "op": "open", "refused": True, "code": "private"}
    with pytest.raises(ValueError, match="audit_detail"):
        Gateway({"audit_detail": "some"})


def test_system_check_and_the_probe_see_the_gateway_pc_through_the_relay(servers, tmp_path):
    import system_check

    key = _key(tmp_path)
    pc = _gateway_pc(servers, tmp_path, key)
    relay = _relay(tmp_path, pc.port, key)
    server = GatewayServer(relay, _socket(tmp_path), life_uids=[5001], admin_uids=[ME],
                           log=lambda text: None).start()
    try:
        checklist = system_check.Checklist()
        system_check.check_web(checklist, str(_socket(tmp_path)), unit_dir=tmp_path)
        states = {c.name: (c.state, c.detail) for c in checklist.checks}
        assert states["web gateway"][0] == "ok" and f"gateway PC at 127.0.0.1:{pc.port}" in states["web gateway"][1]
        assert states["web: private"][0] == "ok" and states["searxng"][0] == "ok"
        verdict = probe({**relay.config}, connect=_from(SPARK))
        assert verdict["reachable"] and verdict["authenticated"] and verdict["wrong_key_refused"] is True
        assert verdict["status"]["safe_search"] == "strict"
        assert probe({**relay.config}, connect=_from(STRANGER))["authenticated"] is False
    finally:
        server.stop()
        pc.stop()
    checklist = system_check.Checklist()
    relay = _relay(tmp_path, pc.port, key)                       # a later check: the gateway PC is down
    down = GatewayServer(relay, _socket(tmp_path), life_uids=[5001], admin_uids=[ME], log=lambda text: None).start()
    try:
        system_check.check_web(checklist, str(_socket(tmp_path)), unit_dir=tmp_path)
    finally:
        down.stop()
    assert checklist.checks[0].state == "fail" and "NOT reached" in checklist.checks[0].detail


def test_the_settings_and_addresses_it_reads(tmp_path):
    assert split_address("gpupc") == ("gpupc", GATEWAY_PORT)
    assert split_address("gpupc:4000") == ("gpupc", 4000)
    assert split_address("[fd00::5]:4000") == ("fd00::5", 4000) and split_address("[fd00::5]") == ("fd00::5", 47480)
    toml = tmp_path / "gw.toml"
    toml.write_text('listen = "0.0.0.0:47480"\nlisten_key = "/etc/hbp/gateway.key"\nlisten_from = "192.168.1.10"\n'
                    'audit_detail = "minimal"\nremote = ""\nremote_key = ""\n')
    config = load_config(toml)
    assert config["listen_from"] == ["192.168.1.10"] and config["audit_detail"] == "minimal"
    path = _key(tmp_path)
    identity, secret = load_key(path)
    assert identity.startswith("hbp-spark-") and len(secret) == 32
    with pytest.raises(ValueError):
        RemoteGateway({"remote": "", "remote_key": str(path)})


def test_the_gateway_serves_the_spark_and_the_relay_serves_the_life_as_processes(servers, tmp_path):
    """python -m world.web_gateway serve, twice, as the containers run it: on the gateway PC with
    listen (its socket for its owner), on the Spark with remote (the life's socket)."""
    key = _key(tmp_path)
    probe_port = socket.socket()
    probe_port.bind(("127.0.0.1", 0))
    port = probe_port.getsockname()[1]
    probe_port.close()
    there = tmp_path / "there.toml"
    there.write_text(f'socket = "{tmp_path / "pc.sock"}"\nlife_user = []\nadmin_user = ["{ME}"]\n'
                     f'searxng = "http://127.0.0.1:{servers.searx}"\naudit_detail = "minimal"\n'
                     f'audit_log = "{tmp_path / "pc.jsonl"}"\nlisten = "127.0.0.1:{port}"\n'
                     f'listen_key = "{key}"\nlisten_from = ["127.0.0.1"]\nnames = []\n')
    here = tmp_path / "here.toml"
    here.write_text(f'socket = "{_socket(tmp_path)}"\nlife_user = ["{ME}"]\nadmin_user = []\n'
                    f'remote = "127.0.0.1:{port}"\nremote_key = "{key}"\nnames = []\n'
                    f'audit_log = "{tmp_path / "spark.jsonl"}"\n')
    if len(os.fsencode(str(tmp_path / "pc.sock"))) > 100:
        pytest.skip("the temporary folder's path is too long for a Unix socket")
    env = {**os.environ, "PYTHONPATH": str(REPO)}
    started = [subprocess.Popen([sys.executable, "-m", "world.web_gateway", "serve", "--config", str(path)],
                                cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
               for path in (there, here)]
    try:
        client = WebClient(_socket(tmp_path), timeout=20.0)
        for _ in range(100):
            if _socket(tmp_path).exists() and (tmp_path / "pc.sock").exists():
                break
            time.sleep(0.1)
        hello = client.hello()
        assert hello["reachable"] is True and hello["remote"] == f"127.0.0.1:{port}"
        assert client.search("clouds")["count"] == 2
        assert "query" not in (tmp_path / "pc.jsonl").read_text()
    finally:
        for process in started:
            process.terminate()
        said = [process.communicate(timeout=20)[0] for process in started]
    assert "answering the Spark (127.0.0.1)" in said[0] and "audit: minimal" in said[0]
    assert f"the look-ups themselves on the gateway PC at 127.0.0.1:{port}" in said[1]
    assert "clouds" not in said[0]
