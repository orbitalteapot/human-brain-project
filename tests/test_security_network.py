"""Security: the home network, as the code checks it.

``world/home_network.py`` decides what is "home": the addresses a server answers and the
addresses the people's models may be reached at. Here: only the home ranges count (not
the documentation, benchmarking, reserved or IPv6 transition ranges Python's
``is_private`` also counts, nor a fake-IP proxy's ``198.18.0.0/15``); a name is checked
at the moment of connecting, against the very address connected to (DNS rebinding cannot
pass the check with one address and connect to another); a request that names an internet
name as its ``Host`` (DNS rebinding of a browser) or comes from another site's page is
refused by the reference world and the library; and the library serves sound at sane
rates only. Loopback only: nothing here leaves the machine.
"""

from __future__ import annotations

import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import numpy as np
import pytest

from world.home_network import (IsolationError, check_url, home_connection, home_network, opener,
                                private_address, same_origin, trusted_host)


# ------------------------------------------------------------------ ranges --
@pytest.mark.parametrize("address", [
    "10.1.2.3", "172.16.0.1", "172.31.255.254", "192.168.1.20", "127.0.0.1", "169.254.3.4",
    "100.64.0.1", "100.127.255.254", "::1", "fd7a:115c:a1e0::1", "fc00::5", "fe80::1", "fe80::1%eth0",
    "::ffff:192.168.0.2", "[::1]"])
def test_home_addresses(address):
    assert private_address(address)


@pytest.mark.parametrize("address", [
    "8.8.8.8", "203.0.113.5", "198.51.100.7", "192.0.2.1",         # documentation (TEST-NET 1-3)
    "198.18.0.1", "198.19.255.1",                                  # benchmarking: fake-IP proxies
    "240.0.0.1", "255.255.255.255", "0.1.2.3", "0.0.0.0", "192.0.0.8",
    "172.32.0.1", "100.128.0.1", "11.0.0.1",
    "2001:db8::1", "2001::1", "2002:c0a8:101::1", "64:ff9b::c0a8:101", "64:ff9b:1::1",
    "100::1", "fec0::1", "::", "::ffff:8.8.8.8", "::ffff:203.0.113.5", "::192.168.1.1",
    "", "localhost", "x"])
def test_not_home_addresses(address):
    assert not private_address(address)


def test_a_name_resolving_to_a_fake_ip_is_not_home(monkeypatch):
    """A fake-IP proxy answers every name with 198.18.x.y and carries the connection to the
    internet: the name is not on the home network."""
    monkeypatch.setattr(socket, "getaddrinfo", lambda host, *a, **k: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("198.18.0.7", 80))])
    with pytest.raises(IsolationError):
        check_url("http://api.example.com/v1")
    assert not home_network("http://api.example.com/v1")[0]


# ------------------------------------------------------------- the opener --
class _Answer(BaseHTTPRequestHandler):
    def do_GET(self):  # noqa: N802
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"ok")

    def log_message(self, *args):
        pass


@pytest.fixture
def local_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Answer)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_address[1]
    server.shutdown()
    server.server_close()


def test_the_opener_connects_only_where_it_checked(monkeypatch, local_server):
    """DNS rebinding: a name that answered the check with a home address answers the
    connection with an internet one. The opener resolves once, at the connection, and
    refuses before connecting."""
    real = socket.getaddrinfo
    answers = {"phone.lan": "127.0.0.1"}

    def resolve(host, *args, **kwargs):
        if host in answers:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (answers[host], args[0] if args else 80))]
        return real(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    url = f"http://phone.lan:{local_server}/"
    assert check_url(url) == url
    with opener().open(url, timeout=5) as response:
        assert response.read() == b"ok"
    answers["phone.lan"] = "93.184.216.34"                      # the name now points outside
    connected = []
    monkeypatch.setattr(socket.socket, "connect", lambda self, where: connected.append(where))
    with pytest.raises(IsolationError):
        opener().open(url, timeout=5)
    assert connected == []                                      # refused before any connection
    with pytest.raises(IsolationError):
        home_connection(("phone.lan", 80))


def test_the_opener_refuses_internet_literals_without_connecting(monkeypatch):
    connected = []
    monkeypatch.setattr(socket.socket, "connect", lambda self, where: connected.append(where))
    for url in ("http://8.8.8.8/v1/models", "https://1.1.1.1/", "http://198.18.0.1/", "http://[2001:db8::1]/"):
        with pytest.raises(IsolationError):
            opener().open(url, timeout=2)
    assert connected == []


# ------------------------------------------------------ Host and Origin --
@pytest.mark.parametrize("header, trusted", [
    (None, True), ("", True), ("192.168.1.40:8300", True), ("127.0.0.1", True), ("[::1]:8800", True),
    ("[fe80::1%25eth0]:80", True), ("spark", True), ("gpu-pc:8300", True), ("spark.local", True),
    ("spark.lan:8090", True), ("nas.home.arpa", True), ("spark.tail1234.ts.net", True),
    ("localhost:8090", True), ("evil.example.com", False), ("evil.example.com:8300", False),
    ("8.8.8.8:8300", False), ("203.0.113.5", False), ("rebind.attacker.net:8090", False),
    ("192.168.1.40.nip.io", False)])
def test_a_host_header_must_name_this_machine_the_home_networks_way(header, trusted, monkeypatch):
    monkeypatch.delenv("HBP_HOME_NAMES", raising=False)
    assert trusted_host(header) is trusted


def test_names_the_owner_adds_are_trusted(monkeypatch):
    monkeypatch.setenv("HBP_HOME_NAMES", "brain.example.org, nas.example.org")
    assert trusted_host("brain.example.org:8090") and trusted_host("NAS.example.org")
    assert not trusted_host("other.example.org")


def test_same_origin():
    assert same_origin(None, "192.168.1.5:8800") and same_origin("", "x")
    assert same_origin("http://192.168.1.5:8800", "192.168.1.5:8800")
    assert not same_origin("http://evil.example.com", "192.168.1.5:8800")
    assert not same_origin("null", "192.168.1.5:8800")
    assert not same_origin("http://192.168.1.5:8801", "192.168.1.5:8800")


# ------------------------------------------------------ the reference world --
def test_the_reference_world_answers_the_home_network_and_its_own_page_only(monkeypatch):
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    from world.server import create_app
    from world.world import World

    monkeypatch.delenv("HBP_HOME_NAMES", raising=False)
    app = create_app(World(seed=0, start="12:00", people=False), admin_token="o" * 48)
    home = TestClient(app, client=("192.168.1.20", 4000), base_url="http://192.168.1.10:8800")
    assert home.get("/api/map").status_code == 200
    assert TestClient(app, client=("8.8.8.8", 4000)).get("/api/map").status_code == 403
    assert TestClient(app, client=("203.0.113.9", 4000)).get("/api/state").status_code == 403
    rebound = TestClient(app, client=("192.168.1.20", 4000), base_url="http://rebind.attacker.net:8800")
    assert rebound.get("/api/state").status_code == 403
    # A page from another site cannot open the world's socket (browsers apply no
    # same-origin rule to WebSockets): it could join as the being, or speak as anyone.
    with pytest.raises(WebSocketDisconnect):
        with home.websocket_connect("/ws", headers={"Origin": "http://evil.example.com"}) as ws:
            ws.send_json({"type": "join", "name": "Ada", "kind": "visitor"})
            ws.receive_json()
    with pytest.raises(WebSocketDisconnect):
        with TestClient(app, client=("8.8.8.8", 1)).websocket_connect("/ws") as ws:
            ws.receive_json()
    # Its own page (same origin) and programs (no Origin) are answered. (The test client
    # names the server "testserver" in a socket's Host, whatever the base URL.)
    for headers in ({"Origin": "http://testserver"}, {}):
        with home.websocket_connect("/ws", headers=headers) as ws:
            ws.send_json({"type": "join", "name": "Visitor", "kind": "visitor", "token": "o" * 48})
            assert ws.receive_json()["type"] == "joined"
            ws.send_json({"type": "leave"})


# ------------------------------------------------------------- the library --
def test_the_library_bounds_its_sound_and_refuses_rebinding(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from world.library import private_address as library_home
    from world.library import router

    monkeypatch.delenv("HBP_HOME_NAMES", raising=False)
    asked = []
    item = SimpleNamespace(kind="music", path=None, to_dict=lambda root: {})

    def audio(item_id, t, seconds, rate, channels):
        asked.append((seconds, rate, channels))
        return np.zeros(4, np.int16)

    library = SimpleNamespace(get=lambda item_id: item, audio=audio, catalogue=lambda kind=None: [], root=None)
    app = FastAPI()
    app.include_router(router(library))
    client = TestClient(app, client=("192.168.1.20", 1), base_url="http://192.168.1.10:8810")
    for rate, seconds in ((1_000_000_000, 30.0), (200_000_000, 1e9), (-5, -1.0), (22050, 2.0)):
        assert client.get("/music/m1/audio", params={"rate": rate, "seconds": seconds}).status_code == 200
    assert asked == [(30.0, 48000, 1), (30.0, 48000, 1), (0.0, 8000, 1), (2.0, 22050, 1)]
    rebound = TestClient(app, client=("192.168.1.20", 1), base_url="http://rebind.attacker.net:8810")
    assert rebound.get("/catalogue").status_code == 403
    assert TestClient(app, client=("198.18.0.1", 1)).get("/catalogue").status_code == 403
    assert library_home("testclient") and library_home("10.0.0.5") and not library_home("203.0.113.1")
