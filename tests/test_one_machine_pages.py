"""The world's share and call pages through the door on one machine.

Browsers share a screen and lend a camera from https only, so the door serves the world's
``/share`` and ``/call`` over TLS (``./hbp``'s ``WORLD_SHARE_PORT``). It did so only when the
world ran on its own PC: on one machine, where the world's container runs beside the door, the
door did not relay it, and the world would have refused the door's Docker gateway address as
"not home" anyway. Now the door reaches the world at its own address on the life's network, from
the door's own address there (the life's gateway), and the world believes that one address's
``X-Forwarded-For``, checking each browser as itself: nothing else new is trusted.
"""

from __future__ import annotations

import base64
import contextlib
import importlib.machinery
import importlib.util
import os
import re
import socket
import threading
import time
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml", reason="PyYAML reads the compose files (pip install pyyaml)")

ROOT = Path(__file__).resolve().parents[1]
_loader = importlib.machinery.SourceFileLoader("hbp_one_machine_pages", str(ROOT / "hbp"))
hbp = importlib.util.module_from_spec(importlib.util.spec_from_loader(_loader.name, _loader))
_loader.exec_module(hbp)


def _one_machine(tmp_path) -> dict:
    cfg = hbp.defaults()
    cfg.update(roles=["all"], variant="gpu", nets=hbp.choose_nets([]), _home=str(tmp_path))
    cfg["owner"].update(name="Owner", uid=os.getuid(), gid=os.getgid())
    cfg["spark"].update(world="", address="spark")
    return cfg


def test_the_door_serves_the_share_and_call_pages_on_one_machine_from_the_worlds_life_address(tmp_path):
    cfg = _one_machine(tmp_path)
    life_gw, life_ip = hbp.net_hosts(cfg["nets"]["life"])
    world_ip = hbp.world_life_ip(cfg)
    assert world_ip.endswith(".12") and world_ip not in (life_ip, hbp.progress_ip(cfg), life_gw)
    assert hbp.share_target(cfg) == f"{world_ip}:8800"
    conf = hbp.door_conf(cfg, ["172.18.0.0/16"])
    server = conf[conf.index(f"listen 0.0.0.0:{hbp.WORLD_SHARE_PORT} ssl;"):]
    server = server[:server.index("\n  }")]
    # Over TLS with the door's certificate, from the home network only (Docker's ranges denied), the
    # browser's own address passed on for the world to check.
    assert "ssl_certificate /etc/hbp/tls/cert.pem;" in server and f"proxy_pass http://{world_ip}:8800;" in server
    assert "deny 172.18.0.0/16;" in server and f"deny {cfg['nets']['life']};" in server
    assert server.index("deny 172.18.0.0/16;") < server.index("allow 192.168.0.0/16;") < server.index("deny all;")
    assert "proxy_set_header X-Forwarded-For $remote_addr;" in server
    assert "proxy_set_header Upgrade $http_upgrade;" in server
    # No other relay to the world opens: the life reaches it on their own network, as before.
    assert f"listen {life_gw}:8800" not in conf
    # The world PC's case is as it was; a machine with the world elsewhere and not moved has none.
    split = _one_machine(tmp_path)
    split.update(roles=["spark"])
    split["spark"]["world"] = "worldpc"
    assert hbp.share_target(split) == "worldpc:8800"
    split["spark"]["world"] = ""
    assert hbp.share_target(split) == "" and f":{hbp.WORLD_SHARE_PORT} ssl;" not in hbp.door_conf(split, [])


def test_compose_puts_the_world_at_that_address_and_it_trusts_the_doors_own_address_alone(tmp_path):
    cfg = _one_machine(tmp_path)
    env = hbp.compose_env(cfg, tmp_path)
    life_gw, _ = hbp.net_hosts(cfg["nets"]["life"])
    assert env["HBP_WORLD_LIFE_IP"] == hbp.world_life_ip(cfg) and env["HBP_LIFE_GW"] == life_gw
    assert "compose.all.yaml" in [f.name for f in hbp.compose_files(cfg)]
    alone = yaml.safe_load((ROOT / "deploy" / "compose.all.yaml").read_text())["services"]["world"]
    assert alone["networks"]["life"]["ipv4_address"] == "${HBP_WORLD_LIFE_IP:-10.231.1.12}"
    assert alone["environment"] == {"HBP_TRUSTED_PROXY": "${HBP_LIFE_GW:-10.231.1.1}"}
    # Only on one machine: the world PC's world believes no X-Forwarded-For (its door is the main
    # machine's, seen as itself), and the world's own clients' networks are as they were.
    world = yaml.safe_load((ROOT / "deploy" / "compose.yaml").read_text())["services"]["world"]
    assert "HBP_TRUSTED_PROXY" not in world["environment"]
    assert world["environment"]["HBP_HOME_NETS"] == "${HBP_NET_WORLD:-10.231.5.0/24},${HBP_NET_LIFE:-10.231.1.0/24}"
    # No other service on the life's network is given the world's address.
    for name in ("compose.yaml", "compose.all.yaml"):
        text = (ROOT / "deploy" / name).read_text()
        assert len(re.findall(r"HBP_WORLD_LIFE_IP", text)) == (1 if name == "compose.all.yaml" else 0)


# ------------------------------------------------------------------ the worlds behind the door
#: Loopback stands in for Docker's networks: 127.0.0.0/8 is Docker's, 127.0.0.0/24 the world's own
#: clients' network (the life's), 127.0.0.1 its gateway: the door's own address there.
NOT_HOME, OWN, DOOR = "127.0.0.0/8", "127.0.0.0/24", "127.0.0.1"


def _get(port: int, path: str, source: str, forwarded: str = "") -> int:
    """The status of a plain GET from ``source`` (0: closed without an answer)."""
    with socket.create_connection(("127.0.0.1", port), timeout=10, source_address=(source, 0)) as raw:
        head = f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n"
        if forwarded:
            head += f"X-Forwarded-For: {forwarded}\r\n"
        raw.sendall((head + "\r\n").encode())
        got = b""
        try:
            while b"\r\n" not in got:
                piece = raw.recv(4096)
                if not piece:
                    break
                got += piece
        except ConnectionResetError:
            return 0
    line = got.split(b"\r\n")[0].split()
    return int(line[1]) if len(line) > 1 else 0


def _socket(port: int, source: str, forwarded: str = "") -> bytes:
    """The status line a WebSocket handshake from ``source`` gets (b"": closed)."""
    with socket.create_connection(("127.0.0.1", port), timeout=10, source_address=(source, 0)) as raw:
        key = base64.b64encode(os.urandom(16)).decode()
        head = (f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n")
        if forwarded:
            head += f"X-Forwarded-For: {forwarded}\r\n"
        raw.sendall((head + "\r\n").encode())
        try:
            return raw.recv(4096).split(b"\r\n")[0]
        except ConnectionResetError:
            return b""


def _checks(get, ws) -> None:
    """What both worlds answer: the door's address with a home browser's address is that browser;
    without one, or naming one of Docker's, it is not home; anyone else's header is not believed."""
    assert get("/call", DOOR, "192.168.1.20") == 200 and get("/share", DOOR, "10.0.0.5") == 200
    assert get("/call", DOOR) in (0, 403)                          # the door's address alone: not home
    assert get("/call", DOOR, "127.0.1.5") in (0, 403)              # a browser in Docker's ranges: not home
    assert get("/call", DOOR, "8.8.8.8") in (0, 403)
    assert get("/call", "127.0.1.5", "192.168.1.20") in (0, 403)     # not the door: its header is not believed
    assert get("/call", "127.0.0.2") == 200                          # the world's own clients: as before
    assert ws(DOOR, "192.168.1.20").endswith(b"101 Switching Protocols")
    assert ws(DOOR) in (b"", b"HTTP/1.1 403 Forbidden") and ws("127.0.1.5", "192.168.1.20") in (
        b"", b"HTTP/1.1 403 Forbidden")


@contextlib.contextmanager
def _python_world(monkeypatch):
    import uvicorn

    from test_world_server import ADMIN, BEING, _free_port
    from world.home_network import uvicorn_proxy_options
    from world.server import create_app
    from world.world import World

    monkeypatch.setenv("HBP_NOT_HOME", NOT_HOME)
    monkeypatch.setenv("HBP_HOME_NETS", OWN)
    monkeypatch.setenv("HBP_TRUSTED_PROXY", DOOR)
    port = _free_port()
    app = create_app(World(seed=0, start="12:00", people=False), "realtime", 4.0, admin_token=ADMIN,
                     being_token=BEING)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning",
                                           **uvicorn_proxy_options()))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 15
    while not server.started and time.time() < deadline:
        time.sleep(0.02)
    try:
        yield port
    finally:
        server.should_exit = True
        thread.join(10)


def test_the_reference_world_takes_the_browser_the_door_names_and_no_one_elses(monkeypatch):
    with _python_world(monkeypatch) as port:
        _checks(lambda path, source, forwarded="": _get(port, path, source, forwarded),
                lambda source, forwarded="": _socket(port, source, forwarded))


def test_the_godot_worlds_door_takes_the_browser_the_door_names_and_no_one_elses(monkeypatch):
    from test_realistic_world import GODOT, GodotWorld

    if GODOT is None:
        pytest.skip("no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")
    monkeypatch.setenv("HBP_NOT_HOME", NOT_HOME)
    monkeypatch.setenv("HBP_HOME_NETS", OWN)
    monkeypatch.setenv("HBP_TRUSTED_PROXY", DOOR)
    world = GodotWorld(extra=["--no-people"])
    try:
        _checks(lambda path, source, forwarded="": _get(world.port, path, source, forwarded),
                lambda source, forwarded="": _socket(world.port, source, forwarded))
        out = world.output()
    finally:
        world.close()
    assert "SCRIPT ERROR" not in out, out[-3000:]
    monkeypatch.setenv("HBP_TRUSTED_PROXY", "10.231.1.0/24")       # one address, never a range
    with pytest.raises(RuntimeError) as stopped:
        GodotWorld(extra=["--no-people"])
    assert "HBP_TRUSTED_PROXY" in str(stopped.value)
