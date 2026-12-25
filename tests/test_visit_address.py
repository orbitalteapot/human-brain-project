"""The visit client's addresses (``world/realistic/scripts/address.gd``).

A host name shorter than four letters (``--visit pc:8800``, ``--research http://vm:8080``)
used to fail: Godot's HTTP client refuses such a host (HTTPClient's ``HOST_MIN_LEN``, "the
call could not be made (error 25)", ``docs/rehearsal.md``), and ``--visit wsbox:8800`` was
read as if ``ws`` were its scheme. Under Godot headless (``tests/godot_address_checks.gd``)
these hold:

* addresses split into scheme, host, port and path whatever their host: short, long, an
  IPv6 address in brackets or bare, with or without a scheme, port or path; a port that is
  not a port, or a bracket left open, is said to be wrong;
* the world's WebSocket address is ``ws://host:port/ws`` for each of them;
* an HTTP request to a short name goes to the address it resolves to, with the name (and
  port) in its Host header, an https certificate still checked against the name; a long
  name or an address goes as it is; a name that does not resolve is said so;
* a real request to "pc" (the test's own table: 127.0.0.1) reaches a stand-in server with
  one Host header, ``pc:<port>``, where Godot's own client given the name fails.

Skipped without a Godot 4.3+ binary (``GODOT_BIN``).
"""

from __future__ import annotations

import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


def _server():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):                                     # noqa: N802
            seen.append((self.path, self.headers.get_all("Host")))
            body = b"heard"
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


def test_short_host_names_reach_their_address_with_their_name():
    from test_realistic_world import GODOT, PROJECT

    if GODOT is None:
        pytest.skip("no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")
    server, seen = _server()
    port = server.server_address[1]
    try:
        done = subprocess.run([GODOT, "--headless", "--path", str(PROJECT), "--script",
                               str(Path(__file__).with_name("godot_address_checks.gd")), "--", str(port)],
                              capture_output=True, text=True, timeout=120)
    finally:
        server.shutdown()
        server.server_close()
    said = done.stdout + done.stderr
    assert "SCRIPT ERROR" not in said and "Parse Error" not in said, said[-3000:]
    line = next((x for x in done.stdout.splitlines() if x.startswith("CHECKS ")), None)
    assert line is not None, said[-3000:]
    out = json.loads(line[len("CHECKS "):])
    assert "error" not in out, out

    splits = out["splits"]
    assert splits["pc:8800"] == ["ws", "pc", 8800, "", False]
    assert splits["pc"] == ["ws", "pc", 8800, "", False]
    assert splits["ws://pc:8800/ws"] == ["ws", "pc", 8800, "/ws", False]
    assert splits["wsbox:8800"] == ["ws", "wsbox", 8800, "", False]           # a host, not a scheme
    assert splits["worldpc:8800/ws"] == ["ws", "worldpc", 8800, "/ws", False]
    assert splits["[fd00::5]:8800"] == ["ws", "fd00::5", 8800, "", False]
    assert splits["fd00::5"] == ["ws", "fd00::5", 8800, "", False]
    assert splits["http://vm:8080"] == ["http", "vm", 8080, "", False]
    assert splits["https://dgx/api"] == ["https", "dgx", 8800, "/api", False]
    assert splits["HTTP://Spark:8080/"] == ["http", "Spark", 8080, "/", False]
    assert splits["pc:http"][4] is True and splits["[::1"][4] is True        # said to be wrong

    assert out["websockets"] == {
        "pc:8800": "ws://pc:8800/ws", "pc": "ws://pc:8800/ws", "wsbox:8800": "ws://wsbox:8800/ws",
        "ws://pc:8800/ws": "ws://pc:8800/ws", "wss://world.lan": "wss://world.lan:8800/ws",
        "[fd00::5]": "ws://[fd00::5]:8800/ws", "http://pc:9000/": "ws://pc:9000/ws",
        "192.168.1.20:8801": "ws://192.168.1.20:8801/ws"}

    targets = out["targets"]
    assert targets["http://vm:8080"] == ["http://192.168.1.30:8080", ["Host: vm:8080"], "", "192.168.1.30", ""]
    assert targets["http://vm/api/x"] == ["http://192.168.1.30:80/api/x", ["Host: vm"], "", "192.168.1.30", ""]
    assert targets["https://pc:8443/a"] == ["https://127.0.0.1:8443/a", ["Host: pc:8443"], "pc", "127.0.0.1", ""]
    assert targets["http://nas:8090"] == ["http://[fd00::7]:8090", ["Host: nas:8090"], "", "fd00::7", ""]
    assert targets["http://[::1]:8080/"] == ["http://[0:0:0:0:0:0:0:1]:8080/", ["Host: [::1]:8080"], "", "", ""]
    for long in ("http://worldpc:8090", "http://10.0.0.5:8080"):
        assert targets[long] == [long, [], "", "", ""]                            # as it is
    assert targets["http://nx:80/"][4] == "cannot resolve nx"
    assert out["host_of"] == ["pc", "[fd00::5]"]

    # Through Godot's own HTTP client: the name fails as it is, and arrives by its address.
    assert out["sent_error"] == 0 and out["answer"] == [0, 200, "heard"], out
    assert seen == [("/check", [f"pc:{port}"])]                               # one Host header, its name
    assert out["raw_error"] != 0                                              # error 25 in Godot 4.4
