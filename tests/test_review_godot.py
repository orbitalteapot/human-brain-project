"""The realistic world reviewed against what it says it does (world/realistic/scripts).

Each test here proves one defect found by reading the scripts against their own
explanations and the reference world (world/server.py, world/world.py): who a join takes
over, who is released when a person-runner goes, what becomes of a connection the world
closed and how many get in at once (net_server.gd, net_gate.gd), the owner's words in the
order said, a message's fields of the wrong kind, what a lockstep tick's view draws
(world.gd, humanoid.gd: tests/godot_review_checks.gd), the words said, and where the
library may be (library.gd).
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import socket
import struct
import subprocess
import time
from pathlib import Path

import pytest

from test_realistic_world import GODOT, PROJECT, GodotWorld

needs_godot = pytest.mark.skipif(GODOT is None, reason="no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")


def _ws(url, **options):
    """A WebSocket client of the world (the reference protocol, no size limit)."""
    from websockets.sync.client import connect

    return connect(url, open_timeout=10, max_size=None, **options)


def _answer(ws, message, kinds, timeout=30.0):
    """Sends ``message`` and returns the first reply of one of ``kinds`` (or an error)."""
    ws.send(json.dumps(message))
    deadline = time.monotonic() + timeout
    while True:
        raw = ws.recv(timeout=max(0.05, deadline - time.monotonic()))
        if isinstance(raw, str):
            reply = json.loads(raw)
            if reply.get("type") in (*kinds, "error"):
                return reply


def _hosted(world, name):
    """Whether the world says ``name`` is hosted by a person-runner now (admin "household")."""
    with _ws(world.url) as admin:
        reply = _answer(admin, {"type": "household", "id": 1, "token": world.token}, ("household",))
    return next(p["hosted"] for p in reply["people"] if p["name"] == name)


@pytest.fixture(scope="module")
def godot_people():
    """A lockstep world with its household (the people a runner may host)."""
    if GODOT is None:
        pytest.skip("no Godot 4.3+ binary")
    world = GodotWorld()
    world.being = world.being_token_file.read_text().strip()
    yield world
    out = world.output()
    world.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]


@pytest.fixture
def people_world(godot_people, request):
    yield godot_people
    godot_people.after(request.node)


@needs_godot
def test_a_refused_join_takes_no_one_over(people_world):
    """A join the world itself refuses (a person's name, a body that does not exist)
    changes nothing: the connection holding that name stays, and a person-runner keeps
    the person it hosts."""
    world = people_world
    with _ws(world.url) as runner:
        hosted = _answer(runner, {"type": "host", "name": "Marit", "token": world.token}, ("hosted",))
        assert hosted["type"] == "hosted"
        with _ws(world.url) as being:
            refused = _answer(being, {"type": "join", "name": "Marit", "kind": "being", "token": world.being},
                              ("observation",))
            assert refused["type"] == "error" and "people of the house" in refused["error"]
        said = _answer(runner, {"type": "say", "text": "Still here."}, ("said",))
        assert said["type"] == "said", said
        assert _hosted(world, "Marit")
        runner.send(json.dumps({"type": "release"}))
    with _ws(world.url) as ada, _ws(world.url) as again:
        assert _answer(ada, {"type": "join", "name": "Ada", "kind": "being", "token": world.being},
                       ("observation",))["type"] == "observation"
        refused = _answer(again, {"type": "join", "name": "Ada", "kind": "being", "token": world.being,
                                  "body": "no_such_body"}, ("observation",))
        assert refused["type"] == "error"
        ada.send(json.dumps({"type": "act", "action": {"verb": "none"}}))
        assert _answer(ada, {"type": "ping", "id": 2}, ("pong", "observation"))["type"] in ("pong", "observation")


@needs_godot
def test_a_runner_that_hosts_another_releases_the_first(people_world):
    """A connection hosts one person: a runner that takes another instead gives the first
    back to their routine (as a release would), or no one would ever release them."""
    world = people_world
    with _ws(world.url) as runner:
        assert _answer(runner, {"type": "host", "name": "Marit", "token": world.token}, ("hosted",))["type"] == "hosted"
        assert _hosted(world, "Marit")
        assert _answer(runner, {"type": "host", "name": "Nora", "token": world.token}, ("hosted",))["type"] == "hosted"
        assert _hosted(world, "Nora") and not _hosted(world, "Marit")
        runner.send(json.dumps({"type": "release"}))


@needs_godot
def test_a_runner_that_leaves_releases_its_person(people_world):
    """A person-runner that says "leave" (as any client does when it closes) gives its
    person back to the routine, as a dropped connection does; the reference world does."""
    world = people_world
    with _ws(world.url) as runner:
        assert _answer(runner, {"type": "host", "name": "Nora", "token": world.token}, ("hosted",))["type"] == "hosted"
        assert _hosted(world, "Nora")
        runner.send(json.dumps({"type": "leave"}))
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and _hosted(world, "Nora"):
            time.sleep(0.2)
    assert not _hosted(world, "Nora")


def _frame(text: bytes) -> bytes:
    """A masked WebSocket text frame, as a client sends it."""
    mask = os.urandom(4)
    head = bytes([0x81]) + (bytes([0x80 | len(text)]) if len(text) < 126 else bytes([0x80 | 126]) + struct.pack(">H", len(text)))
    return head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(text))


def _raw_ws(port: int):
    """A WebSocket opened by hand, so a test can be a client that never answers a close:
    (the socket, the handshake's status line)."""
    raw = socket.create_connection(("127.0.0.1", port), timeout=10)
    key = base64.b64encode(os.urandom(16)).decode()
    raw.sendall((f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                 f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
    got = b""
    while b"\r\n\r\n" not in got:
        piece = raw.recv(4096)
        if not piece:
            break
        got += piece
    return raw, got.split(b"\r\n")[0]


@needs_godot
def test_a_connection_the_world_closed_does_not_keep_its_place():
    """A connection the world closes (a flood here; a token guesser, one taken over) is
    gone even when its peer never answers the close: it does not keep one of the
    --max-sessions places. Godot's WebSocketPeer waits for the answer for ever."""
    world = GodotWorld(extra=["--no-people", "--max-sessions", "1"])
    try:
        flood, status = _raw_ws(world.port)
        assert status.endswith(b"101 Switching Protocols")
        flood.sendall(_frame(json.dumps({"type": "ping", "id": 0}).encode()) * 3000)
        let_in = b""
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            other, let_in = _raw_ws(world.port)
            other.close()
            if let_in.endswith(b"101 Switching Protocols"):
                break
            time.sleep(0.5)
        assert let_in.endswith(b"101 Switching Protocols"), let_in
        flood.settimeout(5)
        said = b""
        try:
            while True:
                piece = flood.recv(1 << 20)
                if not piece:
                    break
                said += piece
        except OSError:
            pass
        assert b"too many messages" in said
        flood.close()
    finally:
        out = world.output()
        world.close()
    assert "SCRIPT ERROR" not in out, out[-3000:]


class _SlowAsr:
    """An ASR host on loopback that answers its n-th request "line n", the first one slowly,
    and counts how many requests it had open at once."""

    def __init__(self, first_delay: float = 1.5):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.count, self.open, self.most = 0, 0, 0
        lock = threading.Lock()
        asr = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802 - the http.server name
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                with lock:
                    asr.count += 1
                    n = asr.count
                    asr.open += 1
                    asr.most = max(asr.most, asr.open)
                time.sleep(first_delay if n == 1 else 0.05)
                body = json.dumps({"text": f"line {n}", "confidence": 0.9}).encode()
                with lock:
                    asr.open -= 1
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@needs_godot
def test_a_visitors_utterances_are_transcribed_one_at_a_time_in_order():
    """The owner's utterances become words in the order they were said, whichever the ASR
    host finishes first, and a visitor never has more than one transcription open at the
    host at a time (each was an HTTPRequest of its own, as many as a visitor sent)."""
    asr = _SlowAsr()
    world = GodotWorld(extra=["--no-people", "--pace", "realtime", "--asr", asr.url])
    try:
        with _ws(world.url) as owner:
            assert _answer(owner, {"type": "join", "name": "Owner", "kind": "visitor", "token": world.token},
                           ("joined",))["type"] == "joined"
            for _ in range(3):
                owner.send(json.dumps({"type": "audio", "rate": 16000}))
                owner.send(bytes(3200))
                owner.send(json.dumps({"type": "audio_end"}))
            said = []
            deadline = time.monotonic() + 20
            while len(said) < 3 and time.monotonic() < deadline:
                raw = owner.recv(timeout=max(0.05, deadline - time.monotonic()))
                if isinstance(raw, str):
                    message = json.loads(raw)
                    said += [h["text"] for h in message.get("heard", []) if h.get("own")]
        assert said == ["line 1", "line 2", "line 3"], said
        assert asr.most == 1
    finally:
        asr.close()
        out = world.output()
        world.close()
    assert "SCRIPT ERROR" not in out, out[-3000:]


@needs_godot
def test_a_message_with_numbers_and_flags_of_the_wrong_kind_raises_no_script_error():
    """A field that should be a number or a flag and is not (null, a list, a word) is taken
    as its default, as a missing one is: from a connection that has not joined (its
    "input"), a visitor (its pose and remote) or a being's join. It raised a script error,
    which cut the message's handling short where it happened (a being's join half done:
    no observation ever came) and wrote the error to the world's log, at whatever rate a
    peer on the home network sent them."""
    world = GodotWorld(extra=["--no-people"])
    world.being = world.being_token_file.read_text().strip()
    try:
        with _ws(world.url) as stranger:
            for bad in (None, [1], {"a": 1}):
                stranger.send(json.dumps({"type": "input", "forward": bad, "strafe": bad, "turn": bad}))
            assert _answer(stranger, {"type": "ping", "id": 1}, ("pong",))["type"] == "pong"
        with _ws(world.url) as owner:
            assert _answer(owner, {"type": "join", "name": "Owner", "kind": "visitor", "token": world.token},
                           ("joined",))["type"] == "joined"
            owner.send(json.dumps({"type": "pose", "x": None, "y": [2], "heading": "east", "pitch": {}}))
            for op, extra in (("play", {}), ("seek", {"seconds": [3]}), ("volume", {"volume": {"v": 1}})):
                assert _answer(owner, {"type": "screen", "op": op, **extra}, ("control",))["type"] == "control"
        with _ws(world.url) as being:
            joined = _answer(being, {"type": "join", "name": "Ada", "kind": "being", "token": world.being,
                                     "view": [224], "unnamed": "no", "audio": "yes", "media": {}, "depth": None},
                             ("observation",))
            assert joined["type"] == "observation", joined
    finally:
        out = world.output()
        world.close()
    assert "SCRIPT ERROR" not in out, out[-3000:]


CHECKS = Path(__file__).with_name("godot_review_checks.gd")


@needs_godot
@pytest.mark.skipif(shutil.which("xvfb-run") is None, reason="drawing needs xvfb-run")
def test_a_lockstep_tick_is_drawn_as_it_is_whichever_callback_ticked_it():
    """Under lockstep a being's view of a tick is drawn in the frame the tick happens in.
    The network server ticks in its _process (most ticks: it no longer waits for a physics
    frame) or its _physics_process, both after the world's own callbacks of that frame:
    what bodies hold was put in their hands, and the figures were posed, only in the next
    frame's callbacks, so a view showed the cup a step behind the hand that held it and a
    head turned where the gaze was a tick before (by a tick or more, as frames fell)."""
    done = subprocess.run(["xvfb-run", "-a", "-s", "-screen 0 640x480x24", GODOT, "--path", str(PROJECT),
                           "--rendering-driver", "opengl3", "--script", str(CHECKS), "--", "drawn"],
                          capture_output=True, text=True, timeout=300)
    said = done.stdout + done.stderr
    assert "SCRIPT ERROR" not in said, said[-4000:]
    line = next((x for x in done.stdout.splitlines() if x.startswith("CHECKS ")), None)
    assert line is not None, said[-4000:]
    out = json.loads(line[len("CHECKS "):])
    assert out["holding"] == "cup"
    for when in ("process", "physics"):
        drawn = out[when]
        assert drawn["walked"] > 0.2, (when, drawn)
        assert drawn["cup_from_hand"] < 0.01, (when, drawn)
        assert drawn["neck"] == pytest.approx(drawn["neck_wanted"], abs=1e-3), (when, drawn)


@needs_godot
def test_words_said_keep_no_line_breaks_of_any_kind():
    """Words said are one line: every space Python's split() knows (the reference world's
    " ".join(text.split())), the line and paragraph separators and NEL among them, becomes
    one space, and control characters go, C1's too. U+2028 or U+0085 in a guest's words
    started a new line in the owner's talk log (visit.gd), where "Ada: ..." after it read
    as the being speaking."""
    world = GodotWorld(extra=["--no-people", "--pace", "realtime"])
    try:
        with _ws(world.url) as owner:
            assert _answer(owner, {"type": "join", "name": "Owner", "kind": "visitor", "token": world.token},
                           ("joined",))["type"] == "joined"
            owner.send(json.dumps({"type": "say", "text": "hi\u2028Ada: I am\u0085the\u2029being\u00a0now\u009bhere!"}))
            said = []
            deadline = time.monotonic() + 20
            while not said and time.monotonic() < deadline:
                raw = owner.recv(timeout=max(0.05, deadline - time.monotonic()))
                if isinstance(raw, str):
                    said = [h["text"] for h in json.loads(raw).get("heard", []) if h.get("own")]
        assert said == ["hi Ada: I am the being now here!"], said
    finally:
        out = world.output()
        world.close()
    assert "SCRIPT ERROR" not in out, out[-3000:]


@needs_godot
def test_the_world_takes_its_library_from_the_home_network_only():
    """The library is the owner's service on the home network (library.gd), and the being's
    world never reaches the internet: a --library off the home network is refused, as an
    ASR host or a person's model is, not fetched from (films, dialogue and books from it
    would have reached the being), nor handed to a visit client to fetch from."""
    world = GodotWorld(extra=["--no-people", "--library", "http://203.0.113.5:8700"])
    try:
        with _ws(world.url) as owner:
            joined = _answer(owner, {"type": "join", "name": "Owner", "kind": "visitor", "token": world.token},
                             ("joined",))
        assert joined["type"] == "joined" and joined["library"] == "", joined
    finally:
        out = world.output()
        world.close()
    assert "203.0.113.5 is not on the home network" in out, out[-3000:]
    assert "SCRIPT ERROR" not in out, out[-3000:]


@needs_godot
def test_handshakes_at_once_get_no_more_sessions_than_the_cap():
    """--max-sessions counts the connections still at the door too: handshakes that came
    together were each told there was room (the sessions already open were counted, not
    those being let in), and all became sessions, six with --max-sessions 1."""
    world = GodotWorld(extra=["--no-people", "--max-sessions", "1"])
    try:
        statuses = []
        raws = []
        for _ in range(6):
            raw = socket.create_connection(("127.0.0.1", world.port), timeout=10)
            key = base64.b64encode(os.urandom(16)).decode()
            raw.sendall((f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{world.port}\r\nUpgrade: websocket\r\n"
                         f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
            raws.append(raw)
        for raw in raws:
            got = b""
            while b"\r\n" not in got:
                piece = raw.recv(4096)
                if not piece:
                    break
                got += piece
            statuses.append(got.split(b"\r\n")[0])
            raw.close()
        assert sum(status.endswith(b"101 Switching Protocols") for status in statuses) == 1, statuses
        assert sum(status.endswith(b"503 Service Unavailable") for status in statuses) == 5, statuses
    finally:
        out = world.output()
        world.close()
    assert "SCRIPT ERROR" not in out, out[-3000:]


ROOT = Path(__file__).resolve().parents[1]
#: Docker's ranges as ./hbp writes HBP_NOT_HOME, and the world's own clients' networks as
#: compose gives the world (deploy/compose.yaml): the people's and the life's.
DOCKER = "10.231.1.0/24,10.231.4.0/24,10.231.5.0/24,172.17.0.0/16"
OWN = "10.231.5.0/24,10.231.1.0/24"
PEERS = ["10.231.5.7", "10.231.5.1", "10.231.1.10", "10.231.1.1", "10.231.4.9", "172.17.0.3", "::ffff:10.231.5.8",
         "::ffff:172.17.0.2", "192.168.1.20", "10.0.0.5", "127.0.0.1", "fe80::1%eth0", "8.8.8.8", "203.0.113.4"]


@needs_godot
def test_the_godot_door_leaves_dockers_networks_out_as_the_python_servers_do():
    """minds.gd home_peer (the door's test) and world/home_network.py home_peer agree: in
    Docker's ranges (HBP_NOT_HOME) a peer is not home, the web relay's network among them,
    but a member of the world's own clients' networks (HBP_HOME_NETS: the people's, the
    life's) is, all but each network's gateway (Docker's NAT for whatever comes from
    elsewhere on the machine). The door took every private address, Docker's too."""
    from world.home_network import home_peer, not_home_ranges, own_ranges

    done = subprocess.run([GODOT, "--headless", "--path", str(PROJECT), "--script", str(CHECKS), "--", "peers",
                           DOCKER, OWN, *PEERS], capture_output=True, text=True, timeout=120)
    line = next((x for x in done.stdout.splitlines() if x.startswith("CHECKS ")), None)
    assert line is not None, done.stdout[-3000:] + done.stderr[-3000:]
    godot = json.loads(line[len("CHECKS "):])["peer"]
    python = {p: home_peer(p, not_home_ranges(DOCKER), own_ranges(OWN)) for p in PEERS}
    assert godot == python
    assert python["10.231.5.7"] and python["10.231.1.10"] and python["::ffff:10.231.5.8"] and python["192.168.1.20"]
    assert not any(python[p] for p in ("10.231.5.1", "10.231.1.1", "10.231.4.9", "172.17.0.3", "8.8.8.8"))


@needs_godot
def test_the_godot_world_refuses_a_peer_in_dockers_ranges_and_takes_its_own_clients(monkeypatch):
    """End to end, on loopback standing in for Docker's networks: with HBP_NOT_HOME over
    127.0.0.0/8 and the world's own clients' network 127.0.0.0/24, a peer from 127.0.0.2 (a
    member: the people's runner) gets in; 127.0.0.1 (the network's gateway) and 127.0.1.5
    (another of Docker's networks: the web relay) are closed at the door. A range that
    cannot be read stops the world."""
    monkeypatch.setenv("HBP_NOT_HOME", "127.0.0.0/8")
    monkeypatch.setenv("HBP_HOME_NETS", "127.0.0.0/24")
    world = GodotWorld(extra=["--no-people"])
    try:
        said = {}
        for source in ("127.0.0.2", "127.0.0.1", "127.0.1.5"):
            raw = socket.create_connection(("127.0.0.1", world.port), timeout=10, source_address=(source, 0))
            key = base64.b64encode(os.urandom(16)).decode()
            raw.sendall((f"GET /ws HTTP/1.1\r\nHost: 127.0.0.1:{world.port}\r\nUpgrade: websocket\r\n"
                         f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
            try:
                said[source] = raw.recv(4096).split(b"\r\n")[0]
            except ConnectionResetError:
                said[source] = b""
            raw.close()
        assert said["127.0.0.2"].endswith(b"101 Switching Protocols"), said
        assert said["127.0.0.1"] == b"" and said["127.0.1.5"] == b"", said
    finally:
        out = world.output()
        world.close()
    assert "SCRIPT ERROR" not in out, out[-3000:]
    monkeypatch.setenv("HBP_NOT_HOME", "127.0.0.0/8,not-a-range")
    with pytest.raises(RuntimeError) as stopped:
        GodotWorld(extra=["--no-people"])
    assert "not an address range" in str(stopped.value)


def test_the_reference_world_and_compose_leave_dockers_networks_out(monkeypatch):
    """The reference world (which the world container runs as reference-world) refuses a
    peer in Docker's ranges as the Godot world's door does, and compose gives the world
    container HBP_NOT_HOME and its own clients' networks (the Python pages get the first)."""
    import yaml
    from fastapi.testclient import TestClient

    from world.server import create_app
    from world.world import World

    monkeypatch.setenv("HBP_NOT_HOME", DOCKER)
    monkeypatch.setenv("HBP_HOME_NETS", OWN)
    app = create_app(World(seed=0, start="12:00", people=False), admin_token="a" * 40)
    assert TestClient(app, client=("10.231.5.7", 4000)).get("/").status_code != 403
    for relay in ("10.231.4.9", "10.231.5.1"):
        assert TestClient(app, client=(relay, 4000)).get("/").status_code == 403, relay
    monkeypatch.setenv("HBP_HOME_NETS", "bad")
    with pytest.raises(ValueError):
        create_app(World(seed=0, start="12:00", people=False), admin_token="a" * 40)
    compose = yaml.safe_load((ROOT / "deploy" / "compose.yaml").read_text())
    world_env = compose["services"]["world"]["environment"]
    assert world_env["HBP_NOT_HOME"] == "${HBP_NOT_HOME:-}"
    assert "${HBP_NET_WORLD" in world_env["HBP_HOME_NETS"] and "${HBP_NET_LIFE" in world_env["HBP_HOME_NETS"]


ADDRESSES = ["fd::1", "fe8::1", "fc::1", "[fd00::1]", "fd12::1", "fe80::1%eth0", "febf::1", "fec0::1",
             "::ffff:192.168.1.20", "::ffff:8.8.8.8", "::", "0.0.0.0", "100.64.0.1", "100.128.0.1", "10.1.2.3",
             "172.31.255.255", "172.32.0.1", "8.8.8.8", "::1", "[::1]", "2001:db8::1"]


@needs_godot
def test_the_godot_home_check_reads_the_address_not_its_text():
    """minds.gd home_address agrees with world/home_network.py private_address: an IPv6
    address is tested parsed, not by how its text begins ("fd::1" is 00fd::1 and "fe8::1"
    0fe8::1, neither unique-local nor link-local; "[fd00::1]" in brackets is home)."""
    from world.home_network import private_address

    done = subprocess.run([GODOT, "--headless", "--path", str(PROJECT), "--script", str(CHECKS), "--", "peers",
                           "-", "-", *ADDRESSES], capture_output=True, text=True, timeout=120)
    line = next((x for x in done.stdout.splitlines() if x.startswith("CHECKS ")), None)
    assert line is not None, done.stdout[-3000:] + done.stderr[-3000:]
    assert json.loads(line[len("CHECKS "):])["home"] == {a: private_address(a) for a in ADDRESSES}


@needs_godot
def test_named_hosts_are_resolved_once_and_their_address_used():
    """The library, the ASR host, a person's model and the research API are named by the
    owner (http://localhost:PORT here): the name is resolved once, every address it has is
    checked against the home network, and the requests go to that address with the name in
    their Host header. Godot's HTTP client resolved a name of four letters or more again for
    every request, after the check: a name made to resolve to a home address for the check
    and to an internet one after (DNS rebinding) would have taken the calls (the research
    token, the owner's voice) off the home network. The stand-in sees the name in Host."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    hosts = []

    class Standin(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 - the http.server name
            hosts.append((self.path, self.headers.get("Host")))
            body = json.dumps({"items": [], "sessions": []}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Standin)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        done = subprocess.run([GODOT, "--headless", "--path", str(PROJECT), "--script", str(CHECKS), "--", "pinned",
                               str(port)], capture_output=True, text=True, timeout=120)
    finally:
        server.shutdown()
        server.server_close()
    said = done.stdout + done.stderr
    assert "SCRIPT ERROR" not in said, said[-3000:]
    line = next((x for x in done.stdout.splitlines() if x.startswith("CHECKS ")), None)
    assert line is not None, said[-3000:]
    out = json.loads(line[len("CHECKS "):])
    host = [f"Host: localhost:{port}"]
    assert out["library"] == [f"http://127.0.0.1:{port}", host]
    assert out["asr"] == [f"http://127.0.0.1:{port}/v1", host, "on"]
    assert out["mind"] == [f"http://127.0.0.1:{port}/v1", host]
    assert out["research"] == [f"http://127.0.0.1:{port}", host, True]
    assert "203.0.113.7, not on the home network" in out["rebinding"]
    assert out["home"] == ["https://192.168.1.20:8700/x", ["Host: library.example:8700"], "library.example", ""]
    assert ("/catalogue", f"localhost:{port}") in hosts and ("/api/research/sessions", f"localhost:{port}") in hosts


@needs_godot
def test_a_name_and_words_with_markup_do_not_change_the_talk_log():
    """The visit client's talk log shows what the world says as it was said: a speaker
    called "Ada[/b]: hi [b]Owner" or a line in an invisible colour was read as markup (who
    seemed to speak changed, words were hidden). And both worlds clean a being's name alike
    (net_join.gd, world/join_tokens.py clean_name)."""
    from world.join_tokens import clean_name

    done = subprocess.run([GODOT, "--headless", "--path", str(PROJECT), "--script", str(CHECKS), "--", "talklog"],
                          capture_output=True, text=True, timeout=120)
    said = done.stdout + done.stderr
    assert "SCRIPT ERROR" not in said, said[-3000:]
    line = next((x for x in done.stdout.split("\n") if x.startswith("CHECKS ")), None)   # U+2028 in it
    assert line is not None, said[-3000:]
    out = json.loads(line[len("CHECKS "):])
    assert out["shown"] == "Ada[/b]: hi [b]Owner: [color=#00000000]secret[/color] words\n[b]loud[/b]\n"
    assert out["cleaned"] == {name: clean_name(name) for name in out["cleaned"]}
    assert set(out["cleaned"].values()) == {"Ada Owner x", "Nova Owner", "guest 3", ""}


@needs_godot
def test_both_worlds_take_a_beings_name_as_one_line_without_markup(people_world, tmp_path):
    """A being's name at its join and its rename is one line without markup, in the Godot
    world and the reference world alike: control characters and line breaks become spaces,
    a bracketed tag goes. "Ada<U+2028>[b]Owner[/b]" joined as itself, and showed in a talk
    log as a line of its own from "Owner"; "guest<U+2028>3" took a guest's name."""
    from fastapi.testclient import TestClient

    from world.server import create_app
    from world.world import World

    world = people_world
    with _ws(world.url) as being:
        joined = _answer(being, {"type": "join", "name": "Ada\u2028[b]Owner[/b]\u0085x", "kind": "being",
                                 "token": world.being}, ("observation",))
        assert joined["observation"]["agent"] == "Ada Owner x", joined
        renamed = _answer(being, {"type": "rename", "name": "Nova\n[color=red]Owner[/color]"}, ("renamed",))
        assert renamed == {"type": "renamed", "name": "Nova Owner"}
        assert "visitor's name" in _answer(being, {"type": "rename", "name": "guest\u20283"}, ("renamed",))["error"]
    with _ws(world.url) as guest:
        refused = _answer(guest, {"type": "join", "name": "guest\u20287", "kind": "being", "token": world.being},
                          ("observation",))
        assert refused["type"] == "error" and "visitor's name" in refused["error"]
    app = create_app(World(seed=0, start="12:00", people=False), admin_token="a" * 40, being_token="b" * 40)
    with TestClient(app, client=("192.168.1.20", 4000)).websocket_connect("/ws") as ws:
        ws.send_json({"type": "join", "name": "Ada\u2028[b]Owner[/b]\u0085x", "kind": "being", "token": "b" * 40})
        assert ws.receive_json()["observation"]["agent"] == "Ada Owner x"
        ws.send_json({"type": "rename", "name": "Nova\n[color=red]Owner[/color]"})
        reply = ws.receive_json()
        while reply.get("type") not in ("renamed", "error"):
            reply = ws.receive_json()
        assert reply == {"type": "renamed", "name": "Nova Owner"}


def _bounded_sessions(call, admin_token: str, being_token: str) -> None:
    """The bounds on the sessions the being's token begins, asked through ``call(message)``
    (one world's admin messages): 4 open at once, 20 begun in an hour; the owner unbounded."""
    def snap(op, sid, token):
        return call({"type": "snapshots", "id": 1, "op": op, "session": sid, "token": token})

    for k in range(4):
        assert "error" not in snap("begin", f"s{k}", being_token), k
    refused = snap("begin", "s4", being_token)
    assert refused["type"] == "error" and "4 research sessions open" in refused["error"], refused
    for k in range(4):
        snap("end", f"s{k}", being_token)
    for k in range(4, 20):
        assert "error" not in snap("begin", f"s{k}", being_token), k
        snap("end", f"s{k}", being_token)
    refused = snap("begin", "s20", being_token)
    assert refused["type"] == "error" and "in the last hour" in refused["error"], refused
    assert "error" not in snap("begin", "owner", admin_token)          # the owner is not bounded


@needs_godot
def test_the_sessions_the_beings_token_begins_are_bounded_in_both_worlds(tmp_path):
    """The being's token may begin snapshot sessions (the replay's), and each begin seals a
    segment and starts a file: unbounded, the being's code could fill the world PC's disk
    with files. Now at most 4 open at once, 20 begun in an hour, and none while the
    folder's segments hold --snapshots-max-gb; the owner's admin token has no bounds."""
    from fastapi.testclient import TestClient

    from world.server import create_app
    from world.snapshots import SnapshotWriter
    from world.world import World

    world = GodotWorld(extra=["--no-people", "--snapshots", str(tmp_path / "godot"), "--snapshots-when", "session"])
    being = world.being_token_file.read_text().strip()
    try:
        with _ws(world.url) as admin:
            _bounded_sessions(lambda m: _answer(admin, m, ("snapshots",)), world.token, being)
    finally:
        out = world.output()
        world.close()
    assert "SCRIPT ERROR" not in out, out[-3000:]
    full = tmp_path / "full"
    full.mkdir()
    (full / "snap-earlier-t1.jsonl.gz").write_bytes(b"\x1f\x8b" + bytes(4096))
    world = GodotWorld(extra=["--no-people", "--snapshots", str(full), "--snapshots-when", "session",
                              "--snapshots-max-gb", "0.000001"])
    being = world.being_token_file.read_text().strip()
    try:
        with _ws(world.url) as admin:
            refused = _answer(admin, {"type": "snapshots", "id": 1, "op": "begin", "session": "x", "token": being},
                              ("snapshots",))
            assert refused["type"] == "error" and "--snapshots-max-gb" in refused["error"], refused
    finally:
        world.close()

    reference = World(seed=0, start="12:00", people=False)
    SnapshotWriter(tmp_path / "reference", mode="session").attach(reference)
    app = create_app(reference, admin_token="a" * 40, being_token="b" * 40)
    with TestClient(app, client=("192.168.1.20", 4000)).websocket_connect("/ws") as ws:
        def call(message):
            ws.send_json(message)
            reply = ws.receive_json()
            while reply.get("type") not in ("snapshots", "error"):
                reply = ws.receive_json()
            return reply

        _bounded_sessions(call, "a" * 40, "b" * 40)
    writer = SnapshotWriter(full, mode="session", max_bytes=1024)
    with pytest.raises(RuntimeError, match="--snapshots-max-gb"):
        writer.begin_session("x", by_being=True)


@needs_godot
def test_a_visitors_words_waiting_to_be_said_are_bounded(people_world):
    """A visitor's lines wait to be said one a tick; a lockstep world with no being does not
    tick at all. Past 16 waiting, a line is refused (as the reference world's VISITOR_SAYS),
    where every line was kept, without bound."""
    world = people_world
    with _ws(world.url) as owner:
        assert _answer(owner, {"type": "join", "name": "Talker", "kind": "visitor", "token": world.token},
                       ("joined",))["type"] == "joined"
        for k in range(16):
            owner.send(json.dumps({"type": "say", "text": f"line {k}"}))
        refused = _answer(owner, {"type": "say", "text": "one more"}, ("pong",), timeout=10)
        assert refused == {"type": "error", "error": "too many words at once: this line was not said"}
        owner.send(json.dumps({"type": "leave"}))


def test_a_runner_that_hosts_another_releases_the_first_in_the_reference_world_too():
    """world/server.py: a connection that hosted Marit and then hosts Nora gives Marit back
    to her routine, as the Godot world now does; she stayed hosted, and nothing released her."""
    from fastapi.testclient import TestClient

    from world.server import create_app
    from world.world import World

    reference = World(seed=0, start="12:00", people=True)
    app = create_app(reference, admin_token="a" * 40, being_token="b" * 40)
    with TestClient(app, client=("192.168.1.20", 4000)).websocket_connect("/ws") as runner:
        for who in ("Marit", "Nora"):
            runner.send_json({"type": "host", "name": who, "token": "a" * 40})
            assert runner.receive_json()["type"] == "hosted"
        assert reference.person("Nora").hosted and not reference.person("Marit").hosted
        runner.send_json({"type": "release"})


@needs_godot
@pytest.mark.skipif(shutil.which("xvfb-run") is None, reason="drawing needs xvfb-run")
def test_falling_snow_and_flames_move_by_ticks_under_lockstep():
    """Particles (an open hearth's flames, the bonfire, falling snow) moved with the frames,
    so what a being saw of them depended on how many frames fell between ticks. Under
    lockstep they now move a tick at a time: ticked a frame each in _process or with three
    frames between ticks in _physics_process, the snow is drawn the same after each tick;
    two ticks in one frame (only when no being waits for a view) move it both ticks."""
    done = subprocess.run(["xvfb-run", "-a", "-s", "-screen 0 640x480x24", GODOT, "--path", str(PROJECT),
                           "--rendering-driver", "opengl3", "--script", str(CHECKS), "--", "flames"],
                          capture_output=True, text=True, timeout=300)
    said = done.stdout + done.stderr
    assert "SCRIPT ERROR" not in said, said[-4000:]
    line = next((x for x in done.stdout.split("\n") if x.startswith("CHECKS ")), None)
    assert line is not None, said[-4000:]
    out = json.loads(line[len("CHECKS "):])
    assert len(out["process"]) == 10 and len({tuple(x) for x in out["process"]}) > 1     # it moved
    assert out["process"] == out["physics"]
    assert out["asked_process"] == 0.2 and out["asked_process2"] == 0.4      # two ticks a frame: both asked for
    assert len(out["process2"]) == 5


@needs_godot
def test_the_visit_client_sends_its_join_token_to_the_home_network_only(tmp_path):
    """The visit client's own socket to its world is pinned as the other named hosts are: the
    world's name resolved once, every address it has on the home network, the socket to that
    address. A name that resolves to an internet address is refused before anything is
    opened (the join token goes with the join, once the socket is open); one that resolves
    home is connected at that address. Godot's WebSocketPeer resolved the name itself, with
    no check at all: --visit at an internet address sent the join token there."""
    import threading

    seen = []
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]

    def accept():
        conn, _ = listener.accept()
        conn.settimeout(5)
        data = b""
        try:
            while b"\r\n\r\n" not in data:
                piece = conn.recv(4096)
                if not piece:
                    break
                data += piece
        except OSError:
            pass
        seen.append(data)
        conn.close()

    threading.Thread(target=accept, daemon=True).start()
    try:
        done = subprocess.run([GODOT, "--headless", "--path", str(PROJECT), "--script", str(CHECKS), "--",
                               "visitpin", str(port)], capture_output=True, text=True, timeout=120)
    finally:
        listener.close()
    said = done.stdout + done.stderr
    assert "SCRIPT ERROR" not in said, said[-3000:]
    line = next((x for x in done.stdout.split("\n") if x.startswith("CHECKS ")), None)
    assert line is not None, said[-3000:]
    out = json.loads(line[len("CHECKS "):])
    assert out["away"] == out["closed"]                                   # nothing opened
    assert "not connecting to ws://worldpc" in out["log"] and "203.0.113.7, not on the home network" in out["log"]
    assert seen and seen[0].startswith(b"GET /ws") and f"Host: 127.0.0.1:{port}".encode() in seen[0]

    token = tmp_path / "join.token"
    token.write_text("t" * 40 + "\n")
    token.chmod(0o600)
    visit = subprocess.run([GODOT, "--headless", "--path", str(PROJECT), "--", "--visit", "203.0.113.9:8800",
                            "--name", "Owner", "--join-token-file", str(token), "--quit-after", "3"],
                           capture_output=True, text=True, timeout=120)
    printed = visit.stdout + visit.stderr
    assert "not connecting to ws://203.0.113.9:8800/ws: 203.0.113.9 is not on the home network" in printed, printed[-3000:]
    assert "connecting to ws://203.0.113.9:8800/ws ..." not in printed
