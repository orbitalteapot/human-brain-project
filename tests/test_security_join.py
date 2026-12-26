"""Security: who may join a world, and as whom (docs/security-review.md H5).

Anyone who reached the realistic world's port could join as the being (and take its body
over) or as a researcher (and speak into the record in their name), from any web page too.
Now both worlds take the same join rules (``world/join_tokens.py``, ``net_join.gd``): the
being joins with the life's being token (or the admin token), a researcher only with their
own join token (issued by ``python -m brain.research.participants add``; the world knows
only its SHA-256, from the visitors file), anyone else only as "guest N" and only with
``--allow-guests``; the realistic world's door (``net_gate.gd``) takes peers on the home
network only, and a browser's handshake only from its own origin; sessions and messages
are bounded.
"""

from __future__ import annotations

import json
import socket
import stat
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))

from world.join_tokens import (JoinRules, being_tokens, digest, name_digest,  # noqa: E402
                               read_visitors, read_withdrawn, visitor_tokens, write_visitors)

ADMIN = "admin-" + "a" * 40
BEING = "being-" + "b" * 40
ANNA = "anna-" + "c" * 40
BEN = "ben-" + "d" * 40


def _visitors(folder: Path) -> Path:
    return write_visitors(folder / "visitors.json", {"Anna": {"sha256": digest(ANNA), "pseudonym": "R01"},
                                                     "Ben": {"sha256": digest(BEN), "pseudonym": "R02"}})


# ------------------------------------------------------------------ the rules
def test_the_being_joins_only_with_the_lifes_token(tmp_path):
    rules = JoinRules(ADMIN, BEING, _visitors(tmp_path))
    assert not rules.admit("being", "Ada", "").ok
    assert not rules.admit("being", "Ada", "x" * 46).ok
    assert rules.admit("being", "Ada", BEING).ok and rules.admit("being", "Ada", ADMIN).admin
    # The being token never takes a visitor's or a guest's name (it would speak as them).
    assert not rules.admit("being", "anna", BEING).ok
    assert not rules.admit("being", "guest 4", BEING).ok
    assert rules.admit("being", "Anna", ADMIN).ok                      # the owner may do anything
    assert not rules.admit("person", "Marit", ADMIN).ok


def test_a_researcher_joins_only_with_their_own_token(tmp_path):
    rules = JoinRules(ADMIN, BEING, _visitors(tmp_path))
    for token in ("", "wrong", BEN, BEING):
        refused = rules.admit("visitor", "Anna", token)
        assert not refused.ok and refused.about_token, token
    joined = rules.admit("visitor", "anna", ANNA)
    assert joined.ok and joined.name == "Anna"                        # the registry's spelling
    assert rules.admit("visitor", "Ben", BEN).name == "Ben"
    assert rules.admit("visitor", "Anna", ADMIN).ok                   # the owner
    # A token that is nobody's, under a name nobody has: refused, not made a guest.
    assert not rules.admit("visitor", "Stranger", "made-up-token").ok


def test_guests_only_when_the_owner_lets_them_in(tmp_path):
    rules = JoinRules(ADMIN, BEING, _visitors(tmp_path))
    closed = rules.admit("visitor", "Stranger", "")
    assert not closed.ok and "--allow-guests" in closed.error
    rules.allow_guests = True
    first, second = rules.admit("visitor", "Stranger", ""), rules.admit("visitor", "Anna", "")
    assert first.ok and first.guest and first.name == "guest 1"
    assert not second.ok                                              # a researcher's name still needs her token
    assert rules.admit("visitor", "Ben the impostor", "").name == "guest 2"


def test_the_visitors_file_is_owner_only_reread_and_never_a_link(tmp_path):
    path = _visitors(tmp_path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert set(read_visitors(path)) == {"anna", "ben"}
    assert ANNA not in path.read_text()                               # digests only
    rules = JoinRules(ADMIN, BEING, path)
    assert rules.admit("visitor", "Ben", BEN).ok
    time.sleep(0.01)
    write_visitors(path, {"Anna": {"sha256": digest(ANNA)}})          # Ben withdrew
    assert not rules.admit("visitor", "Ben", BEN).ok and rules.admit("visitor", "Anna", ANNA).ok
    link = tmp_path / "linked.json"
    link.symlink_to(path)
    with pytest.raises(PermissionError):
        read_visitors(link)
    linked = JoinRules(ADMIN, BEING, link)
    assert not linked.admit("visitor", "Anna", ANNA).ok and "symbolic link" in linked.problem


def test_clients_try_their_tokens_in_order(tmp_path, monkeypatch):
    monkeypatch.delenv("WORLD_BEING_TOKEN", raising=False)
    monkeypatch.delenv("WORLD_JOIN_TOKEN", raising=False)
    copy = tmp_path / "being-token"
    copy.write_text(BEING + "\n")
    copy.chmod(0o644)
    assert being_tokens(path=copy, admin_token=ADMIN, own_files=()) == [BEING, ADMIN]
    assert stat.S_IMODE(copy.stat().st_mode) == 0o600                # read as an owner's token file
    link = tmp_path / "linked-token"
    link.symlink_to(copy)
    with pytest.raises(PermissionError):
        being_tokens(path=link, own_files=())
    monkeypatch.setenv("WORLD_JOIN_TOKEN", ANNA)
    assert visitor_tokens(admin_token=ADMIN) == [ANNA, ADMIN]


# ------------------------------------------------------------ the reference world
def _reference(tmp_path, **options):
    from fastapi.testclient import TestClient

    from world.server import create_app
    from world.world import World

    app = create_app(World(seed=0, start="12:00", people=True), admin_token=ADMIN, being_token=BEING,
                     visitors_file=_visitors(tmp_path), **options)
    return app, TestClient(app, client=("192.168.1.20", 4000))


def _say(ws, message):
    ws.send_json(message)
    while True:
        reply = ws.receive_json()
        if reply.get("type") in ("error", "observation", "joined", "renamed"):
            return reply


def test_the_reference_world_takes_joins_as_the_realistic_world_does(tmp_path):
    from starlette.websockets import WebSocketDisconnect

    app, client = _reference(tmp_path)
    with client.websocket_connect("/ws") as being:
        assert _say(being, {"type": "join", "name": "Ada", "kind": "being"})["refused"] == "token"
        assert _say(being, {"type": "join", "name": "Ada", "kind": "being", "token": BEING})["type"] == "observation"
        # It cannot rename itself into a researcher.
        assert "visitor's name" in _say(being, {"type": "rename", "name": "Anna"})["error"]
        with client.websocket_connect("/ws") as anna:
            for token in (None, "wrong", BEN):
                refused = _say(anna, {"type": "join", "name": "Anna", "kind": "visitor", **({"token": token} if token else {})})
                assert refused["type"] == "error" and refused["refused"] == "token"
            joined = _say(anna, {"type": "join", "name": "Anna", "kind": "visitor", "token": ANNA})
            assert joined["type"] == "joined" and joined["name"] == "Anna" and not joined["guest"]
            # Nobody takes a body of another kind (a visitor as the being, with any token).
            with client.websocket_connect("/ws") as owner:
                assert "being here" in _say(owner, {"type": "join", "name": "Ada", "kind": "visitor",
                                                    "token": ADMIN})["error"]
            # A refused join changes nothing: Anna is still connected and heard.
            with client.websocket_connect("/ws") as impostor:
                assert _say(impostor, {"type": "join", "name": "Anna", "kind": "visitor"})["type"] == "error"
            anna.send_json({"type": "say", "text": "still me"})
    with client.websocket_connect("/ws") as stranger:
        assert "--allow-guests" in _say(stranger, {"type": "join", "name": "Stranger", "kind": "visitor"})["error"]
    # Five refused tokens and the socket is closed.
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws") as guesser:
            for _ in range(8):
                _say(guesser, {"type": "join", "name": "Ada", "kind": "being", "token": "guess"})


def test_the_reference_world_lets_guests_in_only_when_asked_and_bounds_sessions(tmp_path):
    from starlette.websockets import WebSocketDisconnect

    app, client = _reference(tmp_path, allow_guests=True, max_sessions=2)
    with client.websocket_connect("/ws") as one, client.websocket_connect("/ws") as two:
        first = _say(one, {"type": "join", "name": "Anna?", "kind": "visitor"})
        assert first["type"] == "joined" and first["name"] == "guest 1" and first["guest"]
        assert _say(two, {"type": "join", "name": "Anna", "kind": "visitor"})["refused"] == "token"
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws") as three:            # the world is full
                three.receive_json()


def test_the_reference_world_closes_a_flood(tmp_path):
    from starlette.websockets import WebSocketDisconnect

    app, client = _reference(tmp_path)
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws") as flood:
            for _ in range(2000):
                flood.send_json({"type": "input", "forward": 1})
            for _ in range(2000):                                      # its answers, then the close
                flood.receive_json()


# ------------------------------------------------------------- the realistic world
from test_realistic_world import GODOT, PROJECT, GodotWorld  # noqa: E402

needs_godot = pytest.mark.skipif(GODOT is None, reason="no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")


@needs_godot
def test_the_godot_door_and_rules_as_functions(tmp_path):
    """The checks themselves (a peer off the home network cannot be made here)."""
    visitors = _visitors(tmp_path)
    done = subprocess.run([GODOT, "--headless", "--path", str(PROJECT), "--script",
                           str(ROOT / "tests" / "godot_join_checks.gd"), "--", str(visitors)],
                          capture_output=True, text=True, timeout=120)
    line = next((row for row in done.stdout.splitlines() if row.startswith("CHECKS ")), None)
    assert line, done.stdout[-2000:] + done.stderr[-2000:]
    out = json.loads(line[len("CHECKS "):])
    home = {a for a, ok in out["peers"].items() if ok}
    assert home == {"192.168.1.20", "10.0.0.5", "172.16.3.4", "127.0.0.1", "100.64.1.2", "169.254.1.1",
                    "::1", "fd12::1", "fe80::1", "::ffff:192.168.1.20"}
    allowed = {k for k, ok in out["origins"].items() if ok}
    assert allowed == {"|192.168.1.10:8800", "http://192.168.1.10:8800|192.168.1.10:8800",
                       "http://worldpc:8800|worldpc:8800", "http://worldpc.local:8800|worldpc.local:8800"}
    joins = out["joins"]
    names = [j.get("name") for j in joins]
    assert names == [None, None, "Ada", "Ada", None, None, "Anna", None, None, "Anna", None, None, None,
                     "Owner", None, None, "guest 1", None, "guest 2"]
    assert out["taken"] == [True, True, False] and out["admin"] == [True, False, False]


@needs_godot
def test_the_godot_rules_refuse_one_who_withdrew_as_the_reference_world_does(tmp_path):
    """``net_join.gd`` digests a name as ``world/join_tokens.py`` does, and refuses a
    visitor's join under a withdrawn name, saying so, with any token."""
    salt = "0123456789abcdef"
    gone = write_visitors(tmp_path / "gone.json", {"Anna": {"sha256": digest(ANNA), "pseudonym": "R01"}},
                          withdrawn={"salt": salt, "names": [name_digest("Quinlan", salt)]})
    done = subprocess.run([GODOT, "--headless", "--path", str(PROJECT), "--script",
                           str(ROOT / "tests" / "godot_join_checks.gd"), "--", str(_visitors(tmp_path)), str(gone)],
                          capture_output=True, text=True, timeout=120)
    line = next((row for row in done.stdout.splitlines() if row.startswith("CHECKS ")), None)
    assert line, done.stdout[-2000:] + done.stderr[-2000:]
    out = json.loads(line[len("CHECKS "):])["withdrawn"]
    assert out["digest"] == name_digest(" Quinlan ", salt)
    first, owner, anna, someone = out["joins"]
    assert "withdrew" in first["error"] and first["token"] is False and "withdrew" in owner["error"]
    assert anna["name"] == "Anna" and someone["name"] == "guest 1"


@pytest.fixture(scope="module")
def godot_join(tmp_path_factory):
    if GODOT is None:
        pytest.skip("no Godot 4.3+ binary")
    folder = tmp_path_factory.mktemp("godot-join")
    world = GodotWorld(extra=["--visitors-file", str(_visitors(folder)), "--no-people"])
    world.being = world.being_token_file.read_text().strip()
    yield world
    out = world.output()
    world.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]


def _ws(url, **options):
    from websockets.sync.client import connect

    return connect(url, open_timeout=10, max_size=None, **options)


def _answer(ws, message, timeout=30.0):
    ws.send(json.dumps(message))
    deadline = time.monotonic() + timeout
    while True:
        raw = ws.recv(timeout=max(0.05, deadline - time.monotonic()))
        if isinstance(raw, str):
            reply = json.loads(raw)
            if reply.get("type") in ("error", "observation", "joined", "renamed", "hello"):
                return reply


@needs_godot
def test_godot_joins_need_their_tokens(godot_join):
    world = godot_join
    with _ws(world.url) as ws:
        assert _answer(ws, {"type": "join", "name": "Ada", "kind": "being"})["refused"] == "token"
        assert _answer(ws, {"type": "join", "name": "Ada", "kind": "being", "token": "x" * 48})["refused"] == "token"
        assert _answer(ws, {"type": "join", "name": "Anna", "kind": "being", "token": world.being})["type"] == "error"
        assert _answer(ws, {"type": "join", "name": "Ada", "kind": "being", "token": world.being})["type"] == "observation"
        assert "visitor's name" in _answer(ws, {"type": "rename", "name": "anna"})["error"]
        with _ws(world.url) as anna:
            for token in (None, "wrong", BEN, world.being):
                message = {"type": "join", "name": "Anna", "kind": "visitor"}
                if token:
                    message["token"] = token
                assert _answer(anna, message)["refused"] == "token", token
            joined = _answer(anna, {"type": "join", "name": "anna", "kind": "visitor", "token": ANNA})
            assert joined["type"] == "joined" and joined["name"] == "Anna"
            # The owner cannot be made to take the being's body as a visitor either.
            with _ws(world.url) as owner:
                assert "being here" in _answer(owner, {"type": "join", "name": "Ada", "kind": "visitor",
                                                       "token": world.token})["error"]
            with _ws(world.url) as stranger:
                assert "--allow-guests" in _answer(stranger, {"type": "join", "name": "Stranger",
                                                              "kind": "visitor"})["error"]
        with _ws(world.url) as ben:
            assert _answer(ben, {"type": "join", "name": "Ben", "kind": "visitor", "token": BEN})["name"] == "Ben"
            # A wrong admin token: refused, compared as digests.
            assert _answer(ben, {"type": "snapshot", "id": 1, "token": "y" * 48})["refused"] == "token"
            # Sound only at 8-48 kHz.
            assert "8 to 48 kHz" in _answer(ben, {"type": "audio", "rate": 96001})["error"]
            assert "8 to 48 kHz" in _answer(ben, {"type": "audio", "rate": 4000})["error"]
        ws.send(json.dumps({"type": "leave"}))


@needs_godot
def test_godot_refuses_another_origin_and_closes_guessers_and_floods(godot_join):
    from websockets.exceptions import ConnectionClosed, InvalidStatus

    world = godot_join
    with pytest.raises(InvalidStatus) as refused:
        with _ws(world.url, origin="http://evil.example.com"):
            pass
    assert refused.value.response.status_code == 403
    port = world.url.split(":")[2].split("/")[0]
    with _ws(world.url, origin=f"http://127.0.0.1:{port}") as own:       # its own origin
        assert _answer(own, {"type": "hello", "id": 1})["type"] == "hello"
    with pytest.raises(ConnectionClosed):
        with _ws(world.url) as guesser:
            for _ in range(10):
                _answer(guesser, {"type": "join", "name": "Ada", "kind": "being", "token": "guess"})
    with pytest.raises(ConnectionClosed):
        with _ws(world.url) as flood:
            for _ in range(3000):
                flood.send(json.dumps({"type": "ping", "id": 0}))
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                flood.recv(timeout=30)
    # A plain HTTP request is not a WebSocket: refused at the door.
    with socket.create_connection(("127.0.0.1", int(port)), timeout=10) as raw:
        raw.sendall(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
        assert raw.recv(200).startswith(b"HTTP/1.1 400")


@needs_godot
def test_godot_guests_and_a_cap_on_sessions(tmp_path):
    from websockets.exceptions import InvalidStatus

    world = GodotWorld(extra=["--visitors-file", str(_visitors(tmp_path)), "--no-people", "--allow-guests",
                              "--max-sessions", "2"])
    try:
        with _ws(world.url) as one, _ws(world.url) as two:
            first = _answer(one, {"type": "join", "name": "Anna?", "kind": "visitor"})
            assert first["type"] == "joined" and first["name"] == "guest 1" and first["guest"]
            assert _answer(two, {"type": "join", "name": "Anna", "kind": "visitor"})["refused"] == "token"
            with pytest.raises(InvalidStatus) as full:
                with _ws(world.url):
                    pass
            assert full.value.response.status_code == 503
    finally:
        out = world.output()
        world.close()
    assert "guests may join as 'guest N'" in out and "SCRIPT ERROR" not in out, out[-3000:]


@needs_godot
def test_godot_refuses_a_token_file_that_is_a_link(tmp_path):
    target = tmp_path / "planted"
    target.write_text("chosen-by-someone-else-" + "z" * 30 + "\n")
    link = tmp_path / "being-token"
    link.symlink_to(target)
    with pytest.raises(RuntimeError) as exited:
        GodotWorld(extra=["--being-token-file", str(link), "--no-people"])
    assert "symbolic link" in str(exited.value)


@needs_godot
def test_the_visit_client_joins_with_its_token_and_not_without(godot_join, tmp_path):
    from test_research_visit import Godot

    key = tmp_path / "anna.token"
    key.write_text(ANNA + "\n")
    key.chmod(0o600)
    port = godot_join.url.split(":")[2].split("/")[0]
    common = ["--visit", f"127.0.0.1:{port}", "--quality", "low", "--placeholders", "--quit-after", "60",
              "--admin-token-file", str(tmp_path / "none")]               # not the owner's PC
    with_token = Godot(common + ["--name", "Anna", "--join-token-file", str(key)], tmp_path / "anna.log")
    without = Godot(common + ["--name", "Anna"], tmp_path / "impostor.log")
    try:
        with_token.wait_for(lambda: "you are in the world as Anna" in with_token.output(), 90, "Anna to join")
        without.wait_for(lambda: "joins only with their own join token" in without.output(), 90,
                         "the impostor to be refused")
        assert "you are in the world as" not in without.output()
        assert ANNA not in with_token.output()                          # the token is never printed
    finally:
        with_token.close()
        without.close()


# ------------------------------------------------------------- issuing the tokens
def test_participants_issue_join_tokens_and_the_visitors_file(tmp_path, capsys):
    from brain.research.participants import Registry, main

    root, visitors = tmp_path / "research", tmp_path / "world" / "visitors.json"
    common = ["--root", str(root), "--visitors-file", str(visitors)]
    assert main(common + ["add", "Anna Ruiz", "--role", "researcher", "--consent-version", "1"]) == 0
    assert main(common + ["add", "Marit", "--role", "household"]) == 0
    token_file = root / "join" / "R01.token"
    assert stat.S_IMODE(token_file.stat().st_mode) == 0o600 and stat.S_IMODE(token_file.parent.stat().st_mode) == 0o700
    token = token_file.read_text().strip()
    out = capsys.readouterr().out
    assert token not in out and str(token_file) in out                  # the path is printed, never the token
    entry = Registry.at(root).find("Anna Ruiz")[1]
    assert entry["join"]["sha256"] == digest(token) and "join" not in Registry.at(root).find("Marit")[1]
    assert read_visitors(visitors) == {"anna ruiz": ("Anna Ruiz", digest(token))}
    assert stat.S_IMODE(visitors.stat().st_mode) == 0o600 and token not in visitors.read_text()
    rules = JoinRules(ADMIN, BEING, visitors)
    assert rules.admit("visitor", "Anna Ruiz", token).ok
    # A new token: the old one stops.
    assert main(common + ["token", "R01"]) == 0
    fresh = token_file.read_text().strip()
    assert fresh != token and not rules.admit("visitor", "Anna Ruiz", token).ok
    assert rules.admit("visitor", "Anna Ruiz", fresh).ok
    assert main(common + ["token", "Marit"]) == 1                        # the house's models do not visit


def test_withdrawing_takes_the_name_out_of_the_visitors_file(tmp_path):
    from brain.research.participants import Registry, main

    root, visitors = tmp_path / "research", tmp_path / "visitors.json"
    common = ["--root", str(root), "--visitors-file", str(visitors)]
    assert main(common + ["add", "Ben", "--role", "researcher", "--consent-version", "1"]) == 0
    assert "ben" in read_visitors(visitors)
    code = main(common + ["withdraw", "Ben", "--yes", "--checkpoint", "", "--household-memory", "",
                          "--journal", ""])
    assert code in (0, 4)
    assert read_visitors(visitors) == {} and not (root / "join" / "R01.token").exists()
    assert all("join" not in entry for entry in Registry.at(root).people.values())


def test_a_join_under_the_name_of_one_who_withdrew_is_refused_saying_so(tmp_path):
    """The world learns who withdrew from the visitors file: a salted digest of each name,
    never the name. A visitor's join under it is refused, with a guest's door open and with
    the owner's token alike, and the refusal says they withdrew; once they consent again
    their new token lets them in under their name."""
    from brain.research.participants import main

    root, visitors = tmp_path / "research", tmp_path / "visitors.json"
    common = ["--root", str(root), "--visitors-file", str(visitors)]
    assert main(common + ["add", "Quinlan", "--role", "researcher", "--consent-version", "1"]) == 0
    assert main(common + ["withdraw", "Quinlan", "--yes", "--checkpoint", "", "--household-memory", "",
                          "--journal", "", "--experiments", ""]) in (0, 4)
    assert "quinlan" not in visitors.read_text().lower() and read_visitors(visitors) == {}
    salt, names = read_withdrawn(visitors)
    assert len(names) == 1 and name_digest("Quinlan", salt) in names
    rules = JoinRules(ADMIN, BEING, visitors, allow_guests=True)
    for name, token in (("Quinlan", ""), (" quinlan", "made-up-token"), ("QUINLAN", ADMIN)):
        refused = rules.admit("visitor", name, token)
        assert not refused.ok and not refused.about_token and "withdrew" in refused.error, (name, token)
    assert rules.admit("visitor", "Someone", "").name == "guest 1"     # the door is open to others
    time.sleep(0.01)
    assert main(common + ["add", "Quinlan", "--role", "researcher", "--consent-version", "1"]) == 0
    token = (root / "join" / "R02.token").read_text().strip()        # a new pseudonym, a new token
    assert read_withdrawn(visitors) == ("", frozenset())
    assert rules.admit("visitor", "Quinlan", token).name == "Quinlan"

