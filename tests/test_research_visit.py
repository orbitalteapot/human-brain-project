"""A researcher's visit: the visit client in research mode against a stand-in research API.

The stand-in speaks the life's research API (``docs/research/contract.md`` section 3:
``/api/research/sessions``, ``.../end``, ``markers``, ``notes``, ``state``), checks the
Bearer token and keeps every call it was sent. The realistic world runs under Godot
headless and the visit client joins it in research mode, driven by its scripted
options (``--research-begin``, ``--research-mark``, ``--research-end``), as a scripted
protocol would drive it. Skipped without a Godot 4.3+ binary (``GODOT_BIN``).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "world" / "realistic"
TOKEN = "test-token-6f1d0c9a2b7e4f58"


# ------------------------------------------------------- the stand-in research API --
class StandIn:
    """The research API as the contract has it, in memory. ``calls`` holds
    ``(method, path, authorization, body)`` for every request, refused ones included."""

    STATE = {"seq": 41, "t": 0.0, "day": "2027-01-05", "kind": "state", "who": "entity", "tick": 812,
             "data": {"needs": {"hunger": 0.62, "fatigue": 0.18, "cold": 0.0, "heat": 0.0, "pain": 0.05,
                                "injury": 0.0},
                      "valence": -0.31, "arousal": 0.47, "confidence": 0.72, "disturbance": 0.12,
                      "policy": {"approach": 0.41, "look": 0.22, "say": 0.17, "wait": 0.1, "grab": 0.1},
                      "asleep": False, "night": "", "place": "hall", "posture": "standing",
                      "holding": None}}

    def __init__(self, token: str = TOKEN):
        self.token = token
        self.calls = []
        self.sessions = {}
        self.paused = None                 # the welfare pause in force, as the record has it
        self.seq = 100
        self.lock = threading.Lock()
        stand_in = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):          # quiet
                pass

            def do_GET(self):
                stand_in.answer(self, "GET")

            def do_POST(self):
                stand_in.answer(self, "POST")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def answer(self, request, method: str) -> None:
        length = int(request.headers.get("Content-Length") or 0)
        raw = request.rfile.read(length) if length else b""
        try:
            body = json.loads(raw) if raw else None
        except ValueError:
            body = raw.decode("utf-8", "replace")
        authorization = request.headers.get("Authorization", "")
        path = request.path
        with self.lock:
            self.calls.append((method, path, authorization, body))
            status, value = self.route(method, path, authorization, body)
        data = json.dumps(value).encode()
        request.send_response(status)
        request.send_header("Content-Type", "application/json")
        request.send_header("Content-Length", str(len(data)))
        request.end_headers()
        request.wfile.write(data)

    def row(self, kind: str, data: dict, who: str) -> dict:
        self.seq += 1
        return {"seq": self.seq, "t": time.time(), "day": "2027-01-05", "kind": kind, "who": who,
                "session": next((s for s, i in self.sessions.items() if not i["ended"]), None), "data": data,
                "prev": "0" * 64, "hash": "1" * 64}

    def route(self, method: str, path: str, authorization: str, body):
        if authorization != f"Bearer {self.token}":
            return 401, {"error": "a research token is needed (Authorization: Bearer ...)"}
        if method == "GET" and path == "/api/research/sessions":
            return 200, list(self.sessions.values())
        if method == "GET" and path == "/api/research/head":
            return 200, {"seq": self.seq, "hash": "1" * 64, "day": "2027-01-05", "t": time.time()}
        if method == "GET" and path == "/api/research/state":
            return 200, {**self.STATE, "t": time.time()}
        if not isinstance(body, dict):
            return 400, {"error": "send a JSON object"}
        if method == "POST" and path == "/api/research/sessions":
            if not body.get("title"):
                return 400, {"error": '"title" is required'}
            if self.paused is not None:               # contract §3: the welfare pause
                return 423, {"error": self.paused["message"], "paused": self.paused}
            sid = f"s-20270105-1402{len(self.sessions):02d}-a1b2"
            row = self.row("session.begin", {k: body.get(k) for k in ("title", "protocol", "participants",
                                                                       "learn", "notes", "live")}, body.get("who", ""))
            self.sessions[sid] = {"id": sid, **{k: body.get(k) for k in ("title", "protocol", "participants", "learn",
                                                                       "notes", "live")},
                                  "meta": body.get("meta") or {}, "started": time.time(), "ended": None,
                                  "first_seq": row["seq"]}
            return 200, {"id": sid}
        match = re.fullmatch(r"/api/research/sessions/([^/]+)/end", path)
        if method == "POST" and match:
            info = self.sessions.get(match.group(1))
            if info is None or info["ended"]:
                return 404, {"error": f"no open session {match.group(1)}"}
            row = self.row("session.end", {"reason": body.get("reason", "")}, body.get("who", ""))
            info.update(ended=row["t"], last_seq=row["seq"], end_reason=body.get("reason", ""))
            return 200, info
        if method == "POST" and path == "/api/research/markers":
            if not body.get("label"):
                return 400, {"error": '"label" is required'}
            return 200, self.row("marker", {"label": body["label"], "note": body.get("note", "")}, body.get("who", ""))
        if method == "POST" and path == "/api/research/notes":
            if not body.get("text"):
                return 400, {"error": '"text" is required'}
            return 200, self.row("note", {"text": body["text"]}, body.get("who", ""))
        return 404, {"error": "not found"}

    def of(self, method: str, path: str):
        return [c for c in list(self.calls) if c[0] == method and c[1] == path]

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


#: The pause as ``brain/research/record.py`` words it, after a welfare rule ended a session.
PAUSE = {"seq": 812, "t": 1799162520.0, "rule": "pain", "sessions": ["s-20270105-140200-a1b2"],
         "message": "No research session may begin until after its next night: the welfare rule 'pain' "
                    "ended the research sessions at 2027-01-05 14:02 UTC (pain held at or above 0.6 for "
                    "30 s). The owner can lift this sooner: python -m brain.research resume --reason TEXT"}


def test_the_stand_in_speaks_the_contract():
    """The stand-in itself, as the contract has it, before anything is tested against it."""
    import urllib.error
    import urllib.request

    api = StandIn()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(method, path, body=None, token=TOKEN):
        request = urllib.request.Request(api.url + path, method=method,
                                         data=None if body is None else json.dumps(body).encode(),
                                         headers={"Authorization": f"Bearer {token}",
                                                  "Content-Type": "application/json"})
        try:
            with opener.open(request, timeout=5) as answer:
                return answer.status, json.loads(answer.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    try:
        assert call("GET", "/api/research/sessions", token="wrong")[0] == 401
        status, begun = call("POST", "/api/research/sessions", {"title": "t", "participants": []})
        assert status == 200 and begun["id"].startswith("s-")
        assert call("POST", "/api/research/markers", {"label": "x", "who": "Anna"})[1]["kind"] == "marker"
        status, info = call("POST", f"/api/research/sessions/{begun['id']}/end", {"reason": ""})
        assert status == 200 and info["ended"] and info["last_seq"] > info["first_seq"]
        assert call("GET", "/api/research/state")[1]["data"]["valence"] == -0.31
        api.paused = PAUSE
        status, refused = call("POST", "/api/research/sessions", {"title": "t", "participants": []})
        assert status == 423 and refused == {"error": PAUSE["message"], "paused": PAUSE}
    finally:
        api.close()


# -------------------------------------------------------------------- Godot --
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _godot():
    candidates = [os.environ.get("GODOT_BIN"), shutil.which("godot"), shutil.which("godot4")]
    sys.path.insert(0, str(PROJECT))
    try:
        import get_godot
        found = get_godot.find_binary()
        candidates.append(str(found) if found else None)
    finally:
        sys.path.remove(str(PROJECT))
    for path in candidates:
        if not path:
            continue
        try:
            out = subprocess.run([path, "--headless", "--version"], capture_output=True, text=True, timeout=60).stdout
        except (OSError, subprocess.TimeoutExpired):
            continue
        found = re.search(r"(\d+)\.(\d+)", out)
        if found and (int(found.group(1)), int(found.group(2))) >= (4, 3):
            return path
    return None


GODOT = _godot()
needs_godot = pytest.mark.skipif(GODOT is None, reason="no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")


class Godot:
    """A Godot process in its own process group, its output in a file."""

    def __init__(self, args, log: Path, render: bool = False):
        command = [GODOT, "--path", str(PROJECT)]
        if render:
            command = ["xvfb-run", "-a", "-s", "-screen 0 1280x720x24"] + command + ["--rendering-driver", "opengl3"]
        else:
            command.insert(1, "--headless")
        self.log_path = log
        self.log = open(log, "w+")
        self.process = subprocess.Popen(command + ["--"] + list(args), stdout=self.log, stderr=subprocess.STDOUT,
                                        start_new_session=True)

    def output(self) -> str:
        self.log.flush()
        return self.log_path.read_text(errors="replace")

    def wait_for(self, predicate, seconds: float, what: str) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if predicate():
                return
            if self.process.poll() is not None:
                raise AssertionError(f"Godot exited before {what}:\n" + self.output()[-4000:])
            time.sleep(0.2)
        raise AssertionError(f"timed out waiting for {what}:\n" + self.output()[-4000:])

    def close(self) -> None:
        def signal_group(sig) -> None:
            try:
                os.killpg(self.process.pid, sig)
            except (ProcessLookupError, PermissionError):
                pass

        signal_group(signal.SIGTERM)
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            signal_group(signal.SIGKILL)
            self.process.wait(timeout=10)
        signal_group(signal.SIGKILL)
        self.log.close()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """The realistic world, headless, for the visit clients to join."""
    port = _free_port()
    folder = tmp_path_factory.mktemp("research-visit")
    # The researchers who visit, each with a join token of their own (world/join_tokens.py):
    # the visitors file holds only the digests; each visit client is given its own file.
    from world.join_tokens import digest, write_visitors

    joins = {name: f"join-{name.lower()}-" + "0123456789abcdef" * 2 for name in RESEARCHERS}
    write_visitors(folder / "visitors.json", {name: {"sha256": digest(token)} for name, token in joins.items()})
    for name, token in joins.items():
        (folder / f"{name}.join").write_text(token + "\n")
        (folder / f"{name}.join").chmod(0o600)
    server = Godot(["--server", "--clock", "sim", "--start", "09:00", "--port", str(port), "--no-people",
                    "--quality", "low", "--placeholders", "--quit-after", "900",
                    "--admin-token-file", str(folder / "admin.token"), "--being-token-file", str(folder / "being.token"),
                    "--visitors-file", str(folder / "visitors.json")], folder / "world.log")

    def listening() -> bool:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return True
        except OSError:
            return False

    try:
        server.wait_for(listening, 120, "the world to listen")
        server.port, server.folder = port, folder
        yield server
    finally:
        out = server.output()
        server.close()
    assert "SCRIPT ERROR" not in out, out[-4000:]


@pytest.fixture
def api():
    stand_in = StandIn()
    yield stand_in
    stand_in.close()


#: Who visits in these tests (each has a join token: the world fixture).
RESEARCHERS = ("Anna", "Ben", "Cleo", "Dara", "Eve", "Fay")


def visit(world, name: str, *args, log: str, render: bool = False) -> Godot:
    return Godot(["--visit", f"127.0.0.1:{world.port}", "--name", name, "--quality", "low", "--placeholders",
                  "--join-token-file", str(world.folder / f"{name}.join"), "--quit-after", "120", *args],
                 world.folder / log, render=render)


def token_file(world, token: str = TOKEN) -> str:
    path = world.folder / f"token-{abs(hash(token))}"
    path.write_text(token + "\n")
    path.chmod(0o600)
    return str(path)


def _bodies(calls):
    return [c[3] for c in calls]


@needs_godot
def test_a_scripted_session_reaches_the_record(world, api):
    """Begin, two markers, end: exactly those calls, in order, with the right bodies and
    the token; the observer panel polls the state while it is open."""
    client = visit(world, "Anna", "--research", api.url, "--research-token-file", token_file(world),
                   "--research-with", "Ben,Cleo:guest", "--protocol", "mirror-mark-1", "--no-learn",
                   "--marker-labels", "mark placed,looked at mirror", "--observer",
                   "--research-begin", "Mirror, first visit",
                   "--research-mark", "mark placed", "--research-mark-after", "0.5",
                   "--research-mark", "looked at mirror",
                   "--research-end", "--research-end-after", "1.5", log="scripted.log")
    try:
        client.wait_for(lambda: api.of("POST", "/api/research/sessions/s-20270105-140200-a1b2/end"), 90,
                        "the session to end")
        client.wait_for(lambda: "research: session s-20270105-140200-a1b2 ended" in client.output(), 20,
                        "the end to be confirmed")
    finally:
        out = client.output()
        client.close()
    writes = [c for c in api.calls if c[0] == "POST"]
    assert [c[1] for c in writes] == ["/api/research/sessions", "/api/research/markers", "/api/research/markers",
                                      "/api/research/sessions/s-20270105-140200-a1b2/end"]
    assert {c[2] for c in api.calls} == {f"Bearer {TOKEN}"}                      # every call, the token
    begin, first, second, end = _bodies(writes)
    assert begin == {"title": "Mirror, first visit", "protocol": "mirror-mark-1", "learn": False, "notes": "",
                     "live": True, "who": "Anna",
                     "participants": [{"name": "Anna", "role": "researcher"}, {"name": "Ben", "role": "researcher"},
                                      {"name": "Cleo", "role": "guest"}]}             # no meta: not blind
    assert first == {"label": "mark placed", "note": "", "who": "Anna"}
    assert second == {"label": "looked at mirror", "note": "", "who": "Anna"}
    assert end == {"reason": "scripted end", "who": "Anna"}
    assert api.of("GET", "/api/research/sessions")                                # checked at start
    assert api.of("GET", "/api/research/state")                                   # the panel was open
    assert "research: marker 'mark placed' · seq 102" in out
    assert "research: marker 'looked at mirror' · seq 103" in out
    assert "rows 101 to 104" in out
    assert TOKEN not in out and "SCRIPT ERROR" not in out, out[-4000:]


@needs_godot
def test_a_blind_observer_never_sees_the_inside(world, api):
    client = visit(world, "Ben", "--research", api.url, "--research-token-file", token_file(world), "--blind",
                   "--observer", "--research-begin", "Blind rating", "--research-mark", "touched mark",
                   "--research-mark-after", "0.3", "--research-end", "--research-end-after", "2.5", log="blind.log")
    try:
        client.wait_for(lambda: "research: session s-20270105-140200-a1b2 ended" in client.output(), 90,
                        "the blind session to end")
    finally:
        out = client.output()
        client.close()
    begin = api.of("POST", "/api/research/sessions")
    assert len(begin) == 1 and begin[0][3]["meta"] == {"blind": True} and begin[0][3]["learn"] is True
    assert begin[0][3]["participants"] == [{"name": "Ben", "role": "researcher"}]
    assert not api.of("GET", "/api/research/state")                                # not once
    assert [c[3]["label"] for c in api.of("POST", "/api/research/markers")] == ["touched mark"]
    assert "(blind)" in out and "SCRIPT ERROR" not in out, out[-4000:]


@needs_godot
def test_a_wrong_token_is_said_plainly_and_the_visit_goes_on(world, api):
    wrong = "not-the-token-1234567890"
    client = visit(world, "Cleo", "--research", api.url, "--research-token-file", token_file(world, wrong),
                   "--observer", "--research-begin", "Never begun", "--research-mark", "lost",
                   "--research-end", log="wrong.log")
    try:
        client.wait_for(lambda: api.of("POST", "/api/research/sessions") and api.of("GET", "/api/research/state"),
                        90, "the refused calls")
        client.wait_for(lambda: "research error: begin session: HTTP 401" in client.output(), 20,
                        "the refusal to be shown")
        time.sleep(3.0)                                         # the script would have marked and ended by now
        assert client.process.poll() is None                    # still visiting
        out = client.output()
    finally:
        client.close()
    assert "research error: the research API: HTTP 401, the token was refused: a research token is needed" in out
    assert "the scripted steps were not taken: the session did not begin" in out
    assert "research error: observer: HTTP 401" in out
    assert not api.of("POST", "/api/research/markers")                             # no mark without its session
    assert "you are in the world as Cleo" in out
    assert wrong not in out and "SCRIPT ERROR" not in out, out[-4000:]


@needs_godot
def test_an_address_off_the_home_network_is_refused(world, api):
    client = visit(world, "Dara", "--research", "http://8.8.8.8:8080", "--research-token-file", token_file(world),
                   "--research-begin", "Never sent", "--observer", log="refused.log")
    try:
        client.wait_for(lambda: "you are in the world as Dara" in client.output(), 90, "the visit to join")
        time.sleep(2.0)
        out = client.output()
        assert client.process.poll() is None
    finally:
        client.close()
    assert "research: http://8.8.8.8:8080 is not on the home network: refused, research mode is off" in out
    assert "research error" not in out and TOKEN not in out and "SCRIPT ERROR" not in out, out[-4000:]
    assert api.calls == []


@needs_godot
def test_a_session_left_open_is_taken_up_and_ended(world, api):
    """The client closed mid-session: the next visit by the same researcher takes the open
    session up (and only theirs), so it can be ended from the visit."""
    for sid, who in (("s-20270105-090000-0000", "Erik"), ("s-20270105-100000-0001", "Eve")):
        api.sessions[sid] = {"id": sid, "title": "left open", "protocol": "", "learn": True, "notes": "", "live": True,
                             "participants": [{"name": who, "role": "researcher"}], "meta": {},
                             "started": time.time() - 60, "ended": None, "first_seq": 7}
    client = visit(world, "Eve", "--research", api.url, "--research-token-file", token_file(world),
                   "--research-end", "--research-end-after", "0.5", log="resume.log")
    try:
        client.wait_for(lambda: api.of("POST", "/api/research/sessions/s-20270105-100000-0001/end"), 90,
                        "the session left open to end")
    finally:
        out = client.output()
        client.close()
    assert "session s-20270105-100000-0001 is still open: taken up" in out
    assert not api.of("POST", "/api/research/sessions")                            # nothing new begun
    assert api.sessions["s-20270105-090000-0000"]["ended"] is None                 # another's stays open
    assert "SCRIPT ERROR" not in out, out[-4000:]


@needs_godot
def test_the_welfare_pause_is_said_plainly_and_the_visit_goes_on(world, api):
    """A welfare rule ended a session: the API answers a begin with 423 and the reason. The
    visit says it in the API's own words (the talk log, and the HUD until a session
    begins), takes none of the scripted steps, and goes on; once the pause is lifted, a
    session begins and the pause is no longer shown."""
    api.paused = PAUSE
    client = visit(world, "Fay", "--research", api.url, "--research-token-file", token_file(world),
                   "--research-begin", "After the pause", "--research-mark", "never marked",
                   "--research-mark-after", "0.5", log="paused.log")
    try:
        client.wait_for(lambda: "research paused:" in client.output(), 90, "the pause to be shown")
        time.sleep(2.0)                                          # the scripted mark would be due by now
        assert client.process.poll() is None                     # still visiting
        out = client.output()
    finally:
        client.close()
    assert "research paused: begin session refused. " + PAUSE["message"] in out
    assert "the scripted steps were not taken: the session did not begin" in out
    assert "HTTP 423" not in out                                 # the reason, not a status code
    assert len(api.of("POST", "/api/research/sessions")) == 1 and not api.of("POST", "/api/research/markers")
    assert "you are in the world as Fay" in out
    assert TOKEN not in out and "SCRIPT ERROR" not in out, out[-4000:]
