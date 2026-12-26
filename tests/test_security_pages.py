"""Security: the life's own page never turns remembered words into markup.

What the being remembers is what people said to it, and visitors type what they say. The
life's page showed remembered words with ``innerHTML``: a visitor's
``<img src=x onerror=...>`` became a script in the owner's page the moment the owner
looked at its memories — the page that approves the tools the being wrote. Here: no
``innerHTML`` assignment in the life's page interpolates text that comes from a person,
and the page's script is still valid JavaScript.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "brain" / "interface" / "static" / "index.html", ROOT / "brain" / "interface" / "static" / "mind.html"]
#: Fields that hold what a person said or is called.
PERSONAL = ("text", "speaker", "name", "who", "said", "heard", "reply", "note", "label", "title")


def _scripts(html: str):
    return re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S | re.I)


def _assignments(script: str):
    """Each ``x.innerHTML = ...`` statement (to the ``;`` that ends it at a line end)."""
    return re.findall(r"innerHTML\s*=(.*?);\s*$", script, flags=re.S | re.M)


@pytest.mark.parametrize("page", [p for p in PAGES if p.exists()], ids=lambda p: p.name)
def test_no_person_text_goes_through_innerHTML(page):
    for script in _scripts(page.read_text(encoding="utf-8")):
        for statement in _assignments(script):
            for field in PERSONAL:
                assert not re.search(r"\$\{[^}]*\b\w+\." + field + r"\b", statement), (page.name, statement[:200])


@pytest.mark.skipif(shutil.which("node") is None, reason="no node to check the script's syntax")
def test_the_life_page_script_is_valid(tmp_path):
    page = PAGES[0].read_text(encoding="utf-8")
    script = tmp_path / "page.js"
    script.write_text("\n".join(s for s in _scripts(page) if s.strip()))
    done = subprocess.run(["node", "--check", str(script)], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr


# ------------------------------------------------------------------ the life's page (M10)
def _life_page(tmp_path, **options):
    """The life's page app with a session-less training dashboard (no model to build)."""
    from brain.interface.server import Broadcast, create_app

    return create_app(dashboard=Broadcast(), mode="training", **options)


def _client(app, host="192.168.1.20", **options):
    from fastapi.testclient import TestClient

    return TestClient(app, client=(host, 50000), **options)


def test_every_route_but_the_two_pages_needs_the_page_token(tmp_path):
    from brain.interface.server import OPEN_PAGES, bearer

    app = _life_page(tmp_path)
    bare = _client(app)
    owner = _client(app, headers=bearer(app))
    routes = [r for r in app.routes if getattr(r, "methods", None) and not r.path.startswith("/api/research")
              and not r.path.startswith(("/docs", "/redoc", "/openapi"))]
    assert {r.path for r in routes} >= {"/api/state", "/api/memory", "/api/pipeline", "/api/control",
                                        "/api/settings", "/api/say", "/api/name", "/api/tools/approve",
                                        "/api/mind", "/events"}
    for route in routes:
        for method in route.methods - {"HEAD"}:
            if route.path in OPEN_PAGES and method == "GET":
                page = bare.get(route.path)
                assert page.status_code == 200 and "token-gate" in page.text      # the form, no data
                assert page.headers["cache-control"] == "no-store"
                # Framed by the owner's console on the same host alone (brain/console: Talk, Mind).
                assert page.headers["content-security-policy"] == "frame-ancestors 'self' http://testserver:8070"
                assert "x-frame-options" not in page.headers
                continue
            answer = bare.request(method, route.path, json={} if method == "POST" else None)
            assert answer.status_code == 401, (method, route.path, answer.status_code)
    assert owner.get("/api/state").status_code == 200
    assert owner.get("/api/state").headers["x-frame-options"] == "DENY"
    wrong = _client(app, headers={"Authorization": "Bearer " + "0" * 48})
    assert wrong.get("/api/state").status_code == 401
    # Never in the address.
    assert bare.get("/api/state", params={"token": app.state.page_token}).status_code == 401


def test_the_page_answers_the_home_network_and_home_names_only(tmp_path, monkeypatch):
    from brain.interface.server import bearer

    monkeypatch.delenv("HBP_HOME_NAMES", raising=False)
    app = _life_page(tmp_path)
    assert _client(app, host="8.8.8.8", headers=bearer(app)).get("/api/state").status_code == 403
    rebound = _client(app, headers=bearer(app), base_url="http://rebind.attacker.net:8080")
    assert rebound.get("/api/state").status_code == 403
    assert rebound.get("/").status_code == 403
    named = _client(app, headers=bearer(app), base_url="http://spark.local:8080")
    assert named.get("/api/state").status_code == 200


def test_the_pipeline_route_reads_its_one_file(tmp_path):
    import json

    from brain.interface.server import bearer

    state = tmp_path / "pipeline.state.json"
    state.write_text(json.dumps({"stages": {"reading": {"status": "done"}}}))
    secret = tmp_path / "participants.json"
    secret.write_text(json.dumps({"people": {"Anna Ruiz": {"pseudonym": "R01"}}}))
    app = _life_page(tmp_path, pipeline_state=state)
    owner = _client(app, headers=bearer(app))
    for path in (str(secret), "../" * 8 + str(secret), "research/participants.json"):
        answer = owner.get("/api/pipeline", params={"path": path})
        assert answer.status_code == 200 and "Anna" not in answer.text and answer.json()["stages"]


def test_changes_need_json_from_this_page_and_a_bounded_body(tmp_path):
    from brain.interface.server import MAX_BODY, bearer

    app = _life_page(tmp_path)
    owner = _client(app, headers=bearer(app))
    assert owner.post("/api/control", json={"action": "pause"}).json()["paused"] is True
    assert owner.post("/api/control", content=b'{"action": "resume"}',
                      headers={"content-type": "text/plain"}).status_code == 415
    assert owner.post("/api/control", json={"action": "resume"},
                      headers={"origin": "http://elsewhere.example"}).status_code == 403
    big = b'{"action": "' + b"x" * (MAX_BODY + 1) + b'"}'
    assert owner.post("/api/control", content=big, headers={"content-type": "application/json"}).status_code == 413
    assert app.state.dashboard.paused                                     # nothing above resumed it


def test_the_socket_checks_origin_first_then_wants_the_token(tmp_path, monkeypatch):
    import base64

    from starlette.websockets import WebSocketDisconnect

    import brain.interface.mindview as mindview
    from brain.interface.server import MAX_PIXELS, Broadcast, bearer, create_app

    monkeypatch.setattr(mindview, "MindView", lambda **_: None)       # no brain to picture here
    session = _FakeSession()
    app = create_app(session=session, dashboard=Broadcast(), mode="live")
    bare = _client(app)
    with pytest.raises(WebSocketDisconnect):                          # another site: refused before accept
        with bare.websocket_connect("/live", headers={"origin": "http://elsewhere.example"}) as ws:
            ws.receive_json()
    with bare.websocket_connect("/live") as ws:                         # no token first: closed
        ws.send_json({"type": "status"})
        assert "token" in ws.receive_json()["error"]
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()
    with bare.websocket_connect("/live") as ws:                         # a browser: the token first
        ws.send_json({"type": "auth", "token": app.state.page_token})
        assert ws.receive_json() == {"type": "auth", "ok": True}
        ws.send_json({"type": "status"})
        assert ws.receive_json()["type"] == "status"
        # Frames and sound are checked before they are decoded.
        side = int(MAX_PIXELS ** 0.5) + 2
        ws.send_json({"type": "frame", "width": side, "height": side, "data": "AAAA"})
        assert "bad frame" in ws.receive_json()["error"]
        ws.send_json({"type": "frame", "width": 2, "height": 2, "data": base64.b64encode(bytes(15)).decode()})
        assert "bad frame" in ws.receive_json()["error"]
        ws.send_json({"type": "audio", "sample_rate": 96001, "data": ""})
        assert "bad sound" in ws.receive_json()["error"]
        ws.send_json({"type": "frame", "width": 2, "height": 2, "data": base64.b64encode(bytes(16)).decode()})
        ws.send_json({"type": "status"})
        assert ws.receive_json()["type"] == "status" and session.seen == 1
    with _client(app, headers=bearer(app)).websocket_connect("/live") as ws:   # a program: the header
        ws.send_json({"type": "status"})
        assert ws.receive_json()["type"] == "status"


class _FakeSession:
    """Just enough of an InteractionSession for the socket."""

    def __init__(self):
        self.seen = 0

    def summary(self):
        return {"age_years": 0.0}

    def see(self, frame):
        self.seen += 1

    def listen(self, chunk, rate):
        pass

    def save(self):
        pass


def test_the_life_pages_keep_the_token_out_of_addresses_and_scripts_stay_valid(tmp_path):
    for page in PAGES + [ROOT / "brain" / "interface" / "static" / "dashboard.html"]:
        html = page.read_text(encoding="utf-8")
        assert "sessionStorage" in html and "Authorization" in html, page.name
        assert not re.search(r"[?&]token=", html), page.name
        assert "new EventSource" not in html, page.name                # it cannot send the token
        if shutil.which("node") is not None:
            script = tmp_path / (page.stem + ".js")
            script.write_text("\n".join(s for s in _scripts(html) if s.strip()))
            done = subprocess.run(["node", "--check", str(script)], capture_output=True, text=True, timeout=60)
            assert done.returncode == 0, (page.name, done.stderr)


def test_the_research_api_answers_home_names_and_bounded_bodies_only(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from brain.interface.server import create_app
    from brain.research.capture import Capture, research_token
    from brain.research.record import ResearchRecord

    monkeypatch.delenv("HBP_HOME_NAMES", raising=False)
    root = tmp_path / "research"
    record = ResearchRecord(root, provenance_of={"commit": "test"})
    auth = {"Authorization": f"Bearer {research_token(root)}"}
    app = create_app(research=Capture(record, log=lambda *_: None))
    try:
        home = TestClient(app, client=("192.168.1.20", 50000))
        assert home.get("/api/research/head", headers=auth).status_code == 200
        rebound = TestClient(app, client=("192.168.1.20", 50000), base_url="http://rebind.attacker.net:8080")
        assert rebound.get("/api/research/head", headers=auth).status_code == 403
        assert home.get("/api/research/head", params={"token": research_token(root)}).status_code == 401
        big = b'{"text": "' + b"x" * (2 << 20) + b'"}'
        assert home.post("/api/research/notes", headers={**auth, "content-type": "application/json"},
                         content=big).status_code == 413
        # The research token does not open the owner's page, nor the page token the research API.
        assert home.get("/api/state", headers=auth).status_code == 401
        assert home.get("/api/research/head",
                        headers={"Authorization": f"Bearer {app.state.page_token}"}).status_code == 401
    finally:
        record.close()


def test_a_researchers_token_copy_is_read_as_an_owners_token_file(tmp_path):
    from brain.research.client import token_from

    copy = tmp_path / "research-token"
    copy.write_text("a-copy-of-the-research-token\n")
    copy.chmod(0o644)
    assert token_from(copy) == "a-copy-of-the-research-token"
    assert oct(copy.stat().st_mode & 0o777) == "0o600"
    link = tmp_path / "linked"
    link.symlink_to(copy)
    with pytest.raises(PermissionError):
        token_from(link)
    empty = tmp_path / "empty"
    empty.write_text("\n")
    with pytest.raises(ValueError):
        token_from(empty)
