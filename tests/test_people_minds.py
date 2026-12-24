"""The people's minds from the owner's small models, configured in one place.

``world/minds.json`` names an OpenAI-compatible endpoint per person (llama.cpp on a phone,
Ollama on a PC). A fake endpoint stands in here (an HTTP server serving ``/v1/models`` and
``/v1/chat/completions``); another person's endpoint is a port nothing listens on. Both
worlds — the reference one (``world.people_minds.PeopleMinds``) and the realistic one
(``minds.gd``, when a Godot binary is available) — let the person with a reachable model
talk through it, and the person whose model does not answer talk with templates. Facts
are still answered from beliefs, never by the model.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from world import Action, World
from world.people_minds import Endpoint, MindsConfig, PeopleMinds, for_world, probe, status

MARKER = "(from the phone's model)"


class FakeModel:
    """An OpenAI-compatible server: what llama-server or Ollama answer, in miniature."""

    def __init__(self):
        self.asked = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, data):
                body = json.dumps(data).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path.rstrip("/").endswith("/models"):
                    self._send({"object": "list", "data": [{"id": "tiny-chat"}]})
                else:
                    self.send_error(404)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                request = json.loads(self.rfile.read(length) or b"{}")
                outer.asked.append(request)
                said = request["messages"][-1]["content"].splitlines()[-1]
                self._send({"choices": [{"message": {"role": "assistant",
                                                     "content": f"{MARKER} You said: {said[-40:]}"}}]})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self):
        self.server.shutdown()


def _dead_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def model():
    served = FakeModel()
    yield served
    served.close()


def _config(tmp_path: Path, model: FakeModel) -> Path:
    path = tmp_path / "minds.json"
    path.write_text(json.dumps({
        "default": {"url": "", "model": "local"},
        "people": {"Mara": {"url": model.base, "model": "tiny-chat"},
                   "Teo": {"url": f"http://127.0.0.1:{_dead_port()}/v1", "model": "gone"},
                   "Ilse": {"url": "http://8.8.8.8:8080/v1", "model": "outside"}},
        "timeout": 5, "retry_seconds": 300}))
    return path


def test_the_configuration_and_the_probe(tmp_path, model):
    config = MindsConfig.load(_config(tmp_path, model))
    assert config.endpoint_for("Mara").chat == model.base + "/chat/completions"
    assert not config.endpoint_for("Someone")                  # no entry: the default, templates
    assert probe(config.endpoint_for("Mara"))[0]
    reached, why = probe(config.endpoint_for("Teo"), timeout=1.0)
    assert not reached and "unreachable" in why
    seen = status(config, timeout=1.0)
    assert seen["Mara"][0] == "model" and seen["Teo"][0] == "templates"
    assert seen["Ilse"][0] == "templates" and "never reaches the internet" in seen["Ilse"][1]
    assert Endpoint(url="http://x:1/v1/chat/completions").base == "http://x:1/v1"
    # Isolated: an endpoint outside the home network is never used.
    public = Endpoint(url="http://8.8.8.8:8080/v1", model="x")
    reached, why = probe(public)
    assert not reached and "never reaches the internet" in why
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"people": {"Mara": {"url": "http://8.8.8.8/v1"}}}))
    said = []
    minds = for_world(outside, log=said.append)
    assert not getattr(minds, "minds", {}) and any("internet" in line for line in said)
    # No file at all: everyone talks with templates.
    assert type(for_world(tmp_path / "absent.json")).__name__ == "TemplateMind"
    example = json.loads((Path(__file__).resolve().parents[1] / "world" / "minds.example.json")
                         .read_text())
    assert set(example["people"]) == {"Mara", "Teo", "Ilse"}


def _talk(world: World, who: str, line: str, ticks: int = 60, seconds: float = 0.0) -> list:
    """Stand before ``who`` in the kitchen, say ``line``, and listen (after her greeting).
    A model answers in its own time (a thread, an HTTP call), while an in-process world
    ticks as fast as it is stepped: listen for ``ticks`` ticks and, for a model's answer,
    up to ``seconds`` of real time."""
    world.agent(who).present = True
    world.place_agent(who, 9.6, 4.5, 3.1416)
    world.place_agent("Ada", 9.0, 4.4, 0.0)
    for _ in range(10):                                   # the day's first greeting first
        world.act("Ada", Action())
    world.act("Ada", Action(say=line))
    heard = []
    deadline = time.monotonic() + seconds
    count = 0
    while count < ticks or time.monotonic() < deadline:
        heard += [h.text for h in world.act("Ada", Action()).heard if h.speaker == who]
        if any(MARKER in h for h in heard):
            break
        count += 1
        if count >= ticks:
            time.sleep(0.05)
    return heard


def test_the_reference_world_people_talk_through_their_own_models(tmp_path, model):
    said = []
    minds = for_world(_config(tmp_path, model), log=said.append)
    assert isinstance(minds, PeopleMinds)
    assert any("Mara: talks through tiny-chat" in line for line in said)
    assert any("Teo: talks with templates" in line for line in said)
    world = World(seed=0, start="10:00", mind=minds)
    world.join("Ada")
    for person in world.people.values():
        person.do([])
    heard = _talk(world, "Mara", "Mara, tell me about your morning.", seconds=20.0)
    assert any(MARKER in line for line in heard), heard
    assert model.asked and "Mara" in model.asked[-1]["messages"][0]["content"]
    # Where things are is never the model's to say: from her beliefs.
    assert "apple" in world.ask("Mara", "Where is the apple?")
    teo = _talk(world, "Teo", "Teo, tell me about school.")
    assert teo and not any(MARKER in line for line in teo)       # templates: no answer from his


def test_the_realistic_world_people_talk_through_their_own_models(tmp_path, model):
    from test_realistic_world import GODOT, GodotWorld
    from world.realistic_client import RealisticWorld

    if GODOT is None:
        pytest.skip("no Godot 4.3+ binary (GODOT_BIN)")
    server = GodotWorld(extra=["--minds", str(_config(tmp_path, model)), "--admin-token", "t"])
    try:
        world = RealisticWorld(server.url, timeout=60, admin_token="t")
        world.join("Ada")
        heard = []
        # Mara at home in the morning; face her, and talk.
        world.scenario("day")
        world.set_time(10.5)
        world.place("Mara", 9.6, 4.5, 3.1416)
        world.place("Ada", 9.0, 4.4, 0.0)
        world.act("Ada", Action(say="Mara, tell me about your morning."))
        for _ in range(120):
            heard += [h.text for h in world.act("Ada", Action()).heard if h.speaker == "Mara"]
            if any(MARKER in h for h in heard):
                break
        assert any(MARKER in h for h in heard), heard
        world.close()
    finally:
        out = server.output()
        server.close()
    assert "talks through tiny-chat" in out and "Teo talks with templates" in out, out[-3000:]
    assert "Ilse talks with templates: http://8.8.8.8:8080/v1 is not on the home network" in out
    assert "SCRIPT ERROR" not in out, out[-3000:]
