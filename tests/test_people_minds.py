"""The people's minds from the owner's small models, configured in one place.

Each person's ``mind`` in the household file (``world/household.json``, which both worlds
and the person-runner read) names an OpenAI-compatible endpoint (llama.cpp on a phone,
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
from typing import Optional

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


HOUSEHOLD = Path(__file__).resolve().parents[1] / "world" / "household.json"


def _household(tmp_path: Path, minds: dict, settings: Optional[dict] = None,
               name: str = "household.json") -> Path:
    """The real household file, with these people's ``mind`` filled in."""
    data = json.loads(HOUSEHOLD.read_text(encoding="utf-8"))
    for card in data["household"]:
        card["mind"] = dict(minds.get(card["name"], {}))
    data["minds"] = {**data.get("minds", {}), **(settings or {})}
    path = tmp_path / name
    path.write_text(json.dumps(data))
    return path


def _config(tmp_path: Path, model: FakeModel) -> Path:
    return _household(tmp_path, {
        "Marit": {"url": model.base, "model": "tiny-chat"},
        "Tobias": {"url": f"http://127.0.0.1:{_dead_port()}/v1", "model": "gone"},
        "Ingrid": {"url": "http://8.8.8.8:8080/v1", "model": "outside"}},
        {"timeout": 5, "retry_seconds": 300})


def test_the_configuration_and_the_probe(tmp_path, model):
    config = MindsConfig.load(_config(tmp_path, model))
    assert config.endpoint_for("Marit").chat == model.base + "/chat/completions"
    assert not config.endpoint_for("Someone")                  # no entry: the default, templates
    assert not config.endpoint_for("Nora") and config.timeout == 5.0   # no mind on her card
    assert probe(config.endpoint_for("Marit"))[0]
    reached, why = probe(config.endpoint_for("Tobias"), timeout=1.0)
    assert not reached and "unreachable" in why
    seen = status(config, timeout=1.0)
    assert seen["Marit"][0] == "model" and seen["Tobias"][0] == "templates"
    assert seen["Ingrid"][0] == "templates" and "never reaches the internet" in seen["Ingrid"][1]
    assert seen["Nora"] == ("templates", "no model configured")
    assert Endpoint(url="http://x:1/v1/chat/completions").base == "http://x:1/v1"
    # Isolated: an endpoint outside the home network is never used.
    public = Endpoint(url="http://8.8.8.8:8080/v1", model="x")
    reached, why = probe(public)
    assert not reached and "never reaches the internet" in why
    outside = _household(tmp_path, {"Marit": {"url": "http://8.8.8.8/v1"}}, name="outside.json")
    said = []
    minds = for_world(outside, log=said.append)
    assert not getattr(minds, "minds", {}) and any("internet" in line for line in said)
    # No file at all: everyone talks with templates.
    assert type(for_world(tmp_path / "absent.json")).__name__ == "TemplateMind"
    # The shipped household file: the four people, no model named yet (templates), and the
    # settings for when they are.
    shipped = MindsConfig.load()
    assert shipped.path == HOUSEHOLD and shipped.household == ["Marit", "Tobias", "Ingrid", "Nora"]
    assert not shipped.people and shipped.retry_seconds == 300.0
    # The world's own default (--llm) for a person whose card names none.
    defaulted = MindsConfig.load(_config(tmp_path, model), default=Endpoint(url=model.base))
    assert defaulted.endpoint_for("Nora").base == model.base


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
    assert any("Marit: talks through tiny-chat" in line for line in said)
    assert any("Tobias: talks with templates" in line for line in said)
    world = World(seed=0, start="10:00", mind=minds, household=_config(tmp_path, model))
    world.join("Ada")
    for person in world.people.values():
        person.do([])
    heard = _talk(world, "Marit", "Marit, tell me about your morning.", seconds=20.0)
    assert any(MARKER in line for line in heard), heard
    assert model.asked and "Marit" in model.asked[-1]["messages"][0]["content"]
    # Where things are is never the model's to say: from her beliefs.
    assert "apple" in world.ask("Marit", "Where is the apple?")
    tobias = _talk(world, "Tobias", "Tobias, tell me about school.")
    assert tobias and not any(MARKER in line for line in tobias)       # templates: no answer from his


def test_the_realistic_world_people_talk_through_their_own_models(tmp_path, model):
    from test_realistic_world import GODOT, GodotWorld
    from world.realistic_client import RealisticWorld

    if GODOT is None:
        pytest.skip("no Godot 4.3+ binary (GODOT_BIN)")
    server = GodotWorld(extra=["--household", str(_config(tmp_path, model)), "--admin-token", "t"])
    try:
        world = RealisticWorld(server.url, timeout=60, admin_token="t")
        world.join("Ada")
        heard = []
        # Marit at home in the morning; face her, and talk.
        world.scenario("day")
        world.set_time(10.5)
        world.place("Marit", 9.6, 4.5, 3.1416)
        world.place("Ada", 9.0, 4.4, 0.0)
        # Her greeting first ("I'm Marit"): a model's answer comes in real time, and one
        # heard before she has introduced herself is from someone Ada does not know yet.
        for _ in range(60):
            if any(h.speaker == "Marit" for h in world.act("Ada", Action()).heard):
                break
        world.act("Ada", Action(say="Marit, tell me about your morning."))
        for _ in range(120):
            heard += [h.text for h in world.act("Ada", Action()).heard if h.speaker == "Marit"]
            if any(MARKER in h for h in heard):
                break
        assert any(MARKER in h for h in heard), heard
        world.close()
    finally:
        out = server.output()
        server.close()
    assert "talks through tiny-chat" in out and "Tobias talks with templates" in out, out[-3000:]
    assert "Ingrid talks with templates: http://8.8.8.8:8080/v1 is not on the home network" in out
    assert "SCRIPT ERROR" not in out, out[-3000:]
