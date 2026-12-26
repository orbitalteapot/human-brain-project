"""Faults found in world/*.py while explaining it, each held to its fix.

* A locale's latitude and longitude were both checked against -90..180, so a house west of
  90°W (the Americas beyond the Mississippi, Hawaii) could not be described at all, and a
  latitude of 120° passed. Latitude is -90..90 and longitude -180..180.
* ``PeopleMinds.reply`` read a model's ``failures`` right after asking it, but a model is
  asked on a thread and fails later, so a model that stopped answering after start-up was
  never set aside: every line said to that person waited for the whole timeout before the
  template spoke. A failure is now noticed (each tick's ``poll``, and the next ``reply``):
  the person talks with templates and the endpoint is tried again ``retry_seconds`` later.
* A hosted person's prompt meant to keep a third of ``memory_lines`` of recent talk, but
  ``[-int(n) // 3:]`` floors the negative number: 14 lines of 40, not 13.
* The web gateway's ``Sanitiser`` read its name files again on every text it cleaned while
  they held no names (a fresh registry, an empty list); now an unchanged file is read once,
  names or none, and a changed one again.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from world import World
from world.locale import load_locale
from world.people_minds import PeopleMinds, for_world


# ------------------------------------------------------------------ the locale
def test_a_house_anywhere_on_earth_can_be_described(tmp_path):
    path = tmp_path / "locale.json"
    path.write_text(json.dumps({"place": "Honolulu", "country": "USA", "latitude": 21.31,
                                "longitude": -157.86, "timezone": "Pacific/Honolulu"}))
    here = load_locale(path)
    assert (here.latitude, here.longitude) == (21.31, -157.86)
    for latitude, longitude in ((120.0, 10.0), (-95.0, 10.0), (59.9, 200.0), (59.9, -181.0)):
        path.write_text(json.dumps({"latitude": latitude, "longitude": longitude}))
        with pytest.raises(ValueError, match="not on the earth"):
            load_locale(path)


# ------------------------------------------------------------------ a model that stops answering
class BrokenChat:
    """An OpenAI-compatible server whose model list answers (so it is reachable at start)
    but whose chat fails, as a phone's server does when its model has crashed."""

    def __init__(self):
        self.chats = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                body = json.dumps({"object": "list", "data": [{"id": "tiny-chat"}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                outer.chats += 1
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                self.send_error(500)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def close(self):
        self.server.shutdown()


def _household(tmp_path: Path, base: str) -> Path:
    data = json.loads((Path(__file__).resolve().parents[1] / "world" / "household.json").read_text())
    for card in data["household"]:
        card["mind"] = {"url": base, "model": "tiny-chat"} if card["name"] == "Marit" else {}
    data["minds"] = {**data.get("minds", {}), "timeout": 5, "retry_seconds": 300}
    path = tmp_path / "household.json"
    path.write_text(json.dumps(data))
    return path


def test_a_model_that_stops_answering_is_set_aside_until_it_is_tried_again(tmp_path):
    served = BrokenChat()
    try:
        household = _household(tmp_path, served.base)
        minds = for_world(household, log=lambda line: None)
        assert isinstance(minds, PeopleMinds) and minds.reachable["Marit"]
        world = World(seed=0, start="10:00", mind=minds, household=household)
        world.join("Ada")
        marit, ada = world.person("Marit"), world.agent("Ada")
        assert minds.reply(marit, ada, "tell me about your morning") is None     # asked on a thread
        deadline = time.monotonic() + 10.0
        lines = []
        while time.monotonic() < deadline and not lines:
            lines = minds.poll(marit)                    # the template's line, once the call failed
            time.sleep(0.02)
        assert lines and served.chats == 1
        assert not minds.reachable["Marit"]              # set aside: templates from now on
        answer = minds.reply(marit, ada, "and what about the garden?")
        assert answer and served.chats == 1              # answered at once, the model not asked
        assert time.monotonic() - minds.checked["Marit"] < 60.0   # tried again retry_seconds from now
    finally:
        served.close()


# ------------------------------------------------------------------ a hosted person's prompt
def test_a_hosted_persons_prompt_keeps_a_third_of_its_memory_lines_of_talk():
    from world.nature import Nature
    from world.people_host import HostedPerson, Memory

    memory = Memory("Nora")
    memory.talk.extend(f"[day 1 10:00] Ada: line {n}" for n in range(30))
    person = HostedPerson("Nora", model=lambda messages: "", settings={"memory_lines": 40},
                          nature=Nature(), memory=memory, log=lambda line: None)
    perception = {"observation": {"clock": 10.0, "day": 1, "body": {}, "seen": [], "media": []},
                  "person": {}}
    user = person.prompt(perception, [])[1]["content"]
    talk = user.split("Recent talk:\n", 1)[1].split("\n")
    kept = [line for line in talk if line.startswith("[day 1 10:00] Ada: line ")]
    assert len(kept) == 40 // 3 == 13                       # not 14: -40 // 3 floors to -14
    assert kept[-1].endswith("line 29") and kept[0].endswith("line 17")


# ------------------------------------------------------------------ the sanitiser's sources
def test_a_source_without_names_is_read_once_and_again_only_when_it_changes(tmp_path, monkeypatch):
    from world import web_privacy

    reads = []
    real = web_privacy.names_in
    monkeypatch.setattr(web_privacy, "names_in", lambda path: reads.append(path) or real(path))
    source = tmp_path / "names.txt"
    source.write_text("# nobody yet\n", encoding="utf-8")
    sanitiser = web_privacy.Sanitiser([source])
    assert reads == [source]
    for _ in range(5):
        assert sanitiser.clean("ask Anna about it").text == "ask Anna about it"
    assert reads == [source]                                  # unchanged and empty: not read again
    source.write_text("Anna\n", encoding="utf-8")             # a name added: the file changed
    assert sanitiser.clean("ask Anna about it").text == "ask someone about it"
    assert reads == [source, source]
    given = web_privacy.Sanitiser(names=["Anna"])             # no files at all: the names given still count
    assert given.clean("ask Anna").text == "ask someone"
