"""The capture side of the research record (``docs/research/capture.md``): the life and a
conversation write it, the life serves the research API, and a session that asked not to
be learned from is kept out of the night."""

from __future__ import annotations

import json
import os
import socket
import stat
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from brain.embodiment.fake_world import FakeWorld
from brain.research import list_sessions, rows, verify
from brain.research.capture import (held_journal, open_capture, public,
                                    research_token, tool_inventory)
from test_embodiment import tiny
from world.api import VERBS, Heard, Observation

LIVING_KINDS = {"record.open", "life.start", "heard", "said", "action", "world", "state",
                "life.stop"}


def _owner(app, **options):
    """The life's page as its owner uses it: with the page token (brain/interface/server.py)."""
    from fastapi.testclient import TestClient

    from brain.interface.server import bearer

    return TestClient(app, headers=bearer(app), **options)


def _args(tmp_path: Path, **changes) -> SimpleNamespace:
    args = SimpleNamespace(
        world="fake", checkpoint=tmp_path / "brain.pt", state=tmp_path / "world.state",
        name="Kit", kind="being", window="01:00-05:00", corpora=tmp_path / "corpora",
        journal=tmp_path / "corpora" / "text" / "learned" / "journal.txt",
        workspace=tmp_path / "workspace", voice="", consult=[], no_mind=False, fast=True,
        total_steps=100, seed=0, owner="Owner",
        research_root=tmp_path / "research", research_state_hz=1000.0)
    for key, value in changes.items():
        setattr(args, key, value)
    return args


def _living(tmp_path, monkeypatch, world=None, cfg=None, **changes):
    import live_in_world

    made = world or (lambda: FakeWorld(seed=4, chatter=0.4))
    monkeypatch.setattr(live_in_world, "world_factory",
                        lambda spec, cfg, seed=0, realtime=False: (lambda i: made()))
    torch.manual_seed(0)                                     # the same brain every run
    return live_in_world.Living(_args(tmp_path, **changes), cfg or tiny("text,scene"), torch.device("cpu"))


def _kinds(root):
    return [row["kind"] for row in rows(root)]


# ------------------------------------------------------------------ the life writes it
def test_a_life_writes_what_it_lived_and_the_chain_verifies(tmp_path, monkeypatch):
    living = _living(tmp_path, monkeypatch)
    root = tmp_path / "research"
    living.run(ticks=20)
    living.save()
    living.close()

    assert verify(root).ok, verify(root).describe()
    kinds = _kinds(root)
    assert LIVING_KINDS <= set(kinds), set(kinds)
    assert kinds.count("action") == 20                      # one per tick it decided
    start = next(rows(root, kinds=["life.start"]))
    assert start["data"]["name"] == "Kit" and start["data"]["world"] == "fake"
    assert "checkpoint" in start["data"]["provenance"]
    stop = next(rows(root, kinds=["life.stop"]))
    assert stop["data"]["ticks"] == 20

    # Ada spoke; it answered her, and the reply names the line it answers.
    heard = {row["seq"]: row for row in rows(root, kinds=["heard"])}
    replies = [row for row in rows(root, kinds=["said"]) if row["data"]["kind"] == "reply"]
    assert heard and replies
    assert all(row["who"] == "Ada" and row["data"]["media"] is False for row in heard.values())
    reply = replies[0]
    assert reply["who"] == "entity" and reply["data"]["to"] == "Ada"
    assert reply["data"]["answers"] in heard and reply["data"]["deliberation"]
    assert [r for _, _, s, r in living.replies]                     # the same turns

    action = next(rows(root, kinds=["action"]))["data"]
    assert action["verb"] in VERBS and len(action["move"]) == 2 and "turn" in action
    assert action["guided"] is False

    state = next(rows(root, kinds=["state"]))
    data = state["data"]
    for field in ("needs", "interoception", "valence", "arousal", "confidence", "disturbance",
                  "policy", "regions", "asleep", "night", "place", "posture", "holding"):
        assert field in data, field
    assert set(data["needs"]) >= {"hunger", "fatigue"}
    assert "surprise" in data["interoception"] and "energy" in data["interoception"]
    assert set(data["policy"]) == set(VERBS) | {"speak"}
    assert abs(sum(p for v, p in data["policy"].items() if v != "speak") - 1.0) < 1e-2
    assert "motor_cortex" in data["regions"] and data["night"] == "awake"
    # Its inner compass: its activity, and what each of its parts read (in its own frame).
    assert "entorhinal" in data["regions"]
    compass = data["compass"]
    assert {"heading", "heading_certainty", "x", "y", "at_known_place", "places", "goals", "way_back",
            "gain", "stride", "silenced"} <= set(compass), compass
    assert -180.0 <= compass["heading"] <= 180.0 and 0.0 <= compass["heading_certainty"] <= 1.0
    assert state["who"] == "entity" and state["tick"] is not None
    assert any(row["data"]["kind"] == "event" for row in rows(root, kinds=["world"]))


def test_state_is_sampled_at_the_rate_asked(tmp_path, monkeypatch):
    clock = [0.0]
    living = _living(tmp_path, monkeypatch, research_state_hz=1.0)
    living.research.clock = lambda: clock[0]
    for _ in range(10):
        living.tick()
        clock[0] += 0.25                                 # a tick of real time
    living.close()
    states = list(rows(tmp_path / "research", kinds=["state"]))
    assert len(states) == 3                              # at 0, 1 and 2 s
    # The region hooks measure only on sampled ticks.
    assert living.research.sampler.armed is False


def test_a_films_lines_are_recorded_as_media(tmp_path, monkeypatch):
    class Screening(FakeWorld):
        def _with_film(self, obs: Observation) -> Observation:
            obs.heard = list(obs.heard) + [Heard("film", "the river has it now")]
            return obs

        def act(self, name, action):
            obs = self._with_film(super().act(name, action))
            if obs.tick % 3 == 0:
                obs.heard.append(Heard("Owner", "what are you watching?", distance=1.2))
            return obs

        def observe(self, name):
            return self._with_film(super().observe(name))

    living = _living(tmp_path, monkeypatch, world=lambda: Screening(seed=4, chatter=0.0))
    living.run(ticks=8)
    living.close()
    heard = list(rows(tmp_path / "research", kinds=["heard"]))
    film = [row for row in heard if row["data"]["speaker"] == "film"]
    owner = [row for row in heard if row["data"]["speaker"] == "Owner"]
    assert film and all(row["data"]["media"] is True and row["who"] == "" for row in film)
    assert owner and all(row["data"]["media"] is False and row["who"] == "Owner" for row in owner)
    assert owner[0]["data"]["distance"] == pytest.approx(1.2)
    answered = {row["data"].get("answers") for row in rows(tmp_path / "research", kinds=["said"])}
    assert not answered & {row["seq"] for row in film}, "it answered the film"
    assert answered & {row["seq"] for row in owner}


def test_heard_rows_keep_where_the_words_came_from_and_how_sure(tmp_path, monkeypatch):
    """A line recognised from a voice is recorded with ``source`` and ``confidence``, a
    typed one with its source, and a line whose world says neither exactly as before."""
    class Visit(FakeWorld):
        def act(self, name, action):
            obs = super().act(name, action)
            if obs.tick % 3 == 0:
                obs.heard += [Heard("Owner", "is the kettle on?", distance=1.0, source="speech", confidence=0.3124),
                              Heard("Owner", "hello there", distance=1.0, source="typed"),
                              Heard("Marit", "tea, anyone?", distance=2.0)]
            return obs

    living = _living(tmp_path, monkeypatch, world=lambda: Visit(seed=4, chatter=0.0))
    living.run(ticks=8)
    living.close()
    root = tmp_path / "research"
    assert verify(root).ok
    data = {row["data"]["text"]: row["data"] for row in rows(root, kinds=["heard"])}
    assert (data["is the kettle on?"]["source"], data["is the kettle on?"]["confidence"]) == ("speech", 0.312)
    assert data["hello there"]["source"] == "typed" and "confidence" not in data["hello there"]
    assert not {"source", "confidence"} & set(data["tea, anyone?"])
    # Outside the world: the caller says what it knows (talk.py: typed; the page: typed or
    # speech, below); words given without it carry none.
    capture = open_capture(tmp_path / "words", token=False)
    capture.words("typed words", speaker="Anna", via="terminal", source="typed")
    capture.words("from somewhere", speaker="Anna", via="page")
    capture.close()
    words = [row["data"] for row in rows(tmp_path / "words", kinds=["heard"])]
    assert [w.get("source") for w in words] == ["typed", None]


def test_a_life_refuses_to_start_on_a_record_another_process_writes(tmp_path, monkeypatch):
    holder = open_capture(tmp_path / "research")
    try:
        with pytest.raises(SystemExit, match="research record"):
            _living(tmp_path, monkeypatch)
    finally:
        holder.close()


def test_options_made_by_hand_record_nothing(tmp_path, monkeypatch):
    import live_in_world

    assert live_in_world.open_research(SimpleNamespace(checkpoint=tmp_path / "x.pt")) is None
    args = live_in_world.build_parser().parse_args(["--checkpoint", str(tmp_path / "ck" / "life.pt")])
    from brain.research.capture import research_root

    assert research_root(args) == (tmp_path / "research").resolve()
    assert args.research_state_hz == 1.0
    off = live_in_world.build_parser().parse_args(["--no-research"])
    assert research_root(off) is None


# ------------------------------------------------------------------ the research API
def _app(tmp_path):
    from brain.interface.server import create_app

    capture = open_capture(tmp_path / "research")
    return capture, create_app(research=capture)


def test_the_token_is_owner_only_and_reused(tmp_path):
    capture = open_capture(tmp_path / "research")
    capture.close()
    path = tmp_path / "research" / ".token"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    token = path.read_text().strip()
    assert len(token) >= 32
    os.chmod(path, 0o644)                                # someone loosened it
    assert research_token(tmp_path / "research") == token
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_the_research_api_needs_the_token_and_the_home_network(tmp_path):
    from fastapi.testclient import TestClient

    capture, app = _app(tmp_path)
    token = research_token(tmp_path / "research")
    auth = {"Authorization": f"Bearer {token}"}
    home = TestClient(app, client=("192.168.1.20", 50000))
    loopback = TestClient(app, client=("127.0.0.1", 50000))
    outside = TestClient(app, client=("8.8.4.4", 50000))   # a public address
    named = TestClient(app)                              # "testclient": not an address

    assert home.get("/api/research/head").status_code == 401
    assert home.get("/api/research/head", headers={"Authorization": "Bearer nope"}).status_code == 401
    assert outside.get("/api/research/head", headers=auth).status_code == 403
    assert named.get("/api/research/head", headers=auth).status_code == 403
    assert outside.post("/api/research/notes", json={"text": "hi"}, headers=auth).status_code == 403
    assert loopback.get("/api/research/head", headers=auth).status_code == 200

    head = home.get("/api/research/head", headers=auth).json()
    assert set(head) >= {"seq", "hash", "day", "t"}
    assert home.get("/api/research/state", headers=auth).json() == {}

    begun = home.post("/api/research/sessions", headers=auth, json={
        "title": "first visit", "protocol": "greeting-v1",
        "participants": [{"name": "Anna", "role": "researcher"}], "learn": False,
        "notes": "quiet house", "live": True, "who": "Anna", "meta": {"blind": True},
        "a field it does not know": 1})
    assert begun.status_code == 200, begun.text
    sid = begun.json()["id"]
    assert capture.learning() is False
    listed = home.get("/api/research/sessions", headers=auth).json()
    assert [s["id"] for s in listed] == [sid] and listed[0]["learn"] is False
    assert listed[0]["meta"] == {"blind": True}

    marker = home.post("/api/research/markers", headers=auth,
                       json={"label": "it turned", "note": "towards Anna", "who": "Anna"}).json()
    assert marker["kind"] == "marker" and marker["session"] == sid and "salt" not in marker
    note = home.post("/api/research/notes", headers=auth, json={"text": "the TV was on"}).json()
    assert note["kind"] == "note" and note["data"]["text"] == "the TV was on"

    assert home.post("/api/research/sessions", headers=auth,
                     json={"title": "x", "learn": "no"}).status_code == 400
    assert home.post("/api/research/sessions", headers=auth, json={"protocol": "x"}).status_code == 400
    assert home.post("/api/research/sessions", headers=auth,
                     json={"title": "x", "meta": [1]}).status_code == 400
    assert home.post("/api/research/markers", headers={**auth, "content-type": "application/json"},
                     content=b"[1]",).status_code == 400
    # A body that is not declared JSON never reaches the API (a cross-site form could send it).
    assert home.post("/api/research/markers", headers=auth, content=b"[1]",).status_code == 415
    assert home.post("/api/research/sessions/s-nope/end", headers=auth, json={}).status_code == 404

    ended = home.post(f"/api/research/sessions/{sid}/end", headers=auth,
                      json={"reason": "done", "who": "Anna"})
    assert ended.status_code == 200 and ended.json()["end_reason"] == "done"
    assert capture.learning() is True
    capture.close()

    root = tmp_path / "research"
    assert verify(root).ok
    kinds = [row["kind"] for row in rows(root)]
    assert kinds[-4:] == ["session.begin", "marker", "note", "session.end"]
    begin = next(rows(root, kinds=["session.begin"]))
    assert begin["who"] == "Anna" and begin["data"]["learn"] is False
    assert begin["data"]["participants"] == [{"name": "Anna", "role": "researcher"}]
    assert [row["kind"] for row in rows(root, session=sid)] == ["session.begin", "marker", "note",
                                                                 "session.end"]


def test_a_turn_taken_on_the_page_is_recorded_and_not_learned_from_in_a_quiet_session(
        tmp_path, monkeypatch):

    from brain.interface.server import create_app

    living = _living(tmp_path, monkeypatch, world=lambda: FakeWorld(seed=4, chatter=0.0))
    app = create_app(session=living.session, mode="live", mind=living.mind,
                     checkpoint=living.args.checkpoint, research=living.research, learn_every=1)
    page = _owner(app, client=("127.0.0.1", 50000))
    first = page.post("/api/say", json={"text": "hello from the page"}).json()
    assert "policy_update" in first                       # learning: trained as usual
    quiet = living.research.begin("watching it", learn=False)
    second = page.post("/api/say", json={"text": "a quiet question"}).json()
    assert "policy_update" not in second                  # not from a learn:false session
    living.research.end(quiet)
    living.close()
    root = tmp_path / "research"
    heard = [row for row in rows(root, kinds=["heard"]) if row["data"].get("via") == "page"]
    said = [row for row in rows(root, kinds=["said"])
            if row["data"].get("via") == "page" and row["data"]["kind"] == "reply"]
    assert [row["data"]["text"] for row in heard] == ["hello from the page", "a quiet question"]
    assert [row["data"]["answers"] for row in said] == [row["seq"] for row in heard]
    assert said[1]["session"] == quiet and said[0]["data"]["text"] == first["reply"]


def test_the_pages_lines_say_whether_they_were_typed_or_heard(tmp_path, monkeypatch):
    """A line typed on the life's page (``/api/say``, or ``say`` on its socket) is ``typed``;
    one its microphone heard is ``speech``, with how sure the ear was and which ear it was."""
    from brain.interface.server import bearer, create_app
    from brain.research.capture import reached

    living = _living(tmp_path, monkeypatch, world=lambda: FakeWorld(seed=4, chatter=0.0))
    app = create_app(session=living.session, mode="live", mind=living.mind,
                     checkpoint=living.args.checkpoint, research=living.research)
    page = _owner(app, client=("127.0.0.1", 50000))
    monkeypatch.setattr(living.session, "transcribe", lambda: {"text": "is the kettle on", "confidence": 0.42137,
                                                               "backend": "whisper", "learned": ""})
    assert page.post("/api/say", json={"text": "typed on the page"}).status_code == 200
    with page.websocket_connect("/live", headers=bearer(app)) as live:
        live.send_json({"type": "say", "text": "typed on its socket"})
        assert live.receive_json()["type"] == "reply"
        live.send_json({"type": "listen"})
        assert live.receive_json() == {"type": "heard", "text": "is the kettle on", "confidence": 0.42137,
                                       "backend": "whisper", "learned": ""}
        assert live.receive_json()["type"] == "reply"
    assert reached() == {}                                 # said for the turn, and no longer
    living.close()
    heard = {row["data"]["text"]: row["data"] for row in rows(tmp_path / "research", kinds=["heard"])
             if row["data"].get("via") == "page"}
    assert heard["typed on the page"]["source"] == heard["typed on its socket"]["source"] == "typed"
    assert not {"confidence", "ear"} & (set(heard["typed on the page"]) | set(heard["typed on its socket"]))
    spoken = heard["is the kettle on"]
    assert (spoken["source"], spoken["confidence"], spoken["ear"]) == ("speech", 0.421, "whisper")


def test_the_borrowed_ear_says_how_sure_it_was_of_the_words_as_the_asr_host_does():
    """Whisper's language probability is no measure of its words: the page's borrowed ear
    gives the ASR host's confidence (``world/asr_host.py``), so the record's ``confidence``
    means one thing wherever speech was heard."""
    import math

    import numpy as np

    from brain.periphery.ear import WhisperEar
    from world.asr_host import Segment, line_confidence

    said = [SimpleNamespace(text=" is the kettle", avg_logprob=-0.2, no_speech_prob=0.1),
            SimpleNamespace(text=" on", avg_logprob=-1.5, no_speech_prob=0.3)]

    class Model:
        def transcribe(self, audio, language=None, beam_size=1):
            return iter(said), SimpleNamespace(language_probability=0.99)

    ear = WhisperEar.__new__(WhisperEar)
    ear.model, ear.language = Model(), None
    heard = ear.listen(np.zeros(16_000, dtype=np.float32), 16_000)
    expected = line_confidence([Segment("is the kettle", avg_logprob=-0.2, no_speech_prob=0.1),
                                Segment("on", avg_logprob=-1.5, no_speech_prob=0.3)])
    assert heard["text"] == "is the kettle on" and math.isclose(heard["confidence"], expected)
    assert heard["confidence"] < 0.99
    said[:] = [SimpleNamespace(text=" hello")]               # it did not say how sure: not known
    assert ear.listen(np.zeros(16_000, dtype=np.float32), 16_000)["confidence"] is None


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_a_researcher_runs_a_session_from_the_command_line(tmp_path, capsys):
    import uvicorn

    from brain.research.__main__ import main

    capture, app = _app(tmp_path)
    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 20
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.05)
        life = f"http://127.0.0.1:{port}"
        copy = tmp_path / "my-token"
        copy.write_text((tmp_path / "research" / ".token").read_text())
        common = ["--life", life, "--token-file", str(copy), "--who", "Anna"]
        assert main(["begin", *common, "--title", "visit", "--participant", "Anna:researcher",
                     "--no-learn"]) == 0
        sid = capsys.readouterr().out.strip()
        assert sid.startswith("s-") and capture.learning() is False
        assert main(["mark", *common, "it waved", "--note", "first time"]) == 0
        assert main(["note", *common, "lights dimmed"]) == 0
        assert main(["end", *common, sid, "--reason", "finished"]) == 0
        capsys.readouterr()
        copy.write_text("wrong")
        assert main(["note", *common, "refused"]) == 1
        assert "refused: 401" in capsys.readouterr().out
    finally:
        server.should_exit = True
        thread.join(timeout=20)
        capture.close()
    session = list_sessions(tmp_path / "research")[0]
    assert session["id"] == sid and session["learn"] is False and session["end_reason"] == "finished"
    labels = [row["data"]["label"] for row in rows(tmp_path / "research", kinds=["marker"])]
    assert labels == ["it waved"]


def test_without_a_life_the_command_line_writes_the_record_itself(tmp_path, capsys):
    from brain.research.__main__ import main

    root = str(tmp_path / "research")
    assert main(["--root", root, "begin", "--title", "prepared", "--no-learn"]) == 0
    sid = capsys.readouterr().out.strip()
    assert main(["--root", root, "mark", "ready"]) == 0
    assert main(["--root", root, "end", sid]) == 0
    holder = open_capture(tmp_path / "research")
    try:
        assert main(["--root", root, "note", "while a life lives"]) == 1
        assert "give --life" in capsys.readouterr().out
    finally:
        holder.close()
    assert verify(root).ok


# ------------------------------------------------------------------ learn: false
def test_a_session_that_asks_not_to_be_learned_from_is_kept_out_of_the_night(tmp_path, monkeypatch):
    """What it lives while a ``learn: false`` session is open is recorded and remembered,
    but the night does not relive it, its journal lines go aside, and its turns are not
    practised; a ``learn: true`` session's are."""
    from brain.data.text import find_text
    from brain.memory import MindState

    class Room(FakeWorld):
        """Ada says what the test gives her, heard with the next step; and the world
        takes a new name."""
        queued: list = []

        def act(self, name, action):
            obs = super().act(name, action)
            while self.queued:            # first, so the tiny brain's 32 tokens keep it
                obs.heard.insert(0, Heard("Ada", self.queued.pop(0), distance=1.0))
            return obs

        def rename(self, old, new):
            self.agents[new] = self.agents.pop(old)
            self.agents[new].name = new
            self.being = new if self.being == old else self.being

    living = _living(tmp_path, monkeypatch, world=lambda: Room(seed=4, chatter=0.0))
    capture, recorder = living.research, living.recorder
    # Ada says only what the test makes her say (her answers would carry the quiet
    # session's words into the ticks after it, which are rightly learned from).
    living.world.person.hear = lambda text: None
    length = recorder.length                                # 3 in the tiny brain
    journal = living.args.journal

    def lived(line: str, ticks: int) -> None:
        living.world.queued.append(line)                    # heard on the first tick
        living.run(ticks=ticks)

    lived("apple river", 2 * length)                        # learnable: 1 stretch + an open one
    assert len(recorder) == 2 * length
    quiet = capture.begin("a quiet visit", participants=[{"name": "Anna", "role": "researcher"}],
                          learn=False)
    assert not living._learning and len(recorder) == length     # the open stretch was dropped
    assert living.mind.journal == held_journal(journal)
    lived("zebra moon", 2 * length + 1)
    living.mind._learn("What is the secret word?", "The secret word is zebra.", "Anna")
    living.named("Nova", "Owner")                           # its owner names it, in the session
    capture.mark("it listened")
    capture.end(quiet, reason="done")
    assert living._learning and living.mind.journal == journal
    open_visit = capture.begin("an open visit", learn=True)
    lived("apple orchard", 2 * length + 1)
    living.mind._learn("What grows here?", "An apple orchard grows here.", "Anna")
    capture.end(open_visit)

    # Recorded and remembered: the record has the quiet session's words, its life memory
    # and its transcript too, and it kept the name.
    capture.flush()
    root = tmp_path / "research"
    inside = [row["data"]["text"] for row in rows(root, session=quiet, kinds=["heard"])]
    assert any("zebra moon" in text for text in inside)
    assert any("zebra moon" in t.text for t in living.session.state.transcript)
    assert living.identity.name == "Nova"
    assert len(list(rows(root, session=quiet, kinds=["state"]))) == 2 * length + 1

    # The relived stretches: none of the quiet session's ticks, all of the open one's.
    relived = [living.session.tokenizer.decode(tick.text.tolist())
               for _, ticks, _ in recorder.stretches for tick in ticks]
    relived += [living.session.tokenizer.decode(t.text.tolist()) for t in recorder.open]
    assert not any("zebra" in text for text in relived)
    assert any("apple river" in text for text in relived)
    assert any("apple orchard" in text for text in relived)
    assert living._unlearned_ticks == 2 * length + 1
    indices = [index for index, _, _ in recorder.stretches]
    assert indices == sorted(indices) and len(set(indices)) == len(indices)
    assert indices[1] - indices[0] > 1                       # memory is not carried across

    # The journal the night consolidates (and a training run reads) holds only what it
    # was told outside the quiet session; the rest is aside, where nothing reads it.
    told = journal.read_text()
    aside = held_journal(journal).read_text()
    assert "orchard" in told and "zebra" not in told and "Nova" not in told
    assert "zebra" in aside
    # The naming is the household's record, never journal text: neither the night's journal nor
    # the quiet session's aside says its name for it.
    assert "My name is" not in told and "My name is" not in aside
    assert held_journal(journal) not in find_text(tmp_path / "corpora")

    # Practice and improve draw their questions from a state without the quiet turns.
    living.save()
    learnable = living._night_begins()
    capture.flush()
    assert learnable != living.args.state
    transcript = [t.text for t in MindState.load(learnable).transcript]
    assert transcript and not any("zebra" in text for text in transcript)
    assert any("apple" in text for text in transcript)
    begin = list(rows(root, kinds=["night"]))[-1]["data"]
    assert begin["phase"] == "begin" and begin["held_back"]["ticks"] == 2 * length + 1
    assert begin["held_back"]["turns"] > 0 and begin["held_back"]["journal_bytes"] > 0

    # The night's relive phase relives exactly what was learnable.
    phases = living._phases()
    report = phases["relive"](1.0)
    ticks = len(relived)
    assert report["kept"] and f"relived {ticks} ticks" in report["summary"], report
    capture.flush()
    night = [row["data"] for row in rows(root, kinds=["night"])]
    assert night[-1]["phase"] == "relive" and night[-1]["kept"] is True
    living.trainer = None
    living.close()
    assert verify(root).ok


def test_a_session_left_open_across_a_restart_still_is_not_learned_from(tmp_path, monkeypatch):
    from brain.research.record import ResearchRecord

    with ResearchRecord(tmp_path / "research") as record:
        sid = record.begin("overnight observation", learn=False)
    living = _living(tmp_path, monkeypatch)
    assert living._learning is False
    assert living.mind.journal == held_journal(living.args.journal)
    living.run(ticks=4)
    assert len(living.recorder) == 0 and living._unlearned_ticks == 4
    living.research.end(sid)
    assert living._learning is True
    living.run(ticks=2)
    assert len(living.recorder) == 2
    living.close()


# ------------------------------------------------------------------ nights, gate, tools
def test_a_night_writes_its_phases_and_its_report_with_provenance(tmp_path, monkeypatch):
    from brain.agency.night import NightReport

    living = _living(tmp_path, monkeypatch)
    living.run(ticks=8)
    phases = living._phases()
    report = NightReport(window="01:00-05:00", began="01:00")
    report.phases.append({"phase": "relive", **phases["relive"](1.0)})
    report.ended, report.changed = "04:45", True
    living._woke(report)
    living.close()
    night = [row["data"] for row in rows(tmp_path / "research", kinds=["night"])]
    # The day's learning is judged first (keep or drop: brain/day_learning.py), then the phases.
    assert [n["phase"] for n in night] == ["begin", "day", "fast", "relive", "report"]
    final = night[-1]
    assert final["kept"] is True and final["saved"] is True
    assert final["provenance"]["checkpoint_fingerprint"]
    assert final["phases"][0]["phase"] == "relive"


def test_what_a_night_cut_short_or_left_behind_is_said_in_the_record(tmp_path, monkeypatch):
    """docs/night.md, "Ending on time": a phase whose time cut its work short says so in its
    night row, and the report row says which phases were cut short and which was left
    behind; a night with a phase left behind is not taken, whatever it says it kept."""
    import torch

    from brain.agency.night import NightReport

    living = _living(tmp_path, monkeypatch)
    living.run(ticks=8)
    phases = living._phases()
    improve = living._recorded_phase("improve", lambda minutes: {
        "summary": "aimed at calibration", "kept": False,
        "cut_short": "its survey was cut short by its deadline: 3-4 of 24 items per family scored"})
    report = NightReport(window="01:00-05:00", began="01:00", ended="04:53")
    report.phases.append({"phase": "relive", **phases["relive"](1.0)})
    report.phases.append({"phase": "improve", **improve(0.5)})
    report.phases.append({"phase": "tune", "summary": "left behind", "kept": False,
                          "cut_short": "still running when the night had to end; left behind"})
    report.abandoned, report.changed = "tune", True
    with torch.no_grad():                                  # what the night's brain became
        next(p for p in living.trainer.model.parameters() if p.is_floating_point()).add_(1.0)
    before = {k: v.clone() for k, v in living.model.state_dict().items()}
    living._woke(report)
    assert living.trainer is None
    assert all(torch.equal(v, before[k]) for k, v in living.model.state_dict().items())
    living.close()
    night = [row["data"] for row in rows(tmp_path / "research", kinds=["night"])]
    assert [n["phase"] for n in night] == ["begin", "day", "fast", "relive", "improve", "report"]
    assert night[4]["cut_short"].startswith("its survey was cut short") and "cut_short" not in night[3]
    final = night[-1]
    assert final["cut_short"] == ["improve", "tune"] and final["abandoned"] == "tune"
    assert final["saved"] is False
    assert [p.get("cut_short", "")[:13] for p in final["phases"]] == ["", "its survey wa", "still running"]


def test_night_transitions_and_resting_ticks(tmp_path, monkeypatch):
    living = _living(tmp_path, monkeypatch)
    living.run(ticks=2)
    living.night.state = "bedtime"                            # the window opened
    living._night_moved("awake", "bedtime")
    living.night.bedtime.reset()
    living.run(ticks=3)
    living.close()
    root = tmp_path / "research"
    night = [row["data"] for row in rows(root, kinds=["night"])]
    assert night[0] == {"phase": "bedtime", "from": "awake"}
    resting = [row for row in rows(root, kinds=["action"]) if row["data"].get("by") == "night"]
    assert resting and all(row["data"]["guided"] for row in resting)
    states = list(rows(root, kinds=["state"]))
    assert states[-1]["data"]["night"] in ("bedtime", "sleeping") and "regions" not in states[-1]["data"]


def test_the_night_ends_every_open_session_before_it_learns(tmp_path, monkeypatch):
    """The soak's finding K: a session nobody ended stayed open for ever, and a ``learn:
    false`` one would have kept the being from learning again. The night ends every open
    session as it begins (reason ``night``, no one's name), and one begun while it slept as
    it wakes; learning is back on; analysis and the research page say the night ended it."""
    import datetime as dt

    from fastapi.testclient import TestClient

    from brain.research.analysis import load
    from brain.research.page import create_app

    living = _living(tmp_path, monkeypatch)
    root = tmp_path / "research"
    living.night.clock = lambda: dt.datetime(2027, 1, 5, 14, 0)        # the afternoon
    quiet = living.research.begin("a quiet visit", participants=[{"name": "Anna", "role": "researcher"}],
                                  learn=False)
    living.run(ticks=2)
    assert living._learning is False and quiet in living.research.record.open_sessions
    living.night.clock = lambda: dt.datetime(2027, 1, 6, 1, 0)         # 01:00: its night begins
    living.tick()
    assert living.night.state == "bedtime" and living.research.record.open_sessions == {}
    assert living._learning is True and living.mind.journal == living.args.journal
    asleep = living.research.begin("watching it sleep", learn=False)
    living._night_moved("waking", "awake")                             # it wakes: that one ends too
    assert living.research.record.open_sessions == {} and living._learning is True
    living.close()

    infos = {info["id"]: info for info in list_sessions(root)}
    assert infos[quiet]["end_reason"] == "night" and infos[asleep]["end_reason"] == "night"
    kinds = [(r["kind"], (r["data"].get("phase") or r["data"].get("id"))) for r in rows(root)
             if r["kind"] in ("night", "session.end")]
    assert kinds == [("night", "bedtime"), ("session.end", quiet), ("night", "awake"), ("session.end", asleep)]
    assert all(r["who"] == "" for r in rows(root, kinds=["session.end"]))
    sessions = load(root).sessions.set_index("id")
    assert list(sessions["ended_by"]) == ["night", "night"] and not sessions["open"].any()
    page = TestClient(create_app(root), client=("192.168.1.20", 4000))
    listed = page.get("/api/sessions", headers={"Authorization": f"Bearer {research_token(root)}"}).json()
    assert [s["state"] for s in listed["sessions"]] == ["ended by the night"] * 2
    assert verify(root).ok


def test_a_session_open_too_long_or_over_a_night_the_life_missed_is_ended(tmp_path, monkeypatch):
    """A session longer than ``--research-max-session-hours`` is ended (reason
    ``timeout``), looked for once a minute and when the life starts; and one a night came
    for while no life was running is ended as the life starts (reason ``night``), so a
    ``learn: false`` session does not carry into its next day."""
    import datetime as dt

    from brain.agency.night import house_clock
    from brain.research.record import ResearchRecord

    from world.locale import load_locale

    now = time.time()
    # A window that has passed by the house's clock, which is the clock the life reads (Oslo),
    # whatever this machine's own zone is.
    local = load_locale().at(dt.datetime.fromtimestamp(now, dt.timezone.utc))
    window = f"{(local - dt.timedelta(hours=2)):%H:%M}-{(local - dt.timedelta(hours=1)):%H:%M}"   # passed
    root = tmp_path / "research"
    began = {}
    for title, ago, learn in (("overnight", 3 * 3600, False), ("long", 40 * 60, False), ("fresh", 5 * 60, True)):
        with ResearchRecord(root, clock=lambda ago=ago: now - ago, provenance_of={}) as record:
            began[title] = record.begin(title, learn=learn)
    living = _living(tmp_path, monkeypatch, window=window, research_max_session_hours=0.5)
    # Its night keeps the house's clock too, by which the window has passed: the suite's own
    # (midday, conftest) is inside it when the suite runs between 13:00 and 14:00 there.
    living.night.clock = house_clock
    assert living._learning is True                                    # neither learn:false one is left
    assert set(living.research.record.open_sessions) == {began["fresh"]}
    living.args.research_max_session_hours = 0.05                      # 3 minutes: fresh is too long now
    # The next look is due a minute after the one at the start; set it from now, so a start
    # slowed past a minute by a loaded machine does not make the look due already.
    living._stale_at = time.monotonic() + 60.0
    living.run(ticks=1)
    assert set(living.research.record.open_sessions) == {began["fresh"]}  # looked for once a minute
    living._stale_at = 0.0
    living.run(ticks=1)
    assert living.research.record.open_sessions == {}
    living.close()
    reasons = {info["title"]: info["end_reason"] for info in list_sessions(root)}
    assert reasons == {"overnight": "night", "long": "timeout", "fresh": "timeout"}
    start = next(rows(root, kinds=["life.start"]))["seq"]
    assert all(r["seq"] > start and r["who"] == "" for r in rows(root, kinds=["session.end"]))
    assert verify(root).ok


def test_the_gate_and_its_tools_are_recorded(tmp_path):
    from brain.agency.tools import ToolBox
    from brain.guard.selfchange import Change

    capture = open_capture(tmp_path / "research", token=False)

    class Gate:
        def __init__(self):
            self.saved = []

        def _save(self, change):
            self.saved.append(change)

    gate = Gate()
    capture.watch_gate(gate)
    capture.watch_gate(gate)                                # once is enough
    gate._save(Change(id="abc123", reason="faster recall", diff="", files=["brain/x.py"],
                      status="refused", detail="protected"))
    assert len(gate.saved) == 1

    box = ToolBox(workspace=tmp_path / "workspace")
    box.add("echo", "say it back", lambda text="": text, text="str")
    capture.watch_toolbox(box)
    assert box.call("echo", text="hi").ok
    box.propose("double", "twice", "def run(x):\n    return 2 * x\n", x="int")
    box.reject("double")
    before = tool_inventory(tmp_path / "workspace")
    (tmp_path / "workspace" / "tools" / "pending").mkdir(parents=True)
    (tmp_path / "workspace" / "tools" / "pending" / "helper.py").write_text("def run():\n    pass\n")
    assert capture.tools_changed(before, tool_inventory(tmp_path / "workspace")) == 1
    capture.close()

    root = tmp_path / "research"
    change = next(rows(root, kinds=["selfchange"]))["data"]
    assert change == {"id": "abc123", "status": "refused", "files": ["brain/x.py"],
                      "reason": "faster recall", "detail": "protected", "commit": ""}
    tools = [(row["data"]["name"], row["data"]["event"]) for row in rows(root, kinds=["tool"])]
    assert tools == [("echo", "used"), ("double", "written"), ("double", "rejected"),
                     ("helper", "written")]


def test_measures_keep_their_numbers_and_seal_their_words(tmp_path):
    from brain.research.record import erase, row_hash

    capture = open_capture(tmp_path / "research", token=False)
    row = capture.measure("aware", {"injection": {"score": 0.5, "passed": True, "n": 40,
                                                  "moments": ["Anna said the code is 42"],
                                                  "verdict": "insufficient"}},
                          lines=["injection 0.50 (Anna said the code is 42)"])
    capture.close()
    assert row["data"]["result"] == {"injection": {"score": 0.5, "passed": True, "n": 40}}
    assert "Anna" in row["data"]["text"] and "Anna" not in json.dumps(row["data"]["result"])
    sealed = row_hash(row)
    erase(row, ["text"])                                     # Anna is forgotten
    assert "Anna" not in json.dumps(row["data"]) and row_hash(row) == sealed


def test_a_row_that_cannot_be_written_does_not_stop_the_life(tmp_path):
    capture = open_capture(tmp_path / "research", token=False)
    said = []
    capture.log = said.append
    capture.record.close()
    assert capture.write("note", {"text": "x"}) is None
    assert capture.write("note", {"text": "y"}) is None
    assert capture.failures == 2 and len(said) == 1           # said once, counted always
    # Another kind is said too, however recently one was: a lost night row is never
    # hidden behind the state rows lost beside it.
    assert capture.night("report", summary="slept") is None
    assert capture.failures == 3 and capture.lost == {"note": 2, "night": 1}
    assert len(said) == 2 and "a night row was not written (1 night row so far, 3 in all)" in said[1]
    assert public({"seq": 1, "salt": {"text": "x"}}) == {"seq": 1}


def test_run_life_keeps_one_record_from_infancy_into_real_time(tmp_path):
    """``run_life.py``: its accelerated days write their nights, then the life in real time
    writes into the same open record, which outlives the living stage."""
    import run_life
    from brain.embodiment.growing import LifeSchedule
    from test_growing_up import _args as growing_args

    cfg = tiny("text,scene")
    args = growing_args(tmp_path, research_root=tmp_path / "research", research_state_hz=1.0,
                        port=0, ticks=3)
    capture = open_capture(tmp_path / "research")
    schedule = LifeSchedule.load(args.checkpoint, accelerated_days=1, day_steps=2)
    torch.manual_seed(0)
    assert run_life.grow_now(args, SimpleNamespace(accelerated_night_minutes=0.1), cfg,
                             torch.device("cpu"), schedule, log=lambda line: None,
                             research=capture)
    args.grow_schedule = schedule
    assert run_life.live(args, cfg, torch.device("cpu"), research=capture) == 0
    assert not capture.closed                              # the run closes it, not the life
    capture.close()
    root = tmp_path / "research"
    assert verify(root).ok
    night = next(row["data"] for row in rows(root, kinds=["night"]) if row["data"]["phase"] == "report")
    assert night["accelerated"] is True and night["day"] == 1
    assert night["provenance"]["checkpoint_fingerprint"]
    assert {p["phase"] for p in night["phases"]} >= {"consolidate", "practice"}
    starts = [row["data"]["stage"] for row in rows(root, kinds=["life.start"])]
    assert starts == ["realtime"] and len(list(rows(root, kinds=["action"]))) == 3


# ------------------------------------------------------------------ talk.py
def test_a_conversation_in_talk_writes_the_record(tmp_path, monkeypatch, capsys):
    import talk

    sizes = ["model_dim=64", "transformer_heads=4", "memory_dim=96", "transformer_layers=1",
             "frame_encoder_layers=1", "temporal_encoder_layers=1", "auditory_layers=1",
             "text_encoder_layers=1", "language_production_layers=1", "narrative_layers=1",
             "video_frames=2", "num_object_slots=3", "image_size=32", "patch_size=8",
             "workspace_audio_tokens=4", "workspace_text_tokens=4", "workspace_memory_tokens=2",
             "text_tokens=32", "param_dtype=fp32", "modalities=text"]
    said = iter(["hello there", "what is a river?", "/quit"])
    argv = ["--checkpoint", str(tmp_path / "ck" / "brain.pt"), "--state", str(tmp_path / "mind.state"),
            "--workspace", str(tmp_path / "workspace"), "--journal", str(tmp_path / "journal.txt"),
            "--corpora", str(tmp_path / "corpora"), "--who", "Anna", "--research-state-hz", "1000",
            "--self-change", "off", "--self-approve-tools", "off", "--device", "cpu"]
    for size in sizes:
        argv += ["--set", size]
    talk.main(argv, read=lambda prompt: next(said))
    root = tmp_path / "research"                          # beside the checkpoints' folder
    assert verify(root).ok
    kinds = [row["kind"] for row in rows(root)]
    assert {"life.start", "heard", "said", "state", "life.stop"} <= set(kinds)
    start = next(rows(root, kinds=["life.start"]))["data"]
    assert start["world"] == "terminal" and start["via"] == "talk.py"
    heard = [row for row in rows(root, kinds=["heard"])]
    assert [row["data"]["text"] for row in heard] == ["hello there", "what is a river?"]
    assert all(row["who"] == "Anna" and row["data"]["via"] == "terminal" for row in heard)
    assert all(row["data"]["source"] == "typed" and "confidence" not in row["data"] for row in heard)
    replies = [row for row in rows(root, kinds=["said"]) if row["data"]["kind"] == "reply"]
    assert len(replies) == 2 and replies[0]["data"]["to"] == "Anna"
    assert replies[0]["data"]["answers"] == heard[0]["seq"]
    assert "report" in replies[0]["data"]["policy"]          # what it chose from to answer
    state = next(rows(root, kinds=["state"]))["data"]
    assert "valence" in state and state["policy"] and state["regions"]
    assert not (root / ".token").exists()                  # no API here: no token made


def test_talk_goes_on_unrecorded_while_a_life_writes_the_record(tmp_path, capsys):
    import talk

    holder = open_capture(tmp_path / "research")
    try:
        args = SimpleNamespace(checkpoint=tmp_path / "ck" / "brain.pt", research_root=None,
                               no_research=False, research_state_hz=1.0)
        assert talk.open_research(args) is None
        assert "not recorded there" in capsys.readouterr().out
    finally:
        holder.close()


def test_talk_holding_the_record_has_the_welfare_rules_watching(tmp_path):
    """As the life does: the conversation's state rows are watched by the welfare rules, and
    a rule that ends sessions ends the one that is open; rules that cannot be read stop it
    before it starts."""
    import talk
    from brain.research import welfare
    from brain.research.record import session_info

    root = tmp_path / "research"
    root.mkdir()
    (root / "welfare.toml").write_text(           # a rule that fires on any two state rows
        '[rules.test]\nkind = "below"\nchannel = "agency"\nbelow = 100.0\nclear = 101.0\n'
        'seconds = 0.0\nmin_samples = 2\nend_sessions = true\n')
    args = SimpleNamespace(checkpoint=tmp_path / "ck" / "brain.pt", research_root=root,
                           no_research=False, research_state_hz=1.0)
    capture = talk.open_research(args)
    try:
        assert capture is not None and capture.welfare is not None and welfare.current() is capture.welfare
        assert capture.welfare.observe in capture.record.listeners
        sid = capture.record.begin("a talk", participants=[{"name": "Anna", "role": "researcher"}])
        for _ in range(3):
            capture.state({"valence": -0.5, "arousal": 0.9, "agency": 0.1})
        assert sid not in capture.record.open_sessions
    finally:
        capture.close()
    assert session_info(root, sid)["end_reason"] == "welfare"
    assert [r["data"]["rule"] for r in rows(root, kinds=["welfare"])] == ["test"]
    assert verify(root).ok
    (root / "welfare.toml").write_text("[rules.pain]\nthreshold = 2.0\n")      # not a chance
    with pytest.raises(SystemExit, match="welfare rules cannot be read"):
        talk.open_research(args)


# ------------------------------------------------------------------ one night a night
def _to_bed_near(living) -> None:
    """Its body a step from its bed, so bedtime is a few ticks."""
    import math

    world = living.world
    bed = world.things["bed-1"]
    world.set_body(living.being.name, x=bed.x + 2.0, z=bed.z + 0.3, heading=math.pi)
    living.being.observation = world.observe(living.being.name)


def _night_rows(root, life=None):
    if life is not None and life.research is not None:
        life.research.flush()
    return [row["data"] for row in rows(root, kinds=["night"])]


def test_a_life_restarted_inside_its_window_sleeps_one_night_grows_once_and_reports_once(tmp_path, monkeypatch):
    """docs/rehearsal.md, "Two machines and a core shard": restarting the life inside its night
    window (./hbp update, backup, restore) put it to bed again — another night, and another of
    the owner's growth steps. Now its night is in the ledger beside its checkpoint: started
    again in the same window it rests in bed until the window closes — no phase, no growth
    step, no second report, and the welfare pause raised after the night stays — and the next
    night sleeps and grows as ever. Its first three nights are ordinary: an owner's step is judged
    against what an ordinary night changes, and waits until three are measured
    (``continuity_of_self.MIN_NIGHTS``)."""
    import datetime as dt

    from brain.agency.night import NightLedger
    from brain.config import read_config_sidecar
    from brain.eval.continuity_of_self import MIN_NIGHTS, NightLog
    from brain.growth import ops, owner
    from brain.research.record import LIFTED
    from synthetic import write_books

    text = tmp_path / "corpora" / "text"
    text.mkdir(parents=True)
    write_books(text)
    now = [dt.datetime(2027, 1, 3, 0, 50)]
    living = _living(tmp_path, monkeypatch, night_minutes=0.05)
    living.night.clock = lambda: now[0]
    root, checkpoint = tmp_path / "research", living.args.checkpoint

    def a_day(life, day):
        now[0] = dt.datetime(2027, 1, day, 0, 50)
        life.run(ticks=4)                     # what it lived, the night's material

    def sleep_a_night(life):
        _to_bed_near(life)
        assert life.until(lambda it: it.night.state == "sleeping", 200) < 200
        life.night.wait(300)
        life.until(lambda it: it.night.state == "awake", 20)
        assert life.night.state == "awake"

    # Its first days and nights, ordinary (nothing grows: there is nothing yet to judge a growth
    # against), each night measured by the continuity battery as it begins and ends.
    for night in range(MIN_NIGHTS):
        a_day(living, 3 + night)
        now[0] = dt.datetime(2027, 1, 3 + night, 1, 0)
        sleep_a_night(living)
    assert NightLog.beside(checkpoint).waiting() == "" and len(NightLog.beside(checkpoint).ordinary()) == MIN_NIGHTS
    ordinary = len([n for n in _night_rows(root, living) if n["phase"] == "report"])
    assert ordinary == MIN_NIGHTS

    a_day(living, 6)
    layers = ops.layer_count(living.model)
    hidden = ops._swiglu(ops.workspace(living.model).layers[-1]).down_proj.in_features
    capacity = int(living.cfg.episodic_capacity)
    owner.OwnerPlan(asked_at=time.time(), start={"layers": layers, "hidden": hidden, "capacity": capacity},
                    target={"layers": layers + 3, "hidden": hidden, "capacity": capacity}
                    ).save(owner.plan_path(checkpoint))

    now[0] = dt.datetime(2027, 1, 6, 1, 0)
    sleep_a_night(living)
    assert len(owner.OwnerPlan.load(owner.plan_path(checkpoint)).done) == 1
    assert read_config_sidecar(checkpoint).transformer_layers == layers + 1
    # The step was judged against what its ordinary nights changed, and it stayed itself.
    step = [r for r in NightLog.beside(checkpoint).rows() if r["kind"] == "growth"]
    assert len(step) == 1 and step[0]["passed"] and step[0]["thresholds"] and "as the owner asked" in step[0]["what"]
    reports = [n for n in _night_rows(root, living) if n["phase"] == "report"]
    assert len(reports) == ordinary + 1 and reports[-1]["saved"] is True
    ledger = NightLedger.beside(checkpoint).read()
    assert ledger["night"] == "2027-01-05" and ledger["how"] == "finished" and "tune" in ledger["phases"]
    # After its night, a welfare rule pauses research (a session ended for pain at 02:40).
    sid = living.research.begin("a late visit")
    living.research.write("welfare", {"rule": "pain", "action": "end_sessions", "sessions": [sid],
                                      "channel": "pain", "value": 0.9, "message": "pain 0.9 for 35 s"})
    living.research.end(sid, reason="welfare")
    assert living.research.paused is not None
    living.close()

    # ./hbp update at 03:05: the same checkpoint and record, the same night.
    now[0] = dt.datetime(2027, 1, 6, 3, 5)
    again = _living(tmp_path, monkeypatch, cfg=read_config_sidecar(checkpoint), night_minutes=0.05)
    again.night.clock = lambda: now[0]
    made = []
    phases = again.night.phases
    again.night.phases = lambda: made.append(now[0]) or phases()
    _to_bed_near(again)
    again.until(lambda it: it.night.state == "resting", 200)
    assert again.night.state == "resting" and "the night of 2027-01-05 ran 01:00-" in again.night.resting
    again.run(ticks=5)
    assert again.night.state == "resting" and again.being.observation.body.asleep
    now[0] = dt.datetime(2027, 1, 6, 5, 0)
    again.until(lambda it: it.night.state == "awake", 20)
    assert again.night.state == "awake" and not made and getattr(again, "trainer", None) is None
    assert len(owner.OwnerPlan.load(owner.plan_path(checkpoint)).done) == 1
    assert read_config_sidecar(checkpoint).transformer_layers == layers + 1
    assert len([n for n in _night_rows(root, again) if n["phase"] == "report"]) == ordinary + 1
    assert [n["phase"] for n in _night_rows(root)][-4:] == ["bedtime", "resting", "waking", "awake"]
    assert again.research.paused is not None and not list(rows(root, kinds=[LIFTED]))
    assert NightLedger.beside(checkpoint).read() == ledger

    # The next night trains, and takes the owner's next step.
    now[0] = dt.datetime(2027, 1, 7, 1, 0)
    sleep_a_night(again)
    assert len(made) == 1 and len(owner.OwnerPlan.load(owner.plan_path(checkpoint)).done) == 2
    assert read_config_sidecar(checkpoint).transformer_layers == layers + 2
    assert len([n for n in _night_rows(root, again) if n["phase"] == "report"]) == ordinary + 2
    again.close()
    assert verify(root).ok


def test_a_life_stopped_in_the_middle_of_its_night_reports_it_once_and_rests(tmp_path, monkeypatch):
    """The life stopped mid-night (its process gone after relive began): the next start says
    so once — in the log and as that night's one report, nothing saved — and, inside the same
    window, rests until morning instead of sleeping the night again; a second restart says
    nothing more."""
    import datetime as dt

    from brain.agency.night import NightLedger, Window

    stopped = NightLedger.beside(tmp_path / "brain.pt")     # what the stopped process left
    stopped.began(dt.datetime(2027, 1, 6, 1, 2), Window())
    stopped.phase("diary", dt.datetime(2027, 1, 6, 1, 3))
    stopped.phase("relive", dt.datetime(2027, 1, 6, 1, 4))
    now = [dt.datetime(2027, 1, 6, 2, 30)]
    living = _living(tmp_path, monkeypatch)
    living.night.clock = lambda: now[0]
    root = tmp_path / "research"
    (report,) = [n for n in _night_rows(root, living) if n["phase"] == "report"]
    assert report["interrupted"] is True and report["saved"] is False and report["abandoned"] == "relive"
    assert "interrupted in relive" in report["summary"] and report["began_at"] == "2027-01-06T01:02:00"
    made = []
    living.night.phases = lambda: made.append(1) or {}
    _to_bed_near(living)
    living.until(lambda it: it.night.state == "resting", 200)
    assert living.night.state == "resting" and not made
    living.close()
    again = _living(tmp_path, monkeypatch)                   # restarted again: said once only
    again.close()
    assert len([n for n in _night_rows(root) if n["phase"] == "report"]) == 1
    assert NightLedger.beside(tmp_path / "brain.pt").read()["how"] == "interrupted"
