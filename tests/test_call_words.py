"""A caller's words, and the being hanging up (``world/video_call.py``, ``video_call.gd``,
``docs/calls.md``).

In a call the being heard the caller's voice as sound only, never as words, while a visitor's voice
reaches it as heard lines through the speech recogniser (with how sure it was). Now a caller's voice
goes the same way: cut into utterances (a pause ends one), recognised, and said from the tablet,
unnamed, as speech with its confidence, heard by the beings in earshot alone (never the household).
The research record keeps of such a line what it keeps of a visitor's, and a caller who did not
agree that their words may be recorded is withheld as a visitor in the room is. And the being could
not end a call: touching (or opening) the tablet during one did nothing. Now it hangs up, as data:
it is told only that it touched the tablet. Both worlds.
"""

from __future__ import annotations

import http.server
import json
import math
import threading
import time
from contextlib import contextmanager

import numpy as np
import pytest

from world import Action, World
from world import video_call
from world.api import Heard

BY_THE_TABLET = (9.78, 6.9, math.pi / 2)
RATE = 16000


def _voice(seconds: float) -> bytes:
    t = np.arange(int(seconds * RATE)) / RATE
    return (np.sin(2 * math.pi * 220 * t) * 9000).astype("<i2").tobytes()


def _quiet(seconds: float) -> bytes:
    return (np.random.default_rng(0).normal(0, 30, int(seconds * RATE))).astype("<i2").tobytes()


def _pieces(pcm: bytes, seconds: float = 0.2):
    step = int(seconds * RATE) * 2
    return [pcm[i:i + step] for i in range(0, len(pcm), step)]


def _say(feed, voiced: float = 1.0, after: float = 0.8):
    """A sentence on a call: ``voiced`` seconds of voice, then quiet, in pieces of 0.2 s."""
    for piece in _pieces(_quiet(0.4)) + _pieces(_voice(voiced)) + _pieces(_quiet(after)):
        feed(piece)


# ------------------------------------------------------------------ utterances
def test_a_callers_voice_is_cut_into_utterances_a_pause_ends():
    cut = video_call.Utterances(RATE)
    assert all(cut.take(p) is None for p in _pieces(_quiet(2.0)))          # quiet alone: nothing
    done = [u for u in (cut.take(p) for p in _pieces(_voice(1.0)) + _pieces(_quiet(0.8))) if u]
    assert len(done) == 1 and 1.5 <= len(done[0]) / 2 / RATE <= 1.7        # the voice and its pause, no more
    clicks = [u for u in (cut.take(p) for p in _pieces(_voice(0.2)) + _pieces(_quiet(0.8))) if u]
    assert clicks == []                                                      # a click is not words
    long = [u for u in (cut.take(p) for p in _pieces(_voice(16.0))) if u]
    assert len(long) == 1 and len(long[0]) / 2 / RATE == pytest.approx(video_call.UTTERANCE_SECONDS)


# ------------------------------------------------------------------ the reference world
def _house(people=False) -> World:
    world = World(people=people, start="10:00")
    world.join("Ada")
    world.place_agent("Ada", *BY_THE_TABLET)
    return world


def _until(world, test, ticks=40):
    for _ in range(ticks):
        obs = world.act("Ada", Action())
        if test(obs):
            return obs
        time.sleep(0.02)
    raise AssertionError("never came")


def test_a_callers_words_reach_the_being_from_the_tablet_as_a_visitors_recognised_words_do():
    world = _house(people=True)
    calls = world.activities.calls
    asked = []

    def recognise(pcm, rate):
        asked.append((len(pcm), rate))
        return {"text": "  hello   Ada ", "confidence": 0.82}

    calls.hear_with(recognise)
    calls.start("Owner")
    _say(lambda piece: calls.audio("Owner", piece))
    obs = _until(world, lambda o: any(h.text == "hello Ada" for h in o.heard))
    line = next(h for h in obs.heard if h.text == "hello Ada")
    assert (line.speaker, line.source, line.confidence, line.own) == ("", "speech", 0.82, False)
    assert 0.0 < line.loudness < 1.0 and line.distance < video_call.CALL_RANGE
    assert asked and asked[0][1] == RATE
    # The people of the house never hear a call, its words no more than its voice.
    people = [a for a in world.agents.values() if a.kind == "person"]
    assert people and not any(h.text == "hello Ada" for p in people for h in p.heard)
    # Words that come after the call ended are not said.
    _say(lambda piece: calls.audio("Owner", piece))
    calls.stop("Owner")
    for _ in range(10):
        assert not any(h.text == "hello Ada" for h in world.act("Ada", Action()).heard)
        time.sleep(0.02)


def test_without_a_recogniser_a_callers_voice_stays_sound_only():
    world = _house()
    calls = world.activities.calls
    calls.start("Owner")
    world.audio.clear()
    _say(lambda piece: calls.audio("Owner", piece))
    assert world.audio["Ada"] and calls.call.utterances is None
    for _ in range(5):
        assert not world.act("Ada", Action()).heard


def test_the_record_keeps_of_a_callers_line_what_it_keeps_of_a_visitors_and_withholds_it_alike():
    from brain.research.capture import heard_data, withhold
    from brain.research.participants import Consents

    call_line = Heard("", "hello Ada", 0.3, 1.2, 0.5, source="speech", confidence=0.82)
    visitor_line = Heard("", "hello Ada", 0.3, 1.2, 0.5, source="speech", confidence=0.82)
    assert heard_data(call_line) == heard_data(visitor_line)
    data, who = heard_data(call_line)
    assert who == "" and set(data) == {"text", "speaker", "media", "distance", "loudness", "bearing", "source",
                                       "confidence"}
    # A caller who did not agree that their words may be recorded: their line is withheld, as a
    # visitor's named line would be; the owner's, and anyone's off a call, as before.
    consents = Consents({"Kari": {"words"}})

    class Obs:
        def __init__(self, call):
            self.heard, self.seen, self.call = [Heard("", "hello Ada", source="speech"),
                                                Heard("Bo", "hi", source="household")], [], call

    on = Obs({"state": "on", "with": "Kari", "by": "owner"})
    out = withhold(on, consents)
    assert [h.text for h in on.heard] == ["hi"] and len(out) == 1 and out[0].text != "hello Ada"
    for call in ({"state": "on", "with": "Owner"}, {}, {"state": "ringing", "with": ""}):
        obs = Obs(call)
        assert withhold(obs, consents) == [] and len(obs.heard) == 2


def test_touching_the_tablet_during_a_call_hangs_up_and_says_no_more_than_the_touch():
    world = _house()
    calls = world.activities.calls
    calls.start("Owner")
    calls.take_notices()
    obs = world.act("Ada", Action(verb="touch", target="tablet"))
    assert obs.events == ["you touched the tablet"] and calls.call is None and calls.ring is None
    (what, ended), = calls.take_notices()
    assert what == "ended" and ended["with"] == "Owner" and ended["why"] == "hung_up"
    assert not world.act("Ada", Action()).call
    calls.start("Owner")
    world.act("Ada", Action(verb="open", target="tablet"))           # opening it is using it too
    assert calls.call is None and calls.history[-1]["why"] == "hung_up"


@contextmanager
def _asr(text="hello Ada", confidence=0.82):
    """An ASR host on loopback (as python -m world.asr_host answers): what it was sent, kept."""
    got = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 - http.server's name
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            got.append((self.path, self.headers.get("Content-Type", ""), body))
            answer = json.dumps({"text": text, "confidence": confidence}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/v1", got
    finally:
        server.shutdown()
        server.server_close()


def test_the_reference_worlds_recogniser_asks_an_asr_host_on_the_home_network_only():
    from world.home_network import IsolationError

    with _asr() as (url, got):
        said = video_call.recogniser(url)(_voice(1.0), RATE)
    assert said == {"text": "hello Ada", "confidence": 0.82}
    path, kind, body = got[0]
    assert path == "/v1/audio/transcriptions" and kind.startswith("multipart/form-data; boundary=")
    assert b"RIFF" in body and b'name="response_format"\r\n\r\nverbose_json' in body
    with pytest.raises(ValueError):
        video_call.recogniser("ftp://asr.lan/v1")
    with pytest.raises(IsolationError):
        video_call.recogniser("http://8.8.8.8:8300/v1")(_voice(0.5), RATE)


# ------------------------------------------------------------------ the Godot world
def test_in_the_godot_world_a_callers_words_reach_the_being_and_its_touch_hangs_up():
    from test_realistic_world import GODOT, GodotWorld

    if GODOT is None:
        pytest.skip("no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")
    pytest.importorskip("websockets")
    from websockets.sync.client import connect

    with _asr() as (url, got):
        godot = GodotWorld(extra=["--no-people", "--asr", url])
        try:
            world = godot.client(timeout=60)
            world.join("Ada")
            world.place("Ada", *BY_THE_TABLET)
            with connect(f"ws://127.0.0.1:{godot.port}/ws", max_size=None) as ws:
                ws.send(json.dumps({"type": "call", "op": "start", "name": "Owner", "token": godot.token,
                                    "rate": RATE}))
                assert json.loads(ws.recv(10))["item"] == "call:Owner"
                _say(lambda piece: ws.send(b"A" + piece))
                line = None
                for _ in range(80):
                    obs = world.act("Ada", Action())
                    line = next((h for h in obs.heard if h.text == "hello Ada"), None)
                    if line is not None:
                        break
                    time.sleep(0.05)
                assert line is not None, godot.output()[-2000:]
                assert (line.speaker, line.source, line.confidence) == ("", "speech", 0.82)
                assert got and got[0][0] == "/v1/audio/transcriptions"
                # Its touch hangs up: the caller is told, the being only that it touched the tablet.
                obs = world.act("Ada", Action(verb="touch", target="tablet"))
                assert "you touched the tablet" in obs.events
                ended = None
                deadline = time.time() + 10
                while ended is None and time.time() < deadline:
                    world.act("Ada", Action())
                    message = ws.recv(5)
                    if isinstance(message, str) and "ended" in json.loads(message):
                        ended = json.loads(message)["ended"]
                assert ended is not None and ended["with"] == "Owner" and ended["why"] == "hung_up"
                assert world.snapshot()["activities"]["call"]["on"] is None
                assert not world.act("Ada", Action()).call
            world.close()
            out = godot.output()
        finally:
            godot.close()
    assert "SCRIPT ERROR" not in out, out[-3000:]
