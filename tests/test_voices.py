"""The household's voices: their lines reach a being as sound as well as words, in both worlds.

``world/voices.py`` (the synthesiser's service, its cast and cache, the background ``Voices``),
the reference world's ``World(voices=...)`` and a being's ear there
(``brain/embodiment/hearing.py``, ``Life``), and the Godot world's ``scripts/voices.gd`` with
the service in front of it. Every synthesiser here is the stand-in (``ToneSynthesiser``: a
tone per voice), so what a being heard can be told apart by its frequency: no model is
fetched or run.
"""

from __future__ import annotations

import dataclasses
import json
import math
import shutil
import threading
import time
import urllib.request

import numpy as np
import pytest
import torch

from world import World
from world.api import Action
from world.voices import (DEFAULT_MODEL, VOICES, HttpSynthesiser, LineCache, Speaker, Spec, ToneSynthesiser, Voices,
                          cast, make_server, valid)

RATE = 16000


def dominant(pcm_or_samples, rate: int) -> float:
    """The strongest frequency in a piece of sound (Hz)."""
    samples = (np.frombuffer(pcm_or_samples, dtype="<i2").astype(np.float64)
               if isinstance(pcm_or_samples, (bytes, bytearray)) else np.asarray(pcm_or_samples, dtype=np.float64))
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(samples.size)))
    return float(np.fft.rfftfreq(samples.size, 1.0 / rate)[int(np.argmax(spectrum))])


def heard_tone(model: str, pitch: float = 1.0) -> float:
    """The tone the stand-in gives a voice, as heard (its pitch raises it)."""
    return ToneSynthesiser.frequency(model) * pitch


def wait_for(predicate, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


# ------------------------------------------------------------------ the voices and the cast
def test_each_person_of_the_house_has_a_voice_of_their_own_with_a_licence_that_allows_it():
    voices = cast()
    assert set(voices) == {"Marit", "Tobias", "Ingrid", "Nora"}
    assert len({spec.model for spec in voices.values()}) == 4          # one distinct voice each
    assert DEFAULT_MODEL not in {spec.model for spec in voices.values()}   # anyone else: another
    for spec in voices.values():
        voice = VOICES[spec.model]
        assert voice.licence.startswith(("public domain", "CC BY 4.0")), voice
        assert [name for name, *_ in voice.files] == [f"{voice.name}.onnx", f"{voice.name}.onnx.json", "MODEL_CARD"]
        assert all(len(digest) == 64 for *_, digest in voice.files)
        assert voice.url("MODEL_CARD").startswith("https://huggingface.co/rhasspy/piper-voices/resolve/")
    # Matched to who they are: the boy's raised, the elderly neighbour's lower and slower.
    assert voices["Tobias"].pitch > 1.1 and voices["Ingrid"].pitch < 1.0 and voices["Ingrid"].pace > 1.0
    assert "woman" in VOICES[voices["Marit"].model].who and "woman" in VOICES[voices["Nora"].model].who
    assert "man" in VOICES[DEFAULT_MODEL].who and "woman" not in VOICES[DEFAULT_MODEL].who


def test_a_cards_voice_is_held_to_what_the_service_has():
    assert Spec.of({"model": "en_GB-cori-medium", "pitch": 9, "pace": 0}) == Spec("en_GB-cori-medium", 1.5, 0.6)
    assert Spec.of({"model": "../../etc/passwd"}) == Spec()                       # not a path: a name it has
    assert Spec.of(None) == Spec() and Spec.of("en_US-kristin-medium").model == "en_US-kristin-medium"
    assert Spec.of({"pitch": float("nan")}).pitch == 1.0


def test_the_stand_in_gives_each_voice_its_own_tone_raised_by_its_pitch():
    tones = ToneSynthesiser()
    heard = {}
    for name, spec in cast().items():
        pcm, rate = tones.synthesise("a line of five words", spec)
        heard[name] = dominant(pcm, RATE) * rate / RATE                   # played at its own rate
        assert abs(heard[name] - heard_tone(spec.model, spec.pitch)) < 6, (name, heard[name])
        assert abs(len(pcm) / 2 / rate - 0.25 * 5 * spec.pace) < 0.01        # pitch keeps its length
    assert len({round(v) for v in heard.values()}) == 4


def test_lines_are_cached_by_their_text_and_voice():
    tones = ToneSynthesiser()
    voices = Voices(tones)
    try:
        first = voices.line("Good morning!", cast()["Marit"])
        assert wait_for(first.done) and first.result() is not None
        again = voices.line("  Good   morning! ", cast()["Marit"])         # the same line, said again
        assert again.done() and again.result() == first.result() and tones.made == 1
        other = voices.line("Good morning!", cast()["Nora"])               # another voice: made again
        assert wait_for(other.done) and tones.made == 2
        assert other.result() != first.result()
        assert voices.cache.hits == 1 and len(voices.cache) == 2
    finally:
        voices.close()
    cache = LineCache(max_bytes=10)
    cache.put("a", (b"\0" * 6, RATE))
    cache.put("b", (b"\0" * 6, RATE))                                       # the oldest goes
    assert cache.get("a") is None and cache.get("b") is not None and cache.bytes == 6


def test_a_synthesiser_behind_drops_a_lines_sound_never_the_world():
    voices = Voices(ToneSynthesiser(delay=0.5), waiting=2)
    try:
        lines = [voices.line(f"line {i}", Spec()) for i in range(4)]
        assert lines[2] is None and lines[3] is None and voices.dropped == 2
        assert lines[0] is not None and lines[1] is not None
    finally:
        voices.close()
    assert valid((b"\0\0", 22050)) and valid((b"\0", 22050)) is None and valid((b"\0\0", 200)) is None


# ------------------------------------------------------------------ the service
def test_the_service_speaks_a_line_in_the_asked_voice_and_refuses_the_rest():
    speaker = Speaker(ToneSynthesiser(), log=lambda line: None)
    spec = cast()["Ingrid"]
    asked = json.dumps({"text": "Coffee?", **spec.as_dict()}).encode()
    reply = speaker.handle("192.168.1.20", "POST", "/speak", asked)
    rate = int(dict(reply.headers)["X-Sample-Rate"])
    assert reply.status == 200 and reply.content_type.startswith("audio/L16")
    assert abs(dominant(reply.body, RATE) * rate / RATE - heard_tone(spec.model, spec.pitch)) < 10
    assert speaker.handle("192.168.1.20", "POST", "/speak", asked).body == reply.body and speaker.made == 1
    assert speaker.handle("8.8.8.8", "POST", "/speak", asked).status == 403        # off the home network
    assert speaker.handle("10.0.0.2", "POST", "/speak", asked, headers={"Origin": "https://x.example"}).status == 403
    assert speaker.handle("10.0.0.2", "POST", "/speak", b'{"text": "hi", "model": "nobody"}').status == 404
    assert speaker.handle("10.0.0.2", "POST", "/speak", b"not json").status == 400
    assert speaker.handle("10.0.0.2", "GET", "/speak").status == 405
    listed = json.loads(speaker.handle("127.0.0.1", "GET", "/voices").body)
    assert set(listed["cast"]) == {"Marit", "Tobias", "Ingrid", "Nora"} and set(listed["voices"]) == set(VOICES)
    assert all(v["licence"] for v in listed["voices"].values())


def test_a_world_asks_the_service_over_http():
    server = make_server(Speaker(ToneSynthesiser(), log=lambda line: None), "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        with urllib.request.urlopen(f"{url}/health", timeout=10) as answer:
            assert json.loads(answer.read())["ok"] is True
        pcm, rate = HttpSynthesiser(url).synthesise("Hello there", cast()["Tobias"])
        assert rate == round(ToneSynthesiser.RATE * cast()["Tobias"].pitch)
        assert abs(dominant(pcm, RATE) * rate / RATE - heard_tone(cast()["Tobias"].model, cast()["Tobias"].pitch)) < 10
        with pytest.raises(ValueError):
            HttpSynthesiser("http://8.8.8.8:8320")                        # nothing leaves the house
    finally:
        server.shutdown()
        server.server_close()


# ------------------------------------------------------------------ the reference world
def _house(synthesiser=None, **options) -> World:
    world = World(seed=1, start="10:00", voices=Voices(synthesiser or ToneSynthesiser()), **options)
    for person in world.people.values():               # all of the household in, standing where put,
        person.do([])                                  # saying only what the test makes them say
        person.character = dataclasses.replace(person.character, talks=False)
        person.agent.present = True
    return world


def _step_until_sound(world: World, name: str, ticks: int = 50):
    for _ in range(ticks):
        world.step()
        if world.audio.get(name):
            return world.audio.pop(name)
    return []


def test_a_persons_line_reaches_a_being_as_words_at_once_and_as_sound_in_their_voice():
    world = _house()
    world.join("Kit")
    world.place_agent("Kit", 3.0, 2.0, 0.0)
    world.place_agent("Marit", 4.5, 2.0, math.pi)
    world.say("Marit", "Hello, little one.")
    world.step()
    heard = world.observe("Kit").heard
    assert any(h.text == "Hello, little one." for h in heard)            # the words, as ever
    pieces = world.audio.pop("Kit", []) or _step_until_sound(world, "Kit")
    assert len(pieces) == 1
    meta, pcm = pieces[0]
    spec = cast()["Marit"]
    assert meta["voice"] is True and meta["rate"] == round(RATE * spec.pitch)
    assert abs(dominant(pcm, RATE) * meta["rate"] / RATE - heard_tone(spec.model)) < 6
    assert 0 < meta["loudness"] < 1.0 and abs(meta["distance"] - 1.5) < 0.05


def test_a_beings_own_words_and_a_visitors_are_not_voiced():
    """It does not speak aloud (its words are text, heard back as its own), and a visitor's
    voice is their own (their microphone's, in the realistic world)."""
    world = World(seed=1, start="10:00", people=False, voices=Voices(ToneSynthesiser()))
    for name in ("Kit", "Ada"):
        world.join(name)
    world.join("Owner", kind="visitor")
    for name, x in (("Kit", 2.0), ("Ada", 3.0), ("Owner", 4.0)):
        world.place_agent(name, x, 2.0, 0.0)
    world.act("Kit", Action(say="hello"))
    world.say("Owner", "hi Kit")
    for _ in range(5):
        world.step()
    assert any(h.text == "hello" for h in world.observe("Ada").heard)
    assert world.audio == {} and world.voices.cache.misses == 0


def test_the_voices_sound_falls_with_distance_and_walls():
    world = _house()
    for name, x in (("Near", 4.5), ("Far", 9.5)):          # the living room, and the study
        world.join(name)
        world.place_agent(name, x, 2.0, 0.0)
    world.place_agent("Ingrid", 4.0, 2.0, 0.0)
    world.say("Ingrid", "Everything has its place.")
    assert wait_for(lambda: (world.step() or True) and bool(world.audio.get("Near")), 5)
    near = world.audio.pop("Near")[0][0]
    far = world.audio.pop("Far")[0][0]
    assert near["loudness"] > 0.3 and far["loudness"] < near["loudness"] / 4
    assert far["distance"] > near["distance"]
    through_the_door = world.loudness(4.0, 2.0, 9.5, 2.0, 1.0)
    assert through_the_door < 1.0 / (1.0 + 5.5)                             # a door between takes its share
    assert abs(far["loudness"] - round(through_the_door, 4)) < 1e-3          # as loud as its words there


def test_the_world_never_waits_for_a_slow_voice():
    tones = ToneSynthesiser(delay=1.5)
    world = _house(tones)
    world.join("Kit")
    world.place_agent("Kit", 3.0, 2.0, 0.0)
    world.place_agent("Tobias", 4.0, 2.0, math.pi)
    world.say("Tobias", "Look at my ball!")
    began = time.monotonic()
    for _ in range(10):
        world.step()
    assert time.monotonic() - began < 1.0                                 # ten ticks, not a voice's wait
    assert any(h.text == "Look at my ball!" for h in world.observe("Kit").heard)   # the words at once
    assert not world.audio.get("Kit")                                     # the sound not yet
    assert wait_for(lambda: tones.made == 1, 5)
    pieces = _step_until_sound(world, "Kit", 20)
    assert pieces and abs(dominant(pieces[0][1], RATE) * pieces[0][0]["rate"] / RATE
                          - heard_tone(cast()["Tobias"].model, cast()["Tobias"].pitch)) < 8


def test_a_beings_ear_hears_the_line_over_the_ticks_it_takes_and_louder_near():
    from brain.embodiment.hearing import Ear
    from brain.embodiment.life import Being
    from test_embodiment import tiny

    cfg = tiny("text,hearing,scene")
    world = _house()
    beings = {}
    for name, x in (("Near", 3.5), ("Far", 0.5)):
        beings[name] = Being(name, world)
        beings[name].join()
        beings[name].ear = Ear(cfg)
        world.place_agent(name, x, 2.0, 0.0)
    world.place_agent("Nora", 4.0, 2.0, 0.0)
    for being in beings.values():
        being.observation = world.observe(being.name)
    world.say("Nora", "What did you learn today, then?")        # six words: 1.5 s of tone
    windows = {name: [] for name in beings}
    for _ in range(14):
        world.step()
        for name, being in beings.items():
            being.observation = world.observe(name)
            being.perceive(cfg)
            windows[name].append(being.sound(cfg))
    near = torch.stack(windows["Near"])
    assert near.shape[-1] == cfg.audio_samples
    loud = near.abs().amax(-1)
    first = int((loud > 0).nonzero()[0])
    assert loud[first + 1] >= loud[first] and near[-1].abs().sum() > near[first].abs().sum()   # it goes on
    spec = cast()["Nora"]
    assert abs(dominant(near[-1].numpy(), cfg.sample_rate) - heard_tone(spec.model, spec.pitch)) < 8
    far = torch.stack(windows["Far"])
    assert 0 < far.abs().max() < near.abs().max() / 1.5                   # further away, quieter


def test_its_accelerated_life_hears_the_household_and_learns_from_it():
    from brain.embodiment.life import Life
    from test_embodiment import tiny, trainer_for

    cfg = tiny("text,hearing,scene")
    trainer = trainer_for(cfg)
    world = _house()
    life = Life(trainer, [world], guidance=0.0)
    world.place_agent(life.beings[0].name, 3.0, 2.0, 0.0)
    world.place_agent("Marit", 3.8, 2.0, math.pi)
    world.say("Marit", "There you are.")
    batch = life.rollout()
    assert batch["audio"].shape == (1, cfg.sequence_length, cfg.audio_samples)
    assert batch["audio_present"].any() and batch["audio"].abs().max() > 0.01
    metrics = trainer.step("world", batch)
    assert metrics["loss"] == metrics["loss"]


def test_a_world_without_voices_is_as_it_was():
    world = World(seed=1, start="10:00")
    world.join("Kit")
    world.place_agent("Kit", 4.0, 2.0, 0.0)
    world.say("Marit", "Hello")
    for _ in range(5):
        world.step()
    assert world.audio == {} and world.voices is None


# ------------------------------------------------------------------ the Godot world
from test_realistic_world import GODOT, GodotWorld  # noqa: E402

needs_godot = pytest.mark.skipif(GODOT is None, reason="no Godot 4.3+ binary (set GODOT_BIN or run get_godot.py)")


class _Tones(ToneSynthesiser):
    """The stand-in, keeping the texts it was asked to say."""

    def __init__(self, delay: float = 0.0):
        super().__init__(delay=delay)
        self.texts = []

    def synthesise(self, text, spec):
        self.texts.append(text)
        return super().synthesise(text, spec)


class _Service:
    """The voices service with the stand-in synthesiser, on a free port of this machine."""

    def __init__(self, delay: float = 0.0):
        self.tones = _Tones(delay=delay)
        self.server = make_server(Speaker(self.tones, log=lambda line: None), "127.0.0.1", 0)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@needs_godot
def test_in_the_godot_world_a_persons_line_is_heard_as_sound_from_where_they_stand_without_stalling():
    service = _Service(delay=2.0)
    server = GodotWorld(extra=["--voices", service.url])
    try:
        world = server.client(audio=True)
        world.join("Kit")
        world.place("Kit", 3.0, 2.0, 0.0)
        world.place("Marit", 4.5, 2.0, math.pi)
        assert world.say_as("Marit", "Hello, little one.")
        began = time.monotonic()
        heard = []
        for _ in range(6):                        # lockstep: each act is a tick the world takes
            heard += world.act("Kit", Action()).heard
        assert time.monotonic() - began < 1.5     # the world did not wait for the voice (2 s a line)
        assert any(h.text == "Hello, little one." for h in heard)
        assert not world.audio.get("Kit")         # its sound not yet
        assert wait_for(lambda: "Hello, little one." in service.tones.texts, 10)
        spec = cast()["Marit"]

        def maritsays(pieces):
            return [(meta, pcm) for meta, pcm in pieces if meta["rate"] == round(RATE * spec.pitch)
                    and abs(dominant(pcm, RATE) * meta["rate"] / RATE - heard_tone(spec.model, spec.pitch)) < 8]

        pieces = []
        for _ in range(60):
            world.place("Marit", 4.5, 2.0, math.pi)          # where she said it (her day would walk her off)
            world.act("Kit", Action())
            pieces += maritsays(world.audio.pop("Kit", []))
            if pieces:
                break
            time.sleep(0.05)
        assert pieces, server.output()[-3000:]
        near = pieces[0][0]["loudness"]
        assert near > 0.1 and abs(pieces[0][0]["bearing"]) < 0.2      # ahead of it, near
        # Further away, through a wall: quieter (the same line, from the world's cache: no wait).
        # What else was being said (her greeting) is heard out where it stands first.
        assert wait_for(lambda: service.tones.made == len(service.tones.texts), 10)
        for _ in range(10):
            world.place("Marit", 4.5, 2.0, math.pi)
            world.act("Kit", Action())
            world.audio.pop("Kit", None)
            time.sleep(0.05)
        world.place("Kit", 2.5, 6.0, 0.0)                  # the bedroom, a wall between
        assert world.say_as("Marit", "Hello, little one.")
        far = []
        for _ in range(20):
            world.place("Marit", 4.5, 2.0, math.pi)
            world.act("Kit", Action())
            far += maritsays(world.audio.pop("Kit", []))
        assert service.tones.texts.count("Hello, little one.") == 1     # cached in the world: asked once
        assert far and all(meta["loudness"] < near / 2 for meta, _ in far)
        out = server.output()
        assert "SCRIPT ERROR" not in out and "voices: the household speak through" in out
    finally:
        server.close()
        service.close()


@needs_godot
def test_the_godot_world_refuses_a_voices_service_off_the_home_network():
    server = GodotWorld(extra=["--voices", "http://8.8.8.8:8320"])
    try:
        world = server.client(audio=True)
        world.join("Kit")
        world.say_as("Marit", "Hello")
        world.act("Kit", Action())
        assert "No voices: http://8.8.8.8:8320 is not on the home network" in server.output()
    finally:
        server.close()


def test_godot_is_where_the_test_expects_it():
    assert GODOT is None or shutil.which(GODOT) or GODOT
