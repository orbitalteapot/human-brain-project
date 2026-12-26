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
                          being_voice, cast, make_server, valid)

RATE = 16000


def dominant(pcm_or_samples, rate: int) -> float:
    """The strongest frequency in a piece of sound (Hz)."""
    samples = (np.frombuffer(pcm_or_samples, dtype="<i2").astype(np.float64)
               if isinstance(pcm_or_samples, (bytes, bytearray)) else np.asarray(pcm_or_samples, dtype=np.float64))
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(samples.size)))
    return float(np.fft.rfftfreq(samples.size, 1.0 / rate)[int(np.argmax(spectrum))])


def heard_tone(model: str, pitch: float = 1.0, speaker: str = "") -> float:
    """The tone the stand-in gives a voice, as heard (its pitch raises it)."""
    return ToneSynthesiser.frequency(model, speaker) * pitch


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
    unknown = speaker.handle("10.0.0.2", "POST", "/speak", b'{"text": "hi", "model": "../nobody"}')
    assert unknown.status == 200 and dict(unknown.headers)["X-Voice"] == DEFAULT_MODEL    # never a path
    assert speaker.handle("10.0.0.2", "POST", "/speak", b"not json").status == 400
    assert speaker.handle("10.0.0.2", "GET", "/speak").status == 405
    listed = json.loads(speaker.handle("127.0.0.1", "GET", "/voices").body)
    assert set(listed["cast"]) == {"Marit", "Tobias", "Ingrid", "Nora", "(the being)"}
    assert set(listed["voices"]) == set(VOICES) and listed["cast"]["(the being)"]["speaker"] == "p226"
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


def test_a_being_speaks_aloud_and_hears_itself_with_nothing_to_say_it_is_its_own():
    """Its words become sound in its own voice (the being file's), heard by another being from
    where it stands and by its own ears as any voice is: no name, no mark of its own in the
    piece; what the brain takes of a piece is its sound and how loud it is. A visitor's typed
    line is not voiced: a visitor's voice is their own (their microphone's)."""
    world = World(seed=1, start="10:00", people=False, voices=Voices(ToneSynthesiser()))
    for name in ("Kit", "Ada"):
        world.join(name)
    world.join("Owner", kind="visitor")
    for name, x in (("Kit", 2.0), ("Ada", 3.5), ("Owner", 4.0)):
        world.place_agent(name, x, 2.0, 0.0)
    world.act("Kit", Action(say="hello there"))
    world.say("Owner", "hi Kit")
    assert wait_for(lambda: world.voices.pending == 0, 5)
    for _ in range(3):
        world.step()
    assert any(h.text == "hello there" for h in world.observe("Ada").heard)       # the words, as ever
    own, heard_by_ada = world.audio.pop("Kit"), world.audio.pop("Ada")
    assert len(own) == len(heard_by_ada) == 1 and world.audio == {}               # the owner's line: no sound
    spec = being_voice()
    assert spec.model not in {v.model for v in cast().values()} | {DEFAULT_MODEL}   # no one else's voice
    for meta, pcm in (own[0], heard_by_ada[0]):
        assert abs(dominant(pcm, RATE) * meta["rate"] / RATE - heard_tone(spec.model, spec.pitch, spec.speaker)) < 8
    mine, theirs = own[0][0], heard_by_ada[0][0]
    assert set(mine) == set(theirs) and mine["speaker"] == "" and "own" not in mine   # shaped as any voice
    assert mine["loudness"] > theirs["loudness"]                                   # it is nearest its own mouth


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


# ------------------------------------------------------------------ knowing its own voice (brain/eval)
def test_own_voice_recognition_says_what_carries_it_against_a_shuffled_efference_copy():
    """By ear alone (the words' text left out), with the efference copy shuffled as the control:
    its voice unlike the other's is told apart by the sound, the copy shuffled or not; the double
    (the other in its own voice, at one level) leaves only the copy, which an untrained brain
    has not learnt to use. Nothing in what it perceived marks a voice as its own."""
    from brain.brain import Brain
    from brain.eval.awareness import awareness_lines
    from brain.eval.own_voice import live, recognition
    from brain.eval.selfhood import ABOVE
    from test_embodiment import tiny

    cfg = tiny("text,hearing,scene")
    torch.manual_seed(0)
    model = Brain(cfg)
    apart = live(cfg)
    assert all(not m.observation.heard and all(t.type != "voice" for t in m.tokens) for m in apart.moments)
    assert apart.labels.count(1) >= 8 and apart.labels.count(0) >= 8
    plain = recognition(model, cfg, apart)
    sound = plain["pathways"]["auditory"]
    assert sound["efference_shuffled"]["verdict"] == ABOVE and sound["carried_by"].startswith("the sound")
    assert plain["chance"] == 0.5 and set(plain["control"]) == {"auditory", "self"}
    double = recognition(model, cfg, live(cfg, double=True))
    assert double["double"] and double["pathways"]["auditory"]["efference_shuffled"]["verdict"] != ABOVE
    report = awareness_lines({"own_voice": plain, "own_voice_double": double})
    assert any("own voice (double)" in line and "carried by" in line for line in report)


def test_own_voice_is_a_research_battery_that_says_which_parts_it_claims():
    """On a fork its row says what carried it, as every self measure's does (the parts it claims
    silenced in turn: ``brain/research/batteries.py``); here, not a fork, it says it skipped that."""
    from brain.eval.lesions import Harness, describes
    from brain.research import batteries
    from test_embodiment import tiny
    from test_mind_round2 import make_mind

    battery = batteries.BATTERIES["own_voice"]
    assert "own_voice" not in batteries.STANDARD and set(battery.claims) == {"auditory", "self", "cerebellum"}
    mind = make_mind(tiny("text,hearing,scene"))
    parts = Harness(mind.session.model).parts
    claimed = {key for key, part in parts.items() if describes(part.entry, key, battery.claims)}
    assert {"auditory_cortex", "cerebellum"} <= claimed and any("self" in key for key in claimed)
    row = batteries.measure("own_voice", batteries.Context(mind=mind, seed=0), {"ticks": 240})
    assert row["carried_by"] == {"skipped": "only on a fork: it silences parts of the brain"}
    assert set(row["summary"]) == {"own_voice", "double"} and "tone stand-in" in row["result"]["voices"]
    assert row["summary"]["own_voice"]["carried_by"]


# ------------------------------------------------------------------ fetched, checked, served
def test_fetch_takes_only_files_that_match_their_checksums_and_status_checks_them_again(tmp_path, monkeypatch):
    import world.voices as voices

    payloads = {"good.bin": b"a voice", "bad.bin": b"not what was pinned"}
    monkeypatch.setattr(voices.urllib.request, "urlopen",
                        lambda url, timeout=None: __import__("io").BytesIO(payloads[url.rsplit("/", 1)[-1]]))
    monkeypatch.setattr(voices.time, "sleep", lambda seconds: None)
    digest = __import__("hashlib").sha256(b"a voice").hexdigest()
    said = []
    assert voices._download("https://x/good.bin", tmp_path / "v" / "good.bin", 7, digest, said.append) == ""
    assert (tmp_path / "v" / "good.bin").read_bytes() == b"a voice"
    problem = voices._download("https://x/bad.bin", tmp_path / "v" / "bad.bin", 7, digest, said.append, tries=2)
    assert problem and not (tmp_path / "v" / "bad.bin").exists()
    assert sorted(p.name for p in (tmp_path / "v").iterdir()) == ["good.bin"]      # no folder of its own left
    found = voices.status(tmp_path / "v", "x86_64")
    assert found["ok"] is False and found["runtime"] is None and found["voices"] == []
    assert any("is missing" in problem for problem in found["problems"])
    assert voices.status(tmp_path, "sparc")["problems"] == ["no synthesiser for sparc"]
    # The wheels and voices are pinned: every one has its size and SHA-256, from its makers' own places.
    for wheels in voices.WHEELS.values():
        assert {name.split("-")[0] for name, *_ in wheels} == {"piper_tts", "onnxruntime", "pathvalidate"}
        assert all(url.startswith("https://files.pythonhosted.org/") and len(digest) == 64 and size > 0
                   for _, url, size, digest in wheels)
    assert all(v.url(f).startswith(f"https://huggingface.co/rhasspy/piper-voices/resolve/{voices.REVISION}/")
               for v in VOICES.values() for f, *_ in v.files)


def test_the_voices_service_is_its_own_read_only_account_on_the_worlds_network(tmp_path):
    import yaml

    from test_hbp import _cfg, hbp

    compose = yaml.safe_load((hbp.REPO / "deploy" / "compose.yaml").read_text())
    service = compose["services"]["voices"]
    assert service["user"] == "10015:10015" and service["command"] == ["voices"] and service["profiles"] == ["world"]
    assert set(service["networks"]) == {"world"} and service["networks"]["world"]["aliases"] == ["voices"]
    assert service["volumes"] == ["models:/srv/hbp/models:ro"] and "ports" not in service
    assert compose["x-service"]["read_only"] is True and compose["x-service"]["cap_drop"] == ["ALL"]
    one_machine = yaml.safe_load((hbp.REPO / "deploy" / "compose.all.yaml").read_text())
    assert one_machine["services"]["voices"]["networks"] == {"life": {"aliases": ["voices"]}}
    assert "HBP_VOICES_URL" in compose["services"]["life"]["environment"]
    entry = (hbp.REPO / "deploy" / "container" / "entry.sh").read_text()
    assert "python -m world.voices status --root" in entry and "python -m world.voices serve --root" in entry
    assert "hbp-voices:10015" in (hbp.REPO / "deploy" / "container" / "Dockerfile").read_text()
    # The Godot world speaks through it; on one machine the life's own house in its infancy too.
    cfg = _cfg("all")
    assert "--voices http://voices:8320" in hbp.world_args(cfg)
    assert hbp.compose_env(cfg, tmp_path)["HBP_VOICES_URL"] == "http://voices:8320"
    assert hbp.compose_env(_cfg("spark"), tmp_path)["HBP_VOICES_URL"] == ""
    reference = _cfg("world")
    reference["world"]["kind"] = "reference"
    assert "--voices" not in hbp.world_args(reference)
    assert "voices" in hbp.SERVICES_BY_PROFILE["world"]


def test_fetch_and_check_fetch_and_check_the_voices(tmp_path, monkeypatch):
    from test_hbp import _rows, _run, hbp

    _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--owner-name", "Kari", "--no-build", "--cpu",
         "--owner-uid", "1000")
    code, ran = _run(tmp_path, monkeypatch, "fetch")
    said = [" ".join(words) for words in ran]
    assert code == 0 and any(line.endswith("fetch run python -m world.voices fetch --root /srv/hbp/models/voices")
                             for line in said)
    cfg, home = hbp.load(tmp_path / "hbp"), tmp_path / "hbp"
    answers = {"ok": False, "problems": ["en_US-kristin-medium.onnx is missing"], "runtime": None, "voices": []}
    asked = []

    def run(self, command, check=True, **kwargs):
        asked.append(list(command))
        return __import__("subprocess").CompletedProcess(command, 0, json.dumps(answers), "")

    monkeypatch.setattr(hbp.Docker, "run", run)
    report = hbp.Report()
    hbp.check_voices(cfg, home, hbp.Docker(dry=True), report)
    state, detail = _rows(report)["voices"]
    assert state == "FAIL" and "is missing" in detail and "./hbp fetch" in detail
    assert asked[-1][:4] == ["docker", "run", "--rm", "--network"] and asked[-1][4] == "none"
    assert asked[-1][-5:] == ["-m", "world.voices", "status", "--root", "/srv/hbp/models/voices"]
    assert "hbp_models:/srv/hbp/models:ro" in asked[-1]                      # read-only, no network
    answers.update(ok=True, problems=[], runtime="1.9.2", voices=list(VOICES))
    report = hbp.Report()
    hbp.check_voices(cfg, home, hbp.Docker(dry=True), report)
    assert _rows(report)["voices"] == ("ok", f"Piper 1.9.2 and {len(VOICES)} voices, every file checked")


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
        assert world.hello()["voices"]["state"] == "refused"
    finally:
        server.close()


@needs_godot
def test_the_godot_world_waits_for_a_voices_service_that_is_not_up_yet():
    """Compose starts the world and its voices together: a name that does not resolve yet is
    looked up again later (every 30 s), not refused for good; meanwhile words only."""
    server = GodotWorld(extra=["--voices", "http://voices-not-up.invalid:8320"])
    try:
        world = server.client(audio=True)
        world.join("Kit")
        world.say_as("Marit", "Hello")
        world.act("Kit", Action())
        assert world.hello()["voices"]["state"] == "waiting"
        assert "voices: http://voices-not-up.invalid:8320 is not up yet" in server.output()
        assert "No voices" not in server.output()
    finally:
        server.close()


def test_godot_is_where_the_test_expects_it():
    assert GODOT is None or shutil.which(GODOT) or GODOT


@needs_godot
def test_in_the_godot_world_a_being_speaks_aloud_heard_by_itself_and_the_owners_client():
    from websockets.sync.client import connect

    service = _Service()
    server = GodotWorld(extra=["--voices", service.url])
    try:
        world = server.client(audio=True)
        world.join("Kit")
        world.place("Kit", 3.0, 2.0, 0.0)
        with connect(server.url, max_size=None) as owner:
            owner.send(json.dumps({"type": "join", "name": "Owner", "kind": "visitor", "token": server.token,
                                   "audio": True}))
            assert wait_for(lambda: any(a["name"] == "Owner" for a in world.snapshot()["agents"]), 10)
            world.place("Owner", 4.0, 2.0, math.pi)
            world.act("Kit", Action(say="hello there"))
            own, owners = [], []
            for _ in range(40):
                world.act("Kit", Action())
                own += world.audio.pop("Kit", [])
                try:
                    while True:
                        message = owner.recv(timeout=0.05)
                        if isinstance(message, str) and json.loads(message).get("type") == "audio":
                            owners.append((json.loads(message), owner.recv(timeout=5)))
                except TimeoutError:
                    pass
                if own and owners:
                    break
        spec = being_voice()
        tone = heard_tone(spec.model, spec.pitch, spec.speaker)
        mine = [(m, p) for m, p in own if abs(dominant(p, RATE) * m["rate"] / RATE - tone) < 8]
        theirs = [(m, p) for m, p in owners if abs(dominant(p, RATE) * m["rate"] / RATE - tone) < 8]
        assert mine and theirs, server.output()[-3000:]
        assert mine[0][0]["speaker"] == "" and set(mine[0][0]) == {"type", "speaker", "rate", "loudness", "bearing",
                                                                   "bytes"}            # as any voice: no mark
        assert mine[0][0]["loudness"] > theirs[0][0]["loudness"] > 0.1          # nearest its own mouth
        kit_id = next(a["id"] for a in world.snapshot()["agents"] if a["name"] == "Kit")
        assert theirs[0][0]["from"] == kit_id                                       # played from where it stands
        assert "SCRIPT ERROR" not in server.output()
    finally:
        server.close()
        service.close()
