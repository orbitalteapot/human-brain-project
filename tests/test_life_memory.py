"""Its long memory: people recognised from the second meeting, its owner from birth,
every word kept verbatim across restarts, recall by time, place and person, an index
that agrees with brute force, a diary that cannot invent, and nothing leaving the
machine."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import socket
import wave
from pathlib import Path

import numpy as np
import pytest
import torch

from brain.agency.night import DEFAULT_PHASES, Window, run_night
from brain.config import Config
from brain.eval import voices
from brain.memory.diary import read_diary, since_last_visit, verify, write_diary
from brain.memory.lifelog import LifeLog
from brain.memory.people import PeopleMemory, introduced_name, relationships_in
from brain.memory.recollection import LifeMemory, parse_time
from brain.memory.voice import signature
from world.api import Body, Heard, Observation, Seen

TUESDAY_EVENING = dt.datetime(2026, 1, 6, 19, 30).timestamp()     # a Tuesday


class Clock:
    def __init__(self, t: float = TUESDAY_EVENING):
        self.t = t

    def __call__(self) -> float:
        return self.t


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def life(tmp_path, clock):
    memory = LifeMemory(tmp_path / "memory", clock=clock, block=256, lists=16)
    yield memory
    memory.close()


def _speakers():
    """Two clearly different voices and their utterances (fixed seeds)."""
    rng = np.random.default_rng(0)
    low = voices.Speaker(f0=105, scale=0.92, tilt=1.3, breath=0.04, jitter=0.01, swing=0.1,
                         bandwidth=1.0, f3=0.02, rate=4.0)
    high = voices.Speaker(f0=215, scale=1.15, tilt=1.2, breath=0.05, jitter=0.01, swing=0.12,
                          bandwidth=1.1, f3=-0.03, rate=4.5)
    return rng, low, high


def _obs(seen=(), heard=(), events=(), clock_hours=12.0):
    return Observation(agent="Kit", tick=0, clock=clock_hours, day=1, seen=list(seen),
                       heard=list(heard), events=list(events), body=Body())


# ------------------------------------------------------------------ people
def test_a_voice_heard_once_is_recognised_at_the_second_meeting():
    rng, low, high = _speakers()
    memory = PeopleMemory()
    first = memory.perceive({"voice": signature(voices.utterance(low, rng))}, name="Marit", when=0.0)
    memory.perceive({"voice": signature(voices.utterance(low, rng))}, name="Marit", when=10.0)
    other = memory.perceive({"voice": signature(voices.utterance(high, rng))}, name="Tobias", when=20.0)
    assert first.new and other.new and first.person.pid != other.person.pid

    # The next day, by voice alone: no name, no training, just retrieval.
    again = memory.perceive({"voice": signature(voices.utterance(low, rng))}, when=86_400.0)
    assert not again.new and again.person.pid == first.person.pid and again.person.name == "Marit"
    assert again.person.meetings == 2
    tobias = memory.identify({"voice": signature(voices.utterance(high, rng))})
    assert tobias.person is not None and tobias.person.name == "Tobias"


def test_a_body_met_once_in_the_world_is_known_again_after_a_restart(tmp_path, clock):
    marit = Seen(id="p1", kind="person", name="", distance=2.0, color=(0.33, 0.55, 0.36), size=1.68,
                state={"speaking": True})
    life = LifeMemory(tmp_path / "memory", clock=clock, block=256, lists=16)
    life.observe(_obs([marit], [Heard(speaker="", text="Good morning! I'm Marit.")]))
    record = life.people.by_name("Marit")
    assert record is not None, "her introduction names the body that spoke"
    life.close()

    clock.t += 3 * 86_400                                # days later, a new run, a new id
    again = LifeMemory(tmp_path / "memory", clock=clock, block=256, lists=16)
    seen = dataclasses.replace(marit, id="p7", state={})
    again.observe(_obs([seen]))
    assert set(again.present) == {record.pid}, "recognised by how she looks, in one meeting"
    assert again.people.people[record.pid].meetings == 2
    again.close()


def test_introductions_relationships_and_facts_are_kept():
    assert introduced_name("Hello, I'm Marit.") == "Marit"
    assert introduced_name("I'm tired") == ""
    assert ("sister", "Ingrid") in relationships_in("My sister is called Ingrid.")
    assert ("brother", "Tobias") in relationships_in("Tobias is my brother.")
    memory = PeopleMemory()
    pid = memory.perceive({}, name="Alex", when=0.0).person.pid
    memory.heard(pid, "My sister is called Ingrid. I like tea with honey. Do you?", when=1.0)
    person = memory.people[pid]
    assert person.relationships == {"sister": "Ingrid"}
    assert [f["text"] for f in person.facts] == ["My sister is called Ingrid.", "I like tea with honey."]


def test_two_records_of_one_person_merge_when_the_name_is_learned():
    rng, low, _ = _speakers()
    memory = PeopleMemory()
    named = memory.perceive({"voice": signature(voices.utterance(low, rng))}, name="Ruth", when=0.0)
    stranger = memory._new(5.0)                          # met unnamed, a split
    memory._learn(stranger, {"voice": signature(voices.utterance(low, rng))}, "")
    memory.heard(stranger.pid, "Oh, it's Ruth.", when=6.0)
    assert stranger.pid not in memory.people and len(memory) == 1
    assert memory.people[named.person.pid].utterances == 1


# ------------------------------------------------------------------ the owner
def _write_wav(path: Path, audio: np.ndarray, rate: int = 16_000) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())


def test_the_owner_is_known_on_day_zero_from_enrolment(tmp_path, clock):
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "enrol_owner", Path(__file__).resolve().parent.parent / "scripts" / "enrol_owner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    enrol = module.main

    rng, low, high = _speakers()
    sample = np.concatenate([voices.utterance(low, rng) for _ in range(5)])
    _write_wav(tmp_path / "owner.wav", sample)
    state = tmp_path / "checkpoints" / "mind.state"
    assert enrol(["--name", "Alex", "--voice", str(tmp_path / "owner.wav"), "--avatar", "AlexInWorld",
                  "--state", str(state)]) == 0

    life = LifeMemory(state.parent / "memory", clock=clock, block=256, lists=16)
    owner = life.people.owner
    assert owner is not None and owner.name == "Alex" and owner.relation_to_me == "the one who made me"
    assert owner.meetings == 0 and owner.familiarity() >= 0.8       # known before any meeting

    heard = life.heard("", "Hello little one.", waveform=voices.utterance(low, rng))
    assert heard.person is not None and heard.person.owner, "her voice, on day 0, with no name"
    stranger = life.heard("", "Hi there.", waveform=voices.utterance(high, rng))
    assert stranger.person is None or not stranger.person.owner
    typed = life.heard("you", "It's me at the keyboard.")
    assert typed.person.owner
    life.observe(_obs([], [Heard(speaker="AlexInWorld", text="I'm visiting!")]))
    assert life.speaker.person.owner, "the visitor's name in the world is the owner's"
    life.close()


# ------------------------------------------------------------------ verbatim, forever
@pytest.fixture(scope="module")
def tiny() -> Config:
    return dataclasses.replace(
        Config(), model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", episodic_capacity=200,
    )


def test_every_word_is_kept_verbatim_across_restarts_and_reaches_the_workspace(tmp_path, tiny):
    from brain.agency.mind import Mind
    from brain.brain import Brain
    from brain.interface import InteractionSession

    torch.manual_seed(0)
    brain = Brain(tiny).eval()
    state = tmp_path / "mind.state"
    said = "The spare key is under the blue pot, next to the 3 red tulips."
    session = InteractionSession(brain, tiny, torch.device("cpu"), ear_backend="learned",
                                 state_path=state)
    session.life.people.enrol_owner("Alex")
    mind = Mind(session)
    mind.turn("Hello, it's me.")
    mind.turn(said)
    reply = mind.turn("And the weather is lovely today.")["reply"]
    baseline = session.last_outputs["workspace_tokens"].shape[1]
    tokens = session.life.workspace(session)
    assert tokens is not None and tokens.shape[-1] == tiny.model_dim, "who it is talking to, as a token"
    session.save()
    session.life.close()

    for _ in range(2):                                   # restart, twice
        again = InteractionSession(brain, tiny, torch.device("cpu"), ear_backend="learned",
                                   state_path=state)
        rows = [again.life.log.row(i) for i in range(len(again.life.log))]
        assert any(r.get("k") == "heard" and r["text"] == said and r.get("name") == "Alex" for r in rows)
        assert any(r.get("k") == "said" and r["text"] == reply.strip() for r in rows if reply.strip())
        found = again.life.recall("Where is the spare key?", k=1, asker=again.life.people.owner.pid)
        assert found and found[0]["text"] == said, "the quote is exact"
        recalled = again.recall("what did I say about the spare key")
        assert recalled and recalled[0]["quote"] == said
        again.life.close()

    # The workspace takes the remembered tokens: more memory tokens with a life than without.
    plain = InteractionSession(brain, tiny, torch.device("cpu"), ear_backend="learned")
    assert plain.perceive("hello")["workspace_tokens"].shape[1] < baseline


# ------------------------------------------------------------------ time, place, person
def test_time_place_and_person_queries(life, clock):
    alex = life.people.enrol_owner("Alex").pid
    life.heard("you", "I left my glasses on the piano.")                       # Tuesday 19:30
    clock.t += 3 * 3600
    life.heard("Marit", "The soup needs more salt.")
    clock.t = dt.datetime(2026, 1, 7, 9, 15).timestamp()                         # Wednesday morning
    life.observe(_obs([Seen(id="sink", kind="sink", distance=2.0),
                       Seen(id="cup", kind="cup", distance=1.0, state={"on": "counter"})]))
    life.heard("Marit", "I'll be back on Friday.")
    life.heard("you", "Remember to water the ferns.")
    clock.t += 1800
    life.observe(_obs([Seen(id="sink", kind="sink", distance=2.0),
                       Seen(id="cup", kind="cup", distance=1.0, state={"in": "sink"})]))
    clock.t = dt.datetime(2026, 1, 8, 10, 0).timestamp()                         # Thursday

    tuesday = life.recall("What did Alex say on Tuesday evening?", k=3, asker=alex)
    assert [r["text"] for r in tuesday] == ["I left my glasses on the piano."]
    in_kitchen = life.recall("What did Marit say in the kitchen?", k=3)
    assert [r["text"] for r in in_kitchen] == ["I'll be back on Friday."]
    mine = life.recall("What did I say yesterday morning?", k=3, asker=alex)
    assert [r["text"] for r in mine] == ["Remember to water the ferns."]
    cup = life.recall("Where did I leave the cup?", k=1, asker=alex)
    assert cup[0]["where"] == "in the sink" and cup[0]["place"] == "kitchen"
    salt = life.recall("who said something about salt?", k=1)
    assert salt[0]["name"] == "Marit" and salt[0]["text"] == "The soup needs more salt."


def test_where_it_lives_is_learned_from_what_it_is_told(tmp_path, clock):
    """Nothing in the brain says where it lives (the house is in Norway: docs/people.md).
    It asks in the house, Marit tells it, and the line reaches its life memory from the
    world's observations as any other words do (``LifeMemory.observe``, every tick of its
    life): kept verbatim across a restart, and what it recalls when asked."""
    import math

    from world import Action, World

    clock.t = dt.datetime(2026, 12, 24, 9, 0).timestamp()
    life = LifeMemory(tmp_path / "memory", clock=clock, block=256, lists=16)
    assert life.recall("Where do I live?", k=3) == []          # nothing until it is told
    world = World(seed=0, start="09:00", date="2026-12-24")
    world.join("Kit")
    heard = []
    for i in range(400):
        marit = world.person("Marit").agent
        world.place_agent("Kit", marit.x + 0.8, marit.y, math.pi)
        obs = world.act("Kit", Action(say="Where do I live?" if i == 150 else None))
        clock.t += 0.2
        life.observe(obs)
        heard += [(h.speaker, h.text) for h in obs.heard if not h.own]
    told = "You live here with us in Oslo, Norway."
    assert ("Marit", told) in heard
    life.close()
    again = LifeMemory(tmp_path / "memory", clock=clock, block=256, lists=16)
    for question in ("Where do I live?", "What country do I live in?", "What did Marit say about Norway?",
                     "Where am I from?", "Where are we?", "What is this place?"):
        found = again.recall(question, k=1)
        assert found and found[0]["text"] == told and found[0]["name"] == "Marit", (question, found)
    again.close()


def test_questions_made_only_of_common_words_find_the_statements_that_answer_them(life, clock):
    """"Where am I from?" and "Where are we?" have no word uncommon enough to be indexed,
    and "What is this place?" none that the answer shares. Their form is what they share
    with "You live here with us in Oslo, Norway." (``QUESTION_FORMS`` against the
    lifelog's ``STATEMENT_FORMS``), so they find it, and an unrelated question does not."""
    home = ("Where am I from?", "Where are we?", "What is this place?", "Where do I live?")
    for question in home:
        assert life.recall(question, k=3) == [], "nothing until it is told"
    for speaker, line in (("Tobias", "I can kick the ball really far."),
                          ("Marit", "Good morning! I'm Marit. God jul!"),
                          ("Marit", "You live here with us in Oslo, Norway."),
                          ("Ingrid", "I live just down the road, by the school."),
                          ("Tobias", "The ball is in the garden."),
                          ("Marit", "Shall we have coffee and waffles?")):
        clock.t += 30
        life.heard(speaker, line)
    told = "You live here with us in Oslo, Norway."
    for question in home:
        found = life.recall(question, k=3)
        assert found[0]["text"] == told and found[0]["name"] == "Marit", (question, found)
    # Ingrid's own home is hers: asked by her, hers comes first.
    ingrid = life.people.by_name("Ingrid").pid
    assert life.recall("Where do I live?", k=1, asker=ingrid)[0]["name"] == "Ingrid"
    # A statement that shares no word with the question but its form.
    clock.t += 30
    life.heard("Nora", "You are from Norway, like all of us.")
    assert life.recall("Where am I from?", k=1)[0]["text"] == "You are from Norway, like all of us."
    # Unrelated questions do not pull those lines.
    lines = {told, "I live just down the road, by the school.", "You are from Norway, like all of us."}
    for question in ("What did Tobias say about the ball?", "Where is the ball?", "Where are we going?",
                     "How old is Tobias?", "What is your favourite colour?"):
        found = life.recall(question, k=3)
        assert not lines & {r["text"] for r in found}, (question, found)
    assert life.recall("What did Tobias say about the ball?", k=1)[0]["name"] == "Tobias"


def test_a_lifelog_indexed_by_an_older_version_is_indexed_again_once(tmp_path, monkeypatch):
    """The word index is derived from the rows (``row_terms``): when what it holds changes,
    ``TERMS_VERSION`` rises, and a log indexed by an older version is indexed again the first
    time it is opened for writing, in its sealed blocks and its tail, and nothing else in it
    changes. Shown with the statement forms left out of an older index."""
    from brain.memory import lifelog

    monkeypatch.setattr(lifelog, "STATEMENT_FORMS", {})                 # the older index
    monkeypatch.setattr(lifelog, "TERMS_VERSION", lifelog.TERMS_VERSION - 1)
    log = LifeLog(tmp_path / "log", dim=32, block=64, lists=4)
    for i in range(100):
        text = "You live here with us in Oslo, Norway." if i in (10, 90) else f"the cup is on shelf {i}"
        log.append({"t": 1000.0 + i, "k": "heard", "who": "P1", "text": text})
    assert log.sealed == 1 and not len(log.postings("form:home"))
    before = (log.postings("cup").tolist(), log.nearest(np.ones(32), 5))
    log.close()
    monkeypatch.undo()

    reader = LifeLog(tmp_path / "log", writable=False)                  # a reader rewrites nothing
    assert 10 not in reader.postings("form:home").tolist()
    reader.close()
    again = LifeLog(tmp_path / "log")
    assert again.postings("form:home").tolist() == [10, 90]
    assert (again.postings("cup").tolist(), again.nearest(np.ones(32), 5)) == before
    assert json.loads((tmp_path / "log" / "meta.json").read_text())["terms"] == lifelog.TERMS_VERSION
    again.close()


def test_time_words_become_windows():
    from brain.memory.diary import house_stamp, house_wall               # the house's clock

    now = house_stamp(dt.datetime(2026, 1, 8, 10, 0))                    # Thursday
    t0, t1 = parse_time("on Tuesday evening", now)
    assert house_wall(t0) == dt.datetime(2026, 1, 6, 17, 0)
    assert house_wall(t1) == dt.datetime(2026, 1, 6, 22, 0)
    t0, t1 = parse_time("yesterday", now)
    assert (house_wall(t0), house_wall(t1)) == (dt.datetime(2026, 1, 7), dt.datetime(2026, 1, 8))
    t0, t1 = parse_time("3 hours ago", now)
    assert t0 < now - 3 * 3600 < t1 <= now
    assert parse_time("what is my favourite film", now) == (None, None)


# ------------------------------------------------------------------ the disk index
def test_the_disk_index_agrees_with_brute_force_and_survives_a_crash(tmp_path):
    rng = np.random.default_rng(0)
    log = LifeLog(tmp_path / "log", dim=32, block=256, lists=16)
    centres = rng.normal(size=(12, 32))
    vectors = centres[rng.integers(12, size=3000)] + 0.3 * rng.normal(size=(3000, 32))
    vocabulary = [f"word{i}" for i in range(40)]
    texts = [" ".join(rng.choice(vocabulary, 4)) for _ in range(3000)]
    for i in range(3000):
        log.append({"t": 1000.0 + i, "k": "heard", "who": f"P{i % 7}", "text": texts[i]}, vectors[i])
    assert log.sealed == 3000 // 256

    for _ in range(10):
        query = rng.normal(size=32)
        exact = log.brute_nearest(query, 10)
        assert [i for i, _ in log.nearest(query, 10, nprobe=16, exact_below=0)] == [i for i, _ in exact]
        approximate = {i for i, _ in log.nearest(query, 10, nprobe=4, exact_below=0)}
        assert len(approximate & {i for i, _ in exact}) >= 7
        lo, hi = 700, 2100
        windowed = log.nearest(query, 5, lo, hi, nprobe=16, exact_below=0)
        assert all(lo <= i < hi for i, _ in windowed)
    for word in vocabulary[:5]:
        expected = [i for i, t in enumerate(texts) if word in t.split()]
        assert log.postings(word).tolist() == expected
    assert log.postings("who:p3").tolist() == list(range(3, 3000, 7))
    assert log.time_range(1500.0, 1600.0) == (500, 600)

    log.close()
    with open(tmp_path / "log" / "rows.jsonl", "ab") as handle:              # a crash mid-row
        handle.write(b'{"t": 99999, "text": "half a ro')
    with open(tmp_path / "log" / "times.f64", "ab") as handle:
        handle.write(np.float64(99999).tobytes())
    reopened = LifeLog(tmp_path / "log")
    assert len(reopened) == 3000 and reopened.row(2999)["text"] == texts[2999]
    reopened.append({"t": 5000.0, "text": "after the crash"})
    assert reopened.row(3000)["text"] == "after the crash"
    assert reopened.postings("crash").tolist() == [3000]
    reopened.close()


# ------------------------------------------------------------------ the diary
def _a_day(life, clock):
    life.people.enrol_owner("Alex")
    clock.t = dt.datetime(2026, 1, 6, 9, 0).timestamp()
    life.heard("you", "Good morning, I'm off to work.")
    clock.t += 4 * 3600                                  # the owner leaves; others come
    life.observe(_obs([Seen(id="sink", kind="sink", distance=2.0),
                       Seen(id="p2", kind="person", name="Marit", distance=1.5, color=(0.3, 0.5, 0.3),
                            size=1.68, state={"speaking": True}),
                       Seen(id="cup", kind="cup", distance=1.0, state={"on": "table"})],
                      [Heard(speaker="Marit", text="The tomatoes are coming along.")],
                      ["you picked up the cup"]))
    clock.t += 3 * 3600
    life.observe(_obs([Seen(id="tree", kind="tree", distance=3.0)], events=["you sat down on the bench"]))
    clock.t = dt.datetime(2026, 1, 6, 18, 0).timestamp()
    life.heard("you", "I'm home!")


def test_the_diary_keeps_only_what_happened(tmp_path, life, clock):
    _a_day(life, clock)
    rows = [life.log.row(i) for i in range(len(life.log))]
    assert verify("I talked with Marit in the kitchen.", rows)["supported"]
    assert verify('Marit said: "The tomatoes are coming along."', rows)["supported"]
    assert verify("I picked up the cup.", rows)["supported"]
    assert not verify("I talked with Tobias in the kitchen.", rows)["supported"]            # nobody
    assert not verify("I talked with Marit in the garden.", rows)["supported"]            # not there
    assert not verify('Marit said: "The roses are blooming."', rows)["supported"]         # not said
    assert not verify("I baked a cake.", rows)["supported"]                              # not done
    assert not verify("I picked up the cup in the evening.", rows)["supported"]          # not then

    def voice(prompt):
        return ("I talked with Marit in the kitchen. I baked a cake with Tobias. "
                                "Marit said: \"The tomatoes are coming along.\" I sat down on the bench.")
    prefix = tmp_path / "brain.pt"
    entry = write_diary(life, prefix, day=dt.date(2026, 1, 6), voice=voice)
    assert entry["source"] == "voice"
    assert "cake" not in entry["text"] and "I talked with Marit in the kitchen." in entry["text"]
    assert [d["text"] for d in entry["dropped"]] == ["I baked a cake with Tobias."]
    assert all(s["rows"] for s in entry["sentences"]), "every sentence points at its rows"
    assert Path(str(prefix) + ".diary.jsonl").exists() and Path(str(prefix) + ".diary.md").exists()
    assert read_diary(prefix)[-1]["text"] == entry["text"]

    invented = write_diary(life, prefix, day=dt.date(2026, 1, 6), voice=lambda p: "I flew to the moon.")
    assert "moon" not in invented["text"] and invented["source"].startswith("plain")
    assert "Marit" in invented["text"], "with nothing true written, the entry is the grounded claims"
    # The claims, the life log's own rows and what the diary leaves in it are data: no line in its
    # person is written for it, and its speech is given the facts with no instruction.
    from brain.memory.diary import _prompt, claims
    made = claims(rows)
    assert made and not any(c["text"].split()[0] in ("I", "My", "Me") for c in made)
    assert not invented["text"].startswith("I ") and " I " not in f" {invented['text']} "
    kept = [life.log.row(i) for i in range(len(life.log))]
    assert not any(str(r.get("text", "")).startswith(("I ", "My ")) for r in kept
                   if r.get("k") in ("place", "feel", "media", "diary", "event"))
    assert "first person" not in _prompt(made, "2026-01-06") and "Write" not in _prompt(made, "2026-01-06")


def test_since_your_last_visit_is_the_time_you_were_away(life, clock):
    _a_day(life, clock)
    owner = life.people.owner
    first_end = dt.datetime(2026, 1, 6, 9, 0).timestamp()
    back = dt.datetime(2026, 1, 6, 18, 0).timestamp()
    visit = since_last_visit(life, owner.pid)
    assert visit["span"] == (first_end, back)
    assert "Marit" in visit["summary"] and "picked up the cup." in visit["summary"]
    assert "I picked up" not in visit["summary"]                   # data, not a line in its person
    assert "off to work" not in visit["summary"] and "I'm home" not in visit["summary"]

    life.heard("you", "What did you do while I was gone?")
    lines = "\n".join(life.context_lines())
    assert "since their last visit" in lines and "Marit" in lines


def test_the_night_writes_the_diary_first_and_keeps_its_phases(tmp_path, life, clock):
    _a_day(life, clock)
    from brain.memory.diary import diary_phase

    assert [name for name, _ in DEFAULT_PHASES] == ["consolidate", "practice", "connect", "tune",
                                                    "improve"]          # the diary is not one
    moments = iter(dt.datetime(2026, 1, 7, 1, 0) + dt.timedelta(minutes=m) for m in range(0, 400, 5))
    ran = []
    phases = {"diary": diary_phase(life, tmp_path / "brain.pt"),
              "consolidate": lambda minutes: ran.append("consolidate") or {"summary": "ok"}}
    report = run_night(phases, Window(), clock=lambda: next(moments), log=lambda *_: None)
    assert report.phases[0]["phase"] == "diary" and "wrote" in report.phases[0]["summary"]
    assert ran == ["consolidate"]
    assert read_diary(tmp_path / "brain.pt")


# ------------------------------------------------------------------ nothing leaves
def test_nothing_leaves_the_machine(tmp_path, clock, monkeypatch):
    def refused(*args, **kwargs):
        raise AssertionError("memory tried to open a network connection")

    monkeypatch.setattr(socket, "socket", refused)
    monkeypatch.setattr(socket, "create_connection", refused)
    monkeypatch.setattr(socket, "getaddrinfo", refused)
    from brain.eval.memory import attribution, owner_day_zero

    rng, low, _ = _speakers()
    root = tmp_path / "memory"
    life = LifeMemory(root, clock=clock, block=256, lists=16)
    life.people.enrol_owner("Alex", [(np.concatenate([voices.utterance(low, rng) for _ in range(3)]), 16_000)])
    life.heard("", "Hello!", waveform=voices.utterance(low, rng))
    life.heard("Marit", "I'm Marit.")
    life.recall("what did Marit say?")
    write_diary(life, tmp_path / "brain.pt")
    life.close()
    attribution(objects=2, per_day=20, root=tmp_path / "battery")
    owner_day_zero(trials=1)
    written = {p.relative_to(tmp_path).parts[0] for p in tmp_path.rglob("*") if p.is_file()}
    assert written <= {"memory", "brain.pt.diary.jsonl", "brain.pt.diary.md"}
    from brain.memory.voice import DIM

    with np.load(root / "people" / "views.npz") as views:
        voice = [views[k] for k in views.files if k.endswith("__voice")]
    assert voice and all(v.shape[1] == DIM for v in voice), "a voice is kept as a signature, never as audio"


# ------------------------------------------------------------------ the battery
@pytest.mark.parametrize("measure, options", [
    ("forgetting", {"delays": (60,), "facts_per_delay": 1, "per_day": 20}),
    ("attribution", {"objects": 1, "per_day": 20}),
    ("where", {"things": 2, "moves": 5}),
])
def test_a_battery_measure_removes_only_the_folder_it_made(tmp_path, monkeypatch, measure, options):
    import tempfile

    from brain.eval import memory as M

    made = []
    real = tempfile.mkdtemp

    def recording(*args, **kwargs):
        made.append(Path(real(*args, **kwargs)))
        return str(made[-1])

    monkeypatch.setattr(tempfile, "mkdtemp", recording)
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "keep.txt").write_text("the caller's", encoding="utf-8")
    getattr(M, measure)(root=mine, **options)              # a folder the caller gave: kept
    assert (mine / "keep.txt").read_text(encoding="utf-8") == "the caller's"
    assert [p.name for p in mine.iterdir()] == ["keep.txt"]  # its own life's folder in it went
    getattr(M, measure)(**options)                         # none given: one of its own, removed
    assert len(made) == 2 and not any(p.exists() for p in made)


def test_the_battery_beats_its_controls():
    from brain.eval.memory import attribution, forgetting, where

    curve = forgetting(delays=(60, 7 * 86_400), facts_per_delay=3, per_day=150, window=50)["curve"]
    assert curve["7d"]["hybrid"] == 1.0 and curve["7d"]["recent_only"] == 0.0
    assert curve["1min"]["hybrid"] == 1.0 and curve["7d"]["no_memory"] == 0.0
    said = attribution(objects=3, per_day=60)
    assert said["what_did_X_say"]["hybrid"] > said["what_did_X_say"]["speaker_blind"]
    placed = where(things=4, moves=30)
    assert placed["vs_own_observation"] == 1.0
    assert placed["vs_truth"] >= placed["no_memory_vs_truth"]


def _unread_parameters(function) -> list:
    """The parameters ``function`` takes and never reads."""
    import ast
    import inspect
    import textwrap

    tree = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    taken = [a.arg for a in tree.args.args + tree.args.kwonlyargs if a.arg not in ("self", "cls")]
    read = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    return [name for name in taken if name not in read]


def test_learning_a_view_takes_only_what_it_uses():
    """``perceive`` decides whether a view is sure enough to keep (it passes no cues
    otherwise), so ``_learn`` takes no ``confirmed`` flag it would only ignore; and an
    unsure match still leaves the record's views as they were."""
    assert _unread_parameters(PeopleMemory._learn) == []
    rng, low, high = _speakers()
    memory = PeopleMemory()
    ruth = memory.perceive({"voice": signature(voices.utterance(low, rng))}, name="Ruth", when=0.0).person
    views = len(memory.banks[ruth.pid]["voice"])
    memory.perceive({"voice": signature(voices.utterance(high, rng))}, when=10.0)   # not sure: someone new
    assert len(memory.banks[ruth.pid]["voice"]) == views


def test_asking_for_none_gives_none(tmp_path):
    """A limit of 0 asks for no entries ("/diary 0"), not for every one (a ``[-0:]``
    slice is the whole list)."""
    from brain.memory import EpisodicStore, MindState

    prefix = tmp_path / "brain.pt"
    with open(f"{prefix}.diary.jsonl", "w", encoding="utf-8") as handle:
        for day in ("2026-01-05", "2026-01-06"):
            handle.write(json.dumps({"date": day, "text": f"The day of {day}."}) + "\n")
    assert [e["date"] for e in read_diary(prefix, limit=1)] == ["2026-01-06"]
    assert read_diary(prefix, limit=0) == []

    store = EpisodicStore(dim=4, capacity=8)
    for i in range(3):
        store.write(torch.ones(4), text=f"moment {i}", timestamp=float(i))
    assert [e.text for e in store.recent(1)] == ["moment 2"] and store.recent(0) == []

    state = MindState()
    for i in range(3):
        state.remember_turn("Marit", f"line {i}", float(i))
    assert [t.text for t in state.recent_dialogue(1)] == ["line 2"] and state.recent_dialogue(0) == []


def test_a_session_keeps_whom_it_saw_and_what_it_learns_from_across_a_restart(tmp_path, tiny):
    """Its entity store (whom it saw, by face) was saved beside its state as ``.entities`` and
    never read back, and its curiosity and its event segmenter were never saved at all (the
    mind state has a place for both): every restart began them anew. A session made with the
    same state path now takes all three back."""
    from brain.brain import Brain
    from brain.interface import InteractionSession
    from brain.memory import MindState

    torch.manual_seed(0)
    brain = Brain(tiny).eval()
    path = tmp_path / "mind.state"
    session = InteractionSession(brain, tiny, torch.device("cpu"), ear_backend="learned", state_path=path)
    face = torch.randn(tiny.identity_dim)
    session.entities.name_current(face, "Marit")
    for surprise in (0.9, 0.7, 0.5, 0.4):
        session.curiosity.observe("live:world", surprise)
    for i in range(40):
        session.segmenter.observe(0.1 * (i % 7))
    session.save()
    session.life.close()

    again = InteractionSession(brain, tiny, torch.device("cpu"), ear_backend="learned",
                               state=MindState.load(path), state_path=path)
    try:
        entity, _, _ = again.entities.observe(face, context="camera")
        assert entity is not None and entity.name == "Marit"
        assert again.curiosity.state() == session.curiosity.state()
        assert list(again.segmenter.history) == list(session.segmenter.history)
        assert again.segmenter.boundaries == session.segmenter.boundaries
    finally:
        again.life.close()


def test_the_readable_diary_is_written_again_through_a_public_door(tmp_path):
    """Forgetting a person rewrites the diary's entries and then its readable copy, from
    another module (``brain/research/governance.py``): that door is public,
    ``diary.write_readable``, and the private name it used is gone."""
    from brain.memory import diary

    prefix = tmp_path / "brain.pt"
    with open(f"{prefix}.diary.jsonl", "w", encoding="utf-8") as handle:
        handle.write(json.dumps({"date": "2026-01-06", "text": "I talked with [forgotten]."}) + "\n")
    diary.write_readable(prefix)
    assert Path(f"{prefix}.diary.md").read_text(encoding="utf-8").splitlines()[:5] == [
        "# Diary", "", "## 2026-01-06", "", "I talked with [forgotten]."]
    assert not hasattr(diary, "_write_readable")
