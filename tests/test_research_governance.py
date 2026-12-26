"""Governance: participants under pseudonyms with their consent, and a person who
withdraws forgotten everywhere the life keeps them — with the chain, the indexes and
everyone else's memories intact, and an honest account of what stays.

The forgetting test builds a synthetic life with every store a real one has (the record
with a session, the lifelog with sealed index blocks, the people memory with voice views
and a voice print, moment vectors, the diary, the Mind's transcript, the episodic and
entity stores, the household's memories, the journal, other files beside the
checkpoint, an analysis export) and then reads every byte of every file afterwards.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import time
import wave
from pathlib import Path

import numpy as np
import pytest
import torch

from brain.eval import voices
from brain.memory.diary import write_diary
from brain.memory.entities import EntityStore
from brain.memory.episodic import EpisodicStore
from brain.memory.lifelog import LifeLog, row_terms
from brain.memory.people import PeopleMemory
from brain.memory.recollection import EpisodeVectors, LifeMemory
from brain.memory.state import MindState
from brain.research import governance as gov
from brain.research import participants as parts
from brain.research import record as rec

ROOT = Path(__file__).resolve().parent.parent
NAME = "Zephyrine"
PHRASE = "my grandmother's blue umbrella was stolen in Oslo"
OTHER = "Bertil"
OTHER_PHRASE = "the tomatoes need more sunlight this spring"


def _a_recent_morning() -> float:
    """01:00 local today, or yesterday when it is not yet 03:00: the synthetic life is
    lived a little before now, so forgetting (on the real clock) comes after it."""
    now = dt.datetime.now()
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    start = midnight + dt.timedelta(hours=1)
    if now - midnight < dt.timedelta(hours=3):
        start -= dt.timedelta(days=1)
    return start.timestamp()


NOON = _a_recent_morning()


class Clock:
    def __init__(self, t: float = NOON):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def tick(self, seconds: float = 5.0) -> float:
        self.t += seconds
        return self.t


# ------------------------------------------------------------------ a synthetic life
def _speaker(seed: int):
    rng = np.random.default_rng(seed)
    return rng, voices.random_speaker(rng)


def _print_of(seed: int):
    """A stand-in speaker model: each person's utterances land near their own point."""
    centre = np.random.default_rng(seed).normal(size=16).astype(np.float32)

    def embed(piece, rate):
        noise = np.random.default_rng(int(abs(float(piece[:50].sum())) * 1e6) % 2**31).normal(size=16)
        return "speaker:standin", (centre + 0.05 * noise).astype(np.float32)
    return embed


def build_life(tmp: Path, clock: Clock) -> gov.Stores:
    research, checkpoints = tmp / "research", tmp / "checkpoints"
    household, journal = tmp / "world" / ".people", tmp / "corpora" / "learned" / "journal.txt"
    checkpoints.mkdir(parents=True)
    registry = parts.Registry.at(research)
    registry.add("Owner", "owner")
    registry.add(NAME, "researcher", consent_date="2027-01-04", text_version="2")
    registry.add(OTHER, "researcher", consent_date="2027-01-04", text_version="2")
    registry.save()

    # The people memory: both researchers enrolled (voice views and a voice print).
    people = PeopleMemory(checkpoints / "memory" / "people")
    for name, seed in ((NAME, 1), (OTHER, 2)):
        rng, speaker = _speaker(seed)
        sample = np.concatenate([voices.utterance(speaker, rng) for _ in range(4)])
        people.enrol(name, [(sample, 16_000)], avatar=name, embed=_print_of(seed),
                     appearance_vector=np.array([0.2 * seed, 0.3, 0.4, 0.8, 0.0], np.float32))
    people.save()

    # The lifelog, with sealed blocks (8 rows each) and moment vectors.
    life = LifeMemory(checkpoints / "memory", clock=clock, block=8, lists=4)
    life.place = "kitchen"
    first = life.heard(NAME, f"Hello, {PHRASE}. I'm {NAME}.")
    clock.tick()
    life.said(f"Hello {NAME}, I am sorry about the umbrella")
    clock.tick()
    life.heard(OTHER, f"I think {OTHER_PHRASE}.")
    clock.tick()
    life.heard(OTHER, f"{NAME} told me about Oslo yesterday")
    for i in range(14):
        clock.tick()
        life.write({"k": "scene", "thing": "cup", "tid": f"cup{i}", "where": f"on the table {i}",
                    "text": f"the cup was on the table {i}"})
    pid = first.person.pid
    life.write({"k": "scene", "who": pid, "name": NAME, "text": f"{NAME} was here"})
    life.write({"k": "scene", "thing": "ball", "where": f"held by {NAME}",
                "text": f"the ball was held by {NAME}"})
    assert life.log.sealed >= 2
    # The diary: the day's grounded claims quote her.
    entry = write_diary(life, checkpoints / "brain.pt", day=dt.datetime.fromtimestamp(NOON).date())
    assert NAME in entry["text"]
    store = life._episode_store(16)                   # every moment's hippocampal summary
    for row in range(len(life.log)):
        store.add(row, np.full(16, row + 1.0, np.float32))
    life.close()

    # The research record: a session with both of them.
    with rec.ResearchRecord(research, clock=clock, provenance_of={"commit": "test"}) as record:
        sid = record.begin("Umbrella visit", protocol="talk-1",
                           participants=[{"name": NAME, "role": "researcher"},
                                         {"name": OTHER, "role": "researcher"}],
                           notes=f"{NAME} leads, {OTHER} observes")
        clock.tick()
        record.event("heard", {"text": f"Hello, {PHRASE}.", "speaker": NAME, "distance": 1.1}, who=NAME)
        record.event("said", {"text": f"Hello {NAME}, I am sorry about the umbrella", "to": NAME,
                              "kind": "reply"}, who="entity")
        record.mark("umbrella story told", note="it looked at her", who=NAME)
        record.event("action", {"verb": "give", "target": NAME, "guided": False}, who="entity")
        record.event("heard", {"text": OTHER_PHRASE, "speaker": OTHER, "distance": 2.0}, who=OTHER)
        record.note(f"{NAME} seemed tired", who=OTHER)
        for i in range(5):
            record.event("state", {"valence": 0.1 * i, "interoception": {"pain": 0.0}}, who="entity")
        clock.tick()
        record.end(sid, reason=f"{NAME} had to leave")

    # The Mind's transcript, the episodic and entity stores.
    state = MindState()
    state.remember_turn(NAME, f"Hello, {PHRASE}.", NOON)
    state.remember_turn("being", f"Hello {NAME}!", NOON + 1)
    state.remember_turn(OTHER, OTHER_PHRASE, NOON + 2)
    state.save(checkpoints / "world.state")
    episodic = EpisodicStore(8, capacity=16)
    episodic.write(torch.ones(8), text=f"{NAME}: Hello, {PHRASE}.", source="live")
    episodic.write(torch.ones(8) * 2, text=f"{OTHER}: {OTHER_PHRASE}", source="live")
    episodic.write(torch.ones(8) * 3, text="Q: what is rain?\nA: water", source="told",
                   metadata={"from": "voice"})
    episodic.save(checkpoints / "world.episodes")
    entities = EntityStore(8, capacity=8)
    entities.name_current(torch.tensor([1.0, 0, 0, 0, 0, 0, 0, 0]), NAME)
    entities.name_current(torch.tensor([0, 1.0, 0, 0, 0, 0, 0, 0]), OTHER)
    entities.save(checkpoints / "world.entities")

    # The household's memories, the journal, and other files.
    household.mkdir(parents=True)
    (household / "Marit.json").write_text(json.dumps({
        "name": "Marit", "sightings": {}, "people": {NAME: {"room": "kitchen"}, OTHER: {"room": "hall"}},
        "talk": [f"[day 1 10:00] {NAME}: Hello, {PHRASE}.", f"[day 1 10:01] You: Hello {NAME}!",
                 f"[day 1 10:02] {OTHER}: {OTHER_PHRASE}"],
        "events": [], "notes": [f"{NAME} likes tea"]}, indent=1))
    old = time.time() - 3600
    os.utime(household / "Marit.json", (old, old))
    journal.parent.mkdir(parents=True)
    learned = f"Who is {NAME}?\nA visitor.\n\n"                  # consolidated already
    journal.write_text(learned + "What is rain?\nWater.\n\n")
    (journal.parent / "journal.txt.consolidated").write_text(json.dumps({"offset": len(learned)}))
    (checkpoints / "brain.pt.instruments.jsonl").write_text(
        json.dumps({"question": f"who is {NAME}?", "answer": "a visitor"}) + "\n"
        + json.dumps({"question": "what is rain?", "answer": "water"}) + "\n")
    (checkpoints / "brain.pt.identity.json").write_text(json.dumps(
        {"name": "Kit", "history": [{"name": "Kit", "given_by": NAME}]}, indent=1))
    torch.save({"instrument_log": [{"q": f"what did {NAME} mean by {PHRASE}?"}],
                "policy": {"w": torch.zeros(2)}}, checkpoints / "brain.pt.mind.pt")
    (research / "exports").mkdir()
    (research / "exports" / "umbrella.csv").write_text(
        f"t,who,text\n1,R01,\"Hello, {PHRASE}.\"\n2,R02,{OTHER_PHRASE}\n")
    return gov.Stores(record=research, checkpoint=checkpoints / "brain.pt", household=household,
                      journal=journal)


def _files(stores: gov.Stores):
    out = []
    for root in stores.scanned():
        out += [root] if root.is_file() else [p for p in root.rglob("*") if p.is_file()]
    return sorted(out)


def _fingerprints(stores: gov.Stores):
    return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in _files(stores)}


def _holding(stores: gov.Stores, *needles: str):
    """Files whose bytes hold any needle, case-insensitively (a scan of its own)."""
    found = []
    for path in _files(stores):
        data = path.read_bytes().lower()
        if any(n.lower().encode() in data for n in needles):
            found.append(path)
    return found


@pytest.fixture
def life(tmp_path):
    clock = Clock()
    return build_life(tmp_path, clock), clock


# ------------------------------------------------------------------ forgetting
def test_a_withdrawn_person_is_forgotten_everywhere_and_everything_still_verifies(life, capsys):
    stores, clock = life
    assert len(_holding(stores, NAME)) >= 12 and _holding(stores, PHRASE)

    before = _fingerprints(stores)
    dry = gov.forget_person(NAME, stores, dry_run=True, log=lambda line: None)
    assert _fingerprints(stores) == before, "a dry run changes nothing"
    assert dry.pseudonym == "R01" and dry.stores["record"]["rows_erased"] == 2

    report = gov.forget_person(NAME, stores, today="2027-01-06", log=lambda line: None)
    print(report.describe())
    assert report.complete, report.describe()
    assert NAME not in report.describe() and NAME not in json.dumps(report.as_dict())

    # Not a byte of her name or her words is left anywhere.
    assert _holding(stores, NAME, PHRASE, "blue umbrella was stolen") == []

    # The chain, every redacted copy and the lifelog's indexes verify.
    assert rec.verify(stores.record).ok
    assert gov.verify_redactions(stores.record).ok
    assert all(v.startswith("ok") for v in report.checks.values()), report.checks

    # Per store, what was removed (as numbers; dry run and real run agree).
    numbers = report.stores
    assert numbers["record"]["rows_erased"] == 2                 # her words, her marker
    assert numbers["record"]["fields_erased"] == 7              # "hello Zephyrine", the target, ...
    assert numbers["record"]["sessions"] == 1
    assert numbers["lifelog"]["rows_forgotten"] == 2 and numbers["lifelog"]["rows_redacted"] >= 4
    assert numbers["lifelog"]["indexes_rebuilt"] == 1
    assert numbers["moment_vectors"]["removed"] == numbers["lifelog"]["rows_forgotten"] + \
        numbers["lifelog"]["rows_redacted"]
    assert numbers["people_memory"]["people"] == 1 and numbers["people_memory"]["voice_views"] >= 3
    assert numbers["people_memory"]["voice_prints"] == 1 and numbers["people_memory"]["look_views"] == 1
    assert numbers["diary"]["entries_redacted"] == 1
    assert numbers["transcripts"] == {"turns_removed": 1, "turns_redacted": 1, "files": 1}
    assert numbers["episodic"]["episodes_removed"] == 1
    assert numbers["entities"]["named_views_forgotten"] == 1
    assert numbers["household_memories"]["lines_removed"] == 1
    assert numbers["household_memories"]["people_entries"] == 1
    assert numbers["journal"]["passages_redacted"] == 1
    assert numbers["other_files"]["files_redacted"] == 4 and numbers["other_files"]["files_left"] == 0
    assert numbers["registry"] == {"withdrawn": 1}
    for store, counts in dry.stores.items():                   # the dry run counted the same
        assert {k: v for k, v in numbers[store].items() if k != "indexes_rebuilt"} == counts, store

    # Everyone else is untouched: their words, voice, record and index entries.
    record_rows = list(rec.rows(stores.record))
    heard = [r for r in record_rows if r["kind"] == "heard"]
    assert [r["data"]["text"] for r in heard] == [rec.FORGOTTEN, OTHER_PHRASE]
    said = next(r for r in record_rows if r["kind"] == "said")
    assert said["data"]["text"] == rec.FORGOTTEN
    assert said["redacted"]["text"] == "Hello [forgotten], I am sorry about the umbrella"
    begin = next(r for r in record_rows if r["kind"] == "session.begin")
    assert begin["redacted"]["participants"] == [
        {"name": rec.FORGOTTEN, "role": "researcher", "pseudonym": "R01"},
        {"name": OTHER, "role": "researcher"}]
    forget = [r for r in record_rows if r["kind"] == "forget"]
    assert len(forget) == 1 and forget[0]["data"]["pseudonym"] == "R01"
    assert forget[0]["data"]["rows"] == 2 and forget[0]["data"]["stores"]["lifelog"]["rows_forgotten"] == 2
    session = rec.list_sessions(stores.record)[0]
    assert session["participants"][0] == {"name": rec.FORGOTTEN, "role": "researcher", "pseudonym": "R01"}
    assert session["forgotten"] == ["R01"] and OTHER in session["notes"]

    log = LifeLog(stores.memory / "lifelog", writable=False)
    try:
        assert len(log.postings("zephyrine")) == 0 and len(log.postings("umbrella")) == 1   # its own words
        assert len(log.postings("tomatoes")) == 2               # his words, and the diary quoting him
        found = log.keyword(["tomatoes", "sunlight"], k=1)
        assert OTHER_PHRASE in log.row(found[0][0])["text"]
        assert all(PHRASE not in str(log.row(r)) for r, _ in log.nearest(log.embedder(PHRASE), k=10))
        for i in range(len(log)):                                # the rebuilt indexes agree
            assert all(i in log.postings(term) for term in row_terms(log.row(i)))
        for text in (OTHER_PHRASE, "the cup on the table", PHRASE):
            query = log.embedder(text)
            assert [r for r, _ in log.nearest(query, 5, exact_below=0)] == \
                [r for r, _ in log.brute_nearest(query, 5)]
    finally:
        log.close()
    people = PeopleMemory.load(stores.memory / "people")
    assert people.by_name(NAME) is None and len(people) == 1
    bertil = people.by_name(OTHER)
    assert len(people.banks[bertil.pid]["voice"]) >= 3 and people.prints.has("speaker:standin", bertil.pid)
    state = MindState.load(stores.folder / "world.state")
    assert [(t.speaker, t.text) for t in state.transcript] == [("being", "Hello [forgotten]!"),
                                                             (OTHER, OTHER_PHRASE)]
    assert [e.text for e in EpisodicStore.load(stores.folder / "world.episodes").recent()] == [
        f"{OTHER}: {OTHER_PHRASE}", "Q: what is rain?\nA: water"]
    entities = EntityStore.load(stores.folder / "world.entities")
    assert [e.name for e in entities.entities] == ["", OTHER] and int(entities.filled[0]) == 0
    marker = json.loads((stores.journal.parent / "journal.txt.consolidated").read_text())
    assert stores.journal.read_text()[:marker["offset"]] == "Who is [forgotten]?\nA visitor.\n\n"

    # The registry: her name is gone, her pseudonym is kept and never given again.
    registry = parts.Registry.at(stores.record)
    assert list(registry.people) == ["Owner", OTHER, "[forgotten] R01"]
    assert registry.people["[forgotten] R01"]["withdrawn"] == "2027-01-06"
    assert registry.add("Ylva", "researcher", text_version="2")["pseudonym"] == "R03"
    with pytest.raises(gov.AlreadyWithdrawn):
        gov.forget_person("R01", stores, log=lambda line: None)


def test_nothing_is_changed_while_a_life_holds_the_stores(life):
    stores, clock = life
    before = _fingerprints(stores)
    with rec.ResearchRecord(stores.record, clock=clock, provenance_of={}) as record:
        with pytest.raises(gov.LifeIsRunning, match="research record"):
            gov.forget_person(NAME, stores, log=lambda line: None)
        record.event("note", {"text": "still living"})
    def outside_the_life_s_own_rows(prints):        # the life wrote its note; nothing else moved
        return {p: h for p, h in prints.items() if "days" not in p.parts and p.name != "head.json"}
    assert outside_the_life_s_own_rows(_fingerprints(stores)) == outside_the_life_s_own_rows(before)
    log = LifeLog(stores.memory / "lifelog")                    # talk.py's lock
    try:
        with pytest.raises(gov.LifeIsRunning, match="lifelog"):
            gov.forget_person(NAME, stores, log=lambda line: None)
    finally:
        log.close()
    os.utime(stores.household / "Marit.json")                     # the household just saved
    with pytest.raises(gov.LifeIsRunning, match="people of the house"):
        gov.forget_person(NAME, stores, log=lambda line: None)
    assert NAME in parts.Registry.at(stores.record).people


def test_the_command_line_withdraws_with_a_dry_run_first(life, capsys):
    stores, _ = life
    old = time.time() - 3600
    os.utime(stores.household / "Marit.json", (old, old))
    base = ["--root", str(stores.record), "withdraw", "R01", "--checkpoint", str(stores.checkpoint),
            "--household-memory", str(stores.household), "--journal", str(stores.journal)]
    assert parts.main(base + ["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "nothing was changed" in out and "R01" in out and NAME not in out
    assert parts.main(["--root", str(stores.record), "show", "R01", "--holdings", "--checkpoint",
                       str(stores.checkpoint), "--household-memory", str(stores.household),
                       "--journal", str(stores.journal)]) == 0
    shown = capsys.readouterr().out
    assert "What is kept about R01" in shown and "voice prints 1" in shown
    assert parts.main(base + ["--yes", "--report", str(stores.record.parent / "report.json")]) == 0
    out = capsys.readouterr().out
    assert "was forgotten" in out and "cannot reach" in out and NAME not in out
    assert json.loads((stores.record.parent / "report.json").read_text())["pseudonym"] == "R01"
    assert parts.main(base + ["--yes"]) == 3                        # already withdrawn
    assert "was forgotten then" in capsys.readouterr().out
    assert parts._stores(parts.argparse.Namespace(root=stores.record, checkpoint="",
                                                  household_memory="", journal="", sweep=[])).scanned() == \
        [stores.record], "'' means none, not the current folder"


# ------------------------------------------------------------------ the record's part
def test_fields_that_may_name_someone_are_sealed_in_new_rows_and_old_rows_still_verify(tmp_path, monkeypatch):
    clock = Clock()
    monkeypatch.setattr(rec, "MAY_NAME", ())                     # a record written before
    with rec.ResearchRecord(tmp_path, clock=clock, provenance_of={}) as record:
        old = record.event("night", {"phase": "diary", "summary": "Anna visited"})
    monkeypatch.undo()
    assert "summary" not in old.get("salt", {})
    with rec.ResearchRecord(tmp_path, clock=clock, provenance_of={}) as record:
        new = record.event("night", {"phase": "diary", "summary": "Anna visited"})
        action = record.event("action", {"verb": "give", "target": "Anna"}, who="entity")
    assert "summary" in new["salt"] and "target" in action["salt"]          # target: PERSONAL
    assert rec.verify(tmp_path).ok, "older rows keep verifying"

    path = rec.day_files(tmp_path)[0]
    lines = path.read_text().splitlines()
    row = json.loads(lines[-2])
    rec.erase(row, ["summary"])
    assert row["data"]["summary"] == rec.FORGOTTEN and rec.row_hash(row) == row["hash"]
    tampered = json.loads(lines[-2])
    del tampered["salt"]["summary"]                             # unsealing it is found
    assert rec.row_hash(tampered) != tampered["hash"]


def test_rewriting_rows_keeps_the_chain_and_refuses_what_would_break_it(tmp_path):
    clock = Clock()
    with rec.ResearchRecord(tmp_path, clock=clock, provenance_of={}) as record:
        record.event("heard", {"text": "secret words", "speaker": "Anna"}, who="Anna")
        clock.tick(86_400)
        record.event("heard", {"text": "more secret words", "speaker": "Anna"}, who="Anna")
        assert record.rewrite_rows(lambda row: row["who"] == "Anna" and bool(rec.erase(row))) == 2
        record.event("note", {"text": "after"})                  # the open day file was reopened

        def forge(row):
            if row["kind"] == "note":
                row["data"]["text"] = "something else"
                return True
            return False
        with pytest.raises(ValueError, match="break the chain"):
            record.rewrite_rows(forge)
    assert rec.verify(tmp_path).ok
    assert [r["data"]["text"] for r in rec.rows(tmp_path, kinds=["heard"])] == [rec.FORGOTTEN] * 2
    assert not list(tmp_path.glob("days/*.rewrite"))
    assert b"secret" not in b"".join(p.read_bytes() for p in rec.day_files(tmp_path))


def test_what_cannot_be_removed_is_reported_without_their_name(life):
    stores, _ = life
    (stores.record / "exports" / f"{NAME}-notes.bin").write_bytes(b"\x00\x01")   # named after her
    (stores.folder / "opaque.bin").write_bytes(b"\x00" + PHRASE.encode() + b"\x00")    # not text, not torch
    report = gov.forget_person(NAME, stores, log=lambda line: None)
    assert not report.complete and report.stores["other_files"]["files_left"] == 1
    assert sorted(item.rsplit(" (", 1)[1] for item in report.residue) == [
        "their name, in the file's name)", "their words)"]
    assert NAME not in report.describe() and "[forgotten]-notes.bin" in report.describe()


def test_someone_never_registered_is_forgotten_under_a_new_pseudonym(life):
    stores, clock = life
    with rec.ResearchRecord(stores.record, clock=clock, provenance_of={}) as record:
        clock.tick()
        record.event("heard", {"text": "I just walked in from the street outside", "speaker": "Quintus"},
                     who="Quintus")
    workspace = stores.record.parent / "workspace"
    workspace.mkdir()
    (workspace / "visits.txt").write_text("Quintus came by\n")
    (workspace / "greeter.py").write_text('GREETING = "hello Quintus"\n')      # a tool it wrote
    stores.sweep = (workspace,)
    report = gov.forget_person("Quintus", stores, log=lambda line: None)
    assert report.pseudonym == "G01" and report.role == "guest"
    assert (workspace / "visits.txt").read_text() == "[forgotten] came by\n"
    assert not report.complete and report.residue == [f"{workspace / 'greeter.py'} (their name)"], \
        "code is not rewritten: it is reported, for the owner to edit"
    assert report.stores["record"]["rows_erased"] == 1
    registry = parts.Registry.at(stores.record)
    assert registry.people["[forgotten] G01"]["consent"] is None and NAME in registry.people
    assert registry.add("Gus", "guest", text_version="2")["pseudonym"] == "G02"


def test_what_counts_as_their_name_and_their_words():
    said = ["Hello, my grandmother's blue umbrella was stolen in Oslo.", "yes", "Oslo umbrella theft!"]
    r = gov.Redactor(["Zephyrine", "Zeph"], said)
    assert r.text("Zeph said my GRANDMOTHER'S blue  umbrella, was stolen.") == \
        "[forgotten] said [forgotten]."                         # a clause, any case or spacing
    assert r.text('She told me "blue umbrella was stolen" once') == 'She told me "[forgotten]" once'
    assert r.text("Is this the Oslo umbrella theft?") == "Is this the [forgotten]?"
    assert r.text("yes, I think so") == "yes, I think so", "too short to be theirs anywhere else"
    assert r.text("zephyrines and Zephyrine's") == "zephyrines and [forgotten]'s"
    assert r.deep({"Zephyrine": ["hi Zeph"]}) == {"[forgotten]": ["hi [forgotten]"]}
    assert r.found_in(b'{"q": "Zo\\u00eb and zephyrine"}') == "name"
    assert r.found_in(b"my grandmother's blue umbrella was stolen") == "words"
    assert r.found_in(b"nothing of hers") is None
    common = gov.Redactor(["Will"])                             # a name that is also a word
    assert common.text("I will ask Will.") == "I will ask [forgotten]."


def test_a_changed_redacted_copy_is_found(life):
    stores, _ = life
    gov.forget_person(NAME, stores, log=lambda line: None)
    path = next(p for p in rec.day_files(stores.record) if '"redacted"' in p.read_text())
    lines = path.read_text().splitlines()
    i = next(i for i, line in enumerate(lines) if '"redacted"' in line)
    row = json.loads(lines[i])
    key = next(iter(row["redacted"]))
    row["redacted"][key] = "words nobody said"
    lines[i] = json.dumps(row)
    path.write_text("\n".join(lines) + "\n")
    assert rec.verify(stores.record).ok                         # outside the hash...
    assert not gov.verify_redactions(stores.record).ok          # ...but committed to


# ------------------------------------------------------------------ the stores' own methods
def test_lifelog_rebuild_after_sealing_and_an_interrupted_redaction(tmp_path):
    log = LifeLog(tmp_path / "log", block=8, lists=4)
    for i in range(21):
        log.append({"t": float(i), "k": "heard", "who": "p1" if i % 3 == 0 else "p2",
                    "text": f"word{i} alpha" + (" secret" if i % 3 == 0 else "")})
    log.rebuild()                         # this failed once a block was sealed
    assert [int(log.postings(f"word{i}")[0]) for i in range(21)] == list(range(21))

    def crash(changed):
        raise KeyboardInterrupt
    log._finish_redaction = crash
    with pytest.raises(KeyboardInterrupt):
        log.redact(lambda row: {**row, "text": "[forgotten]"} if row["who"] == "p1" else None)
    log._lock.close()                     # the process died here, holding nothing
    again = LifeLog(tmp_path / "log")     # ...and the next open finishes the job
    try:
        assert not (tmp_path / "log" / "redact.ready").exists()
        assert len(again.postings("secret")) == 0 and len(again) == 21
        assert again.row(3)["text"] == "[forgotten]" and again.row(4)["text"] == "word4 alpha"
        assert int(again.postings("word20")[0]) == 20
    finally:
        again.close()


def test_the_memory_stores_forget_one_and_keep_the_rest(tmp_path):
    episodic = EpisodicStore(4, capacity=8)
    for i, text in enumerate(["Anna: hi", "Ben: hello", "Anna: bye", "rain"]):
        episodic.write(torch.full((4,), float(i + 1)), text=text, timestamp=float(i))
    assert episodic.forget(lambda e: e.text.startswith("Anna")) == 2
    assert [e.text for e in episodic.recent()] == ["Ben: hello", "rain"]
    assert episodic.search(torch.full((4,), 2.0), top_k=5)[0].text in ("Ben: hello", "rain")
    assert len(episodic) == 2

    entities = EntityStore(4, capacity=4)
    entities.name_current(torch.tensor([1.0, 0, 0, 0]), "Anna")
    entities.name_current(torch.tensor([0, 1.0, 0, 0]), "Ben")
    assert entities.forget(["anna"]) == 1
    assert entities.by_name("Anna") is None and entities.match(torch.tensor([1.0, 0, 0, 0]))[0].name == "Ben"

    vectors = EpisodeVectors(tmp_path, 4)
    for row in range(5):
        vectors.add(row, np.full(4, row + 1.0, np.float32))
    assert vectors.forget([1, 3, 99]) == 2
    again = EpisodeVectors(tmp_path, 4)
    assert again.get(1) is None and again.get(3) is None and float(again.get(4)[0]) == 5.0

    people = PeopleMemory()
    rng, speaker = _speaker(5)
    anna = people.enrol("Anna", [(voices.utterance(speaker, rng), 16_000)], embed=_print_of(5))
    ben = people.enrol("Ben", embed=_print_of(6))
    people.remember_vector(anna.pid, np.ones(4, np.float32))
    assert people.forget(anna.pid).name == "Anna"
    assert people.by_name("Anna") is None and anna.pid not in people.banks
    assert anna.pid not in people.vectors and not people.prints.has("speaker:standin", anna.pid)
    assert people.by_name("Ben") is ben and people._new(0.0).pid != anna.pid   # ids never reused


# ------------------------------------------------------------------ participants
def test_pseudonyms_by_role_never_reused_and_consent_required(tmp_path):
    registry = parts.Registry.at(tmp_path)
    assert registry.add("Alex", "owner")["pseudonym"] == "O01"
    assert registry.add("Anna", "researcher", text_version="2")["pseudonym"] == "R01"
    assert registry.add("Ben", "researcher", text_version="2", recorded=["words"])["pseudonym"] == "R02"
    assert registry.add("Gus", "guest", text_version="2")["pseudonym"] == "G01"
    assert registry.add("Marit", "household")["pseudonym"] == "H01"
    with pytest.raises(parts.RegistryError, match="consent"):
        registry.add("Cleo", "researcher")
    with pytest.raises(parts.RegistryError, match="already"):
        registry.add("anna", "guest", text_version="2")
    with pytest.raises(parts.RegistryError, match="cannot record"):
        registry.add("Dora", "guest", text_version="2", recorded=["thoughts"])
    registry.save()
    assert oct(os.stat(tmp_path / "participants.json").st_mode & 0o777) == "0o600"
    again = parts.Registry.at(tmp_path)
    entry = again.people["Anna"]
    assert entry["consent"]["text_version"] == parts.CONSENT_VERSION and entry["consent"]["recorded"] == list(parts.RECORDED)
    assert entry["withdrawn"] is None and again.people["Marit"]["consent"] is None
    assert again.find("r01")[0] == "Anna" and again.pseudonym("BEN") == "R02"
    assert again.allows("Anna", "voice")[0] and not again.allows("Ben", "voice")[0]
    again.withdraw("Ben", "2027-02-01")
    again.save()
    third = parts.Registry.at(tmp_path)
    del third.people["[forgotten] R02"]                            # even if the entry is lost
    assert third.add("Cleo", "researcher", text_version="2")["pseudonym"] == "R03"


def test_the_command_line_registers_and_enrols_a_researcher(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("BRAIN_DEVICES", str(tmp_path / "devices.json"))
    rng, speaker = _speaker(3)
    path = tmp_path / "anna.wav"
    audio = np.concatenate([voices.utterance(speaker, rng) for _ in range(5)])
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16_000)
        handle.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    state = tmp_path / "checkpoints" / "world.state"
    root = str(tmp_path / "research")
    enrol = ["--", "--voice", str(path), "--state", str(state), "--voice-model", "stand-in",
             "--encode-on-coordinator"]
    assert parts.main(["--root", root, "add", "Anna", "--role", "researcher", "--consent-version", "2"]
                      + enrol) == 0
    out = capsys.readouterr().out
    assert "Anna is R01" in out and "Enrolled Anna (researcher)" in out
    people = PeopleMemory.load(state.parent / "memory" / "people")
    anna = people.by_name("Anna")
    assert anna is not None and not anna.owner and anna.relation_to_me == ""
    assert len(people.banks[anna.pid]["voice"]) >= 3
    assert any(anna.pid in table for table in people.prints.prints.values()), "a voice print"
    assert parts.Registry.at(root).people["Anna"]["enrolled"]["with"] == ["voice"]

    # No voice consent, no voice enrolment; nobody unregistered either.
    assert parts.main(["--root", root, "add", "Ben", "--role", "guest", "--consent-version", "2",
                       "--recorded", "words,movement"] + enrol) == 2
    assert "did not agree" in capsys.readouterr().out
    assert PeopleMemory.load(state.parent / "memory" / "people").by_name("Ben") is None
    enrol_main = _enrol_script()
    assert enrol_main(["--name", "Cleo", "--role", "guest", "--registry",
                       str(Path(root) / "participants.json"), "--voice", str(path),
                       "--state", str(state)]) == 2
    assert parts.main(["--root", root, "list"]) == 0
    listed = capsys.readouterr().out
    assert "R01" in listed and "G01" in listed and "Anna" in listed
    assert parts.main(["--root", root, "show", "R01"]) == 0
    assert '"pseudonym": "R01"' in capsys.readouterr().out
    assert parts.main(["--root", root, "add", "Dora", "--role", "researcher"]) == 2


def test_enrolment_between_accounts_reads_one_entry_on_standard_input(tmp_path, capsys, monkeypatch):
    """The life's account enrols (its people memory) without reading the record's folder:
    the owner pipes the one entry (``show NAME --as-registry``)."""
    import io
    import sys

    monkeypatch.setenv("BRAIN_DEVICES", str(tmp_path / "devices.json"))
    root = str(tmp_path / "research")
    common = ["--root", root, "--visitors-file", str(tmp_path / "visitors.json")]
    assert parts.main(common + ["add", "Anna", "--role", "researcher", "--consent-version", "2"]) == 0
    assert parts.main(common + ["add", "Ben", "--role", "guest", "--consent-version", "2",
                                "--recorded", "words"]) == 0
    capsys.readouterr()
    assert parts.main(common + ["show", "Anna", "--as-registry"]) == 0
    entry = capsys.readouterr().out
    assert list(json.loads(entry)["people"]) == ["Anna"] and "join" not in entry and "Ben" not in entry
    rng, speaker = _speaker(3)
    path = tmp_path / "anna.wav"
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16_000)
        audio = np.concatenate([voices.utterance(speaker, rng) for _ in range(5)])
        handle.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
    state = tmp_path / "life" / "checkpoints" / "world.state"
    enrol = _enrol_script()
    monkeypatch.setattr(sys, "stdin", io.StringIO(entry))
    assert enrol(["--name", "Anna", "--role", "researcher", "--registry", "-", "--voice", str(path),
                  "--state", str(state), "--voice-model", "stand-in", "--encode-on-coordinator"]) == 0
    assert PeopleMemory.load(state.parent / "memory" / "people").by_name("Anna") is not None
    capsys.readouterr()
    assert parts.main(common + ["show", "Ben", "--as-registry"]) == 0
    monkeypatch.setattr(sys, "stdin", io.StringIO(capsys.readouterr().out))
    assert enrol(["--name", "Ben", "--role", "guest", "--registry", "-", "--voice", str(path),
                  "--state", str(state), "--voice-model", "stand-in"]) == 2       # no voice consent


def _enrol_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("enrol_owner", ROOT / "scripts" / "enrol_owner.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


def test_the_consent_text_is_the_version_the_code_records():
    text = (ROOT / "docs" / "research" / "consent.md").read_text()
    assert f"Version {parts.CONSENT_VERSION}" in text
    for words in ("voice print", "face", "withdraw", "cannot", "owner"):
        assert words in text.lower()


def test_forgetting_reaches_no_network(life, monkeypatch):
    import socket

    def refuse(*args, **kwargs):
        raise AssertionError("forgetting tried to open a connection")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    stores, _ = life
    assert gov.forget_person(NAME, stores, log=lambda line: None).complete


# ------------------------------------------------------------------ two accounts
ME = os.getuid()


class LifeHere(gov.LifeRunner):
    """The life pass's own command line (``python -m brain.research.governance life``), run
    in this process: here the life's account and the owner's are the same one. ``after``
    is called with each step once it answered (to stop the writer between passes);
    ``guard`` is lifted while the life pass runs (only it may unpickle the life's files)."""

    def __init__(self, stores, after=None, guard=None, **options):
        import pwd

        def text(path):
            return str(path) if path is not None else ""
        paths = gov.LifePaths(checkpoint=text(stores.checkpoint), household=text(stores.household),
                              journal=text(stores.journal), experiments=text(stores.experiments),
                              sweep=[str(p) for p in stores.sweep])
        super().__init__(paths, account=pwd.getpwuid(ME).pw_name, **options)
        self.after, self.guard, self.steps = after, guard, []

    def execute(self, command, payload):
        import contextlib
        import io
        import sys

        assert command[:4] == [self.python, "-m", "brain.research.governance", "life"], command
        out = io.StringIO()
        saved = sys.stdin
        sys.stdin = io.StringIO(payload)
        try:
            with (self.guard.lifted() if self.guard else contextlib.nullcontext()), \
                    contextlib.redirect_stdout(out):
                code = gov.main(command[3:])
        finally:
            sys.stdin = saved
        self.steps.append(command[4])
        if self.after:
            self.after(command[4])
        return code, out.getvalue()


def _writer_at(stores, tmp_path, name="w.sock", **options):
    from brain.research.recorder import Recorder

    path = tmp_path / name
    if len(os.fsencode(str(path))) > 100:
        pytest.skip("the temporary folder's path is too long for a Unix socket")
    options.setdefault("log", lambda text: None)
    options.setdefault("credentials", lambda conn: (4242, ME, 4242))      # the owner's account
    return Recorder(stores.record, path, [ME + 1], [ME], **options).start(), path


def _split(stores, socket, runner, who=NAME, **options):
    options.setdefault("log", lambda line: None)
    options.setdefault("today", "2027-01-06")
    return gov.withdraw_split(who, socket, runner, **options)


def _forgotten_everywhere(stores):
    assert _holding(stores, NAME, PHRASE, "blue umbrella was stolen") == []
    assert rec.verify(stores.record).ok and gov.verify_redactions(stores.record).ok
    registry = parts.Registry.at(stores.record)
    assert "[forgotten] R01" in registry.people and NAME not in registry.people


def test_between_two_accounts_the_writer_forgets_the_record_and_the_life_its_stores(life, tmp_path):
    stores, _ = life
    before = _fingerprints(stores)
    writer, socket = _writer_at(stores, tmp_path)
    try:
        runner = LifeHere(stores)
        dry = _split(stores, socket, runner, dry_run=True)
        assert runner.steps == ["gather", "count"] and dry.dry_run and dry.pseudonym == "R01"
        moved = {p for p, h in _fingerprints(stores).items() if before.get(p) != h}
        assert all("days" in p.parts or p.name == "head.json" for p in moved), moved   # the writer's own rows
        report = _split(stores, socket, runner)
    finally:
        writer.stop()
    print(report.describe())
    assert report.complete, report.describe()
    assert report.passes == {"life": "done", "record": "done"} and report.record_root == str(stores.record.resolve())
    assert NAME not in report.describe() and NAME not in json.dumps(report.as_dict())
    _forgotten_everywhere(stores)
    # The same numbers as in one process, and the dry run counted them.
    numbers = report.stores
    assert numbers["record"]["rows_erased"] == 2 and numbers["record"]["fields_erased"] == 7
    assert numbers["lifelog"]["rows_forgotten"] == 2 and numbers["people_memory"]["voice_prints"] == 1
    assert numbers["other_files"] == {"files_redacted": 4, "files_left": 0}
    assert numbers["registry"] == {"withdrawn": 1}
    for store, counts in dry.stores.items():
        assert {k: v for k, v in numbers[store].items() if k != "indexes_rebuilt"} == counts, store
    # The forget row, written by the writer, carries the life pass's counts.
    found = list(rec.rows(stores.record))
    (forget,) = [r for r in found if r["kind"] == "forget"]
    assert forget["data"]["stores"]["lifelog"]["rows_forgotten"] == 2
    assert forget["data"]["passes"] == {"life": "done", "record": "done"}
    opened = [r for r in found if r["kind"] == "record.open" and r["data"].get("via") == "recorder"]
    assert opened and opened[-1]["data"]["role"] == "admin" and opened[-1]["seq"] < forget["seq"]
    # The life pass's receipt, beside the checkpoint: counts, never a name.
    receipt = gov.read_receipt(stores, "R01")
    assert receipt["runs"] == 1 and receipt["status"] == "done" and receipt["stores"]["lifelog"]["rows_forgotten"] == 2
    writer, socket = _writer_at(stores, tmp_path, "w2.sock")
    try:
        with pytest.raises(gov.AlreadyWithdrawn, match="R01 withdrew on 2027-01-06"):
            _split(stores, socket, runner, who="R01")
    finally:
        writer.stop()


def test_a_stop_between_the_passes_is_said_plainly_and_a_second_run_finishes(life, tmp_path):
    stores, _ = life
    writer, socket = _writer_at(stores, tmp_path)
    stopped = []

    def stop_the_writer(step):                       # it dies once the life's stores are done
        if step == "forget" and not stopped:
            stopped.append(step)
            writer.stop()
    first = _split(stores, socket, LifeHere(stores, after=stop_the_writer))
    text = first.describe()
    assert not first.finished and not first.complete
    assert first.passes == {"life": "done", "record": "not run"} and "did not do it" in first.stopped["record"]
    assert "PARTLY forgotten" in text and "Run withdraw R01 again" in text and NAME not in text
    registry = parts.Registry.at(stores.record)
    assert NAME in registry.people, "the registry, which alone still knows their name, changes last"
    assert not [r for r in rec.rows(stores.record) if r["kind"] == "forget"]
    assert {p for p in _holding(stores, NAME)} <= {p for p in stores.record.rglob("*")}, \
        "the life's stores hold nothing of them; the record still does"

    writer, socket = _writer_at(stores, tmp_path, "w2.sock")
    try:
        second = _split(stores, socket, LifeHere(stores))
    finally:
        writer.stop()
    assert second.complete, second.describe()
    assert second.stores["lifelog"]["rows_forgotten"] == 0 == second.stores["lifelog"]["rows_redacted"]   # found done
    _forgotten_everywhere(stores)
    (forget,) = [r for r in rec.rows(stores.record) if r["kind"] == "forget"]
    assert forget["data"]["stores"]["lifelog"]["rows_forgotten"] == 2, "the life's counts, summed over its runs"
    assert gov.read_receipt(stores, "R01")["runs"] == 2


def test_a_life_pass_that_stops_part_way_changes_nothing_in_the_record(life, tmp_path, monkeypatch):
    stores, _ = life
    writer, socket = _writer_at(stores, tmp_path)
    try:
        def broken(stores_, person, dry_run):
            raise OSError(f"the disk is full while writing about {NAME}")
        monkeypatch.setattr(gov, "LIFE_STORES", [(n, broken if n == "episodic" else part)
                                                 for n, part in gov.LIFE_STORES])
        first = _split(stores, socket, LifeHere(stores))
        assert first.passes == {"life": "stopped part-way", "record": "not run"}
        assert first.stopped["life"].startswith("at episodic: OSError") and NAME not in first.describe()
        assert first.stores["transcripts"]["turns_removed"] == 1                 # done before it stopped
        found = list(rec.rows(stores.record))
        assert not [r for r in found if r["kind"] == "forget"]
        assert any("stopped part-way in the life's stores" in str(r["data"].get("text")) for r in found)
        assert NAME in parts.Registry.at(stores.record).people
        assert gov.read_receipt(stores, "R01")["status"] == "stopped part-way"
        # The writer released its hold: a row naming them is written again (the life is stopped).
        from brain.research.recorder import RemoteRecord

        with RemoteRecord(socket, provenance_of={}) as owner:
            owner.note(f"{NAME} asked how it went")
        monkeypatch.undo()
        second = _split(stores, socket, LifeHere(stores))
    finally:
        writer.stop()
    assert second.complete, second.describe()
    assert second.stores["episodic"]["episodes_removed"] == 1 and second.stores["transcripts"]["turns_removed"] == 0
    _forgotten_everywhere(stores)


class _NoUnpickling:
    """``torch.load`` that refuses a full unpickling, except while the life pass runs."""

    def __init__(self, monkeypatch):
        self.real, self.allowed, self.refused = torch.load, 0, []
        monkeypatch.setattr(torch, "load", self)

    def __call__(self, *args, weights_only=None, **kwargs):
        if weights_only is not True and not self.allowed:
            self.refused.append(str(args[0]))
            raise AssertionError(f"a pickle was loaded outside the life pass: {args[0]}")
        return self.real(*args, weights_only=weights_only, **kwargs)

    def lifted(self):
        import contextlib

        @contextlib.contextmanager
        def lifted():
            self.allowed += 1
            try:
                yield
            finally:
                self.allowed -= 1
        return lifted()


def test_only_the_life_pass_unpickles_the_lifes_files(life, tmp_path, monkeypatch):
    stores, _ = life
    guard = _NoUnpickling(monkeypatch)
    writer, socket = _writer_at(stores, tmp_path)
    try:
        report = _split(stores, socket, LifeHere(stores, guard=guard))
    finally:
        writer.stop()
    assert report.complete and not guard.refused
    # And a pickle the current account does not own is not loaded at all.
    if ME != 0:
        pytest.skip("giving a file to another account needs root")
    state = stores.folder / "world.state"
    os.chown(state, ME + 4242, -1)
    with pytest.raises(gov.ForeignFile, match="uid"):
        gov._loadable(state)
    plan = gov.Plan("Someone", "G09", "guest", False, "2027-01-06", names=["Someone"])
    result = gov.life_pass(plan, stores, log=lambda line: None, household_quiet=0)
    assert result.status == "stopped part-way" and "ForeignFile" in result.stopped


def test_the_command_line_withdraws_between_two_accounts(life, tmp_path, capsys):
    import pwd

    stores, _ = life
    visitors = tmp_path / "visitors.json"
    writer, socket = _writer_at(stores, tmp_path)
    try:
        code = parts.main(["--root", str(tmp_path / "not-the-record"), "--visitors-file", str(visitors),
                           "withdraw", "R01", "--yes", "--socket", str(socket),
                           "--life-account", pwd.getpwuid(ME).pw_name, "--life-dir", str(tmp_path),
                           "--checkpoint", str(stores.checkpoint.relative_to(tmp_path)),
                           "--household-memory", str(stores.household.relative_to(tmp_path)),
                           "--journal", str(stores.journal)])
    finally:
        writer.stop()
    out = capsys.readouterr().out
    assert code == 0, out
    assert "was forgotten" in out and "the record (the record pass): done" in out and NAME not in out
    assert visitors.exists() and NAME not in visitors.read_text()
    _forgotten_everywhere(stores)


def test_the_life_pass_runs_as_the_lifes_account_in_its_sandbox(tmp_path):
    runner = gov.LifeRunner(account="nobody-here-42", python="/venv/bin/python", code=tmp_path,
                            home="/srv/hbp/life")
    command = runner.command("forget")
    # Through deploy/as_life.py (the life's service's sandbox; tests/test_security_as_life.py),
    # in this checkout, never the life's clone.
    wrapper = ["/venv/bin/python", str(tmp_path / "deploy" / "as_life.py"), "--account", "nobody-here-42",
               "--cwd", str(tmp_path), "--"]
    assert command[:len(wrapper)] == wrapper
    command = command[len(wrapper):]
    assert command[:3] == ["env", "HOME=/srv/hbp/life", "PYTHONDONTWRITEBYTECODE=1"]
    assert command[3:8] == ["/venv/bin/python", "-m", "brain.research.governance", "life", "forget"]
    # By default the life pass takes its paths from the life's own settings, which only it reads.
    assert command[command.index("--life-dir") + 1] == "/srv/hbp/life/human-brain-project"
    assert command[command.index("--life-env") + 1] == "/etc/hbp/life.env" and "--checkpoint" not in command
    life = tmp_path / "life"
    (life / "workspace").mkdir(parents=True)
    (life / "experiments").mkdir()
    env = tmp_path / "life.env"
    env.write_text('# the life\nCHECKPOINT="checkpoints/other.pt"\nCORPORA=corpora2\n')
    stores = gov.LifePaths(life_dir=str(life), life_env=str(env)).stores()
    assert stores.checkpoint == life / "checkpoints" / "other.pt" and stores.household is None
    assert stores.journal == life / "corpora2" / "text" / "learned" / "journal.txt"
    assert stores.sweep == (life / "workspace",) and stores.experiments == life / "experiments"
    stores = gov.LifePaths(life_dir=str(life), life_env=str(tmp_path / "unreadable"), journal="",
                           household="elsewhere/.people", sweep=["/abs"]).stores()
    assert stores.checkpoint == life / "checkpoints" / "life.pt" and stores.journal is None
    assert stores.household == life / "elsewhere" / ".people" and stores.sweep == (Path("/abs"),)


# ------------------------------------------------------------------ forks, and the household's memories
def test_forks_of_the_life_are_forgotten_too(life, tmp_path):
    from brain.research.fork import Experiment, Source

    stores, clock = life
    torch.save({"w": torch.zeros(2)}, stores.checkpoint)                  # the weights a fork copies
    experiments = tmp_path / "experiments"
    stores.experiments = experiments
    assert gov.forget_person(NAME, stores, dry_run=True, log=lambda line: None).checks["forks"].startswith(
        f"ok: no fork experiments at {experiments}")                    # where it looked, said
    experiment = Experiment.create(Source.of(checkpoint=stores.checkpoint, journal=stores.journal,
                                             workspace=tmp_path / "workspace"),
                                   root=experiments, label="mirror", log=lambda line: None, keep=True)
    # A store kept beside a copy's checkpoint (an older fork's night ring): forgotten as one.
    ring = EpisodicStore(8, capacity=16)
    ring.write(torch.ones(8), text=f"{NAME}: Hello, {PHRASE}.", source="live")
    ring.write(torch.ones(8) * 2, text=f"{OTHER}: {OTHER_PHRASE}", source="live")
    ring.save(experiment.fork / "checkpoints" / "brain.pt.episodes")
    run = experiment.new_run()                                           # kept: fork/ and runs/1/
    with rec.ResearchRecord(experiment.research, clock=clock, provenance_of={}) as record:
        record.event("heard", {"text": f"Hello, {PHRASE}.", "speaker": NAME}, who=NAME)
        record.event("said", {"text": f"Hello {NAME}, welcome back", "to": NAME}, who="entity")
        record.note("the fork ran")
    assert [p for p in _holding(stores, NAME, PHRASE) if experiments in p.parents]

    dry = gov.forget_person(NAME, stores, dry_run=True, log=lambda line: None)
    report = gov.forget_person(NAME, stores, today="2027-01-06", log=lambda line: None)
    assert report.complete, report.describe()
    forks = report.stores["forks"]
    assert forks["experiments"] == 1 and forks["copies"] == 2                 # fork/ and runs/1/
    assert forks["record_rows_erased"] == 1 and forks["record_fields_erased"] >= 2
    assert forks["voice_prints"] == 2 and forks["lifelog_rows_forgotten"] == 4 and forks["turns_removed"] == 2
    assert forks["episodes_removed"] == 4                       # world.episodes and the ring beside, twice
    assert dry.stores["forks"] == forks
    assert report.checks["forks"].startswith("ok: 1 experiment")
    assert _holding(stores, NAME, PHRASE, "blue umbrella was stolen") == []
    # Each copy still loads, with everyone else in it; the fork's record verifies, with its own forget row.
    for home in (experiment.fork, run.root):
        assert [e.text for e in EpisodicStore.load(home / "checkpoints" / "brain.pt.episodes").episodes
                if e is not None] == [f"{OTHER}: {OTHER_PHRASE}"]
        people = PeopleMemory.load(home / "state" / "memory" / "people")
        assert people.by_name(NAME) is None and people.by_name(OTHER) is not None
        assert [t.speaker for t in MindState.load(home / "state" / "world.state").transcript] == ["being", OTHER]
    assert rec.verify(experiment.research).ok and gov.verify_redactions(experiment.research).ok
    fork_rows = list(rec.rows(experiment.research))
    (forget,) = [r for r in fork_rows if r["kind"] == "forget"]
    assert forget["data"]["fork"] is True and forget["data"]["pseudonym"] == "R01"
    said = next(r for r in fork_rows if r["kind"] == "said")
    assert said["redacted"]["text"] == "Hello [forgotten], welcome back"
    # A protocol running on a fork stops the withdrawal before anything changes.
    with rec.ResearchRecord(experiment.research, provenance_of={}):
        with pytest.raises(gov.LifeIsRunning, match="fork"):
            gov.forget_person(OTHER, stores, log=lambda line: None)


def _fork_of(stores, root, clock, label="stranger"):
    """A fork of the synthetic life made after their visit, with a record of its own that
    names them (what the forked life heard and said)."""
    from brain.research.fork import Experiment, Source

    torch.save({"w": torch.zeros(2)}, stores.checkpoint)
    experiment = Experiment.create(Source.of(checkpoint=stores.checkpoint, journal=stores.journal,
                                             workspace=stores.checkpoint.parent.parent / "workspace"),
                                   root=root, label=label, log=lambda line: None)
    with rec.ResearchRecord(experiment.research, clock=clock, provenance_of={}) as record:
        sid = record.begin("on a fork", participants=[{"name": NAME, "role": "researcher"}])
        record.event("heard", {"text": f"Hello, {PHRASE}.", "speaker": NAME}, who=NAME)
        record.event("said", {"text": f"Hello {NAME}, welcome back", "to": NAME}, who="entity")
        record.end(sid)
    return experiment


def _naming(folder: Path):
    return [p for p in folder.rglob("*") if p.is_file()
            and any(n.lower().encode() in p.read_bytes().lower() for n in (NAME, PHRASE))]


def test_withdraw_reaches_the_forks_where_the_life_makes_them(life, tmp_path, monkeypatch, capsys):
    """The soak's withdrawal named no --experiments, and its forks were not in experiments/
    here: 20 files of one still held them. Forks are made where HBP_EXPERIMENTS says (the
    life's settings, which its protocol and battery units read): withdraw looks there."""
    stores, clock = life
    elsewhere = tmp_path / "forks-elsewhere"
    experiment = _fork_of(stores, elsewhere, clock)
    assert len(_naming(elsewhere)) >= 8                       # its lifelog, people, state, record...
    monkeypatch.chdir(tmp_path)                               # no experiments/ here
    monkeypatch.setenv("HBP_EXPERIMENTS", str(elsewhere))
    code = parts.main(["--root", str(stores.record), "--visitors-file", str(tmp_path / "visitors.json"),
                       "withdraw", NAME, "--yes", "--checkpoint", str(stores.checkpoint), "--journal",
                       str(stores.journal), "--household-memory", str(stores.household)])
    out = capsys.readouterr().out
    assert code == 0 and "was forgotten" in out, out
    assert f"1 experiment(s) in {elsewhere}" in out and NAME not in out
    assert _naming(elsewhere) == [] and rec.verify(experiment.research).ok
    # Between two accounts the life pass reads it from the life's own settings.
    monkeypatch.delenv("HBP_EXPERIMENTS")
    settings = tmp_path / "life.env"
    settings.write_text(f"CHECKPOINT=checkpoints/brain.pt\nHBP_EXPERIMENTS={elsewhere}\n")
    assert gov.LifePaths(life_dir=str(tmp_path), life_env=str(settings)).stores().experiments == elsewhere
    assert gov.LifePaths(life_dir=str(tmp_path), life_env=str(settings), experiments="").stores().experiments is None


def test_a_forks_record_on_the_research_side_is_forgotten_and_can_still_be_sent_again(life, tmp_path):
    """Between two accounts a fork's record is deposited on the research side. The
    record pass forgets that copy in place (no row added: its head stays), so the
    withdrawal reports nothing left there; the life's own copy, forgotten by the life pass
    with a forget row of its own, still continues it and is taken when sent again."""
    from brain.research.fork import deposit

    stores, clock = life
    stores.experiments = tmp_path / "experiments"
    experiment = _fork_of(stores, stores.experiments, clock)
    writer, socket = _writer_at(stores, tmp_path)
    try:
        deposit(experiment, socket, log=lambda line: None)
        kept = stores.record / "experiments" / experiment.id / "research"
        head = rec.verify(kept).head
        assert _naming(kept)
        report = _split(stores, socket, LifeHere(stores))
        assert report.complete, report.describe()             # nothing of them left on either side
        assert report.stores["deposited_forks"] == {"experiments": 1, "rows_erased": 1, "fields_erased": 3,
                                                    "sessions": 1}      # who began it with them; what it said
        assert report.checks["deposited_forks"].startswith("ok: 1 fork record")
        assert _naming(kept.parent) == [] and rec.verify(kept).ok and rec.verify(kept).head == head
        _forgotten_everywhere(stores)
        # Sent again: the life's forgotten copy continues it, with its forget row and redacted copies.
        answer = deposit(experiment, socket, log=lambda line: None)
        assert answer["rows"] == rec.verify(kept).rows > 0 and rec.verify(kept).ok
        assert [r["data"]["fork"] for r in rec.rows(kept) if r["kind"] == "forget"] == [True]
        said = next(r for r in rec.rows(kept) if r["kind"] == "said")
        assert said["redacted"]["text"] == "Hello [forgotten], welcome back"
        assert gov.verify_redactions(kept).ok and _naming(kept.parent) == []
    finally:
        writer.stop()


def test_system_check_counts_what_the_forks_still_hold_of_a_withdrawal_that_did_not_finish(life, tmp_path,
                                                                                            monkeypatch):
    import re

    import system_check as sc

    stores, clock = life
    forks = tmp_path / "forks"
    _fork_of(stores, forks, clock)

    def broken(stores_, person, dry_run):
        raise OSError("the disk is full")
    monkeypatch.setattr(gov, "LIFE_STORES", [(n, broken if n == "journal" else part) for n, part in gov.LIFE_STORES])
    assert not gov.forget_person(NAME, stores, log=lambda line: None).finished

    def held(experiments) -> int:
        checklist = sc.Checklist()
        sc.check_withdrawals(checklist, stores.record, stores.checkpoint, tmp_path / "visitors.json",
                             experiments=experiments)
        (found,) = checklist.checks
        assert found.state == sc.FAIL and NAME not in found.detail
        return int(re.search(r"\((\d+) file\(s\) here", found.detail).group(1))

    assert held(forks) >= held(tmp_path / "no-forks") + 8           # the fork's copy and its record count too


def test_the_households_memories_are_forgotten_where_they_are(life, capsys):
    stores, _ = life
    household = stores.household
    base = ["household", NAME, "--pseudonym", "R01", "--household-memory", str(household)]
    assert gov.main(base + ["--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "nothing was changed" in out and "lines removed 1" in out and NAME not in out
    assert NAME in (household / "Marit.json").read_text()
    assert gov.main(base) == 0
    out = capsys.readouterr().out
    assert "forgotten" in out and "No file of the household's memories" in out and NAME not in out
    kept = (household / "Marit.json").read_text()
    assert NAME not in kept and "blue umbrella" not in kept and OTHER in kept
    assert time.time() - (household / "Marit.json").stat().st_mtime > 600, "its time kept: a rerun is not refused"
    # On the Spark, where they are not, the report says where they are and what to run there.
    stores.household = None
    report = gov.forget_person(NAME, stores, dry_run=True, log=lambda line: None)
    assert any("world PC" in item and "governance household" in item for item in report.elsewhere)
    assert "Not reached from here" in report.describe() and NAME not in report.describe()


def test_system_check_finds_a_withdrawal_that_did_not_finish(life, tmp_path, monkeypatch):
    import system_check as sc

    stores, _ = life
    visitors = tmp_path / "visitors.json"

    def check():
        checklist = sc.Checklist()
        sc.check_withdrawals(checklist, stores.record, stores.checkpoint, visitors)
        (found,) = checklist.checks
        return found

    assert check().state == sc.OK
    def broken(stores_, person, dry_run):
        raise OSError("the disk is full")
    monkeypatch.setattr(gov, "LIFE_STORES", [(n, broken if n == "journal" else part) for n, part in gov.LIFE_STORES])
    assert not gov.forget_person(NAME, stores, log=lambda line: None).finished
    found = check()
    assert found.state == sc.FAIL and "R01's withdrawal stopped part-way" in found.detail
    assert "file(s) here still hold their name" in found.detail and NAME not in found.detail + found.fix
    assert "withdraw R01" in found.fix
    monkeypatch.undo()
    assert gov.forget_person(NAME, stores, log=lambda line: None).complete
    found = check()
    assert found.state == sc.OK and "1 withdrawn" in found.detail, found.detail
    (stores.record / "join").mkdir(exist_ok=True)
    (stores.record / "join" / "R01.token").write_text("left behind\n")
    assert "R01's join token is still there" in check().detail


# ------------------------------------------------------------------ consent text versions
def test_someone_who_agreed_to_an_older_consent_text_agrees_again_before_taking_part(tmp_path, capsys):
    """When the consent text changes, ``CONSENT_VERSION`` changes with it. Someone who agreed
    to the text before is refused a session, saying so, until the owner records that they read
    the text as it is now and agreed: same pseudonym, the old consent kept in their history,
    what they agreed may be recorded kept unless changed. ``add`` takes only a text one takes
    part under (``AGREEABLE``). Version 2 added voice clips and face crops, ticked apart: someone
    who agreed to version 1 agrees again before anything more is recorded, as version 1 said."""
    assert parts.CONSENT_VERSION == "2" and parts.AGREEABLE == ("2",)
    registry = parts.Registry.at(tmp_path)
    registry.add("Anna", "researcher", text_version="2", recorded=["words", "movement"])
    registry.people["Anna"]["consent"]["text_version"] = "1"          # agreed before version 2
    registry.add("Marit", "household")
    registry.save()
    with pytest.raises(parts.RegistryError, match="not the consent text as it is now"):
        parts.Registry.at(tmp_path).add("Cleo", "researcher", text_version="1")

    session = [{"name": "Anna", "role": "researcher"}, {"name": "Marit", "role": "household"}]
    with pytest.raises(rec.ParticipantRefused, match="version 1 of the consent text; it is now version 2"):
        rec.check_participants(tmp_path, session)
    allowed, why = parts.Registry.at(tmp_path).allows("Anna")
    assert not allowed and "participants consent" in why
    assert not parts.keeps(parts.Registry.at(tmp_path).people["Anna"], "voice_clips")
    assert parts.main(["--root", str(tmp_path), "list"]) == 0
    assert "v1 (old)" in capsys.readouterr().out

    assert parts.main(["--root", str(tmp_path), "consent", "R01", "--consent-version", "1"]) == 2
    assert "not the consent text as it is now" in capsys.readouterr().out
    assert parts.main(["--root", str(tmp_path), "consent", "R01", "--consent-version", "2",
                       "--date", "2027-01-10"]) == 0
    assert "R01 agreed to version 2" in capsys.readouterr().out
    entry = parts.Registry.at(tmp_path).people["Anna"]
    assert entry["pseudonym"] == "R01"
    assert entry["consent"] == {"date": "2027-01-10", "text_version": "2", "recorded": ["words", "movement"]}
    assert [c["text_version"] for c in entry["consent_history"]] == ["1"]
    assert rec.check_participants(tmp_path, session) == []
    assert parts.Registry.at(tmp_path).allows("Anna", "words")[0]

    assert parts.main(["--root", str(tmp_path), "consent", "Marit", "--consent-version", "2"]) == 2
    assert "without a consent record" in capsys.readouterr().out


def test_the_consent_text_says_the_digest_of_a_withdrawn_name_is_kept():
    text = (Path(__file__).resolve().parents[1] / "docs" / "research" / "consent.md").read_text()
    assert f"Version {parts.CONSENT_VERSION}," in text
    assert f"| Consent text version | {parts.CONSENT_VERSION} |" in text
    assert "salted fingerprint" in text and "Changes from version" not in text
