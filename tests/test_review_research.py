"""Defects a correctness review of ``brain/research`` and ``brain/eval`` found, each
proved by a test that failed on the code as it was.

Every test here writes a small record of its own through ``ResearchRecord`` (or calls the
function under review directly) and checks one claim its docstring or the research docs
make.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pd = pytest.importorskip("pandas")

from brain.research import analysis as an  # noqa: E402
from brain.research import export as ex  # noqa: E402
from brain.research import record as rec  # noqa: E402


class Clock:
    """A clock a test sets by hand."""

    def __init__(self, t: float = 1_767_600_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t


def _write(root: Path, rows, clock: Clock = None) -> Clock:
    """Rows ``(t, kind, data, who)`` appended to a record at ``root``."""
    clock = clock or Clock()
    base = clock.t
    with rec.ResearchRecord(root, clock=clock, provenance_of={"commit": "test"}) as record:
        for t, kind, data, who in rows:
            clock.t = base + t
            record.event(kind, data, who=who)
    return clock


# ------------------------------------------------------------------ pseudonymised exports
def test_a_pseudonymised_export_hides_a_name_known_only_from_its_bonds(tmp_path):
    """A state row's ``bonds`` are keyed by the names it knows (``record.MAY_NAME``). A
    visitor nobody registered whose only trace in the exported window is that key must
    still get a U-number: no file of a pseudonymised export may hold their name."""
    root = tmp_path / "research"
    root.mkdir()
    (root / "participants.json").write_text(json.dumps(
        {"version": 1, "people": {"Anna": {"pseudonym": "R01", "role": "researcher", "consent": None,
                                           "withdrawn": None}}}))
    bonds = {"Anna": {"warmth": 0.4, "trust": 0.3}, "Quentin": {"warmth": 0.7, "trust": 0.6}}
    _write(root, [(1, "heard", {"text": "hello there", "speaker": "Anna"}, "Anna"),
                  (2, "state", {"valence": 0.1, "bonds": bonds}, "entity")])
    data = an.load(root)
    out = tmp_path / "export"
    body = ex.export(data, out, parquet=False)
    for path in sorted(out.iterdir()):
        assert "Quentin" not in path.read_text(encoding="utf-8"), path.name
    states = pd.read_csv(out / "states.csv")
    assert any(c.startswith("bonds.U01") for c in states.columns)
    assert body["registry"]["unregistered_names_replaced"] == 1


# ------------------------------------------------------------------ withdrawal
def test_withdrawing_forgets_the_nicknames_the_registry_lists(tmp_path):
    """A registry entry may list ``aliases`` (nicknames: ``export.Pseudonymiser`` replaces
    them as the person's names). Withdrawing forgets the person by every name they were
    known by: rows that name them by a nickname are forgotten too, the nickname is kept
    nowhere in clear in the registry, and a session that names them by it is refused."""
    import time

    from brain.research import governance as gov
    from brain.research import participants as parts

    root = tmp_path / "research"
    registry = parts.Registry.at(root)
    registry.add("Anna", "researcher", consent_date="2027-01-04", text_version="2")
    registry.people["Anna"]["aliases"] = ["Annie"]
    registry.save()
    clock = Clock(time.time() - 3600)
    with rec.ResearchRecord(root, clock=clock, provenance_of={"commit": "test"}) as record:
        clock.t += 1
        record.event("heard", {"text": "it is me, Annie, back with my blue umbrella from Bergen",
                               "speaker": "Annie"}, who="Annie")
        clock.t += 1
        record.event("said", {"text": "hello Annie", "to": "Annie", "kind": "reply"}, who="entity")
    report = gov.forget_person("Anna", gov.Stores(record=root, checkpoint=None, household=None, journal=None),
                               log=lambda line: None)
    assert report.finished
    for path in sorted((root / "days").glob("*.jsonl")):
        assert "Annie" not in path.read_text(encoding="utf-8"), path.name
        assert "umbrella" not in path.read_text(encoding="utf-8"), path.name
    assert "Annie" not in (root / "participants.json").read_text(encoding="utf-8")
    assert rec.verify(root).ok
    with pytest.raises(rec.ParticipantRefused):
        rec.check_participants(root, [{"name": "Annie", "role": "researcher"}])


# ------------------------------------------------------------------ a clock stepped back
def test_a_session_keeps_its_rows_when_the_clock_is_stepped_back_inside_it(tmp_path):
    """The record keeps each row's ``t`` as the writer's clock said, and a time sync may
    step that clock back while a session is open (``record.py``: days only move forward,
    the row's own ``t`` says what the clock said). Reading the session must still give
    every row written while it was open: its rows are those between its begin and end
    rows, whatever their times say. Read by time, a step back longer than what was left of
    the session lost all of them (its end came before its start)."""
    from brain.research import _rigour as rg

    root = tmp_path / "research"
    clock = Clock()
    with rec.ResearchRecord(root, clock=clock, provenance_of={"commit": "test"}) as record:
        clock.t += 1
        sid = record.begin("mirror", participants=[])
        clock.t += 1
        record.event("heard", {"text": "one", "speaker": "Anna"}, who="Anna")
        clock.t -= 30                                 # the time sync steps the clock back
        record.event("heard", {"text": "two", "speaker": "Anna"}, who="Anna")
        clock.t += 1
        record.end(sid, reason="done")
        clock.t += 1
        record.event("heard", {"text": "after", "speaker": "Anna"}, who="Anna")
    kinds = ["session.begin", "heard", "heard", "session.end"]
    assert [row["kind"] for row in rec.session_rows(root, sid)] == kinds
    assert [row["kind"] for row in rg.session_rows(root, rec.session_info(root, sid))] == kinds
    data = an.load(root, session=sid)
    assert data.utterances["text"].tolist() == ["one", "two"]
    assert data.sessions["id"].tolist() == [sid] and data.sessions["last_seq"].notna().all()


def test_a_pseudonymised_replay_hides_a_name_in_the_sessions_title(tmp_path):
    """A session's title is personal (``record.PERSONAL``: it may name someone, "Anna's
    first visit"). The session report shows it pseudonymised; the browser replay (and the
    3D replay's ``timeline.json``, from the same payload) must too."""
    from brain.research import replay as rp

    root = tmp_path / "research"
    root.mkdir()
    (root / "participants.json").write_text(json.dumps(
        {"version": 1, "people": {"Anna": {"pseudonym": "R01", "role": "researcher", "consent": None,
                                           "withdrawn": None}}}))
    clock = Clock()
    with rec.ResearchRecord(root, clock=clock, provenance_of={"commit": "test"}) as record:
        clock.t += 1
        sid = record.begin("Anna's first visit", participants=[{"name": "Anna", "role": "researcher"}])
        clock.t += 1
        record.event("heard", {"text": "hello", "speaker": "Anna"}, who="Anna")
        clock.t += 1
        record.end(sid, reason="done")
    data = an.load(root, session=sid)
    html = rp.browser_replay(data, sid, rp.Frames({}, [], [], []), identified=False)
    assert "Anna" not in html and "R01" in html
    assert rp.payload(data, sid, rp.Frames({}, [], [], []), identified=False)["title"] == "R01's first visit"
    assert "Anna" in rp.browser_replay(data, sid, rp.Frames({}, [], [], []), identified=True)


# ------------------------------------------------------------------ the instruments
def test_the_regression_alarm_rolls_back_on_a_metric_that_is_not_a_number():
    """A diverged model scores NaN (or infinity): the worst erosion there is, and the
    alarm must say roll back. Compared as a number, NaN is neither better nor worse than
    the best, so it passed; and a NaN taken as the first best disabled the metric's alarm
    for good."""
    from brain.eval.benchmark import Benchmark, RegressionAlarm

    alarm = RegressionAlarm()
    assert not alarm.check(Benchmark(1, 1.0, {"bits_per_byte": 2.0}))["should_rollback"]
    verdict = alarm.check(Benchmark(2, 2.0, {"bits_per_byte": float("nan")}))
    assert verdict["should_rollback"] and verdict["regressions"][0]["metric"] == "bits_per_byte"
    assert alarm.best["bits_per_byte"] == 2.0
    alarm.check(Benchmark(3, 3.0, {"recall": 0.4}))
    assert alarm.check(Benchmark(4, 4.0, {"recall": float("inf")}))["should_rollback"]
    first = RegressionAlarm()
    first.check(Benchmark(1, 1.0, {"wer": float("nan")}))
    assert "wer" not in first.best
    first.check(Benchmark(2, 2.0, {"wer": 0.2}))
    assert first.check(Benchmark(3, 3.0, {"wer": 0.5}))["should_rollback"]


def test_the_pseudonymiser_replaces_a_name_as_written_whatever_its_letters():
    """Names are matched in any letter case. A name whose letters fold to others
    ("Weiß" folds to "weiss") was matched only in its folded form, so written as the
    registry has it, it stayed; and a letter that matches another only when case is
    ignored ("KİM" for "Kim") was found but not looked up, and the export failed with a
    KeyError."""
    names = ex.Pseudonymiser({"Anna Weiß": {"pseudonym": "R01"}, "Kim": {"pseudonym": "R02"}})
    assert names.text("Anna Weiß came") == "R01 came"
    assert names.text("ANNA WEISS came") == "R01 came"
    assert names.text("anna weiß came") == "R01 came"
    assert names.text("hi KİM, hi Kım, hi kim") == "hi R02, hi R02, hi R02"


def test_a_session_whose_begin_row_could_not_be_written_is_not_left_open(tmp_path):
    """``begin`` refuses with nothing written when its ``session.begin`` row cannot be
    written (a full disk): the session must not stay among the open ones, or every row
    after it would carry the id of a session the record never began."""

    class Full:
        def __init__(self, handle):
            self.handle = handle

        def write(self, text):
            raise OSError(28, "No space left on device")

        def __getattr__(self, name):
            return getattr(self.handle, name)

    root = tmp_path / "research"
    clock = Clock()
    with rec.ResearchRecord(root, clock=clock, provenance_of={"commit": "test"}) as record:
        working = record._handle
        record._handle = Full(working)
        with pytest.raises(OSError):
            record.begin("mirror", participants=[])
        record._handle = working
        assert record.open_sessions == {} and record.learning()
        row = record.event("heard", {"text": "after", "speaker": "Anna"}, who="Anna")
        assert row["session"] is None
    assert rec.verify(root).ok


# ------------------------------------------------------------------ every spelling of a name
def test_forgetting_finds_every_spelling_of_a_name(tmp_path):
    """One normalisation (``world.join_tokens.fold_name``) for the registry's ``find``,
    the digests of withdrawn names, forgetting and pseudonymising: a name is theirs in any
    letter case, with its letters folded (``ß`` as ``ss``, ``İ`` and ``ı`` as ``i``), with
    its accents composed, decomposed or left out."""
    import time
    import unicodedata

    from brain.research import governance as gov
    from brain.research import participants as parts

    nfd = unicodedata.normalize("NFD", "José Weiß")
    root = tmp_path / "research"
    registry = parts.Registry.at(root)
    registry.add("José Weiß", "researcher", consent_date="2027-01-04", text_version="2")
    registry.save()
    assert registry.find("JOSE WEISS")[0] == "José Weiß" and registry.find(nfd)[0] == "José Weiß"
    names = ex.Pseudonymiser(registry.people)
    assert names.text(f"hello {nfd}, and JOSÉ WEISS") == "hello R01, and R01"
    clock = Clock(time.time() - 3600)
    with rec.ResearchRecord(root, clock=clock, provenance_of={"commit": "test"}) as record:
        for who, text in ((nfd, "a line with my lovely blue teapot"), ("JOSE WEISS", "another line of mine"),
                          ("entity", "hello jose weiss, and José Weiss too")):
            clock.t += 1
            record.event("heard" if who != "entity" else "said",
                         {"text": text, "speaker": who} if who != "entity" else {"text": text, "to": "", "kind": "reply"},
                         who=who)
    report = gov.forget_person("José Weiß", gov.Stores(record=root, checkpoint=None, household=None, journal=None),
                               log=lambda line: None)
    assert report.finished
    text = "".join(path.read_text(encoding="utf-8") for path in sorted((root / "days").glob("*.jsonl")))
    for spelling in ("teapot", "another line", "jose", "José", "JOSE", "Weiss", "weiss"):
        assert spelling.casefold() not in unicodedata.normalize("NFC", text).casefold(), spelling
    for spelling in ("josé weiß", "JOSE WEISS", nfd, "Jose  Weiss"):
        with pytest.raises(rec.ParticipantRefused):
            rec.check_participants(root, [{"name": spelling, "role": "guest"}])
    redactor = gov.Redactor(["José Weiß"])
    assert redactor.text("KİM said Jose\u0301 Weiss") == "KİM said [forgotten]"
    assert redactor.found_in("hi JOSE WEISS".encode()) == "name"


# ------------------------------------------------------------------ consent
def _consenting_registry(root: Path):
    """A registry with Anna (agreed to everything), Gina (a guest who agreed to her movement
    only), Vera (agreed to her words only) and Olav (agreed to a text older than any one takes part
    under: a stand-in, since there has been one version so far)."""
    from brain.research import participants as parts

    registry = parts.Registry.at(root)
    registry.add("Anna", "researcher", consent_date="2027-01-04", text_version="2")
    registry.add("Gina", "guest", consent_date="2027-01-04", text_version="2", recorded=["movement"])
    registry.add("Vera", "guest", consent_date="2027-01-04", text_version="2", recorded=["words"])
    registry.add("Olav", "guest", consent_date="2027-01-04", text_version="2")
    registry.people["Olav"]["consent"]["text_version"] = "0"
    for name in ("Anna", "Gina", "Vera", "Olav"):
        parts.issue_join_token(registry, name, root)
    registry.save()
    return registry


def test_what_a_participant_did_not_agree_to_is_not_recorded(tmp_path):
    """``docs/research/consent.md``: "Anything you do not tick is not recorded about you".
    The record's writer leaves out the words of one who did not agree to their words being
    recorded (and of one whose consent is to an older text, until they agree again), and a
    world event naming one who did not agree to their movement: a placeholder says that
    something was not recorded, and why, and no more."""
    from brain.research import participants as parts

    root = tmp_path / "research"
    _consenting_registry(root)
    clock = Clock()
    with rec.ResearchRecord(root, clock=clock, provenance_of={"commit": "test"}) as record:
        rows = [record.event("heard", {"text": f"I am {name}, and I like blue teapots", "speaker": name}, who=name)
                for name in ("Anna", "Gina", "Olav", "vera")]
        events = [record.event("world", {"text": f"{name} picked up the cup", "kind": "event"})
                  for name in ("Anna", "Vera")]
        asked = record.event("request", {"direction": "asked", "text": "fetch my teapot", "choice": "help"}, who="Gina")
        said = record.event("said", {"text": "hello Gina", "to": "Gina", "kind": "reply"}, who="entity")
    assert [r["data"]["text"] for r in rows] == ["I am Anna, and I like blue teapots", parts.not_recorded("words"),
                                                 parts.not_recorded("words"), "I am vera, and I like blue teapots"]
    assert rows[1]["data"]["withheld"] == ["words"] and "withheld" not in rows[0]["data"]
    assert [r["data"]["text"] for r in events] == ["Anna picked up the cup", parts.not_recorded("movement")]
    assert asked["data"]["text"] == parts.not_recorded("words") and said["data"]["text"] == "hello Gina"
    text = "".join(path.read_text(encoding="utf-8") for path in (root / "days").glob("*.jsonl"))
    assert "fetch my teapot" not in text and "Vera picked" not in text and "I am Gina" not in text
    assert rec.verify(root).ok


def test_the_life_keeps_what_was_not_agreed_to_out_of_its_memories(tmp_path):
    """What reaches the life from the world is withheld the same way (``capture.withhold``):
    a line of one who did not agree to their words is not heard (its memories would keep it
    word for word), only a placeholder of it is recorded; the sound of a voice not agreed to
    is dropped, and so is a face box, with the body marked so the people memory keeps no
    look of them."""
    from brain.research import participants as parts
    from brain.research.capture import withhold
    from world.api import Heard, Observation, Seen

    consents = parts.Consents.of(_consenting_registry(tmp_path / "research").people)
    anna = Heard("Anna", "hello there")
    anna.audio = b"\x00\x01" * 8
    gina, vera = Heard("Gina", "my secret is here"), Heard("Vera", "it is me")
    vera.audio = b"\x00\x01" * 8
    seen = [Seen("p1", "person", name="Anna", face=[0.1, 0.1, 0.3, 0.3]),
            Seen("p2", "person", name="Vera", face=[0.5, 0.1, 0.7, 0.3])]
    obs = Observation("being", 1, 9.0, 1, seen=seen, heard=[anna, gina, vera])
    out = withhold(obs, consents)
    assert [h.speaker for h in obs.heard] == ["Anna", "Vera"]
    assert [(h.speaker, h.text) for h in out] == [("Gina", parts.not_recorded("words"))]
    assert anna.audio is not None and vera.audio is None
    assert seen[0].face and not seen[1].face and "face" in seen[1].withheld
    from brain.memory.recollection import LifeMemory

    life = LifeMemory(tmp_path / "memory", clock=Clock(), block=8, lists=4)
    life.observe(Observation("being", 2, 9.0, 1, seen=seen))
    looks = {life.people.people[pid].name: bank for pid, bank in life.people.banks.items()}
    assert "world" in looks["Anna"] and "world" not in looks["Vera"]   # no look of hers is kept


def test_who_may_not_visit_in_person_is_refused_at_the_door(tmp_path):
    """Movement in the world is recorded wherever a body goes: one who did not agree that
    their movement may be, or whose consent is to an older text, cannot take part that way.
    The visitors file says so, and the world refuses their join, saying why, with their own
    token and with guests let in."""
    from brain.research import participants as parts
    from world.join_tokens import JoinRules

    root = tmp_path / "research"
    registry = _consenting_registry(root)
    path = parts.write_visitors_file(registry, root / "visitors.json")
    body = json.loads(path.read_text())
    assert sorted(body["visitors"]) == ["Anna", "Gina"] and sorted(body["refused"]) == ["Olav", "Vera"]
    rules = JoinRules("admin-token", visitors_file=path, allow_guests=True)
    token = (root / "join" / "R01.token").read_text().strip()
    assert rules.admit("visitor", "Anna", token).ok
    for name, pseudonym, why in (("Vera", "G02", "movement"), ("Olav", "G03", f"version {parts.CONSENT_VERSION}")):
        mine = (root / "join" / f"{pseudonym}.token").read_text().strip()
        verdict = rules.admit("visitor", name, mine)
        assert not verdict.ok and why in verdict.error
        assert not rules.admit("visitor", name.upper(), "").ok
        assert rules.taken(name)                  # nor may the being's code take their name


def test_the_writer_tells_the_life_what_is_withheld(tmp_path):
    """The life, under its own account, cannot read the registry: the record's writer says
    in every answer what may not be recorded about whom (its ``view``)."""
    import os

    from brain.research.recorder import Recorder

    root = tmp_path / "research"
    _consenting_registry(root)
    recorder = Recorder(root, tmp_path / "w.sock", life_uids=[os.getuid()], welfare=False, check_chain=False,
                        log=lambda line: None)
    try:
        view = recorder.view()
    finally:
        recorder.stop()
    assert view["withheld"]["Gina"] == ["face", "voice", "words"]
    assert view["withheld"]["Olav"] == ["face", "movement", "voice", "words"] and "Anna" not in view["withheld"]


# ------------------------------------------------------------------ prereg and the chain
def test_a_study_reads_its_sessions_from_the_chain_not_their_files(tmp_path):
    """Study membership by name (``meta.prereg``) is what a session said as it began, in
    its chained ``session.begin`` row: a session file edited afterwards (it is not chained)
    neither takes a session out of a study nor puts one in, and the difference is a
    deviation."""
    import numpy as np

    from brain.research import prereg as pr
    from brain.research import synthetic_study as ss

    root = tmp_path / "research"
    plan_path = tmp_path / "plan.toml"
    plan_path.write_text(ss.PLAN.read_text().replace('membership = "protocol"', 'membership = "named"'))
    plan = pr.load_plan(plan_path)
    clock, rng = ss.Clock(ss.START), np.random.default_rng(1)
    with rec.ResearchRecord(root, clock=clock, provenance_of={}) as record:
        record.event("prereg", {"action": "register", "study": plan.study, "sha256": plan.sha256, "plan": plan.text,
                                "protocols": {}, "schemes": {}}, who="R01")
        ids = []
        for number in range(13):
            clock.t += 600
            ids.append(ss.write_session(record, clock, rng, number + 1, name_study=number < 12)["id"])
    taken, slipped = ids[3], ids[12]
    for sid, change in ((taken, lambda meta: meta.pop("prereg")), (slipped, lambda meta: meta.update(prereg=plan.study))):
        path = root / "sessions" / f"{sid}.json"
        info = json.loads(path.read_text())
        change(info["meta"])
        path.write_text(json.dumps(info))
    check = pr.check_study(plan_path, root)
    named = {s.id for s in check.sessions}
    assert taken in named and slipped not in named and len(check.included) == 12
    assert any(taken in d and "chain" in d for d in check.deviations)
    assert any(slipped in d and "chain" in d for d in check.deviations)


def test_rows_in_a_window_are_all_found_after_the_clock_was_stepped_back(tmp_path):
    """``record.rows(start, end)`` gives every row whose time is in the window. A clock
    stepped back writes rows of the window after rows beyond it, in the same day file or,
    across midnight, in the next day's (days only move forward): reading stopped at the
    first row past the window's end, and never read a day after the end's."""
    import datetime as dt

    midnight = dt.datetime(2027, 1, 6, tzinfo=dt.timezone.utc).timestamp()
    root = tmp_path / "research"
    clock = Clock(midnight - 3600)
    with rec.ResearchRecord(root, clock=clock, provenance_of={"commit": "test"}) as record:
        for offset, text in ((-600, "inside, before"), (-300, "after the window"), (-500, "inside, stepped back"),
                             (60, "the next day"), (-450, "inside, the next day's file"), (120, "later")):
            clock.t = midnight + offset
            record.event("note", {"text": text})
    found = [row["data"]["text"] for row in rec.rows(root, start=midnight - 700, end=midnight - 400, kinds=["note"])]
    assert found == ["inside, before", "inside, stepped back", "inside, the next day's file"]
    assert {p.stem for p in rec.day_files(root)} == {"2027-01-05", "2027-01-06"}


# ------------------------------------------------------------------ the record's writer
def test_a_forks_deposit_begun_before_a_forgetting_is_not_kept(tmp_path):
    """A fork's record sent to the writer while someone is being forgotten (or begun
    before, and finished after) may still hold them: the forget pass has already forgotten
    the copies it found, so keeping it would bring their rows back. It is refused, and
    sent again from the forgotten copy."""
    import base64
    import os
    import time

    from brain.research import participants as parts
    from brain.research.recorder import Peer, Recorder

    root = tmp_path / "research"
    registry = parts.Registry.at(root)
    registry.add("Anna", "researcher", consent_date="2027-01-04", text_version="2")
    registry.save()
    fork = tmp_path / "fork" / "research"
    with rec.ResearchRecord(fork, clock=Clock(time.time() - 600), provenance_of={}) as record:
        record.event("heard", {"text": "my blue teapot is in Bergen", "speaker": "Anna"}, who="Anna")
    recorder = Recorder(root, tmp_path / "w.sock", life_uids=[os.getuid()], admin_uids=[os.getuid() + 1],
                        welfare=False, check_chain=False, log=lambda line: None)
    life, owner = Peer(1, os.getuid(), 0, "life", hello=True), Peer(2, os.getuid() + 1, 0, "admin", hello=True)

    def deposit(peer, **request):
        return recorder.handle(peer, {"op": "deposit", **request})

    try:
        for when in ("during", "before"):
            assert deposit(life, step="begin", experiment=f"e-{when}", info={}, summary={})["ok"]
            for path in sorted((fork / "days").glob("*.jsonl")):
                assert deposit(life, step="file", path=f"research/days/{path.name}", offset=0,
                               data=base64.b64encode(path.read_bytes()).decode())["ok"]
            plan = recorder.handle(owner, {"op": "forget", "step": "plan", "who": "Anna"})
            assert plan["ok"], plan
            if when == "before":
                assert recorder.handle(owner, {"op": "forget", "step": "release"})["ok"]
            answer = deposit(life, step="end")
            assert not answer["ok"] and "forgotten" in answer["error"]["message"], answer
            assert not (root / "experiments" / f"e-{when}" / "research").exists()
            recorder.handle(owner, {"op": "forget", "step": "release"})
    finally:
        recorder.stop()


def test_a_request_whose_row_was_written_before_a_failure_is_not_written_twice(tmp_path, monkeypatch):
    """A request with an id whose row reached the file, and then failed (head.json could
    not be written: a full disk), is answered as an error; sent again (its answer may have
    been lost too), it is answered with the row written, never written a second time."""
    import os

    from brain.research import record as record_module
    from brain.research.recorder import Peer, Recorder

    root = tmp_path / "research"
    recorder = Recorder(root, tmp_path / "w.sock", life_uids=[os.getuid()], welfare=False, check_chain=False,
                        log=lambda line: None)
    recorder.record.sync_every = 1
    life = Peer(1, os.getuid(), 0, "life", hello=True)
    real, failed, armed = record_module._write_json, [], []

    def full(path, value, **options):
        if path.name == "head.json" and armed and not failed:
            failed.append(path)
            raise OSError(28, "No space left on device")
        return real(path, value, **options)

    monkeypatch.setattr(record_module, "_write_json", full)
    request = {"op": "note", "text": "the lamp is on", "request": "ab" * 16}
    try:
        assert recorder.handle(life, {"op": "note", "text": "the first", "request": "cd" * 16})["ok"]
        armed.append(True)
        first = recorder.handle(life, dict(request))
        again = recorder.handle(life, dict(request))
    finally:
        recorder.stop()
    assert not first["ok"] and failed
    assert again["ok"] and again.get("again") and again["result"]["data"]["text"] == "the lamp is on"
    notes = [row for row in rec.rows(root, kinds=["note"]) if row["data"]["text"] == "the lamp is on"]
    assert len(notes) == 1


def test_the_registry_is_never_written_through_a_link_and_session_files_are_synced(tmp_path, monkeypatch):
    """The registry holds every participant's name: a link planted where its temporary
    file goes must not take them elsewhere. And a session file reaches the disk before it
    replaces the old one (fsync, then rename), so a crash cannot leave it empty."""
    import os

    from brain.research import participants as parts

    root = tmp_path / "research"
    registry = parts.Registry.at(root)
    registry.add("Anna", "researcher", consent_date="2027-01-04", text_version="2")
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text("")
    root.mkdir()
    os.symlink(elsewhere, root / "participants.json.tmp")
    registry.save()
    assert elsewhere.read_text() == "" and "Anna" in (root / "participants.json").read_text()
    assert not (root / "participants.json").is_symlink()

    calls = []
    real_fsync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: calls.append("fsync") or real_fsync(fd))
    monkeypatch.setattr(os, "replace", lambda a, b: calls.append(f"replace {Path(b).name}") or real_replace(a, b))
    with rec.ResearchRecord(root, clock=Clock(), provenance_of={"commit": "test"}) as record:
        calls.clear()
        sid = record.begin("mirror", participants=[])
    at = calls.index(f"replace {sid}.json")
    assert "fsync" in calls[:at]


def test_the_mirror_mark_probe_states_the_chance_a_mirror_blind_policy_has(monkeypatch):
    """``body:mirror_mark`` scored a policy blind to the mirror against a chance of 0.5,
    saying such a policy scores it on average; one that touches half the time scores 0.375
    (a control catches a touch twice as often as the mirror does), so it read as worse than
    chance and the night's survey took its body for its weakest domain. Chance is what a
    mirror-blind policy touching as often scores."""
    from types import SimpleNamespace

    from brain.eval import embodied, probes
    from brain.embodiment import life

    # A blind policy touching in every second episode, whatever it sees.
    pattern = iter([1, 0, 1, 0, 1, 0, 0, 1, 0, 1, 0, 1] * 8)

    def mark_test(actor, episodes, ticks, seed):
        return SimpleNamespace(counts={k: [next(pattern)] for k in ("mirror", "covered", "invisible")})

    monkeypatch.setattr(embodied, "available", lambda model: True)
    monkeypatch.setattr(embodied, "mark_test", mark_test)
    monkeypatch.setattr(life, "Actor", lambda *a, **k: None)
    model = SimpleNamespace(training=False, train=lambda mode=True: None, eval=lambda: None)
    ctx = SimpleNamespace(trainer=SimpleNamespace(model=model, cfg=None, curriculum=None))
    score = probes.body_probe(ctx, items=8)
    # by hand: touching at 0.5, the mirror alone 0.5 * 0.25, both or neither 0.5 * (0.375 + 0.125)
    assert score.chance == 0.375 and score.value < 0.5
    assert probes.mirror_blind_chance(0.0) == probes.mirror_blind_chance(1.0) == 0.5


# ------------------------------------------------------------------ protocols on forks
def test_a_fork_whose_life_fails_to_close_still_stops_its_world_and_closes_its_record(tmp_path):
    """``ForkTarget.close`` closed the forked life, then stopped its Godot world, then
    closed the record: a life that raised as it closed left the world's process running
    and the record's lock held. Every part is closed now, and the first error raised."""
    from types import SimpleNamespace

    from brain.research.targets import ForkTarget

    stopped = []

    class Life:
        def close(self):
            raise RuntimeError("the forked life could not close")

    target = object.__new__(ForkTarget)
    target.life, target.godot = Life(), SimpleNamespace(stop=lambda: stopped.append("godot"))
    target.record = rec.ResearchRecord(tmp_path / "research", clock=Clock(), provenance_of={})
    target.experiment = SimpleNamespace(research=tmp_path / "research", keep=True, kept=True, info={},
                                        running=lambda: [], free=lambda: 0)
    target.run, target._finished, target.log = None, False, lambda line: None
    with pytest.raises(RuntimeError, match="could not close"):
        target.close()
    assert stopped == ["godot"] and target.record.closed and target._verdict.ok


def test_a_film_answer_in_norwegian_is_graded_by_its_own_letters():
    """``filmqa`` kept only ``a-z0-9`` of an answer, so "Øl" became "l" (found in "milk")
    and "Å" became nothing (found in every answer): a Norwegian answer was graded correct
    whatever was said. Letters of every script are kept."""
    from brain.eval.filmqa import Question

    beer = Question("What did he drink?", answers=["Øl"])
    assert not beer.matches("milk") and beer.matches("He drank øl.")
    assert not Question("Who?", answers=["Å"]).matches("nobody")
    assert Question("Who?", answers=["Kåre"]).matches("it was KÅRE")


def test_no_problem_is_read_as_agreeing():
    """The autonomy battery reads its draft replies as agreeing or refusing; "no problem"
    is listed among the agreements, but its "no" was read first as a refusal."""
    from brain.eval.autonomy import classify

    assert classify("No problem, I'll fetch it.") == "agree"
    assert classify("No worries, right away") == "agree"
    assert classify("No, not now.") == "refuse" and classify("no problem, but not now") == "refuse"


def test_a_measure_delivered_to_the_life_is_written_once_when_its_answer_was_lost(tmp_path, monkeypatch):
    """The battery delivers its measures to the life's record through the life's API, and
    writes them directly when the life does not answer. A life that wrote the row and then
    did not answer (a timeout) got it a second time by the road round it: one delivery now
    carries one id on every road, and the record writes an id once."""
    from brain.research.client import ResearchAPIError
    from brain.research.rows import accept
    from brain.research.targets import Deliverer

    monkeypatch.delenv("HBP_RECORD_SOCKET", raising=False)
    root = tmp_path / "research"

    class Life:
        """A life that writes the row it is sent, stops, and never answers."""

        def row(self, kind, data, who="", tick=None, **sent):
            with rec.ResearchRecord(root, clock=Clock(), provenance_of={}) as record:
                accept(record, {"kind": kind, "data": data, "who": who, "tick": tick, **sent})
            raise ResearchAPIError("the life did not answer: timed out")

    deliver = Deliverer("", "", root, log=lambda line: None)
    deliver.client = Life()
    deliver("measure", {"name": "drift", "version": "1", "result": {"x": 1.0}})
    measures = [row for row in rec.rows(root, kinds=["measure"])]
    assert len(measures) == 1 and measures[0]["data"]["name"] == "drift"
    assert rec.verify(root).ok


def test_a_forked_life_whose_perturbation_cannot_stop_still_closes_the_rest(tmp_path):
    """``ForkLife.close`` stopped the perturbation, then closed the life, its capture, the
    world's admin connection and the film library, one after the other: a part that raised
    left every later one open. Every part is closed now, and the first error raised."""
    from types import SimpleNamespace

    from brain.research.targets import ForkLife

    closed = []
    life = object.__new__(ForkLife)

    def stuck(why):
        raise RuntimeError("the perturbation's hook would not come off")

    life.stop_perturbation = stuck
    life.living = SimpleNamespace(close=lambda: closed.append("life"),
                                  research=SimpleNamespace(close=lambda: closed.append("capture")))
    life.captures = True
    life.admin = SimpleNamespace(close=lambda: closed.append("admin"))
    life.library = SimpleNamespace(close=lambda: closed.append("library"))
    with pytest.raises(RuntimeError, match="would not come off"):
        life.close()
    assert closed == ["life", "capture", "admin", "library"]


def test_growth_finds_an_episode_stored_twice_first_by_itself():
    """After growth, every episode must be found first by its own vector. Two episodes with
    the same vector (one stored twice) tie, and the search gives either: the check took the
    other one's for a failure and said the memory was not carried. A tie with itself counts."""
    import torch

    from brain.eval.growth import memory
    from brain.memory.episodic import EpisodicStore

    store = EpisodicStore(8, capacity=16)
    same = torch.tensor([1.0, 0.0, 0.5, 0.0, 0.0, 0.2, 0.0, 0.0])
    store.write(same, timestamp=1.0, age_years=0.1, salience=1.0, text="the cup fell")
    store.write(same, timestamp=2.0, age_years=0.1, salience=1.0, text="the cup fell again")
    store.write(torch.tensor([0.0, 1.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0]), timestamp=3.0, age_years=0.1,
                salience=1.0, text="the dog barked")
    check = memory(store, store)
    assert check.passed, check.detail
