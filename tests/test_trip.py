"""Training trips (``./hbp trip``, ``brain/trip.py``, docs/trips.md): the whole life on a rented
machine for a while, then home. No real ssh, rsync, Docker or network: the rented machine is a
folder here, with stand-ins for ssh and rsync that log what they were asked and do it on that
folder (the remote ./hbp's steps done by brain/trip.py itself), the Spark's Docker is a stand-in
that runs brain/trip.py's steps on folders standing for its volumes, and the record's writer is
the writer process's own code on a socket, as tests/test_research_recorder.py runs it."""

from __future__ import annotations

import contextlib
import datetime as dt
import importlib.machinery
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from brain import trip
from brain.memory.people import PeopleMemory
from brain.research import recorder as recorder_module
from brain.research.participants import Registry, main as participants_main, trip_consent
from brain.research.record import ResearchPaused, ResearchRecord, pause_of, rows, verify
from brain.research.recorder import Recorder, RecorderRefused, RemoteRecord

REPO = Path(__file__).resolve().parents[1]
ME = os.getuid()
HOST = "me@rented"


def _load(name: str, path: Path):
    loader = importlib.machinery.SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module


hbp = _load("hbp_trip_cli", REPO / "hbp")


def _oslo(*when) -> dt.datetime:
    from zoneinfo import ZoneInfo

    return dt.datetime(*when, tzinfo=ZoneInfo("Europe/Oslo"))


# ------------------------------------------------------------------ a life to send
def _people(folder: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)

    def voice():
        return [(rng.standard_normal(16000 * 5).astype(np.float32) * 0.1, 16000)]

    def embed(piece, rate):
        return "speaker:abc", rng.standard_normal(192).astype(np.float32)

    def face():
        return [("face:fp1", rng.standard_normal(64).astype(np.float32))]

    people = PeopleMemory(folder)
    people.enrol_owner("Kari", voice(), embed=embed, faces=face())
    people.enrol("Anna", voice(), embed=embed, faces=face())        # registered without a consent record
    people.enrol("Bo", voice(), embed=embed, faces=face())          # consented
    people.save()


def _life(life: Path) -> None:
    """A life's home as its volume holds it, with what goes and what stays home."""
    import torch

    from brain.memory.lifelog import LifeLog

    clone = life / trip.CLONE
    checkpoints = clone / "checkpoints"
    (checkpoints / "memory" / "diary").mkdir(parents=True)
    torch.save({"model": {"w": torch.arange(4.0)}, "steps": 7}, checkpoints / "life.pt")
    (checkpoints / "life.pt.config.json").write_text('{"preset": "tiny"}')
    (checkpoints / "life.pt.night.json").write_text('{"night": "2027-01-14", "state": "ended", "how": "finished"}')
    (checkpoints / "world.state").write_bytes(b"\x00mind state")
    (checkpoints / "memory" / "diary" / "2027-01-14.json").write_text('{"text": "Anna came by."}')
    LifeLog(checkpoints / "memory" / "lifelog").close()
    _people(checkpoints / "memory" / "people")
    fork = clone / "experiments" / "fork1" / "checkpoints" / "memory" / "people"
    _people(fork, seed=1)                                          # a fork's copy of the stores
    for rel, text in (("corpora/text/learned/journal.txt", "Anna told me her sister is Ingrid.\n"),
                      ("corpora/text/own/mine.txt", "the owner's own book"),
                      ("corpora/text/pg-1.txt", "a fetched book"), ("corpora/speech/a.flac", "speech"),
                      ("research/.token", "t" * 43), ("research/.page-token", "p" * 43),
                      ("workspace/helper.py", "print('hi')\n"), ("night.py", "# --stretch\n")):
        (clone / rel).parent.mkdir(parents=True, exist_ok=True)
        (clone / rel).write_text(text)
    (life / ".config" / "hbp").mkdir(parents=True)
    (life / ".config" / "hbp" / "world-being-token").write_text("b" * 43)
    (life / ".brain").mkdir()
    (life / ".brain" / "devices.json").write_text('{"keys": "secret"}')


def _record(record: Path) -> None:
    registry = Registry.at(record)
    registry.add("Kari", "owner")
    registry.add("Anna", "researcher", text_version="2")
    registry.people["Anna"]["consent"] = None          # an entry without a consent record (made by hand)
    registry.add("Bo", "researcher", text_version="2")
    registry.save()
    (record / ".token").write_text("r" * 43)
    (record / "join").mkdir()
    (record / "join" / "R01.token").write_text("j" * 43)
    with ResearchRecord(record) as record_:
        record_.event("heard", {"text": "hello there", "speaker": "Bo"}, who="Bo")
        record_.event("said", {"text": "hello Anna", "to": "Anna"}, who="entity")


def _people_views(life: Path, rel: str = f"{trip.CLONE}/checkpoints/memory/people") -> set:
    with zipfile.ZipFile(life / rel / "views.npz") as views:
        return set(views.namelist())


def _socket(base: Path) -> Path:
    path = base / "w.sock"
    if len(os.fsencode(str(path))) > 100:
        pytest.skip("the temporary folder's path is too long for a Unix socket")
    return path


# ------------------------------------------------------------------ consent and the record
def test_who_may_go_on_a_trip_is_whoever_consented(tmp_path, capsys):
    """The consent text includes training trips: a researcher or guest with a consent record
    goes whole, even once that consent is out of date (what was kept, was kept under it); one
    without a consent record does not. The owner and the household need no consent."""
    assert trip_consent({"role": "researcher", "consent": {"text_version": "2"}})
    assert trip_consent({"role": "guest", "consent": {"text_version": "0"}})     # a text since replaced
    assert not trip_consent({"role": "guest", "consent": None})
    assert trip_consent({"role": "owner"}) and trip_consent({"role": "household"})
    _record(tmp_path)
    assert Registry.at(tmp_path).allows("Bo")[0] and not Registry.at(tmp_path).allows("Anna")[0]
    assert participants_main(["--root", str(tmp_path), "list"]) == 0
    assert "(no trips)" not in capsys.readouterr().out
    text = (REPO / "docs" / "research" / "consent.md").read_text()
    from brain.research.participants import CONSENT_VERSION

    assert f"Version {CONSENT_VERSION}," in text and "Training trips" in text and "Changes from version" not in text
    assert "not encrypted while it is stored there" in text


def test_a_trip_pauses_research_until_it_is_home_and_its_nights_do_not_lift_that(tmp_path):
    from brain.research.record import HouseNight

    now = [_oslo(2027, 1, 15, 12, 0).timestamp()]
    record = ResearchRecord(tmp_path, clock=lambda: now[0], night=HouseNight("01:00-05:00"))
    sid = record.begin("a visit", participants=[{"name": "Bo", "role": "researcher"}])
    out = record.trip("out", {"host": HOST, "why": f"a training trip to {HOST}"})
    assert out["data"]["sessions"] == [sid] and not record.open_sessions
    assert record.paused["rule"] == "trip" and "away" in record.paused["message"]
    with pytest.raises(ResearchPaused, match="./hbp trip home"):
        record.begin("another")
    now[0] = _oslo(2027, 1, 16, 2, 0).timestamp()                   # its night, on the trip
    record.event("night", {"phase": "report"})
    assert record.paused is not None and record.paused["rule"] == "trip"
    with pytest.raises(ValueError, match="why"):
        record.trip("home", {"host": HOST})
    record.trip("home", {"host": HOST, "why": f"returned from {HOST}"})
    assert record.paused is None
    record.close()
    assert any("training trip" in (r["data"].get("text") or "") for r in rows(tmp_path, kinds=["note"]))
    assert pause_of(tmp_path) is None and verify(tmp_path).ok


def test_only_the_owner_writes_a_trips_rows_through_the_writer(tmp_path):
    life = Recorder(tmp_path / "record", _socket(tmp_path), [ME], [], log=lambda text: None).start()
    try:
        with RemoteRecord(_socket(tmp_path)) as remote:
            for kind in ("trip.out", "trip.home", "trip.arrived"):
                with pytest.raises(RecorderRefused, match="writer's own"):
                    remote.event(kind, {"host": HOST})
            with pytest.raises(RecorderRefused, match="owner"):
                remote.trip("out", {"host": HOST, "why": "a trip"})
    finally:
        life.stop()
    owner = Recorder(tmp_path / "record", _socket(tmp_path), [], [ME], log=lambda text: None).start()
    try:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = recorder_module.main(["trip", "out", "--socket", str(_socket(tmp_path)), "--host", HOST,
                                         "--why", f"a training trip to {HOST}", "--data", '{"held_back": []}'])
        assert code == 0 and json.loads(out.getvalue())["paused"]["rule"] == "trip"
    finally:
        owner.stop()


# ------------------------------------------------------------------ the round trip itself
def test_a_round_trip_where_nothing_trained_brings_everything_back_byte_for_byte(tmp_path):
    life, record = tmp_path / "home" / "life", tmp_path / "home" / "record"
    _life(life)
    _record(record)
    with ResearchRecord(record) as writer:
        writer.trip("out", {"host": HOST, "why": f"a training trip to {HOST}"})
    before = {"life": trip.manifest("life", life), "record": trip.manifest("record", record)}
    days_before = {p.name: p.read_bytes() for p in (record / "days").glob("*.jsonl")}
    plan = trip.plan(life, record)
    assert plan["held"] == ["R01"] and [p["pseudonym"] for p in plan["unconsented"]] == ["R01"]
    info = trip.pack(life, record, tmp_path / "out", plan, held=tmp_path / "held")
    assert "Anna" not in json.dumps(info) and "Anna" not in (tmp_path / "held" / "held.json").read_text()

    # On the rented machine: it lands in fresh volumes; its writer continues the chain.
    there_life, there_record = tmp_path / "there" / "life", tmp_path / "there" / "record"
    trip.land(tmp_path / "out", "life", there_life)
    trip.land(tmp_path / "out", "record", there_record)
    assert not (there_life / ".config").exists() and not (there_life / ".brain").exists()
    assert not (there_life / trip.CLONE / "research" / ".token").exists()
    assert not (there_life / trip.CLONE / "corpora" / "text" / "pg-1.txt").exists()
    assert (there_life / trip.CLONE / "corpora" / "text" / "learned" / "journal.txt").exists()
    assert (there_life / trip.CLONE / "corpora" / "text" / "own" / "mine.txt").exists()
    assert not (there_record / ".token").exists() and not (there_record / "join").exists()
    with ResearchRecord(there_record) as writer:
        assert writer.paused["rule"] == "trip"                        # the pause went with it
        writer.trip("arrived", {"host": HOST})
        writer.event("night", {"phase": "report", "accelerated": True, "trip": HOST})
    trip.pack(there_life, there_record, tmp_path / "back", {"held": [], "unconsented": []})

    # Home again: landed over what was here, what stays home kept, what was held back put back.
    trip.land(tmp_path / "back", "life", life)
    trip.land(tmp_path / "back", "record", record)
    assert trip.put_back(tmp_path / "held", life)["restored"] >= 1
    verdict = trip.verify_return(life, record, info)
    assert verdict["ok"], verdict["problems"]
    assert verdict["missing"] == [] and "passes through row" in verdict["chain"]
    assert trip.manifest("life", life) == before["life"]             # byte for byte: nothing trained
    for name, data in days_before.items():                         # the chain only grew
        assert (record / "days" / name).read_bytes().startswith(data)
    kinds = [r["kind"] for r in rows(record)]
    assert kinds.index("trip.out") < kinds.index("trip.arrived") and verify(record).ok
    assert (life / ".config" / "hbp" / "world-being-token").read_text() == "b" * 43
    assert (life / trip.CLONE / "corpora" / "text" / "pg-1.txt").read_text() == "a fetched book"
    assert (record / "join" / "R01.token").exists() and (record / ".token").exists()


def test_older_consent_biometrics_stay_home_unless_the_owner_sends_them(tmp_path):
    life, record = tmp_path / "life", tmp_path / "record"
    _life(life)
    _record(record)
    people = f"{trip.CLONE}/checkpoints/memory/people"
    fork = f"{trip.CLONE}/experiments/fork1/checkpoints/memory/people"
    anna = {p.pid for p in PeopleMemory.load(life / people).people.values() if p.name == "Anna"}
    assert anna

    trip.pack(life, record, tmp_path / "out", trip.plan(life, record), held=tmp_path / "held")
    there = tmp_path / "there"
    trip.land(tmp_path / "out", "life", there)
    for rel in (people, fork):                                     # its own people memory and its fork's
        gone = {name for name in _people_views(life, rel) - _people_views(there, rel)}
        assert gone and all(name.split("__")[0] in anna for name in gone)
        assert all(name.split("__", 1)[1].startswith(("face:", "print=", "printn=", "voice")) for name in gone)
    sent = PeopleMemory.load(there / people)
    named = {p.name: p.pid for p in sent.people.values()}
    assert "Anna" in named                                          # her record (and words) went
    assert not sent.banks[named["Anna"]] and not sent.prints.has("speaker:abc", named["Anna"])
    assert sent.banks[named["Bo"]] and sent.prints.has("speaker:abc", named["Kari"])

    # With --include-all-biometrics, hers go too.
    everyone = trip.plan(life, record, include_all=True)
    assert everyone["held"] == [] and everyone["unconsented"][0]["pseudonym"] == "R01"
    trip.pack(life, record, tmp_path / "out2", everyone)
    trip.land(tmp_path / "out2", "life", tmp_path / "there2")
    assert _people_views(tmp_path / "there2", people) == _people_views(life, people)


def test_people_who_never_consented_keep_their_voice_and_face_at_home_too(tmp_path, capsys):
    """Everyone but the owner, the household (AI roles) and those who consented: a
    stranger it met, someone met before their name was known, a guest never registered. Counted,
    never named; all of it goes only on the owner's word (--include-all-biometrics)."""
    life, record = tmp_path / "life", tmp_path / "record"
    _life(life)
    _record(record)
    folder = life / trip.CLONE / "checkpoints" / "memory" / "people"
    rng = np.random.default_rng(5)
    memory = PeopleMemory.load(folder)
    memory.enrol("Sven", [(rng.standard_normal(16000 * 5).astype(np.float32) * 0.1, 16000)],
                 faces=[("face:fp1", rng.standard_normal(64).astype(np.float32))])        # never registered
    memory.enrol("Marit", faces=[("face:fp1", rng.standard_normal(64).astype(np.float32))])  # the household
    someone = memory.enrol("Ylva", faces=[("face:fp1", rng.standard_normal(64).astype(np.float32))])
    someone.name = ""                                                  # met before her name was known
    memory.save()
    named = {p.name: p.pid for p in PeopleMemory.load(folder).people.values()}
    the_plan = trip.plan(life, record)
    said = json.dumps(trip.public(the_plan))
    assert "Sven" not in said and the_plan["unregistered"]["records"] == 2
    assert the_plan["unregistered"]["views"]["face_views"] == 2 and trip.public(the_plan)["held_unregistered"]
    told = "\n".join(hbp.say_held(trip.public(the_plan), include=False))         # ./hbp trip out's words
    assert "2 people-memory record(s) of people it met who are not registered" in told and "2 face views" in told
    assert "R01 (researcher, registered without a consent record)" in told and not any(n in told for n in ("Sven", "Ylva", "Anna"))
    trip.pack(life, record, tmp_path / "out", the_plan, held=tmp_path / "held")
    trip.land(tmp_path / "out", "life", tmp_path / "there")
    sent = PeopleMemory.load(tmp_path / "there" / trip.CLONE / "checkpoints" / "memory" / "people")
    unnamed = [p.pid for p in sent.people.values() if not p.name]
    assert not sent.banks[named["Sven"]] and not sent.banks[unnamed[0]]          # theirs stayed home
    assert sent.banks[named["Marit"]] and sent.banks[named["Bo"]] and sent.banks[named["Kari"]]
    everything = trip.plan(life, record, include_all=True)
    assert not trip.public(everything)["held_unregistered"] and everything["held"] == []


def test_what_trained_on_the_trip_comes_home_with_what_was_held_back_merged_in(tmp_path):
    life, record = tmp_path / "life", tmp_path / "record"
    _life(life)
    _record(record)
    info = trip.pack(life, record, tmp_path / "out", trip.plan(life, record), held=tmp_path / "held")
    there = tmp_path / "there"
    trip.land(tmp_path / "out", "life", there)
    trip.land(tmp_path / "out", "record", tmp_path / "there-record")
    people = there / trip.CLONE / "checkpoints" / "memory" / "people"
    memory = PeopleMemory.load(people)                              # it met someone on the trip
    memory.enrol("Cleo", [(np.ones(16000 * 3, np.float32) * 0.01, 16000)])
    memory.save()
    import torch

    torch.save({"model": {"w": torch.arange(4.0) + 1}, "steps": 9}, there / trip.CLONE / "checkpoints" / "life.pt")
    trip.pack(there, tmp_path / "there-record", tmp_path / "back", {"held": [], "unconsented": []})
    trip.land(tmp_path / "back", "life", life)
    trip.land(tmp_path / "back", "record", record)
    assert trip.put_back(tmp_path / "held", life)["merged"] >= 1
    verdict = trip.verify_return(life, record, info)
    assert verdict["ok"] and verdict["changed"] >= 2, verdict
    home = PeopleMemory.load(life / trip.CLONE / "checkpoints" / "memory" / "people")
    named = {p.name: p.pid for p in home.people.values()}
    assert {"Anna", "Bo", "Cleo", "Kari"} <= set(named)
    assert home.banks[named["Anna"]] and home.prints.has("speaker:abc", named["Anna"])    # hers, back


def test_coming_home_refuses_what_lost_a_file_or_broke_its_chain(tmp_path):
    life, record = tmp_path / "life", tmp_path / "record"
    _life(life)
    _record(record)
    info = trip.pack(life, record, tmp_path / "out", trip.plan(life, record))
    (life / trip.CLONE / "checkpoints" / "memory" / "diary" / "2027-01-14.json").unlink()
    verdict = trip.verify_return(life, record, info, load=False)
    assert not verdict["ok"] and any("diary/2027-01-14.json" in m for m in verdict["missing"])
    day = sorted((record / "days").glob("*.jsonl"))[-1]
    day.write_text(day.read_text().replace("hello there", "HELLO there"))     # a row rewritten
    assert "broken" in trip.verify_return(life, record, info, load=False)["chain"]


def test_an_archive_from_the_rented_machine_cannot_reach_outside_its_folder(tmp_path):
    import tarfile

    (tmp_path / "pack").mkdir()
    with tarfile.open(tmp_path / "pack" / trip.TARS["life"], "w") as tar:
        evil = tarfile.TarInfo("../outside.txt")
        evil.size = 3
        tar.addfile(evil, io.BytesIO(b"bad"))
    with pytest.raises(trip.TripError, match="outside|not a file"):
        trip.land(tmp_path / "pack", "life", tmp_path / "life")
    assert not (tmp_path / "outside.txt").exists()


# ------------------------------------------------------------------ the training stretch
def test_the_stretch_trains_in_rounds_by_day_and_sleeps_its_real_night_by_the_house_clock():
    from brain.agency.night import Window

    now = [_oslo(2027, 1, 15, 10, 0)]
    ran, said = [], []

    def run(words):
        ran.append((now[0], words))
        window = Window.parse(words[words.index("--window") + 1])
        now[0] = window.closes(now[0]) - dt.timedelta(minutes=10)   # it ends before its window closes
        return 0

    def sleep(seconds):
        now[0] += dt.timedelta(seconds=seconds)

    class Writer:
        def event(self, kind, data):
            said.append((kind, data))

    until = _oslo(2027, 1, 16, 8, 0)
    rounds = trip.stretch(HOST, until, ["night.py"], record=Writer(), clock=lambda: now[0], run=run,
                          sleep=sleep, log=lambda text: None)
    nights = [(when, words) for when, words in ran if "--stretch" not in words]
    assert len(nights) == 1 and nights[0][0].hour == 1 and "01:00-05:00" in nights[0][1]
    for when, words in ran:
        if "--stretch" in words:
            window = Window.parse(words[words.index("--window") + 1])
            assert not any(Window("01:00", "05:00").contains(window.closes(when) - dt.timedelta(minutes=m))
                           for m in (1, 30, 60)), window
    assert rounds == len(ran) - 1 >= 5 and now[0] >= until
    reports = [data for kind, data in said if data.get("phase") == "report"]
    assert all(d["accelerated"] for d in reports if d["stretch"] == "round")
    assert [d for d in reports if d["stretch"] == "night"][0].get("accelerated") is None
    assert all(d["trip"] == HOST for _, d in said)


def test_a_stretch_round_keeps_no_nights_ledger():
    text = (REPO / "night.py").read_text()
    assert '"--stretch"' in text and "ledger = None if args.stretch else NightLedger.beside" in text
    assert trip.night_command()[1:2] == ["night.py"] and "--self-change" in trip.night_command()


# ------------------------------------------------------------------ ./hbp trip, with a rented machine here
SSH = r'''#!PYTHON
"""A stand-in for ssh: logs what it was asked, and does it on the rented machine's folder. The
remote ./hbp's steps are done by brain/trip.py itself; a step started detached leaves its status
under the trip's folder (steps/STEP.json), as the real one does, for `trip poll` to read. FAKE_DROP
names steps whose connection drops once (after the step started there), FAKE_FAIL one that fails."""
import json, os, shlex, shutil, subprocess, sys
from pathlib import Path

args = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps(["ssh", *args]) + "\n")
words = list(args)
while words and words[0].startswith("-"):
    words = words[2:]                             # -J X, -o X, -p X
target, script = words[0], " ".join(words[1:])
host = Path(os.environ["FAKE_HOST"])
volumes = host / ".docker-volumes"


def once(name):
    """True the first time the connection is to drop for ``name``."""
    if name not in os.environ.get("FAKE_DROP", "").split(","):
        return False
    marker = host / f".dropped-{name}"
    if marker.exists():
        return False
    marker.write_text("")
    return True


if "command -v" in script:
    print("1000")
    sys.exit(0)
if "./hbp trip" in script:
    folder = host / shlex.split(script.split("&&")[0])[1]
    step = shlex.split(script.split("./hbp trip", 1)[1])
    action, steps = step[0], folder / "steps"
    if action == "poll":
        if once("poll"):
            sys.exit(255)
        status = steps / (step[step.index("--step") + 1] + ".json")
        print(json.dumps({"state": "done", **json.loads(status.read_text())} if status.exists() else {"state": "none"}))
        sys.exit(0)
    from brain import trip
    from brain.research.record import ResearchRecord
    code, error = 0, ""
    if action == os.environ.get("FAKE_FAIL"):
        code, error = 1, "it failed there"
    elif action == "arrive":
        trip.land(folder / "pack", "life", volumes / "life-home")
        trip.land(folder / "pack", "record", volumes / "record")
        with ResearchRecord(volumes / "record") as writer:          # its writer there, the chain going on
            writer.trip("arrived", {"host": target})
            writer.event("night", {"phase": "report", "trip": target, "stretch": "round", "accelerated": True})
    elif action == "leave":
        if os.environ.get("FAKE_BREAK") == "leave":                # a row rewritten there: the chain breaks
            for day in (volumes / "record" / "days").glob("*.jsonl"):
                day.write_text(day.read_text().replace("hello there", "HELLO there"))
        trip.pack(volumes / "life-home", volumes / "record", folder / "back", {"held": [], "unconsented": []})
    elif action == "clear":
        shutil.rmtree(volumes, ignore_errors=True)
    if "--detach" in step:
        steps.mkdir(parents=True, exist_ok=True)
        run = step[step.index("--run") + 1]
        (steps / f"{action}.json").write_text(json.dumps({"run": run, "code": code, "error": error}))
        code = 0                                                   # it started; how it ended is polled
    if once(action):
        sys.exit(255)                                              # the connection dropped
    sys.exit(code)
if "git init" in script:
    script = script.split("&&")[0] + " && mkdir -p code settings && cp pack/settings/* settings/"
if script.startswith(("mkdir", "rm -rf", "cd ")):
    sys.exit(subprocess.run(["sh", "-c", script], cwd=host).returncode)
if script.startswith("docker logs"):
    print("[trip] round: 10:00-14:00 exited 0")
sys.exit(0)
'''

RSYNC = r'''#!PYTHON
"""A stand-in for rsync: logs what it was asked, and copies to or from the rented machine's folder
(FAKE_DROP with "rsync": the first copy is cut off, as a dropped connection cuts one off)."""
import json, os, shutil, sys
from pathlib import Path

args = sys.argv[1:]
with open(os.environ["FAKE_LOG"], "a") as log:
    log.write(json.dumps(["rsync", *args]) + "\n")
host = Path(os.environ["FAKE_HOST"])
if "rsync" in os.environ.get("FAKE_DROP", "").split(",") and not (host / ".dropped-rsync").exists():
    (host / ".dropped-rsync").write_text("")
    sys.exit(12)
words, i = [], 0
while i < len(args):
    if args[i] == "-e":
        i += 2
        continue
    if not args[i].startswith("-"):
        words.append(args[i])
    i += 1
source, target = words
place = lambda text: host / text.split(":", 1)[1] if ":" in text else Path(text)
shutil.copytree(place(source), place(target), dirs_exist_ok=True)
'''


class House:
    """The Spark's Docker, standing in: brain/trip.py's steps run on folders standing for its
    volumes, the owner's record commands on the record's writer (a Recorder on a socket here,
    stopped and started as the containers are), everything else only recorded."""

    def __init__(self, tmp_path: Path, monkeypatch):
        self.volumes = tmp_path / "volumes"
        self.socket = _socket(tmp_path)
        self.ran = []
        self.writer = None
        self.fail_up = False                                     # the life will not start here
        monkeypatch.setenv("HBP_RECORD_SOCKET", str(self.socket))
        house = self

        def run(docker, command, check=True, input=None, capture=False, cwd=None):
            return house.run(list(command), check)

        def output(docker, command, check=True):
            house.ran.append(list(command))
            return ""

        monkeypatch.setattr(hbp.Docker, "run", run)
        monkeypatch.setattr(hbp.Docker, "output", output)

    def start(self) -> None:
        if self.writer is None:
            self.writer = Recorder(self.volumes / "record", self.socket, [ME], [ME], log=lambda text: None).start()

    def stop(self) -> None:
        if self.writer is not None:
            self.writer.stop()
            self.writer = None

    def run(self, command, check=True):
        self.ran.append(command)
        out, code = io.StringIO(), 0
        if "brain.trip" in command:
            mounts = {}
            for i, word in enumerate(command):
                if word == "-v":
                    source, target = command[i + 1].split(":")[:2]
                    mounts[target] = str(self.volumes / source.split("_", 1)[1]) if source.startswith("hbp_") \
                        else source
            words = command[command.index("brain.trip") + 1:]
            for i, word in enumerate(words):
                for target, source in mounts.items():
                    if word == target or word.startswith(target + "/"):
                        words[i] = source + word[len(target):]
            with contextlib.redirect_stdout(out):
                code = trip.main(words)
        elif "brain.research.recorder" in command:
            with contextlib.redirect_stdout(out):
                code = recorder_module.main(command[command.index("brain.research.recorder") + 1:])
        elif "compose" in command and command[-1] == "stop" or "down" in command:
            self.stop()
        elif "compose" in command and ("up" in command or "start" in command):
            if self.fail_up:
                code = 1
            else:
                self.start()
        elif command[:3] == ["docker", "volume", "rm"]:
            for name in command[3:]:
                if name.startswith("hbp_"):
                    shutil.rmtree(self.volumes / name.split("_", 1)[1], ignore_errors=True)
        if check and code:
            raise SystemExit(f"failed: {out.getvalue()}")
        return subprocess.CompletedProcess(command, code, out.getvalue(), "")


@pytest.fixture
def spark(tmp_path, monkeypatch):
    """A Spark set up with a gateway PC, its life and record in its volumes, its writer running,
    the house's clock at midday, and a rented machine (a folder) behind stand-ins for ssh and rsync."""
    home = tmp_path / "hbp"
    monkeypatch.setenv("HBP_HOME", str(home))
    cfg = hbp.defaults()
    cfg["roles"] = ["spark"]
    cfg["owner"].update(name="Kari", uid=1000, gid=1000)
    cfg["variant"] = "gpu"
    cfg["spark"].update(world="worldpc", gateway="gpupc", address="spark")
    cfg["nets"] = hbp.choose_nets([])
    hbp.save(cfg, home)
    house = House(tmp_path, monkeypatch)
    _life(house.volumes / "life-home")
    _record(house.volumes / "record")
    house.start()
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for name, text in (("ssh", SSH), ("rsync", RSYNC)):
        (bin_ / name).write_text(text.replace("PYTHON", sys.executable))
        (bin_ / name).chmod(0o755)
    (tmp_path / "rented").mkdir()
    monkeypatch.setenv("PATH", f"{bin_}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_HOST", str(tmp_path / "rented"))
    monkeypatch.setenv("FAKE_LOG", str(tmp_path / "remote.log"))
    monkeypatch.setenv("PYTHONPATH", str(REPO))
    monkeypatch.setattr(hbp, "bundle", lambda repo, dest, dirty=False: dest.write_bytes(b"code") and "test")
    monkeypatch.setattr(hbp, "house_now", lambda: _oslo(2027, 1, 15, 12, 0))
    monkeypatch.setattr(hbp, "trip_sleep", lambda seconds: None, raising=False)       # no waiting here
    yield house
    house.stop()


def _remote_log(tmp_path: Path) -> list:
    path = tmp_path / "remote.log"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def test_trip_out_and_home_through_the_gateway_recorded_held_back_and_cleared(spark, tmp_path, capsys):
    life, record = spark.volumes / "life-home", spark.volumes / "record"
    before = trip.manifest("life", life)
    assert hbp.main(["trip", "out", "--host", HOST, "--hours", "48"]) == 0
    said = capsys.readouterr().out
    assert "R01 (researcher, registered without a consent record)" in said and "stay at home" in said and "WORDS go" in said
    rented = tmp_path / "rented"
    # The pack went through the gateway PC: every connection to the rented machine jumps there.
    remote = _remote_log(tmp_path)
    assert remote and all("-J" in call and call[call.index("-J") + 1] == "gpupc" for call in remote
                          if call[0] == "ssh")
    assert all(any("-J gpupc" in word for word in call) for call in remote if call[0] == "rsync")
    assert not any(word in " ".join(c) for c in spark.ran for word in ("ip route", "nft", "offline", "iptables"))
    # There: the life, without Anna's voice and face; her record and words went.
    there = rented / ".docker-volumes" / "life-home"
    people = f"{trip.CLONE}/checkpoints/memory/people"
    assert _people_views(there, people) < _people_views(life, people)
    assert not (there / ".config").exists()
    # The record: the trip's row, by pseudonym, says why and what stayed home; research paused.
    out = [r for r in rows(record) if r["kind"] == "trip.out"][0]
    assert out["data"]["why"] == f"a training trip to {HOST}" and out["data"]["host"] == HOST
    assert [p["pseudonym"] for p in out["data"]["held_back"]] == ["R01"] and "Anna" not in json.dumps(out)
    assert out["data"]["include_all_biometrics"] is False and "words" in out["data"]["words_go"]
    assert out["data"]["unregistered_records"] == 0 and out["data"]["held_back_unregistered"] == {}
    assert pause_of(record)["rule"] == "trip"
    assert json.loads((tmp_path / "hbp" / "trip" / "trip.json").read_text())["where"] == "away"
    with pytest.raises(SystemExit, match="away on a training trip"):
        hbp.main(["up"])
    capsys.readouterr()
    assert hbp.main(["trip", "status"]) == 0
    assert "away on a training trip to me@rented" in capsys.readouterr().out

    assert hbp.main(["trip", "home"]) == 0
    said = capsys.readouterr().out
    assert "deleted" in said and "Home from me@rented" in said
    kept = tmp_path / "hbp" / "trip" / "before"
    assert kept.is_dir() and f"rm -rf {kept}" in said                       # the copy from before its return
    assert not list(spark.volumes.glob("trip-stage-*"))                       # its checked copy, swapped in
    spark.stop()
    kinds = [r["kind"] for r in rows(record)]
    assert kinds.index("trip.out") < kinds.index("trip.arrived") < kinds.index("trip.home") < kinds.index("trip.cleared")
    home = [r for r in rows(record) if r["kind"] == "trip.home"][0]
    assert home["data"]["why"] == f"returned from {HOST}" and home["data"]["remote"] == "to be deleted"
    assert [r for r in rows(record) if r["kind"] == "trip.cleared"][0]["data"]["remote"] == "deleted"
    assert home["data"]["verified"]["ok"] and verify(record).ok and pause_of(record) is None
    assert trip.manifest("life", life) == before                    # nothing trained: as it left
    assert not (rented / "hbp-trip").exists() and not (rented / ".docker-volumes").exists()
    assert all(call[call.index("-J") + 1] == "gpupc" for call in _remote_log(tmp_path) if call[0] == "ssh")
    assert hbp.main(["trip", "status"]) == 0 and "The life is home" in capsys.readouterr().out


def _home_as_it_is(spark) -> dict:
    return {"life": trip.manifest("life", spark.volumes / "life-home"),
            "record": trip.manifest("record", spark.volumes / "record")}


def test_a_return_that_fails_its_checks_leaves_home_as_it_was_and_the_copy_there(spark, tmp_path, monkeypatch,
                                                                                  capsys):
    assert hbp.main(["trip", "out", "--host", HOST]) == 0
    before = _home_as_it_is(spark)
    monkeypatch.setenv("FAKE_BREAK", "leave")
    with pytest.raises(SystemExit, match="Not home yet"):
        hbp.main(["trip", "home"])
    assert "BROKEN" in capsys.readouterr().out
    assert _home_as_it_is(spark) == before                                    # not a byte of home changed
    assert not list(spark.volumes.glob("trip-stage-*"))
    assert (tmp_path / "rented" / "hbp-trip").is_dir() and (tmp_path / "rented" / ".docker-volumes").is_dir()
    assert hbp.away(tmp_path / "hbp") and spark.writer is None


def test_a_return_that_cannot_start_here_goes_back_to_how_home_was(spark, tmp_path, capsys):
    assert hbp.main(["trip", "out", "--host", HOST]) == 0
    before = _home_as_it_is(spark)
    spark.fail_up = True
    with pytest.raises(SystemExit, match="did not start"):
        hbp.main(["trip", "home"])
    assert _home_as_it_is(spark) == before                                    # the copy kept from before, back
    assert (tmp_path / "rented" / "hbp-trip").is_dir() and hbp.away(tmp_path / "hbp")
    spark.fail_up = False
    assert hbp.main(["trip", "home"]) == 0                                     # and it comes home after all
    assert not (tmp_path / "rented" / "hbp-trip").exists()


def test_the_copy_kept_from_before_a_return_is_never_packed_again_over_nor_deleted(spark, tmp_path, monkeypatch,
                                                                                   capsys):
    """The copy of home kept as a return begins (trip/before) is what home goes back to, and what
    the owner is told is kept until they delete it. A return that stopped after making it (its
    swap cut off half way) is taken up again with that copy, never one packed again from a home
    half swapped; and the next trip's return moves an earlier trip's copy aside, never deletes it."""
    import time

    stage = tmp_path / "hbp" / "trip"
    assert hbp.main(["trip", "out", "--host", HOST]) == 0
    home = _home_as_it_is(spark)
    real = trip.swap_in

    def cut_off(volume, staged, root):
        trip._wipe(volume, root)                                       # cleared, then the disk failed
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(trip, "swap_in", cut_off)
    with pytest.raises(SystemExit):
        hbp.main(["trip", "home"])
    assert _home_as_it_is(spark)["life"] != home["life"]                 # home half swapped
    monkeypatch.setattr(trip, "swap_in", real)
    assert hbp.main(["trip", "home"]) == 0
    first = json.loads((stage / "before" / "trip.json").read_text())
    assert first["manifest"] == home, "the copy kept is home as it was, not the half-swapped home"
    capsys.readouterr()
    time.sleep(1.1)                                                    # the next trip leaves a second later
    assert hbp.main(["trip", "out", "--host", HOST]) == 0
    assert hbp.main(["trip", "home"]) == 0
    assert "still kept, moved to" in capsys.readouterr().out
    kept = {json.loads((folder / "trip.json").read_text())["packed"] for folder in stage.glob("before*")}
    assert first["packed"] in kept and len(kept) == 2, "the earlier trip's copy too"


def test_what_comes_back_is_loaded_as_the_lifes_account_never_roots(spark, tmp_path):
    """The checkpoint and memories that come back from the rented machine are loaded (as data
    only) in a step of their own, as the life's account, with no network and the copy read-only;
    the check that runs as root (the chain, the files) loads none of them."""
    assert hbp.main(["trip", "out", "--host", HOST]) == 0
    assert hbp.main(["trip", "home"]) == 0
    steps = [c for c in spark.ran if "brain.trip" in c]
    verify = [c for c in steps if c[c.index("brain.trip") + 1] == "verify"]
    loads = [c for c in steps if c[c.index("brain.trip") + 1] == "loads"]
    assert verify and all("--no-load" in c for c in verify)
    assert loads and all(c[c.index("--user") + 1] == f"{hbp.LIFE_UID}:{hbp.LIFE_UID}" for c in loads)
    assert all(c[c.index("--network") + 1] == "none" for c in loads)
    assert all(m.endswith(":ro") for c in loads for i, m in enumerate(c) if i and c[i - 1] == "-v")


def test_a_dropped_connection_does_not_stop_a_trip_it_waits_and_goes_on(spark, tmp_path, monkeypatch, capsys):
    """The rented machine's long steps run detached there; a dropped ssh session (starting a step,
    polling it, copying) is waited out, and the trip goes on."""
    monkeypatch.setenv("FAKE_DROP", "arrive,leave,poll,rsync")
    assert hbp.main(["trip", "out", "--host", HOST]) == 0
    said = capsys.readouterr()
    assert "connection" in (said.out + said.err) and hbp.away(tmp_path / "hbp")
    assert (tmp_path / "rented" / ".docker-volumes" / "record").is_dir()          # it arrived there
    assert hbp.main(["trip", "home"]) == 0
    assert not (tmp_path / "rented" / "hbp-trip").exists() and not hbp.away(tmp_path / "hbp")
    calls = [" ".join(c) for c in _remote_log(tmp_path) if c[0] == "ssh"]
    for step in ("arrive", "leave"):
        assert any(f"trip {step}" in c and "--detach" in c for c in calls), step
        assert any(f"trip poll --step {step}" in c for c in calls), step
    spark.stop()
    assert verify(spark.volumes / "record").ok and pause_of(spark.volumes / "record") is None


def test_the_rented_machines_long_steps_run_detached_with_their_status_kept(tmp_path, monkeypatch, capsys):
    import time

    home = tmp_path / "hbp-trip" / "settings"
    cfg = hbp.defaults()
    cfg["roles"] = ["spark"]
    cfg["owner"].update(name="Kari", uid=1000, gid=1000)
    cfg["nets"] = hbp.choose_nets([])
    cfg["trip"] = {"from": "the Spark", "host": "spark"}           # the settings ./hbp trip out sent there
    hbp.save(cfg, home)
    monkeypatch.setenv("HBP_HOME", str(home))
    assert hbp.main(["--dry-run", "trip", "clear", "--detach", "--run", "r1"]) == 0
    state = {}
    for _ in range(600):                                           # a process of its own: it ends by itself
        capsys.readouterr()
        assert hbp.main(["trip", "poll", "--step", "clear", "--run", "r1"]) == 0
        state = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        if state["state"] == "done":
            break
        time.sleep(0.05)
    assert state["state"] == "done" and state["code"] == 0 and state["run"] == "r1"
    steps = tmp_path / "hbp-trip" / "steps"
    assert "Cleared" in (steps / "clear.log").read_text()
    capsys.readouterr()
    assert hbp.main(["--dry-run", "trip", "clear", "--detach", "--run", "r1"]) == 0     # asked again: not again
    assert "done" in capsys.readouterr().out
    assert hbp.main(["trip", "poll", "--step", "arrive", "--run", "r2"]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["state"] == "none"


def test_trip_out_refuses_inside_the_houses_night_and_touches_nothing(spark, tmp_path, monkeypatch):
    monkeypatch.setattr(hbp, "house_now", lambda: _oslo(2027, 1, 16, 2, 30))
    with pytest.raises(SystemExit, match="inside its night"):
        hbp.main(["trip", "out", "--host", HOST])
    assert not _remote_log(tmp_path) and not [c for c in spark.ran if "stop" in c]
    spark.stop()
    assert "trip.out" not in [r["kind"] for r in rows(spark.volumes / "record")]
    hbp.save_trip_state(tmp_path / "hbp", {"where": "away", "host": HOST, "path": "hbp-trip"})
    with pytest.raises(SystemExit, match="its night runs there"):            # nor comes home in it, unless --now
        hbp.main(["trip", "home"])
    assert not _remote_log(tmp_path)


def test_a_trip_that_cannot_start_there_does_not_leave_and_leaves_nothing_there(spark, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL", "arrive")
    with pytest.raises(SystemExit, match="did not leave.*deleted there"):
        hbp.main(["trip", "out", "--host", HOST])
    assert not (tmp_path / "rented" / "hbp-trip").exists()
    assert not hbp.away(tmp_path / "hbp") and spark.writer is not None           # it lives here again
    spark.stop()
    trip_rows = [r for r in rows(spark.volumes / "record") if r["kind"].startswith("trip.")]
    assert [r["kind"] for r in trip_rows] == ["trip.out", "trip.home"]
    assert trip_rows[1]["data"]["left"] is False and pause_of(spark.volumes / "record") is None


def test_with_all_biometrics_included_everything_goes_and_the_remote_copy_may_be_kept(spark, tmp_path, capsys):
    life = spark.volumes / "life-home"
    people = f"{trip.CLONE}/checkpoints/memory/people"
    assert hbp.main(["trip", "out", "--host", HOST, "--include-all-biometrics"]) == 0
    assert "GO too" in capsys.readouterr().out
    assert _people_views(tmp_path / "rented" / ".docker-volumes" / "life-home", people) == _people_views(life, people)
    out = [r for r in rows(spark.volumes / "record") if r["kind"] == "trip.out"][0]
    assert out["data"]["include_all_biometrics"] is True and out["data"]["held_back"] == []
    assert out["data"]["unconsented"] == ["R01"]
    assert hbp.main(["trip", "home", "--keep-remote"]) == 0
    assert "KEPT" in capsys.readouterr().out
    assert (tmp_path / "rented" / "hbp-trip").exists()
    spark.stop()
    assert [r for r in rows(spark.volumes / "record") if r["kind"] == "trip.home"][0]["data"]["remote"] == "kept"


def test_the_spark_goes_out_only_through_a_machine_that_has_the_internet():
    cfg = hbp.defaults()
    cfg["roles"] = ["spark"]
    with pytest.raises(SystemExit, match="no way to the internet"):
        hbp.trip_route(cfg)
    cfg["spark"]["gateway"] = "gpupc"
    assert hbp.trip_route(cfg) == ["-J", "gpupc"] and hbp.trip_route(cfg, "me@router") == ["-J", "me@router"]
    cfg["roles"] = ["all"]                                          # one machine, its own gateway
    assert hbp.trip_route(cfg) == []
    for bad in ("", "/", "..", "a/../b", "x;rm -rf ~"):
        with pytest.raises(SystemExit):
            hbp.remote_path(bad or "/")
    settings = hbp.trip_settings(dict(cfg, gpu=dict(cfg["gpu"], teacher_join="secret-join-code")))
    assert settings["roles"] == ["spark"] and "secret-join-code" not in json.dumps(settings)
    assert settings["spark"]["self_change_sandbox"] is False and settings["nets"] == {}


def test_on_the_rented_machine_it_builds_lands_and_trains_and_clears_after(tmp_path, monkeypatch):
    home = tmp_path / "hbp-trip" / "settings"
    pack = tmp_path / "hbp-trip" / "pack"
    (pack / "settings").mkdir(parents=True)
    cfg = hbp.defaults()
    cfg["roles"] = ["spark"]
    cfg["owner"].update(name="Kari")
    (pack / "settings" / "hbp.json").write_text(json.dumps(hbp.trip_settings(cfg)))
    monkeypatch.setenv("HBP_HOME", str(home))
    monkeypatch.setattr(hbp, "owner_ids", lambda: (1000, 1000))
    ran = []
    real = hbp.Docker.__init__

    def recording(self, dry=False, verbose=False):
        real(self, dry=True, verbose=False)
        ran.append(self)

    monkeypatch.setattr(hbp.Docker, "__init__", recording)
    monkeypatch.setattr(hbp, "build", lambda cfg, docker, roles, **kw: docker.ran.append(["build", *roles]))
    assert hbp.main(["trip", "arrive", "--pack", "pack", "--host", HOST, "--until", "2027-01-17T12:00:00+01:00"]) == 0
    words = [" ".join(c) for d in ran for c in d.ran]
    assert any(w == "build spark" for w in words) and any("fetch_models.py" in w for w in words)
    assert any("volume create" in w and "hbp_life-home" in w for w in words)
    land = [w for w in words if "brain.trip land" in w][0]
    assert f"{pack}:/pack:ro" in land
    assert any("provision-spark" in w for w in words) and any(w.endswith("up -d --no-deps writer") for w in words)
    assert any("recorder trip arrived" in w for w in words)
    stretch = [w for w in words if "brain.trip stretch" in w][0]
    assert "run -d --no-deps --name hbp-trip-stretch life as-life" in stretch
    assert "--until 2027-01-17T12:00:00+01:00" in stretch and "--window 01:00-05:00" in stretch
    assert hbp.load(home)["owner"]["uid"] == 1000
    ran.clear()
    assert hbp.main(["trip", "leave", "--out", "back"]) == 0
    words = [" ".join(c) for d in ran for c in d.ran]
    assert any("docker stop" in w and "hbp-trip-stretch" in w for w in words)
    assert any("brain.trip pack --coming-home" in w for w in words)
    ran.clear()
    assert hbp.main(["trip", "clear"]) == 0
    words = [" ".join(c) for d in ran for c in d.ran]
    assert any("down --volumes" in w for w in words) and any("volume rm -f hbp_record" in w for w in words)


# ------------------------------------------------------------------ a rented machine's cards
def test_a_rented_machine_of_several_cards_puts_the_teacher_and_the_senses_off_the_brains_card(monkeypatch):
    """One H100: the teacher takes at most 30% of it and the senses' standby shares it. Two: the teacher
    loads on card 1 (HBP_OPEN_CORE_DEVICE), sized by that card, the senses beside it, and the brain has
    card 0 whole. Three: the senses on card 2. Every process the trip starts reads it from its
    environment; nothing of it is written into the life's config."""
    from brain.core.backend import OPEN_CORE_DEVICE
    from brain.regionparallel.launch import STANDBY_ENV
    from brain.training import TEACHER_HERE, TEACHER_HERE_GB

    assert trip.trip_cards(1) == {0: ["brain", "teacher", "senses"]}
    assert trip.trip_cards(2) == {0: ["brain"], 1: ["teacher", "senses"]}
    assert trip.trip_cards(4) == {0: ["brain"], 1: ["teacher"], 2: ["senses"], 3: []}
    env, said = trip.trip_teacher("auto", gpu_gb=80.0)
    assert OPEN_CORE_DEVICE not in env and env[TEACHER_HERE_GB] == "24.0"
    env, said = trip.trip_teacher("auto", cards=[85.9, 85.9])
    room = 85.9 * (1 - trip.CARD_HEADROOM) - trip.SENSES_GB
    assert env[OPEN_CORE_DEVICE] == "cuda:1" and float(env[TEACHER_HERE_GB]) == pytest.approx(room, abs=0.05)
    assert env[TEACHER_HERE] == "Qwen/Qwen3.5-27B" and "card 0 whole" in said
    three, _ = trip.trip_teacher("auto", cards=[85.9] * 3)
    assert float(three[TEACHER_HERE_GB]) == pytest.approx(85.9 * (1 - trip.CARD_HEADROOM), abs=0.05)
    assert trip.trip_senses([85.9])[0] == {STANDBY_ENV: "cuda:0"}
    assert trip.trip_senses([85.9] * 2)[0] == {STANDBY_ENV: "cuda:1"}
    assert trip.trip_senses([85.9] * 3)[0] == {STANDBY_ENV: "cuda:2"}
    assert trip.trip_senses([])[0] == {STANDBY_ENV: "cpu"}
    for name in (OPEN_CORE_DEVICE, STANDBY_ENV, TEACHER_HERE, TEACHER_HERE_GB):
        monkeypatch.delenv(name, raising=False)
    lines = []
    set_now = trip.said_cards("auto", cards=[85.9, 85.9], log=lines.append)
    assert os.environ[OPEN_CORE_DEVICE] == "cuda:1" and os.environ[STANDBY_ENV] == "cuda:1"
    assert set_now[TEACHER_HERE] == "Qwen/Qwen3.5-27B" and any("card 1: teacher, senses" in line for line in lines)


def test_an_open_core_asked_for_at_auto_loads_where_the_trip_says_and_only_there(monkeypatch):
    """HBP_OPEN_CORE_DEVICE moves an open core asked for at ``auto`` (the trip's teacher) to its card; a
    device this machine has not, or a core asked for elsewhere, is left as it was."""
    from brain.core import backend

    monkeypatch.delenv(backend.OPEN_CORE_DEVICE, raising=False)
    assert backend.open_core_device("auto") == "auto"
    monkeypatch.setenv(backend.OPEN_CORE_DEVICE, "cpu")
    assert backend.open_core_device("auto") == "cpu" and backend.open_core_device("cuda:0") == "cuda:0"
    monkeypatch.setenv(backend.OPEN_CORE_DEVICE, "cuda:7")
    monkeypatch.setattr(backend.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(backend.torch.cuda, "device_count", lambda: 2)
    assert backend.open_core_device("auto") == "auto"                # no eighth card here
    monkeypatch.setenv(backend.OPEN_CORE_DEVICE, "cuda:1")
    assert backend.open_core_device("auto") == "cuda:1"


def test_a_teacher_on_a_card_of_its_own_takes_nothing_of_the_brains_budget():
    """The night's budget on the brain's device counts what its teacher holds there, not on another card."""
    import types

    import torch

    from brain.growth import budget

    teacher = types.SimpleNamespace(core=torch.nn.Linear(64, 64))
    here = types.SimpleNamespace(device=torch.device("cpu"), teacher=teacher)
    assert budget._teacher_bytes(here) == (64 * 64 + 64) * 4
    elsewhere = types.SimpleNamespace(device=torch.device("cpu"),
                                      teacher=types.SimpleNamespace(core=torch.nn.Linear(64, 64, device="meta")))
    assert budget._teacher_bytes(elsewhere) == 0.0
