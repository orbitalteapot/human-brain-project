"""A review of what keeps the life's data and guards its gate: each test here showed a way the
life's data could be lost, or a check could be fooled, before the fix it names was made."""

from __future__ import annotations

import os
import types
from pathlib import Path

import pytest
import torch

REPO = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ loading the brain
def test_a_checkpoint_that_runs_out_of_memory_as_it_loads_is_not_passed_over_for_an_older_one(
        tmp_path, monkeypatch):
    """The newest generation that does not fit in memory as it loads (a card full at night) is
    not "unreadable": falling back to an older one would bring back a younger life, whose next
    save rotates the newest away."""
    from brain import checkpoint

    path = tmp_path / "life.pt"
    torch.save({"model": {"w": torch.ones(2)}, "steps": 1}, path.with_suffix(".pt.1"))
    torch.save({"model": {"w": torch.ones(2)}, "steps": 2}, path)
    real = checkpoint.load_payload

    def tight(candidate, **options):
        if Path(candidate) == path:
            raise torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 20.00 GiB")
        return real(candidate, **options)

    monkeypatch.setattr(checkpoint, "load_payload", tight)
    with pytest.raises(MemoryError):
        checkpoint.load_newest_valid(path)


def test_a_life_whose_saves_do_not_load_is_never_started_fresh_over_them(tmp_path, capsys):
    """Where saves of the life are there and none loads, the trainer refuses; it never starts a
    new life whose saves would rotate the old one's into the history and its policy away."""
    from brain.training import LifespanTrainer

    path = tmp_path / "life.pt"
    path.write_bytes(b"cut short")
    path.with_suffix(".pt.1").write_bytes(b"cut short too")
    began = []
    trainer = types.SimpleNamespace(core_pipeline=None, frozen=None, device="cpu",
                                    begin_life=lambda: began.append(True))
    with pytest.raises(RuntimeError, match="none of them loads"):
        LifespanTrainer.load(trainer, path)
    assert not began and path.read_bytes() == b"cut short"
    LifespanTrainer.load(trainer, tmp_path / "nothing-yet.pt")       # no save at all: a new life
    assert began == [True]


# ------------------------------------------------------------------ a trip's record coming home
class _Clock:
    def __init__(self, start: float = 1_800_000_000.0):
        self.now = start

    def __call__(self) -> float:
        return self.now


def _lived(root: Path, clock: _Clock, hours: int) -> None:
    from brain.research.record import ResearchRecord

    with ResearchRecord(root, clock=clock, provenance_of={}) as record:
        for i in range(hours):
            record.event("heard", {"text": f"hello {i}", "speaker": "Anna"}, who="Anna", tick=i)
            record.event("state", {"valence": i / 100}, who="entity", tick=i)
            clock.now += 3600.0


def test_a_record_that_comes_home_is_checked_against_the_anchors_it_left_with(tmp_path):
    """The verified prefix and the local copy of the anchors travel with the record, so the
    rented machine can rewrite both: a closed day changed there, its prefix entry and the
    local anchors rewritten to match, must still be found. Coming home, the anchors are the ones
    it left with (``trip.json``), never the copy that came back."""
    import hashlib
    import json

    from brain import trip
    from brain.research import anchor as anchors
    from brain.research import verified as vp

    clock, root, other = _Clock(), tmp_path / "record", anchors.Folder(tmp_path / "other")
    for _ in range(3):                                       # three days at home, each anchored
        _lived(root, clock, 24)
        assert anchors.push(root, root / "anchors.jsonl", [other], clock=clock)[0] == 0
    before = trip.pack(tmp_path / "life", root, tmp_path / "pack", {"held_pids": {}}, volumes=["record"])
    _lived(root, clock, 30)                                  # the trip's own rows, there
    assert before["anchors"] and trip.verify_return(tmp_path / "life", root, before, load=False)["ok"]
    closed = sorted((root / "days").glob("*.jsonl"))[0]
    lines = closed.read_text().splitlines()
    number = next(i for i, line in enumerate(lines) if '"kind":"state"' in line)
    row = json.loads(lines[number])
    row["data"]["valence"] = 0.99                            # a row of home changed there, its hash left
    lines[number] = json.dumps(row, ensure_ascii=False, separators=(",", ":"))
    closed.write_text("\n".join(lines) + "\n")
    data, entries, head = closed.read_bytes(), [], vp.GENESIS
    for entry in vp.read(root).entries:                      # ...its prefix entry rewritten to match
        entry = dict(entry)
        if entry.get("day") == closed.stem:
            entry.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        entry["prev"] = head
        entry["hash"] = head = vp.entry_hash(entry)
        entries.append(entry)
    vp.log_path(root).write_text("".join(json.dumps(e, sort_keys=True, separators=(",", ":")) + "\n"
                                         for e in entries))
    local = root / "anchors.jsonl"                           # ...and the local copy of the anchors
    local.write_text("".join(anchors.anchor_line({**a, "verified": head}) + "\n"
                             for a in anchors.parse(local.read_text())[0]))
    verdict = trip.verify_return(tmp_path / "life", root, before, load=False)
    assert not verdict["ok"] and "chain" in " ".join(verdict["problems"]), verdict


# ------------------------------------------------------------------ a trip's swap home
def _volume(root: Path, files: dict) -> Path:
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    return root


def test_a_swap_home_that_would_not_fit_on_the_disk_is_not_begun(tmp_path, monkeypatch, capsys):
    """The swap clears home before it copies the checked copy in: a disk that fills half way
    leaves home half cleared. The checkpoint, the largest file, gives nothing back as it goes
    (its history, which stays home, is another name for it), so what the copy needs is measured
    against the free space and what clearing really gives back, for the life and its record
    together, before anything is touched."""
    import json
    import shutil as shutil_

    from brain import trip

    clone = trip.CLONE
    life = _volume(tmp_path / "life", {f"{clone}/checkpoints/life.pt": b"w" * 4000,
                                       f"{clone}/checkpoints/memory/diary/a.json": b"{}"})
    history = life / clone / "checkpoints" / "history" / "life.pt"
    history.mkdir(parents=True)
    os.link(life / clone / "checkpoints" / "life.pt", history / "2027-01-01T04-50-00.pt")
    record = _volume(tmp_path / "record", {"days/2027-01-01.jsonl": b"{}\n"})
    staged_life = _volume(tmp_path / "s-life", {f"{clone}/checkpoints/life.pt": b"W" * 6000,
                                                f"{clone}/checkpoints/memory/diary/a.json": b"{}"})
    staged_record = _volume(tmp_path / "s-record", {"days/2027-01-01.jsonl": b"{}\n{}\n"})
    monkeypatch.setattr(trip, "SWAP_MARGIN", 1000, raising=False)
    room = {"free": 3000}
    real = shutil_.disk_usage
    monkeypatch.setattr(trip.shutil, "disk_usage", lambda path: real(path)._replace(free=room["free"]))
    words = ["swap", "--from-life", str(staged_life), "--from-record", str(staged_record),
             "--life", str(life), "--record", str(record)]
    assert trip.main(words) == 1 and "nothing was swapped" in capsys.readouterr().out
    assert (life / clone / "checkpoints" / "life.pt").read_bytes() == b"w" * 4000, "home as it was"
    assert (life / clone / "checkpoints" / "memory" / "diary" / "a.json").exists()
    assert (record / "days" / "2027-01-01.jsonl").read_bytes() == b"{}\n"
    room["free"] = 10_000
    assert trip.main(words) == 0, capsys.readouterr().out
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["life"] > 0
    assert (life / clone / "checkpoints" / "life.pt").read_bytes() == b"W" * 6000
    assert (history / "2027-01-01T04-50-00.pt").read_bytes() == b"w" * 4000, "its history stays home"


# ------------------------------------------------------------------ the life's log, kept
def _keep_log():
    import importlib.util

    spec = importlib.util.spec_from_file_location("keep_log_review", REPO / "deploy" / "container" / "keep_log.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_day_of_the_log_written_again_after_it_was_compressed_is_added_to_it_not_put_in_its_place(tmp_path):
    """A day's plain file can come back after the day was compressed: the clock stepped back
    over midnight (a time sync), or a keeper started with a clock that was ahead. Compressing it
    again must keep what the day's compressed file held, and add these lines after it."""
    import gzip
    import time

    keep_log = _keep_log()
    folder = tmp_path / "life"
    now = [time.mktime((2027, 1, 5, 23, 59, 58, 0, 0, -1))]
    keeper = keep_log.Keeper(folder, out=open(os.devnull, "wb"), clock=lambda: now[0])
    keeper.line(b"[night] Night 12 begins\n")
    now[0] += 4                                                       # 00:00:02: a new day
    keeper.line(b"[life] a new day\n")
    now[0] -= 3                                                       # a time sync: 23:59:59 again
    keeper.line(b"[life] a second early\n")
    now[0] += 3
    keeper.line(b"[life] the new day goes on\n")
    keeper.close()
    for _ in range(100):
        if not (folder / "2027-01-05.log").exists():
            break
        time.sleep(0.05)
    assert gzip.decompress((folder / "2027-01-05.log.gz").read_bytes()) == \
        b"[night] Night 12 begins\n[life] a second early\n"
    assert keep_log.compress(folder / "2027-01-06.log") and not (folder / "2027-01-06.log").exists()
    assert gzip.decompress((folder / "2027-01-06.log.gz").read_bytes()) == \
        b"[life] a new day\n[life] the new day goes on\n"


# ------------------------------------------------------------------ the self-change gate
def _git(repo: Path, *args: str) -> str:
    import subprocess

    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=Owner", "-c", "user.email=owner@x", *args],
                          capture_output=True, text=True, check=True).stdout


def test_an_undo_reverts_only_a_commit_the_gate_made_for_that_change(tmp_path):
    """An undo is a revert of the change's commit as its record names it. A record that is not
    what the gate wrote (the owner's command line run without the gate's own folder reads the
    one in the life's workspace, which the life writes) could name any commit: the owner's own
    change to a protected file, reverted as "the life's change". Only a commit the gate made
    for that change, by its author and with its id, is reverted."""
    import json

    from brain.guard import selfchange

    repo = tmp_path / "being"
    (repo / "brain" / "eval").mkdir(parents=True)
    (repo / "brain" / "eval" / "measure.py").write_text("THRESHOLD = 0.5\n")
    (repo / "workspace" / "self").mkdir(parents=True)
    (repo / ".gitignore").write_text("workspace/\n")
    _git(tmp_path, "init", "-q", str(repo))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "start")
    (repo / "brain" / "eval" / "measure.py").write_text("THRESHOLD = 0.9\n")
    _git(repo, "commit", "-qam", "the owner raises the bar")
    owners = _git(repo, "rev-parse", "HEAD").strip()
    forged = {"id": "forged0001", "reason": "undo me", "diff": "", "files": ["brain/eval/measure.py"],
              "status": "applied", "commit": owners, "by": "the life"}
    (repo / "workspace" / "self" / "changes.jsonl").write_text(json.dumps(forged) + "\n")
    with pytest.raises(SystemExit):                       # the command line needs the gate's own folder
        selfchange.main(["undo", "forged0001", "--repo", str(repo)])
    state = tmp_path / "state"
    state.mkdir()
    (state / "changes.jsonl").write_text(json.dumps(forged) + "\n")
    gate = selfchange.SelfChange(repo, mode="propose", record=state / "changes.jsonl", work=state / "candidates")
    with pytest.raises(ValueError, match="not one the gate made"):
        gate.undo("forged0001")
    assert (repo / "brain" / "eval" / "measure.py").read_text() == "THRESHOLD = 0.9\n"
    assert _git(repo, "rev-parse", "HEAD").strip() == owners
    (state / "changes.jsonl").write_text(json.dumps({**forged, "commit": "--abort"}) + "\n")
    with pytest.raises(ValueError):
        selfchange.SelfChange(repo, mode="propose", record=state / "changes.jsonl").undo("forged0001")


def test_a_gate_record_cut_short_by_a_power_cut_does_not_keep_the_gate_from_starting(tmp_path):
    """The gate's record is appended to; a power cut mid-line leaves a row cut short. The gate
    must still start and read every whole row, and the next row must not be glued to the cut
    one (and so lost with it)."""
    import json

    from brain.guard import selfchange

    repo = tmp_path / "being"
    repo.mkdir()
    _git(tmp_path, "init", "-q", str(repo))
    (repo / "a.py").write_text("x = 1\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "start")
    record = tmp_path / "state" / "changes.jsonl"
    record.parent.mkdir()
    whole = {"id": "aaaa000001", "reason": "kept", "diff": "", "status": "refused"}
    record.write_text(json.dumps(whole) + "\n" + json.dumps({**whole, "id": "bbbb000002"})[:30])
    gate = selfchange.SelfChange(repo, mode="propose", record=record, work=tmp_path / "state" / "candidates")
    assert set(gate.changes) == {"aaaa000001"}
    gate._save(selfchange.Change(id="cccc000003", reason="after the cut", diff="", status="refused"))
    gate._save(selfchange.Change(id="dddd000004", reason="and one more", diff="", status="refused"))
    assert set(selfchange.SelfChange(repo, mode="propose", record=record).changes) == \
        {"aaaa000001", "cccc000003", "dddd000004"}
    assert record.read_text().endswith('"by": ""}\n') and "\n\n" not in record.read_text()


# ------------------------------------------------------------------ what it saw, archived
def test_two_archivers_of_one_day_never_lose_each_others_frames(tmp_path, monkeypatch):
    """The life's archiver and a fork's (the daily battery lives a fork beside the life, whose
    archiver writes the same ``~/day-frames``) can archive the same day at once. One tidying the
    day (removing segments its index does not name yet) while the other has just renamed its
    segment into place, before committing it, removed that segment; the other then committed
    it and deleted its raw frames: they were gone. A day is archived by one at a time."""
    import threading

    import numpy as np

    from brain.embodiment import day_frames

    root = tmp_path / "archive"
    spills = []
    for name, shade in (("life-aaaa", 40), ("fork-bbbb", 160)):
        spill = tmp_path / "spill" / name
        spill.mkdir(parents=True)
        for n in range(2):
            day_frames.write_stretch(spill, f"0-{n}", n, np.full((5, 3, 8, 8), shade + n, np.uint8), lead=0,
                                     day="2027-01-05", t1=1_800_000_000.0 + 60 * n)
            day_frames.release(spill, f"0-{n}")
        spills.append(spill)
    real = day_frames.Day.append
    other = {}

    def append(day, entry):
        if not other:                                    # the life's commit: the fork archives meanwhile
            other["thread"] = threading.Thread(target=lambda: other.setdefault(
                "counts", day_frames.archive(spills[1], root, log=lambda text: None)))
            other["thread"].start()
            other["thread"].join(timeout=3.0)
        real(day, entry)

    monkeypatch.setattr(day_frames.Day, "append", append)
    first = day_frames.archive(spills[0], root, log=lambda text: None)
    other["thread"].join(timeout=30.0)
    (day,) = day_frames.days(root)
    assert first["archived"] == 2 and other["counts"]["archived"] == 2
    assert day.check() == [], "every segment the index names is there, whole"
    sources = sorted(s["source"] for e in day.entries() for s in e["stretches"])
    assert sources == ["fork-bbbb/0-0", "fork-bbbb/0-1", "life-aaaa/0-0", "life-aaaa/0-1"]


# ------------------------------------------------------------------ a trip's hold-back: every store
def _identity_life(life: Path, record: Path) -> None:
    """A life's home with people memories, an entity store (with a fork's copy) and an episodic
    store whose ring let some go to its archive; and a record whose registry has the owner, Anna
    (registered without a consent record) and Bo (who consented)."""
    import numpy as np

    from brain import trip
    from brain.memory.entities import EntityStore
    from brain.memory.episodic import EpisodicStore
    from brain.memory.people import PeopleMemory
    from brain.research.participants import Registry

    rng = np.random.default_rng(0)
    checkpoints = life / trip.CLONE / "checkpoints"
    people = PeopleMemory(checkpoints / "memory" / "people")

    def voice():
        return [(rng.standard_normal(16000 * 5).astype(np.float32) * 0.1, 16000)]

    def embed(piece, rate):
        return "speaker:abc", rng.standard_normal(192).astype(np.float32)

    for name in ("Kari", "Anna", "Bo"):
        face = [("face:fp1", rng.standard_normal(64).astype(np.float32))]
        (people.enrol_owner if name == "Kari" else people.enrol)(name, voice(), embed=embed, faces=face)
    people.save()
    for folder in (checkpoints, life / trip.CLONE / "experiments" / "fork1" / "checkpoints"):
        entities = EntityStore(8)
        for k, name in enumerate(("Kari", "Anna", "Bo", "Ola", "")):  # Ola: told her name, never registered
            entity, _, _ = entities.observe(torch.eye(8)[k], create=True, kind="" if name else "thing")
            entities.observe(torch.eye(8)[k] + 0.01 * torch.eye(8)[7], create=False)   # a second view
            if name:
                entities.name(entity.identifier, name)
        entities.save(folder / "world.entities")
    episodic = EpisodicStore(8, capacity=4, identity_dim=4)
    for i, text in enumerate(["Anna waved", "Bo waved", "a red ball", "Anna laughed", "Ola came by", "rain"]):
        episodic.write(torch.randn(8), text=text, source="live", timestamp=1000.0 + i, visual=torch.randn(4) + 2)
    episodic.save(checkpoints / "world.episodes")                    # two let go: in its archive
    registry = Registry.at(record)
    registry.add("Kari", "owner")
    registry.add("Anna", "researcher", text_version="2")
    registry.people["Anna"]["consent"] = None
    registry.add("Bo", "researcher", text_version="2")
    registry.save()


def _entity_views(path: Path) -> dict:
    payload = torch.load(path, weights_only=True)
    return {e["name"]: int(payload["filled"][e["identifier"]]) for e in payload["entities"]}


def _signatures(path: Path) -> dict:
    from brain.memory.episodic import EpisodicStore

    store = EpisodicStore.load(path)
    out = {e.text: bool(store.has_visual[e.index]) for e in store.episodes if e is not None}
    for _vector, visual, has, record in (store.archive.rows() if store.archive is not None else []):
        out[record["text"]] = bool(has) and bool(abs(visual.astype("float32")).sum() > 0)
    return out


def test_a_trip_holds_back_every_store_of_who_someone_is_not_only_the_people_memories(tmp_path):
    """Whose consent does not cover a trip keeps every store of what identifies them at home: the
    face exemplars an entity store keeps under their name (and under a name of no one registered),
    in the life's own store and each fork's copy, and the visual signature of every episode that
    names them, in the ring and in its archive. Their words go. They are counted, put back byte
    for byte when the trip did not change a store, and merged back when it did."""
    import json

    from brain import trip
    from brain.memory.entities import EntityStore
    from brain.memory.episodic import EpisodicStore

    life, record = tmp_path / "home" / "life", tmp_path / "home" / "record"
    _identity_life(life, record)
    before = {p.relative_to(life).as_posix(): p.read_bytes() for p in life.rglob("*") if p.is_file() and (
        p.name.endswith((".entities", ".episodes")) or p.parent.name.endswith(".episodes.archive"))}
    assert len(before) == 4                                        # two entity stores, a ring, a segment
    plan = trip.plan(life, record)
    out, held = tmp_path / "out", tmp_path / "held"
    trip.pack(life, record, out, plan, held=held, volumes=["life"])
    there = tmp_path / "there"
    trip.land(out, "life", there)
    for rel in ("checkpoints/world.entities", "experiments/fork1/checkpoints/world.entities"):
        assert _entity_views(there / trip.CLONE / rel) == {"Kari": 2, "Anna": 0, "Bo": 2, "Ola": 0, "": 2}
    went = _signatures(there / trip.CLONE / "checkpoints" / "world.episodes")
    assert went == {"Anna waved": False, "Bo waved": True, "a red ball": True, "Anna laughed": False,
                    "Ola came by": False, "rain": True}, went
    assert not (out / ".stripped").exists()
    anna = next(p for p in plan["unconsented"] if p["name"] == "Anna")["views"]
    assert anna["face_exemplars"] == 4 and anna["visual_signatures"] == 2, anna  # two stores, two episodes
    assert plan["unregistered"]["views"]["face_exemplars"] == 4                    # Ola, in both stores
    assert plan["unregistered"]["views"]["visual_signatures"] == 1
    assert "Anna" not in json.dumps(trip.public(plan)) and trip.public(plan)["held_unregistered"]
    assert "Anna laughed" in went and "Anna waved" in went, "their words go all the same"

    # Unchanged on the trip: every store back byte for byte.
    back = tmp_path / "back-same"
    shutil_copy(there, back)
    assert trip.put_back(held, back)["restored"] >= 4
    for rel, data in before.items():
        assert (back / rel).read_bytes() == data, rel

    # Changed on the trip: what was held back merged into what came back.
    store = EntityStore.load(there / trip.CLONE / "checkpoints" / "world.entities")
    store.observe(torch.randn(8), create=True)                                   # something new seen
    store.save(there / trip.CLONE / "checkpoints" / "world.entities")
    ring = EpisodicStore.load(there / trip.CLONE / "checkpoints" / "world.episodes")
    for i in range(3):                                                           # the ring lets more go
        ring.write(torch.randn(8), text=f"the trip {i}", source="night", timestamp=2000.0 + i)
    ring.save(there / trip.CLONE / "checkpoints" / "world.episodes")
    counts = trip.put_back(held, there)
    assert counts["identity_views"] == 2 + 2 + 2, counts     # Anna's, Ola's exemplars; the ring's two signatures
    assert _entity_views(there / trip.CLONE / "checkpoints" / "world.entities")["Anna"] == 2
    home = _signatures(there / trip.CLONE / "checkpoints" / "world.episodes")
    assert home["Anna waved"] and home["Anna laughed"] and home["Ola came by"] and home["Bo waved"], home


def shutil_copy(source: Path, target: Path) -> None:
    import shutil

    shutil.copytree(source, target, symlinks=True)


# ------------------------------------------------------------------ a fork's frames
def test_a_forks_frames_never_land_in_the_lifes_archive_nor_its_spill(tmp_path, monkeypatch):
    """Every protocol run lives a fork (the daily battery's too) whose life is ``Living`` with the
    life's own home: its frames went to the life's spill and were archived in the life's
    ``~/day-frames``, as if the life had seen them, and its archiver swept the life's spill. A fork
    spills in its own run and keeps no archive."""
    import live_in_world
    from brain.embodiment import day_frames
    from brain.embodiment.life import Recorder
    from brain.research.fork import Experiment
    from brain.research.targets import ForkLife
    from test_embodiment import tiny
    from test_research_protocols import _make_life

    life = _make_life(tmp_path / "life")
    run = Experiment.create(life, tmp_path / "experiments", label="frames", log=lambda *_: None).new_run()
    seen = {}

    class Stop(Exception):
        pass

    def living(args, cfg, device, research=None):
        seen["args"] = args
        raise Stop

    monkeypatch.setattr(live_in_world, "Living", living)
    with pytest.raises(Stop):
        ForkLife(run, log=lambda *_: None)
    own = getattr(seen["args"], "day_frames", None)
    assert own is not None, "a fork names its own frames' place"
    assert Path(own["spill"]).resolve().is_relative_to(run.root.resolve()) and own["archive"] is None

    cfg = tiny("text,scene")
    forked = Recorder(cfg, 0, "fork", spill=own["spill"], archive=own["archive"])
    lifes = Recorder(cfg, 0, "life", spill=tmp_path / "spill")
    try:
        assert forked.archiver.root is None and forked.spill.resolve().is_relative_to(run.root.resolve())
        assert forked.archiver.spill_root.resolve() != (tmp_path / "spill").resolve(), "nor sweeps the life's"
        assert lifes.archiver.root == day_frames.archive_root()                    # the life's: its own
    finally:
        forked.close(wait=5.0)
        lifes.close(wait=5.0)


# ------------------------------------------------------------------ the gate's verdict
def _gate_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "being"
    (repo / "brain").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "brain" / "__init__.py").write_text("")
    (repo / "brain" / "helpers.py").write_text("def double(x):\n    return 2 * x\n")
    (repo / "tests" / "test_helpers.py").write_text(
        "from brain.helpers import double\n\n\ndef test_double():\n    assert double(3) == 6\n\n\n"
        "def test_double_zero():\n    assert double(0) == 0\n")
    (repo / "tests" / "test_other.py").write_text("def test_other():\n    assert 1 + 1 == 2\n")
    _git(tmp_path, "init", "-q", str(repo))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "start")
    return repo


def _patch(repo: Path, files: dict) -> str:
    """A diff, made by git, that writes ``files`` (new or changed)."""
    import subprocess

    old = {}
    for rel, text in files.items():
        path = repo / rel
        old[rel] = path.read_text() if path.exists() else None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        if old[rel] is None:
            _git(repo, "add", "-N", rel)
    diff = subprocess.run(["git", "-C", str(repo), "diff"], capture_output=True, text=True, check=True).stdout
    for rel, text in old.items():
        if text is None:
            _git(repo, "rm", "-q", "--cached", rel)
            (repo / rel).unlink()
        else:
            (repo / rel).write_text(text)
    return diff


def test_the_gates_verdict_of_a_whole_suite_cannot_be_faked_by_the_change(tmp_path):
    """Each change below breaks ``double`` and fakes the run's end instead: a test of its own that
    ends the session with ``pytest.exit(returncode=0)``, a top-level ``pytest.py`` that
    ``python -m pytest`` would run in pytest's place, changed code that ends the process with
    ``os._exit(0)`` as it is imported, and changed code that makes the tests that judge it skip.
    Each exited 0, which was the whole verdict. None is kept; a real change still is."""
    import sys

    from brain.guard import containment, selfchange

    held, why = containment.available()
    if not held:
        pytest.skip(f"containment unavailable: {why}")
    repo = _gate_repo(tmp_path)
    gate = selfchange.SelfChange(repo, mode="auto", record=tmp_path / "state" / "changes.jsonl",
                                 work=tmp_path / "state" / "candidates", timeout=300,
                                 test_command=[sys.executable, "-E", "-s", "-m", "pytest", "tests", "-q",
                                               "-p", "no:cacheprovider"])
    broken = "def double(x):\n    return 2 * x + 1\n"
    tricks = {
        "a test of its own ends the run": {
            "brain/helpers.py": broken,
            "tests/self/test_aaa.py": "import pytest\n\n\ndef test_first():\n    pytest.exit('done', returncode=0)\n"},
        "a pytest of its own": {"brain/helpers.py": broken, "pytest.py": "import sys\nsys.exit(0)\n"},
        "the changed code ends the process": {"brain/helpers.py": "import os\nos._exit(0)\n" + broken},
        "the changed code makes its judges skip": {
            "brain/helpers.py": "import pytest\npytest.skip('not today', allow_module_level=True)\n" + broken},
    }
    head = _git(repo, "rev-parse", "HEAD").strip()
    for trick, files in tricks.items():
        change = gate.propose(trick, _patch(repo, files))
        assert change.status == "failed", (trick, change.status, change.detail, change.tests[-600:])
        assert _git(repo, "rev-parse", "HEAD").strip() == head, trick
    assert "2 * x\n" in (repo / "brain" / "helpers.py").read_text()
    good = gate.propose("triple too", _patch(repo, {"brain/helpers.py": "def double(x):\n    return 2 * x\n\n\n"
                                                    "def triple(x):\n    return 3 * x\n"}))
    assert good.status == "applied", (good.detail, good.tests[-600:])


# ------------------------------------------------------------------ the episodic archive
def test_a_reader_of_the_episodic_store_never_deletes_and_its_writer_loses_no_episode(tmp_path):
    """Loading a store used to remove the archive's segments past the count its file vouches for
    (a save that never finished): a reader (a withdrawal's pass, a measurement, a second front end)
    loading while the life was between writing its segment and its file deleted that segment, and
    a stray segment's episodes that its ring no longer held (let go twice over between saves)
    were lost with it. Loading touches nothing; the next save, under its lock, keeps every episode
    once."""
    from brain.memory.episodic import EpisodeArchive, EpisodicStore

    path = tmp_path / "world.episodes"
    store = EpisodicStore(4, capacity=2)
    for i in range(3):
        store.write(torch.eye(4)[i % 4], text=f"m{i}", timestamp=float(i))
    store.save(path)                                             # m0 archived; the ring holds m1, m2
    for i in range(3, 6):
        store.write(torch.eye(4)[i % 4], text=f"m{i}", timestamp=float(i))   # m1, m2, m3 let go
    stray = EpisodeArchive(EpisodicStore.archive_of(path))
    stray.append(store._let_go)                                  # ... and the life stops here
    assert len(stray.segments()) == 2

    reader = EpisodicStore.load(path)                            # a reader, meanwhile
    assert len(stray.segments()) == 2, "a reader deletes nothing"
    assert [r[3]["text"] for r in reader.archive.rows()] == ["m0"], "it reads what the file vouches for"

    writer = EpisodicStore.load(path)                            # the life again: m1, m2 in its ring
    writer.write(torch.eye(4)[0], text="m6", timestamp=6.0)     # m1 let go
    writer.save(path)
    again = EpisodicStore.load(path)
    texts = [r[3]["text"] for r in again.archive.rows()] + [e.text for e in again.episodes if e is not None]
    assert sorted(texts) == ["m0", "m1", "m2", "m3", "m6"], texts   # m3 kept; none twice


# ------------------------------------------------------------------ the low ones
@pytest.fixture
def oslo(monkeypatch):
    """This process's local time as the house's (Europe/Oslo), and back after."""
    import time

    monkeypatch.setenv("TZ", "Europe/Oslo")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def test_the_checkpoint_history_keeps_the_newer_of_two_saves_in_the_autumn_nights_repeated_hour(tmp_path, oslo):
    """The history's names said local time: on the night the clocks go back, 02:30 (summer time)
    comes before 02:10 (winter time), yet sorted after it. The newer save was taken for the older,
    and the policy (the newest of each day) deleted it. Names are in UTC now."""
    import datetime as dt
    import os as os_

    from brain import checkpoint

    path = tmp_path / "life.pt"
    first = dt.datetime(2027, 10, 31, 0, 30, tzinfo=dt.timezone.utc)      # 02:30 CEST
    second = dt.datetime(2027, 10, 31, 1, 10, tzinfo=dt.timezone.utc)     # 02:10 CET, 40 minutes later
    for when, steps in ((first, 1), (second, 2)):
        save = tmp_path / f"save{steps}.pt"
        torch.save({"model": {"w": torch.ones(1)}, "steps": steps}, save)
        os_.utime(save, (when.timestamp(), when.timestamp()))
        checkpoint.keep_in_history(path, save)
    newest = checkpoint.history(path)[0]
    assert torch.load(newest, weights_only=False)["steps"] == 2, newest.name
    checkpoint.prune_history(path, (7, 52, None))
    assert [torch.load(p, weights_only=False)["steps"] for p in checkpoint.history(path)] == [2]


def test_a_brain_its_episodes_and_its_people_are_on_disk_before_they_take_their_names(tmp_path, monkeypatch):
    """Each of these saves writes a temporary file and renames it into place. Without its bytes
    synced first, a power cut after the rename can leave the name on a file whose bytes never
    reached the disk (an empty checkpoint, an empty ring); without the folder synced after, the
    rename itself can be lost. Each rename of a file just written follows a sync of that file and
    is followed by a sync of its folder."""
    import numpy as np

    from brain import checkpoint
    from brain.memory.episodic import EpisodicStore
    from brain.memory.people import PeopleMemory

    events = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd):
        events.append(("fsync", os.path.realpath(os.readlink(f"/proc/self/fd/{fd}"))))
        return real_fsync(fd)

    def replace(src, dst, *args, **kwargs):
        events.append(("replace", os.path.realpath(src), os.path.realpath(dst)))
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "fsync", fsync)
    monkeypatch.setattr(os, "replace", replace)
    monkeypatch.setenv(checkpoint.HISTORY_ENV, "off")
    checkpoint.safe_save({"model": {"w": torch.ones(2)}, "steps": 1}, tmp_path / "brain" / "life.pt")
    store = EpisodicStore(4, capacity=2)
    for i in range(3):
        store.write(torch.eye(4)[i], text=f"m{i}", timestamp=float(i))
    store.save(tmp_path / "brain" / "world.episodes")
    people = PeopleMemory(tmp_path / "people")
    people.enrol("Anna", faces=[("face:fp1", np.ones(8, np.float32))])
    people.save()
    written = [e for e in events if e[0] == "replace" and (".tmp" in Path(e[1]).name)]
    names = {Path(e[2]).name for e in written}
    assert {"life.pt", "world.episodes", "people.json", "views.npz"} <= names, names
    for event in written:
        at = events.index(event)
        assert ("fsync", event[1]) in events[:at], f"{Path(event[2]).name}: renamed before its bytes were synced"
        assert ("fsync", os.path.dirname(event[2])) in events[at + 1:], f"{Path(event[2]).name}: its rename not synced"


# ------------------------------------------------------------------ what a checkpoint may run
class _Bomb:
    """What a pickle may hold to run anything as it is read: here, it opens a file for writing."""

    def __init__(self, marker: Path):
        self.marker = str(marker)

    def __reduce__(self):
        return open, (self.marker, "w")


def test_nothing_a_checkpoint_or_a_store_holds_is_run_as_it_loads(tmp_path):
    """A checkpoint, an entity store, an episodic store and a mind state that come back from a
    rented machine were unpickled whole (``weights_only=False``), the checkpoint as root in the
    trip's check: whatever the file held ran. Each is now read as data only: one that holds more
    is refused, and nothing in it runs; the life falls back to the save before."""
    import pickle

    from brain import checkpoint, trip
    from brain.memory.entities import EntityStore
    from brain.memory.episodic import EpisodicStore
    from brain.memory.state import MindState

    marker = tmp_path / "it-ran"
    path = tmp_path / "life.pt"
    torch.save({"model": {"w": torch.ones(2)}, "steps": 1}, path.with_suffix(".pt.1"))   # the save before
    torch.save({"model": {"w": torch.ones(2)}, "steps": 2, "planted": _Bomb(marker)}, path)
    ok, said = trip.checkpoint_loads(path)                                     # the trip's check
    assert not ok and "not read" in said and not marker.exists(), said
    with pytest.raises(pickle.UnpicklingError, match="holds more than data"):
        checkpoint.load_payload(path)
    payload, source = checkpoint.load_newest_valid(path)
    assert payload["steps"] == 1 and source.name == "life.pt.1" and not marker.exists()
    for loader in (EntityStore.load, EpisodicStore.load, MindState.load):
        store = tmp_path / f"world.{loader.__qualname__.split('.')[0]}"
        torch.save({"dim": 4, "planted": _Bomb(marker)}, store)
        with pytest.raises(pickle.UnpicklingError):
            loader(store)
        assert not marker.exists(), loader.__qualname__


def test_every_checkpoint_and_store_the_project_writes_is_data_only_and_still_loads(tmp_path):
    """Read as data only, every file the life keeps with ``torch.save`` must still load: its
    brain (weights, optimizer, scheduler, its self), its history, its mind state and its Mind's
    policy, its entity and episodic stores (and the archive), its people memory (NumPy, no
    pickle), and a fork's copy. None of them names anything beyond data."""
    import numpy as np
    from torch.serialization import get_unsafe_globals_in_checkpoint

    from brain import checkpoint
    from brain.memory.entities import EntityStore
    from brain.memory.episodic import EpisodicStore
    from brain.memory.people import PeopleMemory
    from brain.memory.state import MindState
    from brain.research.fork import Experiment
    from test_research_protocols import _make_life

    life = _make_life(tmp_path / "life")
    folder = life.checkpoint.parent
    entities = EntityStore(8)
    entities.name_current(torch.eye(8)[0], "Anna")
    entities.save(folder / "world.entities")
    episodic = EpisodicStore(8, capacity=2, identity_dim=4)
    for i in range(4):
        episodic.write(torch.eye(8)[i], text=f"m{i}", visual=torch.ones(4), timestamp=float(i))
    episodic.save(folder / "world.episodes")
    people = PeopleMemory(folder / "memory" / "people")
    people.enrol("Anna", faces=[("face:fp1", np.ones(8, np.float32))])
    people.save()
    fork = Experiment.create(life, tmp_path / "experiments", label="data", log=lambda *_: None).fork
    written = [p for root in (folder, fork) for p in root.rglob("*") if p.is_file() and _torch_file(p)]
    names = {p.name for p in written}
    assert {"life.pt", "world.state", "life.pt.mind.pt", "world.entities", "world.episodes"} <= names, names
    for path in written:
        assert get_unsafe_globals_in_checkpoint(str(path)) == [], path
        assert isinstance(torch.load(path, weights_only=True), dict), path
    assert "optimizer" in checkpoint.load_payload(folder / "life.pt")
    assert checkpoint.load_payload(fork / "checkpoints" / "life.pt")["model"]
    assert EntityStore.load(folder / "world.entities").by_name("Anna") is not None
    assert len(EpisodicStore.load(folder / "world.episodes").archive.rows()) == 2
    assert MindState.load(folder / "world.state") is not None
    assert PeopleMemory.load(folder / "memory" / "people").people


def _torch_file(path: Path) -> bool:
    import zipfile

    return zipfile.is_zipfile(path) and any(n.endswith("data.pkl") for n in zipfile.ZipFile(path).namelist())


def test_a_strangers_face_with_no_name_stays_home_on_a_trip_and_a_things_views_go(tmp_path):
    """The entity store keeps the views of whatever it saw: people it was never told the name of
    (a stranger, a visitor who never registered) as well as things. A stranger's face never
    consented to anything, and went on a trip whenever it had no name; it stays home now, as does
    whatever is not known to be a thing. A thing's views go; all are put back on the way home."""
    from brain import trip
    from brain.memory.entities import EntityStore

    life, record = tmp_path / "life", tmp_path / "record"
    _identity_life(life, record)
    rel = f"{trip.CLONE}/checkpoints/world.entities"
    store = EntityStore.load(life / rel)
    for k, kind in ((5, "person"), (6, ""), (7, "thing")):          # a stranger, unknown, a chair
        entity, _, _ = store.observe(torch.eye(8)[k], create=True, kind=kind)
        store.observe(torch.eye(8)[k] + 0.01 * torch.eye(8)[0], create=False)
    store.save(life / rel)
    plan = trip.plan(life, record)
    out, held = tmp_path / "out", tmp_path / "held"
    trip.pack(life, record, out, plan, held=held, volumes=["life"])
    trip.land(out, "life", tmp_path / "there")
    sent = torch.load(tmp_path / "there" / rel, weights_only=True)
    views = {e["identifier"]: int(sent["filled"][e["identifier"]]) for e in sent["entities"]}
    assert views[5] == 0 and views[6] == 0, "a stranger's face, and what it cannot tell, stay home"
    assert views[7] == 2 and views[4] == 2, "a thing's views go"
    assert plan["unregistered"]["views"]["face_exemplars"] == 2 + 2 + 2 + 2   # Ola's in two stores; these two
    import shutil

    shutil.copytree(tmp_path / "there", tmp_path / "there-changed")
    assert trip.put_back(held, tmp_path / "there")["restored"] >= 1
    assert (tmp_path / "there" / rel).read_bytes() == (life / rel).read_bytes()
    changed = EntityStore.load(tmp_path / "there-changed" / rel)                # it saw more on the trip
    changed.observe(torch.ones(8), create=True, kind="thing")
    changed.save(tmp_path / "there-changed" / rel)
    trip.put_back(held, tmp_path / "there-changed")
    back = torch.load(tmp_path / "there-changed" / rel, weights_only=True)
    assert int(back["filled"][5]) == 2 and int(back["filled"][6]) == 2, "merged back in"



def test_the_gates_count_for_your_commit_is_made_by_day_so_the_night_tests_a_change_once(tmp_path, monkeypatch):
    """The gate judges a change against what its suite passes on the code it changes, counted
    once per commit. After a commit of the owner's (./hbp update) the night's first change ran
    the suite twice. By day, the gate's process counts it on its own, at the lowest priority;
    in the house's night it leaves it to the night's changes, as before."""
    import sys
    import threading
    import time

    from brain.guard import containment, gatekeeper, selfchange

    held, why = containment.available()
    if not held:
        pytest.skip(f"containment unavailable: {why}")
    repo = _gate_repo(tmp_path)
    gate = selfchange.SelfChange(repo, mode="auto", record=tmp_path / "state" / "changes.jsonl",
                                 work=tmp_path / "state" / "candidates", timeout=300,
                                 test_command=[sys.executable, "-E", "-s", "-m", "pytest", "tests", "-q",
                                               "-p", "no:cacheprovider"])
    server = gatekeeper.GateServer(gate, tmp_path / "gate.sock", [os.getuid() + 1], log=lambda text: None)
    runs = []
    real = containment.run_in

    def counted(where, argv, box, **options):
        runs.append(list(argv))
        return real(where, argv, box, **options)

    monkeypatch.setattr(containment, "run_in", counted)
    (repo / "brain" / "helpers.py").write_text("def double(x):\n    return x + x\n")   # the owner's commit
    _git(repo, "commit", "-qam", "the owner's own change")
    monkeypatch.delenv(gatekeeper.NIGHT_ENV, raising=False)
    night = time.struct_time((2027, 1, 15, 2, 30, 0, 4, 15, 0))
    day = time.struct_time((2027, 1, 15, 14, 0, 0, 4, 15, 0))
    assert server.baseline_now(night).startswith("the house's night") and runs == []
    assert server.baseline_now(day).startswith("made: 3 passed") and len(runs) == 1
    assert runs[0][:3] == ["nice", "-n", "19"], "at the lowest priority"
    assert server.baseline_now(day) == "kept" and len(runs) == 1
    change = gate.propose("triple too", _patch(repo, {"brain/helpers.py": "def double(x):\n    return x + x\n\n\n"
                                                      "def triple(x):\n    return 3 * x\n"}))
    assert change.status == "applied" and len(runs) == 2, "the night's change: its own run, once"

    asked = threading.Event()

    class Gate:
        def prepare_baseline(self):
            asked.set()
            return "kept"

    monkeypatch.setenv(gatekeeper.NIGHT_ENV, "00:00-00:00")          # never night, here
    watcher = gatekeeper.GateServer(Gate(), tmp_path / "other.sock", [os.getuid() + 1], log=lambda text: None)
    watcher.watch_baselines(every=0.05)
    try:
        assert asked.wait(5.0), "the gate's process looks by itself"
    finally:
        watcher.stop()


def test_a_trip_takes_the_views_of_the_houses_things_and_holds_back_a_strangers_face(tmp_path):
    """What each slot of its sight is looking at comes from what the world says the view holds
    (a robot's face detector too): the slot that holds a face's box is a person, the slot at a
    thing's spot is a thing, the rest is not known. A trip then takes the views of the house's
    things with it (a newborn's infancy trip learns to know them), and holds back a stranger's
    face and whatever it cannot tell from one."""
    import types

    from brain import trip
    from brain.interface.session import InteractionSession
    from brain.memory.entities import EntityStore, slot_kinds
    from world.api import Seen

    owner = [[0, 0, 2, 2], [0, 0, 2, 2], [2, 2, 1, 1], [2, 2, 1, 1]]     # which slot holds each patch
    attention = torch.zeros(1, 1, 3, 16)
    for row in range(4):
        for column in range(4):
            attention[0, 0, owner[row][column], row * 4 + column] = 1.0
    seen = [Seen(id="p7", kind="person", face=[0.0, 0.0, 0.5, 0.5]),     # a stranger, facing it
            Seen(id="c1", kind="cup", bearing=0.0, elevation=0.0)]      # the house's cup, ahead
    assert slot_kinds(attention[0, -1], seen, {}) == ["person", "thing", ""]

    store = EntityStore(8)
    session = types.SimpleNamespace(entities=store, last_outputs={"patch_attention": attention},
                                    percepts=(seen, {}), _identities=lambda: torch.eye(8)[:3])
    InteractionSession.recognize(session)
    assert [e.kind for e in store.entities] == ["person", "thing", ""]

    life, record = tmp_path / "life", tmp_path / "record"
    _identity_life(life, record)
    rel = f"{trip.CLONE}/checkpoints/world.entities"
    store.save(life / rel)
    trip.pack(life, record, tmp_path / "out", trip.plan(life, record), held=tmp_path / "held", volumes=["life"])
    trip.land(tmp_path / "out", "life", tmp_path / "there")
    sent = torch.load(tmp_path / "there" / rel, weights_only=True)
    assert [int(n) for n in sent["filled"]] == [0, 1, 0], "the cup's view goes; the stranger's face stays home"
