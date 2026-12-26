"""Forks: copied once and only what a fork needs, gone once their rows are safe, kept only
when asked; and of the life as it is now, when the running life saves for them.

* a fork's copy of the checkpoint has no optimizer state or EMA target (unless its
  protocol trains), keeps the checkpoint's time, and leaves the logs and the night's
  ring out; a fork made for one run gives that run its copy, not a second one;
* when the run ends and its rows are safe the copy is deleted and its record stays; when
  they are not (the record's writer did not take them) the copy stays until ``prune``;
* a kept fork's runs share by a hard link only what the forked life never writes in place,
  made read-only in ``fork/``: a run that lives and saves leaves ``fork/`` byte for byte;
  the life's own files are never linked;
* a fork made after the running life saved on request knows its day so far; one made
  without asking is of its last save, and its rows say which.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pytest
import torch

from brain.research import protocol as P
from brain.research.fork import TRAINING_STATE, Experiment, prune
from brain.research.record import rows, verify
from brain.research.targets import ForkTarget, life_snapshot
from test_research_protocols import TINY_BRAIN_WELFARE, Serving, _free_port, _make_life

VISIT = """
[protocol]
name = "a-visit"
version = "1"
description = "Someone says hello, and it lives a little."
learn = false

[[participants]]
name = "Anna"
role = "researcher"

[[steps]]
do = "begin"
title = "a visit"

[[steps]]
do = "say"
who = "Anna"
text = "hello there"
timeout = 2

[[steps]]
do = "wait"
ticks = 5

[[steps]]
do = "end"
"""


def _digest(folder: Path) -> dict:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


def _aged(home: Path):
    """A tiny life as a real one is after its nights: optimizer moments and an EMA target
    in its checkpoint, logs beside it (and a day of them rotated), its diary, the night
    trainer's episodic ring."""
    from brain.memory.episodic import EpisodicStore

    life = _make_life(home)
    checkpoint = life.checkpoint
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = payload["model"]
    payload["optimizer"] = {"state": {i: {"exp_avg": torch.ones_like(v.float()), "exp_avg_sq": torch.ones_like(v.float())}
                                      for i, v in enumerate(model.values()) if v.is_floating_point()},
                            "param_groups": [{"lr": 1e-3, "params": list(range(len(model)))}]}
    payload["target"] = {k: v.clone() for k, v in model.items()}
    torch.save(payload, checkpoint)
    for name in ("decisions.jsonl", "thoughts.jsonl", "decisions.jsonl.2027-01-05"):
        checkpoint.with_name(f"life.pt.{name}").write_text(json.dumps({"text": "x" * 500}) + "\n")
    checkpoint.with_name("life.pt.diary.jsonl").write_text(json.dumps({"day": "2027-01-05", "text": "a day"}) + "\n")
    ring = EpisodicStore(8, capacity=16)
    ring.write(torch.ones(8), text="a moment", source="live")
    ring.save(checkpoint.with_name("life.pt.episodes"))
    return life


def _target(experiment: Experiment, **options) -> ForkTarget:
    (experiment.research / "welfare.toml").write_text(TINY_BRAIN_WELFARE)
    return ForkTarget(experiment, log=lambda *_: None, **options)


def _run(target: ForkTarget):
    return P.run(P.parse(VISIT, "visit.toml", mode="fork"), target, confirm=P.auto_confirm, log=lambda *_: None)


# ------------------------------------------------------------------ copied once, only what it needs
def test_a_fork_copies_once_only_what_it_needs_and_goes_when_its_rows_are_safe(tmp_path):
    life = _aged(tmp_path / "life")
    experiments = tmp_path / "experiments"
    experiment = Experiment.create(life, experiments, label="once", log=lambda *_: None)
    copied = experiment.fork / "checkpoints"
    slim = torch.load(copied / "life.pt", map_location="cpu", weights_only=False)
    whole = torch.load(life.checkpoint, map_location="cpu", weights_only=False)
    assert not set(TRAINING_STATE) & set(slim) and set(TRAINING_STATE) <= set(whole)
    assert slim["model"].keys() == whole["model"].keys()
    assert all(torch.equal(slim["model"][k], v) for k, v in whole["model"].items())
    # As old as its source: the Mind restores its policy by comparing the two times.
    assert (copied / "life.pt").stat().st_mtime == life.checkpoint.stat().st_mtime
    names = {p.name for p in copied.iterdir()}
    assert {"life.pt.diary.jsonl", "life.pt.mind.pt", "life.pt.config.json"} <= names
    assert not names & {"life.pt.decisions.jsonl", "life.pt.thoughts.jsonl", "life.pt.decisions.jsonl.2027-01-05",
                        "life.pt.episodes", "life.pt.competence.jsonl", "life.pt.instruments.jsonl"}
    copy = experiment.info["copy"]
    assert copy["checkpoint_without"] == list(TRAINING_STATE)
    assert copy["bytes"] < copy["life_bytes"] / 2 and len(copy["left_out"]) >= 4
    # A protocol that trains the fork's brain gets the optimizer state too.
    trains = Experiment.create(life, experiments, label="trains", log=lambda *_: None, trains=True)
    assert "optimizer" in torch.load(trains.fork / "checkpoints" / "life.pt", weights_only=False)

    # Made for one run, it gives that run its copy: renamed, not copied again.
    weights = (copied / "life.pt").stat().st_ino
    run = experiment.new_run()
    assert not experiment.fork.exists() and run.checkpoint.stat().st_ino == weights
    assert experiment.running() == [1]

    # Run to its end: its rows are safe in its record, so the copy it lived in goes.
    fresh = Experiment.create(life, experiments, label="visit", log=lambda *_: None)
    target = _target(fresh)
    outcome = _run(target)
    assert outcome.session and not fresh.copies() and not (fresh.root / "runs").exists()
    summary = json.loads(fresh.summary_path.read_text())
    assert summary["freed_bytes"] > 0 and summary["runs"][0]["rows"] == verify(fresh.research).rows
    assert verify(fresh.research).ok and any(r["kind"] == "said" for r in rows(fresh.research))
    with pytest.raises(FileNotFoundError, match="no longer has its copy"):
        fresh.new_run()
    assert trains.kept and experiment.copies()      # the run's prune left one not begun and one running


def test_a_forks_copy_stays_until_its_rows_reach_the_research_side(tmp_path):
    life = _make_life(tmp_path / "life")
    experiments = tmp_path / "experiments"
    experiment = Experiment.create(life, experiments, label="unsent", log=lambda *_: None)
    target = _target(experiment, deposit_to=str(tmp_path / "no-writer.sock"))       # the writer is down
    _run(target)
    kept = experiment.copies()
    assert kept == [experiment.root / "runs" / "1"] and not experiment.running()
    assert "did not reach the research side" in json.loads(experiment.summary_path.read_text())["copy_kept"]
    assert prune(experiments, log=lambda *_: None) == [] and experiment.copies()   # not by the next run's prune
    assert prune(experiments, log=lambda *_: None, unsent=True) == [experiment.id]  # the owner frees it
    assert not experiment.copies() and verify(experiment.research).ok


# ------------------------------------------------------------------ kept forks
def test_a_kept_forks_runs_share_only_what_they_cannot_write_through(tmp_path):
    from brain.research.targets import ForkLife

    life = _make_life(tmp_path / "life")
    experiment = Experiment.create(life, tmp_path / "experiments", label="kept", keep=True, log=lambda *_: None)
    fork = experiment.fork
    as_made = _digest(fork)
    run = experiment.new_run()
    assert experiment.kept and run.root == experiment.root / "runs" / "1"

    def inode(path: Path):
        return path.stat().st_dev, path.stat().st_ino

    linked = sorted(str(p.relative_to(fork)) for p in fork.rglob("*")
                    if p.is_file() and inode(p) == inode(run.root / p.relative_to(fork)))
    assert linked == ["checkpoints/life.pt", "checkpoints/life.pt.mind.pt", "state/world.state"]
    for name in linked:                       # read-only: nothing writes through the link in place
        assert not (fork / name).stat().st_mode & 0o222
        if os.geteuid() != 0:                 # (root ignores the mode)
            with pytest.raises(PermissionError):
                open(run.root / name, "r+b").close()
    assert any(p.name == "rows.jsonl" for p in run.root.rglob("*"))                # the lifelog: copied
    life_files = {inode(p) for p in life.checkpoint.parent.rglob("*") if p.is_file()}
    assert not life_files & {inode(p) for p in experiment.root.rglob("*") if p.is_file()}   # the life: never

    # The forked life lives in the run, is spoken to, and saves: fork/ is as it was made.
    forked = ForkLife(run, log=lambda *_: None)
    try:
        forked.bring("Anna")
        forked.speak("Anna", "hello, it is Anna")
        forked.live(30, until=lambda: len(forked.living.replies) > 0)
        forked.living.save()
    finally:
        forked.close()
    assert _digest(fork) == as_made
    assert inode(run.root / "state" / "world.state") != inode(fork / "state" / "world.state")   # replaced
    assert _digest(run.root)["state/world.state"] != as_made["state/world.state"]


# ------------------------------------------------------------------ of the life as it is now
def test_a_fork_knows_the_lifes_day_when_the_running_life_saves_for_it(tmp_path):
    import live_in_world
    from brain.interface import create_app
    from brain.memory.state import MindState
    from brain.research.capture import research_token
    from brain.research.client import ResearchClient

    life = _make_life(tmp_path / "life")
    home = tmp_path / "life"
    experiments = tmp_path / "experiments"
    words = "my brother keeps bees behind the old mill"
    args = live_in_world.build_parser().parse_args([
        "--world", "inprocess", "--checkpoint", str(life.checkpoint), "--state", str(life.state),
        "--journal", str(life.journal), "--workspace", str(life.workspace), "--corpora", str(home / "corpora"),
        "--fast", "--self-change", "off"])
    living = live_in_world.Living(args, live_in_world.embodied_config(args), torch.device("cpu"))
    try:
        world, me = living.world, living.world.agent(living.being.name)
        world.join("Quill", "visitor")
        world.place_agent("Quill", me.x + 0.8, me.y, 3.14)
        world.say("Quill", words)
        living.until(lambda lived: any(h == words for _, h, _, _ in lived.replies), 40)
        assert any(t.text == words for t in living.session.state.transcript)
        assert not any(t.text == words for t in MindState.load(life.state).transcript)   # not saved yet

        def heard(experiment: Experiment) -> bool:
            state = MindState.load(experiment.fork / "state" / life.state.name)
            return any(t.text == words for t in state.transcript)

        # Not asked: the fork is of its last save, and says so.
        stale = Experiment.create(life, experiments, label="stale", log=lambda *_: None, snapshot=life_snapshot(None))
        assert not heard(stale) and stale.info["snapshot"]["how"] == "last save"
        # Asked through its research API (the token; its own machine): it saves between two ticks.
        app = create_app(session=living.session, mode="live", mind=living.mind, checkpoint=life.checkpoint,
                         research=living.research)
        with Serving(app) as served:
            client = ResearchClient(f"http://127.0.0.1:{served.port}", research_token(living.research.root))
            snapshot = life_snapshot(client, 30.0, log=lambda *_: None)
            again = life_snapshot(client, 30.0, log=lambda *_: None)       # moments later: the same save
        assert snapshot["how"] == "saved on request" and snapshot["saved"] and not snapshot["recent"]
        assert again["recent"] and again["saved"] == snapshot["saved"]
        fresh = Experiment.create(life, experiments, label="fresh", log=lambda *_: None, snapshot=snapshot)
        assert heard(fresh) and fresh.provenance()["snapshot"] == "saved on request"
        # A life that does not answer: its last save, and why.
        gone = life_snapshot(ResearchClient(f"http://127.0.0.1:{_free_port()}", "a-token", timeout=2), 2.0,
                             log=lambda *_: None)
        assert gone["how"] == "last save" and "did not answer" in gone["why"]
    finally:
        living.close()
    # The experiment's rows say how current its copy was.
    target = _target(fresh)
    _run(target)
    (row,) = [r for r in rows(fresh.research) if r["kind"] == "experiment"]
    assert row["data"]["snapshot"]["how"] == "saved on request" and row["data"]["keep"] is False
    (opened,) = [r for r in rows(fresh.research) if r["kind"] == "record.open"]
    assert opened["data"]["provenance"]["snapshot"] == "saved on request"


def test_a_save_is_asked_for_with_the_token_on_the_lifes_own_machine_only():
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from brain.research.service import mount

    token = "t" * 40
    auth = {"Authorization": f"Bearer {token}"}
    saved = []

    def served(capture):
        app = FastAPI()
        mount(app, capture, token=token)
        return (TestClient(app, client=("127.0.0.1", 50000)), TestClient(app, client=("192.168.1.20", 50000)),
                TestClient(app, client=("::ffff:127.0.0.1", 50000)))

    loopback, home, mapped = served(SimpleNamespace(save_life=lambda: saved.append(1)))
    assert loopback.post("/api/research/save", json={}).status_code == 401                 # the token
    assert home.post("/api/research/save", json={}, headers=auth).status_code == 403       # its own machine only
    first = loopback.post("/api/research/save", json={}, headers=auth).json()
    assert first["recent"] is False and first["saved"] and saved == [1]
    again = mapped.post("/api/research/save", json={}, headers=auth).json()
    assert again["recent"] is True and again["saved"] == first["saved"] and saved == [1]   # not again so soon
    loopback, _, _ = served(SimpleNamespace())                                             # not living here
    assert loopback.post("/api/research/save", json={}, headers=auth).status_code == 409

    def broken():
        raise OSError("disk full")
    loopback, _, _ = served(SimpleNamespace(save_life=broken))
    answer = loopback.post("/api/research/save", json={}, headers=auth)
    assert answer.status_code == 503 and "disk full" in answer.json()["error"]


def test_a_dead_run_whose_process_id_was_reused_is_seen_as_dead(tmp_path):
    """A run's ``.running`` marker names its process. A container started again numbers its
    processes afresh, so another process may hold that id now: the marker also says the
    machine's boot and when its process started, and a process that is not that one does
    not keep the run (and its copy of the life) counted as running."""
    import os
    import subprocess

    home = tmp_path / "e1"
    (home / "runs" / "1").mkdir(parents=True)
    (home / "experiment.json").write_text(json.dumps({"id": "e1"}))
    experiment = Experiment(home)
    marker = home / "runs" / "1" / ".running"
    other = subprocess.Popen(["sleep", "30"])              # the process that holds the id now
    try:
        try:
            boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
            stat = Path(f"/proc/{other.pid}/stat").read_text()
        except OSError:
            pytest.skip("no /proc here to tell one process from another")
        theirs = int(stat[stat.rindex(")") + 2:].split()[19])       # its start, in ticks since boot
        marker.write_text(json.dumps({"pid": other.pid, "boot": boot, "started": theirs - 1}))
        assert experiment.running() == []                   # the id is reused: the run is dead
        marker.write_text(json.dumps({"pid": other.pid, "boot": "another-boot", "started": theirs}))
        assert experiment.running() == []                   # the machine booted since
        marker.write_text(json.dumps({"pid": other.pid, "boot": boot, "started": theirs}))
        assert experiment.running() == [1]                  # the very process: running
    finally:
        other.kill()
        other.wait()
    marker.write_text(json.dumps({"pid": os.getpid(), "since": 0}))
    assert experiment.running() == [1]                      # a marker from before: by its id, as before
