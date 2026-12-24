"""The soak (``scripts/soak.py``, ``docs/soak.md``) and what it found.

* the stores a life saves are as big as what they hold, not as their capacity (a slice of a
  CPU tensor is a view, and ``torch.save`` writes a view's whole storage: ten episodes cost
  ``world.episodes`` 96 MB for a tiny brain, ~4.4 GB for the Spark's preset);
* a life that is closed lets go of its life memory: the lifelog's writer lock, its files and
  — through the voice listener — its whole brain, which a process living several lives
  (forks: the battery, protocols, studies) kept, one more each time;
* (``BRAIN_SLOW_TESTS=1``) one simulated day of the soak with everything on: infancy, the
  battery, the anchor, a research session through the API, a protocol on a fork, a
  withdrawal (stop, forget, restart), the night with self-change through the gate;
* the episodic and entity stores take memory as they fill, not when they are made (F).
"""

from __future__ import annotations

import fcntl
import gc
import json
import os
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from brain.embodiment.fake_world import FakeWorld
from test_embodiment import tiny

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ stores as big as they hold
def test_an_episodic_store_saves_only_what_it_holds(tmp_path):
    from brain.memory.episodic import EpisodicStore

    store = EpisodicStore(96, capacity=250_000, identity_dim=128)
    for i in range(10):
        store.write(torch.randn(96), text=f"moment {i}", visual=torch.randn(128) if i % 2 else None)
    path = tmp_path / "world.episodes"
    store.save(path)
    # 10 x (96 + 128) halves and the text; never the ring's 250k rows (~112 MB).
    assert path.stat().st_size < 200_000, path.stat().st_size
    again = EpisodicStore.load(path)
    assert len(again) == 10 and again.capacity == 250_000
    assert torch.equal(again.vectors[:10], store.vectors[:10])
    assert torch.equal(again.visual[:10], store.visual[:10])
    assert again.has_visual[:10].tolist() == [bool(i % 2) for i in range(10)]
    assert sorted(e.text for e in again.recent(10)) == sorted(f"moment {i}" for i in range(10))


def test_an_entity_store_saves_only_what_it_holds(tmp_path):
    from brain.memory import EntityStore

    torch.manual_seed(0)
    store = EntityStore(dim=128)                      # 4096 x 16 x 128 floats: 33.5 MB of bank
    for _ in range(3):
        store.observe(torch.nn.functional.normalize(torch.randn(128), dim=-1), context="kitchen")
    path = tmp_path / "world.entities"
    store.save(path)
    assert path.stat().st_size < 200_000, path.stat().st_size
    again = EntityStore.load(path)
    assert len(again) == len(store) == 3
    assert torch.equal(again.bank[:3], store.bank[:3])


# ------------------------------------------------------------------ a closed life lets go
def test_a_closed_life_lets_go_of_its_memory_and_its_brain(tmp_path, monkeypatch):
    import live_in_world
    from brain.memory import recollection

    monkeypatch.setattr(live_in_world, "world_factory",
                        lambda spec, cfg, seed=0, realtime=False, **_: (lambda i: FakeWorld(seed=4, chatter=0.4)))
    args = SimpleNamespace(
        world="fake", checkpoint=tmp_path / "brain.pt", state=tmp_path / "world.state", name="Kit",
        kind="being", window="01:00-05:00", corpora=tmp_path / "corpora", journal=tmp_path / "journal.txt",
        workspace=tmp_path / "workspace", voice="", consult=[], no_mind=False, fast=True, total_steps=100,
        seed=0, owner="Owner")
    fds = len(os.listdir("/proc/self/fd")) if Path("/proc/self/fd").exists() else None
    living = live_in_world.Living(args, tiny("text,scene"), torch.device("cpu"))
    memory = (tmp_path / "memory").resolve()
    assert str(memory) in recollection._OPEN               # one life memory per folder, kept open
    living.run(ticks=6)
    living.save()
    living.close()
    assert str(memory) not in recollection._OPEN
    with open(memory / "lifelog" / ".writer", "a+") as lock:   # the writer's lock is free again
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    brain = weakref.ref(living.model)
    del living
    gc.collect()
    assert brain() is None, [type(r).__name__ for r in gc.get_referrers(brain())]
    if fds is not None:
        assert len(os.listdir("/proc/self/fd")) <= fds
    # And it lives again on the same folder, as a restarted life does.
    again = live_in_world.Living(args, tiny("text,scene"), torch.device("cpu"))
    again.run(ticks=2)
    again.close()


# ------------------------------------------------------------------ the soak, one day
@pytest.mark.skipif(os.environ.get("BRAIN_SLOW_TESTS") != "1",
                    reason="one simulated day of the soak takes ~5 minutes (BRAIN_SLOW_TESTS=1)")
@pytest.mark.parametrize("recorder", [False, True], ids=["in-process", "writer-process"])
def test_one_simulated_day_of_the_soak(tmp_path, recorder):
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    import soak

    out = tmp_path / "soak"
    argv = ["--out", str(out), "--days", "1", "--day-minutes", "1.2", "--night-minutes", "0.75",
            "--withdraw-day", "1", "--hours", "0.4", "--infancy-steps", "8", "--talk-every", "12"]
    assert soak.main(argv + (["--recorder"] if recorder else [])) == 0
    summary = json.loads((out / "summary.json").read_text())
    assert summary["days"] == 1 and summary["finished"]
    assert summary["chain"].startswith("intact") and summary["anchor_check"] == 0
    (day,) = [json.loads(line) for line in (out / "days.jsonl").read_text().splitlines()
              if json.loads(line).get("day")]
    assert day["verify"]["ok"] and day["anchor"]["push"] == 0 and day["anchor"]["check"] == 0
    assert day["battery"]["code"] == 0
    assert "error" not in day["protocol"], day["protocol"]
    assert day["sessions"].get("begun") or day["sessions"].get("refused")
    assert day["withdrawal"]["code"] == 0 and day["withdrawal"]["redactions_ok"]
    assert day["withdrawal"]["still_found"] == {}, day["withdrawal"]["still_found"]
    assert day["selfchange"] == ["applied", "refused"], day["selfchange"]
    phases = set(day["night"]["phases_report"])
    assert {"diary", "relive", "consolidate", "practice", "tune", "improve"} <= phases, phases
    assert day["night"]["saved"] is not False
    assert day["log"]["counts"].get("traceback", 0) == 0, day["log"]["samples"]
    assert day["log"]["counts"].get("thread_exception", 0) == 0, day["log"]["samples"]
    # No fork's files stay open (each fork's life memory used to: its lifelog, its lock, in a
    # folder the battery had removed). pytest's own capture files are unlinked temporaries.
    assert not [kind for kind in day["fd_kinds"] if "(deleted)" in kind and not kind.startswith("#")], \
        day["fd_kinds"]
    assert day["disk"]["ck_episodes"] < 10_000_000, day["disk"]
    if recorder:
        assert day["writer_process"]["rss_mb"] > 0
    assert (out / "table.md").read_text().count("\n") == 3


# ------------------------------------------------------------------ moment vectors in memory
def test_the_moment_vectors_kept_in_memory_are_bounded(tmp_path):
    """Every vector added used to stay cached for the life of the process (only reads were
    capped): a float32 ``model_dim`` vector per conversational moment, ~9k a simulated day
    in the soak, 10 KB each at the Spark's width."""
    import numpy as np

    from brain.memory.recollection import EpisodeVectors

    vectors = EpisodeVectors(tmp_path, 8)
    vectors.CACHE = 16
    for row in range(100):
        vectors.add(row, np.full(8, row, dtype=np.float32))
    assert len(vectors._cache) <= 16 and vectors.count == 100
    assert list(vectors._cache)[-1] == 99                   # the newest are the ones kept
    for row in (0, 50, 99):                                 # read back from disk or memory alike
        assert vectors.get(row).tolist() == [float(row)] * 8
    assert len(vectors._cache) <= 16
    assert vectors.forget([3, 50]) == 2 and vectors.get(50) is None
    again = EpisodeVectors(tmp_path, 8)
    assert again.count == 100 and again.get(99).tolist() == [99.0] * 8 and again.get(3) is None


# ------------------------------------------------------------------ the daily battery's cost
def test_privileged_self_knowledge_builds_each_fold_once(monkeypatch):
    """The awareness battery's ``privileged`` measure rebuilt the held-out fold's set for
    every decision it looked at (quadratic: 7 s on the soak's first morning, 89 s on its
    second, ~10 min at the 20,000 decisions a mind keeps)."""
    import builtins
    import random

    from brain.eval import awareness
    from brain.regions.basal_ganglia import ACTIONS
    from brain.selfhood.interoception import CHANNELS

    built = []

    def counting_set(*args):
        built.append(1)
        return builtins.set(*args)

    monkeypatch.setattr(awareness, "set", counting_set, raising=False)
    rng = random.Random(0)
    decisions = [{"action": rng.choice(ACTIONS), "heard": f"line {i % 7}", "step": i % 5,
                  "self_state": {c: rng.random() for c in CHANNELS}} for i in range(400)]
    result = awareness.privileged_self_knowledge(decisions, folds=4, shuffles=2)
    assert result["n"] == 400 and "verdict" in result
    assert len(built) <= 4 * (2 + 2), len(built)            # once per fold and fit, not per item


# ------------------------------------------------------------------ measures and a long conversation
def test_a_measure_restores_the_mind_without_deep_copying_its_whole_conversation():
    """``SessionSnapshot`` (practice, the battery's self/other and improvement measures)
    and the awareness battery's snapshot deep-copied the whole transcript for every item:
    the battery on the soak's third morning spent 143 of 172 s of self/other doing it."""
    from brain import Brain
    from brain.agency.practice import SessionSnapshot
    from brain.interface import InteractionSession
    from brain.memory.state import copy_state

    cfg = tiny("text")
    torch.manual_seed(0)
    session = InteractionSession(Brain(cfg).eval(), cfg, torch.device("cpu"), ear_backend="learned")
    for i in range(3000):
        session.state.remember_turn("Ada" if i % 2 else "being", f"line {i}", float(i))
    session.perceive("hello there")
    snapshot = SessionSnapshot(session)
    kept = snapshot.items["state"]
    assert kept.transcript is not session.state.transcript and len(kept.transcript) == 3000
    assert kept.transcript[7] is session.state.transcript[7]          # the turns shared, not copied
    for tensor in ("memory", "narrative"):
        if getattr(session.state, tensor) is not None:
            assert getattr(kept, tensor) is not getattr(session.state, tensor)
    session.perceive("a story a measure told it")
    session.state.remember_turn("Ada", "something said during the measure", 1e9)
    snapshot.restore()
    assert len(session.state.transcript) == 3000 and len(kept.transcript) == 3000
    assert session.state.transcript is not kept.transcript             # restored as its own list
    session.state.remember_turn("Ada", "after the measure", 2e9)
    assert len(kept.transcript) == 3000                                # the snapshot unchanged
    copied = copy_state(session.state)
    assert [t.text for t in copied.transcript] == [t.text for t in session.state.transcript]
    assert copied.experience_seconds == session.state.experience_seconds


# ------------------------------------------------------------------ the policy's queue by day
def test_the_policy_inputs_queued_by_turns_in_the_world_are_bounded(tmp_path, monkeypatch):
    """Turns in the world queue the Mind's policy inputs; only a turn on the page trains on
    them (and empties the queue), so a life nobody visits on the page kept one state per
    turn for ever (the soak: 42 -> 477 in a simulated day; 10 KB a state at the Spark's
    width, a turn every few seconds)."""
    import live_in_world

    monkeypatch.setattr(live_in_world, "world_factory",
                        lambda spec, cfg, seed=0, realtime=False, **_: (lambda i: FakeWorld(seed=4, chatter=0.9)))
    args = SimpleNamespace(
        world="fake", checkpoint=tmp_path / "brain.pt", state=tmp_path / "world.state", name="Kit",
        kind="being", window="01:00-05:00", corpora=tmp_path / "corpora", journal=tmp_path / "journal.txt",
        workspace=tmp_path / "workspace", voice="", consult=[], no_mind=False, fast=True, total_steps=100,
        seed=0, owner="Owner")
    torch.manual_seed(0)
    living = live_in_world.Living(args, tiny("text,scene"), torch.device("cpu"))
    living.PENDING_TURNS = 3
    living.run(ticks=40)
    mind = living.mind
    assert len(living.replies) > 3, "it was spoken to and answered"
    assert len(mind._pending_states) == len(mind._pending_actions) == len(mind._pending_rewards) <= 3
    living.close()


# ------------------------------------------------------------------ a fork lets go of its films
def test_a_fork_lets_go_of_its_films_and_of_the_welfare_global(tmp_path):
    """A fork that watched a film kept the film's decoder (five threads and the file) for
    as long as the process lived: nothing closed its world's library, and the welfare
    module's newest monitor (``_CURRENT``) held the fork's whole life through its clock."""
    import threading

    from brain.research import protocol as P
    from brain.research import welfare
    from brain.research.fork import Experiment
    from brain.research.targets import ForkTarget
    from synthetic_library import write_library
    from test_research_protocols import TINY_BRAIN_WELFARE, _make_life

    life = _make_life(tmp_path / "life")
    library = write_library(tmp_path / "library")
    before = welfare.current()
    experiment = Experiment.create(life, tmp_path / "experiments", label="film", log=lambda *_: None)
    (experiment.research / "welfare.toml").write_text(TINY_BRAIN_WELFARE)
    target = ForkTarget(experiment, library=library, log=lambda *_: None)
    outcome = P.run(P.smoke(P.load(ROOT / "protocols" / "film-together.toml", mode="fork")), target,
                    confirm=P.auto_confirm, log=lambda *_: None)
    assert outcome.verified.startswith("intact")
    assert welfare.current() is before                     # a fork's monitor is not the process's
    gc.collect()
    films = []
    for fd in os.listdir("/proc/self/fd") if Path("/proc/self/fd").exists() else []:
        try:
            films += [fd] if os.readlink(f"/proc/self/fd/{fd}").endswith(".mp4") else []
        except OSError:
            pass
    assert not films, "a film is still open"
    decoders = [t for t in threading.enumerate() if t.name.startswith("av:")]
    assert not decoders


# ------------------------------------------------------------------ F: stores that grow as they fill
def test_an_episodic_store_takes_memory_as_it_fills_with_the_same_ring():
    """A store made whole was 5.4 GB on the Spark's preset before a moment was in it, and a
    night held four (finding F). It grows by doubling now; what it holds, finds and
    overwrites once full is the ring's as before."""
    from brain.memory.episodic import EpisodicStore

    store = EpisodicStore(64, capacity=250_000, identity_dim=128)
    assert store.vectors.shape[0] <= 1024 and store.visual.shape[0] <= 1024
    assert len(store.episodes) <= 1024

    class Small(EpisodicStore):
        FIRST = 2

    torch.manual_seed(0)
    ring, written = Small(4, capacity=7, identity_dim=3), []
    for i in range(18):
        vector = torch.randn(4)
        ring.write(vector, text=f"moment {i}", timestamp=float(i), visual=torch.randn(3) if i % 2 else None)
        written.append(vector.half())
        assert ring.allocated == min(7, max(2, 1 << (min(i + 1, 7) - 1).bit_length()))
    assert len(ring) == 7 and ring.pointer == 18 % 7
    for slot in range(7):                      # the oldest overwritten, slot by slot
        newest = max(i for i in range(18) if i % 7 == slot)
        assert torch.equal(ring.vectors[slot], written[newest]) and ring.episodes[slot].text == f"moment {newest}"
    assert ring.search(written[17].float(), top_k=1)[0].text == "moment 17"
    assert [e.text for e in ring.recent(3)] == ["moment 15", "moment 16", "moment 17"]


def test_an_old_episodic_file_loads_into_a_store_that_grows(tmp_path):
    """A file saved by a ring made whole (its rows the ring's, or the count it held) loads,
    and the store goes on as the ring would have."""
    from dataclasses import asdict

    from brain.memory.episodic import Episode, EpisodicStore

    rows = 5
    payload = {"dim": 4, "identity_dim": 3, "capacity": 5, "pointer": 2, "count": rows,
               "vectors": torch.arange(20, dtype=torch.float16).reshape(5, 4),
               "visual": torch.ones(5, 3, dtype=torch.float16), "has_visual": torch.ones(5, dtype=torch.bool),
               "episodes": [asdict(Episode(index=i, timestamp=float(i), age_years=0.0, salience=0.0,
                                           text=f"e{i}")) for i in range(rows)]}
    torch.save(payload, tmp_path / "world.episodes")
    store = EpisodicStore.load(tmp_path / "world.episodes")
    assert len(store) == 5 and store.allocated == 5 and torch.equal(store.active(), payload["vectors"])
    store.write(torch.full((4,), 9.0), text="new")             # overwrites slot 2, the oldest
    assert store.episodes[2].text == "new" and store.pointer == 3


def test_an_entity_store_takes_memory_as_it_meets_them():
    from brain.memory import EntityStore

    torch.manual_seed(0)
    store = EntityStore(dim=128)                    # was 4096 x 16 x 128 floats from the start
    assert store.bank.shape[0] <= 64
    for _ in range(100):
        store.observe(torch.nn.functional.normalize(torch.randn(128), dim=-1))
    assert len(store) == 100 and 100 <= store.bank.shape[0] <= 200
    assert store.match(store.bank[42, 0])[0].identifier == 42
