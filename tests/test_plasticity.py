"""Fast connections by day, kept by sleep (``brain/plasticity.py``).

What it promises:

* a connection formed by day changes the next moment the same day: what its regions receive,
  and what it chooses from;
* the slow weights (every parameter and buffer of the brain) are untouched by day;
* with the feature off the brain computes exactly as before it existed (the numbers of a fixed
  stretch of moments, computed at commit 69151eb, before fast connections);
* a trace is low rank, bounded, decays over hours, and a write that is not finite is not taken;
* the night keeps a helpful trace (consolidated: the slow weights then do it without the trace)
  and lets an unhelpful one go; a pathway that formed earlier is distilled into; a consolidation the
  continuity battery refuses is undone; a tentative pathway opens by day on co-activity evidence;
* a day's traces survive a restart;
* a life passes its fast connections to every moment it lives, and the night writes its row.
"""

from __future__ import annotations

import dataclasses
import math
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from brain.brain import Brain  # noqa: E402
from brain.config import Config  # noqa: E402
from brain.interface import InteractionSession  # noqa: E402
from brain.config import apply_preset  # noqa: E402
from brain.plasticity import (  # noqa: E402
    PATHWAYS, FastConnections, FastSettings, _rank_one, key_of, measure, planned_bytes, sidecar,
)

TINY = dict(
    model_dim=64, transformer_heads=4, memory_dim=96, transformer_layers=1,
    frame_encoder_layers=1, temporal_encoder_layers=1, auditory_layers=1,
    text_encoder_layers=1, language_production_layers=1, narrative_layers=1,
    video_frames=2, num_object_slots=3, workspace_audio_tokens=4, workspace_text_tokens=4,
    workspace_memory_tokens=2, text_tokens=32, param_dtype="fp32", episodic_capacity=200,
)
LINES = ["the spoon is for soup", "the cup is for tea", "hello there", "a red ball rolls"]


@pytest.fixture(scope="module")
def tiny() -> Config:
    return dataclasses.replace(Config(), **TINY)


def _session(cfg, seed: int = 0):
    torch.manual_seed(seed)
    brain = Brain(cfg).eval()
    return InteractionSession(brain, cfg, torch.device("cpu"), ear_backend="learned")


class Clock:
    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


# ------------------------------------------------------------------ by day
def test_a_connection_formed_by_day_changes_the_next_moment_the_same_day(tiny):
    plain, living = _session(tiny), _session(tiny)
    living.fast = FastConnections(living.model, FastSettings(held_every=0))
    for line in LINES * 3:
        plain.perceive(line)
        living.perceive(line)
    fast = living.fast
    assert fast.moments > 0 and all(fast.traces[n].writes > 0 for n in ("reading->basal_ganglia",
                                                                         "reading->hippocampus"))
    # The next moment: what each target receives carries what the traces read from a moment ago.
    added = fast.afferent(living.state.sources)
    assert added["basal_ganglia"].norm() > 0 and added["hippocampus"].norm() > 0
    seen = plain.perceive(LINES[0])
    lived = living.perceive(LINES[0])
    assert not torch.allclose(seen["choice_input"], lived["choice_input"])
    assert not torch.allclose(seen["memory"], lived["memory"])
    policy = living.model.basal_ganglia(lived["choice_input"])[0]
    assert not torch.allclose(policy, living.model.basal_ganglia(seen["choice_input"])[0])


def test_the_slow_weights_are_untouched_by_day(tiny):
    session = _session(tiny)
    before = {name: tensor.detach().clone() for name, tensor in session.model.state_dict().items()}
    session.fast = FastConnections(session.model, FastSettings(held_every=3, min_evidence=4, lag=2))
    for line in LINES * 4:
        session.perceive(line)
    assert any(t.writes for t in session.fast.traces.values())
    after = session.model.state_dict()
    assert set(after) == set(before)
    for name, tensor in before.items():
        assert torch.equal(after[name], tensor), name
    assert not list(session.model.connectome.pathways)            # nothing formed by day


#: ``Brain.moment``'s numbers over a fixed stretch of a tiny brain's moments, computed at commit
#: 69151eb (before fast connections): at its last moment, the workspace's norm, the sums of the state
#: speech speaks from, of memory and of the choice's input, and of the policy's logits.
BEFORE = {"workspace": 7.980410099029541, "speech": -2.6443746089935303, "memory": 2.423457622528076,
          "choice": 0.8461365699768066, "logits": -0.7447973489761353}


def _stretch(session):
    outputs = None
    for line in LINES * 2:
        outputs = session.perceive(line)
    return {"workspace": float(outputs["workspace"].norm()),
            "speech": float(outputs.get("production_state", outputs["memory_latent"]).sum()),
            "memory": float(outputs["memory"].sum()),
            "choice": float(outputs.get("choice_input", outputs["memory"]).sum()),
            "logits": float(outputs["action_logits"].sum())}


def test_with_the_feature_off_the_brain_computes_exactly_as_before(tiny):
    session = _session(tiny, seed=3)
    assert session.fast is None                                   # off unless a life attaches it
    numbers = _stretch(session)
    for name, value in BEFORE.items():
        assert numbers[name] == pytest.approx(value, rel=1e-4, abs=1e-5), name
    # Frozen with no trace, it is not even consulted: the same numbers again.
    again = _session(tiny, seed=3)
    again.fast = FastConnections(again.model)
    again.fast.freeze("test")
    again.fast.traces.clear()
    assert not again.fast.active
    assert _stretch(again) == pytest.approx(numbers, rel=0, abs=0)


def test_main_pathways_are_connectome_candidates_and_the_brain_has_them(tiny):
    session = _session(tiny)
    fast = FastConnections(session.model)
    candidates = set(session.model.connectome.candidates)
    assert fast.main and set(fast.main) <= candidates
    assert "reading->hippocampus" in fast.main and "memory->self" in fast.main
    assert "scene->hippocampus" not in fast.main                  # no body, no scene
    assert all(f"{s}->{t}" in candidates or s in ("scene", "vision") or t == "motor" for s, t in PATHWAYS)


# ------------------------------------------------------------------ the trace itself
def test_a_trace_learns_associations_in_low_rank_and_stays_bounded():
    torch.manual_seed(0)
    d_s, d_t, rank = 32, 48, 8
    keys = torch.nn.functional.normalize(torch.randn(4, d_s), dim=-1)
    values = torch.randn(4, d_t)
    U, S, V = torch.zeros(d_t, rank), torch.zeros(rank), torch.zeros(d_s, rank)
    for step in range(40):
        k, v = keys[step % 4], values[step % 4]
        error = v - ((k @ V) * S) @ U.T
        U, S, V = _rank_one(U, S, V, error * 0.5, k)
    read = ((keys @ V) * S) @ U.T
    assert float((read - values).pow(2).sum() / values.pow(2).sum()) < 1e-3
    live = S > 0
    assert int(live.sum()) == 4                                   # four associations, rank four
    assert torch.allclose(U[:, live].T @ U[:, live], torch.eye(4), atol=1e-4)
    assert _rank_one(U, S, V, torch.full((d_t,), float("nan")), keys[0]) is None


def test_a_trace_decays_over_hours_and_its_norm_is_bounded(tiny):
    clock = Clock()
    session = _session(tiny)
    fast = FastConnections(session.model, FastSettings(held_every=0, half_life=3600.0), clock=clock)
    session.fast = fast
    for line in LINES * 3:
        session.perceive(line)
    trace = fast.traces["reading->hippocampus"]
    cap = fast.settings.bound * math.sqrt(fast.scales["hippocampus"])
    assert 0 < float(trace.S.max()) <= cap * (1 + 1e-5)
    norm = trace.norm()
    clock.now += 2 * 3600.0                                       # two hours unused
    fast._decay_to(trace, clock())
    assert trace.norm() == pytest.approx(norm / 4, rel=1e-5)


def test_a_write_that_is_not_finite_is_not_taken_and_three_stop_the_day(tiny):
    session = _session(tiny)
    fast = FastConnections(session.model, clock=Clock())
    fast.scales["hippocampus"] = 1.0
    trace = fast.traces["reading->hippocampus"]
    k = torch.nn.functional.normalize(torch.randn(trace.V.shape[0]), dim=0)
    fast._write(trace, k, torch.randn(trace.U.shape[0]), 1.0)
    kept = (trace.U.clone(), trace.S.clone(), trace.V.clone())
    for _ in range(3):
        fast._write(trace, k, torch.full((trace.U.shape[0],), float("inf")), 1.0)
    assert torch.equal(trace.S, kept[1]) and torch.equal(trace.U, kept[0])
    assert trace.reverted == 3 and fast.broken and not fast.learning
    session.fast = fast
    writes = trace.writes
    session.perceive("hello")
    assert trace.writes == writes                                 # no more writing today


# ------------------------------------------------------------------ the night
def _taught(fast, name: str, related: bool, moments: int = 48, seed: int = 0):
    """``moments`` written and ``moments // 2`` held out: a fixed linear association (``related``)
    or unrelated noise."""
    generator = torch.Generator().manual_seed(seed)
    trace = fast.traces[name]
    d_s, d_t = trace.V.shape[0], trace.U.shape[0]
    mapping = torch.randn(d_t, d_s, generator=generator) * 0.5
    fast.scales[trace.target] = 4.0 * d_t
    for index in range(moments + moments // 2):
        activity = torch.randn(1, d_s, generator=generator)
        unit = key_of(activity)
        value = (unit @ mapping.T)[0] if related else torch.randn(d_t, generator=generator)
        if index < moments:
            fast._write(trace, unit[0], value, 1.0)
        else:
            trace.held.add((unit[0], value))
    return trace


def test_the_night_keeps_a_helpful_trace_and_the_slow_weights_then_do_it_without_it(tiny):
    session = _session(tiny)
    fast = FastConnections(session.model)
    helpful = _taught(fast, "reading->hippocampus", related=True)
    _taught(fast, "memory->self", related=False, seed=1)
    activity = torch.randn(2, helpful.V.shape[0])
    by_day = fast.afferent({"reading": activity})["hippocampus"]
    assert by_day.norm() > 0
    decision = fast.night(step=10, age=0.2)
    report = decision["report"]
    assert decision["kept"] and report["kept"] == ["reading->hippocampus"]
    assert "memory->self" in report["let_go"] and "reading->hippocampus" not in report["let_go"]
    numbers = report["traces"]["reading->hippocampus"]["errors"]
    assert numbers["with"] < numbers["without"] and numbers["with"] < numbers["chance"]
    assert report["traces"]["reading->hippocampus"]["consolidated"]["kind"] == "exact"
    connectome = session.model.connectome
    assert list(connectome.pathways) == ["reading->hippocampus"]        # the unhelpful one: none
    assert connectome.events[-1].kind == "formed" and connectome.events[-1].step == 10
    # The traces are gone (a new day) and the slow weights do what the trace did.
    assert all(t.writes == 0 for t in fast.traces.values())
    assert fast.afferent({"reading": activity}) == {}
    slow = connectome.afferent({"reading": activity})["hippocampus"]
    assert torch.allclose(slow, by_day, atol=1e-5)
    assert "1 kept" in decision["summary"] and "let go" in decision["summary"]


def test_a_pathway_that_formed_before_is_distilled_into(tiny):
    session = _session(tiny)
    connectome = session.model.connectome
    connectome.add("reading->hippocampus", 5, 0.1)
    pathway = connectome.pathways["reading->hippocampus"]
    with torch.no_grad():
        pathway.up.weight.normal_(0.0, 0.05)
    fast = FastConnections(session.model, FastSettings(held=256))
    trace = _taught(fast, "reading->hippocampus", related=True, moments=96)
    rows = trace.held.stacked("cpu")
    activity = rows[0] * math.sqrt(trace.V.shape[0])               # LN(a): what the pathway's norm makes of a
    before = connectome.afferent({"reading": activity})["hippocampus"]
    wanted = before + fast.afferent({"reading": activity})["hippocampus"]
    report = fast.night()["report"]
    how = report["traces"]["reading->hippocampus"]["consolidated"]
    assert how["kind"] == "distilled" and how["residual"] < 0.05
    after = connectome.afferent({"reading": activity})["hippocampus"]
    assert float((after - wanted).detach().pow(2).sum() / (wanted - before).detach().pow(2).sum()) < 0.05


def test_a_consolidation_the_battery_refuses_is_undone(tiny):
    session = _session(tiny)
    fast = FastConnections(session.model)
    _taught(fast, "reading->hippocampus", related=True)

    def refuse(step, undo):
        undo(step())
        return False, "it did not stay itself: choices 0.9 > 0.1"

    report = fast.night(keep=refuse)["report"]
    assert report["kept"] == [] and "reading->hippocampus" in report["let_go"]
    assert "undone" in report["traces"]["reading->hippocampus"]["why"]
    assert not session.model.connectome.pathways
    assert session.model.connectome.events[-1].kind == "undone"


def test_a_tentative_pathway_opens_by_day_on_co_activity_and_is_judged_at_night(tiny):
    session = _session(tiny)
    fast = FastConnections(session.model, FastSettings(min_evidence=40, lag=8, tentative=2, threshold=2.0))
    session.fast = fast
    rng = random.Random(0)                 # no rhythm: a lagged moment is an unrelated one
    for _ in range(160):
        session.perceive(rng.choice(LINES))
    opened = [t for t in fast.traces.values() if t.tentative]
    assert opened and len(opened) <= 2 and fast.events
    assert all(t.name not in fast.main and t.evidence >= fast.settings.threshold for t in opened)
    assert all(t.gate == fast.settings.tentative_gate for t in opened)
    assert any(t.writes for t in opened)                           # active at once
    report = fast.night()["report"]
    assert {e["pathway"] for e in report["opened"]} == {t.name for t in opened}
    for trace in opened:
        assert trace.name in report["traces"] and report["traces"][trace.name]["tentative"]


def test_a_days_traces_survive_a_restart(tiny, tmp_path):
    session = _session(tiny)
    fast = FastConnections(session.model)
    session.fast = fast
    for line in LINES * 3:
        session.perceive(line)
    path = fast.save(sidecar(tmp_path / "life.pt"))
    assert path is not None and path.name == "life.pt.fast.pt"
    again = FastConnections(session.model)
    assert "taken back" in again.restore(path)
    for name, trace in fast.traces.items():
        assert torch.equal(again.traces[name].S, trace.S) and again.traces[name].writes == trace.writes
    empty = FastConnections(session.model)
    assert empty.save(path) is None and not path.exists()        # nothing today: nothing kept


def test_it_is_small_and_says_what_it_costs(tiny):
    session = _session(tiny)
    fast = FastConnections(session.model)
    session.fast = fast
    for line in LINES * 2:
        session.perceive(line)
    cost = fast.cost()
    assert set(cost["traces"]) == set(fast.traces)
    assert 0 < cost["bytes"] <= planned_bytes(tiny) < 2_000_000 and cost["moment_s"]["median"] > 0
    small = dataclasses.replace(apply_preset(Config(), "small-donor"), modalities=("text", "hearing", "vision", "scene"))
    assert planned_bytes(small) < 16 * 2**20                       # a few MiB on a small PC's brain
    found = measure(dataclasses.replace(small, model_dim=128, memory_dim=160), moments=12)
    assert found["enabled"] and len(found["traces"]) == len(PATHWAYS) and found["bytes"] > 0


# ------------------------------------------------------------------ in a life
def test_a_life_makes_connections_by_day_and_its_night_decides_what_stays(tmp_path):
    from test_day_learning import _living

    living = _living(tmp_path, "--day-learning", "off", "--no-mind")    # nothing else learns by day
    rows = []
    try:
        assert living.fast is not None and living.session.fast is living.fast
        parameters = {n: p.detach().clone() for n, p in living.model.named_parameters()}
        living.run(16)
        assert living.fast.moments > 0 and any(t.writes for t in living.fast.traces.values())
        for name, param in living.model.named_parameters():
            assert torch.equal(param, parameters[name]), name
        living.save()
        assert sidecar(living.args.checkpoint).exists()
        living.research = SimpleNamespace(night=lambda phase, **data: rows.append((phase, data)))
        living._fast_at_night()
        living._fast_row()
        decision = living._fast_decision
        assert set(decision["report"]["traces"]) >= set(living.fast.main)
        assert rows and rows[0][0] == "fast" and "report" in rows[0][1]
        assert not any(torch.is_tensor(v) for v in rows[0][1]["report"]["traces"].values())
        assert all(t.writes == 0 for t in living.fast.traces.values()) and not living.fast.learning
        living._day_morning(saved=False)
        assert living.fast.learning
    finally:
        living.research = None
        living.close()
    off = _living(tmp_path, "--fast-connections", "off")
    try:
        assert off.fast is None and off.session.fast is None
        assert not sidecar(off.args.checkpoint).exists()
    finally:
        off.close()


def test_what_a_night_kept_joins_the_nights_training_and_survives_a_restart(tmp_path):
    from brain.curriculum import Curriculum
    from brain.training import LifespanTrainer
    from test_day_learning import _living

    living = _living(tmp_path, "--day-learning", "off", "--no-mind")
    try:
        fast = living.fast
        _taught(fast, "reading->hippocampus", related=True)
        decision = fast.night(step=3, age=0.1)
        assert decision["kept"] and "reading->hippocampus" in living.model.connectome.pathways
        assert "reading->hippocampus" in fast.unsaved
        weights = {k: v.clone() for k, v in living.model.connectome.pathways["reading->hippocampus"]
                   .state_dict().items()}
        trainer = LifespanTrainer(type(living.model)(living.cfg), living.cfg, torch.device("cpu"),
                                  total_steps=10, curriculum=Curriculum(living.cfg))
        trainer.load(living.args.checkpoint)
        trainer.model.load_state_dict(living.model.state_dict(), strict=False)
        assert "reading->hippocampus" not in trainer.model.connectome.pathways   # strict=False drops it
        living._fast_into(trainer)
        pathway = trainer.model.connectome.pathways["reading->hippocampus"]
        for name, value in pathway.state_dict().items():
            assert torch.equal(value, weights[name]), name
        optimised = {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}
        assert all(id(p) in optimised for p in pathway.parameters())      # the night trains it
        living.save()                                       # the night saved nothing: kept beside it
        assert sidecar(living.args.checkpoint).exists()
    finally:
        living.close()
    again = _living(tmp_path, "--day-learning", "off", "--no-mind")
    try:
        assert "reading->hippocampus" in again.model.connectome.pathways
        for name, value in again.model.connectome.pathways["reading->hippocampus"].state_dict().items():
            assert torch.equal(value, weights[name]), name
        again.fast.morning(saved=True)                      # a night saved it: nothing kept beside
        assert not again.fast.unsaved
    finally:
        again.close()


def test_a_game_or_a_battery_on_the_living_session_forms_no_connection(tiny):
    from brain.agency.practice import quiet

    session = _session(tiny)
    session.fast = FastConnections(session.model)
    session.perceive("hello")
    session.perceive("there")                               # the first moment has none before it
    with quiet(session):
        session.perceive("a quiz line")
        session.perceive("another quiz line")
        assert not session.fast.learning
    assert session.fast.moments == 1 and session.fast.learning
