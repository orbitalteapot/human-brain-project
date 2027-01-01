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
    # The traces are gone (a new day) and the slow weights do what the trace did, turned down by the night.
    assert all(t.writes == 0 for t in fast.traces.values())
    assert fast.afferent({"reading": activity}) == {}
    slow = connectome.afferent({"reading": activity})["hippocampus"]
    assert torch.allclose(slow, (1 - fast.settings.turn_down) * by_day, atol=1e-5)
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
    wanted = before + (1 - fast.settings.turn_down) * fast.afferent({"reading": activity})["hippocampus"]
    report = fast.night()["report"]
    how = report["traces"]["reading->hippocampus"]["consolidated"]
    assert how["kind"] == "distilled" and how["residual"] < 0.05
    after = connectome.afferent({"reading": activity})["hippocampus"]
    assert float((after - wanted).detach().pow(2).sum() / (wanted - before).detach().pow(2).sum()) < 0.05


def test_a_pathway_formed_and_then_distilled_into_by_nights_that_saved_nothing_comes_back_whole(tiny, tmp_path):
    session = _session(tiny)
    fast = FastConnections(session.model, FastSettings(held=256, layers="none"), log=_quiet_log)
    _taught(fast, "reading->hippocampus", related=True)
    assert fast.night(step=3)["report"]["traces"]["reading->hippocampus"]["consolidated"]["kind"] == "exact"
    fast.morning(saved=False)
    _taught(fast, "reading->hippocampus", related=True, moments=96, seed=3)
    how = fast.night(step=4)["report"]["traces"]["reading->hippocampus"]["consolidated"]
    assert how["kind"] == "distilled"
    fast.morning(saved=False)
    pathway = session.model.connectome.pathways["reading->hippocampus"]
    living = {k: v.clone() for k, v in pathway.state_dict().items()}
    kept = fast.save(sidecar(tmp_path / "life.pt"))
    restart = _session(tiny)                                  # its checkpoint: from before both nights
    again = FastConnections(restart.model, FastSettings(held=256, layers="none"), log=_quiet_log)
    assert "formed again" in again.restore(kept)
    for name, value in restart.model.connectome.pathways["reading->hippocampus"].state_dict().items():
        assert torch.equal(value, living[name]), name         # the second night's distillation too


def test_a_distillation_into_a_pathway_the_checkpoint_holds_survives_a_restart_after_a_night_that_saved_nothing(
        tiny, tmp_path):
    def born():
        session = _session(tiny)
        session.model.connectome.add("reading->hippocampus", 5, 0.1)
        with torch.no_grad():
            torch.manual_seed(3)
            session.model.connectome.pathways["reading->hippocampus"].up.weight.normal_(0.0, 0.05)
        return session                                             # what the checkpoint holds

    session = born()
    fast = FastConnections(session.model, FastSettings(held=256, layers="none"), log=_quiet_log)
    for night, seed in enumerate((0, 3)):                           # two nights, neither saved
        _taught(fast, "reading->hippocampus", related=True, moments=96, seed=seed)
        how = fast.night(step=6 + night)["report"]["traces"]["reading->hippocampus"]["consolidated"]
        assert how["kind"] == "distilled"
        fast.morning(saved=False)
    living = {k: v.clone() for k, v in session.model.connectome.pathways["reading->hippocampus"].state_dict().items()}
    kept = fast.save(sidecar(tmp_path / "life.pt"))
    restart = born()
    again = FastConnections(restart.model, FastSettings(held=256, layers="none"), log=_quiet_log)
    assert "distilled into again" in again.restore(kept)
    for name, value in restart.model.connectome.pathways["reading->hippocampus"].state_dict().items():
        assert torch.equal(value, living[name]), name
    again.restore(kept)                                            # already in it: not twice
    assert torch.equal(restart.model.connectome.pathways["reading->hippocampus"].up.weight, living["up.weight"])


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
    assert 0 < cost["bytes"] - cost["layers"] <= planned_bytes(tiny, layers=False) < 2_000_000
    assert 0 < cost["bytes"] <= planned_bytes(tiny) and cost["moment_s"]["median"] > 0
    small = dataclasses.replace(apply_preset(Config(), "small-donor"), modalities=("text", "hearing", "vision", "scene"))
    assert planned_bytes(small, FastSettings(born_until=0), layers=False) < 16 * 2**20   # a few MiB on a small PC
    assert planned_bytes(small, layers=False) < 32 * 2**20        # born over-connected: every candidate, at birth
    budget = 64 * 2**20                                            # every layer's, within what it is given
    assert planned_bytes(small, FastSettings(budget=budget)) <= planned_bytes(small, layers=False) + budget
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
        layers = rows[0][1]["report"]["layers"]                        # every layer's, with its numbers
        assert layers["traced"] > 0 and layers["written"] > 0 and "plan" in layers
        assert all("kept" in v and "errors" in v for v in layers["by_layer"].values())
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


# ------------------------------------------------------------------ every layer (brain/plasticity_layers.py)
def _quiet_log(line):
    return None


def _layer(fast, name):
    """The group and index of a traced layer, and its module."""
    group, index = fast.layers.where[name]
    return group, index, group.modules[index]


def _drive(fast, module, inputs, gate=1.0, sign=1.0, held=False):
    """Each input through ``module`` (its hook notes it), then one moment's layer write."""
    for x in inputs:
        module(x)
        fast.layers.write(gate, sign, held)


def _patterns(d_in, count=4, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return [torch.randn(1, d_in, generator=generator) for _ in range(count)]


def test_every_layer_of_every_part_gets_a_trace_on_its_device_and_the_weights_stay_as_they_were(tiny):
    from brain.plasticity_layers import eligible

    session = _session(tiny)
    before = {name: tensor.detach().clone() for name, tensor in session.model.state_dict().items()}
    fast = FastConnections(session.model, FastSettings(held_every=0, budget=64 * 2**20), log=_quiet_log)
    layers, left = eligible(session.model)
    modules = dict(session.model.named_modules())
    linear = [n for n, m in modules.items() if isinstance(m, torch.nn.Linear)
              and not isinstance(modules.get(n.rpartition(".")[0]), torch.nn.MultiheadAttention)]
    fused = ([f"{n}.{w}" for n, m in modules.items() if isinstance(m, torch.nn.GRUCell) for w in ("weight_ih", "weight_hh")]
             + [f"{n}.in_proj_weight.{p}" for n, m in modules.items() if isinstance(m, torch.nn.MultiheadAttention)
                for p in "qkv"]
             + [n for n, m in modules.items() if isinstance(m, torch.nn.Embedding)
                and not any(m.weight is o.weight for o in modules.values() if isinstance(o, torch.nn.Linear))])
    assert set(fast.layers.where) == {layer.name for layer in layers} == set(linear) | set(fused)
    parts = {name.split(".")[0] for name in fast.layers.where}
    assert {"hippocampus", "prefrontal_cortex", "language_production", "language_cortex", "self_cortex",
            "basal_ganglia", "amygdala", "insula", "cerebellum"} <= parts         # inside and between parts
    assert any(layer.language for layer in fast.layers.plan.layers)          # the language layers too
    assert any("fused kernel" in why for why in left.values()) and any("filter bank" in why for why in left.values())
    for group in fast.layers.groups:
        assert group.U.device == group.layers[0].weight.device
        assert not isinstance(group.U, torch.nn.Parameter)
    session.fast = fast
    for line in LINES * 3:
        session.perceive(line)
    written = [n for n, (g, i) in fast.layers.where.items() if float(g.writes[i]) > 0]
    assert len(written) > len(fast.layers.where) // 2
    after = session.model.state_dict()
    assert set(after) == set(before) and all(torch.equal(after[n], t) for n, t in before.items())
    # The effective weight is the slow weight and the trace: W x + b + F x.
    name = next(n for n in written if n.startswith("hippocampus"))
    group, index, module = _layer(fast, name)
    x = torch.randn(3, module.in_features)
    trace = group.change(index)
    assert trace.norm() > 0
    assert torch.allclose(module(x), torch.nn.functional.linear(x, module.weight, module.bias) + x @ trace.T, atol=1e-5)
    fast.freeze("test")
    fast.layers.remove()
    assert torch.equal(module(x), torch.nn.functional.linear(x, module.weight, module.bias))


def test_a_small_machine_gets_fewer_held_moments_a_lower_rank_then_a_prioritised_subset_never_a_crash(tiny):
    from brain.plasticity_layers import Layer, plan_layers, trace_bytes

    layers = [Layer(f"hippocampus.l{i}", 256, 256, False) for i in range(4)] + \
             [Layer(f"language_production.l{i}", 1024, 1024, True) for i in range(4)]
    full = plan_layers(layers, rank=8, held=32, least=16, budget=float("inf"))
    assert (full.rank, full.held, len(full.layers)) == (8, 32, 8) and "every layer gets a trace" in full.lines[0]
    fewer = plan_layers(layers, 8, 32, 16, budget=full.bytes - 1)
    assert fewer.held == 16 and fewer.rank == 8 and len(fewer.layers) == 8 and "holds no more" in fewer.lines[0]
    lower = plan_layers(layers, 8, 32, 16, budget=fewer.bytes - 1)
    assert lower.rank < 8 and len(lower.layers) == 8 and lower.bytes <= fewer.bytes - 1
    tight = 4 * trace_bytes(256, 256, 2, 16) + trace_bytes(1024, 1024, 2, 16)
    subset = plan_layers(layers, 8, 32, 16, budget=tight)
    assert subset.rank == 2 and subset.bytes <= tight
    chosen = {layer.name for layer in subset.layers}
    assert all(f"hippocampus.l{i}" in chosen for i in range(4))           # the parts' own layers first
    assert sum(name.startswith("language") for name in chosen) == 1         # then the language layers
    assert all("over the budget" in subset.left_out[n] for n in {x.name for x in layers} - chosen)
    assert any("left out" in line for line in subset.lines)
    parts = plan_layers(layers, 8, 32, 16, budget=float("inf"), scope="parts")
    assert {x.name for x in parts.layers} == {f"hippocampus.l{i}" for i in range(4)}
    # A living brain with almost no memory for it: a few layers, or none, and it lives on.
    lines = []
    session = _session(tiny)
    fast = FastConnections(session.model, FastSettings(budget=200_000), log=lines.append)
    assert 0 < len(fast.layers.where) < len(fast.layers.plan.left_out) + len(fast.layers.where)
    assert fast.layers.bytes() <= 200_000 * 1.05 and any("holds no more" in line for line in lines)
    session.fast = fast
    session.perceive("hello")
    session.perceive("there")
    nothing = FastConnections(session.model, FastSettings(budget=1), log=lines.append)
    assert not nothing.layers.where
    session.fast = nothing
    session.perceive("still here")


def test_importance_comes_from_the_neuromodulators_and_good_and_bad_are_kept_apart(tiny):
    from brain.plasticity_layers import importance

    model = Brain(tiny).eval()

    def moment(rpe, surprise, salience, ach):
        return {"observation": {"affect_targets": {"valence": torch.tensor([rpe]), "arousal": torch.tensor([surprise])}},
                "salience": torch.tensor([salience]), "acetylcholine": torch.tensor([ach])}

    dull = importance(moment(0.0, 0.5, 0.5, 0.0), model)
    good = importance(moment(0.8, 0.5, 0.5, 0.0), model)
    bad = importance(moment(-0.8, 0.5, 0.5, 0.0), model)
    surprising = importance(moment(0.0, 0.95, 0.5, 0.0), model)
    salient = importance(moment(0.0, 0.5, 0.95, 0.0), model)
    attending = importance(moment(0.0, 0.95, 0.5, 1.0), model)
    floor = FastSettings().floor
    assert dull["gate"] < floor and dull["signals"] == 4
    assert good["gate"] > 0.5 and good["sign"] == 1.0 and bad["gate"] == pytest.approx(good["gate"]) and bad["sign"] == -1.0
    assert surprising["gate"] > 0.5 and salient["gate"] > 0.5 and surprising["sign"] == 1.0
    assert attending["gate"] > surprising["gate"]                          # the basal forebrain's attention scales it
    # The VTA and the basal forebrain are the path: their own methods give the numbers.
    assert float(model.vta.plasticity(torch.tensor([-3.0]))) == -1.0
    assert float(model.basal_forebrain.plasticity(torch.tensor([1.0]))) == 1.0
    # A dull moment writes nothing; a good one strengthens; a bad one writes against it.
    session = _session(tiny)
    fast = FastConnections(session.model, FastSettings(held_every=0, budget=64 * 2**20), log=_quiet_log)
    group, index, module = _layer(fast, "hippocampus.retrieval_project")
    patterns = _patterns(module.in_features)
    _drive(fast, module, patterns * 2, gate=dull["gate"])
    assert float(group.S[index].norm()) == 0.0 and float(group.writes[index]) == 0
    _drive(fast, module, patterns * 3, gate=good["gate"], sign=1.0)
    centred = torch.stack(patterns)[:, 0] - torch.stack(patterns)[:, 0].mean(0)
    slow = (centred @ module.weight.T).detach()                              # the layer's own post-activity
    along = lambda: float((centred @ group.change(index).T * slow).sum())  # noqa: E731
    assert along() > 0 and float(group.good[index]) > 0 and float(group.bad[index]) == 0
    _drive(fast, module, patterns * 6, gate=bad["gate"], sign=-1.0)
    assert along() < 0 and float(group.bad[index]) > 0                      # depressed, counted apart


def test_layer_traces_weaken_and_fade_by_day(tiny):
    clock = Clock()
    session = _session(tiny)
    fast = FastConnections(session.model, FastSettings(held_every=0, half_life=3600.0, budget=64 * 2**20),
                           clock=clock, log=_quiet_log)
    group, index, module = _layer(fast, "hippocampus.retrieval_project")
    patterns = _patterns(module.in_features, seed=1)
    _drive(fast, module, patterns * 4, gate=1.0, sign=1.0)
    strong = float(group.S[index].norm())
    assert strong > 0
    assert float(group.S[index].max()) <= fast.settings.layer_bound * float(group.sigma[index]) * (1 + 1e-5)
    clock.now += 2 * 3600.0                                                  # two hours unused
    fast.layers.decay_to(clock())
    assert float(group.S[index].norm()) == pytest.approx(strong / 4, rel=1e-4)
    centred = torch.stack(patterns)[:, 0] - torch.stack(patterns)[:, 0].mean(0)
    slow = (centred @ module.weight.T).detach()
    along = lambda: float((centred @ group.change(index).T * slow).sum())  # noqa: E731
    faded = along()
    assert faded > 0
    _drive(fast, module, patterns[:1], gate=0.2, sign=-1.0)                 # a bad turn weakens the link
    assert along() < faded


def test_tentative_pathways_open_and_close_by_day_and_the_cap_is_the_owners(tiny):
    clock = Clock()
    session = _session(tiny)
    fast = FastConnections(session.model, FastSettings(min_evidence=40, lag=8, tentative=5, threshold=2.0,
                                                       min_open=16, layers="none"), clock=clock)
    session.fast = fast
    rng = random.Random(0)
    for _ in range(160):
        session.perceive(rng.choice(LINES))
    opened = [t for t in fast.traces.values() if t.tentative]
    assert opened and len(opened) <= 5 and len(opened) > 3 or len(fast.events) > 3 or opened
    name = opened[0].name
    trace = fast.traces[name]
    trace.peak = max(trace.peak, trace.norm(), 1e-3)
    clock.now += 20 * fast.settings.half_life                              # it stopped mattering: faded
    fast.moments += 16 - fast.moments % 16
    fast._close_tentative()
    assert name not in fast.traces and fast.closed and fast.closed[0]["pathway"] == name
    assert "faded" in fast.closed[0]["why"]
    report = fast.night()["report"]
    assert name in {row["pathway"] for row in report["closed"]}
    unlimited = FastConnections(session.model, FastSettings(tentative=-1, layers="none"))
    assert unlimited.settings.tentative < 0 and FastSettings().tentative > 3   # raised, and the owner's


def _taught_layers(fast, helpful, unhelpful, moments=48):
    """``helpful``: a layer that meets the same few moments all day (held-out ones among them);
    ``unhelpful``: one whose every moment is new (nothing recurs to be predicted)."""
    _, _, good = _layer(fast, helpful)
    _, _, noise = _layer(fast, unhelpful)
    patterns = _patterns(good.in_features, count=3, seed=4)
    generator = torch.Generator().manual_seed(5)
    signs = random.Random(6)
    for index in range(moments + moments // 2):
        held = index >= moments
        good(patterns[index % 3] + 0.01 * torch.randn(1, good.in_features, generator=generator))
        fast.layers.write(1.0, 1.0, held)
        noise(torch.randn(1, noise.in_features, generator=generator))          # good and bad, nothing kept
        fast.layers.write(1.0, signs.choice((1.0, -1.0)), held)


def test_the_night_makes_helpful_layer_traces_permanent_removes_the_rest_and_turns_down(tiny):
    session = _session(tiny)
    fast = FastConnections(session.model, FastSettings(held=256, layer_held=64, budget=64 * 2**20),
                           log=_quiet_log)
    helpful, unhelpful = "hippocampus.retrieval_project", "hippocampus.retrieval_query"
    _taught_layers(fast, helpful, unhelpful)
    group, index, module = _layer(fast, helpful)
    _, _, other = _layer(fast, unhelpful)
    weight, other_weight = module.weight.detach().clone(), other.weight.detach().clone()
    trace = group.change(index).clone()
    decision = fast.night(step=4, age=0.1)
    layers = decision["report"]["layers"]
    assert decision["kept"] and helpful in layers["kept"] and unhelpful in layers["removed"]
    verdict = layers["by_layer"][helpful]
    assert verdict["errors"]["with"] < verdict["errors"]["without"] and verdict["errors"]["with"] < verdict["errors"]["chance"]
    assert layers["by_layer"][unhelpful]["kept"] is False
    how = verdict["consolidated"]
    scale = how["lambda"]
    assert 0 < scale <= 1 - fast.settings.turn_down + 1e-9 and how["turned_down"] >= fast.settings.turn_down - 1e-9
    assert torch.allclose(module.weight, weight + scale * trace, atol=1e-5)     # made permanent, turned down
    assert torch.equal(other.weight, other_weight)                              # removed: the weight as it was
    growth = float((module.weight.detach() - weight).norm() / weight.norm())
    assert growth <= fast.settings.ceiling + 1e-6                               # nothing saturates
    assert float(group.S.norm()) == 0 and helpful in fast.unsaved_layers        # a new day: no trace
    assert "made permanent" in decision["summary"] and "removed" in decision["summary"]
    x = torch.randn(2, module.in_features)
    assert torch.allclose(module(x), torch.nn.functional.linear(x, weight, module.bias) + scale * x @ trace.T,
                          atol=1e-5)


def test_a_layer_consolidation_the_battery_refuses_is_undone(tiny):
    session = _session(tiny)
    fast = FastConnections(session.model, FastSettings(held=256, layer_held=64, budget=64 * 2**20),
                           log=_quiet_log)
    helpful = "hippocampus.retrieval_project"
    _taught_layers(fast, helpful, "hippocampus.retrieval_query")
    _, _, module = _layer(fast, helpful)
    weight = module.weight.detach().clone()
    seen = []

    def refuse(step, undo):
        done = step()
        seen.append(dict(done["layers"]))
        undo(done)
        return False, "it did not stay itself"

    report = fast.night(keep=refuse)["report"]
    assert seen and helpful in seen[0]
    assert report["layers"]["kept"] == [] and "undone" in report["layers"]["by_layer"][helpful]["why"]
    assert torch.allclose(module.weight, weight, atol=1e-6)


def test_the_speech_guard_slows_then_stops_the_language_layers_and_measures_for_real(tiny):
    session = _session(tiny)
    rows = []
    fast = FastConnections(session.model, FastSettings(held_every=0, budget=64 * 2**20), log=_quiet_log,
                           record=rows.append)
    guard = fast.layers.guard
    assert guard is not None and guard.baseline is not None and guard.baseline > 0
    # Real: language traces that scramble speech raise its held-out loss.
    generator = torch.Generator().manual_seed(0)
    for group in fast.layers.groups:
        if bool(group.language.any()):
            group.U = torch.linalg.qr(torch.randn(*group.U.shape, generator=generator))[0]
            group.V = torch.linalg.qr(torch.randn(*group.V.shape, generator=generator))[0]
            group.S = (40.0 * group.sigma).unsqueeze(-1).expand_as(group.S).clone() * group.language.unsqueeze(-1)
            group.live, group._cast = True, {}
    with fast.held():
        scrambled = guard.loss()
    assert scrambled > guard.baseline * 1.001                              # an untrained brain's speech is near uniform
    fast.settings.guard_bound = (scrambled / guard.baseline - 1) / 3
    row = guard.check(fast, fast.layers, moment=300)
    assert row["state"] == "stopped" and row["worse"] > 2 * fast.settings.guard_bound
    with fast.held():
        assert guard.loss() == pytest.approx(guard.baseline, rel=1e-4)      # no longer read: speech as it was
    language = [(g, i) for g in fast.layers.groups for i, layer in enumerate(g.layers) if layer.language]
    others = [(g, i) for g in fast.layers.groups for i, layer in enumerate(g.layers) if not layer.language]
    assert all(float(g.rate[i]) == 0 and g.reading[i] == 0 for g, i in language)
    assert all(float(g.rate[i]) == 1 and g.reading[i] == 1 for g, i in others)
    # Slowed first, past the bound; stopped past twice it (the measurement given).
    fast.settings.guard_bound = 0.05
    fast.layers.begin_day()
    guard.loss = lambda: guard.baseline * (1 + 1.5 * fast.settings.guard_bound)
    for group in fast.layers.groups:
        group.live = True
    assert guard.check(fast, fast.layers, 600)["state"] == "slowed"
    assert all(float(g.rate[i]) == 0.25 for g, i in language)
    guard.loss = lambda: guard.baseline * (1 + 3 * fast.settings.guard_bound)
    assert guard.check(fast, fast.layers, 900)["state"] == "stopped"
    # In a day it is checked every ``guard_every`` moments and its row written.
    fast.layers.begin_day()
    fast.settings.guard_every = 2
    session.fast = fast
    for line in LINES:
        session.perceive(line)
    assert any(r.get("event") == "speech guard" for r in rows)


def test_layer_traces_survive_a_restart_and_an_unsaved_consolidation_is_added_again(tiny, tmp_path):
    session = _session(tiny)
    fast = FastConnections(session.model, FastSettings(budget=64 * 2**20), log=_quiet_log)
    session.fast = fast
    for line in LINES * 3:
        session.perceive(line)
    path = fast.save(sidecar(tmp_path / "life.pt"))
    again = FastConnections(session.model, FastSettings(budget=64 * 2**20), log=_quiet_log)
    said = again.restore(path)
    assert "layer trace(s) taken back" in said
    for one, two in zip(fast.layers.groups, again.layers.groups):
        assert torch.equal(one.S, two.S)
    # A night that kept a layer and saved no checkpoint: a restart adds it again, once.
    fresh = _session(tiny)
    taught = FastConnections(fresh.model, FastSettings(held=256, layer_held=64, budget=64 * 2**20), log=_quiet_log)
    _taught_layers(taught, "hippocampus.retrieval_project", "hippocampus.retrieval_query")
    _, _, module = _layer(taught, "hippocampus.retrieval_project")
    original = module.weight.detach().clone()
    taught.night()
    consolidated = module.weight.detach().clone()
    kept = taught.save(sidecar(tmp_path / "night.pt"))
    with torch.no_grad():
        module.weight.copy_(original)                       # the checkpoint a restart loads: before the night
    restart = FastConnections(fresh.model, FastSettings(budget=64 * 2**20), log=_quiet_log)
    assert "added again" in restart.restore(kept)
    assert torch.allclose(module.weight, consolidated, atol=1e-6)
    restart.restore(kept)                                   # already in it: not added twice
    assert torch.allclose(module.weight, consolidated, atol=1e-6)


def test_layer_consolidations_of_two_nights_that_saved_nothing_are_both_added_again(tiny, tmp_path):
    session = _session(tiny)
    settings = FastSettings(held=256, layer_held=64, budget=64 * 2**20)
    fast = FastConnections(session.model, settings, log=_quiet_log)
    name = "hippocampus.retrieval_project"
    _, _, module = _layer(fast, name)
    original = module.weight.detach().clone()               # the checkpoint: before both nights
    for night in range(2):
        _taught_layers(fast, name, "hippocampus.retrieval_query")
        assert name in fast.night()["report"]["layers"]["kept"]
        if night == 0:
            after_first = module.weight.detach().clone()
        fast.morning(saved=False)                            # neither night saved a checkpoint
    both = module.weight.detach().clone()
    kept = fast.save(sidecar(tmp_path / "life.pt"))
    with torch.no_grad():
        module.weight.copy_(original)
    restart = FastConnections(session.model, settings, log=_quiet_log)
    assert "added again" in restart.restore(kept)
    assert torch.allclose(module.weight, both, atol=1e-6)    # both nights' consolidations, once each
    # A checkpoint that holds the first night's (a night saved it; its morning never came): the second's only.
    with torch.no_grad():
        module.weight.copy_(after_first)
    FastConnections(session.model, settings, log=_quiet_log).restore(kept)
    assert torch.allclose(module.weight, both, atol=1e-6)


def test_a_consolidation_whose_entries_sum_to_nothing_is_not_taken_for_the_weight_before_it(tiny):
    """A layer's change whose entries sum to zero (inputs after a norm are centred) leaves the sum of the
    weight's entries as it was: a checkpoint that holds it is still known from one that does not, and
    nothing is added twice. An older sidecar's fingerprint (the sum alone) is still read."""
    from brain.plasticity_layers import fingerprint

    session = _session(tiny)
    fast = FastConnections(session.model, FastSettings(budget=64 * 2**20), log=_quiet_log)
    name = "hippocampus.retrieval_project"
    _, _, module = _layer(fast, name)
    with torch.no_grad():
        module.weight[0, :2] = torch.tensor([0.25, 0.75])
    A = torch.zeros(module.out_features, 1)
    A[0, 0] = 0.125
    B = torch.zeros(module.in_features, 1)
    B[0, 0], B[1, 0] = 1.0, -1.0                                # its entries sum to nothing, exactly
    weight = module.weight.detach().clone()
    with torch.no_grad():
        module.weight.add_(A @ B.T)                             # the checkpoint holds the night's change
    held = module.weight.detach().clone()
    step = {"A": A, "B": B, "before": fingerprint(weight), "fingerprint": fingerprint(held)}
    assert fast._add_unsaved_layers({name: [step]}) == []
    assert torch.equal(module.weight, held)                      # not added twice
    with torch.no_grad():
        module.weight.copy_(weight)                             # a checkpoint from before it: added again
    old = {**step, "before": float(weight.double().sum()), "fingerprint": float(held.double().sum())}
    assert fast._add_unsaved_layers({name: [old]}) == [name]      # an older sidecar's sums still read
    assert torch.allclose(module.weight, held, atol=1e-6)


def test_a_moments_layer_writing_keeps_within_its_time_and_the_rest_waits_its_turn(tiny):
    session = _session(tiny)
    fast = FastConnections(session.model, FastSettings(held_every=0, budget=64 * 2**20, layer_ms=1e-9),
                           log=_quiet_log)
    assert len(fast.layers.groups) > 1
    session.fast = fast
    for line in LINES * 5:
        session.perceive(line)
    assert fast.layers.deferred > 0                                     # past its time: the rest waited
    written = [g for g in fast.layers.groups if float(g.writes.sum()) > 0]
    assert len(written) >= 3                                            # each group has its turn


def test_a_reward_error_that_never_changes_stops_mattering_and_a_change_matters(tiny):
    from brain.plasticity_layers import importance

    model = Brain(tiny).eval()
    baseline = {}

    def moment(rpe):
        return {"observation": {"affect_targets": {"valence": torch.tensor([rpe]), "arousal": torch.tensor([0.5])}},
                "salience": torch.tensor([0.5]), "acetylcholine": torch.tensor([0.0])}

    first = importance(moment(0.85), model, baseline=baseline)
    for _ in range(600):
        steady = importance(moment(0.85), model, baseline=baseline)
    worse = importance(moment(0.2), model, baseline=baseline)
    assert first["gate"] > 0.3 and steady["gate"] < FastSettings().floor      # the same every moment: dull
    assert worse["gate"] > 0.5 and worse["sign"] == -1.0                      # worse than it usually goes
