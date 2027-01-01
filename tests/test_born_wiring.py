"""How its wiring forms: born over-connected, sensitive periods, spontaneous waves, traces in the fused
layers (``brain/plasticity.py``, ``brain/plasticity_layers.py``, ``brain/sensitive_periods.py``,
``brain/spontaneous.py``).

What it promises:

* a brain with an age is born over-connected: every connectome candidate open at once at a small gate,
  within its budget (a prioritised subset past it, said in the log); the nights prune those the keep or
  let-go test lets go, more staying open in infancy and fewer as it ages; what stays open survives a
  restart;
* plasticity depends on age and part: the senses settle first, the front of the brain last, memory
  never; the day's traces, the day's steps and the night's training each part at its rate; configurable
  at birth (``cfg.sensitive_periods``);
* its own spontaneous waves (structured, travelling; never words) write its connections and leave its
  working state and memories as they were;
* a GRU cell (the hippocampus's memory cell), an attention's projections and an embedding table carry
  day traces: the call computes with ``W + F``, the slow weights stay to the bit; a tied embedding reads
  its head's trace;
* a voice's bridge attached to a living brain is traced at once.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from brain.brain import Brain  # noqa: E402
from brain.config import Config, apply_overrides  # noqa: E402
from brain.interface import InteractionSession  # noqa: E402
from brain.plasticity import FastConnections, FastSettings, born_share  # noqa: E402
from brain.sensitive_periods import HUMAN, Periods, install_night, kind_of, parse  # noqa: E402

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
    return InteractionSession(Brain(cfg).eval(), cfg, torch.device("cpu"), ear_backend="learned")


class Clock:
    def __init__(self, now: float = 1000.0):
        self.now = now

    def __call__(self) -> float:
        return self.now


def _quiet(line: str) -> None:
    return None


# ------------------------------------------------------------------ sensitive periods
def test_the_senses_settle_first_the_front_last_and_memory_never():
    periods = Periods(spec="human")
    for age in (0.0, 0.4):
        assert all(value == 1.0 for value in periods.rates(age).values())        # an infant: all plastic
    at = {age: periods.rates(age) for age in (3.0, 10.0, 25.0)}
    assert at[3.0]["senses"] < at[3.0]["language"] < at[3.0]["front"] == 1.0
    assert at[10.0]["senses"] < at[10.0]["regulation"] < at[10.0]["association"] < at[10.0]["front"]
    assert all(at[a]["memory"] == 1.0 for a in at)
    assert all(at[25.0][k] >= HUMAN[k].floor for k in HUMAN)
    assert at[25.0]["front"] < 1.0 and at[25.0]["senses"] == pytest.approx(HUMAN["senses"].floor, abs=1e-3)
    assert Periods(spec="off").rates(25.0) == {k: 1.0 for k in HUMAN}
    changed = parse("human,front=30/20/0.6")
    assert changed["front"].peak == 30 and changed["senses"] == HUMAN["senses"]
    with pytest.raises(ValueError):
        parse("human,cortex=1/2/0.3")
    # Each part has its kind; a pathway's is its target's.
    assert kind_of("visual_cortex.encoder.weight") == "senses" and kind_of("prefrontal_cortex.x") == "front"
    assert kind_of("hippocampus.memory_cell.weight_ih") == "memory" and kind_of("narrative.w") == "memory"
    assert kind_of("connectome.pathways.self->production.up.weight") == "language"


def test_every_part_of_the_brain_has_its_period_and_a_life_is_born_with_the_table(tiny):
    from brain.sensitive_periods import PARTS

    brain = Brain(dataclasses.replace(tiny, modalities=("text", "hearing", "vision", "scene")))
    assert {name for name, _ in brain.named_children()} - {"connectome"} <= set(PARTS)
    assert tiny.sensitive_periods == "human"
    assert apply_overrides(tiny, ["sensitive_periods=off"]).sensitive_periods == "off"


def test_the_days_traces_write_at_each_parts_plasticity(tiny):
    session = _session(tiny)
    age = {"years": 25.0}
    fast = FastConnections(session.model, FastSettings(held_every=0, born_until=0), log=_quiet,
                           age=lambda: age["years"])
    periods = Periods(tiny)
    assert fast.traces["self->production"].plastic == pytest.approx(periods.kind("language", 25.0))
    assert fast.traces["reading->hippocampus"].plastic == 1.0                       # memory: for life
    group, i = fast.layers.where["visual_cortex.slot_attention.gru.weight_ih"]
    assert float(group.period[i]) == pytest.approx(periods.kind("senses", 25.0))
    young = FastConnections(session.model, FastSettings(held_every=0, born_until=0), log=_quiet, age=lambda: 0.0)
    assert all(float(g.period.min()) == 1.0 for g in young.layers.groups)
    # A part's plasticity scales what one moment writes: the same moment, half the rate, a smaller write.
    for plastic in (1.0, 0.25):
        trace = young.traces["reading->basal_ganglia"]
        trace.U.zero_(), trace.S.zero_(), trace.V.zero_()
        trace.plastic = plastic
        young.scales["basal_ganglia"] = 100.0
        k = torch.nn.functional.normalize(torch.randn(trace.V.shape[0]), dim=0)
        young._write(trace, k, torch.ones(trace.U.shape[0]), 0.4)
        if plastic == 1.0:
            full = trace.norm()
    assert trace.norm() == pytest.approx(0.25 * full, rel=1e-4)


def test_the_day_learners_steps_and_the_nights_training_go_by_each_parts_plasticity(tiny):
    from brain.day_learning import DayLearner

    brain = Brain(tiny)
    day = DayLearner(brain, log=_quiet)
    rates = day.at_age(Periods(tiny), 10.0)
    assert rates["cerebellum"] == pytest.approx(Periods(tiny).kind("body", 10.0))
    assert rates["critic"] == pytest.approx(Periods(tiny).kind("regulation", 10.0)) and rates["critic"] < 1

    # The night: each part's parameters stepped at the night's rate times its plasticity.
    model = torch.nn.ModuleDict({"visual_cortex": torch.nn.Linear(4, 4), "prefrontal_cortex": torch.nn.Linear(4, 4),
                                 "hippocampus": torch.nn.Linear(4, 4)})
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.0)
    names = [[n for n, _ in model.named_parameters()]]

    class Trainer:
        pass
    trainer = Trainer()
    trainer.optimizer, trainer._group_names = optimizer, names
    said = []
    assert install_night(trainer, Periods(spec="human"), 0.0, log=said.append) is not None
    assert "full rate" in said[-1]                                    # an infant: nothing wrapped
    assert install_night(trainer, Periods(spec="human"), 20.0, log=said.append)["senses"] < 1
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    model["visual_cortex"].weight.grad = torch.ones(4, 4)
    model["prefrontal_cortex"].weight.grad = torch.ones(4, 4)
    model["hippocampus"].weight.grad = torch.ones(4, 4)
    optimizer.step()
    moved = {n: float((p.detach() - before[n]).abs().mean()) for n, p in model.named_parameters()
             if n.endswith("weight")}
    periods = Periods(spec="human")
    assert moved["hippocampus.weight"] == pytest.approx(0.01, rel=1e-3)          # Adam's first step: lr
    assert moved["visual_cortex.weight"] == pytest.approx(0.01 * periods.kind("senses", 20.0), rel=1e-3)
    assert moved["prefrontal_cortex.weight"] == pytest.approx(0.01 * periods.kind("front", 20.0), rel=1e-3)
    assert all(g["lr"] == 0.01 for g in optimizer.param_groups)                   # its rates as they were
    assert all(p.grad is not None for p in model.parameters() if p.dim() == 2)


def test_a_parameter_that_joins_the_nights_optimizer_later_is_stepped_at_its_parts_plasticity():
    """A pathway the night forms (``connectome_training.form``: ``optim.attach_parameters``) joins the
    optimizer after its rates were installed: it is stepped too, at the plasticity of the part it feeds."""
    model = torch.nn.ModuleDict({"visual_cortex": torch.nn.Linear(4, 4), "prefrontal_cortex": torch.nn.Linear(4, 4)})
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.0)

    class Trainer:
        pass
    trainer = Trainer()
    trainer.optimizer, trainer._group_names = optimizer, [[n for n, _ in model.named_parameters()]]
    install_night(trainer, Periods(spec="human"), 20.0, log=_quiet)
    formed = torch.nn.Parameter(torch.zeros(4, 4))                   # a pathway into the senses, formed tonight
    optimizer.param_groups[0]["params"].append(formed)
    trainer._group_names = [trainer._group_names[0] + ["connectome.pathways.reading->senses.up.weight"]]
    for parameter in list(model.parameters()) + [formed]:
        parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    assert float(formed.detach().abs().mean()) == pytest.approx(0.01 * Periods(spec="human").kind("senses", 20.0),
                                                                rel=1e-3)


# ------------------------------------------------------------------ born over-connected
def test_a_newborn_has_every_candidate_pathway_open_weakly_and_a_small_pc_a_prioritised_subset(tiny):
    session = _session(tiny)
    said = []
    fast = FastConnections(session.model, FastSettings(held_every=0), log=said.append, age=lambda: 0.0)
    connectome = session.model.connectome
    others = [c for c in connectome.candidates if c not in fast.main]
    assert sorted(fast.exuberant) == sorted(others) and set(fast.traces) == set(connectome.candidates)
    assert all(fast.traces[n].gate == FastSettings().born_gate for n in others)
    assert any("born over-connected" in line for line in said)
    session.fast = fast
    for line in LINES * 2:
        session.perceive(line)
    assert sum(1 for n in others if fast.traces[n].writes) > len(others) // 2     # early signals spread widely
    # A small machine: only what its budget holds, the main pathways' targets first, and the log says why.
    small = []
    tight = FastConnections(session.model, FastSettings(held_every=0, budget=4 * 2**20, born_share=0.05),
                            log=small.append, age=lambda: 0.0)
    assert 0 < len(tight.exuberant) < len(others)
    assert any("left closed: the budget" in line for line in small)
    assert tight.exuberant[0].endswith("->hippocampus")
    # Older, fewer open; past its exuberant years, none.
    assert born_share(0.0, 12.0) == 1.0 and born_share(6.0, 12.0) == 0.5 and born_share(13.0, 12.0) == 0.0
    older = FastConnections(session.model, FastSettings(held_every=0), log=_quiet, age=lambda: 6.0)
    assert abs(len(older.exuberant) - len(others) / 2) <= 1
    assert FastConnections(session.model, FastSettings(), log=_quiet, age=lambda: 20.0).exuberant == []
    assert FastConnections(session.model, FastSettings(), log=_quiet).exuberant is None    # no age: none


def test_the_nights_prune_what_never_came_to_matter_more_staying_open_in_infancy(tiny, tmp_path):
    from brain.plasticity import sidecar

    session = _session(tiny)
    clock, age = Clock(), {"years": 0.0}
    fast = FastConnections(session.model, FastSettings(held_every=3, least=2), clock=clock, log=_quiet,
                           age=lambda: age["years"])
    session.fast = fast
    for line in LINES * 4:
        session.perceive(line)
        clock.now += 1.0
    opened = list(fast.exuberant)
    decision = fast.night()
    born = decision["report"]["born"]
    assert len(born["formed"]) + born["stay"] + len(born["pruned"]) == len(opened)
    assert born["stay"] == len(fast.exuberant) and not born["pruned"]          # a newborn's all stay open
    assert "born over-connected" in decision["summary"]
    assert all(n in fast.traces and fast.traces[n].writes == 0 for n in fast.exuberant)  # open again, empty
    for name in born["formed"]:
        assert name in session.model.connectome.pathways                      # kept: it became a pathway
    # Older: the night keeps open only as many as its age allows, those closest to helping first.
    age["years"] = 9.0
    for line in LINES * 4:
        session.perceive(line)
        clock.now += 1.0
    before = list(fast.exuberant)
    decision = fast.night()
    born = decision["report"]["born"]
    pool = len([c for c in session.model.connectome.candidates if c not in fast.main])
    assert born["stay"] <= born["allowance"] == round(born_share(9.0, 12.0) * pool)
    assert born["pruned"] and set(born["pruned"]) <= set(before) and not set(born["pruned"]) & set(fast.exuberant)
    assert all(decision["report"]["traces"][n].get("pruned") for n in born["pruned"])
    # What stays open survives a restart (beside the checkpoint).
    path = sidecar(tmp_path / "brain.pt")
    assert fast.save(path) is not None
    again = FastConnections(session.model, FastSettings(), log=_quiet, age=lambda: 0.0)
    assert len(again.exuberant) > len(fast.exuberant)                          # a newborn's plan, before
    again.restore(path)
    assert again.exuberant == fast.exuberant
    assert {n for n, t in again.traces.items() if t.exuberant} == set(fast.exuberant) - set(
        session.model.connectome.pathways)


# ------------------------------------------------------------------ spontaneous waves
def test_spontaneous_waves_travel_are_structured_and_are_never_words():
    import numpy as np

    from brain.spontaneous import Waves, due

    waves = Waves(size=32, samples=1600, sample_rate=16000, seed=3)
    frames = [waves.frame(0, step) for step in (0.0, 0.5)] + [waves.frame(m) for m in range(1, 6)]
    assert all(f.shape == (32, 32, 3) and f.dtype == np.float32 and 0 <= f.min() and f.max() <= 1 for f in frames)
    assert np.allclose(frames[0][:, :, 0], frames[0][:, :, 2])                 # no colour: a wave of activity
    peaks = [np.unravel_index(f[:, :, 0].argmax(), (32, 32)) for f in frames[2:]]
    assert len(set(peaks)) > 1                                                 # it travels
    active = frames[3][:, :, 0] > 0.5
    assert 0 < active.mean() < 0.5                                             # a patch, not the whole field
    sound = waves.sound(0)
    spectrum = np.abs(np.fft.rfft(sound))
    top = np.argsort(spectrum)[-5:]
    assert sound.shape == (1600,) and (top.max() - top.min()) < 0.25 * len(spectrum)   # neighbouring frequencies
    assert due("infancy", 0.5) and not due("infancy", 2.0) and not due("off", 0.0)
    assert due("infancy+night", 20.0, night=True) and not due("infancy", 20.0, night=True)


def test_its_own_waves_write_its_connections_and_leave_its_state_and_memories_as_they_were(tiny):
    from brain.spontaneous import live

    session = _session(tiny)
    fast = FastConnections(session.model, FastSettings(held_every=0), log=_quiet, age=lambda: 0.0)
    session.fast = fast
    session.perceive("hello there")
    memory = session.state.memory.clone()
    episodes, frames = len(session.episodic), list(session.frames)
    seen = []
    original = session.model.moment

    def watching(*args, **kwargs):
        seen.append(kwargs.get("text"))
        return original(*args, **kwargs)
    session.model.moment = watching
    said = []
    done = live(session, moments=6, seed=1, log=said.append)
    assert done["moments"] == 6 and done["pathways"] and done["layers"] > 0
    pad = session.tokenizer.pad_id
    assert all(bool(text.eq(pad).all()) for text in seen)                     # never a word
    assert torch.equal(session.state.memory, memory) and len(session.episodic) == episodes
    assert [f.shape for f in session.frames] == [f.shape for f in frames]
    assert all(len(t.held.rows) == 0 for t in fast.traces.values())             # never held out
    assert "spontaneous waves" in said[0]


# ------------------------------------------------------------------ traces where there were none
def test_the_memory_cell_the_attentions_and_the_tables_carry_day_traces_and_the_slow_weights_stay(tiny):
    session = _session(tiny)
    model = session.model
    before = {n: t.detach().clone() for n, t in model.state_dict().items()}
    fast = FastConnections(model, FastSettings(held_every=0, budget=64 * 2**20, born_until=0), log=_quiet)
    session.fast = fast
    for line in LINES * 3:
        session.perceive(line)
    for name in ("hippocampus.memory_cell.weight_ih", "hippocampus.memory_cell.weight_hh",
                 "language_production.blocks.0.attention.in_proj_weight.q", "language_cortex.embedding"):
        group, i = fast.layers.where[name]
        assert float(group.writes[i]) > 0 and float(group.S[i].norm()) > 0, name
    after = model.state_dict()
    assert all(torch.equal(after[n], t) for n, t in before.items())
    # The call computes with W + F, and the parameter is its own again after it.
    cell = model.hippocampus.memory_cell
    x, h = torch.randn(2, cell.input_size), torch.randn(2, cell.hidden_size)
    g_ih, i_ih = fast.layers.where["hippocampus.memory_cell.weight_ih"]
    g_hh, i_hh = fast.layers.where["hippocampus.memory_cell.weight_hh"]
    wanted = torch._VF.gru_cell(x, h, cell.weight_ih + g_ih.change(i_ih), cell.weight_hh + g_hh.change(i_hh),
                                cell.bias_ih, cell.bias_hh)
    assert torch.allclose(cell(x, h), wanted, atol=1e-5)
    assert "weight_ih" not in vars(cell) and cell.weight_ih is cell._parameters["weight_ih"]
    attention = model.language_production.blocks[0].attention
    q = torch.randn(3, 1, attention.embed_dim)                               # [L, N, E]
    delta = torch.cat([fast.layers.where[f"language_production.blocks.0.attention.in_proj_weight.{p}"][0].change(
        fast.layers.where[f"language_production.blocks.0.attention.in_proj_weight.{p}"][1]) for p in "qkv"])
    plain = torch.nn.functional.multi_head_attention_forward(
        q, q, q, attention.embed_dim, attention.num_heads,
        attention.in_proj_weight + delta, attention.in_proj_bias, None, None, False, 0.0,
        attention.out_proj.weight, attention.out_proj.bias, training=False, need_weights=False)[0]
    seq = q.transpose(0, 1) if attention.batch_first else q
    got = attention(seq, seq, seq, need_weights=False)[0]
    assert torch.allclose(got.transpose(0, 1) if attention.batch_first else got, plain, atol=1e-4)
    assert "in_proj_weight" not in vars(attention)
    # The table: its trace's rows for the ids read; the tied table reads its head's trace.
    table = model.language_cortex.embedding
    g, i = fast.layers.where["language_cortex.embedding"]
    ids = torch.tensor([[3, 7, 3]])
    assert torch.allclose(table(ids), table.weight[ids] + g.change(i).T[ids], atol=1e-5)
    tied = model.language_production.embedding
    g, i = fast.layers.where["language_production.head"]
    assert torch.allclose(tied(ids), tied.weight[ids] + g.change(i)[ids], atol=1e-5)
    fast.layers.remove()
    assert torch.equal(cell(x, h), torch._VF.gru_cell(x, h, cell.weight_ih, cell.weight_hh, cell.bias_ih,
                                                      cell.bias_hh))
    assert torch.equal(table(ids), table.weight[ids])


def test_the_fused_layers_day_weights_are_not_made_again_for_every_call(tiny, monkeypatch):
    """A moment's many calls (a reply's tokens, the slot attention's rounds) share one day weight: a GRU cell
    reads its traces at its gates and makes none; an attention's ``W + F`` is made once each time its
    traces or its weight change, and is what the trace and the weight now say."""
    from brain.plasticity_layers import _Group

    session = _session(tiny)
    model = session.model
    fast = FastConnections(model, FastSettings(held_every=0, budget=64 * 2**20, born_until=0), log=_quiet)
    session.fast = fast
    for line in LINES * 3:
        session.perceive(line)
    made = []
    real = _Group.change
    monkeypatch.setattr(_Group, "change", lambda self, index: made.append(index) or real(self, index))
    cell, attention = model.hippocampus.memory_cell, model.language_production.blocks[0].attention
    x, h = torch.randn(2, cell.input_size), torch.randn(2, cell.hidden_size)
    q = torch.randn(1, 3, attention.embed_dim) if attention.batch_first else torch.randn(3, 1, attention.embed_dim)
    with torch.no_grad():
        for _ in range(20):
            cell(x, h)
            attention(q, q, q, need_weights=False)
    assert made == []                                                     # no weight made a call

    def plain():
        delta = torch.cat([real(*fast.layers.where[f"language_production.blocks.0.attention.in_proj_weight.{p}"])
                           for p in "qkv"])
        with torch.no_grad():
            return torch.nn.functional.multi_head_attention_forward(
                q.transpose(0, 1) if attention.batch_first else q, *(q.transpose(0, 1) if attention.batch_first
                                                                     else q,) * 2,
                attention.embed_dim, attention.num_heads, attention.in_proj_weight + delta, attention.in_proj_bias,
                None, None, False, 0.0, attention.out_proj.weight, attention.out_proj.bias, training=False,
                need_weights=False)[0]

    def got():
        with torch.no_grad():
            out = attention(q, q, q, need_weights=False)[0]
        return out.transpose(0, 1) if attention.batch_first else out

    with torch.no_grad():
        attention.in_proj_weight.add_(0.1)                              # the weight changed (a day's step)
    assert torch.allclose(got(), plain(), atol=1e-4)
    attention(q, q, q, need_weights=False)                               # the next moment's write
    fast.layers.write(1.0, 1.0, False)
    assert torch.allclose(got(), plain(), atol=1e-4)
    attention.in_proj_weight.grad = None
    attention(q, q, q, need_weights=False)[0].sum().backward()           # a gradient still reaches it
    assert attention.in_proj_weight.grad is not None and float(attention.in_proj_weight.grad.abs().sum()) > 0


def test_a_night_makes_a_tables_trace_permanent_in_its_own_orientation(tiny):
    session = _session(tiny)
    fast = FastConnections(session.model, FastSettings(held_every=0, born_until=0), log=_quiet)
    session.fast = fast
    for line in LINES * 2:
        session.perceive(line)
    table = session.model.language_cortex.embedding
    g, i = fast.layers.where["language_cortex.embedding"]
    before = table.weight.detach().clone()
    done = fast.layers.consolidate(["language_cortex.embedding"])["language_cortex.embedding"]
    added = table.weight.detach() - before
    assert torch.allclose(added, done["A"] @ done["B"].T, atol=1e-6)
    assert torch.allclose(added, float(done["lambda"]) * g.change(i).T, atol=1e-5)
    fast.layers.undo({"language_cortex.embedding": done})
    assert torch.allclose(table.weight, before, atol=1e-6)


def test_a_voices_bridge_attached_to_a_living_brain_is_traced_at_once(tiny):
    from brain.regions.voice_bridge import VoiceBridge
    from brain.plasticity_layers import adopt

    session = _session(dataclasses.replace(tiny, modalities=("text",)))
    fast = FastConnections(session.model, FastSettings(held_every=0, born_until=0), log=_quiet)
    assert "voice_bridge.project" not in fast.layers.where
    session.model.voice_bridge = VoiceBridge(64, 32)
    assert adopt(session.model, "voice_bridge") == ["voice_bridge.project"]
    group, i = fast.layers.where["voice_bridge.project"]
    session.fast = fast
    bridge = session.model.voice_bridge
    for line in LINES * 3:
        outputs = session.perceive(line)
        bridge(outputs["memory_latent"].float())
    assert float(group.writes[i]) > 0                                   # it adjusts by day from the start
    assert adopt(session.model, "voice_bridge") == []                   # once


def test_a_newborn_life_is_born_over_connected_and_begins_with_its_own_waves(tmp_path):
    from test_day_learning import _living

    living = _living(tmp_path, "--day-learning", "off", "--no-mind", "--spontaneous-moments", "4")
    try:
        fast = living.fast
        assert fast.years() is not None and fast.years() < 1.0                 # its age, as its curriculum's
        assert fast.exuberant and all(fast.traces[n].exuberant for n in fast.exuberant)
        assert fast.moments >= 3 and any(t.writes for t in fast.traces.values())  # its waves, before its day
        assert all(len(t.held.rows) == 0 for t in fast.traces.values())
        living._day_morning(saved=False)                     # a morning in infancy: a new day, its waves again
        assert fast.moments >= 3 and fast.learning
    finally:
        living.close()
    adult = _living(tmp_path, "--day-learning", "off", "--no-mind", "--spontaneous-waves", "off")
    try:
        assert adult.fast.moments == 0                                          # none asked for
    finally:
        adult.close()
