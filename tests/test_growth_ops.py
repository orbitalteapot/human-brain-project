"""Growing the core three ways, each keeping what it is.

* just after each kind of growth (deeper, wider, remembering more) the brain computes
  what it did — the workspace exactly where the sums are the same, within float rounding
  where they run over more terms;
* the optimizer state is extended correctly: every existing moment kept, the new
  parameters fresh (deeper) or with zero first moments and the copied unit's second
  moments (wider), and undoing a growth puts everything back;
* a checkpoint saved after growth loads — moments by parameter name — and trains;
* the continuity measures (``brain/eval/growth.py``, as ``body_change.py`` does for a new
  body) show no break: every tensor carried, the autobiography kept with the growth told,
  self-predictions unchanged, every memory found;
* the night chooses among the ways with the credit it gives every plan.
"""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_sleep import journal, tiny, trainer  # noqa: E402,F401

from brain.agency.tuning import GROWTH_PLANS, PLANS, Tuner, tune  # noqa: E402
from brain.brain import Brain  # noqa: E402
from brain.curriculum import Curriculum  # noqa: E402
from brain.eval import growth as continuity  # noqa: E402
from brain.growth import measure, ops  # noqa: E402
from brain.training import LifespanTrainer  # noqa: E402

TOL = 1e-5


@pytest.fixture
def deep(tiny):
    """Two workspace layers, no dropout: outputs comparable in training mode too. Plain
    AdamW's moments, wherever bitsandbytes is installed too: these tests check how they are
    extended, and an 8-bit state is restarted instead (brain/growth/ops.py)."""
    cfg = dataclasses.replace(tiny, transformer_layers=2, dropout=0.0, use_8bit_optimizer=False)
    torch.manual_seed(0)
    return LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=200,
                           curriculum=Curriculum(cfg))


def workspace_out(model, seed: int = 0) -> torch.Tensor:
    torch.manual_seed(seed)
    x = torch.randn(2, 7, model.cfg.model_dim)
    model.eval()
    with torch.no_grad():
        return model.prefrontal_cortex.workspace(x)


def target_out(trainer, seed: int = 0) -> torch.Tensor:
    torch.manual_seed(seed)
    x = torch.randn(2, 7, trainer.cfg.model_dim)
    with torch.no_grad():
        return trainer.target["prefrontal_cortex"].workspace(x)


def text_step(trainer, seed: int = 3) -> float:
    """A training step of the whole trainer (a text step does not pass the workspace)."""
    g = torch.Generator().manual_seed(seed)
    tokens = torch.randint(1, 200, (2, trainer.cfg.sequence_length, trainer.cfg.text_tokens), generator=g)
    trainer.model.train()
    return float(trainer.step("text", {"text": tokens})["loss"])


def workspace_step(trainer, seed: int = 3) -> float:
    """An optimizer step through the workspace (as a media step's gradient reaches it)."""
    torch.manual_seed(seed)
    trainer.model.train()
    trainer.optimizer.zero_grad(set_to_none=True)
    out = trainer.model.prefrontal_cortex.workspace(torch.randn(2, 7, trainer.cfg.model_dim))
    loss = (out - 1.0).pow(2).mean()
    loss.backward()
    trainer.optimizer.step()
    trainer.target.update(trainer.model)
    return float(loss.detach())


def moments(trainer):
    names = {id(p): n for n, p in trainer.model.named_parameters()}
    names.update({id(p): f"narrative.{n}" for n, p in trainer.narrative.named_parameters()})
    return {names[id(p)]: {k: (v.clone() if torch.is_tensor(v) else v) for k, v in st.items()}
            for p, st in trainer.optimizer.state.items() if id(p) in names}


# ------------------------------------------------------------------ the same function
def test_each_kind_of_growth_keeps_what_it_computes(deep):
    workspace_step(deep)                           # moments exist, the target has moved
    before, before_target = workspace_out(deep.model), target_out(deep)
    probe = Brain(deep.cfg)
    probe.load_state_dict(deep.model.state_dict())

    growth = ops.deepen(deep)
    assert torch.equal(workspace_out(deep.model), before)          # exactly: x + 0
    assert torch.equal(target_out(deep), before_target)
    assert deep.cfg.transformer_layers == 3

    growth = ops.widen(deep, units=64)
    assert growth.after["ffn_hidden"] == growth.before["ffn_hidden"] + 64
    assert torch.allclose(workspace_out(deep.model), before, atol=TOL, rtol=0)
    assert torch.allclose(target_out(deep), before_target, atol=TOL, rtol=0)
    assert deep.cfg.workspace_ffn_hidden == growth.after["ffn_hidden"]

    # The whole brain thinks what it thought (the eval's self-prediction probe).
    from brain.eval.body_change import self_predictions

    check = self_predictions(probe, deep.model, deep.cfg, deep.cfg, tolerance=TOL)
    assert check.passed, check.detail


def test_new_units_learn_and_differ_from_the_ones_they_copied(deep):
    growth = ops.widen(deep, units=64, seed=1)
    hidden = growth.before["ffn_hidden"]
    ffn = deep.model.prefrontal_cortex.workspace.layers[0].ffn
    assert torch.count_nonzero(ffn.down_proj.weight[:, hidden:]) == 0
    workspace_step(deep)
    workspace_step(deep, seed=4)
    # The outgoing weights receive their own gradient, so the new units start to matter...
    assert torch.count_nonzero(ffn.down_proj.weight[:, hidden:]) > 0
    # ...and none is a copy of another: the noise and their own gradients set them apart.
    gate = ffn.gate_proj.weight
    distance = torch.cdist(gate[hidden:], gate[:hidden]).min()
    assert distance > 0


def test_remembering_more_keeps_every_episode(deep):
    store = deep.episodic
    store.capacity = 8
    for i in range(11):                            # a full ring that has wrapped
        store.write(torch.randn(deep.cfg.model_dim), text=f"episode {i}", timestamp=float(i))
    held = {e.text for e in store.episodes if e is not None}
    assert len(held) == 8 and store.pointer != 0
    deep.cfg.episodic_capacity = 8
    keys = {e.text: store.vectors[e.index].clone() for e in store.episodes if e is not None}
    growth = ops.grow_memory(deep, capacity=12)
    assert store.capacity == 12 == deep.cfg.episodic_capacity and len(store) == 8
    for text, vector in keys.items():
        assert store.search(vector.float(), top_k=1)[0].text == text
    store.write(torch.randn(deep.cfg.model_dim), text="episode 11", timestamp=11.0)
    assert {e.text for e in store.episodes if e is not None} == held | {"episode 11"}
    growth.take_back()
    assert store.capacity == 8 and len(store) == 8
    assert "episode 3" not in {e.text for e in store.episodes if e is not None}   # the oldest went


# ------------------------------------------------------------------ the optimizer
def test_the_optimizer_state_is_extended_correctly(deep):
    workspace_step(deep)
    text_step(deep)
    saved = moments(deep)
    groups = [len(g["params"]) for g in deep.optimizer.param_groups]

    growth = ops.widen(deep, units=64, seed=2)
    hidden = growth.before["ffn_hidden"]
    after = moments(deep)
    for name, state in saved.items():
        new = after[name]
        assert new["step"] == state["step"], name
        for key in ("exp_avg", "exp_avg_sq"):
            old, now = state[key], new[key]
            if old.shape == now.shape:
                assert torch.equal(old, now), name
                continue
            dim = 0 if "gate_proj" in name or "up_proj" in name else 1
            assert "workspace" in name and "ffn" in name, name
            assert torch.equal(now.narrow(dim, 0, hidden), old), name
            added = now.narrow(dim, hidden, now.shape[dim] - hidden)
            if key == "exp_avg":
                assert torch.count_nonzero(added) == 0
            else:                                  # the copied units' own scale
                assert added.shape[dim] == 64 and float(added.min()) >= 0
                for column in range(added.shape[dim]):
                    match = (old.narrow(dim, 0, hidden) - added.narrow(dim, column, 1)).abs()
                    assert float(match.flatten(1).amax(1).min() if dim == 0 else
                                 match.amax(0).min()) == 0.0
    assert [len(g["params"]) for g in deep.optimizer.param_groups] == groups   # same objects

    layer = ops.deepen(deep)
    assert [len(g["params"]) for g in deep.optimizer.param_groups] != groups
    assert all(p not in deep.optimizer.state for p in layer.params)            # fresh
    assert {id(p) for p in layer.params} <= {id(p) for p in deep._trainable}
    workspace_step(deep)                           # and it steps
    assert all(p in deep.optimizer.state for p in layer.params)

    layer.take_back()
    growth.take_back()
    back = moments(deep)
    for name, state in saved.items():
        assert back[name]["exp_avg"].shape == state["exp_avg"].shape, name
    assert [len(g["params"]) for g in deep.optimizer.param_groups] == groups
    assert deep.cfg.transformer_layers == 2 and deep.cfg.workspace_ffn_hidden == 0


# ------------------------------------------------------------------ saved and loaded
def test_a_checkpoint_saved_after_growth_loads_and_trains(deep, tmp_path):
    from brain.config import read_config_sidecar

    workspace_step(deep)
    ops.widen(deep, units=64)
    ops.deepen(deep)
    workspace_step(deep, seed=5)
    text_step(deep, seed=5)
    path = tmp_path / "grown.pt"
    assert deep.save(path)["saved"]
    cfg = read_config_sidecar(path)
    assert cfg.transformer_layers == 3 and cfg.workspace_ffn_hidden == deep.cfg.workspace_ffn_hidden
    torch.manual_seed(1)
    again = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=200,
                            curriculum=Curriculum(cfg))
    again.load(path)
    for (name, a), (_, b) in zip(sorted(deep.model.state_dict().items()),
                                 sorted(again.model.state_dict().items())):
        assert torch.equal(a, b), name
    # Every parameter's moments are its own, found by name — not by position.
    mine, theirs = moments(deep), moments(again)
    assert set(mine) == set(theirs)
    for name in mine:
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(mine[name][key], theirs[name][key]), name
    assert torch.equal(workspace_out(again.model), workspace_out(deep.model))
    loss = text_step(again, seed=6)
    assert loss == loss and loss < 100
    before = workspace_out(again.model)
    workspace_step(again, seed=7)                  # the grown workspace trains
    assert not torch.equal(workspace_out(again.model), before)


def test_continuity_after_growth_shows_no_break(deep, tmp_path):
    workspace_step(deep)
    for i in range(5):
        deep.episodic.write(torch.randn(deep.cfg.model_dim), text=f"moment {i}", timestamp=float(i))
    deep.self_model.remember_self(kind="name", text="I was named Nova.")
    first = tmp_path / "before.pt"
    deep.save(first)
    before = torch.load(first, weights_only=False)
    probe = Brain(dataclasses.replace(deep.cfg))
    probe.load_state_dict(deep.model.state_dict())
    from brain.memory import EpisodicStore

    store_before = EpisodicStore.load(first.with_suffix(".pt.episodes"))

    for kind in ("deepen", "widen", "memory"):
        growth = ops.grow(deep, kind, stores=[deep.episodic])
        deep.self_model.remember_self(kind="growth", text=f"I grew: {growth.detail}.")
    second = tmp_path / "after.pt"
    deep.save(second)
    after = torch.load(second, weights_only=False)
    report = continuity.continuity(before, after, probe, deep.model, deep.cfg, deep.cfg,
                                   store_before=store_before, store_after=deep.episodic)
    assert report.passed, continuity.lines(report)
    assert {c.name for c in report.checks} >= {"carried", "autobiography", "memory", "self-predictions"}


# ------------------------------------------------------------------ the budget holds
def test_each_kind_refuses_past_the_budget(deep):
    budget = measure(deep, cap_gb=1e-9)
    layers = len(deep.model.prefrontal_cortex.workspace.layers)
    for kind in ("deepen", "widen"):
        with pytest.raises(ops.Refused, match="does not fit"):
            ops.grow(deep, kind, budget=budget)
    deep.growth_measure = {"cap_gb": 1e-9}        # how its owner's code measures it
    with pytest.raises(ops.Refused):
        ops.deepen(deep)                          # no budget given: it measures for itself
    with pytest.raises(ops.Refused):
        ops.grow_memory(deep, capacity=10 ** 9)
    assert len(deep.model.prefrontal_cortex.workspace.layers) == layers
    del deep.growth_measure


def test_the_night_undoes_growth_that_does_not_fit(deep):
    roomy = measure(deep)
    start = len(getattr(deep, "growths", []))
    ops.deepen(deep)                               # say a rewritten tuner grew it anyway
    tight = dataclasses.replace(roomy, cap=roomy.state * 1.0001)
    undone = ops.enforce(deep, tight, since=start)
    assert [g.kind for g in undone] == ["deepen"]
    assert len(deep.model.prefrontal_cortex.workspace.layers) == 2


def test_the_living_brain_takes_the_grown_shape(deep):
    living = Brain(deep.cfg)
    living.load_state_dict(deep.model.state_dict())
    ops.deepen(deep)
    ops.widen(deep, units=64)
    workspace_step(deep)
    from brain.checkpoint import load_compatible

    changed = ops.follow(living, deep.model, deep.cfg)
    assert changed
    loaded, skipped, missing = load_compatible(living, deep.model.state_dict())
    assert not skipped and not missing
    assert torch.equal(workspace_out(living), workspace_out(deep.model))


# ------------------------------------------------------------------ chosen by credit
def _plateau(tuner):
    for _ in range(3):
        tuner.credit("steady", {"kept": True, "learned": 0.0001, "forgetting": 0.0})


def test_the_night_chooses_among_the_ways_to_grow_by_credit(deep):
    tuner = Tuner(seed=3)
    tuner.set_budget(measure(deep))
    _plateau(tuner)
    # The self cortex grows as the workspace does (docs/brain-anatomy.md); a region's own layers and
    # the pathways grow where a part's measured need asks (brain/growth/need.py), never by credit alone.
    assert set(GROWTH_PLANS) == {"grow", "widen", "remember", "grow_self", "widen_self",
                                 "grow_region", "widen_region", "connect"}
    options = tuner.growth_options(deep.model, deep.cfg, stores=[deep.episodic])
    assert not any(options[name][0] for name in ("grow_region", "widen_region", "connect"))
    assert options["grow"][0] and options["widen"][0]
    assert options["grow_self"][0] and options["widen_self"][0]
    assert not options["remember"][0] and "not nearly full" in options["remember"][1]
    tried = []
    for _ in range(4):
        plan, why = tuner.choose(deep.model, deep.cfg, stores=[deep.episodic])
        assert "not tried yet" in why
        tried.append(plan)
        tuner.credit(plan, {"kept": True, "learned": 0.4 if plan == "widen" else 0.001,
                            "forgetting": 0.0})
        _plateau(tuner)
    assert tried == ["grow", "widen", "grow_self", "widen_self"]
    picks = [tuner.choose(deep.model, deep.cfg, temperature=0.2)[0] for _ in range(40)]
    assert picks.count("widen") > 35                # what helped it is what it asks for
    # A full memory makes remembering more a way to grow too.
    deep.episodic.capacity = 4
    for i in range(4):
        deep.episodic.write(torch.randn(deep.cfg.model_dim), text=str(i))
    deep.cfg.episodic_capacity = 4
    assert tuner.growth_options(deep.model, deep.cfg, stores=[deep.episodic])["remember"][0]


def test_units_on_trial_are_trained_alone_judged_and_folded_in_exactly(deep):
    workspace_step(deep)
    before = workspace_out(deep.model)
    growth = ops.widen(deep, units=64, seed=3, fold=False)
    hidden = growth.before["ffn_hidden"]
    ffn = deep.model.prefrontal_cortex.workspace.layers[0].ffn
    assert ffn.down_proj.in_features == hidden and ffn.extra.down_proj.in_features == 64
    assert {id(p) for p in growth.params} <= {id(p) for p in deep._trainable}
    assert torch.allclose(workspace_out(deep.model), before, atol=TOL, rtol=0)
    # Trained alone (as a night's moment step does): only the trial units move.
    old = {n: p.detach().clone() for n, p in deep.model.named_parameters() if ".extra." not in n}
    for _ in range(2):
        torch.manual_seed(9)
        x = torch.randn(2, 7, deep.cfg.model_dim)
        loss = (deep.model.prefrontal_cortex.workspace(x) - 1.0).pow(2).mean()
        grads = torch.autograd.grad(loss, growth.params)
        deep.optimizer.zero_grad(set_to_none=True)
        for param, grad in zip(growth.params, grads):
            param.grad = grad
        deep.optimizer.step()
    for name, param in deep.model.named_parameters():
        if ".extra." not in name:
            assert torch.equal(param, old[name]), name
    trained = workspace_out(deep.model)
    assert not torch.allclose(trained, before)
    with growth.without():                          # the lesion: as it was without them
        assert torch.allclose(workspace_out(deep.model), before, atol=TOL, rtol=0)
    state = deep.optimizer.state[ffn.extra.down_proj.weight]
    moment = state["exp_avg"].clone()
    growth.settle()                                 # folded in: the same function, one tensor
    assert ffn._modules.get("extra") is None and ffn.down_proj.in_features == hidden + 64
    assert torch.allclose(workspace_out(deep.model), trained, atol=TOL, rtol=0)
    folded = deep.optimizer.state[ffn.down_proj.weight]["exp_avg"]
    step = float(deep.optimizer.state[ffn.down_proj.weight]["step"])
    beta = deep.optimizer.param_groups[0]["betas"][0]
    scale = (1 - beta ** step) / (1 - beta ** 2)    # to its step count's bias correction
    assert torch.allclose(folded[:, hidden:], moment * scale)
    assert deep.cfg.workspace_ffn_hidden == hidden + 64


@pytest.mark.parametrize("plan", ["widen", "remember"])
def test_a_growth_round_is_kept_or_taken_out(deep, journal, text_dir, plan):
    if plan == "remember":
        deep.episodic.capacity = 4
        deep.cfg.episodic_capacity = 4
    shape = (len(deep.model.prefrontal_cortex.workspace.layers), deep.cfg.workspace_ffn_hidden,
             deep.cfg.episodic_capacity)

    def refused(trainer, *args, **options):
        return {"slept": True, "kept": False, "learned": 0.1, "forgetting": 0.5, "steps": 3}

    report = tune(deep, plan, journal, text_dir, run=refused)
    assert not report["grew"] and report["growth"]["kind"] == PLANS[plan].grow
    assert (len(deep.model.prefrontal_cortex.workspace.layers), deep.cfg.workspace_ffn_hidden,
            deep.cfg.episodic_capacity) == shape

    def kept(trainer, *args, **options):
        return {"slept": True, "kept": True, "learned": 0.1, "forgetting": 0.0, "steps": 3}

    report = tune(deep, plan, journal, text_dir, run=kept)
    if plan == "widen":
        # Kept by the round but never trained (no text step, so no moment step): the units'
        # outgoing weights are still zero, the lesion finds no help, and they go again.
        assert report["lesion"] == 0.0 and not report["grew"]
        assert deep.cfg.workspace_ffn_hidden == 0
        # A real round trains them on its rows read as moments, and the lesion decides.
        report = tune(deep, plan, journal, text_dir, max_steps=4, eval_windows=4, batch_size=2)
        assert report["slept"] and "lesion" in report or not report["kept"]
        assert (deep.cfg.workspace_ffn_hidden > 0) == bool(report["grew"])
    else:
        assert report["grew"]                        # nothing to train: the round decides
        assert deep.cfg.episodic_capacity == 6 and deep.episodic.capacity == 6
    # Nothing tried is left beside the feed-forwards, whichever way it went.
    for layer in deep.model.prefrontal_cortex.workspace.layers:
        assert layer.ffn._modules.get("extra") is None
    for layer in deep.target["prefrontal_cortex"].workspace.layers:
        assert layer.ffn._modules.get("extra") is None
