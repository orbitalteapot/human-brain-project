"""The objective audit (``brain/eval/objectives.py``) and the objectives it took apart.

These hold:

* a training step's loss is its named objectives summed (``objective_terms``), each one by
  name, the self's apart; an objective scaled to zero leaves the step's gradient exactly as
  if it were not there; the hypothalamus's forecast is weighted by its setting, not a literal;
* the audit's arithmetic: norms per region, shares that sum to one, a conflict where two
  objectives pull apart, on gradients known by hand;
* the audit runs on a real step of a brain with a body, and nothing is learned from it;
* the fork-run ablation drops the objective it names, from the same start.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from brain.brain import Brain
from brain.config import Config
from brain.curriculum import Curriculum
from brain.data import TextCorpusDataset
from brain.embodiment.fake_world import FakeWorld
from brain.embodiment.life import Life
from brain.eval import objectives as O
from brain.training import LifespanTrainer


def tiny(made: str = "text,scene", **changes) -> Config:
    cfg = dataclasses.replace(
        Config(), modalities=made, model_dim=32, transformer_heads=4, memory_dim=48,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1, auditory_layers=1,
        text_encoder_layers=1, language_production_layers=1, narrative_layers=1, video_frames=2,
        num_object_slots=3, image_size=32, patch_size=8, workspace_audio_tokens=4,
        workspace_text_tokens=4, workspace_memory_tokens=2, text_tokens=16, param_dtype="fp32",
        sequence_length=3, scene_objects=6, negative_queue_size=32, warmup_steps=2,
        lifetime_experience_hours=1.0, dropout=0.0)
    return dataclasses.replace(cfg, **changes)


def trainer_for(cfg: Config) -> LifespanTrainer:
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=100,
                              curriculum=Curriculum(cfg))
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    return trainer


def life_for(trainer, count: int = 2) -> Life:
    worlds = [FakeWorld(seed=i, render="vision" in trainer.cfg.modalities, social=True) for i in range(count)]
    return Life(trainer, worlds, guidance=0.5)


def watched(trainer):
    """Every step's named objectives as it optimizes, and the loss it optimized."""
    seen = []
    optimize = trainer._optimize

    def spy(loss):
        seen.append(({k: v for k, v in (trainer.objective_terms or {}).items()}, loss))
        return optimize(loss)
    trainer._optimize = spy
    return seen


# ------------------------------------------------------------------ the named objectives
def test_a_lived_step_is_its_named_objectives_summed():
    trainer = trainer_for(tiny())
    seen = watched(trainer)
    life_for(trainer).step()
    terms, loss = seen[-1]
    for name in ("world", "memory_recall", "policy", "drive", "motor", "imitation", "self.agency",
                 "self.prediction", "workspace_variance"):
        assert name in terms, name
    assert torch.allclose(trainer.objective_total(terms), loss)
    assert torch.allclose(sum(terms.values()), loss, rtol=1e-5, atol=1e-6)
    assert trainer.objective_terms is None             # held only while it optimizes


def test_the_drive_forecast_is_weighted_by_its_setting():
    a, b = trainer_for(tiny()), trainer_for(tiny(drive_forecast_weight=0.5))
    found = []
    for trainer in (a, b):
        seen = watched(trainer)
        torch.manual_seed(5)
        life_for(trainer).step()
        found.append(seen[-1][0]["drive"].detach())
    assert float(found[0]) > 0
    assert torch.allclose(found[1], found[0] * 10.0, rtol=1e-4)


def test_an_objective_scaled_to_zero_leaves_the_gradient_without_it():
    cfg = tiny()
    trainer = trainer_for(cfg)
    params = [p for p in trainer.model.parameters() if p.requires_grad]
    grads = {}

    def take(loss):
        terms = trainer.objective_terms
        full = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        world = torch.autograd.grad(terms["world"], params, retain_graph=True, allow_unused=True)
        grads["without"] = [None if f is None else f - (w if w is not None else 0.0)
                            for f, w in zip(full, world)]
        trainer.optimizer.zero_grad(set_to_none=True)
        return 0.0
    trainer._optimize = take
    torch.manual_seed(1)
    life_for(trainer).step()
    expected = grads["without"]

    scaled = trainer_for(cfg)
    scaled.objective_scale = {"world": 0.0}

    def take_scaled(loss):
        grads["scaled"] = torch.autograd.grad(loss, params_scaled, retain_graph=True, allow_unused=True)
        scaled.optimizer.zero_grad(set_to_none=True)
        return 0.0
    params_scaled = [p for p in scaled.model.parameters() if p.requires_grad]
    scaled._optimize = take_scaled
    torch.manual_seed(1)
    life_for(scaled).step()
    for e, g in zip(expected, grads["scaled"]):
        if e is None or g is None:
            continue
        assert torch.allclose(e, g, rtol=1e-4, atol=1e-5)


def test_a_text_and_a_speech_step_name_their_objectives(text_dir, speech_dir):
    from brain.data import SpeechCorpusDataset

    cfg = tiny("text,hearing", sequence_length=2)
    trainer = trainer_for(cfg)
    seen = watched(trainer)
    trainer.step("text", next(iter(DataLoader(TextCorpusDataset(text_dir, cfg, sequence_length=2),
                                              batch_size=2))))
    assert set(seen[-1][0]) == {"reading", "self.reading_confidence"}
    trainer.step("speech", next(iter(DataLoader(SpeechCorpusDataset(speech_dir, cfg), batch_size=2,
                                                collate_fn=SpeechCorpusDataset.collate))))
    assert set(seen[-1][0]) == {"speech_ctc", "hearing_reconstruction"}


# ------------------------------------------------------------------ the arithmetic
class Toy(nn.Module):
    def __init__(self):
        super().__init__()
        self.left = nn.Linear(2, 1, bias=False)
        self.right = nn.Linear(2, 1, bias=False)


def test_the_audit_arithmetic_on_gradients_known_by_hand():
    toy = Toy()
    regions = {"left": [("left.weight", toy.left.weight)], "right": [("right.weight", toy.right.weight)]}
    sample = O.Sample(regions, size=1 << 10)
    w, v = toy.left.weight, toy.right.weight
    terms = {"a": 3.0 * w.sum(),                 # grad (3, 3) in left
             "b": -1.0 * w.sum() + 2.0 * v.sum(),  # grad (-1, -1) in left, (2, 2) in right
             "c": 4.0 * v[0, 0]}                   # grad (4, 0) in right
    step = O.step_gradients(terms, regions, sample)
    step["source"] = "toy"
    report = O.summarize([step])
    a, b = report["objectives"]["a"], report["objectives"]["b"]
    assert a["norm"] == pytest.approx(18 ** 0.5)
    assert b["regions"]["left"]["norm"] == pytest.approx(2 ** 0.5)
    assert b["regions"]["right"]["norm"] == pytest.approx(8 ** 0.5)
    # Left's update is (2, 2): a's projection 12/8, b's -4/8.
    assert report["regions"]["left"]["share"]["a"] == pytest.approx(1.5)
    assert report["regions"]["left"]["share"]["b"] == pytest.approx(-0.5)
    for region in report["regions"].values():
        assert sum(region["share"].values()) == pytest.approx(1.0)
    cosine = {(r["a"], r["b"]): r["cosine"] for r in report["cosines"]["toy"]}
    assert cosine[("a", "b")] == pytest.approx(-6 / (18 ** 0.5 * 10 ** 0.5))
    assert ("a", "b") in {(r["a"], r["b"]) for r in report["conflicts"]["toy"]}
    assert cosine[("a", "c")] == pytest.approx(0.0)        # different regions: orthogonal
    assert O.lines(report) and O.summary(report)["largest"]


def test_a_sampled_region_estimates_its_dot_products_without_bias():
    big = nn.Linear(64, 64, bias=False)
    regions = {"big": [("big.weight", big.weight)]}
    exact = O.Sample(regions, size=1 << 20)
    torch.manual_seed(3)
    g1, g2 = torch.randn(64, 64), torch.randn(64, 64)
    g2 = 0.6 * g1 + 0.8 * g2
    terms = {"x": (big.weight * g1).sum(), "y": (big.weight * g2).sum()}
    truth = O.step_gradients(terms, regions, exact)["gram"]["big"][("x", "y")]
    estimates = [O.step_gradients(terms, regions, O.Sample(regions, size=1024, seed=s))["gram"]["big"][("x", "y")]
                 for s in range(30)]
    assert abs(sum(estimates) / len(estimates) - truth) < 0.1 * abs(truth)


# ------------------------------------------------------------------ on a brain
def test_the_audit_of_a_lived_step_learns_nothing():
    trainer = trainer_for(tiny())
    before = {k: v.detach().clone() for k, v in trainer.model.named_parameters()}
    capture = O.Capture(trainer, learn=False)
    life = life_for(trainer)
    with capture.watching():
        capture.step("world", life.step)
    assert all(torch.equal(before[k], v) for k, v in trainer.model.named_parameters())
    assert trainer.steps == 0
    report = capture.report()
    assert report["steps"] == 1 and report["sources"] == ["world"]
    assert report["objectives"]["imitation"]["norm"] > 0
    assert "motor_cortex" in report["objectives"]["imitation"]["regions"]
    assert report["regions"]["basal_ganglia"]["share"]          # the policy reaches its region
    for region in report["regions"].values():
        if region["share"] and region["norm"] > 0:
            assert sum(region["share"].values()) == pytest.approx(1.0, abs=1e-4)


def test_the_fork_run_ablation_drops_what_it_names():
    cfg = tiny()

    def make():
        trainer = trainer_for(cfg)
        life = life_for(trainer)
        return trainer, life.step

    def measure(trainer):
        return {"scale": float(trainer.objective_scale.get("imitation", 1.0))}
    result = O.ablation(make, ["imitation"], rounds=1, measure=measure, log=lambda line: None)
    assert result["baseline"]["measures"]["scale"] == 1.0
    assert result["dropped"]["imitation"]["measures"]["scale"] == 0.0
    assert result["dropped"]["imitation"]["change"]["scale"] == -1.0
    assert "imitation" in result["baseline"]["losses"]


# ------------------------------------------------------------------ the readout and the world model
def test_the_readout_is_asked_for_each_sense_even_when_the_scene_disagrees():
    cfg = tiny("text,hearing,vision,scene")
    trainer = trainer_for(cfg)
    seen = watched(trainer)
    crossed = []
    make = trainer._crossed

    def spy(inputs, current, index):
        found = make(inputs, current, index)
        crossed.append(found)
        return found
    trainer._crossed = spy
    life = life_for(trainer, count=4)
    life.step()
    terms = seen[-1][0]
    assert "readout_senses" in terms and "world_contrast" in terms
    (found,) = crossed
    window, readout, source, outputs, felt = found
    assert window == cfg.sequence_length - 1 and readout.shape == (4, cfg.model_dim)
    rows = torch.arange(4)
    # each sense from another row, and from a different one for each sense (and its felt state,
    # with four rows, from the row its sight came from: still not its own)
    assert all(not torch.equal(source[s], rows) for s in source)
    assert len({tuple(source[s].tolist()) for s in ("slots", "audio", "text")}) == 3
    # what it says of how it is in that moment is said from the felt state it was given
    # (two prefix tokens: the default mode's write, its read of the felt state's channels apart)
    assert outputs["self_report"].shape == (4, 2, cfg.model_dim) and "self_report" in terms
    from brain.selfhood.interoception import CHANNEL_INDEX
    lived = life.beings
    assert felt.shape[0] == 4 and float(felt[:, CHANNEL_INDEX["energy"]].min()) >= 0.0 and len(lived) == 4


def test_the_world_contrast_reaches_what_the_cerebellum_read_and_not_its_predictor():
    """In a lived step the contrast is one of the step's terms; its gradient reaches the critic and
    what the cerebellum read (the memory, through the predictor with its weights held), and none
    reaches the predictor's own weights: the prediction is shaped by the error it is graded by."""
    trainer = trainer_for(tiny())
    assert trainer.WORLD_CONTRAST_REACH == "context"
    cerebellum = trainer.model.cerebellum
    head = cerebellum.predictor_parameters()
    critic = list(cerebellum.contrast.parameters())
    memory = list(trainer.model.hippocampus.parameters())
    found = {}

    def take(loss):
        contrast = trainer.objective_terms["world_contrast"]
        world = trainer.objective_terms["world"]
        for name, params in (("head", head), ("critic", critic), ("memory", memory)):
            grads = torch.autograd.grad(contrast, params, retain_graph=True, allow_unused=True)
            found[name] = sum(0.0 if g is None else float(g.abs().sum()) for g in grads)
        grads = torch.autograd.grad(world, head, retain_graph=True, allow_unused=True)
        found["world on head"] = sum(0.0 if g is None else float(g.abs().sum()) for g in grads)
        trainer.optimizer.zero_grad(set_to_none=True)
        return 0.0
    trainer._optimize = take
    life_for(trainer, count=3).step()
    assert found["head"] == 0.0
    assert found["critic"] > 0 and found["memory"] > 0 and found["world on head"] > 0


def test_the_readout_heads_and_the_striatums_values_all_learn():
    cfg = tiny("text,hearing,vision,scene")
    trainer = trainer_for(cfg)
    new = {n: p for n, p in trainer.model.named_parameters()
           if n.startswith(("prefrontal_cortex.readout_heads.", "basal_ganglia.option_", "cerebellum.contrast."))}
    assert any(n.startswith("prefrontal_cortex.readout_heads.slots") for n in new)
    assert any(n.startswith("basal_ganglia.option_query") for n in new)
    reached = set()
    optimize = trainer._optimize

    def take(loss):
        trainer.optimizer.zero_grad(set_to_none=True)
        loss.backward(retain_graph=True)
        reached.update(n for n, p in new.items() if p.grad is not None and float(p.grad.abs().sum()) > 0)
        return optimize(loss)
    trainer._optimize = take
    life = life_for(trainer, count=4)
    for _ in range(3):
        life.step()
    # Words and sound come and go in a room: those heads learn whenever there were some.
    missing = sorted(set(n for n in new if not n.startswith(("prefrontal_cortex.readout_heads.audio",
                                                             "prefrontal_cortex.readout_heads.text")))
                     - reached)
    assert not missing, missing
    assert any(n.startswith("prefrontal_cortex.readout_heads.text") for n in reached)


def test_the_self_loop_feels_each_rows_own_surprise_in_a_lived_step():
    """From the second window on, the novelty the self-loop appraises is this window's world-model
    error, row by row (``surprise`` of the last window's prediction against this one): not the
    last step's mean, one number for every row, which the memory could foretell."""
    trainer = trainer_for(tiny())
    felt, errors = [], []
    observe = trainer.model.self_system.observe
    surprise = trainer.model.cerebellum.surprise

    def spy_observe(memory, **kwargs):
        felt.append(kwargs["surprise"].detach().clone())
        return observe(memory, **kwargs)

    def spy_surprise(predicted, actual):
        found = surprise(predicted, actual)
        errors.append(found.detach().clone())
        return found
    trainer.model.self_system.observe = spy_observe
    trainer.model.cerebellum.surprise = spy_surprise
    life = life_for(trainer, count=3)
    batch = life.rollout()
    felt.clear()
    errors.clear()
    trainer._last_surprise = 7.0
    trainer.step("world", batch)
    length = trainer.cfg.sequence_length
    assert len(felt) == length and len(errors) == length - 1
    assert torch.equal(felt[0], torch.full((3,), 7.0))           # no prediction of the first yet
    for window in range(1, length):
        assert torch.equal(felt[window], errors[window - 1])
    assert any(float(f.std()) > 0 for f in felt[1:])


def test_the_next_moment_is_predicted_from_the_trace_of_the_place():
    """The trace of the moment as perceived in a place begins from the usual moment and follows
    what is perceived there as a running mean, then as an exponential trace (round six: the world
    model). The prediction stands on it: the memory's path is a correction on the trace, and a
    forward model whose memory path is silent predicts the trace of where it is."""
    from brain.regions.cerebellum import PLACE_PRIOR, PLACE_RATE

    torch.manual_seed(0)
    cfg = tiny()
    cerebellum = Brain(cfg).cerebellum
    dim = cfg.model_dim
    # It stands on the place wholly, and does not learn to lean past it.
    assert float(cerebellum.place_gain) == 1.0 and "place_gain" not in dict(cerebellum.named_parameters())
    cerebellum.usual.copy_(torch.full((dim,), 2.0))
    room = torch.full((3, dim), -1.0)
    trace, seen = cerebellum.place(None, None, room)                      # a new place
    assert torch.allclose(trace, (PLACE_PRIOR * 2.0 + -1.0) / (PLACE_PRIOR + 1) * torch.ones(3, dim))
    for _ in range(40):
        trace, seen = cerebellum.place(trace, seen, room)
    assert float((trace - room).abs().max()) < 0.05                        # it has learnt this room
    assert float(seen.max()) == pytest.approx(1.0 / PLACE_RATE)            # a trace, no longer a mean
    moved, _ = cerebellum.place(trace, seen, room + 1.0)
    assert torch.allclose(moved - trace, PLACE_RATE * (room + 1.0 - trace))
    memory = torch.randn(3, cfg.memory_dim)
    correction = cerebellum.passive_world_model(memory)
    assert torch.allclose(cerebellum.predict_next_passive(memory, trace), trace + correction)
    assert torch.allclose(cerebellum.predict_next_passive(memory), cerebellum.usual + correction)
    assert torch.allclose(cerebellum.predict_next_passive(cerebellum.reads(memory, trace)), trace + correction)
    with torch.no_grad():
        for layer in cerebellum.passive_world_model:
            if isinstance(layer, nn.Linear):
                layer.weight.zero_()
                layer.bias.zero_()
    assert torch.allclose(cerebellum.predict_next_passive(memory, trace), trace)


def test_a_moment_carries_the_trace_of_its_place_to_the_next():
    """``Brain.moment`` takes the moment as perceived into the trace of the place and carries it in
    the anatomy's state (``sources``), so the next moment's prediction stands on where it is."""
    from brain.brain import CARRY

    torch.manual_seed(0)
    cfg = tiny("text")
    brain = Brain(cfg).eval()
    generator = torch.Generator().manual_seed(1)
    moment = dict(video=None, audio=None, text=torch.randint(1, 50, (2, cfg.text_tokens), generator=generator),
                  sensors=torch.zeros(2, cfg.sensor_dim), telemetry=torch.rand(2, cfg.telemetry_dim, generator=generator),
                  drives=torch.rand(2, cfg.drive_dim, generator=generator), age_fraction=torch.full((2, 1), 0.3),
                  language_gate=torch.ones(2, 1))
    with torch.no_grad():
        first = brain.moment(**moment)
        second = brain.moment(**moment, memory=first["memory"], previous=first["sources"],
                              previous_prediction=first["predicted_next"])
    place, seen = first["sources"][f"{CARRY}place"], first["sources"][f"{CARRY}place_seen"]
    expected, _ = brain.cerebellum.place(place, seen, second["perceived"])
    assert torch.allclose(second["sources"][f"{CARRY}place"], expected)
    assert torch.equal(second["sources"][f"{CARRY}place_seen"], seen + 1)
    assert torch.allclose(second["place"], expected)


def test_training_carries_the_trace_of_the_place_from_stretch_to_stretch():
    """A lived stretch's trace of each being's place is kept with its memory (the trainer's streams)
    and the next stretch, lived and trained, begins from it; training's moments teach the usual
    moment a new place begins from."""
    from brain.regions.cerebellum import PLACE_PRIOR

    trainer = trainer_for(tiny())
    cerebellum = trainer.model.cerebellum
    length = trainer.cfg.sequence_length
    life = life_for(trainer, count=2)
    life.step()
    kept = {key: stored[3] for key, stored in trainer.streams.items()}
    assert len(kept) == 2 and all(place is not None for place in kept.values())
    assert all(float(seen) == PLACE_PRIOR + length for _, seen in kept.values())
    assert float(cerebellum.usual.abs().sum()) > 0 and float(cerebellum.usual_seen) == 1
    starts = []
    resumed = trainer._resumed_places

    def spy(batch, rows):
        found = resumed(batch, rows)
        starts.append(found)
        return found
    trainer._resumed_places = spy
    life.step()
    lived, trained = starts[0], starts[1]
    for start in (lived, trained):
        assert start[0] is not None
        for row, being in enumerate(life.beings):
            assert torch.allclose(start[0][row], kept[being.stream][0])
    assert all(float(stored[3][1]) == PLACE_PRIOR + 2 * length for stored in trainer.streams.values())


def test_the_correction_on_the_trace_shrinks_toward_nothing_after_each_step():
    """After each step the forward model's correction on the trace of the place (its residual blocks
    and head, weights and biases) shrinks by ``Cerebellum.DECAY`` times the step's learning rate,
    beyond the optimizer's own decay: it keeps only what the error asks of it step after step."""
    trainer = trainer_for(tiny())
    cerebellum = trainer.model.cerebellum
    assert cerebellum.DECAY > 0
    shrunk = cerebellum.correction_parameters()
    assert {id(p) for p in cerebellum.passive_world_model.parameters()} <= {id(p) for p in shrunk}
    assert all(id(p) != id(cerebellum.place_gain) for p in shrunk)
    before = [p.detach().clone() for p in shrunk]
    gain = cerebellum.place_gain.detach().clone()
    rate = float(trainer.optimizer.param_groups[0]["lr"]) * cerebellum.DECAY
    assert rate > 0
    trainer._shrink_correction()
    for old, new in zip(before, shrunk):
        assert torch.allclose(new, old * (1.0 - rate))
    assert torch.equal(cerebellum.place_gain, gain)


def test_the_bench_perceives_through_the_slow_copy_as_a_life_does():
    """The lesion study's bench hands ``Brain.moment`` its EMA copy (``target_regions``), as a life
    and a conversation do, so what is graded and taken into the trace of the place is the moment as
    the world model is trained to predict it (docs/lesions.md, round six)."""
    from brain.eval.lesion_probes import Bench

    cfg = tiny()
    trainer = trainer_for(cfg)
    bench = Bench(trainer.model, cfg, target=trainer.target, beings=2, ticks=2)
    handed = []
    think = trainer.model.think

    def spy(**kwargs):
        handed.append(kwargs.get("target_regions"))
        return think(**kwargs)
    trainer.model.think = spy
    with torch.no_grad():
        bench.replay()
    assert handed and all(regions is trainer.target for regions in handed)


def test_the_covariance_term_counts_only_as_far_as_a_step_can_decorrelate():
    from brain.losses import decorrelatable_share

    assert decorrelatable_share(6, 64) == pytest.approx(5 / 64)
    assert decorrelatable_share(65, 64) == 1.0
    assert decorrelatable_share(1, 64) == 0.0


# ------------------------------------------------------------------ the striatum and dopamine
def test_the_striatums_values_reach_what_the_body_aims_at_and_an_old_life_is_unchanged():
    from brain.checkpoint import quiet_new_pathways

    cfg = tiny()
    trainer = trainer_for(cfg)
    life = life_for(trainer)
    batch = life.rollout()
    model = trainer.model
    model.eval()
    from brain.embodiment.objective import window
    inputs = dict(video=None, audio=None, text=batch["text"][:, 0],
                  sensors=batch["sensors"][:, 0], telemetry=torch.zeros(2, cfg.telemetry_dim),
                  drives=torch.zeros(2, cfg.drive_dim), age_fraction=torch.zeros(2, 1),
                  language_gate=torch.ones(2, 1), **window(batch, 0, torch.device("cpu")))
    with torch.no_grad():
        out = model.encode(**inputs)
        values = out["striatal_values"]
        assert values.shape[1] == 2 + cfg.scene_objects and torch.all(values[:, 0] == 0)
        with_values = model.motor_cortex(out)["target_logits"]
        without = model.motor_cortex({k: v for k, v in out.items() if k != "striatal_values"})["target_logits"]
        valid = with_values > -1e3
        assert torch.allclose(with_values[valid], (without + values)[valid], atol=1e-5)
        # A life from before has them at zero: it aims as it did.
        state = {k: v for k, v in model.state_dict().items() if not k.startswith("basal_ganglia.option_")}
        quiet = quiet_new_pathways(state, model.state_dict())
        assert {k for k in quiet if k.startswith("basal_ganglia.")} == {
            "basal_ganglia.option_query.weight", "basal_ganglia.option_query.bias"}
        model.load_state_dict({**model.state_dict(), **quiet})
        assert torch.all(model.encode(**inputs)["striatal_values"] == 0)


def test_dopamine_is_the_striatums_teaching_signal():
    trainer = trainer_for(tiny())
    seen = watched(trainer)
    calls = []
    teach = trainer.model.vta.teach

    def spy(outcome, expected):
        calls.append(outcome.shape)
        return teach(outcome, expected)
    trainer.model.vta.teach = spy
    life_for(trainer).step()
    terms = seen[-1][0]
    assert "striatum" in terms and calls
    error = trainer.striatal_error
    assert error.shape == (2, trainer.cfg.sequence_length) and torch.isfinite(error).all()
    # Silenced to a constant, the teaching signal moves every value alike: nothing about which.
    trainer.model.vta.teach = lambda outcome, expected: torch.full_like(outcome.float(), 0.3)
    params = [p for p in trainer.model.basal_ganglia.parameters()]
    grads = {}

    def take(loss):
        grads["g"] = torch.autograd.grad(trainer.objective_terms["striatum"], params, allow_unused=True,
                                         retain_graph=True)
        trainer.optimizer.zero_grad(set_to_none=True)
        return 0.0
    trainer._optimize = take
    life_for(trainer).step()
    assert any(g is not None and float(g.abs().sum()) > 0 for g in grads["g"])


# ------------------------------------------------------------------ the cingulate's ranking
def test_confidence_is_scored_by_a_proper_rule_that_ranks_and_calibrates():
    trainer = trainer_for(tiny())
    right = torch.tensor([0.9, 0.1, 0.5])
    labelled = torch.tensor([True, True, True])

    def brier(logit):
        logit = logit.clone().requires_grad_(True)
        loss = trainer._confidence_brier([{"metacognition": {"logit": logit}, "correct": right,
                                           "labelled": labelled}])
        loss.backward()
        return float(loss), logit.grad
    ordered, _ = brier(torch.logit(right))                      # calibrated, and so ordered
    flat, _ = brier(torch.zeros(3))                             # the same for every answer
    reversed_, grad = brier(torch.logit(torch.tensor([0.1, 0.9, 0.5])))      # better and worse swapped
    assert ordered < 1e-6 < flat < reversed_
    assert float(grad[0]) < 0 < float(grad[1])                  # the better answer's goes up
    assert trainer._confidence_brier([{"metacognition": {"logit": torch.zeros(3)}, "correct": right,
                                       "labelled": torch.zeros(3, dtype=torch.bool)}]) is None


# ------------------------------------------------------------------ more moods
def test_a_rooms_person_can_be_low_or_cheerful_moody_and_quick_to_settle():
    from world.moods import Mood

    low, high = FakeWorld(seed=3, temperament=-0.5), FakeWorld(seed=3, temperament=0.6)
    assert low.person.mood.valence == -0.5 and high.person.mood.valence == 0.6
    assert FakeWorld(seed=3).person.mood.set_point == Mood.of(seed=1003).set_point   # as anyone, by default
    mood = Mood.of(seed=1, set_point=0.0, answer_spacing=60.0, settle_seconds=30.0)
    mood.answered()
    lifted = mood.valence
    mood.answered()                                    # again within the minute: no further lift
    assert lifted == pytest.approx(0.05) and mood.valence == lifted
    mood.step(61.0)
    mood.answered()
    assert mood.valence > 0.0 and mood.lifted_at == mood.clock
    everyone = Mood.of(seed=1, set_point=0.0)
    everyone.answered()
    everyone.answered()
    assert everyone.valence == pytest.approx(0.10)     # by default every answer lifts, as it did


def test_an_objective_scale_can_keep_one_objective_alone():
    trainer = trainer_for(tiny())
    terms = {"world": torch.tensor(2.0), "imitation": torch.tensor(3.0), "striatum": torch.tensor(5.0)}
    assert float(trainer.objective_total(terms)) == 10.0
    trainer.objective_scale = {"*": 0.0, "striatum": 1.0}
    assert float(trainer.objective_total(terms)) == 5.0
    trainer.objective_scale = {"imitation": 0.5}
    assert float(trainer.objective_total(terms)) == 8.5


# ------------------------------------------------------------------ the nuclei's gains
def test_a_gain_before_the_workspace_is_normalised_away_and_one_on_its_readout_is_not():
    cfg = tiny("text,hearing,vision,scene")
    torch.manual_seed(0)
    workspace = Brain(cfg).prefrontal_cortex.eval()
    g = torch.Generator().manual_seed(1)
    args = dict(slots=torch.randn(2, 3, cfg.model_dim, generator=g),
                audio_frames=torch.randn(2, 5, cfg.model_dim, generator=g),
                text_tokens=torch.randn(2, 4, cfg.model_dim, generator=g),
                sensor=torch.randn(2, cfg.model_dim, generator=g), brainstem=torch.randn(2, cfg.model_dim, generator=g))
    names = ("slots", "audio", "text", "sensor", "brainstem", "cls")
    with torch.no_grad():
        plain = workspace(**args)["latent"]
        # Noradrenaline's old gain: the slots' tokens scaled on the way in, which the stack's
        # per-token norm undoes (one layer here: the readout does not move).
        scaled = workspace(**args, stream_gain=torch.tensor([[3.0, 1, 1, 1, 1, 1]] * 2), stream_names=names)["latent"]
        assert torch.allclose(plain, scaled, atol=1e-5)
        # Its gain now, on what the workspace made of the moment, and acetylcholine's weight of
        # the senses in the readout: they move it, and at their identity they leave it exactly.
        same = workspace(**args, readout_gain=torch.ones(2), sense_mix={"slots": torch.zeros(2)})["latent"]
        assert torch.equal(plain, same)
        gained = workspace(**args, readout_gain=torch.tensor([1.5, 1.5]))["latent"]
        mixed = workspace(**args, sense_mix={"slots": torch.tensor([0.5, 0.5])})["latent"]
        assert (gained - plain).abs().max() > 1e-2 and (mixed - plain).abs().max() > 1e-2


def test_acetylcholine_follows_how_unsteady_sight_is():
    from brain.regions.neuromodulators import BasalForebrain
    from brain.selfhood import InteroceptiveState

    nucleus = BasalForebrain(("vision", "hearing", "interoception"))
    before = nucleus.uncertainty({"slot_instability": torch.full((2, 3), 0.1)})
    nucleus.uncertainty({"slot_instability": torch.full((2, 3), 0.9)})
    assert torch.equal(before, nucleus.uncertainty({"slot_instability": torch.full((2, 3), 0.1)}))  # it only reads
    for _ in range(200):                                   # its baseline: ordinary steadiness
        nucleus.observe([torch.full((4, 3), 0.1), None])
    felt = InteroceptiveState().to_tensor(2)
    steady = nucleus.level(felt, nucleus.uncertainty({"slot_instability": torch.full((2, 3), 0.1)}))
    noisy = nucleus.level(felt, nucleus.uncertainty({"slot_instability": torch.full((2, 3), 0.5)}))
    assert torch.all(noisy > steady)
    assert nucleus.level(felt) is not None and nucleus.uncertainty(None) is None
    mix = nucleus.readout_precision(noisy, torch.float32)
    assert set(mix) == {"slots", "audio"} and all(torch.all(v == 0) for v in mix.values())   # zero at first


def test_what_an_option_is_worth_scales_with_the_need_it_meets():
    from brain.regions.hypothalamus import NEEDS
    from brain.selfhood import InteroceptiveState

    cfg = tiny()
    torch.manual_seed(0)
    brain = Brain(cfg)
    striatum, hypothalamus = brain.basal_ganglia, brain.hypothalamus
    hungry = hypothalamus.needs_of(InteroceptiveState(energy=0.1, rest=0.9).to_tensor(1), 1, "cpu", torch.float32)
    fed = hypothalamus.needs_of(InteroceptiveState(energy=1.0, rest=0.9).to_tensor(1), 1, "cpu", torch.float32)
    assert hungry[0, NEEDS.index("energy")] == pytest.approx(0.9) and fed[0, NEEDS.index("energy")] == 0.0
    state, options = torch.randn(1, cfg.memory_dim), torch.randn(1, 3, cfg.model_dim)
    with torch.no_grad():
        # Zero at first: a need changes nothing until it is learnt what meets it.
        assert torch.equal(striatum.option_values(state, options, hungry), striatum.option_values(state, options, fed))
        # Option 0 meets hunger: worth more to the hungry body, nothing more to the fed one.
        striatum.option_relief.weight.zero_()
        striatum.option_relief.weight[NEEDS.index("energy")] = options[0, 0] / options[0, 0].norm() ** 2
        gap = striatum.option_values(state, options, hungry) - striatum.option_values(state, options, fed)
    assert float(gap[0, 0]) == pytest.approx(0.9, abs=1e-4)


# ------------------------------------------------------------------ saying how it is
def test_it_says_how_it_is_from_its_self_model_and_report_validity_reads_it():
    from brain.data.tokenizer import tokenizer_for
    from brain.eval.selfhood import report_validity
    from brain.selfhood import InteroceptiveState
    from brain.selfhood.report import (ATTRIBUTES, REPORTED_CHANNELS, preference, report_loss,
                                       report_probes, truths)

    cfg = tiny()
    trainer = trainer_for(cfg)
    seen = watched(trainer)
    life_for(trainer).step()
    assert "self_report" in seen[-1][0]                            # trained in a lived step
    speech, tokenizer = trainer.model.language_production, tokenizer_for(cfg)
    felt = torch.cat([InteroceptiveState(energy=e, rest=r, confidence=c, valence=v).to_tensor(1)
                      for e, r, c, v in [(0.1, 0.9, 0.2, 0.5), (0.9, 0.1, 0.8, -0.5)] * 5])
    truth = truths(felt)
    assert truth[0, ATTRIBUTES.index("hunger")] and not truth[1, ATTRIBUTES.index("hunger")]
    # Its report is spoken from the self-model's state alone: learning to say the truth there
    # makes it prefer the true statement.
    state = torch.randn(len(felt), cfg.model_dim, generator=torch.Generator().manual_seed(0))
    state[1::2] = -state[0::2]
    optimizer = torch.optim.Adam(speech.parameters(), lr=3e-3)
    for _ in range(150):
        optimizer.zero_grad()
        report_loss(speech, state, truth, tokenizer, available=("hunger",)).backward()
        optimizer.step()
    with torch.no_grad():
        prefer = preference(speech, state, tokenizer)
    hunger = ATTRIBUTES.index("hunger")
    assert torch.equal(prefer[:, hunger] > 0, truth[:, hunger])
    validity = report_validity(report_probes(speech, state, felt, tokenizer), channels=REPORTED_CHANNELS)
    assert validity["sufficient"] and set(validity["channels"]) == set(REPORTED_CHANNELS)
    assert validity["channels"]["energy"]["correlation"] > 0.5


def test_each_thing_it_says_of_itself_begins_with_a_letter_of_its_own():
    """After "i am " every statement begins with a token no other statement begins with, so the
    next token Broca's area finds likely is a choice about one attribute: "i am sure" and "i am
    sad" began alike, and learning to say "sad" moved the readiness to say "unsure"."""
    from brain.data.tokenizer import tokenizer_for
    from brain.selfhood.report import STATEMENTS

    tokenizer = tokenizer_for(tiny())
    said = [s for _, yes, no in STATEMENTS for s in (yes, no)]
    stem = tokenizer.encode("i am ")
    stem = stem[stem.ne(tokenizer.pad_id)]
    first = []
    for statement in said:
        tokens = tokenizer.encode(statement)
        assert torch.equal(tokens[: len(stem)], stem), statement
        first.append(int(tokens[len(stem)]))
    assert len(set(first)) == len(said)


def test_its_report_hears_how_it_feels_however_the_moment_varies():
    """What it says of how it is is spoken from the default mode's write with its read of the felt
    state's own channels on a token of its own. Summed into one token, how hungry it was moved the
    write by a hundredth of its length beside the moment's readout and the insula's feeling, and
    a report trained on it stayed at chance (docs/training.md, round six); here, with the moment
    varying as a lived one does, it learns to say it is hungry when it is."""
    from brain.data.tokenizer import tokenizer_for
    from brain.regions.default_mode import DefaultMode
    from brain.regions.language_production import LanguageProductionCortex
    from brain.selfhood import InteroceptiveState
    from brain.selfhood.interoception import CHANNELS
    from brain.selfhood.report import ATTRIBUTES, preference, report_loss, truths

    cfg = tiny()
    torch.manual_seed(0)
    mode, speech = DefaultMode(cfg.model_dim, cfg.memory_dim, len(CHANNELS)), LanguageProductionCortex(cfg)
    tokenizer = tokenizer_for(cfg)
    draw = torch.Generator().manual_seed(1)

    def moments(n):
        """``n`` moments: the self cortex's readout and the insula's feeling large and varying, the
        felt state any energy and any valence."""
        felt = torch.cat([InteroceptiveState(energy=float(e), valence=float(v)).to_tensor(1)
                          for e, v in zip(torch.rand(n, generator=draw), torch.rand(n, generator=draw) * 2 - 1)])
        cortex = {"tokens": torch.randn(n, 2, cfg.model_dim, generator=draw),
                  "readout": 3.0 * torch.randn(n, cfg.model_dim, generator=draw)}
        written = mode(cortex, torch.ones(n), felt=3.0 * torch.randn(n, cfg.model_dim, generator=draw), state=felt)
        return written["report"], felt

    said, felt = moments(4)
    assert said.shape == (4, 2, cfg.model_dim)
    # its read of the felt state is the second token: the moment and the feeling do not move it
    again = mode({"tokens": torch.randn(4, 2, cfg.model_dim), "readout": torch.randn(4, cfg.model_dim)},
                 torch.ones(4), felt=torch.randn(4, cfg.model_dim), state=felt)["report"]
    assert torch.allclose(again[:, 1], said[:, 1]) and not torch.allclose(again[:, 0], said[:, 0])
    hunger = ATTRIBUTES.index("hunger")
    optimizer = torch.optim.Adam(list(mode.parameters()) + list(speech.parameters()), lr=3e-3)
    for _ in range(150):
        said, felt = moments(32)
        optimizer.zero_grad()
        report_loss(speech, said, truths(felt), tokenizer, available=("hunger",)).backward()
        optimizer.step()
    with torch.no_grad():
        said, felt = moments(64)
        ready = preference(speech, said, tokenizer)[:, hunger]
    hungry = truths(felt)[:, hunger]
    concordance = (ready[hungry][:, None] > ready[~hungry][None, :]).float().mean()
    assert float(concordance) > 0.9


def test_unsure_is_less_sure_than_it_usually_is_where_it_says_so():
    """Its felt confidence sat below 0.5 in 99% of the reports a life trained on: unsure is told
    against how sure it usually is in the lived moments it says how it is (the monitor's running
    median, saved with its scales), and against 0.5 before it knows."""
    from brain.selfhood import InteroceptiveState
    from brain.selfhood.interoception import InteroceptiveMonitor
    from brain.selfhood.report import ATTRIBUTES, truths

    unsure = ATTRIBUTES.index("unsure")
    felt = torch.cat([InteroceptiveState(confidence=c).to_tensor(1) for c in (0.2, 0.35, 0.6)])
    assert truths(felt)[:, unsure].tolist() == [True, True, False]
    assert truths(felt, usual=0.3)[:, unsure].tolist() == [True, False, False]
    monitor = InteroceptiveMonitor(warmup=4)
    assert monitor.usual("confidence") is None
    for value in (0.3, 0.3, 0.3, 0.3):
        monitor.track("confidence", value)
    monitor.observe(confidence=0.9)                       # what it feels elsewhere is not counted
    assert monitor.usual("confidence") == pytest.approx(0.3)
    # the value it is as often above as below: a few large ones do not lift it far
    for value in [0.25, 0.35] * 50 + [0.9] * 5:
        monitor.track("confidence", value)
    assert abs(monitor.usual("confidence") - 0.3) <= 0.06
    kept = InteroceptiveMonitor(warmup=4)
    kept.load_state(monitor.state())
    assert kept.usual("confidence") == pytest.approx(monitor.usual("confidence"))
    # a lived step tells it how sure it usually is there
    trainer = trainer_for(tiny())
    life_for(trainer, count=3).step()
    assert trainer.model.self_system.monitor._seen["confidence"] == 1


def test_how_sure_it_usually_is_is_learnt_where_it_lives_and_not_in_a_film():
    """Unsure is less sure than it usually is where it says how it is in its life. A film's step says
    how it is too (unsure or certain, glad or sad), and there its felt confidence was 1.00 where in
    the rooms it was 0.30 to 0.45: taken into the running median, half of what it took in was a
    film's, the median wandered between the two, and unsure was true in 84-100% of a stretch's lived
    reports (docs/training.md, round six: the felt body). A film's report is told against the usual
    of its life, and leaves it as it was."""
    from brain.selfhood import InteroceptiveState

    cfg = tiny()
    trainer = trainer_for(cfg)
    monitor = trainer.model.self_system.monitor
    rows = 2
    said = [{"self_report": torch.zeros(rows, 2, cfg.model_dim)}]
    certain = InteroceptiveState(confidence=1.0).to_tensor(rows)
    for _ in range(3):
        assert trainer._self_report(said, [certain], {}) is not None     # a film's step, said all the same
    assert monitor._seen.get("confidence", 0) == 0 and monitor.usual("confidence") is None
    life_for(trainer, count=3).step()                                    # a lived step tells it
    assert trainer.model.self_system.monitor._seen["confidence"] == 1


def test_a_rare_answer_counts_as_much_over_a_life():
    """Each row of the report counts by how rare its answer has been, so a life where hunger is
    true a fifth of the time weighs saying so as much as saying it is not."""
    from brain.selfhood.report import ATTRIBUTES, RAREST, ReportShares, balanced

    true = torch.tensor([True, False, False, False, False])
    weights = balanced(true, 0.2)
    assert weights.tolist() == pytest.approx([2.5, 0.625, 0.625, 0.625, 0.625])
    assert float(weights[true].sum()) == pytest.approx(float(weights[~true].sum()))
    assert float(balanced(true, 0.0)[0]) == pytest.approx(0.5 / RAREST)
    shares = ReportShares(momentum=0.5)
    truth = torch.zeros(4, len(ATTRIBUTES), dtype=torch.bool)
    truth[0, ATTRIBUTES.index("hunger")] = True
    before = shares.update(truth)
    assert before["hunger"] == 0.5                         # a step is not weighed by itself
    assert shares.update(truth)["hunger"] == pytest.approx(0.5 * 0.5 + 0.5 * 0.25)


# ------------------------------------------------------------------ what its choices bring
def test_what_it_does_with_its_mind_has_its_consequence_in_a_lived_stretch():
    from brain.data.tokenizer import tokenizer_for
    from brain.embodiment import epistemic
    from brain.regions.basal_ganglia import ACTIONS
    from world.api import Action

    cfg = tiny()
    trainer = trainer_for(cfg)
    life = life_for(trainer, count=3)
    batch = life.rollout()
    taken = batch["world"]["epistemic"]
    assert taken.shape == (3, cfg.sequence_length) and not (taken == ACTIONS.index("use_tool")).any()
    # Reading brings a page, consulting advice; asking is in its own words only (none put in its
    # mouth); what it chose is carried.
    tokenizer = tokenizer_for(cfg)
    chose = torch.tensor([ACTIONS.index("read"), ACTIONS.index("consult"), ACTIONS.index("report")])
    said = epistemic.words(chose, life.beings, None, __import__("random").Random(0))
    assert said[0] in epistemic.PAGES and said[1].startswith("you are") and 2 not in said
    tokens = epistemic.rewrite(torch.zeros(3, cfg.text_tokens, dtype=torch.long), said, tokenizer)
    assert torch.equal(tokens[0], tokenizer.encode(said[0])[: cfg.text_tokens])
    asked = epistemic.ask([Action(), Action(say="hi")], torch.tensor([ACTIONS.index("ask")] * 2))
    assert not asked[0].say and asked[1].say == "hi"
    carried = epistemic.carry({"anatomy.choice": torch.full((3, len(ACTIONS)), 1 / len(ACTIONS))}, chose)
    assert torch.equal(carried["anatomy.choice"].argmax(-1), chose) and float(carried["anatomy.choice"].sum()) == 3
    # The policy is credited with what it did, by the stretch's own reward.
    seen = watched(trainer)
    trainer.step("world", batch)
    assert "policy" in seen[-1][0]


def test_a_lived_choice_is_scored_under_the_distribution_it_was_drawn_from():
    """A policy gradient is the gradient of what was drawn only under the distribution it was drawn
    from. The lived loss scored each choice at the felt temperature while ``epistemic.choose`` drew it
    at one; the temperature fell to its floor and every unrewarded moment pushed the top choice up
    (docs/training.md, round six). The film's step, whose action is not drawn, keeps the temperature."""
    from brain.embodiment import epistemic
    from brain.regions.basal_ganglia import ACTIONS, LIVE_ONLY, mask_actions

    trainer = trainer_for(tiny())
    rows, ticks = 3, 4
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(rows, ticks, len(ACTIONS), generator=generator) * 3.0
    value = torch.rand(rows, ticks, generator=generator) * 0.3
    taken = torch.stack([epistemic.choose({"policy": {"probabilities": logits[:, t].softmax(-1)}}, generator)
                         for t in range(ticks)], dim=1)
    reward = torch.where(taken == ACTIONS.index("think"), epistemic.PAID, 0.0)
    states = [{"action_logits": logits[:, t], "value": value[:, t]} for t in range(ticks)]
    # Affect far from neutral: a temperature of 0.31, its floor.
    felt = [{"temperature": torch.full((rows,), 0.31)} for _ in range(ticks)]
    lived = trainer._policy_loss(states, felt, {"world": {"epistemic": taken, "epistemic_reward": reward,
                                                          "reward": reward}})
    # What choose drew from: the policy as it is, an instrument never.
    drawn = mask_actions(logits, epistemic.UNAVAILABLE).log_softmax(-1).gather(-1, taken.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(lived["policy"], -(drawn * (reward - value)).mean(), atol=1e-6)
    # The film's argmax is not drawn: its loss reads the temperature.
    film = trainer._policy_loss(states, felt, {})
    scaled = mask_actions(logits / 0.31, LIVE_ONLY).log_softmax(-1)
    chosen = scaled.gather(-1, scaled.argmax(-1, keepdim=True)).squeeze(-1)
    progress = float(trainer._learning_progress)
    assert torch.allclose(film["policy"], -(chosen * (progress - value)).mean(), atol=1e-6)


def test_an_action_of_mind_not_chosen_keeps_its_worth():
    """A softmax policy's gradient on an action scales with how often it is drawn, so an action rarely
    drawn was squeezed toward nothing and never came back: in every round-six run some situation went
    over to another's action and stayed there. What each action is worth, from the striatum's input
    and from which words it heard, is moved only where that action is carried out, by dopamine's
    error on what it earned; the choice follows the values, never less than nothing, and neither the
    policy gradient nor a film's step, where nothing is carried out, moves one; where the values
    choose, the head's policy gradient is left out (docs/training.md, round six continued)."""
    from brain.embodiment import epistemic
    from brain.regions.basal_ganglia import ACTIONS, VALUE_GAIN, policy_loss

    trainer = trainer_for(tiny())
    striatum = trainer.model.basal_ganglia
    generator = torch.Generator().manual_seed(0)
    state = torch.randn(4, trainer.cfg.memory_dim, generator=generator)
    heard = torch.randn(4, striatum.word_values.in_features, generator=generator)
    # Worth nothing at first: it chooses as its head does.
    with torch.no_grad():
        assert torch.all(striatum.worth(state, heard) == 0)
        assert torch.equal(striatum(state, heard)[0], striatum.action_head(state))
    read = ACTIONS.index("read")
    others = [i for i in range(len(ACTIONS)) if i != read]
    values = list(striatum.action_values.parameters()) + list(striatum.word_values.parameters())
    optimizer = torch.optim.SGD(values, lr=0.1)
    before = striatum.worth(state, heard).detach()
    logits, value = striatum(state, heard)
    terms = policy_loss(logits, value, torch.full((4,), read), torch.full((4,), epistemic.PAID),
                        values=striatum.worth(state, heard))
    assert all(g is None for g in torch.autograd.grad(terms["policy"], values, retain_graph=True,
                                                      allow_unused=True))
    # Where the values choose, the head learns nothing from the choice.
    head = list(striatum.action_head.parameters())
    assert all(g is None for g in torch.autograd.grad(terms["total"], head, retain_graph=True, allow_unused=True))
    terms["total"].backward()
    assert all(float(p.grad.abs().sum()) > 0 for p in values)          # from its input and from the words
    optimizer.step()
    # Its input, which the motor cortex and the body's values read too, is read and not taught;
    # which words it heard is its own attention's, and is.
    taught = state.clone().requires_grad_(True), heard.clone().requires_grad_(True)
    grads = torch.autograd.grad(striatum.worth(*taught)[:, read].sum(), taught, allow_unused=True)
    assert grads[0] is None and float(grads[1].abs().sum()) > 0
    with torch.no_grad():
        after = striatum.worth(state, heard)
        assert torch.all(after[:, read] > before[:, read])
        assert torch.equal(after[:, others], before[:, others])         # what was not chosen keeps its worth
        # The choice follows the values: VALUE_GAIN in the logits for each unit of worth ...
        assert torch.allclose(striatum(state, heard)[0] - striatum.action_head(state), VALUE_GAIN * after, atol=1e-5)
        # ... and a value carried below nothing counts as nothing.
        striatum.action_values.bias[read] -= 10.0
        assert torch.allclose(striatum(state, heard)[0], striatum.action_head(state), atol=1e-5)
    # Taught where the choices were carried out, a lived stretch; a film's argmax earns nothing.
    with torch.no_grad():
        striatum.action_values.bias[read] += 20.0       # reading worth far more than the rest
    ticks = 2
    states = [{"action_logits": striatum(state, heard)[0], "value": striatum(state, heard)[1],
               "action_values": striatum.worth(state, heard)} for _ in range(ticks)]
    taken = torch.full((4, ticks), read)
    reward = torch.full((4, ticks), epistemic.PAID)
    lived = trainer._policy_loss(states, None, {"world": {"epistemic": taken, "epistemic_reward": reward,
                                                          "reward": reward}})
    film = trainer._policy_loss(states, None, {})
    assert "worth" in lived and "worth" not in film
    assert all(g is None for g in torch.autograd.grad(film["total"], values, retain_graph=True, allow_unused=True))
    # A film's argmax is the head's own, what the values favour taken out of it.
    from brain.regions.basal_ganglia import LIVE_ONLY, mask_actions

    own = mask_actions(torch.stack([striatum.action_head(state)] * ticks, dim=1), LIVE_ONLY).log_softmax(-1)
    chosen = own.gather(-1, own.argmax(-1, keepdim=True)).squeeze(-1)
    critic = torch.stack([s["value"] for s in states], dim=1)
    assert not torch.all(own.argmax(-1) == read)
    assert torch.allclose(film["policy"], -(chosen * (float(trainer._learning_progress) - critic)).mean(), atol=1e-5)


def test_a_question_met_is_paid_by_who_was_there_when_it_was_asked(monkeypatch):
    """A question comes only with someone in view, and asking it pays when someone is there to answer.
    It was judged after the moment's actions were sent, so a question asked of someone who then
    stepped out of view, or whom it turned from, was paid nothing: 5 of 60 questions met on the lesion
    study's life (docs/training.md, round six continued)."""
    from brain.embodiment import epistemic
    from brain.embodiment.life import Life
    from brain.regions.basal_ganglia import ACTIONS

    cfg = tiny()
    life = life_for(trainer_for(cfg), count=2)
    gone = {"now": False}
    live = Life._live

    def leaving(self, *args, **kwargs):
        """The moment's actions sent, and everyone it could have asked out of view."""
        gone["now"] = True
        return live(self, *args, **kwargs)

    def words(*args, **kwargs):
        gone["now"] = False                             # a new moment: they are back in view
        return {}

    monkeypatch.setattr(Life, "_live", leaving)
    monkeypatch.setattr(epistemic, "words", words)
    monkeypatch.setattr(epistemic, "_someone", lambda being: not gone["now"])
    monkeypatch.setattr(epistemic, "situation", lambda rng, beings, silent=None: ["question"] * len(beings))
    monkeypatch.setattr(epistemic, "choose", lambda outputs, generator: torch.full(
        (outputs["policy"]["probabilities"].shape[0],), ACTIONS.index("ask")))
    batch = life.rollout()
    assert torch.all(batch["world"]["epistemic_reward"] == epistemic.PAID)


def test_a_film_reads_which_words_it_heard_without_teaching_them():
    """Which words it heard is learnt from what its choices of mind earn, where they are carried out
    (a stretch of life, with a world). A film's step credits its argmax with the step's learning
    progress, drawn and carried out nowhere, and it put nine times the lived step's gradient on the
    word attention's query, keys and values: the route was trained by what a film's argmax was
    credited with (docs/training.md, round six continued)."""
    from brain.data.tokenizer import tokenizer_for
    from brain.embodiment.objective import window

    cfg = tiny()
    trainer = trainer_for(cfg)
    batch = life_for(trainer).rollout()
    model = trainer.model.train()
    striatum = model.basal_ganglia
    with torch.no_grad():
        striatum.word_attention.out.weight.normal_(0.0, 0.5)    # as if it had learnt something
    tokenizer = tokenizer_for(cfg)
    text = tokenizer.encode("here, read this page")[: cfg.text_tokens].unsqueeze(0).repeat(2, 1)
    inputs = dict(video=None, audio=None, text=text, sensors=batch["sensors"][:, 0],
                  telemetry=torch.zeros(2, cfg.telemetry_dim), drives=torch.zeros(2, cfg.drive_dim),
                  age_fraction=torch.zeros(2, 1), language_gate=torch.ones(2, 1))
    route = list(striatum.word_attention.parameters())
    for lived in (True, False):
        out = model.encode(**inputs, **(window(batch, 0, torch.device("cpu")) if lived else {}))
        grads = torch.autograd.grad(out["action_logits"].sum() + out["value"].sum(), route, allow_unused=True)
        assert any(g is not None and float(g.abs().sum()) > 0 for g in grads) == lived
        assert out["heard_words"].abs().sum() > 0                  # heard all the same


def test_the_striatum_hears_the_words_as_the_lexicon_holds_them_and_nothing_in_silence():
    """Which words were said reach the striatum one vector per word piece, never its padding: the
    workspace's pool of them, an average over the sentence once trained, carried the four situations
    at 0.4% of its length and the policy could not learn which it heard (docs/training.md, round six).
    They are the lexicon's rows, not the language cortex's tokens: those moved 3 to 11% of their
    length a round as reading trained the language cortex, faster than the striatum's values could
    follow (round six continued). Read without teaching the lexicon; a moment with no words adds
    nothing."""
    from brain.data.tokenizer import tokenizer_for
    from brain.embodiment.objective import window

    cfg = tiny()
    trainer = trainer_for(cfg)
    batch = life_for(trainer).rollout()
    model = trainer.model.eval()
    striatum = model.basal_ganglia
    with torch.no_grad():
        striatum.word_attention.out.weight.normal_(0.0, 0.5)     # as if it had learnt something
        striatum.word_attention.out.bias.fill_(0.3)
    got = {}
    hooks = [model.language_cortex.register_forward_hook(lambda m, a, o: got.update(language=o)),
             striatum.word_attention.register_forward_hook(lambda m, a, o: got.update(heard=a, out=o))]
    tokenizer = tokenizer_for(cfg)
    text = torch.stack([tokenizer.encode("here, read this page")[: cfg.text_tokens],
                        torch.full((cfg.text_tokens,), int(tokenizer.pad_id), dtype=torch.long)])
    inputs = dict(video=None, audio=None, text=text, sensors=batch["sensors"][:, 0],
                  telemetry=torch.zeros(2, cfg.telemetry_dim), drives=torch.zeros(2, cfg.drive_dim),
                  age_fraction=torch.zeros(2, 1), language_gate=torch.ones(2, 1),
                  **window(batch, 0, torch.device("cpu")))
    out = model.encode(**inputs)                        # with its graph: is the line one way?
    for hook in hooks:
        hook.remove()
    _, words, padding = got["heard"]
    language = got["language"]
    # The lexicon's rows of the words said, read, not taught.
    assert torch.equal(words, model.language_cortex.embedding(text)) and not words.requires_grad
    assert torch.equal(padding, language["padding_mask"] | language["empty"].unsqueeze(1))
    assert padding[1].all() and not padding[0].all()
    assert float(got["out"][0].abs().sum()) > 0 and torch.all(got["out"][1] == 0)
    assert torch.all(striatum.into(got["out"])[1] == 0)            # nothing heard, nothing added
    assert torch.equal(out["heard_words"], got["out"])
    # Its words alone decide what it reads of them: the padding after them is never attended to.
    longer = words.clone()
    longer[0, padding[0]] = torch.randn_like(longer[0, padding[0]]) * 5.0
    state = torch.zeros(2, cfg.memory_dim)
    with torch.no_grad():
        assert torch.allclose(striatum.hear(state, longer, padding), striatum.hear(state, words, padding), atol=1e-5)


def test_the_striatum_reads_each_word_against_its_sentence_never_padding_or_silence():
    """The language cortex's word tokens are nearly one vector (a feature's spread 0.01 to 0.05 of a
    norm of 8 on the study's trained brains), and that vector turns as reading trains the language
    cortex: a running mean lagged it by half its length and every sentence read alike. Each word is
    taken against its sentence's own mean, and the scale is learnt from words, never from padding or
    a silent moment's zeroed column (docs/training.md, round six)."""
    from brain.regions.basal_ganglia import WordAttention

    attention = WordAttention(8, 4, 2).train()
    words = torch.randn(3, 5, 4) + 3.0
    padding = torch.zeros(3, 5, dtype=torch.bool)
    padding[0, 3:] = True
    padding[2] = True                                   # a moment with no words
    words[padding] = 100.0                              # what padding and silence hold never counts
    with torch.no_grad():
        attention.out.weight.fill_(0.1)
        out = attention(torch.zeros(3, 8), words, padding)
    heard = ~padding[:2]
    centred = torch.cat([words[row][heard[row]] - words[row][heard[row]].mean(0) for row in range(2)])
    first = 1.0 / attention.standardise.PRIOR           # the first update's rate
    assert torch.allclose(attention.standardise.mean, torch.zeros(4).lerp(centred.mean(0), first), atol=1e-5)
    assert torch.allclose(attention.standardise.square, torch.ones(4).lerp(centred.pow(2).mean(0), first), atol=1e-5)
    assert torch.all(out[2] == 0) and float(out[0].abs().sum()) > 0
    # Silence alone leaves what it knows of words as it was.
    known = [b.clone() for b in attention.standardise.buffers()]
    with torch.no_grad():
        attention(torch.zeros(1, 8), words[2:], padding[2:])
    assert all(torch.equal(a, b) for a, b in zip(known, attention.standardise.buffers()))
    # What every word of a sentence holds in common does not change which words it heard.
    attention.eval()
    with torch.no_grad():
        moved = attention(torch.zeros(3, 8), words + torch.randn(4) * 5.0, padding)
        assert torch.allclose(moved, attention(torch.zeros(3, 8), words, padding), atol=1e-5)


def test_its_efference_copy_is_the_verb_carried_out_not_a_lead_it_did_not_follow():
    """A caregiver may offer a lead (``guided``) that the body does not follow; only where the
    lead was the action sent (``own`` 0) is the caregiver's verb the one carried out."""
    from brain.training import executed_verbs

    world = {"verb": torch.tensor([[1, 2, 3]]), "guide_verb": torch.tensor([[7, 8, 9]]),
             "guided": torch.tensor([[1.0, 1.0, 0.0]]), "own": torch.tensor([[1.0, 0.0, 1.0]])}
    verbs = [int(v) for v in executed_verbs(world, 3)]
    # offered and not followed: its own; offered and sent: the caregiver's; none offered: its own
    assert verbs == [1, 8, 3]


def test_the_striatum_values_the_option_carried_out_its_own_or_the_caregivers():
    """Dopamine teaches the value of the option the body went for: where the caregiver's lead was
    the action sent (``own`` 0), the return belongs to the caregiver's option, not to the one the
    body would have chosen."""
    from types import SimpleNamespace

    from brain.embodiment.objective import _striatum

    class VTA:
        def teach(self, returns, values):
            return returns - values

    trainer = SimpleNamespace(model=SimpleNamespace(vta=VTA()))
    values = torch.arange(5, dtype=torch.float32).unsqueeze(0)            # option k is worth k
    states = [{"striatal_values": values}, {"striatal_values": values}]
    world = {"target": torch.tensor([[1, 2]]), "guide_target": torch.tensor([[4, 3]]),
             "own": torch.tensor([[1.0, 0.0]])}
    _striatum(trainer, states, world, torch.zeros(1, 2), {})
    taken, _ = trainer.striatal_taken
    assert taken.tolist() == [[1.0, 3.0]]          # its own where it chose, the caregiver's where led


def test_its_foresight_learns_in_a_lived_stretch_and_keeps_only_the_lives_it_is_living():
    from collections import deque

    cfg = tiny()
    trainer = trainer_for(cfg)
    life = life_for(trainer, count=2)
    trainer.stream_limit = 3
    trainer._foreseen = {f"world:gone#{n}": deque([(0, None, None)]) for n in range(5)}
    seen = watched(trainer)
    batch = life.rollout()
    trainer.step("world", batch)
    assert "self.foresight" in seen[-1][0]
    # The lives it moved on from are let go first; the ones it is living are kept.
    assert len(trainer._foreseen) == 3 and all(s in trainer._foreseen for s in batch["stream"])


def test_a_situation_never_takes_the_place_of_what_its_mind_brought():
    import random

    from brain.embodiment import epistemic
    from brain.regions.basal_ganglia import ACTIONS

    cfg = tiny()
    life = life_for(trainer_for(cfg), count=3)
    chose = torch.tensor([ACTIONS.index("read"), ACTIONS.index("report"), ACTIONS.index("report")])
    said = epistemic.words(chose, life.beings, None, random.Random(0))
    heard = torch.zeros(3, cfg.text_tokens, dtype=torch.long)
    heard[2, 0] = 5                                     # someone spoke to the third
    silent = epistemic.quiet(heard, 0, brought=said)
    # The page it chose to read is what it hears; only the second heard nothing at all.
    assert silent == [False, True, False]
    situations = epistemic.situation(random.Random(1), life.beings, silent)
    said.update(epistemic.heard(situations))
    assert said[0] in epistemic.PAGES and situations[0] is None and situations[2] is None


# ------------------------------------------------------------------ confidence in its own reading
def test_the_cingulate_is_scored_on_how_much_of_its_own_reading_was_right(text_dir):
    from brain.selfhood.metacognition import prediction_evidence

    cfg = tiny()
    trainer = trainer_for(cfg)
    seen = watched(trainer)
    trainer.step("text", next(iter(DataLoader(TextCorpusDataset(text_dir, cfg, sequence_length=2), batch_size=2))))
    terms = seen[-1][0]
    assert "self.reading_confidence" in terms
    # Only the cingulate learns from it: the reading it judges is its own, detached.
    broca = trainer.model.language_production
    tokens = torch.randint(1, 200, (2, 12))
    term = trainer._reading_confidence(broca.language_hidden(tokens), broca.head, tokens)
    named = [(n, p) for n, p in trainer.model.named_parameters() if p.requires_grad]
    grads = torch.autograd.grad(term, [p for _, p in named], allow_unused=True)
    reached = {n for (n, _), g in zip(named, grads) if g is not None}
    assert reached and all(n.startswith("anterior_cingulate.metacognition.") for n in reached)
    # Scored against how much was right: a sure, right reading costs nothing; a sure, wrong one all.
    meta = trainer.model.anterior_cingulate.metacognition
    head = nn.Linear(cfg.model_dim, 8)
    tokens = torch.tensor([[1, 2, 3, 4, 5]] * 2)
    hidden = torch.zeros(2, 5, cfg.model_dim)
    with torch.no_grad():
        for parameter in meta.head.parameters():
            parameter.zero_()
        meta.head[-1].bias.fill_(20.0)                   # sure of itself, whatever the evidence
        head.weight.zero_()
        head.bias.zero_()
        head.bias[2:6] = 10.0                            # predicts one of the right words
    assert float(prediction_evidence(head(hidden[:, :-1])).shape[-1]) > 0
    cost = float(trainer._reading_confidence(hidden, head, tokens))
    assert 0.0 < cost <= 1.0


# ------------------------------------------------------------------ round seven: how it feels, what matters
def test_the_readout_keeps_how_it_feels_in_a_lived_step():
    """Nothing asked the workspace's readout to keep the felt state: where the words or the scene of
    a moment moved it the length of itself, the felt state's mark on it turned with them, and its
    body's channels never reached it (docs/lesions.md, round seven). In a lived step it is asked to,
    through a head of its own (zero at first) against the felt state's channels as the default mode
    reads them, in the lived windows and in the cue-conflict moment; a film's step asks nothing.
    The head is drawn, as the senses' heads are: it is read in training only, and a head of zeros
    hands the readout no gradient toward a channel it does not already carry."""
    from brain.selfhood.interoception import CHANNELS, InteroceptiveState

    cfg = tiny()
    trainer = trainer_for(cfg)
    head = trainer.model.prefrontal_cortex.readout_heads["felt"]
    assert head.out_features == len(CHANNELS) and float(head.weight.detach().abs().sum()) > 0.0
    workspace = [p for n, p in trainer.model.named_parameters() if n.startswith("prefrontal_cortex.workspace.")]
    found = []
    keep = trainer._readout_felt

    def spy(heads, readout, clean, felt, crossed=None):
        value = keep(heads, readout, clean, felt, crossed)
        if value is not None:
            grads = torch.autograd.grad(value, [head.weight] + workspace, retain_graph=True, allow_unused=True)
            found.append((float(value.detach()), len(felt), crossed is not None and crossed[4] is not None, grads))
        return value
    trainer._readout_felt = spy
    life = life_for(trainer, count=3)
    for _ in range(2):
        life.step()
    assert found, "a lived step asks the readout to keep how it feels"
    value, windows, conflicted, grads = found[-1]
    assert value > 0 and windows == cfg.sequence_length and conflicted
    assert float(grads[0].abs().sum()) > 0                         # the head learns
    assert any(g is not None and float(g.abs().sum()) > 0 for g in grads[1:])   # and so does the readout
    # The target is the felt state against how it usually feels, read without moving it.
    mode = trainer.model.default_mode
    before = mode.usual.mean.clone()
    felt = InteroceptiveState(valence=0.5, energy=0.2).to_tensor(2)
    read = mode.against_usual(felt)
    assert torch.equal(mode.usual.mean, before) and float(read.abs().max()) < 1.0
    # A film's step (no world) asks nothing of it.
    assert trainer._felt_lived([felt], {}) is None


def test_what_hurts_and_who_is_upset_count_in_how_strongly_a_moment_is_felt():
    """Salience's label was the larger of the two appraisals it is handed (unexpectedness, how much
    better or worse than expected), so it read them off and nothing of the moment moved it: a bump
    that hurt and a person crying moved it by less than a thousandth (docs/lesions.md, round seven).
    In a lived moment what matters to it counts too, the larger of how much its body hurts and how
    upset the people it is with are, on top of whatever else was felt; never as an appraisal it is
    handed."""
    from brain.embodiment.senses import INTEROCEPTION
    from brain.selfhood.affect import salience_target

    targets = {"arousal": torch.tensor([0.2, 0.6]), "valence": torch.tensor([-0.1, 0.0])}
    assert salience_target(targets).tolist() == pytest.approx([0.2, 0.6])
    # on top of whatever else was felt, as the chance of either
    assert salience_target({**targets, "matters": torch.tensor([0.5, 0.1])}).tolist() == pytest.approx([0.6, 0.64])
    # What matters, from a lived stretch: its pain, and the most upset of the people in view.
    world = {"interoception": torch.zeros(2, 3, len(INTEROCEPTION)), "mood": torch.zeros(2, 3, 4),
             "mood_mask": torch.zeros(2, 3, 4)}
    world["interoception"][0, 1, INTEROCEPTION.index("pain")] = 0.7
    world["mood"][1, 1] = torch.tensor([-0.4, -0.9, 0.5, 0.0])
    world["mood_mask"][1, 1] = torch.tensor([1.0, 0.0, 1.0, 0.0])     # the second is no one it sees
    from brain.training import LifespanTrainer

    # (round eight: each its own column, the hurt the moment brought beside them; below)
    matters = LifespanTrainer._what_matters({"world": world}, 1)
    assert matters[:, :2].flatten().tolist() == pytest.approx([0.7, 0.0, 0.0, 0.4])
    assert LifespanTrainer._what_matters({}, 1) is None
    # The self-loop takes it into the label and not into what it appraises.
    cfg = tiny()
    trainer = trainer_for(cfg)
    system = trainer.model.self_system
    memory = torch.zeros(2, cfg.memory_dim)
    trainer.model.eval()                         # the running scales held: the same appraisal twice
    with system.kept(), torch.no_grad():
        plain = system.observe(memory, surprise=torch.zeros(2))
        hurt = system.observe(memory, surprise=torch.zeros(2), matters=torch.tensor([1.0, 0.0]))
    trainer.model.train()
    assert "matters" not in plain["affect_targets"]
    assert torch.equal(plain["affect"]["appraisal"], hurt["affect"]["appraisal"])
    assert hurt["affect_targets"]["matters"].tolist() == [[1.0], [0.0]]
    # And a lived step's training hands it over, window by window (living the stretch does not).
    batch = life_for(trainer, count=2).rollout()
    seen = []
    observe = system.observe

    def spy(memory, **kwargs):
        seen.append(kwargs.get("matters"))
        return observe(memory, **kwargs)
    system.observe = spy
    trainer.step("world", batch)
    assert len(seen) == cfg.sequence_length and all(m is not None and m.shape == (2, 3) for m in seen)


# ------------------------------------------------------------------ round eight: salience's pathways, the readout's balance
def test_salience_is_about_the_moment_not_the_step():
    """Salience's label was the larger of the arousal target and the valence target's size, and the
    valence target is one number for every moment of a step (its learning progress against what was
    expected), near its ceiling in a lived one: the label was that number, and what mattered in the
    moment added little (docs/lesions.md, round eight). It is about the moment now, each row its own:
    something new (the arousal target), and in a lived moment its pain, the most upset person's
    distress and the hurt the moment brought, as the chance of any of them."""
    from brain.embodiment.senses import INTEROCEPTION
    from brain.selfhood.affect import salience_target

    targets = {"arousal": torch.tensor([0.2, 0.6]), "valence": torch.tensor([-0.9, -0.9])}
    assert salience_target(targets).tolist() == pytest.approx([0.2, 0.6])          # not 0.9: the step's
    matters = torch.tensor([[0.5, 0.0, 0.0], [0.0, 0.5, 0.5]])
    assert salience_target({**targets, "matters": matters}).tolist() == pytest.approx([0.6, 0.9])
    # The hurt a moment brought is the threat column; a stretch that does not say leaves it at 0.
    world = {"interoception": torch.zeros(2, 3, len(INTEROCEPTION)), "hurt": torch.zeros(2, 3)}
    world["hurt"][1, 2] = 0.25
    assert LifespanTrainer._what_matters({"world": world}, 2).flatten().tolist() == pytest.approx([0, 0, 0, 0, 0, 0.25])
    del world["hurt"]
    assert LifespanTrainer._what_matters({"world": world}, 2)[:, 2].tolist() == [0.0, 0.0]


def test_a_tick_records_the_hurt_it_brought():
    """What a threat in the moment came to: how much more its body hurts after a tick, where its world
    says what happened (a bump); a rise with nothing said to have happened (a new day of its life,
    which begins with a hurt half the time) is not the moment's doing. A lived stretch carries it."""
    from types import SimpleNamespace as N

    from brain.embodiment.life import hurt_of

    def obs(pain, events=()):
        return N(body=N(pain=pain), events=list(events))
    assert hurt_of(obs(0.1), obs(0.35, ["bumped wall"])) == pytest.approx(0.25)
    assert hurt_of(obs(0.1), obs(0.9)) == 0.0                     # a new day's hurt: nothing happened
    assert hurt_of(obs(0.5, ["bumped wall"]), obs(0.4, ["ate apple"])) == 0.0
    trainer = trainer_for(tiny())
    batch = life_for(trainer, count=2).rollout()
    assert batch["world"]["hurt"].shape == batch["world"]["reward"].shape


def test_pain_and_the_people_in_view_reach_the_amygdala():
    """In the probe's moments salience barely moved: a bump that hurts by 0.0001 or less, a person
    crying only through her words, because pain reached the amygdala nowhere and her face only the
    temporoparietal junction (docs/lesions.md, round seven). Its lateral nucleus takes in the
    felt state as the insula holds it (its pain among it) and, for each person in view, the cues of
    their face and voice and the junction's reading of them; what it makes of them adds to salience
    from zero, read without being taught."""
    from brain.embodiment import objective
    from brain.embodiment.senses import INTEROCEPTION
    from brain.selfhood import InteroceptiveState
    from brain.selfhood.empathy import CUES

    cfg = tiny()
    trainer = trainer_for(cfg)
    batch = life_for(trainer, count=2).rollout()
    torch.manual_seed(0)
    brain = Brain(cfg).eval()
    lateral = brain.amygdala.lateral
    assert all(torch.count_nonzero(p) == 0 for p in lateral.parameters())           # zero at first
    assert lateral["others"].in_features == len(CUES) + 1

    def moment(pain: float = 0.0, crying: bool = False, learn: bool = False):
        world = objective.window(batch, 0, torch.device("cpu"))["world"]
        world["interoception"] = world["interoception"].clone()
        world["interoception"][:, INTEROCEPTION.index("pain")] = pain
        world["cues"] = torch.zeros_like(world["cues"])
        world["cues"][:, 0, CUES.index("crying" if crying else "neutral_face")] = 1.0
        rows = world["cues"].shape[0]
        inputs = dict(video=None, audio=None, text=batch["text"][:, 0], sensors=torch.zeros(rows, cfg.sensor_dim),
                      telemetry=torch.zeros(rows, cfg.telemetry_dim), drives=torch.zeros(rows, cfg.drive_dim),
                      age_fraction=torch.full((rows, 1), 0.3), language_gate=torch.ones(rows, 1), world=world,
                      interoception=InteroceptiveState().to_tensor(rows))
        if learn:
            return brain.moment(**inputs)
        with torch.no_grad():
            return brain.moment(**inputs)
    calm = moment()
    assert calm["other_cues"].shape[-1] == len(CUES) and bool(calm["other_present"][:, 0].all())
    with torch.no_grad():                                                      # zero at first: as it was
        assert float(brain.amygdala.weigh(calm["felt_state"]).abs().max()) == 0.0
        for parameter in lateral.parameters():
            parameter.normal_(0.0, 0.05)
    calm, hurt, crying = moment(), moment(pain=0.9), moment(crying=True)
    assert float((hurt["salience"] - calm["salience"]).abs().min()) > 1e-4         # the felt body
    assert float((crying["salience"] - calm["salience"]).abs().min()) > 1e-4       # her face
    # Read, not taught: what the nucleus makes of them reaches its own weights, not what it read.
    out = moment(pain=0.9, crying=True, learn=True)
    body = out["felt_state"].detach().requires_grad_(True)
    cues = torch.cat([out["other_cues"], out["other_valence"].unsqueeze(-1)], dim=-1).detach().requires_grad_(True)
    drive = brain.amygdala.weigh(body, {"cues": cues, "present": out["other_present"]})
    reached = torch.autograd.grad(drive.sum(), [lateral["body"].weight, lateral["others"].weight, body, cues],
                                  allow_unused=True)
    assert all(g is not None and float(g.abs().sum()) > 0 for g in reached[:2])
    assert reached[2] is None and reached[3] is None


def test_the_readout_weighs_its_streams_against_each_other():
    """Nothing weighed the streams the readout keeps: the felt state's squared error pulled on it four
    to ten times as hard as a sense's InfoNCE, and took the readout from the words on one seed and from
    the views on another (docs/lesions.md, round eight). Each stream's term is scaled so its gradient on
    the readout is no larger than the median stream's, from the step and without a gradient of its
    own: the louder scaled down, none raised."""
    readout = torch.randn(6, 8, requires_grad=True)
    loud, middle, quiet = (readout * 10.0).pow(2).sum(), (readout * 0.5).sum(), (readout * 0.1).sum()

    def pull(term):
        return torch.autograd.grad(term, readout, retain_graph=True)[0]
    norms = [float(pull(t).norm()) for t in (loud, middle, quiet)]
    assert norms[0] > norms[1] > norms[2]
    balanced = LifespanTrainer._balanced([loud, middle, quiet], [readout])
    expected = (pull(loud) * (norms[1] / norms[0]) + pull(middle) + pull(quiet)) / 3
    assert torch.allclose(pull(balanced), expected, rtol=1e-4, atol=1e-6)
    # A stream that pulls on nothing (absent this step) is left out; without a graph, the plain mean.
    nothing = readout.sum() * 0.0
    assert torch.allclose(pull(LifespanTrainer._balanced([loud, middle, quiet, nothing], [readout])), expected,
                          rtol=1e-4, atol=1e-6)
    with torch.no_grad():
        plain = LifespanTrainer._balanced([torch.tensor(1.0), torch.tensor(3.0)], [readout])
    assert float(plain) == 2.0
    # A lived step weighs them: the felt state's term among the readout's.
    trainer = trainer_for(tiny())
    seen = []
    balance = LifespanTrainer._balanced

    def spy(losses, readouts):
        seen.append(len(losses))
        return balance(losses, readouts)
    trainer._balanced = spy
    life_for(trainer, count=3).step()
    assert seen and seen[-1] >= 2
