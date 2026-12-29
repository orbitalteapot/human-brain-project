"""The settings a life's introspection is trained with, and the fairer test they are judged on
(``studies/introspection-settings/plan.toml``).

Each guarantee is pinned in a form that fails if it stops holding:

* the two kinds of disturbance no brain is trained on (``flip``, ``offset``) are refused by
  the config and by training's planting, whatever asks for them;
* each does to a stream what the plan says: ``flip`` turns every token through noise's angle
  and keeps its length, ``offset`` adds one direction to every token at noise's size;
* the battery reports detection on them apart (``visible_held_out``), with its own null, and
  without changing the verdict;
* a share of media steps runs with every dropout off, drawn from the step alone, and puts
  every dropout back after;
* the pilot's script trains each condition as the plan says, records the never-trained kinds'
  scores as their own readers, and applies the decision rule as written.
"""

from __future__ import annotations

import dataclasses
import json
import math
import random
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import measure_awareness_at_scale as scale  # noqa: E402
from test_awareness import _synthetic  # noqa: E402

from brain.config import NEVER_TRAINED_KINDS, Config  # noqa: E402
from brain.eval.awareness import awareness_lines, injection_awareness  # noqa: E402
from brain.eval.perturbation import ALL_KINDS, KINDS, NEVER_TRAINED, Planting, perturb  # noqa: E402
from brain.eval.selfhood import ABOVE  # noqa: E402
from brain.research import prereg  # noqa: E402
from brain.selfhood.introspection import dropout_free, dropout_free_step  # noqa: E402

PLAN = ROOT / "studies" / "introspection-settings" / "plan.toml"


# ------------------------------------------------------------------ never trained
@pytest.mark.parametrize("kind", ["flip", "offset"])
def test_a_kind_no_brain_is_trained_on_is_refused_wherever_training_is_asked_for_it(kind):
    assert NEVER_TRAINED_KINDS == NEVER_TRAINED and ALL_KINDS == KINDS + NEVER_TRAINED
    with pytest.raises(ValueError, match="no brain is ever trained"):
        dataclasses.replace(Config(), introspection_kinds=("noise", kind))
    with pytest.raises(ValueError, match="no brain is ever trained"):
        dataclasses.replace(Config(), introspection_kinds=f"noise,{kind}")     # as --set gives it
    with pytest.raises(ValueError, match="never trained on"):
        Planting.draw(4, 1.0, ("noise", kind), (1.0, 1.0), torch.Generator().manual_seed(0))
    with pytest.raises(ValueError, match="among"):
        dataclasses.replace(Config(), introspection_kinds=("static",))      # unknown, as before


def test_flip_turns_each_token_as_noise_does_and_keeps_its_length():
    value = torch.randn(2, 6, 512)
    for strength in (1.0, 3.0):
        flipped = perturb(value, "flip", strength, torch.Generator().manual_seed(1))
        assert torch.allclose(flipped.norm(dim=-1), value.norm(dim=-1))            # no energy added
        sign = (flipped / value).round()
        assert torch.equal(sign, sign[:1, :1].expand_as(sign))                       # one subset, every token
        cosine = float(nn.functional.cosine_similarity(flipped, value, dim=-1).mean())
        assert cosine == pytest.approx(1 / math.sqrt(1 + strength ** 2), abs=0.05)  # noise's angle
        noise = perturb(value, "noise", strength, torch.Generator().manual_seed(1))
        assert float(nn.functional.cosine_similarity(noise, value, dim=-1).mean()) == pytest.approx(cosine, abs=0.06)


def test_offset_adds_one_direction_to_every_token_at_noises_size():
    value = torch.randn(1, 5, 256) * 3.0
    moved = perturb(value, "offset", 2.0, torch.Generator().manual_seed(2))
    delta = moved - value
    assert torch.allclose(delta, delta[:, :1].expand_as(delta))                      # rank one: shared
    rms = float(value.pow(2).mean().sqrt())
    assert float(delta[0, 0].pow(2).mean().sqrt()) == pytest.approx(2.0 * rms, rel=1e-4)
    again = perturb(value, "offset", 2.0, torch.Generator().manual_seed(2))
    assert torch.equal(again, moved)                                                  # drawn from the generator


# ------------------------------------------------------------------ the battery
def test_the_battery_reports_the_kinds_the_workspace_can_see_apart():
    """A sense that rises for whatever changes what the workspace reads, and not for a foreign
    percept, passes on the never-trained kinds; foreign alone stays at chance; the battery's
    verdict is still read from every held-out kind, as before."""
    kinds = ("noise", "foreign", "amplify", "flip", "offset")

    def shift(kind, stream):
        return {} if kind in ("foreign", "amplify") else {0: 3.0}

    result = injection_awareness(_synthetic(shift, kinds=kinds), null_draws=30, trained_kinds=("noise",))
    visible = result["visible_held_out"]
    assert visible["kinds"] == ["flip", "offset"] and visible["verdict"] == ABOVE and visible["auroc"] > 0.9
    assert {"identification", "felt", "shuffled_control", "p"} <= set(visible)
    assert result["by_kind"]["foreign"]["verdict"] != ABOVE
    assert result["by_training"]["held_out"]["kinds"] == ["amplify", "flip", "foreign", "offset"]
    assert "visible_held_out" not in result["by_training"]
    lines = "\n".join(awareness_lines({"injection": result}))
    assert "kinds the workspace can see (flip, offset)" in lines and "foreign alone" in lines
    plain = injection_awareness(_synthetic(shift), null_draws=30, trained_kinds=("noise",))
    assert "visible_held_out" not in plain                                          # without them, as before


# ------------------------------------------------------------------ dropout-free passes
def test_a_share_of_media_steps_is_drawn_from_the_step_alone():
    cfg = dataclasses.replace(Config(), introspection_dropout_free=0.25)
    torch.manual_seed(0)
    before = torch.rand(1)
    torch.manual_seed(0)
    drawn = [dropout_free_step(cfg, step) for step in range(4000)]
    assert torch.equal(torch.rand(1), before)                                        # the global stream untouched
    assert sum(drawn) / len(drawn) == pytest.approx(0.25, abs=0.02)
    assert drawn == [dropout_free_step(cfg, step) for step in range(4000)]          # a resumed run draws the same
    assert not any(dropout_free_step(Config(), step) for step in range(100))         # 0: as before
    assert all(dropout_free_step(dataclasses.replace(cfg, introspection_dropout_free=1.0), s) for s in range(100))
    with pytest.raises(ValueError, match="between 0 and 1"):
        dataclasses.replace(Config(), introspection_dropout_free=1.5)


def test_every_dropout_is_off_inside_and_put_back_after():
    model = nn.Sequential(nn.Dropout(0.3), nn.MultiheadAttention(8, 2, dropout=0.2, batch_first=True),
                          nn.TransformerEncoderLayer(8, 2, 16, dropout=0.1, batch_first=True))
    before = [(m, getattr(m, "p", getattr(m, "dropout", None))) for m in model.modules()]
    with dropout_free(model):
        assert all(m.p == 0.0 for m in model.modules() if isinstance(m, nn.Dropout))
        assert all(m.dropout == 0.0 for m in model.modules() if isinstance(m, nn.MultiheadAttention))
        x = torch.randn(2, 3, 8)
        model[2].train()
        assert torch.equal(model[2](x), model[2](x))                                 # nothing random left
    assert [(m, getattr(m, "p", getattr(m, "dropout", None))) for m in model.modules()] == before


def _tiny(**changes) -> Config:
    return dataclasses.replace(
        Config(), model_dim=64, transformer_heads=4, memory_dim=96, transformer_layers=1,
        frame_encoder_layers=1, temporal_encoder_layers=1, auditory_layers=1, text_encoder_layers=1,
        language_production_layers=1, narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2, text_tokens=32,
        param_dtype="fp32", sequence_length=3, negative_queue_size=64, warmup_steps=2,
        lifetime_experience_hours=1.0, **changes)


def test_the_trainer_runs_its_drawn_media_steps_without_dropout_and_its_text_steps_with_it(video_file, text_dir):
    from torch.utils.data import DataLoader

    from brain.brain import Brain
    from brain.curriculum import Curriculum
    from brain.data import MediaWindowDataset, TextCorpusDataset
    from brain.training import LifespanTrainer

    cfg = _tiny(introspection_dropout_free=1.0, dropout=0.2)
    torch.manual_seed(0)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=10, curriculum=Curriculum(cfg))
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    seen = []
    for module in trainer.model.modules():
        if isinstance(module, nn.Dropout):
            module.register_forward_pre_hook(lambda m, _input: seen.append(m.p))
    trainer.step("media", next(iter(DataLoader(
        MediaWindowDataset(video_file, cfg, sequence_length=3), batch_size=2))))
    assert seen and set(seen) == {0.0}
    assert {m.p for m in trainer.model.modules() if isinstance(m, nn.Dropout)} == {0.2}   # put back
    seen.clear()
    trainer.step("text", next(iter(DataLoader(TextCorpusDataset(text_dir, cfg, sequence_length=2), batch_size=2))))
    assert seen and set(seen) == {0.2}


# ------------------------------------------------------------------ the pilots' script
def test_each_condition_trains_as_the_plan_says():
    def cfg(name):
        return scale.config_of(scale.build_parser().parse_args(
            ["train", "--seed", "0", "--out", "x", *scale.CONDITIONS[name]["flags"]]))

    a, b, c, d = (cfg(name) for name in "ABCD")
    defaults = Config()
    assert (a.introspection_kinds, a.introspection_rate, a.dropout) == \
        (defaults.introspection_kinds, defaults.introspection_rate, defaults.dropout)
    assert (a.introspection_strength_min, a.introspection_strength_max) == \
        (defaults.introspection_strength_min, defaults.introspection_strength_max)
    for x in (b, c, d):
        assert x.introspection_kinds == ("noise",) and x.introspection_rate == 0.3
        assert (x.introspection_strength_min, x.introspection_strength_max) == (1.0, 3.0)
    assert (b.dropout, b.introspection_dropout_free) == (0.1, 0.0)
    assert c == scale.config("large")                                   # the 40M study's setting
    assert (d.dropout, d.introspection_dropout_free) == (0.1, 0.25)
    for name in "BCD":                                                  # a life's --set gives the same
        life = scale.CONDITIONS[name]["life"].split()
        pairs = [life[i + 1] for i in range(0, len(life), 2)]
        from brain.config import apply_overrides

        lived = apply_overrides(Config(), pairs)
        piloted = cfg(name)
        assert lived.introspection_kinds == piloted.introspection_kinds
        assert lived.introspection_rate == piloted.introspection_rate
        assert (lived.introspection_strength_min, lived.introspection_strength_max) == \
            (piloted.introspection_strength_min, piloted.introspection_strength_max)
        # A life keeps dropout on its text and speech steps: C's dropout 0 is every media step's.
        assert lived.dropout == defaults.dropout
        assert lived.introspection_dropout_free == {"B": 0.0, "C": 1.0, "D": 0.25}[name]
    assert scale.BORN_WITH == "C"


def test_the_head_is_read_by_kind_and_by_pass(tmp_path):
    rng = random.Random(0)
    rows = []
    for step in range(1, 101):
        free = step % 4 == 0
        for _ in range(8):
            kind = rng.choice(["", "", "noise", "amplify"])
            p = (0.9 if kind == "noise" else 0.5 if kind == "amplify" else 0.1) if free else rng.random()
            rows.append([p, int(bool(kind)), step, kind, int(free)])
    path = tmp_path / "felt.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    felt = scale.in_training_auroc(path, 100)
    assert set(felt["by_kind"]) == {"noise", "amplify"} and set(felt["by_pass"]) == {"with dropout", "without dropout"}
    assert felt["by_pass"]["without dropout"]["auroc"] == pytest.approx(1.0)
    assert felt["by_pass"]["with dropout"]["auroc"] == pytest.approx(0.5, abs=0.15)
    assert felt["by_kind"]["noise"]["auroc"] > felt["by_kind"]["amplify"]["auroc"]
    path.write_text("".join(json.dumps(r[:3]) + "\n" for r in rows))              # the awareness study's rows
    assert "by_kind" not in scale.in_training_auroc(path, 100)


def _result(condition, seed, p, in_training, effect=0.0, moments=12):
    generator = random.Random(seed * 7 + ord(condition))
    scores = []
    for moment in range(moments):
        for kind in ALL_KINDS:
            for stream in ("vision", "hearing", "reading", "memory"):
                clean = generator.uniform(0.3, 0.7)
                shift = effect if kind in NEVER_TRAINED else 0.0
                scores.append({"moment": moment, "kind": kind, "stream": stream, "clean": clean,
                               "injected": clean + shift + generator.gauss(0, 0.05)})
    return {"study": "introspection-settings-2026a", "condition": condition, "seed": seed,
            "trained_kinds": ["noise"], "in_training": {"auroc": in_training},
            "trained": {"senses on": {"scores": scores,
                                      "visible_held_out": {"auroc": 0.7, "shuffled_control": 0.5, "p": p},
                                      "by_kind": {"foreign": {"auroc": 0.5, "p": 0.5, "trained": False},
                                                  "amplify": {"auroc": 0.6, "p": 0.1, "trained": False}}}}}


def test_the_decision_rule_is_the_plans():
    assert scale.holm({"B": 0.01, "C": 0.02, "D": 0.04}) == pytest.approx({"B": 0.03, "C": 0.04, "D": 0.04})
    # Only D passes in both seeds: D, whatever C's in-training AUROC.
    passing = [_result("B", s, 0.2, 0.9) for s in (0, 1)] + [_result("C", s, 0.3, 0.95) for s in (0, 1)] + \
        [_result("D", s, 0.005, 0.6) for s in (0, 1)]
    assert scale.decide(passing)["chosen"] == "D"
    # All pass in both: C is kept unless another learns the trained kind better by more than 0.05.
    close = [_result(c, s, 0.005, a) for c, a in (("B", 0.80), ("C", 0.77), ("D", 0.81)) for s in (0, 1)]
    decision = scale.decide(close)
    assert decision["candidates"] == ["B", "C", "D"] and decision["chosen"] == "C"
    assert decision["life"] == scale.CONDITIONS["C"]["life"]
    far = [_result(c, s, 0.005, a) for c, a in (("B", 0.90), ("C", 0.77), ("D", 0.81)) for s in (0, 1)]
    assert scale.decide(far)["chosen"] == "B"
    # None passes: the in-training AUROC alone, C kept within the margin.
    none = [_result(c, s, 0.4, a) for c, a in (("B", 0.70), ("C", 0.72), ("D", 0.74)) for s in (0, 1)]
    assert scale.decide(none)["most_seeds_passing"] == 0 and scale.decide(none)["chosen"] == "C"
    assert any("chosen: C" in line for line in scale.decision_lines(scale.decide(none)))


def test_the_plan_is_valid_and_names_this_scripts_study():
    plan = prereg.load_plan(PLAN)
    assert plan.study == "introspection-settings-2026a" and "introspection-settings@1" in plan.protocols
    assert scale.PROTOCOLS[plan.study] == "introspection-settings@1"
    assert {h.id for h in plan.hypotheses} == {f"H{c}{s}" for c in "BCD" for s in (0, 1)}
    assert all(h.measure.where == {"name": "visible-reader"} for h in plan.hypotheses)


@pytest.mark.parametrize("effect, supported", [(0.2, True), (0.0, False)])
def test_prereg_check_reads_the_never_trained_kinds_readers(tmp_path, effect, supported):
    root = tmp_path / "record"
    prereg.register(PLAN, root, who="A01", log=lambda *a: None)
    paths = []
    for condition in "BCD":
        for seed in (0, 1):
            path = tmp_path / f"{condition}-{seed}.json"
            path.write_text(json.dumps(_result(condition, seed, 0.01, 0.8, effect)))
            paths.append(path)
    assert scale.record(paths, root, pause=0.0005)["sessions"] == 6 * 12
    check = prereg.check_study(PLAN, root)
    results = {r.hypothesis.id: r for r in check.confirmatory}
    assert set(results) == {f"H{c}{s}" for c in "BCD" for s in (0, 1)}
    for result in results.values():
        assert result.n_a == result.n_b == 12
        assert (result.verdict == "supported") is supported


# ------------------------------------------------------------------ born with
def test_a_new_life_is_born_with_its_settings_and_a_living_one_keeps_its_own(tmp_path, capsys):
    from brain.cli import load_config
    from brain.config import write_config_sidecar

    born = ["introspection_kinds=noise", "introspection_rate=0.3", "introspection_dropout_free=1"]
    new = load_config(tmp_path / "new.pt", ["introspection_rate=0.2"], born_with=born)
    assert new.introspection_kinds == ("noise",) and new.introspection_dropout_free == 1.0
    assert new.introspection_rate == 0.2                                     # the owner's --set wins
    living = tmp_path / "life.pt"
    living.write_bytes(b"")
    write_config_sidecar(Config(), living)
    capsys.readouterr()
    kept = load_config(living, None, born_with=born)
    assert kept.introspection_kinds == Config().introspection_kinds          # born before: its own
    assert kept.introspection_dropout_free == 0.0
    said = capsys.readouterr().out
    assert "a new life would be born with" in said and "introspection_rate=0.3" in said
    changed = load_config(living, ["introspection_kinds=noise"], born_with=born)
    assert changed.introspection_kinds == ("noise",)                         # --set changes a living one
