"""The run of ``studies/awareness-at-scale/plan.toml`` does what the plan says.

``scripts/measure_awareness_at_scale.py`` trains a bigger brain for hours on a CPU, so it
has to survive being stopped: a run started again resumes from its checkpoint and does
not count the lost steps' readings. Its analysis rests on each trial's out-of-fold
reader scores (``injection_awareness(keep_scores=True)``), written as one research
session per moment so ``prereg check`` runs the registered hypotheses exactly: a planted
moment-level effect must come out supported, and none must not.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import measure_awareness_at_scale as scale  # noqa: E402
from test_awareness import _synthetic  # noqa: E402

from brain.eval.awareness import injection_awareness  # noqa: E402
from brain.research import prereg  # noqa: E402

PLAN = ROOT / "studies" / "awareness-at-scale" / "plan.toml"


def test_the_sizes_are_what_the_plan_says():
    cfg = scale.config("large")
    assert (cfg.model_dim, cfg.memory_dim, cfg.transformer_layers) == (384, 512, 6)
    assert cfg.dropout == 0.0 and cfg.gradient_checkpointing is False
    assert cfg.introspection_kinds == ("noise",) and cfg.introspection_rate == 0.3
    assert (cfg.introspection_strength_min, cfg.introspection_strength_max) == (1.0, 3.0)
    assert len(scale.MOMENTS) == 32 and len({tuple(m) for m in scale.MOMENTS}) == 32
    assert len(scale.UTTERANCES) == 40
    assert sorted({who for _, _, who in scale.TOLD}) == ["pc", "phone", "teacher"]
    assert prereg.load_plan(PLAN).study == scale.STUDY


def test_every_trial_is_scored_once_out_of_fold():
    trials = _synthetic(lambda kind, stream: {0: 4.0}, moments=8)
    plain = injection_awareness(trials, null_draws=19)
    kept = injection_awareness(trials, null_draws=19, keep_scores=True)
    assert "scores" not in plain
    assert {k: v for k, v in kept.items() if k != "scores"} == plain     # nothing else changes
    keys = [(s["moment"], s["kind"], s["stream"]) for s in kept["scores"]]
    assert len(keys) == len(set(keys)) == len(trials)
    assert all(s["injected"] > s["clean"] for s in kept["scores"])       # a planted shift reads


def test_a_stopped_run_resumes_from_its_checkpoint(tmp_path):
    torch.set_num_threads(1)
    data = scale.write_data(tmp_path / "data", film_seconds=7)
    cfg = scale.config("tiny", learning_rate=1e-3, warmup=2)
    trainer = scale.train(cfg, data, steps=4, seed=0, out=tmp_path, checkpoint_every=2, until=2,
                          log=lambda *a: None)
    assert trainer.steps == 2 and (tmp_path / "seed-0-untrained.pt").exists()
    untrained = torch.load(tmp_path / "seed-0-untrained.pt", weights_only=False)
    assert untrained["steps"] == 0
    # Readings from steps past the checkpoint belong to steps a crash would lose.
    with (tmp_path / "seed-0.felt.jsonl").open("a") as handle:
        handle.write(json.dumps([0.5, 1, 3]) + "\n")
    trainer = scale.train(cfg, data, steps=4, seed=0, out=tmp_path, checkpoint_every=2,
                          log=lambda *a: None)
    assert trainer.steps == 4
    state = json.loads((tmp_path / "seed-0.state.json").read_text())
    assert [r["at"] for r in state["resumes"]] == [2] and state["steps"] == 4
    rows = [json.loads(line) for line in (tmp_path / "seed-0.felt.jsonl").read_text().splitlines()]
    assert [r[2] for r in rows] == sorted(r[2] for r in rows) and {r[2] for r in rows} <= {1, 2, 3, 4}
    assert [0.5, 1, 3] not in rows


def _result(seed: int, effect: float, moments: int = 12) -> dict:
    generator = random.Random(seed)
    scores = []
    for moment in range(moments):
        for kind in ("noise", "amplify", "foreign"):
            for stream in ("vision", "hearing", "reading", "memory"):
                clean = generator.uniform(0.3, 0.7)
                scores.append({"moment": moment, "kind": kind, "stream": stream, "clean": clean,
                               "injected": clean + effect + generator.gauss(0, 0.05)})
    return {"seed": seed, "trained_kinds": ["noise"],
            "trained": {"senses on": {"scores": scores}}}


@pytest.mark.parametrize("effect, supported", [(0.2, True), (0.0, False)])
def test_prereg_check_runs_the_registered_moment_level_test(tmp_path, effect, supported):
    root = tmp_path / "record"
    prereg.register(PLAN, root, who="A01", log=lambda *a: None)
    paths = []
    for seed in (0, 1):
        path = tmp_path / f"seed-{seed}.json"
        path.write_text(json.dumps(_result(seed, effect)))
        paths.append(path)
    assert scale.record(paths, root, pause=0.0005)["sessions"] == 24
    check = prereg.check_study(PLAN, root)
    results = {r.hypothesis.id: r for r in check.confirmatory}
    assert set(results) == {"H1a", "H1b"}
    for result in results.values():
        assert result.n_a == result.n_b == 12                       # the moment is the unit
        assert (result.verdict == "supported") is supported
