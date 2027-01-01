"""Lesions (``brain/eval/lesions.py``, ``brain/eval/lesion_probes.py``, ``scripts/lesion_study.py``,
``docs/lesions.md``): every part of the brain's map can be silenced, the brain comes back exactly,
a silenced part gives nothing informative, the probes and the matrix's arithmetic say what they
should, the research battery runs only on a fork, and the committed picture is its JSON's.

The trained tiny brain's whole study runs under ``BRAIN_SLOW_TESTS=1`` (its brain is kept in
``HBP_LESION_CACHE`` when that is set)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from brain.brain import Brain  # noqa: E402
from brain.eval import lesion_probes as P  # noqa: E402
from brain.eval import lesions as L  # noqa: E402
from brain.memory import NarrativeCortex  # noqa: E402
from test_embodiment import tiny  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LIFE = "text,hearing,vision,scene"


def _brain(seed: int = 0):
    cfg = tiny(LIFE, dropout=0.0)
    torch.manual_seed(seed)
    return Brain(cfg).eval(), NarrativeCortex(cfg).eval(), cfg


@pytest.fixture(scope="module")
def made():
    brain, narrative, cfg = _brain()
    bench = P.Bench(brain, cfg, narrative, beings=4, ticks=16, items=8)
    assert bench.lived                                   # the day, lived once for the module
    return brain, narrative, cfg, bench


def _moment(bench, offset=0):
    """A batch of lived moments, each different."""
    return bench.inputs(bench.scenes(4, offset=offset))


def _think(brain, inputs):
    with torch.no_grad():
        out = brain.think(text_target=inputs["text"][:, :6], **inputs)
        out["motor"] = brain.motor_cortex(out)
    return out


def _state(module: nn.Module):
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


# ------------------------------------------------------------------ the parts
def test_the_parts_are_the_maps_regions_read_from_its_table(made):
    brain, narrative, _, _ = made
    import brain_map

    harness = L.Harness(brain, narrative)
    present = {n for n, m in brain.named_children() if m is not None} | {"narrative"}
    assert set(harness.keys()) == present, "every region the brain has, and nothing else"
    assert [k for k in harness.keys() if k in brain_map.CATALOGUE] == \
        [k for k in brain_map.CATALOGUE if k in present], "in the table's order"
    assert harness.parts["hippocampus"].how().startswith("recall off")
    assert "silenced" in harness.parts["connectome"].how()
    assert "dinov2" not in harness.parts, "grown senses: no frozen encoder to lesion"
    with pytest.raises(KeyError):
        harness.part("no_such_region")


def test_a_region_added_to_the_table_is_a_part_and_its_probe_stops_waiting(made, monkeypatch):
    """No change in the lesion code: a new region in the map's table (here a made-up
    dopamine nucleus the brain is given) is lesioned like any other, and the probe that was
    waiting for it is run."""
    import brain_map

    brain, narrative, cfg, bench = made
    monkeypatch.setitem(brain_map.CATALOGUE, "dopamine", {
        "title": "Dopamine", "area": "ventral tegmental area, substantia nigra", "band": "self",
        "does": "reward prediction error"})
    monkeypatch.setattr(brain, "dopamine", nn.Linear(4, 4), raising=False)
    harness = L.Harness(brain, narrative)
    assert harness.parts["dopamine"].catalogued and harness.parts["dopamine"].title == "Dopamine"
    table = {k: p.entry for k, p in harness.parts.items()}
    assert "dopamine" in P.homes_of(P.BY_NAME["learning"], table)       # beside the brain's own VTA
    with harness.recording():
        a = brain.dopamine(torch.randn(3, 4))
    with harness.lesioned("dopamine"):
        b = brain.dopamine(torch.randn(3, 4))
    assert torch.allclose(b, a.mean(0, keepdim=True).expand_as(b)), "its mean output, whatever it is given"


def test_probes_wait_for_the_parts_the_map_does_not_have_yet(made):
    brain, narrative, _, _ = made
    harness = L.Harness(brain, narrative)
    table = {k: p.entry for k, p in harness.parts.items()}
    waiting = {p.name for p in P.PROBES if not P.homes_of(p, table)}
    assert waiting == set()                       # the anatomy gave every probe its part
    homes = {p.name: P.homes_of(p, table) for p in P.PROBES}
    assert homes["see"] == ["visual_cortex"] and homes["read"] == ["language_cortex"]
    assert homes["speak"] == ["language_production"] and homes["feel"] == ["insula"]
    assert homes["monitor"] == ["anterior_cingulate"] and homes["agency"] == ["parietal"]
    assert set(homes["continuity"]) == {"narrative", "default_mode", "self_cortex"}
    assert set(homes["empathy"]) == {"social", "temporoparietal"}
    assert homes["selfother"] == ["temporoparietal"] and set(homes["selfref"]) == {"self_cortex", "default_mode"}
    assert homes["learning"] == ["vta"] and homes["surprise"] == ["locus_coeruleus"]
    assert homes["learning_stability"] == ["vta"]                  # added after round four (post hoc)
    assert homes["gain"] == ["basal_forebrain"]
    # A part that names another's work in passing ("the cerebellum's prediction", "the basal
    # ganglia's loop") is not given that part's job.
    assert homes["predict"] == ["cerebellum"] and homes["choose"] == ["basal_ganglia"]


# ------------------------------------------------------------------ restored exactly
def test_every_lesion_restores_the_brain_bit_for_bit(made):
    brain, narrative, _, bench = made
    harness = L.Harness(brain, narrative, subparts=("anterior_cingulate.metacognition",))
    inputs = _moment(bench)
    before, before_narrative = _state(brain), _state(narrative)
    classes = {id(m): type(m) for m in brain.modules()}
    attributes = {id(m): set(m.__dict__) for m in brain.modules()}
    reference = _think(brain, inputs)
    monitor = dict(vars(brain.self_system.monitor))
    with harness.recording():
        _think(brain, inputs)
    for key in harness.keys() + ["insula+thalamus"]:
        with harness.lesioned(key):
            out = _think(brain, inputs)
            assert all(torch.isfinite(v).all() for v in out.values() if torch.is_tensor(v) and v.is_floating_point()), key
        after = _state(brain)
        assert after.keys() == before.keys() and all(torch.equal(before[k], after[k]) for k in before), key
        assert all(torch.equal(v, _state(narrative)[k]) for k, v in before_narrative.items()), key
        assert {id(m): type(m) for m in brain.modules()} == classes, key
        assert {id(m): set(m.__dict__) for m in brain.modules()} == attributes, key
        assert all(not m._forward_hooks and not m._forward_pre_hooks for m in brain.modules()), key
        assert dict(vars(brain.self_system.monitor)) == monitor, key
    again = _think(brain, inputs)
    for name in ("workspace", "memory", "action_logits", "language_logits", "predicted_next", "confidence"):
        assert torch.equal(again[name], reference[name]), name
    assert torch.equal(again["motor"]["target_logits"], reference["motor"]["target_logits"])


def test_preserved_undoes_what_happens_inside_it(made):
    brain, narrative, _, bench = made
    before = _state(brain)
    with L.preserved(brain, narrative):
        with torch.no_grad():
            next(brain.basal_ganglia.parameters()).add_(1.0)
        brain.cerebellum.extra = "left behind"
        brain.train()
        brain.self_system.monitor.ticks = 10 ** 6
    assert all(torch.equal(before[k], v) for k, v in _state(brain).items())
    assert not hasattr(brain.cerebellum, "extra") and not brain.training
    assert brain.self_system.monitor.__dict__.get("ticks") != 10 ** 6


# ------------------------------------------------------------------ silenced
#: For each region of the tiny brain, an output of a moment that is its own (directly or
#: through the one way into it that makes it).
OWN_OUTPUT = {
    "visual_cortex": "slots_last", "auditory_cortex": "audio_frames", "language_cortex": "text_tokens",
    "scene_cortex": "scene_tokens", "social": None, "prefrontal_cortex": "workspace",
    # The self's regions (docs/brain-anatomy.md); reading how someone feels is the TPJ's.
    "insula": "self_tokens", "amygdala": "fast_salience", "anterior_cingulate": "control_state",
    "parietal": None, "temporoparietal": "other_valence", "self_cortex": "self_cortex",
    "default_mode": "self_prediction", "vta": "dopamine", "locus_coeruleus": "noradrenaline",
    "basal_forebrain": "acetylcholine",
    "cerebellum": "predicted_next", "hypothalamus": "drive_delta",
    "association": None, "inquiry": "question_worth", "basal_ganglia": "action_logits",
    "language_production": "language_logits", "brainstem": None, "thalamus": None, "motor_cortex": None,
    "hippocampus": None, "narrative": None, "connectome": None,
}


def _rows_differ(x):
    x = x.float().reshape(x.shape[0], -1)
    return bool((x - x[:1]).abs().max() > 1e-6)


def test_each_lesion_silences_its_region(made):
    """Its own output is the same for every moment (and was not intact); the brainstem, the
    thalamus, the motor cortex, the hippocampus's recall and the narrative are checked on what
    they give directly."""
    brain, narrative, cfg, bench = made
    harness = L.Harness(brain, narrative)
    inputs = _moment(bench, offset=1)
    inputs["audio"] = P.voices(cfg, 4, 0)
    inputs["interoception"] = torch.rand_like(inputs["interoception"])
    with harness.recording():
        intact = _think(brain, inputs)
        brain.brainstem(inputs["telemetry"] + torch.rand_like(inputs["telemetry"]), inputs["drives"],
                        inputs["age_fraction"])
        brain.thalamus(torch.rand(4, cfg.sensor_dim))
        narrative(torch.randn(4, 1, cfg.model_dim))
    for key, name in OWN_OUTPUT.items():
        if name is None:
            continue
        assert _rows_differ(intact[name]), f"{key}: its {name} differs between moments intact"
        with harness.lesioned(key):
            out = _think(brain, inputs)
        assert not _rows_differ(out[name]), f"{key}: its {name} still differs between moments"
    with harness.lesioned("brainstem"):
        a = brain.brainstem(torch.rand(4, cfg.telemetry_dim), torch.rand(4, cfg.drive_dim), torch.rand(4, 1))
    assert not _rows_differ(a)
    with harness.lesioned("thalamus"):
        assert not _rows_differ(brain.thalamus(torch.rand(4, cfg.sensor_dim)))
    with harness.lesioned("motor_cortex"):
        assert not _rows_differ(_think(brain, inputs)["motor"]["target_logits"])
    assert _rows_differ(intact["motor"]["target_logits"])
    with harness.lesioned("association"):
        grounded = brain.association.ground_words_to_objects(intact["object_slots"] + torch.randn_like(
            intact["object_slots"]), intact["text_tokens"], intact["text_padding"])
    assert not _rows_differ(grounded["binding_strength"])
    with harness.lesioned("narrative"):
        assert not _rows_differ(narrative(torch.randn(4, 1, cfg.model_dim))["state"])
    store = torch.randn(10, cfg.model_dim)
    query = torch.randn(4, cfg.model_dim)
    assert brain.hippocampus.recall(query, store, 2).abs().sum() > 0
    with harness.lesioned("hippocampus"):
        assert brain.hippocampus.recall(query, store, 2).abs().sum() == 0, "it recalls as from an empty store"
        memory = brain.hippocampus(torch.randn(4, cfg.model_dim), torch.zeros(4, cfg.memory_dim))
        assert _rows_differ(memory), "its working memory stays"


def test_a_lesioned_sub_part_and_two_parts_together(made):
    brain, narrative, _, bench = made
    harness = L.Harness(brain, narrative, subparts=("anterior_cingulate.metacognition",))
    inputs = _moment(bench, offset=2)
    inputs["interoception"] = torch.rand_like(inputs["interoception"])
    with harness.recording():
        intact = _think(brain, inputs)
    with harness.lesioned("anterior_cingulate.metacognition"):
        out = _think(brain, inputs)
    assert not _rows_differ(out["confidence"]) and _rows_differ(intact["confidence"])
    assert torch.equal(out["self_tokens"], intact["self_tokens"]), "the rest of the self is intact"
    with harness.lesioned("insula+thalamus"):
        both = _think(brain, inputs)
    assert not _rows_differ(both["self_tokens"])


def test_silencing_the_connectome_is_its_pathways_carrying_nothing(made):
    brain, narrative, cfg, bench = made
    from brain.regions.connectome import unkey

    graph = brain.connectome
    name = next(n for n in graph.candidates if unkey(n)[1] in ("thalamus", "self"))
    graph.pathways[name] = graph._new(name)
    try:
        with torch.no_grad():
            graph.pathways[name].up.weight.normal_(0, 1.0)
        harness = L.Harness(brain, narrative)
        inputs = _moment(bench)
        first = _think(brain, inputs)
        previous = first["sources"]
        with torch.no_grad():
            carried = brain.think(**inputs, previous=previous)["workspace"]
            with harness.lesioned("connectome"):
                silenced = brain.think(**inputs, previous=previous)["workspace"]
            with graph.silenced([name]):
                unformed = brain.think(**inputs, previous=previous)["workspace"]
        assert not torch.equal(carried, silenced) and torch.equal(silenced, unformed)
    finally:
        del graph.pathways[name]


def test_a_frozen_encoder_lesion_gives_its_features_mean():
    import brain_map

    with brain_map.preset_config("tiny") as (cfg, _):
        brain, narrative = brain_map.build(cfg, "cpu")
        harness = L.Harness(brain, narrative)
        assert {"dinov2", "whisper"} <= set(harness.parts)
        processes = brain_map._Processes(cfg, "cpu", real_encoders=True)
        generator = torch.Generator().manual_seed(0)

        def moment(seed):
            torch.manual_seed(seed)
            inputs = brain_map.moment_inputs(cfg, "cpu", 3, generator)
            inputs.pop("remembered")
            inputs["features"] = {"vision": processes.dinov2(inputs["video"]),
                                  "hearing": processes.whisper(inputs["audio"])}
            return inputs
        with torch.no_grad(), harness.recording():
            intact = brain.think(**moment(1))
        with torch.no_grad(), harness.lesioned("dinov2"):
            out = brain.think(**moment(2))
        assert _rows_differ(intact["slots_last"]) and not _rows_differ(out["slots_last"])
        assert _rows_differ(out["audio_frames"]), "hearing's encoder is another part"


# ------------------------------------------------------------------ the numbers
def test_identification_scores_a_perfect_match_one_and_silence_chance():
    x = torch.randn(6, 5)
    assert P.identification(x, x + 0.01 * torch.randn(6, 5)).mean() == 1.0
    constant = torch.ones(6, 5)
    assert P.identification(constant, x).mean() == pytest.approx(1 / 6)
    labels = [0, 1] * 5
    points = torch.tensor([[1.0, 0.0] if c == 0 else [0.0, 1.0] for c in labels]) + 0.01 * torch.randn(10, 2)
    assert P.centroid_loo(points, labels).mean() == 1.0
    assert P.centroid_loo(torch.ones(10, 2), labels).mean() == 0.5
    assert list(P.ordered([2, 1, 1], [1, 2, 1])) == [1.0, 0.0, 0.5]


def test_the_statistics_of_a_cell():
    assert L.statistic([3, 2, 1], [3, 2, 1], "concordance") == 1.0
    assert L.statistic([1, 1, 1], [3, 2, 1], "concordance") == 0.5
    rng = np.random.default_rng(0)
    intact = {"values": list(rng.uniform(0.8, 1.0, 40)), "statistic": "mean"}
    lost = {"values": list(rng.uniform(0.0, 0.2, 40)), "statistic": "mean"}
    same = {"values": list(np.asarray(intact["values"]) + rng.normal(0, 0.01, 40)), "statistic": "mean"}
    big = L.paired(intact, lost, draws=200, permutations=200)
    assert big["p"] < 0.01 and big["low"] < big["drop"] < big["high"] and big["drop"] > 0.6
    assert L.paired(intact, same, draws=200, permutations=200)["p"] > 0.05
    scored = {"values": list(rng.uniform(0, 1, 30)), "statistic": "concordance"}
    scored["labels"] = list(np.asarray(scored["values"]) + rng.normal(0, 0.05, 30))
    flat = {"values": [0.5] * 30, "labels": scored["labels"], "statistic": "concordance"}
    assert L.paired(scored, flat, draws=100, permutations=100)["p"] < 0.05
    assert L.benjamini_hochberg([0.01, 0.04, 0.03, 0.5]) == pytest.approx([0.04, 0.04 * 4 / 3, 0.04 * 4 / 3, 0.5])


def _cell(deficit, q=0.001):
    return {"deficit": deficit, "q": q, "drop": deficit, "p": q}


def test_the_findings_read_off_a_matrix():
    probes = {name: {"homes": [home], "above_chance": True, "intact": 1.0, "chance": 0.0}
              for name, home in (("see", "eye"), ("hear", "ear"), ("feel", "self"), ("read", "reading"))}
    probes["flat"] = {"homes": ["nobody"], "above_chance": False, "intact": 0.1, "chance": 0.1}
    matrix = {
        "eye": {"see": _cell(0.9), "hear": _cell(0.0, 0.9), "feel": _cell(0.0, 0.9), "read": _cell(0.0, 0.9)},
        "ear": {"see": _cell(0.02, 0.8), "hear": _cell(0.8), "feel": _cell(0.0, 0.9), "read": _cell(0.0, 0.9)},
        "self": {"see": _cell(0.0, 0.9), "hear": _cell(0.0, 0.9), "feel": _cell(0.0, 0.9), "read": _cell(0.0, 0.9)},
        "relay": {"see": _cell(0.0, 0.9), "hear": _cell(0.0, 0.9), "feel": _cell(0.0, 0.9), "read": _cell(0.7)},
        "hub": {n: _cell(1.0) for n in ("see", "hear", "feel", "read")},
        "self+relay": {"see": _cell(0.0, 0.9), "hear": _cell(0.0, 0.9), "feel": _cell(0.9), "read": _cell(0.7)},
    }
    found = L.analyse({"probes": probes, "matrix": matrix})
    parts = found["parts"]
    assert parts["eye"]["verdict"] == "own job" and parts["eye"]["own"] == ["see"]
    assert parts["relay"]["verdict"] == "a job the table puts elsewhere" and parts["relay"]["elsewhere"] == ["read"]
    assert parts["self"]["verdict"] == "no deficit" and parts["hub"]["verdict"] == "global deficit"
    assert found["at_chance"] == ["flat"] and "flat" not in found["measurable"]
    assert {"parts": ["eye", "ear"], "jobs": ["see", "hear"]} in found["double_dissociations"]
    assert all("hub" not in d["parts"] for d in found["double_dissociations"])
    assert found["smeared"]["read"] == ["relay", "hub"]
    assert found["redundant"] == [{"parts": ["self", "relay"], "jobs": ["feel"]}]


# ------------------------------------------------------------------ the probes and the matrix
def test_every_probe_runs_and_the_matrix_is_assembled(made):
    """On an untrained brain (whose jobs are not learnt: this is the plumbing): every probe
    gives a value per item and a chance, the same items intact and lesioned; the matrix has a
    cell per part and runnable probe, and its findings."""
    brain, narrative, cfg, bench = made
    for probe in P.PROBES:
        if probe.costly:
            continue
        score = bench.score(probe)
        assert "missing" not in score, (probe.name, score)
        assert score["values"] and score["chance"] is not None, probe.name
        assert all(np.isfinite(score["values"])), probe.name
    harness = L.Harness(brain, narrative)
    result = L.run_matrix(harness, bench, probes=P.chosen(["see", "read", "feel", "act", "agency", "selfref"]),
                          parts=["visual_cortex", "language_cortex", "cerebellum", "insula+thalamus"],
                          draws=50, permutations=50)
    assert set(result["matrix"]) == {"visual_cortex", "language_cortex", "cerebellum", "insula+thalamus"}
    assert set(result["probes"]) == {"see", "read", "feel", "act", "agency", "selfref"}
    assert not result["waiting"]                  # the self cortex and default mode are its parts
    for key, row in result["matrix"].items():
        assert set(row) == set(result["probes"]), key
        for name, cell in row.items():
            assert cell["n"] == result["probes"][name]["n"] and 0 <= cell["q"] <= 1
    see = result["matrix"]["visual_cortex"]["see"]
    assert see["lesioned"] == pytest.approx(result["probes"]["see"]["chance"]), "seeing nothing: chance"
    assert result["matrix"]["language_cortex"]["read"]["lesioned"] == pytest.approx(result["probes"]["read"]["chance"])
    assert not result["unrecorded"], result["unrecorded"]
    assert any("Deficit" in line for line in L.lines(result))
    json.dumps(L.jsonable(result))


def test_the_learning_probe_trains_a_copy_and_leaves_the_brain_as_it_was(made):
    brain, narrative, cfg, _ = made
    bench = P.Bench(brain, cfg, narrative, beings=2, ticks=6, learning_steps=1)
    before = _state(brain)
    score = bench.score(P.BY_NAME["learning"])
    # Its items are the moments a body went for something (round six: in round five's stretch no
    # body did, and the value of nothing is a constant zero).
    stretch = bench._stretch["world"]
    assert stretch["target"].shape == (P.STRETCH_KITCHENS, P.STRETCH_TICKS)
    going = int((stretch["target"] > 0).sum())
    assert 0 < going == len(score["values"]) and score["chance"] == 0.0
    assert all(torch.equal(before[k], v) for k, v in _state(brain).items())


def test_the_learning_stability_probe_scores_shares_and_leaves_the_brain_as_it_was(made):
    brain, narrative, cfg, _ = made
    bench = P.Bench(brain, cfg, narrative, beings=2, ticks=6, stability_steps=2)
    before = _state(brain)
    score = bench.score(P.BY_NAME["learning_stability"])
    held = bench._stretch
    assert len(score["values"]) == int((held["world"]["target"] > 0).sum()) > 0 and score["chance"] == 0.5
    assert all(0.0 <= v <= 1.0 for v in score["values"])            # the first half's share of the movement
    assert all(torch.equal(before[k], v) for k, v in _state(brain).items())
    # Lived once and kept: every lesion learns from the same moments.
    bench.condition = "a lesion"
    again = bench.score(P.BY_NAME["learning_stability"])
    assert bench._stretch is held and len(again["values"]) == len(score["values"])


# ------------------------------------------------------------------ surprise and predict, made to decide
def _fake_day(kinds):
    """A day of stand-in scenes, ``[being][tick]``, each moment of the kind given: (words heard, the
    person in view, its own voice among the words, its body moving)."""
    from types import SimpleNamespace

    from brain.embodiment.senses import PROPRIOCEPTION

    day = []
    for being in kinds:
        row = []
        for words, person, own, moving in being:
            body = [0.0] * len(PROPRIOCEPTION)
            body[PROPRIOCEPTION.index("speed")] = 0.5 if moving else 0.0
            observation = SimpleNamespace(heard=[SimpleNamespace(text="hello", own=own)] if words else [],
                                          seen=[SimpleNamespace(kind="person" if person else "cup")])
            text = ("me: hello" if own else "Ada: hello") if words else ""
            row.append(SimpleNamespace(moment=SimpleNamespace(heard_text=text, observation=observation, body=body)))
        day.append(row)
    return day


def test_surprise_pairs_share_words_heard_and_the_person_in_view():
    """The eighth round (docs/lesions.md): the other room's moment put in place of the one that came
    shares with it whether words are heard and whether the person is in view; of those it is the
    nearest tick, then the fewest differences in whose words and moving, then the earlier tick.
    Round five's pairs (the being three along, five ticks later) heard words on one side only."""
    silent, words, both, moving = ((False, False, False, False), (True, False, False, False),
                                   (True, True, False, False), (True, True, False, True))
    kinds = [[silent] * 8 for _ in range(4)]
    kinds[0][5] = both            # the moment that came: words, and the person in view
    kinds[1][5] = words           # the same tick, words but nobody in view: not a match
    kinds[2][7] = both            # two ticks away, as it is
    kinds[2][4] = moving          # one tick away, moving
    kinds[3][6] = moving          # one tick away, moving, later
    kinds[3][1] = both            # before the first tick a counterfactual is taken from
    found, unmatched = P.matched_pairs(_fake_day(kinds), (5,))
    pairs = {being: (other, when) for being, _, other, when in found}
    assert pairs[0] == (2, 4)
    assert unmatched == 1 and 1 not in pairs          # nothing else in its day hears words with nobody in view
    for being, tick, other, when in found:
        assert other != being and when >= P.FIRST_COUNTERFACTUAL
        assert all(kinds[being][tick][i] == kinds[other][when][i] for i in (0, 1))
    kinds[1][6] = both            # one tick away, as it is: fewer differences before the earlier tick
    found, _ = P.matched_pairs(_fake_day(kinds), (5,))
    assert {b: (o, w) for b, _, o, w in found}[0] == (1, 6)


def test_the_bench_s_days_and_surprise_s_pairs(made):
    """The first day is the bench's own, the others lived apart from their own seeds; every pair is of
    two beings of one day, matched on words heard and the person in view. The study's bench (eight
    beings, 24 ticks, eight days) asks about 320 moments, 640 items with the moment after each."""
    brain, narrative, cfg, bench = made
    assert bench.day(0) is bench.lived and bench.days == P.DAYS == 8
    assert bench.surprise_ticks == (5, 9, 13)
    first, second = bench.day(0), bench.day(1)
    assert len(second) == bench.count and len(second[0]) == bench.ticks
    assert second[0][0].moment.observation.seen != first[0][0].moment.observation.seen or \
        not torch.equal(second[0][0].video, first[0][0].video)
    for number in range(bench.days):
        found, unmatched = bench.pairs(number)
        assert len(found) + unmatched == bench.count * len(bench.surprise_ticks)
        day = bench.day(number)
        for being, tick, other, when in found:
            assert other != being and tick in bench.surprise_ticks and when >= P.FIRST_COUNTERFACTUAL
            came, instead = P.moment_kind(day[being][tick]), P.moment_kind(day[other][when])
            assert all(came[k] == instead[k] for k in P.MATCHED)
    study = P.Bench(brain, cfg, narrative)
    assert (study.count, study.ticks, study.days, study.surprise_ticks) == (8, 24, 8, (5, 9, 13, 17, 21))
    asked = sum(len(study.pairs(n)[0]) + study.pairs(n)[1] for n in range(study.days))
    assert asked == 320


def test_predict_and_surprise_count_their_items_and_keep_their_old_readings(made):
    """``predict`` scores every moment after the first of every being of every day, against one mean;
    its old reading the bench's own day with its own. ``surprise`` scores each pair twice (arousal,
    and noradrenaline after); its old reading the old pairs. The moment that came is the replay's own
    moment: thought again, it is the same."""
    brain, narrative, cfg, _ = made
    bench = P.Bench(brain, cfg, narrative, beings=4, ticks=8, days=3)
    predict = bench.score(P.BY_NAME["predict"])
    assert len(predict["values"]) == 3 * 4 * 7 and len(predict["readings"]["v1"]["values"]) == 4 * 7
    with torch.no_grad():
        record = bench.replay()
        predicted, actual = P._next_moments(record)
        mean = actual.mean(0, keepdim=True)
        base = ((actual - mean) ** 2).sum(-1)
        old = (base - ((actual - predicted) ** 2).sum(-1)) / base.mean()
    assert np.allclose(predict["readings"]["v1"]["values"], old.numpy(), atol=1e-6)
    surprise = bench.score(P.BY_NAME["surprise"])
    pairs = sum(len(bench.pairs(n)[0]) for n in range(bench.days))
    assert bench.surprise_ticks == (5,) and pairs > 0
    assert len(surprise["values"]) == 2 * pairs and surprise["chance"] == 0.5
    assert len(surprise["readings"]["v1"]["values"]) == 2 * 2 * 4         # two moments, both halves
    assert set(np.unique(surprise["values"])) <= {0.0, 0.5, 1.0}
    tick = bench.surprise_ticks[0]
    with torch.no_grad():
        again = bench.think(dict(bench.inputs([bench.lived[b][tick] for b in range(bench.count)]),
                                 interoception=record["felt"][tick]),
                            memory=record["memory"][tick], episodic_store=record["store_in"][tick],
                            narrative_state=record["state_in"][tick], previous_prediction=record["prediction_in"][tick],
                            previous=record["previous_in"][tick])
    assert torch.allclose(again["arousal"].float().reshape(-1), record["arousal"][tick], atol=1e-6)
    assert torch.allclose(again["memory"].float(), record["memory"][tick + 1].float(), atol=1e-6)


def test_both_sides_of_a_surprise_pair_are_thought_from_the_same_state(made, monkeypatch):
    """A moment thought moves the self-loop's running scales (``InteroceptiveMonitor``), against which
    its felt surprise, and so its noradrenaline after, is read. A counterfactual that is the moment
    that came itself must tie on every item: both sides thought from the same state, the moment that
    came not taken from the replay (thought earlier, the scales elsewhere). Each day is replayed
    from the state the probe began with, as the bench's own is."""
    brain, narrative, cfg, _ = made
    monitor = brain.self_system.monitor
    saved = (monitor.steps, dict(monitor._mean), dict(monitor._second))
    try:
        # A self-loop past its warm-up, as a trained brain's is: its felt surprise moves with its scales.
        monitor.steps = 10_000
        monitor._mean["surprise"], monitor._second["surprise"] = 0.5, 0.5
        bench = P.Bench(brain, cfg, narrative, beings=4, ticks=8, days=2)
        monkeypatch.setattr(bench, "pairs", lambda number: (
            [(b, t, b, t) for t in bench.surprise_ticks for b in range(bench.count)], 0))
        score = bench.score(P.BY_NAME["surprise"])
        assert len(score["values"]) == 2 * 2 * 4 and set(score["values"]) == {0.5}
        # The days are replayed alike: a second day lived as the first predicts as the first.
        again = P.Bench(brain, cfg, narrative, beings=4, ticks=8, days=2)
        monkeypatch.setattr(again, "day", lambda number: again.lived)
        with torch.no_grad():
            days = again.days_out()["predict"]
        assert torch.equal(days[0][0], days[1][0]) and torch.equal(days[0][1], days[1][1])
    finally:
        monitor.steps, monitor._mean, monitor._second = saved[0], saved[1], saved[2]


def test_the_matrix_gives_a_changed_probe_s_old_reading_beside_the_new(made):
    """A probe changed after its results were seen keeps its old reading: the matrix gives it its own
    interval, cells (q from the matrix's Benjamini-Hochberg with its p in place of the new) and
    findings, beside the new."""
    brain, narrative, cfg, _ = made
    bench = P.Bench(brain, cfg, narrative, beings=4, ticks=8, days=2)
    harness = L.Harness(brain, narrative)
    result = L.run_matrix(harness, bench, probes=P.chosen(["predict", "surprise", "agency"]),
                          parts=["cerebellum", "locus_coeruleus"], draws=50, permutations=50)
    reading = result["readings"]["v1"]
    assert reading["changed"] == ["predict", "surprise"]
    assert reading["probes"]["predict"]["n"] == 4 * 7 and result["probes"]["predict"]["n"] == 2 * 4 * 7
    for key in ("cerebellum", "locus_coeruleus"):
        assert set(reading["matrix"][key]) == {"predict", "surprise"}
        for cell in reading["matrix"][key].values():
            assert 0.0 <= cell["q"] <= 1.0 and cell["n"] in (reading["probes"]["predict"]["n"],
                                                              reading["probes"]["surprise"]["n"])
    assert set(reading["findings"]["parts"]) == {"cerebellum", "locus_coeruleus"}
    text = "\n".join(L.lines(result))
    assert "Reading v1 of predict, surprise" in text
    json.dumps(L.jsonable(result))


def test_the_study_trains_and_measures_a_given_seed(tmp_path, monkeypatch):
    """``--seed N``: a cache's brain is measured when it was trained from N (or when no seed is asked),
    trained from N otherwise; ``--summarize`` gives several seeds' matrices side by side."""
    import lesion_study

    trained = []
    held = {"seed": 1}
    monkeypatch.setattr(lesion_study, "load", lambda cache: (None, None, None, None,
                                                             {"rounds": 900, "seed": held["seed"]}))
    monkeypatch.setattr(lesion_study, "train", lambda cache, rounds, seed=0, log=print: trained.append(seed))
    lesion_study.trained_brain(tmp_path, 900, log=lambda line: None)
    lesion_study.trained_brain(tmp_path, 900, log=lambda line: None, seed=1)
    assert trained == []
    lesion_study.trained_brain(tmp_path, 900, log=lambda line: None, seed=2)
    assert trained == [2]
    one = {"brain": {"seed": 0},
           "probes": {"surprise": {"intact": 0.7, "above_chance": True}, "see": {"intact": 0.1, "above_chance": False}},
           "findings": {"parts": {"locus_coeruleus": {"own": ["surprise"], "elsewhere": []},
                                  "visual_cortex": {"own": [], "elsewhere": []}}},
           "readings": {"v1": {"probes": {"surprise": {"intact": 0.5, "above_chance": False}},
                               "findings": {"parts": {"locus_coeruleus": {"own": [], "elsewhere": []}}}}}}
    two = json.loads(json.dumps(one))
    two["brain"]["seed"] = 1
    two["findings"]["parts"]["locus_coeruleus"]["own"] = []
    lines = lesion_study.seeds([one, two])
    assert any("surprise (v1)" in line for line in lines)
    assert any("locus_coeruleus" in line and "surprise" in line and "1 of 2" in line for line in lines)
    for folder, result in (("s0", one), ("s1", two)):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "lesions.json").write_text(json.dumps(result))
    assert lesion_study.main(["--summarize", str(tmp_path / "s0"), str(tmp_path / "s1")]) == 0


# ------------------------------------------------------------------ for researchers
def test_the_battery_runs_only_on_a_fork_and_records_the_study(made):
    from brain.agency.mind import Mind
    from brain.interface import InteractionSession
    from brain.research import batteries
    from brain.research.protocol import SMOKE_ARGS

    brain, _, cfg, _ = made
    assert "lesions" in batteries.BATTERIES and "lesions" not in batteries.STANDARD
    mind = Mind(InteractionSession(brain, cfg, torch.device("cpu")))
    args = dict(SMOKE_ARGS["lesions"], beings=2, ticks=8)
    with pytest.raises(RuntimeError, match="only on a fork"):
        batteries.measure("lesions", batteries.Context(mind=mind, seed=0), args)
    row = batteries.measure("lesions", batteries.Context(mind=mind, seed=0, forked=True),
                            dict(args, parts=args["parts"] + ["no_such_region"],
                                 together=["insula+thalamus", "visual_cortex+no_such_part"]))
    assert row["version"].startswith("1+") and set(row["result"]["matrix"]) == {
        "language_cortex", "insula", "insula+thalamus"}
    assert row["result"]["absent"] == ["no_such_region", "visual_cortex+no_such_part"]
    assert set(row["summary"]["parts"]) == set(row["result"]["matrix"])
    json.dumps(row)


def test_the_study_script_and_its_measures_are_out_of_its_reach():
    from brain.guard.selfchange import is_protected

    for path in ("scripts/lesion_study.py", "brain/eval/lesions.py", "brain/eval/lesion_probes.py",
                 "protocols/lesions.toml"):
        assert is_protected(path), path


# ------------------------------------------------------------------ the picture
@pytest.mark.parametrize("theme", ["light", "dark"])
def test_the_committed_heatmap_is_what_its_json_draws(theme):
    import lesion_study

    data = json.loads((ROOT / "docs" / "img" / "lesions.json").read_text())
    committed = (ROOT / "docs" / "img" / f"lesions-{theme}.svg").read_text(encoding="utf-8")
    assert lesion_study.draw(data, theme) == committed, \
        f"docs/img/lesions-{theme}.svg is stale: python scripts/lesion_study.py --draw-only"


def test_the_committed_study_is_the_code_s_own():
    """The JSON's probes and parts are the ones the code has now, and every number it draws is in it."""
    data = json.loads((ROOT / "docs" / "img" / "lesions.json").read_text())
    names = {p.name for p in P.PROBES}
    assert set(data["probes"]) | set(data["waiting"]) == names
    assert set(data["matrix"]) == set(data["parts"])
    assert data["brain"]["settings"]["modalities"] == LIFE


# ------------------------------------------------------------------ the trained brain
@pytest.mark.skipif(not os.environ.get("BRAIN_SLOW_TESTS"),
                    reason="trains a tiny brain (about 10 min) and runs the whole matrix (about 1.5 h on one "
                           "thread); set BRAIN_SLOW_TESTS=1, and HBP_LESION_CACHE to reuse a study's brain")
def test_the_trained_tiny_brains_parts_have_jobs(tmp_path):
    import lesion_study

    cache = Path(os.environ.get("HBP_LESION_CACHE") or tmp_path / "cache")
    result = lesion_study.study(cache, quick=True, measures=False, log=lambda line: None)
    probes, findings = result["probes"], result["findings"]
    for name in ("choose", "act", "agency", "salience", "heading"):
        assert probes[name]["above_chance"], (name, probes[name])
    parts = findings["parts"]
    for key, job in (("basal_ganglia", "choose"), ("motor_cortex", "act"), ("parietal", "agency"),
                     ("amygdala", "salience"), ("entorhinal", "heading")):
        assert parts[key]["verdict"] == "own job" and job in parts[key]["own"], (key, parts[key])
    # The cerebellum predicts and the parietal cortex compares: felt agency is lost with either.
    assert "agency" in parts["cerebellum"]["elsewhere"]
    # At 300 rounds the self's cortical regions have no job a probe sees (docs/lesions.md, the
    # eleventh round).
    for key in ("anterior_cingulate", "temporoparietal", "self_cortex", "default_mode"):
        assert parts[key]["verdict"] == "no deficit", (key, parts[key])
    assert {"parts": ["basal_ganglia", "motor_cortex"], "jobs": ["choose", "act"]} in findings["double_dissociations"]
    assert {"parts": ["entorhinal", "basal_ganglia"], "jobs": ["heading", "choose"]} in findings["double_dissociations"]

def test_prediction_is_graded_against_what_its_world_model_is_trained_to_predict(made):
    """The cerebellum learns the next moment as the EMA copy perceives it, scene and all, without
    memory or self tokens (``continuity.perceived_target``); the probe grades it against that, as
    the life grades its surprise, not against the online workspace. The moments carry the
    telemetry, drives and age the bench is given."""
    from brain.interface.continuity import perceived_target

    brain, narrative, cfg, _ = made
    telemetry = torch.rand(1, cfg.telemetry_dim)
    bench = P.Bench(brain, cfg, narrative, beings=4, ticks=8, context={"telemetry": telemetry})
    inputs = bench.inputs(bench.scenes(3))
    assert torch.equal(inputs["telemetry"], telemetry.expand(3, -1))
    with torch.no_grad():
        record = bench.replay()
        scenes = [bench.lived[b][1] for b in range(bench.count)]
        moment = bench.inputs(scenes)
        expected = perceived_target(brain, cfg, video=moment["video"], audio=moment["audio"], text=moment["text"],
                                    sensors=moment["sensors"], telemetry=moment["telemetry"], drives=moment["drives"],
                                    age_fraction=moment["age_fraction"], language_gate=moment["language_gate"],
                                    world=moment["world"])
    assert torch.allclose(record["target"][1], expected.float(), atol=1e-6)
    assert not torch.allclose(record["target"][1], record["workspace"][1], atol=1e-3)


def test_the_replay_carries_the_anatomys_state_as_a_life_does(made):
    """Each moment of the replay is begun from the anatomy's state the last one left (``previous``,
    its ``sources``: the choice that gates the relay, the control, the self cortex's own), as the
    life and training begin it; the first from none."""
    brain, narrative, cfg, _ = made
    bench = P.Bench(brain, cfg, narrative, beings=4, ticks=4)
    given, left = [], []
    think = bench.think

    def spy(inputs, **kwargs):
        given.append(kwargs.get("previous"))
        out = think(inputs, **kwargs)
        left.append(out.get("sources"))
        return out
    bench.think = spy
    with torch.no_grad():
        record = bench.replay()
    assert given[0] is None and record["previous_in"][0] is None
    assert left[0] and any(key.startswith("anatomy.") for key in left[0])
    for tick in range(1, bench.ticks):
        assert given[tick] is left[tick - 1] and record["previous_in"][tick] is left[tick - 1]


def test_the_memory_battery_also_measures_the_brains_own_hippocampus(made):
    """The life-memory battery runs no part of the brain, so no lesion could touch it; beside it,
    reported apart, the hippocampus recalls episodes the brain lived. Its recall silenced, that
    figure falls to exactly chance while the life-memory figures stay what they were."""
    from brain.agency.mind import Mind
    from brain.interface import InteractionSession
    from brain.research import batteries

    brain, narrative, cfg, _ = made
    mind = Mind(InteractionSession(brain, cfg, torch.device("cpu")))
    intact = batteries.measure("memory", batteries.Context(mind=mind, seed=0), {"quick": True})
    found = intact["result"]["hippocampus"]
    assert 0.0 < found["chance"] < 0.1 and found["n"] > 8 and "recall" in found
    assert "hippocampus_recall" in intact["summary"]
    harness = L.Harness(brain, narrative)
    with harness.recording():
        batteries.measure("memory", batteries.Context(mind=mind, seed=0), {"quick": True})
    with harness.lesioned("hippocampus"):
        silenced = batteries.measure("memory", batteries.Context(mind=mind, seed=0), {"quick": True})
    assert silenced["result"]["hippocampus"]["recall"] == pytest.approx(found["chance"])
    life = {k: v for k, v in intact["result"].items() if k != "hippocampus"}
    assert {k: v for k, v in silenced["result"].items() if k != "hippocampus"} == life


def test_a_self_measure_says_what_carried_its_result(made):
    """On a fork, the self-state measure is computed again with the self silenced: built to read
    its self tokens, its result is the self's; with a policy that does not read them, a result
    survives the self's lesion and is reported as not the self's. Off a fork the check is skipped,
    and says so."""
    import copy

    from brain.agency.mind import Mind
    from brain.interface import InteractionSession
    from brain.research import batteries
    import lesion_study

    brain, _, cfg, _ = made
    built = copy.deepcopy(brain)
    built.basal_ganglia = lesion_study.ReadsItself(built)
    mind = Mind(InteractionSession(built, cfg, torch.device("cpu")))
    args = {"permutations": 200}
    off = batteries.measure("selfstate", batteries.Context(mind=mind, seed=0), args)
    assert off["carried_by"] == {"skipped": "only on a fork: it silences parts of the brain"}
    on = batteries.measure("selfstate", batteries.Context(mind=mind, seed=0, forked=True), args)
    assert on["summary"]["verdict"] == "above chance" and on["result"] == off["result"]
    carried = on["carried_by"]
    # The self's regions it claims (docs/brain-anatomy.md); its self tokens are the insula's.
    assert list(carried["parts"]) == ["insula", "self_cortex", "default_mode"]
    assert carried["parts"]["insula"]["depends"]
    assert carried["verdict"].startswith("carried by insula") and carried["carried"]
    # The same measure on a brain whose choices ignore the self: whatever it finds is not the self's.
    other = copy.deepcopy(brain)
    other.basal_ganglia = lesion_study.ReadsItself(other)
    other.prefrontal_cortex._forward_pre_hooks.clear()
    other.basal_ganglia.seen = torch.randn(1, 5, cfg.model_dim)      # a fixed reading, not its own
    row = batteries.measure("selfstate", batteries.Context(mind=Mind(InteractionSession(other, cfg, torch.device("cpu"))),
                                                           seed=0, forked=True), args)
    assert not row["carried_by"]["carried"]
    assert row["carried_by"]["verdict"] in (
        "nothing above chance to carry",
        "not carried by insula, self_cortex, default_mode: it survives their lesion, so it is not theirs")
    assert batteries.BATTERIES["embodied"].claims and batteries.BATTERIES["memory"].claims == ()


def test_the_mirror_mark_is_seen_through_the_eyes_alone(made):
    """The mark test used to hand the brain a scene token for its reflection, flagged a reflection
    and marked: the answer, not evidence. Now a brain that sees is handed no token for anything in
    a mirror (``EyesOnly``) and its room is rendered with the mark drawn and the mirror's glass
    showing its reflection, so a visible and an invisible mark differ only in its eyes, and with
    its visual cortex silenced not at all."""
    from brain.embodiment.senses import Perceiver
    from brain.eval import embodied

    brain, narrative, cfg, bench = made

    def seen(condition, perceiver):
        world, being = embodied.mirror_room(embodied.HELD_OUT_SEED, condition, render=True)
        being.perceiver = perceiver(cfg.scene_objects)
        for _ in range(cfg.video_frames):
            being.perceive(cfg)
        return P.Scene(being, being.observation, being.perceiver.moment(being.observation), being.video(cfg))

    assert any(s.reflection and s.marks for s in seen("mirror", Perceiver).observation.seen)
    handed = bench.inputs([seen("mirror", Perceiver), seen("invisible", Perceiver)])["world"]["features"]
    assert not torch.equal(handed[0], handed[1]), "a scene token carried its marked reflection"
    marked, plain = seen("mirror", embodied.EyesOnly), seen("invisible", embodied.EyesOnly)
    inputs = bench.inputs([marked, plain], texts=["", ""])
    world = inputs["world"]
    for key in ("features", "mask", "words", "types"):
        assert torch.equal(world[key][0], world[key][1]), key
    assert not torch.equal(inputs["video"][0], inputs["video"][1]), "the mark is drawn in its view"
    harness = L.Harness(brain, narrative)
    with torch.no_grad():
        with harness.recording():
            intact = brain.think(**inputs)["workspace"]
        with harness.lesioned("visual_cortex"):
            blind = brain.think(**inputs)["workspace"]
    assert not torch.allclose(intact[0], intact[1])
    assert torch.allclose(blind[0], blind[1]), "without its eyes the mark is not there for it"
    result = embodied.mark_test(embodied.Actor(brain, cfg), episodes=1, ticks=2)
    assert result.evidence == "eyes"


def test_the_batteries_probe_the_fork_as_it_lives(made, monkeypatch):
    """The lesion and hippocampus batteries build their moments with the telemetry, drives and age
    the fork's session carries, and grade predictions against its world model's EMA copy."""
    from brain.agency.mind import Mind
    from brain.interface import InteractionSession
    from brain.research import batteries

    brain, _, cfg, _ = made
    session = InteractionSession(brain, cfg, torch.device("cpu"))
    made_with = []
    original = P.Bench.__init__

    def spy(self, *args, **kwargs):
        made_with.append(kwargs)
        original(self, *args, **kwargs)
    monkeypatch.setattr(P.Bench, "__init__", spy)
    batteries.hippocampus_recall(batteries.Context(mind=Mind(session), seed=0))
    carried = session.continuity.inputs(session.state, 1, torch.device("cpu"), cfg.torch_dtype)
    context = made_with[-1]["context"]
    assert torch.equal(context["telemetry"], carried["telemetry"]) and "target" in made_with[-1]


def test_the_matrix_says_which_choices_a_lesion_changes_and_how_far_they_lean(made):
    """A part can move how far a choice leans and never which one wins. Beside the probes, each
    lesion's share of the moments whose winner it changes (the basal ganglia's action, the motor
    cortex's target, verb and speaking, Broca's next word) and its lean (total variation)."""
    brain, narrative, cfg, bench = made
    harness = L.Harness(brain, narrative)
    result = L.run_matrix(harness, bench, probes=P.chosen(["act", "speak"]),
                          parts=["basal_ganglia", "motor_cortex", "connectome"], draws=20, permutations=20)
    choices = result["choices"]
    assert set(choices) == {"basal_ganglia", "motor_cortex", "connectome"}
    assert set(choices["motor_cortex"]) == {"action", "target", "verb", "speak", "words", "choice"}
    assert choices["basal_ganglia"]["action"]["lean"] > 0 and choices["motor_cortex"]["action"]["lean"] == 0
    assert choices["motor_cortex"]["target"]["lean"] > 0
    assert all(entry["flips"] == 0 and entry.get("lean", 0) == 0 for entry in choices["connectome"].values()), \
        "no pathway formed: silencing them changes nothing"
    for entry in choices["basal_ganglia"].values():
        assert 0.0 <= entry["flips"] <= 1.0


def test_a_measure_with_nothing_passed_has_nothing_to_carry(made, monkeypatch):
    """A measure whose verdicts all fail (the embodied measures on a newborn) has nothing for its
    parts to carry: it says so, rather than that its result is not theirs."""
    from brain.agency.mind import Mind
    from brain.interface import InteractionSession
    from brain.research import batteries

    brain, _, cfg, _ = made
    stub = batteries.Battery("stub", "1", (), {}, lambda ctx, args: {"mark": {"passed": False}},
                             lambda result: {"mark": False, "agency": False}, claims=("insula",))
    monkeypatch.setitem(batteries.BATTERIES, "stub", stub)
    row = batteries.measure("stub", batteries.Context(mind=Mind(InteractionSession(brain, cfg, torch.device("cpu"))),
                                                      seed=0, forked=True))
    assert row["carried_by"]["verdict"] == "nothing above chance to carry" and not row["carried_by"]["carried"]


def test_the_embodied_sense_of_agency_is_read_through_the_parietal_cortex(made):
    """The new wiring makes felt agency the parietal cortex's comparison of the cerebellum's
    prediction with what came; the embodied measures computed that comparison themselves, so a
    lesion of the part they claim changed nothing. They now read it through the parietal cortex
    (its static comparator a way into it the harness silences too): with it silenced, its own
    changes and others' feel the same."""
    from brain.eval import embodied

    brain, narrative, cfg, _ = made
    harness = L.Harness(brain, narrative)
    null, actual = torch.rand(2, 3, 4), torch.rand(2, 3, 4)
    with harness.recording():
        a = embodied.felt(brain, torch.rand(2, 3, 4), null, actual)
        b = embodied.felt(brain, torch.rand(2, 3, 4), null, actual)
    assert not torch.equal(a, b)
    with harness.lesioned("parietal"):
        a = embodied.felt(brain, torch.rand(2, 3, 4), null, actual)
        b = embodied.felt(brain, torch.rand(2, 3, 4), null, actual)
    assert torch.equal(a, b), "the comparator silenced gives the same for everything"
    actor = embodied.Actor(brain, cfg)
    with harness.lesioned("parietal"):
        assert embodied.agency_test(actor, episodes=1, ticks=25).auroc == 0.5


def test_a_result_at_chance_is_carried_by_nothing_even_when_a_lesion_moves_its_p(made, monkeypatch):
    """At chance, a lesion of a claimed part can still move the measure's numbers (its p): that
    is no result for the part to carry. A result above chance that a lesion takes away is."""
    from brain.agency.mind import Mind
    from brain.interface import InteractionSession
    from brain.research import batteries

    brain, _, cfg, _ = made
    for verdicts, expected in (((("at chance", 0.8), ("at chance", 0.2)), "nothing above chance to carry"),
                               ((("above chance", 0.01), ("at chance", 0.6)), "carried by insula")):
        calls = iter(verdicts)

        def run(ctx, args, calls=calls):
            verdict, p = next(calls)
            return {"verdict": verdict, "p": p}

        stub = batteries.Battery("stub", "1", (), {}, run, lambda result: dict(result), claims=("insula",))
        monkeypatch.setitem(batteries.BATTERIES, "stub", stub)
        mind = Mind(InteractionSession(brain, cfg, torch.device("cpu")))
        row = batteries.measure("stub", batteries.Context(mind=mind, seed=0, forked=True))
        assert row["carried_by"]["verdict"] == expected, verdicts
