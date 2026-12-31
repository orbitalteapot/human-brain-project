"""The synapse map counts what the code builds (``scripts/synapse_map.py``, docs/brain-anatomy.md).

On the tiny brain, traced on the meta device as the full presets are:

* the totals are the parts' sums, and the synapses and settings are every parameter the brain and
  its narrative cortex hold, each counted once;
* every part has neurons (none negative), and every region the brain has is a part;
* inside plus between is every synapse, part by part and in all; the links carry exactly what is
  between; what a part sends out is what the others read from it;
* the shared word table counts half for words read in and half for words chosen out, and has the
  neurons of both ways it is read;
* what can still connect is the connectome's and the day traces' own lists;
* the same brain gives the same file, byte for byte, and the tracer is put back as it was.
"""

from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import brain_map  # noqa: E402
import synapse_map  # noqa: E402


@pytest.fixture(scope="module")
def counted(tmp_path_factory):
    out = tmp_path_factory.mktemp("synapses") / "synapse-map.json"
    assert synapse_map.main(["--preset", "tiny", "--out", str(out)]) == 0
    return json.loads(out.read_text(encoding="utf-8")), out


@pytest.fixture(scope="module")
def model():
    with brain_map.preset_config("tiny") as (cfg, _):
        brain, narrative = brain_map.build(cfg, "meta")
        from brain.plasticity_layers import eligible

        traced, _ = eligible(brain)
        graph = brain_map.connectome_map(brain, cfg)
    return brain, narrative, traced, graph


def test_the_totals_add_up_to_every_parameter_of_the_brain(counted, model):
    data, _ = counted
    brain, narrative, _, _ = model
    unique = {id(p): p for p in list(brain.parameters()) + list(narrative.parameters())}
    matrices = sum(p.numel() for p in unique.values() if p.dim() >= 2)
    settings = sum(p.numel() for p in unique.values() if p.dim() < 2)
    totals = data["totals"]
    assert totals["synapses"] == matrices and totals["settings"] == settings
    assert totals["parameters"] == matrices + settings
    for key in ("neurons", "synapses", "inside", "settings", "training_only"):
        assert totals[key] == sum(p[key] for p in data["parts"]), key
    assert totals["between_parts"] == sum(p["from_parts"] for p in data["parts"])
    assert totals["from_inputs"] == sum(p["from_inputs"] for p in data["parts"])
    assert data["errors"] == {}


def test_every_part_has_neurons_and_every_region_is_a_part(counted, model):
    data, _ = counted
    brain, _, _, _ = model
    parts = {p["id"]: p for p in data["parts"]}
    regions = {name for name, module in brain.named_children() if module is not None} | {"narrative", "lexicon"}
    assert regions <= set(parts)
    for part in data["parts"]:
        assert part["neurons"] >= 0 and part["synapses"] >= 0 and part["settings"] >= 0, part["id"]
        assert part["neurons"] > 0 or part["synapses"] == 0, part["id"]
    assert data["totals"]["neurons"] > 0


def test_inside_plus_between_is_every_synapse(counted):
    data, _ = counted
    totals = data["totals"]
    assert totals["inside"] + totals["between"] == totals["synapses"]
    assert totals["between"] == totals["between_parts"] + totals["from_inputs"]
    for part in data["parts"]:
        assert part["inside"] + part["from_parts"] + part["from_inputs"] == part["synapses"], part["id"]
        assert part["training_only"] <= part["inside"], part["id"]
    links = data["links"]
    assert sum(link["synapses"] for link in links) == totals["between"]
    assert sum(link["synapses"] for link in links if not link["from"].startswith("in:")) == totals["between_parts"]
    sent = {}
    for link in links:
        assert link["from"] != link["to"] and link["synapses"] > 0
        if not link["from"].startswith("in:"):
            sent[link["from"]] = sent.get(link["from"], 0) + link["synapses"]
    for part in data["parts"]:
        assert part["out"] == sent.get(part["id"], 0), part["id"]
    assert totals["links"] == len([x for x in links if not x["from"].startswith("in:")]) > 0


def test_the_word_table_counts_half_read_in_and_half_chosen_out(counted, model):
    data, _ = counted
    brain, _, _, _ = model
    table = brain.language_production.embedding.weight
    words, meanings = table.shape
    lexicon = next(p for p in data["parts"] if p["id"] == "lexicon")
    assert lexicon["synapses"] == table.numel() and lexicon["inside"] == 0
    assert lexicon["neurons"] == words + meanings
    into = {link["from"]: link["synapses"] for link in data["links"] if link["to"] == "lexicon"}
    assert into == {"in:text": table.numel() // 2, "language_production": table.numel() - table.numel() // 2}


def test_what_can_still_connect_is_the_connectome_and_the_day_traces(counted, model):
    data, _ = counted
    _, _, traced, graph = model
    connect = data["connect"]
    night = connect["night"]
    assert [c["name"] for c in night["candidates"]] == graph["candidates"]
    parts = {p["id"] for p in data["parts"]}
    for candidate in night["candidates"]:
        assert candidate["from"] in parts and candidate["to"] and set(candidate["to"]) <= parts
        assert candidate["synapses"] + candidate["settings"] == graph["pathway_parameters"][candidate["name"]]
    assert [p["name"] for p in connect["day"]["pathways"]] == graph["fast"]["pathways"]
    layers = connect["layers"]
    assert layers["traced"] == len(traced) == sum(r["layers"] for r in layers["per_part"].values())
    assert layers["reach"] == sum(x.d_in * x.d_out for x in traced)
    assert set(layers["per_part"]) <= parts


def test_the_same_brain_gives_the_same_file_and_the_tracer_is_put_back(counted, tmp_path):
    data, first = counted
    again = tmp_path / "again.json"
    assert synapse_map.main(["--preset", "tiny", "--out", str(again)]) == 0
    assert again.read_bytes() == first.read_bytes()
    assert brain_map._Propagate.__name__ == "_Propagate" and brain_map.owner_map.__module__ == "brain_map"
    assert brain_map.Tracer.leave.__qualname__ == "Tracer.leave"


def test_shares_split_by_way_then_part_then_layer_into_whole_synapses():
    layer = {"part": "b", "kind": "matrix", "ways": [
        {"reads": [["a", "x.weight", 1], ["a", "y.weight", 1], ["c", "stream", 2]]},
        {"reads": [["@text", "", 1]]}]}
    shares = dict(synapse_map.shares(layer, {"a", "b", "c"}))
    assert shares == {("a", "x.weight"): Fraction(1, 8), ("a", "y.weight"): Fraction(1, 8),
                      ("c", "stream"): Fraction(1, 4), ("in:text", ""): Fraction(1, 2)}
    whole = synapse_map.apportion(7, sorted(shares.items()))
    assert sum(n for _, n in whole) == 7 and all(n >= 0 for _, n in whole)
    assert synapse_map.shares({"part": "b", "kind": "training_only"}, {"b"}) == [(("b", ""), Fraction(1))]
