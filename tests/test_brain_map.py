"""The brain's map is the code's, not a drawing of it (``scripts/brain_map.py``, docs/brain-map.md).

* run on the tiny brain, the map counts exactly the parameters the real model has, every
  region of the model is on it, and the inherited share is what ``donor.graft`` copies;
* every connection a real forward pass of the tiny brain records (on the CPU, with hooks)
  is in the map, the pass at full size on the meta device records the same ones, and every
  one of them is drawn;
* the pictures exist, parse, are plain SVG GitHub will show, and no text is under 11 px;
* the committed map in docs/img is the one the code makes now: a change to the brain that
  moves a parameter, a connection or a shape fails here until the map is drawn again
  (``python scripts/brain_map.py --preset spark-donor --out docs/img/``).
"""

from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import brain_map  # noqa: E402
import brain_map_draw  # noqa: E402

PICTURES = brain_map_draw.PICTURES
REGENERATE = "python scripts/brain_map.py --preset spark-donor --out docs/img/"


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    out = tmp_path_factory.mktemp("map")
    result = brain_map.brain_map("tiny", check=True)
    paths = brain_map.write(result, out, json_only=False, png=False)
    data = json.loads((out / "brain-map.json").read_text(encoding="utf-8"))
    return data, out, paths


@pytest.fixture(scope="module")
def model():
    with brain_map.preset_config("tiny") as (cfg, _):
        brain, narrative = brain_map.build(cfg, "cpu")
    return brain, narrative


def _pairs(svg: Path) -> set:
    found = set()
    for value in re.findall(r'data-pairs="([^"]*)"', svg.read_text(encoding="utf-8")):
        found |= set(value.split())
    return found


def _nodes(svg: Path) -> set:
    return set(re.findall(r'data-node="([^"]*)"', svg.read_text(encoding="utf-8")))


# ------------------------------------------------------------------- what each region holds
def test_the_map_counts_exactly_the_parameters_of_the_real_model(tiny, model):
    data, _, _ = tiny
    brain, narrative = model
    unique = {id(p): p for p in list(brain.parameters()) + list(narrative.parameters())}
    real = sum(p.numel() for p in unique.values())
    assert data["totals"]["parameters"] == real
    assert sum(r["parameters"] for r in data["regions"]) == real
    assert data["totals"]["trainable"] == sum(p.numel() for p in unique.values() if p.requires_grad)
    for region in data["regions"]:
        assert region["parameters"] == region["grown"] + region["inherited"] + region["frozen"]
    # Region by region: what the region holds, the shared lexicon counted once, under speech.
    lexicon = brain.language_production.embedding.weight
    for region in data["regions"]:
        module = narrative if region["name"] == "narrative" else getattr(brain, region["name"])
        held = {id(p): p for p in module.parameters()}
        if region["name"] != "language_production":
            held.pop(id(lexicon), None)
        assert region["parameters"] == sum(p.numel() for p in held.values()), region["name"]


def test_what_is_inherited_is_what_the_donor_graft_copies(tiny, model):
    data, _, _ = tiny
    brain, _ = model
    from brain.regions import donor

    table = {name: inherited for name, _, inherited in donor.parameter_table(brain)}
    regions = {r["name"]: r for r in data["regions"]}
    # graft also copies speech's final norm (``speaking.norm``), which the table leaves out.
    norm = brain.language_production.norm.weight.numel()
    assert regions["language_production"]["inherited"] == table["language_production"] + norm
    for name in ("language_cortex", "prefrontal_cortex"):
        assert regions[name]["inherited"] == table[name]
    assert data["totals"]["inherited"] == sum(r["inherited"] for r in regions.values())


def test_every_region_of_the_model_is_on_the_map(tiny, model):
    data, out, _ = tiny
    brain, _ = model
    names = {n for n, m in brain.named_children() if m is not None} | {"narrative"}
    assert names == {r["name"] for r in data["regions"]}
    assert not [r["name"] for r in data["regions"] if r["uncatalogued"]]
    drawn = set()
    for picture in ("perception", "mind", "parameters"):
        drawn |= _nodes(out / f"brain-map-{picture}-light.svg")
    assert names <= drawn, sorted(names - drawn)
    assert names <= _nodes(out / "brain-map-parameters-light.svg")


def test_every_stack_and_block_is_read_off_the_modules(tiny):
    data, _, _ = tiny
    stacks = {(r["name"], s["path"]): s for r in data["regions"] for s in r["stacks"]}
    workspace = stacks[("prefrontal_cortex", "workspace")]
    assert workspace["type"] == "HybridStack" and workspace["count"] == brain_map.TINY["transformer_layers"]
    assert sum(b["repeats"] for b in workspace["distinct_blocks"]) == workspace["count"]
    block = data["workspace_block"]
    assert block["count"] == workspace["count"] and len(block["sequence"]) == block["count"]
    for kind in block["kinds"]:
        assert kind["parameters"] == sum(m["parameters"] for m in kind["matrices"])


# ---------------------------------------------------------------------------- connections
def test_every_hooked_connection_is_in_the_map_and_drawn(tiny):
    data, out, _ = tiny
    with brain_map.preset_config("tiny") as (cfg, _):
        real = brain_map.trace(cfg, "cpu", real_encoders=True)
    hooked = {brain_map.edge_key(e) for e in real["edges"]}
    mapped = {brain_map.edge_key(e) for e in data["connections"]}
    assert hooked == mapped
    assert data["check"]["same_connections"], (data["check"]["only_at_full_size"], data["check"]["only_in_tiny"])
    drawn = _pairs(out / "brain-map-perception-light.svg") | _pairs(out / "brain-map-mind-light.svg")
    pairs = {f"{e['from']}->{e['to']}" for e in real["edges"]}
    assert pairs <= drawn, sorted(pairs - drawn)


def test_the_shapes_on_the_map_are_the_ones_the_pass_computes(tiny):
    data, _, _ = tiny
    c = data["config"]
    by = {(e["from"], e["to"], e["arg"]): e for e in data["connections"]}
    assert by[("visual_cortex", "thalamus", "seen.slots_last")]["shape"] == [c["num_object_slots"], c["model_dim"]]
    assert by[("prefrontal_cortex", "hippocampus", "workspace_latent")]["shape"] == [c["model_dim"]]
    assert by[("hippocampus", "basal_ganglia", "memory")]["shape"] == [c["memory_dim"]]
    vision = next(o for o in data["off_spark"] if o["name"] == "dinov2")
    patches = by[("dinov2", "visual_cortex", "features.patches")]["shape"]
    assert patches == [c["video_frames"], vision["grid"][0] * vision["grid"][1], vision["feature_width"]]
    tokens = next(o for o in data["outputs"] if o["region"] == "prefrontal_cortex")["outputs"]["tokens"]
    composition = brain_map_draw.Map(data).tokens()
    assert tokens == [sum(n for _, n, _ in composition), c["model_dim"]]
    logits = by[("motor_cortex", "action", "choice.raw")]["shape"]
    assert logits == [len(data["locomotion"])]


# ------------------------------------------------------------------------------- pictures
def test_the_pictures_exist_parse_and_are_plain(tiny):
    _, out, paths = tiny
    svgs = [p for p in paths if p.suffix == ".svg"]
    assert {p.name for p in svgs} == {f"brain-map-{n}-{t}.svg" for n in PICTURES for t in ("light", "dark")}
    for path in svgs:
        text = path.read_text(encoding="utf-8")
        root = ET.fromstring(text)
        assert root.tag.endswith("svg") and text.startswith("<svg ")
        assert "<title" in text and "<desc" in text
        assert "<script" not in text.lower() and "onload" not in text.lower() and "foreignObject" not in text
        assert not re.search(r"""(?:href|src)\s*=\s*["'](?!#)""", text), path.name
        sizes = [float(s) for s in re.findall(r'font-size="([\d.]+)"', text)]
        assert sizes and min(sizes) >= 11, (path.name, min(sizes))


# ---------------------------------------------------------------------- the committed map
def test_the_committed_map_is_the_one_the_code_makes_now(tmp_path):
    committed = json.loads((REPO / "docs" / "img" / "brain-map.json").read_text(encoding="utf-8"))
    fresh = brain_map.brain_map(committed["preset"], check=False)
    if fresh["notes"] != committed["notes"]:
        pytest.skip("this machine has the donor's or the vocabulary's own files, so the map it makes "
                    "is counted from them rather than from the recorded shapes the committed one used")
    fresh = json.loads(json.dumps(brain_map._jsonable(fresh)))
    assert fresh["totals"] == committed["totals"], f"the brain changed: {REGENERATE}"
    assert [(r["name"], r["parameters"], r["inherited"]) for r in fresh["regions"]] == \
        [(r["name"], r["parameters"], r["inherited"]) for r in committed["regions"]], REGENERATE
    assert [(brain_map.edge_key(e), e["shape"]) for e in fresh["connections"]] == \
        [(brain_map.edge_key(e), e["shape"]) for e in committed["connections"]], REGENERATE
    assert fresh["config"] == committed["config"], REGENERATE
    # And the pictures are the ones drawn from it.
    compare = (json.loads(json.dumps(brain_map._jsonable(brain_map.brain_map("spark-max", check=False))))
               if committed["preset"] == "spark-donor" else None)
    for path in brain_map_draw.render_all(committed, tmp_path, compare=compare):
        assert path.read_text(encoding="utf-8") == (REPO / "docs" / "img" / path.name).read_text(encoding="utf-8"), \
            f"{path.name} is not what the map draws: {REGENERATE}"
