"""Placement from the body schema: which sense trains where, from measurements only.

And the boundary: the being cannot place, start or command a region — nothing under
``brain/agency`` reaches the region-parallel package.
"""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import pytest

from brain.config import Config, apply_preset
from brain.regionparallel.placement import (
    LOCAL, RegionCost, parse_overrides, plan_placement, region_costs,
)
from brain.selfhood.body import Body

ROOT = Path(__file__).resolve().parent.parent
GIB = 1 << 30


def caps(gpus=(), tflops=None, android=False, cores=8):
    out = {"cpu_cores": cores, "memory": {"total": 64 * GIB}, "android": android,
           "gpus": [{"name": "a GPU", "memory": int(m * GIB)} for m in gpus],
           "battery": {"present": False}}
    if tflops:
        out["throughput"] = {"tflops": tflops}
    return out


def body(local, rows):
    made = Body(local=local)
    made.update([{"name": name, "connected": True, "available": available,
                  "capabilities": capabilities, "limits": {"gpu": lent}}
                 for name, capabilities, lent, available in rows])
    return made


# Costs shaped like the measured spark preset (region_costs at batch 10): vision is
# the heaviest by far, hearing light, the core in between.
COSTS = {
    "visual_cortex": RegionCost("visual_cortex", 1_100_000_000, 8.2 * GIB, 29.3 * GIB,
                                2.1e12, 0.715, windows_per_row=16),
    "auditory_cortex": RegionCost("auditory_cortex", 671_000_000, 5.0 * GIB, 0.6 * GIB,
                                  4.0e10, 0.014, windows_per_row=16),
    "core": RegionCost("core", 2_600_000_000, 17.9 * GIB, 11.1 * GIB, 8.0e11, 0.271,
                       windows_per_row=16),
}
CFG = apply_preset(Config(), "spark")


def owners_machines(names=("big", "mid", "cpu", "phone")):
    return body(caps([128], tflops=100.0, cores=20), [
        (names[0], caps([32], tflops=200.0), True, True),
        (names[1], caps([16], tflops=90.0), True, True),
        (names[2], caps([], cores=32), True, True),
        (names[3], caps([], android=True), True, True),
    ])


def test_the_heaviest_sense_goes_to_the_strongest_part_that_holds_it():
    plan = plan_placement(owners_machines(), CFG, batch=10, costs=COSTS)
    assert plan.remote() == {"visual_cortex": "big", "auditory_cortex": "mid"}
    # Vision's whole-sequence activations do not fit 32 GB; one window at a time does.
    assert plan.recompute() == {"visual_cortex": True, "auditory_cortex": False}
    text = "\n".join(plan.describe())
    assert "the core stays here" in text and "workspace" in text and "speaking" in text
    assert "200.0 TFLOPS against this machine's 100.0" in text
    assert "one window's activations at a time" in text


def test_names_are_never_read():
    """The same measurements under other names: the same assignment, by measurement."""
    plan = plan_placement(owners_machines(("zz-phone", "aa-gpu", "pc", "big-gpu-pc")),
                          CFG, batch=10, costs=COSTS)
    assert plan.remote() == {"visual_cortex": "zz-phone", "auditory_cortex": "aa-gpu"}


def test_no_lent_gpu_no_sense():
    machines = body(caps([128], tflops=100.0), [
        ("pc", caps([32], tflops=200.0), False, True),          # GPU not lent
        ("laptop", caps([24], tflops=150.0), True, False),      # not usable now
        ("cpu", caps([], cores=64), True, True),
        ("phone", caps([], android=True), True, True),
    ])
    plan = plan_placement(machines, CFG, batch=10, costs=COSTS)
    assert plan.remote() == {}
    assert "no usable part has a GPU lent to training" in plan.placements["visual_cortex"].reason


def test_a_sense_stays_where_the_step_would_not_get_faster():
    machines = body(caps([128], tflops=300.0), [("pc", caps([32], tflops=100.0), True, True)])
    plan = plan_placement(machines, CFG, batch=10, costs=COSTS)
    assert plan.placements["visual_cortex"].part == LOCAL
    assert "would not get faster" in plan.placements["visual_cortex"].reason


def test_unmeasured_throughput_ranks_by_gpu_memory_and_says_so():
    machines = body(caps([128]), [("a", caps([24]), True, True), ("b", caps([48]), True, True)])
    plan = plan_placement(machines, CFG, batch=10, costs=COSTS)
    assert plan.placements["visual_cortex"].part == "b"
    assert not plan.placements["visual_cortex"].recompute          # 48 GB holds it whole
    assert "throughput not measured" in plan.placements["visual_cortex"].reason


def test_the_owner_overrides_and_the_core_cannot_be_placed():
    plan = plan_placement(owners_machines(), CFG, batch=10, costs=COSTS,
                          overrides=parse_overrides(["vision=local", "hearing=big"]))
    assert plan.remote() == {"auditory_cortex": "big"}
    assert plan.placements["visual_cortex"].forced
    for bad in ("prefrontal_cortex=big", "workspace=big", "core=big", "memory=pc"):
        with pytest.raises(ValueError, match="core"):
            parse_overrides([bad])
    with pytest.raises(ValueError):
        parse_overrides(["vision"])
    with pytest.raises(ValueError):
        parse_overrides(["smell=big"])


def test_fallback_rows_follow_what_this_machine_can_hold():
    plan = plan_placement(owners_machines(), CFG, batch=10, costs=COSTS)
    assert plan.fallback_rows("visual_cortex") == 10          # the Spark holds it all
    small = body(caps([40], tflops=100.0), [("big", caps([32], tflops=200.0), True, True)])
    tight = plan_placement(small, CFG, batch=10, costs=COSTS)
    assert 1 <= tight.fallback_rows("visual_cortex") < 10


def test_costs_are_measured_from_the_architecture():
    cfg = dataclasses.replace(Config(), model_dim=64, transformer_heads=4, memory_dim=96,
                              video_frames=2, num_object_slots=3, image_size=32,
                              text_tokens=32, sequence_length=3)
    costs = region_costs(cfg, batch=2)
    assert set(costs) == {"visual_cortex", "auditory_cortex", "core"}
    assert sum(c.share for c in costs.values()) == pytest.approx(1.0)
    assert all(c.parameters > 0 and c.flops > 0 for c in costs.values())
    from brain.brain import Brain

    model = Brain(cfg)
    assert costs["visual_cortex"].parameters == sum(
        p.numel() for p in model.visual_cortex.parameters())


def test_nothing_the_being_runs_reaches_region_placement():
    agency = ROOT / "brain" / "agency"
    for path in sorted(agency.rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert "regionparallel" not in text, path
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "regionparallel" not in node.module, path
    # The body the self holds is read-only, and offers no way to a region host.
    view = owners_machines().view()
    with pytest.raises(AttributeError):
        view.place = None
    assert not any(hasattr(view, name) for name in ("place", "assign", "plan", "server"))
