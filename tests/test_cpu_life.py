"""The first deployment: a life on a CPU, or a CPU and two old cards, with no Spark.

The owner's machine: an old 12-core Xeon (no bf16), 128 GB of RAM, a GTX 1080 and a GTX 1070
(Pascal, 6.1: no bf16, slow fp16, 8 GB each); and a laptop with an RTX 2060 (Turing, 7.5).
No card there trains the brain, so it lives in RAM (brain/compute.py): on the CPU alone in
fp32, or with its heaviest layers computed on the 1080 (brain/offload.py). What these pin,
on this machine's CPU (it has no GPU: a CPU "device" stands in for the card):

* the CPU is read (its vector width, whether it computes in bf16) and the settings follow
  the path: fp32 (or the CPU's bf16), plain AdamW;
* the offload path computes what the plain path does: the same outputs, gradients, optimizer
  moments and speech in fp32 streaming, and a resident copy follows its master's update;
* a life lives its day and its night on the CPU (and through the offload stand-in) in the
  reference house, and paces itself to the clock when its world waits for it (lockstep);
* fit places the owner's machine: the brain in RAM, its layers on the 1080, the world on the
  1070, the senses on the laptop's 2060 (on the CPU without it), the recogniser, the
  household's models and the advisor on the CPU; it counts sizes in RAM, partial nights where the night does not
  fit, and says each size's speed, lockstep and what more RAM holds;
* ./hbp setup all on that machine writes the placement plan and pins each part to its card in
  the rendered compose (the life's card, the world's), with the Pascal image where it must;
* ./hbp fit --measure times each path in its image, and --apply writes placement.json.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_embodiment import tiny  # noqa: E402
from test_hbp import _cfg, _run, hbp  # noqa: E402

from brain import compute, offload  # noqa: E402
from brain.brain import Brain  # noqa: E402
from brain.growth import fit, speed  # noqa: E402
from brain.regions import donor  # noqa: E402

#: A tiny Qwen3.5-shaped donor: six hybrid layers (three linear-attention to one full).
ARCH = {"shape": {"hidden": 64, "intermediate": 128, "heads": 4, "kv_heads": 2, "head_dim": 16, "rotary_dim": 4,
                  "rope_theta": 10000.0, "eps": 1e-6, "attention_bias": False, "linear_k_heads": 2,
                  "linear_v_heads": 4, "linear_k_dim": 8, "linear_v_dim": 8, "conv_kernel": 4},
        "layer_types": ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 2,
        "vocab_size": 256, "tie": True, "model_type": "qwen3_5_text"}

#: /proc/cpuinfo's lines that matter, as an old Xeon (AVX, no FMA, no bf16) and a new one say them.
IVY = ("processor\t: 0\nmodel name\t: Intel(R) Xeon(R) CPU E5-2697 v2 @ 2.70GHz\ncpu MHz\t\t: 1200.000\n"
       "physical id\t: 0\ncpu cores\t: 12\nflags\t\t: fpu sse sse2 avx popcnt\n")
NEW = ("processor\t: 0\nmodel name\t: Intel(R) Xeon(R) Platinum @ 2.30GHz\nphysical id\t: 0\ncpu cores\t: 4\n"
       "flags\t\t: avx avx2 fma avx512f avx512_bf16 amx_bf16\n")
OWNER = "owner=cpu:128gb+1080+1070:12x2.7avx2"


def donor_cfg(tie: bool = True, **changes):
    """A tiny embodied brain whose language is a (made-up, tiny) donor's: hybrid blocks to offload."""
    cfg = dataclasses.replace(tiny("text,scene"), language_init="donor:tiny-test-donor", transformer_layers=2,
                              text_encoder_layers=2, **changes)
    cfg.donor_shape = donor.record(cfg, dict(ARCH, tie=tie))
    return cfg


def brain_pair(tie: bool = True):
    """The same tiny donor brain twice (one to run plainly, one to offload), and its config."""
    cfg = donor_cfg(tie)
    torch.manual_seed(0)
    plain = Brain(cfg)
    return plain, copy.deepcopy(plain), cfg


# ------------------------------------------------------------------ the CPU and the paths
def test_the_cpu_is_read_and_bf16_only_where_it_computes_in_it():
    old = compute.cpu_info(text=IVY)
    assert old["cores"] == 12 and old["ghz"] == 2.7 and old["flops_per_cycle"] == 16 and not old["bf16"]
    assert compute.cpu_dtype(old) == "fp32" and "AVX, no bf16" in compute.cpu_words(old)
    new = compute.cpu_info(text=NEW)
    assert new["bf16"] and new["flops_per_cycle"] == 64 and compute.cpu_dtype(new) == "bf16"
    cfg = donor_cfg()
    on_cpu = compute.adapt(dataclasses.replace(cfg, param_dtype="bf16"), "cpu", old)
    assert on_cpu.param_dtype == "fp32" and on_cpu.use_8bit_optimizer is False
    assert compute.adapt(cfg, "cpu", new).param_dtype == "bf16"
    offloaded = compute.adapt(dataclasses.replace(cfg, param_dtype="bf16"), "offload", new)
    assert offloaded.param_dtype == "fp32" and offloaded.use_8bit_optimizer is False     # fp32 masters
    assert compute.adapt(cfg, "auto") is cfg
    assert compute.parse("offload") == {"path": "offload", "device": "cuda:0", "devices": ["cuda:0"]}
    assert compute.parse("offload:cuda:1")["device"] == "cuda:1" and compute.parse("cpu")["device"] == "cpu"
    with pytest.raises(ValueError):
        compute.parse("gpu")
    assert compute.life_args("offload") == ["--device", "cpu", "--compute", "offload:cuda:0"]


# ------------------------------------------------------------------ the offload path
def test_the_offload_computes_what_the_plain_path_does():
    plain, moved, cfg = brain_pair()
    stand_in = offload.Offload("cpu", budget=0, stream_dtype=None).attach(moved)      # every layer streamed
    # reading's, the workspace's and the self cortex's layers, speech's, its head
    assert len(stand_in.units) == 2 + 2 + 2 + 6 + 1 and stand_in.resident_bytes == 0
    state, context = torch.randn(2, 64), torch.randn(2, 5, 64)
    tokens = torch.randint(1, 200, (2, 24), generator=torch.Generator().manual_seed(1))
    ours, theirs = (m.language_logits(state, tokens, context=context) for m in (moved, plain))
    assert torch.equal(ours, theirs)
    ours.square().mean().backward()
    theirs.square().mean().backward()
    grads = {n: p.grad for n, p in plain.named_parameters() if p.grad is not None}
    assert grads and all(torch.equal(p.grad, grads[n]) for n, p in moved.named_parameters() if n in grads)
    with torch.no_grad():
        assert torch.equal(moved.speak(state, max_len=6, context=context), plain.speak(state, max_len=6, context=context))
    stand_in.detach()
    assert "forward" not in vars(moved.language_production.head)


def test_a_resident_copy_follows_its_master_through_the_optimizers_step():
    plain, moved, cfg = brain_pair()
    stand_in = offload.Offload("cpu", stream_dtype=None).attach(moved)                 # every layer resident
    assert stand_in.resident_bytes > 0 and stand_in.streamed_bytes == 0
    state, tokens = torch.randn(1, 64), torch.randint(1, 200, (1, 16))
    optimizers = [torch.optim.AdamW(m.parameters(), lr=1e-2) for m in (plain, moved)]
    for _ in range(2):
        for model, optimizer in zip((plain, moved), optimizers):
            optimizer.zero_grad()
            model.language_logits(state, tokens).float().pow(2).mean().backward()
            optimizer.step()
    for (name, a), b in zip(plain.named_parameters(), moved.parameters()):
        assert torch.equal(a, b), name
    moments = [o.state[p]["exp_avg"] for o, p in zip(optimizers, (plain.language_production.head.weight,
                                                                   moved.language_production.head.weight))]
    assert torch.equal(*moments)                                                    # its moments kept
    with torch.no_grad():
        assert torch.equal(plain.language_logits(state, tokens), moved.language_logits(state, tokens))


def test_a_steps_gradients_cross_once_not_once_a_window():
    plain, kept, cfg = brain_pair()
    per_window = copy.deepcopy(plain)
    summed = offload.Offload("cpu", budget=0, stream_dtype=None).attach(kept)
    each = offload.Offload("cpu", budget=0, stream_dtype=None, accumulate=False).attach(per_window)
    state, generator, windows = torch.randn(1, 64), torch.Generator().manual_seed(2), 4
    heard = [torch.randint(1, 200, (1, 16), generator=generator) for _ in range(windows)]
    for model in (plain, kept, per_window):                       # one backward over a step's windows
        sum(model.language_logits(state, words).float().pow(2).mean() for words in heard).backward()
    assert summed.grads_home > 0 and each.grads_home == windows * summed.grads_home
    assert each.grad_bytes_home == windows * summed.grad_bytes_home
    for (name, a), b, c in zip(plain.named_parameters(), kept.parameters(), per_window.parameters()):
        if a.grad is not None:
            assert torch.allclose(a.grad, b.grad, rtol=1e-5, atol=1e-7), name     # summed in another order
            assert torch.allclose(a.grad, c.grad, rtol=1e-5, atol=1e-7), name
    # A card without room for the sums sends each home at once, as before.
    tight = copy.deepcopy(plain)
    for p in tight.parameters():
        p.grad = None
    none = offload.Offload("cpu", budget=0, stream_dtype=None, grad_budget=0).attach(tight)
    sum(tight.language_logits(state, words).float().pow(2).mean() for words in heard).backward()
    assert none.grads_home == each.grads_home


def test_a_night_steps_gradients_cross_once_a_step(capsys):
    counted = {}

    def install(accumulate):
        def attach(model):
            counted[accumulate] = offload.Offload("cpu", budget=0, stream_dtype=None, accumulate=accumulate).attach(model)
        return attach

    cfg = donor_cfg()
    for accumulate in (True, False):
        speed.time_night(cfg, windows=3, steps=1, offload=install(accumulate))
    # Two steps each (one untimed, one timed) of three windows: a third of the crossings.
    assert counted[False].grads_home >= 3 * counted[True].grads_home > 0
    saved = 1 - counted[True].grad_bytes_home / counted[False].grad_bytes_home
    print(f"gradient bytes home a night step, three windows: {counted[False].grad_bytes_home:,} -> "
          f"{counted[True].grad_bytes_home:,} ({saved:.0%} less)")


def test_two_cards_take_contiguous_runs_of_layers_and_compute_what_one_does():
    plain, moved, cfg = brain_pair()
    units = offload.units_of(moved)
    units = [u for u in units if isinstance(u, torch.nn.Linear)] + [u for u in units if not isinstance(u, torch.nn.Linear)]
    sizes = [offload.unit_bytes(u) for u in units]         # the head first: resident on the first card
    budget = [sum(sizes[:3]), sum(sizes[3:6])]             # the head and two layers; three layers
    two = offload.Offload(["cpu", "cpu"], budget=budget, stream_dtype=None).attach(moved)
    order = [two.units[id(u)] for u in units]
    assert [(e.card, e.resident) for e in order] == [(0, True)] * 3 + [(1, True)] * 3 + [(1, False)] * 7
    assert "cpu: 3 layers resident" in two.describe() and "3 layers resident" in two.describe().split(";")[1]
    state, tokens = torch.randn(1, 64), torch.randint(1, 200, (1, 16))
    with torch.no_grad():
        assert torch.equal(plain.language_logits(state, tokens), moved.language_logits(state, tokens))
    two.retarget(["cpu"], [moved])                         # by day: one card again
    assert {e.card for e in two.units.values()} == {0} and len(two.devices) == 1
    with torch.no_grad():
        assert torch.equal(plain.language_logits(state, tokens), moved.language_logits(state, tokens))
    assert compute.parse("offload:cuda:0,cuda:1")["devices"] == ["cuda:0", "cuda:1"]
    assert compute.cards_of(compute.parse("offload:cuda:0,cuda:1"), every_card=False) == ["cuda:0"]


def test_streaming_in_bf16_is_the_weights_rounded_to_bf16():
    plain, moved, cfg = brain_pair(tie=False)
    offload.Offload("cpu", budget=0).attach(moved)                                    # bf16 by default
    with torch.no_grad():
        for unit in offload.units_of(plain):
            for p in unit.parameters():
                p.copy_(p.to(torch.bfloat16).float())
        state, tokens = torch.randn(1, 64), torch.randint(1, 200, (1, 16))
        assert torch.equal(plain.language_logits(state, tokens), moved.language_logits(state, tokens))


# ------------------------------------------------------------------ the life's day and night
def _living(tmp_path, cfg, *extra):
    """A life in the in-process reference house with ``cfg``'s new brain, as scripts/bench.py makes one."""
    import live_in_world
    from synthetic import write_books

    from brain.curriculum import Curriculum
    from brain.training import LifespanTrainer

    (tmp_path / "corpora" / "text").mkdir(parents=True)
    write_books(tmp_path / "corpora" / "text")
    checkpoint = tmp_path / "checkpoints" / "life.pt"
    checkpoint.parent.mkdir(parents=True)
    torch.manual_seed(0)
    LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=10, curriculum=Curriculum(cfg)).save(checkpoint)
    argv = ["--world", "inprocess", "--checkpoint", str(checkpoint), "--state", str(tmp_path / "world.state"),
            "--journal", str(tmp_path / "journal.txt"), "--workspace", str(tmp_path / "workspace"),
            "--corpora", str(tmp_path / "corpora"), "--fast", "--self-change", "off", "--no-research",
            "--owner", "Owner", "--seed", "0", "--total-steps", "100", "--device", "cpu", *extra]
    args = live_in_world.build_parser().parse_args(argv)
    return live_in_world.Living(args, live_in_world.embodied_config(args), torch.device("cpu"))


@pytest.mark.parametrize("path", ["cpu", "offload:cpu", "offload:cpu,cpu"])
def test_a_life_lives_its_day_and_its_night_in_ram(tmp_path, path):
    cfg = donor_cfg(param_dtype="bf16")
    living = _living(tmp_path, cfg, "--compute", path)
    try:
        # fp32 on a CPU without bf16 (the owner's), the CPU's bf16 where it has it (this one may);
        # fp32 masters on the offload path.
        wanted = compute.cpu_dtype() if path == "cpu" else "fp32"
        assert living.cfg.param_dtype == wanted and living.cfg.use_8bit_optimizer is False
        assert next(living.model.parameters()).dtype == living.cfg.torch_dtype
        assert (living.offload is not None) == path.startswith("offload")
        living.run(12)
        assert living.timing["ticks"] == 12
        phases = living._phases()
        result = dict(phases["relive"](0.05) or {})                  # three seconds of tonight's relive
        assert "summary" in result
        if living.offload is not None:                                # by night the trainer's layers first
            assert any(id(u) in living.offload.units for u in offload.units_of(living.trainer.model))
            assert len(living.offload.devices) == path.count(",") + 1  # every card by night
    finally:
        living.close()


def test_a_life_whose_world_waits_for_it_keeps_to_the_clock(monkeypatch, tmp_path):
    import live_in_world

    slept = []
    monkeypatch.setattr(live_in_world.time, "sleep", slept.append)
    for lockstep, paced in ((True, True), (False, True), (False, False)):
        slept.clear()
        life = SimpleNamespace(running=True, paced=paced, tick=lambda: None,
                               disk=SimpleNamespace(paused=lambda: False, failed=lambda error: False),
                               args=SimpleNamespace(fast=False, lockstep=lockstep,
                                                    checkpoint=str(tmp_path / "brain.pt")))
        live_in_world.Living.run(life, ticks=3)
        # A served world in real time paces itself; in lockstep the life does, never faster than the clock.
        assert len(slept) == (0 if paced and not lockstep else 3)


def test_a_moment_and_a_night_window_are_measured_on_each_path():
    cfg = donor_cfg()
    for path, device in (("cpu", ""), ("offload", "cpu"), ("offload", "cpu,cpu")):
        measured = speed.measure(cfg, path, device, repeats=1, log=lambda _: None)
        assert measured.how == "measured" and measured.moment > 0 and measured.night_window > 0
        assert measured.path == ("cpu" if path == "cpu" else f"offload:{device}")
        assert measured.as_dict()["night_windows"] == measured.night_windows() > 0


def test_the_nights_rows_and_the_infancys_beings_are_chosen_by_throughput(monkeypatch):
    cfg = donor_cfg()
    night = speed.tune_night(cfg, choices=(1, 2), log=lambda _: None)
    assert set(night["tried"]) == {1, 2} and night["rows"] in (1, 2) and night["windows_per_hour"] > 0
    assert night["tried"][night["rows"]] == max(night["tried"].values())
    infancy = speed.tune_infancy(cfg, choices=(1, 2), log=lambda _: None)
    assert set(infancy["tried"]) == {1, 2} and infancy["world_hours_per_hour"] > 0
    # A size that runs out of memory ends the trial: the largest that ran is the most it tries.
    real = speed._best
    calls = []

    def short(run, repeats):
        calls.append(1)
        if len(calls) > 1:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return real(run, repeats)

    monkeypatch.setattr(speed, "_best", short)
    assert speed.tune_night(cfg, choices=(1, 2, 4), log=lambda _: None)["tried"].keys() == {1}
    # What --measure found goes into the plan and to the life.
    result = {"machines": [fit.parse_spec(OWNER).as_dict()], "placement": fit.place([fit.parse_spec(OWNER)]).as_dict(),
              "tuning": {"night": {"rows": 2}, "infancy": {"beings": 8}}}
    plan = hbp.placement_from_fit(result, "small-donor")
    assert plan["tuning"] == {"night_rows": 2, "infancy_beings": 8}
    cfg = _cfg("all", spark={"address": "owner"})
    cfg["placement"] = plan
    monkeypatch.setattr(hbp.socket, "gethostname", lambda: "owner")
    assert "--night-rows 2 --beings 8" in " ".join(hbp.life_env(cfg)["LIFE_ARGS"].split())
    assert "8 beings in its infancy" in "\n".join(hbp.plan_lines(plan))


# ------------------------------------------------------------------ fit: the owner's machines
def test_fit_puts_the_brain_in_ram_and_each_part_on_its_card():
    owner = fit.parse_spec(OWNER)
    assert owner.kind == "gpu" and owner.memory == 128 * 2**30 and owner.host_path() == "offload"
    assert [c.capability for c in owner.cards] == [(6, 1), (6, 1)]
    assert machines_plan(owner.cards[1]) == "8gb-pascal"                       # the 1070 is a Pascal helper
    laptop = fit.parse_spec("laptop=2060")
    placement = fit.place([owner, laptop])
    assert placement.core == "owner" and placement.path == "offload" and placement.brain_card == "owner:0"
    assert placement.cards["owner"] == {"0": ["brain"], "1": ["world"]}
    assert placement.brain_night == ["owner:0", "owner:1"]                 # the world's card too, by night
    assert placement.cards["laptop"] == {"0": ["senses"]}
    # The recogniser, the household's models and the advisor (docs/advisor.md) on the PC's CPU.
    assert set(placement.cpu_roles["owner"]) == {"asr", "people", "advisor"} and set(placement.unplaced) == {"teacher"}
    lines = "\n".join(fit.placement_lines([owner, laptop], placement))
    assert "card 0 GeForce GTX 1080: the brain's heaviest layers" in lines and "card 1 GeForce GTX 1070: the world" in lines
    alone = fit.place([owner])
    assert set(alone.cpu_roles["owner"]) == {"senses", "asr", "people", "advisor"}
    assert any("senses' encoders on owner's CPU" in n and "past a live moment's 100 ms" in n for n in alone.notes)
    cpu_only = fit.place([fit.parse_spec("owner=cpu:128gb:12x2.7avx")])
    assert cpu_only.path == "cpu" and cpu_only.cpu_roles["owner"] == ["world", "senses", "asr", "people", "advisor"]


def machines_plan(card) -> str:
    """The GPU PC plan a card follows (brain/machines.py ``card_for``)."""
    from brain import machines

    return machines.card_for(card.memory / 1e9, card.capability)


def test_fit_counts_a_brain_in_ram_with_partial_nights_and_its_speed():
    owner, laptop = fit.parse_spec(OWNER), fit.parse_spec("laptop=2060")
    placement = fit.place([owner, laptop])                     # the senses on the laptop: RAM for the night
    request = fit.request([owner, laptop], placement)
    assert request["path"] == "offload" and request["brain_card"]["name"] == "GeForce GTX 1080"
    where = {k: v for k, v in fit._where(request).items() if k != "roles"}
    roles = fit._where(request)["roles"]
    row = fit._count(fit.new_life("spark-donor"), "spark-donor", owner, [], [r for r in roles if r != "advisor"],
                     "8bit", True, **where)
    # fp32 masters and plain AdamW: the day lives in 128 GB; by night, with the self cortex as deep
    # as the workspace (docs/brain-anatomy.md), not one layer and its paired self-cortex layer fits
    # beside its whole language: its language's layers take turns too, and it never rests.
    assert row["path"] == "offload" and "AdamW (" in row["optimizer"] and row["lives"]
    assert row["night"]["mode"] == "partial" and row["night"]["layers"] and row["night"]["language"]
    assert row["night"]["language_total"] == 28                       # speech's 24 and reading's 4
    # With 144 GB the night trains more of both in turn, each workspace layer with the self cortex's
    # layer paired with it: its language takes turns too, so that every layer has trained within the
    # fewest nights (docs/local-test-report.md, issue 5); with the advisor whole beside it (by night
    # too: it is consulted at night as well) it would train less, so the advisor yields those nights.
    roomier = fit.parse_spec(OWNER.replace("128gb", "144gb"))
    more = {k: v for k, v in fit._where(fit.request([roomier, laptop], fit.place([roomier, laptop]))).items()
            if k != "roles"}
    partial = fit._count(fit.new_life("spark-donor"), "spark-donor", roomier, [],
                         [r for r in roles if r != "advisor"], "8bit", True, **more)
    beside = fit._count(fit.new_life("spark-donor"), "spark-donor", roomier, [], roles, "8bit", True, **more)
    assert partial["night"]["mode"] == "partial" and 0 < len(partial["night"]["layers"]) < 16
    assert partial["night"]["language_total"] == 28                   # more of each, for more room
    assert len(partial["night"]["layers"]) > len(row["night"]["layers"])
    assert len(partial["night"]["language"]) > len(row["night"]["language"])
    # (With its advisor whole beside it the night would train less: the advisor yields those nights.)
    assert beside["lives"] and beside["night"]["mode"] == "partial" and beside["night"]["advisor_yields"]
    assert len(beside["night"]["layers"]) == len(partial["night"]["layers"])
    assert row["speed"]["how"].startswith("estimated") and row["speed"]["moment"] > speed.TICK_SECONDS
    small = fit._count(fit.new_life("small-donor"), "small-donor", owner, [], [], "8bit", True, **where)
    assert small["fits"] and small["language"] and small["speed"]["moment"] < row["speed"]["moment"]
    on_cpu = speed.estimate_for("spark-donor", None, "cpu", owner.cpu)
    assert on_cpu.moment > row["speed"]["moment"]                              # the card is the faster
    text = "\n".join(fit._pace_lines({"path": "offload", "rows": [dict(partial, fits=True), small], "more_ram": [
        {"ram_gb": 256, "largest": dict(partial, fits=True)}]}, dict(partial, fits=True)))
    assert "the Godot world in lockstep" in text and "windows a 4 h night" in text
    assert "Faster, still understanding language: small-donor" in text and "With 256 GB of RAM: up to spark-donor" in text


# ------------------------------------------------------------------ ./hbp on the owner's machine
OWNER_GPUS = [{"name": "NVIDIA GeForce GTX 1080", "memory_gib": 8.0, "unified": False, "capability": "6.1"},
              {"name": "NVIDIA GeForce GTX 1070", "memory_gib": 8.0, "unified": False, "capability": "6.1"}]


def _owner_machine(monkeypatch):
    """This test's machine is the owner's: two Pascal cards, 128 GB, an AVX2 Xeon of 12 cores."""
    monkeypatch.setattr(hbp, "_nvidia_gpus", lambda: [dict(g) for g in OWNER_GPUS])
    monkeypatch.setattr(hbp, "machine_resources", lambda: {
        "host": "owner", "cores": 24, "memory_gib": 128.0, "gpus": [dict(g) for g in OWNER_GPUS], "docker": True,
        "cpu": fit._cpu_spec("12x2.7avx2")})
    monkeypatch.setattr(hbp.socket, "gethostname", lambda: "owner")


def test_setup_all_on_the_owners_machine_pins_each_part_to_its_card(tmp_path, monkeypatch, capsys):
    pytest.importorskip("yaml")
    import test_wiring

    _owner_machine(monkeypatch)
    code, _ = _run(tmp_path, monkeypatch, "setup", "all", "--yes", "--no-build", "--gpu", "--owner-uid", "1000",
                   "--owner-name", "Kari", "--anchors", "", "--preset", "small-donor")
    assert code == 0
    home = tmp_path / "hbp"
    plan = json.loads((home / "placement.json").read_text())
    assert plan["brain"] == {"machine": "owner", "mode": "offload", "card": "0", "cards": ["0", "1"], "image": "pascal"}
    assert plan["roles"]["world"]["card"] == "1" and plan["roles"]["senses"]["card"] == "cpu"
    assert plan["pace"] == "lockstep" and plan["roles"]["teacher"] is None and plan["preset"] == "small-donor"
    assert "it lives in this machine's RAM (offload" in capsys.readouterr().out
    cfg = hbp.load(home)
    assert hbp.image_tag(cfg) == "pascal" and hbp.brain_on_host(cfg) == "offload" and "placement" not in json.loads(
        (home / "hbp.json").read_text())
    files = [p.name for p in hbp.compose_files(dict(cfg, _home=str(home)))]
    assert "compose.cards.yaml" in files and "compose.gpu.yaml" not in files and "compose.life-gpu.yaml" not in files
    deployed = test_wiring.render(cfg, home)
    services = deployed["services"]

    def card(name):
        return services[name]["deploy"]["resources"]["reservations"]["devices"][0]["device_ids"]

    assert card("life") == ["0", "1"] and card("world") == ["1"]               # the 1070 the brain's by night
    assert services["life"]["environment"]["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"
    assert "graphics" in services["world"]["deploy"]["resources"]["reservations"]["devices"][0]["capabilities"]
    assert services["life"]["image"] == "hbp:pascal"
    life = (home / "life.env").read_text()
    assert "--compute offload:cuda:0,cuda:1" in life and "--lockstep" in life and "--preset small-donor" in life
    env = (home / "compose.env").read_text()
    assert "--pace lockstep" in env and "--quality medium" in env and "--rest-render" in env
    assert hbp.images_for(cfg)[:2] == ["hbp:pascal", "hbp-world:pascal"]


def test_the_brain_on_the_cpu_alone_runs_from_the_cpu_image_with_no_card(tmp_path, monkeypatch):
    _owner_machine(monkeypatch)
    home = tmp_path / "hbp"
    cfg = _cfg("all", spark={"address": "owner"})
    result = {"machines": [m.as_dict() for m in [fit.parse_spec(OWNER)]],
              "placement": fit.place([fit.parse_spec(OWNER)]).as_dict()}
    plan = hbp.placement_from_fit(result, "small-donor", mode="cpu")
    assert plan["brain"] == {"machine": "owner", "mode": "cpu", "card": "cpu"}
    hbp.save_placement(home, plan)
    cfg["placement"] = hbp.load_placement(home)
    hbp.render(cfg, home)
    assert hbp.image_tag(cfg) == "cpu" and hbp.life_gpu(cfg) == ""
    overlay = json.loads((home / "compose.cards.yaml").read_text().split("\n", 1)[1])
    assert "life" not in overlay["services"] and overlay["services"]["world"]["deploy"]
    assert "--compute cpu" in (home / "life.env").read_text()
    assert "hbp:pascal" not in hbp.images_for(cfg)                            # no part on a Pascal card here


def test_fit_measure_times_each_path_in_its_image(monkeypatch):
    _owner_machine(monkeypatch)
    ways = hbp.measure_paths(hbp.machine_resources())
    assert [(w["path"], w["tag"], w["card"]) for w in ways] == [
        ("cpu", "cpu", None), ("offload:cuda:0", "pascal", 0), ("offload:cuda:0", "pascal", 1)]
    cfg = _cfg("all")
    command, _ = hbp.measure_command(cfg, hbp.Docker(dry=True), ways[1], "small-donor")
    assert command[:3] == ["docker", "run", "--rm"] and "--gpus" in command and "device=0" in command
    assert command[command.index("hbp:pascal") + 1:][:6] == ["run", "python", "-m", "brain.growth", "speed",
                                                             "--preset"]
    assert "--tune" in command
    measured = [{"label": "cpu", "card": None, **speed.Speed("cpu", 2.5, 15.0, "measured").as_dict()},
                {"label": "offload on card 0", "card": 0, **speed.Speed("offload:cuda:0", 0.4, 3.0, "measured").as_dict()},
                {"label": "offload on card 1", "card": 1, "error": "RuntimeError: no kernel image"}]
    text = "\n".join(hbp.measured_lines(measured))
    assert "offload on card 0: 0.40 s a moment" in text and "<- fastest" in text and "did not run" in text


def test_fit_apply_writes_the_placement_plan(tmp_path, monkeypatch, capsys):
    _owner_machine(monkeypatch)
    home = tmp_path / "hbp"
    monkeypatch.setenv("HBP_HOME", str(home))
    cfg = _cfg("all", spark={"address": "owner"})
    hbp.save(cfg, home)
    owner = fit.parse_spec(OWNER)
    owner.source = "here"
    result = {"machines": [owner.as_dict()], "placement": fit.place([owner]).as_dict(), "sizes": {},
              "apply": {"preset": "small-donor", "changes": [], "commands": []}}
    args = SimpleNamespace(json=False, yes=True, path="")
    assert hbp.fit_apply(hbp.load(home), home, result, "small-donor", args)
    plan = hbp.load_placement(home)
    assert plan["brain"]["mode"] == "offload" and plan["preset"] == "small-donor"
    assert "writes where each part runs" in capsys.readouterr().out
    assert not hbp.fit_apply(hbp.load(home), home, result, "small-donor", args)     # nothing new to write


# ------------------------------------------------------------------ its infancy on a rented GPU
def test_a_newborns_infancy_goes_to_a_rented_gpu_and_only_its_infancy_runs_there(tmp_path, monkeypatch):
    from brain import trip

    command = trip.infancy_command(6, "--preset small-donor --modalities text,scene --accelerated-days 2")
    assert command[1:5] == ["run_life.py", "--world", "inprocess", "--checkpoint"]
    words = " ".join(command)
    assert words.endswith("--accelerated-days 6 --grow-when now --only-grow")       # its own days win
    said = []
    record = SimpleNamespace(event=lambda kind, data: said.append((kind, data)))
    assert trip.infancy("me@gpu", command, record=record, run=lambda words: 0, log=lambda _: None) == 0
    assert [d.get("phase") for _, d in said] == ["infancy", "infancy"] and said[-1][1]["exit"] == 0
    # ./hbp trip out --infancy asks the rented machine for an infancy, not a training stretch.
    args = SimpleNamespace(host="me@gpu", infancy=True, days=6)
    assert hbp.arrive_words(args, None) == ["--pack", "pack", "--host", "me@gpu", "--infancy", "--days", "6"]
    assert "--infancy" not in hbp.arrive_words(SimpleNamespace(host="me@gpu", infancy=False, days=2), None)
    home = tmp_path / "hbp-trip" / "settings"
    pack = tmp_path / "hbp-trip" / "pack"
    (pack / "settings").mkdir(parents=True)
    cfg = hbp.defaults()
    cfg["roles"] = ["spark"]
    cfg["owner"].update(name="Kari")
    (pack / "settings" / "hbp.json").write_text(json.dumps(hbp.trip_settings(cfg)))
    monkeypatch.setenv("HBP_HOME", str(home))
    monkeypatch.setattr(hbp, "owner_ids", lambda: (1000, 1000))
    ran = []
    real = hbp.Docker.__init__

    def recording(self, dry=False, verbose=False):
        real(self, dry=True, verbose=False)
        ran.append(self)

    monkeypatch.setattr(hbp.Docker, "__init__", recording)
    monkeypatch.setattr(hbp, "build", lambda cfg, docker, roles, **kw: docker.ran.append(["build", *roles]))
    assert hbp.main(["trip", "arrive", "--pack", "pack", "--host", "me@gpu", "--infancy", "--days", "6"]) == 0
    words = [" ".join(c) for d in ran for c in d.ran]
    assert any("brain.trip infancy --host me@gpu --days 6" in w for w in words)
    assert not any("brain.trip stretch" in w for w in words)


# ------------------------------------------------------------------ how fast it learns
def test_fit_says_how_fast_each_brain_learns_on_each_path():
    owner = fit.parse_spec(OWNER)
    placement = fit.place([owner])
    request = fit.request([owner], placement)
    assert len(request["night_cards"]) == 1 and request["night_cards"][0]["name"] == "GeForce GTX 1070"
    where = fit._where(request)
    rows = [fit._count(fit.new_life(name), name, owner, [], where["roles"], "8bit", True,
                       **{k: v for k, v in where.items() if k != "roles"}) for name in ("small-donor", "spark-donor")]
    learning = {b["preset"]: {p["label"]: p for p in b["paths"]} for b in fit._learning(request, rows, owner, where)}
    small = learning["small-donor"]
    assert list(small) == ["the CPU alone", "offload: GTX 1080", "offload, by night: GTX 1080 + GTX 1070",
                           "a rented H100 (a trip)"]
    for p in small.values():
        assert 0 < p["day"] <= 1.0 and p["infancy"] > 0 and p["night"] > 0 and p["how"].startswith("estimated")
    # The card learns faster than the CPU, a rented GPU fastest of all; by day it lives at most in real time.
    assert small["the CPU alone"]["infancy"] < small["offload: GTX 1080"]["infancy"] < \
        small["a rented H100 (a trip)"]["infancy"]
    assert small["a rented H100 (a trip)"]["day"] == 1.0 and small["the CPU alone"]["day"] < 1.0
    text = "\n".join(fit.learning_lines(fit._learning(request, rows, owner, where)))
    assert "How fast it learns" in text and "spark-donor:" in text and "[estimated]" in text
    # A trip's table says its speeds too: the brain resident on the rented card, in bf16.
    trip = fit.place([fit.parse_spec("cloud:h100-80gb")])
    assert trip.trip
    rented = fit._count(fit.new_life("small-donor"), "small-donor", fit.parse_spec("cloud:h100-80gb"), [], [],
                        "8bit", False, path="")
    assert rented["speed"]["path"] == "trip" and rented["speed"]["moment"] < speed.TICK_SECONDS
