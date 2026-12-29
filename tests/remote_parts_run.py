"""One process of ``tests/test_remote_parts.py``:
``python tests/remote_parts_run.py RANK DOOR_PORT STORE_PORT OUT REGISTRY``.

Rank 1 is a core shard: it serves until told to stop. Rank 0 is the Spark: a tiny brain whose
language is a donor's, trained one step on one process (the reference), then the same brain cut
across this process's stand-in cards and the shard: the workspace's later layers on the shard as
before (``pipeline.py``), and beside them a region (the hippocampus), three of speech's donor layers,
one of reading's (its slow copy with it) and one of the self cortex's (``remote.py``); two regions
and a layer of speech's on a second stand-in card here (``devicemap.py``). One media step on each, compared; then the split brain saved
whole and loaded on one process; then a perturbed split brain loaded back from that checkpoint by
name; then a living brain with the same parts on the shard by day, its moment and its words compared,
and its share brought home (from the shard, and from the checkpoint as when a shard is lost).
Both processes in float64 with plain AdamW (``core_night_run.exact``). It writes what it measured to
OUT as JSON.
"""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402
import core_pipeline_run as one  # noqa: E402
from core_night_run import exact, tick  # noqa: E402

torch.set_num_threads(int(os.environ.get("HBP_CORE_TEST_THREADS") or 1))

#: A tiny made-up donor of hybrid blocks (``tests/test_cpu_life.py``'s shape): six layers, three of
#: linear attention to one of full attention.
ARCH = {"shape": {"hidden": 64, "intermediate": 128, "heads": 4, "kv_heads": 2, "head_dim": 16, "rotary_dim": 4,
                  "rope_theta": 10000.0, "eps": 1e-6, "attention_bias": False, "linear_k_heads": 2,
                  "linear_v_heads": 4, "linear_k_dim": 8, "linear_v_dim": 8, "conv_kernel": 4},
        "layer_types": ["linear_attention"] * 3 + ["full_attention"] + ["linear_attention"] * 2,
        "vocab_size": 256, "tie": True}

#: Where the split brain's parts are: the shard (``rank:1``) and a second stand-in card here.
ASSIGN = {"hippocampus": "core1", "language_cortex.transformer.layers.1": "core1",
          "language_production.blocks.layers.3": "core1", "language_production.blocks.layers.4": "core1",
          "language_production.blocks.layers.5": "core1", "self_cortex.stack.layers.1": "core1",
          "basal_ganglia": "card1", "cerebellum": "card1", "language_production.blocks.layers.1": "card1"}
DEVICES = {"card0": "cpu", "card1": "cpu", "core1": "rank:1"}


def tiny():
    """``core_pipeline_run.tiny`` with its language a tiny donor's (speech's six hybrid layers, reading's
    two, the workspace's three and the self cortex's)."""
    from brain.regions import donor

    cfg = dataclasses.replace(one.tiny(), language_init="donor:tiny-test-donor", text_encoder_layers=2)
    cfg.donor_shape = donor.record(cfg, ARCH)
    return cfg


def device_map():
    """The split brain's map."""
    from brain.growth.stages import DeviceMap

    return DeviceMap(home="card0", devices=dict(DEVICES), assign=dict(ASSIGN))


def split_trainer(cfg, pipe, crossings: list):
    """The brain placed before its trainer is made, the trainer adopted, the workspace's layers 1-2 and
    the map's parts sent to the shard."""
    from brain.brain import Brain
    from brain.curriculum import Curriculum
    from brain.regionparallel import devicemap, remote
    from brain.training import LifespanTrainer

    torch.manual_seed(0)
    model = Brain(cfg)
    model.visual_cortex.slot_attention.slot_log_sigma.data.fill_(-30.0)

    def mover(tensor, device, source, destination):
        crossings.append((source, destination))
        return tensor.to(device)

    placement = devicemap.place(model, device_map(), mover=mover)
    made = LifespanTrainer(model, cfg, torch.device("cpu"), total_steps=50, curriculum=Curriculum(cfg))
    made.curriculum.gates = lambda: {"grounding": 0.5}
    placement.adopt(made)
    pipe.install(made, [0, 1, 3])
    remote.attach(pipe, placement, made)
    return made, placement


def rank0(ports, out: Path, registry: Path) -> None:
    from brain.config import read_config_sidecar
    from brain.distributed.devices import Registry
    from brain.optim import adam_moments
    from brain.regionparallel import devicemap, remote
    from brain.regionparallel.pipeline import open_core

    cfg = tiny()
    reference = one.trainer(cfg)
    ref_grads = one.capture(reference)
    torch.manual_seed(5)
    ref_loss = float(reference.step("media", one.batch(cfg))["loss"])

    pipe = open_core(["core1"], "127.0.0.1", [], registry=Registry(registry), micro_batches=2,
                     allow_loopback=True, timeout=120, port=ports[0], store_port=ports[1], log=lambda _: None)
    crossings: list = []
    split, placement = split_trainer(tiny(), pipe, crossings)
    report = {"parts": sorted(p for _, p in pipe.parts.parts), "dtype": str(next(split.model.parameters()).dtype),
              "hollow": sorted({n.split(".")[0] for n, p in split.model.named_parameters() if p.device.type == "meta"}),
              "local_params": sum(p.numel() for p in split._trainable)}
    grads = one.capture(split, pipe)
    torch.manual_seed(5)
    loss = float(split.step("media", one.batch(cfg))["loss"])
    top: list = []
    worst, missing = one.compare(ref_grads, grads, top)
    after, ref_after = one.whole(split), one.whole(reference)
    report["step"] = {"loss": loss, "reference": ref_loss, "grads": worst, "missing": missing,
                      "count": len(grads), "shard_grads": sum(1 for k in grads if k.startswith(
                          ("hippocampus.", "language_cortex.transformer.layers.1.", "language_production.blocks.layers.3.",
                           "language_production.blocks.layers.4.", "language_production.blocks.layers.5.",
                           "self_cortex.stack.layers.1."))),
                      "weights": one.largest_change(ref_after, after),
                      "target": one.largest_change(one.slow_copy(ref_after), one.slow_copy(after)),
                      "lr": max(g["lr"] for g in reference.optimizer.param_groups),
                      "trips": sum(pipe.parts.trips.values()), "crossings": len(crossings),
                      "names": sorted(set(ref_after) ^ set(after)), "top": top}

    # Saved whole: one brain by name, loads on one process.
    path = out.with_suffix(".pt")
    saved_state = {k: v.clone() for k, v in one.whole(split).items()}
    assert split.save(path)["saved"]
    loaded = one.trainer(read_config_sidecar(path))
    loaded.load(path)
    report["loaded_weights"] = one.largest_change(saved_state, one.whole(loaded))
    report["loaded_names"] = sorted(set(saved_state) ^ set(one.whole(loaded)))
    names = {id(p): n for n, p in loaded.model.named_parameters()}
    moments = {names[id(p)]: adam_moments(s)[0] for p, s in loaded.optimizer.state.items() if id(p) in names}
    model, _, optimizer, whole_names = pipe.whole_state(split)
    flat = [n for group in whole_names for n in group]
    split_moments = {flat[i]: adam_moments(s)[0] for i, s in optimizer["state"].items()
                     if not flat[i].startswith("narrative.")}
    report["loaded_moments"] = one.compare(split_moments, moments)

    # Loaded back by name into the split brain after its weights were disturbed, here and there.
    with torch.no_grad():
        for param in split._trainable:
            param.add_(1.0)
    pipe.parts.trips.clear()
    split.load(path)
    report["reloaded_weights"] = one.largest_change(saved_state, one.whole(split))

    # By day: a living brain with the same parts on the shard, no gradient; a moment and its words.
    from brain.brain import Brain

    torch.manual_seed(0)
    whole_living = Brain(cfg)
    whole_living.load_state_dict({k: v for k, v in saved_state.items() if not k.startswith("target.")})
    torch.manual_seed(0)
    living = Brain(cfg)
    living.load_state_dict(whole_living.state_dict())
    day = devicemap.place(living, device_map())
    pipe.parts.trips.clear()
    remote.attach(pipe, day, space=remote.LIVING)
    moment_whole, moment_split = tick(whole_living, cfg), tick(living, cfg)
    report["day_moment"] = max(float((moment_whole[k] - moment_split[k]).abs().max()) for k in moment_whole)
    report["day_trips"] = sum(pipe.parts.trips.values())
    state = torch.randn(2, cfg.model_dim, generator=torch.Generator().manual_seed(3)).double()
    with torch.no_grad():
        said_whole = whole_living.speak(state, max_len=6, greedy=True)
        said_split = living.speak(state, max_len=6, greedy=True)
    report["day_words"] = bool(torch.equal(said_whole, said_split))

    # The morning: the living copy's share comes home whole from the shard; or, its shard lost, from the
    # checkpoint the night started from and the buffers kept when it went.
    report["home_came"] = pipe.parts.bring_home(remote.LIVING, torch.device("cpu"))
    report["home_hollow"] = sum(1 for p in living.parameters() if p.device.type == "meta")
    back = tick(living, cfg)
    report["home_moment"] = max(float((moment_whole[k] - back[k]).abs().max()) for k in moment_whole)
    torch.manual_seed(0)
    lost = Brain(cfg)
    lost.load_state_dict(whole_living.state_dict())
    remote.attach(pipe, devicemap.place(lost, device_map()), space=remote.LIVING)
    report["restored_came"] = pipe.parts.restore_home(remote.LIVING, torch.device("cpu"), path)
    again = tick(lost, cfg)
    report["restored_moment"] = max(float((moment_whole[k] - again[k]).abs().max()) for k in moment_whole)
    pipe.stop()
    dist.destroy_process_group()
    out.write_text(json.dumps(report))


def rank1(ports, code: Path) -> None:
    from brain.regionparallel.pipeline import run_shard

    run_shard(code.read_text().strip(), "127.0.0.1", "127.0.0.1", [], allow_loopback=True,
              port=ports[0], log=lambda _: None)


if __name__ == "__main__":
    rank, ports, out, registry = int(sys.argv[1]), (int(sys.argv[2]), int(sys.argv[3])), \
        Path(sys.argv[4]), Path(sys.argv[5])
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    exact()
    if rank == 0:
        rank0(ports, out, registry)
    else:
        rank1(ports, registry.with_suffix(".code"))
