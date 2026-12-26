"""One process of ``tests/test_core_pipeline.py``:
``python tests/core_pipeline_run.py RANK DOOR_PORT STORE_PORT OUT REGISTRY``.

Rank 1 is a core shard: it serves until told to stop. Rank 0 is the Spark: it runs a media
step of a tiny brain on one process (the reference), the same step with the workspace's
later layers on rank 1, then grows both the same way (one layer deeper, 64 units wider),
re-partitions, and steps again; then saves the pipelined brain whole and loads it on one
process; then takes one more step from the same weights once for each fault the test makes on
purpose on the shard (``core_night_run.faults``). It writes what it measured to OUT as JSON.

Both processes run in float64 with plain AdamW, as ``tests/core_night_run.py`` does (``exact``).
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
# Float64 as the night's test runs it, and the faults made on purpose.
from core_night_run import exact, faults  # noqa: E402

torch.set_num_threads(int(os.environ.get("HBP_CORE_TEST_THREADS") or 1))

#: The faults (``core_night_run.FAULTS``) one step shows: the others need a growth on the
#: shard or a re-cut, which only a night does (``tests/test_core_night.py``). Each step starts
#: from the same weights, slow copy and moments (``sync``); the one that changes the gradients
#: goes last all the same, so nothing it leaves elsewhere in the trainer reaches another.
STEP_FAULTS = ("slow_copy_still", "no_gradient", "dropped_micro_batch")

ROWS, WINDOWS = 4, 3


def tiny():
    from brain.config import Config

    return dataclasses.replace(
        Config(),
        model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=3, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3, image_size=32,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", sequence_length=WINDOWS,
        negative_queue_size=64, warmup_steps=2, lifetime_experience_hours=1.0,
        dropout=0.0, visual_mask_ratio=0.0, audio_mask_ratio=0.0, grad_clip=0.5,
        use_8bit_optimizer=False)           # plain AdamW whatever is installed (core_night_run.tiny)


def batch(cfg):
    g = torch.Generator().manual_seed(1)
    return {
        "video": torch.rand(ROWS, WINDOWS, cfg.video_frames, 3, cfg.image_size, cfg.image_size, generator=g),
        "audio": torch.randn(ROWS, WINDOWS, cfg.audio_samples, generator=g) * 0.1,
        "text": torch.randint(1, 200, (ROWS, WINDOWS, cfg.text_tokens), generator=g),
        "sensors": torch.zeros(ROWS, WINDOWS, cfg.sensor_dim),
        "audio_present": torch.ones(ROWS, WINDOWS, dtype=torch.bool),
        "text_present": torch.ones(ROWS, WINDOWS, dtype=torch.bool),
    }


def trainer(cfg):
    from brain.brain import Brain
    from brain.curriculum import Curriculum
    from brain.training import LifespanTrainer

    torch.manual_seed(0)
    model = Brain(cfg)
    model.visual_cortex.slot_attention.slot_log_sigma.data.fill_(-30.0)   # no slot noise
    made = LifespanTrainer(model, cfg, torch.device("cpu"), total_steps=50, curriculum=Curriculum(cfg))
    made.curriculum.gates = lambda: {"grounding": 0.5}
    return made


def capture(made, pipe=None):
    """Every gradient by name at the moment of the step (after the global clip)."""
    grads = {}
    original = made.optimizer.step

    def step(*args, **kwargs):
        for group, names in zip(made.optimizer.param_groups, made._group_names):
            for param, name in zip(group["params"], names):
                if param.grad is not None:
                    grads[name] = param.grad.detach().clone()
        return original(*args, **kwargs)

    made.optimizer.step = step
    if pipe is not None:
        stepping = pipe.step

        def shard_step(coefficient, *args, **kwargs):
            # As the shard will apply the global clip: the gradients it steps with.
            grads.update({k: v * min(coefficient, 1.0) for k, v in pipe.gradients().items()})
            return stepping(coefficient, *args, **kwargs)

        pipe.step = shard_step
    return grads


def compare(a, b, top=None):
    """The largest difference relative to the largest value on either side (a gradient
    that is itself a near-cancellation of large terms is compared at the scale of the
    gradient, not of its own rounding), and names on one side only."""
    common = set(a) & set(b)
    scale = max((float(a[n].double().abs().max()) for n in common if a[n].numel()), default=0.0) + 1e-12
    worst, missing, rows = 0.0, sorted(set(a) ^ set(b)), []
    for name in common:
        error = float((a[name].double() - b[name].double()).abs().max()) / scale
        rows.append((error, name))
        worst = max(worst, error)
    if top is not None:
        top.extend(sorted(rows, reverse=True)[:3])
    return worst, missing


def largest_change(a, b) -> float:
    return max((float((a[n].double() - b[n].double()).abs().max()) for n in set(a) & set(b) if a[n].numel()),
               default=0.0)


def slow_copy(state) -> dict:
    """The slow copy's part of ``whole``: it moves a 1 - momentum share of a step, so it is
    compared apart, at its own scale."""
    return {k: v for k, v in state.items() if k.startswith("target.")}


def sync(reference, split) -> None:
    reference.model.load_state_dict(split.model.state_dict())
    reference.target.load_state_dict(split.target.state_dict())
    reference.narrative.load_state_dict(split.narrative.state_dict())
    for mine, theirs in ((reference.model, split.model), (reference.narrative, split.narrative)):
        params = dict(theirs.named_parameters())
        for name, param in mine.named_parameters():
            state = split.optimizer.state.get(params[name])
            if state:
                reference.optimizer.state[param] = {k: v.clone() if torch.is_tensor(v) else v
                                                    for k, v in state.items()}


def whole(made):
    pipe = getattr(made, "core_pipeline", None)
    if pipe is None:
        return {**made.model.state_dict(), **{f"target.{k}": v for k, v in made.target.state_dict().items()}}
    model, target, _, _ = pipe.whole_state(made)
    return {**model, **{f"target.{k}": v for k, v in target.items()}}


def rank0(ports, out: Path, registry: Path) -> None:
    from brain.distributed.devices import Registry
    from brain.growth import ops
    from brain.regionparallel.pipeline import start_core

    cfg = tiny()
    reference = trainer(cfg)
    ref_grads = capture(reference)
    torch.manual_seed(5)
    ref_loss = float(reference.step("media", batch(cfg))["loss"])

    # The shard is admitted over TLS-PSK as an enrolled device, then the group starts on the
    # (here: loopback) link and every process proves the session's token.
    split = trainer(tiny())
    pipe = start_core(split, ["core1"], "127.0.0.1", [], registry=Registry(registry), micro_batches=2,
                      bounds=[0, 1, 3], allow_loopback=True, timeout=120, port=ports[0],
                      store_port=ports[1], log=lambda _: None)
    report = {"bounds": pipe.bounds, "local_layers": len(split.model.prefrontal_cortex.workspace.layers)}
    grads = capture(split, pipe)
    torch.manual_seed(5)
    loss = float(split.step("media", batch(cfg))["loss"])
    worst, missing = compare(ref_grads, grads)
    after, ref_after = whole(split), whole(reference)
    report["before"] = {"loss": loss, "reference": ref_loss, "grads": worst, "missing": missing,
                        "count": len(grads), "shard_grads": sum(1 for k in grads if "workspace.layers.1." in k
                                                                or "workspace.layers.2." in k),
                        "weights": largest_change(ref_after, after), "sent": pipe.link.sent,
                        "target": largest_change(slow_copy(ref_after), slow_copy(after)),
                        "lr": max(g["lr"] for g in reference.optimizer.param_groups)}

    # Growth: the stack gathered back, grown as one machine grows it, then cut again.
    pipe.uninstall(split)
    report["gathered_layers"] = len(split.model.prefrontal_cortex.workspace.layers)
    report["gathered_weights"] = largest_change(whole(reference), whole(split))
    # One machine's float sums and the pipeline's differ in the last bits; start the growth
    # step from the same weights and moments, so what is compared is that step alone.
    sync(reference, split)
    pipe.install(split, [0, 1, 3])
    ops.deepen(reference)
    ops.widen(reference, units=64)
    grown = pipe.grow(split, ["deepen", "widen"], shares=[1.0, 1.0])
    report["grown"] = [g.detail for g in grown]
    report["bounds_after"] = pipe.bounds
    ref_grads.clear()
    grads = capture(split, pipe)
    torch.manual_seed(6)
    ref_loss = float(reference.step("media", batch(cfg))["loss"])
    torch.manual_seed(6)
    loss = float(split.step("media", batch(cfg))["loss"])
    worst, missing = compare(ref_grads, grads)
    report["after"] = {"loss": loss, "reference": ref_loss, "grads": worst, "missing": missing,
                       "count": len(grads), "weights": largest_change(whole(reference), whole(split)),
                       "target": largest_change(slow_copy(whole(reference)), slow_copy(whole(split))),
                       "lr": max(g["lr"] for g in reference.optimizer.param_groups)}

    # Saved whole: loads on one machine, which carries on.
    path = out.with_suffix(".pt")
    split_saved = {k: v.clone() for k, v in whole(split).items()}
    assert split.save(path)["saved"]
    from brain.config import read_config_sidecar

    loaded = trainer(read_config_sidecar(path))
    loaded.load(path)
    report["loaded_layers"] = len(loaded.model.prefrontal_cortex.workspace.layers)
    report["loaded_weights"] = largest_change(split_saved, whole(loaded))
    names = {id(p): n for n, p in loaded.model.named_parameters()}
    ref_names = {id(p): n for n, p in reference.model.named_parameters()}
    from brain.optim import adam_moments          # the first moment, whichever optimizer backend

    ref_moments = {ref_names[id(p)]: adam_moments(s)[0] for p, s in reference.optimizer.state.items()
                   if id(p) in ref_names}
    moments = {names[id(p)]: adam_moments(s)[0] for p, s in loaded.optimizer.state.items() if id(p) in names}
    split_moments = {}
    model, _, optimizer, names_whole = pipe.whole_state(split)
    flat = [n for group in names_whole for n in group]
    for index, state in optimizer["state"].items():
        if not flat[index].startswith("narrative."):          # the model's own, as loaded below
            split_moments[flat[index]] = adam_moments(state)[0]
    report["loaded_moments"] = compare(split_moments, moments)
    del ref_moments
    torch.manual_seed(7)
    report["loaded_step"] = float(loaded.step("media", batch(cfg))["loss"])
    report["dtype"] = str(next(split.model.parameters()).dtype)

    # One step more from the same weights and moments, once for each fault made on purpose on
    # the shard while OUT's folder's ``fault`` names it, compared as the honest steps were.
    report["faults"] = {}
    fault_file = out.parent / "fault"
    for fault in STEP_FAULTS:
        bounds = list(pipe.bounds)
        pipe.uninstall(split)
        sync(reference, split)
        pipe.install(split, bounds)                    # a new stage on the shard: its faults are new
        ref_grads.clear()
        grads = capture(split, pipe)
        fault_file.write_text(fault)
        torch.manual_seed(8)
        ref_loss = float(reference.step("media", batch(cfg))["loss"])
        torch.manual_seed(8)
        loss = float(split.step("media", batch(cfg))["loss"])
        theirs, mine = whole(reference), whole(split)
        # Only now, when the shard has answered (``whole`` gathers its stage): its step is not
        # answered, and it may not have read the fault yet.
        fault_file.unlink()
        worst, missing = compare(ref_grads, grads)
        report["faults"][fault] = {"loss": abs(loss - ref_loss) / abs(ref_loss), "grads": worst,
                                   "missing": missing, "weights": largest_change(theirs, mine),
                                   "target": largest_change(slow_copy(theirs), slow_copy(mine)),
                                   "lr": max(g["lr"] for g in reference.optimizer.param_groups)}
    pipe.stop()
    dist.destroy_process_group()
    out.write_text(json.dumps(report))


def rank1(ports, code: Path, folder: Path) -> None:
    from brain.regionparallel.pipeline import run_shard

    faults(folder)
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
        rank1(ports, registry.with_suffix(".code"), out.parent)
