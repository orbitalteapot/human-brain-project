"""One process of ``tests/test_core_night.py``:
``python tests/core_night_run.py ROLE DOOR_PORT STORE_PORT FOLDER [SHARD_PID]``.

``shard``: a core shard service (``run_shard(forever=True)``): it waits at the Spark's door,
serves each night it is admitted to, and waits again, until it is killed.

``spark``: the Spark. It makes a tiny brain and its corpora, then lives the same night twice
from the same checkpoint — on one process (the reference) and with the workspace's later
layers on the shard (``lifecore.open_night``: admitted, measured, cut, the brain built with
only the Spark's stage, each stage given its part of the checkpoint by name) — and writes
what both did to ``FOLDER/report.json``:

* the night: relive (the day's moments through the workspace), consolidate (text steps,
  undo points), connect (moments, pathways formed and measured) and tune with the owner's
  growth plan (one layer deeper on the last stage, wider on every stage, both trained as
  moments, settled, then the stages cut again so a layer moves to the Spark);
* the saved checkpoints (whole, by name) compared, and the living brain's next moment
  after taking each;
* an undo point held across the shard and restored (a round that forgot);
* the same night lived again on the shard, from the same checkpoint, once for each of the
  faults the test makes on purpose (``FAULTS``), and measured as the honest one was;
* then the shard is killed in the middle of a second night: the night is abandoned, the
  checkpoint is not touched, and the next night trains on this Spark alone (the brain fits)
  or waits (the owner's limit says it does not).

Both processes run in float64 (``exact``), and the brain trains with plain AdamW whatever
optimizer is installed, so what is compared is the night, not the CPU's last bits.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import gc
import hashlib
import json
import os
import signal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import torch  # noqa: E402

#: One intra-op thread, as every test process has (``tests/conftest.py``);
#: ``HBP_CORE_TEST_THREADS`` sets another, to see that the comparison does not depend on it.
torch.set_num_threads(int(os.environ.get("HBP_CORE_TEST_THREADS") or 1))


def exact() -> None:
    """This process in float64, every part of the brain (``HBP_CORE_TEST_PRECISION``:
    ``islands`` keeps what the brain computes in float32 whatever its weights, ``float32`` is
    the brain's own fp32: both only to measure what they leave).

    What the test compares is sums of float terms against the same terms summed in another
    order (two micro-batches on two machines, one batch on one), carried through a whole
    night of training, and Adam turns the last bits of a gradient near its epsilon (a layer
    the night grew starts at zero) into a share of a whole step. Which last bits a sum gets
    is the CPU's: the CPU wheel of torch picks its BLAS (MKL) and vectorized kernels by what
    the CPU has. So in float32 the same night ended 4.8e-7 apart here, 3.8e-6 with
    bitsandbytes installed, and 1.34e-5 apart on one of GitHub's runners, which installs it.

    Float64 makes every sum about 2**29 times finer, but only where it reaches: the brain
    keeps its RMS norms, its losses and some running statistics in float32 on purpose, for
    bf16 weights (``.float()``, ``brain/nn.py``; the self-system's running statistics, pinned
    to float32, ``brain/selfhood``), and a value at the edge of a float32 step lands on one
    side of it on one machine and on the other side on the other; with those islands a float64
    night still ended 1.9e-11 apart with AVX-512 and 3e-8 apart with none. So here they
    are float64 too: ``.float()`` narrows to float32 and never below it, which in a float64
    brain means it keeps float64, and the pinned running statistics follow the weights. The
    nights then end about 1e-14 apart, whatever the CPU's SIMD, its BLAS or its threads
    (``tests/test_core_night.py`` has the measurements).

    The brain's "fp32" weights are float64 (``Config.torch_dtype``), and so is every tensor
    made without a dtype (``torch.set_default_dtype``): the media, the slow copy, the moments.
    Nothing a computation does changes, only its precision: the faults the test makes on
    purpose are caught as they would be in float32, by far wider margins."""
    precision = os.environ.get("HBP_CORE_TEST_PRECISION") or "float64"
    if precision == "float32":
        return
    from brain import config

    torch.set_default_dtype(torch.float64)
    config.PARAM_DTYPES["fp32"] = torch.float64
    if precision == "islands":
        return
    from torch import nn

    from brain.selfhood import introspection, system

    narrow = torch.Tensor.float

    def at_least_float32(self, memory_format=torch.preserve_format):
        return self if self.dtype == torch.float64 else narrow(self, memory_format=memory_format)

    torch.Tensor.float = at_least_float32
    for pinned in (introspection.RunningStandardiser, system.SelfSystem):
        pinned._apply = nn.Module._apply             # their statistics follow the weights' dtype


#: The faults the test makes on purpose, each in the shard's process and only while the
#: Spark's ``FOLDER/fault`` names it (``faults``): nothing shipped is changed.
#: ``HBP_CORE_TEST_FAULTS``: only these (comma-separated); a name not here, such as ``none``,
#: lives the honest night again, which measures the honest night's floor.
FAULTS = {
    "no_gradient": "the shard's stage gets no gradient for one step (its first)",
    "dropped_micro_batch": "one micro-batch is dropped (the last, in the first backward through the shard)",
    "slow_copy_still": "the shard's slow copy is not updated",
    "units_not_copied": "a growth's new units on the shard are not copies of their parents (only their noise)",
    "moments_left_behind": "the re-cut moves a layer from the shard without its optimizer moments",
}


def faults(folder: Path) -> None:
    """Break the shard's stage (``brain.regionparallel.pipeline.Stage``) in this process, in the
    way ``FOLDER/fault`` names, while it does; each fault that happens once happens once a stage."""
    from brain.regionparallel import pipeline

    stage = pipeline.Stage
    step, backward, grow, give = stage.step, stage.backward, stage.grow, stage.give

    def now(name: str) -> bool:
        try:
            return (folder / "fault").read_text().strip() == name
        except OSError:
            return False

    def first(self, name: str) -> bool:
        done = self.__dict__.setdefault("faulted", set())
        if not now(name) or name in done:
            return False
        done.add(name)
        return True

    def faulty_step(self, coefficient, momentum, rates):
        if first(self, "no_gradient"):
            for param in self.params():
                param.grad = None                    # what came back never reached the optimizer
        held = ([t.detach().clone() for t in self.target.parameters()] if now("slow_copy_still") else None)
        step(self, coefficient, momentum, rates)
        if held is not None:
            with torch.no_grad():
                for target, kept in zip(self.target.parameters(), held):
                    target.copy_(kept)

    def faulty_backward(self, link, header):
        if first(self, "dropped_micro_batch"):
            kept = self.calls[header[1]]
            x, out = kept[-1]
            kept[-1] = (x, out.detach())             # its gradient reaches neither layers nor input
        backward(self, link, header)

    def faulty_grow(self, ident, kind, units=0, seed=0, noise=1e-2):
        count = grow(self, ident, kind, units, seed, noise)
        if kind == pipeline.WIDEN and now("units_not_copied"):
            widening = self.growths[ident]["widening"]
            with torch.no_grad():
                for ffn, rows in zip(widening.ffns, widening.rows_of):
                    ffn.extra.gate_proj.weight.sub_(ffn.gate_proj.weight.index_select(0, rows))
                    ffn.extra.up_proj.weight.sub_(ffn.up_proj.weight.index_select(0, rows))
        return count

    def faulty_give(self, count, side):
        blob = give(self, count, side)
        if now("moments_left_behind"):
            blob["moments"] = {}
        return blob

    stage.step, stage.backward, stage.grow, stage.give = faulty_step, faulty_backward, faulty_grow, faulty_give


ROWS, WINDOWS = 4, 3
TOLD = ("What is a zebra?\nA zebra is a wild horse of Africa with black and white stripes.\n\n"
        "Why is the sky blue?\nSunlight scatters off the air, and blue light scatters the most.\n\n")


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
        learning_rate=1e-3, episodic_capacity=200,
        # Plain AdamW on both sides whatever is installed: an 8-bit optimizer (bitsandbytes,
        # which GitHub's runners install from requirements.txt) keeps its moments quantized in
        # blocks, and a moment at the edge of a level lands on one level on one side and the
        # next on the other; nor does it take float64 weights.
        use_8bit_optimizer=False)


def media(cfg, seed: int):
    g = torch.Generator().manual_seed(seed)
    return {
        "video": torch.rand(ROWS, WINDOWS, cfg.video_frames, 3, cfg.image_size, cfg.image_size, generator=g),
        "audio": torch.randn(ROWS, WINDOWS, cfg.audio_samples, generator=g) * 0.1,
        "text": torch.randint(1, 200, (ROWS, WINDOWS, cfg.text_tokens), generator=g),
        "sensors": torch.zeros(ROWS, WINDOWS, cfg.sensor_dim),
        "audio_present": torch.ones(ROWS, WINDOWS, dtype=torch.bool),
        "text_present": torch.ones(ROWS, WINDOWS, dtype=torch.bool),
    }


class Day:
    """The day it lived, as the life's relive phase reads its recorder."""

    def __init__(self, cfg, stretches: int = 2):
        self.cfg = cfg
        self.stretches = [(i, [None], 0.0) for i in range(stretches)]

    def __len__(self):
        return len(self.stretches) * WINDOWS

    def batches(self, rows: int = 4):
        for index, _, _ in self.stretches:
            yield media(self.cfg, 100 + index)

    def clear(self):
        pass


class Clock:
    """The house's clock, stopped at 01:05: every phase gets the same minutes in both runs."""

    def __call__(self):
        return dt.datetime(2026, 12, 25, 1, 5)


def trainer_of(cfg, model):
    from brain.curriculum import Curriculum
    from brain.training import LifespanTrainer

    model.visual_cortex.slot_attention.slot_log_sigma.data.fill_(-30.0)   # no slot noise
    made = LifespanTrainer(model, cfg, torch.device("cpu"), total_steps=200, curriculum=Curriculum(cfg))
    made.curriculum.gates = lambda: {"grounding": 0.5, "reading": 1.0}
    return made


def ask_growth(checkpoint: Path, cfg) -> None:
    """The owner's plan (``./hbp grow``): one layer deeper and 64 units wider, both tonight."""
    from brain.growth.owner import OwnerPlan, Shape
    from brain.growth.ops import default_hidden

    hidden = default_hidden(cfg.model_dim)
    now = Shape(cfg.transformer_layers, hidden, cfg.episodic_capacity)
    target = Shape(cfg.transformer_layers + 1, hidden + 64, cfg.episodic_capacity)
    OwnerPlan(asked_at=0.0, start=dataclasses.asdict(now), target=dataclasses.asdict(target),
              per_night=2).save(checkpoint.with_name(checkpoint.name + ".growth.json"))


def night_phases(trainer, folder: Path, checkpoint: Path):
    from brain.agency.night import connect_phase, consolidate_phase, tonight, tune_phase
    from brain.agency.tuning import Tuner
    from brain.embodiment.night import relive_phase
    from brain.growth import measure

    journal, corpus = folder / "learned" / "journal.txt", folder / "text"
    common = dict(batch_size=4, max_forgetting=0.5, max_steps=3, eval_windows=4)
    began = tonight(journal)
    trainer.growth_measure = dict(batch=4, life_copy=True)
    tuner = Tuner()
    tuner.set_budget(measure(trainer, **trainer.growth_measure))
    phases = {
        "relive": relive_phase(trainer, Day(trainer.cfg)),
        "consolidate": consolidate_phase(trainer, journal, corpus, None, trainer.self_model, **common),
        "tune": tune_phase(trainer, journal, corpus, tuner, None, trainer.self_model, since=began,
                           measure=lambda: measure(trainer, **trainer.growth_measure),
                           checkpoint=checkpoint, **common),
    }
    connect = connect_phase(trainer, journal, corpus, since=began, evidence_batches=2, **common)
    if connect is not None:
        phases["connect"] = connect
    return phases


def numbers(report) -> dict:
    """What each phase measured, as numbers (the losses), to compare across the runs."""
    out = {}
    for phase in report.phases:
        name = phase["phase"]
        values = {k: v for k, v in (phase.get("report") or {}).items() if isinstance(v, (int, float))
                  and not isinstance(v, bool)}
        values["kept"] = float(bool(phase.get("kept")))
        out[name] = {"values": values, "summary": phase.get("summary", "")}
    return out


def relative(a: dict, b: dict) -> tuple:
    """The largest difference between ``a`` and ``b`` by name, relative to the largest value
    in ``a`` (in float64); where; and the names on one side only."""
    common = set(a) & set(b)
    scale = max((float(a[k].double().abs().max()) for k in common if a[k].numel()), default=0.0) + 1e-12
    worst, where = 0.0, ""
    for key in common:
        if a[key].shape != b[key].shape:
            return float("inf"), f"{key}: {tuple(a[key].shape)} vs {tuple(b[key].shape)}"
        if a[key].numel() and a[key].is_floating_point():
            error = float((a[key].double() - b[key].double()).abs().max()) / scale
            if error > worst:
                worst, where = error, key
    return worst, where, sorted(set(a) ^ set(b))[:5]


def moments(saved: dict) -> dict:
    """A checkpoint's optimizer moments by parameter name (its ``optimizer_names``):
    ``NAME:exp_avg``, ``NAME:exp_avg_sq``, ``NAME:step``."""
    flat = [name for group in saved.get("optimizer_names") or [] for name in group]
    out = {}
    for index, state in ((saved.get("optimizer") or {}).get("state") or {}).items():
        for kind, value in state.items():
            if torch.is_tensor(value) or isinstance(value, (int, float)):
                out[f"{flat[int(index)]}:{kind}"] = torch.as_tensor(value, dtype=torch.float64)
    return out


def moments_apart(a: dict, b: dict) -> tuple:
    """``relative`` for each kind of moment at its own scale (the second moment is a
    gradient's square), a moment on one side only counted as against zero there."""
    worst, where = 0.0, ""
    for kind in sorted({key.rsplit(":", 1)[1] for key in a}):
        mine = {k: v for k, v in a.items() if k.endswith(f":{kind}")}
        theirs = {k: v for k, v in b.items() if k.endswith(f":{kind}")}
        for key in set(mine) - set(theirs):
            theirs[key] = torch.zeros_like(mine[key])
        error, at, _ = relative(mine, {k: theirs[k] for k in mine})
        if error > worst:
            worst, where = error, at
    return worst, where, sorted(set(a) ^ set(b))[:5]


def losses_apart(a: dict, b: dict) -> tuple:
    """The largest relative difference between two nights' measured numbers (``numbers``),
    and where; a phase kept on one side and not the other counts as 1."""
    worst, where = 0.0, ""
    for phase, mine in a.items():
        theirs = (b.get(phase) or {}).get("values", {})
        for name, value in mine["values"].items():
            if name in ("seconds", "room_to_grow_gb", "layers_left"):
                continue                    # the time taken; the room is the machines'
            other = theirs.get(name)
            error = 1.0 if other is None else abs(other - value) / max(abs(value), 1e-6)
            if error > worst:
                worst, where = error, f"{phase}.{name}"
    return worst, where


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tick(model, cfg):
    """The living brain's next moment: one window perceived, in eval mode."""
    batch = media(cfg, 7)
    model.eval()
    with torch.no_grad():
        out = model.encode(video=batch["video"][:1, 0], audio=batch["audio"][:1, 0], text=batch["text"][:1, 0],
                           sensors=batch["sensors"][:1, 0], telemetry=torch.zeros(1, cfg.telemetry_dim),
                           drives=torch.zeros(1, cfg.drive_dim), age_fraction=torch.full((1, 1), 0.1),
                           language_gate=torch.ones(1, 1))
    return {k: v for k, v in out.items() if torch.is_tensor(v) and v.is_floating_point()}


def spark(ports, folder: Path, shard_pid: int) -> None:
    from synthetic import write_books

    from brain.agency.night import Window, run_night
    from brain.brain import Brain
    from brain.checkpoint import load_compatible
    from brain.config import read_config_sidecar
    from brain.distributed.devices import Registry
    from brain.embodiment.night import EMBODIED_PHASES
    from brain.growth import ops
    from brain.regionparallel import lifecore
    from brain.regionparallel.pipeline import WORKSPACE

    report = {}
    os.environ["HBP_CORE_SPOOL"] = str(folder / "spool")
    os.environ["HBP_SNAPSHOT_DIR"] = ""
    (folder / "learned").mkdir(exist_ok=True)
    (folder / "learned" / "journal.txt").write_text(TOLD * 3)
    (folder / "text").mkdir(exist_ok=True)
    write_books(folder / "text")
    cfg = tiny()
    torch.manual_seed(0)
    born = trainer_of(cfg, Brain(cfg))
    start = folder / "start.pt"
    assert born.save(start)["saved"]

    window, log = Window("01:00", "05:00"), (lambda line: None)

    def night(trainer, checkpoint):
        torch.manual_seed(3)
        out = run_night(night_phases(trainer, folder, checkpoint), window, order=EMBODIED_PHASES,
                        clock=Clock(), log=log)
        return out

    # ------------------------------------------------------------ on one machine
    reference_ckpt = folder / "reference.pt"
    for suffix in ("", ".self.json"):
        if (start.with_name(start.name + suffix)).exists():
            (reference_ckpt.with_name(reference_ckpt.name + suffix)).write_bytes(
                start.with_name(start.name + suffix).read_bytes())
    ask_growth(reference_ckpt, cfg)
    reference = trainer_of(read_config_sidecar(start), Brain(read_config_sidecar(start)))
    reference.load(start)
    journal = folder / "learned" / "journal.txt"
    marker = journal.with_name(journal.name + ".consolidated")
    if marker.exists():
        marker.unlink()
    ref_night = night(reference, reference_ckpt)
    assert reference.save(reference_ckpt)["saved"]
    if marker.exists():
        marker.unlink()                       # the second night consolidates the same journal

    # ------------------------------------------------------------ across two machines
    registry = folder / "devices.json"
    settings = lifecore.CoreSettings(shards=["core1"], link="127.0.0.1", networks=[], wait=60.0,
                                     port=ports[0], store_port=ports[1], allow_loopback=True,
                                     registry=registry, status=folder / "core.json", timeout=60.0,
                                     micro_batches=2)
    split_ckpt = folder / "split.pt"
    split_ckpt.write_bytes(start.read_bytes())
    ask_growth(split_ckpt, cfg)
    cfg_now = read_config_sidecar(start)
    core = lifecore.open_night(settings, cfg_now, torch.device("cpu"), life_copy=True, batch=4, log=log)
    report["decision"] = core.decision
    report["why"] = core.why
    report["bounds_at_start"] = list(core.bounds or [])
    split = core.trainer(lambda model: trainer_of(cfg_now, model))
    report["local_layers_at_start"] = len(split.model.prefrontal_cortex.workspace.layers)
    split.load(start)
    split.core_pipeline.shares = [1.0, 1.0]          # cut again evenly after growth: a layer moves
    pipe = split.core_pipeline
    split_night = night(split, split_ckpt)
    report["bounds_after"] = list(pipe.bounds or [])
    report["local_layers_after"] = len(split.model.prefrontal_cortex.workspace.layers)
    report["growths"] = [g.detail for g in getattr(split, "growths", [])]
    assert split.save(split_ckpt)["saved"]
    report["spooled_left"] = sorted(p.name for p in (folder / "spool").glob("*")) if (folder / "spool").exists() else []
    # An undo point across the shard: a round that forgot is undone there too.
    from brain.agency.sleep import _Snapshot

    before = {k: v.clone() for k, v in pipe.whole_state(split)[0].items()}
    point = _Snapshot(split)
    torch.manual_seed(9)
    split.step("media", media(split.cfg, 55))
    moved = relative(before, {k: v.clone() for k, v in pipe.whole_state(split)[0].items()})
    point.restore(split)
    restored = relative(before, pipe.whole_state(split)[0])
    report["undo"] = {"moved": moved[0], "restored": restored[0], "where": restored[1]}
    del point
    # Practice across the shard: it answers through the pipeline and learns from its answers;
    # forced to forget, the whole phase is undone on both machines.
    from brain.agency import practice as P

    before = {k: v.clone() for k, v in pipe.whole_state(split)[0].items()}
    # Bounded by its items and steps, not by the clock: 6 s of practice was 1.3 s of work here,
    # and no learning at all on a machine five times slower (a loaded one).
    practised = P.practice_night(split, folder / "learned" / "journal.txt", folder / "text", minutes=5.0,
                                 max_forgetting=float("-inf"), config=P.PracticeConfig(items=6),
                                 eval_windows=4, seed=0, max_steps=2)
    report["practice"] = {"items": practised["items"], "slept": practised.get("slept"),
                          "kept": practised["kept"],
                          "restored": relative(before, pipe.whole_state(split)[0])[0]}
    report["nights"] = {"reference": numbers(ref_night), "split": numbers(split_night),
                        "reference_text": ref_night.describe(), "split_text": split_night.describe()}

    saved_ref = torch.load(reference_ckpt, map_location="cpu", weights_only=False)
    saved_split = torch.load(split_ckpt, map_location="cpu", weights_only=False)
    report["weights"] = relative(saved_ref["model"], saved_split["model"])
    report["target"] = relative(saved_ref["target"], saved_split["target"])
    report["moments"] = moments_apart(moments(saved_ref), moments(saved_split))
    report["losses"] = losses_apart(report["nights"]["reference"], report["nights"]["split"])
    report["steps_saved"] = [saved_ref["steps"], saved_split["steps"]]
    report["dtype"] = str(saved_split["model"][f"{WORKSPACE}.0.ffn.gate_proj.weight"].dtype)
    report["layers_saved"] = [saved_ref["config"]["transformer_layers"], saved_split["config"]["transformer_layers"]]
    report["hidden_saved"] = [saved_ref["config"]["workspace_ffn_hidden"], saved_split["config"]["workspace_ffn_hidden"]]
    report["lr"] = cfg.learning_rate

    # The living brain takes each night's brain and lives its next moment.
    living_ref = Brain(read_config_sidecar(start))
    load_compatible(living_ref, born.model.state_dict())
    ops.follow(living_ref, reference.model, reference.cfg)
    load_compatible(living_ref, reference.model.state_dict())
    living_split = Brain(read_config_sidecar(start))
    load_compatible(living_split, born.model.state_dict())
    grew = core.living_takes(living_split, split_ckpt, read_config_sidecar(split_ckpt))
    report["living_grew"] = grew
    torch.manual_seed(11)
    one = tick(living_ref, cfg_now)
    torch.manual_seed(11)
    lived = tick(living_split, cfg_now)
    report["tick"] = relative(one, lived)
    # And exactly the brain the split night saved: built straight from its checkpoint, it lives
    # the same moment as the living brain that took it.
    saved = Brain(read_config_sidecar(split_ckpt))
    load_compatible(saved, saved_split["model"])
    torch.manual_seed(11)
    report["tick_saved"] = relative(tick(saved, cfg_now), lived)
    report["tick_keys"] = sorted(one)

    # ------------------------------------------------------------ the same night, broken on purpose
    # Lived again on the same shard from the same checkpoint, once for each fault (the shard's
    # stage broken in its process while FOLDER/fault names it), and measured as above.
    def living(checkpoint: Path):
        brain = Brain(read_config_sidecar(start))
        load_compatible(brain, born.model.state_dict())
        core.living_takes(brain, checkpoint, read_config_sidecar(checkpoint))
        torch.manual_seed(11)
        return tick(brain, cfg_now)

    ref_moments, ref_numbers = moments(saved_ref), report["nights"]["reference"]
    report["faults"] = {}
    held = split
    del split, reference, living_ref, living_split, saved, saved_split     # room for the nights below
    chosen = os.environ.get("HBP_CORE_TEST_FAULTS")
    for fault in (chosen.split(",") if chosen is not None else list(FAULTS)):
        if not fault:
            continue
        pipe.uninstall(held)                           # the shard lets its stage go
        (folder / "fault").write_text(fault)
        core.cfg = read_config_sidecar(start)          # the honest night grew the one it had
        held = core.trainer(lambda model: trainer_of(core.cfg, model))
        held.load(start)
        held.core_pipeline.shares = [1.0, 1.0]
        broken = folder / f"{fault}.pt"
        broken.write_bytes(start.read_bytes())
        ask_growth(broken, core.cfg)
        if marker.exists():
            marker.unlink()
        lived_night = night(held, broken)
        assert held.save(broken)["saved"]
        (folder / "fault").unlink()                    # the save gathered the stage: the shard is done
        saved_broken = torch.load(broken, map_location="cpu", weights_only=False)
        report["faults"][fault] = {
            "losses": losses_apart(ref_numbers, numbers(lived_night)),
            "weights": relative(saved_ref["model"], saved_broken["model"]),
            "target": relative(saved_ref["target"], saved_broken["target"]),
            "moments": moments_apart(ref_moments, moments(saved_broken)),
            "tick": relative(one, living(broken))}
        del saved_broken, lived_night
        gc.collect()
    core.close()

    # ------------------------------------------------------------ a shard lost mid-night
    before_loss = digest(split_ckpt)
    core = lifecore.open_night(settings, read_config_sidecar(split_ckpt), torch.device("cpu"), life_copy=True,
                               batch=4, log=log)
    report["second_decision"] = core.decision
    lost_cfg = read_config_sidecar(split_ckpt)
    lost = core.trainer(lambda model: trainer_of(lost_cfg, model))
    lost.load(split_ckpt)
    if marker.exists():
        marker.unlink()                       # tonight consolidates again: it is training when it is lost
    phases = night_phases(lost, folder, split_ckpt)
    consolidate = phases["consolidate"]

    def killed(minutes):
        os.kill(shard_pid, signal.SIGKILL)     # the shard's machine goes away, mid-phase
        return consolidate(minutes)

    phases["consolidate"] = killed
    torch.manual_seed(3)
    lost_night = run_night(phases, window, order=EMBODIED_PHASES, clock=Clock(), log=log)
    report["lost"] = {"abandoned": lost_night.abandoned, "lost": lost_night.lost,
                      "changed": lost_night.changed, "describe": lost_night.describe(),
                      "phases": [(p["phase"], p.get("summary", "")) for p in lost_night.phases]}
    if not lost_night.abandoned:
        lost.save(split_ckpt)
    core.close()
    report["checkpoint_untouched"] = digest(split_ckpt) == before_loss

    # The next night: the shard does not come; the brain fits this Spark alone.
    quick = dataclasses.replace(settings, wait=1.0)            # nothing will knock: it was killed
    alone = lifecore.open_night(quick, read_config_sidecar(split_ckpt), torch.device("cpu"), life_copy=True,
                                batch=4, log=log)
    report["after_loss"] = {"decision": alone.decision, "why": alone.why, "missing": alone.missing}
    alone.close()
    # And when the owner's limit says it does not fit this Spark alone: it waits, and says so.
    waits = lifecore.open_night(quick, read_config_sidecar(split_ckpt), torch.device("cpu"), life_copy=True,
                                batch=4, cap_gb=1e-6, log=log)
    report["limited"] = {"decision": waits.decision, "why": waits.why,
                         "phases": waits.waiting()["tune"](10.0)}
    waits.close()
    report["status"] = lifecore.status_rows(folder / "core.json")
    (folder / "report.json").write_text(json.dumps(report, default=str))


def shard(ports, folder: Path) -> None:
    from brain.regionparallel.pipeline import run_shard

    faults(folder)
    code = (folder / "devices.code").read_text().strip()
    run_shard(code, "127.0.0.1", "127.0.0.1", [], allow_loopback=True, port=ports[0], forever=True,
              status=folder / "shard.json", spool=folder / "shard-spool", log=lambda _: None)


if __name__ == "__main__":
    role, ports, folder = sys.argv[1], (int(sys.argv[2]), int(sys.argv[3])), Path(sys.argv[4])
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    exact()
    if role == "spark":
        spark(ports, folder, int(sys.argv[5]))
    else:
        shard(ports, folder)
