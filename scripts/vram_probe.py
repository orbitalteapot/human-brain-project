"""Find the largest brain that actually fits, by measuring rather than guessing.

Replaces a hand-maintained table (now docs/hardware.md) that was written for a different card.

Worth knowing before reading the output: filling VRAM with *parameters* is the wrong
optimization here. Training state costs roughly 11 bytes per parameter (fp32 weights,
fp32 gradients, 8-bit Adam moments, a bf16 EMA target) or about 6 with bf16 weights.
Everything left over buys ``batch x sequence_length`` — how much *continuous* experience
each gradient step sees. Language lives across seconds and sentences, so under truncated
BPTT a smaller model at S=16 learns more of it than a larger one at S=2.

What is measured is the run you are going to train, not a default one. ``--preset`` and
``--set`` build the configuration exactly as the trainers build it, so a teacher's
tokenizer (a ~152k vocabulary makes each language head vocab x model_dim — 0.43B
parameters at dim 2816) and a teacher model resident beside the brain are both in the
measurement. Only width, batch and sequence are searched; everything else is yours.

Each candidate is measured at its heaviest, because a configuration that fits the first
step and not the ten-thousandth is a configuration that does not fit:

  - the curriculum is at the end of the configured life, so every gate is open — a
    newborn skips Broca's description pass in the media step, and that pass projects
    onto the whole vocabulary;
  - the episodic store is full, because recall reads the whole of it every window and
    an empty store costs nothing — ``--set episodic_capacity`` is the lever;
  - both the media step and the text step are run, the text step with distillation
    from the resident teacher, and the larger peak is the one that counts;
  - both are measured after a warm-up step, when the optimizer's state exists and the
    previous step's gradients are still held during the forward pass, as in every
    step of a real run but the first.

    python scripts/vram_probe.py
    python scripts/vram_probe.py --target-params 1.2e9
    python scripts/vram_probe.py --preset spark \\
        --set tokenizer=hf:Qwen/Qwen2.5-7B-Instruct --set teacher=Qwen/Qwen2.5-7B-Instruct
    python scripts/vram_probe.py --activations --preset spark-max   # any machine, ~1.4 GB

``--activations`` measures, on any device and the CPU included, what one training step
of a preset's brain holds in activations: every depth, token count, head count and head
size as the preset has them (the donor's shape from ``brain.hardware.DONOR_SHAPES`` when
its files are not here), only the residual, feed-forward and memory widths scaled down, so
that each tensor is linear in the width; a media step after a warm-up step, the peak of
tensor bytes alive (``brain.hardware.TensorPeak``) less the step's gradients and the
optimizer's update. Four points at widths 32 and 64, two and four windows, with an 8,192-
token vocabulary give the per-window and the fixed part; two at widths 128 and 256 with the
preset's own vocabulary give the vocabulary's term (or ``--vocabulary-term`` takes it from
a brain with the same lexicon). Each point runs in a process of its own. It prints the fit
``brain.hardware.ACTIVATION_FITS`` holds and what it extrapolates to at the preset's width;
it is how those figures were made.

Borrowed senses (``senses=pretrained``, every preset from 16 GB up): the frozen encoders
run on the feature hosts, so the coordinator is measured holding what it holds in such
a run — the trainable parts, and the features of a batch (synthetic, the hosts' exact
shapes and fp16) — and no encoder. ``--encode-on-coordinator`` measures the single-
machine setup instead: DINOv2 and Whisper built here and run on the batch's frames.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _orchestrate_activations(argv: Sequence[str]) -> int:
    """``--activations`` without ``--point``: each point measured in a process of its own,
    one after another, and this process never imports torch, so the measurement holds no
    more than one small brain's memory at a time (~1.4 GB at the small vocabulary; the two
    points at the full vocabulary, widths 128 and 256, take ~3 GB)."""
    import os
    import subprocess

    def option(name: str, default: str) -> str:
        return argv[argv.index(name) + 1] if name in argv else default

    ours = ("--widths", "--lengths", "--small-vocabulary", "--full-widths", "--vocabulary-term")
    widths = [int(w) for w in option("--widths", "32,64").split(",")]
    lengths = [int(n) for n in option("--lengths", "2,4").split(",")]
    small = int(option("--small-vocabulary", "8192"))
    term = option("--vocabulary-term", "")
    full_widths = [] if term else [int(w) for w in option("--full-widths", "128,256").split(",")]
    passed = [word for i, word in enumerate(argv)
              if not (word in ours or (i and argv[i - 1] in ours))]
    env = {**os.environ, **LEAN_MALLOC}
    points = {}
    plan = [(small, d, w) for d in widths for w in lengths] + [(0, d, lengths[0]) for d in full_widths]
    print(f"measured at widths {widths} x {lengths} windows with {small:,} tokens"
          + (f", and at widths {full_widths} with the full vocabulary" if full_widths else
             f", the vocabulary's term given ({term})") + "; a process for each point", flush=True)
    for vocab, width, length in plan:
        done = subprocess.run([sys.executable, __file__, *passed, "--point",
                               f"{vocab},{width},{length}"], capture_output=True, text=True, env=env)
        line = next((said for said in done.stdout.splitlines() if said.startswith("POINT ")), None)
        if line is None:
            print(f"the point {vocab},{width},{length} was not measured:\n{done.stderr[-2000:]}")
            return 1
        got = json.loads(line[6:])
        points[tuple(got["point"])] = got["activations"]
        print(f"  vocabulary {got['point'][0]:>7,} width {width:>4} x {length:>2} windows: "
              f"{got['activations'] / 1e6:8.1f} MB (peak {got['peak'] / 1e6:.1f}, "
              f"gradients {got['gradients'] / 1e6:.1f})", flush=True)
    given = tuple(float(x) for x in term.split(",")) if term else None
    fit = fit_from_points(points, small, vocabulary_term=given)
    record = {**fit, "points": {",".join(map(str, k)): round(x) for k, x in points.items()}}
    print("fit: " + " ".join(f"{k}={fit[k]:.5g}" for k in ("a0", "a1", "b0", "b1", "c0", "c1")))
    print("FIT " + json.dumps(record), flush=True)
    done = subprocess.run([sys.executable, __file__, *passed, "--estimate", json.dumps(fit)],
                          capture_output=True, text=True, env=env)
    print(done.stdout.strip() or done.stderr[-2000:])
    return 0


def fit_from_points(P: dict, small: int, vocabulary_term=None) -> dict:
    """``bytes = a0 + a1*D + V*(c0 + c1*D) + w*(b0 + b1*D)`` from ``P[(V, D, w)]``: at the
    small vocabulary two widths and two lengths give the per-window part ``b`` and the
    fixed part there; at the full vocabulary ``V`` two wider points (the shortest length)
    give the vocabulary's own term ``c`` (its logits and its rows' gradients, ~6 bytes a
    token per unit of width), unless ``vocabulary_term`` gives ``(c0, c1)`` measured on
    another brain with the same lexicon. Every tensor of a step is linear in the width (the
    heads kept) and in the windows (truncated BPTT holds each one's)."""
    low = sorted((d, w) for v, d, w in P if v == small)
    (d1, d2), (w1, w2) = sorted({d for d, _ in low})[:2], sorted({w for _, w in low})[:2]
    s1 = (P[(small, d1, w2)] - P[(small, d1, w1)]) / (w2 - w1)
    s2 = (P[(small, d2, w2)] - P[(small, d2, w1)]) / (w2 - w1)
    b1 = (s2 - s1) / (d2 - d1)
    b0 = s1 - b1 * d1
    f1 = ((P[(small, d2, w1)] - w1 * s2) - (P[(small, d1, w1)] - w1 * s1)) / (d2 - d1)
    f0 = P[(small, d1, w1)] - w1 * s1 - f1 * d1
    if vocabulary_term is not None:
        c0, c1 = vocabulary_term
    else:
        wide = sorted((v, d, w) for v, d, w in P if v != small)
        (V, D1, W), (_, D2, _) = wide[0], wide[1]
        g = {d: (P[(V, d, W)] - W * (b0 + b1 * d) - (f0 + f1 * d)) / (V - small) for d in (D1, D2)}
        c1 = (g[D2] - g[D1]) / (D2 - D1)
        c0 = g[D1] - c1 * D1
    return {"a0": f0 - small * c0, "a1": f1 - small * c1, "b0": b0, "b1": b1, "c0": c0, "c1": c1,
            "e0": 0.0}


#: glibc gives freed memory back at once, so a point holds what it uses and no more.
LEAN_MALLOC = {"MALLOC_MMAP_THRESHOLD_": "131072", "MALLOC_TRIM_THRESHOLD_": "131072",
               "MALLOC_ARENA_MAX": "2"}

if __name__ == "__main__" and "--activations" in sys.argv[1:] \
        and not {"--point", "--estimate"} & set(sys.argv[1:]):
    sys.exit(_orchestrate_activations(sys.argv[1:]))

# Imported only past the early exit above, on purpose (hence E402): the process that
# orchestrates ``--activations`` never loads torch, so it holds no memory of its own.
import torch  # noqa: E402

from brain import Brain, Config  # noqa: E402
from brain.cli import load_config  # noqa: E402
from brain.config import PRESETS  # noqa: E402
from brain.curriculum import Curriculum  # noqa: E402
from brain.data.tokenizer import tokenizer_for  # noqa: E402
from brain.hardware import probe as probe_machine, teacher_tokenizer_problem  # noqa: E402
from brain.teacher import LanguageTeacher, TeacherSpec  # noqa: E402
from brain.teachers import model_id  # noqa: E402
from brain.training import LifespanTrainer  # noqa: E402

# The order the steps are run and measured in; see ``exercise``.
STEPS = ("media", "text")


# ---------------------------------------------------------------- the config
def probe_config(preset: Optional[str], overrides: Optional[Sequence[str]]) -> Config:
    """The configuration the run will train, built the way every trainer builds it.

    No checkpoint is consulted. A stored sidecar fixes the architecture, and the
    probe's whole job is to choose one; resizing under a checkpoint would make every
    saved tensor the wrong shape.
    """
    return load_config(None, overrides, preset)


def pinned(overrides: Optional[Sequence[str]]) -> Set[str]:
    """The Config fields named by ``--set``: the owner's choice, not the search's."""
    return {item.partition("=")[0].strip() for item in overrides or []}


def at_size(cfg: Config, model_dim: int, sequence: int) -> Config:
    """``cfg`` at one point of the search. Nothing but the searched fields changes."""
    return dataclasses.replace(cfg, model_dim=model_dim, sequence_length=sequence)


def parameter_count(cfg: Config) -> int:
    """Parameters of the brain this config builds, counted without allocating them.

    Built on the meta device: at dim 2816 with a teacher's vocabulary the brain is ~4B
    parameters, 16 GB of fp32 to initialise on the host just to be counted — on a
    unified-memory machine, out of the same pool the measurement is about to use.
    """
    try:
        with torch.device("meta"):
            model = Brain(cfg)
    except Exception:  # noqa: BLE001 — a module that cannot be built lazily still counts
        model = Brain(cfg)
    return sum(p.numel() for p in model.parameters())


def closest_width(cfg: Config, target_params: float) -> int:
    """The width whose brain, *with this config's vocabulary*, is nearest a parameter count."""
    best_dim, best_gap = cfg.model_dim, float("inf")
    for dim in range(768, 2561, 64):
        if dim % 16 or dim % cfg.transformer_heads:
            continue
        gap = abs(parameter_count(dataclasses.replace(cfg, model_dim=dim)) - target_params)
        if gap < best_gap:
            best_dim, best_gap = dim, gap
    return best_dim


def search_space(
    cfg: Config,
    overrides: Optional[Sequence[str]] = None,
    roomy: bool = False,
    target_params: float = 0.0,
    sequence: int = 0,
) -> Tuple[List[int], List[int]]:
    """Which widths and sequence lengths to try. ``(dims, sequences)``.

    Width is searched unless it is pinned: by ``--target-params``, or by naming
    ``model_dim`` in ``--set`` — asking to probe a config and then having its width
    silently replaced would be measuring something else. Sequence length likewise, by
    ``--sequence`` or ``--set sequence_length``. ``roomy`` widens the search on a
    big-memory or unified machine.
    """
    named = pinned(overrides)
    if target_params and "model_dim" in named:
        raise SystemExit("--target-params and --set model_dim both pin the width; give one.")
    if target_params:
        dims = [closest_width(cfg, target_params)]
    elif "model_dim" in named:
        dims = [cfg.model_dim]
    else:
        upper = 3200 if roomy else 2305
        dims = [d for d in range(1024, upper, 128)
                if d % 16 == 0 and d % cfg.transformer_heads == 0]

    if sequence and "sequence_length" in named and sequence != cfg.sequence_length:
        raise SystemExit("--sequence and --set sequence_length disagree; give one.")
    if sequence:
        sequences = [sequence]
    elif "sequence_length" in named:
        sequences = [cfg.sequence_length]
    else:
        sequences = [4, 8, 12, 16]
    return dims, sequences


def sidecar(cfg: Config, best: dict) -> dict:
    """What ``--write`` saves: the probed config at the winning size, and nothing else.

    Everything the owner configured — tokenizer, teacher, quantization, preset depths —
    is carried through, because that is what was measured. Writing ``Config()`` with
    only the width changed, as this once did, would hand training a byte-vocabulary,
    teacher-less brain that the measurement never saw.
    """
    return dataclasses.asdict(at_size(cfg, best["model_dim"], best["sequence"]))


# ----------------------------------------------------------- synthetic input
def vocabulary(cfg: Config) -> Tuple[int, Optional[int]]:
    """``(vocab_size, pad_id)`` of the token space this config's language path speaks."""
    tokenizer = tokenizer_for(cfg)
    pad = getattr(tokenizer, "pad_id", None)
    return int(tokenizer.vocab_size), None if pad is None else int(pad)


def synthetic_tokens(
    shape: Sequence[int],
    vocab_size: int,
    pad_id: Optional[int] = 0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Token ids drawn from the whole configured vocabulary, never the pad.

    The draw used to be ``randint(1, 200)``: in range for bytes, a device-side assert
    for any vocabulary smaller than 200, and for a 152k one a corner of the embedding
    that no real text would confine itself to. The pad is left out because prose never
    contains it mid-stream — the text loader drops a trailing partial window rather
    than padding it.
    """
    if vocab_size < 2:
        raise ValueError("a vocabulary needs at least two tokens to leave out the pad")
    if pad_id is None or not 0 <= pad_id < vocab_size:
        return torch.randint(0, vocab_size, tuple(shape), generator=generator)
    ids = torch.randint(0, vocab_size - 1, tuple(shape), generator=generator)
    return ids + (ids >= pad_id).long()


def media_batch(
    cfg: Config, batch: int, sequence: int, vocab_size: int,
    pad_id: Optional[int] = 0, generator: Optional[torch.Generator] = None,
    encode_here: bool = False,
) -> Dict[str, torch.Tensor]:
    """One media batch, shaped as the media loader delivers it.

    With borrowed senses served by hosts, as the coordinator receives it: no frames
    (its loader decodes none) and the hosts' features beside the batch. A brain made
    without a sense (``cfg.modalities``) gets no input for it: no frames without
    sight, no sound without hearing, and with text alone a passage of reading."""
    from brain import modalities

    if cfg.senses == "pretrained" and not encode_here and modalities.senses(cfg):
        from brain.regions.sources import synthetic_features

        out = media_batch(cfg, batch, sequence, vocab_size, pad_id, generator,
                          encode_here=True)
        if modalities.sees(cfg):
            out["video"] = torch.zeros(batch, sequence, 0)
        out["features"] = synthetic_features(cfg, batch, sequence, generator)
        return out
    out = {}
    if modalities.sees(cfg):
        out["video"] = torch.rand(batch, sequence, cfg.video_frames, 3, cfg.image_size,
                                  cfg.image_size, generator=generator)
    if modalities.hears(cfg):
        out["audio"] = torch.randn(batch, sequence, cfg.audio_samples, generator=generator) * 0.1
    out.update({
        "text": synthetic_tokens((batch, sequence, cfg.text_tokens), vocab_size, pad_id,
                                 generator),
        "sensors": torch.zeros(batch, sequence, cfg.sensor_dim),
        "audio_present": torch.full((batch, sequence), modalities.hears(cfg), dtype=torch.bool),
        "text_present": torch.ones(batch, sequence, dtype=torch.bool),
        "experience_seconds": torch.tensor(float(batch * sequence * cfg.window_seconds)),
    })
    return out


def text_batch(
    cfg: Config, batch: int, sequence: int, vocab_size: int,
    pad_id: Optional[int] = 0, generator: Optional[torch.Generator] = None,
) -> Dict[str, torch.Tensor]:
    """One reading batch, shaped as ``TextCorpusDataset`` through a DataLoader gives it.

    ``[batch, sequence, text_tokens]``, which ``text_step`` flattens to one unbroken
    stretch of ``sequence x text_tokens`` per row — 4,096 tokens a row at full size,
    each of which the teacher reads and the brain projects onto the whole vocabulary.
    """
    return {
        "text": synthetic_tokens((batch, sequence, cfg.text_tokens), vocab_size, pad_id,
                                 generator),
        "text_present": torch.ones(batch, sequence, dtype=torch.bool),
    }


# ------------------------------------------------------------- the trainer
def mature_curriculum(cfg: Config) -> Curriculum:
    """A curriculum at the end of the configured life, where every gate is open.

    Gates only ever ramp upward with age, so the oldest the run will be is the heaviest
    step it will take. A fresh curriculum is a newborn's: grounding is closed, and the
    media step then skips Broca's description pass — which under a teacher's vocabulary
    is the largest single thing the vocabulary costs in that step. The teacher's gate
    is open from birth and stays open, so distillation is on here as well.
    """
    curriculum = Curriculum(cfg)
    curriculum.experience_seconds = cfg.target_experience_seconds
    return curriculum


def fill_store(store) -> None:
    """Make an episodic store read as full, as it will be once a long run has lived.

    Recall moves the whole written store to the GPU every window and, because the
    similarity is differentiable in the query, autograd keeps a ``[model_dim x count]``
    copy of it per window until backward; familiarity copies it again in fp32. On an
    empty store all of that is skipped, so a probe on a fresh trainer saw none of it —
    and at the spark preset's million episodes it is several GiB per window. The bank
    is already allocated at full capacity, so only the count changes; zero vectors cost
    the same to copy and to keep as remembered ones.
    """
    store.count = store.capacity


def build_trainer(
    cfg: Config, device: torch.device, teacher: Optional[LanguageTeacher] = None,
    encode_here: bool = False,
) -> LifespanTrainer:
    """A trainer for one measurement: mature, remembering, sharing the resident teacher.

    ``LifespanTrainer`` loads ``cfg.teacher`` itself. Letting it would load another
    copy for every candidate — minutes each, and 5-60 GB beside the one already
    resident — so it is built with the teacher's name blanked and the resident teacher
    attached afterwards. Nothing else in the trainer reads ``cfg.teacher``, and the
    real config is put back so that nothing could.
    """
    features = None
    if cfg.senses == "pretrained" and encode_here:
        from brain.regions.frozen import specs_for
        from brain.regions.sources import LocalFeatures

        features = LocalFeatures(specs_for(cfg), device)
    trainer = LifespanTrainer(
        Brain(cfg), dataclasses.replace(cfg, teacher=""), device, total_steps=10,
        curriculum=mature_curriculum(cfg), features=features,
    )
    trainer.cfg = cfg
    fill_store(trainer.episodic)
    if teacher is not None:
        trainer.teacher = teacher
    return trainer


class PeakMeter:
    """Peak allocated memory on one CUDA device, reset per step."""

    def __init__(self, device: torch.device):
        self.device = device

    def reset(self) -> None:
        """Count the peak afresh from here."""
        torch.cuda.reset_peak_memory_stats(self.device)

    def read(self) -> float:
        """The peak allocated since the last ``reset``, GiB."""
        return torch.cuda.max_memory_allocated(self.device) / 2**30


def exercise(
    trainer: LifespanTrainer, batches: Dict[str, dict], meter: Optional[PeakMeter] = None
) -> Dict[str, dict]:
    """A warm-up media step, then one measured step of each kind.

    The first step of a run is its lightest: the optimizer allocates its moments lazily
    at the end of it, and no earlier gradients exist. Every later step carries both
    through its forward pass — ``zero_grad`` runs just before ``backward``, so the
    previous step's gradients are still held while activations pile up. A probe that
    measured only a first step under-counted by roughly the whole optimizer state plus
    a set of gradients, several GiB at full size. So one unmeasured media step goes
    first, and the measured ones follow a media step, whose gradients cover the most
    parameters. Each peak is all of memory during that step, not an increment.
    """
    trainer.media_step(batches["media"])
    results: Dict[str, dict] = {}
    for name in STEPS:
        if meter is not None:
            meter.reset()
        metrics = getattr(trainer, f"{name}_step")(batches[name])
        results[name] = {"metrics": metrics,
                         "peak_gb": meter.read() if meter is not None else None}
    return results


def release(device: torch.device) -> None:
    """Return the last candidate's memory before measuring the next.

    ``gc.collect`` first: a trainer holds reference cycles (modules, optimizer, EMA
    target), so dropping the name is not enough, and a candidate measured on top of the
    previous one's leftovers would be reported as not fitting when it does.
    """
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def try_configuration(
    cfg: Config, batch: int, device: torch.device,
    teacher: Optional[LanguageTeacher] = None, encode_here: bool = False,
) -> dict:
    """Run real training steps on ``cfg`` at ``batch``; report the peak, or why it failed."""
    sequence = cfg.sequence_length
    vocab, pad = vocabulary(cfg)
    release(device)
    trainer = None
    try:
        trainer = build_trainer(cfg, device, teacher, encode_here)
        batches = {
            "media": media_batch(cfg, batch, sequence, vocab, pad, encode_here=encode_here),
            "text": text_batch(cfg, batch, sequence, vocab, pad),
        }
        steps = exercise(trainer, batches, PeakMeter(device))
        outcome = {
            "fits": True,
            "media_gb": steps["media"]["peak_gb"],
            "text_gb": steps["text"]["peak_gb"],
            "peak_gb": max(steps[name]["peak_gb"] for name in STEPS),
            "distilling": steps["text"]["metrics"].get("distillation", 0.0) > 0.0,
        }
    except torch.cuda.OutOfMemoryError:
        outcome = {"fits": False, "reason": "out of memory"}
    except Exception as error:  # noqa: BLE001 — report it in the table and move on
        outcome = {"fits": False, "reason": f"{type(error).__name__}: {error}"[:120]}
    # Outside the except clauses, so the traceback — and every activation its frames
    # still reference — is gone before the memory is handed back.
    trainer = batches = None
    release(device)
    return outcome


# ----------------------------------------------------------------- teacher
def load_resident_teacher(cfg: Config, device: torch.device) -> Tuple[LanguageTeacher, dict]:
    """Load ``cfg.teacher`` once, the way the trainer does, and measure what it holds.

    Measured as the allocator's growth across the load, on every visible device:
    ``device_map="auto"`` may spread a large model over several cards, and only the
    share on the probed one competes with the brain. Parts the loader put on the CPU or
    disk are not counted by the allocator at all, which on a unified-memory machine
    means memory that is in use and invisible here — so they are named.
    """
    count = torch.cuda.device_count()
    release(device)
    before = [torch.cuda.memory_allocated(i) for i in range(count)]
    teacher = LanguageTeacher.load(
        TeacherSpec(name=cfg.teacher, quantize=cfg.teacher_quantize,
                    temperature=cfg.distillation_temperature)
    )
    after = [torch.cuda.memory_allocated(i) for i in range(count)]
    index = device.index if device.index is not None else torch.cuda.current_device()
    grown = [(a - b) / 2**30 for a, b in zip(after, before)]
    placement = getattr(getattr(teacher.core, "model", None), "hf_device_map", None) or {}
    offloaded = sorted({str(where) for where in placement.values()
                        if str(where) in {"cpu", "disk"}})
    return teacher, {
        "resident_gb": grown[index] if grown else 0.0,
        "elsewhere_gb": sum(g for i, g in enumerate(grown) if i != index),
        "offloaded": offloaded,
    }


def require_teacher(teacher: LanguageTeacher, cfg: Config, vocab: int) -> None:
    """Refuse to size a run around a teacher that will not teach.

    Training degrades quietly when the teacher is missing, by design. The probe must
    not: a size chosen without the teacher resident leaves no room for it, and the
    first text step of a run where it *does* load would be the one that runs out.
    """
    if not teacher.ready:
        raise SystemExit(
            f"\nThe teacher {cfg.teacher!r} did not load (the reason is printed above), "
            f"so the run you asked for cannot be measured.\nFix the load, or probe a run "
            f"without a teacher by adding --set teacher="
        )
    if not teacher.agrees_with(tokenizer_for(cfg)):
        raise SystemExit(
            f"\nThe teacher's vocabulary is {teacher.vocab_size()} tokens and the brain's "
            f"is {vocab}; the trainer would turn distillation off.\n"
            f"Add --set tokenizer=hf:{model_id(cfg.teacher)}"
        )


# ------------------------------------------------------------------ search
def search(
    device, total: float, utilization: float, sequence_options, dim_options,
    max_batch: int, verbose: bool = True, base: Optional[Config] = None,
    teacher: Optional[LanguageTeacher] = None, encode_here: bool = False,
) -> Optional[dict]:
    """Find the configuration that uses the most of the card without exceeding it.

    Searched jointly over width, sequence length and batch, because they trade against
    each other and picking any one first leaves the card under-used. The scoring rule
    is deliberate: among configurations that fit, prefer the one seeing the most
    *continuous experience* per step (``batch x sequence``), breaking ties toward
    width. Under truncated BPTT that is what hearing, reading and dialogue depend on,
    and it is the one axis a bigger model cannot substitute for.

    ``utilization`` is the fraction of the card to aim at. The remainder is not waste:
    the CUDA context, the allocator's fragmentation, and the decoder workers all live
    there, and a run that OOMs on hour nine of a fortnight has cost more than the
    memory it was trying to use. A resident teacher is inside every peak measured here,
    so it is charged against the same budget as the brain.
    """
    base = base if base is not None else Config()
    budget = total * utilization
    header = (f"{'dim':>6} {'batch':>6} {'seq':>5} {'windows':>8} {'media GiB':>10} "
              f"{'text GiB':>9} {'peak GiB':>9}  result")
    if verbose:
        print(header)
        print("-" * len(header))

    best = None
    for dim in dim_options:
        params = parameter_count(at_size(base, dim, base.sequence_length))
        for sequence in sequence_options:
            cfg = at_size(base, dim, sequence)
            # Batch is monotone in memory, so stop this row at the first failure
            # rather than probing every larger batch.
            for batch in range(1, max_batch + 1):
                result = try_configuration(cfg, batch, device, teacher, encode_here)
                if not result["fits"] or result["peak_gb"] > budget:
                    if verbose and batch == 1:
                        reason = result.get("reason", f"over budget ({budget:.1f} GiB)")
                        print(f"{dim:>6} {batch:>6} {sequence:>5} {batch*sequence:>8} "
                              f"{'—':>10} {'—':>9} {'—':>9}  {reason}")
                    break
                windows = batch * sequence
                score = (windows, dim)
                if verbose:
                    note = "ok" if teacher is None or result["distilling"] else \
                        "ok — but the text step did NOT distill"
                    print(f"{dim:>6} {batch:>6} {sequence:>5} {windows:>8} "
                          f"{result['media_gb']:>10.2f} {result['text_gb']:>9.2f} "
                          f"{result['peak_gb']:>9.2f}  {note}")
                if best is None or score > best["score"]:
                    best = {
                        "score": score, "model_dim": dim, "batch": batch,
                        "sequence": sequence, "peak_gb": result["peak_gb"],
                        "media_gb": result["media_gb"], "text_gb": result["text_gb"],
                        "distilling": result["distilling"], "params": params,
                    }
    return best


# ------------------------------------------------------- activations on any device
def scaled_config(cfg: Config, width: int) -> Config:
    """``cfg`` at residual width ``width``: the memory width and the donor's feed-forward
    scaled with it, every head count, head size, depth and token count kept."""
    from brain.regions import donor

    factor = width / float(cfg.model_dim)
    changes = {"model_dim": width,
               "memory_dim": max(64, int(round(cfg.memory_dim * factor / 64)) * 64)}
    if (cfg.donor_shape or "").strip():
        arch = json.loads(cfg.donor_shape)
        shape = arch["shape"]
        shape["hidden"] = width
        shape["intermediate"] = max(64, int(round(shape["intermediate"] * factor / 64)) * 64)
        for key in ("workspace", "reading", "name"):
            arch.pop(key, None)
        small = dataclasses.replace(cfg, donor_shape="", **changes)
        small.donor_shape = donor.record(small, arch)
        return small
    return dataclasses.replace(cfg, **changes)


def step_activations(cfg: Config, rows: int, sequence: int, device: torch.device) -> dict:
    """One measured media step's activation bytes (after a warm-up step), and the
    step's peak, forward peak and gradients, as ``TensorPeak`` counts them: the peak less
    the step's own gradients (training state, counted apart)."""
    from brain.hardware import TensorPeak

    torch.manual_seed(0)
    vocab, pad = vocabulary(cfg)
    trainer = build_trainer(cfg, device)
    if cfg.senses == "pretrained" and trainer.sense_features is None:
        trainer.sense_features = _GivenFeatures()        # the batch carries them
    # The update is not what is measured (fused on a GPU, and its moments are training
    # state): it is not taken at all, so no moment is ever allocated and the measurement
    # stays small. Every step's forward and backward are as in training.
    trainer.optimizer.step = lambda *args, **kwargs: None
    generator = torch.Generator().manual_seed(0)
    batch = media_batch(cfg, rows, sequence, vocab, pad, generator)
    trainer.media_step(batch)
    meter = TensorPeak()
    with meter:
        trainer.media_step(batch)
    grads = {}
    for param in list(trainer.model.parameters()) + list(trainer.narrative.parameters()):
        if param.grad is not None:
            storage = param.grad.untyped_storage()
            grads[storage.data_ptr()] = storage.nbytes()
    gradient_bytes = sum(grads.values())
    out = {"activations": max(meter.forward, meter.peak - gradient_bytes), "peak": meter.peak,
           "forward": meter.forward, "gradients": gradient_bytes}
    trainer = batch = None
    release(device)
    return out


class _GivenFeatures:
    """A feature source for batches that carry their features already (a measurement)."""


def with_vocabulary(cfg: Config, size: int, folder: Path) -> Config:
    """``cfg`` speaking a vocabulary of ``size`` tokens (a ``sub:`` cut of that size, counted
    by ``brain.hardware.sized``): the measurements' smaller vocabularies."""
    path = folder / f"vocabulary-{size}.json"
    if not path.exists():
        path.write_text(json.dumps({"kept": list(range(size)), "teacher": "measured"}))
    return dataclasses.replace(cfg, tokenizer=f"sub:{path}")


def measure_point(cfg: Config, vocab: int, width: int, length: int, device: torch.device,
                  folder: Path) -> dict:
    """One point: ``cfg`` at ``width`` speaking ``vocab`` tokens, one row of ``length``."""
    from brain.hardware import sized

    with sized(with_vocabulary(cfg, vocab, folder)) as (counted, _):
        return step_activations(scaled_config(counted, width), 1, length, device)


def activation_config(args) -> Config:
    """The configuration ``--preset`` and ``--set`` make, as the trainers make it, with the teacher's
    tokenizer when the preset has a teacher and names no tokenizer of its own."""
    from brain.config import apply_overrides, apply_preset
    from brain.teachers import choose_teacher

    cfg = apply_overrides(apply_preset(Config(), args.preset), args.set) if args.preset \
        else apply_overrides(Config(), args.set)
    choice = choose_teacher(args.preset, "auto") if args.preset else None
    if choice is not None and cfg.tokenizer == "byte":
        cfg = dataclasses.replace(cfg, tokenizer=choice.tokenizer())
    return cfg


def main_activations(args) -> None:
    """``--point V,D,W``: one point, printed as JSON (``_orchestrate_activations`` runs
    them); ``--estimate FIT``: what a fit extrapolates to at the preset's width."""
    import tempfile

    from brain.hardware import activation_bytes, sized

    cfg = activation_config(args)
    device = torch.device(args.device)
    if args.point:
        vocab, width, length = (int(x) for x in args.point.split(","))
        with sized(cfg) as (full, _), tempfile.TemporaryDirectory(prefix="activations-") as folder:
            if not vocab:                            # the preset's own vocabulary
                vocab = vocabulary(full)[0]
                got = step_activations(scaled_config(full, width), 1, length, device)
            else:
                got = measure_point(full, vocab, width, length, device, Path(folder))
        print("POINT " + json.dumps({"point": [vocab, width, length], **got}))
        return
    fit = json.loads(args.estimate)
    with sized(cfg) as (full, notes):
        D, V, windows = full.model_dim, vocabulary(full)[0], 4 * full.sequence_length
        per_window = fit["b0"] + fit["b1"] * D + V * fit["e0"]
        estimate = (fit["a0"] + fit["a1"] * D + V * (fit["c0"] + fit["c1"] * D)
                    + windows * per_window)
        for note in notes:
            print(f"({note})")
        print(f"{args.preset or 'config'} at width {D} and {V:,} tokens: {per_window / 1e6:.0f} MB "
              f"a window, {estimate / 1e9:.1f} GB at 4 x {full.sequence_length} windows (the "
              f"planner holds {activation_bytes(full, windows) / 1e9:.1f})")


def main() -> None:
    """The command line (the module docstring): with ``--activations``, a preset's activations
    (``main_activations``); else the search for the largest configuration that fits this card, with
    ``--write`` saving the winner's config sidecar."""
    if "--activations" in sys.argv[1:]:
        parser = argparse.ArgumentParser(description="Measure a preset's activations at small widths.")
        parser.add_argument("--activations", action="store_true")
        parser.add_argument("--preset", choices=sorted(PRESETS))
        parser.add_argument("--set", action="append", metavar="field=value")
        parser.add_argument("--widths", default="32,64")
        parser.add_argument("--lengths", default="2,4")
        parser.add_argument("--small-vocabulary", default="8192")
        parser.add_argument("--full-widths", default="128,256")
        parser.add_argument("--vocabulary-term", default="",
                            help="c0,c1 of another brain with the same lexicon, instead of "
                                 "measuring at the full vocabulary")
        parser.add_argument("--device", default="cpu")
        parser.add_argument("--point", default=None, help=argparse.SUPPRESS)
        parser.add_argument("--estimate", default=None, help=argparse.SUPPRESS)
        return main_activations(parser.parse_args())
    parser = argparse.ArgumentParser(
        description="Measure the largest configuration that fits, and fill the card."
    )
    parser.add_argument(
        "--preset", choices=sorted(PRESETS),
        help="start from a preset's config (its width is still searched unless pinned)",
    )
    parser.add_argument(
        "--set", action="append", metavar="field=value",
        help="override any Config field, as for the trainers; naming model_dim or "
             "sequence_length pins it",
    )
    from brain import modalities as _modalities

    _modalities.add_argument(parser)
    parser.add_argument("--target-params", type=float, default=0.0,
                        help="pin the width to a parameter count instead of searching")
    parser.add_argument("--sequence", type=int, default=0,
                        help="pin the sequence length instead of searching")
    parser.add_argument("--max-batch", type=int, default=16)
    parser.add_argument("--utilization", type=float, default=0.90,
                        help="fraction of the card to aim at (default 0.90)")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/brain.pt.config.json"))
    parser.add_argument("--write", action="store_true", help="save the winning config sidecar")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--encode-on-coordinator", action="store_true",
                        help="borrowed senses: measure with DINOv2/Whisper run here "
                             "(default: they are on feature hosts, and not measured)")
    args = parser.parse_args()

    # The config first: a malformed --set, or a teacher that cannot distil, is worth
    # knowing on any machine, and before minutes are spent loading anything.
    cfg = probe_config(args.preset, args.set)
    problem = teacher_tokenizer_problem(cfg.teacher, cfg.tokenizer)
    if problem:
        raise SystemExit(f"{problem}.\nAdd --set tokenizer=hf:{model_id(cfg.teacher)}")

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA unavailable. If a GPU is installed, the loaded kernel module probably "
            "does not match the installed driver — a reboot usually fixes it."
        )
    if not 0.5 <= args.utilization <= 0.98:
        raise SystemExit("--utilization must be between 0.5 and 0.98")

    device = torch.device("cuda")
    machine = probe_machine()
    total = machine.total_gb
    print(machine.describe())

    # On a unified pool the headline total is shared with the operating system, the
    # page cache and every data-loader worker's decoded video. Targeting 90% of it the
    # way one would on a discrete card does not leave slack — it takes memory the
    # machine is already using, and the run dies to the OOM reaper rather than to a
    # clean CUDA error. The default ceiling therefore drops on such machines.
    ceiling = args.utilization
    if machine.unified and ceiling > 0.75:
        ceiling = 0.75
        print(
            f"unified memory: capping the target at {ceiling:.0%} rather than "
            f"{args.utilization:.0%} — this pool is shared with the OS and the loaders"
        )
    args.utilization = ceiling
    print(f"aiming to use {ceiling:.0%} — {total*ceiling:.1f} GiB")

    vocab, _ = vocabulary(cfg)
    print(f"vocabulary: {vocab:,} tokens ({cfg.tokenizer}) · {cfg.text_tokens} tokens/window")
    print(f"episodic store: measured full ({cfg.episodic_capacity:,} episodes) · "
          f"curriculum: every gate open")
    from brain import modalities as _modalities

    print(f"modalities: {_modalities.text(_modalities.present(cfg))}"
          + "".join(f" · {line}" for line in _modalities.made_without(_modalities.absent(cfg))))
    if cfg.senses == "pretrained" and _modalities.senses(cfg):
        from brain.regions.sources import describe_choice

        print("senses: borrowed — frozen encoders on "
              + describe_choice(args.encode_on_coordinator, not args.encode_on_coordinator))

    teacher, cost = None, None
    if cfg.teacher:
        print(f"loading teacher {cfg.teacher} ({cfg.teacher_quantize}) — once, kept resident "
              f"for every measurement")
        teacher, cost = load_resident_teacher(cfg, device)
        require_teacher(teacher, cfg, vocab)
        print(f"teacher resident: {cost['resident_gb']:.2f} GiB on the probed device "
              f"(measured: allocator growth across the load)")
        if cost["elsewhere_gb"] > 0.01:
            print(f"  and {cost['elsewhere_gb']:.2f} GiB on other devices, which the "
                  f"brain does not share")
        if cost["offloaded"]:
            print(f"  !! parts were placed on {', '.join(cost['offloaded'])}: that memory "
                  f"is in use and NOT counted here — on unified memory it is the same pool")
    print()

    dims, sequences = search_space(
        cfg, args.set, roomy=machine.unified or total > 40,
        target_params=args.target_params, sequence=args.sequence,
    )
    best = search(device, total, args.utilization, sequences, dims, args.max_batch,
                  verbose=not args.quiet, base=cfg, teacher=teacher,
                  encode_here=args.encode_on_coordinator)
    if best is None:
        raise SystemExit("\nNothing fits. Lower --utilization, or the floor of the width search.")

    seconds = best["batch"] * best["sequence"] * cfg.window_seconds
    print(
        f"\nBest fit: model_dim {best['model_dim']} ({best['params']/1e9:.2f}B) · "
        f"batch {best['batch']} x sequence {best['sequence']} = {seconds:.0f}s of "
        f"continuous experience per step"
    )
    print(f"Peak {best['peak_gb']:.2f} GiB of {total:.1f} — {best['peak_gb']/total:.0%} of the "
          f"card (media step {best['media_gb']:.2f}, text step {best['text_gb']:.2f}).")
    if teacher is not None:
        print(f"Both include the resident teacher's {cost['resident_gb']:.2f} GiB; the text "
              f"step was measured "
              + ("distilling from it." if best["distilling"] else
                 "WITHOUT distillation — its forward pass is not in that figure."))

    if args.write:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(sidecar(cfg, best), indent=2))
        print(f"\nWrote {args.out} — train with --batch-size {best['batch']}. It keeps "
              f"tokenizer={cfg.tokenizer!r} and teacher={cfg.teacher!r}, as measured.")


if __name__ == "__main__":
    main()
