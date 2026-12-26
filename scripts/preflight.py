"""Check the machine is ready before committing to a run measured in weeks.

Every failure here is one that would otherwise surface hours in, or — worse — not
surface at all: a driver mismatch that silently sends everything to the CPU, an NVDEC
path that decodes nothing, a disk that fills on day nine, a video folder nobody filled.

The corpus section answers one question in particular: is there anything left for *you*
to do? Every corpus but video downloads itself, so the answer should be "only video".

    python scripts/preflight.py
    python scripts/preflight.py --corpora corpora --days 14
    python scripts/preflight.py --preset spark \\
        --set teacher=Qwen/Qwen2.5-7B-Instruct --set tokenizer=hf:Qwen/Qwen2.5-7B-Instruct
    python scripts/preflight.py --preset spark --split --batch-size 10 --wait-hosts 30
    python scripts/preflight.py --preset spark --feature-hosts            # borrowed senses
    python scripts/preflight.py --preset 16gb --encode-on-coordinator     # one machine
    python scripts/preflight.py --preset spark --modalities text,hearing  # no sight
"""

from __future__ import annotations

import argparse
import importlib
import platform
import shutil
import sys
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:  # the fetcher is a script next door, and it owns the definition of "present"
    from fetch_corpora import SOURCES, status_of
except Exception as _error:  # noqa: BLE001 — preflight must still report everything else
    SOURCES, status_of, _FETCHER_ERROR = {}, None, _error
else:
    _FETCHER_ERROR = None

OK, WARN, FAIL = "OK  ", "WARN", "FAIL"

# Kept in step with brain/data/media.py, without importing torch to find it out.
VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v"}


class Report:
    """The checks' results: a row each (status, check, detail, what to do), and how many failed or
    warned."""
    def __init__(self) -> None:
        self.rows = []
        self.failures = 0
        self.warnings = 0

    def add(self, status: str, item: str, detail: str = "", fix: str = "") -> None:
        """Add one check's row."""
        self.rows.append((status, item, detail, fix))
        self.failures += status == FAIL
        self.warnings += status == WARN

    def show(self) -> None:
        """Print the table, then what to do about each check that is not OK."""
        print(f"\n{'':<5} {'check':<22} detail")
        print("-" * 74)
        for status, item, detail, _ in self.rows:
            print(f"[{status}] {item:<22} {detail}")
        fixes = [(i, f) for s, i, _, f in self.rows if f and s != OK]
        if fixes:
            print("\nWhat to do:")
            for item, fix in fixes:
                print(f"  {item}: {fix}")


def check_gpu(report: Report, device: str) -> float:
    """Check the GPU: CUDA, the machine (unified memory, bandwidth), an 8-bit optimizer's backend and
    bf16. Returns its memory in GiB (0 on the CPU, or without CUDA)."""
    import torch

    if device == "cpu":
        report.add(WARN, "GPU", "--device cpu: fine for a smoke test, not for training")
        return 0.0

    if not torch.cuda.is_available():
        report.add(
            FAIL, "CUDA", "unavailable — training would be ~100x slower on the CPU",
            "If a GPU is installed, the loaded kernel module probably does not match the "
            "installed driver. Compare `cat /proc/driver/nvidia/version` with "
            "`modinfo nvidia | grep ^version`; a reboot usually fixes it.",
        )
        return 0.0

    from brain.hardware import eight_bit_available, probe as probe_machine

    machine = probe_machine()
    memory = machine.total_gb
    report.add(OK, "GPU", machine.describe())

    if machine.unified:
        report.add(
            OK, "unified memory",
            f"shared pool: {machine.reserve_gb:.0f} GiB reserved for the OS and loaders",
            "Bandwidth, not capacity, is the limit on these machines. Prefer a larger "
            "brain taking fewer, bigger steps, and keep gradient checkpointing on.",
        )
    if machine.bandwidth_gb_s and machine.bandwidth_gb_s < 400:
        report.add(
            WARN, "bandwidth", f"{machine.bandwidth_gb_s:.0f} GB/s is modest for training",
            "Every optimizer step streams the whole training state twice. Expect "
            "fewer steps per second than a discrete card of the same era, and spend "
            "the memory on model size and sequence length rather than on more steps.",
        )

    from brain.hardware import optimizer_state_bytes

    ok_8bit, backend = eight_bit_available()
    eight, plain = optimizer_state_bytes(True), optimizer_state_bytes(False)
    if ok_8bit:
        report.add(OK, "8-bit optimizer", f"{backend} — state at {eight:.2f} bytes/param")
    else:
        report.add(
            WARN, "8-bit optimizer", "no backend loads; AdamW's moments in bf16 will be used",
            f"That is {plain:.1f} bytes/param instead of {eight:.2f}, and the presets are sized "
            "for the smaller figure. `pip install bitsandbytes` (0.49 and later publish aarch64 "
            "wheels with GB10 kernels), else `pip install torchao`; the memory plan below "
            "says whether the preset still fits without it.",
        )

    if torch.cuda.is_bf16_supported():
        report.add(OK, "bf16", "supported — weights at 6 bytes/param instead of 10")
    else:
        report.add(
            WARN, "bf16", "unsupported; fp16 with a loss scaler will be used instead",
            "Nothing to do, but expect slightly higher memory use.",
        )
    return memory


def check_preset(report: Report, memory: float, preset: str | None, cfg=None) -> None:
    """Check the preset: what it makes with these senses and, on a discrete card, which preset the
    card's memory suits (a unified machine and the ``spark`` presets are sized by ``check_plan``
    instead)."""
    from brain.config import MODALITIES, PRESETS

    if preset in PRESETS and cfg is not None and cfg.modalities != MODALITIES:
        # The preset's note is for a brain with every sense; this one is smaller.
        from brain import modalities

        try:
            report.add(OK, "preset", f"{preset} made with "
                       + modalities.describe_run(cfg, PRESETS[preset]["batch_size"]))
        except OSError as error:      # a teacher's vocabulary that cannot be read here
            report.add(WARN, "preset", f"{preset} made with {modalities.text(cfg.modalities)}"
                       f" — size not estimated ({str(error)[:100]})")
    if memory <= 0:
        return
    from brain.hardware import probe as probe_machine

    if probe_machine().unified or (preset or "").startswith("spark"):
        # A big unified machine is sized by the life's plan (check_plan), not by a card's.
        return
    suggested = (
        "32gb" if memory >= 30 else "24gb" if memory >= 22 else
        "16gb" if memory >= 14 else "12gb" if memory >= 11 else
        "8gb" if memory >= 7.5 else "6gb" if memory >= 5.5 else None
    )
    if suggested is None:
        report.add(FAIL, "VRAM", f"{memory:.0f} GiB is below the 6 GiB floor",
                   "Train on a larger card, or use --preset cpu to check the plumbing only. "
                   "Inference needs far less than training — the brain runs in ~3 GB.")
        return

    if preset and preset != suggested:
        report.add(WARN, "preset", f"--preset {preset} on a {memory:.0f} GiB card",
                   f"{suggested} matches this card; {preset} may under-use or overflow it.")
    else:
        note = PRESETS[suggested]["note"]
        report.add(OK, "preset", f"{suggested} — {note}")
        if not preset:
            report.add(WARN, "preset", "not specified; defaults will be used",
                       f"Add --preset {suggested} to size the brain for this card.")


def check_plan(report: Report, cfg, preset: Optional[str], gate: Optional[float] = None) -> None:
    """The life's memory, day and night, on the machine it is planned for
    (``brain.hardware.life_plan``): on a unified-memory machine against this machine's
    memory, elsewhere against the Spark the ``spark`` presets are for. Said with the 8-bit
    optimizer this machine has, and without it."""
    if cfg is None or not (preset or "").startswith("spark"):
        return
    from brain.hardware import describe_plan, eight_bit_available, life_plan
    from brain.hardware import probe as probe_machine

    machine = probe_machine()
    here = machine.unified and machine.is_gpu
    target = machine.total_gb * 2 ** 30 / 1e9 if here else None
    where = "this machine" if here else "a DGX Spark (128 GB)"
    ok_8bit, _ = eight_bit_available()
    try:
        plan = life_plan(cfg, eight_bit=ok_8bit or not here, machine_gb=target, gate_gb=gate)
        bare = life_plan(cfg, eight_bit=False, machine_gb=target, gate_gb=gate)
    except Exception as error:  # noqa: BLE001 — preflight reports, it does not crash
        report.add(WARN, "memory plan", f"not computed: {type(error).__name__}: {error}"[:160])
        return
    name, peak = plan["peak"]
    print("\n".join(["", f"The life's memory on {where} ({preset}):",
                     *("  " + line for line in describe_plan(plan))]))
    report.add(OK if plan["fits"] else FAIL, "memory plan",
               f"{preset} on {where}: peak {peak:.0f} of {plan['machine_gb']:.0f} GB ({name}), "
               f"{plan['margin_gb']:+.0f} GB beyond the headroom",
               "" if plan["fits"] else "A smaller preset: spark-donor; docs/hardware.md has the table.")
    bare_name, bare_peak = bare["peak"]
    report.add(OK if bare["fits"] else WARN, "without 8-bit",
               f"with AdamW's bf16 moments: peak {bare_peak:.0f} GB ({bare_name}), "
               f"{bare['margin_gb']:+.0f} GB" + ("" if bare["fits"] else ": does not fit"),
               "" if bare["fits"] else "Keep the 8-bit optimizer (bitsandbytes, else torchao) for "
               f"{preset}, or run spark-donor without it.")


def configured(preset: Optional[str], overrides):
    """The Config a run with this ``--preset`` and ``--set`` would train.

    Built the way the trainers build it, so the teacher checked here is the one they
    will load. An unknown preset is left to ``check_preset`` to report rather than
    ending the whole check here.
    """
    from brain.config import PRESETS, Config, apply_overrides, apply_preset

    cfg = apply_preset(Config(), preset) if preset in PRESETS else Config()
    return apply_overrides(cfg, overrides)


def planned(preset: Optional[str], overrides):
    """The brain a new life with this preset makes, for its memory plan: its teacher's
    vocabulary as the life takes it (``load_config`` with the preset's teacher), without
    reading the donor's or the tokenizer's files (the plan counts them by size)."""
    import dataclasses

    from brain.teachers import choose_teacher

    cfg = configured(preset, overrides)
    choice = choose_teacher(preset, "auto") if preset else None
    if choice is not None and cfg.tokenizer == "byte" and "tokenizer" not in \
            {item.partition("=")[0].strip() for item in overrides or []}:
        cfg = dataclasses.replace(cfg, tokenizer=choice.tokenizer())
    return cfg


def module_version(name: str) -> Optional[str]:
    """The version of an importable module, "" if it has none, None if it will not import.

    Anything an import raises counts as "will not import": bitsandbytes on a machine it
    has no kernels for can fail with errors other than ImportError.
    """
    try:
        module = importlib.import_module(name)
    except Exception:  # noqa: BLE001
        return None
    return str(getattr(module, "__version__", ""))


def teacher_cached(name: str) -> Optional[bool]:
    """Whether a teacher can load without a download: a local folder, or already in the
    Hugging Face cache. None when that cannot be told without the network."""
    if Path(name).is_dir():
        return True
    try:
        from huggingface_hub import try_to_load_from_cache
    except Exception:  # noqa: BLE001
        return None
    try:
        found = try_to_load_from_cache(repo_id=name, filename="config.json")
    except Exception:  # noqa: BLE001 — a malformed name, say; the load will say more
        return None
    return isinstance(found, str)


def check_teacher(
    report: Report,
    cfg,
    architecture: Optional[str] = None,
    version_of: Callable[[str], Optional[str]] = module_version,
    cached: Callable[[str], Optional[bool]] = teacher_cached,
) -> None:
    """Will the teacher actually teach? Answered without downloading anything.

    Every way a teacher fails is quiet by design. ``LanguageTeacher.load`` catches its
    own errors and the run continues on the corpus alone; a vocabulary mismatch turns
    distillation off with one line in a log. That is the right bargain on day nine and
    the wrong one on day zero, when the cause is a missing package or a mistyped
    tokenizer — so the failures that would silently cost the teacher are blocking here.
    """
    from brain.hardware import teacher_budget_note, teacher_tokenizer_problem

    from brain.teachers import model_id

    name = model_id(cfg.teacher or "")
    if not name:
        report.add(OK, "teacher", "none — language from the corpus alone")
        return

    problem = teacher_tokenizer_problem(name, cfg.tokenizer)
    if problem:
        report.add(FAIL, "teacher tokenizer",
                   f"{cfg.tokenizer!r} is not hf:{name} — distillation would be off",
                   f"Add --set tokenizer=hf:{name}. As it stands, {problem}.")
    else:
        report.add(OK, "teacher tokenizer", f"hf:{name} — distillation is defined")

    if (cfg.teacher or "").startswith("remote:"):
        # Served by another machine: nothing of it loads here, so the local loading
        # checks below do not apply. What matters is that some enrolled device hosts it.
        device = cfg.teacher.split(":", 2)[1]
        report.add(OK, "teacher", f"{name} on {'any enrolled device hosting it' if device == 'auto' else device}"
                                  f" — nothing of it runs here; without one connected, training "
                                  f"continues without distillation until one is")
        if version_of("transformers") is None:
            report.add(FAIL, "transformers", "does not import — it builds the brain's hf: tokenizer",
                       "pip install transformers")
        return

    # transformers builds the teacher and the brain's hf: tokenizer; accelerate places
    # the teacher with device_map="auto", which OpenCore.load always asks for on a GPU.
    for module, role in (("transformers", "loads the teacher and its tokenizer"),
                         ("accelerate", "places the teacher on the GPU")):
        version = version_of(module)
        if version is None:
            report.add(FAIL, module, f"does not import — it {role}",
                       f"pip install {module}. Without it the teacher does not load and "
                       f"the run carries on without one.")
        else:
            report.add(OK, module, version or "imports")

    quantize = cfg.teacher_quantize
    architecture = architecture or platform.machine()
    bf16 = teacher_budget_note(name, "none")
    if quantize not in {"none", "4bit", "8bit"}:
        report.add(WARN, "teacher quantize", f"{quantize!r} is not none/4bit/8bit",
                   f"Anything else loads unquantized in bf16: {bf16}. "
                   f"Use --set teacher_quantize=4bit if that was meant.")
    elif quantize == "none":
        report.add(OK, "teacher quantize", f"none — {bf16}")
    else:
        version = version_of("bitsandbytes")
        arm = architecture.lower() in {"aarch64", "arm64"}
        if version is None:
            report.add(
                FAIL, "bitsandbytes",
                f"does not import, and a {quantize} teacher needs it",
                "transformers refuses the quantized load without it, and the run then "
                "continues with no teacher. "
                + ("pip install bitsandbytes (on aarch64 a wheel may not exist), "
                   if arm else "pip install bitsandbytes, ")
                + f"or --set teacher_quantize=none to load it in bf16 at ~2 bytes/param: "
                  f"{bf16}.",
            )
        elif arm:
            report.add(
                WARN, "bitsandbytes",
                f"{version or 'imports'} on aarch64 — {quantize} kernels proven only by a load",
                f"On aarch64 its {quantize} path may be unavailable even though it imports. "
                f"scripts/vram_probe.py with the same --set loads the teacher and measures "
                f"it. If that load fails, --set teacher_quantize=none: bf16 costs ~2 "
                f"bytes/param, {bf16}.",
            )
        else:
            report.add(OK, "bitsandbytes",
                       f"{version or 'imports'} · {teacher_budget_note(name, quantize)}")

    where = cached(name)
    if where is False:
        report.add(
            WARN, "teacher weights", f"{name} is not in the local Hugging Face cache",
            f"It downloads at the first training step. Fetch it now (hf download {name}, "
            f"or huggingface-cli download on an older hub): a download that fails then "
            f"disables the teacher quietly, and the brain's hf: tokenizer cannot be built.",
        )
    elif where:
        report.add(OK, "teacher weights", "available without a download")


def check_disk(report: Report, corpora: Path, checkpoints: Path, smoke_test: bool = False) -> None:
    """Is there room for the corpora and the checkpoints?

    A ``--device cpu`` run is a plumbing check that fetches nothing and trains
    nothing, so holding it to the full-run budget turns a deliberate smoke test into
    a blocking failure on any machine without a spare 160 GiB. It still needs enough
    room to write a checkpoint, so the requirement is lowered rather than skipped.
    """
    budget = (("corpora disk", corpora, 2), ("checkpoint disk", checkpoints, 2)) if smoke_test \
        else (("corpora disk", corpora, 100), ("checkpoint disk", checkpoints, 60))
    for label, path, needed in budget:
        target = path if path.exists() else path.parent if path.parent.exists() else Path.cwd()
        free = shutil.disk_usage(target).free / 2**30
        if free < needed:
            report.add(FAIL, label, f"{free:.0f} GiB free, need ~{needed}",
                       f"Free space on {target}, or point --{label.split()[0]} elsewhere.")
        else:
            report.add(OK, label, f"{free:.0f} GiB free")


def check_decoding(report: Report, gpu_decode: bool, cfg=None) -> None:
    """Check media decoding: PyAV, and NVDEC when ``--gpu-decode`` asks for it (nothing to decode for a
    brain made with text alone, no frames for one without sight)."""
    from brain import modalities

    if cfg is not None and not modalities.senses(cfg):
        report.add(OK, "media decode", "nothing to decode — made with text alone")
        return
    try:
        import av
    except ImportError:
        report.add(FAIL, "PyAV", "not installed — video cannot be decoded",
                   "pip install av")
        return
    report.add(OK, "PyAV", f"{av.__version__}")

    if cfg is not None and not modalities.sees(cfg):
        report.add(OK, "video decode", "no frame is decoded — made without sight; only "
                                       "the life's sound is read")
        return
    if not gpu_decode:
        report.add(OK, "video decode", "CPU (use --gpu-decode with few workers to offload)")
        return

    try:
        available = "cuda" in av.codec.hwaccel.hwdevices_available()
    except Exception:
        available = False
    if available:
        report.add(WARN, "NVDEC", "codecs present; verified only at first decode",
                   "If it decodes nothing the run falls back to CPU and says so — "
                   "watch the first minute of the vision stage.")
    else:
        report.add(WARN, "NVDEC", "unavailable; CPU decoding will be used",
                   "Harmless. Raise --workers to keep the GPU fed.")


def check_corpora(report: Report, corpora: Path, modern_text: bool = False, cfg=None) -> None:
    """Present or not, and — the part worth knowing before a fortnight — automatic or not.

    Only one line here should ever ask anything of the owner. Everything the fetcher
    knows about arrives on its own, resumes when interrupted, and is verified before it
    counts as present; video is supplied by hand and is deliberately not fetchable.
    """
    if _FETCHER_ERROR is not None:
        report.add(WARN, "corpora", f"could not read the fetcher: {_FETCHER_ERROR}",
                   "Check scripts/fetch_corpora.py imports cleanly.")

    from brain import modalities

    sees = cfg is None or modalities.sees(cfg)
    hears = cfg is None or modalities.hears(cfg)
    pending = 0.0
    for name in SOURCES:
        label = f"corpus: {name}"
        if name == "speech" and not hears:
            report.add(OK, label, "not needed — made without hearing")
            continue
        status = status_of(name, corpora)
        if status.optional and not modern_text and not status.present:
            report.add(OK, label, "not requested — add --modern-text for modern prose")
            continue

        if status.ready:
            report.add(OK, label, f"{status.summary} — {status.folder}")
        elif status.present:
            pending += status.size_gb
            report.add(WARN, label, status.summary,
                       "An earlier fetch was interrupted. The pipeline resumes it; "
                       f"or run scripts/fetch_corpora.py --{name.replace('_', '-')}")
        else:
            pending += status.size_gb
            report.add(OK, label, status.summary)

    if pending:
        report.add(OK, "auto-fetch", f"~{pending:.0f} GiB downloads by itself before training")

    video = corpora / "video"
    if not (sees or hears):
        report.add(OK, "corpus: video", "not needed — made with text alone: it lives by "
                                        "reading")
        return
    # The same set the loader and the pipeline use — a preflight that cannot see .mov
    # footage reports an empty folder to someone who has already filled it.
    files = sorted(p for p in video.rglob("*")
                   if p.suffix.lower() in VIDEO_SUFFIXES) if video.is_dir() else []
    if files:
        transcripts = sum(1 for f in files if f.with_suffix(".transcript.jsonl").exists())
        report.add(OK, "corpus: video", f"{len(files)} files, {transcripts} transcribed "
                                        "(yours — never fetched)"
                   + ("" if sees else "; only their sound is read (made without sight)"))
        if transcripts < len(files):
            report.add(WARN, "transcripts", f"{len(files) - transcripts} without one",
                       f"python transcribe.py {video} — needed for word-to-object grounding.")
    else:
        report.add(
            WARN, "corpus: video", "empty — this is the one corpus you supply",
            f"Put 50-200 hours of footage in {video}, then run: python transcribe.py {video}. "
            "The pipeline stops at the corpora stage without it (--allow-no-video to "
            "run reading only).",
        )


def check_senses(report: Report, cfg, encode_here: bool = False, batch: int = 4,
                 enrolled: Optional[int] = None,
                 cached: Callable[[str], Optional[bool]] = teacher_cached) -> None:
    """Where the senses come from, said plainly — and what the core costs here.

    Borrowed senses (``senses=pretrained``) run their frozen encoders on the feature
    hosts; this machine never does unless ``--encode-on-coordinator`` says it may. With
    no host and no flag a run starts and pauses at its first step, so that is a
    warning here, not a surprise there."""
    from brain.hardware import training_memory
    from brain.regions.frozen import specs_for
    from brain.regions.sources import describe_choice

    from brain import modalities

    if cfg.modalities != ("text", "hearing", "vision"):
        absent = modalities.absent(cfg)
        report.add(OK, "modalities", f"{modalities.text(modalities.present(cfg))} — "
                   + "; ".join(f"made without {modalities.WORD[m]}" for m in absent)
                   + f"; feature hosts: {modalities.hosts_needed(cfg).strip()}")
    if cfg.senses != "pretrained":
        report.add(OK, "senses", "grown — " + (", ".join(
            {"vision": "vision from pixels", "hearing": "hearing from the waveform"}[m]
            for m in modalities.senses(cfg)) or "none: it reads")
            + ", every weight trained here")
        return
    try:
        memory = training_memory(cfg, batch, encoders_here=encode_here)
    except OSError as error:
        # The brain's size depends on its vocabulary, read from the teacher's tokenizer;
        # with it neither cached nor downloadable, say so rather than end the report.
        report.add(WARN, "senses", f"borrowed — size not estimated: the tokenizer "
                                   f"{cfg.tokenizer!r} could not be read ({str(error)[:120]})",
                   "Run once with network access so the tokenizer is cached, or build the "
                   "vocabulary first (scripts/build_vocabulary.py).")
        return
    report.add(OK, "senses", f"borrowed — {memory['trainable'] / 1e9:.2f}B trainable here, "
                             f"{memory['frozen_parameters'] / 1e6:.0f}M frozen elsewhere")
    if not modalities.senses(cfg):
        report.add(OK, "frozen encoders", "none — made with text alone, no feature host "
                                          "is needed")
    else:
        report.add(OK, "frozen encoders",
                   describe_choice(encode_here, not encode_here or bool(enrolled)))
    if not encode_here and enrolled == 0 and modalities.senses(cfg):
        report.add(WARN, "feature hosts", "no device is enrolled to serve the encoders",
                   "Enrol one (python -m brain.distributed pair) and start it with "
                   "python -m brain.regionparallel host --join CODE --media <its corpus "
                   "copy>; or, on one machine only, add --encode-on-coordinator. Without "
                   "either, training pauses at its first step until a host serves them.")
    if encode_here:
        for name, spec in specs_for(cfg).items():
            model = spec.get("name")
            if model and cached(model) is False:
                report.add(WARN, f"{name} weights", f"{model} is not in the local cache",
                           f"hf download {model} — --encode-on-coordinator builds it here.")
    report.add(OK, "memory here", f"<= {memory['total_gb']:.0f} GB at batch {batch}: state "
                                  f"{memory['state_gb']:.1f}, activations "
                                  f"{memory['activations_gb']:.1f}, episodic "
                                  f"{memory['episodic_gb']:.1f}, features in flight "
                                  f"{memory['features_gb']:.2f}"
               + (f", encoders {memory['encoders_gb']:.1f}" if encode_here else ""))


def check_split(report: Report, args) -> None:
    """Where ``train.py --split`` would put each sense, and why (printed in full)."""
    from brain.config import PRESETS
    from brain.regionparallel.launch import preflight_plan

    cfg = configured(args.preset, args.set)
    if cfg.senses == "pretrained":
        report.add(WARN, "split plan", "--split is for grown senses; these are borrowed",
                   "The frozen encoders run on feature hosts (--feature-hosts) and the "
                   "trainable parts stay here; nothing is split. --set senses=grown to "
                   "plan a split of grown senses.")
        return
    batch = args.batch_size or (PRESETS[args.preset]["batch_size"] if args.preset in PRESETS else 4)
    try:
        lines = preflight_plan(cfg, batch=batch, overrides=args.place, wait=args.wait_hosts,
                               device=None if args.device == "auto" else args.device)
    except Exception as error:  # noqa: BLE001 — preflight reports, it does not crash
        report.add(FAIL, "split plan", f"{type(error).__name__}: {error}")
        return
    print("\n".join(["", *lines]))
    split = [line for line in lines if "→" in line and "this machine" not in line]
    report.add(OK, "split plan", f"{len(split)} sense(s) on other parts; see the plan above"
               if split else "every sense trains here")


def main() -> None:
    """The command line (the module docstring): every check, the table, and the command that starts the
    run. Exits 1 when a check found a blocking problem."""
    parser = argparse.ArgumentParser(description="Check the machine before a long run.")
    parser.add_argument("--corpora", type=Path, default=Path("corpora"))
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--preset", default=None)
    parser.add_argument("--set", action="append", metavar="field=value",
                        help="override any Config field, as for the trainers")
    from brain import modalities

    modalities.add_argument(parser)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--gpu-decode", action="store_true")
    parser.add_argument("--modern-text", action="store_true",
                        help="report on the optional modern text corpus too")
    parser.add_argument("--days", type=float, default=14.0)
    parser.add_argument("--split", action="store_true",
                        help="report where train.py --split would train each sense")
    parser.add_argument("--place", action="append", metavar="sense=device|local")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="the batch the plan is sized for (default: the preset's)")
    parser.add_argument("--wait-hosts", type=float, default=0.0,
                        help="listen this long for region hosts (else: the devices' "
                             "last status)")
    parser.add_argument("--feature-hosts", nargs="*", default=None, metavar="DEVICE",
                        help="borrowed senses: the feature hosts that will serve them")
    parser.add_argument("--encode-on-coordinator", action="store_true",
                        help="borrowed senses: let this machine run the frozen encoders")
    args = parser.parse_args()

    print("=" * 74)
    print("  Preflight")
    print("=" * 74)

    report = Report()
    memory = check_gpu(report, args.device)
    check_preset(report, memory, args.preset, configured(args.preset, args.set))
    check_plan(report, planned(args.preset, args.set), args.preset)
    check_teacher(report, configured(args.preset, args.set))
    from brain.config import PRESETS

    try:
        from brain.distributed.devices import Registry

        enrolled = sum(1 for d in Registry().devices() if not d.revoked)
    except Exception:  # noqa: BLE001
        enrolled = None
    if args.feature_hosts:
        enrolled = len(args.feature_hosts)
    check_senses(report, planned(args.preset, args.set), args.encode_on_coordinator,
                 batch=args.batch_size or (PRESETS[args.preset]["batch_size"]
                                           if args.preset in PRESETS else 4),
                 enrolled=enrolled)
    check_disk(report, args.corpora, args.checkpoints, smoke_test=args.device == "cpu")
    check_decoding(report, args.gpu_decode, configured(args.preset, args.set))
    check_corpora(report, args.corpora, modern_text=args.modern_text,
                  cfg=configured(args.preset, args.set))
    if args.split:
        check_split(report, args)
    report.show()
    print("\nEvery corpus above is fetched automatically except video, which is yours.")

    print()
    if report.failures:
        print(f"{report.failures} blocking problem(s). Fix them before starting.")
        raise SystemExit(1)
    if report.warnings:
        print(f"Ready, with {report.warnings} warning(s) above.")
    else:
        print("Ready.")
    print(f"\n  python run_pipeline.py --days {args.days:g}"
          + (f" --preset {args.preset}" if args.preset else "")
          + "".join(f" --set {item}" for item in args.set or [] if not item.startswith("modalities="))
          + "".join(f" --modalities {item.split('=', 1)[1]}" for item in args.set or []
                    if item.startswith("modalities="))
          + (" --gpu-decode" if args.gpu_decode else "")
          + (" --encode-on-coordinator" if args.encode_on_coordinator else ""))


if __name__ == "__main__":
    main()
