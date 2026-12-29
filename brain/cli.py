"""Shared plumbing for the entry points.

Every trainer resolves a device the same way, rebuilds architecture from a checkpoint
sidecar the same way, and optionally serves the same dashboard. Keeping that in one
place is why ``train.py`` and the four module trainers are each short enough to read.
"""

from __future__ import annotations

import argparse
import threading
from dataclasses import fields, replace
from pathlib import Path
from typing import Optional, Tuple

import torch

from .config import PRESETS, Config, apply_overrides, apply_preset, read_config_sidecar


def resolve_device(choice: str = "auto") -> torch.device:
    """The torch device named by ``--device``. ``auto`` is CUDA when it is available and the CPU
    otherwise, with a note on the usual reason a GPU that is installed is not seen."""
    if choice == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        print(
            "CUDA unavailable — running on CPU. If a GPU is installed, check that the "
            "loaded kernel module matches the installed driver (a reboot usually fixes it)."
        )
        return torch.device("cpu")
    return torch.device(choice)


def _override_keys(overrides) -> set:
    return {str(o).split("=", 1)[0].strip() for o in (overrides or [])}


def load_config(
    checkpoint: Optional[Path],
    overrides,
    preset: Optional[str] = None,
    teacher: Optional[str] = None,
    vocabulary: Optional[Path] = None,
    born_with=None,
) -> Config:
    """Rebuild the architecture a checkpoint was trained with, then apply preset and --set.

    A stored sidecar always wins over a preset: resizing a model mid-run would make every
    saved tensor the wrong shape. Explicit --set wins over both — except the tokenizer,
    which is fixed for the brain's life (see below).

    ``born_with`` (``--born-with field=value``) are settings a NEW life is born with, applied
    before ``--set`` (which wins over them): a life that has a brain keeps what it was born
    with, and only says where they differ (``--set`` changes a setting of a living brain).

    ``teacher`` (``auto`` | ``none`` | a model name) applies to a NEW run only: ``auto``
    takes the per-machine recommendation in ``brain/teachers.py`` when a preset names the
    machine, and sets the brain's tokenizer to the teacher's — the trimmed ``vocabulary``
    if that file exists, the full one otherwise. Explicit ``--set teacher=`` or
    ``--set tokenizer=`` win over it. ``None`` (the conversation entry points) leaves
    the teacher alone.
    """
    carried: list = []
    stored = (read_config_sidecar(checkpoint, carried)
              if checkpoint and checkpoint.exists() else None)
    keys = _override_keys(overrides)
    if stored is not None:
        print(f"Resuming architecture from {checkpoint}.config.json")
        for line in carried:
            if line.startswith("Workspace order") and "workspace_order" in keys:
                continue        # moved by --set: said below by the override itself
            print(f"  {line}")
        if preset:
            print(f"  (ignoring --preset {preset}: the checkpoint's shape is fixed)")
        from .regions.basal_ganglia import ACTIONS

        if stored.action_dim != len(ACTIONS):
            # The one shape change that is carried forward rather than refused — see
            # brain/checkpoint.py:migrate_action_space.
            stored = replace(stored, action_dim=len(ACTIONS))
        cfg = apply_overrides(stored, overrides)
        if born_with:
            proposed = apply_overrides(cfg, [o for o in born_with if _override_keys([o]) - keys])
            differs = [f.name for f in fields(Config) if getattr(proposed, f.name) != getattr(cfg, f.name)]
            if differs:
                print("  (a new life would be born with " + ", ".join(
                    f"{name}={getattr(proposed, name)!r}" for name in differs) + "; this one keeps "
                    + ", ".join(f"{name}={getattr(cfg, name)!r}" for name in differs)
                    + ": --set changes a setting of a living brain)")
        if cfg.workspace_order != stored.workspace_order:
            print(f"Workspace order: {stored.workspace_order} → {cfg.workspace_order}. Every "
                  f"weight is kept; the workspace reads its streams in the new order and "
                  f"relearns what each may see (docs/developmental-brain.md).")
        if cfg.senses != stored.senses:
            # The one change of kind a living brain may take: its senses. The core keeps
            # its shape; the senses are replaced (the trainer's load says so plainly).
            print(f"Senses: {stored.senses} → {cfg.senses}. The core is kept; the senses "
                  f"are replaced and start untrained.")
            if cfg.senses == "pretrained" and "image_size" not in keys:
                from .config import BORROWED

                cfg = replace(cfg, image_size=BORROWED["image_size"])
        if cfg.modalities != stored.modalities:
            # What it takes in may change too: a sense gained is built fresh, one removed
            # is dropped, and the core keeps every weight (the trainer's load says so).
            from . import modalities

            gained = [m for m in cfg.modalities if m not in stored.modalities]
            lost = [m for m in stored.modalities if m not in cfg.modalities]
            print(f"Modalities: {modalities.text(stored.modalities)} → "
                  f"{modalities.text(cfg.modalities)}. The core is kept"
                  + (f"; {modalities.text(gained)} is new and starts untrained" if gained else "")
                  + (f"; {modalities.text(lost)} is removed and its weights dropped"
                     if lost else "") + ".")
        if cfg.tokenizer != stored.tokenizer:
            # The language heads are vocab x model_dim. A different vocabulary makes them
            # a different shape, load_compatible skips them with one line in the log, and
            # the brain silently loses its entire lexicon. Refused, loudly.
            raise SystemExit(
                f"This brain's vocabulary is {stored.tokenizer!r} and is fixed for its "
                f"life; --set tokenizer={cfg.tokenizer!r} would discard everything its "
                f"language path has learned. Start a new run for a new vocabulary."
            )
        if cfg.language_init != stored.language_init:
            # >>> donor: inheriting is how a life begins, not something done to one.
            raise SystemExit(
                f"This brain's language was {'inherited from ' + stored.language_init if stored.language_init else 'grown'}; "
                f"--language-init applies to a new run only (its layers are what it learned).")
            # <<< donor
        if teacher and teacher.lower() not in {"auto"} and "teacher" not in keys:
            from .teachers import choose_teacher

            choice = choose_teacher(preset, teacher)
            cfg = replace(cfg, teacher=choice.name if choice else "",
                          teacher_quantize=choice.quantize if choice else cfg.teacher_quantize)
            if choice is not None and choice.tokenizer() != cfg.tokenizer \
                    and not cfg.tokenizer.startswith("sub:"):
                print(f"!! {choice.name} must share this brain's vocabulary "
                      f"({cfg.tokenizer}); if it does not, distillation stays off.")
        return cfg

    cfg = Config()
    if preset:
        cfg = apply_preset(cfg, preset)
        print(f"Preset {preset}: {PRESETS[preset]['note']}")
    if born_with:
        print("Born with: " + " ".join(str(o) for o in born_with)
              + (" (--set after them wins)" if overrides else ""))
    cfg = apply_overrides(cfg, list(born_with or []) + list(overrides or []))

    if teacher is not None and "teacher" not in keys:
        from .teachers import choose_teacher, describe

        if teacher.strip().lower() == "auto" and not preset:
            choice = None
            print("Teacher: none (name a preset, or --teacher <model>, to learn language "
                  "from a teacher from day one)")
        else:
            choice = choose_teacher(preset, teacher)
            print(f"Teacher: {describe(choice)}")
        if choice is not None:
            trimmed = str(vocabulary) if vocabulary and Path(vocabulary).exists() else None
            cfg = replace(cfg, teacher=choice.name, teacher_quantize=choice.quantize)
            if "tokenizer" not in keys:
                cfg = replace(cfg, tokenizer=choice.tokenizer(trimmed))
                print(f"  vocabulary for life: {cfg.tokenizer}"
                      + ("" if trimmed else "  (run scripts/build_vocabulary.py first to "
                         "cut it to your corpus)"))
    # >>> donor: inherited language — the core's width follows the donor (a new run only;
    # a resumed brain keeps the shape its sidecar recorded).
    from .regions import donor

    if donor.enabled(cfg):
        try:
            cfg = donor.resolve(cfg)
        except donor.DonorError as error:
            raise SystemExit(f"--language-init {cfg.language_init}: {error}") from None
        if cfg.tokenizer == "byte":
            raise SystemExit("A brain that inherits language speaks its teacher's vocabulary: "
                             "name a teacher (--teacher, or a preset) or --set tokenizer=hf:<model>.")
    # <<< donor
    if preset and cfg.modalities != Config().modalities:
        # The preset's note is for a brain with every sense; say what this one costs.
        from . import modalities

        try:
            print(f"  made with {modalities.describe_run(cfg, PRESETS[preset]['batch_size'])}")
        except Exception as error:     # never stop a run over a report
            print(f"  made with {modalities.text(cfg.modalities)} (size not estimated: "
                  f"{type(error).__name__})")
    return cfg


def common_arguments(parser: argparse.ArgumentParser, checkpoint: str) -> argparse.ArgumentParser:
    """Add the options every trainer shares to ``parser`` and return it: the checkpoint (defaulting
    to ``checkpoint``), teacher, batch and logging sizes, device, dashboard, preset and ``--set``
    overrides, and the modality, donor and feature-host options their own modules define."""
    parser.add_argument("--checkpoint", type=Path, default=Path(checkpoint))
    parser.add_argument("--teacher", default="auto",
                        help="auto (per preset) | none | a model name; new runs only")
    parser.add_argument("--vocabulary", type=Path, default=Path("checkpoints/vocabulary.json"),
                        help="trimmed teacher vocabulary from scripts/build_vocabulary.py")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=0, help="0 runs until stopped")
    parser.add_argument("--save-every", type=int, default=1_000)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--device", default="auto", help="auto/cuda/cpu")
    parser.add_argument("--viz", action="store_true", help="serve the training dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument(
        "--preset", choices=sorted(PRESETS),
        help="size the brain for a given card (16gb/24gb/32gb/cpu)",
    )
    parser.add_argument(
        "--set", action="append", metavar="field=value", help="override any Config field"
    )
    # What it is made to take in: --modalities text[,hearing[,vision]] (as --set).
    from . import modalities

    modalities.add_argument(parser)
    # >>> donor: --language-init donor:<model> (as --set language_init=...)
    from .regions import donor

    donor.add_argument(parser)
    # <<< donor
    # Borrowed senses (senses=pretrained): where their frozen encoders run.
    from .regionparallel.launch import add_feature_arguments

    add_feature_arguments(parser)
    return parser


def start_dashboard(host: str, port: int) -> Tuple[object, object]:
    """Serve the training dashboard on a background thread. Returns (broadcast, publisher)."""
    from .interface.server import Broadcast, create_app

    broadcast = Broadcast()
    app = create_app(session=None, dashboard=broadcast, mode="training")

    def run() -> None:
        import uvicorn

        uvicorn.run(app, host=host, port=port, log_level="error")

    threading.Thread(target=run, daemon=True).start()
    print(f"Dashboard: http://{host}:{port}")
    return broadcast, app


def vram_gigabytes(device: torch.device) -> float:
    """The most GPU memory this process has allocated on ``device`` so far, in GiB (0 off CUDA)."""
    if device.type != "cuda":
        return 0.0
    return torch.cuda.max_memory_allocated(device) / 2**30


def format_metrics(metrics: dict, keys: Tuple[str, ...]) -> str:
    """One log line of ``key=value`` pairs for the ``keys`` present in ``metrics``, floats to four
    places; keys that are missing are left out."""
    parts = []
    for key in keys:
        value = metrics.get(key)
        if isinstance(value, float):
            parts.append(f"{key}={value:.4f}")
        elif value is not None:
            parts.append(f"{key}={value}")
    return " ".join(parts)
