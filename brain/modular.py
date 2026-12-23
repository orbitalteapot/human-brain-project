"""Growing the organs: training one capability at a time.

Training the whole brain end-to-end on video is the slowest possible route to any of
this. Video decoding dominates the wall clock, most of what language needs has nothing
to do with pixels, and when something fails to learn there is no way to tell which part
failed.

So each capability trains alone first, against its own corpus and its own metric, and
``load_compatible`` merges the results into one brain afterwards — it copies every
tensor whose name and shape still match, which is exactly what module-wise pretraining
needs and was already in the codebase.

Every weight is still trained from scratch. The sensory cortices simply develop before
the whole mind runs, which is roughly the order it happens in anyway.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Sequence, Tuple

import torch

from .brain import Brain
from .cli import format_metrics, load_config, resolve_device, start_dashboard, vram_gigabytes
from .curriculum import Curriculum
from .runlock import acquire, release
from .training import LifespanTrainer


def run_module(
    name: str,
    source: str,
    args,
    loader_factory: Callable[[object], Iterable],
    logged: Sequence[str],
    trainable_prefixes: Optional[Tuple[str, ...]] = None,
    evaluate: Optional[Callable[[LifespanTrainer], Dict[str, float]]] = None,
    force_gates: Optional[Dict[str, float]] = None,
) -> None:
    """Train one module to its gate, then save a checkpoint the lifecycle can merge."""
    cfg = load_config(args.checkpoint, args.set, getattr(args, 'preset', None),
                      teacher=args.teacher, vocabulary=args.vocabulary)
    device = resolve_device(args.device)

    curriculum = Curriculum(cfg)
    if force_gates:
        # A module trainer is not living a lifecycle; its objective is on from step one.
        curriculum.experience_seconds = cfg.target_experience_seconds

    model = Brain(cfg)

    # Freeze before the optimizer is built, so frozen regions never enter a parameter
    # group at all. Freezing afterwards leaves them in the optimizer's state, relying on
    # every backend to skip a parameter whose gradient is None.
    if trainable_prefixes:
        for parameter_name, parameter in model.named_parameters():
            parameter.requires_grad_(parameter_name.split(".", 1)[0] in trainable_prefixes)
        active = sum(p.numel() for p in model.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
        print(f"Training {name}: {active/1e6:.1f}M active, {frozen/1e6:.1f}M frozen")

    # Borrowed senses: their frozen encoders on the feature hosts (or here only with
    # --encode-on-coordinator). Reading alone needs neither.
    features = feature_server = None
    if cfg.senses == "pretrained" and source != "text":
        from .regionparallel.launch import start_features

        corpus = getattr(args, "corpus", None)
        features, feature_server = start_features(
            args, cfg, device, corpus if source == "media" else None,
            raw_only=source != "media")

    trainer = LifespanTrainer(
        model, cfg, device, total_steps=args.max_steps or 100_000, curriculum=curriculum,
        features=features,
    )
    trainer.feature_depth = getattr(args, "feature_depth", trainer.feature_depth)
    if args.checkpoint.exists():
        trainer.load(args.checkpoint)
    else:
        trainer.begin_life()          # a new brain: reading starts from the teacher's lexicon

    loader = loader_factory(cfg)
    publisher = None
    if args.viz:
        from .interface.publish import TrainingPublisher

        broadcast, _ = start_dashboard(args.host, args.port)
        publisher = TrainingPublisher(broadcast, cfg)

    acquire(args.checkpoint.parent, stage=name, port=args.port, device=str(device),
            checkpoint=str(args.checkpoint))

    started, last = time.time(), time.time()
    iterator = iter(loader)
    stopping = False
    try:
        while True:
            # Dashboard controls, honoured between steps so a click never interrupts a
            # backward pass or a checkpoint write. The module trainers need this as much
            # as the lifecycle does — they are where most of a long run is spent.
            if publisher is not None:
                for command in broadcast.take_commands():
                    if command == "save":
                        print(f"[{name}] checkpoint requested from the dashboard")
                        trainer.save(args.checkpoint)
                    elif command == "stop":
                        print(f"[{name}] stop requested from the dashboard")
                        stopping = True
                while broadcast.paused and not stopping:
                    print(f"[{name}] paused — GPU idle, nothing lost", flush=True)
                    time.sleep(5)
                    for command in broadcast.take_commands():
                        if command == "save":
                            trainer.save(args.checkpoint)
                        elif command == "stop":
                            stopping = True
                if stopping:
                    break

            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)

            metrics = trainer.step(source, batch)

            if trainer.steps % args.log_every == 0:
                rate = args.log_every / max(time.time() - last, 1e-6)
                last = time.time()
                print(
                    f"[{name}] step={trainer.steps} "
                    f"{format_metrics(metrics, tuple(logged))} {rate:.2f} steps/s"
                )
                if publisher is not None:
                    publisher.publish(
                        metrics, curriculum=curriculum,
                        extra={"throughput": rate, "vram": vram_gigabytes(device), "module": name},
                    )

            if evaluate is not None and trainer.steps % (args.log_every * 20) == 0:
                scores = evaluate(trainer)
                print(f"[{name}] held-out: {format_metrics(scores, tuple(scores))}")

            if trainer.steps % args.save_every == 0:
                trainer.save(args.checkpoint)
            if args.max_steps and trainer.steps >= args.max_steps:
                break
    except KeyboardInterrupt:
        print("\nStopping; saving.")
    finally:
        release(args.checkpoint.parent)
        trainer.save(args.checkpoint)
        if getattr(features, "pool", None) is not None:
            features.pool.stop()
        if feature_server is not None:
            feature_server.stop()
        print(
            f"[{name}] saved {args.checkpoint} at step {trainer.steps} "
            f"after {(time.time() - started)/3600:.2f}h."
        )
