"""Entry point: the lifecycle — one brain, every corpus, eighteen simulated years.

This is the joint stage. It expects the three module trainers to have run first, and
merges whatever it finds via ``load_compatible``, which copies every tensor whose name
and shape still match. Running it from scratch works too; it is simply slower and gives
you less to look at while you wait.

    python train.py corpora/ --viz
    python train.py corpora/ --viz --set model_dim=1792 --batch-size 8

One brain across several machines (docs/region-parallel.md): the core here, the senses
on the owner's enrolled devices, placed from what each one measured.

    python train.py corpora/ --preset spark --split
    python train.py corpora/ --preset spark --split --place vision=pc32 --fallback-local

Borrowed senses (the presets' ``senses=pretrained``): the frozen encoders run on the
feature hosts (``python -m brain.regionparallel host --join CODE --media <its copy>``),
never here; with none serving an encoder, training pauses until one does.

    python train.py corpora/ --preset spark
    python train.py corpora/ --preset spark --feature-hosts pc32 pc16
    python train.py corpora/ --preset 16gb --encode-on-coordinator   # one machine
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import time
from pathlib import Path

from torch.utils.data import DataLoader

from brain import Brain
from brain.cli import common_arguments, format_metrics, load_config, resolve_device, start_dashboard, vram_gigabytes
from brain.curriculum import Curriculum
from brain.hardware import loader_settings
from brain.runlock import acquire, release
from brain.data import (
    LivedReadingDataset, MediaWindowDataset, MixedCorpusSampler, SpeechCorpusDataset,
    TextCorpusDataset,
)
from brain.eval import CollapseMonitor
from brain.regionparallel.launch import (
    add_split_arguments, corpus_roots, start_features, start_split,
)
from brain.training import LifespanTrainer

# Pinned host memory exists so the copy to the device can overlap compute. On a unified
# pool — a Grace Blackwell desktop, where the CPU and GPU share one coherent LPDDR5X
# bank — there is no copy to overlap, and pinning is a wasted memcpy into the very pool
# the model is competing for.
_PIN = loader_settings()["pin_memory"]

LOGGED = ("loss", "pixels", "features", "audio_recon", "world", "slots", "audio_visual", "grounding", "bits_per_byte", "ctc")


def build_corpora(root: Path, cfg, args, frames: bool = True):
    """Whatever subdirectories exist become the diet; missing ones are simply absent.

    ``frames=False`` when borrowed senses are served by feature hosts: they read the
    pixels from their own copies, so this machine decodes no frame into memory.

    Only what the brain is made to take in (``cfg.modalities``): without sight the
    life's video stream is never decoded (its sound and transcripts are the media);
    without hearing there is no speech corpus; with text alone the lived experience is
    reading (``LivedReadingDataset``) and nothing in video/ is read at all."""
    from brain import modalities

    sees, hears = modalities.sees(cfg), modalities.hears(cfg)
    loaders = {}
    if not (sees or hears):
        if (root / "text").is_dir():
            loaders["media"] = DataLoader(
                LivedReadingDataset(root / "text", cfg, sequence_length=cfg.sequence_length,
                                    seed=1),
                batch_size=args.batch_size, num_workers=max(args.workers // 2, 0),
                pin_memory=_PIN, drop_last=True,
            )
    elif (root / "video").is_dir() or root.suffix.lower() in MediaWindowDataset.SUPPORTED:
        media_root = root / "video" if (root / "video").is_dir() else root
        loaders["media"] = DataLoader(
            MediaWindowDataset(media_root, cfg, sequence_length=cfg.sequence_length,
                               frames=frames and sees, video=sees),
            batch_size=args.batch_size, num_workers=args.workers,
            pin_memory=_PIN, drop_last=True,
            persistent_workers=args.workers > 0,
        )
    if (root / "text").is_dir():
        loaders["text"] = DataLoader(
            TextCorpusDataset(root / "text", cfg, sequence_length=cfg.sequence_length),
            batch_size=args.batch_size, num_workers=max(args.workers // 2, 0),
            pin_memory=_PIN, drop_last=True,
        )
    if (root / "speech").is_dir() and hears:
        loaders["speech"] = DataLoader(
            SpeechCorpusDataset(root / "speech", cfg),
            batch_size=args.batch_size, num_workers=max(args.workers // 2, 0),
            collate_fn=SpeechCorpusDataset.collate, pin_memory=_PIN, drop_last=True,
        )
    if not loaders:
        raise SystemExit(
            f"No corpora under {root}. Expected video/, text/, speech/ — "
            "run scripts/prepare_all.sh to build them."
        )
    return loaders


def main() -> None:
    """The lifecycle: the senses split across machines (--split) or served by feature hosts
    (borrowed senses), the trainer loaded from --checkpoint (or a new life begun), the core across its
    core shards where named; then it trains, the corpora mixed by the curriculum's diet for its age,
    logging, publishing to the dashboard (--viz, whose save, stop and pause are honoured between steps)
    and saving every --save-every steps, until the lifecycle is complete, --max-steps, or Ctrl-C.
    However it ends, it saves."""
    parser = argparse.ArgumentParser(description="Train the whole brain over its lifecycle.")
    parser.add_argument("corpora", type=Path, help="folder holding video/ text/ speech/")
    common_arguments(parser, "checkpoints/brain.pt")
    add_split_arguments(parser)
    # The core across machines (brain/regionparallel/pipeline.py): the workspace's later
    # layers on enrolled core shards, over the core's own link only (corelink.py).
    parser.add_argument("--core-shard", action="append", default=[], metavar="NAME",
                        help="an enrolled device (./hbp add NAME) that holds part of the workspace")
    parser.add_argument("--core-link", action="append", default=[], metavar="CIDR",
                        help="the core link's network: the direct cable's own subnet")
    parser.add_argument("--core-address", default="", help="this machine's address on the core link")
    parser.add_argument("--core-bounds", default="", help="where the stages cut, e.g. 0,8,24 (default: by memory)")
    parser.add_argument("--core-micro-batches", type=int, default=2)
    args = parser.parse_args()

    cfg = load_config(args.checkpoint, args.set, getattr(args, 'preset', None),
                      teacher=args.teacher, vocabulary=args.vocabulary)
    device = resolve_device(args.device)

    if cfg.senses == "pretrained" and args.split:
        raise SystemExit("--split trains grown senses elsewhere; borrowed senses are "
                         "served by feature hosts (--feature-hosts).")

    # --split: the core here, each sense the plan places elsewhere on its region host.
    regions = plan = region_server = None
    if args.split:
        regions, plan, region_server = start_split(args, cfg, device, args.corpora,
                                                   batch=args.batch_size)

    # Borrowed senses: their frozen encoders on the feature hosts (or here, only when
    # the owner said --encode-on-coordinator).
    features = None
    from brain import modalities

    if cfg.senses == "pretrained" and modalities.senses(cfg):   # none: no host needed
        features, region_server = start_features(args, cfg, device,
                                                 corpus_roots(args.corpora)[0])

    curriculum = Curriculum(cfg)
    trainer = LifespanTrainer(
        Brain(cfg), cfg, device,
        total_steps=args.max_steps or 200_000,
        curriculum=curriculum,
        regions=regions,
        features=features,
    )
    trainer.feature_depth = args.feature_depth
    if plan is not None:
        trainer.fallback_rows = plan.fallback_rows
    if args.checkpoint.exists():
        trainer.load(args.checkpoint)
    else:
        trainer.begin_life()          # a new brain: reading starts from the teacher's lexicon
    core = None
    if args.core_shard:
        from brain.regionparallel.pipeline import start_core

        core = start_core(trainer, args.core_shard, args.core_address, args.core_link,
                          micro_batches=args.core_micro_batches,
                          bounds=[int(b) for b in args.core_bounds.split(",")] if args.core_bounds else None)

    from brain.regions.sources import LocalFeatures

    loaders = build_corpora(args.corpora, cfg, args,
                            frames=features is None or isinstance(features, LocalFeatures))
    # Callable weights, re-read every batch, so the diet shifts continuously with age
    # rather than in jumps at stage boundaries.
    sampler = MixedCorpusSampler(loaders, curriculum.diet)
    print(f"Corpora: {', '.join(sorted(loaders))} · stage {curriculum.stage.name}")
    print(f"Made with {modalities.text(modalities.present(cfg))}"
          + "".join(f" · {line}" for line in modalities.made_without(modalities.absent(cfg))))

    monitor = CollapseMonitor()
    publisher = None
    if args.viz:
        from brain.interface.publish import TrainingPublisher

        broadcast, _ = start_dashboard(args.host, args.port)
        # Numbers only: this loop gives the publisher no model outputs, so the dashboard's picture
        # and sound panels (and a vocoder to voice them) would have nothing to show.
        publisher = TrainingPublisher(broadcast, cfg)

    # Record that the GPU is busy, so chat.py and live.py fall back to the CPU rather
    # than racing this process for VRAM and killing one of the two.
    acquire(args.checkpoint.parent, stage="lifecycle", port=args.port, device=str(device),
            checkpoint=str(args.checkpoint))

    started, last = time.time(), time.time()
    stopping = False
    try:
        # One batch ahead when the teacher is remote: the next text batch's targets are
        # computed on the teacher's machine while this one trains (see
        # LifespanTrainer.lookahead). With a local teacher this is the sampler itself.
        for source, batch in trainer.lookahead(sampler):
            # Controls arrive from the dashboard and are honoured between steps, so a
            # click never interrupts a backward pass or a checkpoint write.
            if publisher is not None:
                for command in broadcast.take_commands():
                    if command == "save":
                        print("  [dashboard] checkpoint requested")
                        trainer.save(args.checkpoint)
                    elif command == "stop":
                        print("  [dashboard] stop requested")
                        stopping = True
                if stopping:
                    break
                while broadcast.paused:
                    print("  [dashboard] paused — GPU idle, nothing lost", flush=True)
                    time.sleep(5)
                    for command in broadcast.take_commands():
                        if command == "save":
                            trainer.save(args.checkpoint)
                        elif command == "stop":
                            stopping = True
                    if stopping:
                        break
                if stopping:
                    break

            metrics = trainer.step(source, batch)

            if source == "media":
                collapse = monitor.observe(workspace=trainer.metrics.get("_workspace"))
                metrics.update(collapse)

            if trainer.steps % args.log_every == 0:
                rate = args.log_every / max(time.time() - last, 1e-6)
                last = time.time()
                waits = tuple(k for k in metrics if k.startswith("split_") and "wait" in k)
                print(
                    f"step={trainer.steps} age={curriculum.age_years:.4f}y "
                    f"[{curriculum.stage.name}] src={source} "
                    f"{format_metrics(metrics, LOGGED + waits)} {rate:.2f} steps/s"
                )
                if publisher is not None:
                    publisher.publish(
                        metrics, curriculum=curriculum,
                        extra={
                            "throughput": rate,
                            "vram": vram_gigabytes(device),
                            "episodes": len(trainer.episodic),
                            "collapsing": monitor.is_collapsing(),
                        },
                    )

            if trainer.steps % args.save_every == 0:
                trainer.save(args.checkpoint)
            if curriculum.finished:
                print(f"\nLifecycle complete: {curriculum.age_years:.1f} simulated years.")
                break
            if args.max_steps and trainer.steps >= args.max_steps:
                break
    except KeyboardInterrupt:
        print("\nStopping; saving.")
    finally:
        # Saved before the run lock goes: while the lock is held a night, a sleep or a life
        # starting on this checkpoint waits (brain/agency/sleep.py: training_on). Let go first,
        # one could load the checkpoint from before this save and later save over it.
        try:
            trainer.save(args.checkpoint)       # whole: the core shards' layers gathered by name
        finally:
            release(args.checkpoint.parent)
        if core is not None:
            core.stop()
        hours = (time.time() - started) / 3600
        print(f"Saved {args.checkpoint} at step {trainer.steps} after {hours:.2f}h.")
        if trainer.regions is not None:
            trainer.regions.close()
        if getattr(features, "pool", None) is not None:
            features.pool.stop()
        if region_server is not None:
            region_server.stop()


if __name__ == "__main__":
    main()
