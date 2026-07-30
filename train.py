"""Entry point: train the brain on a lifespan of raw audiovisual experience."""

from __future__ import annotations

import os

# Reduce allocator fragmentation so the large model fits with headroom on 16 GB.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from brain import Brain, Config, LifespanTrainer, MediaWindowDataset
from brain.config import apply_overrides, read_config_sidecar


def resolve_device(choice: str) -> torch.device:
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(choice)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train a raw-pixel, object-centric video learner. Generate optional "
            "timestamped *.transcript.jsonl sidecars using any ASR model."
        )
    )
    parser.add_argument("media_root", type=Path)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("checkpoints/brain.pt")
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=1_000)
    parser.add_argument("--log-every", type=int, default=25, help="steps between progress logs")
    parser.add_argument(
        "--max-steps", type=int, default=0, help="0 means run to configured lifespan"
    )
    parser.add_argument("--device", default="auto", help="auto/cuda/cpu")
    parser.add_argument(
        "--set",
        action="append",
        metavar="field=value",
        help="Override any Config field, e.g. --set model_dim=1536 --set num_object_slots=16",
    )
    args = parser.parse_args()

    # On resume, rebuild the exact architecture the checkpoint was trained with;
    # otherwise start from defaults. CLI --set overrides apply on top either way.
    stored = read_config_sidecar(args.checkpoint) if args.checkpoint.exists() else None
    if stored is not None:
        print(f"Resuming with architecture from {args.checkpoint}.config.json")
    cfg = apply_overrides(stored or Config(), args.set)

    device = resolve_device(args.device)
    dataset = MediaWindowDataset(args.media_root, cfg, repeat=True)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
        prefetch_factor=2 if args.workers > 0 else None,
        drop_last=True,
    )

    model = Brain(cfg)
    trainer = LifespanTrainer(model, cfg, device)
    if args.checkpoint.exists():
        trainer.load(args.checkpoint)

    total_videos = len(dataset.paths)
    print(f"Streaming {total_videos} video(s) in a loop; Ctrl-C to stop.")
    seen_videos: set = set()

    for batch in loader:
        metrics = trainer.pretrain_step(batch)

        # Track which files are being watched and how far through each is.
        watching = {}
        paths, progress = batch.get("path"), batch.get("progress")
        if paths is not None and progress is not None:
            for file_path, fraction in zip(paths, progress.tolist()):
                watching[file_path] = max(watching.get(file_path, 0.0), fraction)
                if fraction >= 0.98:
                    seen_videos.add(file_path)

        if trainer.steps % args.log_every == 0:
            print(
                f"step={trainer.steps} age={metrics['age_years']:.4f}y "
                f"loss={metrics['loss']:.4f} pixels={metrics['pixels']:.4f} "
                f"speech={metrics['speech']:.4f} lang={metrics['language']:.4f} "
                f"gate={metrics['speech_gate']:.2f}"
            )
            if watching:
                now = " · ".join(
                    f"{Path(p).name} {f * 100:.0f}%" for p, f in sorted(watching.items())
                )
                print(f"  watching: {now}")
            print(f"  videos seen: {len(seen_videos)}/{total_videos} (looping until stopped)")

        if trainer.steps % args.save_every == 0:
            trainer.save(args.checkpoint)
        if trainer.developmental_seconds >= cfg.target_experience_seconds:
            break
        if args.max_steps and trainer.steps >= args.max_steps:
            break

    trainer.save(args.checkpoint)


if __name__ == "__main__":
    main()
