"""Entry point: let the being live, act, and learn in the 3D world.

Shares the same checkpoint as ``train.py`` (video-feed training), so a brain can be
pretrained on media and then continue learning to walk and vocalize here — or the
other way around.

    python embody.py --viz                 # open http://127.0.0.1:8080
    python embody.py --viz --steps 50000   # run for a fixed number of steps
"""

from __future__ import annotations

import os

# Reduce allocator fragmentation so the large model fits with headroom on 16 GB.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from pathlib import Path

import torch

from brain import Brain, Config
from brain.config import apply_overrides, read_config_sidecar
from brain.embodiment import EmbodiedTrainer, World, WorldConfig
from brain.viz import VizServer


def main() -> None:
    parser = argparse.ArgumentParser(description="Embodied simulation with live brain visualization.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/brain.pt"))
    parser.add_argument("--steps", type=int, default=0, help="0 means run until interrupted")
    parser.add_argument("--save-every", type=int, default=2_000)
    parser.add_argument("--update-every", type=int, default=8)
    parser.add_argument("--narrate-every", type=int, default=150,
                        help="steps between unprompted self-descriptions (0 disables)")
    parser.add_argument("--full-brain", action="store_true",
                        help="train the whole brain (slower); default trains only the sensorimotor path")
    parser.add_argument("--lr", type=float, default=None, help="embodied learning rate")
    parser.add_argument("--viz", action="store_true", help="serve the browser dashboard")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--device", default="auto", help="auto/cuda/cpu")
    parser.add_argument(
        "--set", action="append", metavar="field=value", help="Override any Config field"
    )
    args = parser.parse_args()

    # Match the architecture the checkpoint was trained with, so the body inherits the brain.
    stored = read_config_sidecar(args.checkpoint) if args.checkpoint.exists() else None
    cfg = apply_overrides(stored or Config(), args.set)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )

    model = Brain(cfg)
    world = World(cfg, WorldConfig())
    viz = VizServer(args.host, args.port).start() if args.viz else None
    trainer = EmbodiedTrainer(model, cfg, device, world=world, viz=viz, update_every=args.update_every,
                              narrate_every=args.narrate_every, motor_only=not args.full_brain, lr=args.lr)

    if args.checkpoint.exists():
        trainer.load(args.checkpoint)
        print(f"Resumed from {args.checkpoint} (step {trainer.steps}).")

    try:
        trainer.run(max_steps=args.steps, save_path=args.checkpoint, save_every=args.save_every)
    except KeyboardInterrupt:
        print("\nStopping; saving checkpoint…")
        trainer.save(args.checkpoint)
    finally:
        if viz is not None:
            viz.stop()


if __name__ == "__main__":
    main()
