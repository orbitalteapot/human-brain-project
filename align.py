"""Train the projector — the only training this system requires.

The vision tower is frozen, the language core is frozen, and gradients reach the
projector alone. That is what fits the job on one consumer GPU: a few tens of
millions of parameters and hours rather than months.

    python align.py corpora/video --core open:Qwen/Qwen2.5-7B-Instruct --quantize 4bit
    python align.py corpora/video --steps 4000 --out checkpoints/projector.pt

Supervision comes from each film's own dialogue, so every film needs a transcript
sidecar. Make them with the transcriber that ships with this project:

    python transcribe.py corpora/video/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


from brain.core import CoreSpec, build_core
from brain.film.align import AlignSettings, ProjectorTrainer, alignment_score, pairs_from_film
from brain.film.decode import find_films
from brain.perception import VisionProjector, VisionSpec, build_vision


def main() -> None:
    """Trains the projector: the core and vision tower named, each film's scenes paired with its
    dialogue (from its transcript sidecar), some pairs held out to score scene-to-text matching
    before and after, then training and the projector saved to --out."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("videos", type=Path, help="folder of films with transcript sidecars")
    parser.add_argument("--out", type=Path, default=Path("checkpoints/projector.pt"))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--fps", type=float, default=0.5)
    parser.add_argument("--frame-size", type=int, default=224)
    parser.add_argument("--latents", type=int, default=16)
    parser.add_argument("--holdout", type=int, default=32, help="pairs kept for scoring")

    parser.add_argument("--core", default="scratch:350m")
    parser.add_argument("--quantize", default="none", choices=["none", "4bit", "8bit"])
    parser.add_argument("--tokenizer", default="")
    parser.add_argument("--vision", default="open:google/siglip-base-patch16-224")
    args = parser.parse_args()

    kind, _, rest = args.core.partition(":")
    spec = (
        CoreSpec(kind="open", name=rest, quantize=args.quantize)
        if kind == "open"
        else CoreSpec(kind="scratch", preset=rest or "350m", tokenizer_path=args.tokenizer)
    )
    core = build_core(spec)

    legacy = None
    if args.vision.startswith("scratch"):
        from brain.config import Config

        legacy = Config()
    vision = build_vision(
        VisionSpec(
            kind="open" if args.vision.startswith("open") else "scratch",
            name=args.vision.partition(":")[2] or "google/siglip-base-patch16-224",
            image_size=args.frame_size,
        ),
        legacy,
    ).to(core.device)

    films = find_films(args.videos)
    if not films:
        raise SystemExit(f"no films under {args.videos}")
    print(f"{len(films)} films · core {args.core} · vision {args.vision}")

    settings = AlignSettings(
        fps=args.fps, frame_size=args.frame_size, batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
    pairs = []
    for film in films:
        try:
            found = pairs_from_film(film, vision, settings, core.device, core.dtype)
        except OSError as error:
            print(f"  skipped {film.name}: {error}")
            continue
        print(f"  {film.name}: {len(found)} scene/dialogue pairs")
        pairs.extend(found)

    if not pairs:
        raise SystemExit(
            "no training pairs. Every film needs a transcript sidecar — run "
            "transcribe.py over the folder first."
        )

    holdout = pairs[: args.holdout] if len(pairs) > args.holdout * 2 else []
    training = pairs[len(holdout):]
    print(f"{len(training)} training pairs, {len(holdout)} held out\n")

    projector = VisionProjector(
        vision_dim=vision.output_dim, core_dim=core.hidden_size, latents=args.latents
    ).to(core.device)
    trainer = ProjectorTrainer(core, projector, settings)

    if holdout:
        before = alignment_score(core, projector, holdout)
        print(f"before: scene-to-text match {before['accuracy']:.1%} "
              f"(chance {before['chance']:.1%})")

    def report(event: dict) -> None:
        print(f"  step {event['step']}/{event['steps']}  loss {event['mean_loss']:.4f}")

    trainer.fit(training, steps=args.steps, on_progress=report)
    trainer.save(args.out)
    print(f"\nProjector saved to {args.out}")

    if holdout:
        after = alignment_score(core, projector, holdout)
        print(f"after:  scene-to-text match {after['accuracy']:.1%} "
              f"(chance {after['chance']:.1%})")
        if after["accuracy"] <= after["chance"] * 1.5:
            print(
                "\nThat is at or near chance: the projector has not learned to carry "
                "scene information. More films, more steps, or a stronger vision tower."
            )


if __name__ == "__main__":
    sys.exit(main())
