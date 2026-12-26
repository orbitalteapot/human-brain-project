"""Watch a film, then ask it what happened.

    python watch.py film.mp4                              # watch, then ask interactively
    python watch.py film.mp4 --ask "how does it end?"     # one question
    python watch.py --memory memories/film.pt             # re-open a film already watched
    python watch.py film.mp4 --eval questions.jsonl       # grade it

The core is chosen with ``--core``:

    --core open:Qwen/Qwen2.5-7B-Instruct --quantize 4bit    borrowed weights, ~5 GB
    --core scratch:1b --tokenizer tok.json                  every weight yours

An open core is what makes the capability real today. A scratch core is what makes it
yours, and it will be markedly worse at answering until it has seen far more text
than one GPU can deliver quickly. Both are supported deliberately; see docs/films.md,
"On borrowing weights".
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from brain.core import CoreSpec, build_core
from brain.film import FilmMemory, FilmQuestioner, FilmWatcher, WatchSettings
from brain.perception import VisionProjector, VisionSpec, build_vision


def parse_core(spec: str, quantize: str, tokenizer: str, context: int) -> CoreSpec:
    """``--core`` as a core's spec: ``open:NAME`` a borrowed model (``quantize`` applies), anything
    else a scratch core of that preset (350m by default) with ``tokenizer``; ``context`` extends its
    window."""
    kind, _, rest = spec.partition(":")
    if kind == "open":
        return CoreSpec(kind="open", name=rest, quantize=quantize, max_context=context)
    return CoreSpec(
        kind="scratch", preset=rest or "350m", tokenizer_path=tokenizer, max_context=context
    )


def build_stack(args):
    """Core, vision tower, and the projector between them."""
    core = build_core(parse_core(args.core, args.quantize, args.tokenizer, args.context))
    print(f"Core        {args.core} · hidden {core.hidden_size} · {core.device}")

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
    print(f"Vision      {args.vision} · dim {vision.output_dim} · {vision.image_size}px")

    projector = VisionProjector(
        vision_dim=vision.output_dim, core_dim=core.hidden_size, latents=args.latents
    ).to(core.device)
    if args.projector and Path(args.projector).exists():
        payload = torch.load(args.projector, map_location=core.device, weights_only=False)
        projector.load_state_dict(payload["projector"])
        print(f"Projector   loaded from {args.projector}")
    else:
        print(
            "Projector   UNTRAINED — descriptions will be meaningless until it is "
            "aligned. Run align.py first."
        )
    return core, vision, projector


def progress(event: dict) -> None:
    """Prints a line for each stage of watching a film that the watcher reports."""
    stage = event.get("stage")
    if stage == "scene":
        summary = (event.get("summary") or "")[:90]
        print(f"  scene {event['scene']}/{event['total']}  {event['timestamp']}  {summary}")
    elif stage == "decoded":
        print(f"  decoded {event['frames']} frames ({event['duration']:.0f}s of film)")
    elif stage == "segmented":
        print(f"  cut into {event['scenes']} scenes")
    elif stage == "done":
        print(f"  done: {event['scenes']} scenes in {event['seconds']}s")
    elif stage in {"encoded", "synopsis"}:
        print(f"  {stage}")


def main() -> None:
    """Watches the film (or re-opens a film memory with --memory), saving the memory and a readable
    copy beside it, and prints its synopsis. Then it grades it (--eval, the results also in
    filmqa_results.json), answers the --ask questions, or takes questions at the prompt until Ctrl-D."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("film", nargs="?", type=Path, help="the film to watch")
    parser.add_argument("--memory", type=Path, help="load a film already watched")
    parser.add_argument("--save", type=Path, help="where to write the film memory")
    parser.add_argument("--ask", action="append", default=[], help="ask and exit")
    parser.add_argument("--eval", type=Path, help="grade against a JSONL question set")

    parser.add_argument("--core", default="scratch:350m")
    parser.add_argument("--quantize", default="none", choices=["none", "4bit", "8bit"])
    parser.add_argument("--tokenizer", default="", help="BPE tokenizer for a scratch core")
    parser.add_argument("--context", type=int, default=0, help="extend the context window")
    parser.add_argument("--vision", default="open:google/siglip-base-patch16-224")
    parser.add_argument("--projector", type=Path, help="trained projector weights")
    parser.add_argument("--latents", type=int, default=16)

    parser.add_argument("--fps", type=float, default=1.0)
    parser.add_argument("--frame-size", type=int, default=224)
    parser.add_argument("--gpu-decode", action="store_true")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args()

    if not args.film and not args.memory:
        parser.error("give a film to watch, or --memory to re-open one")
    if not args.film and not args.memory.exists():          # said before any model is built
        parser.error(f"no film memory at {args.memory}: give the film to watch (its memory is saved with "
                     f"--save, else to memories/FILM.pt)")

    core, vision, projector = build_stack(args)

    if args.memory and args.memory.exists():
        memory = FilmMemory.load(args.memory)
        print(f"\nRecalled {len(memory)} scenes of {memory.title}.")
    else:
        destination = args.save or Path("memories") / f"{args.film.stem}.pt"
        print(f"\nWatching {args.film} ...")
        watcher = FilmWatcher(
            core, vision, projector,
            WatchSettings(
                fps=args.fps, frame_size=args.frame_size,
                gpu_decode=args.gpu_decode, max_frames=args.max_frames,
            ),
        )
        memory = watcher.watch(args.film, save_to=destination, on_progress=progress)
        memory.export_text(destination.with_suffix(".jsonl"))
        print(f"Memory saved to {destination} (readable copy beside it).")

    if memory.synopsis:
        print(f"\nSynopsis\n{memory.synopsis}\n")

    if args.eval:
        from brain.eval.filmqa import evaluate, load_questions, report

        results = evaluate(core, memory, load_questions(args.eval), top_k=args.top_k)
        print("\n" + report(results))
        Path("filmqa_results.json").write_text(json.dumps(results, indent=2, default=str))
        return

    questioner = FilmQuestioner(core, memory)
    if args.ask:
        for question in args.ask:
            answer = questioner.ask(question, top_k=args.top_k)
            print(f"\nQ {question}\nA {answer.text}\n  ({', '.join(answer.citations)})")
        return

    print("Ask about the film. Ctrl-D to leave.\n")
    while True:
        try:
            question = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        answer = questioner.ask(question, top_k=args.top_k)
        print(f"{answer.text}\n  [{answer.kind}] {', '.join(answer.citations)}\n")


if __name__ == "__main__":
    sys.exit(main())
