"""Sleep on what it was told: consolidate the conversation journal into the weights.

    python sleep.py --checkpoint checkpoints/brain.pt --corpora corpora
    python sleep.py --checkpoint checkpoints/brain.pt --corpora corpora --minutes 5
    python sleep.py --checkpoint checkpoints/brain.pt --corpora corpora --steps 200

Run it between conversations. In conversation, what a consulted model tells the being
is written to ``corpora/text/learned/journal.txt``; until a sleep, that journal is read
only by the next full training run. This trains on the part of it no earlier sleep has
consolidated, interleaved with ordinary corpus text so that learning it does not
overwrite what was already known, and keeps the result only if a held-out slice of
the ordinary corpus got no worse than ``--max-forgetting`` allows. See
``brain/agency/sleep.py`` for why each of those is there.

It loads the trainer from the checkpoint exactly as ``train.py`` does, so the
optimizer, the learning-rate schedule and a configured teacher are the training run's.
A kept sleep is saved with ``trainer.save`` — validated, rotated, atomic. An undone one
saves nothing but the self-model, which remembers that it tried.

It will not sleep a checkpoint that a training run is writing: the two would race each
other's saves. The training run reads the whole journal anyway. Inside ``talk.py`` the
same consolidation is ``/sleep [minutes]``.
"""

from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import sys
from pathlib import Path
from typing import Optional, Sequence

from brain import Brain
from brain.agency.sleep import (
    DEFAULT_MINUTES, TRAINING_TOTAL_STEPS, describe, sleep, text_root, training_on,
)
from brain.cli import load_config, resolve_device
from brain.curriculum import Curriculum
from brain.memory import EpisodicStore
from brain.runlock import acquire, choose_device, explain, release
from brain.training import LifespanTrainer


def main(argv: Optional[Sequence[str]] = None) -> int:
    """One sleep (``argv``, default the command line): refused while a training run writes the
    checkpoint; the trainer loaded as train.py loads it; the part of the journal no sleep has
    consolidated trained in with replay; the checkpoint saved only when the sleep was kept (an undone one
    saves the self-model alone, which remembers that it tried). Returns 1 when it could not sleep or its
    save failed, else 0."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/brain.pt"))
    parser.add_argument("--corpora", type=Path, default=Path("corpora"),
                        help="folder holding text/ (or a folder of text itself)")
    parser.add_argument("--journal", type=Path, default=None,
                        help="default: <corpora>/text/learned/journal.txt, as talk.py writes it")
    parser.add_argument("--state", type=Path, default=Path("checkpoints/mind.state"),
                        help="the conversation state whose told episodes get marked")
    parser.add_argument("--minutes", type=float, default=DEFAULT_MINUTES)
    parser.add_argument("--steps", type=int, default=0, help="0: the time budget alone")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--journal-share", type=float, default=0.25,
                        help="fraction of every batch from the journal; the rest is replay")
    parser.add_argument("--max-forgetting", type=float, default=0.02,
                        help="largest relative rise in held-out loss that is kept")
    parser.add_argument("--eval-windows", type=int, default=32)
    parser.add_argument("--total-steps", type=int, default=TRAINING_TOTAL_STEPS,
                        help="the schedule length training used (train.py --max-steps, "
                             "else 200000), so the learning rate resumes where it was")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--preset", default=None)
    parser.add_argument("--set", action="append", metavar="field=value")
    args = parser.parse_args(argv)

    journal = args.journal or args.corpora / "text" / "learned" / "journal.txt"
    busy = training_on(args.checkpoint)
    if busy is not None:
        print(f"Not sleeping: pid {busy.pid} is training {args.checkpoint} "
              f"({busy.stage or 'training'}, {busy.hours:.1f}h). Its saves and these "
              f"would race; that run reads the journal anyway.")
        return 1

    cfg = load_config(args.checkpoint, args.set, args.preset)
    choice, lock = choose_device(args.device, args.checkpoint.parent)
    if lock is not None:
        print(explain(lock, choice))
    device = resolve_device(choice)

    trainer = LifespanTrainer(Brain(cfg), cfg, device, total_steps=args.total_steps,
                              curriculum=Curriculum(cfg))
    if args.checkpoint.exists():
        trainer.load(args.checkpoint)
    else:
        print(f"No checkpoint at {args.checkpoint}: this self has lived nothing, and "
              f"sleeping will be most of what it knows.")

    episodes = args.state.with_suffix(".episodes")
    episodic = EpisodicStore.load(episodes) if episodes.exists() else None

    if device.type == "cuda":
        acquire(args.checkpoint.parent, stage="sleep", device=str(device),
                checkpoint=str(args.checkpoint))
    try:
        try:
            report = sleep(
                trainer, journal, text_root(args.corpora), episodic, trainer.self_model,
                max_steps=args.steps or None, minutes=args.minutes,
                batch_size=args.batch_size, journal_share=args.journal_share,
                max_forgetting=args.max_forgetting, eval_windows=args.eval_windows,
                log=print,
            )
        except (ValueError, FileNotFoundError) as error:
            print(f"Not sleeping: {error}")
            return 1
        print(describe(report))
        life = args.checkpoint.with_suffix(args.checkpoint.suffix + ".self.json")
        if report["kept"]:
            saved = trainer.save(args.checkpoint)
            if not saved["saved"]:
                return 1
            print(f"Saved {args.checkpoint} at step {trainer.steps}.")
            if episodic is not None and report.get("told_episodes"):
                episodic.save(episodes)
        elif report["slept"]:
            trainer.self_model.save(life)
            print(f"Nothing saved but the memory of having tried ({life.name}).")
    finally:
        if device.type == "cuda":
            release(args.checkpoint.parent, device=str(device))
    return 0


if __name__ == "__main__":
    sys.exit(main())
