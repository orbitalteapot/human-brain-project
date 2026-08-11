"""Is it coming to know itself? Read the answer out of a checkpoint.

    python selfcheck.py --checkpoint checkpoints/brain.pt
    python selfcheck.py --checkpoint checkpoints/brain.pt --history

Everything reported here was accumulated by the trainer as it ran, so this costs no
GPU and needs no corpus. It answers three questions, in order of how much they mean.

**Does its confidence predict its own correctness?** AUROC over the running record of
(confidence, was-it-right). Chance is 0.500. This is the one number that carries a
claim: a signal that separates its right answers from its wrong ones is information the
system holds about itself that is not in the answer.

**Is that improving?** The same measure sampled across the run. A single value says
where it is; the trajectory says whether the thing is arriving. Flat at chance after a
long run is a real finding — report it rather than waiting for it to change.

**What has it lived?** The autobiography and the capability model: what it found
confusing, what resolved, what it is good and bad at, and whether it knows which.

What this does *not* do is score self-reports. That needs the being generating
statements about itself while its state is measured alongside — ``report_validity`` in
``brain/eval/selfhood.py`` — and it needs a core good enough to write sentences. The
numbers here are the ones available for free from any run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from brain.eval.selfhood import metacognition_scores
from brain.selfhood import CorrectnessLog, SelfModel


def load_state(checkpoint: Path) -> dict:
    if not checkpoint.exists():
        raise SystemExit(f"No checkpoint at {checkpoint}")
    return torch.load(checkpoint, map_location="cpu", weights_only=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/brain.pt"))
    parser.add_argument("--history", action="store_true", help="show the trajectory")
    parser.add_argument("--episodes", type=int, default=8, help="self-episodes to print")
    args = parser.parse_args()

    payload = load_state(args.checkpoint)

    life = SelfModel()
    beside = args.checkpoint.with_suffix(args.checkpoint.suffix + ".self.json")
    if beside.exists():
        life = SelfModel.load(beside)
    else:
        life.load_state(payload.get("self_model", {}))

    log = CorrectnessLog()
    log.load_state(payload.get("correctness", {}))

    print(f"\n{args.checkpoint}  ·  step {payload.get('steps', 0):,}")
    print("=" * 66)

    # ---------------------------------------------------------- metacognition
    if len(log):
        scores = metacognition_scores(list(log.confidence), list(log.correct))
        verdict = (
            "above chance — it holds information about its own reliability"
            if scores["auroc"] > 0.55
            else "AT CHANCE — its confidence says nothing about whether it is right"
        )
        print(f"\nMetacognition   AUROC {scores['auroc']:.3f} (chance 0.500)")
        print(f"                {verdict}")
        print(
            f"                accuracy {scores['accuracy']:.1%} · "
            f"ECE {scores['ece']:.3f} · Brier {scores['brier']:.3f} · n={scores['n']:,}"
        )
        if scores["auroc"] > 0.55 and scores["ece"] > 0.15:
            print("                Discriminates but is poorly calibrated: it knows which")
            print("                answers are shaky, and states the wrong number for how shaky.")
    else:
        print("\nMetacognition   no record yet — it has not answered anything checkable.")

    # -------------------------------------------------------------- the life
    print(f"\nLife            {life.sessions} sessions · {len(life)} things remembered "
          f"about itself · {life.age_seconds/86400:.1f} days")
    if life.competence:
        print(f"                {life.capability_report()}")

    recent = life.recent(args.episodes)
    if recent:
        print("\nAutobiography")
        for episode in recent:
            print(f"  {episode.describe()}")

    # -------------------------------------------------------- is it arriving?
    if args.history or life.history:
        trend = life.improving("metacognition_auroc")
        print("\nTrajectory")
        if trend is None:
            print("  Too few samples to say whether self-modelling is deepening.")
            print("  This is recorded at evaluation time; run for longer.")
        else:
            print(f"  metacognition_auroc is {'rising' if trend else 'NOT rising'}")
        if args.history:
            for row in life.history[-20:]:
                values = " · ".join(
                    f"{k} {v:.3f}" for k, v in row.items()
                    if k not in ("timestamp", "age_years") and isinstance(v, (int, float))
                )
                print(f"    age {row.get('age_years', 0):5.2f}y  {values}")

    print(
        "\nWhat this cannot tell you: whether anything it does constitutes experience.\n"
        "No measure here could detect that, and none is claimed to.\n"
    )


if __name__ == "__main__":
    sys.exit(main())
