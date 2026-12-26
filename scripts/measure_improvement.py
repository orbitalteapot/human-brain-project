"""Does the improve phase improve anything? Twin brains, the same nights, with and without it.

    python scripts/measure_improvement.py --nights 4
    python scripts/measure_improvement.py --nights 4 --out improvement.json

Two copies of the same tiny CPU brain (same seed, so identical weights) live the same
simulated nights: each night both practise (``practice.practice_night``, the same seed
for both), and only the *treated* brain then runs the ``improve`` phase
(``brain/agency/improve.py``). Every morning both are measured on the same held-out
items (``brain/eval/improvement.morning``), each with the helpers it has.

What is reported, and why it is the honest number:

* per night, the change in the domain the treated brain aimed at, minus the change in the
  same domain in the twin that never aimed at it (``improvement.twin_nights``) — so a
  domain that rose in both is not credited to the phase;
* per means, what it did to its target against the in-cycle control
  (``improvement.means_report``);
* lived tool use: how often its policy reached for a helper and how right it was when it
  did and did not (``improvement.tool_use``).

It needs no corpus or download: the brain is tiny and the text is generated here. On a
real brain the same functions read the real nights' logs (``<checkpoint>.improve.jsonl``
and ``.tooluse.jsonl``).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from brain.agency import improve as I  # noqa: E402
from brain.agency import practice as P  # noqa: E402
from brain.agency.tuning import Tuner  # noqa: E402
from brain.brain import Brain  # noqa: E402
from brain.config import Config  # noqa: E402
from brain.curriculum import Curriculum  # noqa: E402
from brain.eval import improvement as M  # noqa: E402
from brain.training import LifespanTrainer  # noqa: E402

TINY = dict(
    model_dim=64, transformer_heads=4, memory_dim=96, transformer_layers=1,
    frame_encoder_layers=1, temporal_encoder_layers=1, auditory_layers=1,
    text_encoder_layers=1, language_production_layers=1, narrative_layers=1,
    video_frames=2, num_object_slots=3, workspace_audio_tokens=4, workspace_text_tokens=4,
    workspace_memory_tokens=2, text_tokens=256, param_dtype="fp32", episodic_capacity=200,
    sequence_length=3, negative_queue_size=64, warmup_steps=2, lifetime_experience_hours=1.0,
    learning_rate=1e-3,
)
FACTS = [("What is a zebra?", "A zebra is a striped wild horse."),
         ("Why is the sky blue?", "Sunlight scatters off the air."),
         ("What is rain?", "Rain is water falling from clouds."),
         ("What is ice?", "Ice is frozen water."),
         ("What is a cat?", "A cat is a small animal that hunts mice.")]
BOOKS = {"book_a.txt": "the quick brown fox jumps over the lazy dog. the old man walked slowly "
                       "down the long road to the market town. ",
         "book_b.txt": "all happy families are alike. she opened the window and looked out at "
                       "the rain falling on the garden. "}


def trainer(cfg, seed: int) -> LifespanTrainer:
    """A tiny brain's trainer from ``seed``: two from one seed are twins, with identical weights."""
    torch.manual_seed(seed)
    return LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=400,
                           curriculum=Curriculum(cfg))


def morning(brain, improver, journal, corpus, workspace, args):
    """One morning's measurement of a brain on the held-out items (``--morning-seed``), with the helpers
    ``improver`` has made it."""
    config = I.ImproveConfig(n=args.n, eval_windows=args.eval_windows)
    with I.night_context(brain, journal, corpus, checkpoint=None, workspace=workspace,
                         config=config, seed=args.morning_seed) as ctx:
        return M.morning(ctx.mind, ctx.material, n=args.n, seed=args.morning_seed,
                         toolbox=ctx.toolbox, helpers=I.helper_families(improver, ctx.toolbox),
                         texts=ctx.texts)


def main(argv=None) -> int:
    """The command line (the module docstring): the twin brains live ``--nights`` nights, the treated
    one improving; then the twin comparison, the means and the lived tool use are printed (and written
    to ``--out``). Everything the brains need is made in a temporary folder, removed at the end
    whatever happens."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nights", type=int, default=4)
    parser.add_argument("--n", type=int, default=24, help="items per domain in every measurement")
    parser.add_argument("--improve-minutes", type=float, default=0.6)
    parser.add_argument("--practice-minutes", type=float, default=0.3)
    parser.add_argument("--practice-items", type=int, default=40)
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--eval-windows", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--morning-seed", type=int, default=12345)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix="measure-improvement-") as folder:
        return live_and_measure(args, Path(folder))


def live_and_measure(args, root: Path) -> int:
    """The twin brains' nights and the report (``main``), their books, journal, checkpoint and
    workspaces made in ``root``."""
    cfg = dataclasses.replace(Config(), **TINY)
    corpus = root / "text"
    (corpus / "learned").mkdir(parents=True)
    for name, text in BOOKS.items():
        (corpus / name).write_text(text * 200)
    journal = corpus / "learned" / "journal.txt"
    journal.write_text("".join(f"{q}\n{a}\n\n" for q, a in FACTS))

    treated, twin = trainer(cfg, args.seed), trainer(cfg, args.seed)
    assert all(torch.equal(a, b) for a, b in zip(treated.model.state_dict().values(),
                                                 twin.model.state_dict().values()))
    checkpoint = root / "treated" / "brain.pt"
    checkpoint.parent.mkdir()
    workspaces = {"treated": root / "treated" / "workspace", "twin": root / "twin" / "workspace"}
    tuner = Tuner()
    nobody = I.Improver()

    mornings = {"treated": [morning(treated, I.load_improver(checkpoint), journal, corpus,
                                    workspaces["treated"], args)],
                "twin": [morning(twin, nobody, journal, corpus, workspaces["twin"], args)]}
    targets, summaries = [], []
    started = time.monotonic()
    for night in range(args.nights):
        for brain in (treated, twin):
            P.practice_night(brain, journal, corpus, minutes=args.practice_minutes, eval_windows=args.eval_windows,
                             seed=args.seed + night, max_steps=args.max_steps,
                             config=P.PracticeConfig(items=args.practice_items))
        phase = I.improve_phase(treated, journal, corpus, checkpoint=checkpoint,
                                workspace=workspaces["treated"], tuner=tuner, seed=args.seed + 1000 * night,
                                n=args.n, practice_items=args.practice_items, max_steps=args.max_steps,
                                eval_windows=args.eval_windows)
        result = phase(args.improve_minutes)
        improver = I.load_improver(checkpoint)
        last = improver.history[-1] if improver.history else {}
        targets.append(str(last.get("target", "")))
        summaries.append(result["summary"])
        print(f"night {night + 1}: {result['summary']}", flush=True)
        mornings["treated"].append(morning(treated, improver, journal, corpus, workspaces["treated"], args))
        mornings["twin"].append(morning(twin, nobody, journal, corpus, workspaces["twin"], args))

    improver = I.load_improver(checkpoint)
    twins = M.twin_nights(mornings["treated"], mornings["twin"], targets)
    means = M.means_report(improver.history)
    use = M.tool_use(M.read_log(f"{checkpoint}.tooluse.jsonl"))
    print()
    for line in M.twin_lines(twins):
        print(line)
    print("\nPer means, against the in-cycle control:")
    for name, row in sorted(means.items()):
        print(f"  {name:8s} tried {row['tries']}, kept {int(row['kept'])}: target "
              f"{row['mean_target_gain']:+.1%}, control {row['mean_control_gain']:+.1%}, "
              f"net {row['mean_net']:+.1%}")
    print("\nLived tool use:")
    for family, row in sorted(use.items()):
        print(f"  {family:10s} used in {row['use_rate']:.0%} of {row['n']} questions; right "
              f"{row['accuracy_used']:.0%} when used, {row['accuracy_unused']:.0%} when not")
    print()
    for line in I.status_lines(improver, tool_rows=M.read_log(f"{checkpoint}.tooluse.jsonl")):
        print(line)
    print(f"\n{args.nights} night(s) in {(time.monotonic() - started) / 60:.1f} min")
    if args.out:
        args.out.write_text(json.dumps({"mornings": mornings, "targets": targets, "summaries": summaries,
                                        "twins": twins, "means": means, "tool_use": use},
                                       indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
