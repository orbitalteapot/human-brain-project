"""The objective audit on the lesion study's tiny brain: what each training objective asks of each part.

    OMP_NUM_THREADS=1 nice -n 10 python scripts/objective_audit.py --cache /tmp/lesions          # the table
    python scripts/objective_audit.py --cache /tmp/lesions --ablate world,memory_recall --rounds 30
    python scripts/objective_audit.py --cache /tmp/lesions --json audit.json

It opens the tiny brain the lesion study trained and kept in ``--cache``
(``scripts/lesion_study.py``; trained first when there is none), lives ``--steps`` rounds of the
study's own training (a stretch of life in the rooms, a film, a text and a speech step) without
learning from them, and takes each step's objectives apart (``brain/eval/objectives.py``): each
objective's gradient norm and its share of each region's update, and where objectives conflict.
It prints the table.

``--ablate``: the fork-run ablation as well. From the same saved brain, ``--rounds`` rounds of
the same training once with every objective and once without each named one (``all``: every
objective the audit saw), and the lesion study's probes run on each brain after (intact only):
what each objective was needed for. CPU only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "scripts", ROOT / "tests"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import torch  # noqa: E402

#: The probes the ablation scores each brain on (the lesion study's, intact; the costly
#: ``learning`` probe left out).
PROBES = ("see", "hear", "read", "speak", "predict", "choose", "drive", "act", "feel", "salience",
          "monitor", "empathy", "selfother", "selfref", "agency", "surprise", "gain")
#: The regions the table lists first: the self's, the senses and the workspace.
FIRST = ("prefrontal_cortex", "visual_cortex", "auditory_cortex", "language_cortex", "scene_cortex",
         "hippocampus", "cerebellum", "basal_ganglia", "motor_cortex", "hypothalamus", "insula", "amygdala",
         "anterior_cingulate", "parietal", "temporoparietal", "self_cortex", "default_mode", "vta",
         "locus_coeruleus", "basal_forebrain", "language_production", "thalamus")


def trainer_from(cache: Path, seed: int = 0):
    """A trainer of the tiny brain kept in ``cache`` (``lesion_study``'s), as it was saved."""
    import lesion_study as study
    from brain.brain import Brain
    from brain.config import read_config_sidecar
    from brain.curriculum import Curriculum
    from brain.training import LifespanTrainer

    path = cache / "brain.pt"
    cfg = read_config_sidecar(path) or study.tiny_config()
    torch.manual_seed(seed)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=4000, curriculum=Curriculum(cfg))
    trainer.load(path)
    return trainer, cfg


def audit(cache: Path, steps: int = 6, seed: int = 0) -> Dict[str, Any]:
    """The audit of ``steps`` rounds of the study's training on the brain in ``cache``, nothing learned."""
    import lesion_study as study
    from brain.eval.objectives import Capture

    trainer, cfg = trainer_from(cache, seed)
    capture = Capture(trainer, learn=False, seed=seed)
    one_round = study.lessons(trainer, cfg, study.corpora(cache / "corpora"), step=capture.step)
    torch.manual_seed(seed)
    with capture.watching():
        for _ in range(steps):
            one_round()
    return capture.report()


def probes(trainer, cfg, names: Sequence[str] = PROBES) -> Dict[str, Optional[float]]:
    """The lesion study's probes on ``trainer``'s brain as it is: each probe's mean score."""
    from brain.eval.lesion_probes import BY_NAME, Bench

    bench = Bench(trainer.model, cfg, trainer.narrative, seed=0, target=trainer.target)
    out: Dict[str, Optional[float]] = {}
    for name in names:
        scored = bench.score(BY_NAME[name])
        values = scored.get("values")
        if not values:
            out[name] = None
            continue
        if scored.get("statistic") == "concordance":
            from brain.eval.lesions import statistic
            import numpy as np

            out[name] = float(statistic(np.asarray(values), np.asarray(scored["labels"]), "concordance"))
        else:
            out[name] = float(sum(values) / len(values))
    trainer.model.train()
    return out


def ablate(cache: Path, objectives: Sequence[str], rounds: int, seed: int = 0) -> Dict[str, Any]:
    """The fork-run ablation (``objectives.ablation``) from the brain in ``cache``."""
    import lesion_study as study
    from brain.eval.objectives import ablation

    data = study.corpora(cache / "corpora")

    def make():
        trainer, cfg = trainer_from(cache, seed)
        torch.manual_seed(seed)
        return trainer, study.lessons(trainer, cfg, data)

    def measure(trainer):
        return probes(trainer, trainer.cfg)
    return ablation(make, objectives, rounds, measure)


def ablation_lines(result: Dict[str, Any]) -> List[str]:
    """The ablation as text: per objective dropped, each probe's change from the baseline."""
    base = result["baseline"]["measures"]
    names = [n for n in base if base[n] is not None]
    out = [f"fork-run ablation: {result['rounds']} rounds from the same brain; the probes' change "
           f"without each objective (baseline first)",
           f"{'':24s} " + " ".join(f"{n[:8]:>8s}" for n in names),
           f"{'baseline':24s} " + " ".join(f"{base[n]:8.3f}" for n in names)]
    for dropped, row in result["dropped"].items():
        cells = []
        for n in names:
            v = row["change"].get(n)
            cells.append(f"{v:+8.3f}" if v is not None else f"{'':>8s}")
        own = row["losses"].get(dropped)
        was = result["baseline"]["losses"].get(dropped)
        tail = f"   its loss {was:.3g} -> {own:.3g}" if own is not None and was is not None else ""
        out.append(f"{'- ' + dropped:24s} " + " ".join(cells) + tail)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    """The command line: audit (and ablate), print, and write the JSON."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=Path, default=Path(os.environ.get("HBP_LESION_CACHE", "")
                                                           or Path.home() / ".cache" / "hbp-lesions"))
    parser.add_argument("--train-rounds", type=int, default=None,
                        help="train the tiny brain this many rounds first when the cache has none")
    parser.add_argument("--steps", type=int, default=6, help="rounds measured (nothing learned)")
    parser.add_argument("--ablate", default="", help="objectives to drop in turn, comma-separated, or 'all'")
    parser.add_argument("--rounds", type=int, default=30, help="rounds of training per ablation fork")
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    torch.set_num_threads(max(1, args.threads))
    os.environ.setdefault("HBP_DAY_ARCHIVE_DIR", str(args.cache / "day-frames"))
    os.environ.setdefault("HBP_DISK_FLOOR_GB", "0")
    import lesion_study as study
    from brain.eval.objectives import lines

    if not (args.cache / "brain.pt").exists():
        study.train(args.cache, args.train_rounds or study.ROUNDS)
    report = audit(args.cache, args.steps)
    present = [r for r in FIRST if r in report["regions"]]
    for line in lines(report, regions=present + [r for r in report["regions"] if r not in present]):
        print(line)
    result: Dict[str, Any] = {"audit": report}
    if args.ablate:
        names = list(report["objectives"]) if args.ablate == "all" else [n.strip() for n in args.ablate.split(",")]
        result["ablation"] = ablate(args.cache, names, args.rounds)
        print()
        for line in ablation_lines(result["ablation"]):
            print(line)
    if args.json is not None:
        from brain.eval.lesions import jsonable

        args.json.write_text(json.dumps(jsonable(result), indent=1) + "\n", encoding="utf-8")
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
