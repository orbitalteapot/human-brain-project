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

**Do its wanting and feeling do what the code says they do?** Four checks, each beside
a control: valence tracks progress against expectation and arousal tracks surprise;
``consult`` is chosen when unsure and raises confidence more than ``attend``; competence
rises more where it is trying than where it is not; and no language model runs unless
the policy chose ``consult`` or ``use_tool``. Affect is read from the states its
autobiography logged. The other three need logs a live conversation would write beside
the checkpoint (``<checkpoint>.decisions.jsonl``, ``.competence.jsonl``,
``.instruments.jsonl``, with their earlier days in ``<checkpoint>.logs/``, or the paths
given); when one is absent this says so and what it would take, rather than estimate it
from something else.

**Does its self-state drive its choices?** The one measure here that runs the brain: it
is loaded from the checkpoint (on the CPU unless ``--device``), lives a fixed set of moments
through a fresh session, and computes each moment's policy again with neutral self tokens
and with another moment's own self-state (``brain/eval/selfstate.py``): the share of its
choices each changes, and whether beyond chance, by the threshold fixed beforehand (p < 0.05
and at least 5%). ``--no-self-state`` skips it (it loads the whole brain). A checkpoint
without brain weights, or without its architecture beside it, is not measured: this
says so rather than guess a brain.

What this does *not* do is score self-reports. That needs the being generating
statements about itself while its state is measured alongside — ``report_validity`` in
``brain/eval/selfhood.py`` — and it needs a core good enough to write sentences. The
numbers here are the ones available for free from any run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

import torch

from brain.eval.selfhood import (
    HOLDS,
    INSUFFICIENT,
    affect_meaning,
    instrument_use,
    load_records,
    metacognition_scores,
    wanting_lines,
    wanting_to_improve,
    who_decides,
)
from brain.selfhood import CorrectnessLog, SelfModel


def load_state(checkpoint: Path) -> dict:
    """The checkpoint's saved state, read on the CPU; it stops, saying so, when there is none."""
    if not checkpoint.exists():
        raise SystemExit(f"No checkpoint at {checkpoint}")
    from brain.checkpoint import load_payload    # any optimizer backend's brain
    return load_payload(checkpoint, map_location="cpu")


def log_path(checkpoint: Path, given: Optional[Path], suffix: str) -> Path:
    """An explicit path, or the conventional one beside the checkpoint."""
    return given if given is not None else checkpoint.with_suffix(checkpoint.suffix + suffix)


def has_log(path: Path) -> bool:
    """The log has rows to read: today's file, or its earlier days kept beside it
    (``brain/agency/logs.py``)."""
    from brain.agency import logs

    return bool(logs.segments(path))


def decides_and_feels(life: SelfModel, decisions: Path, competence: Path,
                      audit: Path, control: Optional[Path]) -> None:
    """The four measures of the deciding self, each only where its log exists."""
    print("\nWhat its wanting and feeling do")

    states = [episode.state for episode in life.autobiography if episode.state]
    if states:
        affect = affect_meaning(states)
        for line in wanting_lines({"affect_meaning": affect}):
            print(line)
        print(f"                from the {len(states)} states its autobiography logged — "
              "moments it chose to remember, not every step")
    else:
        print("Affect meaning  no self-states logged yet — each self-episode records the")
        print("                state it was in, and none has been written with one.")

    if has_log(decisions):
        for line in wanting_lines({"instrument_use": instrument_use(load_records(decisions))}):
            print(line)
    else:
        print(f"Instruments     no decision log at {decisions}.")
        print("                The Mind keeps its choices in Mind.decisions, in memory only;")
        print("                nothing writes them out, so when it consults cannot be read here.")

    if has_log(competence):
        snapshots = load_records(competence)
        controls = load_records(control) if control is not None and has_log(control) else None
        for line in wanting_lines({"wanting": wanting_to_improve(snapshots, controls)}):
            print(line)
    else:
        print(f"Wanting         no competence snapshots at {competence}.")
        print("                Competence is kept as running totals and the goal is not logged")
        print("                over time, so whether it improves more where it is trying is")
        print("                not recorded — it is not estimated from anything else.")

    if has_log(audit):
        result = who_decides(load_records(audit))
        for line in wanting_lines({"who_decides": result}):
            print(line)
        if result["verdict"] not in (INSUFFICIENT, HOLDS):
            print("                A model ran without the self choosing it: the claim that the")
            print("                self decides when a model runs does not hold for these calls.")
    else:
        print(f"Who decides     no instrument audit at {audit}.")
        print("                Nothing counts language-model calls per turn during a conversation;")
        print("                InstrumentAudit in brain/eval/selfhood.py does, around a live Mind.")


def load_brain(checkpoint: Path, payload: dict, device: str = "cpu"):
    """The brain the checkpoint holds, built from its own architecture (its sidecar), in
    evaluation mode, and a fresh conversation session on it."""
    from brain import Brain
    from brain.checkpoint import load_compatible
    from brain.cli import load_config
    from brain.interface import InteractionSession

    cfg = load_config(checkpoint, [], None)
    model = Brain(cfg).to(device=torch.device(device), dtype=cfg.torch_dtype)
    load_compatible(model, payload.get("model", payload))
    model.eval()
    return InteractionSession(model, cfg, torch.device(device))


def self_state(checkpoint: Path, payload: dict, device: str = "cpu", seed: int = 0) -> dict:
    """Does its self-state drive its choices? (``brain/eval/selfstate.py``)"""
    from brain.eval.selfstate import lines, measure

    print("\nWhat its self-state does to its choices")
    # Only the brain the checkpoint holds: without its weights, or without the architecture
    # beside it (every save writes it, brain/training.py), a brain would be guessed (the
    # default one, with random weights) and its choices measured as if they were this one's.
    sidecar = checkpoint.with_name(checkpoint.name + ".config.json")
    weights = payload.get("model", payload)      # a checkpoint, or its weights alone
    if not isinstance(weights, dict) or not any(isinstance(v, torch.Tensor) for v in weights.values()):
        print("Self-state      not measured: the checkpoint holds no brain weights (only its records)")
        return {}
    if not sidecar.exists():
        print(f"Self-state      not measured: no architecture beside the checkpoint ({sidecar.name}); "
              "the brain is not guessed")
        return {}
    try:
        session = load_brain(checkpoint, payload, device)
    except Exception as error:      # an architecture this code cannot build: say so, do not guess
        print(f"Self-state      not measured: the brain could not be loaded ({type(error).__name__}: "
              f"{str(error)[:200]})")
        return {}
    result = measure(session, seed=seed)
    for line in lines(result):
        print(line)
    return result


def main(argv=None) -> None:
    """Prints what a checkpoint says about its self-knowledge: metacognition (whether its
    confidence separates its right answers from its wrong ones, and how well calibrated it is), its life
    and autobiography, the trajectory, what its wanting and feeling do, its privileged self-knowledge
    from the decision log, the self-state ablation (unless --no-self-state) and its practice; then what
    none of it can tell."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/brain.pt"))
    parser.add_argument("--history", action="store_true", help="show the trajectory")
    parser.add_argument("--episodes", type=int, default=8, help="self-episodes to print")
    parser.add_argument("--decisions", type=Path, default=None,
                        help="the Mind's decision log, JSON lines (default: beside the checkpoint)")
    parser.add_argument("--competence", type=Path, default=None,
                        help="competence snapshots with the goal held at each, JSON lines")
    parser.add_argument("--competence-control", type=Path, default=None,
                        help="the same from a run with the goal drive ablated")
    parser.add_argument("--audit", type=Path, default=None,
                        help="language-model calls per turn, from InstrumentAudit, JSON lines")
    parser.add_argument("--no-self-state", action="store_true",
                        help="skip the self-state ablation (it loads the whole brain)")
    parser.add_argument("--device", default="cpu", help="where the brain runs for the ablation (default cpu)")
    parser.add_argument("--seed", type=int, default=0, help="the ablation's seed (default 0)")
    args = parser.parse_args(argv)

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

    decides_and_feels(
        life,
        log_path(args.checkpoint, args.decisions, ".decisions.jsonl"),
        log_path(args.checkpoint, args.competence, ".competence.jsonl"),
        log_path(args.checkpoint, args.audit, ".instruments.jsonl"),
        args.competence_control,
    )

    decisions = log_path(args.checkpoint, args.decisions, ".decisions.jsonl")
    if has_log(decisions):
        from brain.eval.awareness import awareness_lines, privileged_self_knowledge

        rows = [r for r in load_records(decisions) if r.get("self_state")]
        print()
        for line in awareness_lines({"privileged": privileged_self_knowledge(rows)})[1:]:
            print(line)
        print("                (injection detection runs on the live brain: /aware in talk.py)")

    if not args.no_self_state:
        self_state(args.checkpoint, payload, args.device, args.seed)

    from brain.agency.practice import practice_lines

    for line in practice_lines(log_path(args.checkpoint, None, ".practice.jsonl"),
                               log_path(args.checkpoint, None, ".selfother.jsonl")):
        print(line)

    print(
        "\nWhat this cannot tell you: whether anything it does constitutes experience.\n"
        "No measure here could detect that, and none is claimed to.\n"
    )


if __name__ == "__main__":
    sys.exit(main())
