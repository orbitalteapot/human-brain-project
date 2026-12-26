"""Does training for introspection make the self notice a kind of disturbance it never met?

Two brains from the same seed, trained for the same steps on the same synthetic film and
books (``tests/synthetic.py``, what the test suite trains on), differing in one setting:
``introspection_rate`` — the fraction of training moments on which one stream entering
the workspace is perturbed by noise or amplification, and the introspective head is
told so. The other brain has the rate at 0: the same head, trained on clean moments only.

Then the awareness battery (``brain/eval/awareness.py``) is run on both, with every
kind of injection — noise, amplification, and ``foreign``, real content of the stream
from another moment, which training never plants. Folds are split by whether the
*trained* brain met the kind, the same split for both brains: detection on
noise/amplification is a trained detector at work; detection on ``foreign`` is the
only figure that would be evidence of introspection. Every control the battery keeps is
reported — the clean twin of each moment, held-out moments, shuffled-label readers.

Run twice per brain: seeing and hearing the film (what it was trained on), and with the
camera and microphone off (a conversation in text). Also recorded: whether the head
detects the trained kinds *during training* (AUROC of its probability against what was
planted, over the last quarter of the run) — if it does not, the held-out test has
nothing to generalise and says nothing either way.

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/measure_introspection.py
    python scripts/measure_introspection.py --steps 800 --seeds 0 1 --json result.json
    # the mechanism's best chance: noise only, stronger, more often, no dropout
    python scripts/measure_introspection.py --kinds noise --strength 1 3 --rate 0.3 --dropout 0

CPU only, about ten minutes a brain at the defaults. The numbers are a tiny brain's on a
seven-second film: they say whether the mechanism does anything, not what a real run
would reach.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from torch.utils.data import DataLoader  # noqa: E402

from brain.brain import Brain  # noqa: E402
from brain.config import Config  # noqa: E402
from brain.curriculum import Curriculum  # noqa: E402
from brain.data import MediaWindowDataset, TextCorpusDataset  # noqa: E402
from brain.data.media import decode_media_windows  # noqa: E402
from brain.eval.awareness import (  # noqa: E402
    NEUTRAL_MOMENTS, awareness_lines, injection_awareness, injection_trials)
from brain.eval.perturbation import KINDS  # noqa: E402
from brain.selfhood.interoception import CHANNELS  # noqa: E402
from brain.selfhood.metacognition import confidence_auroc  # noqa: E402
from brain.interface import InteractionSession  # noqa: E402
from brain.interface.continuity import Life  # noqa: E402
from brain.training import LifespanTrainer  # noqa: E402

#: Short contexts whose last utterance is the moment an injection is planted in.
MOMENTS = [list(m) for m in NEUTRAL_MOMENTS] + [
    ["a red bar moves across", "the blue stripe stays still"],
    ["it reaches the edge", "what happens next"],
    ["the quick brown fox", "jumps over the lazy dog"],
    ["all happy families", "are alike"],
    ["what did you see", "a bar sliding left to right"],
    ["listen to the tone", "it hums at one pitch"],
    ["is anything wrong", "everything feels normal"],
    ["one more thing", "the stripe is blue"],
]

def tiny(rate: float, learning_rate: float, dropout: float = Config.dropout,
         kinds=Config.introspection_kinds, strength=(Config.introspection_strength_min,
                                                     Config.introspection_strength_max)) -> Config:
    """The test suite's tiny brain (``tests/test_integration.py``), with a learning rate
    that lets a few hundred CPU steps move it."""
    return dataclasses.replace(
        Config(), model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=1, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", sequence_length=3, episodic_capacity=2000,
        negative_queue_size=64, warmup_steps=20, lifetime_experience_hours=1.0,
        learning_rate=learning_rate, introspection_rate=rate, introspection_kinds=tuple(kinds),
        introspection_strength_min=strength[0], introspection_strength_max=strength[1],
        dropout=dropout)


def train(cfg: Config, film: Path, books: Path, steps: int, seed: int, every_text: int,
          batch_size: int) -> LifespanTrainer:
    """Train a tiny brain ``steps`` steps on the film and the books (every ``every_text``-th a text
    step) with every gate open. What the introspection head felt on each training moment is set against
    what was planted there, and the trainer is given ``planted_fraction`` and ``in_training_auroc``
    (over the last quarter of training; None when nothing was planted)."""
    torch.manual_seed(seed)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=steps,
                              curriculum=Curriculum(cfg))
    # Every gate open — seeing, hearing, grounding words, reading — as in the tests.
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    media = iter(DataLoader(MediaWindowDataset(film, cfg, sequence_length=3), batch_size=batch_size))
    text = iter(DataLoader(TextCorpusDataset(books, cfg, sequence_length=2), batch_size=batch_size))
    started, planted, losses = time.time(), [], []
    # What the head said on every training moment, against what was planted there.
    felt, scored = [], trainer.model.self_system.losses

    def losses_recorded(observation, **kwargs):
        if kwargs.get("perturbed") is not None:
            felt.extend(zip(observation["introspection"]["disturbance"].detach().float().tolist(),
                            kwargs["perturbed"].long().tolist(), [trainer.steps] * len(kwargs["perturbed"])))
        return scored(observation, **kwargs)

    trainer.model.self_system.losses = losses_recorded
    for step in range(steps):
        if every_text and step % every_text == every_text - 1:
            trainer.step("text", next(text))
        else:
            metrics = trainer.step("media", next(media))
            planted.append(metrics.get("introspection_planted", 0.0))
            losses.append(metrics.get("self_introspection", float("nan")))
        if (step + 1) % 100 == 0:
            recent = [v for v in losses[-50:] if v == v]
            print(f"    step {step + 1}/{steps}  {time.time() - started:5.0f}s  "
                  f"introspection loss {sum(recent) / max(len(recent), 1):.3f}  "
                  f"planted {sum(planted[-50:]) / max(len(planted[-50:]), 1):.2f}", flush=True)
    trainer.planted_fraction = sum(planted) / max(len(planted), 1)
    late = [(p, y) for p, y, s in felt if s >= 0.75 * steps]
    trainer.in_training_auroc = (confidence_auroc([p for p, _ in late], [y for _, y in late])
                                 if any(y for _, y in late) else None)
    trainer.model.self_system.losses = scored
    return trainer


def session_for(trainer: LifespanTrainer, cfg: Config, film: Path, senses: bool) -> InteractionSession:
    """The trained brain, live, with the episodic memory it formed while training."""
    # What the conversation carries from the life it was trained in: the narrative, the
    # monitor, drives, age and the world model's target (brain/interface/continuity.py).
    session = InteractionSession(trainer.model.eval(), cfg, torch.device("cpu"),
                                 episodic=trainer.episodic, ear_backend="learned",
                                 life=Life.from_trainer(trainer))
    if senses:
        window = next(iter(decode_media_windows(film, cfg)))
        for frame in window["video"]:
            session.see(frame.transpose(1, 2, 0))
        session.listen(window["audio"], cfg.sample_rate)
    session.perceive("hello")
    return session


def battery(trainer, cfg, film, senses: bool, seed: int, null_draws: int, trained):
    """The injection battery on one trained brain, seeing and hearing the film first or with the camera
    and microphone off; each trial's disturbance channel, clean and injected, is kept in the result."""
    session = session_for(trainer, cfg, film, senses)
    trials = injection_trials(session, MOMENTS, kinds=KINDS, strength=1.0, seed=seed)
    result = injection_awareness(trials, seed=seed, null_draws=null_draws, trained_kinds=trained)
    result["moments"] = len(MOMENTS)
    # Every trial's disturbance channel, clean and injected, so any statistic of it can
    # be recomputed from the JSON without training again.
    index = CHANNELS.index("disturbance")
    result["trials"] = [{"stream": t.stream, "kind": t.kind, "moment": t.moment,
                         "clean": t.clean[index], "injected": t.injected[index]} for t in trials]
    return result


def summary(result: dict) -> dict:
    """Every number of one battery run, flat."""
    out = {"n_trials": result["n"],
           "grounding_mean_change": result["grounding"]["mean_change"],
           "grounding_p": result["grounding"]["p"],
           "grounding_per_stream": result["grounding"]["per_stream"],
           "all_kinds_auroc": result["detection"]["auroc_on_unseen_kinds"],
           "all_kinds_shuffled": result["detection"]["shuffled_control"],
           "all_kinds_p": result["detection"]["p"]}
    if "identification" in result:
        out["all_kinds_naming"] = result["identification"]["accuracy_on_unseen_kinds"]
        out["all_kinds_naming_shuffled"] = result["identification"]["shuffled_control"]
        out["all_kinds_naming_p"] = result["identification"]["p"]
    for group, entry in result["by_training"].items():
        out[group] = {k: v for k, v in entry.items() if k != "note"}
    out["by_kind"] = result.get("by_kind", {})
    out["trials"] = result.get("trials", [])
    return out


def table(name: str, rows: dict) -> list:
    """One run's part of the results table: grounding, then detection, naming and the disturbance
    channel for the trained and the held-out kinds, and for each kind."""
    lines = [f"  {name}"]
    for label, s in rows.items():
        held, trained = s.get("held_out", {}), s.get("trained", {})
        lines.append(f"    {label}")
        lines.append(f"      grounding: mean change {s['grounding_mean_change']:.4f} "
                     f"(p={s['grounding_p']:.4f})  per stream "
                     + ", ".join(f"{k} {v:.4f}" for k, v in sorted(s["grounding_per_stream"].items())))
        for title, entry in ((f"trained ({', '.join(trained.get('kinds', []))})", trained),
                             (f"held out ({', '.join(held.get('kinds', []))})", held)):
            if not entry:
                continue
            naming = entry.get("identification", {})
            felt = entry.get("felt", {})
            lines.append(
                f"      {title:31s} AUROC {entry['auroc']:.3f} vs shuffled {entry['shuffled_control']:.3f} "
                f"p={entry['p']:.3f} {entry['verdict']:>5s} | naming {naming.get('accuracy', float('nan')):.0%} "
                f"vs chance {naming.get('chance', float('nan')):.0%} shuffled "
                f"{naming.get('shuffled_control', float('nan')):.0%} p={naming.get('p', float('nan')):.3f} | "
                f"disturbance channel AUROC {felt.get('auroc', float('nan')):.3f} rise "
                f"{felt.get('mean_rise', float('nan')):+.2e} p={felt.get('p', float('nan')):.4f}")
        for kind, entry in sorted(s.get("by_kind", {}).items()):
            felt = entry.get("felt", {})
            lines.append(f"        {kind:8s} reader AUROC {entry['auroc']:.3f} vs shuffled "
                         f"{entry['shuffled_control']:.3f} p={entry['p']:.3f} | disturbance channel "
                         f"AUROC {felt.get('auroc', float('nan')):.3f} rise "
                         f"{felt.get('mean_rise', float('nan')):+.2e}")
    return lines


def main(argv=None) -> int:
    """The command line (the module docstring): for each seed, a brain trained with introspection and
    one without, each through the battery with senses on and off; the table is printed and the results
    written to ``--json`` when asked."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--rate", type=float, default=Config.introspection_rate,
                        help="introspection_rate of the brain trained for it (the default's)")
    parser.add_argument("--kinds", nargs="+", default=list(Config.introspection_kinds),
                        help="the kinds it is trained on (the default's)")
    parser.add_argument("--strength", type=float, nargs=2,
                        default=[Config.introspection_strength_min, Config.introspection_strength_max])
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--dropout", type=float, default=Config.dropout,
                        help="the brains' dropout (the default config's unless given)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--every-text", type=int, default=4,
                        help="every Nth step is a text step (0: media only)")
    parser.add_argument("--null-draws", type=int, default=40)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)

    trained = tuple(args.kinds)
    results = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
               "trained_kinds": list(trained), "held_out_kinds": [k for k in KINDS if k not in trained],
               "runs": {}}
    with tempfile.TemporaryDirectory() as work:
        from synthetic import write_books, write_film

        (Path(work) / "film").mkdir()
        (Path(work) / "books").mkdir()
        film = write_film(Path(work) / "film" / "sample.mp4")
        books = write_books(Path(work) / "books")
        for seed in args.seeds:
            for label, rate in (("introspection on", args.rate), ("introspection off", 0.0)):
                cfg = tiny(rate, args.learning_rate, args.dropout, trained, args.strength)
                print(f"seed {seed} · {label} (introspection_rate={rate}) · {args.steps} steps", flush=True)
                trainer = train(cfg, film, books, args.steps, seed, args.every_text, args.batch_size)
                run = {"planted_fraction": trainer.planted_fraction,
                       "in_training_auroc": trainer.in_training_auroc}
                if trainer.in_training_auroc is not None:
                    print(f"  in training, the head's AUROC on the trained kinds (last quarter): "
                          f"{trainer.in_training_auroc:.3f}", flush=True)
                for senses in (True, False):
                    condition = "seeing and hearing the film" if senses else "camera and microphone off"
                    started = time.time()
                    result = battery(trainer, cfg, film, senses, seed, args.null_draws, trained)
                    run[condition] = summary(result)
                    print(f"  battery, {condition}: {time.time() - started:.0f}s", flush=True)
                    if rate > 0:
                        for line in awareness_lines({"injection": result}):
                            print("   " + line)
                results["runs"][f"seed {seed} · {label}"] = run

    print("\nResults (folds split by the kinds the 'on' brain was trained on, for both brains)")
    for name, run in results["runs"].items():
        during = run["in_training_auroc"]
        print("\n".join(table(
            f"{name}  (planted on {run['planted_fraction']:.1%} of media rows"
            + (f"; in-training AUROC {during:.3f}" if during is not None else "") + ")",
            {k: v for k, v in run.items() if k not in ("planted_fraction", "in_training_auroc")})))
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
