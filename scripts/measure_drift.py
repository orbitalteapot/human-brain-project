"""Does a conversation feel its moments the way training felt them? Channel by channel.

A tiny brain is trained on the test suite's synthetic film and books (the setup of
``scripts/measure_introspection.py``: introspection at its defaults), saved, and loaded
the way ``talk.py`` loads one. Then (``brain/eval/drift.py``):

* **training**: further media steps taken as training takes them — training mode,
  perturbations planted — with the weights frozen, every row's self-state recorded;
* **conversation**: the same film through an ``InteractionSession`` — each window's frames
  seen, its sound heard, its words perceived — continuously (memory carried across
  viewings, as a conversation carries it) and in fresh viewings (a new stream at each,
  as training starts one at each viewing); and the film's words alone, camera and
  microphone off;

and each channel's conversational values are set against training's clean distribution.
Then a perturbation is planted in conversation, paired against the same moment clean,
and the rise of the ``disturbance`` channel is set beside the rise training's own
planting produces.

    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/measure_drift.py
    python scripts/measure_drift.py --steps 800 --seeds 0 1 --json drift.json
    python scripts/measure_drift.py --checkpoint path/brain.pt     # a brain already trained
                                                                   # (on the same film)

Runs on any revision of ``InteractionSession`` (one without ``life`` is loaded as it
always was), so the same script measures before and after a change.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))

from torch.utils.data import DataLoader  # noqa: E402

from brain.brain import Brain  # noqa: E402
from brain.checkpoint import load_compatible  # noqa: E402
from brain.config import Config  # noqa: E402
from brain.curriculum import Curriculum  # noqa: E402
from brain.data import MediaWindowDataset, TextCorpusDataset  # noqa: E402
from brain.data.media import decode_media_windows  # noqa: E402
from brain.eval.drift import (  # noqa: E402
    compare, conversation_readings, drift_lines, felt_response, fresh_stream,
    planted_response, training_readings)
from brain.interface import InteractionSession  # noqa: E402
from brain.memory import EpisodicStore, MindState  # noqa: E402
from brain.training import LifespanTrainer  # noqa: E402
from measure_introspection import tiny  # noqa: E402


def train(cfg, film: Path, books: Path, steps: int, seed: int, out: Path, batch: int) -> Path:
    """``steps`` steps, every fourth a text step, as measure_introspection trains."""
    torch.manual_seed(seed)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=steps,
                              curriculum=Curriculum(cfg))
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    media = iter(DataLoader(MediaWindowDataset(film, cfg, sequence_length=cfg.sequence_length),
                            batch_size=batch))
    text = iter(DataLoader(TextCorpusDataset(books, cfg, sequence_length=2), batch_size=batch))
    started = time.time()
    for step in range(steps):
        trainer.step("text" if step % 4 == 3 else "media", next(text if step % 4 == 3 else media))
        if (step + 1) % 100 == 0:
            print(f"    step {step + 1}/{steps}  {time.time() - started:5.0f}s", flush=True)
    path = out / "brain.pt"
    trainer.save(path)
    return path


def replay(cfg, checkpoint: Path, film: Path, steps: int, seed: int, batch: int):
    """Training's own moments, the weights frozen."""
    torch.manual_seed(seed + 101)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=steps,
                              curriculum=Curriculum(cfg))
    trainer.load(checkpoint)
    media = iter(DataLoader(MediaWindowDataset(film, cfg, sequence_length=cfg.sequence_length),
                            batch_size=batch))
    return training_readings(trainer, (next(media) for _ in range(steps)))


def session_for(cfg, checkpoint: Path, store: str = "life") -> InteractionSession:
    """The brain loaded as talk.py loads it: weights, then whatever the conversation
    carries from training (a revision without ``life`` carries nothing). ``store``:
    ``life`` recalls the episodes it formed while training (as measure_introspection
    does), ``empty`` a first conversation's empty store (what talk.py starts with)."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    torch.manual_seed(5)
    model = Brain(cfg)
    load_compatible(model, payload["model"])
    model.eval()
    episodes = Path(str(checkpoint) + ".episodes")
    episodic = EpisodicStore.load(episodes) if store == "life" and episodes.exists() else None
    extra = {}
    if "life" in inspect.signature(InteractionSession).parameters:
        from brain.interface.continuity import Life

        extra["life"] = Life.from_checkpoint(payload, cfg, torch.device("cpu"), model=model)
    return InteractionSession(model, cfg, torch.device("cpu"), state=MindState(),
                              episodic=episodic, ear_backend="learned", **extra)


def measure(cfg, checkpoint: Path, film: Path, replay_steps: int, viewings: int, seed: int,
            batch: int) -> dict:
    """One brain's comparison: training's own moments, replayed with the weights frozen, set channel by
    channel against four conversation conditions (the film continuously, in fresh viewings, in fresh
    viewings with an empty store, and its words alone); then the felt response to a perturbation planted
    in conversation (``noise`` and ``amplify``, which training plants, and ``foreign``, which it never
    does), pooled over half the viewings."""
    # The windows training lives: whole chunks of ``sequence_length``, the partial one
    # at the end of a viewing dropped (``MediaWindowDataset``).
    windows = list(decode_media_windows(film, cfg))
    windows = windows[: len(windows) // cfg.sequence_length * cfg.sequence_length]
    training = replay(cfg, checkpoint, film, replay_steps, seed, batch)
    words = [{"text": w["text"]} for w in windows]
    conditions = {
        "film, continuous": lambda: conversation_readings(
            session_for(cfg, checkpoint), windows, viewings),
        "film, fresh viewings": lambda: conversation_readings(
            session_for(cfg, checkpoint), windows, viewings, fresh=True),
        "film, fresh viewings, empty store": lambda: conversation_readings(
            session_for(cfg, checkpoint, store="empty"), windows, viewings, fresh=True),
        "words only, camera and microphone off": lambda: conversation_readings(
            session_for(cfg, checkpoint), words, viewings, senses=False),
    }
    result = {"training": planted_response(training), "conditions": {}}
    for name, run in conditions.items():
        result["conditions"][name] = compare(training, run())
    # The felt response, in conversation, to the kinds training plants (and the one it
    # never plants), at strength 1.0 — inside training's 0.25-1.5.
    session = session_for(cfg, checkpoint)
    responses = {}
    for viewing in range(max(1, viewings // 2)):
        fresh_stream(session)
        for kind, entry in felt_response(session, windows, kinds=("noise", "amplify", "foreign"),
                                         strength=1.0, seed=seed + viewing).items():
            responses.setdefault(kind, []).append(entry)
    result["felt_in_conversation"] = {}
    for kind, entries in responses.items():
        count = sum(e["n"] for e in entries)
        pooled = {key: sum(e[key] * e["n"] for e in entries) / count
                  for key in ("clean_mean", "injected_mean", "rise", "rose", "auroc")}
        result["felt_in_conversation"][kind] = {**pooled, "n": count}
    return result


def report(name: str, result: dict) -> None:
    """Print one brain's result: training's planted rise, how many channels each conversation condition
    keeps within training's range, and the felt response in conversation."""
    print(f"\n{name}")
    t = result["training"]
    if "auroc" in t:
        print(f"  training: {t['n_clean']} clean rows, {t['n_planted']} planted; disturbance "
              f"clean {t['clean_mean']:.3f}, planted {t['planted_mean']:.3f} "
              f"(rise {t['rise']:+.3f}, AUROC {t['auroc']:.3f})")
    for condition, table in result["conditions"].items():
        within = sum(row["within"] for row in table.values())
        for line in drift_lines(table, f"  conversation — {condition}: {within}/{len(table)} channels within"):
            print(line)
    for kind, entry in result["felt_in_conversation"].items():
        print(f"  felt in conversation, {kind:8s} at 1.0: disturbance clean {entry['clean_mean']:.3f}, "
              f"injected {entry['injected_mean']:.3f} (rise {entry['rise']:+.4f}, rose in "
              f"{entry['rose']:.0%}, AUROC {entry['auroc']:.3f}, n {entry['n']})")


def main(argv=None) -> int:
    """The command line (the module docstring): for each seed, train a tiny brain (or take
    ``--checkpoint``, once), measure it and print the report; all of it to ``--json`` when asked."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--checkpoint", type=Path, default=None,
                        help="a tiny brain already trained (its film is rebuilt)")
    parser.add_argument("--replay-steps", type=int, default=20,
                        help="frozen training steps whose moments are recorded")
    parser.add_argument("--viewings", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--film-seconds", type=int, default=13,
                        help="the synthetic film's length: 13 s is two chunks of three "
                             "windows, so training carries a stream into its second chunk")
    parser.add_argument("--batch-size", type=int, default=3,
                        help="media rows a step; 3 against two chunks a viewing puts a "
                             "continued stream in every other batch (only a batch's first "
                             "row continues one)")
    parser.add_argument("--work", type=Path, default=None,
                        help="keep the film, books and trained brains here")
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)

    from synthetic import write_books, write_film

    results = {"args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
               "runs": {}}
    with tempfile.TemporaryDirectory() as temporary:
        work = args.work or Path(temporary)
        (work / "film").mkdir(parents=True, exist_ok=True)
        (work / "books").mkdir(exist_ok=True)
        film = write_film(work / "film" / "sample.mp4", seconds=args.film_seconds)
        books = write_books(work / "books")
        cfg = tiny(Config.introspection_rate, args.learning_rate)
        for seed in args.seeds:
            checkpoint = args.checkpoint
            if checkpoint is None:
                (work / f"seed{seed}").mkdir(exist_ok=True)
                print(f"seed {seed}: training {args.steps} steps", flush=True)
                checkpoint = train(cfg, film, books, args.steps, seed, work / f"seed{seed}",
                                   args.batch_size)
            result = measure(cfg, checkpoint, film, args.replay_steps, args.viewings, seed,
                             args.batch_size)
            results["runs"][f"seed {seed}"] = result
            report(f"seed {seed}", result)
            if args.checkpoint is not None:
                break
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
