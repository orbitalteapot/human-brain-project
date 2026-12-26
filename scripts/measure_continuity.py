"""What an ordinary night changes of who it is, measured; then growth steps judged against it.

The continuity battery (``brain/eval/continuity_of_self.py``) judges a growth step, a move
to other hardware or a change of senses against what an ordinary night changes. A living
being measures its own nights (``night.py``, ``live_in_world.py``: the battery at both ends
of every night, kept beside its checkpoint); this script shows the method end to end on the
test suite's tiny brain, so the numbers in docs/growing-up.md are measured, not assumed:

1. **an infancy**: a tiny brain trained on the synthetic film and books, every gate open;
2. **its records**: the episodes of a day (the film's words and what it was told, each a
   moment's hippocampal summary in its own store), its autobiography, its name, and the
   people it knows (synthetic faces and voice prints in their spaces: the battery's people
   measure needs views, and no real face or voice is used here);
3. **ordinary nights**, each the battery at both ends: the night relives part of the day
   (media steps) and consolidates what it was told that day (``sleep``, as the night's
   consolidate phase does, its forgetting guard at the night's own 2%);
4. **steps judged against them** (``guarded``): a layer deeper, a wider feed-forward and a
   larger memory (``brain/growth/ops.py``: function-preserving), then a careless layer (a copy
   of its first whose output projections were not zeroed: not function-preserving; judged by
   how much it changes the being, against a night), a move that lost the people memory, and a
   change of its eyes' encoder whose face views were not made again — the last two must be
   undone.

    OMP_NUM_THREADS=1 python scripts/measure_continuity.py                 # ~4 minutes on a CPU
    python scripts/measure_continuity.py --nights 6 --json continuity.json

The script and its numbers are out of the being's reach (``brain/guard/selfchange.py``).
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from torch.utils.data import DataLoader  # noqa: E402

from brain.brain import Brain  # noqa: E402
from brain.config import Config  # noqa: E402
from brain.curriculum import Curriculum  # noqa: E402
from brain.data import MediaWindowDataset, TextCorpusDataset  # noqa: E402
from brain.eval import continuity_of_self as battery  # noqa: E402
from brain.training import LifespanTrainer  # noqa: E402

#: What it is told each day (a day's journal), in turn; the night consolidates it.
DAYS = (
    "What is your name?\nMy name is Kit.\n\n",
    "What is a zebra?\nA zebra is a wild horse of Africa with black and white stripes.\n\n",
    "Why is the sky blue?\nSunlight scatters off the air, and blue scatters the most.\n\n",
    "What is ice?\nIce is water that has frozen solid below zero degrees.\n\n",
    "Who made you?\nMy owner made me, and I live in a house with a garden.\n\n",
    "What do you like?\nI like reading by the window when it snows.\n\n",
    "Where is the cup?\nThe cup is on the kitchen table.\n\n",
    "What is a fox?\nA fox is a small wild dog with a bushy tail.\n\n",
)


def tiny(seed_layers: int = 2, learning_rate: float = 1e-3) -> Config:
    """The test suite's tiny brain, two workspace layers deep."""
    return dataclasses.replace(
        Config(), model_dim=64, transformer_heads=4, memory_dim=96,
        transformer_layers=seed_layers, frame_encoder_layers=1, temporal_encoder_layers=1,
        auditory_layers=1, text_encoder_layers=1, language_production_layers=1,
        narrative_layers=1, video_frames=2, num_object_slots=3,
        workspace_audio_tokens=4, workspace_text_tokens=4, workspace_memory_tokens=2,
        text_tokens=32, param_dtype="fp32", sequence_length=3, episodic_capacity=400,
        negative_queue_size=64, warmup_steps=20, lifetime_experience_hours=1.0,
        learning_rate=learning_rate)


def people(seed: int = 0, count: int = 4, views: int = 6, width: int = 32, space: str = "face:base"):
    """A people memory of ``count`` people, each with ``views`` face views in ``space`` and
    voice-print meetings, drawn around a centre of their own (synthetic: no real face or voice)."""
    from brain.memory.people import PeopleMemory
    from brain.memory.voiceprint import Print

    rng = np.random.default_rng(seed)
    memory = PeopleMemory()
    for index in range(count):
        person = memory._new(when=0.0, name=["Ada", "Bo", "Cleo", "Dag", "Eir", "Finn"][index % 6])
        centre = rng.normal(size=width)
        faces = centre[None, :] + 0.35 * rng.normal(size=(views, width))
        memory.banks[person.pid][space] = (faces / np.linalg.norm(faces, axis=1, keepdims=True)).astype(np.float32)
        voice = rng.normal(size=width)
        meetings = voice[None, :] + 0.35 * rng.normal(size=(views, width))
        memory.prints.prints.setdefault("speaker:test", {})[person.pid] = Print(
            meetings=meetings.astype(np.float32), counts=np.ones(views, np.float32), last=0.0)
    return memory


def record_day(trainer, store, texts: List[str]) -> None:
    """The day's moments as its episodes: each text perceived and kept with its summary."""
    from brain.interface import InteractionSession
    from brain.interface.continuity import Life
    from brain.memory import MindState

    with battery.quiet(trainer.model):
        session = InteractionSession(trainer.model, trainer.cfg, trainer.device, state=MindState(),
                                     episodic=store, ear_backend="learned", life=Life.from_trainer(trainer))
        for text in texts:
            outputs = session.perceive(text)
            store.write(trainer.model.hippocampus.summarize(outputs["memory"][0]), text=text,
                        salience=0.5, age_years=0.1, source="live")


def careless_layer(trainer):
    """A layer appended as a plain copy of its first layer, its output projections NOT zeroed: it
    adds what that layer adds once more, at the top. Not a growth this project makes (``deepen``
    zeroes them); the battery must undo it."""
    from brain.growth import ops

    stack = ops.workspace(trainer.model)
    block = copy.deepcopy(stack.layers[0])
    stack.layers.append(block)

    class Careless:
        detail = "a careless layer (a copy of its first, its output not zeroed)"

        def take_back(self):
            if stack.layers[-1] is block:
                del stack.layers[-1]
    return Careless()


def new_eyes(memory, space: str = "face:base", to: str = "face:large"):
    """Its eyes' encoder changed and the face views not made again: the people memory now looks
    up faces in ``to``, where it holds no view of anyone."""
    for bank in memory.banks.values():
        if space in bank:
            bank[to] = np.zeros((0, bank[space].shape[1]), np.float32)
            del bank[space]

    class Undo:
        detail = "new eyes, faces not made again"

        def take_back(self):
            pass
    return Undo()


def lost_people(memory):
    """A move that lost the people memory's file: it knows no one (the battery must undo it)."""
    held = dict(memory.people), dict(memory.banks)
    memory.people.clear()
    memory.banks.clear()

    class Undo:
        detail = "a move that lost the people it knows"

        def take_back(self):
            memory.people.update(held[0])
            memory.banks.update(held[1])
    return Undo()


def run(work: Path, nights: int = 5, infancy: int = 300, relive: int = 24, consolidate: int = 24,
        seed: int = 0, log=print) -> Dict[str, Any]:
    """The whole measurement (the module docstring); its numbers as a dict."""
    from synthetic import write_books, write_film

    from brain.agency.sleep import sleep
    from brain.growth import ops
    from brain.memory import EpisodicStore

    torch.manual_seed(seed)
    film = write_film(work / "film.mp4", seconds=13)
    (work / "books").mkdir(parents=True, exist_ok=True)
    books = write_books(work / "books")
    journal = work / "learned" / "journal.txt"
    journal.parent.mkdir(parents=True, exist_ok=True)
    journal.write_text("", encoding="utf-8")
    cfg = tiny()
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=infancy + nights * 200,
                              curriculum=Curriculum(cfg))
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    media = DataLoader(MediaWindowDataset(film, cfg, sequence_length=cfg.sequence_length), batch_size=3)
    text = DataLoader(TextCorpusDataset(books, cfg, sequence_length=2), batch_size=3)

    def stream(loader):
        while True:
            yield from loader
    media_rows, text_rows = stream(media), stream(text)
    started = time.time()
    for step in range(infancy):
        trainer.step("text" if step % 4 == 3 else "media", next(text_rows if step % 4 == 3 else media_rows))
    log(f"infancy: {infancy} steps in {time.time() - started:.0f}s")
    store = EpisodicStore(cfg.model_dim, cfg.episodic_capacity, identity_dim=cfg.identity_dim)
    memory = people(seed)
    trainer.self_model.remember_self(kind="name", text="My owner named me Kit.")
    checkpoint = work / "life.pt"
    log_path = battery.NightLog.beside(checkpoint)

    def being():
        return battery.Being.of_trainer(trainer, episodic=store, people=memory, name="Kit")

    out: Dict[str, Any] = {"setup": {"infancy_steps": infancy, "relive_steps": relive,
                                     "consolidate_steps": consolidate, "learning_rate": cfg.learning_rate,
                                     "model_dim": cfg.model_dim, "layers": cfg.transformer_layers,
                                     "parameters": sum(p.numel() for p in trainer.model.parameters())},
                           "nights": [], "steps": []}
    for night in range(nights):
        told = DAYS[night % len(DAYS)]
        with open(journal, "a", encoding="utf-8") as handle:
            handle.write(told)
        record_day(trainer, store, [told.split("\n")[0], told.split("\n")[1],
                                    *[f"I watched the bar slide across, day {night}, moment {i}." for i in range(4)]])
        watch = battery.NightWatch(log_path, say=log)
        watch.evening(being())
        for _ in range(relive):
            trainer.step("media", next(media_rows))
        report = sleep(trainer, journal, books, max_steps=consolidate, batch_size=4, eval_windows=8)
        row = watch.morning(being(), ordinary=True, what=f"night {night + 1}")
        row["consolidation_kept"] = bool(report.get("kept"))
        out["nights"].append({"night": night + 1, "changes": row["drift"]["changes"],
                              "consolidation_kept": bool(report.get("kept")),
                              "seconds": row["seconds"]})
    thresholds = log_path.thresholds()
    out["thresholds"] = thresholds
    steps = [
        ("deepen", lambda: ops.deepen(trainer)),
        ("widen", lambda: ops.widen(trainer, fold=True)),
        ("memory", lambda: ops.grow_memory(trainer, [store])),
        ("careless layer", lambda: careless_layer(trainer)),
        ("a move that lost its people", lambda: lost_people(memory)),
        ("new eyes, faces not made again", lambda: new_eyes(memory)),
    ]
    for name, step in steps:
        layers = ops.layer_count(trainer.model)
        kind = "senses" if "eyes" in name else "move" if "move" in name else "growth"
        watched = battery.guarded(step, being, log_path, kind=kind, what=name, say=log)
        out["steps"].append({"step": name, "changes": watched.row["drift"]["changes"],
                             "lost": watched.row["drift"]["lost"], "passed": watched.verdict.passed,
                             "undone": watched.undone, "layers_before": layers,
                             "layers_after": ops.layer_count(trainer.model),
                             "verdict": watched.verdict.words()})
    out["seconds"] = round(time.time() - started, 1)
    return out


def table(result: Dict[str, Any]) -> List[str]:
    """The result as lines: each night's change per measure, the thresholds, each step."""
    lines = [f"Setup: {result['setup']}"]
    head = f"{'':28s}" + "".join(f"{m:>12s}" for m in battery.MEASURES)
    lines.append(head)

    def fmt(v):
        return f"{'-':>12s}" if v is None else f"{v:12.5f}"
    for night in result["nights"]:
        lines.append(f"{'night ' + str(night['night']):28s}" + "".join(fmt(night["changes"].get(m))
                                                                     for m in battery.MEASURES))
    if result.get("thresholds"):
        lines.append(f"{'threshold':28s}" + "".join(fmt(result["thresholds"].get(m)) for m in battery.MEASURES))
    for step in result["steps"]:
        lines.append(f"{step['step'][:28]:28s}" + "".join(fmt(step["changes"].get(m)) for m in battery.MEASURES)
                     + f"   {'kept' if step['passed'] else 'UNDONE'}")
    return lines


def main(argv: Optional[List[str]] = None) -> int:
    """The command line (the module docstring)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--nights", type=int, default=5)
    parser.add_argument("--infancy", type=int, default=300)
    parser.add_argument("--relive", type=int, default=24, help="media steps a night relives")
    parser.add_argument("--consolidate", type=int, default=24, help="consolidation steps a night")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as folder:
        result = run(Path(folder), args.nights, args.infancy, args.relive, args.consolidate, args.seed)
    for line in table(result):
        print(line)
    if args.json is not None:
        args.json.write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
