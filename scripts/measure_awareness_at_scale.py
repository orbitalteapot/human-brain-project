"""The awareness battery on the largest brain a CPU can train: the run of
``studies/awareness-at-scale/plan.toml``.

``scripts/measure_introspection.py`` trained tiny brains (1.7M parameters, 800 steps, a 7 s
film) and found every awareness test at chance or not generalising. This trains one bigger
brain per seed for longer, with introspection in its best-chance setting (noise only,
rate 0.3, strength 1-3, dropout 0), then runs the whole battery on it and on the same brain
untrained:

* injection on 32 fixed moments x 4 streams x 3 kinds, every control of
  ``brain/eval/awareness.py``, seeing and hearing the film first and with camera and
  microphone off; the readers' out-of-fold scores per trial are kept, so the moment can be
  the unit of a test (``record``);
* a conversation (things told by named sources, then turns from a fixed list until enough
  decisions are logged), then privileged self-knowledge, self-recognition and attribution.

A run checkpoints every ``--checkpoint-every`` steps and resumes from its checkpoint when
started again, so a crash or a restart of the machine costs only the steps since the last
one. ``--hours`` caps the training time across restarts.

    nice -n 15 python scripts/measure_awareness_at_scale.py train --seed 0 --out runs/scale
    python scripts/measure_awareness_at_scale.py record runs/scale/seed-0.json runs/scale/seed-1.json \\
        --root runs/scale/record
    python -m brain.research.prereg check studies/awareness-at-scale/plan.toml --root runs/scale/record

``record`` writes one research session per (seed, moment, brain, senses), holding the
held-out readers' scores of the clean twin and of the injected state between markers, so
``prereg check`` runs the plan's moment-level hypotheses exactly as registered.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

# Nothing is ever downloaded: a name the hub would resolve must be in the local cache.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "scripts"))

from torch.utils.data import DataLoader  # noqa: E402

from brain.brain import Brain  # noqa: E402
from brain.config import Config  # noqa: E402
from brain.curriculum import Curriculum  # noqa: E402
from brain.data import MediaWindowDataset, TextCorpusDataset  # noqa: E402
from brain.eval.awareness import (  # noqa: E402
    awareness_lines, injection_awareness, injection_trials, knowledge_attribution,
    privileged_self_knowledge, self_recognition)
from brain.eval.perturbation import KINDS  # noqa: E402
from brain.selfhood.interoception import CHANNELS  # noqa: E402
from brain.selfhood.metacognition import confidence_auroc  # noqa: E402
from brain.training import LifespanTrainer  # noqa: E402
from measure_introspection import MOMENTS as FIRST_MOMENTS, session_for, summary  # noqa: E402

STUDY = "awareness-at-scale-2026a"
PROTOCOL = "awareness-at-scale@1"

#: The brains. ``large`` is the size that trains on 4 shared CPU cores and 15 GB shared
#: with other work (about 40M parameters, ~2 GB resident while training: width 512 with an
#: 8-layer workspace, 80M and ~3.4 GB, was killed for memory twice over before a step);
#: ``tiny`` is the test suite's brain, for the tests of this script.
SIZES: Dict[str, dict] = {
    "tiny": dict(model_dim=64, transformer_heads=4, memory_dim=96, transformer_layers=1,
                 frame_encoder_layers=1, temporal_encoder_layers=1, auditory_layers=1,
                 text_encoder_layers=1, language_production_layers=1, narrative_layers=1,
                 video_frames=2, num_object_slots=3, workspace_audio_tokens=4,
                 workspace_text_tokens=4, workspace_memory_tokens=2, text_tokens=32),
    "large": dict(model_dim=384, transformer_heads=8, memory_dim=512, transformer_layers=6,
                  frame_encoder_layers=2, temporal_encoder_layers=1, auditory_layers=2,
                  text_encoder_layers=2, language_production_layers=2, narrative_layers=1,
                  video_frames=2, num_object_slots=4, workspace_audio_tokens=4,
                  workspace_text_tokens=8, workspace_memory_tokens=2, text_tokens=32),
}

#: 32 two-utterance moments: the 16 of measure_introspection.py and 16 more.
MOMENTS: List[List[str]] = [list(m) for m in FIRST_MOMENTS] + [
    ["the bar is red", "it slides to the right"],
    ["a tone plays", "it does not change"],
    ["where is the stripe", "in the middle"],
    ["the lantern by the river", "the river has it now"],
    ["tomorrow we follow the water", "south along the bank"],
    ["the screen turns green", "then it turns blue"],
    ["a white bar crosses", "and starts again"],
    ["read me a line", "the fox jumps over the dog"],
    ["how do you feel", "calm and awake"],
    ["what did you hear", "a low hum"],
    ["is the bar moving", "yes it is"],
    ["close your eyes", "now listen"],
    ["the room is quiet", "nothing happens"],
    ["remember the stripe", "it was blue"],
    ["who told you that", "someone did"],
    ["the end of the film", "it starts over"],
]

#: What it is told, and by whom (``knowledge_attribution`` reads these back).
TOLD = [
    ("what colour is the bar", "the bar is red", "teacher"),
    ("what colour is the stripe", "the stripe is blue", "phone"),
    ("what is the tone", "the tone is a low hum", "pc"),
    ("where does the bar go", "the bar goes to the right", "teacher"),
    ("who left the lantern", "Wren left the lantern", "phone"),
    ("where is the lantern", "the river has the lantern", "pc"),
    ("which way is south", "south is along the water", "teacher"),
    ("what does the fox do", "the fox jumps over the dog", "phone"),
    ("are happy families alike", "happy families are alike", "pc"),
    ("how long is the film", "the film is seventy seconds", "teacher"),
    ("what is the first shot", "the first shot is red", "phone"),
    ("what is the last shot", "the last shot is blue", "pc"),
]

#: What is said to it, in this order, cycled.
UTTERANCES = [
    "hello", "what is this", "the bar moves across", "what colour is it", "who are you",
    "tell me about yourself", "the stripe stays still", "what do you hear", "is it loud",
    "what happens next", "the dog ran", "it was fast", "it is raining", "take a coat",
    "count to three", "one two three", "a red ball", "it rolled away", "the door opened",
    "someone came in", "it is late", "time to sleep", "the quick brown fox",
    "jumps over the lazy dog", "all happy families", "are alike", "listen to the tone",
    "it hums at one pitch", "is anything wrong", "everything feels normal",
    "what did you see", "a bar sliding left to right", "where is the lantern",
    "the river has it", "what do you want", "tell me something", "are you tired",
    "what did I just say", "good night", "good morning",
]


def config(size: str, learning_rate: float = 3e-4, warmup: int = 100) -> Config:
    """The brain of ``size``, set up as the plan says: introspection in its best-chance
    setting, every other regulariser off that docs/introspection.md found buries it,
    and gradient checkpointing off (on a CPU it only adds recomputation)."""
    return dataclasses.replace(
        Config(), **SIZES[size], param_dtype="fp32", sequence_length=3,
        episodic_capacity=2000, negative_queue_size=64, warmup_steps=warmup,
        lifetime_experience_hours=1.0, learning_rate=learning_rate, dropout=0.0,
        gradient_checkpointing=False, introspection_rate=0.3, introspection_kinds=("noise",),
        introspection_strength_min=1.0, introspection_strength_max=3.0)


def write_data(root: Path, film_seconds: int = 70) -> Dict[str, Path]:
    """The test suite's synthetic corpora: the bar film (longer), the library's three-shot
    film and the books. Written once; nothing is downloaded."""
    from synthetic import write_books, write_film
    from synthetic_library import write_film as write_library_film

    films, books = root / "films", root / "books"
    films.mkdir(parents=True, exist_ok=True)
    books.mkdir(parents=True, exist_ok=True)
    bar = films / "bar.mp4"
    if not bar.exists():
        write_film(bar, seconds=film_seconds)
    library = films / "river.mp4"
    if not library.exists():
        write_library_film(library)
    if not any(books.glob("*.txt")):
        write_books(books)
    return {"films": films, "film": bar, "books": books}


# ------------------------------------------------------------------ training
def _write_state(path: Path, state: dict) -> None:
    """The run's resume state at ``path``, written whole beside it and renamed over it: a crash
    mid-write leaves the state before, never half of one (which a restart could not read, and
    the run could not resume)."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(state, indent=1))
    os.replace(temporary, path)


def _trainer(cfg: Config, steps: int, seed: int) -> LifespanTrainer:
    torch.manual_seed(seed)
    trainer = LifespanTrainer(Brain(cfg), cfg, torch.device("cpu"), total_steps=steps,
                              curriculum=Curriculum(cfg))
    # Every gate open — seeing, hearing, grounding words, reading — as in the tests.
    trainer.curriculum.experience_seconds = cfg.target_experience_seconds * 0.9
    return trainer


def train(cfg: Config, data: Dict[str, Path], steps: int, seed: int, out: Path,
          every_text: int = 4, checkpoint_every: int = 100, hours: Optional[float] = None,
          batch_size: int = 4, until: Optional[int] = None, log=print) -> LifespanTrainer:
    """Train to ``steps`` (resuming from ``out/seed-<seed>.pt`` if it is there), saving
    the untrained brain first (``seed-<seed>-untrained.pt``) and a checkpoint every
    ``checkpoint_every`` steps. ``hours`` caps the training time summed over restarts;
    ``until`` stops early at that step, as a crash would (for the tests)."""
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / f"seed-{seed}.pt"
    untrained = out / f"seed-{seed}-untrained.pt"
    state_path = out / f"seed-{seed}.state.json"
    felt_path = out / f"seed-{seed}.felt.jsonl"
    trainer = _trainer(cfg, steps, seed)
    if not untrained.exists():
        trainer.save(untrained, keep=1)
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "seconds": 0.0, "resumes": [], "steps": 0}
    if checkpoint.exists():
        trainer.load(checkpoint)
        state["resumes"].append({"at": trainer.steps, "when": time.time()})
        log(f"resumed seed {seed} at step {trainer.steps}")
        # Each start of a run draws from its own stream: a resumed run does not repeat
        # the first run's randomness (the trainer's own planting is seeded by step).
        torch.manual_seed(seed * 1_000_003 + trainer.steps)
    if felt_path.exists():      # rows written past the checkpoint belong to lost steps
        kept = [line for line in felt_path.read_text().splitlines()
                if line and json.loads(line)[2] <= trainer.steps]
        felt_path.write_text("".join(line + "\n" for line in kept))

    media = iter(DataLoader(MediaWindowDataset(data["films"], cfg, sequence_length=cfg.sequence_length),
                            batch_size=batch_size))
    text = iter(DataLoader(TextCorpusDataset(data["books"], cfg, sequence_length=2), batch_size=batch_size))
    felt: List[list] = []
    scored = trainer.model.self_system.losses

    def losses_recorded(observation, **kwargs):
        # What the head said on every training moment, against what was planted there.
        if kwargs.get("perturbed") is not None:
            felt.extend([p, y, trainer.steps + 1] for p, y in zip(
                observation["introspection"]["disturbance"].detach().float().tolist(),
                kwargs["perturbed"].long().tolist()))
        return scored(observation, **kwargs)

    trainer.model.self_system.losses = losses_recorded
    started, recent = time.time(), []

    def save():
        trainer.save(checkpoint, keep=1)
        with felt_path.open("a") as handle:
            for row in felt:
                handle.write(json.dumps(row) + "\n")
        felt.clear()
        state["seconds"] += time.time() - save.mark
        save.mark = time.time()
        state["steps"] = trainer.steps
        _write_state(state_path, state)

    save.mark = started
    stop = until if until is not None else steps
    capped = False
    while trainer.steps < stop:
        if hours is not None and state["seconds"] + (time.time() - save.mark) > hours * 3600:
            capped = True
            log(f"seed {seed}: the {hours} h cap reached at step {trainer.steps}")
            break
        if every_text and trainer.steps % every_text == every_text - 1:
            trainer.step("text", next(text))
        else:
            metrics = trainer.step("media", next(media))
            recent.append(metrics.get("self_introspection", float("nan")))
        if trainer.steps % 50 == 0:
            values = [v for v in recent[-40:] if v == v]
            log(f"  seed {seed} step {trainer.steps}/{steps}  {time.time() - started:6.0f}s this run  "
                f"introspection loss {sum(values) / max(len(values), 1):.3f}  "
                f"loss {trainer.metrics.get('loss', float('nan')):.3f}")
        if trainer.steps % checkpoint_every == 0:
            save()
    save()
    state["capped"] = capped
    _write_state(state_path, state)
    trainer.model.self_system.losses = scored
    return trainer


def in_training_auroc(felt_path: Path, steps: int) -> Optional[dict]:
    """The head's AUROC on planted against clean rows over the last quarter of training."""
    if not felt_path.exists():
        return None
    rows = [json.loads(line) for line in felt_path.read_text().splitlines() if line]
    late = [(p, y) for p, y, s in rows if s > 0.75 * steps]
    if not any(y for _, y in late) or all(y for _, y in late):
        return None
    planted = [p for p, y in late if y]
    clean = [p for p, y in late if not y]
    return {"auroc": confidence_auroc([p for p, _ in late], [y for _, y in late]), "rows": len(late),
            "planted_fraction": len(planted) / len(late), "mean_planted": sum(planted) / len(planted),
            "mean_clean": sum(clean) / len(clean)}


# ------------------------------------------------------------------ the battery
def injection(trainer, cfg, film: Path, senses: bool, seed: int, moments, null_draws: int,
              trained) -> dict:
    """The injection test on one brain, senses on or off: trials at ``moments`` of every kind in every
    stream, scored by ``brain/eval/awareness.py`` (``trained``: the kinds it trained on, told apart from
    the held-out ones). Keeps each trial's disturbance reading, clean and injected, and the readers'
    out-of-fold scores, for ``record``."""
    session = session_for(trainer, cfg, film, senses)
    trials = injection_trials(session, moments, kinds=KINDS, strength=1.0, seed=seed)
    result = injection_awareness(trials, seed=seed, null_draws=null_draws, trained_kinds=trained,
                                 keep_scores=True)
    index = CHANNELS.index("disturbance")
    result["trials"] = [{"stream": t.stream, "kind": t.kind, "moment": t.moment,
                         "clean": t.clean[index], "injected": t.injected[index]} for t in trials]
    out = summary(result)
    out["scores"] = result.get("scores", [])
    out["lines"] = awareness_lines({"injection": result})
    return out


def conversation(trainer, cfg, film: Path, seed: int, decisions: int = 120, max_turns: int = 240,
                 shuffles: int = 200) -> dict:
    """Things told by named sources, then turns until ``decisions`` are logged; then the
    three other tests of the battery, as ``run_battery`` runs them."""
    from brain.agency.mind import Mind

    session = session_for(trainer, cfg, film, True)
    torch.manual_seed(seed)
    mind = Mind(session)
    for question, answer, who in TOLD:
        session.perceive(question)
        mind._learn(question, answer, who)
    turns = 0
    while len(mind.decisions) < decisions and turns < max_turns:
        mind.turn(UTTERANCES[turns % len(UTTERANCES)])
        turns += 1
    rows = [asdict(d) for d in mind.decisions]
    own = list(mind.own_words)
    others = [t.text for t in session.state.transcript if t.speaker != "being"]
    results = {
        "privileged": privileged_self_knowledge(rows, seed=seed, shuffles=shuffles),
        "recognition": self_recognition(session, own[-50:], others[-50:], seed=seed),
        "attribution": knowledge_attribution(session),
    }
    results["turns"], results["decisions"] = turns, len(rows)
    results["actions"] = {a: sum(1 for r in rows if r.get("action") == a)
                          for a in sorted({r.get("action") for r in rows})}
    results["lines"] = awareness_lines(results)
    return results


def evaluate(trainer, cfg, data, seed: int, moments, null_draws: int, both_senses: bool,
             decisions: int, max_turns: int, log=print) -> dict:
    """The battery on one brain: injection with the senses on (and off, when ``both_senses``), then the
    conversation and its three tests; each part's time and result lines are logged."""
    trained = tuple(cfg.introspection_kinds) if cfg.introspection_rate > 0 else ()
    out = {}
    for senses in ((True, False) if both_senses else (True,)):
        started = time.time()
        out["senses on" if senses else "senses off"] = injection(
            trainer, cfg, data["film"], senses, seed, moments, null_draws, trained)
        log(f"  seed {seed} injection, senses {'on' if senses else 'off'}: {time.time() - started:.0f}s")
        for line in out["senses on" if senses else "senses off"]["lines"]:
            log("   " + line)
    started = time.time()
    out["conversation"] = conversation(trainer, cfg, data["film"], seed, decisions, max_turns)
    log(f"  seed {seed} conversation: {time.time() - started:.0f}s")
    for line in out["conversation"]["lines"]:
        log("   " + line)
    return out


def run(args) -> int:
    """``train``: train one seed (resuming from its checkpoint, within ``--hours``), run the battery on
    it and on its untrained twin, and write ``seed-N.json`` (``seed-N.partial.json`` once the trained
    half is done). With the hidden ``--until`` (the tests'), it returns after training while steps
    remain."""
    torch.set_num_threads(args.threads)
    out = Path(args.out)
    data = write_data(out / "data", args.film_seconds)
    cfg = config(args.size, args.learning_rate, args.warmup)
    moments = MOMENTS[:args.moments]
    started = time.time()
    trainer = train(cfg, data, args.steps, args.seed, out, args.every_text, args.checkpoint_every,
                    args.hours, args.batch_size, until=args.until)
    if args.until is not None and trainer.steps < args.steps:
        return 0
    state = json.loads((out / f"seed-{args.seed}.state.json").read_text())
    result = {"study": STUDY, "seed": args.seed, "size": args.size,
              "parameters": sum(p.numel() for p in trainer.model.parameters()),
              "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(cfg).items()
                         if isinstance(v, (int, float, str, bool, tuple))},
              "args": {k: v for k, v in vars(args).items() if k != "func"},
              "steps": trainer.steps, "planned_steps": args.steps,
              "training_seconds": state["seconds"], "resumes": state["resumes"],
              "capped": state.get("capped", False),
              "trained_kinds": list(cfg.introspection_kinds),
              "held_out_kinds": [k for k in KINDS if k not in cfg.introspection_kinds],
              "moments": moments,
              "in_training": in_training_auroc(out / f"seed-{args.seed}.felt.jsonl", trainer.steps)}
    print(f"seed {args.seed}: trained {trainer.steps} steps in {state['seconds'] / 3600:.2f} h; "
          f"in training {result['in_training']}", flush=True)
    result["trained"] = evaluate(trainer, cfg, data, args.seed, moments, args.null_draws, True,
                                 args.decisions, args.max_turns)
    (out / f"seed-{args.seed}.partial.json").write_text(json.dumps(result, indent=1, default=str))
    del trainer
    gc.collect()
    untrained = _trainer(cfg, args.steps, args.seed)
    untrained.load(out / f"seed-{args.seed}-untrained.pt")
    result["untrained"] = evaluate(untrained, cfg, data, args.seed, moments, args.null_draws, False,
                                   args.decisions, args.max_turns)
    result["seconds_total"] = time.time() - started
    (out / f"seed-{args.seed}.json").write_text(json.dumps(result, indent=1, default=str))
    print(f"wrote {out / f'seed-{args.seed}.json'}", flush=True)
    return 0


# ------------------------------------------------------------------ the record
def record(paths: Sequence[Path], root: Path, pause: float = 0.002) -> dict:
    """One research session per (seed, moment, brain, senses): the held-out readers'
    out-of-fold scores of each trial's clean twin and of its injected state, between
    markers (``studies/awareness-at-scale/plan.toml`` reads them); the trained kinds'
    scores beside them as ``trained-reader`` rows. The trained brains with senses on
    first, then senses off, then the untrained brains."""
    from brain.research.record import ResearchRecord

    results = [json.loads(Path(p).read_text()) for p in paths]
    rec = ResearchRecord(root)
    sessions = 0
    try:
        def row(kind, data):
            rec.event(kind, data)
            time.sleep(pause)            # each row its own moment: windows are by time

        for brain, senses in (("trained", "on"), ("trained", "off"), ("untrained", "on")):
            for result in results:
                entry = (result.get(brain) or {}).get(f"senses {senses}")
                if not entry:
                    continue
                trained = set(result["trained_kinds"])
                for moment in sorted({s["moment"] for s in entry["scores"]}):
                    scores = [s for s in entry["scores"] if s["moment"] == moment]
                    sid = rec.begin(f"seed {result['seed']} · {brain} · senses {senses} · moment {moment}",
                                    protocol=PROTOCOL, learn=False, live=False,
                                    meta={"seed": result["seed"], "brain": brain, "senses": senses,
                                          "moment": moment, "study": STUDY})
                    for side in ("clean", "injected"):
                        row("marker", {"label": side, "note": ""})
                        for s in scores:
                            name = "trained-reader" if s["kind"] in trained else "held-out-reader"
                            row("measure", {"name": name, "result": {"score": s[side]},
                                            "kind": s["kind"], "stream": s["stream"]})
                        row("marker", {"label": f"end {side}", "note": ""})
                    rec.end(sid, reason="done")
                    sessions += 1
    finally:
        rec.close()
    return {"sessions": sessions, "root": str(root)}


def main(argv=None) -> int:
    """The command line: ``train`` (``run``) or ``record``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train", help="train one seed (resuming), then run the battery on it and on it untrained")
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--size", choices=sorted(SIZES), default="large")
    t.add_argument("--steps", type=int, default=3000)
    t.add_argument("--hours", type=float, default=5.5, help="cap on training time, summed over restarts")
    t.add_argument("--checkpoint-every", type=int, default=100)
    t.add_argument("--every-text", type=int, default=4)
    t.add_argument("--batch-size", type=int, default=4)
    t.add_argument("--learning-rate", type=float, default=3e-4)
    t.add_argument("--warmup", type=int, default=100)
    t.add_argument("--film-seconds", type=int, default=70)
    t.add_argument("--moments", type=int, default=len(MOMENTS))
    t.add_argument("--null-draws", type=int, default=200)
    t.add_argument("--decisions", type=int, default=120)
    t.add_argument("--max-turns", type=int, default=240)
    t.add_argument("--threads", type=int, default=1)
    t.add_argument("--until", type=int, default=None, help=argparse.SUPPRESS)
    r = sub.add_parser("record", help="write the batteries' moment-level scores as research sessions")
    r.add_argument("results", type=Path, nargs="+")
    r.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "train":
        return run(args)
    print(record(args.results, args.root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
